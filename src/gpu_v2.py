"""GPU V2 — tile-based rasterization + shared memory (memory optimization).

Khác V1 (mỗi pixel duyệt TOÀN BỘ Gaussian):
  1. Binning (CPU, NumPy vectorized): mỗi Gaussian được gán vào các tile 16x16
     mà bbox của nó chạm. Gaussian giữ nguyên thứ tự depth trong từng tile
     (stable sort theo tile_id trên mảng đã sort depth).
  2. Kernel: 1 block = 1 tile (16x16 thread = 256, mỗi thread 1 pixel).
     Block nạp Gaussian của tile mình theo batch 256 vào SHARED MEMORY
     (mỗi thread nạp 1 phần tử), rồi mọi thread blend từ shared.
     -> mỗi pixel chỉ xét Gaussian chạm tile của nó, đọc global memory
        coalesced và được tái sử dụng 256 lần qua shared memory.

Blend math + ngưỡng + bbox int-truncation giữ nguyên V1 -> PSNR phải khớp V1.
Để dành cho V3: binning/sort trên GPU, block-level early-exit khi cả tile bão hòa.
"""
import math
import time
import numpy as np
from numba import cuda

from cpu_baseline import project_gaussians

TILE = 16
BATCH = TILE * TILE  # 256
T_EPS = 1e-4


def bin_tiles(means2d, radii, W, H):
    """Gán Gaussian (đã sort depth) vào tile. Trả về thứ tự duplicate theo tile
    + bảng (n_tiles, 2) phạm vi [start, end) trong mảng duplicate."""
    tiles_x = (W + TILE - 1) // TILE
    tiles_y = (H + TILE - 1) // TILE
    n_tiles = tiles_x * tiles_y

    # bbox int-truncation y hệt kernel/CPU baseline
    x0 = np.maximum((means2d[:, 0] - radii).astype(np.int32), 0)
    x1 = np.minimum((means2d[:, 0] + radii).astype(np.int32) + 1, W)
    y0 = np.maximum((means2d[:, 1] - radii).astype(np.int32), 0)
    y1 = np.minimum((means2d[:, 1] + radii).astype(np.int32) + 1, H)

    tx0, tx1 = x0 // TILE, (x1 - 1) // TILE
    ty0, ty1 = y0 // TILE, (y1 - 1) // TILE
    ntx = (tx1 - tx0 + 1).clip(min=0)
    nty = (ty1 - ty0 + 1).clip(min=0)
    counts = np.where((x0 < x1) & (y0 < y1), ntx * nty, 0).astype(np.int64)

    total = int(counts.sum())
    gid = np.repeat(np.arange(len(counts)), counts)          # gaussian gốc của từng duplicate
    run_start = np.cumsum(counts) - counts
    off = np.arange(total) - run_start[gid]                   # vị trí trong run của Gaussian đó
    txx = tx0[gid] + (off % ntx[gid])
    tyy = ty0[gid] + (off // ntx[gid])
    tile_ids = (tyy * tiles_x + txx).astype(np.int64)

    order = np.argsort(tile_ids, kind="stable")               # giữ thứ tự depth trong tile
    tile_sorted = tile_ids[order]
    dup_idx = gid[order]                                      # duplicate -> gaussian index

    bounds = np.arange(n_tiles + 1)
    edges = np.searchsorted(tile_sorted, bounds)
    ranges = np.stack([edges[:-1], edges[1:]], 1).astype(np.int32)
    return dup_idx, ranges, tiles_x, tiles_y, total


@cuda.jit(fastmath=False)
def rasterize_tiles_kernel(means2d, conics, colors, opacities, radii,
                           ranges, bg, out):
    """1 block = 1 tile. Mảng đầu vào đã ở thứ tự duplicate-theo-tile."""
    tx = cuda.threadIdx.x
    ty = cuda.threadIdx.y
    x = cuda.blockIdx.x * TILE + tx
    y = cuda.blockIdx.y * TILE + ty
    H, W = out.shape[0], out.shape[1]
    tile_id = cuda.blockIdx.y * cuda.gridDim.x + cuda.blockIdx.x
    tid = ty * TILE + tx

    s_mean = cuda.shared.array((BATCH, 2), np.float32)
    s_conic = cuda.shared.array((BATCH, 3), np.float32)
    s_color = cuda.shared.array((BATCH, 3), np.float32)
    s_opac = cuda.shared.array(BATCH, np.float32)
    s_rad = cuda.shared.array(BATCH, np.float32)

    start = ranges[tile_id, 0]
    end = ranges[tile_id, 1]
    inside = x < W and y < H

    T = 1.0
    r = 0.0
    g = 0.0
    b = 0.0
    for bstart in range(start, end, BATCH):
        j = bstart + tid
        if j < end:                                  # mỗi thread nạp 1 Gaussian
            s_mean[tid, 0] = means2d[j, 0]
            s_mean[tid, 1] = means2d[j, 1]
            s_conic[tid, 0] = conics[j, 0]
            s_conic[tid, 1] = conics[j, 1]
            s_conic[tid, 2] = conics[j, 2]
            s_color[tid, 0] = colors[j, 0]
            s_color[tid, 1] = colors[j, 1]
            s_color[tid, 2] = colors[j, 2]
            s_opac[tid] = opacities[j]
            s_rad[tid] = radii[j]
        cuda.syncthreads()

        nb = end - bstart
        if nb > BATCH:
            nb = BATCH
        if inside and T >= T_EPS:                    # early-stop per pixel (như V1)
            for k in range(nb):
                mx = s_mean[k, 0]
                my = s_mean[k, 1]
                rad = s_rad[k]
                x0 = int(mx - rad)
                if x0 < 0:
                    x0 = 0
                x1 = int(mx + rad) + 1
                if x1 > W:
                    x1 = W
                y0 = int(my - rad)
                if y0 < 0:
                    y0 = 0
                y1 = int(my + rad) + 1
                if y1 > H:
                    y1 = H
                if x < x0 or x >= x1 or y < y0 or y >= y1:
                    continue
                dx = np.float32(x) - mx
                dy = np.float32(y) - my
                A = s_conic[k, 0]
                B = s_conic[k, 1]
                C = s_conic[k, 2]
                power = -0.5 * (A * dx * dx + C * dy * dy) - B * dx * dy
                if power > 0.0:
                    power = 0.0
                alpha = s_opac[k] * math.exp(power)
                if alpha > 0.99:
                    alpha = 0.99
                if alpha < 1.0 / 255.0:
                    continue
                w = T * alpha
                r += w * s_color[k, 0]
                g += w * s_color[k, 1]
                b += w * s_color[k, 2]
                T *= 1.0 - alpha
                if T < T_EPS:
                    break
        cuda.syncthreads()

    if inside:
        out[y, x, 0] = r + T * bg[0]
        out[y, x, 1] = g + T * bg[1]
        out[y, x, 2] = b + T * bg[2]


def render_gpu_v2(scene, cam, bg=(0.0, 0.0, 0.0), timings=None):
    t0 = time.perf_counter()
    proj = project_gaussians(scene, cam)
    m = proj["mask"]
    order = np.argsort(proj["depths"][m], kind="stable")
    means2d = proj["means2d"][m][order]
    conics = proj["conics"][m][order]
    radii = proj["radii"][m][order]
    colors = scene["colors"][m][order]
    opac = scene["opacities"][m][order]
    t1 = time.perf_counter()

    W, H = cam["W"], cam["H"]
    dup_idx, ranges, tiles_x, tiles_y, total = bin_tiles(means2d, radii, W, H)
    # gather sẵn theo thứ tự duplicate -> kernel đọc tuần tự, không indirection
    d_args = [cuda.to_device(a[dup_idx]) for a in (means2d, conics, colors, opac, radii)]
    t2 = time.perf_counter()

    d_ranges = cuda.to_device(ranges)
    d_bg = cuda.to_device(np.asarray(bg, np.float32))
    d_out = cuda.device_array((H, W, 3), np.float32)
    cuda.synchronize()
    t3 = time.perf_counter()
    rasterize_tiles_kernel[(tiles_x, tiles_y), (TILE, TILE)](*d_args, d_ranges, d_bg, d_out)
    cuda.synchronize()
    t4 = time.perf_counter()
    img = d_out.copy_to_host()

    if timings is not None:
        timings["project_sort"] = t1 - t0
        timings["binning_h2d"] = t3 - t1
        timings["kernel"] = t4 - t3
        timings["n_drawn"] = int(m.sum())
        timings["n_dup"] = total
    return img
