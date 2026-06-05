"""GPU V3 — block-level early-exit + binning tren GPU (CuPy).

Hai toi uu, ca hai do so lieu canh that chi dinh:
  1. BLOCK-LEVEL EARLY-EXIT: canh that co mega-tile (243K Gaussian/tile) nhung
     pixel bao hoa rat som (Gaussian da sort theo depth). V2 tung pixel tu skip
     nhung block van loop het danh sach. V3: shared flag `s_alive` — sau moi
     batch, neu KHONG pixel nao con song, ca block break.
     (Dung shared flag thay vi syncthreads_and de chay duoc tren CUDASIM.)
  2. BINNING TREN GPU: V2 binning 1.3M duplicates bang NumPy tren CPU (~1 s e2e).
     V3 port nguyen thuat toan sang CuPy (repeat/cumsum/argsort/searchsorted).
     Fallback ve CPU binning neu khong co CuPy — ket qua van dung.

Blend math giu nguyen V1/V2 -> PSNR phai khop.
"""
import math
import time
import numpy as np
from numba import cuda

from cpu_baseline import project_gaussians
from gpu_v2 import bin_tiles as bin_tiles_cpu

try:
    import cupy as cp
    HAS_CUPY = True
except ImportError:
    cp = None
    HAS_CUPY = False

TILE = 16
BATCH = TILE * TILE
T_EPS = 1e-4


def bin_tiles_gpu(means2d_cp, radii_cp, W, H):
    """Binning thuan CuPy — giong het logic bin_tiles CPU (xem gpu_v2.py).
    Key sort = tile_id * 2^32 + rank de bao toan thu tu depth trong tile."""
    tiles_x = (W + TILE - 1) // TILE
    tiles_y = (H + TILE - 1) // TILE
    n_tiles = tiles_x * tiles_y

    x0 = cp.maximum((means2d_cp[:, 0] - radii_cp).astype(cp.int32), 0)
    x1 = cp.minimum((means2d_cp[:, 0] + radii_cp).astype(cp.int32) + 1, W)
    y0 = cp.maximum((means2d_cp[:, 1] - radii_cp).astype(cp.int32), 0)
    y1 = cp.minimum((means2d_cp[:, 1] + radii_cp).astype(cp.int32) + 1, H)

    tx0, tx1 = x0 // TILE, (x1 - 1) // TILE
    ty0, ty1 = y0 // TILE, (y1 - 1) // TILE
    ntx = cp.clip(tx1 - tx0 + 1, 0, None)
    nty = cp.clip(ty1 - ty0 + 1, 0, None)
    counts = cp.where((x0 < x1) & (y0 < y1), ntx * nty, 0).astype(cp.int64)

    total = int(counts.sum())
    # CuPy khong ho tro repeat voi `repeats` la array -> dung cumsum+searchsorted
    csum = cp.cumsum(counts)
    pos = cp.arange(total)
    gid = cp.searchsorted(csum, pos, side="right")
    run_start = csum - counts
    off = pos - run_start[gid]
    txx = tx0[gid] + (off % ntx[gid])
    tyy = ty0[gid] + (off // ntx[gid])
    tile_ids = (tyy * tiles_x + txx).astype(cp.int64)

    keys = tile_ids * (1 << 32) + cp.arange(total)      # giu depth-order trong tile
    order = cp.argsort(keys)
    tile_sorted = tile_ids[order]
    dup_idx = gid[order]

    edges = cp.searchsorted(tile_sorted, cp.arange(n_tiles + 1))
    ranges = cp.stack([edges[:-1], edges[1:]], 1).astype(cp.int32)
    return dup_idx, ranges, tiles_x, tiles_y, total


@cuda.jit(fastmath=False)
def rasterize_v3_kernel(means2d, conics, colors, opacities, radii, ranges, bg, out):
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
    s_alive = cuda.shared.array(1, np.int32)

    start = ranges[tile_id, 0]
    end = ranges[tile_id, 1]
    inside = x < W and y < H

    T = 1.0
    r = 0.0
    g = 0.0
    b = 0.0
    for bstart in range(start, end, BATCH):
        # barrier: dam bao MOI thread da doc s_alive cua batch truoc
        # truoc khi tid 0 zero hoa no (khong co barrier nay -> race -> break nham)
        cuda.syncthreads()
        if tid == 0:
            s_alive[0] = 0
        j = bstart + tid
        if j < end:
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
        if inside and T >= T_EPS:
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
        if inside and T >= T_EPS:
            s_alive[0] = 1            # race lanh tinh: moi thread cung ghi 1
        cuda.syncthreads()
        if s_alive[0] == 0:           # BLOCK-LEVEL EARLY-EXIT
            break

    if inside:
        out[y, x, 0] = r + T * bg[0]
        out[y, x, 1] = g + T * bg[1]
        out[y, x, 2] = b + T * bg[2]


def render_gpu_v3(scene, cam, bg=(0.0, 0.0, 0.0), timings=None):
    t0 = time.perf_counter()
    proj = project_gaussians(scene, cam)                  # CPU (chua phai bottleneck)
    m = proj["mask"]
    order = np.argsort(proj["depths"][m], kind="stable")
    means2d = proj["means2d"][m][order]
    conics = proj["conics"][m][order]
    radii = proj["radii"][m][order]
    colors = scene["colors"][m][order]
    opac = scene["opacities"][m][order]

    # --- Opacity-aware effective radius (EXACT - khong doi ket qua) ---
    # alpha(d) <= op * exp(-0.5 d^2 / lam1) < 1/255 khi d > sigma*sqrt(2 ln(255 op)),
    # ma blend von skip alpha < 1/255 -> thu hep bbox ve dung vung nhin thay.
    # Gaussian op <= 1/255 khong dong gop pixel nao -> cull han.
    # (radii/3 >= sigma_max do radii = ceil(3 sigma) -> van bao toan moi pixel alpha >= 1/255)
    keep = opac > (1.0 / 255.0)
    means2d, conics, radii = means2d[keep], conics[keep], radii[keep]
    colors, opac = colors[keep], opac[keep]
    factor = np.sqrt(2.0 * np.log(255.0 * opac.astype(np.float64)))
    # factor >= 3: giu NGUYEN radii goc (tranh jitter float lam bbox lech 1px so voi V1/V2);
    # factor < 3: shrink — vung bi cat co alpha < 1/255 nen ket qua khong doi 1 bit.
    radii = np.where(factor >= 3.0, radii,
                     np.ceil(factor * (radii / 3.0))).astype(np.float32)
    t1 = time.perf_counter()

    W, H = cam["W"], cam["H"]
    if HAS_CUPY:
        g_means2d = cp.asarray(means2d)
        g_conics = cp.asarray(conics)
        g_radii = cp.asarray(radii)
        g_colors = cp.asarray(colors)
        g_opac = cp.asarray(opac)
        dup_idx, ranges, tiles_x, tiles_y, total = bin_tiles_gpu(g_means2d, g_radii, W, H)
        d_args = [g_means2d[dup_idx], g_conics[dup_idx], g_colors[dup_idx],
                  g_opac[dup_idx], g_radii[dup_idx]]
        d_ranges = ranges
        cp.cuda.runtime.deviceSynchronize()
    else:                                                 # fallback CPU binning
        dup_idx, ranges_np, tiles_x, tiles_y, total = bin_tiles_cpu(means2d, radii, W, H)
        d_args = [cuda.to_device(a[dup_idx]) for a in (means2d, conics, colors, opac, radii)]
        d_ranges = cuda.to_device(ranges_np)
    t2 = time.perf_counter()

    d_bg = cuda.to_device(np.asarray(bg, np.float32))
    d_out = cuda.device_array((H, W, 3), np.float32)
    cuda.synchronize()
    t3 = time.perf_counter()
    rasterize_v3_kernel[(tiles_x, tiles_y), (TILE, TILE)](*d_args, d_ranges, d_bg, d_out)
    cuda.synchronize()
    t4 = time.perf_counter()
    img = d_out.copy_to_host()

    if timings is not None:
        timings["project_sort"] = t1 - t0
        timings["binning"] = t2 - t1
        timings["kernel"] = t4 - t3
        timings["n_dup"] = total
        timings["binning_device"] = "GPU(cupy)" if HAS_CUPY else "CPU(numpy)"
    return img
