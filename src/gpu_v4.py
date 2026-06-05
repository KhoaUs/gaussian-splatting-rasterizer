"""GPU V4 — chunked compositing: pha vo load imbalance cua mega-tile.

Van de (do so lieu V3 chi ra): 1 tile co the chua 243K Gaussian -> 1 block
chay ~950 batch tuan tu trong khi cac SM khac ngoi choi. Kernel time = block
cham nhat.

Giai phap: alpha blend front-to-back CO TINH KET HOP:
    (C1,T1) o (C2,T2) = (C1 + T1*C2,  T1*T2)
-> chia danh sach Gaussian (da sort depth) cua moi tile thanh cac CHUNK
   <= 2048 Gaussian. Moi chunk do MOT block render doc lap (bat dau T=1, C=0)
   ghi (C,T) ra buffer. Kernel merge ghep cac chunk theo dung thu tu depth.

Luu y exactness: ket qua KHONG bit-exact voi V2/V3 vi (1) thu tu lam tron
float khac khi nhan P*C_chunk, (2) early-stop per-pixel trong chunk dua tren
T cuc bo (khong biet T toan cuc) nen blend "thua" vai dong gop ma V2 da skip
khi T_global < 1e-4 (dong gop < 1e-4 — nho hon ca sai so cua chinh nguong skip).
Ky vong PSNR vs V2 > 70 dB. So voi CPU van >> nguong 40 dB.

Giu nguyen tu V3: GPU binning (CuPy) + opacity-aware radius.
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
CHUNK = 2048              # toi da 8 batch / chunk -> mega-tile 243K chia ~119 block
T_EPS = 1e-4

# Hang so float32 cho kernel — literal Python la float64 va se keo toan bo
# chuoi blend len double (T4: fp64 = 1/32 toc do fp32!). CPU baseline von
# tinh float32 nen f32 con khop CPU hon.
F0 = np.float32(0.0)
F1 = np.float32(1.0)
FNEG_HALF = np.float32(-0.5)
A_MAX = np.float32(0.99)
A_MIN = np.float32(1.0 / 255.0)
TEPS32 = np.float32(1e-4)


def _shrink_radii(opac, radii):
    keep = opac > (1.0 / 255.0)
    factor = np.sqrt(2.0 * np.log(np.maximum(255.0 * opac.astype(np.float64), 1.0 + 1e-9)))
    r = np.where(factor >= 3.0, radii, np.ceil(factor * (radii / 3.0))).astype(np.float32)
    return keep, r


@cuda.jit(fastmath=False)
def render_chunks_kernel(means2d, conics, colors, opacities, radii,
                         chunk_tile, chunk_start, chunk_end, tiles_x, W, H, buf):
    """1 block = 1 chunk. Ghi (C_r, C_g, C_b, T) cua chunk vao buf[chunk]."""
    tx = cuda.threadIdx.x
    ty = cuda.threadIdx.y
    cid = cuda.blockIdx.x
    tile_id = chunk_tile[cid]
    x = (tile_id % tiles_x) * TILE + tx
    y = (tile_id // tiles_x) * TILE + ty
    tid = ty * TILE + tx

    s_mean = cuda.shared.array((BATCH, 2), np.float32)
    s_conic = cuda.shared.array((BATCH, 3), np.float32)
    s_color = cuda.shared.array((BATCH, 3), np.float32)
    s_opac = cuda.shared.array(BATCH, np.float32)
    s_rad = cuda.shared.array(BATCH, np.float32)

    start = chunk_start[cid]
    end = chunk_end[cid]
    inside = x < W and y < H

    T = F1
    r = F0
    g = F0
    b = F0
    for bstart in range(start, end, BATCH):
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
        if inside and T >= TEPS32:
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
                power = FNEG_HALF * (A * dx * dx + C * dy * dy) - B * dx * dy
                if power > F0:
                    power = F0
                alpha = s_opac[k] * math.exp(power)
                if alpha > A_MAX:
                    alpha = A_MAX
                if alpha < A_MIN:
                    continue
                w = T * alpha
                r += w * s_color[k, 0]
                g += w * s_color[k, 1]
                b += w * s_color[k, 2]
                T *= F1 - alpha
                if T < TEPS32:
                    break
        cuda.syncthreads()

    buf[cid, ty, tx, 0] = r
    buf[cid, ty, tx, 1] = g
    buf[cid, ty, tx, 2] = b
    buf[cid, ty, tx, 3] = T


@cuda.jit(fastmath=False)
def merge_chunks_kernel(buf, tile_chunk_off, tile_nchunk, bg, out):
    """1 block = 1 tile. Ghep cac chunk theo thu tu depth: C += T*Ck; T *= Tk."""
    tx = cuda.threadIdx.x
    ty = cuda.threadIdx.y
    x = cuda.blockIdx.x * TILE + tx
    y = cuda.blockIdx.y * TILE + ty
    H, W = out.shape[0], out.shape[1]
    tile_id = cuda.blockIdx.y * cuda.gridDim.x + cuda.blockIdx.x
    if x >= W or y >= H:
        return

    T = F1
    r = F0
    g = F0
    b = F0
    off = tile_chunk_off[tile_id]
    for k in range(tile_nchunk[tile_id]):
        cid = off + k
        r += T * buf[cid, ty, tx, 0]
        g += T * buf[cid, ty, tx, 1]
        b += T * buf[cid, ty, tx, 2]
        T *= buf[cid, ty, tx, 3]
        if T < TEPS32:
            break

    out[y, x, 0] = r + T * bg[0]
    out[y, x, 1] = g + T * bg[1]
    out[y, x, 2] = b + T * bg[2]


def render_gpu_v4(scene, cam, bg=(0.0, 0.0, 0.0), timings=None):
    t0 = time.perf_counter()
    proj = project_gaussians(scene, cam)
    m = proj["mask"]
    order = np.argsort(proj["depths"][m], kind="stable")
    means2d = proj["means2d"][m][order]
    conics = proj["conics"][m][order]
    radii = proj["radii"][m][order]
    colors = scene["colors"][m][order]
    opac = scene["opacities"][m][order]

    keep, radii = _shrink_radii(opac, radii)
    means2d, conics, radii = means2d[keep], conics[keep], radii[keep]
    colors, opac = colors[keep], opac[keep]
    t1 = time.perf_counter()

    W, H = cam["W"], cam["H"]
    if HAS_CUPY:
        xp = cp
        g_arr = [cp.asarray(a) for a in (means2d, conics, colors, opac, radii)]
        from gpu_v3 import bin_tiles_gpu
        dup_idx, ranges, tiles_x, tiles_y, total = bin_tiles_gpu(g_arr[0], g_arr[4], W, H)
        d_args = [a[dup_idx] for a in g_arr]
    else:
        xp = np
        dup_idx, ranges_np, tiles_x, tiles_y, total = bin_tiles_cpu(means2d, radii, W, H)
        ranges = ranges_np
        d_args = [cuda.to_device(a[dup_idx]) for a in (means2d, conics, colors, opac, radii)]

    # chia chunk: tile i co ceil(count/CHUNK) chunk, giu thu tu depth
    counts = ranges[:, 1] - ranges[:, 0]
    nch = (counts + CHUNK - 1) // CHUNK
    total_ch = int(nch.sum())
    csum = xp.cumsum(nch)
    chunk_tile = xp.searchsorted(csum, xp.arange(total_ch), side="right").astype(xp.int32)
    ch_rank = xp.arange(total_ch) - (csum - nch)[chunk_tile]
    chunk_start = (ranges[chunk_tile, 0] + ch_rank * CHUNK).astype(xp.int32)
    chunk_end = xp.minimum(chunk_start + CHUNK, ranges[chunk_tile, 1]).astype(xp.int32)
    tile_chunk_off = (csum - nch).astype(xp.int32)
    tile_nchunk = nch.astype(xp.int32)

    if HAS_CUPY:
        d_ct, d_cs, d_ce = chunk_tile, chunk_start, chunk_end
        d_off, d_nch = tile_chunk_off, tile_nchunk
        cp.cuda.runtime.deviceSynchronize()
    else:
        d_ct = cuda.to_device(chunk_tile)
        d_cs = cuda.to_device(chunk_start)
        d_ce = cuda.to_device(chunk_end)
        d_off = cuda.to_device(tile_chunk_off)
        d_nch = cuda.to_device(tile_nchunk)
    t2 = time.perf_counter()

    d_buf = cuda.device_array((max(total_ch, 1), TILE, TILE, 4), np.float32)
    d_bg = cuda.to_device(np.asarray(bg, np.float32))
    d_out = cuda.device_array((H, W, 3), np.float32)
    cuda.synchronize()
    t3 = time.perf_counter()
    if total_ch > 0:
        render_chunks_kernel[(total_ch,), (TILE, TILE)](
            *d_args, d_ct, d_cs, d_ce, tiles_x, W, H, d_buf)
    merge_chunks_kernel[(tiles_x, tiles_y), (TILE, TILE)](d_buf, d_off, d_nch, d_bg, d_out)
    cuda.synchronize()
    t4 = time.perf_counter()
    img = d_out.copy_to_host()

    if timings is not None:
        timings["project_sort"] = t1 - t0
        timings["binning"] = t2 - t1
        timings["kernel"] = t4 - t3
        timings["n_dup"] = total
        timings["n_chunks"] = total_ch
    return img
