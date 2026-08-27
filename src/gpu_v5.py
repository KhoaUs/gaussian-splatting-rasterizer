"""GPU V5 - full GPU pipeline.

Scene thuong tru tren GPU, upload mot lan. cov3D (R S S^T R^T) tinh san luc upload
vi khong phu thuoc camera.

Moi frame: projection EWA bang CuPy f32, mask, depth sort bang cp.argsort,
opacity-aware radius, binning tu V3, hai kernel chunk tu V4, roi D2H anh ket qua.

Backend `xp` la cupy neu co, nguoc lai la numpy de test logic khong can GPU.
"""
import math
import time
import numpy as np
from numba import cuda

from gpu_v4 import render_chunks_kernel, merge_chunks_kernel, CHUNK, TILE

try:
    import cupy as cp
    HAS_CUPY = True
except ImportError:
    cp = None
    HAS_CUPY = False

F32 = np.float32

# Ty le nguong ban kinh so voi canh dai cua khung hinh. Dom nao co ban kinh 3 sigma
# vuot nguong nay bi loai, xem chu thich trong project_gpu.
RMAX_FRAC = 0.35


def _quat_to_rotmat(q, xp):
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    R = xp.empty((q.shape[0], 3, 3), F32)
    R[:, 0, 0] = 1 - 2 * (y * y + z * z)
    R[:, 0, 1] = 2 * (x * y - w * z)
    R[:, 0, 2] = 2 * (x * z + w * y)
    R[:, 1, 0] = 2 * (x * y + w * z)
    R[:, 1, 1] = 1 - 2 * (x * x + z * z)
    R[:, 1, 2] = 2 * (y * z - w * x)
    R[:, 2, 0] = 2 * (x * z - w * y)
    R[:, 2, 1] = 2 * (y * z + w * x)
    R[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return R


class GPUScene:
    """Du lieu scene thuong tru tren GPU + cac dai luong camera-independent."""

    def __init__(self, scene):
        xp = cp if HAS_CUPY else np
        self.xp = xp
        self.means = xp.asarray(scene["means"], dtype=F32)
        self.colors = xp.asarray(scene["colors"], dtype=F32)
        self.opacities = xp.asarray(scene["opacities"], dtype=F32)
        scales = xp.asarray(scene["scales"], dtype=F32)
        quats = xp.asarray(scene["quats"], dtype=F32)
        Rq = _quat_to_rotmat(quats, xp)
        M = Rq * scales[:, None, :]
        self.cov3d = (M @ M.transpose(0, 2, 1)).astype(F32)      # precompute 1 lan
        # opacity-aware radius factor (camera-independent): bbox huu dung = min(factor,3)*sigma
        op = self.opacities.astype(np.float64)
        self.keep0 = self.opacities > F32(1.0 / 255.0)
        self.factor = xp.sqrt(2.0 * xp.log(xp.maximum(255.0 * op, 1.0 + 1e-9))).astype(F32)
        self.n = len(scene["means"])


def project_gpu(gs, cam, near=0.2):
    """EWA projection toan bo tren GPU (f32). Tra ve cac mang da mask + sort theo depth."""
    xp = gs.xp
    R = xp.asarray(np.asarray(cam["R"], np.float32))
    t = xp.asarray(np.asarray(cam["t"], np.float32))
    fx, fy, cx, cy = (F32(cam["fx"]), F32(cam["fy"]), F32(cam["cx"]), F32(cam["cy"]))
    W, H = cam["W"], cam["H"]

    p = gs.means @ R.T + t
    tx, ty, tz = p[:, 0], p[:, 1], p[:, 2]
    in_front = tz > F32(near)

    means2d = xp.stack([fx * tx / tz + cx, fy * ty / tz + cy], 1).astype(F32)

    N = gs.n
    J = xp.zeros((N, 2, 3), F32)
    J[:, 0, 0] = fx / tz
    J[:, 0, 2] = -fx * tx / tz ** 2
    J[:, 1, 1] = fy / tz
    J[:, 1, 2] = -fy * ty / tz ** 2

    JW = J @ R                                            # (N,2,3)
    cov2d = JW @ gs.cov3d @ JW.transpose(0, 2, 1)         # (N,2,2) batched
    cov2d[:, 0, 0] += F32(0.3)
    cov2d[:, 1, 1] += F32(0.3)

    det = cov2d[:, 0, 0] * cov2d[:, 1, 1] - cov2d[:, 0, 1] ** 2
    valid = in_front & (det > 0) & gs.keep0
    det_safe = xp.where(det > 0, det, F32(1.0))
    conics = xp.stack([cov2d[:, 1, 1] / det_safe,
                       -cov2d[:, 0, 1] / det_safe,
                       cov2d[:, 0, 0] / det_safe], 1).astype(F32)

    mid = F32(0.5) * (cov2d[:, 0, 0] + cov2d[:, 1, 1])
    lam1 = mid + xp.sqrt(xp.maximum(mid ** 2 - det_safe, F32(0.01)))
    radii_full = xp.ceil(F32(3.0) * xp.sqrt(lam1)).astype(F32)

    # det cua cov2d co the tran thanh vo cuc o float32 va van thoa det > 0, sinh ra
    # vai dom ban kinh vo han phu kin khung hinh. Nguong duoi ap len ban kinh 3 sigma
    # goc, dung nhu cach cpu_baseline va V1 toi V4 lam, de moi ban dung chung tap dom.
    rmax = F32(RMAX_FRAC * max(W, H))
    valid = valid & xp.isfinite(radii_full) & (radii_full > F32(0.0)) & (radii_full < rmax)

    # opacity-aware radius (nhu V4)
    radii = xp.where(gs.factor >= F32(3.0), radii_full,
                     xp.ceil(gs.factor * (radii_full / F32(3.0)))).astype(F32)

    on_screen = ((means2d[:, 0] + radii > 0) & (means2d[:, 0] - radii < W) &
                 (means2d[:, 1] + radii > 0) & (means2d[:, 1] - radii < H))
    m = valid & on_screen

    means2d, conics, radii = means2d[m], conics[m], radii[m]
    colors, opac, depths = gs.colors[m], gs.opacities[m], tz[m]
    order = xp.argsort(depths)
    return means2d[order], conics[order], radii[order], colors[order], opac[order]


def _bin_and_chunk(means2d, radii, W, H, xp):
    if HAS_CUPY:
        from gpu_v3 import bin_tiles_gpu
        dup_idx, ranges, tiles_x, tiles_y, total = bin_tiles_gpu(means2d, radii, W, H)
    else:
        from gpu_v2 import bin_tiles
        dup_idx, ranges, tiles_x, tiles_y, total = bin_tiles(means2d, radii, W, H)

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
    return (dup_idx, tiles_x, tiles_y, total, total_ch,
            chunk_tile, chunk_start, chunk_end, tile_chunk_off, tile_nchunk)


def render_gpu_v5(gs, cam, bg=(0.0, 0.0, 0.0), timings=None):
    """gs: GPUScene (upload 1 lan). Moi frame chi co D2H anh ket qua."""
    xp = gs.xp
    W, H = cam["W"], cam["H"]

    t0 = time.perf_counter()
    means2d, conics, radii, colors, opac = project_gpu(gs, cam)
    if HAS_CUPY:
        cp.cuda.runtime.deviceSynchronize()
    t1 = time.perf_counter()

    (dup_idx, tiles_x, tiles_y, total, total_ch,
     d_ct, d_cs, d_ce, d_off, d_nch) = _bin_and_chunk(means2d, radii, W, H, xp)
    args = [means2d[dup_idx], conics[dup_idx], colors[dup_idx],
            opac[dup_idx], radii[dup_idx]]
    if HAS_CUPY:
        cp.cuda.runtime.deviceSynchronize()
        d_args = args
    else:
        d_args = [cuda.to_device(a) for a in args]
        d_ct, d_cs, d_ce = map(cuda.to_device, (d_ct, d_cs, d_ce))
        d_off, d_nch = map(cuda.to_device, (d_off, d_nch))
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
    t5 = time.perf_counter()

    if timings is not None:
        timings["project_sort"] = t1 - t0
        timings["binning"] = t2 - t1
        timings["kernel"] = t4 - t3
        timings["d2h"] = t5 - t4
        timings["e2e"] = t5 - t0
        timings["n_dup"] = total
        timings["n_chunks"] = total_ch
    return img
