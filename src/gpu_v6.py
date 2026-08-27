"""GPU V6 - gop toan bo khau chieu vao mot kernel.

V5 lam khau chieu bang mot chuoi phep CuPy: dung mang J (N,2,3), nhan ma tran theo lo
hai lan, roi stack ket qua. Moi phep sinh mot mang trung gian co trieu phan tu va phai
ghi roi doc lai tu bo nho toan cuc.

V6 giao ca khau chieu cho mot kernel, moi thread lo mot dom va tinh het trong thanh ghi:
doi sang he camera, dung Jacobian, ra hiep phuong sai 2D, cong loc thong thap, nghich dao
2x2, ra ban kinh, roi ghi thang means2d, conics, radii, depths. Dom bi loai duoc gan
depth = FBIG nen sau khi argsort chung don xuong cuoi va bi cat bo.

Cac khau sau giu nguyen: chia o va chia doan tu V5, hai kernel trong mau tu V4.
"""
import math
import time
import numpy as np
from numba import cuda

from gpu_v4 import render_chunks_kernel, merge_chunks_kernel, CHUNK, TILE
from gpu_v5 import GPUScene, _bin_and_chunk, RMAX_FRAC, HAS_CUPY, cp

F0 = np.float32(0.0)
F1 = np.float32(1.0)
F3 = np.float32(3.0)
FHALF = np.float32(0.5)
FLOWPASS = np.float32(0.3)      # loc thong thap cong vao duong cheo cov2d
FDISC = np.float32(0.01)        # chan duoi cho biet thuc khi giai tri rieng
FBIG = np.float32(3.0e38)       # depth danh dau dom bi loai


@cuda.jit(fastmath=False)
def project_kernel(means, cov3d, factor, keep0, R, t,
                   fx, fy, cx, cy, W, H, near, rmax,
                   means2d, conics, radii, depths):
    i = cuda.grid(1)
    if i >= means.shape[0]:
        return

    depths[i] = FBIG
    radii[i] = F0
    means2d[i, 0] = F0
    means2d[i, 1] = F0
    conics[i, 0] = F0
    conics[i, 1] = F0
    conics[i, 2] = F0

    if not keep0[i]:
        return

    mx = means[i, 0]
    my = means[i, 1]
    mz = means[i, 2]
    tx = R[0, 0] * mx + R[0, 1] * my + R[0, 2] * mz + t[0]
    ty = R[1, 0] * mx + R[1, 1] * my + R[1, 2] * mz + t[1]
    tz = R[2, 0] * mx + R[2, 1] * my + R[2, 2] * mz + t[2]
    if not (tz > near):
        return

    u = fx * tx / tz + cx
    v = fy * ty / tz + cy

    # Jacobian phep chieu phoi canh tai tam, 2x3
    j00 = fx / tz
    j02 = -fx * tx / (tz * tz)
    j11 = fy / tz
    j12 = -fy * ty / (tz * tz)

    # JW = J @ R, 2x3
    w00 = j00 * R[0, 0] + j02 * R[2, 0]
    w01 = j00 * R[0, 1] + j02 * R[2, 1]
    w02 = j00 * R[0, 2] + j02 * R[2, 2]
    w10 = j11 * R[1, 0] + j12 * R[2, 0]
    w11 = j11 * R[1, 1] + j12 * R[2, 1]
    w12 = j11 * R[1, 2] + j12 * R[2, 2]

    # cov3d doi xung nen chi can 6 phan tu
    s00 = cov3d[i, 0, 0]
    s01 = cov3d[i, 0, 1]
    s02 = cov3d[i, 0, 2]
    s11 = cov3d[i, 1, 1]
    s12 = cov3d[i, 1, 2]
    s22 = cov3d[i, 2, 2]

    # P = JW @ cov3d, 2x3
    p00 = w00 * s00 + w01 * s01 + w02 * s02
    p01 = w00 * s01 + w01 * s11 + w02 * s12
    p02 = w00 * s02 + w01 * s12 + w02 * s22
    p10 = w10 * s00 + w11 * s01 + w12 * s02
    p11 = w10 * s01 + w11 * s11 + w12 * s12
    p12 = w10 * s02 + w11 * s12 + w12 * s22

    # cov2d = P @ JW^T, 2x2 doi xung, cong loc thong thap
    a = p00 * w00 + p01 * w01 + p02 * w02 + FLOWPASS
    b = p00 * w10 + p01 * w11 + p02 * w12
    c = p10 * w10 + p11 * w11 + p12 * w12 + FLOWPASS

    det = a * c - b * b
    if not (det > F0):
        return

    mid = FHALF * (a + c)
    disc = mid * mid - det
    if not (disc > FDISC):
        disc = FDISC
    lam1 = mid + math.sqrt(disc)
    r_full = np.float32(math.ceil(F3 * math.sqrt(lam1)))

    # Nguong chong suong, ap len ban kinh 3 sigma goc giong cpu_baseline va V1 toi V5.
    # NaN va vo cuc deu truot ca hai phep so sanh nen bi loai o day.
    if not (r_full > F0 and r_full < rmax):
        return

    f = factor[i]
    if f >= F3:
        r = r_full
    else:
        r = np.float32(math.ceil(f * (r_full / F3)))

    if not (u + r > F0 and u - r < W and v + r > F0 and v - r < H):
        return

    means2d[i, 0] = u
    means2d[i, 1] = v
    conics[i, 0] = c / det
    conics[i, 1] = -b / det
    conics[i, 2] = a / det
    radii[i] = r
    depths[i] = tz


def project_v6(gs, cam, near=0.2, timings=None):
    """Chieu toan bo canh bang mot kernel, tra ve cac mang da loc va sort theo depth."""
    xp = gs.xp
    N = gs.n
    W, H = cam["W"], cam["H"]

    means2d = xp.empty((N, 2), np.float32)
    conics = xp.empty((N, 3), np.float32)
    radii = xp.empty(N, np.float32)
    depths = xp.empty(N, np.float32)

    d_R = xp.asarray(np.ascontiguousarray(cam["R"], np.float32))
    d_t = xp.asarray(np.ascontiguousarray(cam["t"], np.float32))

    threads = 256
    blocks = (N + threads - 1) // threads
    ta = time.perf_counter()
    project_kernel[blocks, threads](
        gs.means, gs.cov3d, gs.factor, gs.keep0, d_R, d_t,
        np.float32(cam["fx"]), np.float32(cam["fy"]),
        np.float32(cam["cx"]), np.float32(cam["cy"]),
        np.float32(W), np.float32(H),
        np.float32(near), np.float32(RMAX_FRAC * max(W, H)),
        means2d, conics, radii, depths)
    cuda.synchronize()
    tb = time.perf_counter()

    order = xp.argsort(depths)
    n_ok = int((depths < FBIG).sum())
    idx = order[:n_ok]
    out = (means2d[idx], conics[idx], radii[idx],
           gs.colors[idx], gs.opacities[idx])
    if HAS_CUPY:
        cp.cuda.runtime.deviceSynchronize()
    tc = time.perf_counter()

    if timings is not None:
        timings["project_kernel"] = tb - ta
        timings["sort_gather"] = tc - tb
        timings["n_drawn"] = n_ok
    return out


def render_gpu_v6(gs, cam, bg=(0.0, 0.0, 0.0), timings=None):
    """gs: GPUScene (upload 1 lan). Giong V5 nhung khau chieu chay bang mot kernel."""
    xp = gs.xp
    W, H = cam["W"], cam["H"]

    t0 = time.perf_counter()
    means2d, conics, radii, colors, opac = project_v6(gs, cam, timings=timings)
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
