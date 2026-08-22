"""GPU V1 (naive) - Numba CUDA rasterizer cho 3D Gaussian Splatting.

Thiết kế: 1 thread / 1 pixel. Mỗi thread duyệt TOÀN BỘ danh sách Gaussian
(đã sort theo depth, nằm ở global memory) và blend front-to-back.
Cố ý naive: không tile binning, không shared memory - đó là việc của V2/V3.

Logic blend khớp từng bước với cpu_baseline.py (cùng ngưỡng ALPHA_MIN/MAX,
cùng cách tính bbox bằng int-truncation) để PSNR so CPU đạt tối đa.

Chạy được trên mọi GPU CUDA (T4/P100 Kaggle, A4000) - không cần tensor-core.
"""
import math
import time
import numpy as np
from numba import cuda

from cpu_baseline import project_gaussians

T_EPS = 1e-4


@cuda.jit(fastmath=False)
def rasterize_kernel(means2d, conics, colors, opacities, radii, bg, out):
    x, y = cuda.grid(2)
    H, W = out.shape[0], out.shape[1]
    if x >= W or y >= H:
        return

    T = 1.0
    r = 0.0
    g = 0.0
    b = 0.0
    M = means2d.shape[0]
    for i in range(M):                       # Gaussian đã sort gần -> xa
        if T < T_EPS:                        # pixel bão hòa -> dừng sớm
            break
        mx = means2d[i, 0]
        my = means2d[i, 1]
        rad = radii[i]
        # bbox int-truncation y hệt CPU: [max(int(m-r),0), min(int(m+r)+1, WH))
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
        A = conics[i, 0]
        B = conics[i, 1]
        C = conics[i, 2]
        power = -0.5 * (A * dx * dx + C * dy * dy) - B * dx * dy
        if power > 0.0:
            power = 0.0
        alpha = opacities[i] * math.exp(power)
        if alpha > 0.99:
            alpha = 0.99
        if alpha < 1.0 / 255.0:
            continue

        w = T * alpha
        r += w * colors[i, 0]
        g += w * colors[i, 1]
        b += w * colors[i, 2]
        T *= 1.0 - alpha

    out[y, x, 0] = r + T * bg[0]
    out[y, x, 1] = g + T * bg[1]
    out[y, x, 2] = b + T * bg[2]


def render_gpu(scene, cam, bg=(0.0, 0.0, 0.0), timings=None):
    """Project (CPU, không phải bottleneck) -> sort -> rasterize (GPU)."""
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
    d_out = cuda.device_array((H, W, 3), np.float32)
    d_bg = cuda.to_device(np.asarray(bg, np.float32))
    args = [cuda.to_device(a) for a in (means2d, conics, colors, opac, radii)]
    block = (16, 16)
    grid = (math.ceil(W / block[0]), math.ceil(H / block[1]))
    cuda.synchronize()
    t2 = time.perf_counter()
    rasterize_kernel[grid, block](*args, d_bg, d_out)
    cuda.synchronize()
    t3 = time.perf_counter()
    img = d_out.copy_to_host()

    if timings is not None:
        timings["project_sort"] = t1 - t0
        timings["h2d"] = t2 - t1
        timings["kernel"] = t3 - t2
        timings["n_drawn"] = int(m.sum())
    return img


def psnr(a, b):
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return float("inf") if mse == 0 else 10.0 * math.log10(1.0 / mse)
