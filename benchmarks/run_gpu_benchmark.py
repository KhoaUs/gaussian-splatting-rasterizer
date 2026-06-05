"""Benchmark CPU vs GPU V1 (naive) vs V2 (tile+shared mem) vs V3 (+early-exit, GPU binning).

Chay tren may co GPU CUDA: python run_gpu_benchmark.py
"""
import os
import time
import numpy as np

from scene import make_synthetic_scene, make_camera
from cpu_baseline import render as render_cpu
from gpu_v1 import render_gpu as render_v1, psnr
from gpu_v2 import render_gpu_v2 as render_v2
from gpu_v3 import render_gpu_v3 as render_v3, HAS_CUPY
from gpu_v4 import render_gpu_v4 as render_v4

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
os.makedirs(OUT, exist_ok=True)
REPEATS = 5
BG = (0.05, 0.05, 0.08)


def save(img, name):
    try:
        from PIL import Image
        Image.fromarray((img.clip(0, 1) * 255).astype(np.uint8)).save(os.path.join(OUT, name))
    except ImportError:
        pass


def time_gpu(fn, scene, cam):
    tm = {}
    img = fn(scene, cam, bg=BG, timings=tm)          # warmup (JIT)
    ks = []
    for _ in range(REPEATS):
        tm = {}
        img = fn(scene, cam, bg=BG, timings=tm)
        ks.append(tm["kernel"] * 1000)
    return img, float(np.median(ks)), tm


def bench(W, H, scene, views):
    print(f"\n=== {W}x{H} | {len(scene['means'])} Gaussians ===")
    for name, v in views.items():
        cam = make_camera(W, H, **v)

        t0 = time.perf_counter()
        img_cpu = render_cpu(scene, cam, bg=BG)
        cpu_ms = (time.perf_counter() - t0) * 1000

        img1, k1, _ = time_gpu(render_v1, scene, cam)
        img2, k2, _ = time_gpu(render_v2, scene, cam)
        img3, k3, tm3 = time_gpu(render_v3, scene, cam)
        img4, k4, tm4 = time_gpu(render_v4, scene, cam)
        p1, p2, p3 = psnr(img_cpu, img1), psnr(img_cpu, img2), psnr(img_cpu, img3)
        p4 = psnr(img_cpu, img4)
        save(img4, f"gpu_v4_{name}_{W}x{H}.png")

        print(f"[{name:6s}] CPU {cpu_ms:7.1f} ms"
              f" | V1 {k1:7.2f} PSNR {p1:5.1f}"
              f" | V2 {k2:6.2f} PSNR {p2:5.1f}"
              f" | V3 {k3:6.2f} PSNR {p3:5.1f}"
              f" | V4 {k4:6.2f} PSNR {p4:5.1f}"
              f" {'OK' if min(p1, p2, p3, p4) > 40 else '** FAIL <40dB **'}")


if __name__ == "__main__":
    from numba import cuda
    dev = cuda.get_current_device()
    gpu_name = dev.name.decode() if isinstance(dev.name, bytes) else dev.name
    print("GPU:", gpu_name, "| CC", dev.compute_capability, "| CuPy binning:", HAS_CUPY)
    scene = make_synthetic_scene()
    views = {
        "front": dict(eye=(0, 1.6, 4.5), target=(0, 0.4, 0)),
        "left45": dict(eye=(-3.2, 2.0, 3.2), target=(0, 0.4, 0)),
        "top": dict(eye=(0, 5.0, 0.8), target=(0, 0.0, 0)),
    }
    bench(256, 256, scene, views)
    bench(800, 800, scene, views)
    print("\nMuc tieu de tai: 800x800 < 50 ms (kernel time).")
