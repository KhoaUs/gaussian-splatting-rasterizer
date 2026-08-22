"""Benchmark tren canh pretrained that (Tanks&Temples 'train', khoang 742K Gaussian).

Nguon: HF Voxel51/gaussian_splatting, iteration_7000, khoang 184 MB.
Tren Kaggle can bat Settings > Internet > On. Dat RUN_V1=1 de chay ca V1.
"""
import os
import time
import urllib.request
import numpy as np

from scene import load_ply, make_camera
from cpu_baseline import render as render_cpu, project_gaussians
from gpu_v1 import render_gpu as render_v1, psnr
from gpu_v2 import render_gpu_v2 as render_v2, bin_tiles
from gpu_v3 import render_gpu_v3 as render_v3, HAS_CUPY
from gpu_v4 import render_gpu_v4 as render_v4
from gpu_v5 import GPUScene, render_gpu_v5 as render_v5

# Chon canh qua env SCENE (mac dinh train). truck/playroom/drjohnson nang hon nhung de nhan dien hon.
_BASE = "https://huggingface.co/datasets/Voxel51/gaussian_splatting/resolve/main/FO_dataset"
# ITER=7000 (nhe, hoi mo - du cho benchmark) | ITER=30000 (sac net, nang hon ~1.3-2x - cho demo)
ITER = os.environ.get("ITER", "7000")
SCENES = ["train", "truck", "playroom", "drjohnson"]
SCENE = os.environ.get("SCENE", "train")
assert SCENE in SCENES and ITER in ("7000", "30000")
URL = f"{_BASE}/{SCENE}/point_cloud/iteration_{ITER}/point_cloud.ply"
PATH = f"{SCENE}_iter{ITER}.ply"
BG = (0.0, 0.0, 0.0)
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
os.makedirs(OUT, exist_ok=True)
RUN_V1 = os.environ.get("RUN_V1", "0") == "1"


def save(img, name):
    try:
        from PIL import Image
        Image.fromarray((img.clip(0, 1) * 255).astype(np.uint8)).save(os.path.join(OUT, name))
    except ImportError:
        pass


def get_scene():
    if not os.path.exists(PATH):
        print("Downloading ~184 MB tu HuggingFace...")
        urllib.request.urlretrieve(URL, PATH)
        print("Done.")
    s = load_ply(PATH)
    print(f"Loaded {len(s['means'])} Gaussians tu {PATH} | CuPy binning: {HAS_CUPY}")
    return s


def auto_views(means, n_views=3):
    lo = np.percentile(means, 5, axis=0)
    hi = np.percentile(means, 95, axis=0)
    center = (lo + hi) / 2
    extent = float(np.linalg.norm(hi - lo))
    views = []
    for k in range(n_views):
        ang = 2 * np.pi * k / n_views
        eye = center + extent * np.array([0.8 * np.cos(ang), -0.35, 0.8 * np.sin(ang)])
        views.append((f"orbit{k}", tuple(eye), tuple(center)))
    return views


def median_run(fn, scene, cam, n=5):
    tm = {}
    img = fn(scene, cam, bg=BG, timings=tm)
    ks = []
    for _ in range(n):
        tm = {}
        img = fn(scene, cam, bg=BG, timings=tm)
        ks.append(tm["kernel"] * 1000)
    return img, float(np.median(ks)), tm


def main():
    scene = get_scene()
    views = auto_views(scene["means"])

    name, eye, target = views[0]
    cam = make_camera(256, 256, eye=eye, target=target)
    print(f"\n[PSNR check 256x256, view {name}] CPU dang render...")
    t0 = time.perf_counter()
    img_cpu = render_cpu(scene, cam, bg=BG)
    print(f"CPU: {time.perf_counter()-t0:.1f} s")
    img2 = render_v2(scene, cam, bg=BG)
    img3 = render_v3(scene, cam, bg=BG)
    img4 = render_v4(scene, cam, bg=BG)
    gs = GPUScene(scene)                       # upload 1 lan, dung cho moi frame
    img5 = render_v5(gs, cam, bg=BG)
    print(f"PSNR vs CPU: V2 {psnr(img_cpu, img2):.2f} | V3 {psnr(img_cpu, img3):.2f} | "
          f"V4 {psnr(img_cpu, img4):.2f} | V5 {psnr(img_cpu, img5):.2f} dB"
          f" || V4 vs V2: {psnr(img2, img4):.2f} dB")

    print("\n[Timing 800x800]")
    for name, eye, target in views:
        cam = make_camera(800, 800, eye=eye, target=target)
        line = f"[{name}]"
        if RUN_V1:
            tm1 = {}
            render_v1(scene, cam, bg=BG, timings=tm1)
            tm1 = {}
            render_v1(scene, cam, bg=BG, timings=tm1)
            line += f" V1 {tm1['kernel']*1000:8.1f} ms |"
        img2, k2, _ = median_run(render_v2, scene, cam)
        img3, k3, tm3 = median_run(render_v3, scene, cam)
        img4, k4, tm4 = median_run(render_v4, scene, cam)
        e2e4 = (tm4["project_sort"] + tm4["binning"] + tm4["kernel"]) * 1000
        img5, k5, tm5 = median_run(render_v5, gs, cam)
        e2e5 = tm5["e2e"] * 1000
        save(img5, f"real_v5_{name}_800.png")
        ok = "OK DAT TARGET" if k5 < 50 else "** CHUA DAT 50 ms **"
        print(f"{line} V2 {k2:7.2f} | V3 {k3:7.2f} | V4 {k4:7.2f} (e2e {e2e4:5.0f}) | "
              f"V5 {k5:7.2f} ms (E2E {e2e5:6.1f} ms) | PSNR(V5,V4) {psnr(img4, img5):6.2f} dB | {ok}")
        print(f"         V5 breakdown: project+sort {tm5['project_sort']*1000:6.1f} | "
              f"binning {tm5['binning']*1000:5.1f} | kernel {tm5['kernel']*1000:6.2f} | "
              f"D2H {tm5['d2h']*1000:5.1f} ms | chunks {tm5['n_chunks']}")


if __name__ == "__main__":
    main()
