"""Do CPU baseline MOT LAN o 800x800 tren canh that — lay so chinh thuc cho proposal/bao cao.

Output la block de dan nguyen van vao muc "Measured CPU baseline timing".
Luu y: cham (~1-3 phut/view tren CPU Kaggle). Mac dinh do 1 view chinh (orbit0)
+ in extrapolation check tu 256^2 de doi chieu. DO_ALL_VIEWS=1 neu muon ca 3 view.
"""
import os
import time
import platform

from scene import make_camera
from run_real_scene import get_scene, auto_views
from cpu_baseline import render as render_cpu

BG = (0.0, 0.0, 0.0)
DO_ALL_VIEWS = os.environ.get("DO_ALL_VIEWS", "0") == "1"


def main():
    scene = get_scene()
    views = auto_views(scene["means"])
    n = len(scene["means"])
    print(f"\n=== MEASURED CPU BASELINE — real scene, {n} Gaussians ===")
    print(f"Host: {platform.processor() or platform.machine()} | single-threaded NumPy float32")

    # doi chieu 256^2 (nhanh, ~30s) de thay quan he scale
    name, eye, target = views[0]
    cam = make_camera(256, 256, eye=eye, target=target)
    t0 = time.perf_counter()
    render_cpu(scene, cam, bg=BG)
    t256 = time.perf_counter() - t0
    print(f"[{name}] CPU 256x256: {t256:8.1f} s")

    todo = views if DO_ALL_VIEWS else views[:1]
    for name, eye, target in todo:
        cam = make_camera(800, 800, eye=eye, target=target)
        t0 = time.perf_counter()
        render_cpu(scene, cam, bg=BG)
        t800 = time.perf_counter() - t0
        print(f"[{name}] CPU 800x800: {t800:8.1f} s   <-- SO CHINH THUC (paste vao proposal)")

    print("\nDan nguyen van block tren vao muc 'Measured CPU Baseline Timing'.")
    print("Cap nhat luon cau performance target neu ti le X thay doi dang ke so voi ~1000x.")


if __name__ == "__main__":
    main()
