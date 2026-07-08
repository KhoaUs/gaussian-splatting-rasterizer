"""Demo orbit: quay camera quanh canh that, render bang V5, xuat GIF + do fps.

Chay tren Kaggle (GPU + Internet ON):  python demo_orbit.py
Tuy chinh qua env: N_FRAMES (mac dinh 48), RES (640), GIF_FPS (12).
Output: out/demo_orbit.gif (+ in fps trung binh de quote trong seminar).
"""
import os
import time
import numpy as np

from run_real_scene import get_scene
from gpu_v5 import GPUScene, render_gpu_v5

N_FRAMES = int(os.environ.get("N_FRAMES", 48))
RES = int(os.environ.get("RES", 640))
GIF_FPS = int(os.environ.get("GIF_FPS", 12))
# Tham so camera — CHON TU out/preview_<scene>.png (chay preview_views.py truoc):
AZ0 = float(os.environ.get("AZ0", 0))            # azimuth bat dau (do)
SIGN = int(os.environ.get("SIGN", 1))            # +1/-1: phia cua camera doc truc up (xem preview)
RADIUS = float(os.environ.get("RADIUS", 1.6))    # ban kinh orbit, x object extent
HFRAC = float(os.environ.get("HFRAC", 0.35))     # cao do doc truc up, x object extent
FLIP = os.environ.get("FLIP", "0") == "1"        # lat doc anh khi luu (theo nua trai/phai cua preview)
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
os.makedirs(OUT, exist_ok=True)


def main():
    from PIL import Image

    from preview_views import object_frame, cam_with_up
    scene = get_scene()
    center, up, u1, u2, extent = object_frame(scene)

    gs = GPUScene(scene)                      # upload 1 lan
    frames = []
    times = []
    # warmup (JIT compile)
    def orbit_cam(ang_rad):
        eye = (center + SIGN * up * (HFRAC * extent)
               + (np.cos(ang_rad) * u1 + np.sin(ang_rad) * u2) * (RADIUS * extent))
        return cam_with_up(RES, RES, eye, center, -SIGN * up)

    render_gpu_v5(gs, orbit_cam(np.radians(AZ0)), bg=(0, 0, 0))

    for k in range(N_FRAMES):
        ang = np.radians(AZ0) + 2 * np.pi * k / N_FRAMES
        cam = orbit_cam(ang)
        t0 = time.perf_counter()
        img = render_gpu_v5(gs, cam, bg=(0, 0, 0))
        times.append(time.perf_counter() - t0)
        arr = (img.clip(0, 1) * 255).astype(np.uint8)
        if FLIP:
            arr = arr[::-1]
        frames.append(Image.fromarray(arr))
        if (k + 1) % 12 == 0:
            print(f"  frame {k+1}/{N_FRAMES} | E2E {times[-1]*1000:.1f} ms")

    t = np.array(times)
    print(f"\nE2E/frame @ {RES}x{RES}: median {np.median(t)*1000:.1f} ms "
          f"(p90 {np.percentile(t,90)*1000:.1f} ms) => {1/np.median(t):.1f} fps")

    from run_real_scene import SCENE
    gif = os.path.join(OUT, f"demo_orbit_{SCENE}.gif")
    frames[0].save(gif, save_all=True, append_images=frames[1:],
                   duration=int(1000 / GIF_FPS), loop=0, optimize=True)
    print(f"Saved {gif} ({os.path.getsize(gif)/1e6:.1f} MB, {N_FRAMES} frames, {GIF_FPS} fps playback)")

    # MP4 (khong bi nhay mau 256-palette nhu GIF) — uu tien dung cho seminar
    try:
        import imageio.v2 as iio
        mp4 = gif.replace(".gif", ".mp4")
        iio.mimsave(mp4, [np.asarray(f) for f in frames], fps=GIF_FPS,
                    codec="libx264", quality=8)
        print(f"Saved {mp4} ({os.path.getsize(mp4)/1e6:.1f} MB) — dung ban nay cho seminar")
    except Exception as e:
        print(f"MP4 skip ({e}) — dung GIF")


if __name__ == "__main__":
    main()
