"""Render LUOI goc nhin ung vien de CHON goc demo bang mat — phien ban 2.

Khac v1: KHONG orbit quanh truc y (toa do COLMAP cua canh khong gravity-aligned)
ma uoc luong he truc vat the tu du lieu:
  - Diem "vat the" = Gaussian dac (opacity cao, scale nho) — loai background blob
  - Tam = median cua diem vat the; PCA: truc phuong sai NHO nhat = phap tuyen mat dat ("up")
  - Orbit trong mat phang vuong goc voi "up", cao do doc theo "up" (thu CA HAI dau: sign +/-)

Chay: SCENE=truck python preview_views.py
Output: out/preview_<scene>.png — 12 o = 2 sign x 6 azimuth; moi o: trai FLIP=0, phai FLIP=1.
Chon o dep -> dat SIGN/AZ0/FLIP (va RADIUS/HFRAC neu can) cho demo_orbit.py.
"""
import os
import numpy as np
from PIL import Image, ImageDraw

from scene import look_at
from run_real_scene import get_scene, SCENE
from gpu_v5 import GPUScene, render_gpu_v5

RES = 320
RADIUS = float(os.environ.get("RADIUS", 1.6))   # x object extent
HFRAC = float(os.environ.get("HFRAC", 0.35))    # cao do doc truc up, x object extent
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
os.makedirs(OUT, exist_ok=True)


def object_frame(scene):
    """Tam + truc 'up' + kich thuoc cua CUM VAT THE (khong phai ca canh)."""
    op = scene["opacities"]
    sc = scene["scales"].max(1)
    sel = (op > np.percentile(op, 50)) & (sc < np.percentile(sc, 70))
    pts = scene["means"][sel].astype(np.float64)
    c = np.median(pts, 0)
    X = pts - c
    if len(X) > 100_000:
        X = X[np.random.default_rng(0).choice(len(X), 100_000, replace=False)]
    w, V = np.linalg.eigh(X.T @ X / len(X))
    up = V[:, 0]                       # truc phuong sai nho nhat ~ phap tuyen mat dat
    ext = float(2.0 * np.sqrt(w[2]))   # ~2 sigma theo truc lon nhat
    u1 = V[:, 2]
    u2 = np.cross(up, u1)
    return c, up, u1, u2, ext


def cam_with_up(W, H, eye, target, up_vec, fov_deg=60.0):
    R, t = look_at(eye, target, up=tuple(up_vec))
    fx = fy = 0.5 * W / np.tan(np.radians(fov_deg) / 2)
    return {"R": R, "t": t, "fx": fx, "fy": fy, "cx": W / 2, "cy": H / 2, "W": W, "H": H}


def main():
    scene = get_scene()
    c, up, u1, u2, ext = object_frame(scene)
    print(f"object extent ~{ext:.2f} | up axis = {np.round(up, 3)}")
    gs = GPUScene(scene)

    tiles = []
    for sign in (+1, -1):
        for az_deg in range(0, 360, 60):
            az = np.radians(az_deg)
            eye = c + sign * up * (HFRAC * ext) + (np.cos(az) * u1 + np.sin(az) * u2) * (RADIUS * ext)
            cam = cam_with_up(RES, RES, eye, c, -sign * up)
            img = render_gpu_v5(gs, cam, bg=(0, 0, 0))
            im = Image.fromarray((img.clip(0, 1) * 255).astype(np.uint8))
            pair = Image.new("RGB", (RES * 2 + 4, RES + 22), (30, 30, 30))
            pair.paste(im, (0, 22))
            pair.paste(im.transpose(Image.FLIP_TOP_BOTTOM), (RES + 4, 22))
            d = ImageDraw.Draw(pair)
            d.text((4, 4), f"SIGN={sign:+d} AZ0={az_deg} (R={RADIUS} H={HFRAC}) | trai FLIP=0, phai FLIP=1",
                   fill=(255, 255, 0))
            tiles.append(pair)

    cols, rows = 2, 6
    W, H = tiles[0].size
    sheet = Image.new("RGB", (cols * W + 6, rows * H + 5 * 6), (15, 15, 15))
    for i, t in enumerate(tiles):
        sheet.paste(t, ((i % cols) * (W + 6), (i // cols) * (H + 6)))
    path = os.path.join(OUT, f"preview_{SCENE}.png")
    sheet.save(path)
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
