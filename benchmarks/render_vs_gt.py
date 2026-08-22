"""Demo 'chong quy chup': render tu DUNG pose cua anh chup that + video theo quy dao goc.

1. Tai tandt_db.zip chinh thuc cua INRIA (~650 MB, chua anh goc + COLMAP poses)
2. Side-by-side: anh chup that (trai) vs render cua minh (phai), CUNG pose & intrinsics
   -> out/gt_compare_<scene>.png (kem PSNR vs anh that - do CHAT LUONG MODEL, khong phai do renderer)
3. Video theo quy dao camera goc (luon nhin ra canh): out/demo_traj_<scene>.mp4

Chay tren Kaggle: SCENE=truck ITER=30000 python render_vs_gt.py
Env: RENDER_W (576), N_COMPARE (3), TRAJ_STEP (2: lay moi pose thu 2), TRAJ_W (480)
"""
import io
import os
import zipfile
import urllib.request
import numpy as np
from PIL import Image, ImageDraw

from run_real_scene import get_scene, SCENE
from gpu_v5 import GPUScene, render_gpu_v5
from gpu_v1 import psnr
from colmap_io import read_cameras_bin, read_images_bin, make_cam_from_pose

DB_URL = "https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/datasets/input/tandt_db.zip"
DB_PATH = "tandt_db.zip"
RENDER_W = int(os.environ.get("RENDER_W", 576))
N_COMPARE = int(os.environ.get("N_COMPARE", 3))
TRAJ_STEP = int(os.environ.get("TRAJ_STEP", 2))
TRAJ_W = int(os.environ.get("TRAJ_W", 480))
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
os.makedirs(OUT, exist_ok=True)


def get_db():
    if not os.path.exists(DB_PATH):
        print("Downloading tandt_db.zip (~650 MB)...")
        urllib.request.urlretrieve(DB_URL, DB_PATH)
        print("Done.")
    return zipfile.ZipFile(DB_PATH)


def main():
    assert SCENE in ("train", "truck"), "tandt_db chi co train/truck"
    z = get_db()
    base = f"tandt/{SCENE}"
    with z.open(f"{base}/sparse/0/cameras.bin") as f:
        cams = read_cameras_bin(io.BytesIO(f.read()))
    with z.open(f"{base}/sparse/0/images.bin") as f:
        imgs = read_images_bin(io.BytesIO(f.read()))
    print(f"{len(imgs)} poses | camera model: {list(cams.values())[0]['model']}")

    scene = get_scene()
    # DIAGNOSTIC: MAX_SIGMA>0 loai Gaussian co scale lon (nghi pham gay "suong" che man hinh).
    # Vi du MAX_SIGMA=1.0 - chi de chan doan/demo, KHONG dung cho so lieu benchmark.
    max_sigma = float(os.environ.get("MAX_SIGMA", 0))
    if max_sigma > 0:
        keep = scene["scales"].max(1) < max_sigma
        print(f"MAX_SIGMA={max_sigma}: giu {keep.sum()}/{len(keep)} Gaussian "
              f"({100*keep.mean():.1f}%) - da loai cac blob khong lo")
        scene = {k: v[keep] for k, v in scene.items()}
    gs = GPUScene(scene)

    # --- side-by-side voi anh that ---
    idxs = np.linspace(0, len(imgs) - 1, N_COMPARE).astype(int)
    panels = []
    for i in idxs:
        meta = imgs[i]
        cam = make_cam_from_pose(meta, cams[meta["camera_id"]], RENDER_W)
        img = render_gpu_v5(gs, cam, bg=(0, 0, 0))
        ours = Image.fromarray((img.clip(0, 1) * 255).astype(np.uint8))
        with z.open(f"{base}/images/{meta['name']}") as f:
            gt = Image.open(io.BytesIO(f.read())).convert("RGB").resize((cam["W"], cam["H"]))
        p = psnr(np.asarray(gt, np.float32) / 255.0, img)
        panel = Image.new("RGB", (cam["W"] * 2 + 4, cam["H"] + 24), (25, 25, 25))
        panel.paste(gt, (0, 24))
        panel.paste(ours, (cam["W"] + 4, 24))
        d = ImageDraw.Draw(panel)
        d.text((4, 5), f"{meta['name']} | TRAI: anh chup that | PHAI: render cua minh "
                       f"(cung pose) | PSNR vs anh that: {p:.1f} dB", fill=(255, 255, 0))
        panels.append(panel)
        print(f"  [{meta['name']}] PSNR render-vs-anh-that: {p:.2f} dB")

    W = max(p.size[0] for p in panels)
    sheet = Image.new("RGB", (W, sum(p.size[1] + 6 for p in panels)), (15, 15, 15))
    y = 0
    for p_ in panels:
        sheet.paste(p_, (0, y))
        y += p_.size[1] + 6
    path = os.path.join(OUT, f"gt_compare_{SCENE}.png")
    sheet.save(path)
    print(f"Saved {path}")

    # --- video theo quy dao camera goc ---
    frames = []
    sel = imgs[::TRAJ_STEP]
    print(f"Rendering trajectory: {len(sel)} frames @ {TRAJ_W}w ...")
    for k, meta in enumerate(sel):
        cam = make_cam_from_pose(meta, cams[meta["camera_id"]], TRAJ_W)
        img = render_gpu_v5(gs, cam, bg=(0, 0, 0))
        frames.append(Image.fromarray((img.clip(0, 1) * 255).astype(np.uint8)))
    try:
        import imageio.v2 as iio
        mp4 = os.path.join(OUT, f"demo_traj_{SCENE}.mp4")
        iio.mimsave(mp4, [np.asarray(f) for f in frames], fps=12, codec="libx264", quality=8)
        print(f"Saved {mp4} ({os.path.getsize(mp4)/1e6:.1f} MB) - quy dao quay phim goc, luon nhin ra canh")
    except Exception as e:
        gif = os.path.join(OUT, f"demo_traj_{SCENE}.gif")
        frames[0].save(gif, save_all=True, append_images=frames[1:], duration=83, loop=0)
        print(f"MP4 skip ({e}); saved {gif}")


if __name__ == "__main__":
    main()
