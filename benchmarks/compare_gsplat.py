"""TRONG TAI: render cung canh + cung pose bang gsplat (Nerfstudio, da duoc kiem chung)
va bang renderer cua minh, dat canh nhau.

- gsplat CUNG ra suong  -> du lieu Voxel51 co van de -> doi nguon ply
- gsplat ra anh SACH    -> bug trong toan cua minh -> bisect tung stage

Chay tren Kaggle (sau `pip install gsplat`):  SCENE=truck ITER=30000 python compare_gsplat.py
"""
import io
import os
import numpy as np
import torch
from PIL import Image, ImageDraw

from run_real_scene import get_scene, SCENE
from gpu_v5 import GPUScene, render_gpu_v5
from gpu_v1 import psnr
from colmap_io import read_cameras_bin, read_images_bin, make_cam_from_pose
from render_vs_gt import get_db

RENDER_W = int(os.environ.get("RENDER_W", 576))
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
os.makedirs(OUT, exist_ok=True)


def render_gsplat(scene, cam):
    from gsplat import rasterization
    dev = "cuda"
    means = torch.tensor(scene["means"], device=dev)
    quats = torch.tensor(scene["quats"], device=dev)        # (w,x,y,z) - gsplat dung wxyz
    scales = torch.tensor(scene["scales"], device=dev)      # da exp
    opac = torch.tensor(scene["opacities"], device=dev)     # da sigmoid
    colors = torch.tensor(scene["colors"], device=dev)      # DC -> RGB truc tiep

    viewmat = torch.eye(4, device=dev)
    viewmat[:3, :3] = torch.tensor(cam["R"], device=dev)
    viewmat[:3, 3] = torch.tensor(cam["t"], device=dev)
    K = torch.tensor([[cam["fx"], 0, cam["cx"]],
                      [0, cam["fy"], cam["cy"]],
                      [0, 0, 1]], device=dev, dtype=torch.float32)

    out, alphas, _ = rasterization(
        means, quats, scales, opac, colors,
        viewmat[None], K[None], cam["W"], cam["H"],
        sh_degree=None, backgrounds=torch.zeros(1, 3, device=dev))
    return out[0].clamp(0, 1).cpu().numpy()


def main():
    z = get_db()
    base = f"tandt/{SCENE}"
    with z.open(f"{base}/sparse/0/cameras.bin") as f:
        cams = read_cameras_bin(io.BytesIO(f.read()))
    with z.open(f"{base}/sparse/0/images.bin") as f:
        imgs = read_images_bin(io.BytesIO(f.read()))

    scene = get_scene()
    gs = GPUScene(scene)

    meta = imgs[0]
    cam = make_cam_from_pose(meta, cams[meta["camera_id"]], RENDER_W)

    ours = render_gpu_v5(gs, cam, bg=(0, 0, 0))
    ref = render_gsplat(scene, cam)
    with z.open(f"{base}/images/{meta['name']}") as f:
        gt = np.asarray(Image.open(io.BytesIO(f.read())).convert("RGB")
                        .resize((cam["W"], cam["H"])), np.float32) / 255.0

    print(f"PSNR ours    vs gsplat : {psnr(ref, ours):6.2f} dB  (cao = minh khop renderer chuan)")
    print(f"PSNR gsplat  vs anh that: {psnr(gt, ref):6.2f} dB  (do chat luong MODEL)")
    print(f"PSNR ours    vs anh that: {psnr(gt, ours):6.2f} dB")

    W, H = cam["W"], cam["H"]
    panel = Image.new("RGB", (W * 3 + 8, H + 24), (25, 25, 25))
    for i, (arr, label) in enumerate([(gt, "ANH THAT"), (ref, "GSPLAT (chuan)"), (ours, "CUA MINH")]):
        panel.paste(Image.fromarray((arr * 255).astype(np.uint8)), (i * (W + 4), 24))
    d = ImageDraw.Draw(panel)
    d.text((4, 5), f"{meta['name']} | trai: ANH THAT | giua: GSPLAT | phai: RENDERER CUA MINH", fill=(255, 255, 0))
    path = os.path.join(OUT, f"arbiter_{SCENE}.png")
    panel.save(path)
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
