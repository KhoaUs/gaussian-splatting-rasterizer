"""Kiem tra .ply (Voxel51) va COLMAP poses (INRIA tandt_db) co CUNG he toa do khong.

Nguyen ly: 3DGS train truc tiep trong he toa do COLMAP. Neu cung he:
  - cac diem dac cua ply chieu vao camera goc phai roi phan lon TRONG khung hinh, depth > 0
  - bbox cua ply phai trung voi bbox points3D.bin cua COLMAP
Neu lech -> Voxel51 da tu chay COLMAP rieng khi train -> can nguon ply khac (hoac align).

Chay tren Kaggle (sau khi da co ply + tandt_db.zip): SCENE=truck ITER=30000 python check_alignment.py
"""
import io
import os
import struct
import zipfile
import numpy as np

from run_real_scene import get_scene, SCENE
from colmap_io import read_cameras_bin, read_images_bin, make_cam_from_pose
from render_vs_gt import get_db


def read_points3d_bin(f):
    n = struct.unpack("<Q", f.read(8))[0]
    pts = np.empty((n, 3), np.float64)
    for i in range(n):
        struct.unpack("<Q", f.read(8))                  # point id
        pts[i] = struct.unpack("<3d", f.read(24))
        f.read(3)                                       # rgb
        f.read(8)                                       # error
        tl = struct.unpack("<Q", f.read(8))[0]
        f.seek(tl * 8, 1)                               # track
    return pts


def main():
    z = get_db()
    base = f"tandt/{SCENE}"
    with z.open(f"{base}/sparse/0/cameras.bin") as f:
        cams = read_cameras_bin(io.BytesIO(f.read()))
    with z.open(f"{base}/sparse/0/images.bin") as f:
        imgs = read_images_bin(io.BytesIO(f.read()))
    with z.open(f"{base}/sparse/0/points3D.bin") as f:
        p3d = read_points3d_bin(io.BytesIO(f.read()))

    scene = get_scene()
    op = scene["opacities"]
    dense = scene["means"][op > np.percentile(op, 60)]

    print(f"\n=== {SCENE}: bbox so sanh (p5..p95 tung truc) ===")
    for name, pts in [("COLMAP points3D", p3d), ("PLY dense means", dense)]:
        lo, hi = np.percentile(pts, 5, 0), np.percentile(pts, 95, 0)
        print(f"{name:18s} lo={np.round(lo,2)} hi={np.round(hi,2)}")

    print(f"\n=== chieu diem dac cua PLY vao 5 camera goc ===")
    sub = dense[np.random.default_rng(0).choice(len(dense), min(50000, len(dense)), replace=False)]
    for i in np.linspace(0, len(imgs) - 1, 5).astype(int):
        meta = imgs[i]
        cam = make_cam_from_pose(meta, cams[meta["camera_id"]], 1000)
        pc = sub @ cam["R"].T + cam["t"]
        infront = pc[:, 2] > 0.2
        x = cam["fx"] * pc[:, 0] / pc[:, 2] + cam["cx"]
        y = cam["fy"] * pc[:, 1] / pc[:, 2] + cam["cy"]
        inimg = infront & (x >= 0) & (x < cam["W"]) & (y >= 0) & (y < cam["H"])
        print(f"[{meta['name']}] truoc camera: {infront.mean()*100:5.1f}% | trong khung: {inimg.mean()*100:5.1f}% | "
              f"depth median: {np.median(pc[infront, 2]) if infront.any() else float('nan'):.2f}")

    print("\nDoc ket qua: cung he toa do => 'trong khung' ~40-90%, bbox hai nguon gan trung nhau.")
    print("Lech he => 'trong khung' rat thap hoac bbox khac han => can ply khac nguon / align.")


if __name__ == "__main__":
    main()
