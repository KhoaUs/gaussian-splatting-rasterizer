"""Correctness tests cho CPU baseline — chay duoc tren may KHONG co GPU.

Yeu cau de bai: pytest tests/ phai pass.
5 bat bien vat ly cua EWA projection + front-to-back alpha blending.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from scene import make_camera  # noqa: E402
from cpu_baseline import render, project_gaussians  # noqa: E402

W = H = 64


def _scene(means, colors, opacities, scale=0.3):
    n = len(means)
    return {
        "means": np.asarray(means, np.float32),
        "scales": np.full((n, 3), scale, np.float32),
        "quats": np.tile(np.array([1, 0, 0, 0], np.float32), (n, 1)),
        "opacities": np.asarray(opacities, np.float32),
        "colors": np.asarray(colors, np.float32),
    }


def test_center_projection():
    """Gaussian tai target cua camera phai chieu dung tam anh; pixel sang nhat o tam."""
    cam = make_camera(W, H, eye=(0, 0, 4), target=(0, 0, 0))
    s = _scene([[0, 0, 0]], [[1, 0, 0]], [0.9])
    proj = project_gaussians(s, cam)
    assert np.allclose(proj["means2d"][0], [W / 2, H / 2], atol=0.5)
    img = render(s, cam)
    peak = np.unravel_index(img[..., 0].argmax(), (H, W))
    assert abs(peak[0] - H // 2) <= 1 and abs(peak[1] - W // 2) <= 1


def test_occlusion_order():
    """Gaussian duc o GAN phai che Gaussian o XA — bat ke thu tu trong mang."""
    cam = make_camera(W, H, eye=(0, 0, 4), target=(0, 0, 0))
    near_red = [0, 0, 1.0]
    far_blue = [0, 0, -1.0]
    img_ab = render(_scene([near_red, far_blue], [[1, 0, 0], [0, 0, 1]], [0.99, 0.99]), cam)
    img_ba = render(_scene([far_blue, near_red], [[0, 0, 1], [1, 0, 0]], [0.99, 0.99]), cam)
    c = img_ab[H // 2, W // 2]
    assert c[0] > 0.9 and c[2] < 0.05, f"do phai che xanh: {c}"
    assert np.allclose(img_ab, img_ba, atol=1e-5), "ket qua phai bat bien voi thu tu mang (sort lo)"


def test_energy_conservation():
    """Alpha blend bao toan nang luong: anh trong [0,1] voi mau va nen <= 1."""
    cam = make_camera(W, H, eye=(0, 1.6, 4.5), target=(0, 0.4, 0))
    rng = np.random.default_rng(0)
    n = 500
    s = _scene(rng.normal(0, 1, (n, 3)), rng.uniform(0, 1, (n, 3)),
               rng.uniform(0.3, 0.99, n), scale=0.15)
    img = render(s, cam, bg=(1, 1, 1))
    assert img.max() <= 1.0 + 1e-4
    assert img.min() >= 0.0


def test_transparent_invisible():
    """Gaussian opacity ~0 khong de lai dau vet."""
    cam = make_camera(W, H, eye=(0, 0, 4), target=(0, 0, 0))
    img = render(_scene([[0, 0, 0]], [[1, 1, 1]], [1e-6]), cam, bg=(0, 0, 0))
    assert img.max() < 1e-3


def test_resolution_consistency():
    """Render 64 va 128 roi downsample phai gan nhau (phep chieu scale dung theo fx)."""
    s = _scene([[-0.5, 0, 0], [0.5, 0, 0]], [[1, 0, 0], [0, 0, 1]], [0.8, 0.8])
    img_lo = render(s, make_camera(64, 64, eye=(0, 0, 4), target=(0, 0, 0)))
    img_hi = render(s, make_camera(128, 128, eye=(0, 0, 4), target=(0, 0, 0)))
    ds = img_hi.reshape(64, 2, 64, 2, 3).mean((1, 3))
    assert np.abs(ds - img_lo).mean() < 0.02


def test_ply_loader_roundtrip():
    """Parser .ply (format INRIA) doc dung: means/scales(exp)/opacity(sigmoid)/quats chuan hoa."""
    import tempfile
    from scene import load_ply

    rng = np.random.default_rng(7)
    N = 500
    props = (["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2"]
             + [f"f_rest_{i}" for i in range(45)]
             + ["opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"])
    dt = np.dtype([(p, "<f4") for p in props])
    data = np.zeros(N, dt)
    for p in ["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "rot_0", "rot_1", "rot_2", "rot_3"]:
        data[p] = rng.normal(0, 1, N)
    data["opacity"] = rng.normal(0, 2, N)
    for p in ["scale_0", "scale_1", "scale_2"]:
        data[p] = rng.uniform(-4, -2.5, N)

    header = ("ply\nformat binary_little_endian 1.0\n"
              f"element vertex {N}\n"
              + "".join(f"property float {p}\n" for p in props)
              + "end_header\n").encode("ascii")
    with tempfile.NamedTemporaryFile(suffix=".ply", delete=False) as f:
        f.write(header)
        f.write(data.tobytes())
        path = f.name
    s = load_ply(path)
    os.unlink(path)
    assert len(s["means"]) == N
    assert np.allclose(s["means"][:, 0], data["x"])
    assert np.allclose(s["scales"][:, 1], np.exp(data["scale_1"]))
    assert np.allclose(s["opacities"], 1 / (1 + np.exp(-data["opacity"])), atol=1e-6)
    assert np.all(np.abs(np.linalg.norm(s["quats"], axis=1) - 1) < 1e-5)
    assert s["colors"].min() >= 0 and s["colors"].max() <= 1
