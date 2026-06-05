"""Synthetic scene generator + .ply loader cho 3D Gaussian Splatting.

Scene = dict các mảng NumPy:
  means     (N,3) float32 — vị trí tâm Gaussian (world space)
  scales    (N,3) float32 — bán trục ellipsoid (đơn vị world)
  quats     (N,4) float32 — quaternion (w,x,y,z), đã chuẩn hóa
  opacities (N,)  float32 — độ đục [0,1]
  colors    (N,3) float32 — màu RGB [0,1] (SH bậc 0; view-dependent SH để dành V2+)
"""
import numpy as np


def make_synthetic_scene(n_per_cluster=3000, n_ground=4000, seed=42):
    """3 cụm Gaussian màu R/G/B + mặt sàn xám. Ground truth hình học rõ ràng
    để debug phép chiếu EWA: cụm đỏ trái, xanh lá giữa-sau, xanh dương phải."""
    rng = np.random.default_rng(seed)
    parts = []

    cluster_defs = [
        (np.array([-1.5, 0.5, 0.0]), np.array([1.0, 0.15, 0.15])),  # đỏ
        (np.array([0.0, 0.7, -1.0]), np.array([0.15, 1.0, 0.15])),  # xanh lá
        (np.array([1.5, 0.5, 0.0]), np.array([0.2, 0.4, 1.0])),     # xanh dương
    ]
    for center, color in cluster_defs:
        means = center + rng.normal(0, 0.35, (n_per_cluster, 3)).astype(np.float32)
        scales = rng.uniform(0.02, 0.06, (n_per_cluster, 3)).astype(np.float32)
        quats = rng.normal(0, 1, (n_per_cluster, 4)).astype(np.float32)
        quats /= np.linalg.norm(quats, axis=1, keepdims=True)
        opac = rng.uniform(0.4, 0.9, n_per_cluster).astype(np.float32)
        cols = (color + rng.normal(0, 0.05, (n_per_cluster, 3))).clip(0, 1).astype(np.float32)
        parts.append((means, scales, quats, opac, cols))

    # mặt sàn y=0: Gaussian dẹt (scale y nhỏ) màu xám
    gx = rng.uniform(-3, 3, n_ground)
    gz = rng.uniform(-3, 3, n_ground)
    g_means = np.stack([gx, np.zeros(n_ground), gz], 1).astype(np.float32)
    g_scales = np.stack([rng.uniform(0.05, 0.12, n_ground),
                         np.full(n_ground, 0.01),
                         rng.uniform(0.05, 0.12, n_ground)], 1).astype(np.float32)
    g_quats = np.tile(np.array([1, 0, 0, 0], np.float32), (n_ground, 1))
    g_opac = rng.uniform(0.5, 0.8, n_ground).astype(np.float32)
    shade = rng.uniform(0.35, 0.55, n_ground).astype(np.float32)
    g_cols = np.stack([shade] * 3, 1)
    parts.append((g_means, g_scales, g_quats, g_opac, g_cols))

    keys = ["means", "scales", "quats", "opacities", "colors"]
    return {k: np.concatenate([p[i] for p in parts]) for i, k in enumerate(keys)}


def load_ply(path):
    """Load file .ply chuẩn INRIA gaussian-splatting — parser thuần NumPy
    (binary_little_endian, mọi property đều float32). Lấy SH bậc 0 làm màu."""
    with open(path, "rb") as f:
        props = []
        n = 0
        while True:
            line = f.readline().decode("ascii", "ignore").strip()
            if line.startswith("element vertex"):
                n = int(line.split()[-1])
            elif line.startswith("property"):
                props.append(line.split()[-1])
            elif line == "end_header":
                break
        dt = np.dtype([(p, "<f4") for p in props])
        data = np.frombuffer(f.read(n * dt.itemsize), dtype=dt, count=n)

    SH_C0 = 0.28209479177387814
    g = lambda *names: np.stack([data[nm] for nm in names], 1).astype(np.float32)
    means = g("x", "y", "z")
    scales = np.exp(g("scale_0", "scale_1", "scale_2"))
    quats = g("rot_0", "rot_1", "rot_2", "rot_3")
    quats /= np.linalg.norm(quats, axis=1, keepdims=True)
    opacities = (1 / (1 + np.exp(-data["opacity"].astype(np.float32))))
    colors = (0.5 + SH_C0 * g("f_dc_0", "f_dc_1", "f_dc_2")).clip(0, 1)
    return {"means": means, "scales": scales, "quats": quats,
            "opacities": opacities.astype(np.float32), "colors": colors.astype(np.float32)}


def look_at(eye, target, up=(0, 1, 0)):
    """Trả về R (3,3) world→camera và t (3,) sao cho x_cam = R @ x_world + t.
    Quy ước camera: +x phải, +y xuống, +z nhìn tới (depth dương)."""
    eye = np.asarray(eye, np.float64)
    fwd = np.asarray(target, np.float64) - eye
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, np.asarray(up, np.float64))
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    R = np.stack([right, down, fwd], 0)
    return R.astype(np.float32), (-R @ eye).astype(np.float32)


def make_camera(W, H, fov_deg=60.0, eye=(0, 1.6, 4.5), target=(0, 0.4, 0)):
    R, t = look_at(eye, target)
    fx = fy = 0.5 * W / np.tan(np.radians(fov_deg) / 2)
    return {"R": R, "t": t, "fx": fx, "fy": fy,
            "cx": W / 2, "cy": H / 2, "W": W, "H": H}
