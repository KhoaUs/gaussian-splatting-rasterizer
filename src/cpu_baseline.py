"""CPU baseline cho tile-based rasterization cua 3D Gaussian Splatting.

Chay end-to-end: python src/cpu_baseline.py   (khong can GPU)

Pipeline (theo Kerbl et al. 2023, EWA splatting):
  1. project  : Gaussian 3D -> ellipse 2D (mean 2D, conic 2x2, depth, radius)
  2. sort     : sắp toàn cục theo depth tăng dần (gần -> xa)
  3. blend    : front-to-back alpha blending, C += T*alpha*color; T *= 1-alpha

Đây là baseline ĐÚNG nhưng CHẬM có chủ đích - mọi GPU version sẽ so PSNR
với ảnh của file này. Vectorize per-Gaussian (bbox) chứ không per-pixel-loop
để CPU chạy nổi; bottleneck vẫn là vòng lặp blend tuần tự qua N Gaussian.
"""
import time
import numpy as np

ALPHA_MIN = 1.0 / 255.0   # bỏ qua đóng góp quá mờ (giống code gốc INRIA)
ALPHA_MAX = 0.99          # chặn trên alpha (giống code gốc)
T_EPS = 1e-4              # pixel coi như bão hòa khi transmittance < ngưỡng


def quat_to_rotmat(q):
    """(N,4) quaternion (w,x,y,z) đã chuẩn hóa -> (N,3,3)."""
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    R = np.empty((q.shape[0], 3, 3), np.float32)
    R[:, 0, 0] = 1 - 2 * (y * y + z * z)
    R[:, 0, 1] = 2 * (x * y - w * z)
    R[:, 0, 2] = 2 * (x * z + w * y)
    R[:, 1, 0] = 2 * (x * y + w * z)
    R[:, 1, 1] = 1 - 2 * (x * x + z * z)
    R[:, 1, 2] = 2 * (y * z - w * x)
    R[:, 2, 0] = 2 * (x * z - w * y)
    R[:, 2, 1] = 2 * (y * z + w * x)
    R[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def compute_cov3d(scales, quats):
    """Sigma = R S S^T R^T, (N,3,3)."""
    Rq = quat_to_rotmat(quats)
    M = Rq * scales[:, None, :]          # R @ diag(s)
    return M @ M.transpose(0, 2, 1)


def project_gaussians(scene, cam, near=0.2):
    """EWA projection. Trả về dict means2d, conics(N,3: A,B,C), depths, radii, mask."""
    R, t = cam["R"], cam["t"]
    fx, fy, cx, cy = cam["fx"], cam["fy"], cam["cx"], cam["cy"]
    W, H = cam["W"], cam["H"]

    p_cam = scene["means"] @ R.T + t                      # (N,3)
    tx, ty, tz = p_cam[:, 0], p_cam[:, 1], p_cam[:, 2]
    in_front = tz > near

    means2d = np.stack([fx * tx / tz + cx, fy * ty / tz + cy], 1)

    # Jacobian phép chiếu phối cảnh tại điểm tâm (2x3 mỗi Gaussian)
    N = p_cam.shape[0]
    J = np.zeros((N, 2, 3), np.float32)
    J[:, 0, 0] = fx / tz
    J[:, 0, 2] = -fx * tx / tz ** 2
    J[:, 1, 1] = fy / tz
    J[:, 1, 2] = -fy * ty / tz ** 2

    cov3d = compute_cov3d(scene["scales"], scene["quats"])
    JW = J @ R[None]                                       # (N,2,3)
    cov2d = JW @ cov3d @ JW.transpose(0, 2, 1)             # (N,2,2)
    cov2d[:, 0, 0] += 0.3                                  # low-pass filter (paper)
    cov2d[:, 1, 1] += 0.3

    det = cov2d[:, 0, 0] * cov2d[:, 1, 1] - cov2d[:, 0, 1] ** 2
    valid = in_front & (det > 0)
    det_safe = np.where(det > 0, det, 1.0)
    # conic = inverse covariance: [A, B, C] với dạng A*dx^2 + 2B*dx*dy + C*dy^2
    conics = np.stack([cov2d[:, 1, 1] / det_safe,
                       -cov2d[:, 0, 1] / det_safe,
                       cov2d[:, 0, 0] / det_safe], 1)

    # bán kính ảnh hưởng = 3 sigma theo trị riêng lớn nhất
    mid = 0.5 * (cov2d[:, 0, 0] + cov2d[:, 1, 1])
    lam1 = mid + np.sqrt(np.maximum(mid ** 2 - det_safe, 0.01))
    radii = np.ceil(3.0 * np.sqrt(lam1))

    # cull Gaussian nằm hẳn ngoài màn hình
    on_screen = ((means2d[:, 0] + radii > 0) & (means2d[:, 0] - radii < W) &
                 (means2d[:, 1] + radii > 0) & (means2d[:, 1] - radii < H))
    return {"means2d": means2d.astype(np.float32), "conics": conics.astype(np.float32),
            "depths": tz.astype(np.float32), "radii": radii.astype(np.float32),
            "mask": valid & on_screen}


def rasterize(proj, colors, opacities, cam, bg=(0.0, 0.0, 0.0)):
    """Front-to-back alpha blend, tuần tự theo depth. Trả về ảnh (H,W,3) float32."""
    W, H = cam["W"], cam["H"]
    m = proj["mask"]
    means2d, conics = proj["means2d"][m], proj["conics"][m]
    depths, radii = proj["depths"][m], proj["radii"][m]
    colors, opacities = colors[m], opacities[m]

    order = np.argsort(depths, kind="stable")              # gần -> xa
    C = np.zeros((H, W, 3), np.float32)
    T = np.ones((H, W), np.float32)                        # transmittance

    for i in order:
        mx, my = means2d[i]
        r = radii[i]
        x0, x1 = max(int(mx - r), 0), min(int(mx + r) + 1, W)
        y0, y1 = max(int(my - r), 0), min(int(my + r) + 1, H)
        if x0 >= x1 or y0 >= y1:
            continue
        Tsub = T[y0:y1, x0:x1]
        live = Tsub > T_EPS                                # early-stop per pixel
        if not live.any():
            continue
        xs = np.arange(x0, x1, dtype=np.float32) - mx
        ys = np.arange(y0, y1, dtype=np.float32) - my
        dx, dy = np.meshgrid(xs, ys)
        A, B, Cc = conics[i]
        power = -0.5 * (A * dx * dx + Cc * dy * dy) - B * dx * dy
        alpha = np.minimum(opacities[i] * np.exp(np.minimum(power, 0)), ALPHA_MAX)
        alpha = np.where((alpha >= ALPHA_MIN) & live, alpha, 0.0)
        w = Tsub * alpha
        C[y0:y1, x0:x1] += w[..., None] * colors[i]
        T[y0:y1, x0:x1] = Tsub * (1.0 - alpha)

    C += T[..., None] * np.asarray(bg, np.float32)         # nền cho phần còn trong suốt
    return C


def render(scene, cam, bg=(0, 0, 0), timings=None):
    t0 = time.perf_counter()
    proj = project_gaussians(scene, cam)
    t1 = time.perf_counter()
    img = rasterize(proj, scene["colors"], scene["opacities"], cam, bg)
    t2 = time.perf_counter()
    if timings is not None:
        timings["project"] = t1 - t0
        timings["rasterize"] = t2 - t1
        timings["n_drawn"] = int(proj["mask"].sum())
    return img


if __name__ == "__main__":
    # Chay end-to-end KHONG can GPU (yeu cau de bai: python src/cpu_baseline.py)
    # Mac dinh: synthetic scene 13K Gaussian, 3 goc nhin, 256x256.
    # Tuy chon: python src/cpu_baseline.py path/to/scene.ply  (canh .ply that, cham hon nhieu)
    import os
    import sys

    from scene import make_synthetic_scene, make_camera, load_ply

    if len(sys.argv) > 1:
        scn = load_ply(sys.argv[1])
        print(f"Loaded {len(scn['means'])} Gaussians from {sys.argv[1]}")
    else:
        scn = make_synthetic_scene()
        print(f"Synthetic scene: {len(scn['means'])} Gaussians")

    W = H = 256
    views = {
        "front": dict(eye=(0, 1.6, 4.5), target=(0, 0.4, 0)),
        "left45": dict(eye=(-3.2, 2.0, 3.2), target=(0, 0.4, 0)),
        "top": dict(eye=(0, 5.0, 0.8), target=(0, 0.0, 0)),
    }
    outdir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "out")
    os.makedirs(outdir, exist_ok=True)

    for vname, v in views.items():
        cam = make_camera(W, H, **v)
        tm = {}
        t0 = time.perf_counter()
        img = render(scn, cam, bg=(0.05, 0.05, 0.08), timings=tm)
        total = time.perf_counter() - t0
        print(f"[{vname:6s}] total {total*1000:8.1f} ms | project {tm['project']*1000:6.1f} ms | "
              f"rasterize {tm['rasterize']*1000:8.1f} ms ({tm['rasterize']/total*100:.0f}%) | "
              f"drawn {tm['n_drawn']}")
        try:
            from PIL import Image
            Image.fromarray((img.clip(0, 1) * 255).astype(np.uint8)).save(
                os.path.join(outdir, f"cpu_{vname}_{W}x{H}.png"))
        except ImportError:
            pass
    print("\nOK: CPU baseline ran end-to-end (no GPU required). Images in out/ if Pillow installed.")
