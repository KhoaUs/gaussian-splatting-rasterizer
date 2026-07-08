"""Parser toi gian cho COLMAP binary model (cameras.bin + images.bin).

Du lieu: tandt_db.zip chinh thuc cua INRIA — chua anh chup goc + poses COLMAP
cho 2 canh Tanks&Temples (train, truck). Pose nay la pose DUNG cua tung anh that,
nen render tu pose nay phai ra anh trung voi anh chup (trong gioi han chat luong model).

Quy uoc COLMAP == quy uoc renderer cua minh: x_cam = R @ X_world + t;
camera +x phai, +y xuong, +z nhin toi. Khong can chuyen doi gi them.
"""
import struct
import numpy as np

# model_id -> (ten, so params)
CAMERA_MODELS = {0: ("SIMPLE_PINHOLE", 3), 1: ("PINHOLE", 4), 2: ("SIMPLE_RADIAL", 4),
                 3: ("RADIAL", 5), 4: ("OPENCV", 8)}


def qvec2rotmat(q):
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]], np.float32)


def read_cameras_bin(f):
    """-> {camera_id: dict(model, width, height, fx, fy, cx, cy)}"""
    cams = {}
    n = struct.unpack("<Q", f.read(8))[0]
    for _ in range(n):
        cam_id, model_id = struct.unpack("<ii", f.read(8))
        width, height = struct.unpack("<QQ", f.read(16))
        name, np_ = CAMERA_MODELS[model_id]
        params = struct.unpack(f"<{np_}d", f.read(8 * np_))
        if name == "PINHOLE":
            fx, fy, cx, cy = params
        elif name in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL"):  # bo qua distortion k (nho)
            fx = fy = params[0]
            cx, cy = params[1], params[2]
        elif name in ("RADIAL", "OPENCV"):
            fx = params[0]
            fy = params[1] if name == "OPENCV" else params[0]
            cx, cy = (params[2], params[3]) if name == "OPENCV" else (params[1], params[2])
        cams[cam_id] = dict(model=name, width=int(width), height=int(height),
                            fx=float(fx), fy=float(fy), cx=float(cx), cy=float(cy))
    return cams


def read_images_bin(f):
    """-> list[dict(name, R(3,3) world->cam, t(3,), camera_id)] (bo qua points2D)."""
    out = []
    n = struct.unpack("<Q", f.read(8))[0]
    for _ in range(n):
        struct.unpack("<i", f.read(4))                 # image_id
        q = struct.unpack("<4d", f.read(32))
        t = struct.unpack("<3d", f.read(24))
        cam_id = struct.unpack("<i", f.read(4))[0]
        name = b""
        while True:
            c = f.read(1)
            if c == b"\x00":
                break
            name += c
        n2d = struct.unpack("<Q", f.read(8))[0]
        f.seek(n2d * 24, 1)                            # skip points2D (x,y float64 + id int64)
        out.append(dict(name=name.decode("utf-8"), R=qvec2rotmat(q),
                        t=np.asarray(t, np.float32), camera_id=cam_id))
    out.sort(key=lambda d: d["name"])                  # thu tu chup ~ thu tu ten
    return out


def make_cam_from_pose(img_meta, cam_meta, render_w):
    """Pose COLMAP + intrinsics -> dict camera cua renderer, scale ve render_w."""
    s = render_w / cam_meta["width"]
    W = int(round(cam_meta["width"] * s))
    H = int(round(cam_meta["height"] * s))
    return {"R": img_meta["R"], "t": img_meta["t"],
            "fx": cam_meta["fx"] * s, "fy": cam_meta["fy"] * s,
            "cx": cam_meta["cx"] * s, "cy": cam_meta["cy"] * s, "W": W, "H": H}
