# Real-Time Tile-Based Rasterization for 3D Gaussian Splatting

CSC14116 — Applied Parallel Programming, Part 2 group project (Custom Topic).

**Team:** LTSS — Võ Hùng Khoa (22127202), Nguyễn Đăng Nhân (22127302), Chu Thuý Quỳnh (22127359)

**One line:** Tile-based 3DGS rasterizer viết từ đầu bằng Numba CUDA + CuPy — cảnh thật 741.883 Gaussian @800×800 render từ 38.3 s (CPU) xuống 39–42 ms end-to-end (~24 fps, ×930) trên Tesla T4 free-tier, PSNR 68.6 dB so với CPU reference.

## Quickstart (không cần GPU)

```bash
pip install -r requirements.txt
python src/cpu_baseline.py     # chạy end-to-end trên synthetic scene, in timing
pytest tests/                  # 6 correctness tests
```

Có GPU CUDA (hoặc trên Kaggle): mở `notebooks/kaggle_v1.ipynb` (self-contained, Run All) hoặc chạy `benchmarks/run_gpu_benchmark.py` / `benchmarks/run_real_scene.py` từ thư mục `src/` trong PYTHONPATH:

```bash
PYTHONPATH=src python benchmarks/run_gpu_benchmark.py     # synthetic, CPU vs V1–V4
PYTHONPATH=src python benchmarks/run_real_scene.py        # cảnh thật 742K Gaussian (tự tải 184 MB)
```

## Kết quả (Kaggle Tesla T4, cảnh thật Tanks & Temples `train`, 741.883 Gaussians, 800×800)

| Version | Kỹ thuật | E2E/frame |
|---------|----------|-----------|
| CPU baseline | NumPy f32, tuần tự theo depth | 38.3 s (đo thật) |
| V1 | naive: 1 thread/pixel quét toàn bộ Gaussian | ~19.6 s |
| V2 | tile binning 16×16 + shared memory | ~1.2 s |
| V3 | binning + sort trên GPU (CuPy) | ~0.85 s |
| V4 | chunked compositing (load balancing) + fp32 | ~0.81 s (rasterize 29 ms) |
| V5 | full-GPU pipeline, scene thường trú | **39–42 ms (~24 fps)** |

Đúng đắn: PSNR > 40 dB vs CPU reference ở mọi version (thực đo 68.3–68.6 dB cảnh thật, 144+ dB synthetic).

## Cấu trúc

```
src/        scene.py (synthetic + .ply loader + camera), cpu_baseline.py (chuẩn đúng/chuẩn thời gian),
            gpu_v1..v5.py (5 mức tối ưu — xem docs/DESIGN.md)
tests/      test_correctness.py — 6 tests, chạy không cần GPU
benchmarks/ run_gpu_benchmark.py (synthetic), run_real_scene.py (cảnh thật), measure_cpu_800.py
notebooks/  kaggle_v1.ipynb — notebook tự chứa, Run All trên Kaggle (GPU T4, Internet ON)
docs/       DESIGN.md — thiết kế từng bước cho từng version (sơ đồ khối, thread/block, bẫy đã gặp)
```

## Dataset

- Synthetic scene tự sinh (mặc định, không cần tải gì).
- Cảnh thật: `train` (Tanks & Temples) iteration_7000, ~184 MB — tự động tải từ
  [Voxel51/gaussian_splatting](https://huggingface.co/datasets/Voxel51/gaussian_splatting) khi chạy `run_real_scene.py`.
