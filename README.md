# Real-Time Tile-Based Rasterization for 3D Gaussian Splatting

CSC14116 - Applied Parallel Programming, Part 2 group project (Custom Topic).

**Team:** LTSS - Võ Hùng Khoa (22127202), Chu Thúy Quỳnh (22127359), Nguyễn Đăng Nhân (22127302)

**One line:** Tile-based 3DGS rasterizer viết từ đầu bằng Numba CUDA + CuPy - trên cảnh thật 1,07 triệu Gaussian, thời gian render một khung giảm từ 37,7 s (CPU 1 luồng) xuống 35,9 ms (V6, full-GPU pipeline + fused projection kernel) trên Tesla T4 free-tier, tức nhanh hơn 1051 lần, PSNR so với CPU reference thấp nhất 100,8 dB.

> **Điều kiện đo - đọc trước khi đối chiếu số.** Đồ án có hai cấu hình đo. Mọi con số trong cùng một bảng luôn thuộc cùng một cấu hình.
>
> | Cấu hình | Mô hình | Số đốm | Khung | Dùng ở đâu |
> |---|---|---|---|---|
> | A, thí điểm | `train` iteration_7000 | 741.883 | 800 nhân 800 | Các lần đo tháng 6, tài liệu thiết kế và nhật ký |
> | B, chính thức | `train` iteration_30000 | 1.070.296 | 800 nhân 445 | Ba buổi báo cáo và notebook cuối kỳ |
>
> Cấu hình B nặng hơn dù ít điểm ảnh hơn, vì số đốm nhiều gấp khoảng 1,44 lần và mô hình dày hơn. Nguồn số chính thức là notebook `CSC14116_BaoCaoCuoiKy_Final.ipynb`, chạy lại toàn bộ số đo của cả sáu phiên bản trong một lần chạy duy nhất trên cấu hình B.

## Quickstart (không cần GPU)

```bash
pip install -r requirements.txt
python src/cpu_baseline.py     # chạy end-to-end trên synthetic scene, in timing
pytest tests/                  # 6 correctness tests
```

Có GPU CUDA (hoặc trên Kaggle): mở `notebooks/kaggle_v1.ipynb` (self-contained, Run All) hoặc chạy `benchmarks/run_gpu_benchmark.py` / `benchmarks/run_real_scene.py` từ thư mục `src/` trong PYTHONPATH:

```bash
PYTHONPATH=src python benchmarks/run_gpu_benchmark.py     # synthetic, CPU vs V1-V4
PYTHONPATH=src python benchmarks/run_real_scene.py        # cảnh thật 742K Gaussian (tự tải 184 MB)
```

## Kết quả - cấu hình A (Kaggle Tesla T4, `train` iteration_7000, 741.883 Gaussian, 800×800)

| Version | Kỹ thuật | E2E/frame |
|---------|----------|-----------|
| CPU baseline | NumPy f32, tuần tự theo depth | 38.3 s (đo thật) |
| V1 | naive: 1 thread/pixel quét toàn bộ Gaussian | ~19.6 s |
| V2 | tile binning 16×16 + shared memory | ~1.2 s |
| V3 | binning + sort trên GPU (CuPy) | ~0.9 s |
| V4 | chunked compositing (load balancing) + fp32 | ~0.81 s (rasterize 29 ms) |
| V5 | full-GPU pipeline, scene thường trú | **39-42 ms (~24 fps)** |

Đúng đắn: PSNR > 40 dB vs CPU reference ở mọi version (thực đo 68.3-68.6 dB cảnh thật, 144+ dB synthetic).

## Kết quả - cấu hình B (Kaggle Tesla T4, `train` iteration_30000, 1.070.296 Gaussian, 800×445, pose `00151`)

Đây là cấu hình dùng cho ba buổi báo cáo và cho notebook cuối kỳ. Số dưới đây lấy từ **lần chạy 27/08/2026 trên Kaggle GPU T4 x2** (trọn lần chạy 207,8 s, Successfully ran, commit `3526010`). Cả bảy phiên bản đo trong cùng một lần chạy.

| Version | E2E/frame | Kernel | PSNR vs CPU |
|---------|-----------|--------|-------------|
| CPU baseline | 37,73 s | 36,86 s | (chuẩn) |
| V1 | 8,49 s | 7,34 s | 131,8 dB |
| V2 | 1,98 s | 197 ms | 131,8 dB |
| V3 | 1,32 s | 78 ms | 131,8 dB (bit-exact vs V2, PSNR vs V2 = inf) |
| V4 | 1,23 s | 46 ms | 105,6 dB |
| V5 | 61 ms | 20 ms | 105,6 dB |
| V6 | **35,9 ms** (~28 fps) | 18 ms | 100,8 dB |

Scene upload lên GPU (một lần, không tính vào mỗi khung): 1,74 s. Demo orbit bằng V6: 101 frame 576x320, median 31,2 ms (~32 fps).

**Mục tiêu trong đề cương đã đạt cả ba tiêu chí:** tăng tốc >= 750 lần (đạt **1051 lần**), E2E < 50 ms (đạt **35,9 ms**), PSNR > 40 dB (thấp nhất **100,8 dB**).

Roofline thủ công: kernel chiếu đạt 49,5 GB/s tức 15% băng thông đỉnh, nằm ở vùng nghẽn băng thông; kernel trộn màu có cường độ tính toán cao nên nằm ở vùng nghẽn tốc độ tính và mới đạt 9% trần của vùng đó. Sau V6, phần lớn nhất của mỗi khung là kernel trộn màu với 18,0 ms, tức 52% thời gian.

Số của Kaggle nhích vài phần trăm giữa các lần chạy vì mỗi phiên được cấp một máy khác nhau (các lần đo trước cho CPU 45,69 s rồi 37,38 s). Notebook cuối kỳ luôn in số của chính lần chạy hiện tại.

## Cấu trúc

```
src/        scene.py (synthetic + .ply loader + camera), cpu_baseline.py (chuẩn đúng/chuẩn thời gian),
            gpu_v1..v6.py (6 mức tối ưu - xem docs/DESIGN.md)
tests/      test_correctness.py - 6 tests, chạy không cần GPU
benchmarks/ run_gpu_benchmark.py (synthetic), run_real_scene.py (cảnh thật), measure_cpu_800.py
notebooks/  kaggle_v1.ipynb - notebook tự chứa, Run All trên Kaggle (GPU T4, Internet ON)
            (notebook báo cáo cuối kỳ CSC14116_BaoCaoCuoiKy_Final.ipynb nằm ở thư mục đồ án)
docs/       DESIGN.md - thiết kế từng bước cho từng version (sơ đồ khối, thread/block, bẫy đã gặp)
```

## Dataset

- Synthetic scene tự sinh (mặc định, không cần tải gì).
- Cảnh thật: `train` (Tanks & Temples) iteration_7000, ~184 MB - tự động tải từ
  [Voxel51/gaussian_splatting](https://huggingface.co/datasets/Voxel51/gaussian_splatting) khi chạy `run_real_scene.py`.
