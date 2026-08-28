# Real-Time Tile-Based Rasterization for 3D Gaussian Splatting

CSC14116 Applied Parallel Programming, đồ án Part 2, Custom Topic.

**Nhóm LTSS:** Võ Hùng Khoa (22127202), Chu Thúy Quỳnh (22127359), Nguyễn Đăng Nhân (22127302)

**Một dòng:** bộ rasterizer tile-based cho 3D Gaussian Splatting, viết từ đầu bằng Numba CUDA và CuPy, kéo thời gian render một khung của cảnh thật 1,07 triệu Gaussian từ 37,7 giây trên CPU một luồng xuống 35,9 ms trên Tesla T4 bản miễn phí, nhanh hơn 1051 lần và vẫn khớp ảnh CPU ở mức 100,8 dB.

## Bài toán

3D Gaussian Splatting mô tả một cảnh ba chiều bằng hàng triệu đốm Gauss mờ, mỗi đốm mang vị trí, hình dạng, hướng, độ đục và màu. Muốn dựng ảnh từ một góc máy bất kỳ thì phải chiếu từng đốm xuống mặt phẳng ảnh, sắp chúng theo độ sâu, rồi trộn màu theo đúng thứ tự gần tới xa cho từng điểm ảnh.

Bước trộn màu là chỗ khó: nó chiếm gần như toàn bộ thời gian của bản CPU, và nó không giao hoán, nên không thể dùng phép cộng nguyên tử hay rút gọn tự do như các bài toán song song thông thường. Đồ án xây bản CPU trước làm chuẩn đúng và mốc thời gian, rồi đưa dần từng khâu lên GPU theo nguyên tắc Partial GPU: đo để tìm khâu tốn nhất, chỉ sửa đúng khâu đó, đo lại, rồi lặp.

Toàn bộ kernel do nhóm tự viết. Bộ vẽ tham chiếu của INRIA và thư viện gsplat chỉ dùng để đối chiếu, không dùng làm mã khởi đầu.

## Kết quả

Cảnh `train` của bộ Tanks and Temples, mô hình 30.000 vòng, 1.070.296 đốm sau khi lọc, khung 800 x 445, pose `00151`. Đo trên Kaggle Tesla T4, lần chạy ngày 27/08/2026, commit `3526010`. Cả bảy phiên bản đo trong cùng một lần chạy nên so trực tiếp được với nhau.

| Phiên bản | Kỹ thuật chính | Trọn khung | Kernel | PSNR so CPU |
|---|---|---|---|---|
| CPU | NumPy float32, tuần tự theo độ sâu | 37,73 s | 36,86 s | chuẩn |
| V1 | một luồng một điểm ảnh, duyệt toàn bộ danh sách | 8,49 s | 7,34 s | 131,8 dB |
| V2 | chia ô 16 x 16 và bộ nhớ chung | 1,98 s | 197 ms | 131,8 dB |
| V3 | chia ô và sắp xếp trên GPU bằng CuPy | 1,32 s | 78 ms | 131,8 dB, trùng bit với V2 |
| V4 | chunked compositing để cân tải, kỷ luật float32 | 1,23 s | 46 ms | 105,6 dB |
| V5 | cảnh thường trú trên GPU, trọn dây chuyền trên GPU | 61 ms | 20 ms | 105,6 dB |
| V6 | gộp khâu chiếu vào một kernel | **35,9 ms**, khoảng 28 khung/giây | 18 ms | 100,8 dB |

Nạp cảnh lên GPU tốn 1,74 giây, làm một lần cho cả cảnh và không tính vào thời gian mỗi khung. Video quỹ đạo dựng bằng V6: 101 khung 576 x 320, trung vị 31,2 ms mỗi khung.

Ba tiêu chí đặt ra trong đề cương đều đạt: tăng tốc từ 750 lần trở lên, đạt 1051 lần; mỗi khung dưới 50 ms, đạt 35,9 ms; PSNR trên 40 dB, thấp nhất 100,8 dB.

Phân tích roofline thủ công cho thấy hai kernel nằm ở hai vùng khác nhau. Kernel chiếu có cường độ tính toán 1,4 phép trên mỗi byte nên nghẽn băng thông, đạt 49,5 GB/s tức 15 phần trăm đỉnh của T4. Kernel trộn màu nằm ở vùng nghẽn tốc độ tính và mới đạt 9 phần trăm trần của vùng đó. Sau V6, phần lớn nhất của mỗi khung là kernel trộn màu với 18,0 ms, tức 52 phần trăm.

Kaggle cấp máy khác nhau giữa các phiên nên số nhích vài phần trăm; các lần đo trước cho bản CPU 45,69 giây rồi 37,38 giây. Notebook báo cáo luôn in số của chính lần chạy hiện tại.

## Chạy thử, không cần GPU

```bash
pip install -r requirements.txt
python src/cpu_baseline.py     # render cảnh tổng hợp 13.000 đốm, in bảng thời gian
pytest tests/                  # 6 phép thử tính đúng đắn
```

## Chạy lại toàn bộ số đo

Cách gọn nhất là mở notebook báo cáo cuối kỳ `CSC14116_BaoCaoCuoiKy_Final.ipynb` trên Kaggle, bật Accelerator GPU T4 x2 và Internet, rồi Save and Run All. Notebook tự clone repo này, tự tải mô hình và ảnh gốc, và in mọi con số tại chỗ. Một lần chạy trọn mất khoảng 8 tới 12 phút.

Nếu có sẵn máy CUDA thì chạy trực tiếp các script đo:

```bash
PYTHONPATH=src python benchmarks/run_gpu_benchmark.py   # cảnh tổng hợp, CPU so V1 tới V4
PYTHONPATH=src python benchmarks/run_real_scene.py      # cảnh thật, tự tải 184 MB
PYTHONPATH=src python benchmarks/render_vs_gt.py        # render từ pose thật, so ảnh chụp
```

## Cấu trúc

```
src/          scene.py          sinh cảnh tổng hợp, đọc file .ply, dựng camera
              cpu_baseline.py   bản CPU, vừa là chuẩn đúng vừa là mốc thời gian
              gpu_v1..v6.py     sáu mức tối ưu, thiết kế từng bước xem docs/DESIGN.md
tests/        test_correctness.py   6 phép thử, chạy được trên máy không có GPU
benchmarks/   các script đo, script so với ảnh chụp thật, bộ đọc COLMAP
notebooks/    kaggle_v1.ipynb   notebook tự chứa, Run All trên Kaggle
docs/         DESIGN.md         sơ đồ khối, tổ chức luồng và khối, bẫy đã gặp của từng phiên bản
```

## Dữ liệu

- Cảnh tổng hợp tự sinh, dùng mặc định, không cần tải gì.
- Cảnh thật `train` của Tanks and Temples. Mô hình đã huấn luyện sẵn tải từ kho HuggingFace `camenduru/gaussian-splatting`. Ảnh chụp gốc và pose COLMAP lấy từ gói `tandt_db.zip` của INRIA.

## Ghi chú về hai cấu hình đo

Đồ án có hai cấu hình cảnh. Bảng kết quả ở trên là cấu hình chính thức, dùng cho cả ba buổi báo cáo và cho notebook cuối kỳ.

| Cấu hình | Mô hình | Số đốm | Khung | Dùng ở đâu |
|---|---|---|---|---|
| A | `train` iteration_7000 | 741.883 | 800 x 800 | các lần đo thí điểm tháng 6, số trong `docs/DESIGN.md` |
| B | `train` iteration_30000 | 1.070.296 | 800 x 445 | ba buổi báo cáo, notebook cuối kỳ, bảng kết quả ở trên |

Cấu hình B nặng hơn dù ít điểm ảnh hơn, vì chi phí của bài toán bị chi phối bởi số đốm chứ không phải số điểm ảnh, mà B có số đốm nhiều gấp khoảng 1,44 lần. Số của cấu hình A giữ nguyên trong `docs/DESIGN.md` để đối chiếu: bản CPU 38,3 giây, V5 khoảng 39 tới 42 ms, PSNR so CPU 68,3 tới 68,6 dB.

## Tài liệu tham khảo chính

- Kerbl và cộng sự, 3D Gaussian Splatting for Real-Time Radiance Field Rendering, SIGGRAPH 2023.
- Zwicker và cộng sự, EWA Splatting, IEEE TVCG 2002.
- Williams và cộng sự, Roofline: An Insightful Visual Performance Model, CACM 2009.
- Kirk và Hwu, Programming Massively Parallel Processors.
