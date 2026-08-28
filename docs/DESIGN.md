# DESIGN - Tile-Based Rasterizer cho 3D Gaussian Splatting (V1→V5)

> Tài liệu thiết kế từng bước cho từng version, đọc được mà không cần lội code.
> Mỗi mục: sơ đồ khối → tổ chức thread/block → bộ nhớ → quyết định & lý do → bẫy đã gặp → số liệu.
> Số liệu trong tài liệu này: **cấu hình A** - Kaggle Tesla T4, cảnh thật Tanks&Temples `train` iteration_7000, 741.883 Gaussian, 800×800, median 5 lần.

> **Điều kiện đo - đọc trước khi đối chiếu số.** Đồ án có hai cấu hình đo. Mọi con số trong cùng một bảng luôn thuộc cùng một cấu hình.
>
> | Cấu hình | Mô hình | Số đốm | Khung | Dùng ở đâu |
> |---|---|---|---|---|
> | A, thí điểm | `train` iteration_7000 | 741.883 | 800 nhân 800 | Các lần đo tháng 6, tài liệu thiết kế và nhật ký |
> | B, chính thức | `train` iteration_30000 | 1.070.296 | 800 nhân 445 | Ba buổi báo cáo và notebook cuối kỳ |
>
> Cấu hình B nặng hơn dù ít điểm ảnh hơn, vì số đốm nhiều gấp khoảng 1,44 lần và mô hình dày hơn. Nguồn số chính thức là notebook `CSC14116_BaoCaoCuoiKy_Final.ipynb`, chạy lại toàn bộ số đo của cả sáu phiên bản trong một lần chạy duy nhất trên cấu hình B.

## 0. Pipeline tổng quan & cấu trúc dữ liệu

```
  scene (.ply hoặc synthetic)          camera (R, t, fx, fy, cx, cy)
        │                                   │
        ▼                                   ▼
  ┌─────────────┐   ┌─────────┐   ┌──────────┐   ┌──────────────────┐
  │ 1. PROJECT  │ → │ 2. BIN  │ → │ 3. SORT  │ → │ 4. BLEND (raster)│ → ảnh RGB
  └─────────────┘   └─────────┘   └──────────┘   └──────────────────┘
   mỗi Gaussian:     gán Gaussian   sắp theo       mỗi pixel, đúng thứ tự:
   3D → ellipse 2D   vào tile 16×16  depth tăng     C += T·α·c ; T *= 1−α
   (EWA splatting)   mà bbox chạm    (gần→xa)       dừng sớm khi T < 1e-4
```

**Scene** = 5 mảng NumPy float32: `means (N,3)`, `scales (N,3)`, `quats (N,4)`, `opacities (N,)`, `colors (N,3)` (màu SH bậc 0).

**Sau PROJECT, mỗi Gaussian còn:** `means2d (N,2)` tâm trên màn hình; `conics (N,3)` = nghịch đảo covariance 2D (A,B,C) để tính α; `depths (N,)`; `radii (N,)` bán kính ảnh hưởng 3σ.

**Toán PROJECT (EWA):** Σ3D = R_q·S·Sᵀ·R_qᵀ → Σ2D = J·W·Σ3D·Wᵀ·Jᵀ (J = Jacobian phối cảnh 2×3, W = rotation camera) → +0.3 vào diagonal (low-pass, bắt buộc - không có thì Gaussian nhỏ hơn 1px bị alias) → conic = Σ2D⁻¹, radius = 3·√λmax.

**Vì sao BLEND khó song song:** phải đúng thứ tự depth từng pixel → không dùng atomic/reduction tự do được. Đây là điểm khác biệt với các bài map-reduce.

**Bất biến đúng đắn xuyên suốt:** ngưỡng α ∈ [1/255, 0.99], early-stop khi T < 1e-4, bbox int-truncation - MỌI version dùng y hệt nhau để so PSNR được với CPU baseline.

## CPU baseline (`cpu_baseline.py`) - chuẩn đúng & chuẩn thời gian

- Thuật toán y như trên, thuần NumPy f32, tuần tự theo depth, vectorize theo bbox từng Gaussian (để CPU chạy nổi; vẫn là chuẩn so sánh vì đúng thứ tự tuyệt đối).
- 5 sanity tests (`test_baseline.py`): chiếu tâm, che khuất đúng thứ tự + bất biến thứ tự mảng, bảo toàn năng lượng, opacity~0 vô hình, nhất quán 2 độ phân giải.
- **Số liệu:** 26.1 s @256², **38.3 s @800² (đo thật)** trên cảnh thật; profile: 97-100% nằm ở stage 4 → đây là GPU target (Partial GPU Principle).

## V1 - Naive port (`gpu_v1.py`)

```
grid 2D phủ ảnh, block 16×16          global memory
┌────────────────────────┐    ┌────────────────────────────┐
│ 1 thread = 1 pixel     │ ←──│ TOÀN BỘ N Gaussian đã sort │
│ loop i = 0..N-1:       │    │ (means2d, conics, colors,  │
│   bbox check → blend   │    │  opacities, radii)         │
└────────────────────────┘    └────────────────────────────┘
```

- **Thread org:** 1 thread/pixel; mỗi thread tự duyệt cả danh sách Gaussian (đã sort depth trên CPU), tự early-stop khi T < 1e-4.
- **Quyết định:** blend math khớp *bit-logic* với CPU (cùng ngưỡng, cùng int-truncation bbox) → PSNR đo được sự khác biệt thuần do song song hóa, không do toán.
- **Kết quả:** PSNR 145 dB (synthetic) / 68.6 dB (cảnh thật) - đúng. Nhưng 800² cảnh thật mất **18.8-19.1 s**: mỗi pixel duyệt 741K Gaussian dù ~98% bị bbox loại. Đây là cái giá của naive - và là baseline GPU để các version sau so.
- **Bẫy:** Numba bản mới trả `device.name` là `str` (không phải `bytes`) - code phải handle cả hai.

## V2 - Tile binning + shared memory (`gpu_v2.py`) - TỐI ƯU BỘ NHỚ

```
CPU: binning                     GPU: 1 block = 1 tile 16×16 (256 thread = 256 pixel)
┌──────────────────────┐         ┌───────────────────────────────────────┐
│ nhân bản Gaussian vào│         │ loop batch 256 Gaussian của tile:     │
│ mọi tile bbox chạm   │  ──H2D──▶│  mỗi thread NẠP 1 Gaussian → shared  │
│ stable sort theo tile│         │  __syncthreads()                      │
│ (giữ depth trong tile)│        │  mỗi thread BLEND cả batch từ shared  │
│ ranges[tile]=[start,end)│      │  __syncthreads()                      │
└──────────────────────┘         └───────────────────────────────────────┘
```

- **Binning (CPU NumPy vectorized):** đếm số tile mỗi Gaussian chạm → `np.repeat` mở rộng thành cặp (tile_id, gaussian) → stable sort theo tile_id (giữ nguyên thứ tự depth trong từng tile) → `searchsorted` ra ranges. Gather sẵn dữ liệu theo thứ tự duplicate để kernel đọc coalesced, không indirection.
- **Shared memory:** mỗi Gaussian được 256 pixel tái sử dụng → nạp global 1 lần thay vì 256 lần. Batch 256 vừa khít 1 thread nạp 1 phần tử; ~9 KB shared/block.
- **Vì sao nhanh:** mỗi pixel giờ chỉ xét Gaussian chạm tile của nó (trung bình ~500 thay vì 741K).
- **Kết quả:** synthetic 13-15 ms (×23 vs V1); cảnh thật **103-174 ms** (×110-180 vs V1) - nhưng CHƯA đạt 50 ms, và e2e ~1.2 s vì binning CPU. PSNR y hệt V1.
- **Bài học lớn:** synthetic "đạt target" nhưng cảnh thật thì không - phải benchmark trên dữ liệu thật sớm.

## V3 - GPU binning + 2 đòn trượt có giá trị (`gpu_v3.py`) - TỐI ƯU COMPUTE (1/2)

- **GPU binning (CuPy):** port nguyên thuật toán binning sang CuPy. Bẫy: `cp.repeat` không nhận mảng `repeats` → thay bằng trick `cumsum + searchsorted` (đã verify ≡ repeat trên 200 case). Sort bằng key `tile_id·2³² + rank` để giữ depth-order. **Binning 1 s → 13 ms.**
- **Đòn trượt #1 - block early-exit:** cờ `s_alive` shared, cả block break khi mọi pixel bão hòa. Kết quả ×1.0-1.2 - vô dụng trên cảnh outdoor vì tile nào cũng dính pixel "trời" thưa không bao giờ bão hòa. *Race condition đã gặp:* thread 0 zero cờ batch sau trước khi warp khác đọc cờ batch trước → cần barrier ở CẢ hai phía đọc/ghi (3 syncthreads/batch). Test thường KHÔNG bắt được - phải dùng stress test bão hòa (opacity 0.98 chồng lớp).
- **Đòn trượt #2 - opacity-aware radius:** thu bbox về vùng α ≥ 1/255 (r_eff = σ·√(2·ln(255·op)); chỉ shrink khi factor < 3 - giữ radii gốc khi ≥ 3 để né jitter float làm bbox phình 1px). Đúng tuyệt đối (bit-exact) nhưng ×1.0 - mega-tile toàn Gaussian đặc thật, không phải floater mờ.
- **Giá trị của 2 đòn trượt:** bằng chứng loại trừ → kết luận vấn đề là **load imbalance thuần túy**: per-tile p50 = 6-57 nhưng max = 130K-243K (×258-508 mean) - 1 block ôm 243K Gaussian chạy ~950 batch tuần tự trong khi 39 SM còn lại idle.
- **Kết quả:** kernel ~103-176 ms (≈V2), e2e 1.2 s → 0.85 s.

## V4 - Chunked compositing + fp32 (`gpu_v4.py`) - TỐI ƯU COMPUTE (2/2): LOAD BALANCING

```
Chìa khóa: alpha blend CÓ TÍNH KẾT HỢP khi biểu diễn bằng cặp (C, T):
   (C₁,T₁) ∘ (C₂,T₂) = (C₁ + T₁·C₂ ,  T₁·T₂)
→ chia danh sách (đã sort depth) của tile thành CHUNK ≤ 2048, render độc lập, ghép đúng thứ tự.

Kernel 1 (render chunks):                Kernel 2 (merge):
1 block = 1 chunk                        1 block = 1 tile
┌──────────────────────────┐            ┌─────────────────────────────┐
│ blend như V2 nhưng chỉ   │            │ loop chunk của tile theo    │
│ trong [start,end) của    │──buffer───▶│ depth: C += T·Cₖ ; T *= Tₖ  │
│ chunk; ghi (C,T) ra buf  │ (n_chunk,  │ early-break khi T < 1e-4    │
└──────────────────────────┘  16,16,4)  └─────────────────────────────┘
```

- **Vì sao thắng:** mega-tile 243K → ~119 block chạy song song trên các SM thay vì 1 block tuần tự. Tile thường (1 chunk) gần như không tốn thêm.
- **fp32 discipline:** literal Python (`-0.5`, `1.0`, `0.99`…) là float64 → kéo cả chuỗi blend lên double; T4 chạy fp64 = **1/32** tốc độ fp32. Vá bằng hằng số `np.float32` khai báo module-level. Sau vá, PSNR vs CPU còn *tăng* (CPU vốn f32).
- **Đánh đổi đúng đắn (ghi rõ trong báo cáo):** V4 không bit-exact với V2 - FP-reorder khi nhân T·C_chunk + early-stop cục bộ trong chunk. Đo được: PSNR(V4,V2) = 110-111 dB - vẫn vượt xa chuẩn 40 dB.
- **Kết quả:** kernel **28.6-30.4 ms** < 50 ms (×3.6-6.2 vs V3, trong đó fp32 đóng góp phần lớn). Nhưng e2e vẫn ~0.81 s → lộ nợ cuối.

## V5 - Full GPU pipeline (`gpu_v5.py`) - TỐI ƯU COMPUTE (3/3): PIPELINE

```
GPUScene (upload 1 LẦN/scene):  means, colors, opacities, cov3D (precompute - không phụ thuộc camera!)
mỗi frame, TOÀN BỘ trên GPU:
  PROJECT (CuPy batched matmul f32) → mask → SORT (cp.argsort) → BIN (CuPy, từ V3)
  → render_chunks + merge (kernel V4 tái dùng nguyên vẹn) → D2H ảnh (~7.7 MB) - transfer duy nhất
```

- **Quyết định:** precompute Σ3D lúc upload (trước đây tính lại mỗi frame một cách lãng phí); code viết theo backend `xp` (CuPy/NumPy) nên test được trọn pipeline không cần GPU (NumPy + CUDASIM).
- **Kết quả:** **E2E 41-42 ms (~24 fps)** - breakdown: project+sort ~20 ms, binning ~6.5 ms, kernel 12.3-13.3 ms, D2H 1.7 ms. E2E giảm ×19 so với V4.
- **Câu hỏi mở (điều tra bằng controlled experiment trên Kaggle):** kernel V5 đo 12.9 ms vs V4 28.6 ms với cùng chunks - nghi clock/cache state hoặc khác biệt thứ tự sort (cp.argsort unstable). Cách điều tra: chạy cả 2 trong cùng phiên, đảo thứ tự launch.

## V6 - Fused projection kernel (`gpu_v6.py`) - TỐI ƯU COMPUTE (4/4): KERNEL FUSION

```
V5: mang J (N,2,3) -> batched matmul J@R -> batched matmul JW@cov3d@JW^T -> stack
    moi buoc ghi mot mang trung gian trieu phan tu roi buoc sau doc lai

V6: 1 thread = 1 Gaussian, toan bo tinh trong thanh ghi
    camera-space -> Jacobian -> cov2d -> low-pass -> inverse 2x2 -> radius
    -> ghi thang means2d, conics, radii, depths
```

- **Van de:** sau V5, projection + sort la phan lon nhat cua moi frame. No da nam tren GPU
  nhung viet bang chuoi phep CuPy: moi phep sinh mot mang trung gian, va hai batched matmul
  lam viec tren ma tran 2x3 va 3x3 nen chi phi dieu phoi lon hon chinh phep tinh.
- **Giai phap:** gop ca khau chieu vao mot kernel Numba. Gaussian bi cull duoc gan
  `depth = FBIG` nen sau `argsort` chung don xuong cuoi va bi cat bang mot phep slice,
  khong can buoc compaction rieng.
- **Nguong chong suong** ap len ban kinh 3 sigma goc (truoc khi shrink theo opacity), giong
  het cpu_baseline va V1-V5, de moi version dung chung mot tap Gaussian khi so PSNR.
- **Kiem chung khong can GPU:** doi chieu voi `project_gpu` cua V5 duoi CUDASIM - radii
  trung tung bit, means2d va conics lech ~2e-6 (lam tron float32).
- **Ket qua (cau hinh B, T4):** projection kernel 1,8 ms; E2E 35,9 ms (~28 fps),
  nhanh hon V5 1,7 lan va nhanh hon CPU 1051 lan. PSNR vs CPU 100,8 dB, vs V5 102,6 dB.
- **Roofline:** kernel nay co arithmetic intensity 1,4 FLOP/byte nen nam han o vung
  memory-bound, dat 49,5 GB/s tuc 15% peak cua T4. Phan con thieu nhieu kha nang do
  `cov3d` luu dang (N,3,3): hai thread ke nhau doc hai dia chi cach nhau 36 byte nen
  truy cap khong coalesced. Tach 6 phan tu doc lap thanh 6 mang rieng la buoc tiep theo.

## Tổng kết & chiến lược kiểm chứng

Bảng dưới là **cấu hình A**. Bảng tương ứng của cấu hình B nằm trong README và trong notebook cuối kỳ.

Bang duoi la cau hinh A va chi den V5. So cua V6 va bang day du cua cau hinh B nam trong README
va trong notebook cuoi ky.

| Version | Loại tối ưu | E2E/frame (cấu hình A) | PSNR vs CPU |
|---------|-------------|---------------------------|-------------|
| CPU     | -           | 38.3 s (đo thật)          | (chuẩn)     |
| V1      | naive port  | ~19.6 s                   | 68.61 dB    |
| V2      | memory      | ~1.2 s                    | 68.61 dB    |
| V3      | compute (binning GPU) | ~0.85 s         | 68.61 dB    |
| V4      | compute (load balance + fp32) | ~0.81 s | 68.61 dB    |
| V5      | compute (pipeline) | **0.041 s**          | 68.29 dB    |

**Quy ước đo:** metric chính = E2E per frame, cùng scope mọi version (scene đã trong bộ nhớ → ảnh xong; upload scene 1 lần không tính). Kernel time chỉ dùng chẩn đoán (Amdahl).

**Kiểm chứng 4 lớp:** (1) 5 sanity tests CPU; (2) PSNR > 40 dB vs CPU cho mọi version trên cả 2 scene; (3) so bit-exact (max diff == 0) giữa các version cùng blend math - nghiêm hơn PSNR, bắt được bug 1px; (4) stress test bão hòa (opacity 0.98 chồng lớp) cho mọi optimization dính early-exit/sync - test thường không bắt được race.

**Bẫy môi trường/công cụ đã gặp (tránh dẫm lại):** fp64 ẩn từ literal Python; race shared-flag thiếu barrier; float jitter ở `ceil(3·(r/3))`; `cp.repeat` không nhận mảng; `device.name` str/bytes; CUDASIM rất đáng tin để debug logic sync; ghi file dài vào thư mục OneDrive phải qua shell + verify (`ast.parse`/`wc -l`).
