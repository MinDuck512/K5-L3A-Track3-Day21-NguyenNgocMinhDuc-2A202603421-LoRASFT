# LAB 21 · Báo cáo (1 trang)

Cá nhân: Nguyễn Ngọc Minh Đức · MSSV: 2A202603421 · Lớp: L3A.
Máy: Windows 11, RTX 4050 Laptop 6 GB, CUDA bf16 · Đường: LogiX.
Model: `Qwen/Qwen3-0.6B` · Adapter: live, tôi train · Công cụ AI: OpenAI Codex.
Repo: `K5-L3A-Track3-Day21-NguyenNgocMinhDuc-2A202603421-LoRASFT` · Đóng góp: `TEAM.md`.
Link adapter / GGUF: tôi giữ adapter ở `adapters/n21-lora` và GGUF f16 ở `out/n21-f16.gguf` trên máy; chưa tải trọng số lên HF/Drive.

## 1 · Mask audit

Tôi chỉ tính loss lên quyết định assistant cuối và token dừng: 37/1.194 token (3,1%) ở dòng audit. Tôi giữ tool result làm context để tránh dạy model tự sinh observation. Prompt inference khớp prefix training; tôi dùng một dòng cho mỗi quyết định để giữ sự khớp này.

## 2 · Train

Tôi lọc 1.058 trajectory → 782 PASS → 727 sau khử trùng, rồi train contract A trên 1040 dòng. Tôi tách theo `task_id` (360 train / 60 dev mỗi contract), kiểm tra không có dev vào train.

Config: r=16, α=32, `all-linear`, lr=0.0002, 1 epoch, batch 1/effective 8, seed 21. Smoke 32 dòng: 30.5 giây; train đủ 130 bước: 16.92 phút; loss trung bình 0.06403. Tôi lưu adapter đã kiểm tra tensor/loss hữu hạn trong `adapters/n21-lora`.

Tôi vá import Windows để tắt Hub kernels và chỉ tính logits ở vị trí mang loss, giữ nguyên context/mask; 48 test PASS, gồm đối chiếu loss/gradient. Chi tiết ở `results/train.json`, `runtime_patch.json` và `logs/tests_cp2.log`. Tôi dùng dev để kết luận chất lượng, thay vì training loss.

## 3 · Base vs adapted trên cùng dev task / benchmark item IDs (k = 3)

Tôi đo live cùng 60 dev task mỗi contract, k=3, temperature=0,7, batch=4. Tôi thử base zero/few rồi chọn **few** theo pass^3; SQL dùng cùng prompt few cho cả hai. Token/solved tính mọi token của cả lượt PASS và FAIL, chia số lượt PASS.

| | prompt | pass^3 (task đúng cả 3 lượt) | tokens / solved |
|---|---|---|---|
| base tốt nhất · tool | few | 0.27 (16/60) | 13581 |
| adapted · tool | zero | 0.95 (57/60) | 3467 |
| regression · SQL | base few → adapted few | 0.12 (7/60) → 0.32 (19/60) | 1712 → 1348 |

Tôi thấy adapter **vượt baseline tốt nhất trong zero/few đã thử** trên tool-call, với token/solved 13581 → 3467. SQL tăng từ 7 lên 19 task ổn định. Tôi không ghi nhận suy giảm SQL theo pass^3 trên bộ dev này. Tôi tính lại đủ 900 lượt thử từ JSON, xác nhận cùng dev IDs, demo chỉ từ train và adapter không đổi: `results/compare_validation.json`; bảng đầy đủ: `results/summary.md`.

## 4 · Export

| file | MB | pass^3 |
|---|---|---|
| HF trước export, 30 task | — | 0.97 (29/30) |
| n21-f16.gguf | 1198.2 | chưa chạy |
| Q8_0 / Q4_K_M | chưa tạo | chưa chạy |

Tôi đã merge và tạo GGUF f16, xác nhận có chat template. Windows Application Control chặn `llama-quantize.exe` (lỗi 4551), nên tôi chưa quantize hoặc chấm GGUF; tôi chưa kết luận export có làm mất điểm hay không. Bằng chứng và SHA256: `results/export_partial.json`. Tôi chưa tạo `results/export.json` vì round-trip chưa hoàn tất.

Tôi đã chuẩn bị `notebooks/LogiX_CP4_only.ipynb` và gói adapter/dữ liệu bằng `tools/prepare_colab_cp4.py` để tiếp tục CP4 trên Colab. Notebook đã tải lên, nhưng runtime đang kẹt ở “Đang kết nối”; tôi tạm dừng tại đây và chưa có thêm kết quả đo.

## 5 · Điều tôi chưa chắc

Tôi chỉ thử hai prompt base, 60 task mỗi contract, k=3 và một adapter chính; chưa lặp lại ở lịch seed khác. Kết quả giới hạn trong LogiX synthetic, chưa chứng minh tổng quát trên dữ liệu thực tế. Tôi chưa đo tác động của export/quantization; token/solved cũng không phải phép đo độ trễ từng request.
