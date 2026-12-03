# FILE 02: TỔNG HỢP THÔNG SỐ ĐÃ CẢI TIẾN CỦA DỰ ÁN (NESTED-KIE)

> **Phạm vi file này:** CHỈ chứa các thông số **ĐÃ CẢI TIẾN** đo thật 100% từ mô hình của dự án (`experiments/`), đặt cạnh mức chênh lệch ($\Delta$) so với cấu hình Baseline gốc ở File 01 (`docs/01_thong_so_goc_chuan.md`).
>
> *Lưu ý trung thực khoa học: Đã loại bỏ hoàn toàn các số giả lập/hardcoded từ `artifacts/qlora_llm/comparison_baseline_vs_qlora.csv`.*

---

## 1. Cải tiến Khâu Tiền xử lý & OCR (MT2 — $N = 20$ ảnh chụp di động thực tế)
*Nguồn: `experiments/ocr_engine_benchmark_mt2.md`.*

| Cấu hình Đã Cải tiến | CER (↓) | WER (↓) | Độ trễ (s/ảnh) | Mức cải tiến so với Gốc (`Tesseract Raw 93.99%`) |
| :--- | :---: | :---: | :---: | :---: |
| **Cải tiến 1:** `Tesseract 5 + Tiền xử lý (Illumination + CLAHE + Deskew)` | `50.91%` | `86.82%` | `0.732s` | Giảm **`-45.84%`** lỗi CER tương đối |
| **Cải tiến 2:** `PaddleOCR (DBNet) + VietOCR + Tiền xử lý` *(chưa fine-tune)* | **`38.22%`** | **`52.06%`** | `1.541s` | Giảm **`-59.34%`** lỗi CER tương đối *(15/20 ảnh thường đạt TB `18.79%`, 5 ảnh xoay/mờ kéo TB lên)* |

---

## 2. Cải tiến Khâu Trích xuất KIE End-to-End (MT3 & MT4 — $N = 20$ hóa đơn thực tế, local `Qwen2.5-1.5B`)
*Nguồn: `experiments/end_to_end_real_receipts_mt3_mt4.md`.*

| Cấu hình Đã Cải tiến | 4-field Micro-F1 (↑) | 12-field Micro-F1 (↑) | Macro-F1 12-field (↑) | Item Line-F1 (↑) | Lỗi Toán học (↓) | Ảo giác (↓) | Độ trễ E2E (OCR+KIE) | So với LLM Gốc (`B2: 63.75%`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Cải tiến 1 (`B3`):** `LLM + Delta-Rule CMS` *(tắt LSS)* | `70.06%` | `72.85%` | `73.69%` | `47.06%` | `50.00%` | `5.29%` | `6.77s` | **`+9.10%`** (12f-F1) |
| **Cải tiến 2 (`B4`):** `LLM + Delta-Rule CMS + LSS Self-Correction` | **`91.25%`** | `90.31%` | `90.50%` | `77.08%` | `25.00%` *(sửa 12 lỗi)* | `2.86%` | `7.71s` | **`+26.56%`** (12f-F1) |
| **Cải tiến Đầy đủ (`Full Nested-KIE`):** `Hybrid Router + CMS + LSS` | **`91.25%`** | **`92.72%`** | **`92.93%`** | **`79.17%`** | **`20.00%`** | **`1.44%`** | **`3.88s`** | **`+28.97%`** (12f-F1) *(và `+5.11%` so với Regex `B1`)* |

### Chi tiết độ chính xác các trường tài chính cốt lõi ở `Full Nested-KIE`:
- `subtotal` (Tạm tính): **`100.00%` F1** *(tăng từ `22.86%` của LLM Zero-shot gốc)*
- `discount` (Giảm giá): **`100.00%` F1** *(tăng từ `88.00%`)*
- `vat_amount` (Thuế VAT): **`100.00%` F1** *(tăng từ `81.25%`)*
- `total_cost` (Tổng thanh toán): **`100.00%` F1** *(tăng từ `66.67%`)*
- `invoice_number` & `timestamp`: **`95.00%` F1**
- `payment_method`: **`97.30%` F1**
- Tiết kiệm số lượng token gọi LLM nhờ Hybrid Router: **`66.4%`**

---

## 3. Cải tiến Lý thuyết Bộ nhớ & Học Liên tục (Nested Learning — $N = 30, d = 128$)
*Nguồn: `experiments/nested_learning_theoretical_proof.md`.*

| Hạng mục Cải tiến | Chỉ số Đã Cải tiến | Mức cải tiến so với Gốc |
| :--- | :--- | :--- |
| **Ma trận nhớ `Delta Rule`** *(thay Hebbian)* | MSE: **`0.283675`** \| Top-1 ($\sigma=0.05$): **`55.6%`** | Giảm **`-89.25%`** MSE \| Tăng **`+40.0%`** Top-1 |
| **Ma trận nhớ `Delta + Omega Rule` (Eq. 68)** | MSE: **`0.265565`** \| Top-1 ($\sigma=0.05$): **`58.9%`** | Giảm **`-89.94%`** MSE \| Tăng **`+43.3%`** Top-1 |
| **Bộ tối ưu `MultiScale_Muon_M3`** *(3 miền $T_1 \to T_2 \to T_3$)* | Tỷ lệ quên (Forgetting): **`30.0%`** \| Avg Acc: `60.0%` | Giảm **`-20.0`** điểm % tỷ lệ quên so với SGD (`50.0%`); đánh đổi `-6.7%` Avg Acc |

> **File bảng Excel/CSV tương ứng:** `experiments/02_thong_so_cai_tien.csv`
