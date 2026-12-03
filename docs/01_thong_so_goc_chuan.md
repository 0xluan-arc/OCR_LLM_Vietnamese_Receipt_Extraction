# FILE 01: TỔNG HỢP THÔNG SỐ GỐC (BÀI BÁO GỐC & BASELINE CHƯA CẢI TIẾN)

> **Phạm vi file này:** CHỈ chứa các thông số **GỐC** (từ các bài báo công bố gốc và các cấu hình Baseline gốc chưa áp dụng cải tiến của dự án). Dùng làm **mốc chuẩn (Benchmark/Baseline)** để đối chiếu với File 02 (`docs/02_thong_so_cai_tien_du_an.md`).
>
> **Nhãn kiểm chứng:**
> - `[PDF-VERIFIED]`: Đọc trực tiếp từ file PDF gốc lưu tại `docs/reference_papers/`.
> - `[IEEE-PUBLISHED]`: Công bố chính thức tại hội nghị IEEE (có DOI).
> - `[INTERNAL-BASELINE]`: Cấu hình gốc chưa cải tiến, đo trực tiếp trên tập test của dự án (`experiments/`).

---

## 1. Thông số Gốc từ Bài báo MC-OCR 2021 — Hóa đơn Việt Nam `[IEEE-PUBLISHED]`
*Nguồn: Vu et al. (IEEE-RIVF 2021, DOI `10.1109/RIVF51545.2021.9642077`) & Table II của Pham et al. (IEEE-GTSD 2022, DOI `10.1109/GTSD54989.2022.9989111`).*
*Thước đo: **Task 2 CER** trên 4 trường (`SELLER`, `SELLER_ADDRESS`, `TIMESTAMP`, `TOTAL_COST`) — càng thấp càng tốt.*

| STT | Mô hình / Hệ thống gốc (MC-OCR 2021) | Số trường | Task 2 CER (↓) |
| :---: | :--- | :---: | :---: |
| 1 | `YOLOv5 + TransformerOCR` *(DataMining VC)* | 4 | **`22.00%`** (`0.22`) |
| 2 | `PaddleOCR + MobileNet-V3 + TransformerOCR + PICK` | 4 | **`23.00%`** (`0.23`) |
| 3 | `U²-Net + CRAFT + TransformerOCR + GNN` *(Pham et al.)* | 4 | **`25.00%`** (`0.25`) |
| 4 | `CRAFT + TransformerOCR + (SVM + PhoBERT + Rule)` | 4 | **`26.00%`** (`0.26`) |
| 5 | `PAN + TransformerOCR + Rule-based` | 4 | **`30.00%`** (`0.30`) |
| 6 | `Faster R-CNN + TransformerOCR` *(Baseline chính thức BTC)* | 4 | **`32.19%`** (`0.32`) |
| 7 | `CRAFT + TransformerOCR + Rule-based` | 4 | **`39.00%`** (`0.39`) |

---

## 2. Thông số Gốc từ Bài báo LMDX — LLM Trích xuất Hóa đơn `[PDF-VERIFIED]`
*Nguồn đọc trực tiếp: `docs/reference_papers/Perot2024_LMDX_ACL2024.pdf` (ACL Findings 2024 — Table 3 trang 15146, Section 4.4 trang 15148, Table 8 trang 15167).*
*Tập dữ liệu: CORD (Hóa đơn Indonesia / Tiếng Anh) — Thước đo: **Micro-F1 (%)** (càng cao càng tốt).*

| Mô hình gốc (LMDX & Baselines) | Zero-shot (`|D|=0`) | Fine-tune `|D|=10` | Fine-tune `|D|=50` | Full `|D|=800` | Ghi chú |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `LLaVA-v1.5-13B (Image)` | `5.97%` | — | — | — | Vision-LLM mở |
| `Gemini Pro + Image` | `47.12%` | — | — | — | Cloud |
| `GPT-3.5 + OCR` | `48.92%` | — | — | — | Cloud |
| `PaLM 2-S + OCR` | `55.85%` | — | — | — | Cloud |
| `Gemini Pro + OCR` | `59.57%` | — | — | — | Cloud |
| `GPT-4V + Image` | `64.05%` | — | — | — | Cloud |
| `Donut` *(OCR-free)* | `0.00%` | `26.15%` | `65.68%` | `81.55%` | CPU `14,392 ms` / T4 `620 ms` |
| `LayoutLMv3-Large` | `0.00%` | `74.04%` | `85.78%` | **`95.66%`** | CPU `648 ms` / T4 `30 ms` |
| `LMDX (PaLM 2-S)` | **`66.95%`** | **`90.02%`** | `91.40%` | `94.51%` | ICL Nearest Neighbors `|D|=10`: `90.33%` |
| `LMDX (Gemini Pro)` | `66.03%` | `89.45%` | **`91.66%`** | `95.57%` | TPU Median: `3,653 ms` *(chưa tính OCR)* |

---

## 3. Thông số Gốc từ Bài báo Nested Learning — Lý thuyết Bộ nhớ `[PDF-VERIFIED]`
*Nguồn đọc trực tiếp: `docs/reference_papers/Behrouz2025_NestedLearning_2512.24695v1.pdf` (NeurIPS 2025 — Table 2 trang 37, Table 6 trang 39).*

| Kiến trúc gốc (1.3B / 100B tokens) | WikiText Perplexity (↓) | Avg Reasoning Acc (↑) | Vị trí trong PDF |
| :--- | :---: | :---: | :---: |
| `RetNet` *(Hebbian)* | `18.91` | `52.60%` | Table 2, tr. 37 |
| `DeltaNet` *(Delta Rule)* | `18.62` | `51.39%` | Table 2, tr. 37 |
| `Transformer++` | `17.92` | `53.38%` | Table 2, tr. 37 |
| `Titans` | `15.60` | `56.82%` | Table 2, tr. 37 |
| `HOPE (Full)` | **`14.39`** | **`58.04%`** | Table 2, tr. 37 |
| `HOPE Ablation — Full` | `12.24` | `58.10%` | Table 6, tr. 39 |
| `HOPE Ablation — w/o CMS` | `13.04` | `57.30%` | Table 6, tr. 39 |
| `HOPE Ablation — w/o DGD` | `13.41` | `56.50%` | Table 6, tr. 39 |

---

## 4. Thông số Baseline Gốc Nội bộ (Chưa áp dụng cải tiến, đo trên dữ liệu dự án) `[INTERNAL-BASELINE]`

| Khâu đánh giá | Cấu hình Gốc (Chưa cải tiến) | Chỉ số đo được | File nguồn đo thật |
| :--- | :--- | :--- | :--- |
| **OCR gốc** | `Tesseract 5 Raw` *(không tiền xử lý)* | CER: **`93.99%`** \| WER: **`154.64%`** \| Tốc độ: `1.300s/ảnh` | `experiments/ocr_engine_benchmark_mt2.md` |
| **KIE gốc 1** | `B1 — Regex Baseline` *(không LLM, không LSS)* | 4f-F1: **`85.16%`** \| 12f-F1: **`87.61%`** \| Item F1: `82.22%` \| Math Err: `25.00%` \| Ảo giác: `0.00%` \| E2E: `1.67s` | `experiments/end_to_end_real_receipts_mt3_mt4.md` |
| **KIE gốc 2** | `B2 — LLM Zero-shot` *(`Qwen2.5-1.5B` thuần, tắt CMS, tắt LSS)* | 4f-F1: **`68.53%`** \| 12f-F1: **`63.75%`** \| Item F1: `18.03%` \| Math Err: **`80.00%`** \| Ảo giác: **`11.98%`** \| E2E: `7.24s` | `experiments/end_to_end_real_receipts_mt3_mt4.md` |
| **Bộ nhớ gốc** | `Hebbian Rule` *(chưa dùng Delta/Omega)* | MSE: **`2.639590`** \| Top-1 nhiễu ($\sigma=0.05$): **`15.6%`** | `experiments/nested_learning_theoretical_proof.md` |
| **Học liên tục gốc** | `Standard SGD` *(chưa dùng M3)* | Tỷ lệ quên (Forgetting): **`50.0%`** \| Avg Acc: **`66.7%`** | `experiments/nested_learning_theoretical_proof.md` |

> **File bảng Excel/CSV tương ứng:** `experiments/01_thong_so_goc.csv`
