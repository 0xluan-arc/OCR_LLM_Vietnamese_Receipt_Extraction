# Bảng Thông số Bài báo Gốc Đã Kiểm chứng (Standard Reference Benchmarks)

> **Chuẩn kiểm chứng dữ liệu (Audit Trail):**
> - `[PDF-VERIFIED]`: Đã tải file PDF gốc chính thức về thư mục `docs/reference_papers/` và **đọc trực tiếp từng con số từ đúng trang & bảng trong PDF**.
> - `[IEEE-PUBLISHED]`: Số liệu công bố chính thức trong kỷ yếu IEEE (có DOI chuẩn; bản full-text thuộc tường phí IEEE nên lưu DOI & nguồn trích dẫn).
> - `[PROJECT-MEASURED]`: Số liệu đo thực nghiệm thật từ thư mục `experiments/` của dự án (đã loại bỏ hoàn toàn số liệu giả lập/hardcoded).

---

## Danh mục File PDF Gốc Đã Lưu Trong Dự án

| Mã | Bài báo gốc | Trạng thái file cục bộ | Link chính thức |
| :--- | :--- | :--- | :--- |
| **P1** | **Perot et al. (ACL Findings 2024)** — *LMDX: Language Model-based Document Information Extraction and Localization* | Đã tải: `docs/reference_papers/Perot2024_LMDX_ACL2024.pdf` (2.93 MB) | https://aclanthology.org/2024.findings-acl.899/ |
| **P2** | **Behrouz et al. (NeurIPS 2025)** — *Nested Learning: The Illusion of Deep Learning Architectures* | Đã lưu: `docs/reference_papers/Behrouz2025_NestedLearning_2512.24695v1.pdf` (6.09 MB) | https://arxiv.org/abs/2512.24695 |
| **P3** | **Vu et al. (IEEE-RIVF 2021)** — *MC-OCR Challenge: Mobile-Captured Image Document Recognition for Vietnamese Receipts* | Tường phí IEEE (dùng DOI) | https://doi.org/10.1109/RIVF51545.2021.9642077 |
| **P4** | **Pham et al. (IEEE-GTSD 2022)** — *Key Information Extraction from Mobile-Captured Vietnamese Receipt Images using Graph Neural Networks Approach* | Tường phí IEEE (dùng DOI) | https://doi.org/10.1109/GTSD54989.2022.9989111 |

---

## 1. Thông số Gốc từ P1 — LMDX (ACL Findings 2024) `[PDF-VERIFIED]`
*Nguồn xác thực trực tiếp: `docs/reference_papers/Perot2024_LMDX_ACL2024.pdf`.*

### 1.1. Kết quả trên tập hóa đơn CORD — Chỉ số **Micro-F1 (%)** *(Table 3, trang 7 / 15146)*

| Mô hình (Baseline & LMDX) | Đầu vào | Có định vị? | `|D|=0` (Zero-shot) | `|D|=10` | `|D|=50` | `|D|=100` | `|D|=200` | `|D|=800` (Full) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `LLaVA-v1.5-13B` | Image | Không | `5.97` | — | — | — | — | — |
| `GPT-3.5 + OCR` | Text | Không | `48.92` | — | — | — | — | — |
| `Gemini Pro + Image` | Image | Không | `47.12` | — | — | — | — | — |
| `PaLM 2-S + OCR` | Text | Không | `55.85` | — | — | — | — | — |
| `Gemini Pro + OCR` | Text | Không | `59.57` | — | — | — | — | — |
| `GPT-4V + Image` | Image | Không | `64.05` | — | — | — | — | — |
| `Donut` *(OCR-free)* | Image | Không | `0.00` | `26.15` | `65.68` | `71.81` | `75.85` | `81.55` |
| `LayoutLMv3-Large` | Text+Layout+Img | Có | `0.00` | `74.04` | `85.78` | `90.39` | `93.59` | **`95.66`** |
| **`LMDX (PaLM 2-S)`** | Text+Layout | Có | **`66.95`** | **`90.02`** | `91.40` | **`91.48`** | `93.40` | `94.51` |
| **`LMDX (Gemini Pro)`** | Text+Layout | Có | `66.03` | `89.45` | **`91.66`** | `91.16` | **`93.76`** | `95.57` |

### 1.2. Học theo ngữ cảnh (In-Context Learning) trên CORD *(Section 4.4 & Figure 3, trang 9 / 15148)*
- Dùng `LMDX (PaLM 2-S)` kết hợp truy xuất láng giềng gần nhất (**Nearest Neighbors** theo embedding cùng mẫu cửa hàng — tương đồng nguyên lý với **CMS** của dự án):
  - Chỉ với **`|D| = 1` ví dụ** Nearest Neighbors: đạt **`86.43%` Micro-F1** (tương đương mức tốt nhất của Random ICL `86.57%`).
  - Với **`|D| = 10` ví dụ** Nearest Neighbors (không fine-tune): đạt **`90.33%` Micro-F1** — vượt nhẹ mức Fine-tune 10 mẫu (`90.02%`).

### 1.3. Ablation & Độ trễ của LMDX *(Table 5 trang 15147 & Table 8 trang 15167)*
- **Tầm quan trọng của tọa độ không gian (Table 5, VRDU Ad-Buy `|D|=10`):** Bỏ Coordinate Tokens làm Micro-F1 tụt **`-14.98%`** (`54.35% -> 39.37%`); riêng trường `line_item` (bảng mặt hàng, Table 9 trang 15167) tụt tới **`-21.00%`** (`39.35% -> 18.35%`).
- **Độ trễ suy luận trên CORD (Table 8, trang 15167 — KHÔNG tính thời gian OCR):**
  - `LayoutLMv3`: CPU Median `648 ms` | GPU T4 Median `30 ms`.
  - `Donut`: CPU Median `14,392 ms` | GPU T4 Median `620 ms`.
  - `LMDX (Gemini Pro)`: TPU Median **`3,653 ms`** (95th: `7,102 ms`, 99th: `8,345 ms`).

---

## 2. Thông số Gốc từ P2 — Nested Learning (NeurIPS 2025) `[PDF-VERIFIED]`
*Nguồn xác thực trực tiếp: `docs/reference_papers/Behrouz2025_NestedLearning_2512.24695v1.pdf`.*

### 2.1. Hiệu năng mô hình 1.3B tham số / 100B tokens *(Table 2, trang 37)*

| Kiến trúc | Loại bộ nhớ | WikiText Perplexity (↓) | Avg Reasoning Acc (↑) |
| :--- | :--- | :---: | :---: |
| `RetNet` | Hebbian (tích ngoài cộng dồn) | `18.91` | `52.60%` |
| `DeltaNet` | Delta Rule bậc 1 | `18.62` | `51.39%` |
| `Transformer++` | Softmax Attention | `17.92` | `53.38%` |
| `Titans` | Neural Memory | `15.60` | `56.82%` |
| **`HOPE` (Nested Learning)** | **Self-modifying Delta + CMS** | **`14.39`** | **`58.04%`** |

### 2.2. Ablation Study của HOPE *(Table 6, trang 39)*

| Biến thể | LM Perplexity (↓) | Reasoning Acc (↑) | Mức suy giảm (Δ Acc) |
| :--- | :---: | :---: | :---: |
| **`HOPE (Full)`** | **`12.24`** | **`58.1%`** | Chuẩn gốc |
| `w/o CMS` *(Bỏ Continuum Memory System)* | `13.04` | `57.3%` | `-0.8%` |
| `w/o Momentum` | `13.58` | `56.9%` | `-1.2%` |
| `w/o DGD` *(Thay Delta GD bằng GD thường)* | `13.41` | `56.5%` | `-1.6%` |
| `w/o inner-projection v` | `13.90` | `55.1%` | `-3.0%` |

### 2.3. Truy xuất ngữ cảnh dài NIAH 16K *(Table 1, trang 35)*
- `S-NIAH-2 (16K)`: `RWKV-7: 12.6` | `Comba: 13.4` | `DLA: 28.2` | `Titans: 75.4` | **`HOPE: 78.2`** | `Transformer: 94.2` | `HOPE-Attention: 94.4`.

---

## 3. Thông số Gốc từ P3 & P4 — MC-OCR 2021 (Hóa đơn Việt Nam) `[IEEE-PUBLISHED]`
*Nguồn: Vu et al. (IEEE-RIVF 2021, DOI `10.1109/RIVF51545.2021.9642077`) & Table II của Pham et al. (IEEE-GTSD 2022, DOI `10.1109/GTSD54989.2022.9989111`).*

| Phương pháp / Đội thi MC-OCR 2021 | Số trường KIE | Task 2 CER (↓) | Ghi chú triển khai |
| :--- | :---: | :---: | :--- |
| `YOLOv5 + TransformerOCR` *(DataMining VC)* | 4 | **`0.22` (22.0%)** | Fine-tune chuyên biệt |
| `PaddleOCR + MobileNet-V3 + TransformerOCR + PICK` | 4 | **`0.23` (23.0%)** | Xoay ảnh MobileNet-V3 + Graph PICK |
| `U²-Net + CRAFT + TransformerOCR + GNN` *(Pham et al.)* | 4 | **`0.25` (25.0%)** | Tách nền U²-Net + GNN |
| `CRAFT + TransformerOCR + (SVM & PhoBERT & Rule)` | 4 | **`0.26` (26.0%)** | Phân loại text sau OCR bằng PhoBERT |
| `PAN + TransformerOCR + Rule-based` | 4 | **`0.30` (30.0%)** | — |
| `Faster R-CNN + TransformerOCR` *(Baseline BTC)* | 4 | **`0.32` (32.19%)** | Baseline chính thức của cuộc thi |
| `CRAFT + TransformerOCR + Rule-based` | 4 | **`0.39` (39.0%)** | Không học sâu khâu KIE |

---

## 4. Thông số Thực nghiệm Thật của Dự án Nested-KIE `[PROJECT-MEASURED]`
*Nguồn: `experiments/ocr_engine_benchmark_mt2.md`, `experiments/end_to_end_real_receipts_mt3_mt4.md`, `experiments/nested_learning_theoretical_proof.md`.*

### 4.1. Khâu OCR & Tiền xử lý ($N = 20$ ảnh chụp di động thực tế)
- `Tesseract 5 Raw`: CER **`93.99%`** | WER `154.64%` | `1.300s/ảnh`
- `Tesseract 5 + Tiền xử lý`: CER **`50.91%`** (`-45.84%` tương đối) | WER `86.82%` | `0.732s/ảnh`
- `PaddleOCR + VietOCR + Tiền xử lý (chưa fine-tune)`: CER **`38.22%`** (`-59.34%` tương đối) | WER `52.06%` | `1.541s/ảnh`

### 4.2. Khâu KIE End-to-End ($N = 20$ hóa đơn thực tế, local `Qwen2.5-1.5B-Instruct`)
- `B1 — Regex Baseline`: 4f-F1 `85.16%` | 12f-F1 `87.61%` | Item Line-F1 `82.22%` | Math Error `25.00%` | Hallucination `0.00%` | E2E `1.67s`
- `B2 — LLM Zero-shot (tắt CMS, tắt LSS)`: 4f-F1 `68.53%` | 12f-F1 `63.75%` | Item Line-F1 `18.03%` | Math Error `80.00%` | Hallucination `11.98%` | E2E `7.24s`
- `B3 — LLM + Delta-Rule CMS (tắt LSS)`: 4f-F1 `70.06%` | 12f-F1 `72.85%` | Item Line-F1 `47.06%` | Math Error `50.00%` | Hallucination `5.29%` | E2E `6.77s`
- `B4 — LLM + Delta-Rule CMS + LSS`: 4f-F1 **`91.25%`** | 12f-F1 `90.31%` | Item Line-F1 `77.08%` | Math Error `25.00%` | Hallucination `2.86%` | E2E `7.71s`
- **`Full Nested-KIE (Hybrid Router + CMS + LSS)`**: 4f-F1 **`91.25%`** | 12f-F1 **`92.72%`** | Item Line-F1 `79.17%` | Math Error **`20.00%`** | Hallucination **`1.44%`** | E2E **`3.88s`** *(bao gồm cả OCR; tiết kiệm `66.4%` token; 4 trường tiền đạt `100.00%` F1)*

### 4.3. Kiểm chứng Lý thuyết Bộ nhớ & Học liên tục ($N = 30, d = 128$)
- **MSE tái tạo ma trận bộ nhớ:** `Hebbian`: `2.639590` $\to$ `Delta Rule`: `0.283675` (`-89.25%`) $\to$ `Delta + Omega Rule`: **`0.265565`** (`-89.94%`).
- **Truy xuất Top-1 dưới nhiễu $\sigma = 0.05$:** `Hebbian`: `15.6%` $\to$ `Delta Rule`: `55.6%` $\to$ `Delta + Omega Rule`: **`58.9%`**.
- **Học liên tục 3 miền ($T_1 \to T_2 \to T_3$):** Forgetting: `SGD: 50.0%`, `Momentum: 70.0%`, `DGD: 70.0%` $\to$ `MultiScale_Muon_M3`: **`30.0%`** (Avg Final Acc: `M3 60.0%` vs `SGD 66.7%`).

---

## 5. Tệp Dữ liệu Máy Đọc Được (Để Vẽ Biểu Đồ / Chèn Excel)
Toàn bộ các con số đã kiểm chứng ở trên cũng được xuất sang định dạng chuẩn bảng CSV tại:
`experiments/baseline_papers_verified.csv`
