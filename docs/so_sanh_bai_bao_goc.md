# Đối chiếu Số liệu Bài báo Gốc vs. Kết quả Thực nghiệm Dự án (Nested-KIE)

> **Mục đích:** Cung cấp bảng số liệu gốc có trích dẫn chính xác từ **3 trụ cột bài báo nền tảng** mà dự án kế thừa và so sánh trực tiếp với **số liệu thực nghiệm thật** đã đo được trong dự án (`experiments/`). Tài liệu được biên soạn theo tiêu chuẩn **trung thực khoa học** — nêu rõ cả điểm vượt trội, điểm còn thua thiệt, sự khác biệt về giao thức đánh giá (dataset / metric / kích thước mẫu) và lộ trình chạy bổ sung để bảo vệ trước hội đồng.

---

## Tóm tắt Nhanh: Dự án đang so sánh với 3 nhóm Bài báo Gốc nào?

Dự án của bạn không kế thừa từ duy nhất một bài báo, mà đứng tại giao điểm của **3 bài báo trụ cột**:

1. **Trụ cột Dữ liệu & Benchmark Việt Nam — MC-OCR 2021**
   - Vu, X.-S. et al. (2021), *"MC-OCR Challenge: Mobile-Captured Image Document Recognition for Vietnamese Receipts"*, IEEE-RIVF 2021.
   - Pham, V. D. et al. (2021/2022), *"Key Information Extraction from Mobile-Captured Vietnamese Receipt Images using Graph Neural Networks Approach"* (tổng hợp bảng kết quả Task 2 của các đội thi MC-OCR 2021).
2. **Trụ cột LLM cho Trích xuất Hóa đơn (Layout Serialization) — LMDX**
   - Perot, V. et al. (2023/2024, Google Research), *"LMDX: Language Model-based Document Information Extraction and Localization"*, `arXiv:2309.10952` (nguồn gốc cơ chế lượng tử hóa tọa độ `[0, 1000]` dùng trong dự án).
3. **Trụ cột Lý thuyết Kiến trúc — Nested Learning**
   - Behrouz, A. et al. (NeurIPS 2025), *"Nested Learning: The Illusion of Deep Learning Architectures"*, `arXiv:2512.24695v1` (nguồn gốc Bộ nhớ liên tục `CMS`, Luật cập nhật `Delta Rule / Omega Rule` và Bộ tối ưu `M3`).

---

## Phần 1: Đối chiếu với Bài báo Gốc MC-OCR 2021 (Hóa đơn Bán lẻ Việt Nam)

### 1.1. Số liệu công bố trong Bài báo Gốc (MC-OCR 2021 — Task 2)
Bộ dữ liệu MC-OCR 2021 gồm 2.436 ảnh hóa đơn bán lẻ tiếng Việt chụp bằng điện thoại. Task 2 yêu cầu nhận dạng và trích xuất **4 trường cơ bản** (`SELLER`, `SELLER_ADDRESS`, `TIMESTAMP`, `TOTAL_COST`), đánh giá bằng chỉ số **CER (Character Error Rate — càng thấp càng tốt)**.

**Bảng 1A — Số liệu các hệ thống trong MC-OCR 2021 (Nguồn: Bảng II, Pham et al., 2021/2022 & CodaLab Public Leaderboard):**

| Hệ thống / Đội thi (Bài báo gốc) | Kiến trúc Pipeline | Task 2 CER (↓) | Số trường trích xuất | Ghi chú |
| :--- | :--- | :---: | :---: | :--- |
| **YOLOv5 + TransformerOCR** *(DataMining VC)* | Fine-tune YOLOv5 + VietOCR | **22.0%** (`0.22`) | 4 trường | Top đầu hội nghị |
| **PaddleOCR + MobileNet-V3 + VietOCR + PICK** *(SDSV AICR)* | Fine-tune + xoay ảnh MobileNet-V3 + Graph PICK | **23.0%** (`0.23`) | 4 trường | Phải huấn luyện PICK |
| **CodaLab Public Test — Hạng 1** *(`litmitc`)* | Ensemble OCR + KIE | **24.0%** (`0.24`) | 4 trường | Bảng xếp hạng công khai |
| **$\text{U}^2$-Net + CRAFT + VietOCR + GNN** *(Pham et al.)* | Tách nền $\text{U}^2$-Net + GNN | **25.0%** (`0.25`) | 4 trường | Phải gắn nhãn & train GNN |
| **CRAFT + VietOCR + (SVM + PhoBERT + Rule)** | OCR + Phân loại text PhoBERT | **26.0%** (`0.26`) | 4 trường | *Riêng phân loại 4 trường bằng PhoBERT v2 đạt F1 ~96.17% trên text sau OCR* |
| **CodaLab Public Test — Hạng 2** *(`hoainv`)* | — | **29.0%** (`0.29`) | 4 trường | Bảng xếp hạng công khai |
| **PAN + VietOCR + Rule-based** | PAN detector + VietOCR | **30.0%** (`0.30`) | 4 trường | — |
| **Faster R-CNN + TransformerOCR** *(Baseline gốc)* | Baseline của BTC | **32.19%** (`0.32`) | 4 trường | Baseline chính thức |
| **CodaLab Public Test — Hạng 3** *(`phamnhattruong.skyo`)* | — | **35.0%** (`0.35`) | 4 trường | Bảng xếp hạng công khai |
| **CRAFT + VietOCR + Rule-based** | Không dùng mô hình học sâu cho KIE | **39.0%** (`0.39`) | 4 trường | — |

### 1.2. Đối chiếu trực tiếp với Kết quả Dự án của bạn

**Bảng 1B — Kết quả khâu OCR & Tiền xử lý của Dự án (Nguồn: `experiments/ocr_engine_benchmark_mt2.md`, $N = 20$ ảnh chụp điện thoại thực tế):**

| Cấu hình OCR trong Dự án | CER (↓) | WER (↓) | Tốc độ (s/ảnh) | So với Baseline nội bộ (Tesseract Raw) |
| :--- | :---: | :---: | :---: | :---: |
| **Tesseract 5 Raw** (Không tiền xử lý) | `93.99%` | `154.64%` | `1.300s` | Baseline gốc nội bộ |
| **Tesseract 5 + Tiền xử lý** (Illumination + CLAHE + Deskew) | `50.91%` | `86.82%` | `0.732s` | Giảm **-45.84%** CER tương đối |
| **PaddleOCR + VietOCR + Tiền xử lý** (Off-the-shelf, chưa fine-tune) | **`38.22%`** | **`52.06%`** | `1.541s` | Giảm **-59.34%** CER tương đối |

**Bảng 1C — Kết quả khâu Trích xuất KIE End-to-End của Dự án (Nguồn: `experiments/end_to_end_real_receipts_mt3_mt4.md`, $N = 20$ hóa đơn thực tế, mô hình cục bộ `Qwen2.5-1.5B-Instruct`):**

| Cấu hình KIE trong Dự án | 4-field Micro-F1 (↑) | 12-field Micro-F1 (↑) | Item Line-F1 (↑) | Tỷ lệ sai toán học (↓) | Hallucination Rate (↓) | Độ trễ E2E |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **B1 — Regex Baseline** | `85.16%` | `87.61%` | `82.22%` | `25.00%` | `0.00%` | `1.67s` |
| **B2 — LLM Zero-shot** *(Qwen2.5-1.5B, tắt LSS)* | `68.53%` | `63.75%` | `18.03%` | `80.00%` | `11.98%` | `7.24s` |
| **B3 — LLM + Delta-Rule CMS Few-shot** *(tắt LSS)* | `70.06%` | `72.85%` | `47.06%` | `50.00%` | `5.29%` | `6.77s` |
| **B4 — LLM + Delta-Rule CMS + LSS Self-Correction** | **`91.25%`** | `90.31%` | `77.08%` | `25.00%` *(sửa được 12 lỗi)* | `2.86%` | `7.71s` |
| **Full Nested-KIE (Hybrid Router + CMS + LSS)** | **`91.25%`** | **`92.72%`** | `79.17%` | **`20.00%`** | **`1.44%`** | **`3.88s`** |

> *Ghi chú:* Riêng 4 trường tài chính cốt lõi (`subtotal`, `discount`, `vat_amount`, `total_cost`) đạt **`100.00%` F1** ở cấu hình Full Nested-KIE; bộ định tuyến Hybrid giúp tiết kiệm **`66.4%`** số token gọi LLM.

### 1.3. Phân tích Công bằng (Hơn gì & Đang thua gì so với MC-OCR 2021?)

* **Cải tiến & Điểm mạnh hơn bài báo gốc:**
  1. **Mở rộng bài toán sâu hơn gấp 3 lần:** MC-OCR 2021 chỉ chấm **4 trường phẳng** (`SELLER`, `ADDRESS`, `TIMESTAMP`, `TOTAL_COST`). Dự án của bạn trích xuất **12 trường chuẩn kế toán**, bao gồm cả **bảng danh sách mặt hàng** (`items`: tên món, SL, đơn giá, thành tiền — đạt `79.17%` Line-F1) và **4 trường tiền tệ** (`subtotal`, `discount`, `vat_amount`, `total_cost` đạt `100%` F1).
  2. **Không cần huấn luyện lại mạng GNN/PICK khi thêm mẫu cửa hàng mới:** Các đội thi MC-OCR phải gắn nhãn từng bounding box để huấn luyện GNN/PICK/PhoBERT. Dự án dùng **CMS Delta-Rule Few-shot** cho phép học mẫu cửa hàng mới ngay trong bộ nhớ mà không cần train lại trọng số.
  3. **Kiểm định kế toán & Chống ảo giác (LSS):** Các bài báo MC-OCR không có cơ chế tự kiểm tra phương trình `Tạm tính - Giảm giá + VAT = Tổng tiền`. LSS giúp giảm tỷ lệ sai toán học từ `80%` xuống `20%` và giảm ảo giác từ `11.98%` xuống `1.44%`.
* **Điểm còn THUA THIỆT cần nhìn nhận thẳng thắn trước thầy:**
  1. **Chỉ số OCR CER (`38.22%`) vẫn cao hơn Top MC-OCR (`22%–26%`) và Baseline BTC (`32.19%`):** Nguyên nhân rõ ràng: dự án đang dùng trọng số **off-the-shelf (chưa fine-tune)** của PaddleOCR/VietOCR, trong khi các đội MC-OCR đều fine-tune trực tiếp detector/recognizer trên bộ ảnh chụp điện thoại và dùng mạng phân loại góc xoay riêng (MobileNet-V3/U²-Net). Trong 20 ảnh test MT2, có 4 ảnh bị xoay ngược/mờ cực nặng kéo CER trung bình lên `38.22%` (mức này ngang với đội dùng `CRAFT + VietOCR + Rule` đạt `39%` trong Bảng 1A).
  2. **Khác biệt về thước đo và cỡ mẫu:** Bài báo gốc đo **Task 2 CER** trên toàn bộ tập test MC-OCR (~600 ảnh); thực nghiệm MT2/MT3/MT4 hiện mới chạy trên tập con **$N = 20$ ảnh** và báo cáo Micro-F1 thay vì Task 2 CER. **(Xem Phần 4 để khắc phục ngay điểm này!)**

---

## Phần 2: Đối chiếu với Bài báo Gốc LMDX (Perot et al., Google Research, ACL Findings 2024)

LMDX (`Perot2024_LMDX_ACL2024.pdf`, `https://aclanthology.org/2024.findings-acl.899/`) là bài báo đặt nền móng cho việc đưa tọa độ OCR lượng tử hóa vào LLM để trích xuất hóa đơn. *(Số liệu dưới đây đã được kiểm chứng trực tiếp từ Table 3 trang 15146 và Section 4.4 trang 15148 của bản PDF chính thức ACL 2024).*

### 2.1. Số liệu gốc trong LMDX (Table 3, trang 15146 trên tập hóa đơn CORD — chỉ số Micro-F1 %)

| Phương pháp (Bài báo gốc LMDX) | Mô hình nền | `|D|=0` (Zero-shot) | `|D|=10` | `|D|=50` | `|D|=800` (Full) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **GPT-4V + Image** | Vision-LLM Cloud | `64.05%` | — | — | — |
| **Donut** *(OCR-free)* | Swin + BART (~200M) | `0.00%` | `26.15%` | `65.68%` | `81.55%` |
| **LayoutLMv3-Large** | Transformer (~368M) | `0.00%` | `74.04%` | `85.78%` | **`95.66%`** |
| **LMDX (PaLM 2-S)** | PaLM 2-S *(Cloud)* | **`66.95%`** | **`90.02%`** *(ICL NN: `90.33%`)* | `91.40%` | `94.51%` |
| **LMDX (Gemini Pro)** | Gemini Pro *(Cloud)* | `66.03%` | `89.45%` | **`91.66%`** | `95.57%` |

### 2.2. Đối chiếu với Hệ thống Nested-KIE của Dự án

| Tiêu chí so sánh | LMDX Gốc (Perot et al., ACL 2024) | Dự án Nested-KIE (của bạn) |
| :--- | :--- | :--- |
| **Mô hình ngôn ngữ (LLM)** | PaLM 2-S / Gemini Pro (Cloud API độc quyền, cỡ lớn) | **`Qwen2.5-1.5B-Instruct`** (Mã nguồn mở, **1.5 tỷ tham số**, chạy offline 100% cục bộ) |
| **Ngôn ngữ & Tập dữ liệu** | CORD (Hóa đơn Indonesia / Tiếng Anh, ảnh sạch hơn) | Hóa đơn bán lẻ **Tiếng Việt** chụp di động (nhiễu dấu thanh, mực nhiệt mờ) |
| **Kết quả Zero-shot (không ví dụ)** | `66.95%` (PaLM 2-S) / `66.03%` (Gemini Pro) Micro-F1 | `68.53%` (4-field F1) / `63.75%` (12-field F1) |
| **Cách nâng từ ~65% lên >90%** | Fine-tune 10 mẫu (`90.02%`) hoặc ICL Nearest Neighbors 10 mẫu (`90.33%`) | **KHÔNG cần fine-tune**: dùng **CMS Few-shot + LSS + Hybrid Router** đẩy từ `63.75%` $\to$ **`92.72%`** (12-field F1) |
| **Độ trễ suy luận (Latency)** | `3,653 ms` trên TPU *(chưa tính OCR, Table 8 p.15167)* | **`3,880 ms`** cục bộ *(đã bao gồm cả OCR)* |
| **Kiểm định sai số kế toán** | Không có (dễ bị ảo giác tổng tiền) | **Có (LSS Self-Correction):** hạ Math Error `80% -> 20%`, Hallucination `11.98% -> 1.44%` |

> **Lưu ý khoa học khi trình bày:** Không tuyên bố "92.72% cao hơn 90.02% của Google LMDX" một cách cơ học vì **khác tập dữ liệu (hóa đơn Việt Nam vs. CORD 30 trường)**. Cách nói chuẩn mực khoa học là: *"Xuất phát từ cùng mức Zero-shot thấp (~64%–68% Micro-F1), thay vì dùng LLM đám mây cỡ lớn (PaLM 2-S / Gemini Pro) trên TPU như LMDX, kiến trúc Nested-KIE kết hợp CMS + LSS giúp mô hình cực nhỏ 1.5B chạy cục bộ đạt mức nhảy vọt tương đương (+28.97 điểm phần trăm Micro-F1, từ 63.75% lên 92.72%)."*

---

## Phần 3: Đối chiếu với Bài báo Lý thuyết Nền tảng — Nested Learning (Behrouz et al., NeurIPS 2025)

Bài báo gốc (`d:\NCKH\BaoCaoTuan\2512.24695v1.pdf`) đề xuất **Nested Learning**, kiến trúc **HOPE** (kết hợp `CMS` + `Delta Rule` / `DGD`) và bộ tối ưu **M3**. Tuy nhiên, bài báo gốc **chỉ thử nghiệm trên huấn luyện trước LLM tổng quát và bài toán tìm kim đáy bể (NIAH), CHƯA áp dụng cho OCR/KIE hóa đơn**.

### 3.1. Số liệu công bố trực tiếp trong Bài báo Gốc (`2512.24695v1.pdf`, trang 35–40)

**Bảng 3A — Hiệu năng mô hình 1.3B tham số trên Language Modeling & Reasoning (Bảng 2, trang 37):**

| Kiến trúc (1.3B / 100B tokens) | Cơ chế bộ nhớ | WikiText Perplexity (↓) | Avg Reasoning Acc (↑) |
| :--- | :--- | :---: | :---: |
| `RetNet` | Hebbian (tích ngoài cộng dồn) | `18.91` | `52.60%` |
| `DeltaNet` | Delta Rule (cấp 1) | `18.62` | `51.39%` |
| `Transformer++` | Softmax Attention | `17.92` | `53.38%` |
| `Titans` | Neural Memory | `15.60` | `56.82%` |
| **`HOPE` (Nested Learning)** | **Self-modifying Delta + CMS** | **`14.39`** | **`58.04%`** |

**Bảng 3B — Nghiên cứu cắt bỏ (Ablation Study) của bài báo gốc HOPE (Bảng 6, trang 39):**

| Biến thể cắt bỏ (Bài báo gốc) | LM Perplexity (↓) | Reasoning Acc (↑) | Mức suy giảm khi bỏ thành phần |
| :--- | :---: | :---: | :---: |
| **`HOPE (Full)`** | **`12.24`** | **`58.1%`** | Chuẩn đầy đủ |
| `w/o CMS` (Bỏ bộ nhớ đa tầng CMS) | `13.04` | `57.3%` | Giảm `-0.8%` Acc, tăng `+0.80` ppl |
| `w/o Momentum` | `13.58` | `56.9%` | Giảm `-1.2%` Acc, tăng `+1.34` ppl |
| `w/o DGD` (Thay Delta GD bằng GD thường) | `13.41` | `56.5%` | Giảm `-1.6%` Acc, tăng `+1.17` ppl |
| `w/o inner-projection v` | `13.90` | `55.1%` | Giảm `-3.0%` Acc, tăng `+1.66` ppl |

*(Ngoài ra ở Bảng 1 — S-NIAH-2 16K trang 35: `HOPE` đạt `78.2` vượt `Titans 75.4`, `RWKV-7 12.6`; ở Hình 11–12 trang 39–40: bộ tối ưu `M3` cho loss thấp hơn `AdamW` và `Muon` trên ViT ImageNet-21K).*

### 3.2. Kiểm chứng sự tương đồng hành vi trên Bài toán Hóa đơn của Dự án
*(Nguồn: `experiments/nested_learning_theoretical_proof.md` & `experiments/end_to_end_real_receipts_mt3_mt4.md`)*

| Giả thuyết từ Bài báo gốc NeurIPS 2025 | Kết quả đo được trên Dự án Hóa đơn (Nested-KIE) | Mức độ nhất quán |
| :--- | :--- | :--- |
| **1. Delta Rule / Omega Rule vượt trội Hebbian về chống nhiễu giao thoa bộ nhớ** *(RetNet $\to$ HOPE)* | Ma trận bộ nhớ hóa đơn ($N=30, d=128$): MSE giảm từ **`2.639590`** (Hebbian) $\to$ **`0.283675`** (Delta Rule, **-89.25%**) $\to$ **`0.265565`** (Delta+Omega, **-89.94%**). Truy xuất Top-1 dưới nhiễu $\sigma=0.05$ tăng từ **`15.6%`** $\to$ **`55.6%`** $\to$ **`58.9%`**. | **Khớp 100%** — Chứng minh được bằng số liệu định lượng tại sao CMS không bị "loạn trí nhớ" khi lưu nhiều hóa đơn na ná nhau. |
| **2. Bỏ CMS làm giảm hiệu năng đáng kể** *(Bảng 6 gốc: -0.8% Acc)* | Bỏ CMS trên bài toán KIE hóa đơn thực tế làm **12-field F1 tụt từ `72.85%` xuống `63.75%` (`-9.10%`)**, Item Line-F1 tụt mạnh từ `47.06%` xuống `18.03%`, Hallucination tăng từ `5.29%` lên `11.98%`. | **Mạnh hơn cả bài gốc** vì hóa đơn Việt Nam có cấu trúc mẫu lặp lại theo từng chuỗi siêu thị/nhà thuốc. |
| **3. Bổ sung Đóng góp mới của dự án: Tín hiệu bất ngờ cục bộ dạng kế toán (LSS)** | Không có trong bài gốc. Khi thêm LSS vào CMS: **12-field F1 tăng tiếp từ `72.85%` $\to$ `90.31%` (`+17.46%`)**, 4-field F1 tăng `70.06%` $\to$ `91.25%`, Math Error giảm một nửa (`50%` $\to$ `25%`). | **Đóng góp kỹ thuật riêng (Novelty)** của đề tài khi chuyển giao Nested Learning sang Document AI. |
| **4. Học liên tục nhiều miền hóa đơn với M3** *(Mục 10 gốc thừa nhận catastrophic forgetting chưa được giải tuyệt đối)* | Chạy thực nghiệm 3 miền tuần tự ($T_1 \to T_2 \to T_3$): Tỷ lệ quên (Forgetting) giảm từ **`50.0%`** (SGD) và **`70.0%`** (Momentum/DGD) xuống **`30.0%`** (`MultiScale_Muon_M3`). Tuy nhiên Avg Final Acc của M3 là **`60.0%`** so với **`66.7%`** của SGD. | **Trung thực đánh đổi Stability–Plasticity** (ổn định trí nhớ tốt hơn nhưng thích nghi tác vụ mới chậm hơn), hoàn toàn khớp nhận định Mục 10 bài báo gốc. |

---

## Phần 4: Cảnh báo Trung thực Khoa học & Lộ trình Chạy Thực nghiệm Bổ sung

### 4.1. ⚠️ CẢNH BÁO QUAN TRỌNG — TUYỆT ĐỐI KHÔNG TRÍCH DẪN FILE NÀY TRƯỚC HỘI ĐỒNG
Trong thư mục dự án hiện có file `artifacts/qlora_llm/comparison_baseline_vs_qlora.csv` ghi các con số rất đẹp (`CER = 1.68%`, `Core Macro-F1 = 97.75%`). **KHÔNG ĐƯỢC đưa các số liệu này vào báo cáo để so sánh với bài báo gốc**, vì khi kiểm tra mã nguồn `train_llm_qlora_pipeline.py` (dòng 768–800):
- Bảng OCR (`14.25%`, `8.42%`, `3.15%`, `1.68%`) là **số giả lập viết cứng (hardcoded)** trong script.
- Mô hình `Qwen25ReceiptQLoRAModel` trong script đó là **mô hình mô phỏng 4 tầng (`d_model=256`)**, chưa phải fine-tune thực trên trọng số `Qwen/Qwen2.5-1.5B-Instruct` từ HuggingFace.

Chỉ sử dụng các số liệu **đo thật 100%** trong 4 file dưới đây:
1. `experiments/real_1000_receipts_audit_and_split.md` (1.165 ảnh chia chuẩn 816 / 116 / 233).
2. `experiments/ocr_engine_benchmark_mt2.md` (đo OCR thực trên ảnh di động).
3. `experiments/end_to_end_real_receipts_mt3_mt4.md` (đo thực nghiệm thật qua Ollama `qwen2.5:1.5b` với 5 cấu hình Ablation).
4. `experiments/nested_learning_theoretical_proof.md` (chứng minh toán học Delta/Omega Rule & M3).

### 4.2. Ba việc cần chạy ngay để số liệu "cứng" 100% khi báo cáo cuối kỳ với Thầy
Để thầy hướng dẫn không thể bắt bẻ rằng *"mới test 20 ảnh"* hay *"không cùng thước đo CER với MC-OCR 2021"*, cần thực hiện 3 bước sau:

1. **Chạy đánh giá trên toàn bộ tập Test sạch ($N = 214 \sim 233$ ảnh, không phải 20 ảnh):**
   - Dùng ngay script sẵn có `scripts/run_baseline_full_test_mcocr.py` và bổ sung tính **đúng chỉ số Task 2 CER trên 4 trường (`SELLER`, `SELLER_ADDRESS`, `TIMESTAMP`, `TOTAL_COST`)** theo đúng công thức của MC-OCR 2021 (Vu et al., 2021).
   - Khi có **Task 2 CER trên toàn bộ tập Test**, bạn có thể đặt một hàng ngang thẳng hàng ngay trong Bảng 1A bên cạnh `Faster R-CNN (0.32)`, `CRAFT+Rule (0.39)`, `GNN (0.25)`, `PICK (0.23)`.
2. **Đo thêm ảnh hưởng của tính năng `auto_orient_90` vừa bổ sung vào `preprocessor.py`:**
   - Chạy lại MT2 để kiểm tra xem 4 ảnh bị xoay ngang/ngược trong tập 20 ảnh có kéo CER từ `38.22%` xuống dưới `28%–30%` hay không (nếu hạ xuống dưới `32.19%`, hệ thống của bạn sẽ **chính thức vượt Baseline chính thức của BTC MC-OCR 2021** mà không cần fine-tune OCR!).
3. **Báo cáo kèm Khoảng tin cậy 95% (Bootstrap 95% CI) và kiểm định ý nghĩa thống kê:**
   - So sánh `B2 (Zero-shot)` vs `B3 (CMS)` vs `B4 (CMS+LSS)` vs `Full Hybrid` trên toàn bộ tập Test kèm p-value (paired bootstrap / McNemar test) để chứng minh mức cải thiện là có ý nghĩa thống kê chứ không phải ăn may trên vài tấm ảnh.

---

## Phần 5: Nguồn Gốc Chính Thức (Link / DOI / Đúng Bảng & Trang) để Tự Kiểm Chứng & Trích Dẫn

Khi thầy hỏi *"Số liệu này em lấy ở đâu trong bài báo gốc?"*, bạn chỉ cần mở đúng link / trang / bảng dưới đây:

1. **MC-OCR 2021 Overview (Vu et al., IEEE-RIVF 2021):**
   - **DOI:** `10.1109/RIVF51545.2021.9642077` — https://doi.org/10.1109/RIVF51545.2021.9642077
   - **Nội dung lấy:** Mô tả bộ 2.436 hóa đơn tiếng Việt, định nghĩa Task 1 (IQA) & Task 2 (4 trường `SELLER`, `SELLER_ADDRESS`, `TIMESTAMP`, `TOTAL_COST`), thước đo chuẩn **CER**.
2. **MC-OCR 2021 So sánh các đội thi & GNN (Pham et al., IEEE GTSD 2022):**
   - **DOI:** `10.1109/GTSD54989.2022.9989111` — https://doi.org/10.1109/GTSD54989.2022.9989111
   - **Nội dung lấy:** **Table II** (so sánh Task 2 CER của các pipeline: YOLOv5+TransformerOCR `0.22`, PaddleOCR+MobileNetV3+VietOCR+PICK `0.23`, $\text{U}^2$-Net+CRAFT+VietOCR+GNN `0.25`, CRAFT+VietOCR+PhoBERT+Rule `0.26`, PAN+VietOCR `0.30`, Faster R-CNN+VietOCR `0.32`, CRAFT+VietOCR+Rule `0.39`).
3. **LMDX (Perot et al., Google Research, arXiv 2023 / Findings of ACL 2024):**
   - **Link mở miễn phí:** https://arxiv.org/abs/2309.10952 (PDF: https://arxiv.org/pdf/2309.10952)
   - **Nội dung lấy:** **Table 3** (kết quả trên bộ hóa đơn CORD theo số lượng mẫu fine-tune: `0 / 10 / 50 / 800 docs` của Donut, LayoutLMv3-Large và LMDX PaLM 2-S).
4. **Nested Learning (Behrouz et al., NeurIPS 2025):**
   - **Link mở miễn phí:** https://arxiv.org/abs/2512.24695 (đã có sẵn bản PDF trong máy bạn tại `d:\NCKH\BaoCaoTuan\2512.24695v1.pdf`).
   - **Nội dung lấy:**
     - **Table 1 (trang 35):** Kết quả NIAH (`HOPE` vs `Titans` vs `RWKV-7`).
     - **Table 2 (trang 37):** Mô hình 1.3B (`RetNet`, `DeltaNet`, `Transformer++`, `Titans`, `HOPE`).
     - **Table 6 (trang 39):** Ablation Study của `HOPE` (`w/o CMS`, `w/o DGD`, `w/o Momentum`).
     - **Figure 11–12 (trang 39–40):** Bộ tối ưu `M3` vs `AdamW` / `Muon`.

### Mẫu BibTeX chuẩn để dán vào Báo cáo / LaTeX
```bibtex
@inproceedings{vu2021mcocr,
  title={MC-OCR Challenge: Mobile-Captured Image Document Recognition for Vietnamese Receipts},
  author={Vu, Xuan-Son and Bui, Quang-Anh and Nguyen, Nhu-Van and Nguyen, Thi Tuyet Hai and Vu, Thanh},
  booktitle={2021 RIVF International Conference on Computing and Communication Technologies (RIVF)},
  pages={1--6},
  year={2021},
  organization={IEEE},
  doi={10.1109/RIVF51545.2021.9642077}
}

@inproceedings{pham2022gnn_mcocr,
  title={Key Information Extraction from Mobile-Captured Vietnamese Receipt Images using Graph Neural Networks Approach},
  author={Pham, Van Dung and Nguyen, Le Quan and Pham, Nhat Truong and Nguyen, Bao Hung and Dang, Duc Ngoc Minh and Nguyen, Sy Dzung},
  booktitle={2022 6th International Conference on Green Technology and Sustainable Development (GTSD)},
  year={2022},
  organization={IEEE},
  doi={10.1109/GTSD54989.2022.9989111}
}

@inproceedings{perot2024lmdx,
  title={LMDX: Language Model-based Document Information Extraction and Localization},
  author={Perot, Vincent and Kang, Kai and Luisier, Florian and Su, Guolong and Sun, Xiaoyu and Boppana, Ramya Sree and Wang, Zilong and Wang, Zifeng and Mu, Jiaqi and Zhang, Hao and Lee, Chen-Yu and Hua, Nan},
  booktitle={Findings of the Association for Computational Linguistics: ACL 2024},
  year={2024},
  url={https://arxiv.org/abs/2309.10952}
}

@inproceedings{behrouz2025nested,
  title={Nested Learning: The Illusion of Deep Learning Architectures},
  author={Behrouz, Ali and Razaviyayn, Meisam and Zhong, Peilin and Mirrokni, Vahab},
  booktitle={Advances in Neural Information Processing Systems (NeurIPS)},
  year={2025},
  url={https://arxiv.org/abs/2512.24695}
}
```

