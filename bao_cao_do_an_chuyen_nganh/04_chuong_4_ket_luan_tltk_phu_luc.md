# CHƯƠNG 4. THỰC NGHIỆM VÀ ĐÁNH GIÁ *(~6 trang)*

---

## 4.1. DỮ LIỆU VÀ PHƯƠNG PHÁP ĐO

### 4.1.1. Bộ dữ liệu thực nghiệm

Nhóm sử dụng ba nguồn dữ liệu tách biệt rõ mục đích huấn luyện, kiểm thử nhanh và đánh giá thực địa (Bảng 4.1). Trên tập *MC-OCR 2021* [13], dữ liệu được chia tỷ lệ 70% / 10% / 20% (**798 Train / 115 Val / 232 Test**) với 0 mẫu trùng lặp nội dung giữa tập huấn luyện và tập kiểm thử nhằm tránh rò rỉ dữ liệu.

**Bảng 4.1.** Tổng hợp các tập dữ liệu phục vụ kiểm thử và đánh giá thực nghiệm

| Nguồn dữ liệu | Quy mô | Đặc điểm chính | Mục đích sử dụng |
| :--- | :---: | :--- | :--- |
| Bộ chuẩn *MC-OCR 2021* [13] | 1.155 ảnh *(798 Train / 115 Val / 232 Test)* | Hóa đơn bán lẻ Việt Nam chụp di động có nhãn chuẩn | Đối chứng trích xuất và đánh giá độc lập |
| Bộ kiểm thử độ khó cao (`03_HoaDon_MoPhong_KiemThu_10Mau`) | 10 mẫu *(nhãn JSON 12 nhóm trường)* | Đa dạng bố cục siêu thị, nhà hàng, chiết khấu, VAT | Chạy đối chứng nhanh (`smoke test`) cho `run_ablation.py` |
| Kho ảnh thực địa tự thu thập & tổng hợp (`02_HoaDon_ThucTe_TuChup_300Anh`) | Hơn 2.900 ảnh *(ảnh tự chụp, `mc_ocr`, `mcocr_private`, `uit_mlreceipts`)* | Điều kiện chụp thực tế: cong, bóng đổ, mực phai, 2 dòng/món | Kiểm tra tổng quát hóa, Demo và mở rộng tập test |

### 4.1.2. Kịch bản thực nghiệm đối chứng (`scripts/run_ablation.py`) và bộ chỉ số

Kịch bản `scripts/run_ablation.py` chạy tuần tự cùng một tập ảnh qua ba cấu hình với cờ **`allow_fallback = False`** bắt buộc và ghi nhật ký kiểm toán `.jsonl` từng ảnh (`actual_engine_used`, `retry_count`, `rolled_back`, `needs_human_review`, `latency_s`):
1. **`baseline`:** Luồng cổ điển gốc (tiền xử lý cơ bản + Classic OCR + bộ trích xuất lai + kiểm định, `0 retry`).
2. **`wild_prep_vlm`:** Tiền xử lý thực địa `WildReceiptEnhancer` + `SmallVLMOCREngine` (`qwen2.5vl:3b` cục bộ, không bật Zoom).
3. **`agentic_vlm`:** Hệ thống đầy đủ (`WildReceiptEnhancer` + `SmallVLMOCREngine` + vòng lặp `Agentic Zoom` tối đa 2 lượt + `Best-State Rollback` + `HITL`).

Năm chỉ số đánh giá chính gồm: `Field F1 (%)`, `Exact Match TOTAL_COST (%)`, `Math Error Rate (%)` (và tỷ lệ giảm lỗi toán học), `HITL Rate (%)`, cùng `Latency (s/ảnh)`.

---

## 4.2. KẾT QUẢ ĐÁNH GIÁ

### 4.2.1. Độ chính xác trích xuất (`Field F1` và `Exact Match TOTAL_COST`)

Bảng 4.2 trình bày kết quả đo thực tế qua hai đợt `smoke test` (`N = 5` mẫu độ khó cao với `qwen2.5vl:3b`, `allow_fallback = False`): đợt **v1** (trước khi tối ưu parser tọa độ và prompt VLM) và đợt **v2** (sau tối ưu), kèm dòng chờ bổ sung khi nhóm chạy xong trên tập Test mở rộng.

**Bảng 4.2.** Kết quả thực nghiệm đối chứng (Ablation Study) giữa ba cấu hình hệ thống

| Đợt đo / Cấu hình (`N = 5` smoke test, `allow_fallback = False`) | `Field F1` (%) ↑ | `EM TOTAL_COST` (%) ↑ | `Math Error` (%) ↓ | `HITL Rate` (%) ↓ | `Latency` (s/ảnh) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Đợt v1** — `baseline` | 100,00% | 100,00% | 20,00% | 20,00% | 19,307s |
| **Đợt v1** — `wild_prep_vlm` | 80,00% | 40,00% | 60,00% | 60,00% | 52,780s |
| **Đợt v1** — `agentic_vlm` | 78,95% | 60,00% | 40,00% | 40,00% | 80,070s |
| **Đợt v2 (đã tối ưu)** — `baseline` | 100,00% | 100,00% | 20,00% | 20,00% | 2,596s |
| **Đợt v2 (đã tối ưu)** — `wild_prep_vlm` | 100,00% | 100,00% | 20,00% | 20,00% | 17,761s |
| **Đợt v2 (đã tối ưu)** — `agentic_vlm` | 100,00% | 100,00% | 20,00% | 20,00% | 24,733s |
| **Tập Test mở rộng (`N = ...` ảnh thực địa)** — `baseline` / `vlm` / `agentic_vlm` | `[CHÈN SỐ LIỆU]` | `[CHÈN SỐ LIỆU]` | `[CHÈN SỐ LIỆU]` | `[CHÈN SỐ LIỆU]` | `[CHÈN SỐ LIỆU]` |

*Nguồn: Tệp kết quả đo tại `experiments/ablation_vlm_real/` (v1) và `experiments/ablation_vlm_real_v2/` (v2).*

Trên đợt khảo sát tiền kỳ 20 ảnh hóa đơn chụp di động (`experiments/ocr_engine_benchmark_mt2.md` và `end_to_end_real_receipts_mt3_mt4.md`), tiền xử lý bảo toàn nét chữ giúp giảm lỗi ký tự `CER` từ **93,99%** xuống **38,22%** (đạt **18,79%** trên 15/20 ảnh chụp thẳng); còn tầng trích xuất `Qwen2.5-1.5B` kết hợp `HERM` và kiểm định kế toán nâng `Micro-F1` từ **63,75%** (Zero-shot) lên **92,72%**.

`[CHÈN HÌNH 4.1: Biểu đồ cột đối chiếu Field F1, Exact Match TOTAL_COST và Latency giữa ba cấu hình — lấy từ thư mục experiments/charts/]`

**Hình 4.1.** Biểu đồ đối chiếu Field F1, Exact Match và độ trễ giữa các cấu hình

### 4.2.2. Hiệu quả tự sửa lỗi toán học và tỷ lệ chuyển duyệt HITL

Tác dụng của `Validator-Guided Agentic Zoom` thể hiện rõ nhất khi Lượt 1 còn lỗi (đợt **v1**, Bảng 4.2): vòng lặp tự cắt phóng vùng tổng tiền đã nâng `EM TOTAL_COST` từ **40,00%** lên **60,00%** (+20 điểm %), đồng thời giảm cả `Math Error` lẫn `HITL Rate` từ **60,00%** xuống **40,00%**. Trên tập khảo sát 20 ảnh thực địa, tầng kiểm định kế toán kết hợp grounding giúp giảm lỗi toán học từ **80,00%** xuống **20,00%** và giảm tỷ lệ ảo giác từ **11,98%** xuống **1,44%**. Ở đợt **v2**, cả ba cấu hình cùng đạt `100,00%` `Field F1` và `EM TOTAL_COST`; 1/5 ca còn cảnh báo chiết khấu được giữ nguyên trạng thái tốt nhất nhờ `Best-State Rollback` và đẩy an toàn sang `HITL`.

### 4.2.3. Hiệu năng xử lý (`Latency`) và mức tiêu thụ tài nguyên

Số liệu đợt **v2** cho thấy nhánh `baseline` đạt tốc độ nhanh (**2,596 giây/ảnh**, nhanh gấp 7,4 lần so với v1), phù hợp làm chế độ mặc định cho hóa đơn rõ nét hoặc máy chạy CPU. Nhánh `wild_prep_vlm` (**17,761 giây/ảnh**) và `agentic_vlm` (**24,733 giây/ảnh**, nhanh gấp 3,2 lần so với v1) tốn thời gian hơn do suy luận VLM 3,75B và xả–nạp VRAM tuần tự trên cấu hình GPU phổ thông. Thông số tài nguyên đỉnh trên tập Test lớn sẽ được bổ sung sau khi hoàn tất đo: `[CHÈN SỐ LIỆU THỰC NGHIỆM BỔ SUNG: Peak VRAM (GB) và System RAM (GB)]`.

---

## 4.3. SO SÁNH VỚI CÁC GIẢI PHÁP HIỆN CÓ

**Bảng 4.3.** So sánh đặc tính kỹ thuật của VietReceipt AI với các giải pháp hiện có

| Tiêu chí so sánh | VietReceipt AI (Đồ án) | Classic OCR + Regex thuần | Dịch vụ Cloud VLM/OCR API | Small VLM End-to-End thuần |
| :--- | :---: | :---: | :---: | :---: |
| Vận hành nội bộ, giảm phụ thuộc API ngoài | ✓ | ✓ | – | ✓ |
| Không phát sinh phí API theo từng hóa đơn | ✓ | ✓ | – | ✓ |
| Tiền xử lý thực địa có ánh xạ ngược tọa độ | ✓ | – | Hộp đen | – |
| Tương thích kép Classic OCR & Small VLM | ✓ | – | – | – |
| Tự cắt phóng vùng lỗi khi lệch toán (`Agentic Zoom`) | ✓ | – | – | – |
| Chốt chống sửa sai thêm (`Best-State Rollback`) | ✓ | – | – | – |
| Hỗ trợ kiểm duyệt `HITL` & xuất Excel | ✓ | Thủ công | Một phần | Thủ công |
| Thích ứng linh hoạt CPU / GPU | ✓ | ✓ | Đám mây | Đòi hỏi GPU |

VietReceipt AI dung hòa được tốc độ của nhánh Classic OCR với khả năng tự sửa vùng lỗi của nhánh `Agentic VLM` ngay trên hạ tầng nội bộ. Hạn chế hiện tại là độ trễ nhánh `agentic_vlm` còn lớn nếu xử lý đồng bộ hàng loạt và cần mở rộng cỡ mẫu thực nghiệm VLM vượt mốc `smoke test` ban đầu.

---

## 4.4. KẾT QUẢ DEMO

Hệ thống đã vận hành ổn định trên Web Studio qua hai kịch bản:
- **Kịch bản 1 (Chế độ `baseline`):** Hóa đơn siêu thị rõ nét được vẽ khung nhận dạng, phân loại đúng *Hóa đơn bán lẻ — Siêu thị*, trích xuất đủ 12 nhóm trường (gồm mặt hàng in 2 dòng) với 0 cảnh báo và xuất trực tiếp ra tệp Excel `.xlsx` (Hình 4.2).
- **Kịch bản 2 (Chế độ `agentic_vlm`, `include_trace_images = True`):** Hóa đơn chụp nghiêng/mờ bị lệch tổng tiền tự kích hoạt `Agentic Zoom` cắt mảnh vùng tổng tiền phóng đại `2×` đọc lại; các ca vượt ngưỡng thử hiển thị khung kiểm duyệt `HITL` kèm ảnh crop vùng lỗi để người dùng sửa nhanh và lưu mẫu vào kho `HERM` (Hình 4.3).

`[CHÈN HÌNH 4.2: Ảnh chụp màn hình Demo Kịch bản 1 — Hóa đơn bóc tách sạch 12 nhóm trường, trạng thái Hợp lệ và tệp Excel xuất ra]`

**Hình 4.2.** Kết quả demo bóc tách hóa đơn chuẩn và xuất bảng tính Excel

`[CHÈN HÌNH 4.3: Ảnh chụp màn hình Demo Kịch bản 2 — Khung Agentic Zoom & HITL Inspector hiển thị ảnh cắt vùng lỗi và lý do cảnh báo]`

**Hình 4.3.** Minh họa nhật ký Agentic Zoom cắt vùng nghi vấn và cảnh báo duyệt HITL

---

### Tóm tắt chương 4

Chương 4 đã thực nghiệm đối chứng ba cấu hình hệ thống bằng `scripts/run_ablation.py` (`allow_fallback = False`), cho thấy nhánh `baseline` đạt tốc độ ~2,6 giây/ảnh, còn vòng lặp `Agentic Zoom` giúp cải thiện đáng kể khả năng khôi phục `TOTAL_COST` và giảm lỗi toán học khi Lượt 1 có sai sót, kèm chốt an toàn `Best-State Rollback` và giao diện kiểm duyệt `HITL`.

---
---

# KẾT LUẬN *(~1 trang)*

Đồ án đã hoàn thành bốn mục tiêu đặt ra ở Chương 1 và xây dựng hoàn chỉnh phần mềm **VietReceipt AI** cho bài toán trích xuất thông tin hóa đơn bán lẻ tiếng Việt chạy cục bộ:
- Triển khai thành công mô-đun tiền xử lý thực địa `WildReceiptEnhancer` kết hợp `CoordinateMapper` bảo toàn nét chữ in nhiệt và ánh xạ ngược chính xác tọa độ về ảnh gốc.
- Xây dựng kiến trúc phần mềm tương thích ngược 100% (`Dual Compatibility`) theo Strategy/Adapter Pattern, hỗ trợ cấu hình phần cứng linh hoạt (CPU thuần, GPU phổ thông có xả VRAM `unload()` và máy chủ GPU ≥ 8GB VRAM) cùng kiểm soát thực nghiệm `allow_fallback = False`.
- Hiện thực hóa vòng lặp tự sửa lỗi `Validator-Guided Agentic Zoom` kết hợp chốt an toàn `Best-State Rollback` và giao diện chuyển duyệt `HITL`.
- Hoàn thiện ứng dụng `FastAPI` + `Web Studio` xuất Excel, kho ví dụ `HERM` và bộ kiểm thử hồi quy `pytest` đạt **132 / 132 ca vượt qua**.

**Hạn chế còn tồn tại:** Hóa đơn quá dài chụp thu nhỏ trong một khung ảnh bị mất chi tiết điểm ảnh gốc; hóa đơn viết tay tự do và hóa đơn GTGT khổ A4 nhiều trang nằm ngoài phạm vi tối ưu; và cần mở rộng chạy đối chứng `run_ablation.py` trên tập Test thực địa quy mô lớn.

**Hướng phát triển tiếp theo:** (1) Hoàn tất đánh giá quy mô lớn, đo kiểm thêm các VLM siêu nhỏ dưới 1B (`PaddleOCR-VL-0.9B`, `GLM-OCR`) và tinh chỉnh trọn vẹn `QLoRA`; (2) đóng gói hoàn chỉnh `Docker Compose` kèm hàng đợi xử lý lô bất đồng bộ; (3) phát triển ứng dụng di động hỗ trợ ghép ảnh hóa đơn dài và kết nối trực tiếp phần mềm kế toán.

---
---

# TÀI LIỆU THAM KHẢO *(Không đánh số trang — Sắp xếp A–Z chuẩn HUTECH)*

[1] Behrouz, A., Razaviyayn, M., Zhong, P. & Mirrokni, V. (2025). Nested Learning: The Illusion of Deep Learning Architectures. In Advances in Neural Information Processing Systems (NeurIPS 2025).

[2] Chính phủ nước Cộng hòa Xã hội Chủ nghĩa Việt Nam (2025). Nghị định số 70/2025/NĐ-CP ngày 20/03/2025 sửa đổi, bổ sung một số điều của Nghị định số 123/2020/NĐ-CP quy định về hóa đơn, chứng từ.

[3] Colvin, S. & Pydantic Contributors (2024). Pydantic V2 Documentation. https://docs.pydantic.dev/

[4] FastAPI / Ramírez, S. (2024). FastAPI Framework Documentation. https://fastapi.tiangolo.com/

[5] Gamma, E., Helm, R., Johnson, R. & Vlissides, J. (1994). Design Patterns: Elements of Reusable Object-Oriented Software. Addison-Wesley.

[6] Liao, M., Wan, Z., Yao, C., Chen, K. & Bai, X. (2020). Real-Time Scene Text Detection with Differentiable Binarization. In Proceedings of the AAAI Conference on Artificial Intelligence, vol. 34, pp. 11474–11481.

[7] PaddlePaddle Team (2025). PaddleOCR and PaddleOCR-VL Technical Documentation. https://github.com/PaddlePaddle/PaddleOCR

[8] Perot, V., Kang, K., Luisier, F., Su, G., Sun, X., Boppana, R. S., Wang, Z., Mu, J., Zhang, H. & Hua, N. (2024). LMDX: Language Model-based Document Information Extraction and Localization. In Findings of the Association for Computational Linguistics: ACL 2024, pp. 15140–15168.

[9] Pham, D. H., Nguyen, Q. H., Nguyen, H. T. & Le, A. D. (2022). An Efficient Method for Vietnamese Receipt Information Extraction. In Proceedings of the 6th International Conference on Green Technology and Sustainable Development (IEEE-GTSD 2022).

[10] Qwen Team (2025). Qwen2.5-VL Technical Report. arXiv preprint arXiv:2502.13923.

[11] Smith, R. (2007). An Overview of the Tesseract OCR Engine. In Proceedings of the 9th International Conference on Document Analysis and Recognition (ICDAR 2007), pp. 629–633.

[12] VietOCR Contributors (2020). VietOCR: AttentionOCR and TransformerOCR for Vietnamese. https://github.com/pbcquoc/vietocr

[13] Vu, X. S., Bui, Q. A., Nguyen, N. V., Nguyen, T. T. H. & Vu, T. (2021). MC-OCR Challenge: Mobile-Captured Image Document Recognition for Vietnamese Receipts. In Proceedings of the IEEE-RIVF International Conference on Computing and Communication Technologies (RIVF 2021), pp. 1–6.

[14] Zhipu AI / Z.ai (2026). GLM-OCR Technical Documentation. https://huggingface.co/zai-org/GLM-OCR

---
---

# PHỤ LỤC *(Không đánh số trang)*

## Phụ lục 1. Cấu trúc thư mục mã nguồn chính của hệ thống VietReceipt AI

```text
OCR_LLM_Vietnamese_Receipt_Extraction/
├── src/receipt_extraction/
│   ├── api/server.py                   # Dịch vụ FastAPI (POST /api/extract, /api/cms/save, /api/export/excel)
│   ├── preprocess/wild_enhancer.py     # WildReceiptEnhancer & CoordinateMapper
│   ├── ocr/
│   │   ├── base.py & factory.py        # BaseOCREngine, OCRResult & Factory
│   │   ├── vietocr_engine.py           # PaddleVietOCREngine & VietOCREngine
│   │   └── small_vlm_engine.py         # SmallVLMOCREngine (tối ưu VRAM, unload(), allow_fallback)
│   ├── extraction/                     # regex_baseline.py, llm_extractor.py, hybrid_extractor.py
│   ├── memory/cms_store.py             # Kho bộ nhớ truy hồi ví dụ lai (HERM)
│   ├── validation/receipt_validator.py # Kiểm định kế toán & detect_validation_anomalies()
│   ├── pipeline/agentic_loop.py        # AgenticSelfCorrectingPipeline & Best-State Rollback
│   ├── schemas/receipt.py              # Lược đồ Pydantic v2 (12 nhóm trường)
│   └── web/static/index.html           # Giao diện VietReceipt Web Studio
├── scripts/run_ablation.py             # Đánh giá đối chứng Ablation Study (allow_fallback=False)
└── tests/                              # Bộ kiểm thử tự động pytest (132/132 ca hồi quy cốt lõi)
```
