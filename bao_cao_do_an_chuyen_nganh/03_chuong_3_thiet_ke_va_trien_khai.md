# CHƯƠNG 3. THIẾT KẾ VÀ TRIỂN KHAI HỆ THỐNG *(~10 trang)*

---

## 3.1. PHÂN TÍCH YÊU CẦU VÀ KIẾN TRÚC TỔNG THỂ HỆ THỐNG

### 3.1.1. Yêu cầu chức năng và phi chức năng

Phần mềm **VietReceipt AI** được đặc tả nhằm đáp ứng đầy đủ quy trình số hóa hóa đơn bán lẻ tiếng Việt tại máy trạm nội bộ.

Về **yêu cầu chức năng**:
- Tiếp nhận ảnh hóa đơn (JPG, PNG, WEBP) qua giao diện web hoặc REST API, hỗ trợ nạp nhanh từ các kho mẫu kiểm thử.
- Cho phép bật/tắt tiền xử lý thực địa và chọn linh hoạt giữa ba chế độ suy luận (`baseline`, `vlm`, `agentic_vlm`).
- Nhận dạng văn bản kèm tọa độ khung chữ để hiển thị trực quan trên ảnh gốc; phân loại chứng từ theo hai trục (loại chứng từ và lĩnh vực) và trích xuất 12 nhóm trường JSON chuẩn hóa.
- Tự động kiểm định ràng buộc số học, kích hoạt vòng lặp cắt phóng vùng lỗi (`Agentic Zoom`) có chốt an toàn (`Best-State Rollback`) và chuyển ca khó sang duyệt con người (`HITL`).
- Cho phép chỉnh sửa trực tiếp từng trường/mặt hàng, lưu mẫu xác nhận vào kho `HERM` và xuất tệp Excel (`.xlsx`) hoặc JSON.

Về **yêu cầu phi chức năng**:
- **Tương thích ngược 100% (`Dual Compatibility`):** Mở rộng nhánh `Agentic VLM` không phá vỡ luồng chạy hay cấu trúc JSON mặc định của nhánh `Baseline`.
- **Thích ứng linh hoạt đa cấu hình phần cứng:** Tùy chỉnh theo năng lực thiết bị triển khai (CPU thuần, GPU phổ thông 4GB–6GB có xả VRAM tuần tự, hoặc máy chủ GPU ≥ 8GB VRAM).
- **Minh bạch thực nghiệm & dễ kiểm thử:** Chặn cơ chế dự phòng ngầm trong đánh giá (`allow_fallback = False`), ghi rõ `actual_engine_used` và bao phủ toàn bộ logic lõi bằng bộ test giả lập ngoại tuyến (`pytest`).

`[CHÈN HÌNH 3.1: Sơ đồ Use Case tổng thể của hệ thống VietReceipt AI với tác nhân Người dùng cuối / Kế toán và Hệ thống bên ngoài]`

**Hình 3.1.** Sơ đồ Use Case tổng thể của hệ thống VietReceipt AI

### 3.1.2. Kiến trúc phân tầng và cơ chế Dual Compatibility

Hệ thống tổ chức theo kiến trúc bốn tầng rời rạc kết hợp mẫu thiết kế *Strategy* và *Adapter* (Hình 3.2):
1. **Tầng trình bày (`Web Studio`):** Giao diện trang đơn (HTML5, TailwindCSS, Chart.js) giao tiếp hoàn toàn qua HTTP/JSON.
2. **Tầng cổng dịch vụ (`FastAPI Gateway`):** `src/receipt_extraction/api/server.py` xác thực ảnh đầu vào, định tuyến theo `mode` và xuất tệp Excel/JSON.
3. **Tầng điều phối (`AgenticSelfCorrectingPipeline`):** `src/receipt_extraction/pipeline/agentic_loop.py` điều khiển chạy tuyến tính (`baseline`/`vlm`) hoặc vòng lặp phản hồi chủ động (`agentic_vlm`).
4. **Tầng mô-đun lõi:** Gồm năm gói độc lập — tiền xử lý (`wild_enhancer.py`), OCR/VLM (`ocr/`), trích xuất (`extraction/`), kiểm định (`receipt_validator.py`) và bộ nhớ ví dụ (`cms_store.py`).

`[CHÈN HÌNH 3.2: Sơ đồ kiến trúc phân tầng của VietReceipt AI minh họa Strategy Pattern tách hai nhánh Baseline và Agentic VLM dùng chung Schema đầu ra JSON]`

**Hình 3.2.** Kiến trúc tổng thể hệ thống theo mẫu thiết kế Strategy và Adapter Pattern

**Bảng 3.1.** Đối chiếu ba chế độ vận hành của hệ thống và cơ chế tương thích ngược

| Chế độ (`mode`) | Tiền xử lý ảnh | Động cơ nhận dạng | Vòng lặp tự sửa lỗi | Trường mở rộng trong JSON |
| :--- | :--- | :--- | :--- | :--- |
| `baseline` *(mặc định)* | Chuẩn hóa cơ bản | Classic OCR (`PaddleOCR + VietOCR` hoặc `Tesseract 5`) | Không kích hoạt (`0 retry`) | Giữ nguyên 100% JSON cũ; không sinh `agentic_trace` |
| `vlm` | Tùy chọn `WildReceiptEnhancer` | `SmallVLMOCREngine` (xả VRAM trước pha LLM) | Không kích hoạt (`0 retry`) | Bổ sung tùy chọn `actual_engine_used` |
| `agentic_vlm` | Tùy chọn `WildReceiptEnhancer` + `CoordinateMapper` | `SmallVLMOCREngine` hoặc Classic OCR | `Agentic Zoom` (tối đa 2 lượt) + `Best-State Rollback` + `HITL` | Bổ sung tùy chọn `actual_engine_used` và `agentic_trace` |

---

## 3.2. THIẾT KẾ MÔ-ĐUN TIỀN XỬ LÝ THỰC ĐỊA VÀ ÁNH XẠ TỌA ĐỘ

### 3.2.1. Luồng xử lý trong `WildReceiptEnhancer`

Mô-đun `src/receipt_extraction/preprocess/wild_enhancer.py` đóng gói độc lập và bật/tắt qua cờ `enable_wild_preprocessing`, gồm bốn bước tuần tự: (1) chuẩn hóa hướng đọc EXIF và tự xoay 90° nếu hóa đơn nằm ngang; (2) chỉnh phối cảnh 4 góc bằng `detect_receipt_quad()` — tự động từ chối nắn phối cảnh nếu hóa đơn đã gần thẳng hoặc góc dưới-phải bị bóng che khuyết (tránh cắt mất dòng tổng tiền) và chuyển sang `smart_margin_crop()` cắt nền thừa an toàn; (3) khử cong dọc cơ bản theo đường cong đa thức `y_offset_curve` qua `cv2.remap`; (4) khử bóng đổ nền và tăng tương phản `CLAHE` (`clipLimit = 2.2`) trên kênh `L` của không gian màu `LAB` để giữ rõ nét chữ in nhiệt mảnh.

### 3.2.2. Cài đặt `CoordinateMapper` ánh xạ ngược tọa độ

Lớp `CoordinateMapper` lưu tuần tự từng bước biến đổi hình học (`_TransformStep`) ngay khi áp dụng: xoay `90°`, ma trận nghịch đảo phối cảnh `H⁻¹` (`3 × 3`, `float64`), ma trận nghịch đảo cắt biên `M⁻¹` (`Affine 2 × 3`) và vector độ lệch dọc `y_offset_curve`. Khi cần cắt vùng lỗi trên ảnh gốc, `map_bbox_to_original()` duyệt ngược danh sách bước biến đổi cho bốn đỉnh khung bao rồi giới hạn biên (`clamping`) trong `[0, orig_width]` × `[0, orig_height]`, đảm bảo thao tác cắt ảnh luôn chính xác và an toàn chỉ số mảng.

---

## 3.3. THIẾT KẾ TẦNG OCR ĐA CHẾ ĐỘ VÀ QUẢN LÝ TÀI NGUYÊN PHẦN CỨNG LINH HOẠT

### 3.3.1. Chuẩn hóa giao diện `BaseOCREngine` và `SmallVLMOCREngine`

Mọi động cơ OCR/VLM kế thừa chung `BaseOCREngine` (`src/receipt_extraction/ocr/base.py`) và trả về thực thể `OCRResult` chuẩn hóa (Bảng 3.2). Riêng `SmallVLMOCREngine` (`src/receipt_extraction/ocr/small_vlm_engine.py`) bổ sung hai cơ chế xử lý an toàn: tự nhận diện và quy đổi mọi định dạng tọa độ VLM (`[0, 1]`, `[0, 1000]`, pixel) về **tọa độ pixel tuyệt đối** theo kích thước ảnh đầu vào; và bộ phân tích cú pháp an toàn xử lý mượt các phản hồi bọc code fence (` ```json `) hoặc thiếu `bbox` cục bộ mà không gây lỗi dừng chương trình.

**Bảng 3.2.** Đặc tả các lớp động cơ nhận dạng kế thừa giao diện BaseOCREngine

| Lớp động cơ (`Class`) | Công nghệ lõi | Đầu ra chuẩn hóa | Vai trò trong hệ thống |
| :--- | :--- | :--- | :--- |
| `TesseractOCREngine` | Tesseract 5 (gói `vie`) | `OCRLine` + `bounding_box` pixel | Mốc đối chứng tốc độ cao trên CPU và dự phòng nhẹ |
| `VietOCREngine` | Phát hiện OpenCV/Tesseract + VietOCR (`vgg_seq2seq` / `vgg_transformer`) | `OCRLine` + độ tin cậy | Nhận dạng tiếng Việt có dấu ngoại tuyến |
| `PaddleVietOCREngine` | PaddleOCR (detector DB tương thích API 2.x/3.x) + VietOCR | `OCRLine` + khung dòng nghiêng | Động cơ Classic OCR chính của nhánh `Baseline` |
| `SmallVLMOCREngine` | Ollama VLM (`Qwen2.5-VL-3B-Instruct`, mở rộng `PaddleOCR-VL-0.9B` / `GLM-OCR`) | `markdown_text` + `OCRLine` + tọa độ pixel | Nhánh đọc bố cục 2D sâu cho `vlm` và `agentic_vlm` |

### 3.3.2. Kiểm soát chống fallback ngầm và cấu hình phần cứng thích ứng

Để đảm bảo tính trung thực khi đánh giá, `SmallVLMOCREngine` cung cấp cờ `allow_fallback`: đặt `True` ở chế độ Web/Demo (tự chuyển về Classic OCR nếu thiếu Ollama và ghi nhận `actual_engine_used`), nhưng khóa cứng `False` trong `scripts/run_ablation.py` để báo lỗi dừng ngay thay vì chạy ngầm Classic OCR.

Về quản lý tài nguyên, hệ thống không bó cứng ở một cấu hình máy đơn lẻ mà điều chỉnh tự động theo tham số `vlm_max_vram_gb` và `mode`:
- **Hồ sơ nhẹ (CPU thuần / máy văn phòng):** Chạy nhánh `Baseline` (Classic OCR + Regex/LLM lượng tử hóa trên CPU), không yêu cầu card đồ họa rời.
- **Hồ sơ GPU phổ thông (`vlm_max_vram_gb <= 6.0`, tiết kiệm sâu khi `<= 4.5`):** Giới hạn cạnh dài ảnh (`768px` – `960px`), đặt `num_ctx = 3072`, `num_predict = 768`, `repeat_penalty = 1.15`; chủ động đẩy mô hình cũ qua `/api/ps` trước khi nạp VLM và gọi `unload()` (`keep_alive = 0` + `torch.cuda.empty_cache()`) ngay sau pha VLM để nhường trọn VRAM cho LLM `Qwen2.5-1.5B-Instruct`.
- **Hồ sơ máy trạm / máy chủ (`vlm_max_vram_gb >= 8.0`):** Nâng độ phân giải ảnh và giữ ấm mô hình (`keep_alive` dài hơn) trên GPU nhằm giảm độ trễ khởi nạp khi xử lý nhiều chứng từ liên tiếp.

---

## 3.4. THIẾT KẾ VÒNG LẶP TỰ SỬA LỖI CHỦ ĐỘNG VÀ KIỂM ĐỊNH DỮ LIỆU

### 3.4.1. Mở rộng bộ kiểm định `receipt_validator.py`

Bên cạnh hàm `validate_receipt_data()` cũ, nhóm bổ sung `detect_validation_anomalies()` trả về danh sách `ValidationAnomaly` gồm mã lỗi (`ARITHMETIC_MISMATCH_TOTAL`, `ITEM_MATH_MISMATCH`, `MISSING_TOTAL_COST`, `LOW_OCR_CONFIDENCE`), trường nghi vấn và tọa độ khung bao `suspect_bboxes` đối chiếu từ `ocr_result.lines`. Khi thiếu hoàn toàn `total_cost` hoặc không khớp trực tiếp `bbox` nào, bộ phát hiện tìm dòng chứa từ khóa neo (*tổng, cộng, thanh toán, total*) hoặc dự phòng khoanh vùng **30% đáy hóa đơn** để vòng lặp Zoom vẫn cắt đúng khu vực cần đọc lại.

### 3.4.2. Điều phối vòng lặp trong `AgenticSelfCorrectingPipeline`

Lớp `AgenticSelfCorrectingPipeline` (`src/receipt_extraction/pipeline/agentic_loop.py`) điều phối vòng lặp phản hồi đóng theo sơ đồ tuần tự ở Hình 3.3:
1. **Lượt 1 (Global Pass):** Tiền xử lý thực địa → OCR/VLM toàn ảnh → `unload()` VRAM → trích xuất lai (kết hợp truy xuất `HERM`) → `sanitize_and_ground_receipt_data()` và `detect_validation_anomalies()`. Nếu không có lỗi hành động, dừng ngay (`0 retry`).
2. **Lượt 2 đến `max_retries` (Active Agentic Zoom):** Dùng `CoordinateMapper` ánh xạ ngược tọa độ vùng lỗi về ảnh gốc → mở rộng lề `12%` → cắt, phóng đại `2×` và làm nét → chạy OCR/VLM đọc lại riêng mảnh ảnh → gọi `unload()` VRAM → ghép văn bản đọc lại cùng thông báo lỗi toán học gửi LLM tự sửa JSON.
3. **Chốt chặn `Best-State Rollback` và đẩy `HITL`:** Chấm điểm phạt bằng `score_extraction_state()` theo công thức `(2.3)` ở Chương 2; chỉ cập nhật nếu điểm phạt giảm nghiêm ngặt và qua kiểm tra grounding, ngược lại khôi phục trạng thái tốt nhất trước đó. Nếu hết `max_retries` (mặc định 2 lượt) vẫn còn cảnh báo, gắn cờ `needs_human_review = True` kèm `agentic_trace` (mặc định chỉ lưu tọa độ, lý do và text đọc lại; chỉ đính kèm ảnh crop `base64` khi bật `include_trace_images = True`).

`[CHÈN HÌNH 3.3: Sơ đồ tuần tự (Sequence Diagram) của vòng lặp Validator-Guided Agentic Zoom và Best-State Rollback giữa các thành phần Pipeline, CoordinateMapper, SmallVLMOCREngine, LLMExtractor và ReceiptValidator]`

**Hình 3.3.** Sơ đồ tuần tự vòng lặp Validator-Guided Agentic Zoom và Best-State Rollback

---

## 3.5. THIẾT KẾ API, LƯỢC ĐỒ JSON VÀ GIAO DIỆN WEB STUDIO

### 3.5.1. Thiết kế RESTful API và lược đồ JSON 12 nhóm trường

Tầng dịch vụ `FastAPI` (`src/receipt_extraction/api/server.py`) cung cấp các điểm cuối chính: `GET /api/status` (trạng thái hệ thống), `GET /api/samples` và `GET /api/samples/{filename}` (duyệt ảnh mẫu có chống path traversal bằng `Path(filename).name`), `POST /api/extract` (nhận ảnh cùng 3 tham số Form tùy chọn `mode`, `enable_preprocessing`, `include_trace_images` giữ tương thích ngược 100% cho `baseline`), `POST /api/cms/save` (lưu mẫu đã xác nhận vào kho `HERM`) và `POST /api/export/excel` (xuất bảng tính `.xlsx` bằng `openpyxl`). Dữ liệu trả về tuân thủ đối tượng Pydantic `ReceiptData` gồm **12 nhóm trường** (Bảng 3.3).

**Bảng 3.3.** Lược đồ dữ liệu chuẩn hóa gồm 12 nhóm trường của hóa đơn bán lẻ Việt Nam

| Nhóm | Tên trường JSON | Kiểu dữ liệu | Ý nghĩa nghiệp vụ |
| :---: | :--- | :--- | :--- |
| 1–6 | `seller_name`, `seller_address`, `seller_phone`, `tax_id`, `invoice_number`, `timestamp` | `Optional[str]` | Thông tin định danh đơn vị bán, mã số thuế, số phiếu và thời gian giao dịch |
| 7–10 | `subtotal`, `discount`, `vat_amount`, `total_cost` | `Optional[int]` | Các chỉ tiêu tiền tệ VNĐ (tạm tính, giảm giá, VAT và tổng thanh toán) |
| 11 | `payment_method` | `Optional[str]` | Phương thức thanh toán (Tiền mặt, Chuyển khoản, Thẻ, Ví điện tử) |
| 12 | `items` | `List[ReceiptItem]` | Nhóm danh sách mặt hàng; mỗi dòng gồm 4 trường con: `item_name`, `quantity`, `unit_price`, `total_price` |

### 3.5.2. Giao diện Web Studio và kiến trúc đóng gói triển khai

Giao diện **VietReceipt Web Studio** (`index.html`, Hình 3.4) bố cục hai cột: bên trái hiển thị ảnh chứng từ gốc có khung bao OCR bật/tắt được và bộ chọn chế độ xử lý; bên phải hiển thị bốn ô tóm tắt tiền tệ, nhãn phân loại hai trục, bảng chỉnh sửa nhanh 12 nhóm trường, khung kiểm duyệt vùng ảnh cắt `Agentic Zoom` (HITL), tab biểu đồ đối chứng và nút xuất Excel. Về triển khai máy chủ nội bộ, hệ thống được định hướng đóng gói thành hai dịch vụ độc lập qua **Docker Compose** gồm container `vietreceipt-api` (cổng `8000`) kết nối mạng nội bộ với container `ollama` (cổng `11434`, gắn ổ đĩa trọng số cục bộ).

`[CHÈN HÌNH 3.4: Ảnh chụp màn hình giao diện VietReceipt Web Studio hiển thị hóa đơn có khung nhận dạng bên trái và dữ liệu 12 nhóm trường bên phải]`

**Hình 3.4.** Giao diện chính của VietReceipt Web Studio

---

## 3.6. XÂY DỰNG HỆ THỐNG KIỂM THỬ TỰ ĐỘNG (`PYTEST`)

### 3.6.1. Chiến lược kiểm thử đơn vị ngoại tuyến (Mocked Unit Testing)

Nhóm xây dựng bộ kiểm thử đơn vị ngoại tuyến bằng `pytest` giả lập phản hồi mô hình để kiểm chứng nhanh toàn bộ logic mới mà không cần tải trọng số mạng:
- `test_wild_enhancer.py`: Kiểm tra độ chính xác ánh xạ ngược tọa độ vòng lặp (*round-trip*) và kiểm tra từ chối nắn phối cảnh khi góc tổng tiền bị che bóng.
- `test_small_vlm_engine.py`: Kiểm tra quy đổi tọa độ đa thang đo về pixel, parser an toàn, thực thi nghiêm ngặt `allow_fallback = False` và gọi `unload()`.
- `test_agentic_loop.py` và `test_api_and_ablation.py`: Kiểm chứng đủ 5 kịch bản vòng lặp (`baseline`, dừng lượt 1, Zoom sửa đúng lượt 2, `Best-State Rollback` + `HITL`, `include_trace_images`) cùng endpoint `POST /api/extract` và logic tính chỉ số trong `run_ablation.py`.

### 3.6.2. Kiểm thử hồi quy tương thích ngược

Mỗi khi bổ sung hoặc tối ưu một mô-đun mới trong nhánh `Agentic VLM`, toàn bộ bộ kiểm thử hồi quy của nhánh `Baseline` cũ đều được chạy lại đồng bộ trên ba nhóm tệp kiểm thử cốt lõi:
- Nhóm tiền xử lý và lược đồ dữ liệu (`test_preprocessor.py`, `test_schema.py`).
- Nhóm trích xuất, bộ nhớ và phân loại (`test_regex_baseline.py`, `test_cms_and_llm_extractor.py`, `test_receipt_classifier.py`).
- Nhóm kiểm định, dịch vụ API và xuất báo cáo (`test_validator.py`, `test_web_export_and_ablation.py`, `test_fastapi_studio_and_fixes.py`).

Kết quả kiểm thử hồi quy gần nhất ghi nhận **132 / 132 ca kiểm thử logic, API, tiền xử lý, trích xuất, kiểm định và vòng lặp Agentic đều đạt 100%**, xác nhận tính ổn định và tương thích ngược của toàn bộ hệ thống.

---

### Tóm tắt chương 3

Chương 3 đã trình bày đầy đủ phân tích yêu cầu, kiến trúc phân tầng `Dual Compatibility`, thiết kế `WildReceiptEnhancer` & `CoordinateMapper`, `SmallVLMOCREngine` thích ứng ba hồ sơ phần cứng, vòng lặp `AgenticSelfCorrectingPipeline`, REST API `POST /api/extract`, Web Studio và bộ 132 ca kiểm thử `pytest`. Chương 4 trình bày kịch bản thực nghiệm và đánh giá định lượng kết quả hệ thống.
