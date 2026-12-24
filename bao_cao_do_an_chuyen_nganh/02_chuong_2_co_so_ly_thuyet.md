# CHƯƠNG 2. CƠ SỞ LÝ THUYẾT *(~8 trang)*

---

## 2.1. CÁC GIẢI PHÁP VÀ CÔNG TRÌNH NGHIÊN CỨU LIÊN QUAN

### 2.1.1. Phân loại các nhóm giải pháp bóc tách hóa đơn hiện nay

Các giải pháp số hóa hóa đơn bán lẻ hiện nay chia thành bốn hướng tiếp cận chính tùy theo cách kết hợp tầng nhận dạng thị giác và tầng trích xuất ngữ nghĩa (Bảng 2.1).

**Bảng 2.1.** Phân loại và đối chiếu các nhóm giải pháp bóc tách hóa đơn hiện nay

| Nhóm giải pháp | Đại diện tiêu biểu | Ưu điểm nổi bật | Hạn chế khi áp dụng thực tế |
| :--- | :--- | :--- | :--- |
| OCR cổ điển + Regex | Tesseract, PaddleOCR + luật Regex | Chạy rất nhanh trên CPU; tiêu tốn ít bộ nhớ | Dễ gãy khi đổi mẫu phiếu, in 2 dòng/món hoặc ảnh chụp xiên |
| OCR + LLM cục bộ tuyến tính | PaddleOCR/VietOCR + Qwen2.5-1.5B | Hiểu linh hoạt nhiều mẫu POS; không tốn phí API theo lượt | Lỗi đọc nhầm chữ số ở OCR lan truyền thẳng sang đầu ra |
| Dịch vụ VLM đám mây qua API | GPT-4o, Gemini Pro, API thương mại | Đọc tốt bố cục phức tạp; triển khai ban đầu nhanh | Phát sinh chi phí lũy tiến; gửi ảnh tài chính ra ngoài; còn rủi ro ảo giác |
| Small Document VLM (0.8B–3B) | Qwen2.5-VL-3B, PaddleOCR-VL-0.9B, GLM-OCR | Đọc trực tiếp ảnh ra Markdown/JSON; triển khai cục bộ được | Chính xác giảm mạnh trên ảnh chụp thực địa xấu; dễ lặp chuỗi nếu thiếu hậu kiểm |

*Nguồn: Nhóm tổng hợp từ khảo sát tài liệu kỹ thuật [8], [10], [14] và thử nghiệm trên hóa đơn bán lẻ tiếng Việt.*

VietReceipt AI dung hòa ưu điểm của nhóm thứ hai và nhóm thứ tư: giữ nhánh Classic OCR làm đường cơ sở tốc độ cao (`Baseline`), mở rộng thêm tùy chọn Small Document VLM qua giao diện chung, và bổ sung vòng lặp tự cắt phóng vùng lỗi để xử lý triệt để điểm nghẽn lan truyền lỗi OCR.

### 2.1.2. Chuẩn dữ liệu MC-OCR 2021 và biểu diễn bố cục LMDX

Trong miền hóa đơn tiếng Việt, bộ dữ liệu *MC-OCR 2021* của Vu cùng cộng sự [13] (1.155 ảnh chụp bằng điện thoại) và nghiên cứu kế tiếp của Pham cùng cộng sự [9] khẳng định hai điểm quan trọng: tiền xử lý hình học bảo toàn nét chữ quyết định trực tiếp đến tỷ lệ lỗi ký tự (`CER`), đồng thời chỉ số đọc chữ thuần túy chưa đủ phản ánh độ đúng đắn kế toán của các trường tiền tệ.

Để truyền đạt quan hệ hàng – cột cho mô hình ngôn ngữ vốn chỉ xử lý văn bản tuần tự, Perot cùng cộng sự giới thiệu phương pháp *LMDX* [8]: lượng tử hóa tọa độ khung bao từ kết quả OCR về lưới `[0, 1000]` đưa vào đầu vào LLM và yêu cầu mô hình sinh kèm định danh tọa độ ở đầu ra để định vị thực thể. Trong VietReceipt AI, nhóm kế thừa phần mã hóa tọa độ `[0, 1000]` ở đầu vào kết hợp gom cụm dải hàng theo độ chồng lấp trục dọc (`Y-overlap`), nhưng lược bỏ việc bắt LLM nhỏ 1.5B tự sinh tọa độ ở đầu ra mà thay bằng bước đối chiếu hậu kiểm xác định trực tiếp trên danh sách dòng OCR (`post-hoc grounding`).

### 2.1.3. Xu hướng Small Document VLM và bài toán ảnh chụp thực địa

Các mô hình VLM chuyên biệt tài liệu cỡ nhỏ (`Qwen2.5-VL-3B-Instruct` [10], `PaddleOCR-VL-0.9B` [7], `GLM-OCR` [14]) cho phép đọc trực tiếp ảnh trang tài liệu sang định dạng có cấu trúc ngay trên phần cứng cục bộ. Tuy nhiên, các phép đo trên tập ảnh thực địa như *Wild-OmniDocBench* cho thấy chất lượng nhận dạng có thể giảm mạnh từ trên 90% (bản scan sạch) xuống quanh ~72% khi gặp ảnh chụp nghiêng, đổ bóng hoặc cong giấy, kèm nguy cơ lặp chữ hay ảo giác chữ số. Đây là căn cứ để nhóm thiết kế kết hợp tiền xử lý thực địa `WildReceiptEnhancer` với vòng lặp tự sửa lỗi dẫn hướng bởi kiểm định kế toán.

---

## 2.2. TIỀN XỬ LÝ ẢNH TÀI LIỆU THỰC ĐỊA VÀ ÁNH XẠ TỌA ĐỘ

### 2.2.1. Chuẩn hóa hình học và biến đổi phối cảnh bằng Homography

Ảnh chụp hóa đơn di động thường sai hướng đọc theo cờ EXIF hoặc bị nghiêng phối cảnh. Khi bốn góc hóa đơn nằm trên mặt phẳng nghiêng, ánh xạ giữa điểm ảnh gốc `(x, y)` và điểm ảnh đã nắn thẳng `(x', y')` được mô tả bằng phép **biến đổi phối cảnh bốn điểm qua ma trận Homography** `H` kích thước `3 × 3`:

`[u, v, w]ᵀ = H · [x, y, 1]ᵀ`,   với `x' = u / w`,   `y' = v / w`   (2.1)

Với phiếu in nhiệt bị cong nhẹ theo phương dọc, phép khử cong cơ bản dịch chuyển tung độ từng cột ảnh theo đường cong đa thức một chiều `y_dst = y_src − Δy(x)`. Đặc biệt, hệ thống chỉ áp dụng biến đổi phối cảnh khi tứ giác biên đủ tin cậy; nếu góc dưới bên phải bị bóng che khuyết, thuật toán chủ động từ chối nắn phối cảnh và chuyển sang cắt biên an toàn để không làm mất dòng tổng thanh toán.

### 2.2.2. Cân bằng sáng bảo toàn nét chữ và ánh xạ ngược tọa độ

Thay vì nhị phân hóa trắng – đen cứng (dễ tẩy trắng chữ in nhiệt mờ), hệ thống chuyển ảnh sang không gian màu `LAB`, khử bóng đổ nền bằng phép đóng hình thái học và tăng cường tương phản cục bộ bằng `CLAHE` chỉ trên kênh độ sáng `L`.

Để bước tự sửa lỗi có thể cắt lại đúng vùng chữ trên **ảnh gốc độ phân giải cao**, mọi phép biến đổi hình học được ghi tuần tự vào `CoordinateMapper`. Khi cần quy đổi ngược tọa độ `(x', y')`, bộ ánh xạ duyệt ngược chuỗi bước: nhân ma trận nghịch đảo `H⁻¹` cho Homography, `M⁻¹` cho phép cắt `Affine`, cộng bù `y_src = y_dst + Δy(x)` cho bước khử cong dọc một chiều và giới hạn biên (`clamping`) trong kích thước ảnh gốc (Hình 2.1).

`[CHÈN HÌNH 2.1: Minh họa ảnh hóa đơn gốc bị nghiêng/đổ bóng → sau tiền xử lý WildReceiptEnhancer → ánh xạ ngược khung bao vùng Tổng tiền về ảnh gốc để cắt phóng]`

**Hình 2.1.** Minh họa tiền xử lý ảnh bảo toàn nét chữ và ánh xạ ngược tọa độ vùng lỗi

---

## 2.3. NHẬN DẠNG VĂN BẢN ĐA CHẾ ĐỘ (CLASSIC OCR VÀ SMALL DOCUMENT VLM)

### 2.3.1. Kiến trúc Classic OCR chuyên biệt tiếng Việt

Nhánh nhận dạng cổ điển tách thành hai chặng để đạt tốc độ cao trên cả CPU lẫn GPU:
- **Phát hiện vùng chữ:** Sử dụng bộ phát hiện dựa trên thuật toán nhị phân hóa khả vi **DB (Differentiable Binarization)** [6] trong thư viện *PaddleOCR* (qua lớp tương thích API 2.x/3.x với `lang="vi"`), bao sát tốt các dòng chữ hơi nghiêng.
- **Nhận dạng tiếng Việt có dấu:** Các dòng chữ cắt ra được đưa vào *VietOCR* [12] (hỗ trợ trọng số cục bộ `vgg_seq2seq` mặc định và `vgg_transformer` tùy chọn). Ngoài ra, *Tesseract 5* [11] (gói `vie`) được tích hợp làm mốc đối chứng cơ sở và phương án dự phòng cực nhẹ trên CPU.

### 2.3.2. Small Document VLM và phân tách vai trò với LLM

Ở nhánh nhận dạng trực quan, đồ án tích hợp **`Qwen2.5-VL-3B-Instruct`** [10] chạy lượng tử hóa cục bộ qua Ollama (thuộc nhóm danh định 3B với tổng quy mô thực tế khoảng **3,75 tỷ tham số** tính cả bộ mã hóa thị giác ViT ~0,67 tỷ tham số). Các mô hình VLM tài liệu dưới 1 tỷ tham số như `PaddleOCR-VL-0.9B` [7] hay `GLM-OCR` [14] được hỗ trợ sẵn ở mức giao diện Adapter để đối chứng mở rộng.

Hệ thống **tách rõ vai trò giữa VLM và LLM**: VLM chỉ làm nhiệm vụ tri giác hình ảnh và khôi phục bố cục hai chiều (văn bản/Markdown + tọa độ), còn **LLM (`Qwen2.5-1.5B-Instruct`)** đảm nhận chuẩn hóa ngữ nghĩa sang lược đồ 12 nhóm trường, tích hợp ngữ cảnh ví dụ và xử lý logic sửa lỗi. Cách tách vai giúp cả nhánh Classic OCR và nhánh VLM dùng chung một luồng hậu xử lý thống nhất, đồng thời giảm mạnh chi phí VRAM ở bước hợp nhất văn bản đọc lại của `Agentic Zoom`.

---

## 2.4. TRÍCH XUẤT CÓ CẤU TRÚC, BỘ NHỚ TRUY HỒI VÀ KIỂM ĐỊNH TỰ SỬA LỖI

### 2.4.1. Trích xuất Hybrid và Bộ nhớ truy hồi ví dụ lai (HERM)

Văn bản OCR sau khi gom cụm hàng ngang và phân tách cột được định tuyến theo cơ chế lai (**Hybrid Routing**): mẫu hóa đơn rõ nét đi qua bộ luật `RegexBaselineExtractor` (có luật riêng cho hóa đơn siêu thị 2 dòng/món); mẫu nhiễu hoặc thiếu trường được chuyển sang `Qwen2.5-1.5B-Instruct`.

Lấy cảm hứng từ nguyên lý phân tách tần số thích nghi của *Nested Learning* [1] nhưng giữ nguyên trọng số mạng nơ-ron không thay đổi lúc suy luận, nhóm xây dựng kho **Bộ nhớ truy hồi ví dụ lai (`HERM`)** bên ngoài mô hình. Khi người dùng xác nhận bản sửa trên giao diện, mẫu mới được lưu vào kho ví dụ; ở các lần quét sau, hệ thống truy xuất `k` mẫu *few-shot* gần nhất dựa trên tổ hợp độ tương đồng ký tự 3-gram và điểm liên kết từ ma trận tuyến tính `M_t` (kích thước `128 × 128`) cập nhật theo quy tắc Delta:

`M_t = M_{t-1} · (I − η · k_t · k_tᵀ) + η · v_t · k_tᵀ`   (2.2)

trong đó `k_t`, `v_t` là vector đặc trưng chuẩn hóa `L2` của văn bản OCR và JSON đích, `η ∈ (0, 1]` là bước cập nhật.

### 2.4.2. Kiểm định kế toán, hàm phạt `Best-State Rollback` và HITL

Mọi JSON đầu ra đều được xác thực kiểu dữ liệu bằng *Pydantic v2* [3] và kiểm tra ràng buộc số học theo hai biến thể phổ biến tại Việt Nam: giá bán chưa gồm thuế (`Tạm tính − Giảm giá + VAT ≈ Tổng thanh toán`) và giá siêu thị đã gồm thuế (`Tổng thành tiền các món − Giảm giá ≈ Tổng thanh toán`). Nguyên tắc cốt lõi là `Validator` **chỉ phát hiện bất thường và đối chiếu grounding trên văn bản OCR, tuyệt đối không tự suy đoán chữ số bằng phép tính đại số ngược**.

Khi vòng lặp `Agentic Zoom` đọc lại vùng lỗi và yêu cầu LLM cập nhật JSON, mỗi trạng thái `S` được chấm điểm phạt `P(S)` (càng nhỏ càng tốt):

`P(S) = 10 · N_err + 5 · N_math + 2 · N_warn + 0,5 · N_info − 0,02 · N_filled`   (2.3)

trong đó `N_err`, `N_math`, `N_warn`, `N_info` lần lượt là số lỗi nghiêm trọng, cảnh báo toán học, cảnh báo khác và ghi chú thông tin; `N_filled` là số nhóm trường điền hợp lệ. Bản cập nhật ở lượt `r` chỉ được chấp nhận thay thế trạng thái tốt nhất `S_best` khi `P(S_r) < P(S_best)` đồng thời có căn cứ văn bản (*grounding*), độ tin cậy OCR phù hợp và không làm xáo trộn các trường đã đúng. Nếu không đạt, **Best-State Rollback** khôi phục `S_best`; nếu hết `max_retries` lượt vẫn còn cảnh báo, hệ thống gắn cờ `needs_human_review = True` chuyển sang duyệt con người (`HITL`).

---

## 2.5. KIẾN TRÚC PHẦN MỀM TƯƠNG THÍCH NGƯỢC VÀ TRIỂN KHAI CỤC BỘ

### 2.5.1. Mẫu thiết kế Strategy / Adapter đảm bảo Dual Compatibility

Để nâng cấp lên nhánh `Agentic VLM` mà không phá vỡ luồng `Baseline` cũ, phần mềm áp dụng hai mẫu thiết kế chuẩn [5]:
- **Adapter Pattern:** Mọi động cơ OCR/VLM kế thừa chung giao diện `BaseOCREngine` và trả về đối tượng thống nhất `OCRResult` (gồm tọa độ pixel tuyệt đối và trường `actual_engine_used`).
- **Strategy Pattern:** Bộ điều phối chọn luồng thực thi theo tham số `mode` (`baseline`, `vlm`, `agentic_vlm`), giữ nguyên 100% lược đồ JSON cũ cho client `baseline` và chỉ mở rộng các trường truy vết dưới dạng tùy chọn.

### 2.5.2. Dịch vụ FastAPI, điều phối tài nguyên thích ứng và kiểm thử `pytest`

Tầng dịch vụ sử dụng **FastAPI** [4] kết hợp *Pydantic v2* để tự động xác thực đầu vào/đầu ra và sinh tài liệu OpenAPI. Khi triển khai cục bộ, cần phân biệt dung lượng tệp trọng số trên đĩa với VRAM thực thi (gồm trọng số nạp, bộ đệm kích hoạt thị giác, *KV cache* theo `num_ctx` và CUDA runtime). Hệ thống áp dụng chiến lược điều phối tài nguyên thích ứng: giữ ấm mô hình trên máy chủ GPU ≥ 8GB VRAM; kích hoạt giải phóng tuần tự `unload()` (`keep_alive = 0`, `torch.cuda.empty_cache()`) trên laptop GPU phổ thông 4GB–6GB; và hỗ trợ nhánh Classic OCR chạy thuần CPU trên máy văn phòng. Toàn bộ logic lõi được kiểm chứng tự động bằng bộ kiểm thử giả lập ngoại tuyến viết trên `pytest`.

---

### Tóm tắt chương 2

Chương 2 đã tổng hợp bốn nhóm giải pháp hiện hành, các công trình nền tảng (MC-OCR 2021, LMDX, Small Document VLM) cùng cơ sở toán học của biến đổi phối cảnh `(2.1)`, cập nhật bộ nhớ `(2.2)` và hàm phạt `Best-State Rollback` `(2.3)`. Các nguyên lý kỹ thuật phần mềm (Strategy/Adapter Pattern, quản lý tài nguyên thích ứng, kiểm thử `pytest`) là nền tảng trực tiếp cho bản thiết kế chi tiết tại Chương 3.
