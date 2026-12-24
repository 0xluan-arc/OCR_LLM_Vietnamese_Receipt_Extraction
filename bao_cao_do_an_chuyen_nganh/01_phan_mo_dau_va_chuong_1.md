# BÁO CÁO ĐỒ ÁN CHUYÊN NGÀNH — PHẦN MỞ ĐẦU & CHƯƠNG 1

## TRANG BÌA CHÍNH

## TRANG BÌA PHỤ

## LỜI CẢM ƠN *(Trang i)*

Trong quá trình thực hiện Đồ án Chuyên ngành với đề tài *"Ứng dụng OCR kết hợp mô hình ngôn ngữ lớn để trích xuất thông tin trên ảnh hóa đơn bán lẻ Việt Nam"*, nhóm thực hiện đã nhận được nhiều định hướng chuyên môn và góp ý thiết thực từ giảng viên cũng như nhà trường.

Trước hết, ba thành viên trong nhóm gửi lời cảm ơn tới **ThS. Nguyễn Hữu Trung** — giảng viên trực tiếp hướng dẫn đề tài. Những góp ý sát sao của giảng viên từ bước chốt phạm vi bài toán, thiết kế kiến trúc phần mềm tương thích ngược đến cách tổ chức đánh giá thực nghiệm đã giúp nhóm hoàn thiện sản phẩm đúng tiến độ.

Nhóm cũng cảm ơn **Khoa Công nghệ Thông tin, Trường Đại học Công nghệ TP. Hồ Chí Minh (HUTECH)** cùng quý giảng viên các học phần về kỹ thuật phần mềm, xử lý ảnh và trí tuệ nhân tạo đã trang bị nền tảng kiến thức trực tiếp cho quá trình lập trình và kiểm thử hệ thống.

Do thời gian và điều kiện thực nghiệm còn giới hạn, báo cáo khó tránh khỏi thiếu sót. Nhóm rất mong nhận được góp ý của giảng viên và hội đồng để tiếp tục hoàn thiện sản phẩm.

*TP. Hồ Chí Minh, tháng ... năm 2026*  
*Nhóm sinh viên thực hiện*

---

## LỜI CAM ĐOAN *(Trang ii)*

Ba thành viên thực hiện đề tài gồm **Nguyễn Minh Luân** (MSSV: 2380601293), **Đặng Thanh Hòa** (MSSV: 2380614931) và **Nguyễn Thành Trung** (MSSV: 2380602370), lớp **23DTHB3**, chuyên ngành Công nghệ Phần mềm, xin xác nhận báo cáo và mã nguồn hệ thống **VietReceipt AI** là kết quả làm việc trực tiếp của nhóm dưới sự hướng dẫn của **ThS. Nguyễn Hữu Trung**.

Mọi thư viện mã nguồn mở, tập dữ liệu công khai (*MC-OCR 2021*), mô hình học sâu và tài liệu nghiên cứu kế thừa đều được trích dẫn rõ nguồn trong Danh mục Tài liệu tham khảo. Các số liệu kiểm thử và thực nghiệm phản ánh đúng kết quả chạy trên máy thực tế của nhóm. Nhóm hoàn toàn chịu trách nhiệm trước Khoa và Nhà trường nếu có vi phạm quy định học thuật.

*TP. Hồ Chí Minh, tháng ... năm 2026*  
*Đại diện nhóm sinh viên thực hiện*  
*(Ký và ghi rõ họ tên)*

---

## NHẬN XÉT CỦA GIẢNG VIÊN HƯỚNG DẪN *(Trang iii)*

........................................................................................................................................  
........................................................................................................................................  
........................................................................................................................................  
........................................................................................................................................  
........................................................................................................................................  
........................................................................................................................................  

*TP. Hồ Chí Minh, ngày ... tháng ... năm 2026*  
**Giảng viên hướng dẫn**  
*(Ký và ghi rõ họ tên)*

<br>

**ThS. Nguyễn Hữu Trung**

---

## DANH MỤC CÁC KÝ HIỆU, CÁC CHỮ VIẾT TẮT *(Trang iv)*

| Ký hiệu / Chữ viết tắt | Ý nghĩa |
| :--- | :--- |
| API (Application Programming Interface) | Giao diện lập trình ứng dụng |
| CER (Character Error Rate) | Tỷ lệ lỗi ở mức ký tự |
| CLAHE (Contrast Limited Adaptive Histogram Equalization) | Cân bằng lược đồ xám thích nghi có giới hạn tương phản |
| DB (Differentiable Binarization) | Thuật toán nhị phân hóa khả vi phát hiện vùng chữ |
| EM (Exact Match) | Tỷ lệ khớp chính xác tuyệt đối |
| GPU (Graphics Processing Unit) | Bộ xử lý đồ họa |
| HERM (Hybrid Episodic Retrieval Memory) | Bộ nhớ truy hồi ví dụ lai |
| HITL (Human-in-the-Loop) | Cơ chế con người kiểm duyệt trong vòng xử lý |
| JSON (JavaScript Object Notation) | Định dạng trao đổi dữ liệu có cấu trúc |
| KIE (Key Information Extraction) | Trích xuất thông tin chính từ tài liệu |
| LLM (Large Language Model) | Mô hình ngôn ngữ lớn |
| LMDX | Phương pháp trích xuất và định vị tài liệu bằng LLM |
| OCR (Optical Character Recognition) | Nhận dạng ký tự quang học |
| POS (Point of Sale) | Hệ thống máy tính tiền tại điểm bán lẻ |
| REST (Representational State Transfer) | Kiến trúc thiết kế dịch vụ web phi trạng thái |
| VAT (Value-Added Tax) | Thuế giá trị gia tăng |
| VLM (Vision-Language Model) | Mô hình thị giác – ngôn ngữ đa phương thức |
| VRAM (Video Random Access Memory) | Bộ nhớ truy cập ngẫu nhiên của GPU |

---

## DANH MỤC CÁC BẢNG, HÌNH VẼ, ĐỒ THỊ *(Trang v)*

### Danh mục bảng
- **Bảng 2.1.** Phân loại và đối chiếu các nhóm giải pháp bóc tách hóa đơn hiện nay .......................... x
- **Bảng 3.1.** Đối chiếu ba chế độ vận hành của hệ thống và cơ chế tương thích ngược ....................... x
- **Bảng 3.2.** Đặc tả các lớp động cơ nhận dạng kế thừa giao diện BaseOCREngine .......................... x
- **Bảng 3.3.** Lược đồ dữ liệu chuẩn hóa gồm 12 nhóm trường của hóa đơn bán lẻ Việt Nam ........... x
- **Bảng 4.1.** Tổng hợp các tập dữ liệu phục vụ kiểm thử và đánh giá thực nghiệm ........................... x
- **Bảng 4.2.** Kết quả thực nghiệm đối chứng (Ablation Study) giữa ba cấu hình hệ thống ................. x
- **Bảng 4.3.** So sánh đặc tính kỹ thuật của VietReceipt AI với các giải pháp hiện có ....................... x

### Danh mục hình vẽ, đồ thị
- **Hình 1.1.** So sánh luồng xử lý tuyến tính một chiều và vòng lặp tự sửa lỗi chủ động ..................... x
- **Hình 2.1.** Minh họa tiền xử lý ảnh bảo toàn nét chữ và ánh xạ ngược tọa độ vùng lỗi ................... x
- **Hình 3.1.** Sơ đồ Use Case tổng thể của hệ thống VietReceipt AI .................................................. x
- **Hình 3.2.** Kiến trúc tổng thể hệ thống theo mẫu thiết kế Strategy và Adapter Pattern ................... x
- **Hình 3.3.** Sơ đồ tuần tự vòng lặp Validator-Guided Agentic Zoom và Best-State Rollback ......... x
- **Hình 3.4.** Giao diện chính của VietReceipt Web Studio ................................................................ x
- **Hình 4.1.** Biểu đồ đối chiếu Field F1, Exact Match và độ trễ giữa các cấu hình ........................... x
- **Hình 4.2.** Kết quả demo bóc tách hóa đơn chuẩn và xuất bảng tính Excel ..................................... x
- **Hình 4.3.** Minh họa nhật ký Agentic Zoom cắt vùng nghi vấn và cảnh báo duyệt HITL ................ x

---

## MỤC LỤC *(Trang vi)*

- Trang bìa
- LỜI CẢM ƠN ................................................................................................................................. i
- LỜI CAM ĐOAN ............................................................................................................................ ii
- NHẬN XÉT CỦA GIẢNG VIÊN HƯỚNG DẪN ............................................................................. iii
- DANH MỤC CÁC KÝ HIỆU, CÁC CHỮ VIẾT TẮT ...................................................................... iv
- DANH MỤC CÁC BẢNG, HÌNH VẼ, ĐỒ THỊ ............................................................................... v
- MỤC LỤC ...................................................................................................................................... vi
- LỜI MỞ ĐẦU .................................................................................................................................. 1
- **CHƯƠNG 1. TỔNG QUAN** ......................................................................................................... 2
  - 1.1. GIỚI THIỆU ĐỀ TÀI ............................................................................................................ 2
  - 1.2. THỰC TRẠNG ....................................................................................................................... 2
  - 1.3. MỤC TIÊU NGHIÊN CỨU .................................................................................................... 3
  - 1.4. ĐỐI TƯỢNG VÀ PHẠM VI NGHIÊN CỨU .......................................................................... 3
  - 1.5. Ý NGHĨA ĐỀ TÀI .................................................................................................................. 4
  - 1.6. CẤU TRÚC ĐỒ ÁN ............................................................................................................... 4
  - Tóm tắt chương 1 .......................................................................................................................... 4
- **CHƯƠNG 2. CƠ SỞ LÝ THUYẾT** ............................................................................................ 5
  - 2.1. CÁC GIẢI PHÁP VÀ CÔNG TRÌNH NGHIÊN CỨU LIÊN QUAN ........................................ 5
  - 2.2. TIỀN XỬ LÝ ẢNH TÀI LIỆU THỰC ĐỊA VÀ ÁNH XẠ TỌA ĐỘ ......................................... x
  - 2.3. NHẬN DẠNG VĂN BẢN ĐA CHẾ ĐỘ (CLASSIC OCR VÀ SMALL DOCUMENT VLM) ..... x
  - 2.4. TRÍCH XUẤT CÓ CẤU TRÚC, BỘ NHỚ TRUY HỒI VÀ KIỂM ĐỊNH TỰ SỬA LỖI .......... x
  - 2.5. KIẾN TRÚC PHẦN MỀM TƯƠNG THÍCH NGƯỢC VÀ TRIỂN KHAI CỤC BỘ ................... x
  - Tóm tắt chương 2 .......................................................................................................................... x
- **CHƯƠNG 3. THIẾT KẾ VÀ TRIỂN KHAI HỆ THỐNG** ............................................................ x
  - 3.1. PHÂN TÍCH YÊU CẦU VÀ KIẾN TRÚC TỔNG THỂ HỆ THỐNG ........................................ x
  - 3.2. THIẾT KẾ MÔ-ĐUN TIỀN XỬ LÝ THỰC ĐỊA VÀ ÁNH XẠ TỌA ĐỘ ................................. x
  - 3.3. THIẾT KẾ TẦNG OCR ĐA CHẾ ĐỘ VÀ QUẢN LÝ TÀI NGUYÊN PHẦN CỨNG LINH HOẠT ...... x
  - 3.4. THIẾT KẾ VÒNG LẶP TỰ SỬA LỖI CHỦ ĐỘNG VÀ KIỂM ĐỊNH DỮ LIỆU ...................... x
  - 3.5. THIẾT KẾ API, LƯỢC ĐỒ JSON VÀ GIAO DIỆN WEB STUDIO ........................................ x
  - 3.6. XÂY DỰNG HỆ THỐNG KIỂM THỬ TỰ ĐỘNG (PYTEST) ................................................ x
  - Tóm tắt chương 3 .......................................................................................................................... x
- **CHƯƠNG 4. THỰC NGHIỆM VÀ ĐÁNH GIÁ** ......................................................................... x
  - 4.1. DỮ LIỆU VÀ PHƯƠNG PHÁP ĐO ......................................................................................... x
  - 4.2. KẾT QUẢ ĐÁNH GIÁ ............................................................................................................ x
  - 4.3. SO SÁNH VỚI CÁC GIẢI PHÁP HIỆN CÓ ........................................................................... x
  - 4.4. KẾT QUẢ DEMO .................................................................................................................... x
  - Tóm tắt chương 4 .......................................................................................................................... x
- **KẾT LUẬN** .................................................................................................................................. x
- **TÀI LIỆU THAM KHẢO** ............................................................................................................
- **PHỤ LỤC** ...................................................................................................................................

---

## LỜI MỞ ĐẦU *(Trang 1)*

Tại Việt Nam, giao dịch bán lẻ hằng ngày ở siêu thị, cửa hàng tiện lợi, quán ăn và nhà thuốc tạo ra khối lượng lớn phiếu thanh toán in nhiệt. Dù Nghị định số 70/2025/NĐ-CP [2] đã thúc đẩy hóa đơn điện tử khởi tạo từ máy tính tiền, chứng từ người mua mang về để quản lý chi tiêu hay quyết toán chi phí nội bộ phần lớn vẫn là bản giấy in nhiệt, khiến việc nhập liệu thủ công tốn thời gian và dễ sai sót.

Hai hướng số hóa phổ biến hiện nay đều có điểm nghẽn rõ rệt: kết hợp OCR truyền thống với biểu thức chính quy (Regex) dễ gãy khi đổi mẫu hóa đơn hoặc ảnh chụp nghiêng; còn gửi ảnh lên các dịch vụ AI đám mây cỡ lớn lại tốn phí theo lượt gọi, tiềm ẩn lo ngại lộ dữ liệu chi tiêu nội bộ và vẫn xảy ra ảo giác chữ số ở vùng mờ.

Từ bài toán đó, nhóm thực hiện đề tài *"Ứng dụng OCR kết hợp mô hình ngôn ngữ lớn để trích xuất thông tin trên ảnh hóa đơn bán lẻ Việt Nam"* với phần mềm **VietReceipt AI**. Hệ thống được xây dựng theo mẫu thiết kế Strategy và Adapter nhằm giữ tương thích ngược hoàn toàn giữa luồng cổ điển (`Baseline`) và luồng thông minh (`Agentic VLM`), thích ứng linh hoạt với nhiều cấu hình phần cứng (CPU, GPU phổ thông và máy chủ GPU). Điểm nhấn kỹ thuật là vòng lặp tự sửa lỗi chủ động: khi phát hiện sai lệch số học hoặc thiếu tổng tiền, hệ thống tự ánh xạ ngược tọa độ về ảnh gốc, cắt phóng vùng lỗi đọc lại, kiểm soát rủi ro bằng `Best-State Rollback` và chuyển ca khó sang giao diện duyệt con người (`HITL`).

---

## CHƯƠNG 1. TỔNG QUAN *(Trang 2)*

### 1.1. GIỚI THIỆU ĐỀ TÀI

Để số hóa tin cậy hóa đơn bán lẻ tiếng Việt, phần mềm không thể chỉ dừng ở việc đọc ra chuỗi chữ phẳng mà phải chuyển đổi chính xác sang cấu trúc JSON chuẩn gồm **12 nhóm trường nghiệp vụ** (11 trường cấp chứng từ và 01 nhóm danh sách mặt hàng) kèm kiểm tra nhất quán số liệu kế toán.

Nhóm thiết kế và cài đặt ứng dụng **VietReceipt AI** bằng Python với bốn phân hệ tách biệt rõ trách nhiệm:
- **Tiền xử lý thực địa và ánh xạ tọa độ (`WildReceiptEnhancer`, `CoordinateMapper`):** Chuẩn hóa hướng đọc, chỉnh phối cảnh an toàn, làm phẳng cong cơ bản, khử bóng đổ bảo toàn nét chữ và lưu vết biến đổi hình học để quy đổi ngược tọa độ về ảnh gốc.
- **Nhận dạng văn bản đa chế độ (`BaseOCREngine`, `PaddleVietOCREngine`, `SmallVLMOCREngine`):** Hỗ trợ hoán đổi giữa Classic OCR tiếng Việt và Small Document VLM chạy cục bộ, tự điều chỉnh tài nguyên theo cấu hình máy.
- **Trích xuất và tự sửa lỗi chủ động (`AgenticSelfCorrectingPipeline`, `receipt_validator.py`):** Phối hợp mô hình ngôn ngữ `Qwen2.5-1.5B-Instruct`, kho ví dụ `HERM`, vòng lặp `Agentic Zoom` có chốt `Best-State Rollback` và chuyển duyệt `HITL`.
- **Dịch vụ API, giao diện và kiểm thử (`FastAPI`, `Web Studio`, `pytest`):** Cung cấp điểm cuối `POST /api/extract` tương thích ngược, giao diện kiểm duyệt xuất Excel (`.xlsx`) và bộ kiểm thử tự động.

### 1.2. THỰC TRẠNG

Khảo sát thực tế trên tập *MC-OCR 2021* [13] và ảnh hóa đơn tự chụp cho thấy ba khó khăn cốt lõi thường làm sụt giảm chất lượng nhận dạng:
- **Suy hao chất lượng ảnh thực địa:** Ảnh chụp điện thoại thường bị xoay hướng, nghiêng phối cảnh, cong giấy, đổ bóng tay cầm và phai mực nhiệt; phép nhị phân hóa trắng – đen cứng dễ làm mất nét các chữ số mờ.
- **Bố cục hóa đơn Việt Nam không đồng nhất:** Nhiều siêu thị in tách một mặt hàng thành hai dòng (dòng trên mã vạch + tên hàng, dòng dưới số lượng + đơn giá + thành tiền), bên cạnh sự khác biệt giữa giá đã gồm VAT và giá cộng tách VAT.
- **Lan truyền lỗi một chiều trong pipeline OCR – LLM tuyến tính:** Khi OCR đọc sai một chữ số ở vùng mờ, tầng LLM phía sau không nhìn thấy ảnh gốc nên không thể tự khôi phục đúng giá trị thật, thậm chí dễ tự sửa số liệu sai để ép khớp phép cộng (Hình 1.1).

`[CHÈN HÌNH 1.1: Sơ đồ so sánh luồng xử lý tuyến tính một chiều (Baseline cũ) với vòng lặp Validator-Guided Agentic Zoom tự cắt phóng vùng ảnh gốc đọc lại]`

**Hình 1.1.** So sánh luồng xử lý tuyến tính một chiều và vòng lặp tự sửa lỗi chủ động

### 1.3. MỤC TIÊU NGHIÊN CỨU

1. Xây dựng mô-đun tiền xử lý ảnh thực địa bảo toàn nét chữ và `CoordinateMapper` ánh xạ ngược tọa độ chính xác về ảnh gốc.
2. Thiết kế kiến trúc phần mềm tương thích ngược 100% (`Dual Compatibility`) theo Strategy/Adapter Pattern, hỗ trợ cấu hình tài nguyên linh hoạt (CPU thuần, GPU phổ thông có xả VRAM tuần tự `unload()`, và máy trạm GPU ≥ 8GB VRAM).
3. Hiện thực hóa vòng lặp `Validator-Guided Agentic Zoom` kết hợp chốt an toàn `Best-State Rollback` và giao diện chuyển duyệt `HITL`.
4. Hoàn thiện ứng dụng `FastAPI` + `Web Studio`, bộ kiểm thử hồi quy `pytest` và kịch bản đánh giá `scripts/run_ablation.py` (khóa `allow_fallback = False`) so sánh định lượng ba cấu hình hệ thống.

### 1.4. ĐỐI TƯỢNG VÀ PHẠM VI NGHIÊN CỨU

**Đối tượng nghiên cứu:** Bài toán trích xuất thông tin có cấu trúc 12 nhóm trường trên ảnh chụp hóa đơn bán lẻ tiếng Việt (tập chuẩn *MC-OCR 2021*, bộ 10 mẫu kiểm thử độ khó cao và kho ảnh thực địa tự thu thập) cùng kiến trúc phần mềm điều phối các mô hình AI cục bộ.

**Phạm vi thực hiện:** Tập trung vào phiếu/hóa đơn bán lẻ in máy một trang chụp bằng điện thoại, vận hành cục bộ theo cấu hình phần cứng sẵn có của người dùng. Đề tài không xử lý hóa đơn viết tay tự do, hóa đơn GTGT khổ A4 bảng biểu nhiều trang, chứng từ đa ngoại tệ và nghiệp vụ ký số tệp XML hóa đơn điện tử.

### 1.5. Ý NGHĨA ĐỀ TÀI

Về **kỹ thuật phần mềm**, đồ án áp dụng kỷ luật thiết kế mô-đun hóa (`Dual Compatibility`, `allow_fallback = False`, kiểm thử đơn vị ngoại tuyến bằng `pytest`) để tích hợp mô hình AI hiện đại mà không làm vỡ hệ thống nền. Về **thực tiễn**, giải pháp chạy cục bộ giúp giảm phụ thuộc vào API đám mây, hạn chế gửi dữ liệu tài chính ra ngoài, không phát sinh phí gọi API theo từng hóa đơn và xuất thẳng tệp Excel hỗ trợ ghi nhận chi tiêu, kế toán hộ kinh doanh.

### 1.6. CẤU TRÚC ĐỒ ÁN

Báo cáo gồm bốn chương chính: **Chương 1** giới thiệu bài toán, thực trạng, mục tiêu và phạm vi; **Chương 2** trình bày các giải pháp liên quan và cơ sở lý thuyết; **Chương 3** đi sâu vào phân tích yêu cầu, thiết kế kiến trúc, cài đặt các phân hệ và kiểm thử tự động; **Chương 4** trình bày thực nghiệm đối chứng, đánh giá hiệu năng và kết quả demo.

### Tóm tắt chương 1

Chương 1 đã chỉ rõ ba rào cản kỹ thuật khi số hóa hóa đơn bán lẻ tiếng Việt chụp thực địa, xác định bốn mục tiêu cốt lõi cùng phạm vi triển khai cục bộ linh hoạt cho hệ thống VietReceipt AI. Chương 2 trình bày nền tảng lý thuyết phục vụ thiết kế kiến trúc phần mềm.
