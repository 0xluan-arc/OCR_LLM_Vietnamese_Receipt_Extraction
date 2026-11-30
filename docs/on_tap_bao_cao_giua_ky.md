# 🎓 CẨM NANG ÔN TẬP BẢO VỆ BÁO CÁO GIỮA KỲ (TỪ A ĐẾN Z)

> **Tên đề tài:** Nghiên cứu ứng dụng OCR kết hợp Mô hình Ngôn ngữ Lớn (LLM) để trích xuất thông tin trên ảnh hóa đơn bán lẻ Việt Nam  
> **Phong cách tài liệu:** Giải thích trực diện, bình dân hóa mọi thuật ngữ toán học/AI để người mới đọc 1 lần là nắm trọn bản chất, sẵn sàng trả lời hội đồng phản biện.

---

## 🎯 PHẦN 1: TRẢ LỜI TRỰC DIỆN 4 CÂU HỎI CỐT LÕI CỦA HỘI ĐỒNG

### Câu 1: Dự án bóc tách bằng AI nào, gọi API nào? Có xài Gemini hay GPT-4 không?

- **Khẳng định đầu tiên:** Hệ thống **KHÔNG phụ thuộc vào các API đám mây trả phí như Google Gemini hay OpenAI GPT-4**. Toàn bộ quá trình nhận dạng và suy luận đều chạy **cục bộ (Local / On-Premise)** ngay trên máy của nhóm.
- **Tại sao không dùng Gemini / GPT-4 dù nó rất mạnh? (3 lý do ăn điểm nghiên cứu):**
  1. **Bảo mật dữ liệu tài chính (Data Privacy):** Hóa đơn thật của doanh nghiệp và người tiêu dùng chứa Mã số thuế, Số điện thoại, lịch sử mua hàng. Doanh nghiệp kế toán không cho phép gửi ảnh hóa đơn nội bộ lên máy chủ nước ngoài của Google/OpenAI.
  2. **Chi phí vận hành bằng 0 (Zero API Cost):** Quét hàng nghìn hóa đơn không tốn tiền mua token API, không bị giới hạn lượt gọi (Rate Limit) và chạy được hoàn toàn **Offline** khi mất mạng.
  3. **Giá trị khoa học:** Nếu chỉ gọi API Gemini thì chỉ là bài toán làm phần mềm gọi API. Việc làm chủ mô hình nhỏ (`1.5B` tham số) chạy trên máy cá nhân mà vẫn đạt độ chính xác cao và không bị ảo giác số học mới là đóng góp nghiên cứu của đề tài.
- **Hệ thống đang dùng chính xác bộ đôi AI nào?**
  1. **Khâu đọc chữ trên ảnh (OCR — 2 giai đoạn):**
     - **PaddleOCR (mạng DBNet):** Làm nhiệm vụ "khoanh vùng" xem dòng chữ nằm ở tọa độ nào trên ảnh.
     - **VietOCR (`vgg_seq2seq` / `vgg_transformer`):** Cắt từng dòng chữ đã khoanh vùng ra để đọc chính xác tiếng Việt có dấu (kèm cơ chế fallback an toàn về **Tesseract OCR 5** `vie+eng`).
  2. **Khâu hiểu ngữ nghĩa & bóc tách 12 trường (KIE):**
     - Dùng mô hình ngôn ngữ lớn mã nguồn mở **`Qwen2.5-1.5B-Instruct`** (1.5 tỷ tham số).
     - **Giao tiếp qua API nào?** Mô hình được host cục bộ bằng **Ollama Server** chạy ngầm trên máy tại địa chỉ **`http://localhost:11434/v1/chat/completions`** (theo chuẩn giao thức **OpenAI-compatible REST API**, ép định dạng đầu ra `response_format={"type": "json_object"}` và `temperature=0.0`).

---

### Câu 2: Hóa đơn trong dự án có mấy loại, dạng hóa đơn gì?

Kho dữ liệu thực tế của dự án hiện có **1.165 ảnh hóa đơn** (kiểm toán từ bộ dữ liệu cuộc thi **MC-OCR 2021** và hóa đơn thu thập thực tế tại Việt Nam), được phân làm **2 nhóm rõ rệt**:

1. **Phạm vi chính (Mục tiêu cốt lõi của đề tài):**
   - **Hóa đơn bán lẻ in nhiệt dạng cuộn dọc (Thermal Retail Receipts):** Gồm hóa đơn siêu thị (WinMart+, Co.opmart), cửa hàng tiện lợi (Circle K, Ministop), quán cà phê / nhà hàng F&B (Highlands Coffee, quán ăn gia đình), và nhà thuốc (FPT Long Châu, Pharmacity).
   - **Đặc điểm nhận diện:** Khổ giấy hẹp dài (58mm hoặc 80mm), in nhiệt dễ phai mờ ở phần đầu phiếu, bố cục tự do, món ăn hay bị ngắt xuống 2 dòng, hay viết tắt tiền tệ kiểu `25k`, `180k`.
2. **Các dạng biên / ngoài phạm vi chuẩn (Đã phát hiện khi kiểm toán dữ liệu & hỗ trợ mở rộng):**
   - **Hóa đơn Giá trị gia tăng (GTGT / Hóa đơn đỏ điện tử khổ A4/A5 dạng bảng nhiều cột):** Ví dụ hóa đơn MISA meInvoice của nhà hàng/công ty (có cả khung thông tin *Người bán* lẫn *Người mua*, bảng hàng hóa 6–8 cột có đường kẻ ô lưới và con dấu watermark đỏ).
   - **Phiếu nhập hàng ERP tiếng Anh (`PURCHASE NOTE`):** Dạng bảng biểu 10 cột tiếng Anh (`Order No`, `Supplier Code`, `Article`, `TOTAL BF.TAX`, `TOTAL AF.TAX`) xuất hiện rải rác trong tập test mở rộng.
   - **Lý do phải phân tách rõ khi báo cáo:** Hóa đơn bán lẻ in nhiệt dùng cấu trúc dòng tuần tự (Sequential Lines), trong khi hóa đơn A4/ERP dùng cấu trúc lưới bảng 2 chiều (2D Tabular Grid). Nhóm đã xây dựng thêm bộ khử khung lưới bảng (`clean_tabular_document_for_ocr`) và bộ gom dòng theo trục ngang để hỗ trợ cả dạng bảng này, đồng thời thẳng thắn chỉ ra đây là thách thức biên của dữ liệu thực tế.

---

### Câu 3: Tiền xử lý dữ liệu (ảnh) làm những gì, hay để thẳng tấm hình quét luôn?

- **Khẳng định:** **TUYỆT ĐỐI KHÔNG để thẳng tấm hình thô đưa vào quét luôn!**
  - **Bằng chứng thực nghiệm (trong báo cáo `ocr_engine_benchmark_mt2.md`):** Nếu đưa ảnh chụp điện thoại thô vào Tesseract, tỷ lệ lỗi ký tự (**CER**) lên tới **`93.99%`** (gần như đọc sai hoàn toàn). Sau khi qua ống dẫn tiền xử lý của nhóm, lỗi CER trên Tesseract giảm xuống còn **`50.91%`** (giảm 45.8% lỗi), và khi kết hợp với **PaddleOCR + VietOCR**, lỗi CER giảm sâu xuống chỉ còn **`38.22%`** (giảm **`59.34%`** lỗi!).
- **Tại sao ảnh thô lại đọc sai nhiều như vậy?** Vì người dùng chụp bằng điện thoại bị xoay ngang 90° do cảm biến (EXIF), cầm máy bị nghiêng lệch góc, bóng bàn tay che mất nửa tờ giấy, và mực in nhiệt ở tên cửa hàng rất mờ.
- **Đúng thứ tự 5 bước Tiền xử lý trong file `preprocessor.py`:**
  1. **Bước 1 — Đọc & Xoay chuẩn chiều EXIF (`_decode_image_with_exif`):** Tự động đọc thẻ metadata EXIF của điện thoại để dựng đứng bức ảnh bị chụp ngược.
  2. **Bước 2 — Phát hiện & Xoay ảnh chụp nằm ngang 90° (`auto_orient_coarse_90`):** Nếu ảnh nằm ngang ($W > 1.25 \times H$) và phương sai nét chữ chạy dọc lớn hơn phương sai ngang $> 1.6$ lần, tự động xoay 90° dựng đứng tờ hóa đơn.
  3. **Bước 3 — Chuẩn hóa kích thước (`Resize 800px – 1800px`):** Ảnh quá bé ($<800\text{px}$) được phóng to bằng nội suy `INTER_CUBIC` để chữ không bị vỡ răng cưa; ảnh quá khổng lồ ($>1800\text{px}$) được thu gọn để OCR chạy nhanh dưới 1.5 giây.
  4. **Bước 4 — Nắn thẳng góc nghiêng (`Hough Line Deskew`):** Nối các chữ cái thành vệt dòng ngang, dùng biến đổi `cv2.HoughLinesP` tìm góc nghiêng trung vị của các dòng chữ (từ $0.5^\circ \to 30^\circ$) rồi xoay bù cho dòng chữ nằm ngang phẳng phiu.
  5. **Bước 5 — Bù sáng bóng râm & Tăng tương phản mềm CLAHE trên kênh L của hệ màu LAB (`illumination_compensation`):** Tách riêng kênh độ sáng **L (Lightness)** trong hệ màu **LAB**, dùng bộ lọc Gaussian kích thước lớn ($51 \times 51$) ước lượng bóng râm nền giấy rồi chia chuẩn hóa (`cv2.divide`), sau đó tăng tương phản cục bộ bằng **CLAHE (`clipLimit=2.0, tileGridSize=8x8`)**.
- **🔥 Câu hỏi chốt hạ: Tại sao KHÔNG dùng Nhị phân hóa trắng-đen (`Adaptive Thresholding / Otsu Binarization`)?**
  - Vì hóa đơn bán lẻ in trên **giấy nhiệt**, phần đầu hóa đơn (Tên cửa hàng, Địa chỉ, SĐT) thường bị bay mực rất mờ (màu xám nhạt gần giống màu giấy). Nếu ép cắt ngưỡng trắng-đen (Thresholding), thuật toán sẽ **"tẩy trắng" (bleaching)** biến toàn bộ nét chữ mờ thành nền trắng tinh, làm mất sạch tên cửa hàng! Giữ ảnh ở thang độ sáng mềm CLAHE giúp mạng học sâu DBNet + VietOCR vẫn nhìn thấy và đọc được các nét chữ mờ đó.

---

### Câu 4: Bước bóc tách thông tin (KIE) xử lý cụ thể ra sao?

Sau khi OCR đọc ảnh thành các dòng chữ thô, hệ thống không đẩy hết vào LLM một cách mù quáng mà dùng kiến trúc **Bộ Định Tuyến Lai Đa Cấp (`HybridNestedExtractor`)** gồm **2 luồng thông minh**:

```mermaid
flowchart LR
    OCR["Văn bản OCR thô"] --> FAST["⚡ Luồng Nhanh (Fast-Path)<br/>RegexBaselineExtractor (0ms, 0 token)"]
    FAST --> CHECK{"🛡️ Bộ Kiểm Định Validator<br/>1. Khớp toán học?<br/>2. Không sót từ khóa MST/SĐT?"}
    CHECK -- "Đạt 100%" --> DONE["✅ Xuất JSON 12 Trường<br/>(Tiết kiệm 66.4% Token)"]
    CHECK -- "Có lỗi hoặc sót trường<br/>(LSS > 0)" --> CMS["🧠 Bộ nhớ CMS (Delta-Rule)<br/>Lấy 2 hóa đơn mẫu giống nhất"]
    CMS --> LLM["🤖 Luồng Chậm (Slow-Path)<br/>Qwen2.5-1.5B trích xuất JSON"]
    LLM --> LSS{"🔄 Kiểm tra Toán học LSS<br/>Sub - Disc + VAT == Total?"}
    LSS -- "Sai số học (Retry 1 lần)" --> FIX["Gửi phản hồi độ lệch Delta VNĐ<br/>để LLM tự sửa lại con số"]
    FIX --> FUSION["⚓ Cổng Chống Ảo Giác &<br/>Hợp nhất Neo (Anchor Fusion)"]
    LSS -- "Đúng số học" --> FUSION
    FUSION --> DONE
```

1. **Luồng Nhanh (`Fast-Path` — Tốc độ mili-giây, tốn 0 Token):**
   - Chạy `RegexBaselineExtractor` (kết hợp bộ khử nhiễu số `@ -> 0`, `O -> 0`, `l -> 1`) để bắt nhanh 12 trường thông tin.
   - Sau đó đi qua **Cổng Kiểm Định Kép (`receipt_validator.py`)**:
     - Kiểm tra công thức kế toán: $\text{Tạm tính} - \text{Giảm giá} + \text{VAT} = \text{Tổng thanh toán}$ và $\sum \text{Thành tiền món} = \text{Tạm tính}$.
     - **Quét bằng chứng bỏ sót (`Unextracted Evidence Scan`):** Quét xem trên văn bản OCR có chữ `"MST"`, `"SĐT"`, `"Hotline"`, `"Số HĐ"` mà Regex lại trả về `null` hay không.
   - Nếu hợp lệ 100% và không bỏ sót trường nào $\to$ **Trả kết quả ngay lập tức!** (Giúp tiết kiệm **66.4% lượng token**).
2. **Luồng Chậm (`Slow-Path` — Leo thang sang LLM + Bộ nhớ CMS + Tự sửa lỗi LSS):**
   - Nếu hóa đơn có bố cục lạ, món ăn xuống dòng, hoặc sai lệch số học, hệ thống tự động leo thang sang **`Qwen2.5-1.5B`**:
     - **Bước A (Lấy mẫu Few-shot từ Bộ nhớ CMS):** Tìm trong kho ký ức **CMS (cập nhật theo Quy tắc Delta-Rule)** ra $k=2$ tờ hóa đơn mẫu có bố cục giống với tờ đang quét nhất (nhưng bọc trong thẻ `<reference_example_do_not_copy_numbers>` để cấm LLM chép nhầm số tiền của mẫu).
     - **Bước B (Vòng lặp Tự sửa lỗi Toán học — `LSS Self-Correction`):** Khi LLM trả về JSON lượt 1, Validator kiểm tra lại phép tính. Nếu lệch (ví dụ Tạm tính `100.000` - Giảm `0` + VAT `0` nhưng LLM lấy nhầm Tổng tiền là `250.000`), hệ thống sinh ra **Tín hiệu Ngạc nhiên Cục bộ (LSS)** chỉ rõ: *"Độ lệch Delta = -150,000 VND, yêu cầu rà soát lại văn bản OCR và sửa lại"* rồi gọi LLM sửa lại đúng 1 lần (`max_retry=1`).
     - **Bước C (Cổng Chặn Ảo Giác — `OCR-Grounding Gate & Anchor Fusion`):** Đối chiếu mọi con số LLM sinh ra với văn bản OCR gốc. Nếu LLM tự bịa ra một con số không hề tồn tại trên tờ giấy, hệ thống lập tức cắt bỏ hoặc lấy giá trị neo chuẩn từ Regex đắp vào.

---

## 📖 PHẦN 2: TỪ ĐIỂN THUẬT NGỮ NGÀNH (GIẢI THÍCH BẰNG NGÔN NGỮ ĐỜI THƯỜNG)

### 1. Nhóm Thuật Ngữ Đọc Chữ (OCR)
| Thuật ngữ | Giải thích bình dân (Đọc 1 phát hiểu ngay) | Ví dụ đời thường |
| :--- | :--- | :--- |
| **DBNet (trong PaddleOCR)** | **"Người cầm bút dạ quang khoanh vùng chữ"**. Nó chưa đọc chữ là chữ gì, mà chỉ nhìn bức ảnh rồi vẽ các khung chữ nhật bao quanh từng dòng chữ. | Giống như bạn lấy bút highlight tô lên các dòng chữ trong trang sách trước khi đọc. |
| **VietOCR (Transformer)** | **"Người đánh vần tiếng Việt"**. Nhận từng khung ảnh dòng chữ do DBNet cắt ra và dịch thành chữ tiếng Việt có dấu chuẩn xác (`ố, ợ, ă, đ`). | Chuyên trị các phông chữ tiếng Việt có dấu phức tạp mà phần mềm nước ngoài hay đọc sai. |
| **Tesseract OCR 5** | **"Ông lão đọc chữ truyền thống của Google"**. Nhanh, nhẹ, cài sẵn dễ dàng, đọc tốt ảnh phẳng rõ nét nhưng hay bị hoa mắt khi gặp ảnh chụp nghiêng hoặc phông chữ in nhiệt đứt nét. | Được nhóm dùng làm Baseline đối chứng và làm phương án dự phòng (Fallback). |
| **CER & WER** *(Character / Word Error Rate)* | **Tỷ lệ đọc sai Ký tự (CER)** và **Tỷ lệ đọc sai Từ (WER)**. Số càng **THẤP** (càng gần `0%`) thì OCR đọc càng **CHUẨN**. *(Lưu ý: Nếu ảnh quá nhiễu khiến OCR đọc đẻ thêm nhiều ký tự rác hơn cả độ dài câu gốc thì CER/WER có thể vượt quá 100%)*. | Chữ gốc có 100 chữ cái, OCR đọc sai mất 15 chữ cái $\to \text{CER} = 15\%$. |

---

### 2. Nhóm Thuật Ngữ Trích Xuất & Mô Hình Ngôn Ngữ (KIE & LLM)
| Thuật ngữ | Giải thích bình dân (Đọc 1 phát hiểu ngay) | Ví dụ đời thường |
| :--- | :--- | :--- |
| **Regex (Biểu thức chính quy)** | **"Khuôn bắt chữ cứng nhắc theo công thức"**. Ví dụ cài luật: cứ thấy chữ `"MST:"` thì nhặt 10 con số đứng ngay sau nó. | Rất nhanh (0 tốn phí), nhưng nếu hóa đơn in lệch dòng hoặc đổi chữ `"MST"` thành `"Tax No"` ngoài dự kiến là bị gãy. |
| **Zero-shot vs. Few-shot** | • **Zero-shot:** Giao đề bài cho AI làm luôn mà **không cho xem bài mẫu**.<br>• **Few-shot:** Kẹp thêm **2–3 bài giải mẫu** tương tự vào đề bài để AI bắt chước cách làm. | Đi thi được mang tài liệu có sẵn 2 bài giải mẫu (Few-shot) chắc chắn làm đúng khuôn hơn là chỉ đọc mỗi câu hỏi (Zero-shot). |
| **Hallucination (Ảo giác AI)** | **"Bệnh AI tự bịa chuyện"**. Khi chữ trên hóa đơn bị rách hoặc mờ không thấy, thay vì trả về `null` (trống), AI lại tự tưởng tượng ra tên cửa hàng `"Điện Máy Xanh"` hoặc tự bịa ra một con số tiền không hề có trên giấy. | Học sinh không biết đáp án nhưng cứ chép đại con số trong bài mẫu bên cạnh vào bài thi. |
| **Micro-F1 & Macro-F1** | **Điểm số đo độ chính xác tổng hợp** (kết hợp cả độ chuẩn xác *Precision* và độ không bỏ sót *Recall*), thang điểm từ `0%` đến `100%` (càng cao càng tốt).<br>• **Micro-F1:** Tính điểm gộp trên tổng số lượt trường thông tin.<br>• **Macro-F1:** Tính điểm trung bình cộng đều cho cả 12 trường (trường hiếm cũng quan trọng ngang trường phổ biến). | Trong dự án, cấu hình **Full Hybrid Nested-KIE** đạt **Micro-F1 = `92.72%`** trên 12 trường và **`91.25%`** trên 4 trường chuẩn MC-OCR. |
| **QLoRA (4-bit NF4)** | **"Kỹ thuật nén mô hình và học thêm bằng giấy ghi chú"**. Thay vì phải sắm siêu máy tính đắt tiền để sửa toàn bộ 1.5 tỷ tham số của mô hình Qwen2.5, ta nén mô hình gốc xuống 4-bit cho nhẹ rồi chỉ gắn thêm một lớp vi mạch nhỏ (**Adapter LoRA**, chỉ chiếm $\sim 1\%$ dung lượng) để dạy nó chuyên đọc hóa đơn Việt Nam. | Giống như sách giáo khoa gốc thì in đóng băng không sửa được, bạn chỉ dán thêm các tờ giấy nhớ (Sticky Notes - LoRA) lên trang sách để ghi chú bí kíp giải đề. |

---

### 3. Nhóm Thuật Ngữ Trụ Cột Nghiên Cứu (`Nested Learning` — NeurIPS 2025)
| Thuật ngữ | Giải thích bình dân (Đọc 1 phát hiểu ngay) | Ví dụ đời thường |
| :--- | :--- | :--- |
| **Nested Learning (Học Lồng Nhau Đa Tần Số)** | Lý thuyết mới từ hội nghị **NeurIPS 2025** (*Behrouz et al.*): Hệ thống AI thông minh giống bộ não con người ở chỗ có **3 nhịp xử lý lồng vào nhau**: Phản xạ cực nhanh ($f_{\text{fast}}$: Regex) $\to$ Trí nhớ ngắn hạn linh hoạt ($f_{\text{mid}}$: Bộ nhớ CMS + Tự sửa lỗi LSS) $\to$ Trí nhớ dài hạn ăn sâu vào não ($f_{\text{slow}}$: Huấn luyện QLoRA + M3). | Khi gặp phép tính $1+1=2$ thì trả lời theo phản xạ (Fast); gặp bài toán lạ thì mở sổ tay xem bài mẫu rồi nháp đi nháp lại (Mid); cuối tuần ôn tập tổng kết để nhớ hẳn vào đầu (Slow). |
| **CMS (`Continuum Memory Store`)** | **"Cuốn sổ tay tích lũy kinh nghiệm liên tục"**. Mỗi khi người dùng quét xong 1 hóa đơn và bấm nút *"Củng cố vào CMS"*, hệ thống lưu tờ hóa đơn sạch đó vào kho để lần sau gặp hóa đơn cùng quán đó thì lôi ra làm bài mẫu Few-shot. | Cuốn sổ lưu trữ các mẫu hóa đơn chuẩn đã qua kiểm duyệt, không cần train lại mô hình vẫn thông minh lên ngay lập tức. |
| **Ma trận Delta-Rule ($M_t \in \mathbb{R}^{128 \times 128}$)** | **"Bộ lọc ghi nhớ khử nhiễu chồng chéo"** (Phương trình 65 của bài báo):<br>$$M_t = M_{t-1}(I - \eta_t k_t k_t^\top) + \eta_t v_t k_t^\top$$<br>Khác với kiểu nhớ cộng dồn cũ (Hebbian) cứ nhét nhiều hóa đơn vào là bị lẫn lộn râu ông nọ cắm cằm bà kia, quy tắc **Delta** có cụm $(I - \eta_t k_t k_t^\top)$ giúp **"xóa bớt phần ký ức cũ bị trùng lặp trước khi ghi ký ức mới"**, giúp giảm **`89.25%` sai số hồi quy** so với Hebbian! | Giống như trước khi viết kiến thức mới lên bảng phấn, bạn lau sạch đúng chỗ viết cũ bị trùng để chữ không bị đè lên nhau. |
| **LSS (`Local Surprise Signal` — Tín hiệu Ngạc nhiên Cục bộ)** | **"Chuông báo động khi cộng tiền bị trật"**. Khi AI trích xuất ra `Tạm tính = 49.000`, `Giảm giá = 5.000`, mà `Tổng tiền = 50.000` (lệch mất $6.000\text{ đ}$ vì lấy nhầm dòng *Tiền khách đưa*), hệ thống phát ra tín hiệu "Ngạc nhiên" ($\text{LSS} > 0$), chỉ rõ con số bị lệch để ép AI nhìn lại tờ hóa đơn và sửa về đúng `44.000 đ`. | Giống như kế toán bấm máy tính kiểm tra lại hóa đơn: thấy cộng dọc không khớp với dòng tổng cuối cùng thì bắt nhân viên kiểm tra lại ngay dòng đó. |

---

## 🔍 PHẦN 3: VÍ DỤ MÔ PHỎNG TỪNG BƯỚC (WALKTHROUGH 1 TỜ HÓA ĐƠN CỤ THỂ)

Hãy dùng đúng ví dụ tờ hóa đơn thực tế **Mẫu số 07 — Circle K bị nhiễu ký tự OCR và có bẫy "Tiền mặt khách đưa"** (nằm trong bài Test nghiệm thu số 4 của dự án) để thuyết trình cho hội đồng:

### 📷 Bước 0: Đầu vào (Người dùng tải ảnh hóa đơn chụp bằng điện thoại lên Web Studio)
- **Tình trạng ảnh thật:** Ảnh chụp tờ hóa đơn **Circle K** bị nghiêng nhẹ $2.3^\circ$, phần đầu hơi tối do bóng tay cầm điện thoại, chữ số `0` trên giấy in nhiệt bị đứt nét giống chữ `O` in hoa.

### 🛠️ Bước 1: Tiền xử lý ảnh (`preprocessor.py` — mất `15 ms`)
1. Kiểm tra EXIF và chiều ảnh: Ảnh đã đứng dọc chuẩn.
2. Thuật toán `HoughLinesP` phát hiện các dòng chữ bị nghiêng $+2.3^\circ \to$ Xoay ngược lại $-2.3^\circ$ cho dòng chữ phẳng ngang.
3. Chuyển sang không gian màu **LAB**, lấy kênh sáng **L** chạy qua bộ lọc **CLAHE (`clipLimit=2.0`)** làm nổi rõ chữ màu đen trên nền giấy sáng đều mà **không dùng Thresholding** nên không làm mất chữ mờ ở tiêu đề.

### 🔤 Bước 2: Nhận dạng chữ OCR (`PaddleOCR + VietOCR` / `Tesseract`)
OCR quét qua ảnh và xuất ra đoạn văn bản thô (nhưng vì giấy nhiệt in lỗi nên số `0` bị đọc nhầm thành chữ `O` ở nhiều chỗ, và dưới cùng có dòng bẫy `Tien mat: 50.000`):
```text
CIRCLE K VIETNAM
Dia chi: 123 Nguyen Thi Minh Khai, Q1
Tel: 028 3925 1234
Banh mi pate       1    25.00O    25.0OO
Nuoc ngot Coca     2    12.000    24.000
Tam tinh: 49.OOO
Giam gia khuyen mai: -5.000
Tong thanh toan: 44.000 d
Tien mat: 50.000
```

### ⚡ Bước 3: Đi vào Bộ Định Tuyến Lai (`HybridNestedExtractor`) & Bộ nhớ CMS
- **Giả sử ở lượt trích xuất đầu tiên (khi chưa có LSS):**
  - Mô hình LLM nhỏ (`Qwen2.5-1.5B`) nhìn thấy dòng `Tam tinh: 49.OOO` (bị dính chữ `O` nên đọc trượt hoặc bỏ qua) và nhìn xuống dòng cuối cùng thấy `Tien mat: 50.000` nên **nhặt nhầm `total_cost = 50000`** (hoặc `subtotal = 80000` do nhiễm từ ví dụ khác).
  - Kết quả nháp Lượt 1: `subtotal = 49000`, `discount = 5000`, nhưng `total_cost = 50000`.

### 🔄 Bước 4: Bộ Kiểm Định Kế Toán kích hoạt Tín hiệu Ngạc nhiên LSS (`receipt_validator.py`)
- Hệ thống chạy phương trình kiểm định:
  $$\text{Tạm tính } (49.000) - \text{Giảm giá } (5.000) + \text{VAT } (0) = 44.000\text{ VNĐ}$$
- Nhưng `total_cost` hiện tại là $50.000\text{ VNĐ} \to$ **Phát hiện độ lệch $\Delta = -6.000\text{ VNĐ}$** (Mã lỗi: `ARITHMETIC_MISMATCH_TOTAL`).
- **Tự sửa lỗi (LSS Self-Correction & Grounded Math Recovery):**
  - Hệ thống gửi phản hồi LSS yêu cầu kiểm tra lại các ứng viên tổng tiền thực sự nằm trên văn bản OCR (`scanned_totals = [44000]`, loại bỏ dòng `Tien mat: 50.000` vì nằm ở danh sách từ khóa tiền khách đưa).
  - Đồng thời bộ khử nhiễu số (`normalize_ocr_digits`) chuyển `25.00O` $\to$ `25000` và `49.OOO` $\to$ `49000`.
  - Đối chiếu thấy $49.000 - 5.000 = 44.000$ khớp 100% với dòng `Tong thanh toan: 44.000 d` trên văn bản OCR!

### ✅ Bước 5: Đầu ra Cuối Cùng trên Giao diện Web Studio & Xuất Excel
- Hệ thống trả về khối JSON 12 trường chuẩn xác tuyệt đối, bật huy hiệu màu xanh lá **"HÓA ĐƠN HỢP LỆ HOÀN TOÀN (VERIFIED)"**:
  - `seller_name`: `"CIRCLE K VIETNAM"`
  - `seller_address`: `"123 Nguyen Thi Minh Khai, Q1"`
  - `seller_phone`: `"028 3925 1234"`
  - `items`: 2 món (`Banh mi pate`: $1 \times 25.000 = 25.000$, `Nuoc ngot Coca`: $2 \times 12.000 = 24.000$)
  - `subtotal`: `49000` | `discount`: `5000` | `vat_amount`: `null` | **`total_cost`: `44000`**
- Người dùng bấm **"Xuất Excel (.xlsx)"** $\to$ Tải về ngay file Excel kế toán gồm 2 Sheet tách biệt: `ThongTinHoaDon` và `DanhSachMatHang`.

---

## 📊 PHẦN 4: SỰ THẬT MINH BẠCH ĐỂ BÁO CÁO GIỮA KỲ (ĐÃ LÀM XONG VS. HẠN CHẾ & KẾ HOẠCH TIẾP)

Khi báo cáo giữa kỳ, hội đồng đánh giá cao nhất là **sự trung thực khoa học**. Bạn hãy trình bày rõ 2 cột mốc này:

### ✅ 1. Những gì ĐÃ HOÀN THÀNH 100% và có số liệu chạy thật (Chứng minh trực tiếp trên máy)
1. **Hoàn thành Kiểm toán & Phân chia Kho dữ liệu chuẩn (Mục tiêu MT1):**
   - Đã gom và chuẩn hóa **1.165 ảnh hóa đơn Việt Nam** (`.jpg` + `.json` + `.txt`), chia tách chặt chẽ theo tỷ lệ **70% Train (816 mẫu) / 10% Validation (116 mẫu) / 20% Held-out Test (233 mẫu)** với `seed=42`, cam kết **0% rò rỉ dữ liệu (Zero Data Leakage)** từ tập Test vào bộ nhớ CMS.
2. **Hoàn thành Pipeline Tiền xử lý bảo toàn nét in nhiệt & Nâng cấp OCR 2 giai đoạn (Mục tiêu MT2):**
   - Giảm tỷ lệ lỗi ký tự **CER** từ **`93.99%`** (Tesseract thô) xuống **`38.22%`** (PaddleOCR + VietOCR + Tiền xử lý LAB CLAHE & Hough Deskew), tức **giảm `59.34%` lỗi OCR** (vượt xa chỉ tiêu đề cương là $\ge 30\%$).
3. **Hoàn thành Kiến trúc `Nested-KIE` (CMS Delta-Rule + Hybrid Router + LSS Self-Correction — Mục tiêu MT3 & MT4):**
   - Thực nghiệm End-to-End trên tập hóa đơn thực tế với mô hình cục bộ `qwen2.5:1.5b-instruct` qua Ollama:
     - **Micro-F1 (4 trường chính MC-OCR):** Tăng từ `85.16%` (Baseline Regex) lên **`91.25%` (`+6.09%`)**.
     - **Micro-F1 (12 trường mở rộng):** Tăng từ `87.61%` lên **`92.72%` (`+5.11%`)**.
     - **Khả năng tự sửa lỗi toán học của LSS (MT4):** Khôi phục thành công **12 ca lỗi số học khó**, kéo tỷ lệ lỗi tổng tiền từ `50.00%` (khi tắt LSS) xuống còn **`20.00%`** (giảm 60% lỗi số học), và đạt **F1 = `100%`** trên 4 trường tài chính (`subtotal`, `discount`, `vat_amount`, `total_cost`).
     - **Tiết kiệm chi phí:** Bộ định tuyến lai `HybridNestedExtractor` giúp **tiết kiệm `66.4%` tổng số token** so với gọi LLM thuần túy.
4. **Hoàn thành Ứng dụng Web Studio thực tế (FastAPI + Modern SPA) & Bộ 80+ Unit/Acceptance Tests:**
   - Giao diện trực quan có vẽ lớp phủ **Bounding Boxes** không đè chữ, cho phép sửa trực tiếp từng dòng hàng, tự động tính lại tổng tiền, xuất file **Excel 2 Sheet** và nút bấm **"Củng cố vào CMS"** cập nhật ma trận Delta-Rule $M_t$ theo thời gian thực.

---

### ⚠️ 2. Những Hạn Chế Đã Phát Hiện & Công Việc Giai Đoạn Sau Giữa Kỳ (Hướng tới Bảo vệ Cuối kỳ)
1. **Phát hiện 19 mẫu rỗng trong dữ liệu gốc MC-OCR 2021:**
   - Khi kiểm toán tập Test 233 mẫu của cuộc thi MC-OCR 2021, nhóm phát hiện có một số file ảnh bị mờ trắng hoặc nhãn gốc từ cuộc thi chỉ có chuỗi mặc định rỗng. Nhóm đã viết bộ lọc kiểm toán minh bạch để tách riêng 230 mẫu hợp lệ khi đánh giá chuẩn.
2. **Thách thức trên các mẫu biên ngoài hóa đơn nhiệt (Hóa đơn đỏ GTGT A4 nhiều cột & Phiếu ERP `PURCHASE NOTE`):**
   - Dù nhóm đã bổ sung bộ khử đường kẻ bảng A4 (`clean_tabular_document_for_ocr`) và regex bắt bảng 10 cột, nhưng khi bảng có quá nhiều cột số nằm sát nhau hoặc chữ in đè lên khung viền, OCR một chiều vẫn có lúc ghép lệch cột.
3. **Kế hoạch Huấn luyện Trọng số Chậm QLoRA ($f_{\text{slow}}$) cho Báo cáo Cuối kỳ:**
   - Hiện tại nhóm đã hoàn tất toàn bộ kịch bản huấn luyện `train_llm_qlora_pipeline.py` (cấu hình 4-bit NF4, 7 module LoRA `r=16, alpha=32`, kỹ thuật **Completion-Only Loss Masking** `label = -100` trên phần câu hỏi OCR, và bộ tối ưu hóa đa thang **Multi-scale Momentum Muon — M3**) cùng tập dữ liệu huấn luyện `QLoRA_Train_Dataset.jsonl` (816 mẫu).
   - Trong giai đoạn nửa sau của đề tài (từ Giữa kỳ đến Cuối kỳ), nhóm sẽ tiến hành chạy fine-tune dài hạn trên GPU cho mô hình `Qwen2.5-1.5B`, gộp trọng số (`merge_and_unload`) xuất ra gói GGUF `qwen25-receipt-vn` và so sánh đối chứng toàn diện với nhánh Few-shot CMS hiện tại.

---

## 🛡️ PHẦN 5: BỘ 5 CÂU HỎI "VẶN" KINH ĐIỂN CỦA GIẢNG VIÊN & CÁCH TRẢ LỜI GHI ĐIỂM TUYỆT ĐỐI

### ❓ Câu hỏi 1: *"Cái cơ chế LSS (Local Surprise Signal) của các em thực chất có khác gì mấy câu lệnh `if-else` kiểm tra tổng tiền thông thường trong lập trình không?"*
> **💡 Cách trả lời ghi điểm:**  
> "Dạ thưa Thầy/Cô, nếu chỉ dùng `if-else` truyền thống thì khi phát hiện `Tạm tính - Giảm giá + VAT != Tổng tiền`, chương trình chỉ biết báo lỗi đỏ rồi dừng lại bắt con người tự gõ sửa.  
> Còn **LSS (Local Surprise Signal)** trong kiến trúc *Nested Learning* của nhóm em là một **vòng lặp phản hồi đóng (Closed-loop Self-Correction)** gồm 3 tầng:  
> 1. **Định lượng độ lệch ($\Delta$):** Không chỉ trả về `True/False`, LSS tính ra chính xác độ lệch số học $\Delta$ bằng bao nhiêu đồng VNĐ và quét xem có trường nào xuất hiện trên giấy mà bị bỏ sót không (`Unextracted Evidence Scan`).  
> 2. **Phản hồi ngôn ngữ định hướng (Verbal Reflexion):** Chuyển hóa mã lỗi và độ lệch $\Delta$ thành một lời nhắc có cấu trúc gửi ngược lại cho mô hình LLM ở lượt suy luận thứ 2 để LLM tự nhận thức lỗi và tìm lại con số đúng trong văn bản OCR.  
> 3. **Khôi phục đối chứng (Grounded Math Recovery):** Mọi con số sau khi sửa đều bắt buộc phải tìm thấy bằng chứng tồn tại thực sự trên văn bản OCR gốc thì mới được chấp nhận, tuyệt đối không cho phép ép công thức cộng ngang một cách mù quáng."

---

### ❓ Câu hỏi 2: *"Tại sao các em lại chọn mô hình nhỏ `Qwen2.5-1.5B` (chỉ 1.5 tỷ tham số) mà không dùng các mô hình 7B, 14B hay 70B cho thông minh hơn?"*
> **💡 Cách trả lời ghi điểm:**  
> "Dạ, nhóm em chọn `Qwen2.5-1.5B-Instruct` vì **3 lý do thực tiễn triển khai tại Việt Nam**:  
> 1. **Chạy mượt trên phần cứng phổ thông (Edge / Consumer PC):** Model `1.5B` chỉ tốn khoảng **1.2 GB – 1.8 GB VRAM/RAM**, chạy trực tiếp được trên laptop sinh viên hoặc máy tính thu ngân siêu thị mà không cần thuê server GPU đắt tiền.  
> 2. **Tốc độ phản hồi thời gian thực (Low Latency):** Kết hợp với bộ định tuyến lai *Hybrid Router*, thời gian xử lý trung bình chỉ mất khoảng **2 – 3.8 giây/hóa đơn**, phù hợp để người dùng tương tác trực tiếp trên Web Studio.  
> 3. **Chứng minh giả thuyết khoa học của đề tài:** Một mô hình nhỏ `1.5B` nếu chạy đơn độc (Zero-shot) thì rất yếu (F1 chỉ đạt `63.75%`, lỗi số học tới `80%`). Nhưng khi được đặt vào khung kiến trúc **Nested-KIE (có bộ nhớ CMS Delta-Rule + tự sửa lỗi LSS)** của nhóm, độ chính xác của nó vọt lên **`92.72%`**! Điều đó chứng minh sức mạnh đến từ **kiến trúc hệ thống và thuật toán bộ nhớ** của nhóm chứ không phải nhờ lấy mô hình khổng lồ đè bẹp bài toán."

---

### ❓ Câu hỏi 3: *"Khi các em dùng bộ nhớ CMS để lấy ví dụ Few-shot đưa vào Prompt, làm sao đảm bảo không bị Rò rỉ dữ liệu (Data Leakage) — tức là lấy chính tờ hóa đơn đang test trong kho ra làm đáp án mẫu?"*
> **💡 Cách trả lời ghi điểm:**  
> "Dạ, nhóm em đã thiết lập **2 chốt chặn chống Data Leakage nghiêm ngặt** trong code (`cms_store.py` và `splits_70_10_20.json`):  
> 1. **Cách ly tập dữ liệu cứng:** Kho bộ nhớ `BoNho_CMS_FewShot_TrainOnly.jsonl` chỉ được nạp từ **816 mẫu của tập Train (70%)**, hoàn toàn không chứa bất kỳ mẫu nào thuộc tập Validation (10%) và tập Held-out Test (20%).  
> 2. **Chốt chặn toán học trong hàm truy xuất (`exclude_near_exact=True`):** Trong hàm `retrieve_similar_examples()`, bất kỳ mẫu ký ức nào trong kho có độ tương đồng Cosine 3-gram với hóa đơn đang quét vượt quá ngưỡng **`0.999`** đều bị bộ lọc loại bỏ ngay lập tức. Nhờ đó hệ thống chỉ được phép tham khảo các hóa đơn có *cùng kiểu bố cục cửa hàng*, chứ không bao giờ được nhìn thấy chính bản thân tờ hóa đơn đang kiểm thử."

---

### ❓ Câu hỏi 4: *"Nếu tầng OCR phía trước đọc sai nát bét cả chữ lẫn số thì tầng LLM và LSS phía sau có cứu được không? Làm sao biết lỗi là do OCR hay do LLM?"*
> **💡 Cách trả lời ghi điểm:**  
> "Dạ, đây chính là lý do nhóm em thiết kế **Thí nghiệm Cô lập Lỗi (Oracle vs. End-to-End Error Isolation)** trong module `error_analysis.py`!  
> - **Về khả năng cứu lỗi của tầng sau:** Nếu OCR đọc nhầm một số ký tự theo quy luật thị giác (như số `0` thành chữ `O` hoặc `@`, số `1` thành chữ `l`, hoặc đọc sai 1 dòng tổng tiền trong khi các dòng món ăn và tạm tính vẫn đúng), thì bộ khử nhiễu số kết hợp với phương trình kế toán của **LSS** hoàn toàn khôi phục lại được con số đúng.  
> - **Giới hạn thẳng thắn:** Tuy nhiên, nếu ảnh hóa đơn bị mờ nhòe hoàn toàn khiến OCR đọc mất sạch các con số trên cả dòng món ăn lẫn dòng tổng cộng, thì LLM cũng không được phép tự bịa ra số (cổng *OCR-Grounding Gate* sẽ chặn lại và bật cảnh báo vàng `CẦN NGƯỜI KIỂM DUYỆT`).  
> - **Cách tách lỗi khoa học:** Nhóm chạy song song 2 chế độ: chế độ **Oracle** (đưa văn bản chữ chuẩn Ground-Truth vào bộ trích xuất) và chế độ **End-to-End** (đưa văn bản do OCR đọc từ ảnh vào). Đối chiếu 2 kết quả này giúp nhóm phân loại chính xác từng lỗi thuộc về 1 trong 4 nhóm: `OCR_CORRUPTION` (lỗi do OCR đọc sai), `EXTRACTOR_MISS` (bỏ sót trường), `EXTRACTOR_WRONG_VALUE` (lấy sai giá trị), và `HALLUCINATION` (ảo giác)."

---

### ❓ Câu hỏi 5: *"Tại sao trong Bộ nhớ CMS của dự án lại phải dùng công thức Ma trận Delta-Rule ($M_t$) phức tạp của bài báo NeurIPS 2025 mà không chỉ dùng tìm kiếm từ khóa (TF-IDF / N-gram) thông thường?"*
> **💡 Cách trả lời ghi điểm:**  
> "Dạ, vì văn bản OCR của hóa đơn tiếng Việt có **độ nhiễu ký tự rất cao** (mất dấu, dính chữ, viết tắt tên món).  
> - Nếu chỉ tìm kiếm bằng từ khóa **Character 3-gram** bề mặt, khi một tờ hóa đơn bị OCR đọc sai nhiều chữ cái, điểm tương đồng từ vựng sẽ bị tụt giảm.  
> - Ngược lại, **Ma trận Bộ nhớ Liên kết Delta-Rule ($M_t$)** học mối liên hệ ánh xạ giữa *không gian đặc trưng văn bản OCR ($k_t$)* và *không gian cấu trúc nhãn JSON chuẩn 12 trường ($v_t$)*. Nhờ phép chiếu trực giao triệt tiêu nhiễu chéo $(I - \eta_t k_t k_t^\top)$, ma trận $M_t$ dự đoán được cấu trúc ngữ nghĩa kỳ vọng $\hat{v} = M_t k_q$ ngay cả khi đầu vào bị nhiễu nặng.  
> - Thực nghiệm chứng minh toán học của nhóm trong file `nested_learning_theoretical_proof.md` cho thấy: Quy tắc **Delta-Rule** giúp giảm **`89.25%` sai số hồi quy (MSE)** so với bộ nhớ Hebbian truyền thống và giữ độ chính xác truy xuất vượt trội (`+34%` đến `+46%` Top-1 Accuracy) khi văn bản bị cộng nhiễu Gaussian."
