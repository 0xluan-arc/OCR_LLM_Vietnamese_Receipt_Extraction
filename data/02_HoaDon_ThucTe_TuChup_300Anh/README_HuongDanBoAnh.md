# HƯỚNG DẪN LƯU TRỮ 300 ẢNH HÓA ĐƠN BÁN LẺ TỰ CHỤP

Thư mục này dành riêng để lưu trữ **300 ảnh hóa đơn bán lẻ tiếng Việt tự chụp thực tế** (siêu thị, cửa hàng tiện lợi, quán cà phê, nhà thuốc, quán ăn).

## 1. Cấu trúc thư mục
- `images/`: Nơi bỏ các file ảnh gốc chụp bằng điện thoại (`.jpg`, `.png`).
  - Quy tắc đặt tên khuyến nghị: `tuchup_001.jpg`, `tuchup_002.jpg`, ..., `tuchup_300.jpg`.
- `annotations/`: Nơi lưu file nhãn chuẩn (`.json`) và văn bản OCR chuẩn (`.txt`) tương ứng.

## 2. Tiêu chuẩn chụp & ẩn danh dữ liệu
1. Chụp rõ toàn bộ mặt hóa đơn (bao gồm cả hóa đơn phẳng và hóa đơn hơi nhăn/nghiêng thực tế).
2. Che thông tin cá nhân nhạy cảm (4 số cuối thẻ ngân hàng, tên/SĐT khách hàng cá nhân) trước khi đưa vào kho.
3. Tuân thủ quy ước gán nhãn 12 trường tại `docs/annotation_guideline_v1.md`.
