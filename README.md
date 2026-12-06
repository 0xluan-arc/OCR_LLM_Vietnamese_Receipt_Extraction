# Nghiên cứu Ứng dụng OCR Kết hợp Mô hình Ngôn ngữ Lớn để Trích xuất Thông tin trên Ảnh Hóa đơn Bán lẻ Việt Nam

<div align="center">

**Nested-KIE & Agentic Self-Correcting Document AI (2026)**  
*Combining OCR, Small Document VLMs, Nested Learning (CMS + LSS) and Validator-Guided Agentic Zoom for Vietnamese Retail Receipts*

[![Python 3.10–3.11](https://img.shields.io/badge/Python-3.10%20%7C%203.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Web_Studio-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.8%2B-5C3EE8?logo=opencv&logoColor=white)](https://opencv.org/)
[![Ollama Local LLM](https://img.shields.io/badge/Ollama-Qwen2.5_1.5B_%2F_VL_3B-111827)](https://ollama.com/)
[![Pydantic v2](https://img.shields.io/badge/Pydantic-v2-E92063)](https://docs.pydantic.dev/)
[![Tests](https://img.shields.io/badge/Tests-132_Passed-2EA043)](./tests)

*Đề tài Nghiên cứu Khoa học Sinh viên — Năm học 2026–2027*

</div>

---

## 📋 Thông tin Chung về Đề tài (Project Metadata)

| Hạng mục | Nội dung chi tiết |
| :--- | :--- |
| **Tên đề tài (VI)** | Nghiên cứu ứng dụng OCR kết hợp mô hình ngôn ngữ lớn để trích xuất thông tin trên ảnh hóa đơn bán lẻ Việt Nam |
| **Tên đề tài (EN)** | *Combining OCR and Large Language Models for Key Information Extraction from Vietnamese Retail Receipt Images* |
| **Lĩnh vực nghiên cứu** | Document AI / IDP, Computer Vision & Natural Language Processing |
| **Thời gian thực hiện** | 19/10/2026 – 13/12/2026 (08 tuần) |
| **Giảng viên hướng dẫn** | **ThS. Nguyễn Hữu Trung** |
| **Nhóm nghiên cứu** | • **Nguyễn Minh Luân** *(Chủ nhiệm đề tài)* — Kiến trúc Nested-KIE & Agentic Zoom, Schema JSON, Prompt Engineering & Thực nghiệm LLM/VLM<br>• **Đặng Thanh Hòa** *(Thành viên)* — Thu thập & Gán nhãn dữ liệu, Tiền xử lý ảnh OpenCV & Thực nghiệm OCR<br>• **Nguyễn Thành Trung** *(Thành viên)* — Baseline Regex, Kiểm định số học (Validator), FastAPI & Giao diện Web Studio |

---

## 🚀 HƯỚNG DẪN NHANH CHO THÀNH VIÊN MỚI (CLONE VỀ & CHẠY NGAY)

Làm đúng tuần tự **6 bước** dưới đây, bất kỳ thành viên nào cũng có thể chạy trọn vẹn hệ thống trên máy cá nhân (Windows PowerShell):

### Yêu cầu tối thiểu
- **Hệ điều hành:** Windows 10/11 (64-bit) *(hỗ trợ cả Linux/macOS)*.
- **Python:** **`3.10` hoặc `3.11`** *(khuyến nghị `3.11`, tránh `3.13+` vì một số gói OCR chưa có wheel)*.
- **Phần cứng:** RAM tối thiểu `8 GB` (khuyến nghị `16 GB`). Máy **không có GPU rời vẫn chạy tốt** chế độ `Baseline` (Tesseract + Qwen2.5-1.5B); nếu muốn chạy thêm **Small VLM (`qwen2.5vl:3b`)** nên có GPU NVIDIA `6 GB VRAM`.

### Bước 1: Clone kho mã nguồn từ GitHub
```powershell
git clone https://github.com/0xluan-arc/OCR_LLM_Vietnamese_Receipt_Extraction.git
cd OCR_LLM_Vietnamese_Receipt_Extraction
```
> *Lưu ý:* Repo có sẵn kho ảnh hóa đơn (~800 MB) nên bước `git clone` có thể mất 1–3 phút tùy tốc độ mạng.

### Bước 2: Tạo môi trường ảo `.venv` và cài thư viện Python
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```
> *Mẹo Windows:* Nếu PowerShell báo lỗi chặn chạy script `Activate.ps1`, chạy 1 lần lệnh:
> `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser` rồi kích hoạt lại.

### Bước 3: Cài đặt Tesseract OCR (cho Windows)
```powershell
winget install --id UB-Mannheim.TesseractOCR --source winget --accept-package-agreements --accept-source-agreements
```
> Gói ngôn ngữ tiếng Việt (`vie.traineddata`) và tiếng Anh (`eng.traineddata`) **đã có sẵn** tại `data/tessdata/`, không cần tải thêm.

### Bước 4: Cài Ollama & Tải mô hình AI chạy cục bộ (100% miễn phí, không cần API key)
1. Tải và cài đặt **Ollama** tại: https://ollama.com/download (cài xong mở ứng dụng để thấy biểu tượng con lạc đà Ollama dưới khay hệ thống).
2. Tải mô hình LLM cốt lõi (**~986 MB**, nhẹ, chạy mượt trên mọi laptop):
   ```powershell
   ollama pull qwen2.5:1.5b-instruct
   ```
3. *(Tùy chọn — chỉ tải nếu bạn muốn chạy chế độ Small VLM / Agentic VLM)* Tải thêm model Vision-LLM (**~3.2 GB**, vừa khít GPU 6GB VRAM):
   ```powershell
   ollama pull qwen2.5vl:3b
   ```
4. Kiểm tra các model đã cài thành công:
   ```powershell
   ollama list
   ```

### Bước 5: Tạo file cấu hình `.env`
Sao chép `.env.example` thành `.env`:
```powershell
Copy-Item .env.example .env
```
Sau đó mở file `.env` và chỉnh về cấu hình chuẩn chạy cục bộ dưới đây:
```ini
APP_ENV=development
DEBUG=True

# OCR mặc định: "tesseract" (nhanh, ổn định) hoặc "paddleocr" (nếu đã cài PaddleOCR+VietOCR)
OCR_ENGINE=tesseract
TESSERACT_CMD=C:\Program Files\Tesseract-OCR\tesseract.exe

# Local LLM qua Ollama (miễn phí, bảo mật)
LLM_PROVIDER=ollama
LLM_MODEL=qwen2.5:1.5b-instruct
LLM_BASE_URL=http://localhost:11434/v1

# Cấu hình kiến trúc Agentic VLM 2026 (tương thích ngược mặc định "baseline")
PIPELINE_MODE=baseline
ENABLE_WILD_PREPROCESSING=False
VLM_BACKEND=ollama
VLM_MODEL=qwen2.5vl:3b
VLM_BASE_URL=http://localhost:11434
VLM_ALLOW_FALLBACK=True
AGENTIC_MAX_RETRIES=2
```

### Bước 6: Kiểm thử & Mở giao diện Web Studio
1. **Chạy toàn bộ bộ unit test** để xác nhận môi trường cài đặt chuẩn 100%:
   ```powershell
   .\.venv\Scripts\python.exe -m pytest -q
   ```
   *Kết quả chuẩn:* Toàn bộ test **passed** (chạy offline, không cần tải thêm weights).

2. **Khởi chạy Web Studio (FastAPI + Modern SPA):**
   ```powershell
   .\run_web_studio.ps1
   ```
   *(Hoặc chạy bằng Python: `.\.venv\Scripts\python.exe scripts\run_web_studio.py --port 8000`)*

3. Mở trình duyệt truy cập:
   - **Web Studio UI:** http://localhost:8000
   - **Swagger API Docs:** http://localhost:8000/docs
   - **Kiểm tra trạng thái hệ thống:** http://localhost:8000/api/status

---

## 💻 Hướng dẫn Sử dụng Web Studio (3 Chế độ & Demo Hội đồng)

Trên giao diện **http://localhost:8000**, bạn có thể chọn sẵn 1 trong 10 hóa đơn mẫu ở ô **`-- Chọn nhanh hóa đơn kiểm thử mẫu --`** $\to$ bấm **Nạp mẫu**, hoặc kéo thả ảnh hóa đơn từ máy tính:

1. **`Pipeline Mode = Baseline (Luồng cũ chuẩn)`**:
   - Chạy nhanh nhất (~0.6–2 giây/ảnh), dùng Classic OCR (`Tesseract 5` hoặc `PaddleOCR + VietOCR`) + `Hybrid Nested Router (Regex -> Qwen2.5-1.5B + CMS + LSS)`.
2. **`Pipeline Mode = Small VLM (Single Pass)`**:
   - Đọc ảnh trực tiếp bằng Small Vision-LLM (`qwen2.5vl:3b` / `glm-ocr` / `paddleocr-vl-1.6`), tự giải phóng VRAM (`keep_alive=0`) trước khi chuyển sang LLM chuẩn hóa JSON.
3. **`Pipeline Mode = Agentic Self-Correcting Zoom`** *(Khuyến nghị demo)*:
   - Bật thêm **`Wild CV Preprocessing`** và **`Ảnh Crop HITL`**.
   - Thử nạp mẫu **`05 Hoa Don Sai So Hoc Test Validator`**: hệ thống sẽ tự phát hiện sai toán học, cắt vùng tổng tiền, phóng to 2× để Re-OCR, kích hoạt **`Best-State Rollback`** bảo vệ số liệu và hiện khung **`🔍 Nhật ký Agentic Zoom & HITL Crop Inspector`** kèm ảnh crop vùng lỗi!
4. **Học liên tục tại chỗ (CMS):** Sau khi chỉnh tay (nếu cần), bấm **`🧠 Củng cố vào CMS & Cập nhật Ma trận M_t`** để hệ thống nhớ mẫu cửa hàng đó cho lần quét tiếp theo, hoặc bấm **`📥 Xuất Excel (.xlsx)`** để tải file kế toán 2 sheet.

---

## 🧪 Hướng dẫn Chạy Thực nghiệm Ablation Study & Huấn luyện

### 1. Chạy Smoke Test Ablation Study trên máy cá nhân (Nhẹ, 5 ảnh)
So sánh song song 3 cấu hình (`baseline`, `wild_prep_vlm`, `agentic_vlm`) với ràng buộc khoa học **`allow_fallback=False`** (cấm fallback ngầm):
```powershell
# Chạy nhẹ không cần VLM (chỉ so Baseline vs Agentic Classic):
.\.venv\Scripts\python.exe scripts\run_ablation.py --dataset data\03_HoaDon_MoPhong_KiemThu_10Mau --limit 5 --configs baseline agentic_classic --output-dir experiments\ablation_smoke_test

# Chạy đủ 3 cấu hình (yêu cầu đã chạy `ollama pull qwen2.5vl:3b`):
.\.venv\Scripts\python.exe scripts\run_ablation.py --dataset data\03_HoaDon_MoPhong_KiemThu_10Mau --limit 5 --vlm-model qwen2.5vl:3b --output-dir experiments\ablation_vlm_real_v2
```
Kết quả tự động xuất ra 3 định dạng trong thư mục `--output-dir`:
- `ablation_summary.md` (bảng Markdown dán trực tiếp vào báo cáo)
- `ablation_summary.csv` (mở bằng Excel / vẽ biểu đồ)
- `ablation_details_<config>.jsonl` (log audit chi tiết từng ảnh: `actual_engine_used`, `retry_count`, `rolled_back`, `needs_human_review`, `latency_s`)

### 2. Chạy Batch lớn (20–200 ảnh VLM) hoặc Fine-tune QLoRA 4-bit
> ⚠️ **Khuyến nghị bảo vệ laptop:** KHÔNG nên chạy batch hàng trăm ảnh VLM hoặc train QLoRA trực tiếp trên laptop vì sẽ nóng máy và kéo dài thời gian.
> - Để fine-tune QLoRA `Qwen2.5-1.5B-Instruct` (~15–25 phút, miễn phí), hãy upload và chạy notebook [`notebooks/NCKH_Train_QLoRA_Qwen25.ipynb`](./notebooks/NCKH_Train_QLoRA_Qwen25.ipynb) trên **Google Colab (GPU T4 15GB VRAM)**.

---

## 🏗️ Kiến trúc Hệ thống (Agentic Self-Correcting Document AI)

Hệ thống vận hành theo **Strategy Pattern (tương thích ngược 100%)**, nâng cấp từ pipeline 1 chiều lên **vòng kín tự sửa lỗi 6 trạm**:

```mermaid
flowchart LR
    A["📷 Ảnh Hóa đơn<br/>(.jpg, .png, .webp)"] --> B["🛠️ Wild CV Enhancer<br/>(Orient 90°, Perspective,<br/>Dewarp, Shadow/Glare)<br/>+ CoordinateMapper"]
    B --> C["🔤 Pluggable OCR<br/>(Tesseract / Paddle+VietOCR<br/>hoặc Small VLM 0.9B–3B)<br/>+ VRAM unload()"]
    C --> D["🧠 Hybrid Nested Router<br/>(Fast Regex -> Slow Qwen2.5-1.5B<br/>+ CMS Delta/Omega Rule)"]
    D --> E["🛡️ LSS Validator<br/>(3 ràng buộc toán học<br/>+ Chống ảo giác + Anomalies)"]
    E -- "Hợp lệ" --> H["💻 FastAPI Web Studio<br/>JSON 12 trường & Excel"]
    E -- "Lệch toán / Thiếu Total<br/>(retry <= 2)" --> F["🔍 Agentic Zoom<br/>Crop ảnh gốc (+12% pad, 2x)<br/>-> Re-OCR -> unload()"]
    F --> G["♻️ LLM Self-Correction<br/>+ Best-State Rollback"]
    G --> E
    E -- "Vẫn lệch sau max_retries" --> I["👤 HITL Review<br/>(needs_human_review=True<br/>+ agentic_trace)"]
```

### Tóm tắt Số liệu Thực nghiệm Đã Kiểm chứng
*(Chi tiết đối chiếu đầy đủ với 3 bài báo gốc MC-OCR 2021, LMDX ACL 2024, Nested Learning NeurIPS 2025 xem tại [`docs/01_thong_so_goc_chuan.md`](./docs/01_thong_so_goc_chuan.md), [`docs/02_thong_so_cai_tien_du_an.md`](./docs/02_thong_so_cai_tien_du_an.md) và [`docs/so_sanh_bai_bao_goc.md`](./docs/so_sanh_bai_bao_goc.md)).*

| Hạng mục đánh giá | Baseline Gốc | Hệ thống Cải tiến (`Nested-KIE` / `Agentic`) | Nguồn kiểm chứng |
| :--- | :---: | :---: | :--- |
| **OCR ảnh chụp di động (CER ↓)** | `93.99%` (`Tesseract Raw`) | **`38.22%`** (`Paddle+VietOCR+Prep`, **-59.34%**) | [`experiments/ocr_engine_benchmark_mt2.md`](./experiments/ocr_engine_benchmark_mt2.md) |
| **KIE 12 trường (`Qwen2.5-1.5B`, F1 ↑)** | `63.75%` (`Zero-shot`) / `87.61%` (`Regex`) | **`92.72%`** (`Full Hybrid + CMS + LSS`) | [`experiments/end_to_end_real_receipts_mt3_mt4.md`](./experiments/end_to_end_real_receipts_mt3_mt4.md) |
| **4 trường tài chính cốt lõi (F1 ↑)** | `22.86% – 88.00%` | **`100.00%`** (`subtotal`, `discount`, `vat`, `total`) | [`experiments/end_to_end_real_receipts_mt3_mt4.md`](./experiments/end_to_end_real_receipts_mt3_mt4.md) |
| **Sai số toán học & Ảo giác (↓)** | MathErr `80.00%` \| Ảo giác `11.98%` | MathErr **`20.00%`** \| Ảo giác **`1.44%`** | [`experiments/end_to_end_real_receipts_mt3_mt4.md`](./experiments/end_to_end_real_receipts_mt3_mt4.md) |
| **Bộ nhớ CMS (MSE ↓ / Top-1 nhiễu ↑)** | `Hebbian`: `2.6396` / `15.6%` | `Delta+Omega`: **`0.2656` (-89.94%)** / **`58.9%`** | [`experiments/nested_learning_theoretical_proof.md`](./experiments/nested_learning_theoretical_proof.md) |
| **Tối ưu Small VLM (`qwen2.5vl:3b`, 5 mẫu)** | Trước tối ưu: `40%` EM (`52.8s`) | Sau tối ưu: **`100%` EM** (`17.8s – 24.7s`, **3× nhanh hơn**) | [`experiments/ablation_vlm_real_v2/ablation_summary.md`](./experiments/ablation_vlm_real_v2/ablation_summary.md) |

---

## 📂 Cấu trúc Thư mục Dự án

```text
OCR_LLM_Vietnamese_Receipt_Extraction/
├── README.md                             # Tài liệu tổng quan & hướng dẫn cài đặt cho thành viên
├── run_web_studio.ps1                    # Khởi chạy nhanh FastAPI Web Studio (Windows)
├── requirements.txt / pyproject.toml     # Thư viện & cấu hình package
├── .env.example                          # Mẫu cấu hình biến môi trường
├── src/receipt_extraction/
│   ├── config.py                         # Cấu hình tập trung (OCR, LLM, AgenticVLMSettings)
│   ├── schemas/receipt.py                # Pydantic v2 Schema 12 trường + ExtractionMetadata
│   ├── preprocess/
│   │   ├── image_validator.py            # Kiểm định ảnh đầu vào (kích thước, độ mờ Laplacian)
│   │   ├── preprocessor.py               # Tiền xử lý Baseline (EXIF, Deskew, LAB/CLAHE)
│   │   └── wild_enhancer.py              # In-the-Wild CV (Perspective, Dewarp, CoordinateMapper)
│   ├── ocr/
│   │   ├── base.py / factory.py          # Interface BaseOCREngine & OCR Factory
│   │   ├── tesseract_ocr.py              # Adapter Tesseract 5 (vie+eng)
│   │   ├── vietocr_engine.py             # Adapter PaddleOCR (DBNet) + VietOCR
│   │   └── small_vlm_engine.py           # Adapter Small VLM (6GB VRAM, unload, allow_fallback)
│   ├── extraction/
│   │   ├── regex_baseline.py             # Fast-Path Regex Baseline B1
│   │   ├── llm_extractor.py              # Qwen2.5 LLM Extractor + LMDX layout + LSS Retry
│   │   └── hybrid_extractor.py           # Hybrid Nested Router (Fast Regex -> Slow LLM)
│   ├── memory/cms_store.py               # Continuum Memory Store (Delta Rule & Omega Rule)
│   ├── optimizers/nested_optimizers.py   # M3 Multi-Scale Momentum Muon Optimizer
│   ├── validation/receipt_validator.py   # LSS Validator + detect_validation_anomalies()
│   ├── pipeline/agentic_loop.py          # Vòng lặp Validator-Guided Agentic Zoom & Rollback
│   ├── api/server.py                     # FastAPI REST API (/api/extract, /api/cms/save, /api/export/excel)
│   └── web/static/index.html             # Giao diện Web Studio SPA + Agentic Zoom Inspector
├── scripts/
│   ├── run_web_studio.py                 # CLI chạy Web Studio
│   ├── run_ablation.py                   # Ablation Study 3 cấu hình (Markdown + CSV + JSONL)
│   └── run_nested_learning_experiments.py# Thực nghiệm chứng minh lý thuyết Delta/Omega & M3
├── tests/                                # 132 Unit & Integration Tests (chạy offline)
├── docs/                                 # Cẩm nang ôn tập, bảng số liệu bài báo gốc & đối chiếu
├── experiments/                          # Báo cáo thực nghiệm đo thật & CSV chuẩn
├── notebooks/                            # Notebook Fine-tune QLoRA trên Google Colab T4
└── data/                                 # Bộ hóa đơn mẫu, MC-OCR 2021, tự chụp & chia tập
```

---

## 🛠️ Xử lý Nhanh Các Lỗi Thường Gặp (Troubleshooting)

| Triệu chứng | Nguyên nhân | Cách khắc phục nhanh |
| :--- | :--- | :--- |
| PowerShell báo lỗi đỏ khi chạy `Activate.ps1` | Chính sách bảo mật Windows mặc định chặn script | Chạy `Set-ExecutionPolicy RemoteSigned -Scope CurrentUser` rồi chạy lại |
| Mở Web Studio không thấy nút mới | Trình duyệt giữ cache cũ | Nhấn **`Ctrl + F5`** (Hard Reload) hoặc khởi động lại `.\run_web_studio.ps1` |
| Báo lỗi không kết nối được Ollama (`11434`) | Chưa mở ứng dụng Ollama hoặc chưa pull model | Mở app Ollama, kiểm tra `ollama list`, chạy `ollama pull qwen2.5:1.5b-instruct` |
| `run_ablation.py` báo `VLMBackendUnavailableError` | Chưa pull model VLM trong khi `allow_fallback=False` | Chạy `ollama pull qwen2.5vl:3b` hoặc dùng `--configs baseline agentic_classic` |
| Lỗi `tesseract is not installed` | Chưa cài binary Tesseract hoặc sai đường dẫn | Cài qua `winget` ở Bước 3 và kiểm tra `TESSERACT_CMD` trong `.env` |

---

## 🤝 Quy tắc Làm việc Nhóm trên Git (Team Workflow)
1. **KHÔNG bao giờ commit** file `.env` (chứa cấu hình cục bộ/API key), thư mục `.venv/`, hoặc file `.zip` > 50 MB lên GitHub.
2. Trước khi `git push`, luôn chạy kiểm thử nhanh: `.\.venv\Scripts\python.exe -m pytest -q` đảm bảo xanh 100%.
3. Luôn tách rõ dữ liệu đo thật (lưu trong `experiments/`) — không đưa số liệu giả lập vào báo cáo khoa học.

---

## 📄 Trích dẫn (Citation)

```bibtex
@misc{luan2026vnreceiptkie,
  title        = {Combining OCR and Large Language Models for Key Information Extraction from Vietnamese Retail Receipt Images},
  author       = {Nguyen, Minh Luan and Dang, Thanh Hoa and Nguyen, Thanh Trung and Nguyen, Huu Trung},
  year         = {2026},
  howpublished = {\url{https://github.com/0xluan-arc/OCR_LLM_Vietnamese_Receipt_Extraction}},
  note         = {Student Scientific Research Project — Nested-KIE & Agentic Self-Correcting Document AI}
}
```
