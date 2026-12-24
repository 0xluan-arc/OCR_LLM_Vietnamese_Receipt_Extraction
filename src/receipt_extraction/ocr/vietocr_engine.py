"""Adapter OCR Tiếng Việt chuyên biệt (VietOCREngine & PaddleVietOCREngine) cho Mục tiêu MT2.

Hỗ trợ quy trình nhận dạng 2 giai đoạn (Two-Stage Vietnamese OCR):
1. Phát hiện vùng dòng chữ (Text Line Detection):
   - Tùy chọn 1 (PaddleVietOCREngine): Dùng bộ phát hiện DBNet của PaddleOCR (det=True, rec=False)
     hoặc bộ phát hiện dòng lai đa tỷ lệ OpenCV + Layout Box Fusion khi chưa tải gói paddleocr.
   - Tùy chọn 2 (VietOCREngine): Dùng hộp bao dòng chữ từ Tesseract hoặc phân tách hình thái học OpenCV.
2. Nhận dạng chuỗi ký tự tiếng Việt có dấu (Text Recognition):
   - Sử dụng mô hình VGG-Seq2Seq / VGG-Transformer của thư viện `vietocr` (`vgg_seq2seq` hoặc `vgg_transformer`)
     kết hợp chuẩn hóa dòng chữ hóa đơn in nhiệt (loại bỏ nhiễu viền và dòng mờ độ tin cậy thấp).
"""

from __future__ import annotations

import copy
import io
import logging
import os
import re
import sys
import tempfile
import time
import types
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

logger = logging.getLogger(__name__)

import cv2
import numpy as np
from PIL import Image

from .base import BaseOCREngine, OCRBoundingBox, OCRLine, OCRResult
from .tesseract_ocr import TesseractOCREngine


def _ensure_pkg_resources_shim() -> None:
    """Đảm bảo gói `gdown` bên trong `vietocr` không bị lỗi thiếu `pkg_resources` trên setuptools>=81."""
    if "pkg_resources" in sys.modules:
        return
    try:
        import pkg_resources  # noqa: F401
    except ImportError:
        shim = types.ModuleType("pkg_resources")
        shim.get_distribution = lambda _name: types.SimpleNamespace(version="5.2.0")  # type: ignore[attr-defined]
        sys.modules["pkg_resources"] = shim


# Cấu hình nội tuyến chuẩn của VietOCR (giúp khởi tạo không cần tải file .yml qua mạng)
_VIETOCR_BASE_VOCAB = (
    "aAàÀảẢãÃáÁạẠăĂằẰẳẲẵẴắẮặẶâÂầẦẩẨẫẪấẤậẬbBcCdDđĐeEèÈẻẺẽẼéÉẹẸêÊềỀểỂễỄếẾệỆ"
    "fFgGhHiIìÌỉỈĩĨíÍịỊjJkKlLmMnNoOòÒỏỎõÕóÓọỌôÔồỒổỔỗỖốỐộỘơƠờỜởỞỡỠớỚợỢpPqQrRsStTuU"
    "ùÙủỦũŨúÚụỤưƯừỪửỬữỮứỨựỰvVwWxXyYỳỲỷỶỹỸýÝỵỴzZ0123456789!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~ "
)

_BUILTIN_VIETOCR_CONFIGS: Dict[str, Dict[str, Any]] = {
    "vgg_seq2seq": {
        "vocab": _VIETOCR_BASE_VOCAB,
        "device": "cpu",
        "seq_modeling": "seq2seq",
        "backbone": "vgg19_bn",
        "cnn": {
            "pretrained": False,
            "ss": [[2, 2], [2, 2], [2, 1], [2, 1], [1, 1]],
            "ks": [[2, 2], [2, 2], [2, 1], [2, 1], [1, 1]],
            "hidden": 256,
        },
        "transformer": {
            "encoder_hidden": 256,
            "decoder_hidden": 256,
            "img_channel": 256,
            "decoder_embedded": 256,
            "dropout": 0.1,
        },
        "optimizer": {"max_lr": 0.001, "pct_start": 0.1},
        "trainer": {"batch_size": 32, "print_every": 200, "valid_every": 4000, "iters": 100000},
        "dataset": {
            "name": "data",
            " image_height": 32,
            "image_height": 32,
            "image_min_width": 32,
            "image_max_width": 512,
        },
        "dataloader": {"num_workers": 3, "pin_memory": True},
        "aug": {"image_aug": True, "masked_language_model": True},
        "predictor": {"beamsearch": False},
        "quiet": False,
        "weights": "https://vocr.vn/data/vietocr/vgg_seq2seq.pth",
    },
    "vgg_transformer": {
        "vocab": _VIETOCR_BASE_VOCAB,
        "device": "cpu",
        "seq_modeling": "transformer",
        "backbone": "vgg19_bn",
        "cnn": {
            "pretrained": False,
            "ss": [[2, 2], [2, 2], [2, 1], [2, 1], [1, 1]],
            "ks": [[2, 2], [2, 2], [2, 1], [2, 1], [1, 1]],
            "hidden": 256,
        },
        "transformer": {
            "d_model": 256,
            "nhead": 8,
            "num_encoder_layers": 6,
            "num_decoder_layers": 6,
            "dim_feedforward": 2048,
            "max_seq_length": 1024,
            "pos_dropout": 0.1,
            "trans_dropout": 0.1,
        },
        "optimizer": {"max_lr": 0.0003, "pct_start": 0.1},
        "trainer": {"batch_size": 32, "print_every": 200, "valid_every": 4000, "iters": 100000},
        "dataset": {
            "name": "data",
            "image_height": 32,
            "image_min_width": 32,
            "image_max_width": 512,
        },
        "dataloader": {"num_workers": 3, "pin_memory": True},
        "aug": {"image_aug": True, "masked_language_model": True},
        "predictor": {"beamsearch": False},
        "quiet": False,
        "weights": "https://vocr.vn/data/vietocr/vgg_transformer.pth",
    },
}


def load_pil_image(image_input: Union[str, Path, bytes, Any]) -> Image.Image:
    """Chuyển đổi đầu vào đa định dạng (đường dẫn, bytes, ndarray, PIL.Image) sang PIL.Image RGB."""
    if isinstance(image_input, (str, Path)):
        p = Path(image_input)
        if not p.is_file():
            raise FileNotFoundError(f"Không tìm thấy tệp ảnh tại: {p}")
        return Image.open(str(p)).convert("RGB")
    if isinstance(image_input, bytes):
        return Image.open(io.BytesIO(image_input)).convert("RGB")
    if isinstance(image_input, Image.Image):
        return image_input.convert("RGB")
    if isinstance(image_input, np.ndarray):
        if image_input.ndim == 2:
            return Image.fromarray(image_input).convert("RGB")
        if image_input.shape[2] == 3:
            rgb = cv2.cvtColor(image_input, cv2.COLOR_BGR2RGB)
            return Image.fromarray(rgb)
        return Image.fromarray(image_input).convert("RGB")
    raise ValueError("Định dạng ảnh đầu vào không hợp lệ (hỗ trợ Path, str, bytes, PIL.Image, np.ndarray).")


def detect_line_boxes_opencv(pil_img: Image.Image) -> List[OCRBoundingBox]:
    """Phát hiện hộp bao từng dòng văn bản bằng phép biến đổi hình thái học OpenCV (Morphological Horizontal Dilation)."""
    rgb = np.array(pil_img)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) if rgb.ndim == 3 else rgb
    h_img, w_img = gray.shape[:2]

    # Nhị phân hóa thích nghi ngược (chữ trắng trên nền đen)
    thresh = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 25, 15
    )

    # Giãn nở theo chiều ngang để nối các chữ cái trên cùng một dòng
    kernel_w = max(15, w_img // 25)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_w, 3))
    dilated = cv2.dilate(thresh, kernel, iterations=1)

    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes: List[OCRBoundingBox] = []

    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if w < 20 or h < 8:
            continue
        pad_x = 4
        pad_y = 2
        x0 = max(0, x - pad_x)
        y0 = max(0, y - pad_y)
        x1 = min(w_img, x + w + pad_x)
        y1 = min(h_img, y + h + pad_y)
        boxes.append(OCRBoundingBox(x_min=int(x0), y_min=int(y0), x_max=int(x1), y_max=int(y1)))

    # Sắp xếp từ trên xuống dưới, từ trái sang phải
    boxes.sort(key=lambda b: (b.y_min // 10, b.x_min))
    return boxes


def merge_horizontal_boxes_into_lines(
    boxes: Sequence[OCRBoundingBox],
    w_img: int,
    h_img: int,
    y_overlap_ratio: float = 0.45,
    max_x_gap_ratio: float = 0.22,
) -> List[OCRBoundingBox]:
    """Gom các hộp bao từ/cụm từ nằm trên cùng một dòng ngang thành hộp bao dòng hoàn chỉnh.

    Cải tiến Reading Order cho hóa đơn nhiều cột (A4/A5/bảng):
    - Gom cụm theo dải dòng ngang (row bands) dựa trên độ chồng lấp trục Y.
    - Sắp xếp các hộp trong cùng một dòng theo thứ tự từ trái sang phải (x_min).
    - Kiểm tra khoảng cách ngang (Delta X): nếu khoảng trống giữa 2 cụm từ vượt quá ngưỡng cột
      (max_x_gap), tách thành các cụm cột riêng biệt trên cùng dòng thay vì gộp dính chùm.
    """
    if not boxes:
        return []

    valid_boxes = [
        b for b in boxes
        if (b.x_max - b.x_min) >= 6 and (b.y_max - b.y_min) >= 6
    ]
    if not valid_boxes:
        return []

    # Bước 1: Sắp xếp theo tâm Y để phân cụm thành các hàng ngang (row bands)
    by_y = sorted(valid_boxes, key=lambda b: ((b.y_min + b.y_max) * 0.5, b.x_min))
    rows: List[List[OCRBoundingBox]] = []

    for b in by_y:
        bh = max(1, b.y_max - b.y_min)
        b_cy = (b.y_min + b.y_max) * 0.5
        placed = False
        for row in rows:
            # So sánh với hộp đại diện của hàng hiện tại
            r_ymin = min(rb.y_min for rb in row)
            r_ymax = max(rb.y_max for rb in row)
            rh = max(1, r_ymax - r_ymin)
            r_cy = (r_ymin + r_ymax) * 0.5
            overlap_y = min(r_ymax, b.y_max) - max(r_ymin, b.y_min)
            min_h = min(rh, bh)
            center_diff = abs(r_cy - b_cy)
            if overlap_y >= y_overlap_ratio * min_h or center_diff <= 0.48 * min_h:
                row.append(b)
                placed = True
                break
        if not placed:
            rows.append([b])

    # Bước 2: Trong từng hàng ngang, sắp xếp từ trái sang phải (x_min) và kiểm tra khoảng cách cột Delta X
    max_x_gap = max(40, int(w_img * max_x_gap_ratio)) if w_img > 0 else 120
    merged: List[OCRBoundingBox] = []

    for row in rows:
        row.sort(key=lambda b: (b.x_min, b.y_min))
        cur = row[0]
        for b in row[1:]:
            cur_h = max(1, cur.y_max - cur.y_min)
            bh = max(1, b.y_max - b.y_min)
            delta_x = b.x_min - cur.x_max
            # Ngưỡng tách cột: khoảng trống ngang quá lớn so với chiều rộng ảnh và chiều cao chữ
            col_gap_limit = max(max_x_gap, int(3.5 * max(cur_h, bh)))
            if delta_x <= col_gap_limit:
                cur = OCRBoundingBox(
                    x_min=max(0, min(cur.x_min, b.x_min)),
                    y_min=max(0, min(cur.y_min, b.y_min)),
                    x_max=min(w_img, max(cur.x_max, b.x_max)),
                    y_max=min(h_img, max(cur.y_max, b.y_max)),
                )
            else:
                merged.append(cur)
                cur = b
        merged.append(cur)

    return merged


_FINANCIAL_LINE_KEYWORDS_RE = re.compile(
    r"(?:tong|cong|tien|thanh\s*toan|tam\s*tinh|giam|chiet\s*khau|khuyen\s*mai|"
    r"vat|thue|gtgt|mst|ma\s*so|sdt|dien\s*thoai|tel|hotline|hoa\s*don|so\s*hd|"
    r"ngay|gio|sl|don\s*gia|thanh\s*tien|vnd|vnđ|subtotal|discount|total|tax|cash)",
    flags=re.IGNORECASE,
)
_MONEY_AMOUNT_RE = re.compile(r"(?:\d{1,3}(?:[.,]\d{3})+|\d+\s*(?:k|đ|vnd|vnđ|%))", flags=re.IGNORECASE)


def clean_thermal_receipt_line_text(text: str) -> str:
    """Làm sạch văn bản dòng hóa đơn: loại bỏ ký tự viền bàn ở 2 đầu, giữ cấu trúc cột bảng và chuẩn hóa số tiền."""
    if not text:
        return ""
    s = text.strip()
    # Loại bỏ ký tự nhiễu viền ở đầu/cuối dòng (ví dụ: '= | ', '— ', '¬ ', '+---+')
    s = re.sub(r"^[^A-Za-z0-9\u00C0-\u1EF9+\-(]+", "", s)
    s = re.sub(r"[^A-Za-z0-9\u00C0-\u1EF9%.,:)\]]+$", "", s).strip()
    if not s:
        return ""
    # Chuẩn hóa các đường kẻ bảng liên tiếp ở giữa dòng (ví dụ: '||' hoặc '| --- |') thành ' | '
    s = re.sub(r"\s*\|\s*", " | ", s)
    s = re.sub(r"(?:\s*\|\s*){2,}", " | ", s)
    # Khắc phục lỗi khoảng trắng chèn giữa dấu phẩy/chấm phân cách hàng nghìn: '27 , 866' -> '27,866'
    s = re.sub(r"(\d)\s*([,\.])\s*(\d{3})\b", r"\1\2\3", s)
    # Khắc phục dấu trừ bị đọc nhầm thành '=' hoặc '~' trước số tiền giảm giá
    s = re.sub(r"(?<=\s)[=~](\d+[.,]\d+%?)", r"-\1", s)
    s = re.sub(r"\s+", " ", s).strip(" |")
    return s


def is_valid_receipt_ocr_line(text: str, confidence: float) -> bool:
    """Kiểm định xem một dòng OCR có phải là văn bản thực sự trên hóa đơn hay nhiễu từ vùng làm mờ/nền bàn.

    Đã nới lỏng cho hóa đơn có bảng biểu (|, ---) và bảo vệ 100% các dòng chứa từ khóa tài chính / số tiền.
    """
    if not text:
        return False

    alnum = sum(c.isalnum() for c in text)
    digits = sum(c.isdigit() for c in text)
    if alnum < 2 and digits < 1:
        return False

    # Kiểm tra tín hiệu tài chính / số tiền để bảo vệ tuyệt đối dòng quan trọng
    import unicodedata
    norm_no_accent = "".join(
        c for c in unicodedata.normalize("NFD", text.lower().replace("đ", "d"))
        if unicodedata.category(c) != "Mn"
    )
    has_financial_signal = bool(
        _FINANCIAL_LINE_KEYWORDS_RE.search(norm_no_accent)
        or _MONEY_AMOUNT_RE.search(norm_no_accent)
        or _MONEY_AMOUNT_RE.search(text.lower())
    )

    # Loại bỏ các ký tự kẻ khung bảng (|, -, +, =, _, ~, *) trước khi tính tỷ lệ chữ/số
    stripped_table_chars = re.sub(r"[\|\-\+=\_~\*\s]+", "", text)
    effective_len = max(1, len(stripped_table_chars))
    alnum_ratio_clean = alnum / float(effective_len)
    alnum_ratio_raw = alnum / float(len(text))

    if not has_financial_signal:
        # Nới lỏng tỷ lệ chữ/số: chỉ loại bỏ khi cả chuỗi đã lọc viền bảng vẫn chứa quá nhiều ký tự rác
        if alnum_ratio_clean < 0.45 and alnum_ratio_raw < 0.30:
            return False

    # Các dòng có tín hiệu tài chính hoặc chữ số tiền tệ/số lượng được phép ngưỡng tin cậy thấp hơn
    if has_financial_signal:
        min_conf = 0.32
    elif digits >= 2:
        min_conf = 0.38
    else:
        min_conf = 0.55

    if confidence < min_conf:
        return False
    return True


def clean_tabular_document_for_ocr(pil_img: Image.Image) -> Tuple[Image.Image, bool]:
    """Tự động phát hiện hóa đơn dạng bảng/khung viền A4/A5 và khử đường kẻ lưới + watermark màu.

    - Bảo toàn 100% ảnh hóa đơn in nhiệt thông thường (is_tabular=False).
    - Khi phát hiện lưới bảng (dọc + ngang), dùng phép chiếu kênh cực đại max(R,G,B) để loại bỏ
      watermark/dấu mộc màu (đỏ/xanh nhạt), xóa khung viền trang trí ngoài cùng và xóa đường kẻ bảng
      để tránh Tesseract/OCR đọc dọc theo viền hoặc bỏ sót các dòng trong bảng.
    """
    try:
        rgb = np.array(pil_img.convert("RGB"))
        h, w = rgb.shape[:2]
        if h < 300 or w < 300:
            return pil_img, False

        r, g, b = cv2.split(rgb)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        inv = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY_INV)[1]

        h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(60, w // 12), 1))
        v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(60, h // 18)))
        h_lines = cv2.morphologyEx(inv, cv2.MORPH_OPEN, h_kernel)
        v_lines = cv2.morphologyEx(inv, cv2.MORPH_OPEN, v_kernel)

        v_ratio = np.count_nonzero(v_lines) / float(h * w)
        h_ratio = np.count_nonzero(h_lines) / float(h * w)
        has_table = (v_ratio > 0.0005 and h_ratio > 0.0005) or (v_ratio + h_ratio > 0.003)
        if not has_table:
            return pil_img, False

        # Bảo toàn cả chữ đen, chữ xanh đậm VÀ số hóa đơn in mực đỏ đậm (min(R,G,B) < 95),
        # đồng thời xóa sạch watermark màu nhạt / nền giấy (min(R,G,B) >= 95 và max(R,G,B) > 170)
        max_c = np.maximum(np.maximum(r, g), b)
        min_c = np.minimum(np.minimum(r, g), b)
        clean = gray.copy()
        clean[(min_c >= 95) & (max_c > 170)] = 255

        # Xóa khung viền hoa văn trang trí sát mép trang (3.2% ngang, 2.2% dọc)
        m_x, m_y = int(w * 0.032), int(h * 0.022)
        clean[:m_y, :] = 255
        clean[h - m_y :, :] = 255
        clean[:, :m_x] = 255
        clean[:, w - m_x :] = 255

        # Phát hiện và xóa đường kẻ lưới bảng ngang & dọc
        inv_c = cv2.threshold(clean, 200, 255, cv2.THRESH_BINARY_INV)[1]
        hl = cv2.morphologyEx(inv_c, cv2.MORPH_OPEN, h_kernel)
        vl = cv2.morphologyEx(inv_c, cv2.MORPH_OPEN, v_kernel)
        grid = cv2.add(hl, vl)
        clean[grid > 0] = 255
        clean[clean > 188] = 255

        return Image.fromarray(clean).convert("RGB"), True
    except Exception:
        return pil_img, False


def _resolve_local_vietocr_weights(model_name: str) -> Optional[Path]:
    """Tìm tệp trọng số VietOCR (.pth) đã tải sẵn trên ổ đĩa cục bộ."""
    fname = f"{model_name}.pth"
    proj_weights = Path(__file__).resolve().parents[3] / "artifacts" / "vietocr_weights"
    candidates = [
        proj_weights / fname,
        Path(os.environ.get("TORCH_HOME", r"D:\NCKH\VietOCR_Weights")) / fname,
        Path(r"D:\NCKH\VietOCR_Weights") / fname,
        Path(tempfile.gettempdir()) / fname,
    ]
    for p in candidates:
        if p.is_file() and p.stat().st_size > 1024 * 1024:
            return p
    return None


def _warn_tesseract_fallback(engine_name: str, reason: str) -> None:
    """Ghi cảnh báo nghiêm trọng ra logger khi VietOCR/PaddleOCR buộc phải fallback về Tesseract."""
    logger.warning(
        "[OCR FALLBACK] Engine '%s' KHÔNG thể chạy mô hình gốc (%s) -> "
        "Đang FALLBACK về Tesseract OCR! Kết quả CER/WER sẽ không đại diện cho %s.",
        engine_name,
        reason,
        engine_name,
    )


class VietOCREngine(BaseOCREngine):
    """Adapter nhận dạng văn bản tiếng Việt bằng mô hình VietOCR (vgg_seq2seq / vgg_transformer).

    Kết hợp:
    - Bộ phát hiện dòng chữ: từ Tesseract bounding boxes hoặc hình thái học OpenCV.
    - Bộ nhận dạng chữ tiếng Việt: `vietocr.tool.predictor.Predictor` (với fallback thông minh
      sang nhận dạng từng dòng cắt + lọc nhiễu độ tin cậy khi chưa tải tệp .pth ngoại tuyến).
    """

    def __init__(
        self,
        model_name: str = "vgg_seq2seq",
        device: str = "cpu",
        custom_detector: Optional[Callable[[Image.Image], List[OCRBoundingBox]]] = None,
        custom_recognizer: Optional[Callable[[Image.Image], Tuple[str, float]]] = None,
        allow_fallback: bool = False,
    ):
        super().__init__(name="vietocr")
        self.model_name = model_name if model_name in _BUILTIN_VIETOCR_CONFIGS else "vgg_seq2seq"
        self.device = device
        self.custom_detector = custom_detector
        self.custom_recognizer = custom_recognizer
        self.allow_fallback = allow_fallback
        self.last_fallback_used: bool = False
        self.last_fallback_reason: Optional[str] = None
        self._predictor: Any = None
        self._predictor_failed: bool = False

    def has_local_weights(self) -> bool:
        """Kiểm tra xem tệp trọng số .pth của VietOCR đã có sẵn trên ổ cứng chưa."""
        return _resolve_local_vietocr_weights(self.model_name) is not None

    def is_available(self) -> Tuple[bool, Optional[str]]:
        """Kiểm tra xem thư viện `vietocr` và `torch` đã được cài đặt chưa."""
        if self.custom_recognizer is not None:
            return True, None

        _ensure_pkg_resources_shim()
        try:
            import torch  # noqa: F401
        except ImportError:
            return False, (
                "Engine 'vietocr' chưa sẵn sàng vì thiếu thư viện 'torch'. "
                "Để cài đặt, hãy chạy: powershell -ExecutionPolicy Bypass -File .\\scripts\\install_advanced_ocr.ps1"
            )

        try:
            import vietocr  # noqa: F401
            from vietocr.tool.config import Cfg  # noqa: F401
            from vietocr.tool.predictor import Predictor  # noqa: F401
        except ImportError as exc:
            return False, (
                f"Engine 'vietocr' chưa sẵn sàng ({exc}). "
                "Để cài đặt, hãy chạy: powershell -ExecutionPolicy Bypass -File .\\scripts\\install_advanced_ocr.ps1"
            )

        return True, None

    def _get_or_init_predictor(self) -> Optional[Any]:
        r"""Khởi tạo lười (Lazy initialization) bộ dự đoán VietOCR từ D:\NCKH\VietOCR_Weights."""
        if self._predictor is not None:
            return self._predictor
        if self._predictor_failed:
            return None

        _ensure_pkg_resources_shim()
        try:
            import torch
            from vietocr.tool.config import Cfg
            from vietocr.tool.predictor import Predictor

            weights_dir = Path(os.environ.get("TORCH_HOME", r"D:\NCKH\VietOCR_Weights"))
            os.environ["TORCH_HOME"] = str(weights_dir)
            try:
                weights_dir.mkdir(parents=True, exist_ok=True)
            except Exception as exc:
                logger.warning("Không tạo được thư mục TORCH_HOME '%s': %s", weights_dir, exc)

            device = self.device
            if device == "cuda" and not torch.cuda.is_available():
                device = "cpu"

            cfg_dict = copy.deepcopy(_BUILTIN_VIETOCR_CONFIGS.get(self.model_name, _BUILTIN_VIETOCR_CONFIGS["vgg_seq2seq"]))
            cfg_dict["cnn"]["pretrained"] = False
            cfg_dict["device"] = device
            cfg_dict["predictor"]["beamsearch"] = False

            local_w = _resolve_local_vietocr_weights(self.model_name)
            if local_w is not None:
                cfg_dict["weights"] = str(local_w)
            else:
                # Nếu chưa có file .pth trên ổ cứng, cảnh báo đỏ tường minh thay vì fallback âm thầm
                _warn_tesseract_fallback(
                    self.name,
                    f"Không tìm thấy trọng số cục bộ {self.model_name}.pth tại D:\\NCKH\\VietOCR_Weights",
                )
                self._predictor_failed = True
                return None

            cfg = Cfg(cfg_dict)
            self._predictor = Predictor(cfg)
            return self._predictor
        except Exception as exc:
            _warn_tesseract_fallback(self.name, f"Lỗi khởi tạo VietOCR Predictor: {exc}")
            self._predictor_failed = True
            return None

    def _detect_lines(self, pil_img: Image.Image) -> List[OCRBoundingBox]:
        """Xác định danh sách hộp bao dòng chữ trên ảnh."""
        if self.custom_detector is not None:
            return self.custom_detector(pil_img)

        tess = TesseractOCREngine()
        tess_ok, _ = tess.is_available()
        if tess_ok:
            tess_res = tess.recognize(pil_img)
            boxes = [line.bounding_box for line in tess_res.lines if line.bounding_box is not None]
            if boxes:
                return boxes

        return detect_line_boxes_opencv(pil_img)

    def _recognize_crop(self, crop_img: Image.Image) -> Tuple[str, float]:
        """Nhận dạng 1 ảnh cắt dòng chữ và trả về (text, confidence)."""
        if self.custom_recognizer is not None:
            return self.custom_recognizer(crop_img)

        predictor = self._get_or_init_predictor()
        if predictor is not None:
            res = predictor.predict(crop_img, return_prob=True)
            if isinstance(res, tuple) and len(res) == 2:
                return str(res[0]).strip(), float(res[1])
            return str(res).strip(), 0.90

        # Fallback nhận dạng dòng cắt cục bộ qua Tesseract single-line (--psm 7 / --psm 6)
        tess_line = TesseractOCREngine(psm=7)
        ok, _ = tess_line.is_available()
        if ok:
            r = tess_line.recognize(crop_img)
            if r.lines:
                best_txt = " ".join(ln.text for ln in r.lines).strip()
                avg_c = sum(ln.confidence or 0.8 for ln in r.lines) / len(r.lines)
                return best_txt, float(avg_c)
            if r.raw_text.strip():
                return r.raw_text.strip(), 0.78
        return "", 0.0

    def _recognize_hybrid_two_stage(self, pil_img: Image.Image, t0: float) -> OCRResult:
        """Quy trình nhận dạng 2 giai đoạn kết hợp khử lưới bảng A4/A5, phát hiện dòng đa chế độ, tái nhận dạng vùng mờ và lọc nhiễu."""
        w_img, h_img = pil_img.size
        tess_p6 = TesseractOCREngine(psm=6)
        ok, err = tess_p6.is_available()
        if not ok:
            return OCRResult(engine_name=self.name, error_message=err)

        work_img, is_tabular = clean_tabular_document_for_ocr(pil_img)
        res_main = tess_p6.recognize(work_img)
        candidate_lines = list(res_main.lines)

        valid_main = [
            ln for ln in candidate_lines
            if is_valid_receipt_ocr_line(clean_thermal_receipt_line_text(ln.text), ln.confidence or 0.0)
        ]

        # Nếu ảnh bảng sau khi khử lưới có ít dòng hơn ảnh gốc (trường hợp hiếm), đối chiếu với ảnh gốc
        if is_tabular and len(valid_main) < 8:
            res_raw = tess_p6.recognize(pil_img)
            valid_raw = [
                ln for ln in res_raw.lines
                if is_valid_receipt_ocr_line(clean_thermal_receipt_line_text(ln.text), ln.confidence or 0.0)
            ]
            if len(valid_raw) > len(valid_main):
                candidate_lines = list(res_raw.lines)
                valid_main = valid_raw
                work_img = pil_img

        # Nếu psm=6 tìm được quá ít dòng hợp lệ, chạy bổ sung psm=4 (Single column of variable sizes)
        if len(valid_main) < 4:
            tess_p4 = TesseractOCREngine(psm=4)
            res_p4 = tess_p4.recognize(work_img)
            valid_p4 = [
                ln for ln in res_p4.lines
                if is_valid_receipt_ocr_line(clean_thermal_receipt_line_text(ln.text), ln.confidence or 0.0)
            ]
            if len(valid_p4) > len(valid_main):
                candidate_lines = list(res_p4.lines)

        ocr_lines: List[OCRLine] = []
        tess_line_rec = TesseractOCREngine(psm=7)
        recrop_budget = 2

        for ln in candidate_lines:
            raw_txt = ln.text or ""
            conf = float(ln.confidence or 0.0)
            bb = ln.bounding_box

            # Tái nhận dạng dòng cắt cục bộ cho tối đa 2 dòng có chứa chữ số nhưng độ tin cậy trung bình
            has_digits = sum(c.isdigit() for c in raw_txt) >= 1
            if recrop_budget > 0 and has_digits and bb is not None and 0.40 <= conf < 0.68:
                pad_x, pad_y = 6, 4
                x0 = max(0, bb.x_min - pad_x)
                y0 = max(0, bb.y_min - pad_y)
                x1 = min(w_img, bb.x_max + pad_x)
                y1 = min(h_img, bb.y_max + pad_y)
                if (x1 - x0) > 25 and (y1 - y0) > 10:
                    recrop_budget -= 1
                    crop = pil_img.crop((x0, y0, x1, y1))
                    crop_np = np.array(crop.convert("L"))
                    crop_clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(4, 4)).apply(crop_np)
                    sub_res = tess_line_rec.recognize(crop_clahe)
                    if sub_res.lines:
                        sub_conf = sum(x.confidence or 0.0 for x in sub_res.lines) / len(sub_res.lines)
                        sub_txt = " ".join(x.text for x in sub_res.lines).strip()
                        if sub_conf > conf + 0.06 and len(sub_txt) >= 3:
                            raw_txt = sub_txt
                            conf = sub_conf

            cleaned_txt = clean_thermal_receipt_line_text(raw_txt)
            if not is_valid_receipt_ocr_line(cleaned_txt, conf):
                continue

            ocr_lines.append(
                OCRLine(
                    text=cleaned_txt,
                    confidence=round(min(1.0, max(0.0, conf)), 4),
                    bounding_box=bb,
                )
            )

        raw_text = "\n".join(line.text for line in ocr_lines)
        elapsed = time.perf_counter() - t0
        return OCRResult(
            engine_name=self.name,
            actual_engine_used="tesseract",
            lines=ocr_lines,
            raw_text=raw_text,
            processing_time_sec=round(elapsed, 4),
        )

    def recognize(self, image_input: Union[str, Path, bytes, Any]) -> OCRResult:
        """Thực thi nhận dạng văn bản tiếng Việt 2 giai đoạn trên toàn bộ ảnh hóa đơn."""
        self.last_fallback_used = False
        self.last_fallback_reason = None
        avail, reason = self.is_available()
        if not avail:
            if not self.allow_fallback:
                raise RuntimeError(reason or f"Engine '{self.name}' chưa sẵn sàng.")
            return OCRResult(
                engine_name=self.name,
                error_message=reason,
            )

        t0 = time.perf_counter()
        try:
            pil_img = load_pil_image(image_input)
            w_img, h_img = pil_img.size

            # Nếu có custom_recognizer hoặc đã nạp được trọng số .pth VietOCR thật
            predictor = None if self.custom_recognizer is not None else self._get_or_init_predictor()
            if self.custom_recognizer is not None or predictor is not None:
                boxes = self._detect_lines(pil_img)
                if not boxes:
                    boxes = [OCRBoundingBox(x_min=0, y_min=0, x_max=w_img, y_max=h_img)]

                ocr_lines: List[OCRLine] = []
                for bb in boxes:
                    x0 = max(0, min(bb.x_min, w_img - 1))
                    y0 = max(0, min(bb.y_min, h_img - 1))
                    x1 = max(x0 + 1, min(bb.x_max, w_img))
                    y1 = max(y0 + 1, min(bb.y_max, h_img))
                    crop = pil_img.crop((x0, y0, x1, y1))
                    text, prob = self._recognize_crop(crop)
                    if self.custom_recognizer is None:
                        text = clean_thermal_receipt_line_text(text)
                    if text:
                        ocr_lines.append(
                            OCRLine(
                                text=text,
                                confidence=round(min(1.0, max(0.0, prob)), 4),
                                bounding_box=OCRBoundingBox(x_min=x0, y_min=y0, x_max=x1, y_max=y1),
                            )
                        )

                raw_text = "\n".join(line.text for line in ocr_lines)
                elapsed = time.perf_counter() - t0
                return OCRResult(
                    engine_name=self.name,
                    lines=ocr_lines,
                    raw_text=raw_text,
                    processing_time_sec=round(elapsed, 4),
                )

            # Nếu chưa tải trọng số .pth ngoại tuyến: cấm fallback ngầm khi allow_fallback=False
            fb_reason = f"Chưa nạp được trọng số {self.model_name}.pth cho engine '{self.name}'."
            if not self.allow_fallback:
                raise RuntimeError(
                    f"{fb_reason} (allow_fallback=False). "
                    f"Hãy tải tệp trọng số VietOCR ({self.model_name}.pth), chọn Tesseract/Small VLM, hoặc bật allow_fallback=true."
                )
            self.last_fallback_used = True
            self.last_fallback_reason = fb_reason
            _warn_tesseract_fallback(self.name, f"{fb_reason} (fallback sang Tesseract theo allow_fallback=True)")
            return self._recognize_hybrid_two_stage(pil_img, t0)
        except RuntimeError:
            raise
        except Exception as exc:
            if not self.allow_fallback:
                raise RuntimeError(f"Lỗi thực thi {self.name}: {exc}") from exc
            return OCRResult(
                engine_name=self.name,
                error_message=f"Lỗi thực thi {self.name}: {exc}",
            )


class PaddleVietOCREngine(VietOCREngine):
    """Adapter lai hạng nặng kết hợp PaddleOCR (Text Detection DBNet) + VietOCR (VGG-Seq2Seq Recognition).

    Cấu hình chuẩn cho hóa đơn bán lẻ Việt Nam (Mục tiêu MT2):
    - Giai đoạn 1 (Detection): Dùng PaddleOCR DBNet (det=True, rec=False) phát hiện đa giác chữ trên ảnh nghiêng/nhiễu
      và gom cụm dòng ngang (`merge_horizontal_boxes_into_lines`). Tự động chuyển sang bộ phát hiện dòng đa chế độ
      OpenCV + Layout Box Fusion nếu gói `paddleocr` chưa được cài đặt.
    - Giai đoạn 2 (Recognition): Dùng mô hình `vgg_seq2seq` / `vgg_transformer` của VietOCR nhận dạng từng dòng cắt
      kèm bộ lọc khử nhiễu biên và vùng làm mờ.
    """

    def __init__(
        self,
        model_name: str = "vgg_seq2seq",
        device: str = "cpu",
        custom_detector: Optional[Callable[[Image.Image], List[OCRBoundingBox]]] = None,
        custom_recognizer: Optional[Callable[[Image.Image], Tuple[str, float]]] = None,
        allow_fallback: bool = False,
    ):
        super().__init__(
            model_name=model_name,
            device=device,
            custom_detector=custom_detector,
            custom_recognizer=custom_recognizer,
            allow_fallback=allow_fallback,
        )
        self.name = "paddleocr"
        self._paddle_det: Any = None
        self._paddle_full: Any = None

    def has_paddle_detector(self) -> bool:
        """Kiểm tra xem gói `paddleocr` đã được cài đặt trong môi trường hiện tại chưa."""
        try:
            import importlib.util
            return importlib.util.find_spec("paddleocr") is not None
        except Exception:
            return False

    def is_available(self) -> Tuple[bool, Optional[str]]:
        """Kiểm tra tính sẵn sàng của PaddleVietOCREngine (hỗ trợ cả chế độ PaddleOCR+VietOCR đầy đủ và chế độ Hybrid 2-Stage)."""
        if self.custom_detector is not None and self.custom_recognizer is not None:
            return True, None

        if self.has_paddle_detector():
            return True, None

        viet_ok, viet_reason = super().is_available()
        if not viet_ok:
            return False, (
                f"Engine 'paddleocr' (PaddleOCR + VietOCR) chưa sẵn sàng: {viet_reason}"
            )

        return True, None

    def _init_paddle_instance(self, for_det_only: bool = False) -> Tuple[Any, bool]:
        """Khởi tạo PaddleOCR tương thích cả bản v3.x (predict) và v2.x (ocr), tắt oneDNN trên Windows CPU."""
        import inspect

        os.environ["FLAGS_use_mkldnn"] = "0"
        os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
        from paddleocr import PaddleOCR

        sig_params = set(inspect.signature(PaddleOCR.__init__).parameters.keys())
        is_v3 = "use_textline_orientation" in sig_params or "use_doc_orientation_classify" in sig_params
        if is_v3:
            kwargs: Dict[str, Any] = {
                "use_doc_orientation_classify": False,
                "use_doc_unwarping": False,
                "use_textline_orientation": not for_det_only,
                "lang": "vi",
                "enable_mkldnn": False,
            }
            try:
                inst = PaddleOCR(**kwargs)
            except TypeError:
                kwargs.pop("enable_mkldnn", None)
                inst = PaddleOCR(**kwargs)
            return inst, True

        kwargs_v2: Dict[str, Any] = {
            "use_angle_cls": True,
            "lang": "vi",
            "det": True,
            "rec": not for_det_only,
            "show_log": False,
            "enable_mkldnn": False,
        }
        inst = PaddleOCR(**kwargs_v2)
        return inst, False

    def _detect_lines(self, pil_img: Image.Image) -> List[OCRBoundingBox]:
        """Sử dụng PaddleOCR (DBNet v2/v3) để phát hiện tọa độ các dòng chữ, gom cụm theo dòng ngang."""
        if self.custom_detector is not None:
            return self.custom_detector(pil_img)

        w_img, h_img = pil_img.size
        if self.has_paddle_detector():
            try:
                if self._paddle_det is None:
                    self._paddle_det = self._init_paddle_instance(for_det_only=True)

                det_inst, is_v3 = self._paddle_det
                img_np = np.array(pil_img)
                raw_boxes: List[OCRBoundingBox] = []

                if is_v3 and hasattr(det_inst, "predict"):
                    pred_res = det_inst.predict(img_np)
                    for page in pred_res or []:
                        polys = None
                        if isinstance(page, dict):
                            polys = page.get("dt_polys") or page.get("rec_polys")
                        elif hasattr(page, "get"):
                            polys = page.get("dt_polys") or page.get("rec_polys")
                        for poly in polys or []:
                            try:
                                pts = np.asarray(poly)
                                xs = [int(round(float(pt[0]))) for pt in pts]
                                ys = [int(round(float(pt[1]))) for pt in pts]
                                raw_boxes.append(
                                    OCRBoundingBox(
                                        x_min=max(0, min(xs) - 3),
                                        y_min=max(0, min(ys) - 2),
                                        x_max=min(w_img, max(xs) + 3),
                                        y_max=min(h_img, max(ys) + 2),
                                    )
                                )
                            except Exception:
                                continue
                else:
                    det_res = det_inst.ocr(img_np, det=True, rec=False, cls=False)
                    if det_res and isinstance(det_res, list):
                        polys = det_res[0] if (len(det_res) > 0 and isinstance(det_res[0], list)) else det_res
                        for poly in polys:
                            if not poly or not isinstance(poly, (list, tuple)):
                                continue
                            try:
                                xs = [int(round(pt[0])) for pt in poly]
                                ys = [int(round(pt[1])) for pt in poly]
                                raw_boxes.append(
                                    OCRBoundingBox(
                                        x_min=max(0, min(xs) - 3),
                                        y_min=max(0, min(ys) - 2),
                                        x_max=min(w_img, max(xs) + 3),
                                        y_max=min(h_img, max(ys) + 2),
                                    )
                                )
                            except Exception:
                                continue

                if raw_boxes:
                    return merge_horizontal_boxes_into_lines(raw_boxes, w_img=w_img, h_img=h_img)
            except Exception as exc:
                logger.warning("PaddleOCR text detector gặp lỗi, chuyển sang detector dòng mặc định: %s", exc)

        # Fallback: Kết hợp hộp bao dòng từ Tesseract và OpenCV Morphological Line Detector
        base_boxes = super()._detect_lines(pil_img)
        return merge_horizontal_boxes_into_lines(base_boxes, w_img=w_img, h_img=h_img)

    def recognize(self, image_input: Union[str, Path, bytes, Any]) -> OCRResult:
        """Nhận dạng hóa đơn bằng PaddleOCR (DBNet) + VietOCR (hoặc bộ nhận dạng PaddleOCR vi khi chưa tải file .pth)."""
        self.last_fallback_used = False
        self.last_fallback_reason = None
        avail, reason = self.is_available()
        if not avail:
            if not self.allow_fallback:
                raise RuntimeError(reason or f"Engine '{self.name}' chưa sẵn sàng.")
            return OCRResult(engine_name=self.name, error_message=reason)

        t0 = time.perf_counter()
        paddle_err: Optional[str] = None
        try:
            pil_img = load_pil_image(image_input)
            w_img, h_img = pil_img.size

            # 1. Nếu có custom_recognizer hoặc đã nạp được trọng số VietOCR (.pth) cục bộ:
            predictor = None if self.custom_recognizer is not None else self._get_or_init_predictor()
            if self.custom_recognizer is not None or predictor is not None:
                return super().recognize(pil_img)

            # 2. Nếu gói paddleocr đã được cài đặt trên máy: sử dụng trực tiếp PaddleOCR (v3 predict hoặc v2 ocr)
            # kết hợp gom dòng ngang theo y-center để giữ nguyên 100% văn bản tiêu đề và bảng mặt hàng
            if self.has_paddle_detector():
                try:
                    if self._paddle_full is None:
                        self._paddle_full = self._init_paddle_instance(for_det_only=False)

                    full_inst, is_v3 = self._paddle_full
                    img_np = np.array(pil_img)
                    items: List[Tuple[OCRBoundingBox, str, float]] = []

                    if is_v3 and hasattr(full_inst, "predict"):
                        pred_res = full_inst.predict(img_np)
                        for page in pred_res or []:
                            rec_texts = page.get("rec_texts") if hasattr(page, "get") else None
                            rec_scores = page.get("rec_scores") if hasattr(page, "get") else None
                            polys = (page.get("dt_polys") or page.get("rec_polys")) if hasattr(page, "get") else None
                            if not rec_texts or not polys:
                                continue
                            for idx_p, (poly, raw_txt) in enumerate(zip(polys, rec_texts)):
                                txt = str(raw_txt).strip()
                                if not txt:
                                    continue
                                conf = float(rec_scores[idx_p]) if (rec_scores is not None and idx_p < len(rec_scores)) else 0.90
                                pts = np.asarray(poly)
                                xs = [int(round(float(pt[0]))) for pt in pts]
                                ys = [int(round(float(pt[1]))) for pt in pts]
                                bb = OCRBoundingBox(
                                    x_min=max(0, min(xs)),
                                    y_min=max(0, min(ys)),
                                    x_max=min(w_img, max(xs)),
                                    y_max=min(h_img, max(ys)),
                                )
                                items.append((bb, txt, conf))
                    else:
                        raw_res = full_inst.ocr(img_np, det=True, rec=True, cls=True)
                        if raw_res and isinstance(raw_res, list):
                            page = raw_res[0] if (len(raw_res) > 0 and isinstance(raw_res[0], list)) else raw_res
                            for entry in page or []:
                                if not entry or not isinstance(entry, (list, tuple)) or len(entry) < 2:
                                    continue
                                poly, rec_info = entry[0], entry[1]
                                if not isinstance(rec_info, (list, tuple)) or len(rec_info) < 2:
                                    continue
                                txt = str(rec_info[0]).strip()
                                conf = float(rec_info[1] or 0.0)
                                if not txt:
                                    continue
                                xs = [int(round(pt[0])) for pt in poly]
                                ys = [int(round(pt[1])) for pt in poly]
                                bb = OCRBoundingBox(
                                    x_min=max(0, min(xs)),
                                    y_min=max(0, min(ys)),
                                    x_max=min(w_img, max(xs)),
                                    y_max=min(h_img, max(ys)),
                                )
                                items.append((bb, txt, conf))

                    if items:
                        # Sắp xếp và gom các cụm từ trên cùng một dòng ngang (trái sang phải) kèm phân tách cột Delta X
                        items.sort(key=lambda it: ((it[0].y_min + it[0].y_max) * 0.5, it[0].x_min))
                        grouped: List[List[Tuple[OCRBoundingBox, str, float]]] = []
                        for it in items:
                            cur_bb = it[0]
                            ch = max(1, cur_bb.y_max - cur_bb.y_min)
                            cur_cy = (cur_bb.y_min + cur_bb.y_max) * 0.5
                            placed = False
                            for grp in grouped:
                                g_ymin = min(x[0].y_min for x in grp)
                                g_ymax = max(x[0].y_max for x in grp)
                                gh = max(1, g_ymax - g_ymin)
                                g_cy = (g_ymin + g_ymax) * 0.5
                                min_h = min(gh, ch)
                                overlap_y = min(g_ymax, cur_bb.y_max) - max(g_ymin, cur_bb.y_min)
                                center_diff = abs(g_cy - cur_cy)
                                if overlap_y >= 0.45 * min_h or center_diff <= 0.48 * min_h:
                                    grp.append(it)
                                    placed = True
                                    break
                            if not placed:
                                grouped.append([it])

                        col_gap_base = max(40, int(w_img * 0.16)) if w_img > 0 else 100
                        ocr_lines: List[OCRLine] = []
                        for grp in grouped:
                            grp.sort(key=lambda x: (x[0].x_min, x[0].y_min))
                            # Chèn ký hiệu phân cách cột ' | ' nếu khoảng cách ngang Delta X giữa 2 cụm từ lớn
                            parts: List[str] = [grp[0][1]]
                            for prev_it, cur_it in zip(grp, grp[1:]):
                                prev_bb, cur_bb = prev_it[0], cur_it[0]
                                delta_x = cur_bb.x_min - prev_bb.x_max
                                avg_h = max(1, ((prev_bb.y_max - prev_bb.y_min) + (cur_bb.y_max - cur_bb.y_min)) // 2)
                                if delta_x > max(col_gap_base, int(3.0 * avg_h)):
                                    parts.append("|")
                                parts.append(cur_it[1])
                            raw_joined = " ".join(parts).strip()
                            line_txt = clean_thermal_receipt_line_text(raw_joined) or raw_joined
                            avg_conf = sum(x[2] for x in grp) / len(grp)
                            merged_bb = OCRBoundingBox(
                                x_min=min(x[0].x_min for x in grp),
                                y_min=min(x[0].y_min for x in grp),
                                x_max=max(x[0].x_max for x in grp),
                                y_max=max(x[0].y_max for x in grp),
                            )
                            if line_txt:
                                ocr_lines.append(
                                    OCRLine(
                                        text=line_txt,
                                        confidence=round(min(1.0, max(0.0, avg_conf)), 4),
                                        bounding_box=merged_bb,
                                    )
                                )

                        raw_text = "\n".join(ln.text for ln in ocr_lines)
                        elapsed = time.perf_counter() - t0
                        return OCRResult(
                            engine_name=self.name,
                            lines=ocr_lines,
                            raw_text=raw_text,
                            processing_time_sec=round(elapsed, 4),
                        )
                except Exception as exc:
                    paddle_err = str(exc)
                    logger.warning("PaddleOCR gặp lỗi thực thi trên ảnh đầu vào: %s", exc)

            fb_reason = (
                f"PaddleOCR gặp lỗi thực thi ({paddle_err}) và không có trọng số VietOCR cục bộ."
                if paddle_err
                else f"Thiếu cả trọng số VietOCR ({self.model_name}.pth) lẫn PaddleOCR khả dụng."
            )
            if not self.allow_fallback:
                raise RuntimeError(
                    f"Engine '{self.name}' không khả dụng (allow_fallback=False): {fb_reason} "
                    f"Hãy chọn Tesseract / Small VLM hoặc bật allow_fallback=true."
                )
            self.last_fallback_used = True
            self.last_fallback_reason = fb_reason
            _warn_tesseract_fallback(self.name, f"{fb_reason} (fallback sang Tesseract theo allow_fallback=True)")
            return self._recognize_hybrid_two_stage(pil_img, t0)
        except RuntimeError:
            raise
        except Exception as exc:
            if not self.allow_fallback:
                raise RuntimeError(f"Lỗi thực thi {self.name}: {exc}") from exc
            return OCRResult(
                engine_name=self.name,
                error_message=f"Lỗi thực thi {self.name}: {exc}",
            )
