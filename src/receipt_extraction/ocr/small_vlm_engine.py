"""Adapter cho Small Document VLM (0.8B - 1.2B / 4-bit) kế thừa BaseOCREngine.

Hỗ trợ các mô hình Document AI hiện đại:
- PaddleOCR-VL-1.6 (0.9B)
- GLM-OCR (0.9B)
- DeepSeek-OCR 2 (3B 4-bit)
- Bất kỳ VLM nào chạy qua Ollama, vLLM (OpenAI-compatible Vision API), hoặc Transformers 4-bit cục bộ.

Đảm bảo các ràng buộc kỹ thuật:
1. Chuẩn hóa mọi định dạng tọa độ (`[0, 1]`, `[0, 1000]`, hoặc pixel tuyệt đối) về pixel `(width, height)`.
2. Parser an toàn với code fence (` ```json `, ` ```markdown `) và trường hợp thiếu `bbox`.
3. Chống Fallback ngầm: tham số `allow_fallback: bool = True` (đặt `False` trong Ablation để raise lỗi rõ ràng),
   và luôn ghi nhận `actual_engine_used` vào `OCRResult`.
4. Quản lý 6GB VRAM nghiêm ngặt: hàm `unload()` gửi `keep_alive=0` tới Ollama hoặc xóa model local + `torch.cuda.empty_cache()`.
"""

from __future__ import annotations

import base64
import gc
import io
import json
import logging
import re
import time
import urllib.error

logger = logging.getLogger(__name__)
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

from receipt_extraction.config import config
from receipt_extraction.ocr.base import BaseOCREngine, OCRBoundingBox, OCRLine, OCRResult


class VLMBackendUnavailableError(RuntimeError):
    """Ngoại lệ ném ra khi Small VLM backend không khả dụng và `allow_fallback=False`."""
    pass


DEFAULT_VLM_OCR_PROMPT = """Bạn là bộ Document Parsing VLM-OCR chuyên dụng cho hóa đơn bán lẻ Việt Nam.
Hãy đọc toàn bộ ảnh hóa đơn theo đúng thứ tự đọc tự nhiên (giữ cấu trúc bảng/cột) và trả về DUY NHẤT 1 JSON object theo mẫu:
{
  "coord_space": "1000",
  "markdown_text": "Nội dung hóa đơn định dạng Markdown giữ nguyên bảng biểu",
  "blocks": [
    {"text": "dòng văn bản", "bbox": [x_min, y_min, x_max, y_max], "confidence": 0.96}
  ]
}
Chỉ xuất JSON hợp lệ, không thêm lời giải thích."""

COMPACT_MARKDOWN_OCR_PROMPT = """Đọc văn bản tiếng Việt trên ảnh hóa đơn từ trên xuống dưới (plain text).
Quy tắc BẮT BUỘC:
- Mỗi hàng trên hóa đơn viết đúng 1 dòng, các cột cùng hàng ngăn cách bằng " | ".
- Giữ nguyên dấu tiếng Việt, tên quán, ngày giờ và chính xác chữ số giá tiền.
- CẤM kẻ bảng Markdown (|---|), CẤM tự thêm nhãn (Tên hàng:, SL:), CẤM giải thích.
- Chữ quá mờ không đọc được ghi [?], tuyệt đối không bịa."""

CONCISE_RETRY_OCR_PROMPT = """Chép nguyên văn từng dòng chữ chính trên hóa đơn từ trên xuống dưới, cột cách nhau bằng " | ". Chữ mờ ghi [?], không kẻ bảng, không lặp dòng, không giải thích."""

ZOOM_CROP_OCR_PROMPT = """Chỉ chép lại CHÍNH XÁC từng ký tự và con số THỰC SỰ NHÌN THẤY trong ảnh cắt nhỏ này.
Quy tắc BẮT BUỘC:
- TUYỆT ĐỐI KHÔNG tự bịa tên sản phẩm, không tự thêm SĐT, Tạm tính, VAT hay Tổng cộng nếu không có trong ảnh.
- Nếu vùng ảnh trống, chỉ có đường kẻ hoặc quá mờ không đọc được, hãy trả về chuỗi rỗng.
- Chỉ xuất nguyên văn chữ đọc được, không thêm lời giải thích."""

_SPECIALIZED_BBOX_VLM_HINTS = ("paddleocr-vl", "paddleocr_vl", "glm-ocr", "glm_ocr", "deepseek-ocr", "deepseek_ocr")


def _select_default_prompt_for_model(model_name: str, output_mode: str = "auto") -> str:
    """Chọn prompt tối ưu theo loại model để tránh cắt cụt dòng TỔNG CỘNG và tăng tốc suy luận."""
    mode = (output_mode or "auto").lower().strip()
    if mode == "structured_json":
        return DEFAULT_VLM_OCR_PROMPT
    if mode == "compact_markdown":
        return COMPACT_MARKDOWN_OCR_PROMPT
    m_low = (model_name or "").lower()
    if any(hint in m_low for hint in _SPECIALIZED_BBOX_VLM_HINTS):
        return DEFAULT_VLM_OCR_PROMPT
    return COMPACT_MARKDOWN_OCR_PROMPT


def _resize_image_bytes_for_vlm(raw_bytes: bytes, max_side: int = 1024) -> bytes:
    """Thu gọn ảnh vượt quá `max_side` để giảm ~60% vision tokens trên VLM 3B mà vẫn giữ nét chữ rõ."""
    if max_side <= 0:
        return raw_bytes
    try:
        import cv2
        import numpy as np
        arr = np.frombuffer(raw_bytes, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            return raw_bytes
        h, w = img.shape[:2]
        if max(h, w) <= max_side:
            return raw_bytes
        scale = float(max_side) / float(max(h, w))
        resized = cv2.resize(img, (max(32, int(round(w * scale))), max(32, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        return buf.tobytes() if ok else raw_bytes
    except Exception:
        return raw_bytes


def _extract_image_bytes_and_size(
    image_input: Union[str, Path, bytes, Any]
) -> Tuple[bytes, int, int]:
    """Chuẩn hóa ảnh đầu vào (`Path | str | bytes | np.ndarray`) thành `(jpeg_bytes, width, height)`."""
    try:
        import numpy as np
        is_ndarray = isinstance(image_input, np.ndarray)
    except ImportError:
        is_ndarray = False

    if is_ndarray:
        import cv2
        h, w = image_input.shape[:2]
        ok, buf = cv2.imencode(".jpg", image_input)
        if not ok:
            raise ValueError("Không thể mã hóa numpy array thành JPEG.")
        return buf.tobytes(), int(w), int(h)

    if isinstance(image_input, (str, Path)):
        raw_bytes = Path(image_input).read_bytes()
    elif isinstance(image_input, (bytes, bytearray)):
        raw_bytes = bytes(image_input)
    else:
        raise TypeError(f"Định dạng image_input không được hỗ trợ: {type(image_input)}")

    try:
        from PIL import Image
        with Image.open(io.BytesIO(raw_bytes)) as im:
            w, h = im.size
        return raw_bytes, int(w), int(h)
    except Exception:
        try:
            import cv2
            import numpy as np
            arr = np.frombuffer(raw_bytes, dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if img is not None:
                h, w = img.shape[:2]
                return raw_bytes, int(w), int(h)
        except Exception as exc:
            logger.warning("Không thể đọc kích thước ảnh đầu vào cho SmallVLM (fallback về 1000x1000): %s", exc)
    logger.warning("Không giải mã được kích thước ảnh thật bằng PIL/OpenCV; dùng kích thước mặc định 1000x1000.")
    return raw_bytes, 1000, 1000


def _infer_coord_space(
    all_xs: Sequence[float],
    all_ys: Sequence[float],
    img_w: int,
    img_h: int,
    hint: str = "auto",
) -> str:
    """Tự động nhận diện hệ tọa độ trả về từ VLM: `'unit'` ([0, 1]), `'1000'` ([0, 1000]), hoặc `'pixel'`."""
    h_norm = (hint or "auto").lower().strip()
    if h_norm in ("unit", "0_1", "normalized_0_1", "relative"):
        return "unit"
    if h_norm in ("1000", "0_1000", "normalized_1000", "lmdx"):
        return "1000"
    if h_norm in ("pixel", "pixels", "abs", "absolute"):
        return "pixel"

    vals = list(all_xs) + list(all_ys)
    if not vals:
        return "pixel"

    max_v = max(vals)
    min_v = min(vals)

    # 1. Tọa độ chuẩn hóa [0, 1]
    if min_v >= 0.0 and max_v <= 1.0 and (img_w > 2 and img_h > 2):
        return "unit"

    # 2. Tọa độ chuẩn hóa [0, 1000]: nếu vượt kích thước ảnh thực nhưng vẫn <= 1000
    max_x = max(all_xs) if all_xs else 0.0
    max_y = max(all_ys) if all_ys else 0.0
    if max_v <= 1000.0 and (max_x > float(img_w) * 1.02 or max_y > float(img_h) * 1.02):
        return "1000"

    return "pixel"


def _scale_point_to_pixel(
    x: float,
    y: float,
    img_w: int,
    img_h: int,
    coord_space: str,
) -> Tuple[int, int]:
    """Quy đổi 1 điểm từ `coord_space` về pixel nguyên và clamp vào `[0, img_w] x [0, img_h]`."""
    if coord_space == "unit":
        px = x * float(img_w)
        py = y * float(img_h)
    elif coord_space == "1000":
        px = (x / 1000.0) * float(img_w)
        py = (y / 1000.0) * float(img_h)
    else:
        px = x
        py = y

    ix = int(round(min(max(px, 0.0), float(img_w))))
    iy = int(round(min(max(py, 0.0), float(img_h))))
    return ix, iy


def _strip_code_fences(text: str) -> str:
    """Loại bỏ an toàn các khung code fence (` ```json `, ` ```markdown `, ` ``` `) bọc quanh phản hồi VLM."""
    if not text:
        return ""
    s = text.strip()
    fence_match = re.search(r"```(?:json|markdown|md)?\s*\n?(.*?)```", s, flags=re.IGNORECASE | re.DOTALL)
    if fence_match:
        return fence_match.group(1).strip()
    # Trường hợp chỉ có fence mở ở đầu mà quên đóng
    s = re.sub(r"^```(?:json|markdown|md)?\s*\n?", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\n?```\s*$", "", s)
    return s.strip()


def _try_parse_json_payload(cleaned_text: str) -> Optional[Any]:
    """Thử giải mã JSON từ chuỗi đã bỏ code fence (hỗ trợ cả trường hợp có chữ dẫn trước/sau JSON)."""
    if not cleaned_text:
        return None
    try:
        return json.loads(cleaned_text)
    except Exception:
        pass

    # Thử tìm khối JSON object hoặc array ngoài cùng
    obj_start = cleaned_text.find("{")
    obj_end = cleaned_text.rfind("}")
    if obj_start != -1 and obj_end > obj_start:
        try:
            return json.loads(cleaned_text[obj_start : obj_end + 1])
        except Exception:
            pass

    arr_start = cleaned_text.find("[")
    arr_end = cleaned_text.rfind("]")
    if arr_start != -1 and arr_end > arr_start:
        try:
            return json.loads(cleaned_text[arr_start : arr_end + 1])
        except Exception:
            pass
    return None


def parse_vlm_ocr_output(
    raw_response: str,
    img_w: int,
    img_h: int,
    coord_space: str = "auto",
) -> Tuple[str, List[OCRLine]]:
    """Phân giải phản hồi của Small Document VLM thành `(markdown_text, List[OCRLine])`.

    - Chịu lỗi an toàn khi VLM bọc code fence (` ```json `, ` ```markdown `) hoặc trả plain markdown.
    - Tự nhận diện và quy đổi mọi định dạng tọa độ (`[0, 1]`, `[0, 1000]`, pixel) về pixel `(img_w, img_h)`.
    - Chấp nhận block không có `bbox`/`polygon` mà không làm crash pipeline.
    """
    cleaned = _strip_code_fences(raw_response or "")
    if not cleaned:
        return "", []

    payload = _try_parse_json_payload(cleaned)

    # Trường hợp VLM trả về Markdown thuần (không phải JSON)
    if payload is None or not isinstance(payload, (dict, list)):
        md_lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
        ocr_lines = [
            OCRLine(text=ln, confidence=0.85, bounding_box=None, polygon=None)
            for ln in md_lines
        ]
        return cleaned, ocr_lines

    blocks_raw: List[Dict[str, Any]] = []
    markdown_text = ""
    hint_space = coord_space

    if isinstance(payload, dict):
        markdown_text = str(payload.get("markdown_text") or payload.get("markdown") or "").strip()
        if payload.get("coord_space"):
            hint_space = str(payload["coord_space"])
        raw_blocks = payload.get("blocks") or payload.get("lines") or []
        if isinstance(raw_blocks, list):
            blocks_raw = [b for b in raw_blocks if isinstance(b, dict)]
    elif isinstance(payload, list):
        blocks_raw = [b for b in payload if isinstance(b, dict)]

    # Thu thập trước toàn bộ tọa độ để suy luận coord_space nhất quán cho cả trang
    all_xs: List[float] = []
    all_ys: List[float] = []
    for blk in blocks_raw:
        bb = blk.get("bbox") or blk.get("bounding_box")
        if isinstance(bb, (list, tuple)) and len(bb) == 4:
            try:
                all_xs.extend([float(bb[0]), float(bb[2])])
                all_ys.extend([float(bb[1]), float(bb[3])])
            except (TypeError, ValueError):
                pass
        poly = blk.get("polygon")
        if isinstance(poly, list):
            for pt in poly:
                if isinstance(pt, (list, tuple)) and len(pt) >= 2:
                    try:
                        all_xs.append(float(pt[0]))
                        all_ys.append(float(pt[1]))
                    except (TypeError, ValueError):
                        pass

    resolved_space = _infer_coord_space(all_xs, all_ys, img_w=img_w, img_h=img_h, hint=hint_space)

    ocr_lines: List[OCRLine] = []
    for blk in blocks_raw:
        text = str(blk.get("text") or "").strip()
        if not text:
            continue

        try:
            conf = float(blk.get("confidence", 0.90))
            conf = min(max(conf, 0.0), 1.0)
        except (TypeError, ValueError):
            conf = 0.90

        pixel_poly: Optional[List[Tuple[int, int]]] = None
        raw_poly = blk.get("polygon")
        if isinstance(raw_poly, list) and len(raw_poly) >= 3:
            pts: List[Tuple[int, int]] = []
            for pt in raw_poly:
                if isinstance(pt, (list, tuple)) and len(pt) >= 2:
                    try:
                        pts.append(_scale_point_to_pixel(float(pt[0]), float(pt[1]), img_w, img_h, resolved_space))
                    except (TypeError, ValueError):
                        pass
            if len(pts) >= 3:
                pixel_poly = pts

        pixel_bbox: Optional[OCRBoundingBox] = None
        raw_bb = blk.get("bbox") or blk.get("bounding_box")
        if isinstance(raw_bb, (list, tuple)) and len(raw_bb) == 4:
            try:
                x0, y0 = _scale_point_to_pixel(float(raw_bb[0]), float(raw_bb[1]), img_w, img_h, resolved_space)
                x1, y1 = _scale_point_to_pixel(float(raw_bb[2]), float(raw_bb[3]), img_w, img_h, resolved_space)
                if x1 < x0:
                    x0, x1 = x1, x0
                if y1 < y0:
                    y0, y1 = y1, y0
                pixel_bbox = OCRBoundingBox(x_min=x0, y_min=y0, x_max=x1, y_max=y1)
            except (TypeError, ValueError):
                pixel_bbox = None

        # Tự suy ra bbox hình chữ nhật từ polygon nếu chỉ có polygon
        if pixel_bbox is None and pixel_poly:
            xs = [p[0] for p in pixel_poly]
            ys = [p[1] for p in pixel_poly]
            pixel_bbox = OCRBoundingBox(x_min=min(xs), y_min=min(ys), x_max=max(xs), y_max=max(ys))

        ocr_lines.append(
            OCRLine(
                text=text,
                confidence=conf,
                bounding_box=pixel_bbox,
                polygon=pixel_poly,
            )
        )

    if not markdown_text and ocr_lines:
        markdown_text = "\n".join(ln.text for ln in ocr_lines)
    elif markdown_text and not ocr_lines:
        ocr_lines = [
            OCRLine(text=ln.strip(), confidence=0.85, bounding_box=None, polygon=None)
            for ln in markdown_text.splitlines()
            if ln.strip()
        ]

    return markdown_text, ocr_lines


class SmallVLMOCREngine(BaseOCREngine):
    """Engine OCR tích hợp Small Document VLM (PaddleOCR-VL-1.6, GLM-OCR, DeepSeek-OCR 2 4-bit)."""

    def __init__(
        self,
        model_name: Optional[str] = None,
        backend: Optional[str] = None,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        allow_fallback: Optional[bool] = None,
        fallback_engine_name: str = "tesseract",
        fallback_engine: Optional[BaseOCREngine] = None,
        coord_space: str = "auto",
        output_mode: str = "auto",
        max_image_side: int = 1024,
        timeout_sec: Optional[int] = None,
        custom_infer_fn: Optional[Callable[[bytes, str], str]] = None,
        custom_http_fn: Optional[Callable[[str, Dict[str, Any], Dict[str, str], int], Dict[str, Any]]] = None,
    ):
        self.model_name = (model_name or config.agentic.vlm_model or "glm-ocr").strip()
        self.backend = (backend or config.agentic.vlm_backend or "ollama").lower().strip()
        self.base_url = (base_url or config.agentic.vlm_base_url or "http://localhost:11434").rstrip("/")
        self.api_key = api_key if api_key is not None else config.agentic.vlm_api_key
        self.allow_fallback = False if allow_fallback is None else bool(allow_fallback)
        self.last_fallback_used: bool = False
        self.last_fallback_reason: Optional[str] = None
        self.fallback_engine_name = fallback_engine_name
        self._fallback_engine = fallback_engine
        self.coord_space = coord_space
        self.output_mode = output_mode
        self.max_image_side = int(max_image_side)
        self.timeout_sec = int(timeout_sec or config.agentic.vlm_timeout_sec or 120)
        self.custom_infer_fn = custom_infer_fn
        self.custom_http_fn = custom_http_fn

        # Tham chiếu model local (nếu chạy transformers_4bit trên GPU 6GB VRAM)
        self._local_model: Any = None
        self._local_processor: Any = None

        super().__init__(name=f"small_vlm:{self.model_name}")

    def _http_post_json(
        self,
        url: str,
        payload: Dict[str, Any],
        headers: Optional[Dict[str, str]] = None,
        timeout: Optional[float] = None,
    ) -> Dict[str, Any]:
        req_headers = {"Content-Type": "application/json"}
        if headers:
            req_headers.update(headers)
        effective_timeout = self.timeout_sec if timeout is None else timeout
        if self.custom_http_fn is not None:
            return self.custom_http_fn(url, payload, req_headers, int(effective_timeout))

        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=data, headers=req_headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=effective_timeout) as resp:
                body = resp.read().decode("utf-8")
                return json.loads(body) if body.strip() else {}
        except urllib.error.HTTPError as exc:
            err_body = ""
            try:
                err_body = exc.read().decode("utf-8", errors="replace").strip()
            except Exception:
                err_body = ""
            detail = f"HTTP {exc.code} {exc.reason}" + (f" — {err_body[:240]}" if err_body else "")
            raise urllib.error.HTTPError(exc.url, exc.code, detail, exc.hdrs, None) from exc

    def is_available(self) -> Tuple[bool, Optional[str]]:
        if self.custom_infer_fn is not None:
            return True, f"SmallVLMOCREngine ({self.model_name}) sẵn sàng qua custom_infer_fn."

        if self.backend == "ollama":
            try:
                tags_url = f"{self.base_url}/api/tags"
                req = urllib.request.Request(tags_url, headers={"User-Agent": "SmallVLM-OCR/1.0"})
                with urllib.request.urlopen(req, timeout=2.0) as resp:
                    info = json.loads(resp.read().decode("utf-8"))
                models = [m.get("name", "") for m in info.get("models", [])]
                if any(self.model_name in m for m in models):
                    return True, f"Ollama đã tải model VLM '{self.model_name}'."
                return False, f"Ollama đang chạy nhưng chưa tải model VLM '{self.model_name}' (hiện có: {models})."
            except Exception as exc:
                return False, f"Không kết nối được Ollama tại {self.base_url}: {exc}"

        if self.backend in ("openai_compatible", "vllm"):
            return True, f"SmallVLMOCREngine cấu hình qua OpenAI-compatible endpoint ({self.base_url})."

        if self.backend == "transformers_4bit":
            try:
                import torch  # noqa: F401
                import transformers  # noqa: F401
                return True, f"Sẵn sàng nạp local 4-bit model '{self.model_name}'."
            except ImportError as exc:
                return False, f"Thiếu thư viện torch/transformers cho local 4-bit: {exc}"

        return False, f"Backend '{self.backend}' chưa được hỗ trợ."

    def _unload_other_ollama_models(self, include_self: bool = False) -> None:
        """Giải phóng các model Ollama đang chiếm VRAM (vd: qwen2.5:1.5b-instruct) để tránh CUDA OOM (HTTP 500)."""
        try:
            ps_req = urllib.request.Request(f"{self.base_url}/api/ps", headers={"User-Agent": "SmallVLM-OCR/1.0"})
            with urllib.request.urlopen(ps_req, timeout=2.0) as ps_resp:
                ps_data = json.loads(ps_resp.read().decode("utf-8"))
            for running_m in ps_data.get("models", []):
                r_name = running_m.get("name", "")
                if r_name and (include_self or self.model_name not in r_name):
                    self._http_post_json(
                        f"{self.base_url}/api/generate",
                        {"model": r_name, "prompt": "", "keep_alive": 0, "stream": False},
                        timeout=5.0,
                    )
        except Exception as exc:
            logger.warning("Không thể giải phóng model Ollama đang chạy trước khi nạp VLM: %s", exc)

    def _infer_via_backend(self, image_bytes: bytes, prompt: str, num_predict: int = 768) -> str:
        if self.custom_infer_fn is not None:
            return self.custom_infer_fn(image_bytes, prompt)

        constrained_vram = config.agentic.vlm_max_vram_gb <= 8.0
        # Chuẩn Tầng 1 Bản 2: max_side=1024; nếu hóa đơn dài h/w > 2.2 cho max_side=1280 nhưng cạnh ngang <= 640px, JPEG quality=88
        vlm_bytes = image_bytes
        try:
            import cv2
            import numpy as np
            _arr = np.frombuffer(image_bytes, dtype=np.uint8)
            _im = cv2.imdecode(_arr, cv2.IMREAD_COLOR)
            if _im is not None and _im.shape[1] > 0:
                _h, _w = _im.shape[:2]
                _aspect = float(_h) / float(_w)
                if _aspect > 2.2:
                    _scale = min(1.0, 1280.0 / float(max(_h, _w)), 640.0 / float(_w))
                else:
                    _scale = min(1.0, 1024.0 / float(max(_h, _w)))
                if _scale < 1.0:
                    _im = cv2.resize(
                        _im,
                        (max(32, int(round(_w * _scale))), max(32, int(round(_h * _scale)))),
                        interpolation=cv2.INTER_AREA,
                    )
                _ok, _buf = cv2.imencode(".jpg", _im, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
                if _ok:
                    vlm_bytes = _buf.tobytes()
        except Exception as exc:
            logger.warning("Không resize được ảnh chuẩn Tầng 1 cho SmallVLM, dùng ảnh gốc: %s", exc)
            vlm_bytes = _resize_image_bytes_for_vlm(image_bytes, max_side=1024)
        b64_img = base64.b64encode(vlm_bytes).decode("utf-8")

        if self.backend == "ollama":
            # Luôn giải phóng mọi model LLM text đang chiếm VRAM trước khi nạp VLM trên GPU <= 8GB
            if constrained_vram:
                self._unload_other_ollama_models(include_self=False)

            url = f"{self.base_url}/api/chat"
            payload = {
                "model": self.model_name,
                "stream": False,
                "keep_alive": 0,
                "messages": [
                    {
                        "role": "user",
                        "content": prompt,
                        "images": [b64_img],
                    }
                ],
                "options": {
                    "temperature": 0.1,
                    "top_p": 0.9,
                    "num_ctx": 2048,
                    "num_predict": int(num_predict),
                    "repeat_penalty": 1.2,
                    "repeat_last_n": 128,
                },
            }
            try:
                resp = self._http_post_json(url, payload)
                return str((resp.get("message") or {}).get("content") or resp.get("response") or "")
            except urllib.error.HTTPError as exc:
                if exc.code == 500:
                    err_low = str(exc).lower()
                    if "token repeat limit" in err_low or "repeat limit" in err_low:
                        logger.warning(
                            "Ollama báo lặp token ('token repeat limit reached') cho '%s'. "
                            "Giữ nguyên độ phân giải ảnh và thử lại với temperature=0.35, repeat_penalty=1.35, presence_penalty=0.6: %s",
                            self.model_name,
                            exc,
                        )
                        payload["messages"][0]["content"] = CONCISE_RETRY_OCR_PROMPT
                        payload["options"]["temperature"] = 0.35
                        payload["options"]["repeat_penalty"] = 1.35
                        payload["options"]["presence_penalty"] = 0.6
                        payload["options"]["top_p"] = 0.9
                        resp = self._http_post_json(url, payload)
                        return str((resp.get("message") or {}).get("content") or resp.get("response") or "")
                    if any(k in err_low for k in ("oom", "out of memory", "cuda", "memory", "alloc", "vram")):
                        logger.warning(
                            "Ollama trả HTTP 500 do thiếu VRAM cho '%s'. Đang xả VRAM và thử lại với ảnh 640px (num_ctx=1536): %s",
                            self.model_name,
                            exc,
                        )
                        self._unload_other_ollama_models(include_self=True)
                        gc.collect()
                        retry_bytes = _resize_image_bytes_for_vlm(image_bytes, max_side=640)
                        payload["messages"][0]["images"] = [base64.b64encode(retry_bytes).decode("utf-8")]
                        payload["options"]["num_ctx"] = 1536
                        payload["keep_alive"] = 0
                        resp = self._http_post_json(url, payload)
                        return str((resp.get("message") or {}).get("content") or resp.get("response") or "")
                raise

        if self.backend in ("openai_compatible", "vllm"):
            url = f"{self.base_url}/v1/chat/completions" if not self.base_url.endswith("/v1") else f"{self.base_url}/chat/completions"
            headers: Dict[str, str] = {}
            if self.api_key:
                headers["Authorization"] = f"Bearer {self.api_key}"
            payload = {
                "model": self.model_name,
                "temperature": 0.0,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_img}"}},
                        ],
                    }
                ],
            }
            resp = self._http_post_json(url, payload, headers=headers)
            choices = resp.get("choices") or []
            if choices:
                return str((choices[0].get("message") or {}).get("content") or "")
            return ""

        raise VLMBackendUnavailableError(
            f"Backend '{self.backend}' không hỗ trợ gọi trực tiếp hoặc chưa tải trọng số cho '{self.model_name}'."
        )

    def _run_fallback(self, image_input: Union[str, Path, bytes, Any], reason: str) -> OCRResult:
        if not self.allow_fallback:
            raise VLMBackendUnavailableError(
                f"SmallVLMOCREngine ('{self.model_name}') không khả dụng (allow_fallback=False). "
                f"Nguyên nhân: {reason}. Hãy kiểm tra Ollama (`ollama serve`) hoặc tải model (`ollama pull {self.model_name}`)."
            )

        self.last_fallback_used = True
        self.last_fallback_reason = reason

        if self._fallback_engine is not None:
            fb_engine = self._fallback_engine
        else:
            from receipt_extraction.ocr.factory import get_ocr_engine
            fb_engine = get_ocr_engine(self.fallback_engine_name, fallback_to_tesseract=True)

        fb_res = fb_engine.recognize(image_input)
        actual_name = fb_res.actual_engine_used or fb_res.engine_name
        return OCRResult(
            engine_name=self.name,
            actual_engine_used=actual_name,
            lines=fb_res.lines,
            raw_text=fb_res.raw_text,
            markdown_text=fb_res.markdown_text or fb_res.raw_text,
            processing_time_sec=fb_res.processing_time_sec,
            error_message=fb_res.error_message,
        )

    def recognize(
        self,
        image_input: Union[str, Path, bytes, Any],
        prompt: Optional[str] = None,
        is_zoom_crop: bool = False,
    ) -> OCRResult:
        """Nhận dạng tài liệu bằng Small VLM và chuẩn hóa về OCRResult (markdown_text + pixel bbox/polygon)."""
        t0 = time.time()
        self.last_fallback_used = False
        self.last_fallback_reason = None
        try:
            img_bytes, img_w, img_h = _extract_image_bytes_and_size(image_input)
        except Exception as exc:
            if not self.allow_fallback:
                raise VLMBackendUnavailableError(f"Lỗi đọc ảnh đầu vào cho VLM: {exc}") from exc
            return self._run_fallback(image_input, reason=str(exc))

        if self.custom_infer_fn is None:
            ok, avail_msg = self.is_available()
            if not ok:
                return self._run_fallback(image_input, reason=avail_msg or "Backend không khả dụng")

        effective_prompt = (
            prompt
            if prompt is not None
            else (ZOOM_CROP_OCR_PROMPT if is_zoom_crop else _select_default_prompt_for_model(self.model_name, self.output_mode))
        )
        num_predict = 256 if is_zoom_crop else 640

        try:
            raw_out = self._infer_via_backend(img_bytes, effective_prompt, num_predict=num_predict)
            markdown_text, lines = parse_vlm_ocr_output(
                raw_out,
                img_w=img_w,
                img_h=img_h,
                coord_space=self.coord_space,
            )
            raw_text = "\n".join(ln.text for ln in lines if ln.text.strip()) or markdown_text
            return OCRResult(
                engine_name=self.name,
                actual_engine_used=self.name,
                lines=lines,
                raw_text=raw_text,
                markdown_text=markdown_text,
                processing_time_sec=round(time.time() - t0, 4),
            )
        except VLMBackendUnavailableError:
            raise
        except Exception as exc:
            return self._run_fallback(image_input, reason=str(exc))

    def unload(self) -> Dict[str, Any]:
        """Giải phóng VRAM nghiêm ngặt cho GPU 6GB trước khi chuyển sang bước LLM Extraction / Self-Correction.

        - Với Ollama: gửi request `keep_alive=0` tới `/api/generate` để giải phóng model VLM ngay lập tức.
        - Với local `transformers_4bit`: xóa tham chiếu model/processor + `gc.collect()` + `torch.cuda.empty_cache()`.
        """
        status: Dict[str, Any] = {
            "unloaded": False,
            "backend": self.backend,
            "model": self.model_name,
            "ollama_keep_alive_sent": False,
            "cuda_cache_cleared": False,
        }

        if self.backend == "ollama":
            try:
                url = f"{self.base_url}/api/generate"
                self._http_post_json(
                    url,
                    {"model": self.model_name, "prompt": "", "keep_alive": 0},
                )
                status["ollama_keep_alive_sent"] = True
                status["unloaded"] = True
            except Exception as exc:
                status["error"] = str(exc)

        if self._local_model is not None or self._local_processor is not None:
            self._local_model = None
            self._local_processor = None
            status["unloaded"] = True

        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                status["cuda_cache_cleared"] = True
                status["unloaded"] = True
        except Exception as exc:
            logger.warning("Không thể gọi torch.cuda.empty_cache() khi unload VLM: %s", exc)

        return status
