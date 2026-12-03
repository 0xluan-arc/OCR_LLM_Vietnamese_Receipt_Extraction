"""Unit tests cho Bước 3.2: SmallVLMOCREngine (chuẩn hóa tọa độ, parser an toàn, allow_fallback, unload VRAM)."""

import json
import sys
import types

import cv2
import numpy as np
import pytest

from receipt_extraction.ocr.dummy_ocr import DummyOCREngine
from receipt_extraction.ocr.factory import get_ocr_engine
from receipt_extraction.ocr.small_vlm_engine import (
    SmallVLMOCREngine,
    VLMBackendUnavailableError,
    parse_vlm_ocr_output,
)
from receipt_extraction.schemas.receipt import ExtractionMetadata


def _make_sample_jpeg(width: int = 800, height: int = 1200) -> bytes:
    img = np.full((height, width, 3), 240, dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


def test_parse_vlm_output_normalized_1000_with_code_fence_and_polygon():
    """Kiểm chứng quy đổi tọa độ [0, 1000] về pixel (800x1200) + gỡ code fence ```json."""
    raw_vlm = """Đây là kết quả nhận dạng:
```json
{
  "coord_space": "1000",
  "markdown_text": "# WINMART\\n| Món | Thành tiền |\\n|---|---|\\n| Cà phê | 50.000 |",
  "blocks": [
    {
      "text": "WINMART",
      "bbox": [100, 50, 500, 100],
      "polygon": [[100, 50], [500, 50], [500, 100], [100, 100]],
      "confidence": 0.98
    },
    {
      "text": "TONG CONG: 50.000",
      "polygon": [[50, 800], [950, 800], [950, 850], [50, 850]],
      "confidence": 0.95
    },
    {
      "text": "Cam on quy khach"
    }
  ]
}
```
"""
    md, lines = parse_vlm_ocr_output(raw_vlm, img_w=800, img_h=1200)
    assert "# WINMART" in md
    assert len(lines) == 3

    # Block 1: [100, 50, 500, 100] trong [0, 1000] -> (80, 60, 400, 120) trên 800x1200
    assert lines[0].bounding_box is not None
    assert lines[0].bounding_box.box_tuple == (80, 60, 400, 120)
    assert lines[0].polygon == [(80, 60), (400, 60), (400, 120), (80, 120)]
    assert lines[0].confidence == pytest.approx(0.98)

    # Block 2: chỉ có polygon -> tự suy ra bounding_box pixel: (40, 960, 760, 1020)
    assert lines[1].bounding_box is not None
    assert lines[1].bounding_box.box_tuple == (40, 960, 760, 1020)

    # Block 3: không có bbox/polygon -> vẫn parse an toàn, không crash
    assert lines[2].text == "Cam on quy khach"
    assert lines[2].bounding_box is None
    assert lines[2].polygon is None


def test_parse_vlm_output_unit_0_1_and_plain_markdown_fence():
    """Kiểm chứng quy đổi tọa độ [0, 1] và xử lý an toàn khi VLM trả markdown thuần."""
    unit_payload = json.dumps({
        "markdown_text": "TOTAL: 120.000",
        "blocks": [{"text": "TOTAL: 120.000", "bbox": [0.1, 0.5, 0.9, 0.6], "confidence": 0.92}],
    })
    md, lines = parse_vlm_ocr_output(unit_payload, img_w=600, img_h=1000)
    assert md == "TOTAL: 120.000"
    assert lines[0].bounding_box.box_tuple == (60, 500, 540, 600)

    plain_md = "```markdown\nSIEU THI COOPMART\nTONG TIEN: 85.000\n```"
    md2, lines2 = parse_vlm_ocr_output(plain_md, img_w=600, img_h=1000)
    assert "SIEU THI COOPMART" in md2
    assert len(lines2) == 2
    assert lines2[1].text == "TONG TIEN: 85.000"
    assert lines2[1].bounding_box is None


def test_small_vlm_recognize_mocked_success_and_actual_engine():
    img_bytes = _make_sample_jpeg(800, 1000)

    def mock_infer(_bytes: bytes, _prompt: str) -> str:
        return json.dumps({
            "coord_space": "pixel",
            "markdown_text": "CIRCLE K\nTONG CONG 45.000",
            "blocks": [
                {"text": "CIRCLE K", "bbox": [100, 40, 350, 90], "confidence": 0.99},
                {"text": "TONG CONG 45.000", "bbox": [80, 700, 700, 760], "confidence": 0.97},
            ],
        })

    engine = SmallVLMOCREngine(
        model_name="paddleocr-vl-1.6",
        allow_fallback=False,
        custom_infer_fn=mock_infer,
    )
    res = engine.recognize(img_bytes)
    assert res.is_success
    assert res.actual_engine_used == "small_vlm:paddleocr-vl-1.6"
    assert "CIRCLE K" in res.markdown_text
    assert len(res.lines) == 2
    assert res.lines[1].bounding_box.box_tuple == (80, 700, 700, 760)


def test_small_vlm_allow_fallback_false_raises_explicit_error():
    """Ràng buộc 2: allow_fallback=False (dùng trong Ablation) PHẢI raise lỗi rõ ràng, không fallback ngầm."""
    img_bytes = _make_sample_jpeg(400, 600)

    def failing_infer(_bytes: bytes, _prompt: str) -> str:
        raise ConnectionError("Ollama service unreachable")

    engine = SmallVLMOCREngine(
        model_name="glm-ocr",
        allow_fallback=False,
        custom_infer_fn=failing_infer,
    )
    with pytest.raises(VLMBackendUnavailableError, match="allow_fallback=False"):
        engine.recognize(img_bytes)


def test_small_vlm_allow_fallback_true_records_actual_engine_used():
    """Ràng buộc 2: allow_fallback=True fallback về Classic OCR và ghi nhận đúng actual_engine_used."""
    img_bytes = _make_sample_jpeg(400, 600)

    def failing_infer(_bytes: bytes, _prompt: str) -> str:
        raise TimeoutError("VLM inference timed out")

    dummy_classic = DummyOCREngine()
    engine = SmallVLMOCREngine(
        model_name="glm-ocr",
        allow_fallback=True,
        fallback_engine=dummy_classic,
        custom_infer_fn=failing_infer,
    )
    res = engine.recognize(img_bytes)
    assert res.is_success
    assert res.engine_name == "small_vlm:glm-ocr"
    assert res.actual_engine_used == dummy_classic.name

    # Kiểm chứng ExtractionMetadata nhận trường optional actual_engine_used mà không lỗi schema
    meta = ExtractionMetadata(
        method="hybrid",
        ocr_engine=res.engine_name,
        actual_engine_used=res.actual_engine_used,
    )
    assert meta.actual_engine_used == dummy_classic.name


def test_small_vlm_unload_ollama_keep_alive_zero_and_local_vram(monkeypatch):
    """Ràng buộc 3: unload() gửi keep_alive=0 cho Ollama và gọi torch.cuda.empty_cache() cho local model."""
    captured_calls = []

    def mock_http(url, payload, headers, timeout):
        captured_calls.append((url, payload))
        return {"done": True}

    ollama_engine = SmallVLMOCREngine(
        model_name="glm-ocr",
        backend="ollama",
        base_url="http://127.0.0.1:11434",
        custom_http_fn=mock_http,
    )
    st_ollama = ollama_engine.unload()
    assert st_ollama["ollama_keep_alive_sent"] is True
    assert st_ollama["unloaded"] is True
    assert len(captured_calls) == 1
    assert captured_calls[0][0] == "http://127.0.0.1:11434/api/generate"
    assert captured_calls[0][1]["keep_alive"] == 0
    assert captured_calls[0][1]["model"] == "glm-ocr"

    # Kiểm chứng giải phóng local model + torch.cuda.empty_cache()
    empty_cache_called = {"flag": False}
    fake_torch = types.SimpleNamespace(
        cuda=types.SimpleNamespace(
            is_available=lambda: True,
            empty_cache=lambda: empty_cache_called.__setitem__("flag", True),
        )
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    local_engine = SmallVLMOCREngine(model_name="deepseek-ocr-2", backend="transformers_4bit")
    local_engine._local_model = object()
    local_engine._local_processor = object()
    st_local = local_engine.unload()
    assert local_engine._local_model is None
    assert local_engine._local_processor is None
    assert empty_cache_called["flag"] is True
    assert st_local["cuda_cache_cleared"] is True


def test_ocr_factory_registers_small_vlm_variants():
    eng1 = get_ocr_engine("glm_ocr")
    eng2 = get_ocr_engine("paddleocr_vl")
    eng3 = get_ocr_engine("deepseek_ocr2")
    assert isinstance(eng1, SmallVLMOCREngine) and eng1.model_name == "glm-ocr"
    assert isinstance(eng2, SmallVLMOCREngine) and eng2.model_name == "paddleocr-vl-1.6"
    assert isinstance(eng3, SmallVLMOCREngine) and eng3.model_name == "deepseek-ocr-2"
