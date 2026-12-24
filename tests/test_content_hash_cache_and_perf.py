"""Unit tests cho Content-Hash Cache (SHA-256) và các bản vá Frontend–Backend."""

from __future__ import annotations

from pathlib import Path

from receipt_extraction.cache.content_hash_cache import (
    ReceiptContentHashCache,
    compute_content_cache_key,
)


def test_content_hash_key_auto_invalidates_on_image_or_param_change():
    img_a = b"\xff\xd8\xff\xe0receipt_image_bytes_A"
    img_b = b"\xff\xd8\xff\xe0receipt_image_bytes_B"
    params_1 = {"pipeline_mode": "baseline", "ocr_engine": "tesseract", "llm_model": "qwen2.5:1.5b"}
    params_2 = {"pipeline_mode": "agentic_vlm", "ocr_engine": "qwen2.5vl:3b", "llm_model": "qwen2.5:1.5b"}

    k1 = compute_content_cache_key(img_a, params_1)
    k1_repeat = compute_content_cache_key(img_a, dict(params_1))
    k_img_changed = compute_content_cache_key(img_b, params_1)
    k_param_changed = compute_content_cache_key(img_a, params_2)

    assert k1.combined_key == k1_repeat.combined_key
    assert k1.combined_key != k_img_changed.combined_key
    assert k1.combined_key != k_param_changed.combined_key


def test_content_hash_cache_only_stores_fully_valid_results(tmp_path: Path):
    cache = ReceiptContentHashCache(tmp_path / "cache")
    key = compute_content_cache_key(b"sample_receipt_bytes", {"mode": "baseline"})

    invalid_payload = {"success": True, "is_valid": False, "needs_human_review": False, "receipt_data": {"total_cost": 10000}}
    hitl_payload = {"success": True, "is_valid": True, "needs_human_review": True, "receipt_data": {"total_cost": 10000}}
    valid_payload = {"success": True, "is_valid": True, "needs_human_review": False, "receipt_data": {"total_cost": 50000}}

    assert cache.put(key, invalid_payload) is False
    assert cache.get(key) is None

    assert cache.put(key, hitl_payload) is False
    assert cache.get(key) is None

    assert cache.put(key, valid_payload) is True
    loaded = cache.get(key)
    assert loaded is not None
    assert loaded["receipt_data"]["total_cost"] == 50000


def test_content_hash_cache_handles_corrupt_file_gracefully(tmp_path: Path):
    cache = ReceiptContentHashCache(tmp_path / "cache")
    key = compute_content_cache_key(b"corrupt_test", {"mode": "baseline"})
    (tmp_path / "cache").mkdir(parents=True, exist_ok=True)
    (tmp_path / "cache" / f"{key.combined_key}.json").write_text("{broken json", encoding="utf-8")

    assert cache.get(key) is None


def test_frontend_window_bridge_and_xss_guard():
    root = Path(__file__).resolve().parents[1]
    html = (root / "src" / "receipt_extraction" / "web" / "static" / "index.html").read_text(encoding="utf-8")
    js = (root / "src" / "receipt_extraction" / "web" / "static" / "expense_app.js").read_text(encoding="utf-8")

    assert "window.currentExtractedData =" in html
    assert "window.collectEditedData = function" in html
    assert "window.currentClassification =" in html
    assert "function escapeHtml(" in js
    assert "cls.document_type" in js
    assert "cls.business_domain" in js
