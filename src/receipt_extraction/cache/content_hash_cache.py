"""Content-Hash Cache Service (SHA-256) cho pipeline trích xuất hóa đơn.

Nguyên tắc thiết kế (Content-Hash Cache Pattern):
- Khóa cache tính từ SHA-256 nội dung ảnh gốc + chữ ký cấu hình xử lý (mode, ocr_engine, extractor_mode, llm_model, preprocessing, lss_retry).
- Độc lập đường dẫn tệp: đổi tên tệp vẫn hit; thay đổi dù chỉ 1 pixel hoặc 1 tham số sẽ tự động invalidate (cache miss).
- An toàn chất lượng 100%: CHỈ lưu cache khi kết quả đạt `is_valid=True` và `needs_human_review=False`;
  các hóa đơn lỗi hoặc cần duyệt thủ công luôn được chạy lại đầy đủ.
- Không phá vỡ JSON Schema đầu ra của API.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

CACHE_SCHEMA_VERSION = "v8"


@dataclass(frozen=True, slots=True)
class ExtractionCacheKey:
    """Chữ ký bất biến xác định duy nhất một lần trích xuất."""

    image_sha256: str
    params_sha256: str
    combined_key: str


def compute_content_cache_key(
    image_bytes: bytes,
    params: Dict[str, Any],
) -> ExtractionCacheKey:
    """Tính khóa SHA-256 từ nội dung ảnh gốc và tham số pipeline."""
    img_hash = hashlib.sha256(image_bytes).hexdigest()
    normalized_params = {
        "schema_version": CACHE_SCHEMA_VERSION,
        **{k: params[k] for k in sorted(params.keys())},
    }
    params_blob = json.dumps(normalized_params, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    params_hash = hashlib.sha256(params_blob).hexdigest()
    combined = hashlib.sha256(f"{img_hash}:{params_hash}".encode("utf-8")).hexdigest()[:32]
    return ExtractionCacheKey(
        image_sha256=img_hash,
        params_sha256=params_hash,
        combined_key=combined,
    )


class ReceiptContentHashCache:
    """Kho cache tệp JSON theo mã băm SHA-256 (O(1) lookup, không cần file index)."""

    def __init__(self, cache_dir: Path, max_entries: int = 200) -> None:
        self.cache_dir = Path(cache_dir)
        self.max_entries = max(10, int(max_entries))

    def _entry_path(self, key: ExtractionCacheKey) -> Path:
        return self.cache_dir / f"{key.combined_key}.json"

    def get(self, key: ExtractionCacheKey) -> Optional[Dict[str, Any]]:
        """Đọc kết quả cache; nếu tệp hỏng hoặc không tồn tại thì coi là cache miss."""
        path = self._entry_path(key)
        if not path.is_file():
            return None
        try:
            raw = path.read_text(encoding="utf-8")
            payload = json.loads(raw)
            if not isinstance(payload, dict) or payload.get("receipt_data") is None:
                return None
            return payload
        except (OSError, json.JSONDecodeError, ValueError):
            return None

    def put(self, key: ExtractionCacheKey, response_payload: Dict[str, Any]) -> bool:
        """Chỉ ghi cache nếu kết quả hợp lệ 100% (`is_valid=True`, `needs_human_review=False`)."""
        if not response_payload.get("success"):
            return False
        if not response_payload.get("is_valid") or response_payload.get("needs_human_review"):
            return False

        try:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            path = self._entry_path(key)
            path.write_text(json.dumps(response_payload, ensure_ascii=False), encoding="utf-8")
            self._prune_if_needed()
            return True
        except OSError:
            return False

    def _prune_if_needed(self) -> None:
        """Giữ dung lượng thư mục cache gọn nhẹ bằng cách xóa các tệp cũ nhất nếu vượt ngưỡng."""
        try:
            files = [p for p in self.cache_dir.glob("*.json") if p.is_file()]
            if len(files) <= self.max_entries:
                return
            files.sort(key=lambda p: p.stat().st_mtime)
            for old_file in files[: len(files) - self.max_entries]:
                old_file.unlink(missing_ok=True)
        except OSError:
            pass
