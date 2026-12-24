"""Bộ đệm Content-Hash Cache (SHA-256) tăng tốc truy xuất lặp lại không làm giảm độ chính xác.

Đặc tính an toàn:
- Khóa băm kết hợp nội dung byte ảnh (SHA-256) + toàn bộ cấu hình trích xuất (mode, engine, model, flags).
- Chỉ lưu cache khi kết quả đã qua kiểm định hợp lệ (`is_valid=True` và `needs_human_review=False`).
- Ghi file nguyên tử (.tmp + os.replace) có khóa luồng threading.Lock để chống hỏng file khi xử lý đồng thời.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

# Tăng phiên bản mỗi khi logic bóc tách / schema thay đổi để tự động vô hiệu hóa cache cũ
CACHE_SCHEMA_VERSION = "v3.0"


@dataclass(frozen=True)
class ExtractionCacheKey:
    """Khóa cache độc lập đường dẫn, tự động thay đổi khi ảnh hoặc cấu hình đổi."""

    image_sha256: str
    params_sha256: str

    @property
    def combined_key(self) -> str:
        return f"{self.image_sha256[:24]}_{self.params_sha256[:16]}"


def compute_content_cache_key(image_bytes: bytes, params: Dict[str, Any]) -> ExtractionCacheKey:
    """Tính khóa SHA-256 từ nội dung ảnh và các tham số suy luận."""
    img_hash = hashlib.sha256(image_bytes).hexdigest()
    normalized_params = {"schema_version": CACHE_SCHEMA_VERSION, **params}
    raw_params = json.dumps(normalized_params, sort_keys=True, ensure_ascii=False).encode("utf-8")
    params_hash = hashlib.sha256(raw_params).hexdigest()
    return ExtractionCacheKey(image_sha256=img_hash, params_sha256=params_hash)


build_cache_key = compute_content_cache_key


class ReceiptContentHashCache:
    """Lớp cache tệp JSON cục bộ an toàn đa luồng theo mẫu Content-Hash Cache."""

    def __init__(self, cache_dir: Path, max_entries: int = 200) -> None:
        self.cache_dir = Path(cache_dir)
        self.max_entries = max(10, int(max_entries))
        self._lock = threading.Lock()

    def _entry_path(self, key: ExtractionCacheKey) -> Path:
        return self.cache_dir / f"{key.combined_key}.json"

    def get(self, key: ExtractionCacheKey) -> Optional[Dict[str, Any]]:
        """Đọc kết quả cache; nếu tệp hỏng hoặc không tồn tại thì coi là cache miss."""
        path = self._entry_path(key)
        with self._lock:
            if not path.is_file():
                return None
            try:
                raw = path.read_text(encoding="utf-8")
                payload = json.loads(raw)
                if not isinstance(payload, dict) or payload.get("receipt_data") is None:
                    return None
                return payload
            except (OSError, json.JSONDecodeError, ValueError) as exc:
                logger.warning("Cache miss do không đọc được tệp cache %s: %s", path.name, exc)
                return None

    def put(self, key: ExtractionCacheKey, response_payload: Dict[str, Any]) -> bool:
        """Chỉ ghi cache nếu kết quả hợp lệ 100% (`is_valid=True`, `needs_human_review=False`)."""
        if not response_payload.get("success"):
            return False
        if not response_payload.get("is_valid") or response_payload.get("needs_human_review"):
            return False

        with self._lock:
            tmp_path: Optional[Path] = None
            try:
                self.cache_dir.mkdir(parents=True, exist_ok=True)
                path = self._entry_path(key)
                tmp_path = self.cache_dir / f".{key.combined_key}.{uuid.uuid4().hex[:8]}.tmp"
                tmp_path.write_text(json.dumps(response_payload, ensure_ascii=False), encoding="utf-8")
                os.replace(tmp_path, path)
                self._prune_if_needed()
                return True
            except OSError as exc:
                logger.warning("Không thể ghi cache trích xuất %s: %s", key.combined_key, exc)
                if tmp_path and tmp_path.exists():
                    try:
                        tmp_path.unlink(missing_ok=True)
                    except OSError as unlink_exc:
                        logger.warning("Không thể dọn tệp tạm cache %s: %s", tmp_path.name, unlink_exc)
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
        except OSError as exc:
            logger.warning("Không thể dọn dẹp thư mục cache %s: %s", self.cache_dir, exc)
