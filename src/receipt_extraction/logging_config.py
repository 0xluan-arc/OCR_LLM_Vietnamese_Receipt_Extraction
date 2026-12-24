"""Cấu hình Logging chuẩn cho toàn bộ hệ thống VietReceipt AI.

Ghi log đồng thời ra Console (stdout) và file xoay vòng `logs/app.log` (RotatingFileHandler).
"""

from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Optional

_CONFIGURED = False


def setup_logging(log_level: str = "INFO", log_dir: Optional[Path] = None) -> logging.Logger:
    """Khởi tạo root logger chuẩn cho namespace `receipt_extraction` (idempotent)."""
    global _CONFIGURED
    root_logger = logging.getLogger("receipt_extraction")
    level = getattr(logging, (log_level or "INFO").upper(), logging.INFO)
    root_logger.setLevel(level)

    if _CONFIGURED:
        return root_logger

    fmt = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-7s | %(name)s:%(lineno)d | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console_handler = logging.StreamHandler()
    console_handler.setLevel(level)
    console_handler.setFormatter(fmt)
    root_logger.addHandler(console_handler)

    try:
        target_dir = log_dir or (Path(__file__).resolve().parents[2] / "logs")
        target_dir.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(
            str(target_dir / "app.log"),
            maxBytes=5 * 1024 * 1024,
            backupCount=3,
            encoding="utf-8",
        )
        file_handler.setLevel(level)
        file_handler.setFormatter(fmt)
        root_logger.addHandler(file_handler)
    except OSError as exc:
        root_logger.warning("Không thể khởi tạo file log xoay vòng: %s", exc)

    root_logger.propagate = False
    _CONFIGURED = True
    return root_logger


def get_logger(name: str) -> logging.Logger:
    """Trả về logger con dưới namespace `receipt_extraction`."""
    if not _CONFIGURED:
        setup_logging()
    return logging.getLogger(name)
