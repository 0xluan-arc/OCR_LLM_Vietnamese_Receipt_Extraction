"""Hàm băm mật khẩu bcrypt và cấp/xác thực JWT token."""

from __future__ import annotations

import logging
import os
from datetime import datetime, timedelta, timezone
from typing import Any, Dict

import bcrypt
import jwt

# Bảo đảm .env đã được nạp qua pydantic-settings trước khi đọc JWT_SECRET_KEY
import receipt_extraction.config  # noqa: F401

logger = logging.getLogger(__name__)

JWT_ALGORITHM = "HS256"
MIN_JWT_SECRET_LENGTH = 32


def validate_jwt_configuration() -> str:
    """Kiểm tra JWT_SECRET_KEY bắt buộc (>= 32 ký tự). Ném RuntimeError nếu thiếu hoặc quá ngắn."""
    secret = os.getenv("JWT_SECRET_KEY", "").strip()
    if not secret or len(secret) < MIN_JWT_SECRET_LENGTH:
        raise RuntimeError(
            "Thiếu hoặc không đạt yêu cầu biến môi trường JWT_SECRET_KEY "
            f"(bắt buộc tối thiểu {MIN_JWT_SECRET_LENGTH} ký tự). "
            "Vui lòng cấu hình JWT_SECRET_KEY trong file .env trước khi khởi động máy chủ."
        )
    return secret


def _get_jwt_secret() -> str:
    return validate_jwt_configuration()


def _get_jwt_expire_minutes() -> int:
    try:
        return max(15, int(os.getenv("JWT_EXPIRE_MINUTES", "720")))
    except ValueError:
        logger.warning("Giá trị JWT_EXPIRE_MINUTES không hợp lệ, dùng mặc định 720 phút.")
        return 720


def hash_password(plain_password: str) -> str:
    """Băm mật khẩu bằng bcrypt kèm salt ngẫu nhiên."""
    pw_bytes = plain_password.encode("utf-8")
    salt = bcrypt.gensalt(rounds=12)
    return bcrypt.hashpw(pw_bytes, salt).decode("utf-8")


def verify_password(plain_password: str, password_hash: str) -> bool:
    """Kiểm tra mật khẩu nhập vào với chuỗi băm lưu trên SQL Server."""
    try:
        return bcrypt.checkpw(plain_password.encode("utf-8"), password_hash.encode("utf-8"))
    except (ValueError, TypeError) as exc:
        logger.warning("Lỗi kiểm tra bcrypt hash: %s", exc)
        return False


def create_access_token(user_id: int, username: str, role: str) -> str:
    """Sinh JWT Access Token chứa user_id (`sub`), username và role (`admin` | `user`)."""
    now = datetime.now(timezone.utc)
    payload: Dict[str, Any] = {
        "sub": str(user_id),
        "username": username,
        "role": role,
        "iat": int(now.timestamp()),
        "exp": int((now + timedelta(minutes=_get_jwt_expire_minutes())).timestamp()),
    }
    return jwt.encode(payload, _get_jwt_secret(), algorithm=JWT_ALGORITHM)


def decode_access_token(token: str) -> Dict[str, Any]:
    """Giải mã và xác thực chữ ký + hạn sử dụng của JWT token."""
    return jwt.decode(token, _get_jwt_secret(), algorithms=[JWT_ALGORITHM])
