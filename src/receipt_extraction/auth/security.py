"""Hàm băm mật khẩu bcrypt và cấp/xác thực JWT token."""

from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone
from typing import Any, Dict

import bcrypt
import jwt

JWT_ALGORITHM = "HS256"


def _get_jwt_secret() -> str:
    return os.getenv("JWT_SECRET_KEY", "vietreceipt-ai-dev-secret-key-change-in-production-2026").strip()


def _get_jwt_expire_minutes() -> int:
    try:
        return max(15, int(os.getenv("JWT_EXPIRE_MINUTES", "720")))
    except ValueError:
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
    except Exception:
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
