"""FastAPI Dependencies kiểm tra đăng nhập JWT và phân quyền RBAC (Admin / User)."""

from __future__ import annotations

from typing import Optional

from fastapi import Depends, Header, HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from receipt_extraction.auth.security import decode_access_token
from receipt_extraction.db.database import get_db
from receipt_extraction.db.models import User


def get_current_user(
    authorization: Optional[str] = Header(default=None),
    db: Session = Depends(get_db),
) -> User:
    """Xác thực Bearer JWT token và nạp thông tin User hiện hành từ SQL Server."""
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Vui lòng đăng nhập (thiếu Authorization Bearer token).",
        )

    token = authorization.split(" ", 1)[1].strip()
    try:
        payload = decode_access_token(token)
        user_id = int(payload.get("sub", 0))
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=f"Phiên đăng nhập không hợp lệ hoặc đã hết hạn: {exc}",
        ) from exc

    user = db.execute(select(User).where(User.id == user_id)).scalar_one_or_none()
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Tài khoản không còn tồn tại trong hệ thống.",
        )
    if not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Tài khoản của bạn đã bị quản trị viên tạm khóa.",
        )
    return user


def require_admin(current_user: User = Depends(get_current_user)) -> User:
    """Chỉ cho phép tài khoản có quyền `admin` truy cập các API quản trị."""
    if (current_user.role or "").lower() != "admin":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Truy cập bị từ chối: Chức năng này chỉ dành cho Quản trị viên (Admin).",
        )
    return current_user
