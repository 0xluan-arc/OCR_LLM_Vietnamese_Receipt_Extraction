"""Router xác thực tài khoản (Đăng ký, Đăng nhập JWT, Xem phiên hiện tại)."""

from __future__ import annotations

import re
from typing import Any, Dict

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field, field_validator
from sqlalchemy import or_, select
from sqlalchemy.orm import Session

from receipt_extraction.auth.dependencies import get_current_user
from receipt_extraction.auth.security import create_access_token, hash_password, verify_password
from receipt_extraction.db.database import get_db
from receipt_extraction.db.models import User

router = APIRouter(prefix="/api/auth", tags=["Authentication"])

_EMAIL_REGEX = re.compile(r"^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$")


class RegisterRequest(BaseModel):
    username: str = Field(..., min_length=3, max_length=64)
    email: str = Field(..., min_length=5, max_length=150)
    full_name: str = Field(..., min_length=2, max_length=150)
    password: str = Field(..., min_length=6, max_length=128)

    @field_validator("email")
    @classmethod
    def validate_email_format(cls, value: str) -> str:
        cleaned = value.strip().lower()
        if not _EMAIL_REGEX.match(cleaned):
            raise ValueError("Địa chỉ email không hợp lệ (ví dụ: ten@domain.com).")
        return cleaned

    @field_validator("username")
    @classmethod
    def validate_username_format(cls, value: str) -> str:
        cleaned = value.strip().lower()
        if not re.match(r"^[a-z0-9._-]{3,64}$", cleaned):
            raise ValueError("Tên đăng nhập chỉ được chứa chữ thường, số và các ký tự . _ - (3-64 ký tự).")
        return cleaned


class LoginRequest(BaseModel):
    username_or_email: str = Field(..., min_length=2, max_length=150)
    password: str = Field(..., min_length=1, max_length=128)


def _serialize_user(user: User) -> Dict[str, Any]:
    return {
        "id": user.id,
        "username": user.username,
        "email": user.email,
        "full_name": user.full_name,
        "role": user.role,
        "is_active": bool(user.is_active),
        "created_at": user.created_at.isoformat() if user.created_at else None,
    }


@router.post("/register", status_code=status.HTTP_201_CREATED)
def register_user(req: RegisterRequest, db: Session = Depends(get_db)) -> Dict[str, Any]:
    uname = req.username
    email = req.email

    dup = db.execute(select(User).where(or_(User.username == uname, User.email == email))).scalar_one_or_none()
    if dup is not None:
        raise HTTPException(status_code=409, detail="Tên đăng nhập hoặc email đã được đăng ký.")

    user = User(
        username=uname,
        email=email,
        full_name=req.full_name.strip(),
        password_hash=hash_password(req.password),
        role="user",
        is_active=True,
    )
    db.add(user)
    db.commit()
    db.refresh(user)

    token = create_access_token(user.id, user.username, user.role)
    return {"access_token": token, "token_type": "bearer", "user": _serialize_user(user)}


@router.post("/login")
def login_user(req: LoginRequest, db: Session = Depends(get_db)) -> Dict[str, Any]:
    ident = req.username_or_email.strip().lower()
    user = db.execute(select(User).where(or_(User.username == ident, User.email == ident))).scalar_one_or_none()
    if user is None or not verify_password(req.password, user.password_hash):
        raise HTTPException(status_code=401, detail="Sai tên đăng nhập/email hoặc mật khẩu.")
    if not user.is_active:
        raise HTTPException(status_code=403, detail="Tài khoản của bạn đã bị khóa. Vui lòng liên hệ Admin.")

    token = create_access_token(user.id, user.username, user.role)
    return {"access_token": token, "token_type": "bearer", "user": _serialize_user(user)}


@router.get("/me")
def get_me(current_user: User = Depends(get_current_user)) -> Dict[str, Any]:
    return {"user": _serialize_user(current_user)}
