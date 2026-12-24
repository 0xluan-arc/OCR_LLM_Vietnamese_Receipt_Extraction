"""Khởi tạo dữ liệu hạt giống mặc định trên Microsoft SQL Server (7 danh mục chi tiêu + Admin từ biến môi trường)."""

from __future__ import annotations

import logging
import os

from sqlalchemy import select
from sqlalchemy.orm import Session

import receipt_extraction.config  # noqa: F401
from receipt_extraction.auth.security import hash_password
from receipt_extraction.db.models import Category, User

logger = logging.getLogger(__name__)

DEFAULT_CATEGORIES = [
    ("supermarket", "Siêu thị & Tạp hóa", "#0284c7"),
    ("fnb", "Ăn uống & Cà phê (F&B)", "#ea580c"),
    ("pharmacy", "Nhà thuốc & Y tế", "#059669"),
    ("electronics", "Điện máy & Công nghệ", "#7c3aed"),
    ("transport", "Di chuyển & Xăng xe", "#ca8a04"),
    ("utilities", "Hóa đơn & Tiện ích", "#0d9488"),
    ("other", "Chi tiêu khác", "#64748b"),
]


def map_domain_to_category_code(business_domain: str | None) -> str:
    """Ánh xạ nhãn lĩnh vực từ bộ phân loại 2 trục sang mã danh mục chi tiêu chuẩn."""
    raw = (business_domain or "").lower()
    if any(k in raw for k in ("siêu thị", "sieu thi", "tiện lợi", "tien loi", "bách hóa", "tap hoa", "supermarket")):
        return "supermarket"
    if any(k in raw for k in ("f&b", "ăn uống", "an uong", "nhà hàng", "nha hang", "cà phê", "ca phe", "coffee")):
        return "fnb"
    if any(k in raw for k in ("thuốc", "thuoc", "y tế", "y te", "pharmacy", "bệnh viện")):
        return "pharmacy"
    if any(k in raw for k in ("điện máy", "dien may", "công nghệ", "cong nghe", "electronics")):
        return "electronics"
    if any(k in raw for k in ("xăng", "xang", "vận tải", "van tai", "gửi xe", "transport")):
        return "transport"
    if any(k in raw for k in ("điện", "nước", "internet", "viễn thông", "utilities")):
        return "utilities"
    return "other"


def seed_default_data(db: Session) -> None:
    """Chèn 7 danh mục chuẩn và tạo tài khoản Admin nếu ADMIN_SEED_PASSWORD được cấu hình trong .env."""
    for code, name, color_hex in DEFAULT_CATEGORIES:
        exists = db.execute(select(Category).where(Category.code == code)).scalar_one_or_none()
        if exists is None:
            db.add(Category(code=code, name=name, color_hex=color_hex, is_system=True))

    admin_username = os.getenv("DEFAULT_ADMIN_USERNAME", "admin").strip()
    admin_password = os.getenv("ADMIN_SEED_PASSWORD", "").strip()
    admin_email = os.getenv("DEFAULT_ADMIN_EMAIL", "admin@vietreceipt.local").strip()

    admin_exists = db.execute(select(User).where(User.username == admin_username)).scalar_one_or_none()
    if admin_exists is None:
        if not admin_password:
            logger.warning(
                "Biến môi trường ADMIN_SEED_PASSWORD chưa được cấu hình — bỏ qua tự động tạo tài khoản Admin '%s'.",
                admin_username,
            )
        else:
            db.add(
                User(
                    username=admin_username,
                    email=admin_email,
                    full_name="Quản trị viên Hệ thống",
                    password_hash=hash_password(admin_password),
                    role="admin",
                    is_active=True,
                )
            )
            logger.info("Đã khởi tạo tài khoản Admin '%s' từ cấu hình môi trường.", admin_username)

    db.commit()
