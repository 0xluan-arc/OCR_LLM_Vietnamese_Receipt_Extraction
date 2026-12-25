"""Mô hình dữ liệu quan hệ chuẩn 3NF trên Microsoft SQL Server (6 bảng).

Toàn bộ cột chuỗi tiếng Việt dùng `Unicode` / `UnicodeText` (tương ứng `NVARCHAR` / `NVARCHAR(MAX)` trên SQL Server)
để lưu trữ trọn vẹn dấu tiếng Việt không lỗi mã hóa.
"""

from __future__ import annotations

from datetime import date, datetime
from decimal import Decimal
from typing import List, Optional

from sqlalchemy import (
    BigInteger,
    Boolean,
    Date,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    Numeric,
    Unicode,
    UnicodeText,
    UniqueConstraint,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from receipt_extraction.db.database import Base


class User(Base):
    """Bảng tài khoản người dùng với phân quyền RBAC (`admin` / `user`)."""

    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    username: Mapped[str] = mapped_column(Unicode(64), unique=True, nullable=False, index=True)
    email: Mapped[str] = mapped_column(Unicode(150), unique=True, nullable=False, index=True)
    full_name: Mapped[str] = mapped_column(Unicode(150), nullable=False)
    password_hash: Mapped[str] = mapped_column(Unicode(255), nullable=False)
    role: Mapped[str] = mapped_column(Unicode(20), nullable=False, default="user")  # "admin" | "user"
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, server_default=func.sysutcdatetime())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False, server_default=func.sysutcdatetime(), onupdate=func.sysutcdatetime()
    )

    expenses: Mapped[List["Expense"]] = relationship(
        "Expense", back_populates="owner", foreign_keys="Expense.user_id", cascade="all, delete-orphan"
    )
    budgets: Mapped[List["Budget"]] = relationship("Budget", back_populates="owner", cascade="all, delete-orphan")


class Category(Base):
    """Bảng danh mục chi tiêu chuẩn hóa, ánh xạ tự động từ bộ phân loại 2 trục của VietReceipt AI."""

    __tablename__ = "categories"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    code: Mapped[str] = mapped_column(Unicode(40), unique=True, nullable=False, index=True)
    name: Mapped[str] = mapped_column(Unicode(100), nullable=False)
    color_hex: Mapped[str] = mapped_column(Unicode(16), nullable=False, default="#2563eb")
    is_system: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)

    expenses: Mapped[List["Expense"]] = relationship("Expense", back_populates="category")


class Expense(Base):
    """Bảng chứng từ / khoản chi tiêu bóc tách từ hóa đơn (lưu 11 trường cấp chứng từ + siêu dữ liệu AI/HITL)."""

    __tablename__ = "expenses"
    __table_args__ = (
        Index("IX_expenses_user_date", "user_id", "expense_date"),
        Index("IX_expenses_hitl_status", "hitl_status", "needs_human_review"),
        Index("IX_expenses_user_image_hash", "user_id", "image_hash"),
        Index("IX_expenses_user_cat_date", "user_id", "category_id", "expense_date"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[int] = mapped_column(Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False)
    category_id: Mapped[Optional[int]] = mapped_column(Integer, ForeignKey("categories.id", ondelete="SET NULL"), nullable=True)

    seller_name: Mapped[Optional[str]] = mapped_column(Unicode(255), nullable=True)
    seller_address: Mapped[Optional[str]] = mapped_column(Unicode(500), nullable=True)
    seller_phone: Mapped[Optional[str]] = mapped_column(Unicode(40), nullable=True)
    tax_id: Mapped[Optional[str]] = mapped_column(Unicode(40), nullable=True)
    invoice_number: Mapped[Optional[str]] = mapped_column(Unicode(80), nullable=True)
    expense_date: Mapped[date] = mapped_column(Date, nullable=False, default=date.today)
    receipt_timestamp_raw: Mapped[Optional[str]] = mapped_column(Unicode(80), nullable=True)

    subtotal: Mapped[Optional[int]] = mapped_column(BigInteger, nullable=True)
    discount: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0)
    vat_amount: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0)
    total_cost: Mapped[int] = mapped_column(BigInteger, nullable=False)
    cash_received: Mapped[Optional[int]] = mapped_column(BigInteger, nullable=True)
    change_returned: Mapped[Optional[int]] = mapped_column(BigInteger, nullable=True)
    image_hash: Mapped[Optional[str]] = mapped_column(Unicode(64), nullable=True, index=True)
    payment_method: Mapped[Optional[str]] = mapped_column(Unicode(80), nullable=True)

    receipt_type: Mapped[Optional[str]] = mapped_column(Unicode(80), nullable=True)
    business_domain: Mapped[Optional[str]] = mapped_column(Unicode(80), nullable=True)
    note: Mapped[Optional[str]] = mapped_column(Unicode(500), nullable=True)

    ocr_engine_used: Mapped[Optional[str]] = mapped_column(Unicode(80), nullable=True)
    pipeline_mode: Mapped[str] = mapped_column(Unicode(40), nullable=False, default="baseline")
    is_valid: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    needs_human_review: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    hitl_status: Mapped[str] = mapped_column(
        Unicode(30), nullable=False, default="approved"
    )  # "approved" | "pending_review" | "rejected"
    reviewed_by: Mapped[Optional[int]] = mapped_column(Integer, ForeignKey("users.id"), nullable=True)
    reviewed_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)

    raw_ocr_text: Mapped[Optional[str]] = mapped_column(UnicodeText, nullable=True)
    agentic_trace_json: Mapped[Optional[str]] = mapped_column(UnicodeText, nullable=True)

    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, server_default=func.sysutcdatetime())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False, server_default=func.sysutcdatetime(), onupdate=func.sysutcdatetime()
    )

    owner: Mapped["User"] = relationship("User", back_populates="expenses", foreign_keys=[user_id])
    category: Mapped[Optional["Category"]] = relationship("Category", back_populates="expenses")
    items: Mapped[List["ExpenseItem"]] = relationship(
        "ExpenseItem", back_populates="expense", cascade="all, delete-orphan"
    )


class ExpenseItem(Base):
    """Bảng chi tiết từng mặt hàng thuộc một khoản chi tiêu (nhóm trường thứ 12)."""

    __tablename__ = "expense_items"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    expense_id: Mapped[int] = mapped_column(Integer, ForeignKey("expenses.id", ondelete="CASCADE"), nullable=False, index=True)
    item_name: Mapped[str] = mapped_column(Unicode(255), nullable=False)
    quantity: Mapped[Decimal] = mapped_column(Numeric(10, 3), nullable=False, default=Decimal("1.000"))
    original_price: Mapped[Optional[int]] = mapped_column(BigInteger, nullable=True)
    unit_price: Mapped[Optional[int]] = mapped_column(BigInteger, nullable=True)
    total_price: Mapped[Optional[int]] = mapped_column(BigInteger, nullable=True)

    expense: Mapped["Expense"] = relationship("Expense", back_populates="items")


class Budget(Base):
    """Bảng hạn mức ngân sách chi tiêu theo tháng và danh mục của từng User."""

    __tablename__ = "budgets"
    __table_args__ = (
        UniqueConstraint("user_id", "category_id", "month_key", name="UQ_budgets_user_cat_month"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[int] = mapped_column(Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    category_id: Mapped[Optional[int]] = mapped_column(Integer, ForeignKey("categories.id", ondelete="SET NULL"), nullable=True)
    month_key: Mapped[str] = mapped_column(Unicode(7), nullable=False)  # Định dạng YYYY-MM
    limit_amount: Mapped[int] = mapped_column(BigInteger, nullable=False)
    alert_threshold_pct: Mapped[int] = mapped_column(Integer, nullable=False, default=80)
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, server_default=func.sysutcdatetime())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False, server_default=func.sysutcdatetime(), onupdate=func.sysutcdatetime()
    )

    owner: Mapped["User"] = relationship("User", back_populates="budgets")
    category: Mapped[Optional["Category"]] = relationship("Category")


class AuditLog(Base):
    """Bảng nhật ký kiểm toán hành động quản trị (duyệt HITL, khóa/mở tài khoản, đổi quyền)."""

    __tablename__ = "audit_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    actor_user_id: Mapped[Optional[int]] = mapped_column(Integer, ForeignKey("users.id"), nullable=True)
    action: Mapped[str] = mapped_column(Unicode(80), nullable=False, index=True)
    target_type: Mapped[Optional[str]] = mapped_column(Unicode(60), nullable=True)
    target_id: Mapped[Optional[str]] = mapped_column(Unicode(60), nullable=True)
    detail_json: Mapped[Optional[str]] = mapped_column(UnicodeText, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, server_default=func.sysutcdatetime())
