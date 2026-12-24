"""Unit tests cho phân hệ Quản lý Chi tiêu, Phân quyền Admin/User (RBAC) và Cấu hình Microsoft SQL Server."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from fastapi import HTTPException

from receipt_extraction.api.routes_admin import (
    HITLReviewRequest,
    UserRoleUpdate,
    UserStatusUpdate,
    admin_change_user_role,
    admin_review_hitl,
    admin_toggle_user_status,
)
from receipt_extraction.api.routes_expenses import (
    _parse_expense_date,
    delete_expense,
)
from receipt_extraction.auth.dependencies import get_current_user, require_admin
from receipt_extraction.auth.security import (
    create_access_token,
    decode_access_token,
    hash_password,
    verify_password,
)
from receipt_extraction.db.database import build_sqlserver_url, validate_non_sqlite_url
from receipt_extraction.db.seed import map_domain_to_category_code


def test_sqlite_is_strictly_forbidden(monkeypatch: pytest.MonkeyPatch) -> None:
    """Bắt buộc chặn tuyệt đối mọi chuỗi kết nối SQLite."""
    with pytest.raises(ValueError, match="CẤM SỬ DỤNG SQLITE"):
        validate_non_sqlite_url("sqlite:///local.db")

    with pytest.raises(ValueError, match="CẤM SỬ DỤNG SQLITE"):
        validate_non_sqlite_url("sqlite+aiosqlite:///:memory:")

    monkeypatch.setenv("DATABASE_URL", "sqlite:///forbidden.db")
    with pytest.raises(ValueError, match="CẤM SỬ DỤNG SQLITE"):
        build_sqlserver_url()


def test_sqlserver_url_builder_windows_and_sql_auth(monkeypatch: pytest.MonkeyPatch) -> None:
    """Kiểm tra sinh chuỗi kết nối chuẩn mssql+pyodbc cho cả Windows Auth và SQL Auth."""
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setenv("SQLSERVER_HOST", r"localhost\SQLEXPRESS")
    monkeypatch.setenv("SQLSERVER_DATABASE", "VietReceiptExpenseDB")
    monkeypatch.setenv("SQLSERVER_DRIVER", "ODBC Driver 17 for SQL Server")
    monkeypatch.setenv("SQLSERVER_TRUSTED_CONNECTION", "yes")

    url_win = build_sqlserver_url()
    assert url_win.startswith("mssql+pyodbc:///?odbc_connect=")
    assert "VietReceiptExpenseDB" in url_win
    assert "Trusted_Connection%3Dyes" in url_win

    monkeypatch.setenv("SQLSERVER_TRUSTED_CONNECTION", "no")
    monkeypatch.setenv("SQLSERVER_USER", "sa")
    monkeypatch.setenv("SQLSERVER_PASSWORD", "StrongPass123")
    url_sql = build_sqlserver_url()
    assert "UID%3Dsa" in url_sql
    assert "PWD%3DStrongPass123" in url_sql


def test_bcrypt_and_jwt_roundtrip() -> None:
    """Kiểm tra băm mật khẩu bcrypt và cấp/giải mã JWT token chứa đúng role."""
    hashed = hash_password("MatKhau@2026")
    assert hashed != "MatKhau@2026"
    assert verify_password("MatKhau@2026", hashed) is True
    assert verify_password("SaiMatKhau", hashed) is False

    token = create_access_token(user_id=7, username="minhluan", role="admin")
    payload = decode_access_token(token)
    assert payload["sub"] == "7"
    assert payload["username"] == "minhluan"
    assert payload["role"] == "admin"


def test_rbac_admin_vs_user_enforcement() -> None:
    """User thường bị chặn 403 khi gọi require_admin; Admin được phép đi qua."""
    normal_user = SimpleNamespace(id=2, username="user1", role="user", is_active=True)
    admin_user = SimpleNamespace(id=1, username="admin", role="admin", is_active=True)

    with pytest.raises(HTTPException) as exc:
        require_admin(current_user=normal_user)
    assert exc.value.status_code == 403

    assert require_admin(current_user=admin_user) is admin_user


def test_get_current_user_blocks_missing_token_and_locked_account() -> None:
    """Thiếu token trả 401; tài khoản bị Admin khóa (`is_active=False`) trả 403."""
    mock_db = MagicMock()
    with pytest.raises(HTTPException) as exc_401:
        get_current_user(authorization=None, db=mock_db)
    assert exc_401.value.status_code == 401

    locked_user = SimpleNamespace(id=5, username="locked", role="user", is_active=False)
    mock_db.execute.return_value.scalar_one_or_none.return_value = locked_user
    token = create_access_token(5, "locked", "user")

    with pytest.raises(HTTPException) as exc_403:
        get_current_user(authorization=f"Bearer {token}", db=mock_db)
    assert exc_403.value.status_code == 403


def test_user_cannot_delete_other_users_expense() -> None:
    """User A không được phép xóa khoản chi tiêu thuộc về User B (403 Forbidden)."""
    user_a = SimpleNamespace(id=10, username="userA", role="user", is_active=True)
    expense_of_b = SimpleNamespace(id=99, user_id=20)
    mock_db = MagicMock()
    mock_db.execute.return_value.scalar_one_or_none.return_value = expense_of_b

    with pytest.raises(HTTPException) as exc:
        delete_expense(expense_id=99, current_user=user_a, db=mock_db)
    assert exc.value.status_code == 403


def test_admin_cannot_self_lock_or_self_demote() -> None:
    """Admin không thể tự khóa hoặc tự hạ quyền tài khoản đang đăng nhập."""
    admin_user = SimpleNamespace(id=1, username="admin", role="admin", is_active=True)
    mock_db = MagicMock()

    with pytest.raises(HTTPException) as exc1:
        admin_toggle_user_status(1, UserStatusUpdate(is_active=False), admin_user=admin_user, db=mock_db)
    assert exc1.value.status_code == 400

    with pytest.raises(HTTPException) as exc2:
        admin_change_user_role(1, UserRoleUpdate(role="user"), admin_user=admin_user, db=mock_db)
    assert exc2.value.status_code == 400


def test_admin_hitl_review_updates_status_and_logs_audit() -> None:
    """Admin duyệt HITL cập nhật trạng thái hóa đơn và ghi nhận AuditLog."""
    admin_user = SimpleNamespace(id=1, username="admin", role="admin", is_active=True)
    exp = SimpleNamespace(
        id=42,
        total_cost=80000,
        seller_name="Bách Hóa Xanh",
        note=None,
        hitl_status="pending_review",
        needs_human_review=True,
        is_valid=False,
        reviewed_by=None,
        reviewed_at=None,
    )
    mock_db = MagicMock()
    mock_db.execute.return_value.scalar_one_or_none.return_value = exp

    res = admin_review_hitl(
        expense_id=42,
        req=HITLReviewRequest(decision="approved", corrected_total_cost=86000, review_note="Đã đối chiếu ảnh gốc"),
        admin_user=admin_user,
        db=mock_db,
    )
    assert res["success"] is True
    assert exp.total_cost == 86000
    assert exp.hitl_status == "approved"
    assert exp.needs_human_review is False
    assert exp.reviewed_by == 1
    assert mock_db.add.called
    assert mock_db.commit.called


def test_domain_mapping_date_parsing_and_tsql_script() -> None:
    """Kiểm tra ánh xạ danh mục, phân tích ngày VN và sự đầy đủ 6 bảng trong script SSMS."""
    assert map_domain_to_category_code("Siêu thị / Cửa hàng tiện lợi") == "supermarket"
    assert map_domain_to_category_code("Ẩm thực F&B / Nhà hàng") == "fnb"
    assert map_domain_to_category_code("Nhà thuốc") == "pharmacy"
    assert _parse_expense_date("19/02/2021 19:04") == date(2021, 2, 19)
    assert _parse_expense_date("2026-12-23") == date(2026, 12, 23)

    sql_path = Path(__file__).resolve().parent.parent / "scripts" / "init_sqlserver_db.sql"
    sql_text = sql_path.read_text(encoding="utf-8")
    for tbl in ("dbo.users", "dbo.categories", "dbo.expenses", "dbo.expense_items", "dbo.budgets", "dbo.audit_logs"):
        assert tbl in sql_text
