"""Integration Test kết nối trực tiếp Microsoft SQL Server thật (KHÔNG dùng MagicMock).

Kiểm chứng toàn bộ luồng E2E thực tế trên bảng thật:
1. Đăng ký email sai định dạng -> HTTP 422.
2. Đăng ký User thật -> Đăng nhập lấy JWT thật.
3. Lưu hóa đơn (có original_price, cash_received, change_returned, image_hash, needs_human_review=True).
4. Lưu trùng cùng image_hash -> HTTP 409 Conflict.
5. Admin duyệt HITL kèm sửa corrected_seller_name, corrected_total_cost, review_note -> kiểm chứng
   expenses đã cập nhật và audit_logs ghi nhận đầy đủ old -> new.
6. Tự động dọn sạch dữ liệu test trong khối finally để giữ sạch CSDL.
"""

from __future__ import annotations

import json
import uuid

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import delete, select, text

import receipt_extraction.config  # noqa: F401
from receipt_extraction.api.server import app
from receipt_extraction.auth.security import create_access_token, hash_password
from receipt_extraction.db.database import get_engine, get_session_factory
from receipt_extraction.db.models import AuditLog, Expense, User


def _require_live_sqlserver() -> None:
    try:
        with get_engine().connect() as conn:
            conn.execute(text("SELECT 1"))
    except Exception as exc:
        pytest.skip(f"SQL Server cục bộ chưa khả dụng trong môi trường hiện tại: {exc}")


def test_real_sqlserver_e2e_auth_expense_duplicate_and_hitl_audit():
    _require_live_sqlserver()

    run_tag = uuid.uuid4().hex[:8]
    user_uname = f"it_user_{run_tag}"
    user_email = f"{user_uname}@example.com"
    admin_uname = f"it_admin_{run_tag}"
    admin_email = f"{admin_uname}@example.com"
    img_hash = f"deadbeef{run_tag}" + "0" * (64 - 8 - len(run_tag))

    SessionLocal = get_session_factory()
    client = TestClient(app)

    created_user_ids: list[int] = []
    created_expense_ids: list[int] = []

    try:
        # 1. Đăng ký với email sai định dạng -> 422
        r_bad = client.post(
            "/api/auth/register",
            json={
                "username": f"bad_{run_tag}",
                "email": "invalid-email@local",
                "full_name": "Bad Email",
                "password": "Password123!",
            },
        )
        assert r_bad.status_code == 422

        # 2. Đăng ký User thật & Đăng nhập
        r_reg = client.post(
            "/api/auth/register",
            json={
                "username": user_uname,
                "email": user_email,
                "full_name": "Integration Test User",
                "password": "Password123!",
            },
        )
        assert r_reg.status_code == 201, r_reg.text
        user_id = r_reg.json()["user"]["id"]
        created_user_ids.append(user_id)

        r_login = client.post(
            "/api/auth/login",
            json={"username_or_email": user_uname, "password": "Password123!"},
        )
        assert r_login.status_code == 200, r_login.text
        user_token = r_login.json()["access_token"]
        user_headers = {"Authorization": f"Bearer {user_token}"}

        # 2b. Gửi expense_date sai định dạng -> HTTP 422 (không âm thầm dùng ngày hôm nay)
        r_bad_date = client.post(
            "/api/expenses",
            json={"seller_name": "Bad Date Shop", "expense_date": "99/99/2026", "total_cost": 10000},
            headers=user_headers,
        )
        assert r_bad_date.status_code == 422, r_bad_date.text

        # 3. Lưu hóa đơn có đủ trường mới (original_price, cash_received, change_returned, image_hash)
        expense_payload = {
            "seller_name": "MINIMART TEST OLD",
            "expense_date": "2026-12-24",
            "subtotal": 146010,
            "discount": 0,
            "vat_amount": 0,
            "total_cost": 146010,
            "cash_received": 500000,
            "change_returned": 353990,
            "image_hash": img_hash,
            "payment_method": "Tiền mặt",
            "receipt_type": "Hóa đơn bán lẻ (POS / In nhiệt)",
            "business_domain": "Siêu thị & Cửa hàng tiện lợi",
            "pipeline_mode": "agentic_vlm",
            "ocr_engine_used": "tesseract",
            "is_valid": False,
            "needs_human_review": True,
            "items": [
                {
                    "item_name": "Phở vifon bò NT",
                    "quantity": 10,
                    "original_price": 5500,
                    "unit_price": 5100,
                    "total_price": 51000,
                }
            ],
        }
        r_create = client.post("/api/expenses", json=expense_payload, headers=user_headers)
        assert r_create.status_code == 201, r_create.text
        exp_data = r_create.json()["expense"]
        expense_id = exp_data["id"]
        created_expense_ids.append(expense_id)

        assert exp_data["cash_received"] == 500000
        assert exp_data["change_returned"] == 353990
        assert exp_data["image_hash"] == img_hash
        assert exp_data["hitl_status"] == "pending_review"
        assert exp_data["items"][0]["original_price"] == 5500

        # 4. Lưu trùng cùng image_hash -> 409 Conflict
        r_dup = client.post("/api/expenses", json=expense_payload, headers=user_headers)
        assert r_dup.status_code == 409, r_dup.text

        # 5. Tạo tài khoản Admin tạm trên SQL Server thật để duyệt & sửa HITL
        with SessionLocal() as db:
            adm = User(
                username=admin_uname,
                email=admin_email,
                full_name="Integration Test Admin",
                password_hash=hash_password("AdminPass123!"),
                role="admin",
                is_active=True,
            )
            db.add(adm)
            db.commit()
            db.refresh(adm)
            admin_id = adm.id
            created_user_ids.append(admin_id)

        admin_token = create_access_token(admin_id, admin_uname, "admin")
        admin_headers = {"Authorization": f"Bearer {admin_token}"}

        r_review = client.post(
            f"/api/admin/hitl/{expense_id}/review",
            json={
                "decision": "approved",
                "corrected_seller_name": "MINIMART ANAN VERIFIED",
                "corrected_total_cost": 146000,
                "review_note": "Đã đối chiếu ảnh gốc POS",
            },
            headers=admin_headers,
        )
        assert r_review.status_code == 200, r_review.text
        assert r_review.json()["hitl_status"] == "approved"
        assert r_review.json()["seller_name"] == "MINIMART ANAN VERIFIED"
        assert r_review.json()["total_cost"] == 146000

        # Kiểm chứng trực tiếp trong SQL Server thật (Expense + AuditLog old -> new)
        with SessionLocal() as db:
            db_exp = db.execute(select(Expense).where(Expense.id == expense_id)).scalar_one()
            assert db_exp.seller_name == "MINIMART ANAN VERIFIED"
            assert db_exp.total_cost == 146000
            assert db_exp.hitl_status == "approved"
            assert db_exp.needs_human_review is False
            assert db_exp.reviewed_by == admin_id

            audit = db.execute(
                select(AuditLog)
                .where(AuditLog.action == "HITL_REVIEW", AuditLog.target_id == str(expense_id))
                .order_by(AuditLog.id.desc())
            ).scalar_one()
            detail = json.loads(audit.detail_json or "{}")
            assert detail["changes"]["seller_name"]["old"] == "MINIMART TEST OLD"
            assert detail["changes"]["seller_name"]["new"] == "MINIMART ANAN VERIFIED"
            assert detail["changes"]["total_cost"]["old"] == 146010
            assert detail["changes"]["total_cost"]["new"] == 146000

    finally:
        # Dọn sạch dữ liệu test trên SQL Server thật
        with SessionLocal() as db:
            if created_expense_ids:
                db.execute(
                    delete(AuditLog).where(
                        AuditLog.target_type == "expense",
                        AuditLog.target_id.in_([str(eid) for eid in created_expense_ids]),
                    )
                )
                db.execute(delete(Expense).where(Expense.id.in_(created_expense_ids)))
            if created_user_ids:
                db.execute(delete(AuditLog).where(AuditLog.actor_user_id.in_(created_user_ids)))
                db.execute(delete(User).where(User.id.in_(created_user_ids)))
            db.commit()
