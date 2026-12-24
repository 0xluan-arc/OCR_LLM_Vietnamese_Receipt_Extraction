"""Router Quản trị hệ thống (RBAC: chỉ dành cho Admin) — Quản lý User, Thống kê toàn hệ thống, Duyệt HITL & Audit Log."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import desc, func, select
from sqlalchemy.orm import Session, selectinload

from receipt_extraction.auth.dependencies import require_admin
from receipt_extraction.db.database import get_db
from receipt_extraction.db.models import AuditLog, Category, Expense, User

router = APIRouter(prefix="/api/admin", tags=["Admin Management"])


class UserStatusUpdate(BaseModel):
    is_active: bool


class UserRoleUpdate(BaseModel):
    role: str = Field(..., pattern=r"^(admin|user)$")


class HITLReviewRequest(BaseModel):
    decision: str = Field(..., pattern=r"^(approved|rejected)$")
    corrected_total_cost: Optional[int] = Field(default=None, ge=0)
    corrected_seller_name: Optional[str] = None
    review_note: Optional[str] = None


def _log_audit(
    db: Session,
    actor_id: int,
    action: str,
    target_type: str,
    target_id: str,
    detail: Dict[str, Any],
) -> None:
    db.add(
        AuditLog(
            actor_user_id=actor_id,
            action=action,
            target_type=target_type,
            target_id=str(target_id),
            detail_json=json.dumps(detail, ensure_ascii=False),
        )
    )


@router.get("/overview")
def admin_overview(
    admin_user: User = Depends(require_admin),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    total_users = int(db.execute(select(func.count(User.id))).scalar_one() or 0)
    active_users = int(db.execute(select(func.count(User.id)).where(User.is_active.is_(True))).scalar_one() or 0)
    total_expenses = int(db.execute(select(func.count(Expense.id))).scalar_one() or 0)
    total_volume = int(
        db.execute(
            select(func.coalesce(func.sum(Expense.total_cost), 0)).where(Expense.hitl_status != "rejected")
        ).scalar_one()
        or 0
    )
    pending_hitl = int(
        db.execute(select(func.count(Expense.id)).where(Expense.hitl_status == "pending_review")).scalar_one() or 0
    )

    cat_rows = db.execute(
        select(
            Category.name,
            Category.color_hex,
            func.count(Expense.id),
            func.coalesce(func.sum(Expense.total_cost), 0),
        )
        .join(Expense, Expense.category_id == Category.id)
        .where(Expense.hitl_status != "rejected")
        .group_by(Category.name, Category.color_hex)
    ).all()

    return {
        "admin": admin_user.username,
        "total_users": total_users,
        "active_users": active_users,
        "total_expenses": total_expenses,
        "total_spending_vnd": total_volume,
        "pending_hitl_count": pending_hitl,
        "hitl_rate_pct": round((pending_hitl / max(1, total_expenses)) * 100.0, 2),
        "category_breakdown": [
            {"category_name": r[0], "color_hex": r[1], "count": int(r[2]), "amount": int(r[3])}
            for r in sorted(cat_rows, key=lambda x: x[3], reverse=True)
        ],
    }


@router.get("/users")
def admin_list_users(
    admin_user: User = Depends(require_admin),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    users = db.execute(select(User).order_by(User.id.asc())).scalars().all()
    counts = dict(
        db.execute(select(Expense.user_id, func.count(Expense.id)).group_by(Expense.user_id)).all()
    )
    totals = dict(
        db.execute(
            select(Expense.user_id, func.coalesce(func.sum(Expense.total_cost), 0))
            .where(Expense.hitl_status != "rejected")
            .group_by(Expense.user_id)
        ).all()
    )
    return {
        "users": [
            {
                "id": u.id,
                "username": u.username,
                "email": u.email,
                "full_name": u.full_name,
                "role": u.role,
                "is_active": bool(u.is_active),
                "expense_count": int(counts.get(u.id, 0)),
                "total_spent": int(totals.get(u.id, 0)),
                "created_at": u.created_at.isoformat() if u.created_at else None,
            }
            for u in users
        ]
    }


@router.patch("/users/{user_id}/status")
def admin_toggle_user_status(
    user_id: int,
    req: UserStatusUpdate,
    admin_user: User = Depends(require_admin),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    if user_id == admin_user.id and not req.is_active:
        raise HTTPException(status_code=400, detail="Không thể tự khóa tài khoản Quản trị viên đang đăng nhập.")
    target = db.execute(select(User).where(User.id == user_id)).scalar_one_or_none()
    if target is None:
        raise HTTPException(status_code=404, detail="Không tìm thấy người dùng.")

    target.is_active = req.is_active
    _log_audit(db, admin_user.id, "USER_STATUS_CHANGE", "user", str(user_id), {"is_active": req.is_active})
    db.commit()
    return {"success": True, "user_id": user_id, "is_active": bool(target.is_active)}


@router.patch("/users/{user_id}/role")
def admin_change_user_role(
    user_id: int,
    req: UserRoleUpdate,
    admin_user: User = Depends(require_admin),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    if user_id == admin_user.id and req.role != "admin":
        raise HTTPException(status_code=400, detail="Không thể tự hạ quyền tài khoản Quản trị viên đang đăng nhập.")
    target = db.execute(select(User).where(User.id == user_id)).scalar_one_or_none()
    if target is None:
        raise HTTPException(status_code=404, detail="Không tìm thấy người dùng.")

    old_role = target.role
    target.role = req.role
    _log_audit(db, admin_user.id, "USER_ROLE_CHANGE", "user", str(user_id), {"from": old_role, "to": req.role})
    db.commit()
    return {"success": True, "user_id": user_id, "role": target.role}


@router.get("/hitl-queue")
def admin_hitl_queue(
    admin_user: User = Depends(require_admin),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    pending = (
        db.execute(
            select(Expense)
            .options(selectinload(Expense.owner), selectinload(Expense.category), selectinload(Expense.items))
            .where(Expense.hitl_status == "pending_review")
            .order_by(desc(Expense.created_at))
            .limit(100)
        )
        .scalars()
        .all()
    )
    items_out: List[Dict[str, Any]] = []
    for e in pending:
        trace_parsed = None
        if e.agentic_trace_json:
            try:
                trace_parsed = json.loads(e.agentic_trace_json)
            except (ValueError, TypeError) as exc:
                import logging
                logging.getLogger(__name__).warning("Không parse được agentic_trace_json cho expense #%s: %s", e.id, exc)
                trace_parsed = None
        items_out.append(
            {
                "id": e.id,
                "owner_username": e.owner.username if e.owner else None,
                "seller_name": e.seller_name,
                "expense_date": e.expense_date.isoformat() if e.expense_date else None,
                "total_cost": e.total_cost,
                "category_name": e.category.name if e.category else "Chi tiêu khác",
                "pipeline_mode": e.pipeline_mode,
                "ocr_engine_used": e.ocr_engine_used,
                "agentic_trace": trace_parsed,
                "created_at": e.created_at.isoformat() if e.created_at else None,
            }
        )
    return {"total": len(items_out), "items": items_out}


@router.post("/hitl/{expense_id}/review")
def admin_review_hitl(
    expense_id: int,
    req: HITLReviewRequest,
    admin_user: User = Depends(require_admin),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    exp = db.execute(select(Expense).where(Expense.id == expense_id)).scalar_one_or_none()
    if exp is None:
        raise HTTPException(status_code=404, detail="Không tìm thấy hóa đơn cần duyệt.")

    old_seller = exp.seller_name
    old_total = exp.total_cost
    old_status = exp.hitl_status

    if req.corrected_total_cost is not None:
        exp.total_cost = req.corrected_total_cost
    if req.corrected_seller_name is not None:
        exp.seller_name = req.corrected_seller_name.strip()
    if req.review_note:
        exp.note = req.review_note.strip()

    exp.hitl_status = req.decision
    exp.needs_human_review = False
    exp.is_valid = req.decision == "approved"
    exp.reviewed_by = admin_user.id
    exp.reviewed_at = datetime.now(timezone.utc).replace(tzinfo=None)

    _log_audit(
        db,
        admin_user.id,
        "HITL_REVIEW",
        "expense",
        str(expense_id),
        {
            "decision": req.decision,
            "changes": {
                "seller_name": {"old": old_seller, "new": exp.seller_name},
                "total_cost": {"old": old_total, "new": exp.total_cost},
                "hitl_status": {"old": old_status, "new": exp.hitl_status},
            },
            "note": req.review_note,
        },
    )
    db.commit()
    return {
        "success": True,
        "expense_id": expense_id,
        "hitl_status": exp.hitl_status,
        "seller_name": exp.seller_name,
        "total_cost": exp.total_cost,
    }


@router.get("/audit-logs")
def admin_audit_logs(
    admin_user: User = Depends(require_admin),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    logs = db.execute(select(AuditLog).order_by(desc(AuditLog.id)).limit(50)).scalars().all()
    return {
        "logs": [
            {
                "id": lg.id,
                "actor_user_id": lg.actor_user_id,
                "action": lg.action,
                "target_type": lg.target_type,
                "target_id": lg.target_id,
                "detail_json": lg.detail_json,
                "created_at": lg.created_at.isoformat() if lg.created_at else None,
            }
            for lg in logs
        ]
    }
