"""Router Quản lý Chi tiêu & Ngân sách dành cho User (và Admin) lưu trữ trên Microsoft SQL Server."""

from __future__ import annotations

import io
import json
import logging
import re
from datetime import date, datetime
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy import and_, desc, func, select
from sqlalchemy.orm import Session, selectinload

from receipt_extraction.auth.dependencies import get_current_user
from receipt_extraction.db.database import get_db
from receipt_extraction.db.models import Budget, Category, Expense, ExpenseItem, User
from receipt_extraction.db.seed import map_domain_to_category_code

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["Expenses & Budgets"])


class ExpenseItemIn(BaseModel):
    item_name: str = Field(..., min_length=1, max_length=255)
    quantity: float = Field(default=1.0, gt=0)
    original_price: Optional[int] = Field(default=None, ge=0)
    unit_price: Optional[int] = Field(default=None, ge=0)
    total_price: Optional[int] = Field(default=None, ge=0)


class ExpenseCreateRequest(BaseModel):
    seller_name: Optional[str] = None
    seller_address: Optional[str] = None
    seller_phone: Optional[str] = None
    tax_id: Optional[str] = None
    invoice_number: Optional[str] = None
    expense_date: Optional[str] = None  # YYYY-MM-DD hoặc DD/MM/YYYY
    receipt_timestamp_raw: Optional[str] = None
    subtotal: Optional[int] = Field(default=None, ge=0)
    discount: int = Field(default=0, ge=0)
    vat_amount: int = Field(default=0, ge=0)
    total_cost: int = Field(..., ge=0)
    cash_received: Optional[int] = Field(default=None, ge=0)
    change_returned: Optional[int] = Field(default=None, ge=0)
    image_hash: Optional[str] = Field(default=None, max_length=64)
    allow_duplicate: bool = False
    payment_method: Optional[str] = None
    category_code: Optional[str] = None
    receipt_type: Optional[str] = None
    business_domain: Optional[str] = None
    note: Optional[str] = None
    ocr_engine_used: Optional[str] = None
    pipeline_mode: str = "baseline"
    is_valid: bool = True
    needs_human_review: bool = False
    raw_ocr_text: Optional[str] = None
    agentic_trace: Optional[List[Dict[str, Any]]] = None
    items: List[ExpenseItemIn] = Field(default_factory=list)


class ExpenseUpdateRequest(BaseModel):
    seller_name: Optional[str] = None
    seller_address: Optional[str] = None
    expense_date: Optional[str] = None
    category_code: Optional[str] = None
    subtotal: Optional[int] = Field(default=None, ge=0)
    discount: Optional[int] = Field(default=None, ge=0)
    vat_amount: Optional[int] = Field(default=None, ge=0)
    total_cost: Optional[int] = Field(default=None, ge=0)
    cash_received: Optional[int] = Field(default=None, ge=0)
    change_returned: Optional[int] = Field(default=None, ge=0)
    payment_method: Optional[str] = None
    note: Optional[str] = None
    items: Optional[List[ExpenseItemIn]] = None


class BudgetUpsertRequest(BaseModel):
    month_key: str = Field(..., pattern=r"^\d{4}-\d{2}$")
    category_code: Optional[str] = None  # None = ngân sách tổng toàn tháng
    limit_amount: int = Field(..., gt=0)
    alert_threshold_pct: int = Field(default=80, ge=10, le=100)


def _parse_expense_date(raw_date: Optional[str], fallback_ts: Optional[str] = None) -> date:
    """Chuẩn hóa ngày chi tiêu từ YYYY-MM-DD hoặc DD/MM/YYYY.

    - Nếu người dùng chủ động gửi `raw_date` (khác rỗng) nhưng sai định dạng -> ném HTTP 422 (không âm thầm dùng hôm nay).
    - Chỉ dùng `fallback_ts` (từ OCR) hoặc `date.today()` khi `raw_date` thực sự rỗng/None.
    """
    def _try_parse(candidate: str) -> Optional[date]:
        s = candidate.strip()
        m_iso = re.search(r"(\d{4})-(\d{1,2})-(\d{1,2})", s)
        if m_iso:
            try:
                return date(int(m_iso.group(1)), int(m_iso.group(2)), int(m_iso.group(3)))
            except ValueError as exc:
                logger.warning("Ngày dạng ISO không hợp lệ '%s': %s", s, exc)
        m_vn = re.search(r"(\d{1,2})[/\-.](\d{1,2})[/\-.](\d{2,4})", s)
        if m_vn:
            y = int(m_vn.group(3))
            if y < 100:
                y += 2000
            try:
                return date(y, int(m_vn.group(2)), int(m_vn.group(1)))
            except ValueError as exc:
                logger.warning("Ngày dạng DD/MM/YYYY không hợp lệ '%s': %s", s, exc)
        return None

    if raw_date is not None and raw_date.strip():
        parsed = _try_parse(raw_date)
        if parsed is None:
            logger.warning("Người dùng gửi expense_date sai định dạng: '%s'", raw_date)
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"Định dạng ngày giao dịch không hợp lệ: '{raw_date}'. Vui lòng dùng YYYY-MM-DD hoặc DD/MM/YYYY.",
            )
        return parsed

    if fallback_ts is not None and fallback_ts.strip():
        parsed_ts = _try_parse(fallback_ts)
        if parsed_ts is not None:
            return parsed_ts
        logger.warning("Không parse được ngày từ OCR timestamp '%s', dùng ngày hiện tại.", fallback_ts)

    return date.today()


def _month_bounds(month_key: str) -> tuple[date, date]:
    year, month = map(int, month_key.split("-"))
    start = date(year, month, 1)
    if month == 12:
        end = date(year + 1, 1, 1)
    else:
        end = date(year, month + 1, 1)
    return start, end


def _serialize_expense(exp: Expense) -> Dict[str, Any]:
    return {
        "id": exp.id,
        "user_id": exp.user_id,
        "owner_username": exp.owner.username if exp.owner else None,
        "category_id": exp.category_id,
        "category_code": exp.category.code if exp.category else "other",
        "category_name": exp.category.name if exp.category else "Chi tiêu khác",
        "category_color": exp.category.color_hex if exp.category else "#64748b",
        "seller_name": exp.seller_name,
        "seller_address": exp.seller_address,
        "seller_phone": exp.seller_phone,
        "tax_id": exp.tax_id,
        "invoice_number": exp.invoice_number,
        "expense_date": exp.expense_date.isoformat() if exp.expense_date else None,
        "receipt_timestamp_raw": exp.receipt_timestamp_raw,
        "subtotal": exp.subtotal,
        "discount": exp.discount,
        "vat_amount": exp.vat_amount,
        "total_cost": exp.total_cost,
        "cash_received": exp.cash_received,
        "change_returned": exp.change_returned,
        "image_hash": exp.image_hash,
        "payment_method": exp.payment_method,
        "receipt_type": exp.receipt_type,
        "business_domain": exp.business_domain,
        "note": exp.note,
        "ocr_engine_used": exp.ocr_engine_used,
        "pipeline_mode": exp.pipeline_mode,
        "is_valid": bool(exp.is_valid),
        "needs_human_review": bool(exp.needs_human_review),
        "hitl_status": exp.hitl_status,
        "items": [
            {
                "id": it.id,
                "item_name": it.item_name,
                "quantity": float(it.quantity) if it.quantity is not None else 1.0,
                "original_price": it.original_price,
                "unit_price": it.unit_price,
                "total_price": it.total_price,
            }
            for it in (exp.items or [])
        ],
        "created_at": exp.created_at.isoformat() if exp.created_at else None,
    }


def _evaluate_budget_alerts(db: Session, user_id: int, month_key: str) -> List[Dict[str, Any]]:
    """Kiểm tra mức sử dụng ngân sách tháng của User và trả về danh sách cảnh báo."""
    start_d, end_d = _month_bounds(month_key)
    budgets = (
        db.execute(
            select(Budget)
            .options(selectinload(Budget.category))
            .where(Budget.user_id == user_id, Budget.month_key == month_key)
        )
        .scalars()
        .all()
    )
    alerts: List[Dict[str, Any]] = []
    for b in budgets:
        conds = [
            Expense.user_id == user_id,
            Expense.expense_date >= start_d,
            Expense.expense_date < end_d,
            Expense.hitl_status != "rejected",
        ]
        if b.category_id is not None:
            conds.append(Expense.category_id == b.category_id)

        spent = int(db.execute(select(func.coalesce(func.sum(Expense.total_cost), 0)).where(*conds)).scalar_one() or 0)
        pct = round((spent / max(1, b.limit_amount)) * 100.0, 1)
        status_lvl = "exceeded" if spent > b.limit_amount else ("warning" if pct >= b.alert_threshold_pct else "ok")
        alerts.append(
            {
                "budget_id": b.id,
                "month_key": b.month_key,
                "category_code": b.category.code if b.category else "ALL",
                "category_name": b.category.name if b.category else "Tổng ngân sách tháng",
                "limit_amount": b.limit_amount,
                "spent_amount": spent,
                "remaining_amount": b.limit_amount - spent,
                "usage_pct": pct,
                "alert_threshold_pct": b.alert_threshold_pct,
                "status": status_lvl,
            }
        )
    return alerts


@router.get("/categories")
def list_categories(db: Session = Depends(get_db)) -> List[Dict[str, Any]]:
    cats = db.execute(select(Category).order_by(Category.id.asc())).scalars().all()
    return [{"id": c.id, "code": c.code, "name": c.name, "color_hex": c.color_hex} for c in cats]


@router.post("/expenses", status_code=status.HTTP_201_CREATED)
def create_expense(
    req: ExpenseCreateRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    normalized_hash = (req.image_hash or "").strip().lower() or None
    if normalized_hash and not req.allow_duplicate:
        existing_dup = db.execute(
            select(Expense.id)
            .where(Expense.user_id == current_user.id, Expense.image_hash == normalized_hash)
            .limit(1)
        ).scalar_one_or_none()
        if existing_dup is not None:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Hóa đơn này đã được lưu trước đó (mã #{existing_dup}).",
            )

    cat_code = (req.category_code or map_domain_to_category_code(req.business_domain)).strip().lower()
    cat = db.execute(select(Category).where(Category.code == cat_code)).scalar_one_or_none()
    if cat is None:
        cat = db.execute(select(Category).where(Category.code == "other")).scalar_one_or_none()

    exp_date = _parse_expense_date(req.expense_date, req.receipt_timestamp_raw)
    hitl_status = "pending_review" if req.needs_human_review else "approved"

    exp = Expense(
        user_id=current_user.id,
        category_id=cat.id if cat else None,
        seller_name=req.seller_name,
        seller_address=req.seller_address,
        seller_phone=req.seller_phone,
        tax_id=req.tax_id,
        invoice_number=req.invoice_number,
        expense_date=exp_date,
        receipt_timestamp_raw=req.receipt_timestamp_raw,
        subtotal=req.subtotal,
        discount=req.discount,
        vat_amount=req.vat_amount,
        total_cost=req.total_cost,
        cash_received=req.cash_received,
        change_returned=req.change_returned,
        image_hash=normalized_hash,
        payment_method=req.payment_method,
        receipt_type=req.receipt_type,
        business_domain=req.business_domain,
        note=req.note,
        ocr_engine_used=req.ocr_engine_used,
        pipeline_mode=req.pipeline_mode,
        is_valid=req.is_valid,
        needs_human_review=req.needs_human_review,
        hitl_status=hitl_status,
        raw_ocr_text=req.raw_ocr_text,
        agentic_trace_json=json.dumps(req.agentic_trace, ensure_ascii=False) if req.agentic_trace else None,
    )
    for it in req.items:
        exp.items.append(
            ExpenseItem(
                item_name=it.item_name.strip(),
                quantity=it.quantity,
                original_price=it.original_price,
                unit_price=it.unit_price,
                total_price=it.total_price,
            )
        )

    try:
        db.add(exp)
        db.commit()
        db.refresh(exp)
    except Exception as exc:
        db.rollback()
        logger.exception("Lỗi lưu hóa đơn vào SQL Server: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Không thể lưu hóa đơn vào cơ sở dữ liệu SQL Server.",
        ) from exc

    loaded = db.execute(
        select(Expense)
        .options(selectinload(Expense.items), selectinload(Expense.category), selectinload(Expense.owner))
        .where(Expense.id == exp.id)
    ).scalar_one()

    month_key = exp_date.strftime("%Y-%m")
    budget_alerts = _evaluate_budget_alerts(db, current_user.id, month_key)
    return {
        "success": True,
        "expense": _serialize_expense(loaded),
        "budget_alerts": [a for a in budget_alerts if a["status"] in ("warning", "exceeded")],
    }


@router.get("/expenses")
def list_expenses(
    month: Optional[str] = Query(default=None, pattern=r"^\d{4}-\d{2}$"),
    category_code: Optional[str] = None,
    search: Optional[str] = None,
    hitl_status: Optional[str] = None,
    limit: int = Query(default=100, ge=1, le=500),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    stmt = (
        select(Expense)
        .options(selectinload(Expense.items), selectinload(Expense.category), selectinload(Expense.owner))
        .where(Expense.user_id == current_user.id)
    )
    if month:
        start_d, end_d = _month_bounds(month)
        stmt = stmt.where(and_(Expense.expense_date >= start_d, Expense.expense_date < end_d))
    if category_code:
        cat = db.execute(select(Category).where(Category.code == category_code.strip().lower())).scalar_one_or_none()
        if cat:
            stmt = stmt.where(Expense.category_id == cat.id)
    if hitl_status:
        stmt = stmt.where(Expense.hitl_status == hitl_status.strip().lower())
    if search:
        kw = f"%{search.strip()}%"
        stmt = stmt.where(Expense.seller_name.ilike(kw))

    rows = db.execute(stmt.order_by(desc(Expense.expense_date), desc(Expense.id)).limit(limit)).scalars().all()
    return {"total": len(rows), "expenses": [_serialize_expense(r) for r in rows]}


@router.put("/expenses/{expense_id}")
def update_expense(
    expense_id: int,
    req: ExpenseUpdateRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    exp = db.execute(
        select(Expense)
        .options(selectinload(Expense.items), selectinload(Expense.category), selectinload(Expense.owner))
        .where(Expense.id == expense_id)
    ).scalar_one_or_none()
    if exp is None:
        raise HTTPException(status_code=404, detail="Không tìm thấy khoản chi tiêu.")
    if exp.user_id != current_user.id and current_user.role != "admin":
        raise HTTPException(status_code=403, detail="Bạn không có quyền chỉnh sửa hóa đơn của người dùng khác.")

    if req.seller_name is not None:
        exp.seller_name = req.seller_name
    if req.seller_address is not None:
        exp.seller_address = req.seller_address
    if req.expense_date is not None:
        exp.expense_date = _parse_expense_date(req.expense_date)
    if req.category_code is not None:
        cat = db.execute(select(Category).where(Category.code == req.category_code.strip().lower())).scalar_one_or_none()
        if cat:
            exp.category_id = cat.id
    if req.subtotal is not None:
        exp.subtotal = req.subtotal
    if req.discount is not None:
        exp.discount = req.discount
    if req.vat_amount is not None:
        exp.vat_amount = req.vat_amount
    if req.total_cost is not None:
        exp.total_cost = req.total_cost
    if req.cash_received is not None:
        exp.cash_received = req.cash_received
    if req.change_returned is not None:
        exp.change_returned = req.change_returned
    if req.payment_method is not None:
        exp.payment_method = req.payment_method
    if req.note is not None:
        exp.note = req.note
    if req.items is not None:
        exp.items.clear()
        for it in req.items:
            exp.items.append(
                ExpenseItem(
                    item_name=it.item_name.strip(),
                    quantity=it.quantity,
                    original_price=it.original_price,
                    unit_price=it.unit_price,
                    total_price=it.total_price,
                )
            )

    db.commit()
    db.refresh(exp)
    return {"success": True, "expense": _serialize_expense(exp)}


@router.delete("/expenses/{expense_id}")
def delete_expense(
    expense_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    exp = db.execute(select(Expense).where(Expense.id == expense_id)).scalar_one_or_none()
    if exp is None:
        raise HTTPException(status_code=404, detail="Không tìm thấy khoản chi tiêu.")
    if exp.user_id != current_user.id and current_user.role != "admin":
        raise HTTPException(status_code=403, detail="Bạn không có quyền xóa hóa đơn của người dùng khác.")

    db.delete(exp)
    db.commit()
    return {"success": True, "deleted_id": expense_id}


@router.get("/expenses/summary")
def get_expense_summary(
    month: Optional[str] = Query(default=None, pattern=r"^\d{4}-\d{2}$"),
    all_time: bool = Query(default=False),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    month_key = month or date.today().strftime("%Y-%m")
    stmt = (
        select(Expense)
        .options(selectinload(Expense.category))
        .where(
            Expense.user_id == current_user.id,
            Expense.hitl_status != "rejected",
        )
    )
    if not all_time or month is not None:
        start_d, end_d = _month_bounds(month_key)
        stmt = stmt.where(Expense.expense_date >= start_d, Expense.expense_date < end_d)

    exps = db.execute(stmt).scalars().all()

    total_spent = sum(e.total_cost for e in exps)
    by_cat: Dict[str, Dict[str, Any]] = {}
    by_day: Dict[str, int] = {}

    for e in exps:
        code = e.category.code if e.category else "other"
        if code not in by_cat:
            by_cat[code] = {
                "category_code": code,
                "category_name": e.category.name if e.category else "Chi tiêu khác",
                "color_hex": e.category.color_hex if e.category else "#64748b",
                "amount": 0,
                "count": 0,
            }
        by_cat[code]["amount"] += e.total_cost
        by_cat[code]["count"] += 1

        d_key = e.expense_date.isoformat()
        by_day[d_key] = by_day.get(d_key, 0) + e.total_cost

    budgets = _evaluate_budget_alerts(db, current_user.id, month_key)
    return {
        "month_key": month_key,
        "total_spent": total_spent,
        "receipt_count": len(exps),
        "pending_hitl_count": sum(1 for e in exps if e.hitl_status == "pending_review"),
        "by_category": sorted(by_cat.values(), key=lambda x: x["amount"], reverse=True),
        "by_day": [{"date": k, "amount": by_day[k]} for k in sorted(by_day.keys())],
        "budgets": budgets,
    }


@router.get("/budgets")
def list_budgets(
    month: Optional[str] = Query(default=None, pattern=r"^\d{4}-\d{2}$"),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    month_key = month or date.today().strftime("%Y-%m")
    return {"month_key": month_key, "budgets": _evaluate_budget_alerts(db, current_user.id, month_key)}


@router.post("/budgets")
def upsert_budget(
    req: BudgetUpsertRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    cat_id: Optional[int] = None
    if req.category_code and req.category_code.upper() != "ALL":
        cat = db.execute(select(Category).where(Category.code == req.category_code.strip().lower())).scalar_one_or_none()
        if cat is None:
            raise HTTPException(status_code=404, detail=f"Không tìm thấy danh mục: {req.category_code}")
        cat_id = cat.id

    existing = db.execute(
        select(Budget).where(
            Budget.user_id == current_user.id,
            Budget.month_key == req.month_key,
            Budget.category_id.is_(None) if cat_id is None else Budget.category_id == cat_id,
        )
    ).scalar_one_or_none()

    if existing:
        existing.limit_amount = req.limit_amount
        existing.alert_threshold_pct = req.alert_threshold_pct
    else:
        db.add(
            Budget(
                user_id=current_user.id,
                category_id=cat_id,
                month_key=req.month_key,
                limit_amount=req.limit_amount,
                alert_threshold_pct=req.alert_threshold_pct,
            )
        )
    db.commit()
    return {"success": True, "budgets": _evaluate_budget_alerts(db, current_user.id, req.month_key)}


@router.get("/expenses/export/excel")
def export_monthly_expenses_excel(
    month: Optional[str] = Query(default=None, pattern=r"^\d{4}-\d{2}$"),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Xuất toàn bộ sổ chi tiêu tháng của User ra tệp Excel (.xlsx)."""
    import openpyxl
    from openpyxl.styles import Alignment, Font, PatternFill

    month_key = month or date.today().strftime("%Y-%m")
    start_d, end_d = _month_bounds(month_key)
    rows = (
        db.execute(
            select(Expense)
            .options(selectinload(Expense.category))
            .where(
                Expense.user_id == current_user.id,
                Expense.expense_date >= start_d,
                Expense.expense_date < end_d,
            )
            .order_by(Expense.expense_date.asc(), Expense.id.asc())
        )
        .scalars()
        .all()
    )

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = f"ChiTieu_{month_key}"

    headers = ["STT", "Ngày", "Cửa hàng / Nhà cung cấp", "Danh mục", "Tổng tiền (VNĐ)", "Thanh toán", "Trạng thái", "Ghi chú"]
    ws.append(headers)
    header_fill = PatternFill("solid", fgColor="1E3A8A")
    header_font = Font(bold=True, color="FFFFFF")
    for col_idx in range(1, len(headers) + 1):
        c = ws.cell(row=1, column=col_idx)
        c.fill = header_fill
        c.font = header_font
        c.alignment = Alignment(horizontal="center")

    for idx, r in enumerate(rows, start=1):
        ws.append([
            idx,
            r.expense_date.isoformat(),
            r.seller_name or "Không rõ",
            r.category.name if r.category else "Chi tiêu khác",
            r.total_cost,
            r.payment_method or "",
            r.hitl_status,
            r.note or "",
        ])

    ws.append(["", "", "TỔNG CỘNG THÁNG", "", sum(r.total_cost for r in rows), "", "", ""])
    ws.cell(row=ws.max_row, column=3).font = Font(bold=True)
    ws.cell(row=ws.max_row, column=5).font = Font(bold=True)

    buf = io.BytesIO()
    wb.save(buf)
    buf.seek(0)
    filename = f"SoChiTieu_{current_user.username}_{month_key}.xlsx"
    return StreamingResponse(
        buf,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )
