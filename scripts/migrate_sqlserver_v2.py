"""Script chạy migration idempotent v2 lên Microsoft SQL Server (VietReceiptExpenseDB).

Bổ sung các cột mới mà không làm mất dữ liệu hiện có:
- dbo.expenses.cash_received (BIGINT NULL)
- dbo.expenses.change_returned (BIGINT NULL)
- dbo.expenses.image_hash (NVARCHAR(64) NULL) + index IX_expenses_user_image_hash
- dbo.expense_items.original_price (BIGINT NULL)
"""

from __future__ import annotations

import sys
from pathlib import Path

from sqlalchemy import text

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import receipt_extraction.config  # noqa: F401
from receipt_extraction.db.database import get_engine
from receipt_extraction.logging_config import get_logger, setup_logging

setup_logging()
logger = get_logger("migrate_sqlserver_v2")

MIGRATION_STATEMENTS = [
    (
        "expenses.cash_received",
        "IF COL_LENGTH(N'dbo.expenses', N'cash_received') IS NULL "
        "ALTER TABLE dbo.expenses ADD cash_received BIGINT NULL;",
    ),
    (
        "expenses.change_returned",
        "IF COL_LENGTH(N'dbo.expenses', N'change_returned') IS NULL "
        "ALTER TABLE dbo.expenses ADD change_returned BIGINT NULL;",
    ),
    (
        "expenses.image_hash",
        "IF COL_LENGTH(N'dbo.expenses', N'image_hash') IS NULL "
        "ALTER TABLE dbo.expenses ADD image_hash NVARCHAR(64) NULL;",
    ),
    (
        "IX_expenses_user_image_hash",
        "IF NOT EXISTS (SELECT 1 FROM sys.indexes WHERE name = N'IX_expenses_user_image_hash' "
        "AND object_id = OBJECT_ID(N'dbo.expenses')) "
        "CREATE INDEX IX_expenses_user_image_hash ON dbo.expenses(user_id, image_hash);",
    ),
    (
        "expense_items.original_price",
        "IF COL_LENGTH(N'dbo.expense_items', N'original_price') IS NULL "
        "ALTER TABLE dbo.expense_items ADD original_price BIGINT NULL;",
    ),
]


def run_migration() -> None:
    engine = get_engine()
    with engine.begin() as conn:
        for label, stmt in MIGRATION_STATEMENTS:
            conn.execute(text(stmt))
            logger.info("Đã áp dụng migration (idempotent): %s", label)

        # Kiểm chứng cột thực sự tồn tại trên SQL Server
        cols = conn.execute(
            text(
                "SELECT TABLE_NAME, COLUMN_NAME, DATA_TYPE "
                "FROM INFORMATION_SCHEMA.COLUMNS "
                "WHERE (TABLE_NAME = 'expenses' AND COLUMN_NAME IN ('cash_received', 'change_returned', 'image_hash')) "
                "   OR (TABLE_NAME = 'expense_items' AND COLUMN_NAME = 'original_price') "
                "ORDER BY TABLE_NAME, COLUMN_NAME"
            )
        ).fetchall()
        logger.info("Xác nhận schema SQL Server sau migration (%d cột): %s", len(cols), cols)
        if len(cols) != 4:
            raise RuntimeError(f"Migration chưa đủ 4 cột mong đợi, hiện có: {cols}")


if __name__ == "__main__":
    run_migration()
    print("[OK] Migration SQL Server v2 hoàn tất thành công (idempotent).")
