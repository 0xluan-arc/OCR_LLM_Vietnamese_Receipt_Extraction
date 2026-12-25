"""Script kiểm tra kết nối Microsoft SQL Server, khởi tạo 6 bảng 3NF và nạp dữ liệu mẫu (Admin + 7 danh mục).

Cách chạy:
    .\\.venv\\Scripts\\python.exe scripts\\init_sqlserver_db.py
"""

from __future__ import annotations

import sys
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

load_dotenv(PROJECT_ROOT / ".env")

from receipt_extraction.db.database import build_sqlserver_url, init_db


def main() -> None:
    url = build_sqlserver_url()
    print(f"[SQLServer] Đang khởi tạo cơ sở dữ liệu với URL: {url.split('PWD=')[0]}...")
    init_db(auto_create_database=True)
    print("[SQLServer] KHỞI TẠO THÀNH CÔNG!")
    print("  - Database: VietReceiptExpenseDB (6 bảng: users, categories, expenses, expense_items, budgets, audit_logs)")
    print("  - Tài khoản Admin: khởi tạo từ biến môi trường DEFAULT_ADMIN_USERNAME và ADMIN_SEED_PASSWORD trong file .env")


if __name__ == "__main__":
    main()
