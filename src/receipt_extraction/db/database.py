"""Kết nối Microsoft SQL Server (SQLAlchemy 2.0 + pyodbc).

Nguyên tắc bắt buộc:
- CẤM TUYỆT ĐỐI sử dụng SQLite (`sqlite://`). Mọi cấu hình SQLite đều bị chặn bằng ValueError.
- Hỗ trợ cả Windows Authentication (`Trusted_Connection=yes`) lẫn SQL Server Authentication (`sa`/user).
- Tự động dò ODBC Driver cài trên máy (ODBC Driver 18 -> 17 -> SQL Server).
"""

from __future__ import annotations

import logging
import os
from typing import Generator, Optional
from urllib.parse import quote_plus

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

logger = logging.getLogger(__name__)


class Base(DeclarativeBase):
    """Lớp cơ sở ORM cho toàn bộ bảng trên Microsoft SQL Server."""


def _detect_sqlserver_odbc_driver() -> str:
    """Ưu tiên chọn ODBC Driver SQL Server mới nhất có trên máy Windows."""
    explicit = os.getenv("SQLSERVER_DRIVER", "").strip()
    if explicit:
        return explicit

    try:
        import pyodbc

        installed = set(pyodbc.drivers())
        for candidate in (
            "ODBC Driver 18 for SQL Server",
            "ODBC Driver 17 for SQL Server",
            "ODBC Driver 13 for SQL Server",
            "SQL Server Native Client 11.0",
            "SQL Server",
        ):
            if candidate in installed:
                return candidate
    except Exception as exc:
        logger.warning("Không thể dò danh sách ODBC Driver SQL Server tự động: %s", exc)
    return "ODBC Driver 17 for SQL Server"


def validate_non_sqlite_url(url: str) -> str:
    """Chặn tuyệt đối SQLite ở mọi cấu hình kết nối CSDL."""
    cleaned = (url or "").strip()
    if not cleaned:
        raise ValueError("DATABASE_URL không được để trống. Vui lòng cấu hình Microsoft SQL Server.")
    if "sqlite" in cleaned.lower():
        raise ValueError(
            "CẤM SỬ DỤNG SQLITE! Hệ thống Quản lý Chi tiêu VietReceipt AI bắt buộc lưu trữ trên Microsoft SQL Server (mssql+pyodbc://...)."
        )
    return cleaned


def build_sqlserver_odbc_conn_str(database: Optional[str] = None) -> str:
    """Tạo chuỗi kết nối ODBC chuẩn cho Microsoft SQL Server từ biến môi trường."""
    host = os.getenv("SQLSERVER_HOST", r"localhost\SQLEXPRESS").strip()
    port = os.getenv("SQLSERVER_PORT", "").strip()
    db_name = (database or os.getenv("SQLSERVER_DATABASE", "VietReceiptExpenseDB")).strip()
    driver = _detect_sqlserver_odbc_driver()
    trusted = os.getenv("SQLSERVER_TRUSTED_CONNECTION", "yes").strip().lower() in ("1", "true", "yes", "on")
    trust_cert = os.getenv("SQLSERVER_TRUST_CERT", "yes").strip().lower() in ("1", "true", "yes", "on")

    server_spec = f"{host},{port}" if port else host
    parts = [
        f"DRIVER={{{driver}}}",
        f"SERVER={server_spec}",
        f"DATABASE={db_name}",
    ]
    if trusted:
        parts.append("Trusted_Connection=yes")
    else:
        user = os.getenv("SQLSERVER_USER", "sa").strip()
        password = os.getenv("SQLSERVER_PASSWORD", "").strip()
        parts.append(f"UID={user}")
        parts.append(f"PWD={password}")

    if "ODBC Driver 18" in driver or "ODBC Driver 17" in driver:
        parts.append("Encrypt=yes")
        if trust_cert:
            parts.append("TrustServerCertificate=yes")

    return ";".join(parts)


def build_sqlserver_url(database: Optional[str] = None) -> str:
    """Tạo SQLAlchemy URL chuẩn `mssql+pyodbc:///?odbc_connect=...`."""
    explicit_url = os.getenv("DATABASE_URL", "").strip()
    if explicit_url and database is None:
        return validate_non_sqlite_url(explicit_url)

    odbc_str = build_sqlserver_odbc_conn_str(database=database)
    url = f"mssql+pyodbc:///?odbc_connect={quote_plus(odbc_str)}"
    return validate_non_sqlite_url(url)


_ENGINE: Optional[Engine] = None
_SESSION_FACTORY: Optional[sessionmaker[Session]] = None


def get_engine(force_reload: bool = False) -> Engine:
    """Khởi tạo hoặc trả về SQLAlchemy Engine đang kết nối Microsoft SQL Server."""
    global _ENGINE, _SESSION_FACTORY
    if _ENGINE is not None and not force_reload:
        return _ENGINE

    url = build_sqlserver_url()
    _ENGINE = create_engine(
        url,
        pool_pre_ping=True,
        pool_size=10,
        max_overflow=20,
        future=True,
    )
    _SESSION_FACTORY = sessionmaker(bind=_ENGINE, autoflush=False, autocommit=False, expire_on_commit=False)
    return _ENGINE


def get_session_factory(force_reload: bool = False) -> sessionmaker[Session]:
    """Trả về Session factory kết nối SQL Server."""
    global _SESSION_FACTORY
    if _SESSION_FACTORY is None or force_reload:
        get_engine(force_reload=force_reload)
    assert _SESSION_FACTORY is not None
    return _SESSION_FACTORY


def ensure_sqlserver_database_exists() -> None:
    """Tự động tạo Database trên Microsoft SQL Server nếu chưa tồn tại (kết nối qua `master`)."""
    db_name = os.getenv("SQLSERVER_DATABASE", "VietReceiptExpenseDB").strip()
    if not db_name or any(ch in db_name for ch in ("'", ";", "[", "]", "--")):
        raise ValueError(f"Tên cơ sở dữ liệu SQL Server không hợp lệ: {db_name!r}")

    master_url = build_sqlserver_url(database="master")
    master_engine = create_engine(master_url, isolation_level="AUTOCOMMIT", future=True)
    try:
        with master_engine.connect() as conn:
            conn.execute(
                text(
                    f"IF DB_ID(N'{db_name}') IS NULL BEGIN CREATE DATABASE [{db_name}]; END"
                )
            )
    finally:
        master_engine.dispose()


def init_db(auto_create_database: bool = True) -> None:
    """Khởi tạo toàn bộ bảng trên Microsoft SQL Server và nạp dữ liệu hạt giống mặc định."""
    from receipt_extraction.db import models  # noqa: F401
    from receipt_extraction.db.seed import seed_default_data

    if auto_create_database and not os.getenv("DATABASE_URL", "").strip():
        ensure_sqlserver_database_exists()

    engine = get_engine()
    Base.metadata.create_all(bind=engine)

    SessionLocal = get_session_factory()
    with SessionLocal() as db:
        seed_default_data(db)


def get_db() -> Generator[Session, None, None]:
    """FastAPI Dependency cấp phát phiên làm việc SQL Server cho từng request."""
    SessionLocal = get_session_factory()
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
