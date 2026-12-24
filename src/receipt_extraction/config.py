"""Module quản lý cấu hình tập trung cho toàn bộ hệ thống bằng pydantic-settings."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

logger = logging.getLogger(__name__)

# Xác định ROOT của dự án
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
ENV_FILE_PATH = PROJECT_ROOT / ".env"


class EnvSettings(BaseSettings):
    """Nạp biến môi trường chuẩn hóa từ file .env và os.environ qua pydantic-settings."""

    model_config = SettingsConfigDict(
        env_file=str(ENV_FILE_PATH) if ENV_FILE_PATH.is_file() else None,
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    app_env: str = Field(default="development", alias="APP_ENV")
    debug: bool = Field(default=True, alias="DEBUG")

    # Ảnh đầu vào
    max_image_size_mb: float = Field(default=15.0, alias="MAX_IMAGE_SIZE_MB")
    min_image_width: int = Field(default=200, alias="MIN_IMAGE_WIDTH")
    min_image_height: int = Field(default=200, alias="MIN_IMAGE_HEIGHT")
    blur_threshold: float = Field(default=50.0, alias="BLUR_THRESHOLD")

    # OCR
    ocr_engine: str = Field(default="paddleocr", alias="OCR_ENGINE")
    tesseract_cmd: str = Field(
        default=r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        alias="TESSERACT_CMD",
    )

    # LLM
    llm_provider: str = Field(default="ollama", alias="LLM_PROVIDER")
    llm_model: str = Field(default="qwen2.5:1.5b-instruct", alias="LLM_MODEL")
    llm_api_key: Optional[str] = Field(default=None, alias="LLM_API_KEY")
    llm_base_url: str = Field(default="http://localhost:11434/v1", alias="LLM_BASE_URL")
    llm_timeout_sec: int = Field(default=180, alias="LLM_TIMEOUT_SEC")

    # Agentic VLM
    pipeline_mode: str = Field(default="baseline", alias="PIPELINE_MODE")
    enable_wild_preprocessing: bool = Field(default=False, alias="ENABLE_WILD_PREPROCESSING")
    vlm_backend: str = Field(default="ollama", alias="VLM_BACKEND")
    vlm_model: str = Field(default="qwen2.5vl:3b", alias="VLM_MODEL")
    vlm_base_url: str = Field(default="http://localhost:11434", alias="VLM_BASE_URL")
    vlm_api_key: Optional[str] = Field(default=None, alias="VLM_API_KEY")
    vlm_timeout_sec: int = Field(default=120, alias="VLM_TIMEOUT_SEC")
    vlm_allow_fallback: bool = Field(default=False, alias="VLM_ALLOW_FALLBACK")
    vlm_max_vram_gb: float = Field(default=6.0, alias="VLM_MAX_VRAM_GB")
    agentic_max_retries: int = Field(default=2, alias="AGENTIC_MAX_RETRIES")
    agentic_conf_threshold: float = Field(default=0.65, alias="AGENTIC_CONF_THRESHOLD")
    include_trace_images: bool = Field(default=False, alias="INCLUDE_TRACE_IMAGES")

    # Bảo mật & CORS
    jwt_secret_key: str = Field(default="", alias="JWT_SECRET_KEY")
    jwt_expire_minutes: int = Field(default=720, alias="JWT_EXPIRE_MINUTES")
    admin_seed_password: str = Field(default="", alias="ADMIN_SEED_PASSWORD")
    default_admin_username: str = Field(default="admin", alias="DEFAULT_ADMIN_USERNAME")
    default_admin_email: str = Field(default="admin@vietreceipt.local", alias="DEFAULT_ADMIN_EMAIL")
    cors_origins: str = Field(
        default="http://localhost:8000,http://127.0.0.1:8000",
        alias="CORS_ORIGINS",
    )


def _sync_dotenv_to_os_environ() -> None:
    """Đồng bộ biến từ .env vào os.environ (không ghi đè biến đã tồn tại) để các module đọc os.getenv nhất quán."""
    if not ENV_FILE_PATH.is_file():
        return
    try:
        from dotenv import dotenv_values

        parsed = dotenv_values(ENV_FILE_PATH, encoding="utf-8")
        for key, val in parsed.items():
            if key and val is not None and key not in os.environ:
                os.environ[key] = str(val)
    except ImportError:
        for raw_line in ENV_FILE_PATH.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip().strip("'").strip('"')
            if key and key not in os.environ:
                os.environ[key] = val
    except OSError as exc:
        logger.warning("Không thể đọc file cấu hình %s: %s", ENV_FILE_PATH, exc)


_sync_dotenv_to_os_environ()
_env = EnvSettings()


def get_env_bool(key: str, default: bool = False) -> bool:
    val = os.getenv(key)
    if val is None:
        return default
    return val.strip().lower() in ("1", "true", "yes", "on")


def get_env_int(key: str, default: int) -> int:
    try:
        return int(os.getenv(key, str(default)))
    except ValueError:
        return default


def get_env_float(key: str, default: float) -> float:
    try:
        return float(os.getenv(key, str(default)))
    except ValueError:
        return default


def get_cors_origins() -> List[str]:
    """Trả về danh sách origin hợp lệ cho CORS từ CORS_ORIGINS (cấm wildcard '*')."""
    raw = os.getenv("CORS_ORIGINS", _env.cors_origins)
    origins = [item.strip() for item in raw.split(",") if item.strip() and item.strip() != "*"]
    return origins or ["http://localhost:8000", "http://127.0.0.1:8000"]


@dataclass
class PathSettings:
    """Đường dẫn các thư mục chuẩn trong dự án và kho dữ liệu tập trung."""
    root_dir: Path = PROJECT_ROOT
    data_dir: Path = PROJECT_ROOT / "data"
    raw_data_dir: Path = PROJECT_ROOT / "data" / "raw"
    processed_data_dir: Path = PROJECT_ROOT / "data" / "processed"
    samples_dir: Path = PROJECT_ROOT / "data" / "samples"
    configs_dir: Path = PROJECT_ROOT / "configs"
    experiments_dir: Path = PROJECT_ROOT / "experiments"
    artifacts_dir: Path = PROJECT_ROOT / "artifacts"
    external_data_hub_dir: Path = PROJECT_ROOT / "data"
    mcocr_standard_dir: Path = PROJECT_ROOT / "data" / "01_MC_OCR_2021_Chuan_CuocThi"
    self_captured_300_dir: Path = PROJECT_ROOT / "data" / "02_HoaDon_ThucTe_TuChup_300Anh"
    synthetic_test_10_dir: Path = PROJECT_ROOT / "data" / "03_HoaDon_MoPhong_KiemThu_10Mau"
    splits_and_cms_dir: Path = PROJECT_ROOT / "data" / "04_DuLieu_DaChiaTap_Train_Val_Test"

    def __post_init__(self) -> None:
        if not self.mcocr_standard_dir.is_dir():
            alt_hub = PROJECT_ROOT.parent / "Data_HoaDon_NCKH"
            if alt_hub.is_dir():
                self.external_data_hub_dir = alt_hub
                self.mcocr_standard_dir = alt_hub / "01_MC_OCR_2021_Chuan_CuocThi"
                self.self_captured_300_dir = alt_hub / "02_HoaDon_ThucTe_TuChup_300Anh"
                self.synthetic_test_10_dir = alt_hub / "03_HoaDon_MoPhong_KiemThu_10Mau"
                self.splits_and_cms_dir = alt_hub / "04_DuLieu_DaChiaTap_Train_Val_Test"


@dataclass
class ImageValidationSettings:
    """Ngưỡng kiểm tra tính hợp lệ của ảnh đầu vào."""
    max_size_mb: float = field(default_factory=lambda: _env.max_image_size_mb)
    min_width: int = field(default_factory=lambda: _env.min_image_width)
    min_height: int = field(default_factory=lambda: _env.min_image_height)
    blur_threshold: float = field(default_factory=lambda: _env.blur_threshold)


@dataclass
class OCRSettings:
    """Cấu hình cho OCR engine."""
    engine: str = field(default_factory=lambda: _env.ocr_engine.lower())
    tesseract_cmd: str = field(default_factory=lambda: _env.tesseract_cmd)


@dataclass
class LLMSettings:
    """Cấu hình cho LLM Extractor."""
    provider: str = field(default_factory=lambda: _env.llm_provider.lower())
    model: str = field(default_factory=lambda: _env.llm_model)
    api_key: Optional[str] = field(default_factory=lambda: _env.llm_api_key)
    base_url: str = field(default_factory=lambda: _env.llm_base_url)
    timeout_sec: int = field(default_factory=lambda: _env.llm_timeout_sec)


@dataclass
class AgenticVLMSettings:
    """Cấu hình cho kiến trúc Agentic Self-Correcting Document AI."""
    pipeline_mode: str = field(default_factory=lambda: _env.pipeline_mode.lower())
    enable_wild_preprocessing: bool = field(default_factory=lambda: _env.enable_wild_preprocessing)
    vlm_backend: str = field(default_factory=lambda: _env.vlm_backend.lower())
    vlm_model: str = field(default_factory=lambda: _env.vlm_model)
    vlm_base_url: str = field(default_factory=lambda: _env.vlm_base_url)
    vlm_api_key: Optional[str] = field(default_factory=lambda: _env.vlm_api_key)
    vlm_timeout_sec: int = field(default_factory=lambda: _env.vlm_timeout_sec)
    vlm_allow_fallback: bool = field(default_factory=lambda: _env.vlm_allow_fallback)
    vlm_max_vram_gb: float = field(default_factory=lambda: _env.vlm_max_vram_gb)
    agentic_max_retries: int = field(default_factory=lambda: _env.agentic_max_retries)
    agentic_confidence_threshold: float = field(default_factory=lambda: _env.agentic_conf_threshold)
    include_trace_images: bool = field(default_factory=lambda: _env.include_trace_images)


@dataclass
class SecuritySettings:
    """Cấu hình bảo mật JWT, CORS và seed Admin."""
    jwt_secret_key: str = field(default_factory=lambda: _env.jwt_secret_key)
    jwt_expire_minutes: int = field(default_factory=lambda: _env.jwt_expire_minutes)
    admin_seed_password: str = field(default_factory=lambda: _env.admin_seed_password)
    cors_origins: List[str] = field(default_factory=get_cors_origins)


@dataclass
class AppConfig:
    """Cấu hình tổng thể của ứng dụng."""
    app_env: str = field(default_factory=lambda: _env.app_env)
    debug: bool = field(default_factory=lambda: _env.debug)
    paths: PathSettings = field(default_factory=PathSettings)
    image: ImageValidationSettings = field(default_factory=ImageValidationSettings)
    ocr: OCRSettings = field(default_factory=OCRSettings)
    llm: LLMSettings = field(default_factory=LLMSettings)
    agentic: AgenticVLMSettings = field(default_factory=AgenticVLMSettings)
    security: SecuritySettings = field(default_factory=SecuritySettings)


# Khởi tạo singleton config
config = AppConfig()
