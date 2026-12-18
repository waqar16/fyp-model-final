"""Environment-driven settings for the Find 2 Gether FastAPI backend."""

from __future__ import annotations

import os
from pathlib import Path

from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"


class AppSettings(BaseModel):
    """Runtime configuration (override via environment variables)."""

    app_name: str = "Find 2 Gether API"
    database_url: str = Field(
        default_factory=lambda: os.getenv(
            "DATABASE_URL",
            f"sqlite:///{(DATA_DIR / 'find2gether.db').as_posix()}",
        )
    )
    jwt_secret: str = Field(
        default_factory=lambda: os.getenv(
            "JWT_SECRET",
            "dev-change-this-secret-in-production-find2gether-2026",
        )
    )
    jwt_algorithm: str = "HS256"
    jwt_expire_minutes: int = Field(
        default_factory=lambda: int(os.getenv("JWT_EXPIRE_MINUTES", str(60 * 24 * 7)))
    )
    cors_origins: list[str] = Field(
        default_factory=lambda: [
            origin.strip()
            for origin in os.getenv(
                "CORS_ORIGINS",
                "http://localhost:3000,http://127.0.0.1:3000,http://localhost:5173,http://127.0.0.1:5173",
            ).split(",")
            if origin.strip()
        ]
    )
    upload_dir: Path = Field(
        default_factory=lambda: Path(os.getenv("UPLOAD_DIR", str(DATA_DIR / "uploads")))
    )
    max_upload_bytes: int = 5 * 1024 * 1024  # 5 MB
    public_base_url: str = Field(
        default_factory=lambda: os.getenv("PUBLIC_BASE_URL", "").rstrip("/")
    )
    ai_min_similarity: float = Field(
        default_factory=lambda: float(os.getenv("AI_MIN_SIMILARITY", "0.30"))
    )
    ai_max_matches: int = Field(
        default_factory=lambda: int(os.getenv("AI_MAX_MATCHES", "4"))
    )


def get_app_settings() -> AppSettings:
    """Build settings from current environment."""
    return AppSettings()
