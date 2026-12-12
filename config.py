"""Central configuration for the HireGuard application."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

IS_VERCEL: bool = bool(os.getenv("VERCEL") or os.getenv("VERCEL_ENV") or os.getenv("NOW_REGION"))


def _default_sqlite_path() -> Path:
    if IS_VERCEL:
        return Path(tempfile.gettempdir()) / "hireguard.db"
    return BASE_DIR / "database/hireguard.db"


class Config:
    """Application settings with SQLite default and MySQL compatibility."""

    SECRET_KEY: str = os.getenv("SECRET_KEY", "hireguard-dev-secret-key-change-in-production")
    DEBUG: bool = os.getenv("FLASK_DEBUG", "False").lower() in ("1", "true", "yes")
    HOST: str = os.getenv("HOST", "127.0.0.1")
    PORT: int = int(os.getenv("PORT", "5000"))

    # Database settings: 'sqlite' (default) or 'mysql'
    DB_ENGINE: str = os.getenv("DB_ENGINE", "sqlite").strip().lower()
    _sqlite_raw: str | None = os.getenv("SQLITE_DB_PATH")
    SQLITE_DB_PATH: Path = (
        (Path(_sqlite_raw) if Path(_sqlite_raw).is_absolute() else BASE_DIR / _sqlite_raw)
        if _sqlite_raw
        else _default_sqlite_path()
    )

    MYSQL_CONFIG: dict[str, str | int] = {
        "host": os.getenv("MYSQL_HOST", "127.0.0.1"),
        "port": int(os.getenv("MYSQL_PORT", "3306")),
        "user": os.getenv("MYSQL_USER", "root"),
        "password": os.getenv("MYSQL_PASSWORD", ""),
        "database": os.getenv("MYSQL_DATABASE", "hireguard_db"),
    }

    _model_dir_raw: str = os.getenv("MODEL_DIR", "models")
    MODEL_DIR: Path = (
        Path(_model_dir_raw) if Path(_model_dir_raw).is_absolute() else BASE_DIR / _model_dir_raw
    )

    _dataset_raw: str = os.getenv("DATASET_PATH", "dataset/fake_job_postings.csv")
    DATASET_PATH: Path = (
        Path(_dataset_raw) if Path(_dataset_raw).is_absolute() else BASE_DIR / _dataset_raw
    )

    MODEL_PATH: Path = MODEL_DIR / "best_model.joblib"
    VECTORIZER_PATH: Path = MODEL_DIR / "tfidf_vectorizer.joblib"
    METRICS_PATH: Path = MODEL_DIR / "model_metrics.json"
