"""Database persistence layer for HireGuard (SQLite default, MySQL-compatible)."""

from __future__ import annotations

import json
import os
import sqlite3
import tempfile
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from config import IS_VERCEL, Config

SQLITE_SCHEMA = """
CREATE TABLE IF NOT EXISTS job_analyses (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    title TEXT NOT NULL,
    company_name TEXT NOT NULL,
    location TEXT NOT NULL,
    salary TEXT DEFAULT '',
    company_website TEXT DEFAULT '',
    employment_type TEXT DEFAULT 'Not specified',
    description TEXT NOT NULL,
    prediction TEXT NOT NULL,
    confidence REAL NOT NULL,
    fraud_probability REAL NOT NULL,
    indicators_json TEXT NOT NULL,
    trust_signals_json TEXT NOT NULL,
    explanation TEXT NOT NULL,
    analysis_mode TEXT NOT NULL,
    model_name TEXT DEFAULT '',
    created_at TEXT NOT NULL
);
"""

MYSQL_SCHEMA = """
CREATE TABLE IF NOT EXISTS job_analyses (
    id INT AUTO_INCREMENT PRIMARY KEY,
    title VARCHAR(255) NOT NULL,
    company_name VARCHAR(255) NOT NULL,
    location VARCHAR(255) NOT NULL,
    salary VARCHAR(120) DEFAULT '',
    company_website VARCHAR(255) DEFAULT '',
    employment_type VARCHAR(60) DEFAULT 'Not specified',
    description TEXT NOT NULL,
    prediction VARCHAR(50) NOT NULL,
    confidence DOUBLE NOT NULL,
    fraud_probability DOUBLE NOT NULL,
    indicators_json TEXT NOT NULL,
    trust_signals_json TEXT NOT NULL,
    explanation TEXT NOT NULL,
    analysis_mode VARCHAR(40) NOT NULL,
    model_name VARCHAR(80) DEFAULT '',
    created_at VARCHAR(40) NOT NULL
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
"""


class DatabaseManager:
    """Unified database manager for SQLite and MySQL backends."""

    def __init__(self, engine: str | None = None, sqlite_path: str | Path | None = None):
        self.engine = (engine or Config.DB_ENGINE).lower()
        if sqlite_path is not None:
            self.sqlite_path = Path(sqlite_path)
        else:
            self.sqlite_path = Path(Config.SQLITE_DB_PATH)
        self.mysql_config = Config.MYSQL_CONFIG
        self._initialized = False

    def _resolve_writable_sqlite_path(self) -> Path:
        """Return configured SQLite path, falling back to temp dir on read-only filesystems."""
        fallback = Path(tempfile.gettempdir()) / "hireguard.db"
        if IS_VERCEL and self.sqlite_path != fallback:
            # On Vercel /var/task is read-only; prefer /tmp unless caller passed an explicit temp path.
            try:
                tmp_root = Path(tempfile.gettempdir()).resolve()
                if tmp_root not in self.sqlite_path.resolve().parents:
                    return fallback
            except OSError:
                return fallback

        try:
            self.sqlite_path.parent.mkdir(parents=True, exist_ok=True)
            if not os.access(self.sqlite_path.parent, os.W_OK):
                return fallback
            if self.sqlite_path.exists() and not os.access(self.sqlite_path, os.W_OK):
                return fallback
            return self.sqlite_path
        except OSError:
            return fallback

    @contextmanager
    def connection(self) -> Iterator[Any]:
        if self.engine == "mysql":
            try:
                import pymysql
                from pymysql.cursors import DictCursor
            except ImportError as exc:
                raise RuntimeError(
                    "PyMySQL is required when DB_ENGINE=mysql. Install it via pip."
                ) from exc

            conn = pymysql.connect(
                host=str(self.mysql_config["host"]),
                port=int(self.mysql_config["port"]),
                user=str(self.mysql_config["user"]),
                password=str(self.mysql_config["password"]),
                database=str(self.mysql_config["database"]),
                charset="utf8mb4",
                cursorclass=DictCursor,
                autocommit=False,
            )
            try:
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()
        else:
            db_path = self._resolve_writable_sqlite_path()
            conn = sqlite3.connect(str(db_path))
            conn.row_factory = sqlite3.Row
            try:
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

    def _adapt_query(self, query: str) -> str:
        return query.replace("?", "%s") if self.engine == "mysql" else query

    def init_db(self) -> None:
        """Create required tables if they do not exist."""
        schema = MYSQL_SCHEMA if self.engine == "mysql" else SQLITE_SCHEMA
        with self.connection() as conn:
            cursor = conn.cursor()
            cursor.execute(schema)
        self._initialized = True

    def _ensure_initialized(self) -> None:
        if not self._initialized:
            self.init_db()

    def save_analysis(self, record: dict[str, Any]) -> int:
        """Persist a job analysis record and return its generated row ID."""
        self._ensure_initialized()
        now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        sql = self._adapt_query(
            """
            INSERT INTO job_analyses (
                title, company_name, location, salary, company_website,
                employment_type, description, prediction, confidence,
                fraud_probability, indicators_json, trust_signals_json,
                explanation, analysis_mode, model_name, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """
        )
        params = (
            record["title"],
            record["company_name"],
            record["location"],
            record.get("salary", ""),
            record.get("company_website", ""),
            record.get("employment_type", "Not specified"),
            record["description"],
            record["prediction"],
            float(record["confidence"]),
            float(record["fraud_probability"]),
            json.dumps(record.get("indicators", [])),
            json.dumps(record.get("trust_signals", [])),
            record["explanation"],
            record["analysis_mode"],
            record.get("model_name", ""),
            now_iso,
        )
        with self.connection() as conn:
            cursor = conn.cursor()
            cursor.execute(sql, params)
            return int(cursor.lastrowid)

    @staticmethod
    def _deserialize_row(row: Any) -> dict[str, Any]:
        item = dict(row)
        try:
            item["indicators"] = json.loads(item.get("indicators_json") or "[]")
        except json.JSONDecodeError:
            item["indicators"] = []
        try:
            item["trust_signals"] = json.loads(item.get("trust_signals_json") or "[]")
        except json.JSONDecodeError:
            item["trust_signals"] = []
        return item

    def get_analysis_by_id(self, analysis_id: int) -> dict[str, Any] | None:
        """Fetch one saved job analysis by its primary key."""
        self._ensure_initialized()
        sql = self._adapt_query("SELECT * FROM job_analyses WHERE id = ?")
        with self.connection() as conn:
            cursor = conn.cursor()
            cursor.execute(sql, (analysis_id,))
            row = cursor.fetchone()
            return self._deserialize_row(row) if row else None

    def get_recent_analyses(self, limit: int = 20) -> list[dict[str, Any]]:
        """Fetch most recent job analyses ordered newest first."""
        self._ensure_initialized()
        sql = self._adapt_query(
            "SELECT * FROM job_analyses ORDER BY id DESC LIMIT ?"
        )
        with self.connection() as conn:
            cursor = conn.cursor()
            cursor.execute(sql, (int(limit),))
            rows = cursor.fetchall()
            return [self._deserialize_row(row) for row in rows]

    def get_dashboard_stats(self) -> dict[str, Any]:
        """Compute aggregate counts for the dashboard."""
        self._ensure_initialized()
        sql = """
        SELECT
            COUNT(*) AS total_analyzed,
            SUM(CASE WHEN prediction = 'Genuine' THEN 1 ELSE 0 END) AS genuine_count,
            SUM(CASE WHEN prediction = 'Potentially Fraudulent' THEN 1 ELSE 0 END) AS fraudulent_count,
            AVG(confidence) AS avg_confidence
        FROM job_analyses
        """
        with self.connection() as conn:
            cursor = conn.cursor()
            cursor.execute(sql)
            row = cursor.fetchone()
            row_dict = dict(row) if row else {}
            total = int(row_dict.get("total_analyzed") or 0)
            genuine = int(row_dict.get("genuine_count") or 0)
            fraudulent = int(row_dict.get("fraudulent_count") or 0)
            avg_conf = float(row_dict.get("avg_confidence") or 0.0)
            return {
                "total_analyzed": total,
                "genuine_count": genuine,
                "fraudulent_count": fraudulent,
                "avg_confidence": round(avg_conf, 1),
            }
