"""Automated test suite for HireGuard routes, ML/demo predictions, DB, and validation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app import create_app
from database.db import DatabaseManager
from utils.predictor import JobPredictor
from utils.validators import validate_job_submission


@pytest.fixture()
def client(tmp_path: Path):
    """Create a Flask test client backed by an isolated temporary SQLite database."""
    db_file = tmp_path / "test_hireguard.db"
    app = create_app(
        {
            "TESTING": True,
            "SQLITE_DB_PATH": str(db_file),
            "DB_ENGINE": "sqlite",
        }
    )
    with app.test_client() as test_client:
        yield test_client


@pytest.fixture()
def demo_client(tmp_path: Path):
    """Create a Flask test client explicitly running in Demo Mode (no joblib artifacts)."""
    db_file = tmp_path / "test_demo.db"
    app = create_app(
        {
            "TESTING": True,
            "SQLITE_DB_PATH": str(db_file),
            "DB_ENGINE": "sqlite",
            "MODEL_PATH": str(tmp_path / "missing_model.joblib"),
            "VECTORIZER_PATH": str(tmp_path / "missing_vec.joblib"),
            "METRICS_PATH": str(tmp_path / "missing_metrics.json"),
        }
    )
    with app.test_client() as test_client:
        yield test_client


def test_homepage_and_static_pages(client):
    """Verify homepage, detect page, dashboard, and about page load cleanly."""
    for path in ("/", "/detect", "/dashboard", "/about"):
        resp = client.get(path)
        assert resp.status_code == 200
        assert b"HIREGUARD" in resp.data


def test_health_api(client):
    """Verify /api/health returns structured status JSON."""
    resp = client.get("/api/health")
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["status"] == "ok"
    assert data["service"] == "HireGuard"
    assert data["db_engine"] == "sqlite"


def test_invalid_input_handling(client):
    """Verify both web form and JSON API reject invalid/short inputs safely."""
    bad_form_resp = client.post(
        "/detect",
        data={
            "title": "AB",
            "company_name": "",
            "location": "",
            "company_website": "javascript:alert(1)",
            "description": "Too short",
        },
    )
    assert bad_form_resp.status_code == 200
    assert b"Job title is required" in bad_form_resp.data
    assert b"unsupported URL scheme" in bad_form_resp.data

    bad_api_resp = client.post("/api/analyze", json={"title": "X", "description": "short"})
    assert bad_api_resp.status_code == 400
    err_data = bad_api_resp.get_json()
    assert err_data["error"] == "Validation failed"
    assert "title" in err_data["details"]
    assert "description" in err_data["details"]


def test_validator_sanitization():
    """Verify normalize and validation rules for URL and required fields."""
    cleaned, errors = validate_job_submission(
        {
            "title": "Python Developer Intern",
            "company_name": "TechCorp India",
            "location": "Pune, India",
            "salary": "INR 20,000/month",
            "company_website": "techcorp.in",
            "employment_type": "Internship",
            "description": (
                "Join our backend team to build REST APIs using Python, Flask, and PostgreSQL. "
                "Mentorship and code reviews provided throughout the 6-month internship."
            ),
        }
    )
    assert errors == {}
    assert cleaned["company_website"] == "https://techcorp.in"


def test_job_submission_and_result_flow(client):
    """Submit a suspicious posting via /detect and verify result persistence + dashboard."""
    resp = client.post(
        "/detect",
        data={
            "title": "Urgent Work From Home Data Entry",
            "company_name": "FastCash Recruits",
            "location": "Remote",
            "salary": "Rs 40,000 per week",
            "company_website": "",
            "employment_type": "Internship",
            "description": (
                "URGENT HIRING! Earn Rs 40,000 per week with no interview and immediate joining. "
                "Pay a refundable registration fee of Rs 999 via UPI and message on WhatsApp "
                "with your Aadhaar details at fastcashhr@gmail.com."
            ),
        },
        follow_redirects=True,
    )
    assert resp.status_code == 200
    assert b"Potentially Fraudulent" in resp.data
    assert b"Important Disclaimer" in resp.data

    dash_resp = client.get("/dashboard")
    assert dash_resp.status_code == 200
    assert b"Urgent Work From Home Data Entry" in dash_resp.data


def test_api_analyze_history_and_stats(client):
    """Verify /api/analyze persists records and updates /api/stats and /api/history."""
    payload = {
        "title": "Junior QA Engineer",
        "company_name": "NorthStar Software Pvt Ltd",
        "location": "Hyderabad, India",
        "salary": "INR 5,00,000 - 7,00,000 LPA",
        "company_website": "https://www.northstarsoftware.com",
        "employment_type": "Full-time",
        "description": (
            "NorthStar Software is seeking a Junior QA Engineer to write automated regression "
            "tests with Pytest and Selenium, collaborate with product engineers, and review "
            "release readiness. Apply via our official careers website."
        ),
    }
    post_resp = client.post("/api/analyze", json=payload)
    assert post_resp.status_code == 201
    created = post_resp.get_json()
    assert created["prediction"] in ("Genuine", "Potentially Fraudulent")
    assert 0.0 <= created["confidence"] <= 100.0
    assert created["id"] >= 1

    stats_resp = client.get("/api/stats")
    assert stats_resp.status_code == 200
    assert stats_resp.get_json()["total_analyzed"] == 1

    history_resp = client.get("/api/history")
    assert history_resp.status_code == 200
    items = history_resp.get_json()["items"]
    assert len(items) == 1
    assert items[0]["title"] == "Junior QA Engineer"


def test_demo_mode_prediction(demo_client):
    """Verify fallback Demo Mode works cleanly when trained model artifacts are absent."""
    resp = demo_client.post(
        "/api/analyze",
        json={
            "title": "Urgent Home Typing Job",
            "company_name": "QuickMoney Ltd",
            "location": "Remote",
            "salary": "$500 per day",
            "company_website": "",
            "employment_type": "Part-time",
            "description": (
                "Earn $500 per day with no interview! Pay registration fee of $50 via crypto "
                "and contact us on Telegram immediately."
            ),
        },
    )
    assert resp.status_code == 201
    data = resp.get_json()
    assert data["analysis_mode"] == "demo_mode"
    assert data["prediction"] == "Potentially Fraudulent"
    assert len(data["indicators"]) >= 2


def test_database_manager_crud(tmp_path: Path):
    """Directly verify DatabaseManager initialization, insert, fetch, and stats."""
    db = DatabaseManager(engine="sqlite", sqlite_path=tmp_path / "crud.db")
    db.init_db()

    row_id = db.save_analysis(
        {
            "title": "Backend Intern",
            "company_name": "CloudWorks",
            "location": "Bengaluru",
            "salary": "20000 INR",
            "company_website": "https://cloudworks.example.com",
            "employment_type": "Internship",
            "description": "Assist engineering team with Flask APIs and SQLite unit testing.",
            "prediction": "Genuine",
            "confidence": 92.4,
            "fraud_probability": 0.076,
            "indicators": [],
            "trust_signals": ["Structured domain provided."],
            "explanation": "Looks genuine.",
            "analysis_mode": "ml_model",
            "model_name": "Logistic Regression",
        }
    )
    fetched = db.get_analysis_by_id(row_id)
    assert fetched is not None
    assert fetched["title"] == "Backend Intern"
    assert fetched["trust_signals"] == ["Structured domain provided."]

    stats = db.get_dashboard_stats()
    assert stats["total_analyzed"] == 1
    assert stats["genuine_count"] == 1
    assert stats["fraudulent_count"] == 0


def test_not_found_handling(client):
    """Verify 404 returns clean HTML page for web routes and JSON for /api routes."""
    web_404 = client.get("/result/99999")
    assert web_404.status_code == 404
    assert b"Analysis Not Found" in web_404.data

    api_404 = client.get("/api/nonexistent")
    assert api_404.status_code == 404
    assert api_404.get_json()["error"] == "API endpoint not found"


def test_vercel_readonly_fallback(monkeypatch, tmp_path: Path):
    """Verify SQLite falls back to temp dir when running under Vercel or non-writable path."""
    import tempfile
    import database.db as db_mod

    monkeypatch.setattr(db_mod, "IS_VERCEL", True)
    db = DatabaseManager(engine="sqlite", sqlite_path=Path("/var/task/database/hireguard.db"))
    resolved = db._resolve_writable_sqlite_path()
    assert resolved == Path(tempfile.gettempdir()) / "hireguard.db"
