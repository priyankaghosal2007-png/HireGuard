"""Flask application entry point and route definitions for HireGuard."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

_ROOT_DIR = str(Path(__file__).resolve().parent)
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)

from flask import Flask, jsonify, redirect, render_template, request, url_for

from config import Config
from database.db import DatabaseManager
from utils.predictor import JobPredictor
from utils.validators import ALLOWED_EMPLOYMENT_TYPES, validate_job_submission


def create_app(test_config: dict[str, Any] | None = None) -> Flask:
    """Application factory for creating a configured HireGuard Flask app."""
    root_path = Path(__file__).resolve().parent
    app = Flask(
        __name__,
        template_folder=str(root_path / "templates"),
        static_folder=str(root_path / "static"),
    )
    app.config["SECRET_KEY"] = Config.SECRET_KEY

    if test_config:
        app.config.update(test_config)

    db_engine = app.config.get("DB_ENGINE", Config.DB_ENGINE)
    sqlite_path = app.config.get("SQLITE_DB_PATH", Config.SQLITE_DB_PATH)

    db = DatabaseManager(engine=db_engine, sqlite_path=sqlite_path)
    db.init_db()

    predictor = JobPredictor(
        model_path=app.config.get("MODEL_PATH", Config.MODEL_PATH),
        vectorizer_path=app.config.get("VECTORIZER_PATH", Config.VECTORIZER_PATH),
        metrics_path=app.config.get("METRICS_PATH", Config.METRICS_PATH),
    )

    app.extensions["db"] = db
    app.extensions["predictor"] = predictor

    @app.context_processor
    def inject_global_context() -> dict[str, Any]:
        return {
            "model_summary": predictor.get_model_summary(),
            "active_endpoint": request.endpoint or "",
        }

    @app.route("/")
    def index():
        stats = db.get_dashboard_stats()
        return render_template("index.html", stats=stats)

    @app.route("/detect", methods=["GET", "POST"])
    def detect():
        form_data = {
            "title": "",
            "company_name": "",
            "location": "",
            "salary": "",
            "company_website": "",
            "employment_type": "Full-time",
            "description": "",
        }
        errors: dict[str, str] = {}

        if request.method == "POST":
            form_data = {k: request.form.get(k, "") for k in form_data}
            sanitized, errors = validate_job_submission(form_data)
            if not errors:
                result = predictor.predict(sanitized)
                record = {**sanitized, **result}
                analysis_id = db.save_analysis(record)
                return redirect(url_for("result_page", analysis_id=analysis_id))
            form_data = {**form_data, **sanitized}

        return render_template(
            "detect.html",
            form_data=form_data,
            errors=errors,
            employment_types=sorted(ALLOWED_EMPLOYMENT_TYPES),
        )

    @app.route("/result/<int:analysis_id>")
    def result_page(analysis_id: int):
        analysis = db.get_analysis_by_id(analysis_id)
        if analysis is None:
            return (
                render_template(
                    "error.html",
                    status_code=404,
                    title="Analysis Not Found",
                    message="The requested job analysis record could not be found.",
                ),
                404,
            )
        return render_template("result.html", analysis=analysis)

    @app.route("/dashboard")
    def dashboard():
        stats = db.get_dashboard_stats()
        recent_analyses = db.get_recent_analyses(limit=25)
        return render_template(
            "dashboard.html",
            stats=stats,
            recent_analyses=recent_analyses,
        )

    @app.route("/about")
    def about():
        return render_template("about.html")

    # ---------------- REST API Routes ---------------- #

    @app.route("/api/health")
    def api_health():
        summary = predictor.get_model_summary()
        return jsonify(
            {
                "status": "ok",
                "service": "HireGuard",
                "db_engine": db.engine,
                "model_mode": summary["mode"],
                "selected_model": summary["selected_model"],
            }
        )

    @app.route("/api/analyze", methods=["POST"])
    def api_analyze():
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return (
                jsonify({"error": "Invalid JSON payload. Expected a JSON object."}),
                400,
            )

        sanitized, errors = validate_job_submission(payload)
        if errors:
            return jsonify({"error": "Validation failed", "details": errors}), 400

        result = predictor.predict(sanitized)
        record = {**sanitized, **result}
        analysis_id = db.save_analysis(record)
        saved = db.get_analysis_by_id(analysis_id)

        return (
            jsonify(
                {
                    "id": analysis_id,
                    "prediction": result["prediction"],
                    "confidence": result["confidence"],
                    "fraud_probability": result["fraud_probability"],
                    "indicators": result["indicators"],
                    "trust_signals": result["trust_signals"],
                    "explanation": result["explanation"],
                    "analysis_mode": result["analysis_mode"],
                    "model_name": result["model_name"],
                    "created_at": saved["created_at"] if saved else None,
                    "result_url": url_for("result_page", analysis_id=analysis_id),
                }
            ),
            201,
        )

    @app.route("/api/history")
    def api_history():
        limit = request.args.get("limit", default=20, type=int)
        limit = max(1, min(limit, 100))
        items = db.get_recent_analyses(limit=limit)
        return jsonify({"count": len(items), "items": items})

    @app.route("/api/stats")
    def api_stats():
        stats = db.get_dashboard_stats()
        return jsonify(stats)

    # ---------------- Error Handlers ---------------- #

    @app.errorhandler(404)
    def handle_404(_err):
        if request.path.startswith("/api/"):
            return jsonify({"error": "API endpoint not found"}), 404
        return (
            render_template(
                "error.html",
                status_code=404,
                title="Page Not Found",
                message="The page you requested does not exist on HireGuard.",
            ),
            404,
        )

    @app.errorhandler(500)
    def handle_500(_err):
        if request.path.startswith("/api/"):
            return jsonify({"error": "Internal server error"}), 500
        return (
            render_template(
                "error.html",
                status_code=500,
                title="Server Error",
                message="An unexpected error occurred while processing your request.",
            ),
            500,
        )

    return app


app = create_app()

if __name__ == "__main__":
    app.run(
        host=Config.HOST,
        port=Config.PORT,
        debug=Config.DEBUG,
        use_reloader=False,
        threaded=True,
    )
