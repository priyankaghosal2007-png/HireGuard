"""ML model loader and job posting prediction engine."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib

from config import Config
from utils.indicator_analyzer import analyze_indicators
from utils.text_preprocessing import clean_text, combine_job_fields


class JobPredictor:
    """Loads saved TF-IDF + classifier artifacts and predicts job authenticity."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        vectorizer_path: str | Path | None = None,
        metrics_path: str | Path | None = None,
    ):
        self.model_path = Path(model_path or Config.MODEL_PATH)
        self.vectorizer_path = Path(vectorizer_path or Config.VECTORIZER_PATH)
        self.metrics_path = Path(metrics_path or Config.METRICS_PATH)

        self.model = None
        self.vectorizer = None
        self.metrics: dict[str, Any] = {}
        self.model_loaded: bool = False
        self.load_artifacts()

    def load_artifacts(self) -> bool:
        """Load trained classifier, TF-IDF vectorizer, and evaluation metrics if present."""
        self.model = None
        self.vectorizer = None
        self.metrics = {}
        self.model_loaded = False

        if self.metrics_path.exists():
            try:
                self.metrics = json.loads(self.metrics_path.read_text(encoding="utf-8"))
            except Exception:
                self.metrics = {}

        if self.model_path.exists() and self.vectorizer_path.exists():
            try:
                self.model = joblib.load(self.model_path)
                self.vectorizer = joblib.load(self.vectorizer_path)
                self.model_loaded = True
            except Exception:
                self.model = None
                self.vectorizer = None
                self.model_loaded = False

        return self.model_loaded

    def get_model_summary(self) -> dict[str, Any]:
        """Return metadata and real evaluation metrics (if trained) for UI pages."""
        if not self.model_loaded:
            return {
                "mode": "demo_mode",
                "mode_label": "Demo Mode (Rule-Based Heuristics)",
                "selected_model": "Heuristic Risk Analyzer (ML model not yet trained)",
                "metrics": self.metrics or None,
            }
        selected = self.metrics.get("selected_model", type(self.model).__name__)
        return {
            "mode": "ml_model",
            "mode_label": f"Trained ML Model ({selected})",
            "selected_model": selected,
            "metrics": self.metrics or None,
        }

    def predict(self, job_data: dict[str, Any]) -> dict[str, Any]:
        """Classify a job posting and return prediction, confidence, indicators, and explanation."""
        indicator_report = analyze_indicators(job_data)
        indicators = indicator_report["indicators"]
        trust_signals = indicator_report["trust_signals"]
        heuristic_risk = float(indicator_report["heuristic_risk_score"])

        if self.model_loaded and self.model is not None and self.vectorizer is not None:
            combined_text = combine_job_fields(job_data)
            cleaned = clean_text(combined_text)
            features = self.vectorizer.transform([cleaned])

            if hasattr(self.model, "predict_proba"):
                probs = self.model.predict_proba(features)[0]
                classes = list(getattr(self.model, "classes_", [0, 1]))
                fraud_idx = classes.index(1) if 1 in classes else 1
                ml_fraud_prob = float(probs[fraud_idx])
            else:
                pred_raw = int(self.model.predict(features)[0])
                ml_fraud_prob = 0.85 if pred_raw == 1 else 0.15

            # Blend ML probability with strong explicit red-flag heuristics only as an
            # interpretable safeguard while keeping the ML classifier as the primary signal.
            if heuristic_risk >= 0.50:
                combined_fraud_prob = max(ml_fraud_prob, 0.55 * ml_fraud_prob + 0.45 * heuristic_risk)
            elif len(indicators) == 0:
                combined_fraud_prob = ml_fraud_prob * 0.90
            else:
                combined_fraud_prob = 0.80 * ml_fraud_prob + 0.20 * heuristic_risk

            combined_fraud_prob = max(0.01, min(0.99, combined_fraud_prob))
            is_fraud = combined_fraud_prob >= 0.50
            prediction = "Potentially Fraudulent" if is_fraud else "Genuine"
            confidence = round(
                (combined_fraud_prob if is_fraud else (1.0 - combined_fraud_prob)) * 100.0, 1
            )
            analysis_mode = "ml_model"
            model_name = self.metrics.get("selected_model", type(self.model).__name__)

            explanation = self._build_explanation(
                prediction=prediction,
                confidence=confidence,
                ml_fraud_prob=ml_fraud_prob,
                indicators=indicators,
                trust_signals=trust_signals,
                demo_mode=False,
                model_name=model_name,
            )
        else:
            # Transparent Demo Mode when dataset/trained joblib artifacts are absent.
            fraud_prob = max(0.05, min(0.95, heuristic_risk))
            is_fraud = fraud_prob >= 0.45 or any(i["severity"] == "high" for i in indicators)
            prediction = "Potentially Fraudulent" if is_fraud else "Genuine"
            confidence = round((fraud_prob if is_fraud else (1.0 - fraud_prob)) * 100.0, 1)
            analysis_mode = "demo_mode"
            model_name = "Demo Mode Heuristic Analyzer"

            explanation = self._build_explanation(
                prediction=prediction,
                confidence=confidence,
                ml_fraud_prob=fraud_prob,
                indicators=indicators,
                trust_signals=trust_signals,
                demo_mode=True,
                model_name=model_name,
            )
            combined_fraud_prob = fraud_prob

        return {
            "prediction": prediction,
            "confidence": confidence,
            "fraud_probability": round(combined_fraud_prob, 4),
            "indicators": indicators,
            "trust_signals": trust_signals,
            "explanation": explanation,
            "analysis_mode": analysis_mode,
            "model_name": model_name,
        }

    @staticmethod
    def _build_explanation(
        *,
        prediction: str,
        confidence: float,
        ml_fraud_prob: float,
        indicators: list[dict[str, str]],
        trust_signals: list[str],
        demo_mode: bool,
        model_name: str,
    ) -> str:
        if demo_mode:
            prefix = (
                "Running in Demo Mode (trained ML model artifacts were not found). "
                "This assessment is based on transparent heuristic checks."
            )
        else:
            prefix = (
                f"Evaluated using the trained {model_name} classifier with TF-IDF text features "
                f"(raw ML fraud probability: {ml_fraud_prob * 100:.1f}%) alongside structured risk checks."
            )

        if prediction == "Potentially Fraudulent":
            if indicators:
                top_titles = ", ".join(item["title"] for item in indicators[:3])
                return (
                    f"{prefix} The posting was flagged as Potentially Fraudulent ({confidence}% confidence) "
                    f"because it exhibits risk patterns such as: {top_titles}. "
                    "Verify the company independently through official domains before sharing personal data or paying any fee."
                )
            return (
                f"{prefix} The posting's language patterns closely match fraudulent job listings in the "
                f"training dataset ({confidence}% confidence), even without overt fee requests. "
                "Verify the employer independently before applying."
            )

        if indicators:
            return (
                f"{prefix} Overall linguistic and structural signals lean Genuine ({confidence}% confidence), "
                f"though {len(indicators)} minor caution(s) were noted. Perform standard employer verification before applying."
            )

        trust_note = f" Positive signals observed: {'; '.join(trust_signals[:2])}." if trust_signals else ""
        return (
            f"{prefix} The advertisement aligns with Genuine job postings ({confidence}% confidence) "
            f"with no high-risk scam patterns detected.{trust_note}"
        )
