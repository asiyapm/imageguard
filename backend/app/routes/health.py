"""
health.py — System Health & Diagnostics Endpoint.
"""

from datetime import datetime, timezone
from flask import Blueprint, current_app
from sqlalchemy import text

from backend.app.extensions import db
from backend.app.utils.responses import success_response, error_response
from ml.scripts.inference import get_classifier

health_bp = Blueprint("health", __name__, url_prefix="/api")


@health_bp.route("/health", methods=["GET"])
def health_check():
    """Health check endpoint: reports database and ML model readiness."""
    # Check Database
    db_status = "connected"
    try:
        db.session.execute(text("SELECT 1"))
    except Exception as e:
        db_status = f"unavailable: {str(e)}"

    # Check ML Model
    model_status = "ready"
    try:
        classifier = get_classifier(current_app.config.get("MODEL_PATH"))
        if not classifier.is_ready:
            model_status = "model_not_loaded"
    except Exception as e:
        model_status = f"unavailable: {str(e)}"

    overall_healthy = (db_status == "connected") and ("unavailable" not in model_status)

    payload = {
        "status": "healthy" if overall_healthy else "degraded",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "database": db_status,
        "ml_engine": model_status,
        "environment": current_app.config.get("ENV", "unknown"),
    }

    if overall_healthy:
        return success_response(data=payload, message="System operational.")
    return error_response(message="System degraded.", status_code=503, data=payload)
