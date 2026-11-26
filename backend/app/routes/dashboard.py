"""
dashboard.py — Dashboard Summary and User Profile Blueprint for ImageGuard.

Provides aggregated forensic statistics, recent scans, and profile management.
"""

from flask import Blueprint, request
from flask_login import login_required, current_user
from marshmallow import ValidationError
from sqlalchemy import func

from backend.app.extensions import db
from backend.app.models.user import User
from backend.app.models.analysis import AnalysisHistory
from backend.app.utils.responses import success_response, error_response
from backend.app.schemas.auth import RegisterSchema

dashboard_bp = Blueprint("dashboard", __name__, url_prefix="/api")


@dashboard_bp.route("/dashboard/summary", methods=["GET"])
@login_required
def get_dashboard_summary():
    """Aggregates analysis counts and returns recent forensic scans."""
    user_id = current_user.id

    # 1. Aggregated counts
    total_analyses = db.session.scalar(
        db.select(func.count(AnalysisHistory.id)).filter_by(user_id=user_id)
    ) or 0

    real_count = db.session.scalar(
        db.select(func.count(AnalysisHistory.id)).filter_by(user_id=user_id, prediction="REAL")
    ) or 0

    fake_count = db.session.scalar(
        db.select(func.count(AnalysisHistory.id)).filter_by(user_id=user_id, prediction="FAKE")
    ) or 0

    uncertain_count = db.session.scalar(
        db.select(func.count(AnalysisHistory.id)).filter_by(user_id=user_id, prediction="UNCERTAIN")
    ) or 0

    # 2. Recent 5 analyses
    recent_records = db.session.execute(
        db.select(AnalysisHistory)
        .filter_by(user_id=user_id)
        .order_by(AnalysisHistory.created_at.desc())
        .limit(5)
    ).scalars().all()

    recent_analyses = [
        {
            "id": r.id,
            "prediction": r.prediction,
            "confidence": round(r.confidence, 4),
            "filename_display": r.filename_display,
            "created_at": r.created_at.isoformat() if r.created_at else None,
        }
        for r in recent_records
    ]

    return success_response(
        data={
            "total_analyses": total_analyses,
            "real_count": real_count,
            "fake_count": fake_count,
            "uncertain_count": uncertain_count,
            "recent_analyses": recent_analyses,
        },
        message=None,
        status_code=200,
    )


@dashboard_bp.route("/profile", methods=["GET"])
@login_required
def get_profile():
    """Retrieves current user profile and account statistics."""
    total_scans = db.session.scalar(
        db.select(func.count(AnalysisHistory.id)).filter_by(user_id=current_user.id)
    ) or 0

    user_data = current_user.to_dict()
    user_data["total_scans"] = total_scans

    return success_response(data=user_data, message=None, status_code=200)


@dashboard_bp.route("/profile", methods=["PUT"])
@login_required
def update_profile():
    """Updates user profile settings (e.g., username)."""
    json_data = request.get_json(silent=True)
    if not json_data or "username" not in json_data:
        return error_response("Username is required.", status_code=400)

    new_username = str(json_data["username"]).strip()

    # Validate username
    schema = RegisterSchema(only=("username",))
    try:
        schema.load({"username": new_username})
    except ValidationError as err:
        return error_response(err.messages["username"][0], status_code=400)

    # Check conflict
    existing = db.session.execute(
        db.select(User).where(User.username == new_username, User.id != current_user.id)
    ).scalar_one_or_none()
    if existing:
        return error_response("This username is already taken.", status_code=409)

    current_user.username = new_username
    db.session.commit()

    return success_response(
        data=current_user.to_dict(),
        message="Profile updated successfully.",
        status_code=200,
    )
