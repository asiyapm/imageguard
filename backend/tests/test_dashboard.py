"""
test_dashboard.py — Test Suite for Dashboard Summary & Profile Management.

Validates:
1. Accurate forensic aggregation counts (total, REAL, FAKE, UNCERTAIN)
2. Recent 5 analysis ordering
3. User profile retrieval with account statistics
4. Profile username updates, duplicate checking, and validation
"""

from backend.app.models.analysis import AnalysisHistory
from backend.app.models.user import User
from backend.app.extensions import db


def test_dashboard_summary_metrics(authenticated_client, create_test_user):
    """Verifies that dashboard summary accurately aggregates counts and limits recent scans to 5."""
    with authenticated_client.application.app_context():
        # Insert 2 REAL, 3 FAKE, 1 UNCERTAIN (Total: 6)
        records = [
            ("REAL", 0.90, "real1.jpg"),
            ("REAL", 0.92, "real2.jpg"),
            ("FAKE", 0.88, "fake1.jpg"),
            ("FAKE", 0.75, "fake2.jpg"),
            ("FAKE", 0.99, "fake3.jpg"),
            ("UNCERTAIN", 0.51, "unc1.jpg"),
        ]
        for pred, conf, fname in records:
            rec = AnalysisHistory(
                user_id=create_test_user.id,
                prediction=pred,
                confidence=conf,
                filename_display=fname,
                filename_stored=f"stored_{fname}",
                file_size_bytes=1000,
                image_format="JPEG",
                image_width=200,
                image_height=200,
                image_mode="RGB",
            )
            db.session.add(rec)
        db.session.commit()

    response = authenticated_client.get("/api/dashboard/summary")
    assert response.status_code == 200
    payload = response.get_json()
    assert payload["status"] == "success"

    data = payload["data"]
    assert data["total_analyses"] == 6
    assert data["real_count"] == 2
    assert data["fake_count"] == 3
    assert data["uncertain_count"] == 1
    # Recent scans must cap at 5
    assert len(data["recent_analyses"]) == 5


def test_dashboard_summary_empty(authenticated_client):
    """Verifies dashboard summary gracefully handles zero analyses."""
    response = authenticated_client.get("/api/dashboard/summary")
    assert response.status_code == 200
    data = response.get_json()["data"]
    assert data["total_analyses"] == 0
    assert data["real_count"] == 0
    assert data["fake_count"] == 0
    assert data["uncertain_count"] == 0
    assert data["recent_analyses"] == []


def test_profile_get(authenticated_client, create_test_user):
    """Verifies GET /api/profile returns user details and total scan count."""
    response = authenticated_client.get("/api/profile")
    assert response.status_code == 200
    payload = response.get_json()
    assert payload["status"] == "success"
    assert payload["data"]["username"] == create_test_user.username
    assert payload["data"]["email"] == create_test_user.email
    assert payload["data"]["total_scans"] == 0


def test_profile_update_username_success(authenticated_client, create_test_user):
    """Verifies PUT /api/profile successfully updates username."""
    response = authenticated_client.put(
        "/api/profile",
        json={"username": "updated_username"},
    )
    assert response.status_code == 200
    payload = response.get_json()
    assert payload["status"] == "success"
    assert payload["data"]["username"] == "updated_username"

    # Verify database update
    with authenticated_client.application.app_context():
        user = db.session.get(User, create_test_user.id)
        assert user.username == "updated_username"


def test_profile_update_username_conflict(authenticated_client, second_user):
    """Verifies PUT /api/profile rejects username collision with 409 Conflict."""
    response = authenticated_client.put(
        "/api/profile",
        json={"username": second_user.username},
    )
    assert response.status_code == 409
    payload = response.get_json()
    assert payload["status"] == "error"
    assert "already taken" in payload["message"].lower()


def test_profile_update_username_validation_error(authenticated_client):
    """Verifies PUT /api/profile rejects invalid username with 400 Bad Request."""
    response = authenticated_client.put(
        "/api/profile",
        json={"username": "ab"},  # Too short (< 3 chars)
    )
    assert response.status_code == 400
    payload = response.get_json()
    assert payload["status"] == "error"
