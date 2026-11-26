"""
test_auth.py — Authentication and Authorization Test Suite for ImageGuard.

Tests:
1. Argon2id password hashing and verification
2. User registration (happy path, validation failures, duplicate email/username)
3. User login (happy path with email and username, bad credentials)
4. Session verification (/api/auth/me authenticated vs unauthenticated)
5. User logout and session invalidation
6. CSRF token generation
7. User and AnalysisHistory relational cascading
"""

import pytest
from backend.app.models.user import User
from backend.app.models.analysis import AnalysisHistory
from backend.app.extensions import db


def test_argon2_hashing_and_verification(app):
    """Verifies Argon2id password hashing, verification, and rejection of bad passwords."""
    with app.app_context():
        user = User(username="hashuser", email="hash@example.com")
        user.set_password("MySecureP@ssw0rd")
        assert user.password_hash.startswith("$argon2id$")
        assert user.check_password("MySecureP@ssw0rd") is True
        assert user.check_password("WrongPassword123!") is False
        assert user.check_password("") is False


def test_register_success(client, test_user_data):
    """Verifies successful user registration with 201 Created and standard JSON envelope."""
    response = client.post("/api/auth/register", json=test_user_data)
    assert response.status_code == 201
    payload = response.get_json()
    assert payload["status"] == "success"
    assert payload["message"] == "Registration successful."
    assert payload["data"]["username"] == test_user_data["username"]
    assert payload["data"]["email"] == test_user_data["email"]
    assert "id" in payload["data"]
    assert "password" not in payload["data"]
    assert "password_hash" not in payload["data"]


def test_register_duplicate_email(client, create_test_user, test_user_data):
    """Verifies registering with an already existing email returns 409 Conflict."""
    duplicate_payload = {
        "username": "different_username",
        "email": test_user_data["email"],
        "password": "ValidPassword99!",
    }
    response = client.post("/api/auth/register", json=duplicate_payload)
    assert response.status_code == 409
    payload = response.get_json()
    assert payload["status"] == "error"
    assert "already exists" in payload["message"].lower()


def test_register_duplicate_username(client, create_test_user, test_user_data):
    """Verifies registering with an already existing username returns 409 Conflict."""
    duplicate_payload = {
        "username": test_user_data["username"],
        "email": "another_unique@example.com",
        "password": "ValidPassword99!",
    }
    response = client.post("/api/auth/register", json=duplicate_payload)
    assert response.status_code == 409
    payload = response.get_json()
    assert payload["status"] == "error"
    assert "already taken" in payload["message"].lower()


@pytest.mark.parametrize(
    "invalid_payload,expected_error_substr",
    [
        ({"username": "ab", "email": "valid@example.com", "password": "Password123!"}, "between 3 and 50"),
        ({"username": "user with spaces", "email": "valid@example.com", "password": "Password123!"}, "only contain letters"),
        ({"username": "valid_user", "email": "not-an-email", "password": "Password123!"}, "Not a valid email"),
        ({"username": "valid_user", "email": "valid@example.com", "password": "short"}, "at least 8 characters"),
        ({"username": "valid_user", "email": "valid@example.com", "password": "alllowercase1!"}, "uppercase"),
        ({"username": "valid_user", "email": "valid@example.com", "password": "ALLUPPERCASE1!"}, "lowercase"),
        ({"username": "valid_user", "email": "valid@example.com", "password": "NoDigitsInThis!"}, "digit"),
        ({"username": "valid_user", "email": "valid@example.com", "password": "NoSpecialChar123"}, "special character"),
    ],
)
def test_register_validation_errors(client, invalid_payload, expected_error_substr):
    """Verifies that registration rejects malformed inputs with 400 Bad Request."""
    response = client.post("/api/auth/register", json=invalid_payload)
    assert response.status_code == 400
    payload = response.get_json()
    assert payload["status"] == "error"
    assert any(expected_error_substr.lower() in str(val).lower() for val in [payload.get("message"), payload.get("details")])


def test_login_success(client, create_test_user, test_user_data):
    """Verifies login with valid email and password establishes authenticated session."""
    response = client.post(
        "/api/auth/login",
        json={"email": test_user_data["email"], "password": test_user_data["password"]},
    )
    assert response.status_code == 200
    payload = response.get_json()
    assert payload["status"] == "success"
    assert payload["message"] == "Login successful."
    assert payload["data"]["username"] == test_user_data["username"]


def test_login_with_username_success(client, create_test_user, test_user_data):
    """Verifies user can log in providing their username in the identifier field."""
    response = client.post(
        "/api/auth/login",
        json={"email": test_user_data["username"], "password": test_user_data["password"]},
    )
    assert response.status_code == 200
    payload = response.get_json()
    assert payload["status"] == "success"
    assert payload["data"]["username"] == test_user_data["username"]


def test_login_invalid_password(client, create_test_user, test_user_data):
    """Verifies login fails with 401 when given an incorrect password."""
    response = client.post(
        "/api/auth/login",
        json={"email": test_user_data["email"], "password": "WrongPassword999!"},
    )
    assert response.status_code == 401
    payload = response.get_json()
    assert payload["status"] == "error"
    assert "Invalid email/username or password" in payload["message"]


def test_login_nonexistent_user(client):
    """Verifies login fails with 401 for an unknown email."""
    response = client.post(
        "/api/auth/login",
        json={"email": "nobody@example.com", "password": "Password123!"},
    )
    assert response.status_code == 401
    payload = response.get_json()
    assert payload["status"] == "error"


def test_get_current_user_authenticated(authenticated_client, test_user_data):
    """Verifies GET /api/auth/me returns the current user profile when logged in."""
    response = authenticated_client.get("/api/auth/me")
    assert response.status_code == 200
    payload = response.get_json()
    assert payload["status"] == "success"
    assert payload["data"]["username"] == test_user_data["username"]
    assert payload["data"]["email"] == test_user_data["email"]


def test_get_current_user_unauthenticated(client):
    """Verifies GET /api/auth/me returns 401 JSON (not redirect) when not logged in."""
    response = client.get("/api/auth/me")
    assert response.status_code == 401
    payload = response.get_json()
    assert payload["status"] == "error"
    assert "Authentication required" in payload["message"]


def test_logout_success(authenticated_client):
    """Verifies POST /api/auth/logout ends the session and revokes access to /api/auth/me."""
    response = authenticated_client.post("/api/auth/logout")
    assert response.status_code == 200
    payload = response.get_json()
    assert payload["status"] == "success"
    assert payload["message"] == "Logged out successfully."

    # Subsequent request to /api/auth/me must return 401
    me_response = authenticated_client.get("/api/auth/me")
    assert me_response.status_code == 401


def test_csrf_token_endpoint(client):
    """Verifies GET /api/auth/csrf-token returns a valid CSRF token."""
    response = client.get("/api/auth/csrf-token")
    assert response.status_code == 200
    payload = response.get_json()
    assert payload["status"] == "success"
    assert "csrf_token" in payload["data"]
    assert len(payload["data"]["csrf_token"]) > 10


def test_analysis_history_relationship_and_cascade(app, create_test_user):
    """Verifies 1:N relationship between User and AnalysisHistory and cascade on delete."""
    with app.app_context():
        user = db.session.get(User, create_test_user.id)
        assert user is not None

        analysis = AnalysisHistory(
            user_id=user.id,
            prediction="REAL",
            confidence=0.88,
            filename_display="sample.jpg",
            filename_stored="uuid-1234.jpg",
            file_size_bytes=10240,
            image_format="JPEG",
            image_width=224,
            image_height=224,
            image_mode="RGB",
            has_exif=True,
            raw_score=0.12,
            processing_time_ms=45,
        )
        db.session.add(analysis)
        db.session.commit()

        # Check relationship
        assert user.analyses.count() == 1
        record = user.analyses.first()
        assert record.prediction == "REAL"
        assert record.user.username == user.username

        # Verify serialization
        serialized = record.to_dict()
        assert serialized["prediction"] == "REAL"
        assert serialized["confidence"] == 0.88
        assert serialized["metadata"]["format"] == "JPEG"

        # Verify cascade delete
        db.session.delete(user)
        db.session.commit()
        remaining_analyses = db.session.execute(
            db.select(AnalysisHistory).filter_by(user_id=user.id)
        ).scalars().all()
        assert len(remaining_analyses) == 0
