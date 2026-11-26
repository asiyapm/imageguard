"""
test_security.py — Security Suite for ImageGuard Flask Backend.

Tests:
1. Security headers (X-Content-Type-Options, X-Frame-Options, Referrer-Policy, Content-Security-Policy).
2. CSRF protection enforcement (rejection on POST when CSRF enabled and token missing/invalid).
3. CORS origin enforcement (allowed vs rejected origin on preflight/CORS requests).
4. Rate limiting enforcement (too many requests returns 429).
"""

import pytest
from flask import Flask
from backend.app import create_app
from backend.app.extensions import db


class TestSecurityHeaders:
    """Verifies defense-in-depth HTTP headers on all API responses."""

    def test_security_headers_present(self, client):
        response = client.get("/api/health")
        assert response.status_code == 200
        assert response.headers.get("X-Content-Type-Options") == "nosniff"
        assert response.headers.get("X-Frame-Options") == "DENY"
        assert response.headers.get("Referrer-Policy") == "strict-origin-when-cross-origin"
        assert "default-src 'self'" in response.headers.get("Content-Security-Policy", "")

    def test_security_headers_on_error_responses(self, client):
        response = client.get("/api/nonexistent-route")
        assert response.status_code == 404
        assert response.headers.get("X-Content-Type-Options") == "nosniff"
        assert response.headers.get("X-Frame-Options") == "DENY"


class TestCSRFProtection:
    """Verifies CSRF token enforcement when WTF_CSRF_ENABLED is True."""

    @pytest.fixture
    def csrf_app(self, tmp_path):
        app = create_app("testing")
        app.config["WTF_CSRF_ENABLED"] = True
        app.config["WTF_CSRF_CHECK_DEFAULT"] = True
        with app.app_context():
            db.create_all()
        yield app
        with app.app_context():
            db.session.remove()
            db.drop_all()

    def test_post_rejected_without_csrf_token(self, csrf_app):
        client = csrf_app.test_client()
        response = client.post(
            "/api/auth/register",
            json={
                "username": "csrf_test_user",
                "email": "csrf@imageguard.io",
                "password": "Password123!",
            },
        )
        # Flask-WTF rejects missing CSRF tokens with 400 Bad Request
        assert response.status_code == 400

    def test_post_allowed_with_valid_csrf_token(self, csrf_app):
        client = csrf_app.test_client()
        # Fetch token from /csrf-token endpoint
        token_res = client.get("/api/auth/csrf-token")
        assert token_res.status_code == 200
        csrf_token = token_res.get_json()["data"]["csrf_token"]

        response = client.post(
            "/api/auth/register",
            headers={"X-CSRFToken": csrf_token},
            json={
                "username": "csrf_test_user2",
                "email": "csrf2@imageguard.io",
                "password": "Password123!",
            },
        )
        assert response.status_code == 201


class TestCORSEnforcement:
    """Verifies CORS headers respond properly to configured origin and disallow unauthorized origins."""

    def test_cors_allowed_origin(self, client):
        response = client.get(
            "/api/health",
            headers={"Origin": "http://localhost:5173"}
        )
        assert response.status_code == 200
        assert response.headers.get("Access-Control-Allow-Origin") == "http://localhost:5173"

    def test_cors_disallowed_origin(self, client):
        response = client.get(
            "/api/health",
            headers={"Origin": "http://malicious-site.com"}
        )
        assert response.status_code == 200
        assert response.headers.get("Access-Control-Allow-Origin") is None


class TestRateLimiting:
    """Verifies rate limiting returns 429 when threshold is exceeded."""

    def test_rate_limiter_triggers_429(self):
        # Create an app instance with a very strict rate limit for testing
        from flask_limiter import Limiter
        from flask_limiter.util import get_remote_address

        app = create_app("testing")
        app.config["RATELIMIT_ENABLED"] = True

        test_limiter = Limiter(
            key_func=get_remote_address,
            app=app,
            storage_uri="memory://",
            default_limits=["2 per minute"],
        )

        @app.route("/api/rate-limit-test")
        def limited_route():
            return {"status": "ok"}

        client = app.test_client()
        r1 = client.get("/api/rate-limit-test")
        assert r1.status_code == 200

        r2 = client.get("/api/rate-limit-test")
        assert r2.status_code == 200

        r3 = client.get("/api/rate-limit-test")
        assert r3.status_code == 429
        # Flask-Limiter default or our handler returns 429
        data = r3.get_json()
        assert data is not None or b"Too Many Requests" in r3.data
