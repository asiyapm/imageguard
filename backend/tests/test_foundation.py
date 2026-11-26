"""
test_foundation.py — Unit Tests for Flask Foundation Layer.

Tests:
1. Application Factory pattern & Environment configurations
2. Health Check API endpoint (/api/health)
3. Centralized JSON Error Handlers (404, 405, 503)
4. Consistent JSON Response Envelope Structure
5. CORS configuration
"""

import pytest
from flask import Flask

from backend.app import create_app
from backend.app.config import DevelopmentConfig, TestingConfig, ProductionConfig
from ml.scripts.inference import ModelUnavailableError


def test_app_factory_environments():
    """Verify application factory correctly switches environments and configurations."""
    dev_app = create_app("development")
    assert dev_app.debug is True
    assert dev_app.config["TESTING"] is False

    test_app = create_app("testing")
    assert test_app.debug is False
    assert test_app.config["TESTING"] is True
    assert test_app.config["WTF_CSRF_ENABLED"] is False

    prod_app = create_app("production")
    assert prod_app.debug is False
    assert prod_app.config["SESSION_COOKIE_SECURE"] is True


def test_health_endpoint_success(client):
    """Test that /api/health returns 200 with standard JSON format."""
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.is_json

    json_data = response.get_json()
    assert json_data["status"] == "success"
    assert "data" in json_data
    assert "message" in json_data
    assert json_data["data"]["database"] == "connected"
    assert "timestamp" in json_data["data"]


def test_404_error_handler_json(client):
    """Test that 404 Not Found returns consistent JSON envelope."""
    response = client.get("/api/nonexistent-endpoint-test")
    assert response.status_code == 404
    assert response.is_json

    json_data = response.get_json()
    assert json_data["status"] == "error"
    assert json_data["data"] is None
    assert "not found" in json_data["message"].lower()


def test_405_method_not_allowed_json(client):
    """Test that 405 Method Not Allowed returns consistent JSON envelope."""
    # /api/health only allows GET
    response = client.post("/api/health")
    assert response.status_code == 405
    assert response.is_json

    json_data = response.get_json()
    assert json_data["status"] == "error"
    assert "Method not allowed" in json_data["message"]


def test_model_unavailable_error_handler():
    """Test that ModelUnavailableError is caught and mapped to HTTP 503."""
    # Create a fresh app instance before any request is handled
    test_app = create_app("testing")

    @test_app.route("/api/test-model-unavailable")
    def trigger_error():
        raise ModelUnavailableError("Test model file is missing.")

    client = test_app.test_client()
    response = client.get("/api/test-model-unavailable")
    assert response.status_code == 503
    assert response.is_json

    json_data = response.get_json()
    assert json_data["status"] == "error"
    assert "unavailable" in json_data["message"].lower()


def test_cors_headers_present(client):
    """Test that CORS origin headers are returned for allowed origin."""
    response = client.get(
        "/api/health",
        headers={"Origin": "http://localhost:5173"}
    )
    assert response.status_code == 200
    assert response.headers.get("Access-Control-Allow-Origin") == "http://localhost:5173"
    assert response.headers.get("Access-Control-Allow-Credentials") == "true"
