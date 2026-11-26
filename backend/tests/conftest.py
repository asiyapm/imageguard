"""
conftest.py — Pytest Fixtures for ImageGuard Backend Tests.
"""

import sys
from pathlib import Path
import pytest

# Ensure backend and ml directories are on PYTHONPATH
project_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(project_root))

from backend.app import create_app
from backend.app.extensions import db
from backend.app.models.user import User


@pytest.fixture(scope="session")
def app():
    """Session-scoped Flask application instance configured for testing."""
    app_instance = create_app("testing")
    with app_instance.app_context():
        db.create_all()
    yield app_instance
    with app_instance.app_context():
        db.session.remove()
        db.drop_all()


@pytest.fixture(autouse=True)
def clean_db(app):
    """Ensures a clean database state between tests."""
    with app.app_context():
        for table in reversed(db.metadata.sorted_tables):
            db.session.execute(table.delete())
        db.session.commit()
    yield
    with app.app_context():
        db.session.rollback()


@pytest.fixture
def client(app):
    """Test client for issuing simulated HTTP requests with isolated session."""
    test_client = app.test_client()
    yield test_client
    if hasattr(test_client, "_cookies"):
        test_client._cookies.clear()


@pytest.fixture
def runner(app):
    """CLI test runner."""
    return app.test_cli_runner()


@pytest.fixture
def test_user_data():
    """Valid user registration payload."""
    return {
        "username": "testuser",
        "email": "test@example.com",
        "password": "SecurePassword123!",
    }


@pytest.fixture
def create_test_user(app, test_user_data):
    """Creates and persists a standard test user."""
    with app.app_context():
        user = User(
            username=test_user_data["username"],
            email=test_user_data["email"],
            password=test_user_data["password"],
        )
        db.session.add(user)
        db.session.commit()
        # Refresh to ensure id is loaded
        db.session.refresh(user)
        return user


@pytest.fixture
def authenticated_client(app, create_test_user, test_user_data):
    """Test client pre-authenticated with the test user with isolated session."""
    test_client = app.test_client()
    test_client.post(
        "/api/auth/login",
        json={
            "email": test_user_data["email"],
            "password": test_user_data["password"],
        },
    )
    yield test_client
    if hasattr(test_client, "_cookies"):
        test_client._cookies.clear()
