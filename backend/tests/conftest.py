"""
conftest.py — Pytest Fixtures for ImageGuard Backend Tests.
"""

import sys
import io
from pathlib import Path
import pytest
from PIL import Image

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


@pytest.fixture
def dummy_jpeg_bytes():
    """Generates valid in-memory JPEG bytes."""
    buf = io.BytesIO()
    img = Image.new("RGB", (64, 64), color=(120, 150, 180))
    img.save(buf, format="JPEG")
    return buf.getvalue()


@pytest.fixture
def dummy_png_bytes():
    """Generates valid in-memory PNG bytes."""
    buf = io.BytesIO()
    img = Image.new("RGB", (64, 64), color=(200, 100, 50))
    img.save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture
def second_user(app):
    """Creates a second distinct user for access control tests."""
    with app.app_context():
        user = User(
            username="seconduser",
            email="second@example.com",
            password="SecurePassword456!",
        )
        db.session.add(user)
        db.session.commit()
        db.session.refresh(user)
        return user


@pytest.fixture
def second_client(app, second_user):
    """Test client authenticated as the second user."""
    test_client = app.test_client()
    test_client.post(
        "/api/auth/login",
        json={"email": "second@example.com", "password": "SecurePassword456!"},
    )
    yield test_client
    if hasattr(test_client, "_cookies"):
        test_client._cookies.clear()
