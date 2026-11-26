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


@pytest.fixture(scope="session")
def app():
    """Session-scoped Flask application instance configured for testing."""
    app_instance = create_app("testing")
    with app_instance.app_context():
        db.create_all()
        yield app_instance
        db.session.remove()
        db.drop_all()


@pytest.fixture
def client(app):
    """Test client for issuing simulated HTTP requests."""
    return app.test_client()


@pytest.fixture
def runner(app):
    """CLI test runner."""
    return app.test_cli_runner()
