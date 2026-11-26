"""
config.py — Centralized Configuration for ImageGuard Flask Backend.

Defines environments: Development, Testing, Production.
All secrets and sensitive parameters load from environment variables with safe defaults.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Base paths
BACKEND_DIR = Path(__file__).resolve().parent.parent  # backend/
PROJECT_ROOT = BACKEND_DIR.parent                     # Imageguard/

# Load .env from project root or backend folder if present
load_dotenv(PROJECT_ROOT / ".env")
load_dotenv(BACKEND_DIR / ".env")


class BaseConfig:
    """Base configuration common to all environments."""
    # Core Flask
    SECRET_KEY = os.environ.get("SECRET_KEY", "dev-insecure-secret-key-change-in-production")
    
    # SQLAlchemy & SQLite
    SQLALCHEMY_TRACK_MODIFICATIONS = False
    
    # Upload limits (Default 10 MB)
    MAX_CONTENT_LENGTH = int(os.environ.get("MAX_CONTENT_LENGTH_MB", 10)) * 1024 * 1024
    UPLOAD_FOLDER = os.environ.get("UPLOAD_FOLDER", str(BACKEND_DIR / "uploads"))
    
    # CORS (Strict single allowed origin)
    CORS_ORIGIN = os.environ.get("CORS_ORIGIN", "http://localhost:5173")
    
    # ML Model Path
    MODEL_PATH = os.environ.get(
        "MODEL_PATH",
        str(PROJECT_ROOT / "ml" / "saved_models" / "imageguard_model.keras")
    )
    
    # Rate Limiting
    RATELIMIT_DEFAULT = os.environ.get("RATE_LIMIT_DEFAULT", "100 per hour")
    RATELIMIT_STORAGE_URI = os.environ.get("RATELIMIT_STORAGE_URI", "memory://")
    RATELIMIT_STRATEGY = "fixed-window"
    
    # Cookies & Sessions (Defense-in-Depth)
    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = "Lax"
    SESSION_COOKIE_SECURE = False  # Set to True in ProductionConfig
    REMEMBER_COOKIE_HTTPONLY = True
    REMEMBER_COOKIE_SAMESITE = "Lax"
    
    # CSRF Protection
    WTF_CSRF_ENABLED = True
    WTF_CSRF_TIME_LIMIT = None  # Valid for session lifetime
    WTF_CSRF_HEADERS = ["X-CSRFToken", "X-CSRF-Token"]


class DevelopmentConfig(BaseConfig):
    """Development environment configuration."""
    DEBUG = True
    TESTING = False
    SQLALCHEMY_DATABASE_URI = os.environ.get(
        "DATABASE_URL",
        f"sqlite:///{BACKEND_DIR / 'instance' / 'imageguard_dev.db'}"
    )


class TestingConfig(BaseConfig):
    """Testing environment configuration (In-Memory SQLite, CSRF disabled for unit tests)."""
    DEBUG = False
    TESTING = True
    LOGIN_DISABLED = False
    SQLALCHEMY_DATABASE_URI = "sqlite:///:memory:"
    WTF_CSRF_ENABLED = False
    RATELIMIT_ENABLED = False
    SECRET_KEY = "test-secret-key-testing-only"


class ProductionConfig(BaseConfig):
    """Production environment configuration."""
    DEBUG = False
    TESTING = False
    SESSION_COOKIE_SECURE = True  # Enforce HTTPS-only cookies
    REMEMBER_COOKIE_SECURE = True
    SQLALCHEMY_DATABASE_URI = os.environ.get(
        "DATABASE_URL",
        f"sqlite:///{BACKEND_DIR / 'instance' / 'imageguard_prod.db'}"
    )


config_by_name = {
    "development": DevelopmentConfig,
    "testing": TestingConfig,
    "production": ProductionConfig,
    "default": DevelopmentConfig,
}
