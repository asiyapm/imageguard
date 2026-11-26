"""
__init__.py — Application Factory for ImageGuard Flask Backend.
"""

import os
import logging
from pathlib import Path
from typing import Optional

from flask import Flask, request
from werkzeug.exceptions import HTTPException

from backend.app.config import config_by_name
from backend.app.extensions import db, migrate, login_manager, csrf, cors, limiter
from backend.app.utils.responses import error_response
from ml.scripts.inference import ModelUnavailableError


def create_app(config_name: Optional[str] = None) -> Flask:
    """Application factory for ImageGuard backend.

    Args:
        config_name: 'development', 'testing', or 'production'. Defaults to FLASK_ENV or 'development'.

    Returns:
        Configured Flask instance.
    """
    app = Flask(__name__, instance_relative_config=True)

    # 1. Determine environment configuration
    if config_name is None:
        config_name = os.environ.get("FLASK_ENV", "development")

    config_class = config_by_name.get(config_name.lower(), config_by_name["default"])
    app.config.from_object(config_class)

    # Ensure instance and upload folders exist
    os.makedirs(app.instance_path, exist_ok=True)
    os.makedirs(Path(app.config["SQLALCHEMY_DATABASE_URI"].replace("sqlite:///", "")).parent, exist_ok=True)
    os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)

    # 2. Configure Structured Logging
    _configure_logging(app)

    # 3. Initialize Extensions
    db.init_app(app)
    migrate.init_app(app, db)
    login_manager.init_app(app)
    csrf.init_app(app)
    limiter.init_app(app)

    # Automatically create database tables if they do not exist
    with app.app_context():
        db.create_all()

    # CORS configuration with strict single allowed origin
    cors.init_app(
        app,
        resources={r"/api/*": {"origins": app.config["CORS_ORIGIN"]}},
        supports_credentials=True,
    )

    # Flask-Login defaults
    login_manager.session_protection = "strong"

    @login_manager.user_loader
    def load_user(user_id: str):
        from backend.app.models.user import User
        try:
            return db.session.get(User, int(user_id))
        except (ValueError, TypeError):
            return None

    @login_manager.unauthorized_handler
    def unauthorized():
        return error_response("Authentication required to access this resource.", status_code=401)

    # 4. Register Centralized Error Handlers
    _register_error_handlers(app)

    # 5. Register Blueprints
    _register_blueprints(app)

    # 6. Defense-in-depth Security Headers
    @app.after_request
    def set_security_headers(response):
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        response.headers["Content-Security-Policy"] = "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:;"
        return response

    app.logger.info(f"ImageGuard application initialized in '{config_name}' mode.")
    return app


def _configure_logging(app: Flask) -> None:
    """Configures application logging formats."""
    log_level = logging.DEBUG if app.debug else logging.INFO
    formatter = logging.Formatter(
        "[%(asctime)s] %(levelname)s in %(module)s: %(message)s"
    )

    # Console handler
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    stream_handler.setLevel(log_level)

    app.logger.handlers.clear()
    app.logger.addHandler(stream_handler)
    app.logger.setLevel(log_level)


def _register_blueprints(app: Flask) -> None:
    """Registers application blueprints."""
    from backend.app.routes.health import health_bp
    from backend.app.routes.auth import auth_bp
    from backend.app.routes.analysis import analysis_bp
    from backend.app.routes.dashboard import dashboard_bp

    app.register_blueprint(health_bp)
    app.register_blueprint(auth_bp)
    app.register_blueprint(analysis_bp)
    app.register_blueprint(dashboard_bp)


def _register_error_handlers(app: Flask) -> None:
    """Centralizes HTTP and application exceptions into consistent JSON responses."""

    @app.errorhandler(400)
    def handle_bad_request(e):
        description = getattr(e, "description", "Bad Request")
        return error_response(message=description, status_code=400)

    @app.errorhandler(401)
    def handle_unauthorized(e):
        return error_response(message="Authentication required.", status_code=401)

    @app.errorhandler(403)
    def handle_forbidden(e):
        return error_response(message="Permission denied.", status_code=403)

    @app.errorhandler(404)
    def handle_not_found(e):
        return error_response(message="Requested resource not found.", status_code=404)

    @app.errorhandler(405)
    def handle_method_not_allowed(e):
        return error_response(message="Method not allowed for this endpoint.", status_code=405)

    @app.errorhandler(413)
    def handle_payload_too_large(e):
        max_mb = app.config.get("MAX_CONTENT_LENGTH", 10 * 1024 * 1024) // (1024 * 1024)
        return error_response(
            message=f"File exceeds maximum allowed upload size ({max_mb} MB).",
            status_code=413,
        )

    @app.errorhandler(429)
    def handle_rate_limit_exceeded(e):
        return error_response(message="Too many requests. Please slow down.", status_code=429)

    @app.errorhandler(ModelUnavailableError)
    def handle_model_unavailable(e):
        app.logger.error(f"Model Unavailable Error: {e}")
        return error_response(
            message="The ML classification model is currently unavailable.",
            status_code=503,
        )

    @app.errorhandler(HTTPException)
    def handle_http_exception(e):
        return error_response(message=e.description, status_code=e.code)

    @app.errorhandler(Exception)
    def handle_unhandled_exception(e):
        app.logger.exception(f"Unhandled exception on {request.path}: {e}")
        # Never leak internal stack trace in error message
        return error_response(
            message="An internal server error occurred.",
            status_code=500,
        )
