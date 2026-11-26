"""
auth.py — Authentication Blueprint for ImageGuard.

Provides user registration, login, logout, session verification, and CSRF token endpoints.
Uses Flask-Login session management and Argon2id password verification.
"""

from flask import Blueprint, request, session, current_app
from flask_login import login_user, logout_user, current_user, login_required
from flask_wtf.csrf import generate_csrf
from marshmallow import ValidationError
from sqlalchemy import or_

from backend.app.extensions import db, limiter
from backend.app.models.user import User
from backend.app.schemas.auth import register_schema, login_schema
from backend.app.utils.responses import success_response, error_response

auth_bp = Blueprint("auth", __name__, url_prefix="/api/auth")


@auth_bp.route("/register", methods=["POST"])
@limiter.limit("10 per minute")
def register():
    """Registers a new user and logs them in."""
    json_data = request.get_json(silent=True)
    if not json_data:
        return error_response("Request body must be valid JSON.", status_code=400)

    try:
        data = register_schema.load(json_data)
    except ValidationError as err:
        first_error_msg = next(iter(err.messages.values()))[0] if err.messages else "Invalid registration data."
        return error_response(first_error_msg, status_code=400, details=err.messages)

    # Check for existing email (case-insensitive)
    existing_email = db.session.execute(
        db.select(User).filter_by(email=data["email"].lower())
    ).scalar_one_or_none()
    if existing_email:
        return error_response("An account with this email address already exists.", status_code=409)

    # Check for existing username (case-insensitive)
    existing_username = db.session.execute(
        db.select(User).filter_by(username=data["username"])
    ).scalar_one_or_none()
    if existing_username:
        return error_response("This username is already taken.", status_code=409)

    # Create new user
    user = User(
        username=data["username"],
        email=data["email"],
        password=data["password"],
    )
    db.session.add(user)
    db.session.commit()

    # Automatically establish authenticated session
    login_user(user, remember=False)

    return success_response(
        data={"id": user.id, "username": user.username, "email": user.email},
        message="Registration successful.",
        status_code=201,
    )


@auth_bp.route("/login", methods=["POST"])
@limiter.limit("10 per minute")
def login():
    """Authenticates user credentials and starts a session."""
    json_data = request.get_json(silent=True)
    if not json_data:
        return error_response("Request body must be valid JSON.", status_code=400)

    try:
        data = login_schema.load(json_data)
    except ValidationError as err:
        first_error_msg = next(iter(err.messages.values()))[0] if err.messages else "Invalid credentials."
        return error_response(first_error_msg, status_code=400, details=err.messages)

    identifier = data["email"].strip()
    password = data["password"]

    # Look up user by email or username
    user = db.session.execute(
        db.select(User).where(
            or_(
                User.email == identifier.lower(),
                User.username == identifier,
            )
        )
    ).scalar_one_or_none()

    if not user or not user.check_password(password):
        return error_response("Invalid email/username or password.", status_code=401)

    login_user(user, remember=False)

    return success_response(
        data={"id": user.id, "username": user.username, "email": user.email},
        message="Login successful.",
        status_code=200,
    )


@auth_bp.route("/logout", methods=["POST"])
def logout():
    """Ends the current user session."""
    logout_user()
    session.clear()

    resp, status_code = success_response(
        data=None,
        message="Logged out successfully.",
        status_code=200,
    )
    resp.delete_cookie(current_app.config.get("SESSION_COOKIE_NAME", "session"))
    resp.delete_cookie(current_app.config.get("REMEMBER_COOKIE_NAME", "remember_token"))
    return resp, status_code


@auth_bp.route("/me", methods=["GET"])
@login_required
def get_current_user():
    """Returns the currently authenticated user's profile."""
    return success_response(
        data={"id": current_user.id, "username": current_user.username, "email": current_user.email},
        message=None,
        status_code=200,
    )


@auth_bp.route("/csrf-token", methods=["GET"])
def get_csrf_token():
    """Provides a fresh CSRF token for single-page applications."""
    token = generate_csrf()
    return success_response(
        data={"csrf_token": token},
        message="CSRF token generated.",
        status_code=200,
    )
