"""
auth.py — Marshmallow Validation Schemas for Authentication.
"""

import re
from marshmallow import Schema, fields, validate, validates, ValidationError


def _validate_password_complexity(password: str) -> None:
    """Enforces: min 8 chars, 1 upper, 1 lower, 1 digit, 1 special character."""
    if len(password) < 8:
        raise ValidationError("Password must be at least 8 characters long.")
    if len(password) > 128:
        raise ValidationError("Password cannot exceed 128 characters.")
    if not re.search(r"[A-Z]", password):
        raise ValidationError("Password must contain at least one uppercase letter.")
    if not re.search(r"[a-z]", password):
        raise ValidationError("Password must contain at least one lowercase letter.")
    if not re.search(r"\d", password):
        raise ValidationError("Password must contain at least one digit.")
    if not re.search(r"""[!@#$%^&*(),.?":{}|<>\-_+=\[\]\\\/~`';]""", password):
        raise ValidationError("Password must contain at least one special character.")


class RegisterSchema(Schema):
    """Validates user registration input."""
    username = fields.String(
        required=True,
        validate=[
            validate.Length(min=3, max=50, error="Username must be between 3 and 50 characters."),
            validate.Regexp(
                r"^[a-zA-Z0-9_]+$",
                error="Username may only contain letters, numbers, and underscores.",
            ),
        ],
    )
    email = fields.Email(
        required=True,
        validate=validate.Length(max=120, error="Email cannot exceed 120 characters."),
    )
    password = fields.String(
        required=True,
        validate=_validate_password_complexity,
    )


class LoginSchema(Schema):
    """Validates login credentials."""
    email = fields.String(
        required=True,
        error_messages={"required": "Email or username is required."},
    )
    password = fields.String(
        required=True,
        error_messages={"required": "Password is required."},
    )


class UserResponseSchema(Schema):
    """Serializes public user details."""
    id = fields.Integer(dump_only=True)
    username = fields.String(dump_only=True)
    email = fields.String(dump_only=True)
    created_at = fields.DateTime(dump_only=True)


register_schema = RegisterSchema()
login_schema = LoginSchema()
user_response_schema = UserResponseSchema()
