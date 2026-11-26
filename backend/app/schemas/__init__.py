"""
schemas package — Exposes Marshmallow validation and serialization schemas.
"""

from backend.app.schemas.auth import (
    register_schema,
    login_schema,
    user_response_schema,
    RegisterSchema,
    LoginSchema,
    UserResponseSchema,
)

__all__ = [
    "register_schema",
    "login_schema",
    "user_response_schema",
    "RegisterSchema",
    "LoginSchema",
    "UserResponseSchema",
]
