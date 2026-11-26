"""
user.py — User SQLAlchemy Model with Argon2id Password Hashing.

Represents an authenticated user in ImageGuard.
Implements Flask-Login's UserMixin interface.
"""

from datetime import datetime, timezone
from typing import Optional, Dict, Any

from flask_login import UserMixin
from argon2 import PasswordHasher
from argon2.exceptions import VerifyMismatchError, VerificationError, InvalidHashError

from backend.app.extensions import db

# PasswordHasher configured with Argon2id defaults (time_cost=3, memory_cost=65536, parallelism=4)
_hasher = PasswordHasher()


class User(UserMixin, db.Model):
    """User account entity for ImageGuard."""
    __tablename__ = "users"

    id = db.Column(db.Integer, primary_key=True, autoincrement=True)
    username = db.Column(db.String(50), unique=True, nullable=False, index=True)
    email = db.Column(db.String(120), unique=True, nullable=False, index=True)
    password_hash = db.Column(db.String(256), nullable=False)
    created_at = db.Column(
        db.DateTime,
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
    )
    updated_at = db.Column(
        db.DateTime,
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
    )

    # 1:N Relationship with AnalysisHistory
    analyses = db.relationship(
        "AnalysisHistory",
        back_populates="user",
        cascade="all, delete-orphan",
        lazy="dynamic",
    )

    def __init__(self, username: str, email: str, password: Optional[str] = None, **kwargs):
        super().__init__(username=username.strip(), email=email.strip().lower(), **kwargs)
        if password:
            self.set_password(password)

    def set_password(self, password: str) -> None:
        """Hashes the plain-text password using Argon2id."""
        if not password or not isinstance(password, str):
            raise ValueError("Password must be a non-empty string.")
        self.password_hash = _hasher.hash(password)

    def check_password(self, password: str) -> bool:
        """Verifies a plain-text password against the Argon2id hash."""
        if not self.password_hash or not password:
            return False
        try:
            return _hasher.verify(self.password_hash, password)
        except (VerifyMismatchError, VerificationError, InvalidHashError):
            return False

    def to_dict(self) -> Dict[str, Any]:
        """Returns safe user dictionary for JSON API responses (excludes sensitive hashes)."""
        return {
            "id": self.id,
            "username": self.username,
            "email": self.email,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }

    def __repr__(self) -> str:
        return f"<User id={self.id} username='{self.username}' email='{self.email}'>"
