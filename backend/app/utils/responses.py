"""
responses.py — Standardized API JSON Response Utilities.

Guarantees all JSON responses adhere strictly to the project contract:
{
    "status": "success" | "error",
    "data": <object | list | null>,
    "message": <string | null>
}
"""

from typing import Any, Optional, Tuple
from flask import jsonify, Response


def success_response(
    data: Any = None,
    message: Optional[str] = None,
    status_code: int = 200,
) -> Tuple[Response, int]:
    """Formats a successful JSON response."""
    payload = {
        "status": "success",
        "data": data,
        "message": message,
    }
    return jsonify(payload), status_code


def error_response(
    message: str = "An unexpected error occurred.",
    status_code: int = 400,
    data: Any = None,
) -> Tuple[Response, int]:
    """Formats an error JSON response."""
    payload = {
        "status": "error",
        "data": data,
        "message": message,
    }
    return jsonify(payload), status_code
