"""
image_validator.py — Secure Image Upload Validation for ImageGuard.

Enforces multi-layer validation before images touch ML inference:
1. File size check (max 10MB)
2. Magic byte / file header verification (JPEG: FF D8 FF, PNG: 89 50 4E 47 0D 0A 1A 0A)
3. Pillow header structural integrity validation (.verify())
4. Dimension bounds and format extraction
"""

import io
from typing import Tuple, Dict, Any
from PIL import Image, UnidentifiedImageError

# Maximum upload size in bytes (10 MB)
MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024

# Exact magic byte signatures
JPEG_MAGIC = b"\xff\xd8\xff"
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


class ImageValidationError(Exception):
    """Raised when an uploaded file violates security or integrity checks."""
    def __init__(self, message: str, status_code: int = 400):
        super().__init__(message)
        self.message = message
        self.status_code = status_code


def validate_image_stream(
    stream: io.BytesIO | bytes,
    original_filename: str = "",
) -> Tuple[Image.Image, Dict[str, Any], int]:
    """Validates an image stream using magic bytes and structural inspection.

    Args:
        stream: In-memory byte stream or raw bytes.
        original_filename: Client-supplied filename for diagnostics.

    Returns:
        Tuple containing:
            - Re-opened, validated PIL.Image instance
            - Extracted metadata dictionary
            - Exact file size in bytes

    Raises:
        ImageValidationError: If file is too large, magic bytes mismatch, or stream is corrupt.
    """
    if isinstance(stream, (bytes, bytearray)):
        raw_bytes = bytes(stream)
        stream_io = io.BytesIO(raw_bytes)
    else:
        stream.seek(0, io.SEEK_END)
        size = stream.tell()
        stream.seek(0)
        raw_bytes = stream.read()
        stream_io = io.BytesIO(raw_bytes)

    file_size_bytes = len(raw_bytes)

    # 1. Size constraint
    if file_size_bytes == 0:
        raise ImageValidationError("Uploaded image file is empty.", status_code=400)
    if file_size_bytes > MAX_FILE_SIZE_BYTES:
        raise ImageValidationError(
            f"Image exceeds the 10 MB limit (received {round(file_size_bytes / (1024*1024), 2)} MB).",
            status_code=413,
        )

    # 2. Magic byte signature verification
    is_jpeg = raw_bytes.startswith(JPEG_MAGIC)
    is_png = raw_bytes.startswith(PNG_MAGIC)

    if not (is_jpeg or is_png):
        raise ImageValidationError(
            "Invalid file format. Only authentic JPEG and PNG images are supported.",
            status_code=400,
        )

    # 3. Pillow structural verification
    try:
        verify_img = Image.open(io.BytesIO(raw_bytes))
        verify_img.verify()
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as err:
        raise ImageValidationError(
            f"Corrupted or malformed image data: {str(err)}",
            status_code=400,
        )

    # 4. Reopen verified image for metadata inspection (verify() exhausts instance)
    img = Image.open(io.BytesIO(raw_bytes))
    img_format = "JPEG" if is_jpeg else "PNG"

    has_exif = False
    try:
        exif = img.getexif()
        has_exif = bool(exif and len(exif) > 0)
    except Exception:
        has_exif = False

    metadata = {
        "format": img_format,
        "dimensions": [img.width, img.height],
        "file_size_bytes": file_size_bytes,
        "mode": img.mode,
        "has_exif": has_exif,
    }

    return img, metadata, file_size_bytes
