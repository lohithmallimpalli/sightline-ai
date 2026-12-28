"""Input validation utilities for uploaded images and user prompts."""

from __future__ import annotations

import re
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

from PIL import Image, UnidentifiedImageError

from config import (
    ALLOWED_EXTENSIONS,
    ALLOWED_MIME_TYPES,
    MAX_FILE_SIZE_BYTES,
    MAX_FILE_SIZE_MB,
    MAX_PROMPT_LENGTH,
)

# Guard against decompression bomb attacks on untrusted uploads
Image.MAX_IMAGE_PIXELS = 40_000_000


class ValidationError(ValueError):
    """Raised when an uploaded image or user input fails validation."""


@dataclass(frozen=True)
class ValidatedUpload:
    """Metadata returned after validating raw uploaded image bytes."""

    safe_filename: str
    detected_format: str
    mime_type: str
    size_bytes: int
    width: int
    height: int


def sanitize_filename(filename: str | None) -> str:
    """Strip directory traversal and unsafe characters from an upload filename."""
    raw = Path(filename or "uploaded_image.png").name
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", raw).strip("._")
    if not cleaned:
        return "uploaded_image.png"
    # Limit filename length
    if len(cleaned) > 120:
        stem = Path(cleaned).stem[:100]
        suffix = Path(cleaned).suffix[:16]
        cleaned = f"{stem}{suffix}"
    return cleaned


def validate_image_upload(
    file_bytes: bytes,
    filename: str | None = None,
    declared_mime: str | None = None,
) -> ValidatedUpload:
    """Validate uploaded image bytes, extension, size, and actual image header.

    Raises ValidationError with a clear user-facing message on failure.
    """
    if not file_bytes:
        raise ValidationError("The uploaded file is empty. Please choose a valid image.")

    size_bytes = len(file_bytes)
    if size_bytes > MAX_FILE_SIZE_BYTES:
        actual_mb = size_bytes / (1024 * 1024)
        raise ValidationError(
            f"Image exceeds the {MAX_FILE_SIZE_MB} MB limit ({actual_mb:.1f} MB uploaded). "
            "Please compress or resize the image and try again."
        )

    safe_name = sanitize_filename(filename)
    ext = Path(safe_name).suffix.lower()
    if ext and ext not in ALLOWED_EXTENSIONS:
        allowed_str = ", ".join(e.lstrip(".").upper() for e in ALLOWED_EXTENSIONS)
        raise ValidationError(
            f"Unsupported file type '{ext}'. Supported formats are: {allowed_str}."
        )

    # Verify actual image signature & dimensions (never trust extension alone)
    try:
        with Image.open(BytesIO(file_bytes)) as img:
            detected_format = (img.format or "").upper()
            width, height = img.size
            # verify() detects truncated or corrupted headers without loading full pixels
            img.verify()
    except Image.DecompressionBombError as exc:
        raise ValidationError(
            "Image resolution is excessively large and was rejected for safety. "
            "Please upload a smaller image."
        ) from exc
    except (UnidentifiedImageError, OSError, SyntaxError) as exc:
        raise ValidationError(
            "The uploaded file could not be decoded as a valid image. "
            "It may be corrupted or not an image file."
        ) from exc

    if detected_format not in ALLOWED_MIME_TYPES:
        allowed_str = ", ".join(sorted({"PNG", "JPG/JPEG", "WEBP"}))
        raise ValidationError(
            f"Detected image format '{detected_format or 'unknown'}' is not supported. "
            f"Please upload one of: {allowed_str}."
        )

    if width < 16 or height < 16:
        raise ValidationError(
            f"Image dimensions ({width}×{height} px) are too small for reliable visual analysis."
        )

    # Reject clearly mismatched declared MIME types when present (ignore generic octet-stream)
    canonical_mime = ALLOWED_MIME_TYPES[detected_format]
    if declared_mime:
        normalized_declared = declared_mime.strip().lower()
        if normalized_declared and normalized_declared != "application/octet-stream":
            valid_aliases = {canonical_mime}
            if canonical_mime == "image/jpeg":
                valid_aliases.add("image/jpg")
            if normalized_declared not in valid_aliases and not normalized_declared.startswith("image/"):
                raise ValidationError(
                    f"Declared file type ({normalized_declared}) does not match an image."
                )

    return ValidatedUpload(
        safe_filename=safe_name,
        detected_format="JPEG" if detected_format == "JPG" else detected_format,
        mime_type=canonical_mime,
        size_bytes=size_bytes,
        width=width,
        height=height,
    )


def validate_prompt(prompt: str | None, *, required: bool = False) -> str:
    """Validate and normalize a user prompt or analysis instruction."""
    cleaned = (prompt or "").strip()
    if required and not cleaned:
        raise ValidationError("Please enter a question or instruction for this analysis.")
    if len(cleaned) > MAX_PROMPT_LENGTH:
        raise ValidationError(
            f"Your question is too long ({len(cleaned)} characters). "
            f"Please keep it under {MAX_PROMPT_LENGTH} characters."
        )
    return cleaned


def format_file_size(size_bytes: int) -> str:
    """Format byte size into a human-readable string."""
    if size_bytes < 1024:
        return f"{size_bytes} B"
    if size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.1f} KB"
    return f"{size_bytes / (1024 * 1024):.2f} MB"
