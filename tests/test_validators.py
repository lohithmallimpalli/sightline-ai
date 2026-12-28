"""Unit tests for image upload and prompt validation."""

from io import BytesIO

import pytest
from PIL import Image

from config import MAX_FILE_SIZE_BYTES, MAX_PROMPT_LENGTH
from src.validators import (
    ValidationError,
    format_file_size,
    sanitize_filename,
    validate_image_upload,
    validate_prompt,
)


def _make_image_bytes(fmt: str = "PNG", size: tuple[int, int] = (200, 150)) -> bytes:
    img = Image.new("RGB", size, color=(30, 60, 120))
    buf = BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


@pytest.mark.parametrize(
    "fmt,filename,expected_mime",
    [
        ("PNG", "receipt.png", "image/png"),
        ("JPEG", "invoice.jpg", "image/jpeg"),
        ("JPEG", "bill.jpeg", "image/jpeg"),
        ("WEBP", "menu.webp", "image/webp"),
    ],
)
def test_validate_supported_formats(fmt: str, filename: str, expected_mime: str) -> None:
    raw = _make_image_bytes(fmt=fmt)
    result = validate_image_upload(raw, filename=filename, declared_mime=expected_mime)
    assert result.mime_type == expected_mime
    assert result.width == 200
    assert result.height == 150
    assert result.size_bytes == len(raw)


def test_validate_rejects_empty_file() -> None:
    with pytest.raises(ValidationError, match="empty"):
        validate_image_upload(b"", filename="empty.png")


def test_validate_rejects_oversized_file() -> None:
    oversized = b"x" * (MAX_FILE_SIZE_BYTES + 10)
    with pytest.raises(ValidationError, match="limit"):
        validate_image_upload(oversized, filename="huge.png")


def test_validate_rejects_unsupported_extension() -> None:
    raw = _make_image_bytes("PNG")
    with pytest.raises(ValidationError, match="Unsupported file type"):
        validate_image_upload(raw, filename="document.pdf")


def test_validate_rejects_corrupt_bytes() -> None:
    with pytest.raises(ValidationError, match="could not be decoded"):
        validate_image_upload(b"not a real image payload", filename="fake.png")


def test_validate_rejects_tiny_image() -> None:
    raw = _make_image_bytes("PNG", size=(8, 8))
    with pytest.raises(ValidationError, match="too small"):
        validate_image_upload(raw, filename="tiny.png")


def test_sanitize_filename_strips_traversal() -> None:
    assert sanitize_filename("../../etc/passwd.png") == "passwd.png"
    assert sanitize_filename("my receipt (1)!.jpg") == "my_receipt_1_.jpg"
    assert sanitize_filename("") == "uploaded_image.png"


def test_validate_prompt_rules() -> None:
    assert validate_prompt("  What is the total?  ", required=True) == "What is the total?"
    assert validate_prompt("", required=False) == ""
    with pytest.raises(ValidationError, match="enter a question"):
        validate_prompt("   ", required=True)
    with pytest.raises(ValidationError, match="too long"):
        validate_prompt("a" * (MAX_PROMPT_LENGTH + 1))


def test_format_file_size() -> None:
    assert format_file_size(512) == "512 B"
    assert format_file_size(2048) == "2.0 KB"
    assert format_file_size(2 * 1024 * 1024) == "2.00 MB"
