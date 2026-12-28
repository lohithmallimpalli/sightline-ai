"""Unit tests for EXIF orientation, resizing, thumbnailing, and quality diagnostics."""

from io import BytesIO

from PIL import Image, ImageDraw

from components.ui_helpers import render_image_preview_html
from src.image_processor import process_image_bytes


def _create_patterned_image(size: tuple[int, int], fmt: str = "PNG") -> bytes:
    img = Image.new("RGB", size, color=(245, 247, 250))
    draw = ImageDraw.Draw(img)
    for i in range(0, size[0], 24):
        draw.line([(i, 0), (i, size[1])], fill=(20, 30, 50), width=2)
    draw.rectangle([20, 20, size[0] - 20, size[1] - 20], outline=(124, 92, 252), width=4)
    buf = BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


def test_resizes_excessively_large_image_preserving_aspect() -> None:
    raw = _create_patterned_image((3200, 1600), fmt="PNG")
    processed = process_image_bytes(raw, filename="large_invoice.png", max_dimension=1600)
    assert processed.was_resized is True
    assert processed.processed_width == 1600
    assert processed.processed_height == 800
    assert processed.original_width == 3200
    assert processed.original_height == 1600
    assert len(processed.thumbnail_jpeg) > 0


def test_does_not_upscale_small_image() -> None:
    raw = _create_patterned_image((600, 400), fmt="WEBP")
    processed = process_image_bytes(raw, filename="menu.webp", max_dimension=2048)
    assert processed.was_resized is False
    assert processed.processed_width == 600
    assert processed.processed_height == 400
    assert processed.mime_type == "image/webp"


def test_exif_orientation_tag_is_corrected() -> None:
    img = Image.new("RGB", (600, 300), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.rectangle([10, 10, 200, 290], fill=(10, 10, 10))
    exif = img.getexif()
    exif[274] = 6  # Rotate 90 degrees CW
    buf = BytesIO()
    img.save(buf, format="JPEG", exif=exif.tobytes())

    processed = process_image_bytes(buf.getvalue(), filename="phone_photo.jpg")
    assert processed.orientation_corrected is True
    assert processed.processed_width == 300
    assert processed.processed_height == 600


def test_quality_diagnostics_flag_dark_and_blurry_image() -> None:
    dark_img = Image.new("RGB", (200, 200), color=(10, 10, 12))
    buf = BytesIO()
    dark_img.save(buf, format="PNG")
    processed = process_image_bytes(buf.getvalue(), filename="dark_blurry.png")
    assert processed.quality.has_warnings is True
    assert processed.quality.status_label == "Needs Review"
    joined = " ".join(processed.quality.warnings).lower()
    assert "resolution" in joined or "low" in joined
    assert "dark" in joined or "underexposed" in joined


def test_inline_image_preview_renders_real_data_uri_and_rejects_corrupt() -> None:
    raw = _create_patterned_image((404, 760), fmt="JPEG")
    processed = process_image_bytes(raw, filename="images-2.jpeg")
    html_out = render_image_preview_html(
        processed.processed_bytes,
        processed.mime_type,
        caption="images-2.jpeg — 404×760 px",
    )
    assert html_out is not None
    assert 'src="data:image/jpeg;base64,' in html_out
    assert "images-2.jpeg" in html_out
    # Corrupt bytes must return None instead of emitting a broken <img>
    assert render_image_preview_html(b"not-an-image", "image/jpeg") is None
