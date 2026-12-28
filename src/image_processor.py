"""Image preprocessing, EXIF orientation handling, safe resizing, and quality diagnostics."""

from __future__ import annotations

from dataclasses import dataclass, field
from io import BytesIO

from PIL import Image, ImageFilter, ImageOps, ImageStat

from config import MAX_IMAGE_DIMENSION, THUMBNAIL_MAX_DIMENSION
from src.validators import ValidatedUpload, validate_image_upload


@dataclass(frozen=True)
class ImageQualityReport:
    """Lightweight pre-flight visual quality heuristics computed locally.

    These are simple pixel-level warnings to help users notice potentially
    blurry, tiny, or poorly exposed images before/alongside model analysis.
    """

    sharpness_score: float
    mean_brightness: float
    contrast_std: float
    warnings: tuple[str, ...] = field(default_factory=tuple)

    @property
    def has_warnings(self) -> bool:
        return len(self.warnings) > 0

    @property
    def status_label(self) -> str:
        if not self.warnings:
            return "Good"
        if len(self.warnings) == 1:
            return "Fair"
        return "Needs Review"


@dataclass(frozen=True)
class ProcessedImage:
    """Validated and preprocessed image ready for Gemini multimodal inference."""

    filename: str
    original_format: str
    mime_type: str
    original_size_bytes: int
    processed_size_bytes: int
    original_width: int
    original_height: int
    processed_width: int
    processed_height: int
    was_resized: bool
    orientation_corrected: bool
    processed_bytes: bytes
    thumbnail_jpeg: bytes
    quality: ImageQualityReport

    @property
    def dimension_label(self) -> str:
        if self.was_resized:
            return (
                f"{self.original_width}×{self.original_height} → "
                f"{self.processed_width}×{self.processed_height} px"
            )
        return f"{self.processed_width}×{self.processed_height} px"


def _compute_quality_report(img: Image.Image) -> ImageQualityReport:
    """Estimate sharpness, brightness, and contrast using pure Pillow filters."""
    # Downscale to a bounded working copy for consistent, fast metrics
    sample = img.convert("L")
    if max(sample.size) > 800:
        sample.thumbnail((800, 800), Image.Resampling.BILINEAR)

    stat = ImageStat.Stat(sample)
    mean_brightness = float(stat.mean[0])
    contrast_std = float(stat.stddev[0])

    # Edge-response variance approximates focus/sharpness without needing OpenCV/NumPy
    edges = sample.filter(ImageFilter.FIND_EDGES)
    edge_stat = ImageStat.Stat(edges)
    sharpness_score = round(float(edge_stat.var[0]), 2)

    warnings: list[str] = []
    width, height = img.size
    if min(width, height) < 350:
        warnings.append(
            f"Low resolution ({width}×{height} px). Fine text or small chart labels may be hard to read."
        )
    if sharpness_score < 120.0:
        warnings.append(
            "Image appears soft or potentially blurry; text extraction may contain uncertain fields."
        )
    if mean_brightness < 45.0:
        warnings.append("Image appears underexposed (very dark), which can reduce readability.")
    elif mean_brightness > 242.0 and contrast_std < 18.0:
        warnings.append("Image appears overexposed or very low contrast.")
    elif contrast_std < 20.0:
        warnings.append("Low visual contrast detected; faint print or pale chart series may be ambiguous.")

    return ImageQualityReport(
        sharpness_score=sharpness_score,
        mean_brightness=round(mean_brightness, 1),
        contrast_std=round(contrast_std, 1),
        warnings=tuple(warnings),
    )


def _create_thumbnail_jpeg(img: Image.Image, max_dim: int = THUMBNAIL_MAX_DIMENSION) -> bytes:
    """Generate a compact JPEG thumbnail suitable for SQLite history storage."""
    thumb = img.copy()
    if thumb.mode in ("RGBA", "LA", "P"):
        background = Image.new("RGB", thumb.size, (15, 23, 42))
        rgba = thumb.convert("RGBA")
        background.paste(rgba, mask=rgba.split()[-1])
        thumb = background
    elif thumb.mode != "RGB":
        thumb = thumb.convert("RGB")

    thumb.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
    buffer = BytesIO()
    thumb.save(buffer, format="JPEG", quality=80, optimize=True)
    return buffer.getvalue()


def _encode_image_bytes(img: Image.Image, target_format: str) -> tuple[bytes, str]:
    """Encode a PIL image cleanly while preserving text crispness."""
    buffer = BytesIO()
    fmt = target_format.upper()

    if fmt == "PNG":
        # Preserve lossless edges for screenshots, charts, and invoices
        if img.mode not in ("RGB", "RGBA", "L", "LA"):
            img = img.convert("RGBA" if "A" in img.getbands() else "RGB")
        img.save(buffer, format="PNG", optimize=True)
        return buffer.getvalue(), "image/png"

    if fmt == "WEBP":
        if img.mode not in ("RGB", "RGBA"):
            img = img.convert("RGBA" if "A" in img.getbands() else "RGB")
        img.save(buffer, format="WEBP", quality=92, method=4)
        return buffer.getvalue(), "image/webp"

    # Default / JPEG: flatten alpha onto crisp white for document readability
    if img.mode in ("RGBA", "LA", "P"):
        background = Image.new("RGB", img.size, (255, 255, 255))
        rgba = img.convert("RGBA")
        background.paste(rgba, mask=rgba.split()[-1])
        rgb = background
    elif img.mode != "RGB":
        rgb = img.convert("RGB")
    else:
        rgb = img

    rgb.save(buffer, format="JPEG", quality=92, optimize=True)
    return buffer.getvalue(), "image/jpeg"


def process_image_bytes(
    file_bytes: bytes,
    filename: str | None = None,
    declared_mime: str | None = None,
    max_dimension: int = MAX_IMAGE_DIMENSION,
) -> ProcessedImage:
    """Validate, orient, safely resize, and encode an uploaded image.

    Returns a ProcessedImage containing both optimized bytes for Gemini API
    calls and a compact JPEG thumbnail for local session history.
    """
    validated: ValidatedUpload = validate_image_upload(
        file_bytes=file_bytes,
        filename=filename,
        declared_mime=declared_mime,
    )

    with Image.open(BytesIO(file_bytes)) as raw_img:
        # Check EXIF orientation tag before transposing
        exif_orientation = 1
        try:
            exif = raw_img.getexif()
            exif_orientation = int(exif.get(274, 1)) if exif else 1
        except Exception:
            exif_orientation = 1

        oriented = ImageOps.exif_transpose(raw_img)
        orientation_corrected = exif_orientation not in (1, 0)

        # Ensure full pixel buffer is loaded inside the context manager
        oriented.load()
        orig_w, orig_h = oriented.size

        # Resize excessively large images safely without upscaling smaller ones
        was_resized = False
        working = oriented
        if max(orig_w, orig_h) > max_dimension:
            working = oriented.copy()
            working.thumbnail((max_dimension, max_dimension), Image.Resampling.LANCZOS)
            was_resized = True

        proc_w, proc_h = working.size
        quality = _compute_quality_report(working)
        thumbnail_jpeg = _create_thumbnail_jpeg(working)

        # If we didn't resize or re-orient, we can still keep original bytes if already compact
        if not was_resized and not orientation_corrected:
            processed_bytes = file_bytes
            mime_type = validated.mime_type
        else:
            processed_bytes, mime_type = _encode_image_bytes(working, validated.detected_format)

    return ProcessedImage(
        filename=validated.safe_filename,
        original_format=validated.detected_format,
        mime_type=mime_type,
        original_size_bytes=validated.size_bytes,
        processed_size_bytes=len(processed_bytes),
        original_width=validated.width,
        original_height=validated.height,
        processed_width=proc_w,
        processed_height=proc_h,
        was_resized=was_resized,
        orientation_corrected=orientation_corrected,
        processed_bytes=processed_bytes,
        thumbnail_jpeg=thumbnail_jpeg,
        quality=quality,
    )
