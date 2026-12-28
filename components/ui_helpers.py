"""Shared safe HTML helpers and visual tokens for Sightline AI UI components."""

from __future__ import annotations

import base64
import html
from io import BytesIO
from typing import Any

from PIL import Image, UnidentifiedImageError

from config import ALLOWED_MIME_TYPES, ANALYSIS_MODES


def esc(value: Any) -> str:
    """Safely escape any dynamic string for inclusion in HTML markup."""
    if value is None:
        return ""
    return html.escape(str(value), quote=True)


def render_image_preview_html(
    image_bytes: bytes,
    mime_type: str | None = None,
    *,
    caption: str | None = None,
    alt: str = "Uploaded image preview",
    max_height_px: int = 540,
    compact: bool = False,
) -> str | None:
    """Build a self-contained base64 data-URI preview HTML block from real image bytes.

    Validates bytes with Pillow first so broken/corrupt payloads are rejected cleanly.
    Rendering inline avoids Streamlit 1.59.2's Starlette `/media/` gzip middleware bug
    (`RuntimeError: Expected ASGI message 'http.response.start', but got 'http.response.body'`),
    and never relies on temporary local file paths or external URLs.
    """
    if not image_bytes:
        return None

    try:
        with Image.open(BytesIO(image_bytes)) as img:
            detected_fmt = (img.format or "").upper()
            img.verify()
    except (UnidentifiedImageError, OSError, SyntaxError):
        return None

    resolved_mime = (mime_type or "").strip().lower()
    if not resolved_mime.startswith("image/"):
        resolved_mime = ALLOWED_MIME_TYPES.get(detected_fmt, "image/jpeg")

    b64_payload = base64.b64encode(image_bytes).decode("ascii")
    frame_cls = "sl-img-frame sl-img-frame-compact" if compact else "sl-img-frame"
    img_style = f"max-height:{int(max_height_px)}px;"
    cap_html = (
        f'<figcaption class="sl-img-caption">{esc(caption)}</figcaption>'
        if caption
        else ""
    )

    return (
        f'<figure class="sl-img-figure">'
        f'<div class="{frame_cls}">'
        f'<img src="data:{esc(resolved_mime)};base64,{b64_payload}" '
        f'alt="{esc(alt)}" style="{img_style}" loading="eager" />'
        f'</div>'
        f'{cap_html}'
        f'</figure>'
    )


def confidence_pill(level: str | None) -> str:
    """Render a compact HIGH / MEDIUM / LOW pill badge."""
    normalized = (level or "low").strip().lower()
    if normalized == "high":
        css, label = "sl-pill-high", "HIGH"
    elif normalized == "medium":
        css, label = "sl-pill-medium", "MEDIUM"
    else:
        css, label = "sl-pill-low", "LOW"
    return f'<span class="sl-pill {css}">{label}</span>'


def mode_pill(mode_id: str) -> str:
    """Render a mode badge pill."""
    spec = ANALYSIS_MODES.get(mode_id)  # type: ignore[arg-type]
    label = spec.short_name if spec else mode_id.title()
    return f'<span class="sl-pill sl-pill-mode">{esc(label)}</span>'


def brand_logo_svg(size: int = 34) -> str:
    """Minimal geometric optical-reticle logo for Sightline AI."""
    return (
        f'<svg width="{size}" height="{size}" viewBox="0 0 36 36" fill="none" '
        'xmlns="http://www.w3.org/2000/svg" aria-label="Sightline AI Logo">'
        '<rect width="36" height="36" rx="10" fill="url(#slGrad)" fill-opacity="0.16" '
        'stroke="#7C5CFC" stroke-opacity="0.55" stroke-width="1.2"/>'
        '<path d="M9 14V11C9 9.895 9.895 9 11 9H14" stroke="#A78BFA" stroke-width="1.8" stroke-linecap="round"/>'
        '<path d="M22 9H25C26.105 9 27 9.895 27 11V14" stroke="#A78BFA" stroke-width="1.8" stroke-linecap="round"/>'
        '<path d="M27 22V25C27 26.105 26.105 27 25 27H22" stroke="#A78BFA" stroke-width="1.8" stroke-linecap="round"/>'
        '<path d="M14 27H11C9.895 27 9 26.105 9 25V22" stroke="#A78BFA" stroke-width="1.8" stroke-linecap="round"/>'
        '<path d="M11.5 18C13.3 14.9 15.5 13.4 18 13.4C20.5 13.4 22.7 14.9 24.5 18C22.7 21.1 20.5 22.6 18 22.6C15.5 22.6 13.3 21.1 11.5 18Z" '
        'stroke="#F1F5F9" stroke-width="1.6" stroke-linejoin="round"/>'
        '<circle cx="18" cy="18" r="2.6" fill="#7C5CFC"/>'
        '<defs><linearGradient id="slGrad" x1="0" y1="0" x2="36" y2="36" gradientUnits="userSpaceOnUse">'
        '<stop stop-color="#7C5CFC"/><stop offset="1" stop-color="#4F46E5"/></linearGradient></defs>'
        '</svg>'
    )


def render_field_tile(label: str, field_obj: Any) -> str:
    """Render a structured FieldValue card with value, confidence pill, and visual evidence."""
    if isinstance(field_obj, dict) and "status" in field_obj:
        val = field_obj.get("value")
        status = str(field_obj.get("status", "missing")).lower()
        conf = str(field_obj.get("confidence", "LOW")).upper()
        evidence = field_obj.get("evidence")

        if val is None or str(val).strip() == "":
            placeholder = {
                "missing": "Not present",
                "unreadable": "Unreadable",
                "ambiguous": "Ambiguous",
            }.get(status, "Not available")
            val_html = f'<div class="sl-field-value sl-field-null">{esc(placeholder)}</div>'
        else:
            val_html = f'<div class="sl-field-value">{esc(val)}</div>'

        ev_html = f'<div class="sl-field-evidence">{esc(evidence)}</div>' if evidence else ""
        pill_html = confidence_pill(conf)
    else:
        val_html = (
            f'<div class="sl-field-value">{esc(field_obj)}</div>'
            if field_obj not in (None, "")
            else '<div class="sl-field-value sl-field-null">Not available</div>'
        )
        ev_html = ""
        pill_html = ""

    return (
        '<div class="sl-field-tile">'
        f'<div class="sl-field-top"><span class="sl-field-label">{esc(label)}</span>{pill_html}</div>'
        f"{val_html}{ev_html}"
        "</div>"
    )


def render_html_table(headers: list[str], rows: list[list[str]]) -> str:
    """Render a clean responsive HTML table where caller provides already-escaped or safe cell HTML."""
    head_html = "".join(f"<th>{esc(h)}</th>" for h in headers)
    body_rows: list[str] = []
    for row in rows:
        tds = "".join(f"<td>{cell}</td>" for cell in row)
        body_rows.append(f"<tr>{tds}</tr>")
    return (
        '<div class="sl-table-wrap"><table class="sl-table">'
        f"<thead><tr>{head_html}</tr></thead>"
        f"<tbody>{''.join(body_rows)}</tbody>"
        "</table></div>"
    )
