"""Centralized configuration for Sightline AI.

All model identifiers, validation limits, supported file types, analysis mode
metadata, and application paths are defined here so nothing is hardcoded across
multiple modules.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv

# Base directories
BASE_DIR = Path(__file__).resolve().parent
ENV_PATH = BASE_DIR / ".env"
DATA_DIR = BASE_DIR / "data"
REPORTS_DIR = BASE_DIR / "reports"
TEST_IMAGES_DIR = BASE_DIR / "test_images"
STYLES_DIR = BASE_DIR / "styles"
DB_PATH = DATA_DIR / "sightline.db"

_PLACEHOLDER_KEYS = frozenset({"", "your_gemini_api_key_here", "your_api_key_here", "replace_me"})
_last_env_mtime_ns: int | None = None


def _is_placeholder(value: str | None) -> bool:
    return (value or "").strip().lower() in _PLACEHOLDER_KEYS


def load_environment(*, force_reload: bool = False) -> bool:
    """Load environment variables from the project root `.env` file.

    Returns True if the root `.env` file exists. Re-reads `.env` automatically
    whenever its modification time changes so Streamlit picks up edits cleanly.
    Never logs or prints secret values.
    """
    global _last_env_mtime_ns
    if not ENV_PATH.exists():
        _last_env_mtime_ns = None
        return False

    try:
        current_mtime_ns = ENV_PATH.stat().st_mtime_ns
    except OSError:
        current_mtime_ns = None

    file_changed = current_mtime_ns != _last_env_mtime_ns
    # Also reload if GEMINI_API_KEY is currently missing or placeholder in os.environ
    key_missing_in_env = _is_placeholder(os.getenv("GEMINI_API_KEY"))

    if force_reload or file_changed or key_missing_in_env:
        # Respect explicit non-empty shell env vars unless `.env` itself was just modified
        should_override = force_reload or (file_changed and _last_env_mtime_ns is not None)
        load_dotenv(dotenv_path=ENV_PATH, override=should_override)
        # If an empty/placeholder shell variable blocked load_dotenv(override=False), replace it
        if not should_override and _is_placeholder(os.getenv("GEMINI_API_KEY")):
            load_dotenv(dotenv_path=ENV_PATH, override=True)
        _last_env_mtime_ns = current_mtime_ns

    return True


def get_env_file_mtime_ns() -> int | None:
    """Return modification timestamp of the root `.env` file, if present."""
    if not ENV_PATH.exists():
        return None
    try:
        return ENV_PATH.stat().st_mtime_ns
    except OSError:
        return None


# Load environment variables immediately on module import
load_environment()

# Application identity
APP_NAME = "Sightline AI"
APP_TAGLINE = "Multimodal Visual Intelligence & Document Analysis Platform"
APP_VERSION = "1.0.0"
AUTHOR_NAME = "Lohith Mallimpalli"

# ---------------------------------------------------------------------------
# AI Model Configuration (Single Source of Truth)
# ---------------------------------------------------------------------------
DEFAULT_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-3.8-flash").strip() or "gemini-3.8-flash"
DEFAULT_FALLBACK_MODEL: str = os.getenv("GEMINI_FALLBACK_MODEL", "gemini-3.5-flash-lite").strip()

# Curated vision-capable Gemini models available for easy switching in Settings
SUPPORTED_MODELS: dict[str, dict[str, str]] = {
    "gemini-3.8-flash": {
        "label": "Gemini 3.8 Flash",
        "description": "Default primary model — high-accuracy multimodal reasoning and structured extraction.",
    },
    "gemini-3.5-flash-lite": {
        "label": "Gemini 3.5 Flash-Lite",
        "description": "Default fallback model — fast, lower-latency vision model ideal when primary hits 503 demand spikes.",
    },
}

# Media resolution tiers supported by google-genai
MediaResolutionKey = Literal["low", "medium", "high"]
MEDIA_RESOLUTION_OPTIONS: dict[MediaResolutionKey, dict[str, str]] = {
    "high": {
        "label": "High Detail",
        "description": "Best for receipts, invoices, small text, dense menus, and charts.",
    },
    "medium": {
        "label": "Balanced",
        "description": "Good balance of detail, speed, and token usage.",
    },
    "low": {
        "label": "Fast / Overview",
        "description": "Lowest token usage; suited for broad visual scene questions.",
    },
}
DEFAULT_MEDIA_RESOLUTION: MediaResolutionKey = "high"

# API reliability settings
REQUEST_TIMEOUT_SECONDS = int(os.getenv("GEMINI_TIMEOUT_SECONDS", "90"))
MAX_API_RETRIES = 2  # Maximum retries on the primary model before optional fallback
RETRY_BACKOFF_BASE_SECONDS = 1.5  # Exponential backoff: 1.5s, 3.0s
RETRY_ELIGIBLE_HTTP_CODES: frozenset[int] = frozenset({500, 502, 503})
RETRY_ELIGIBLE_STATUSES: frozenset[str] = frozenset({"INTERNAL", "UNAVAILABLE"})
FALLBACK_ELIGIBLE_HTTP_CODES: frozenset[int] = frozenset({500, 502, 503, 504})
FALLBACK_ELIGIBLE_STATUSES: frozenset[str] = frozenset({"INTERNAL", "UNAVAILABLE", "DEADLINE_EXCEEDED"})
DEFAULT_TEMPERATURE = 0.1

# ---------------------------------------------------------------------------
# Image Upload & Processing Limits
# ---------------------------------------------------------------------------
ALLOWED_EXTENSIONS: tuple[str, ...] = (".png", ".jpg", ".jpeg", ".webp")
ALLOWED_STREAMLIT_TYPES: list[str] = ["png", "jpg", "jpeg", "webp"]
ALLOWED_MIME_TYPES: dict[str, str] = {
    "PNG": "image/png",
    "JPEG": "image/jpeg",
    "JPG": "image/jpeg",
    "WEBP": "image/webp",
}

MAX_FILE_SIZE_MB = 15
MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024
MAX_IMAGE_DIMENSION = 2048  # Preserves readability of dense text while avoiding oversized payloads
THUMBNAIL_MAX_DIMENSION = 480
MAX_PROMPT_LENGTH = 2000


# ---------------------------------------------------------------------------
# Analysis Mode Registry
# ---------------------------------------------------------------------------
AnalysisModeId = Literal["receipt", "invoice", "bill", "menu", "chart", "custom"]


@dataclass(frozen=True)
class AnalysisModeSpec:
    """Metadata describing a supported visual analysis mode."""

    id: AnalysisModeId
    name: str
    short_name: str
    badge: str
    description: str
    default_prompt: str
    example_prompts: tuple[str, ...]
    extracted_highlights: tuple[str, ...]
    default_resolution: MediaResolutionKey = "high"


ANALYSIS_MODES: dict[AnalysisModeId, AnalysisModeSpec] = {
    "receipt": AnalysisModeSpec(
        id="receipt",
        name="Receipt Intelligence",
        short_name="Receipt",
        badge="REC",
        description="Extract merchant metadata, timestamps, itemized purchases, tax, subtotal, totals, and payment details.",
        default_prompt="Extract all readable receipt details including merchant, date, line items, tax, subtotal, final total, and payment method. Flag any faded or unreadable values.",
        example_prompts=(
            "Extract all line items, taxes, and verify whether the total matches the subtotal plus tax.",
            "List purchased items with unit prices and quantities. Flag any smudged values.",
            "What payment method, date, and store location are visible on this receipt?",
        ),
        extracted_highlights=("Merchant & Date", "Line Items & Qty", "Tax & Totals", "Payment Method"),
        default_resolution="high",
    ),
    "invoice": AnalysisModeSpec(
        id="invoice",
        name="Invoice Intelligence",
        short_name="Invoice",
        badge="INV",
        description="Parse invoice numbers, seller and customer details, dates, line items, tax breakdown, and payment status.",
        default_prompt="Extract structured invoice details including invoice number, seller/customer details, dates, line items, tax, total amount, and payment status only if explicitly visible.",
        example_prompts=(
            "Extract invoice number, due date, seller, buyer, and all line items.",
            "Check if payment status is explicitly stated and summarize total charges.",
            "Identify any missing, blank, or illegible invoice fields.",
        ),
        extracted_highlights=("Invoice # & Dates", "Seller & Customer", "Line Items", "Tax & Status"),
        default_resolution="high",
    ),
    "bill": AnalysisModeSpec(
        id="bill",
        name="Bill Analyzer",
        short_name="Bill",
        badge="BIL",
        description="Analyze utility bills and account statements for billing periods, meter readings, usage, charges, and due dates.",
        default_prompt="Analyze this utility bill or statement. Extract provider, billing period, previous/current meter readings, consumption, itemized charges, fees, total payable, and due date without inventing missing values.",
        example_prompts=(
            "Summarize the billing period, consumption, charges, fees, and due date.",
            "Extract previous and current meter readings and verify total consumption if visible.",
            "Highlight any additional fees, surcharges, or unclear line items.",
        ),
        extracted_highlights=("Provider & Period", "Meter Readings", "Charges & Fees", "Total Payable"),
        default_resolution="high",
    ),
    "menu": AnalysisModeSpec(
        id="menu",
        name="Menu Intelligence",
        short_name="Menu",
        badge="MNU",
        description="Structure food categories, dish names, prices, descriptions, and explicit vegetarian or non-vegetarian labels.",
        default_prompt="Extract menu categories, dishes, prices, descriptions, and vegetarian/non-vegetarian labels ONLY where explicitly indicated on the menu.",
        example_prompts=(
            "List all dishes grouped by category with prices and descriptions.",
            "Which items are explicitly marked vegetarian or vegan?",
            "Find the lowest and highest priced dishes readable on this menu.",
        ),
        extracted_highlights=("Categories", "Dishes & Prices", "Descriptions", "Explicit Dietary Labels"),
        default_resolution="high",
    ),
    "chart": AnalysisModeSpec(
        id="chart",
        name="Chart & Graph Analyst",
        short_name="Chart",
        badge="CHT",
        description="Interpret bar, line, and pie charts, trends, comparisons, and conclusions without inventing unclear values.",
        default_prompt="Analyze this chart or graph. Identify chart type, axes/legend, key trends, highest/lowest values, and conclusions. Never invent exact numbers if gridlines or labels are unclear.",
        example_prompts=(
            "What is the highest value, lowest value, and overall trend visible?",
            "Compare the top two categories and state the difference only if clearly readable.",
            "What key conclusion can be drawn, and which values are only approximate?",
        ),
        extracted_highlights=("Chart Type & Axes", "Trends & Outliers", "Grounded Values", "Conclusions"),
        default_resolution="high",
    ),
    "custom": AnalysisModeSpec(
        id="custom",
        name="Custom Visual Q&A",
        short_name="Custom",
        badge="VQA",
        description="Ask any natural-language question about diagrams, screenshots, documents, or real-world images.",
        default_prompt="Analyze the visible content carefully and answer the user's question with grounded visual evidence. State clearly what cannot be determined from the image.",
        example_prompts=(
            "What information is most important in this image?",
            "Find any visible errors, inconsistencies, or missing details in this diagram.",
            "Extract all readable text and explain how the visual elements relate.",
        ),
        extracted_highlights=("Direct Answer", "Readable Text", "Relationships", "Evidence & Caveats"),
        default_resolution="medium",
    ),
}

MODE_ORDER: tuple[AnalysisModeId, ...] = ("receipt", "invoice", "bill", "menu", "chart", "custom")


# ---------------------------------------------------------------------------
# Security Helpers (Never expose secret values)
# ---------------------------------------------------------------------------
def get_api_key() -> str | None:
    """Return GEMINI_API_KEY from environment for server-side SDK calls only."""
    load_environment()
    key = os.getenv("GEMINI_API_KEY", "").strip()
    if _is_placeholder(key):
        return None
    return key


def get_configured_model() -> str:
    """Return the configured primary Gemini model from the root `.env` or environment."""
    load_environment()
    return os.getenv("GEMINI_MODEL", "gemini-3.8-flash").strip() or "gemini-3.8-flash"


def get_fallback_model() -> str | None:
    """Return the configured fallback Gemini model, or None if disabled."""
    load_environment()
    raw = os.getenv("GEMINI_FALLBACK_MODEL", DEFAULT_FALLBACK_MODEL).strip()
    if not raw or raw.lower() in {"none", "off", "disabled"}:
        return None
    return raw


def is_api_key_configured() -> bool:
    """Check whether a non-placeholder GEMINI_API_KEY is configured."""
    return get_api_key() is not None


def get_env_source_info() -> dict[str, object]:
    """Return non-sensitive diagnostic info about `.env` loading (never includes key value)."""
    exists = ENV_PATH.exists()
    configured = is_api_key_configured()
    return {
        "env_path": str(ENV_PATH),
        "env_exists": exists,
        "key_configured": configured,
        "model": get_configured_model(),
    }


def ensure_directories() -> None:
    """Ensure required local runtime directories exist."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    TEST_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
