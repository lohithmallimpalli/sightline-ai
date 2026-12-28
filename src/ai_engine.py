"""Google Gemini multimodal AI engine for Sightline AI.

Uses the official unified `google-genai` SDK (`from google import genai`) and
sends real image bytes + prompt text together in the same multimodal request
with structured Pydantic JSON output (`response_schema`).
"""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Literal

from google import genai
from google.genai import errors as genai_errors
from google.genai import types

logger = logging.getLogger("sightline.ai_engine")

from config import (
    DEFAULT_MODEL,
    DEFAULT_TEMPERATURE,
    FALLBACK_ELIGIBLE_HTTP_CODES,
    FALLBACK_ELIGIBLE_STATUSES,
    MAX_API_RETRIES,
    REQUEST_TIMEOUT_SECONDS,
    RETRY_BACKOFF_BASE_SECONDS,
    RETRY_ELIGIBLE_HTTP_CODES,
    RETRY_ELIGIBLE_STATUSES,
    AnalysisModeId,
    MediaResolutionKey,
    get_api_key,
    get_fallback_model,
)
from src.prompt_templates import SYSTEM_INSTRUCTION, build_user_prompt
from src.response_parser import (
    MODE_RESPONSE_SCHEMAS,
    AnalysisResult,
    MalformedResponseError,
    parse_model_response,
)


# ---------------------------------------------------------------------------
# User-Safe Domain Exceptions (Never leak keys or raw tracebacks to UI)
# ---------------------------------------------------------------------------
class SightlineAPIError(RuntimeError):
    """Base error for user-facing AI engine failures with structured classification."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        api_status: str | None = None,
        diagnostic_detail: str = "",
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.api_status = api_status
        self.diagnostic_detail = diagnostic_detail


class MissingAPIKeyError(SightlineAPIError):
    """Raised when GEMINI_API_KEY is not configured."""


class InvalidRequestError(SightlineAPIError):
    """Raised on 400 INVALID_ARGUMENT API errors."""


class PermissionDeniedError(SightlineAPIError):
    """Raised on 403 PERMISSION_DENIED API errors."""


class RateLimitError(SightlineAPIError):
    """Raised on 429 RESOURCE_EXHAUSTED API errors."""


class AuthenticationError(SightlineAPIError):
    """Raised on 401 UNAUTHENTICATED API errors."""


class ModelUnavailableError(SightlineAPIError):
    """Raised on 404 NOT_FOUND or 500/503/504 service availability errors."""


@dataclass(frozen=True)
class AnalysisMetadata:
    """Execution metadata captured from a real multimodal Gemini request."""

    model_used: str
    media_resolution: str
    latency_ms: int
    timestamp_utc: str
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    primary_model: str = ""
    used_fallback: bool = False
    retry_count: int = 0
    primary_error_status: str | None = None
    attempt_log: tuple[dict[str, Any], ...] = ()
    raw_response_text: str = field(default="", repr=False)


@dataclass(frozen=True)
class EngineResponse:
    """Combined structured result + execution metadata returned by the engine."""

    result: AnalysisResult
    metadata: AnalysisMetadata


ConnectionStatusCode = Literal[
    "connected",
    "missing_key",
    "auth_failed",
    "model_unavailable",
    "rate_limited",
    "network_error",
    "error",
]


@dataclass(frozen=True)
class ConnectionTestResult:
    """Result of a real, safe Gemini API connectivity check (never contains key data)."""

    connected: bool
    status: ConnectionStatusCode
    model_name: str
    message: str
    latency_ms: int | None = None
    checked_at_utc: str = ""
    supported_actions: tuple[str, ...] = ()


def test_api_connection(
    model_name: str | None = None,
    api_key: str | None = None,
    client: Any | None = None,
    timeout_seconds: int = 12,
) -> ConnectionTestResult:
    """Verify GEMINI_API_KEY and model access using a real Gemini SDK request.

    Uses `client.models.get(model=...)`, which authenticates against the live
    Gemini API, confirms the configured model supports `generateContent`, takes
    minimal latency, and consumes zero generation tokens. Never exposes the key.
    """
    target_model = (model_name or DEFAULT_MODEL).strip()
    checked_at = datetime.now(timezone.utc).isoformat(timespec="seconds")

    resolved_key = api_key if api_key is not None else get_api_key()
    if client is None and not resolved_key:
        return ConnectionTestResult(
            connected=False,
            status="missing_key",
            model_name=target_model,
            message="GEMINI_API_KEY was not found in the project root .env file or environment.",
            checked_at_utc=checked_at,
        )

    active_client = client
    if active_client is None:
        http_options = types.HttpOptions(timeout=max(3, timeout_seconds) * 1000)
        active_client = genai.Client(api_key=resolved_key, http_options=http_options)

    started = time.perf_counter()
    try:
        model_info = active_client.models.get(model=target_model)
        latency_ms = int((time.perf_counter() - started) * 1000)
        raw_actions = getattr(model_info, "supported_actions", None) or []
        actions = tuple(str(a) for a in raw_actions)

        if actions and "generateContent" not in actions:
            return ConnectionTestResult(
                connected=False,
                status="model_unavailable",
                model_name=target_model,
                message=f"Model '{target_model}' is reachable but does not advertise generateContent support.",
                latency_ms=latency_ms,
                checked_at_utc=checked_at,
                supported_actions=actions,
            )

        return ConnectionTestResult(
            connected=True,
            status="connected",
            model_name=target_model,
            message=f"Verified live connection to '{target_model}' ({latency_ms} ms).",
            latency_ms=latency_ms,
            checked_at_utc=checked_at,
            supported_actions=actions,
        )
    except Exception as exc:
        latency_ms = int((time.perf_counter() - started) * 1000)
        status_code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
        msg_lower = str(exc).lower()

        if status_code in (401, 403) or "api key" in msg_lower or "unauthenticated" in msg_lower or "permission denied" in msg_lower:
            status: ConnectionStatusCode = "auth_failed"
            user_msg = "Gemini rejected GEMINI_API_KEY. Verify the key is active and copied without extra characters."
        elif status_code == 404 or "not found" in msg_lower:
            status = "model_unavailable"
            user_msg = f"Model '{target_model}' was not found or is not accessible with this API key."
        elif status_code == 429 or "quota" in msg_lower or "rate limit" in msg_lower or "resource_exhausted" in msg_lower:
            status = "rate_limited"
            user_msg = "Gemini API rate limit or quota exceeded during connection check."
        elif (
            "connect" in msg_lower
            or "nodename" in msg_lower
            or "network" in msg_lower
            or "timeout" in msg_lower
            or "deadline" in msg_lower
        ):
            status = "network_error"
            user_msg = "Could not reach the Gemini API endpoint (network or timeout error)."
        else:
            status = "error"
            user_msg = "Live Gemini API verification failed. Check your network, key permissions, and model ID."

        return ConnectionTestResult(
            connected=False,
            status=status,
            model_name=target_model,
            message=user_msg,
            latency_ms=latency_ms,
            checked_at_utc=checked_at,
        )


_MEDIA_RESOLUTION_ENUM_MAP: dict[MediaResolutionKey, types.MediaResolution] = {
    "low": types.MediaResolution.MEDIA_RESOLUTION_LOW,
    "medium": types.MediaResolution.MEDIA_RESOLUTION_MEDIUM,
    "high": types.MediaResolution.MEDIA_RESOLUTION_HIGH,
}


def _extract_usage(response: Any) -> tuple[int | None, int | None, int | None]:
    """Safely read token counts from a google-genai response object."""
    usage = getattr(response, "usage_metadata", None)
    if usage is None:
        return None, None, None
    in_tok = getattr(usage, "prompt_token_count", None)
    out_tok = getattr(usage, "candidates_token_count", None)
    total_tok = getattr(usage, "total_token_count", None)
    return (
        int(in_tok) if in_tok is not None else None,
        int(out_tok) if out_tok is not None else None,
        int(total_tok) if total_tok is not None else None,
    )


def _sanitize_error_detail(exc: Exception) -> str:
    """Redact potential API key patterns before logging or storing diagnostic text."""
    text = str(exc)
    text = re.sub(r"AIza[0-9A-Za-z_\-]{20,}", "[REDACTED_KEY]", text)
    text = re.sub(r"(api[_-]?key['\"]?\s*[:=]\s*['\"]?)([^'\"\s&,)]+)", r"\1[REDACTED]", text, flags=re.IGNORECASE)
    return text[:600]


def list_available_models(
    api_key: str | None = None,
    client: Any | None = None,
    timeout_seconds: int = 12,
) -> list[str]:
    """Return sorted Gemini model IDs supporting `generateContent` for the active API key."""
    active_client = client
    if active_client is None:
        resolved_key = api_key if api_key is not None else get_api_key()
        if not resolved_key:
            raise MissingAPIKeyError(
                "GEMINI_API_KEY is not configured in the project root .env file or environment.",
                api_status="MISSING_API_KEY",
            )
        http_options = types.HttpOptions(timeout=max(3, timeout_seconds) * 1000)
        active_client = genai.Client(api_key=resolved_key, http_options=http_options)

    models: list[str] = []
    try:
        for item in active_client.models.list():
            actions = list(getattr(item, "supported_actions", None) or [])
            name = str(getattr(item, "name", "") or "")
            if "generateContent" in actions and "gemini" in name.lower():
                clean_name = name.removeprefix("models/")
                models.append(clean_name)
    except Exception as exc:
        raise _classify_api_error(exc, "models.list") from exc

    return sorted(set(models))


def _extract_error_code_and_status(exc: Exception) -> tuple[int | None, str]:
    """Extract numeric HTTP status code and canonical API status string from an SDK exception."""
    raw_code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    code: int | None = None
    if isinstance(raw_code, int):
        code = raw_code
    elif isinstance(raw_code, str) and raw_code.isdigit():
        code = int(raw_code)

    raw_status = str(getattr(exc, "status", None) or "").upper()
    msg_upper = str(exc).upper()

    # Fallback parsing when unit tests or wrappers raise generic exceptions
    if code is None:
        for candidate in (400, 401, 403, 404, 429, 500, 502, 503, 504):
            if re.search(rf"\b{candidate}\b", msg_upper):
                code = candidate
                break

    if not raw_status:
        for known in (
            "INVALID_ARGUMENT",
            "UNAUTHENTICATED",
            "PERMISSION_DENIED",
            "NOT_FOUND",
            "RESOURCE_EXHAUSTED",
            "UNAVAILABLE",
            "DEADLINE_EXCEEDED",
            "INTERNAL",
        ):
            if known in msg_upper:
                raw_status = known
                break

    return code, raw_status


def _classify_api_error(exc: Exception, model_name: str) -> SightlineAPIError:
    """Map SDK exceptions into distinct, actionable user-safe errors and log diagnostics."""
    status_code, api_status = _extract_error_code_and_status(exc)
    detail = _sanitize_error_detail(exc)
    msg_lower = detail.lower()

    logger.error(
        "Gemini API failure | model=%s | http_code=%s | status=%s | exc_type=%s | detail=%s",
        model_name,
        status_code,
        api_status or "UNKNOWN",
        type(exc).__name__,
        detail,
    )

    if status_code == 400 or api_status == "INVALID_ARGUMENT":
        return InvalidRequestError(
            f"Invalid request sent to '{model_name}' (HTTP 400 INVALID_ARGUMENT). "
            "Check image format, media resolution, or model-specific parameters.",
            status_code=400,
            api_status=api_status or "INVALID_ARGUMENT",
            diagnostic_detail=detail,
        )

    if status_code == 401 or api_status == "UNAUTHENTICATED" or ("api key" in msg_lower and "permission" not in msg_lower):
        return AuthenticationError(
            "Gemini API authentication failed (HTTP 401 UNAUTHENTICATED). "
            "Verify that GEMINI_API_KEY in .env is valid and active.",
            status_code=401,
            api_status=api_status or "UNAUTHENTICATED",
            diagnostic_detail=detail,
        )

    if status_code == 403 or api_status == "PERMISSION_DENIED":
        return PermissionDeniedError(
            f"Access denied for model '{model_name}' (HTTP 403 PERMISSION_DENIED). "
            "Check your API key restrictions, project permissions, or billing status.",
            status_code=403,
            api_status=api_status or "PERMISSION_DENIED",
            diagnostic_detail=detail,
        )

    if status_code == 404 or api_status == "NOT_FOUND" or "not found" in msg_lower or "not supported" in msg_lower:
        return ModelUnavailableError(
            f"Model '{model_name}' was not found or is unsupported (HTTP 404 NOT_FOUND). "
            "Check available models in Settings or update GEMINI_MODEL in .env.",
            status_code=404,
            api_status=api_status or "NOT_FOUND",
            diagnostic_detail=detail,
        )

    if status_code == 429 or api_status == "RESOURCE_EXHAUSTED" or "rate limit" in msg_lower or "quota" in msg_lower:
        return RateLimitError(
            f"Gemini API quota or rate limit exceeded for '{model_name}' (HTTP 429 RESOURCE_EXHAUSTED). "
            "Wait a moment and retry, or check your Google AI Studio quota.",
            status_code=429,
            api_status=api_status or "RESOURCE_EXHAUSTED",
            diagnostic_detail=detail,
        )

    if status_code == 503 or api_status == "UNAVAILABLE":
        return ModelUnavailableError(
            f"Model '{model_name}' is experiencing high demand (HTTP 503 UNAVAILABLE). "
            "Retry shortly, or switch to another available model (such as gemini-3.5-flash-lite) in Settings.",
            status_code=503,
            api_status="UNAVAILABLE",
            diagnostic_detail=detail,
        )

    if status_code == 504 or api_status == "DEADLINE_EXCEEDED" or "timeout" in msg_lower or "timed out" in msg_lower:
        return ModelUnavailableError(
            f"Request to '{model_name}' timed out (504 DEADLINE_EXCEEDED). "
            "Try lowering media resolution, retrying, or switching to a faster available model in Settings.",
            status_code=504,
            api_status="DEADLINE_EXCEEDED",
            diagnostic_detail=detail,
        )

    if status_code in (500, 502) or api_status == "INTERNAL":
        return ModelUnavailableError(
            f"Gemini returned an internal server error for '{model_name}' (HTTP {status_code or 500} INTERNAL). "
            "Please retry shortly or try another available model in Settings.",
            status_code=status_code or 500,
            api_status=api_status or "INTERNAL",
            diagnostic_detail=detail,
        )

    if "connect" in msg_lower or "nodename" in msg_lower or "network" in msg_lower:
        return SightlineAPIError(
            "Network error while contacting the Gemini API. Check your internet connection and try again.",
            status_code=status_code,
            api_status="NETWORK_ERROR",
            diagnostic_detail=detail,
        )

    return SightlineAPIError(
        f"Unexpected Gemini API error ({type(exc).__name__}). Check server logs for technical diagnostics.",
        status_code=status_code,
        api_status=api_status or "UNKNOWN",
        diagnostic_detail=detail,
    )


def _is_retryable_server_error(status_code: int | None, api_status: str) -> bool:
    """Return True for transient 500/502/503 server errors suitable for primary retry."""
    return (
        (status_code is not None and status_code in RETRY_ELIGIBLE_HTTP_CODES)
        or (api_status in RETRY_ELIGIBLE_STATUSES)
    )


def _is_fallback_eligible_error(status_code: int | None, api_status: str) -> bool:
    """Return True for temporary server errors (500/502/503/504) eligible for fallback."""
    return (
        (status_code is not None and status_code in FALLBACK_ELIGIBLE_HTTP_CODES)
        or (api_status in FALLBACK_ELIGIBLE_STATUSES)
    )


class SightlineAIEngine:
    """Executes real multimodal image + prompt analyses using Google Gemini."""

    def __init__(
        self,
        model_name: str | None = None,
        api_key: str | None = None,
        client: Any | None = None,
        fallback_model: str | None = None,
        use_default_fallback: bool = True,
    ) -> None:
        self.model_name = (model_name or DEFAULT_MODEL).strip()
        if fallback_model is not None:
            cleaned_fb = fallback_model.strip()
            self.fallback_model: str | None = (
                None if not cleaned_fb or cleaned_fb.lower() in {"none", "off", "disabled"} else cleaned_fb
            )
        elif use_default_fallback:
            self.fallback_model = get_fallback_model()
        else:
            self.fallback_model = None
        self._explicit_api_key = api_key
        self._client = client

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client

        resolved_key = self._explicit_api_key or get_api_key()
        if not resolved_key:
            raise MissingAPIKeyError(
                "GEMINI_API_KEY is not configured. Copy .env.example to .env, add your Gemini API key, "
                "and restart Sightline AI."
            )

        http_options = types.HttpOptions(timeout=REQUEST_TIMEOUT_SECONDS * 1000)
        self._client = genai.Client(api_key=resolved_key, http_options=http_options)
        return self._client

    def _build_config(
        self,
        mode: AnalysisModeId,
        media_resolution: MediaResolutionKey,
        include_media_resolution: bool = True,
    ) -> types.GenerateContentConfig:
        schema_cls = MODE_RESPONSE_SCHEMAS[mode]
        config_kwargs: dict[str, Any] = {
            "system_instruction": SYSTEM_INSTRUCTION,
            "response_mime_type": "application/json",
            "response_schema": schema_cls,
            "temperature": DEFAULT_TEMPERATURE,
        }
        if include_media_resolution:
            config_kwargs["media_resolution"] = _MEDIA_RESOLUTION_ENUM_MAP.get(
                media_resolution, types.MediaResolution.MEDIA_RESOLUTION_HIGH
            )
        return types.GenerateContentConfig(**config_kwargs)

    def _call_model_with_retries(
        self,
        *,
        client: Any,
        model_name: str,
        role: Literal["primary", "fallback"],
        contents: list[Any],
        mode: AnalysisModeId,
        media_resolution: MediaResolutionKey,
        max_retries: int,
        attempt_log: list[dict[str, Any]],
    ) -> tuple[Any | None, int, bool, SightlineAPIError | None, bool]:
        """Call one model with optional exponential backoff on temporary 500/503 errors.

        Returns (response, retries_used, include_resolution_used, classified_error, fallback_eligible).
        """
        include_resolution = True
        retries_used = 0
        resolution_retried = False

        while True:
            attempt_num = retries_used + 1
            config = self._build_config(
                mode=mode,
                media_resolution=media_resolution,
                include_media_resolution=include_resolution,
            )
            t0 = time.perf_counter()
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=contents,
                    config=config,
                )
                elapsed_ms = int((time.perf_counter() - t0) * 1000)
                attempt_log.append(
                    {
                        "role": role,
                        "model": model_name,
                        "attempt": attempt_num,
                        "retry_count": retries_used,
                        "latency_ms": elapsed_ms,
                        "outcome": "success",
                        "http_code": 200,
                        "api_status": "OK",
                    }
                )
                logger.info(
                    "Gemini call succeeded | role=%s | model=%s | attempt=%d | retries=%d | latency_ms=%d",
                    role,
                    model_name,
                    attempt_num,
                    retries_used,
                    elapsed_ms,
                )
                return response, retries_used, include_resolution, None, False
            except Exception as exc:
                elapsed_ms = int((time.perf_counter() - t0) * 1000)
                status_code, api_status = _extract_error_code_and_status(exc)
                err_str = str(exc).lower()

                # Gracefully drop media_resolution once if a specific model rejects the parameter
                if include_resolution and not resolution_retried and "media_resolution" in err_str:
                    include_resolution = False
                    resolution_retried = True
                    logger.warning(
                        "Model rejected media_resolution; retrying without it | role=%s | model=%s | latency_ms=%d",
                        role,
                        model_name,
                        elapsed_ms,
                    )
                    continue

                is_retryable = _is_retryable_server_error(status_code, api_status)
                is_fallback_eligible = _is_fallback_eligible_error(status_code, api_status)
                should_retry = is_retryable and retries_used < max_retries

                attempt_log.append(
                    {
                        "role": role,
                        "model": model_name,
                        "attempt": attempt_num,
                        "retry_count": retries_used,
                        "latency_ms": elapsed_ms,
                        "outcome": "retry" if should_retry else "failed",
                        "http_code": status_code,
                        "api_status": api_status or "UNKNOWN",
                    }
                )

                if should_retry:
                    delay_s = RETRY_BACKOFF_BASE_SECONDS * (2 ** retries_used)
                    logger.warning(
                        "Temporary Gemini error; backing off | role=%s | model=%s | attempt=%d | "
                        "retry_in=%.1fs | http_code=%s | status=%s | latency_ms=%d",
                        role,
                        model_name,
                        attempt_num,
                        delay_s,
                        status_code,
                        api_status or "UNKNOWN",
                        elapsed_ms,
                    )
                    retries_used += 1
                    time.sleep(delay_s)
                    continue

                classified = _classify_api_error(exc, model_name)
                return None, retries_used, include_resolution, classified, is_fallback_eligible

    def analyze_image(
        self,
        image_bytes: bytes,
        mime_type: str,
        mode: AnalysisModeId,
        user_prompt: str | None = None,
        media_resolution: MediaResolutionKey = "high",
    ) -> EngineResponse:
        """Send actual image bytes and natural-language prompt together to Gemini.

        Tries the primary model (with up to MAX_API_RETRIES exponential-backoff
        retries on temporary 500/503 errors). If it still fails with a temporary
        server error and a distinct fallback model is configured, tries the
        fallback model once with the exact same image, prompt, and schema.
        """
        if not image_bytes:
            raise SightlineAPIError("No image data provided for analysis.")

        client = self._get_client()
        prompt_text = build_user_prompt(mode=mode, user_question=user_prompt)

        # Single multimodal payload preserved identically across primary and fallback calls
        image_part = types.Part.from_bytes(data=image_bytes, mime_type=mime_type)
        contents = [image_part, prompt_text]

        attempt_log: list[dict[str, Any]] = []
        total_started = time.perf_counter()

        # 1. Primary model with up to MAX_API_RETRIES (2) exponential-backoff retries
        response, primary_retries, include_resolution, primary_err, can_fallback = (
            self._call_model_with_retries(
                client=client,
                model_name=self.model_name,
                role="primary",
                contents=contents,
                mode=mode,
                media_resolution=media_resolution,
                max_retries=MAX_API_RETRIES,
                attempt_log=attempt_log,
            )
        )

        model_used = self.model_name
        used_fallback = False
        primary_error_status: str | None = None
        total_retries = primary_retries

        # 2. Fallback model ONCE — strictly for temporary server errors (500/502/503)
        if response is None:
            assert primary_err is not None
            fb_model = self.fallback_model
            if can_fallback and fb_model and fb_model != self.model_name:
                primary_error_status = (
                    f"{primary_err.status_code or '—'} {primary_err.api_status or 'UNAVAILABLE'}"
                ).strip()
                logger.warning(
                    "Falling back after primary server error | primary=%s | retries=%d | "
                    "primary_status=%s | fallback=%s",
                    self.model_name,
                    primary_retries,
                    primary_error_status,
                    fb_model,
                )
                fb_response, _fb_retries, fb_include_res, fb_err, _ = (
                    self._call_model_with_retries(
                        client=client,
                        model_name=fb_model,
                        role="fallback",
                        contents=contents,
                        mode=mode,
                        media_resolution=media_resolution,
                        max_retries=0,  # Try fallback ONCE
                        attempt_log=attempt_log,
                    )
                )
                if fb_response is not None:
                    response = fb_response
                    model_used = fb_model
                    include_resolution = fb_include_res
                    used_fallback = True
                else:
                    assert fb_err is not None
                    fb_status_str = (
                        f"{fb_err.status_code or '—'} {fb_err.api_status or 'ERROR'}"
                    ).strip()
                    raise ModelUnavailableError(
                        f"Both Gemini models failed. Primary '{self.model_name}' returned "
                        f"{primary_error_status} after {primary_retries} retry attempt(s), and fallback "
                        f"'{fb_model}' returned {fb_status_str}. Please try again shortly.",
                        status_code=fb_err.status_code or primary_err.status_code,
                        api_status=fb_err.api_status or primary_err.api_status,
                        diagnostic_detail=f"primary={primary_err.diagnostic_detail} | fallback={fb_err.diagnostic_detail}",
                    ) from fb_err
            else:
                raise primary_err

        latency_ms = int((time.perf_counter() - total_started) * 1000)
        raw_text = getattr(response, "text", None) or ""
        if not raw_text.strip():
            candidates = getattr(response, "candidates", None) or []
            finish_reason = None
            if candidates:
                finish_reason = getattr(candidates[0], "finish_reason", None)
            if finish_reason:
                raise SightlineAPIError(
                    f"Model '{model_used}' returned an empty response (finish reason: {finish_reason}). "
                    "Please try a clearer image or rephrase your prompt."
                )
            raise MalformedResponseError(f"Model '{model_used}' returned an empty text response.")

        parsed_result = parse_model_response(raw_text=raw_text, mode=mode)
        in_tok, out_tok, total_tok = _extract_usage(response)

        metadata = AnalysisMetadata(
            model_used=model_used,
            media_resolution=media_resolution if include_resolution else "default",
            latency_ms=latency_ms,
            timestamp_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            input_tokens=in_tok,
            output_tokens=out_tok,
            total_tokens=total_tok,
            primary_model=self.model_name,
            used_fallback=used_fallback,
            retry_count=total_retries,
            primary_error_status=primary_error_status,
            attempt_log=tuple(attempt_log),
            raw_response_text=raw_text,
        )
        return EngineResponse(result=parsed_result, metadata=metadata)
