"""Unit tests for SightlineAIEngine request construction, error mapping, and persistence.

NOTE: These unit tests use lightweight fake clients strictly to verify SDK
plumbing, multimodal part construction, error handling, database CRUD, and
exports WITHOUT requiring a live API key. Real-image Gemini API testing lives in
`tests/run_real_image_eval.py`.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from src.ai_engine import (
    AuthenticationError,
    InvalidRequestError,
    MissingAPIKeyError,
    ModelUnavailableError,
    PermissionDeniedError,
    RateLimitError,
    SightlineAIEngine,
    _sanitize_error_detail,
    list_available_models,
    test_api_connection as verify_api_connection,
)
from src.database import (
    clear_all_analyses,
    delete_analysis,
    get_analysis,
    get_workspace_stats,
    list_analyses,
    save_analysis,
)
from src.export_manager import export_csv_bytes, export_json_bytes, export_text_report_bytes


class _FakeUsage:
    prompt_token_count = 320
    candidates_token_count = 140
    total_token_count = 460


class _FakeModels:
    def __init__(self, text_response: str | None = None, error: Exception | None = None) -> None:
        self.text_response = text_response
        self.error = error
        self.calls: list[dict[str, Any]] = []

    def generate_content(self, *, model: str, contents: list[Any], config: Any) -> Any:
        self.calls.append({"model": model, "contents": contents, "config": config})
        if self.error is not None:
            raise self.error
        return SimpleNamespace(text=self.text_response, usage_metadata=_FakeUsage(), candidates=[])


class _FakeClient:
    def __init__(self, models: _FakeModels) -> None:
        self.models = models


def _sample_invoice_json() -> str:
    return json.dumps(
        {
            "title": "Acme Hosting Invoice",
            "summary": "Parsed invoice INV-402 with one line item and clear total.",
            "extracted_data": {
                "invoice_number": {"value": "INV-402", "confidence": "HIGH", "status": "present", "evidence": "top-right"},
                "seller_name": {"value": "Acme Cloud", "confidence": "HIGH", "status": "present", "evidence": "header"},
                "customer_name": {"value": "Northstar Labs", "confidence": "HIGH", "status": "present", "evidence": "bill-to"},
                "invoice_date": {"value": "2026-11-01", "confidence": "HIGH", "status": "present", "evidence": "header"},
                "due_date": {"value": "2026-11-30", "confidence": "HIGH", "status": "present", "evidence": "header"},
                "currency": {"value": "USD", "confidence": "HIGH", "status": "present", "evidence": "$"},
                "line_items": [
                    {"description": "Compute Cluster", "quantity": "2", "unit_price": "100.00", "total": "200.00", "confidence": "HIGH", "evidence": "row 1"}
                ],
                "tax": {"value": "16.00", "confidence": "HIGH", "status": "present", "evidence": "summary"},
                "total_amount": {"value": "216.00", "confidence": "HIGH", "status": "present", "evidence": "total"},
                "payment_status": {"value": None, "confidence": "LOW", "status": "missing", "evidence": None},
            },
            "key_findings": ["Total amount is $216.00 including $16.00 tax."],
            "evidence": [{"claim": "Invoice #INV-402", "location": "top-right", "excerpt": "INV-402", "confidence": "HIGH"}],
            "uncertain_fields": [],
            "missing_fields": [],
            "confidence_status": "high",
            "limitations": [],
        }
    )


def test_engine_sends_image_bytes_and_prompt_together() -> None:
    fake_models = _FakeModels(text_response=_sample_invoice_json())
    engine = SightlineAIEngine(model_name="gemini-3.8-flash", client=_FakeClient(fake_models))

    result = engine.analyze_image(
        image_bytes=b"\x89PNG\r\n\x1a\nfakebytes",
        mime_type="image/png",
        mode="invoice",
        user_prompt="Extract invoice number and total.",
        media_resolution="high",
    )

    assert len(fake_models.calls) == 1
    call = fake_models.calls[0]
    assert call["model"] == "gemini-3.8-flash"
    # Multimodal payload must contain both image Part and user prompt string
    assert len(call["contents"]) == 2
    assert isinstance(call["contents"][1], str)
    assert "Extract invoice number and total." in call["contents"][1]
    assert getattr(call["contents"][0], "inline_data", None) is not None

    assert result.result.analysis_type == "invoice"
    assert result.result.extracted_data["invoice_number"]["value"] == "INV-402"
    assert result.metadata.total_tokens == 460
    assert result.metadata.media_resolution == "high"


def test_engine_missing_api_key_raises_clean_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("src.ai_engine.get_api_key", lambda: None)
    engine = SightlineAIEngine(model_name="gemini-3.8-flash")
    with pytest.raises(MissingAPIKeyError, match="GEMINI_API_KEY"):
        engine.analyze_image(b"abc", "image/png", "receipt")


def test_engine_maps_auth_error() -> None:
    fake_models = _FakeModels(error=RuntimeError("401 Unauthorized: API key invalid"))
    engine = SightlineAIEngine(client=_FakeClient(fake_models))
    with pytest.raises(AuthenticationError, match="authentication failed"):
        engine.analyze_image(b"abc", "image/png", "receipt")


def test_engine_maps_rate_limit_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("src.ai_engine.time.sleep", lambda _: None)
    fake_models = _FakeModels(error=RuntimeError("429 RESOURCE_EXHAUSTED quota exceeded"))
    engine = SightlineAIEngine(client=_FakeClient(fake_models))
    with pytest.raises(RateLimitError, match="rate limit"):
        engine.analyze_image(b"abc", "image/png", "receipt")


def test_engine_maps_model_not_found_error() -> None:
    fake_models = _FakeModels(error=RuntimeError("404 model not found"))
    engine = SightlineAIEngine(model_name="nonexistent-model", client=_FakeClient(fake_models))
    with pytest.raises(ModelUnavailableError, match="nonexistent-model"):
        engine.analyze_image(b"abc", "image/png", "receipt")


def test_database_crud_and_exports(tmp_path: Path) -> None:
    db_file = tmp_path / "test_sightline.db"
    fake_models = _FakeModels(text_response=_sample_invoice_json())
    engine = SightlineAIEngine(client=_FakeClient(fake_models))
    engine_res = engine.analyze_image(b"abc", "image/png", "invoice", user_prompt="Parse invoice.")

    row_id = save_analysis(
        engine_res.result,
        user_prompt="Parse invoice.",
        model_used=engine_res.metadata.model_used,
        media_resolution=engine_res.metadata.media_resolution,
        image_filename="inv_402.png",
        image_dimensions="800×1000 px",
        image_size_bytes=12345,
        thumbnail_jpeg=b"\xff\xd8\xff",
        latency_ms=engine_res.metadata.latency_ms,
        total_tokens=engine_res.metadata.total_tokens,
        db_path=db_file,
    )
    assert row_id > 0

    fetched = get_analysis(row_id, db_path=db_file)
    assert fetched is not None
    assert fetched.title == "Acme Hosting Invoice"
    assert fetched.analysis_type == "invoice"

    listed = list_analyses(mode_filter="invoice", search_query="Acme", db_path=db_file)
    assert len(listed) == 1

    stats = get_workspace_stats(db_path=db_file)
    assert stats.total_analyses == 1
    assert stats.high_confidence == 1
    assert stats.analyses_by_mode["invoice"] == 1

    # Exports
    json_out = export_json_bytes(fetched.result_dict)
    parsed_json = json.loads(json_out.decode("utf-8"))
    assert parsed_json["analysis_type"] == "invoice"

    csv_out = export_csv_bytes(fetched.result_dict)
    assert csv_out is not None
    assert b"Compute Cluster" in csv_out

    txt_out = export_text_report_bytes(fetched.result_dict, title=fetched.title)
    assert b"SIGHTLINE AI" in txt_out
    assert b"INV-402" in txt_out

    assert delete_analysis(row_id, db_path=db_file) is True
    assert get_analysis(row_id, db_path=db_file) is None
    assert clear_all_analyses(db_path=db_file) == 0


def test_api_connection_verified_and_error_states(monkeypatch: pytest.MonkeyPatch) -> None:
    class _OkModels:
        def get(self, *, model: str) -> Any:
            return SimpleNamespace(
                name=f"models/{model}",
                supported_actions=["generateContent", "countTokens"],
            )

    ok_result = verify_api_connection(model_name="gemini-3.8-flash", client=_FakeClient(_OkModels()))  # type: ignore[arg-type]
    assert ok_result.connected is True
    assert ok_result.status == "connected"
    assert ok_result.model_name == "gemini-3.8-flash"

    class _AuthFailModels:
        def get(self, *, model: str) -> Any:
            raise RuntimeError("401 UNAUTHENTICATED: API key invalid")

    fail_result = verify_api_connection(model_name="gemini-3.8-flash", client=_FakeClient(_AuthFailModels()))  # type: ignore[arg-type]
    assert fail_result.connected is False
    assert fail_result.status == "auth_failed"

    monkeypatch.setattr("src.ai_engine.get_api_key", lambda: None)
    missing_result = verify_api_connection(model_name="gemini-3.8-flash")
    assert missing_result.connected is False
    assert missing_result.status == "missing_key"


@pytest.mark.parametrize(
    "err_msg,expected_cls,expected_code,expected_status",
    [
        ("400 INVALID_ARGUMENT: bad media_resolution", InvalidRequestError, 400, "INVALID_ARGUMENT"),
        ("401 UNAUTHENTICATED: invalid api key", AuthenticationError, 401, "UNAUTHENTICATED"),
        ("403 PERMISSION_DENIED: key restricted", PermissionDeniedError, 403, "PERMISSION_DENIED"),
        ("404 NOT_FOUND: model missing", ModelUnavailableError, 404, "NOT_FOUND"),
        ("429 RESOURCE_EXHAUSTED: quota hit", RateLimitError, 429, "RESOURCE_EXHAUSTED"),
        ("500 INTERNAL: backend error", ModelUnavailableError, 500, "INTERNAL"),
        ("503 UNAVAILABLE: high demand", ModelUnavailableError, 503, "UNAVAILABLE"),
        ("504 DEADLINE_EXCEEDED: timed out", ModelUnavailableError, 504, "DEADLINE_EXCEEDED"),
    ],
)
def test_engine_classifies_all_api_error_codes(
    monkeypatch: pytest.MonkeyPatch,
    err_msg: str,
    expected_cls: type[Exception],
    expected_code: int,
    expected_status: str,
) -> None:
    monkeypatch.setattr("src.ai_engine.time.sleep", lambda _: None)
    fake_models = _FakeModels(error=RuntimeError(err_msg))
    engine = SightlineAIEngine(model_name="gemini-3.8-flash", client=_FakeClient(fake_models))
    with pytest.raises(expected_cls) as exc_info:
        engine.analyze_image(b"abc", "image/png", "receipt")
    assert exc_info.value.status_code == expected_code  # type: ignore[attr-defined]
    assert exc_info.value.api_status == expected_status  # type: ignore[attr-defined]


def test_list_available_models_and_key_redaction() -> None:
    class _ListModels:
        def list(self) -> list[Any]:
            return [
                SimpleNamespace(name="models/gemini-3.8-flash", supported_actions=["generateContent"]),
                SimpleNamespace(name="models/gemini-3.5-flash-lite", supported_actions=["generateContent"]),
                SimpleNamespace(name="models/text-embedding-004", supported_actions=["embedContent"]),
            ]

    found = list_available_models(client=_FakeClient(_ListModels()))  # type: ignore[arg-type]
    assert found == ["gemini-3.5-flash-lite", "gemini-3.8-flash"]

    redacted = _sanitize_error_detail(RuntimeError("Bad api_key=AIzaSyDummySecretValue1234567890"))
    assert "AIzaSyDummySecretValue" not in redacted
    assert "REDACTED" in redacted


def test_primary_503_retries_with_backoff_then_falls_back_once(monkeypatch: pytest.MonkeyPatch) -> None:
    sleep_delays: list[float] = []
    monkeypatch.setattr("src.ai_engine.time.sleep", lambda s: sleep_delays.append(s))

    class _FallbackModels:
        def __init__(self) -> None:
            self.calls: list[dict[str, Any]] = []

        def generate_content(self, *, model: str, contents: list[Any], config: Any) -> Any:
            self.calls.append({"model": model, "contents": contents, "config": config})
            if model == "gemini-3.8-flash":
                raise RuntimeError("503 UNAVAILABLE: high demand")
            return SimpleNamespace(text=_sample_invoice_json(), usage_metadata=_FakeUsage(), candidates=[])

    models = _FallbackModels()
    engine = SightlineAIEngine(
        model_name="gemini-3.8-flash",
        fallback_model="gemini-3.5-flash-lite",
        client=_FakeClient(models),  # type: ignore[arg-type]
    )
    res = engine.analyze_image(b"\x89PNGfake", "image/png", "invoice", user_prompt="Parse invoice")

    # Primary tried 3 times (initial + 2 retries), fallback tried ONCE
    assert [c["model"] for c in models.calls] == [
        "gemini-3.8-flash",
        "gemini-3.8-flash",
        "gemini-3.8-flash",
        "gemini-3.5-flash-lite",
    ]
    # Exponential backoff: 1.5s then 3.0s
    assert sleep_delays == [1.5, 3.0]
    # Identical image, prompt, and schema sent to fallback
    assert models.calls[3]["contents"] == models.calls[0]["contents"]
    assert models.calls[3]["config"].response_schema is models.calls[0]["config"].response_schema
    assert res.metadata.model_used == "gemini-3.5-flash-lite"
    assert res.metadata.primary_model == "gemini-3.8-flash"
    assert res.metadata.used_fallback is True
    assert res.metadata.retry_count == 2
    assert res.metadata.primary_error_status == "503 UNAVAILABLE"


def test_primary_503_recovers_on_retry_without_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    sleep_delays: list[float] = []
    monkeypatch.setattr("src.ai_engine.time.sleep", lambda s: sleep_delays.append(s))

    class _FlakyPrimaryModels:
        def __init__(self) -> None:
            self.calls: list[str] = []

        def generate_content(self, *, model: str, contents: list[Any], config: Any) -> Any:
            self.calls.append(model)
            if len(self.calls) <= 2:
                raise RuntimeError("503 UNAVAILABLE: temporary spike")
            return SimpleNamespace(text=_sample_invoice_json(), usage_metadata=_FakeUsage(), candidates=[])

    models = _FlakyPrimaryModels()
    engine = SightlineAIEngine(
        model_name="gemini-3.8-flash",
        fallback_model="gemini-3.5-flash-lite",
        client=_FakeClient(models),  # type: ignore[arg-type]
    )
    res = engine.analyze_image(b"\x89PNGfake", "image/png", "invoice")
    assert models.calls == ["gemini-3.8-flash", "gemini-3.8-flash", "gemini-3.8-flash"]
    assert sleep_delays == [1.5, 3.0]
    assert res.metadata.model_used == "gemini-3.8-flash"
    assert res.metadata.used_fallback is False
    assert res.metadata.retry_count == 2


def test_both_primary_and_fallback_fail_reports_both(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("src.ai_engine.time.sleep", lambda _: None)

    class _BothFailModels:
        def __init__(self) -> None:
            self.calls: list[str] = []

        def generate_content(self, *, model: str, contents: list[Any], config: Any) -> Any:
            self.calls.append(model)
            if model == "gemini-3.8-flash":
                raise RuntimeError("503 UNAVAILABLE")
            raise RuntimeError("500 INTERNAL")

    models = _BothFailModels()
    engine = SightlineAIEngine(
        model_name="gemini-3.8-flash",
        fallback_model="gemini-3.5-flash-lite",
        client=_FakeClient(models),  # type: ignore[arg-type]
    )
    with pytest.raises(ModelUnavailableError) as exc_info:
        engine.analyze_image(b"\x89PNGfake", "image/png", "invoice")
    msg = str(exc_info.value)
    assert "gemini-3.8-flash" in msg
    assert "gemini-3.5-flash-lite" in msg
    assert "503" in msg
    assert "500" in msg
    assert models.calls == [
        "gemini-3.8-flash",
        "gemini-3.8-flash",
        "gemini-3.8-flash",
        "gemini-3.5-flash-lite",
    ]


@pytest.mark.parametrize(
    "err_msg",
    [
        "400 INVALID_ARGUMENT: invalid image",
        "401 UNAUTHENTICATED: bad api key",
        "403 PERMISSION_DENIED: restricted",
        "404 NOT_FOUND: unknown model",
        "429 RESOURCE_EXHAUSTED: quota exceeded",
    ],
)
def test_no_fallback_and_no_retry_on_client_or_quota_errors(
    monkeypatch: pytest.MonkeyPatch,
    err_msg: str,
) -> None:
    monkeypatch.setattr("src.ai_engine.time.sleep", lambda _: None)
    fake_models = _FakeModels(error=RuntimeError(err_msg))
    engine = SightlineAIEngine(
        model_name="gemini-3.8-flash",
        fallback_model="gemini-3.5-flash-lite",
        client=_FakeClient(fake_models),
    )
    with pytest.raises(Exception):
        engine.analyze_image(b"\x89PNGfake", "image/png", "invoice")
    # Must call ONLY the primary model ONCE (no retry, no fallback)
    assert [c["model"] for c in fake_models.calls] == ["gemini-3.8-flash"]


def test_primary_504_timeout_falls_back_immediately_once(monkeypatch: pytest.MonkeyPatch) -> None:
    sleep_delays: list[float] = []
    monkeypatch.setattr("src.ai_engine.time.sleep", lambda s: sleep_delays.append(s))

    class _TimeoutPrimaryModels:
        def __init__(self) -> None:
            self.calls: list[str] = []

        def generate_content(self, *, model: str, contents: list[Any], config: Any) -> Any:
            self.calls.append(model)
            if model == "gemini-3.8-flash":
                raise RuntimeError("504 DEADLINE_EXCEEDED")
            return SimpleNamespace(text=_sample_invoice_json(), usage_metadata=_FakeUsage(), candidates=[])

    models = _TimeoutPrimaryModels()
    engine = SightlineAIEngine(
        model_name="gemini-3.8-flash",
        fallback_model="gemini-3.5-flash-lite",
        client=_FakeClient(models),  # type: ignore[arg-type]
    )
    res = engine.analyze_image(b"\x89PNGfake", "image/png", "invoice")
    assert models.calls == ["gemini-3.8-flash", "gemini-3.5-flash-lite"]
    assert sleep_delays == []
    assert res.metadata.model_used == "gemini-3.5-flash-lite"
    assert res.metadata.used_fallback is True
    assert res.metadata.retry_count == 0
    assert res.metadata.primary_error_status == "504 DEADLINE_EXCEEDED"
