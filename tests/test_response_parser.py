"""Unit tests for Pydantic schema validation and malformed response handling."""

import json

import pytest

from src.response_parser import MalformedResponseError, parse_model_response


def test_parse_valid_receipt_canonical_structure() -> None:
    payload = {
        "title": "Sample Coffee Shop Receipt",
        "summary": "Extracted merchant, date, two items, tax, and total. Payment method is absent.",
        "extracted_data": {
            "merchant_name": {"value": "Corner Roast", "confidence": "HIGH", "status": "present", "evidence": "top header"},
            "transaction_date": {"value": "2026-10-14", "confidence": "HIGH", "status": "present", "evidence": "line 3"},
            "transaction_time": {"value": None, "confidence": "LOW", "status": "unreadable", "evidence": "smudged ink"},
            "currency": {"value": "USD", "confidence": "HIGH", "status": "present", "evidence": "$ symbol"},
            "items": [
                {"description": "Latte", "quantity": "1", "unit_price": "4.50", "total": "4.50", "confidence": "HIGH", "evidence": "row 1"}
            ],
            "subtotal": {"value": "4.50", "confidence": "HIGH", "status": "present", "evidence": "subtotal line"},
            "tax": {"value": "0.36", "confidence": "HIGH", "status": "present", "evidence": "tax line"},
            "final_total": {"value": "4.86", "confidence": "HIGH", "status": "present", "evidence": "bottom bold line"},
            "payment_method": {"value": None, "confidence": "LOW", "status": "missing", "evidence": None},
        },
        "key_findings": ["Subtotal + tax equals printed total ($4.86)."],
        "evidence": [{"claim": "Total is $4.86", "location": "bottom-right", "excerpt": "TOTAL $4.86", "confidence": "HIGH"}],
        "uncertain_fields": [],
        "missing_fields": [],
        "confidence_status": "medium",
        "limitations": ["Transaction time is smudged."],
    }

    parsed = parse_model_response(json.dumps(payload), mode="receipt")
    canonical = parsed.to_canonical_dict()

    assert canonical["analysis_type"] == "receipt"
    assert canonical["confidence_status"] == "medium"
    assert canonical["extracted_data"]["merchant_name"]["value"] == "Corner Roast"
    # Auto-augmented from field status: unreadable -> uncertain_fields, missing -> missing_fields
    assert any(u["field"] == "Transaction Time" for u in canonical["uncertain_fields"])
    assert "Payment Method" in canonical["missing_fields"]


def test_parse_strips_markdown_json_fences() -> None:
    payload = {
        "title": "Diagram Review",
        "summary": "Identified two connected services.",
        "extracted_data": {
            "direct_answer": "The API connects to PostgreSQL.",
            "image_type": {"value": "diagram", "confidence": "HIGH", "status": "present", "evidence": "box-and-arrow layout"},
            "key_observations": [],
            "extracted_text": "API -> DB",
            "visible_issues_or_relationships": ["Single arrow from API to DB"],
        },
        "key_findings": ["One directional dependency shown."],
        "evidence": [],
        "uncertain_fields": [],
        "missing_fields": [],
        "confidence_status": "high",
        "limitations": [],
    }
    wrapped = f"Here is the structured output:\n```json\n{json.dumps(payload)}\n```\nDone."
    parsed = parse_model_response(wrapped, mode="custom")
    assert parsed.extracted_data["direct_answer"] == "The API connects to PostgreSQL."
    assert parsed.confidence_status == "high"


def test_parse_rejects_empty_response() -> None:
    with pytest.raises(MalformedResponseError, match="empty"):
        parse_model_response("   ", mode="receipt")


def test_parse_rejects_malformed_json() -> None:
    with pytest.raises(MalformedResponseError, match="malformed JSON"):
        parse_model_response("{bad json: [1, 2}", mode="invoice")


def test_parse_rejects_truncated_json() -> None:
    with pytest.raises(MalformedResponseError, match="valid JSON object"):
        parse_model_response("{bad json: [1, 2", mode="invoice")


def test_parse_rejects_non_json_prose() -> None:
    with pytest.raises(MalformedResponseError, match="valid JSON object"):
        parse_model_response("Sorry, I could not read the image.", mode="bill")


def test_parse_lenient_fallback_when_envelope_valid_but_extra_drift() -> None:
    drifted = {
        "title": "Chart Summary",
        "summary": "Bar chart comparing Q1 and Q2.",
        "extracted_data": {"chart_data_points": "not-a-valid-list"},
        "confidence_status": "low",
    }
    parsed = parse_model_response(json.dumps(drifted), mode="chart")
    assert parsed.summary == "Bar chart comparing Q1 and Q2."
    assert parsed.confidence_status == "low"
    assert any("lenient" in lim.lower() for lim in parsed.limitations)
