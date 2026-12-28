"""Pydantic schemas and resilient parsing for structured Gemini multimodal responses.

Design note:
Because Gemini's structured JSON schema enforcement (`response_schema`) requires
concrete, strongly-typed schemas (no arbitrary dict[str, Any]), each analysis mode
has its own Gemini schema model. After validation, every mode response is
normalized into the unified canonical `AnalysisResult` structure:

{
  "analysis_type": "receipt",
  "summary": "Short useful summary",
  "extracted_data": {},
  "key_findings": [],
  "evidence": [],
  "uncertain_fields": [],
  "missing_fields": [],
  "confidence_status": "high",
  "limitations": []
}

Confidence levels (HIGH / MEDIUM / LOW) are qualitative model-estimated labels
indicating visual clarity and grounding—NOT calibrated probabilities.
"""

from __future__ import annotations

import json
import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError as PydanticValidationError

from config import AnalysisModeId

ConfidenceLabel = Literal["HIGH", "MEDIUM", "LOW"]
OverallConfidence = Literal["high", "medium", "low"]
FieldStatus = Literal["present", "missing", "unreadable", "ambiguous"]
UncertaintyStatus = Literal["unreadable", "ambiguous", "partial", "missing"]


class MalformedResponseError(ValueError):
    """Raised when the model output cannot be parsed into the expected schema."""

    def __init__(self, message: str, raw_preview: str = "") -> None:
        super().__init__(message)
        self.raw_preview = raw_preview


# ---------------------------------------------------------------------------
# Shared Structured Sub-Models
# ---------------------------------------------------------------------------
class FieldValue(BaseModel):
    """A single extracted field with explicit confidence, status, and visual evidence."""

    model_config = ConfigDict(extra="ignore")

    value: str | None = Field(
        default=None,
        description="Extracted value verbatim as shown on the image, or null if not visible or unreadable.",
    )
    confidence: ConfidenceLabel = Field(
        default="LOW",
        description="Qualitative model estimate of readability: HIGH, MEDIUM, or LOW.",
    )
    status: FieldStatus = Field(
        default="missing",
        description="present (clearly read), missing (absent from document), unreadable (present but obscured/blurry), or ambiguous (unclear meaning/digits).",
    )
    evidence: str | None = Field(
        default=None,
        description="Short visual citation (region on image or verbatim snippet) supporting this value.",
    )


class EvidenceItem(BaseModel):
    """Visual evidence supporting a finding or extracted field."""

    model_config = ConfigDict(extra="ignore")

    claim: str = Field(description="The specific value or observation supported by the image.")
    location: str = Field(description="Where in the image this evidence appears (e.g., top-right header, bottom total row).")
    excerpt: str | None = Field(default=None, description="Short verbatim visible text or visual cue, if readable.")
    confidence: ConfidenceLabel = Field(default="MEDIUM")


class UncertainField(BaseModel):
    """Explicit record of unreadable, partial, ambiguous, or missing information."""

    model_config = ConfigDict(extra="ignore")

    field: str = Field(description="Name of the affected field or chart region.")
    status: UncertaintyStatus = Field(description="One of: unreadable, ambiguous, partial, missing.")
    reason: str = Field(description="Why the information could not be read reliably.")
    suggestion: str | None = Field(
        default=None,
        description="Actionable advice for the user (e.g., retake closer photo, flatten page, provide uncropped image).",
    )


class LineItem(BaseModel):
    """Line item for receipts or invoices."""

    model_config = ConfigDict(extra="ignore")

    description: str = Field(description="Item or service description as printed.")
    quantity: str | None = Field(default=None, description="Quantity if explicitly shown, else null.")
    unit_price: str | None = Field(default=None, description="Unit price if explicitly shown, else null.")
    total: str | None = Field(default=None, description="Line total if explicitly shown, else null.")
    confidence: ConfidenceLabel = Field(default="MEDIUM")
    evidence: str | None = Field(default=None, description="Row/region citation or OCR clue.")


class BillChargeItem(BaseModel):
    """Individual charge or fee line on a utility bill or account statement."""

    model_config = ConfigDict(extra="ignore")

    category: str = Field(description="Charge type, e.g., Energy Charge, Fixed Fee, Tax, Late Fee.")
    description: str = Field(description="Line description as printed on the bill.")
    amount: str | None = Field(default=None, description="Monetary amount with currency if shown, else null.")
    confidence: ConfidenceLabel = Field(default="MEDIUM")
    evidence: str | None = Field(default=None)


class MenuDishItem(BaseModel):
    """Single dish/item extracted from a restaurant menu."""

    model_config = ConfigDict(extra="ignore")

    category: str = Field(default="Uncategorized", description="Menu section/category header.")
    name: str = Field(description="Dish or beverage name as printed.")
    price: str | None = Field(default=None, description="Price as shown including currency symbol if present, else null.")
    description: str | None = Field(default=None, description="Dish description if printed, else null.")
    dietary_label: str | None = Field(
        default=None,
        description="Explicitly indicated label ONLY (e.g., Vegetarian, Non-Vegetarian, Vegan, GF). Return null if NOT explicitly marked on the menu.",
    )
    confidence: ConfidenceLabel = Field(default="MEDIUM")
    evidence: str | None = Field(default=None)


class ChartDataPoint(BaseModel):
    """Structured point extracted from a chart ONLY when visually readable."""

    model_config = ConfigDict(extra="ignore")

    series: str | None = Field(default="Series 1", description="Series or legend label if applicable.")
    label: str = Field(description="Category, x-axis tick, or slice label.")
    value: float | None = Field(
        default=None,
        description="Numeric value ONLY if directly labeled or unambiguously readable from gridlines; otherwise null.",
    )
    value_text: str | None = Field(default=None, description="Formatted label text as printed (e.g., '42%', '$1.2M', '~30').")
    unit: str | None = Field(default=None, description="Unit if shown (%, USD, units, etc.).")
    is_approximate: bool = Field(
        default=False,
        description="True if estimated from axis ticks rather than explicitly printed as a data label.",
    )
    confidence: ConfidenceLabel = Field(default="MEDIUM")


class KeyValueNote(BaseModel):
    """Flexible grounded observation for Custom VQA mode."""

    model_config = ConfigDict(extra="ignore")

    label: str = Field(description="Short topic or element name.")
    value: str = Field(description="Observed value or concise explanation.")
    confidence: ConfidenceLabel = Field(default="MEDIUM")
    evidence: str | None = Field(default=None)


# ---------------------------------------------------------------------------
# Mode-Specific Extracted Data Models
# ---------------------------------------------------------------------------
class ReceiptExtractedData(BaseModel):
    model_config = ConfigDict(extra="ignore")

    merchant_name: FieldValue = Field(default_factory=FieldValue)
    merchant_address: FieldValue = Field(default_factory=FieldValue)
    transaction_date: FieldValue = Field(default_factory=FieldValue)
    transaction_time: FieldValue = Field(default_factory=FieldValue)
    currency: FieldValue = Field(default_factory=FieldValue)
    items: list[LineItem] = Field(default_factory=list)
    subtotal: FieldValue = Field(default_factory=FieldValue)
    tax: FieldValue = Field(default_factory=FieldValue)
    discount: FieldValue = Field(default_factory=FieldValue)
    tip: FieldValue = Field(default_factory=FieldValue)
    final_total: FieldValue = Field(default_factory=FieldValue)
    payment_method: FieldValue = Field(default_factory=FieldValue)
    receipt_number: FieldValue = Field(default_factory=FieldValue)


class InvoiceExtractedData(BaseModel):
    model_config = ConfigDict(extra="ignore")

    invoice_number: FieldValue = Field(default_factory=FieldValue)
    seller_name: FieldValue = Field(default_factory=FieldValue)
    seller_details: FieldValue = Field(default_factory=FieldValue)
    customer_name: FieldValue = Field(default_factory=FieldValue)
    customer_details: FieldValue = Field(default_factory=FieldValue)
    invoice_date: FieldValue = Field(default_factory=FieldValue)
    due_date: FieldValue = Field(default_factory=FieldValue)
    currency: FieldValue = Field(default_factory=FieldValue)
    line_items: list[LineItem] = Field(default_factory=list)
    subtotal: FieldValue = Field(default_factory=FieldValue)
    tax: FieldValue = Field(default_factory=FieldValue)
    total_amount: FieldValue = Field(default_factory=FieldValue)
    payment_status: FieldValue = Field(
        default_factory=FieldValue,
        description="Populate ONLY if payment status (e.g., PAID, UNPAID, DUE, OVERDUE) is explicitly visible.",
    )
    payment_terms: FieldValue = Field(default_factory=FieldValue)


class BillExtractedData(BaseModel):
    model_config = ConfigDict(extra="ignore")

    provider: FieldValue = Field(default_factory=FieldValue)
    bill_type: FieldValue = Field(default_factory=FieldValue)
    account_number: FieldValue = Field(default_factory=FieldValue)
    billing_period: FieldValue = Field(default_factory=FieldValue)
    previous_reading: FieldValue = Field(default_factory=FieldValue)
    current_reading: FieldValue = Field(default_factory=FieldValue)
    total_consumption: FieldValue = Field(default_factory=FieldValue)
    currency: FieldValue = Field(default_factory=FieldValue)
    charges: list[BillChargeItem] = Field(default_factory=list)
    additional_fees: list[BillChargeItem] = Field(default_factory=list)
    tax: FieldValue = Field(default_factory=FieldValue)
    total_payable: FieldValue = Field(default_factory=FieldValue)
    due_date: FieldValue = Field(default_factory=FieldValue)


class MenuExtractedData(BaseModel):
    model_config = ConfigDict(extra="ignore")

    restaurant_name: FieldValue = Field(default_factory=FieldValue)
    currency: FieldValue = Field(default_factory=FieldValue)
    categories: list[str] = Field(default_factory=list)
    items: list[MenuDishItem] = Field(default_factory=list)
    dietary_legend_visible: bool = Field(
        default=False,
        description="True only if an explicit legend/symbol key for veg/non-veg/allergens is visible.",
    )
    notes: list[str] = Field(default_factory=list)
    answer_to_question: str | None = Field(
        default=None,
        description="Direct answer to the user's specific question about the menu.",
    )


class ChartExtractedData(BaseModel):
    model_config = ConfigDict(extra="ignore")

    chart_title: FieldValue = Field(default_factory=FieldValue)
    chart_type: FieldValue = Field(default_factory=FieldValue)
    x_axis_label: FieldValue = Field(default_factory=FieldValue)
    y_axis_label: FieldValue = Field(default_factory=FieldValue)
    unit: FieldValue = Field(default_factory=FieldValue)
    legend_series: list[str] = Field(default_factory=list)
    highest_value: FieldValue = Field(default_factory=FieldValue)
    lowest_value: FieldValue = Field(default_factory=FieldValue)
    trend_summary: str | None = Field(default=None)
    comparison_notes: list[str] = Field(default_factory=list)
    conclusion: str | None = Field(default=None)
    answer_to_question: str | None = Field(default=None)
    values_are_exact: bool = Field(
        default=False,
        description="True only if explicit data labels are printed directly on bars/points/slices.",
    )
    chart_data_points: list[ChartDataPoint] = Field(
        default_factory=list,
        description="Include points ONLY when supported by visible labels or clear axis scale. Leave empty if chart is too blurry or ambiguous.",
    )


class CustomVQAExtractedData(BaseModel):
    model_config = ConfigDict(extra="ignore")

    direct_answer: str = Field(description="Clear, grounded answer directly addressing the user's question.")
    image_type: FieldValue = Field(default_factory=FieldValue)
    key_observations: list[KeyValueNote] = Field(default_factory=list)
    extracted_text: str | None = Field(
        default=None,
        description="Readable text extracted from the image when relevant or requested; null if no readable text.",
    )
    visible_issues_or_relationships: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Concrete Gemini API Response Schemas (passed to `response_schema`)
# ---------------------------------------------------------------------------
class _BaseGeminiEnvelope(BaseModel):
    model_config = ConfigDict(extra="ignore")

    title: str = Field(description="Short descriptive title for this analysis (4-8 words).")
    summary: str = Field(description="Concise executive summary of what was understood and key caveats.")
    key_findings: list[str] = Field(default_factory=list, description="3 to 6 concise grounded takeaways.")
    evidence: list[EvidenceItem] = Field(default_factory=list, description="Visual evidence citations.")
    uncertain_fields: list[UncertainField] = Field(
        default_factory=list,
        description="Fields that are unreadable, blurry, cut off, or ambiguous.",
    )
    missing_fields: list[str] = Field(
        default_factory=list,
        description="Expected fields for this mode that are genuinely absent from the image.",
    )
    confidence_status: OverallConfidence = Field(
        default="medium",
        description="Overall qualitative estimate: high, medium, or low.",
    )
    limitations: list[str] = Field(
        default_factory=list,
        description="Image quality, cropping, rotation, lighting, or readability limitations.",
    )


class GeminiReceiptResponse(_BaseGeminiEnvelope):
    extracted_data: ReceiptExtractedData


class GeminiInvoiceResponse(_BaseGeminiEnvelope):
    extracted_data: InvoiceExtractedData


class GeminiBillResponse(_BaseGeminiEnvelope):
    extracted_data: BillExtractedData


class GeminiMenuResponse(_BaseGeminiEnvelope):
    extracted_data: MenuExtractedData


class GeminiChartResponse(_BaseGeminiEnvelope):
    extracted_data: ChartExtractedData


class GeminiCustomResponse(_BaseGeminiEnvelope):
    extracted_data: CustomVQAExtractedData


MODE_RESPONSE_SCHEMAS: dict[AnalysisModeId, type[_BaseGeminiEnvelope]] = {
    "receipt": GeminiReceiptResponse,
    "invoice": GeminiInvoiceResponse,
    "bill": GeminiBillResponse,
    "menu": GeminiMenuResponse,
    "chart": GeminiChartResponse,
    "custom": GeminiCustomResponse,
}


# ---------------------------------------------------------------------------
# Unified Canonical Result Model (Returned to UI, DB, and Exports)
# ---------------------------------------------------------------------------
class AnalysisResult(BaseModel):
    """Canonical structured result persisted and rendered across Sightline AI."""

    model_config = ConfigDict(extra="ignore")

    title: str = "Visual Analysis"
    analysis_type: AnalysisModeId
    summary: str
    extracted_data: dict[str, Any] = Field(default_factory=dict)
    key_findings: list[str] = Field(default_factory=list)
    evidence: list[EvidenceItem] = Field(default_factory=list)
    uncertain_fields: list[UncertainField] = Field(default_factory=list)
    missing_fields: list[str] = Field(default_factory=list)
    confidence_status: OverallConfidence = "medium"
    limitations: list[str] = Field(default_factory=list)

    def to_canonical_dict(self) -> dict[str, Any]:
        """Return exact schema specified in product requirements."""
        return {
            "analysis_type": self.analysis_type,
            "summary": self.summary,
            "extracted_data": self.extracted_data,
            "key_findings": self.key_findings,
            "evidence": [item.model_dump() for item in self.evidence],
            "uncertain_fields": [item.model_dump() for item in self.uncertain_fields],
            "missing_fields": self.missing_fields,
            "confidence_status": self.confidence_status,
            "limitations": self.limitations,
        }

    def to_full_dict(self) -> dict[str, Any]:
        """Return full persisted representation including display title."""
        payload = self.to_canonical_dict()
        payload["title"] = self.title
        return payload


# ---------------------------------------------------------------------------
# Resilient JSON Parsing Utilities
# ---------------------------------------------------------------------------
def _extract_json_text(raw_text: str) -> str:
    """Strip markdown code fences or surrounding prose to locate a JSON object."""
    text = raw_text.strip()
    if not text:
        raise MalformedResponseError("The AI model returned an empty response.")

    # Remove ```json ... ``` wrappers if present
    fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        return fenced.group(1).strip()

    if text.startswith("{") and text.endswith("}"):
        return text

    # Fallback: slice from first '{' to last '}'
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start : end + 1]

    raise MalformedResponseError(
        "The AI model response did not contain a valid JSON object.",
        raw_preview=text[:400],
    )


def _normalize_confidence(value: Any) -> OverallConfidence:
    if isinstance(value, str):
        norm = value.strip().lower()
        if norm in ("high", "medium", "low"):
            return norm  # type: ignore[return-value]
    return "medium"


def _dedupe_strings(items: list[str]) -> list[str]:
    seen: set[str] = set()
    output: list[str] = []
    for item in items:
        cleaned = str(item).strip()
        if cleaned and cleaned.lower() not in seen:
            seen.add(cleaned.lower())
            output.append(cleaned)
    return output


def _augment_uncertainty_from_fields(
    extracted_data: dict[str, Any],
    uncertain_fields: list[UncertainField],
    missing_fields: list[str],
) -> tuple[list[UncertainField], list[str]]:
    """Cross-check extracted FieldValue objects so missing/unreadable fields stay surfaced."""
    existing_uncertain_names = {u.field.strip().lower() for u in uncertain_fields}
    updated_uncertain = list(uncertain_fields)
    updated_missing = list(missing_fields)

    for key, val in extracted_data.items():
        if not isinstance(val, dict) or "status" not in val:
            continue
        label = key.replace("_", " ").title()
        status = str(val.get("status", "")).lower()
        confidence = str(val.get("confidence", "")).upper()
        field_val = val.get("value")

        if status == "missing" or (field_val is None and status not in ("unreadable", "ambiguous")):
            updated_missing.append(label)
        elif status in ("unreadable", "ambiguous") or (field_val is not None and confidence == "LOW"):
            if label.lower() not in existing_uncertain_names:
                reason = (
                    "Marked as unreadable in the document."
                    if status == "unreadable"
                    else "Marked as ambiguous or low visual confidence."
                )
                updated_uncertain.append(
                    UncertainField(
                        field=label,
                        status="unreadable" if status == "unreadable" else "ambiguous",
                        reason=reason,
                        suggestion="Upload a clearer, closer, or higher-resolution image of this section if needed.",
                    )
                )
                existing_uncertain_names.add(label.lower())

    return updated_uncertain, _dedupe_strings(updated_missing)


def parse_model_response(raw_text: str, mode: AnalysisModeId) -> AnalysisResult:
    """Validate raw Gemini text output against the mode schema and normalize it."""
    json_candidate = _extract_json_text(raw_text)

    try:
        raw_payload = json.loads(json_candidate)
    except json.JSONDecodeError as exc:
        raise MalformedResponseError(
            f"The AI model returned malformed JSON ({exc.msg}). Please retry the analysis.",
            raw_preview=json_candidate[:400],
        ) from exc

    if not isinstance(raw_payload, dict):
        raise MalformedResponseError(
            "Expected a JSON object from the AI model, but received a different type.",
            raw_preview=json_candidate[:400],
        )

    schema_cls = MODE_RESPONSE_SCHEMAS[mode]

    # Strict parse first; if minor envelope quirks happen, try normalizing top-level keys
    try:
        validated = schema_cls.model_validate(raw_payload)
        extracted_dict = validated.extracted_data.model_dump()
        uncertain_list, missing_list = _augment_uncertainty_from_fields(
            extracted_dict,
            validated.uncertain_fields,
            validated.missing_fields,
        )
        return AnalysisResult(
            title=validated.title.strip() or f"{mode.title()} Analysis",
            analysis_type=mode,
            summary=validated.summary.strip() or "Analysis completed.",
            extracted_data=extracted_dict,
            key_findings=_dedupe_strings(validated.key_findings),
            evidence=validated.evidence,
            uncertain_fields=uncertain_list,
            missing_fields=missing_list,
            confidence_status=_normalize_confidence(validated.confidence_status),
            limitations=_dedupe_strings(validated.limitations),
        )
    except PydanticValidationError as exc:
        # Attempt safe fallback ONLY if a real `summary` or `extracted_data` exists
        summary = str(raw_payload.get("summary", "")).strip()
        extracted_raw = raw_payload.get("extracted_data")
        if summary and isinstance(extracted_raw, dict):
            limitations = [str(x) for x in raw_payload.get("limitations", []) if x]
            limitations.append(
                "Response required lenient parsing because one or more fields deviated from the strict schema."
            )
            return AnalysisResult(
                title=str(raw_payload.get("title", f"{mode.title()} Analysis")).strip(),
                analysis_type=mode,
                summary=summary,
                extracted_data=extracted_raw,
                key_findings=[str(x) for x in raw_payload.get("key_findings", []) if x],
                evidence=[],
                uncertain_fields=[],
                missing_fields=[str(x) for x in raw_payload.get("missing_fields", []) if x],
                confidence_status=_normalize_confidence(raw_payload.get("confidence_status", "low")),
                limitations=_dedupe_strings(limitations),
            )
        raise MalformedResponseError(
            "The AI model response did not match the expected structured format. Please try again.",
            raw_preview=str(exc)[:400],
        ) from exc
