"""Export generators for JSON, CSV tables, and clean human-readable reports."""

from __future__ import annotations

import json
import re
from typing import Any

import pandas as pd

from config import ANALYSIS_MODES, APP_NAME


def make_export_stem(title: str, analysis_type: str) -> str:
    """Build a safe download filename stem."""
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", title.strip().lower()).strip("_")
    slug = slug[:48] or "analysis"
    return f"sightline_{analysis_type}_{slug}"


def export_json_bytes(
    result_dict: dict[str, Any],
    metadata: dict[str, Any] | None = None,
) -> bytes:
    """Serialize the canonical analysis JSON (optionally with execution metadata)."""
    canonical = {
        "analysis_type": result_dict.get("analysis_type"),
        "summary": result_dict.get("summary"),
        "extracted_data": result_dict.get("extracted_data", {}),
        "key_findings": result_dict.get("key_findings", []),
        "evidence": result_dict.get("evidence", []),
        "uncertain_fields": result_dict.get("uncertain_fields", []),
        "missing_fields": result_dict.get("missing_fields", []),
        "confidence_status": result_dict.get("confidence_status", "medium"),
        "limitations": result_dict.get("limitations", []),
    }
    if metadata:
        canonical["metadata"] = metadata
    return json.dumps(canonical, indent=2, ensure_ascii=False).encode("utf-8")


def extract_tabular_dataframe(result_dict: dict[str, Any]) -> pd.DataFrame | None:
    """Return the primary structured table for CSV export when applicable."""
    mode = str(result_dict.get("analysis_type", ""))
    data = result_dict.get("extracted_data", {})
    if not isinstance(data, dict):
        return None

    rows: list[dict[str, Any]] = []

    if mode == "receipt":
        for item in data.get("items", []) or []:
            if isinstance(item, dict):
                rows.append(
                    {
                        "Description": item.get("description"),
                        "Quantity": item.get("quantity"),
                        "Unit Price": item.get("unit_price"),
                        "Total": item.get("total"),
                        "Confidence": item.get("confidence"),
                        "Evidence": item.get("evidence"),
                    }
                )
    elif mode == "invoice":
        for item in data.get("line_items", []) or []:
            if isinstance(item, dict):
                rows.append(
                    {
                        "Description": item.get("description"),
                        "Quantity": item.get("quantity"),
                        "Unit Price": item.get("unit_price"),
                        "Total": item.get("total"),
                        "Confidence": item.get("confidence"),
                        "Evidence": item.get("evidence"),
                    }
                )
    elif mode == "bill":
        for group_name, key in (("Charge", "charges"), ("Additional Fee", "additional_fees")):
            for item in data.get(key, []) or []:
                if isinstance(item, dict):
                    rows.append(
                        {
                            "Group": group_name,
                            "Category": item.get("category"),
                            "Description": item.get("description"),
                            "Amount": item.get("amount"),
                            "Confidence": item.get("confidence"),
                            "Evidence": item.get("evidence"),
                        }
                    )
    elif mode == "menu":
        for item in data.get("items", []) or []:
            if isinstance(item, dict):
                rows.append(
                    {
                        "Category": item.get("category"),
                        "Dish": item.get("name"),
                        "Price": item.get("price"),
                        "Description": item.get("description"),
                        "Dietary Label (Explicit)": item.get("dietary_label"),
                        "Confidence": item.get("confidence"),
                    }
                )
    elif mode == "chart":
        for pt in data.get("chart_data_points", []) or []:
            if isinstance(pt, dict):
                rows.append(
                    {
                        "Series": pt.get("series"),
                        "Label": pt.get("label"),
                        "Numeric Value": pt.get("value"),
                        "Display Text": pt.get("value_text"),
                        "Unit": pt.get("unit"),
                        "Approximate": pt.get("is_approximate"),
                        "Confidence": pt.get("confidence"),
                    }
                )
    elif mode == "custom":
        for obs in data.get("key_observations", []) or []:
            if isinstance(obs, dict):
                rows.append(
                    {
                        "Observation": obs.get("label"),
                        "Value": obs.get("value"),
                        "Confidence": obs.get("confidence"),
                        "Evidence": obs.get("evidence"),
                    }
                )

    if rows:
        return pd.DataFrame(rows)

    # Fallback: flatten scalar FieldValue entries so structured docs can still export CSV
    fallback_rows: list[dict[str, Any]] = []
    for k, v in data.items():
        if isinstance(v, dict) and "value" in v and "status" in v:
            fallback_rows.append(
                {
                    "Field": k.replace("_", " ").title(),
                    "Value": v.get("value"),
                    "Status": v.get("status"),
                    "Confidence": v.get("confidence"),
                    "Evidence": v.get("evidence"),
                }
            )
    if fallback_rows:
        return pd.DataFrame(fallback_rows)

    return None


def export_csv_bytes(result_dict: dict[str, Any]) -> bytes | None:
    """Export primary extracted table as UTF-8 CSV bytes, or None if no tabular data."""
    df = extract_tabular_dataframe(result_dict)
    if df is None or df.empty:
        return None
    return df.to_csv(index=False).encode("utf-8")


def _format_field_value(obj: Any) -> str:
    if isinstance(obj, dict) and "status" in obj:
        val = obj.get("value")
        conf = obj.get("confidence", "LOW")
        status = obj.get("status", "missing")
        if val is None or val == "":
            return f"Not available ({status}, {conf})"
        return f"{val} [{conf}]"
    if obj is None or obj == "":
        return "Not available"
    return str(obj)


def export_text_report_bytes(
    result_dict: dict[str, Any],
    *,
    title: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> bytes:
    """Generate a clean plain-text report suitable for sharing or archiving."""
    mode = str(result_dict.get("analysis_type", "custom"))
    mode_name = ANALYSIS_MODES[mode].name if mode in ANALYSIS_MODES else mode.title()  # type: ignore[index]
    heading = title or result_dict.get("title") or f"{mode_name} Report"

    lines: list[str] = [
        "=" * 72,
        f"{APP_NAME.upper()} — VISUAL ANALYSIS REPORT",
        "=" * 72,
        f"Title:             {heading}",
        f"Analysis Mode:     {mode_name}",
        f"Confidence Status: {str(result_dict.get('confidence_status', 'medium')).upper()} (model-estimated label)",
    ]

    if metadata:
        if metadata.get("created_at"):
            lines.append(f"Timestamp (UTC):   {metadata['created_at']}")
        if metadata.get("model_used"):
            lines.append(f"Model:             {metadata['model_used']}")
        if metadata.get("image_filename"):
            lines.append(f"Image File:        {metadata['image_filename']}")
        if metadata.get("image_dimensions"):
            lines.append(f"Dimensions:        {metadata['image_dimensions']}")
        if metadata.get("user_prompt"):
            lines.append(f"User Question:     {metadata['user_prompt']}")

    lines.extend([
        "",
        "SUMMARY",
        "-" * 72,
        str(result_dict.get("summary", "No summary provided.")),
        "",
        "EXTRACTED FIELDS",
        "-" * 72,
    ])

    data = result_dict.get("extracted_data", {})
    if isinstance(data, dict):
        for key, value in data.items():
            label = key.replace("_", " ").title()
            if isinstance(value, dict) and "status" in value:
                lines.append(f"  {label}: {_format_field_value(value)}")
            elif isinstance(value, (str, int, float, bool)) and value != "":
                lines.append(f"  {label}: {value}")
            elif isinstance(value, list) and value and all(isinstance(x, str) for x in value):
                lines.append(f"  {label}: {', '.join(value)}")

    df = extract_tabular_dataframe(result_dict)
    if df is not None and not df.empty:
        lines.extend(["", "STRUCTURED TABLE", "-" * 72])
        lines.append(df.fillna("—").to_string(index=False))

    findings = result_dict.get("key_findings", [])
    if findings:
        lines.extend(["", "KEY FINDINGS", "-" * 72])
        for item in findings:
            lines.append(f"  - {item}")

    evidence = result_dict.get("evidence", [])
    if evidence:
        lines.extend(["", "VISUAL EVIDENCE", "-" * 72])
        for ev in evidence:
            if isinstance(ev, dict):
                claim = ev.get("claim", "")
                loc = ev.get("location", "unspecified region")
                conf = ev.get("confidence", "MEDIUM")
                excerpt = ev.get("excerpt")
                extra = f' | "{excerpt}"' if excerpt else ""
                lines.append(f"  - [{conf}] {claim} (Location: {loc}{extra})")

    uncertain = result_dict.get("uncertain_fields", [])
    if uncertain:
        lines.extend(["", "UNCERTAIN / UNREADABLE FIELDS", "-" * 72])
        for uf in uncertain:
            if isinstance(uf, dict):
                lines.append(
                    f"  - {uf.get('field', 'Unknown')} [{str(uf.get('status', 'uncertain')).upper()}]: "
                    f"{uf.get('reason', '')}"
                )
                if uf.get("suggestion"):
                    lines.append(f"    Suggestion: {uf['suggestion']}")

    missing = result_dict.get("missing_fields", [])
    if missing:
        lines.extend(["", "MISSING FIELDS (NOT PRESENT ON IMAGE)", "-" * 72])
        for mf in missing:
            lines.append(f"  - {mf}")

    limitations = result_dict.get("limitations", [])
    if limitations:
        lines.extend(["", "LIMITATIONS", "-" * 72])
        for lim in limitations:
            lines.append(f"  - {lim}")

    lines.extend([
        "",
        "=" * 72,
        "Note: Confidence levels (HIGH / MEDIUM / LOW) are qualitative model-estimated",
        "labels based on visual clarity—not scientifically calibrated probabilities.",
        f"Generated by {APP_NAME}.",
        "=" * 72,
    ])
    return "\n".join(lines).encode("utf-8")
