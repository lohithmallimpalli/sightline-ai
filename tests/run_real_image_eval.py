"""Real-image end-to-end evaluation harness for Sightline AI.

Sends genuine test images in `test_images/` through the live Gemini API using
`SightlineAIEngine`, saves raw structured JSON responses into `reports/`, and
generates a Markdown evaluation report without fabricating any outputs.

Usage:
    python3 tests/run_real_image_eval.py
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Ensure project root is importable when invoked as a script
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import DEFAULT_MODEL, REPORTS_DIR, TEST_IMAGES_DIR, AnalysisModeId, is_api_key_configured
from src.ai_engine import SightlineAIEngine
from src.image_processor import process_image_bytes

# Expected test suite covering all 6 required categories
TEST_CASES: list[dict[str, Any]] = [
    {
        "id": "test_1_receipt",
        "category": "Photographed Shopping Receipt",
        "mode": "receipt",
        "filename_stem": "receipt",
        "prompt": "Extract merchant, date, time if visible, items, quantities, unit prices, tax, subtotal, total, and payment method. Flag any faded or unreadable text.",
        "expected": "Merchant name, date, line items, subtotal, tax, total, currency, and payment method (if visible).",
    },
    {
        "id": "test_2_invoice",
        "category": "Printed Invoice",
        "mode": "invoice",
        "filename_stem": "invoice",
        "prompt": "Extract invoice number, seller/customer info, invoice and due dates, line items, tax, total, and payment status only if explicitly visible.",
        "expected": "Invoice number, seller/customer details, dates, line items, tax breakdown, total, and explicit status (if any).",
    },
    {
        "id": "test_3_bill",
        "category": "Electricity or Utility Bill",
        "mode": "bill",
        "filename_stem": "bill",
        "prompt": "Extract provider, billing period, previous/current meter readings, total consumption, itemized charges, additional fees, total payable, and due date without inventing missing values.",
        "expected": "Provider, billing period, meter readings/usage (if shown), charges, fees, total payable, and due date.",
    },
    {
        "id": "test_4_menu",
        "category": "Restaurant Menu",
        "mode": "menu",
        "filename_stem": "menu",
        "prompt": "List categories, dishes, prices, descriptions, and vegetarian/non-vegetarian labels ONLY where explicitly indicated. Also identify the highest-priced readable dish.",
        "expected": "Categories, dish names, prices, descriptions, explicit dietary labels only, and highest-priced dish.",
    },
    {
        "id": "test_5_chart",
        "category": "Chart or Graph",
        "mode": "chart",
        "filename_stem": "chart",
        "prompt": "Identify the chart type, highest and lowest values, visible trend, and key conclusion. Do not invent exact numbers if labels are missing.",
        "expected": "Chart type, axes/legend, grounded values (marked approximate if estimated), trend, and conclusion.",
    },
    {
        "id": "test_6_difficult",
        "category": "Intentionally Blurry / Incomplete / Ambiguous Image",
        "mode": "custom",
        "filename_stem": "difficult",
        "prompt": "Read all text you can verify with certainty and explain which parts are unreadable, blurry, cropped, or ambiguous.",
        "expected": "Honest low-confidence assessment, null for unreadable values, explicit limitations, and suggestion to upload a clearer image.",
    },
]

SUPPORTED_EXTS = (".png", ".jpg", ".jpeg", ".webp")


def _find_test_image(stem: str) -> Path | None:
    for ext in SUPPORTED_EXTS:
        candidate = TEST_IMAGES_DIR / f"{stem}{ext}"
        if candidate.exists():
            return candidate
    return None


def main() -> int:
    timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    raw_dir = REPORTS_DIR / "raw_responses"
    raw_dir.mkdir(parents=True, exist_ok=True)

    api_ready = is_api_key_configured()
    engine = SightlineAIEngine(model_name=DEFAULT_MODEL)

    report_lines: list[str] = [
        "# Sightline AI — Real-Image Evaluation Report",
        "",
        f"- **Generated (UTC):** {timestamp}",
        f"- **Configured Model:** `{DEFAULT_MODEL}`",
        f"- **API Key Detected:** {'Yes' if api_ready else 'No (live calls skipped)'}",
        "",
        "> This report contains ONLY real execution results from the live Gemini API.",
        "> Any test lacking an API key or source image is honestly marked `NOT EXECUTED`.",
        "",
        "## Summary Table",
        "",
        "| Test ID | Category | Mode | Image File | Confidence | Uncertain | Missing | Status |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]

    details_blocks: list[str] = ["", "## Detailed Test Records", ""]
    executed_count = 0

    for case in TEST_CASES:
        image_path = _find_test_image(case["filename_stem"])
        mode: AnalysisModeId = case["mode"]

        if not image_path:
            report_lines.append(
                f"| `{case['id']}` | {case['category']} | `{mode}` | Missing (`{case['filename_stem']}.*`) | — | — | — | NOT EXECUTED (no image) |"
            )
            details_blocks.extend([
                f"### {case['id']}: {case['category']}",
                f"- **Status:** NOT EXECUTED — place a real image at `test_images/{case['filename_stem']}.{{png,jpg,jpeg,webp}}`.",
                f"- **Mode:** `{mode}`",
                f"- **Prompt:** {case['prompt']}",
                f"- **Expected Information:** {case['expected']}",
                "",
            ])
            continue

        if not api_ready:
            report_lines.append(
                f"| `{case['id']}` | {case['category']} | `{mode}` | `{image_path.name}` | — | — | — | NOT EXECUTED (no API key) |"
            )
            details_blocks.extend([
                f"### {case['id']}: {case['category']}",
                f"- **Status:** NOT EXECUTED — `GEMINI_API_KEY` not configured in `.env`.",
                f"- **Image:** `{image_path.name}`",
                f"- **Mode:** `{mode}`",
                f"- **Prompt:** {case['prompt']}",
                f"- **Expected Information:** {case['expected']}",
                "",
            ])
            continue

        processed = process_image_bytes(image_path.read_bytes(), filename=image_path.name)
        try:
            response = engine.analyze_image(
                image_bytes=processed.processed_bytes,
                mime_type=processed.mime_type,
                mode=mode,
                user_prompt=case["prompt"],
                media_resolution="high",
            )
            executed_count += 1
            res = response.result
            meta = response.metadata

            raw_out_path = raw_dir / f"{case['id']}.json"
            raw_out_path.write_text(
                json.dumps(
                    {
                        "test_id": case["id"],
                        "image_file": image_path.name,
                        "mode": mode,
                        "prompt": case["prompt"],
                        "metadata": {
                            "model_used": meta.model_used,
                            "media_resolution": meta.media_resolution,
                            "latency_ms": meta.latency_ms,
                            "total_tokens": meta.total_tokens,
                            "timestamp_utc": meta.timestamp_utc,
                        },
                        "result": res.to_canonical_dict(),
                    },
                    indent=2,
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            report_lines.append(
                f"| `{case['id']}` | {case['category']} | `{mode}` | `{image_path.name}` | "
                f"`{res.confidence_status.upper()}` | {len(res.uncertain_fields)} | {len(res.missing_fields)} | EXECUTED (manual accuracy check pending) |"
            )
            details_blocks.extend([
                f"### {case['id']}: {case['category']}",
                f"- **Image:** `{image_path.name}` ({processed.dimension_label})",
                f"- **Mode:** `{mode}` | **Model:** `{meta.model_used}` | **Latency:** {meta.latency_ms} ms",
                f"- **Prompt:** {case['prompt']}",
                f"- **Expected Information:** {case['expected']}",
                f"- **Confidence Status:** `{res.confidence_status.upper()}` (model-estimated)",
                f"- **Model Summary:** {res.summary}",
                f"- **Uncertain Fields:** {len(res.uncertain_fields)} | **Missing Fields:** {len(res.missing_fields)}",
                f"- **Raw Output Saved:** `reports/raw_responses/{case['id']}.json`",
                f"- **Accuracy Review:** *(Verify against the original image: Accurate / Partially Accurate / Incorrect)*",
                "",
            ])
        except Exception as exc:
            report_lines.append(
                f"| `{case['id']}` | {case['category']} | `{mode}` | `{image_path.name}` | — | — | — | ERROR |"
            )
            details_blocks.extend([
                f"### {case['id']}: {case['category']}",
                f"- **Status:** ERROR — {exc}",
                "",
            ])

    output_path = REPORTS_DIR / "test_report.md"
    output_path.write_text("\n".join(report_lines + details_blocks), encoding="utf-8")
    print(f"Wrote evaluation report to {output_path} ({executed_count}/{len(TEST_CASES)} executed live).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
