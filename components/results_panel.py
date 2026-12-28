"""Structured analysis results workspace with uncertainty callouts, charts, and exports."""

from __future__ import annotations

import json
from typing import Any

import plotly.graph_objects as go
import streamlit as st

from components.ui_helpers import (
    confidence_pill,
    esc,
    mode_pill,
    render_field_tile,
    render_html_table,
    render_image_preview_html,
)
from config import ANALYSIS_MODES
from src.export_manager import (
    export_csv_bytes,
    export_json_bytes,
    export_text_report_bytes,
    make_export_stem,
)


def _render_receipt_data(data: dict[str, Any]) -> None:
    keys = [
        ("Merchant", "merchant_name"),
        ("Address", "merchant_address"),
        ("Transaction Date", "transaction_date"),
        ("Transaction Time", "transaction_time"),
        ("Receipt #", "receipt_number"),
        ("Currency", "currency"),
        ("Subtotal", "subtotal"),
        ("Tax", "tax"),
        ("Discount", "discount"),
        ("Tip", "tip"),
        ("Final Total", "final_total"),
        ("Payment Method", "payment_method"),
    ]
    tiles = "".join(render_field_tile(lbl, data.get(k)) for lbl, k in keys)
    st.markdown(f'<div class="sl-field-grid">{tiles}</div>', unsafe_allow_html=True)

    items = data.get("items") or []
    st.markdown('<div class="sl-section-title">Purchased Items</div>', unsafe_allow_html=True)
    if items:
        rows = [
            [
                esc(item.get("description") or "—"),
                esc(item.get("quantity") or "—"),
                esc(item.get("unit_price") or "—"),
                f'<strong>{esc(item.get("total") or "—")}</strong>',
                confidence_pill(item.get("confidence")),
            ]
            for item in items
            if isinstance(item, dict)
        ]
        st.markdown(
            render_html_table(["Item", "Qty", "Unit Price", "Line Total", "Confidence"], rows),
            unsafe_allow_html=True,
        )
    else:
        st.info("No readable individual line items were extracted from this receipt.")


def _render_invoice_data(data: dict[str, Any]) -> None:
    keys = [
        ("Invoice Number", "invoice_number"),
        ("Invoice Date", "invoice_date"),
        ("Due Date", "due_date"),
        ("Payment Status", "payment_status"),
        ("Seller", "seller_name"),
        ("Seller Details", "seller_details"),
        ("Customer", "customer_name"),
        ("Customer Details", "customer_details"),
        ("Currency", "currency"),
        ("Subtotal", "subtotal"),
        ("Tax", "tax"),
        ("Total Amount", "total_amount"),
        ("Payment Terms", "payment_terms"),
    ]
    tiles = "".join(render_field_tile(lbl, data.get(k)) for lbl, k in keys)
    st.markdown(f'<div class="sl-field-grid">{tiles}</div>', unsafe_allow_html=True)

    line_items = data.get("line_items") or []
    st.markdown('<div class="sl-section-title">Invoice Line Items</div>', unsafe_allow_html=True)
    if line_items:
        rows = [
            [
                esc(item.get("description") or "—"),
                esc(item.get("quantity") or "—"),
                esc(item.get("unit_price") or "—"),
                f'<strong>{esc(item.get("total") or "—")}</strong>',
                confidence_pill(item.get("confidence")),
            ]
            for item in line_items
            if isinstance(item, dict)
        ]
        st.markdown(
            render_html_table(["Description", "Qty", "Unit Price", "Line Total", "Confidence"], rows),
            unsafe_allow_html=True,
        )
    else:
        st.info("No readable invoice line items were extracted.")


def _render_bill_data(data: dict[str, Any]) -> None:
    keys = [
        ("Provider", "provider"),
        ("Bill Type", "bill_type"),
        ("Account #", "account_number"),
        ("Billing Period", "billing_period"),
        ("Previous Reading", "previous_reading"),
        ("Current Reading", "current_reading"),
        ("Total Consumption", "total_consumption"),
        ("Currency", "currency"),
        ("Tax", "tax"),
        ("Total Payable", "total_payable"),
        ("Due Date", "due_date"),
    ]
    tiles = "".join(render_field_tile(lbl, data.get(k)) for lbl, k in keys)
    st.markdown(f'<div class="sl-field-grid">{tiles}</div>', unsafe_allow_html=True)

    charges = data.get("charges") or []
    fees = data.get("additional_fees") or []
    rows: list[list[str]] = []
    for group_label, items in (("Charge", charges), ("Additional Fee", fees)):
        for item in items:
            if isinstance(item, dict):
                rows.append(
                    [
                        f'<span class="sl-pill sl-pill-neutral">{esc(group_label)}</span>',
                        esc(item.get("category") or "—"),
                        esc(item.get("description") or "—"),
                        f'<strong>{esc(item.get("amount") or "—")}</strong>',
                        confidence_pill(item.get("confidence")),
                    ]
                )
    st.markdown('<div class="sl-section-title">Charges & Additional Fees</div>', unsafe_allow_html=True)
    if rows:
        st.markdown(
            render_html_table(["Type", "Category", "Description", "Amount", "Confidence"], rows),
            unsafe_allow_html=True,
        )
    else:
        st.info("No itemized charge or fee rows were extracted from this bill.")


def _render_menu_data(data: dict[str, Any]) -> None:
    if data.get("answer_to_question"):
        st.markdown(
            f"""
            <div class="sl-card" style="margin-bottom:0.85rem;border-color:rgba(124,92,252,0.34);">
                <div class="sl-field-label" style="margin-bottom:0.35rem;">Answer to Your Question</div>
                <div style="font-size:0.93rem;color:#f1f5f9;line-height:1.55;">{esc(data['answer_to_question'])}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    tiles = "".join(
        [
            render_field_tile("Restaurant", data.get("restaurant_name")),
            render_field_tile("Currency", data.get("currency")),
            render_field_tile(
                "Dietary Legend Visible",
                "Yes (Explicitly shown)" if data.get("dietary_legend_visible") else "No explicit legend visible",
            ),
            render_field_tile("Categories Found", ", ".join(data.get("categories") or []) or None),
        ]
    )
    st.markdown(f'<div class="sl-field-grid">{tiles}</div>', unsafe_allow_html=True)

    items = data.get("items") or []
    st.markdown('<div class="sl-section-title">Extracted Dishes</div>', unsafe_allow_html=True)
    if items:
        rows = [
            [
                esc(item.get("category") or "Uncategorized"),
                f'<strong>{esc(item.get("name") or "—")}</strong>',
                esc(item.get("price") or "—"),
                esc(item.get("description") or "—"),
                esc(item.get("dietary_label") or "Not marked"),
                confidence_pill(item.get("confidence")),
            ]
            for item in items
            if isinstance(item, dict)
        ]
        st.markdown(
            render_html_table(
                ["Category", "Dish", "Price", "Description", "Dietary Label (Explicit)", "Confidence"],
                rows,
            ),
            unsafe_allow_html=True,
        )
    else:
        st.info("No readable menu dishes were extracted.")

    notes = data.get("notes") or []
    if notes:
        st.markdown('<div class="sl-section-title">Menu Notes</div>', unsafe_allow_html=True)
        for note in notes:
            st.markdown(f"- {note}")


def _render_chart_figure(data: dict[str, Any]) -> None:
    """Render a Plotly chart ONLY when real numeric chart_data_points are available."""
    points = [
        p
        for p in (data.get("chart_data_points") or [])
        if isinstance(p, dict) and p.get("value") is not None and p.get("label")
    ]
    if len(points) < 2:
        st.caption(
            "Interactive reconstruction is omitted because fewer than two grounded numeric "
            "values could be reliably read from this chart."
        )
        return

    chart_type_obj = data.get("chart_type")
    chart_type_str = ""
    if isinstance(chart_type_obj, dict):
        chart_type_str = str(chart_type_obj.get("value") or "").lower()
    else:
        chart_type_str = str(chart_type_obj or "").lower()

    is_exact = bool(data.get("values_are_exact", False))
    any_approx = any(bool(p.get("is_approximate")) for p in points)
    suffix = " (Exact Labels)" if (is_exact and not any_approx) else " (Model-Estimated — Verify Against Original)"

    title_obj = data.get("chart_title")
    base_title = title_obj.get("value") if isinstance(title_obj, dict) else title_obj
    fig_title = f"{base_title or 'Reconstructed Chart'}{suffix}"

    palette = ["#7c5cfc", "#6366f1", "#38bdf8", "#22c55e", "#f59e0b", "#ec4899"]
    fig = go.Figure()

    if "pie" in chart_type_str or "donut" in chart_type_str:
        fig.add_trace(
            go.Pie(
                labels=[str(p["label"]) for p in points],
                values=[float(p["value"]) for p in points],
                hole=0.42 if "donut" in chart_type_str else 0.0,
                marker=dict(colors=palette),
                textinfo="label+percent",
            )
        )
    else:
        series_groups: dict[str, list[dict[str, Any]]] = {}
        for p in points:
            sname = str(p.get("series") or "Series 1")
            series_groups.setdefault(sname, []).append(p)

        for idx, (sname, spts) in enumerate(series_groups.items()):
            color = palette[idx % len(palette)]
            xs = [str(p["label"]) for p in spts]
            ys = [float(p["value"]) for p in spts]
            if "line" in chart_type_str or "trend" in chart_type_str:
                fig.add_trace(
                    go.Scatter(
                        x=xs,
                        y=ys,
                        mode="lines+markers",
                        name=sname,
                        line=dict(color=color, width=2.5),
                        marker=dict(size=7, color=color),
                    )
                )
            else:
                fig.add_trace(
                    go.Bar(
                        x=xs,
                        y=ys,
                        name=sname,
                        marker_color=color,
                    )
                )

    fig.update_layout(
        title=dict(text=fig_title, font=dict(size=14, color="#f1f5f9")),
        paper_bgcolor="rgba(15, 22, 41, 0.85)",
        plot_bgcolor="rgba(15, 22, 41, 0.45)",
        font=dict(family="Inter, sans-serif", color="#cbd5e1", size=12),
        margin=dict(l=40, r=24, t=48, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        xaxis=dict(gridcolor="rgba(148,163,184,0.12)"),
        yaxis=dict(gridcolor="rgba(148,163,184,0.12)"),
    )
    st.plotly_chart(fig, width="stretch")


def _render_chart_data(data: dict[str, Any]) -> None:
    if data.get("answer_to_question"):
        st.markdown(
            f"""
            <div class="sl-card" style="margin-bottom:0.85rem;border-color:rgba(124,92,252,0.34);">
                <div class="sl-field-label" style="margin-bottom:0.35rem;">Answer to Your Question</div>
                <div style="font-size:0.93rem;color:#f1f5f9;line-height:1.55;">{esc(data['answer_to_question'])}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    keys = [
        ("Chart Title", "chart_title"),
        ("Chart Type", "chart_type"),
        ("X-Axis", "x_axis_label"),
        ("Y-Axis", "y_axis_label"),
        ("Unit", "unit"),
        ("Highest Value", "highest_value"),
        ("Lowest Value", "lowest_value"),
        ("Numeric Precision", "values_are_exact"),
    ]
    tiles_html: list[str] = []
    for lbl, k in keys:
        if k == "values_are_exact":
            val = "Exact printed labels" if data.get(k) else "Estimated / partial labels"
            tiles_html.append(render_field_tile(lbl, val))
        else:
            tiles_html.append(render_field_tile(lbl, data.get(k)))
    st.markdown(f'<div class="sl-field-grid">{"".join(tiles_html)}</div>', unsafe_allow_html=True)

    if data.get("trend_summary"):
        st.markdown(f"**Trend Summary:** {data['trend_summary']}")
    if data.get("conclusion"):
        st.markdown(f"**Conclusion:** {data['conclusion']}")

    st.markdown('<div class="sl-section-title">Grounded Chart Data Points</div>', unsafe_allow_html=True)
    _render_chart_figure(data)

    points = data.get("chart_data_points") or []
    if points:
        rows = [
            [
                esc(p.get("series") or "Series 1"),
                esc(p.get("label") or "—"),
                esc(p.get("value_text") if p.get("value_text") else (p.get("value") if p.get("value") is not None else "Unreadable")),
                "Approximate" if p.get("is_approximate") else "Printed",
                confidence_pill(p.get("confidence")),
            ]
            for p in points
            if isinstance(p, dict)
        ]
        st.markdown(
            render_html_table(["Series", "Label", "Value", "Basis", "Confidence"], rows),
            unsafe_allow_html=True,
        )

    comparisons = data.get("comparison_notes") or []
    if comparisons:
        st.markdown('<div class="sl-section-title">Comparisons</div>', unsafe_allow_html=True)
        for comp in comparisons:
            st.markdown(f"- {comp}")


def _render_custom_data(data: dict[str, Any]) -> None:
    st.markdown(
        f"""
        <div class="sl-card" style="margin-bottom:0.9rem;border-color:rgba(124,92,252,0.34);">
            <div class="sl-field-label" style="margin-bottom:0.35rem;">Direct Answer</div>
            <div style="font-size:0.95rem;color:#f1f5f9;line-height:1.6;">{esc(data.get('direct_answer') or 'No direct answer returned.')}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if data.get("image_type"):
        st.markdown(
            f'<div class="sl-field-grid">{render_field_tile("Detected Image Type", data.get("image_type"))}</div>',
            unsafe_allow_html=True,
        )

    obs = data.get("key_observations") or []
    if obs:
        st.markdown('<div class="sl-section-title">Structured Observations</div>', unsafe_allow_html=True)
        rows = [
            [
                f'<strong>{esc(o.get("label") or "—")}</strong>',
                esc(o.get("value") or "—"),
                esc(o.get("evidence") or "—"),
                confidence_pill(o.get("confidence")),
            ]
            for o in obs
            if isinstance(o, dict)
        ]
        st.markdown(
            render_html_table(["Element", "Observation", "Evidence", "Confidence"], rows),
            unsafe_allow_html=True,
        )

    issues = data.get("visible_issues_or_relationships") or []
    if issues:
        st.markdown('<div class="sl-section-title">Visible Issues & Relationships</div>', unsafe_allow_html=True)
        for item in issues:
            st.markdown(f"- {item}")

    extracted_text = data.get("extracted_text")
    if extracted_text:
        st.markdown('<div class="sl-section-title">Readable Text Extracted</div>', unsafe_allow_html=True)
        st.code(str(extracted_text), language=None)


def render_results_panel(
    result_dict: dict[str, Any],
    *,
    title: str | None = None,
    thumbnail_bytes: bytes | None = None,
    metadata: dict[str, Any] | None = None,
) -> str | None:
    """Render the full structured analysis result workspace.

    Returns an optional navigation intent ('analyze' or 'history').
    """
    nav_intent: str | None = None
    mode = str(result_dict.get("analysis_type", "custom"))
    mode_name = ANALYSIS_MODES[mode].name if mode in ANALYSIS_MODES else mode.title()  # type: ignore[index]
    display_title = title or result_dict.get("title") or f"{mode_name} Result"
    confidence = str(result_dict.get("confidence_status", "medium")).lower()

    meta = metadata or {}
    meta_chips: list[str] = []
    if meta.get("model_used"):
        label_prefix = "Processed by (Fallback)" if meta.get("used_fallback") else "Processed by"
        meta_chips.append(f"{label_prefix}: {meta['model_used']}")
    if meta.get("retry_count"):
        meta_chips.append(f"Primary retries: {meta['retry_count']}")
    if meta.get("media_resolution"):
        meta_chips.append(f"Resolution: {meta['media_resolution']}")
    if meta.get("latency_ms"):
        meta_chips.append(f"Latency: {meta['latency_ms']} ms")
    if meta.get("total_tokens"):
        meta_chips.append(f"Tokens: {meta['total_tokens']}")
    if meta.get("created_at"):
        meta_chips.append(str(meta["created_at"]).replace("T", " ").replace("+00:00", " UTC"))

    chips_html = "".join(f'<span class="sl-meta-chip">{esc(c)}</span>' for c in meta_chips)

    # Header
    st.markdown(
        f"""
        <div class="sl-page-header">
            <div style="display:flex;flex-wrap:wrap;align-items:center;gap:0.5rem;margin-bottom:0.6rem;">
                {mode_pill(mode)}
                {confidence_pill(confidence)}
                <span style="font-size:0.74rem;color:#64748b;">
                    Model-estimated confidence label (not calibrated probability)
                </span>
            </div>
            <div class="sl-h1" style="font-size:1.75rem;">{esc(display_title)}</div>
            <div class="sl-meta-strip">{chips_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if meta.get("used_fallback"):
        primary_name = meta.get("primary_model") or "primary model"
        primary_err = meta.get("primary_error_status") or "temporary server error"
        retries = meta.get("retry_count", 0)
        st.info(
            f"Fallback model used: Primary model `{primary_name}` returned `{primary_err}` "
            f"after {retries} retry attempt(s). This analysis was completed by **`{meta.get('model_used')}`** "
            "using the exact same image, prompt, and structured schema."
        )

    # Top Actions
    act_c1, act_c2, act_c3 = st.columns([1.2, 1.1, 3.0])
    with act_c1:
        if st.button("New Analysis", type="primary", width="stretch", key="res_new_btn"):
            nav_intent = "analyze"
    with act_c2:
        if st.button("Analysis History", width="stretch", key="res_history_btn"):
            nav_intent = "history"

    # Thumbnail + Executive Summary
    sum_left, sum_right = st.columns([1.0, 2.7], gap="large")
    with sum_left:
        thumb_html = (
            render_image_preview_html(
                thumbnail_bytes,
                "image/jpeg",
                caption=meta.get("image_filename") or "Source Image",
                alt=meta.get("image_filename") or "Source Image",
                max_height_px=300,
                compact=True,
            )
            if thumbnail_bytes
            else None
        )
        if thumb_html:
            st.markdown(thumb_html, unsafe_allow_html=True)
        else:
            st.markdown(
                '<div class="sl-empty" style="padding:1.5rem 1rem;"><div class="sl-empty-desc">No preview image stored.</div></div>',
                unsafe_allow_html=True,
            )
    with sum_right:
        prompt_html = ""
        if meta.get("user_prompt"):
            prompt_html = (
                f'<div style="margin-top:0.75rem;padding-top:0.7rem;border-top:1px solid rgba(148,163,184,0.12);">'
                f'<div class="sl-field-label" style="margin-bottom:0.2rem;">Prompt Sent to Gemini</div>'
                f'<div style="font-size:0.84rem;color:#cbd5e1;line-height:1.45;">{esc(meta["user_prompt"])}</div>'
                f'</div>'
            )
        st.markdown(
            f"""
            <div class="sl-card" style="height:100%;">
                <div class="sl-field-label" style="margin-bottom:0.4rem;">Executive Summary</div>
                <div style="font-size:0.96rem;color:#f1f5f9;line-height:1.6;">
                    {esc(result_dict.get("summary") or "No summary returned.")}
                </div>
                {prompt_html}
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Prominent Uncertainty Banner (never buried!)
    uncertain_fields = result_dict.get("uncertain_fields") or []
    missing_fields = result_dict.get("missing_fields") or []
    limitations = result_dict.get("limitations") or []

    if uncertain_fields or missing_fields or confidence == "low":
        parts: list[str] = []
        if uncertain_fields:
            names = ", ".join(str(u.get("field", "Unknown")) for u in uncertain_fields[:6] if isinstance(u, dict))
            parts.append(f"<strong>{len(uncertain_fields)} uncertain/unreadable field(s)</strong>: {esc(names)}")
        if missing_fields:
            mnames = ", ".join(str(m) for m in missing_fields[:6])
            parts.append(f"<strong>{len(missing_fields)} missing field(s)</strong> (absent from image): {esc(mnames)}")
        if confidence == "low":
            parts.append("Overall readability is <strong>LOW</strong> — consider uploading a clearer, sharper image.")
        st.markdown(
            f"""
            <div class="sl-callout-warn">
                <div class="sl-callout-title">Uncertainty & Completeness Check</div>
                <div class="sl-callout-body">{"<br/>".join(parts)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Tabbed Deep Inspection
    tab_extracted, tab_evidence, tab_uncertainty, tab_json = st.tabs(
        [
            "Extracted Data",
            f"Findings & Evidence ({len(result_dict.get('evidence') or [])})",
            f"Uncertainty & Quality ({len(uncertain_fields) + len(missing_fields)})",
            "Canonical JSON",
        ]
    )

    data = result_dict.get("extracted_data") or {}
    with tab_extracted:
        if mode == "receipt":
            _render_receipt_data(data)
        elif mode == "invoice":
            _render_invoice_data(data)
        elif mode == "bill":
            _render_bill_data(data)
        elif mode == "menu":
            _render_menu_data(data)
        elif mode == "chart":
            _render_chart_data(data)
        else:
            _render_custom_data(data)

    with tab_evidence:
        findings = result_dict.get("key_findings") or []
        st.markdown('<div class="sl-section-title" style="margin-top:0.2rem;">Key Findings</div>', unsafe_allow_html=True)
        if findings:
            for item in findings:
                st.markdown(f"- {item}")
        else:
            st.caption("No key findings returned.")

        evidence_list = result_dict.get("evidence") or []
        st.markdown('<div class="sl-section-title">Supporting Visual Evidence</div>', unsafe_allow_html=True)
        if evidence_list:
            for ev in evidence_list:
                if not isinstance(ev, dict):
                    continue
                quote_html = (
                    f'<div class="sl-evidence-quote">"{esc(ev["excerpt"])}"</div>'
                    if ev.get("excerpt")
                    else ""
                )
                st.markdown(
                    f"""
                    <div class="sl-evidence-item">
                        <div style="display:flex;justify-content:space-between;align-items:center;gap:0.6rem;margin-bottom:0.25rem;">
                            <strong style="font-size:0.9rem;color:#f1f5f9;">{esc(ev.get("claim") or "")}</strong>
                            {confidence_pill(ev.get("confidence"))}
                        </div>
                        <div style="font-size:0.78rem;color:#94a3b8;">
                            Location: <span style="color:#cbd5e1;">{esc(ev.get("location") or "Unspecified")}</span>
                        </div>
                        {quote_html}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        else:
            st.caption("No visual evidence items returned.")

    with tab_uncertainty:
        st.markdown(
            '<div class="sl-section-title" style="margin-top:0.2rem;">Unreadable / Ambiguous / Partial Fields</div>',
            unsafe_allow_html=True,
        )
        if uncertain_fields:
            for uf in uncertain_fields:
                if not isinstance(uf, dict):
                    continue
                status_tag = str(uf.get("status") or "uncertain").upper()
                suggestion_html = (
                    f'<div style="font-size:0.79rem;color:#a995ff;margin-top:0.28rem;">Suggestion: {esc(uf["suggestion"])}</div>'
                    if uf.get("suggestion")
                    else ""
                )
                st.markdown(
                    f"""
                    <div class="sl-evidence-item" style="border-left:3px solid #f59e0b;">
                        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.25rem;">
                            <strong style="color:#f1f5f9;">{esc(uf.get("field") or "Unknown Field")}</strong>
                            <span class="sl-pill sl-pill-medium">{esc(status_tag)}</span>
                        </div>
                        <div style="font-size:0.84rem;color:#cbd5e1;">{esc(uf.get("reason") or "")}</div>
                        {suggestion_html}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        else:
            st.success("No unreadable or ambiguous fields were flagged in this analysis.")

        st.markdown(
            '<div class="sl-section-title">Missing Fields (Absent From Image)</div>',
            unsafe_allow_html=True,
        )
        if missing_fields:
            pills = "".join(f'<span class="sl-meta-chip">{esc(m)}</span>' for m in missing_fields)
            st.markdown(f'<div class="sl-meta-strip">{pills}</div>', unsafe_allow_html=True)
        else:
            st.caption("No expected fields were marked absent.")

        st.markdown('<div class="sl-section-title">Limitations</div>', unsafe_allow_html=True)
        if limitations:
            for lim in limitations:
                st.markdown(f"- {lim}")
        else:
            st.caption("No significant image or interpretation limitations were reported.")

        st.caption(
            "Note: Confidence levels (HIGH / MEDIUM / LOW) are model-estimated qualitative labels "
            "reflecting visual readability and grounding—not scientifically calibrated probabilities."
        )

    with tab_json:
        canonical_payload = {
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
        st.code(json.dumps(canonical_payload, indent=2, ensure_ascii=False), language="json")

    # Export Bar
    st.markdown('<div class="sl-section-title">Export Analysis</div>', unsafe_allow_html=True)
    stem = make_export_stem(display_title, mode)
    json_bytes = export_json_bytes(result_dict, metadata=meta or None)
    csv_bytes = export_csv_bytes(result_dict)
    report_bytes = export_text_report_bytes(result_dict, title=display_title, metadata=meta or None)

    ex1, ex2, ex3 = st.columns(3)
    with ex1:
        st.download_button(
            "Download JSON",
            data=json_bytes,
            file_name=f"{stem}.json",
            mime="application/json",
            width="stretch",
            key="dl_json_btn",
        )
    with ex2:
        st.download_button(
            "Download CSV Table",
            data=csv_bytes or b"",
            file_name=f"{stem}.csv",
            mime="text/csv",
            disabled=csv_bytes is None,
            width="stretch",
            key="dl_csv_btn",
        )
    with ex3:
        st.download_button(
            "Download Text Report",
            data=report_bytes,
            file_name=f"{stem}.txt",
            mime="text/plain",
            width="stretch",
            key="dl_txt_btn",
        )

    return nav_intent
