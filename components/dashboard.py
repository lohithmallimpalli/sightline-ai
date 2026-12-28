"""Home dashboard view showing real SQLite stats, mode shortcuts, and recent analyses."""

from __future__ import annotations

import streamlit as st

from components.ui_helpers import confidence_pill, esc, mode_pill, render_image_preview_html
from config import (
    ANALYSIS_MODES,
    APP_NAME,
    APP_TAGLINE,
    MAX_FILE_SIZE_MB,
    MODE_ORDER,
    AnalysisModeId,
    is_api_key_configured,
)
from src.ai_engine import ConnectionTestResult
from src.database import HistoryRecord, WorkspaceStats


def render_dashboard(
    stats: WorkspaceStats,
    recent_records: list[HistoryRecord],
    active_model: str,
    connection_check: ConnectionTestResult | None = None,
) -> tuple[str | None, AnalysisModeId | None, int | None]:
    """Render the landing dashboard.

    Returns (navigate_to_page, preselect_mode, reopen_history_id).
    """
    nav_target: str | None = None
    selected_mode: AnalysisModeId | None = None
    reopen_id: int | None = None

    if not is_api_key_configured():
        api_status = "API Key Required"
    elif connection_check is not None and connection_check.connected:
        api_status = "Verified Connected"
    elif connection_check is not None and not connection_check.connected:
        api_status = "Connection Failed"
    else:
        api_status = "Key Loaded (Unverified)"

    st.markdown(
        f"""
        <div class="sl-hero">
            <div class="sl-eyebrow">Multimodal Intelligence Workspace</div>
            <div class="sl-h1">{esc(APP_NAME)}</div>
            <p class="sl-subtitle">
                {esc(APP_TAGLINE)}. Upload real receipts, invoices, utility bills, menus,
                charts, or technical images to extract structured data, inspect visual evidence,
                and surface missing or unreadable fields without guesswork.
            </p>
            <div class="sl-meta-strip" style="margin-bottom:0;">
                <span class="sl-meta-chip">Formats: PNG · JPG · JPEG · WEBP</span>
                <span class="sl-meta-chip">Max Upload: {MAX_FILE_SIZE_MB} MB</span>
                <span class="sl-meta-chip">Model: {esc(active_model)}</span>
                <span class="sl-meta-chip">Status: {esc(api_status)}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    cta_col1, cta_col2, cta_col3 = st.columns([1.3, 1.1, 2.6])
    with cta_col1:
        if st.button("Start New Analysis", type="primary", width="stretch", key="dash_start_btn"):
            nav_target = "analyze"
    with cta_col2:
        if st.button("View History", width="stretch", key="dash_history_btn"):
            nav_target = "history"

    # Real workspace KPIs from local SQLite database only
    st.markdown('<div class="sl-section-title">Workspace Activity (Local Session Data)</div>', unsafe_allow_html=True)
    st.markdown(
        f"""
        <div class="sl-kpi-grid">
            <div class="sl-kpi">
                <div class="sl-kpi-label">Saved Analyses</div>
                <div class="sl-kpi-value">{stats.total_analyses}</div>
                <div class="sl-kpi-meta">Stored in local SQLite history</div>
            </div>
            <div class="sl-kpi">
                <div class="sl-kpi-label">High Confidence Runs</div>
                <div class="sl-kpi-value">{stats.high_confidence}</div>
                <div class="sl-kpi-meta">Model-estimated label</div>
            </div>
            <div class="sl-kpi">
                <div class="sl-kpi-label">Uncertain Fields Flagged</div>
                <div class="sl-kpi-value">{stats.total_uncertain_fields}</div>
                <div class="sl-kpi-meta">Unreadable or ambiguous items</div>
            </div>
            <div class="sl-kpi">
                <div class="sl-kpi-label">Missing Fields Reported</div>
                <div class="sl-kpi-value">{stats.total_missing_fields}</div>
                <div class="sl-kpi-meta">Absent from source documents</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 6 Analysis Mode Shortcut Cards
    st.markdown('<div class="sl-section-title">Analysis Modes</div>', unsafe_allow_html=True)
    for row_start in (0, 3):
        cols = st.columns(3, gap="medium")
        for idx, col in enumerate(cols):
            mode_id = MODE_ORDER[row_start + idx]
            spec = ANALYSIS_MODES[mode_id]
            count = stats.analyses_by_mode.get(mode_id, 0)
            count_note = f"{count} run{'s' if count != 1 else ''}"
            with col:
                st.markdown(
                    f"""
                    <div class="sl-mode-card">
                        <div>
                            <div style="display:flex;justify-content:space-between;align-items:center;">
                                <span class="sl-mode-code">{esc(spec.badge)}</span>
                                <span style="font-family:'JetBrains Mono',monospace;font-size:0.7rem;color:#64748b;">{esc(count_note)}</span>
                            </div>
                            <div class="sl-mode-name">{esc(spec.name)}</div>
                            <div class="sl-mode-desc">{esc(spec.description)}</div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                if st.button(f"Open {spec.short_name}", key=f"dash_mode_{mode_id}", width="stretch"):
                    selected_mode = mode_id
                    nav_target = "analyze"

    # Recent Analyses
    st.markdown('<div class="sl-section-title">Recent Analyses</div>', unsafe_allow_html=True)
    if not recent_records:
        st.markdown(
            """
            <div class="sl-empty">
                <div class="sl-empty-title">No analyses recorded yet</div>
                <div class="sl-empty-desc">
                    Upload a real receipt, invoice, utility bill, menu, chart, or photo in
                    <strong>New Analysis</strong>. Every completed run is saved locally in SQLite
                    for inspection, reopening, and export.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        for rec in recent_records[:5]:
            with st.container(border=True):
                c_thumb, c_body, c_action = st.columns([0.9, 4.2, 1.0])
                with c_thumb:
                    if rec.thumbnail_jpeg:
                        thumb_html = render_image_preview_html(
                            rec.thumbnail_jpeg,
                            "image/jpeg",
                            alt=rec.title,
                            max_height_px=110,
                            compact=True,
                        )
                        if thumb_html:
                            st.markdown(thumb_html, unsafe_allow_html=True)
                with c_body:
                    st.markdown(
                        f"""
                        <div class="sl-history-meta">
                            {mode_pill(rec.analysis_type)}
                            {confidence_pill(rec.confidence_status)}
                            <span style="font-family:'JetBrains Mono',monospace;font-size:0.72rem;color:#64748b;">
                                {esc(rec.created_at.replace('T', ' ').replace('+00:00', ' UTC'))}
                            </span>
                        </div>
                        <div class="sl-history-title">{esc(rec.title)}</div>
                        <div class="sl-history-summary">{esc(rec.summary)}</div>
                        """,
                        unsafe_allow_html=True,
                    )
                with c_action:
                    if st.button("Open", key=f"dash_reopen_{rec.id}", width="stretch"):
                        reopen_id = rec.id
                        nav_target = "results"

    return nav_target, selected_mode, reopen_id
