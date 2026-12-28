"""Local SQLite analysis history viewer with search, filter, reopen, and delete."""

from __future__ import annotations

import streamlit as st

from components.ui_helpers import confidence_pill, esc, mode_pill, render_image_preview_html
from config import ANALYSIS_MODES, MODE_ORDER
from src.database import clear_all_analyses, delete_analysis, list_analyses


def render_history_panel() -> int | None:
    """Render saved analysis history and return an ID to reopen if clicked."""
    reopen_id: int | None = None

    st.markdown(
        """
        <div class="sl-page-header">
            <div class="sl-eyebrow">Local Archive</div>
            <div class="sl-h1">Analysis History</div>
            <p class="sl-subtitle">
                Saved locally in SQLite (<code>data/sightline.db</code>). No API keys or raw high-resolution uploads are stored.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    f_col1, f_col2, f_col3 = st.columns([2.2, 1.2, 0.9])
    with f_col1:
        search_query = st.text_input(
            "Search history",
            placeholder="Search by title, summary, filename, or prompt...",
            label_visibility="collapsed",
            key="history_search_input",
        )
    with f_col2:
        mode_options = ["all"] + list(MODE_ORDER)
        mode_filter = st.selectbox(
            "Filter by mode",
            options=mode_options,
            format_func=lambda m: "All Modes" if m == "all" else ANALYSIS_MODES[m].name,  # type: ignore[index]
            label_visibility="collapsed",
            key="history_mode_filter",
        )
    with f_col3:
        clear_clicked = st.button("Clear All", width="stretch", key="history_clear_btn")

    if clear_clicked:
        st.session_state["confirm_clear_history"] = True

    if st.session_state.get("confirm_clear_history"):
        st.warning("This will permanently delete all saved local analysis history records.")
        c_yes, c_no, _ = st.columns([0.9, 0.9, 3.2])
        with c_yes:
            if st.button("Confirm Delete All", type="primary", width="stretch", key="confirm_clear_yes"):
                clear_all_analyses()
                st.session_state["confirm_clear_history"] = False
                st.rerun()
        with c_no:
            if st.button("Cancel", width="stretch", key="confirm_clear_no"):
                st.session_state["confirm_clear_history"] = False
                st.rerun()

    records = list_analyses(
        limit=100,
        mode_filter=mode_filter,
        search_query=search_query,
    )

    if not records:
        st.markdown(
            """
            <div class="sl-empty">
                <div class="sl-empty-title">No matching analyses found</div>
                <div class="sl-empty-desc">
                    Run a new visual analysis to build your history, or adjust your search and mode filters.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return None

    st.caption(f"Showing {len(records)} saved analysis record{'s' if len(records) != 1 else ''}.")

    for rec in records:
        with st.container(border=True):
            c_thumb, c_info, c_btns = st.columns([0.85, 3.7, 1.15])
            with c_thumb:
                if rec.thumbnail_jpeg:
                    thumb_html = render_image_preview_html(
                        rec.thumbnail_jpeg,
                        "image/jpeg",
                        alt=rec.title,
                        max_height_px=115,
                        compact=True,
                    )
                    if thumb_html:
                        st.markdown(thumb_html, unsafe_allow_html=True)
            with c_info:
                ts = rec.created_at.replace("T", " ").replace("+00:00", " UTC")
                st.markdown(
                    f"""
                    <div class="sl-history-meta">
                        {mode_pill(rec.analysis_type)}
                        {confidence_pill(rec.confidence_status)}
                        <span class="sl-pill sl-pill-neutral">{esc(rec.model_used)}</span>
                        <span style="font-family:'JetBrains Mono',monospace;font-size:0.71rem;color:#64748b;">{esc(ts)}</span>
                    </div>
                    <div class="sl-history-title">{esc(rec.title)}</div>
                    <div class="sl-history-summary">{esc(rec.summary)}</div>
                    <div style="font-family:'JetBrains Mono',monospace;font-size:0.71rem;color:#64748b;">
                        File: {esc(rec.image_filename)} · Uncertain: {rec.uncertain_count} · Missing: {rec.missing_count} · Latency: {rec.latency_ms} ms
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with c_btns:
                if st.button("Reopen", type="primary", width="stretch", key=f"hist_open_{rec.id}"):
                    reopen_id = rec.id
                if st.button("Delete", width="stretch", key=f"hist_del_{rec.id}"):
                    delete_analysis(rec.id)
                    st.rerun()

    return reopen_id
