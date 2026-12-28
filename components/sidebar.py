"""Sidebar navigation and runtime status component for Sightline AI."""

from __future__ import annotations

import streamlit as st

from components.ui_helpers import brand_logo_svg, esc
from config import APP_NAME, APP_VERSION, AUTHOR_NAME, is_api_key_configured
from src.ai_engine import ConnectionTestResult

NAV_ITEMS: tuple[tuple[str, str], ...] = (
    ("dashboard", "Dashboard"),
    ("analyze", "New Analysis"),
    ("history", "Analysis History"),
    ("modes", "Analysis Modes"),
    ("settings", "Settings"),
    ("about", "About"),
)


def render_sidebar(
    active_page: str,
    active_model: str,
    connection_check: ConnectionTestResult | None = None,
) -> tuple[str, bool]:
    """Render the custom Sightline AI sidebar.

    Returns (selected_page_key, retest_connection_clicked).
    """
    selected = active_page
    retest_clicked = False

    with st.sidebar:
        st.markdown(
            f"""
            <div class="sl-brand">
                {brand_logo_svg(34)}
                <div>
                    <div class="sl-brand-name">{esc(APP_NAME)}</div>
                    <div class="sl-brand-sub">Visual Intelligence</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            '<div style="font-size:0.68rem;font-weight:600;letter-spacing:0.08em;'
            'text-transform:uppercase;color:#64748b;margin:0.2rem 0 0.45rem 0.2rem;">'
            'Workspace</div>',
            unsafe_allow_html=True,
        )

        for page_key, label in NAV_ITEMS:
            is_active = active_page == page_key
            if st.button(
                label,
                key=f"nav_{page_key}",
                type="primary" if is_active else "secondary",
                width="stretch",
            ):
                selected = page_key

        api_key_present = is_api_key_configured()
        if not api_key_present:
            dot_style = "background:#f59e0b;box-shadow:0 0 8px rgba(245,158,11,0.55);"
            status_title = "API Key Missing"
            status_desc = "Add GEMINI_API_KEY to the project root .env file."
        elif connection_check is not None and connection_check.connected:
            dot_style = "background:#22c55e;box-shadow:0 0 8px rgba(34,197,94,0.6);"
            status_title = "Gemini API Connected"
            latency_note = f" ({connection_check.latency_ms} ms)" if connection_check.latency_ms is not None else ""
            status_desc = f"Verified live SDK check{latency_note}."
        elif connection_check is not None and not connection_check.connected:
            dot_style = "background:#ef4444;box-shadow:0 0 8px rgba(239,68,68,0.55);"
            status_title = "Connection Failed"
            status_desc = connection_check.message
        else:
            dot_style = "background:#f59e0b;box-shadow:0 0 8px rgba(245,158,11,0.55);"
            status_title = "Key Loaded — Unverified"
            status_desc = "GEMINI_API_KEY found in .env. Run connection test."

        st.markdown(
            f"""
            <div class="sl-status-box">
                <div style="display:flex;align-items:center;font-weight:600;color:#e2e8f0;margin-bottom:0.24rem;">
                    <span class="sl-dot" style="{dot_style}"></span>{esc(status_title)}
                </div>
                <div style="color:#94a3b8;font-size:0.74rem;line-height:1.4;margin-bottom:0.48rem;">
                    {esc(status_desc)}
                </div>
                <div style="border-top:1px solid rgba(148,163,184,0.12);padding-top:0.42rem;">
                    <span style="color:#64748b;font-size:0.68rem;text-transform:uppercase;letter-spacing:0.06em;">Model</span><br/>
                    <span style="font-family:'JetBrains Mono',monospace;font-size:0.73rem;color:#c4b5fd;">{esc(active_model)}</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if st.button("Test API Connection", key="sidebar_test_api_btn", width="stretch"):
            retest_clicked = True

        st.markdown(
            f"""
            <div style="margin-top:1.1rem;padding-top:0.75rem;border-top:1px solid rgba(148,163,184,0.1);
                        font-size:0.72rem;color:#64748b;line-height:1.45;">
                v{esc(APP_VERSION)} · Built by <span style="color:#94a3b8;">{esc(AUTHOR_NAME)}</span><br/>
                Multimodal Visual Intelligence
            </div>
            """,
            unsafe_allow_html=True,
        )

    return selected, retest_clicked
