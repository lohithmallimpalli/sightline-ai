"""Sightline AI — Multimodal Visual Intelligence & Document Analysis Platform.

Main Streamlit application entrypoint wiring together the SaaS UI, Gemini
multimodal AI engine, SQLite history storage, and structured exports.
"""

from __future__ import annotations

import streamlit as st

from components.dashboard import render_dashboard
from components.history_panel import render_history_panel
from components.results_panel import render_results_panel
from components.sidebar import render_sidebar
from components.ui_helpers import esc
from components.upload_panel import render_upload_panel
from config import (
    ANALYSIS_MODES,
    APP_NAME,
    APP_TAGLINE,
    APP_VERSION,
    AUTHOR_NAME,
    DEFAULT_MEDIA_RESOLUTION,
    DEFAULT_MODEL,
    MEDIA_RESOLUTION_OPTIONS,
    MODE_ORDER,
    STYLES_DIR,
    SUPPORTED_MODELS,
    AnalysisModeId,
    MediaResolutionKey,
    ensure_directories,
    get_configured_model,
    get_env_file_mtime_ns,
    get_env_source_info,
    get_fallback_model,
    is_api_key_configured,
    load_environment,
)
from src.ai_engine import (
    ConnectionTestResult,
    SightlineAIEngine,
    SightlineAPIError,
    list_available_models,
    test_api_connection,
)
from src.database import (
    get_analysis,
    get_workspace_stats,
    init_db,
    list_analyses,
    save_analysis,
)
from src.response_parser import MalformedResponseError


# ---------------------------------------------------------------------------
# App Initialization & Theme Injection
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title=f"{APP_NAME} — Visual Intelligence Platform",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _load_css() -> None:
    css_path = STYLES_DIR / "main.css"
    if css_path.exists():
        css_text = css_path.read_text(encoding="utf-8")
        st.markdown(f"<style>{css_text}</style>", unsafe_allow_html=True)


def _init_session_state() -> None:
    ensure_directories()
    init_db()
    load_environment()
    defaults = {
        "page": "dashboard",
        "selected_mode": "receipt",
        "active_model": get_configured_model(),
        "fallback_model": get_fallback_model(),
        "default_media_resolution": DEFAULT_MEDIA_RESOLUTION,
        "active_result_dict": None,
        "active_result_title": None,
        "active_result_thumbnail": None,
        "active_result_metadata": None,
        "api_connection_check": None,
        "api_connection_fingerprint": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _current_connection_fingerprint(active_model: str) -> tuple[int | None, str, bool]:
    """Identify when `.env` or active model changes so stale check results are cleared."""
    return (get_env_file_mtime_ns(), active_model, is_api_key_configured())


def _run_connection_verification(active_model: str, *, force: bool = False) -> ConnectionTestResult | None:
    """Run a real Gemini SDK connectivity check when needed and cache it in session state."""
    load_environment(force_reload=force)
    fingerprint = _current_connection_fingerprint(active_model)

    if not is_api_key_configured():
        st.session_state["api_connection_check"] = None
        st.session_state["api_connection_fingerprint"] = fingerprint
        return None

    if not force and st.session_state.get("api_connection_fingerprint") == fingerprint:
        return st.session_state.get("api_connection_check")

    with st.spinner(f"Verifying live Gemini API connection ({active_model})..."):
        check_result = test_api_connection(model_name=active_model)

    st.session_state["api_connection_check"] = check_result
    st.session_state["api_connection_fingerprint"] = fingerprint
    return check_result


def _open_history_record(record_id: int) -> None:
    record = get_analysis(record_id)
    if record is None:
        st.warning("The selected history record could not be found.")
        return
    st.session_state["active_result_dict"] = record.result_dict
    st.session_state["active_result_title"] = record.title
    st.session_state["active_result_thumbnail"] = record.thumbnail_jpeg
    st.session_state["active_result_metadata"] = {
        "created_at": record.created_at,
        "model_used": record.model_used,
        "media_resolution": record.media_resolution,
        "latency_ms": record.latency_ms,
        "input_tokens": record.input_tokens,
        "output_tokens": record.output_tokens,
        "total_tokens": record.total_tokens,
        "image_filename": record.image_filename,
        "image_dimensions": record.image_dimensions,
        "user_prompt": record.user_prompt,
    }
    st.session_state["page"] = "results"


# ---------------------------------------------------------------------------
# Secondary Views: Modes, Settings, About
# ---------------------------------------------------------------------------
def _render_modes_view() -> None:
    st.markdown(
        """
        <div class="sl-page-header">
            <div class="sl-eyebrow">Capabilities</div>
            <div class="sl-h1">Supported Analysis Modes</div>
            <p class="sl-subtitle">
                Each mode enforces its own Pydantic schema, extraction guidelines, and uncertainty checks
                tailored to that visual domain.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    for row_start in (0, 3):
        cols = st.columns(3, gap="medium")
        for idx, col in enumerate(cols):
            mode_id = MODE_ORDER[row_start + idx]
            spec = ANALYSIS_MODES[mode_id]
            chips = "".join(f'<span class="sl-meta-chip">{esc(h)}</span>' for h in spec.extracted_highlights)
            with col:
                st.markdown(
                    f"""
                    <div class="sl-card" style="min-height:215px;display:flex;flex-direction:column;justify-content:space-between;margin-bottom:0.55rem;">
                        <div>
                            <span class="sl-mode-code">{esc(spec.badge)}</span>
                            <div class="sl-mode-name" style="font-size:1.05rem;">{esc(spec.name)}</div>
                            <div class="sl-mode-desc" style="margin-bottom:0.65rem;">{esc(spec.description)}</div>
                        </div>
                        <div class="sl-meta-strip" style="margin:0;">{chips}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                if st.button(f"Use {spec.short_name} Mode", key=f"modes_use_{mode_id}", width="stretch"):
                    st.session_state["selected_mode"] = mode_id
                    st.session_state["page"] = "analyze"
                    st.rerun()


def _render_settings_view() -> None:
    st.markdown(
        """
        <div class="sl-page-header">
            <div class="sl-eyebrow">Configuration</div>
            <div class="sl-h1">Settings & API Setup</div>
            <p class="sl-subtitle">
                Switch between supported vision-capable Gemini models, adjust default media resolution,
                and verify environment configuration. API keys are never displayed in the frontend.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_left, col_right = st.columns([1.2, 1.0], gap="large")
    with col_left:
        with st.container(border=True):
            st.markdown("#### Model Selection")
            model_options = list(SUPPORTED_MODELS.keys())
            current_model = st.session_state["active_model"]
            if current_model not in model_options:
                model_options.insert(0, current_model)

            chosen_model = st.selectbox(
                "Active Gemini Model",
                options=model_options,
                index=model_options.index(current_model),
                format_func=lambda m: (
                    f"{SUPPORTED_MODELS[m]['label']} ({m})" if m in SUPPORTED_MODELS else f"Custom ({m})"
                ),
            )
            custom_override = st.text_input(
                "Optional custom primary model ID",
                placeholder="Leave blank to use selection above (default from config.py)",
            )

            fb_options = ["(Disabled)"] + list(SUPPORTED_MODELS.keys())
            current_fb = st.session_state.get("fallback_model")
            if current_fb and current_fb not in fb_options:
                fb_options.append(current_fb)
            fb_index = fb_options.index(current_fb) if current_fb in fb_options else 0
            chosen_fb_label = st.selectbox(
                "Fallback Model (used once ONLY on 500/503 server errors)",
                options=fb_options,
                index=fb_index,
                format_func=lambda m: (
                    "Disabled (no automatic fallback)"
                    if m == "(Disabled)"
                    else (f"{SUPPORTED_MODELS[m]['label']} ({m})" if m in SUPPORTED_MODELS else m)
                ),
            )

            res_keys = list(MEDIA_RESOLUTION_OPTIONS.keys())
            chosen_res: MediaResolutionKey = st.selectbox(
                "Default Image Detail / Media Resolution",
                options=res_keys,
                index=res_keys.index(st.session_state["default_media_resolution"]),
                format_func=lambda k: f"{MEDIA_RESOLUTION_OPTIONS[k]['label']} — {MEDIA_RESOLUTION_OPTIONS[k]['description']}",
            )

            if st.button("Save Session Preferences", type="primary"):
                next_model = custom_override.strip() or chosen_model
                next_fb = None if chosen_fb_label == "(Disabled)" else chosen_fb_label
                st.session_state["active_model"] = next_model
                st.session_state["fallback_model"] = next_fb
                st.session_state["default_media_resolution"] = chosen_res
                st.success(
                    f"Updated primary model to `{next_model}`, "
                    f"fallback to `{next_fb or 'disabled'}`, and default resolution to `{chosen_res}`."
                )

    with col_right:
        env_info = get_env_source_info()
        ready = bool(env_info["key_configured"])
        conn_check: ConnectionTestResult | None = st.session_state.get("api_connection_check")

        if not ready:
            status_label = "API Key Missing"
            dot_style = "background:#f59e0b;box-shadow:0 0 8px rgba(245,158,11,0.55);"
            detail_msg = "GEMINI_API_KEY was not found or is still a placeholder."
        elif conn_check is not None and conn_check.connected:
            status_label = "Verified Connected"
            dot_style = "background:#22c55e;box-shadow:0 0 8px rgba(34,197,94,0.6);"
            detail_msg = conn_check.message
        elif conn_check is not None and not conn_check.connected:
            status_label = "Connection Failed"
            dot_style = "background:#ef4444;box-shadow:0 0 8px rgba(239,68,68,0.55);"
            detail_msg = conn_check.message
        else:
            status_label = "Key Loaded — Unverified"
            dot_style = "background:#f59e0b;box-shadow:0 0 8px rgba(245,158,11,0.55);"
            detail_msg = "GEMINI_API_KEY detected. Run a live connection test to verify."

        stats = get_workspace_stats()
        st.markdown(
            f"""
            <div class="sl-card" style="margin-bottom:0.85rem;">
                <div class="sl-field-label" style="margin-bottom:0.4rem;">API Connection Status</div>
                <div style="display:flex;align-items:center;font-weight:600;font-size:0.96rem;margin-bottom:0.35rem;">
                    <span class="sl-dot" style="{dot_style}"></span>{esc(status_label)}
                </div>
                <div style="font-size:0.82rem;color:#cbd5e1;line-height:1.45;margin-bottom:0.55rem;">
                    {esc(detail_msg)}
                </div>
                <div style="font-size:0.78rem;color:#94a3b8;line-height:1.5;border-top:1px solid rgba(148,163,184,0.12);padding-top:0.5rem;">
                    Root <code>.env</code> path: <code>{esc(env_info['env_path'])}</code><br/>
                    File detected: <strong>{'Yes' if env_info['env_exists'] else 'No'}</strong> ·
                    <code>GEMINI_API_KEY</code> loaded: <strong>{'Yes' if ready else 'No'}</strong><br/>
                    Keys are never displayed in the frontend or stored in SQLite.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("Test Live API Connection", type="primary", width="stretch", key="settings_test_api_btn"):
            result = _run_connection_verification(st.session_state["active_model"], force=True)
            if result is None:
                st.warning("GEMINI_API_KEY is not configured in the root .env file.")
            elif result.connected:
                st.success(result.message)
            else:
                st.error(result.message)

        st.markdown(
            f"""
            <div class="sl-card" style="margin-top:0.85rem;">
                <div class="sl-field-label" style="margin-bottom:0.4rem;">Local Storage</div>
                <div style="font-size:0.86rem;color:#cbd5e1;line-height:1.55;">
                    SQLite database: <code>data/sightline.db</code><br/>
                    Saved records: <strong>{stats.total_analyses}</strong>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if st.button("List Available Gemini Models", width="stretch", key="settings_list_models_btn"):
            try:
                discovered = list_available_models()
                st.session_state["discovered_models"] = discovered
                st.success(f"Found {len(discovered)} generateContent-capable Gemini models for your API key.")
            except SightlineAPIError as exc:
                st.error(str(exc))

        discovered_models = st.session_state.get("discovered_models")
        if discovered_models:
            with st.expander(f"Available Models ({len(discovered_models)})", expanded=True):
                st.code("\n".join(discovered_models), language=None)

    st.markdown('<div class="sl-section-title">How to Configure Your Gemini API Key</div>', unsafe_allow_html=True)
    st.code(
        "# 1. Copy the template environment file\n"
        "cp .env.example .env\n\n"
        "# 2. Edit .env and set your real Gemini API key\n"
        "GEMINI_API_KEY=your_real_api_key\n"
        f"GEMINI_MODEL={DEFAULT_MODEL}\n\n"
        "# 3. Restart Streamlit\n"
        "streamlit run app.py",
        language="bash",
    )


def _render_about_view() -> None:
    st.markdown(
        f"""
        <div class="sl-page-header">
            <div class="sl-eyebrow">About</div>
            <div class="sl-h1">{esc(APP_NAME)} v{esc(APP_VERSION)}</div>
            <p class="sl-subtitle">{esc(APP_TAGLINE)}</p>
        </div>
        <div class="sl-card" style="margin-bottom:1rem;">
            <div class="sl-field-label" style="margin-bottom:0.45rem;">Project Overview</div>
            <p style="font-size:0.9rem;color:#cbd5e1;line-height:1.65;margin:0 0 0.75rem;">
                Sightline AI is a portfolio-grade multimodal visual intelligence application built with
                Python, Streamlit, Pydantic, Pandas, Pillow, Plotly, SQLite, and the official unified
                <code>google-genai</code> SDK.
            </p>
            <p style="font-size:0.9rem;color:#cbd5e1;line-height:1.65;margin:0;">
                Rather than acting as a generic image-caption chatbot, it combines real image bytes and
                natural-language user prompts in a single Gemini multimodal call, enforces domain-specific
                Pydantic JSON schemas, attaches visual evidence citations, and explicitly separates
                <em>missing</em> information from <em>unreadable or ambiguous</em> information.
            </p>
        </div>
        <div class="sl-card" style="margin-bottom:1rem;">
            <div class="sl-field-label" style="margin-bottom:0.45rem;">Uncertainty Handling Principles</div>
            <ul style="font-size:0.88rem;color:#cbd5e1;line-height:1.65;margin:0;padding-left:1.2rem;">
                <li><strong>No silent guessing:</strong> Unreadable or absent values return <code>null</code>.</li>
                <li><strong>Explicit status separation:</strong> Distinguishes <code>missing</code> (absent) from <code>unreadable</code> and <code>ambiguous</code>.</li>
                <li><strong>Qualitative confidence labels:</strong> HIGH, MEDIUM, and LOW reflect model-estimated visual clarity—not calibrated statistical probabilities.</li>
                <li><strong>Prompt-injection defense:</strong> Text rendered inside images is treated strictly as untrusted data.</li>
            </ul>
        </div>
        <div class="sl-card">
            <div class="sl-field-label" style="margin-bottom:0.3rem;">Author</div>
            <div style="font-size:0.96rem;font-weight:600;color:#f1f5f9;">{esc(AUTHOR_NAME)}</div>
            <div style="font-size:0.82rem;color:#94a3b8;margin-top:0.2rem;">
                AI / Machine Learning Internship Portfolio Project
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Main Application Router
# ---------------------------------------------------------------------------
def main() -> None:
    _load_css()
    _init_session_state()

    active_page: str = st.session_state["page"]
    active_model: str = st.session_state["active_model"]

    # Always reload root `.env` if modified and verify live connection once per (env_mtime, model)
    connection_check = _run_connection_verification(active_model, force=False)

    selected_nav, retest_clicked = render_sidebar(
        active_page=active_page,
        active_model=active_model,
        connection_check=connection_check,
    )
    if retest_clicked:
        _run_connection_verification(active_model, force=True)
        st.rerun()

    if selected_nav != active_page:
        st.session_state["page"] = selected_nav
        st.rerun()

    page = st.session_state["page"]

    if page == "dashboard":
        stats = get_workspace_stats()
        recent = list_analyses(limit=5)
        nav_target, preselect_mode, reopen_id = render_dashboard(
            stats, recent, active_model, connection_check=connection_check
        )
        if preselect_mode is not None:
            st.session_state["selected_mode"] = preselect_mode
        if reopen_id is not None:
            _open_history_record(reopen_id)
            st.rerun()
        if nav_target is not None:
            st.session_state["page"] = nav_target
            st.rerun()

    elif page == "analyze":
        default_mode: AnalysisModeId = st.session_state.get("selected_mode", "receipt")
        default_res: MediaResolutionKey = st.session_state.get("default_media_resolution", DEFAULT_MEDIA_RESOLUTION)
        fallback_model: str | None = st.session_state.get("fallback_model")
        request = render_upload_panel(default_mode, default_res, active_model, fallback_model=fallback_model)

        if request is not None:
            engine = SightlineAIEngine(model_name=active_model, fallback_model=fallback_model or "none")
            with st.spinner(
                f"Analyzing image with {active_model}"
                + (f" (fallback: {fallback_model})" if fallback_model and fallback_model != active_model else "")
                + f" · {request.media_resolution} detail..."
            ):
                try:
                    engine_response = engine.analyze_image(
                        image_bytes=request.image.processed_bytes,
                        mime_type=request.image.mime_type,
                        mode=request.mode,
                        user_prompt=request.prompt,
                        media_resolution=request.media_resolution,
                    )
                except (SightlineAPIError, MalformedResponseError) as exc:
                    st.error(str(exc))
                    if isinstance(exc, SightlineAPIError) and exc.api_status:
                        st.caption(
                            f"Error code: {exc.status_code or '—'} ({exc.api_status}). "
                            "You can check available models or switch models in Settings."
                        )
                    return
                except Exception:
                    st.error(
                        "An unexpected error occurred while running the analysis. "
                        "Please verify your configuration and try again."
                    )
                    return

            res = engine_response.result
            meta = engine_response.metadata

            # Persist real completed analysis to SQLite
            save_analysis(
                res,
                user_prompt=request.prompt,
                model_used=meta.model_used,
                media_resolution=meta.media_resolution,
                image_filename=request.image.filename,
                image_dimensions=request.image.dimension_label,
                image_size_bytes=request.image.original_size_bytes,
                thumbnail_jpeg=request.image.thumbnail_jpeg,
                latency_ms=meta.latency_ms,
                input_tokens=meta.input_tokens,
                output_tokens=meta.output_tokens,
                total_tokens=meta.total_tokens,
                created_at=meta.timestamp_utc,
            )

            st.session_state["active_result_dict"] = res.to_full_dict()
            st.session_state["active_result_title"] = res.title
            st.session_state["active_result_thumbnail"] = request.image.thumbnail_jpeg
            st.session_state["active_result_metadata"] = {
                "created_at": meta.timestamp_utc,
                "model_used": meta.model_used,
                "primary_model": meta.primary_model,
                "used_fallback": meta.used_fallback,
                "retry_count": meta.retry_count,
                "primary_error_status": meta.primary_error_status,
                "media_resolution": meta.media_resolution,
                "latency_ms": meta.latency_ms,
                "input_tokens": meta.input_tokens,
                "output_tokens": meta.output_tokens,
                "total_tokens": meta.total_tokens,
                "image_filename": request.image.filename,
                "image_dimensions": request.image.dimension_label,
                "user_prompt": request.prompt,
            }
            st.session_state["page"] = "results"
            st.rerun()

    elif page == "results":
        result_dict = st.session_state.get("active_result_dict")
        if not result_dict:
            st.markdown(
                """
                <div class="sl-empty">
                    <div class="sl-empty-title">No active analysis loaded</div>
                    <div class="sl-empty-desc">
                        Start a new visual analysis or reopen a previous run from Analysis History.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if st.button("Start New Analysis", type="primary"):
                st.session_state["page"] = "analyze"
                st.rerun()
        else:
            intent = render_results_panel(
                result_dict,
                title=st.session_state.get("active_result_title"),
                thumbnail_bytes=st.session_state.get("active_result_thumbnail"),
                metadata=st.session_state.get("active_result_metadata"),
            )
            if intent:
                st.session_state["page"] = intent
                st.rerun()

    elif page == "history":
        reopen_id = render_history_panel()
        if reopen_id is not None:
            _open_history_record(reopen_id)
            st.rerun()

    elif page == "modes":
        _render_modes_view()

    elif page == "settings":
        _render_settings_view()

    elif page == "about":
        _render_about_view()


if __name__ == "__main__":
    main()
