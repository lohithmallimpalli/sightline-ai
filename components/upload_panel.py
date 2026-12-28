"""Image upload and multimodal prompt workspace component."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import streamlit as st

from components.ui_helpers import esc, render_image_preview_html
from config import (
    ALLOWED_STREAMLIT_TYPES,
    ANALYSIS_MODES,
    MAX_FILE_SIZE_MB,
    MEDIA_RESOLUTION_OPTIONS,
    MODE_ORDER,
    AnalysisModeId,
    MediaResolutionKey,
    is_api_key_configured,
)
from src.image_processor import ProcessedImage, process_image_bytes
from src.validators import ValidationError, format_file_size, validate_prompt


@dataclass(frozen=True)
class AnalysisRequest:
    """Validated user request ready to send to the Gemini multimodal engine."""

    image: ProcessedImage
    mode: AnalysisModeId
    prompt: str
    media_resolution: MediaResolutionKey


def _reset_upload_state() -> None:
    st.session_state["upload_nonce"] = st.session_state.get("upload_nonce", 0) + 1
    st.session_state.pop("active_processed_image", None)
    st.session_state.pop("active_image_digest", None)


def render_upload_panel(
    default_mode: AnalysisModeId,
    default_resolution: MediaResolutionKey,
    active_model: str,
    fallback_model: str | None = None,
) -> AnalysisRequest | None:
    """Render the image upload, preview, mode selector, and prompt workspace.

    Returns an AnalysisRequest when the user clicks 'Analyze Image' with valid inputs.
    """
    st.markdown(
        """
        <div class="sl-page-header">
            <div class="sl-eyebrow">Multimodal Workspace</div>
            <div class="sl-h1">New Visual Analysis</div>
            <p class="sl-subtitle">
                Upload a real image, choose an analysis mode, and enter your question or
                extraction instruction. Both image bytes and prompt are sent together to Gemini.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not is_api_key_configured():
        st.markdown(
            """
            <div class="sl-callout-warn">
                <div class="sl-callout-title">Gemini API Key Not Configured</div>
                <div class="sl-callout-body">
                    You can still upload, preview, and inspect image quality diagnostics below.
                    To run real multimodal analyses, copy <code>.env.example</code> to <code>.env</code>,
                    set <code>GEMINI_API_KEY</code>, and restart the app. See <strong>Settings</strong> for details.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    left_col, right_col = st.columns([1.15, 1.0], gap="large")

    # ------------------------------------------------------------------
    # LEFT COLUMN: Upload, Large Preview, Metadata & Pre-flight Quality
    # ------------------------------------------------------------------
    with left_col:
        st.markdown('<div class="sl-section-title" style="margin-top:0;">1. Source Image</div>', unsafe_allow_html=True)

        nonce = st.session_state.get("upload_nonce", 0)
        uploaded_file = st.file_uploader(
            "Drag and drop an image or browse files",
            type=ALLOWED_STREAMLIT_TYPES,
            accept_multiple_files=False,
            key=f"image_uploader_{nonce}",
            help=f"Supported formats: PNG, JPG, JPEG, WEBP (up to {MAX_FILE_SIZE_MB} MB).",
        )

        if uploaded_file is not None:
            raw_bytes = uploaded_file.getvalue()
            digest = hashlib.sha256(raw_bytes).hexdigest()
            if st.session_state.get("active_image_digest") != digest:
                try:
                    processed = process_image_bytes(
                        file_bytes=raw_bytes,
                        filename=uploaded_file.name,
                        declared_mime=uploaded_file.type,
                    )
                    st.session_state["active_processed_image"] = processed
                    st.session_state["active_image_digest"] = digest
                except ValidationError as exc:
                    st.session_state.pop("active_processed_image", None)
                    st.session_state.pop("active_image_digest", None)
                    st.error(str(exc))

        processed_img: ProcessedImage | None = st.session_state.get("active_processed_image")

        if processed_img is not None:
            preview_html = render_image_preview_html(
                processed_img.processed_bytes,
                processed_img.mime_type,
                caption=f"{processed_img.filename} — {processed_img.dimension_label}",
                alt=processed_img.filename,
                max_height_px=540,
            )
            if preview_html is not None:
                st.markdown(preview_html, unsafe_allow_html=True)
            else:
                st.error(
                    "Unable to render the uploaded image preview. "
                    "Please try re-uploading a valid PNG, JPG, JPEG, or WEBP file."
                )

            orient_chip = (
                '<span class="sl-meta-chip">EXIF Oriented</span>'
                if processed_img.orientation_corrected
                else ""
            )
            resize_chip = (
                '<span class="sl-meta-chip">Safely Resized</span>'
                if processed_img.was_resized
                else ""
            )
            quality_color = (
                "#86efac"
                if not processed_img.quality.has_warnings
                else "#fcd34d"
            )
            st.markdown(
                f"""
                <div class="sl-meta-strip">
                    <span class="sl-meta-chip">{esc(processed_img.original_format)}</span>
                    <span class="sl-meta-chip">{esc(format_file_size(processed_img.original_size_bytes))}</span>
                    <span class="sl-meta-chip">{esc(processed_img.dimension_label)}</span>
                    <span class="sl-meta-chip" style="color:{quality_color};">
                        Quality: {esc(processed_img.quality.status_label)}
                    </span>
                    {orient_chip}{resize_chip}
                </div>
                """,
                unsafe_allow_html=True,
            )

            if processed_img.quality.has_warnings:
                warning_items = "".join(
                    f"<li>{esc(w)}</li>" for w in processed_img.quality.warnings
                )
                st.markdown(
                    f"""
                    <div class="sl-callout-warn" style="margin-top:0.35rem;">
                        <div class="sl-callout-title">Pre-flight Image Quality Notice</div>
                        <div class="sl-callout-body">
                            <ul style="margin:0.2rem 0 0 1.1rem;padding:0;">{warning_items}</ul>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            if st.button("Remove / Replace Image", width="stretch", key="remove_image_btn"):
                _reset_upload_state()
                st.rerun()
        else:
            st.markdown(
                f"""
                <div class="sl-empty" style="margin-top:0.4rem;">
                    <div class="sl-empty-title">No image selected</div>
                    <div class="sl-empty-desc">
                        Drop a clear PNG, JPG, JPEG, or WEBP image above (up to {MAX_FILE_SIZE_MB} MB).
                        Large photos are automatically EXIF-oriented and safely resized while keeping text legible.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # ------------------------------------------------------------------
    # RIGHT COLUMN: Mode Selection, Prompt, Resolution & Analyze Action
    # ------------------------------------------------------------------
    with right_col:
        st.markdown('<div class="sl-section-title" style="margin-top:0;">2. Analysis Configuration</div>', unsafe_allow_html=True)

        mode_labels = {m: f"{ANALYSIS_MODES[m].name}" for m in MODE_ORDER}
        initial_index = MODE_ORDER.index(default_mode) if default_mode in MODE_ORDER else 0

        selected_mode: AnalysisModeId = st.selectbox(
            "Analysis Mode",
            options=list(MODE_ORDER),
            index=initial_index,
            format_func=lambda m: mode_labels[m],
            key="upload_mode_selector",
        )
        st.session_state["selected_mode"] = selected_mode
        mode_spec = ANALYSIS_MODES[selected_mode]

        highlights_html = "".join(
            f'<span class="sl-meta-chip">{esc(h)}</span>' for h in mode_spec.extracted_highlights
        )
        st.markdown(
            f"""
            <div class="sl-card" style="padding:0.9rem 1rem;margin:0.25rem 0 0.9rem;">
                <div style="display:flex;align-items:center;gap:0.5rem;margin-bottom:0.35rem;">
                    <span class="sl-mode-code" style="margin:0;">{esc(mode_spec.badge)}</span>
                    <span style="font-weight:600;font-size:0.92rem;color:#f1f5f9;">{esc(mode_spec.name)}</span>
                </div>
                <div style="font-size:0.82rem;color:#94a3b8;line-height:1.45;margin-bottom:0.5rem;">
                    {esc(mode_spec.description)}
                </div>
                <div class="sl-meta-strip" style="margin:0;">{highlights_html}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Prompt input (seeded per mode change only when user clicks quick-prompt or switches mode)
        prompt_state_key = "active_user_prompt"
        if prompt_state_key not in st.session_state:
            st.session_state[prompt_state_key] = ""

        st.markdown(
            '<div style="font-size:0.82rem;font-weight:600;color:#cbd5e1;margin-bottom:0.3rem;">'
            'Question or Instruction</div>',
            unsafe_allow_html=True,
        )
        user_prompt = st.text_area(
            "Question or Instruction",
            label_visibility="collapsed",
            height=118,
            key=prompt_state_key,
            placeholder=mode_spec.default_prompt,
        )

        with st.expander("Suggested prompts for this mode", expanded=False):
            for idx, suggestion in enumerate(mode_spec.example_prompts):
                if st.button(suggestion, key=f"prompt_chip_{selected_mode}_{idx}", width="stretch"):
                    st.session_state[prompt_state_key] = suggestion
                    st.rerun()

        res_keys = list(MEDIA_RESOLUTION_OPTIONS.keys())
        default_res_idx = res_keys.index(default_resolution) if default_resolution in res_keys else 0
        media_resolution: MediaResolutionKey = st.selectbox(
            "Image Detail / Media Resolution",
            options=res_keys,
            index=default_res_idx,
            format_func=lambda k: f"{MEDIA_RESOLUTION_OPTIONS[k]['label']} — {MEDIA_RESOLUTION_OPTIONS[k]['description']}",
            key="upload_media_resolution",
        )

        fallback_note = (
            f' · Fallback: <code style="color:#a995ff;">{esc(fallback_model)}</code> (auto on 500/503)'
            if fallback_model and fallback_model != active_model
            else ""
        )
        st.markdown(
            f"""
            <div style="font-size:0.75rem;color:#64748b;margin:0.45rem 0 0.9rem;line-height:1.45;">
                Primary model: <code style="color:#c4b5fd;">{esc(active_model)}</code>{fallback_note} ·
                Structured JSON output enforced with Pydantic schemas ·
                Missing or unreadable details are explicitly flagged.
            </div>
            """,
            unsafe_allow_html=True,
        )

        can_analyze = processed_img is not None and is_api_key_configured()
        analyze_clicked = st.button(
            "Analyze Image",
            type="primary",
            width="stretch",
            disabled=not can_analyze,
            key="analyze_image_btn",
        )

        if processed_img is None:
            st.caption("Upload an image on the left to enable analysis.")
        elif not is_api_key_configured():
            st.caption("Add GEMINI_API_KEY to .env and restart to enable live Gemini analysis.")

        if analyze_clicked and processed_img is not None:
            try:
                is_custom_required = selected_mode == "custom"
                validated_prompt = validate_prompt(user_prompt, required=is_custom_required)
                effective_prompt = validated_prompt or mode_spec.default_prompt
                return AnalysisRequest(
                    image=processed_img,
                    mode=selected_mode,
                    prompt=effective_prompt,
                    media_resolution=media_resolution,
                )
            except ValidationError as exc:
                st.error(str(exc))

    return None
