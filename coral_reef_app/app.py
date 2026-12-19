"""
Coral Reef Health Monitoring System - Streamlit Application
Deep Learning Based Underwater Coral Health Analysis using trained ResNet50.
"""

from __future__ import annotations

import base64
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import torch

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from model import (
    DEFAULT_MODEL_PATH,
    MODEL_FILENAME,
    NUM_CLASSES,
    enhance_coral_image_mprnet,
    generate_gradcam,
    get_cached_model,
    get_cached_mprnet,
    get_model_runtime_summary,
    predict_coral_health,
    resolve_model_path,
    validate_and_save_checkpoint,
)
from utils import (
    CLASS_METADATA,
    CLASS_NAMES,
    CLASS_TO_IDX,
    IMAGE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    analyze_image_quality,
    append_prediction_history,
    check_model_analyzable,
    clear_prediction_history,
    generate_analysis_pdf_report,
    load_and_validate_image,
    load_prediction_history,
    should_apply_mprnet,
)

ASSETS_DIR = APP_DIR / "assets"
BANNER_PATH = ASSETS_DIR / "reef_banner.svg"
LOGO_PATH = ASSETS_DIR / "coral_logo.svg"

st.set_page_config(
    page_title="Coral Reef Health Monitoring System",
    page_icon="🪸",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _file_to_data_uri(path: Path, mime: str = "image/svg+xml") -> str:
    if not path.exists():
        return ""
    encoded = base64.b64encode(path.read_bytes()).decode("utf-8")
    return f"data:{mime};base64,{encoded}"


def inject_ocean_theme() -> None:
    """Apply ocean-blue & turquoise styling, responsive layout, and card components."""
    banner_uri = _file_to_data_uri(BANNER_PATH)
    banner_bg = (
        f'url("{banner_uri}") center/cover no-repeat,'
        if banner_uri
        else ""
    )

    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

        :root {{
            --ocean-deep: #031926;
            --ocean-mid: #04293A;
            --ocean-surface: #064663;
            --turquoise: #14B8A6;
            --cyan-glow: #38BDF8;
            --text-primary: #F0F9FF;
            --text-muted: #BAE6FD;
            --card-bg: rgba(4, 41, 58, 0.78);
            --card-border: rgba(56, 189, 248, 0.24);
        }}

        html, body, [class*="css"] {{
            font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
        }}

        .stApp {{
            background: radial-gradient(circle at 85% 8%, rgba(20, 184, 166, 0.16), transparent 40%),
                        radial-gradient(circle at 12% 20%, rgba(14, 165, 233, 0.14), transparent 45%),
                        linear-gradient(180deg, #02131D 0%, #031E2E 48%, #04293A 100%);
            color: var(--text-primary);
        }}

        section[data-testid="stSidebar"] {{
            background: linear-gradient(180deg, #021520 0%, #042536 100%);
            border-right: 1px solid rgba(56, 189, 248, 0.18);
        }}

        section[data-testid="stSidebar"] * {{
            color: #E0F2FE;
        }}

        .block-container {{
            padding-top: 1.5rem;
            padding-bottom: 3rem;
            max-width: 1220px;
        }}

        .hero-banner {{
            background: {banner_bg} linear-gradient(135deg, #031926 0%, #064663 60%, #0D9488 100%);
            border: 1px solid rgba(94, 234, 212, 0.28);
            border-radius: 20px;
            padding: 2.1rem 2.2rem;
            margin-bottom: 1.5rem;
            box-shadow: 0 18px 42px rgba(0, 0, 0, 0.35);
            position: relative;
            overflow: hidden;
        }}

        .hero-pill {{
            display: inline-flex;
            align-items: center;
            gap: 0.4rem;
            background: rgba(20, 184, 166, 0.22);
            border: 1px solid rgba(94, 234, 212, 0.45);
            color: #99F6E4;
            padding: 0.3rem 0.85rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            letter-spacing: 0.04em;
            text-transform: uppercase;
            margin-bottom: 0.75rem;
        }}

        .hero-title {{
            font-size: clamp(1.7rem, 3vw, 2.55rem);
            font-weight: 800;
            line-height: 1.15;
            color: #FFFFFF;
            margin: 0 0 0.45rem 0;
            text-shadow: 0 2px 12px rgba(0, 0, 0, 0.35);
        }}

        .hero-subtitle {{
            font-size: clamp(0.98rem, 1.5vw, 1.16rem);
            color: #CCFBF1;
            font-weight: 500;
            margin: 0 0 0.9rem 0;
        }}

        .hero-desc {{
            color: #E0F2FE;
            font-size: 0.95rem;
            line-height: 1.6;
            max-width: 820px;
            margin: 0;
        }}

        .ocean-card {{
            background: var(--card-bg);
            backdrop-filter: blur(10px);
            border: 1px solid var(--card-border);
            border-radius: 16px;
            padding: 1.25rem 1.35rem;
            box-shadow: 0 10px 28px rgba(0, 0, 0, 0.24);
            height: 100%;
        }}

        .class-card {{
            background: rgba(4, 37, 54, 0.86);
            border-radius: 16px;
            padding: 1.25rem 1.3rem;
            border: 1px solid rgba(56, 189, 248, 0.22);
            transition: transform 0.18s ease, border-color 0.18s ease;
            height: 100%;
        }}

        .class-card:hover {{
            transform: translateY(-2px);
            border-color: rgba(94, 234, 212, 0.45);
        }}

        .class-badge {{
            display: inline-block;
            padding: 0.28rem 0.72rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 700;
            letter-spacing: 0.02em;
            margin-bottom: 0.65rem;
        }}

        .class-card-title {{
            font-size: 1.12rem;
            font-weight: 700;
            color: #F8FAFC;
            margin: 0 0 0.45rem 0;
        }}

        .class-card-text {{
            font-size: 0.9rem;
            color: #BAE6FD;
            line-height: 1.55;
            margin: 0;
        }}

        .prediction-highlight {{
            border-radius: 16px;
            padding: 1.35rem 1.45rem;
            margin-bottom: 1rem;
            box-shadow: 0 12px 30px rgba(0, 0, 0, 0.28);
        }}

        .pred-kicker {{
            font-size: 0.78rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            opacity: 0.92;
            margin-bottom: 0.3rem;
        }}

        .pred-main {{
            display: flex;
            flex-wrap: wrap;
            align-items: baseline;
            justify-content: space-between;
            gap: 0.75rem;
            margin-bottom: 0.65rem;
        }}

        .pred-label {{
            font-size: clamp(1.45rem, 2.5vw, 1.95rem);
            font-weight: 800;
            color: #FFFFFF;
            margin: 0;
        }}

        .pred-conf {{
            font-size: 1.35rem;
            font-weight: 800;
            padding: 0.25rem 0.85rem;
            border-radius: 12px;
            background: rgba(2, 19, 29, 0.45);
        }}

        .pred-explanation {{
            color: #E0F2FE;
            font-size: 0.94rem;
            line-height: 1.58;
            margin: 0;
        }}

        .quality-box {{
            background: rgba(3, 30, 46, 0.85);
            border: 1px solid rgba(56, 189, 248, 0.24);
            border-radius: 14px;
            padding: 1rem 1.15rem;
            margin-top: 0.85rem;
        }}

        .quality-pill {{
            display: inline-block;
            padding: 0.22rem 0.72rem;
            border-radius: 999px;
            font-size: 0.8rem;
            font-weight: 700;
        }}

        .stButton > button {{
            border-radius: 12px;
            font-weight: 700;
            padding: 0.62rem 1.15rem;
            transition: all 0.18s ease;
        }}

        .stButton > button[kind="primary"] {{
            background: linear-gradient(135deg, #0EA5E9 0%, #14B8A6 100%);
            color: #02131D;
            border: none;
            box-shadow: 0 8px 22px rgba(20, 184, 166, 0.32);
        }}

        .stButton > button[kind="primary"]:hover {{
            filter: brightness(1.08);
            transform: translateY(-1px);
        }}

        .stButton > button[kind="secondary"] {{
            background: rgba(6, 70, 99, 0.65);
            color: #E0F2FE;
            border: 1px solid rgba(56, 189, 248, 0.35);
        }}

        [data-testid="stFileUploader"] {{
            background: rgba(4, 41, 58, 0.65);
            border: 1.5px dashed rgba(45, 212, 191, 0.45);
            border-radius: 16px;
            padding: 0.8rem;
        }}

        .disclaimer-note {{
            background: rgba(14, 165, 233, 0.1);
            border-left: 3px solid #38BDF8;
            border-radius: 0 10px 10px 0;
            padding: 0.75rem 1rem;
            font-size: 0.86rem;
            color: #BAE6FD;
            margin-top: 0.75rem;
        }}

        .section-heading {{
            font-size: 1.25rem;
            font-weight: 700;
            color: #F0F9FF;
            margin: 0.5rem 0 0.85rem 0;
        }}

        @media (max-width: 768px) {{
            .hero-banner {{
                padding: 1.4rem 1.2rem;
            }}
            .block-container {{
                padding-left: 1rem;
                padding-right: 1rem;
            }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_hero() -> None:
    st.markdown(
        """
        <div class="hero-banner">
            <div class="hero-pill">ResNet50 Deep Learning · Underwater Reef Diagnostics</div>
            <h1 class="hero-title">Coral Reef Health Monitoring System</h1>
            <p class="hero-subtitle">Deep Learning Based Underwater Coral Health Analysis</p>
            <p class="hero-desc">
                Coral reefs support immense marine biodiversity, yet rising ocean temperatures and
                environmental stress rapidly trigger coral bleaching and mortality. Upload an underwater
                coral reef photograph below to classify it into <strong>Healthy Coral</strong>,
                <strong>Bleached Coral</strong>, or <strong>Dead Coral</strong> using our trained
                ResNet50 Deep Learning model.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_category_cards() -> None:
    st.markdown('<div class="section-heading">Coral Health Categories</div>', unsafe_allow_html=True)
    cols = st.columns(3, gap="medium")
    icons = {"healthy": "🌿", "bleached": "🤍", "dead": "🪨"}

    for col, key in zip(cols, CLASS_NAMES):
        meta = CLASS_METADATA[key]
        with col:
            st.markdown(
                f"""
                <div class="class-card" style="border-top: 3px solid {meta['color']};">
                    <div class="class-badge" style="background: {meta['accent_bg']}; color: {meta['color']}; border: 1px solid {meta['border']};">
                        {icons[key]} Class {meta['index']}
                    </div>
                    <h3 class="class-card-title">{meta['display_name']}</h3>
                    <p class="class-card-text">{meta['short_description']}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_probability_chart(result: Dict[str, Any]) -> None:
    """Create a horizontal Plotly bar chart of softmax probabilities across all 3 classes."""
    ordered_keys = ["healthy", "bleached", "dead"]
    labels = [CLASS_METADATA[k]["display_name"] for k in ordered_keys]
    probs_pct = [result["class_probabilities"][k] * 100.0 for k in ordered_keys]
    colors = [CLASS_METADATA[k]["color"] for k in ordered_keys]

    labels_rev = labels[::-1]
    probs_rev = probs_pct[::-1]
    colors_rev = colors[::-1]

    fig = go.Figure(
        go.Bar(
            x=probs_rev,
            y=labels_rev,
            orientation="h",
            marker=dict(
                color=colors_rev,
                line=dict(color="rgba(255,255,255,0.25)", width=1),
            ),
            text=[f"{p:.2f}%" for p in probs_rev],
            textposition="outside",
            textfont=dict(color="#F0F9FF", size=13),
            hovertemplate="<b>%{y}</b><br>Model Probability: %{x:.2f}%<extra></extra>",
        )
    )

    fig.update_layout(
        title=dict(
            text="Class Probability Distribution (Model Confidence Estimates)",
            font=dict(color="#E0F2FE", size=15),
            x=0,
        ),
        xaxis=dict(
            title="Probability (%)",
            range=[0, 114],
            gridcolor="rgba(186, 230, 253, 0.14)",
            zerolinecolor="rgba(186, 230, 253, 0.2)",
            tickfont=dict(color="#BAE6FD"),
            title_font=dict(color="#BAE6FD"),
        ),
        yaxis=dict(
            tickfont=dict(color="#F0F9FF", size=13),
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(3, 25, 38, 0.45)",
        margin=dict(l=10, r=28, t=42, b=36),
        height=250,
    )
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


def render_image_quality_panel(quality: Dict[str, Any]) -> None:
    status = quality["status"]
    color = quality["color"]
    bg_tint = (
        "rgba(16, 185, 129, 0.16)"
        if status == "Good"
        else "rgba(245, 158, 11, 0.16)"
        if status == "Moderate"
        else "rgba(244, 63, 94, 0.16)"
    )

    st.markdown(
        f"""
        <div class="quality-box">
            <div style="display:flex; align-items:center; justify-content:space-between; flex-wrap:wrap; gap:0.5rem; margin-bottom:0.45rem;">
                <span style="font-weight:700; color:#F0F9FF; font-size:0.98rem;">Image Quality Analysis</span>
                <span class="quality-pill" style="background:{bg_tint}; color:{color}; border:1px solid {color};">
                    Quality: {status}
                </span>
            </div>
            <p style="margin:0 0 0.55rem 0; color:#BAE6FD; font-size:0.88rem; line-height:1.5;">
                {quality['summary']}
            </p>
            <div style="display:flex; flex-wrap:wrap; gap:1rem; font-size:0.82rem; color:#99F6E4;">
                <span><strong>Resolution:</strong> {quality['resolution']}</span>
                <span><strong>Sharpness (Laplacian Var):</strong> {quality['sharpness_score']}</span>
                <span><strong>Brightness:</strong> {quality['brightness']}/255</span>
                <span><strong>Contrast:</strong> {quality['contrast']}</span>
            </div>
            <p style="margin:0.55rem 0 0 0; color:#7DD3FC; font-size:0.78rem;">
                Note: This score evaluates photographic clarity only and does <strong>not</strong> represent biological coral health.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if quality["warning"]:
        st.warning(quality["warning"], icon="⚠️")


def render_prediction_results(
    result: Dict[str, Any],
    pil_image: Optional[Any] = None,
    img_meta: Optional[Dict[str, Any]] = None,
    quality_info: Optional[Dict[str, Any]] = None,
    gradcam_result: Optional[Dict[str, Any]] = None,
    checkpoint_name: str = MODEL_FILENAME,
    device_name: str = "CPU",
    refined_image: Optional[Any] = None,
    mprnet_applied: bool = False,
) -> None:
    if mprnet_applied:
        st.info(
            "Blur detected: **MPRNet** restoration was applied prior to ResNet50 analysis.",
            icon="✨",
        )
        st.markdown("<div style='height: 0.35rem;'></div>", unsafe_allow_html=True)
    pred_key = result["predicted_key"]
    meta = CLASS_METADATA[pred_key]
    conf_pct = result["confidence_pct"]

    st.markdown(
        f"""
        <div class="prediction-highlight" style="background: linear-gradient(135deg, {meta['accent_bg']}, rgba(4, 41, 58, 0.92)); border: 1.5px solid {meta['border']};">
            <div class="pred-kicker" style="color: {meta['color']};">Predicted Coral Health Category (Model Estimate)</div>
            <div class="pred-main">
                <h2 class="pred-label">{meta['display_name']}</h2>
                <span class="pred-conf" style="color: {meta['color']}; border: 1px solid {meta['border']};">
                    {conf_pct:.2f}% Confidence
                </span>
            </div>
            <p class="pred-explanation">{meta['prediction_explanation']}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    prob_cols = st.columns(3, gap="small")
    for col, key in zip(prob_cols, CLASS_NAMES):
        c_meta = CLASS_METADATA[key]
        prob_val = result["class_probabilities"][key] * 100.0
        is_winner = key == pred_key
        border_style = f"2px solid {c_meta['color']}" if is_winner else "1px solid rgba(56, 189, 248, 0.2)"
        bg_style = c_meta["accent_bg"] if is_winner else "rgba(3, 25, 38, 0.68)"
        tag = " · Predicted" if is_winner else ""

        with col:
            st.markdown(
                f"""
                <div style="background:{bg_style}; border:{border_style}; border-radius:12px; padding:0.85rem 0.95rem;">
                    <div style="font-size:0.78rem; font-weight:700; color:{c_meta['color']}; margin-bottom:0.2rem;">
                        {c_meta['display_name']}{tag}
                    </div>
                    <div style="font-size:1.35rem; font-weight:800; color:#FFFFFF;">
                        {prob_val:.2f}%
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)
    render_probability_chart(result)

    # Colab-style compact class-wise summary block
    summary_lines = [
        f"Predicted Class : {result['predicted_key'].upper()} ({meta['display_name']})",
        f"Confidence      : {conf_pct:.2f}%",
        "",
        "Class-wise Prediction:",
        *(
            f"{k.upper():<15} : {result['class_probabilities'][k] * 100.0:.2f}%"
            for k in CLASS_NAMES
        ),
    ]
    st.code("\n".join(summary_lines), language="text")

    st.markdown(
        """
        <div class="disclaimer-note">
            <strong>Interpretation Notice:</strong> These values are <strong>ResNet50 softmax model confidence estimates</strong>
            produced by a prototype classifier, not guaranteed biological certainty. Field verification by marine
            specialists is recommended for ecological monitoring decisions.
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.expander("Detailed Prediction Probabilities & Inference Metadata"):
        rows = []
        for key in CLASS_NAMES:
            c_meta = CLASS_METADATA[key]
            prob = result["class_probabilities"][key]
            rows.append(
                {
                    "Class Index": c_meta["index"],
                    "Training Label": key,
                    "Display Category": c_meta["display_name"],
                    "Softmax Probability": round(prob, 6),
                    "Confidence (%)": f"{prob * 100.0:.2f}%",
                    "Selected": "Yes" if key == pred_key else "No",
                }
            )
        df = pd.DataFrame(rows)
        st.dataframe(df, width="stretch", hide_index=True)

    # Grad-CAM Explainability Visualization
    if gradcam_result is not None:
        st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)
        st.markdown(
            '<div class="section-heading">Grad-CAM Visual Explanation</div>',
            unsafe_allow_html=True,
        )
        g_cols = st.columns(3, gap="small")
        with g_cols[0]:
            st.image(gradcam_result["original"], caption="Original Image", width="stretch")
        with g_cols[1]:
            st.image(gradcam_result["heatmap"], caption="Grad-CAM Heatmap", width="stretch")
        with g_cols[2]:
            st.image(gradcam_result["overlay"], caption="Grad-CAM Overlay", width="stretch")
        st.caption(
            f"Computed from actual `layer4[-1]` feature maps and gradients of your loaded ResNet50 model "
            f"for **{meta['display_name']}** (warmer regions indicate stronger model activation)."
        )

    # Downloadable PDF AI Analysis Report (cached per prediction for fast reruns)
    if pil_image is not None and img_meta is not None and quality_info is not None:
        st.markdown("<div style='height: 0.5rem;'></div>", unsafe_allow_html=True)
        try:
            pdf_bytes = st.session_state.get("last_pdf_bytes")
            if pdf_bytes is None:
                pdf_bytes = generate_analysis_pdf_report(
                    pil_image=pil_image,
                    img_meta=img_meta,
                    quality_info=quality_info,
                    result=result,
                    gradcam_result=gradcam_result,
                    checkpoint_name=checkpoint_name,
                    device_name=device_name,
                    mprnet_applied=mprnet_applied,
                )
                st.session_state["last_pdf_bytes"] = pdf_bytes
            stem = Path(str(img_meta.get("filename", "coral_analysis"))).stem
            st.download_button(
                label="Download PDF AI Analysis Report",
                data=pdf_bytes,
                file_name=f"{stem}_coral_ai_report.pdf",
                mime="application/pdf",
                type="secondary",
                width="stretch",
            )
        except Exception as exc:
            st.warning(f"Could not generate PDF report: {exc}")


def render_checkpoint_setup_panel() -> None:
    """
    Show a clean setup prompt allowing the user to load `coral_resnet50_best.pth`
    either from their computer/Google Drive download or by copying it into `coral_reef_app/`.
    """
    with st.container(border=True):
        st.info(
            f"**Load Your Trained Weights (`{MODEL_FILENAME}`):** Place `{MODEL_FILENAME}` in "
            f"`coral_reef_app/{MODEL_FILENAME}` or select it directly below to enable live predictions. "
            "No dummy or substitute weights are used.",
            icon="🧠",
        )
        opt_a, opt_b = st.columns([1.2, 1.0], gap="large")
        with opt_a:
            ckpt_upload = st.file_uploader(
                f"Upload your trained {MODEL_FILENAME} file",
                type=["pth", "pt"],
                key="checkpoint_uploader",
                help=f"Validates your trained ResNet50 weights and saves them to coral_reef_app/{MODEL_FILENAME}.",
            )
            if ckpt_upload is not None:
                with st.spinner("Validating ResNet50 checkpoint weights..."):
                    try:
                        saved_path = validate_and_save_checkpoint(
                            ckpt_upload.getvalue(),
                            target_path=DEFAULT_MODEL_PATH,
                        )
                        st.cache_resource.clear()
                        st.success(f"Loaded and saved trained weights to `{saved_path.name}`.")
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Could not load checkpoint: {exc}")

        with opt_b:
            st.markdown(
                f"""
                **Or copy manually into the project folder:**
                1. Copy `{MODEL_FILENAME}` into `coral_reef_app/{MODEL_FILENAME}` (or `DL_Capstone/{MODEL_FILENAME}`).
                2. Click **Reload Model** below.
                """
            )
            if st.button("Reload Model from Project Folder", type="secondary", width="stretch"):
                st.cache_resource.clear()
                st.rerun()


def render_model_information_page(
    model: Optional[Any],
    model_loaded: bool,
    device: Optional[torch.device],
    resolved_model_path: Optional[Path],
    model_error: Optional[str],
) -> None:
    st.markdown(
        '<div class="hero-banner"><h1 class="hero-title">Model Information</h1>'
        '<p class="hero-subtitle">ResNet50 Deep Learning Architecture & Live Checkpoint Audit</p></div>',
        unsafe_allow_html=True,
    )

    runtime_info = (
        get_model_runtime_summary(model, resolved_model_path)
        if model_loaded and model is not None
        else None
    )

    c1, c2 = st.columns(2, gap="large")
    with c1:
        ckpt_display = resolved_model_path.name if resolved_model_path else MODEL_FILENAME
        cls_repr = runtime_info["classifier_repr"] if runtime_info else f"Linear(in_features=2048, out_features={NUM_CLASSES}, bias=True)"
        params_str = f"{runtime_info['total_params']:,}" if runtime_info else "23,514,179 (when loaded)"
        eval_str = f"<code>model.eval()</code> active (training={not runtime_info['eval_mode']})" if runtime_info else "<code>model.eval()</code> with <code>torch.no_grad()</code>"
        st.markdown(
            f"""
            <div class="ocean-card">
                <h3 style="margin-top:0; color:#5EEAD4;">Architecture & Preprocessing (Live)</h3>
                <ul style="color:#E0F2FE; line-height:1.75; padding-left:1.2rem;">
                    <li><strong>Model Family:</strong> ResNet50 Deep Learning (<code>timm</code> <code>resnet50</code>)</li>
                    <li><strong>Classification Head:</strong> <code>{cls_repr}</code></li>
                    <li><strong>Total Parameters:</strong> {params_str}</li>
                    <li><strong>Checkpoint File:</strong> <code>{ckpt_display}</code></li>
                    <li><strong>Input Resolution:</strong> {IMAGE_SIZE} × {IMAGE_SIZE} RGB</li>
                    <li><strong>Normalization Mean:</strong> {list(IMAGENET_MEAN)}</li>
                    <li><strong>Normalization Std:</strong> {list(IMAGENET_STD)}</li>
                    <li><strong>Inference Mode:</strong> {eval_str}</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c2:
        if model_loaded and device is not None and resolved_model_path is not None and runtime_info is not None:
            status_text = f"Verified & Loaded from <code>{resolved_model_path.name}</code> ({runtime_info['file_size_mb']} MB, {runtime_info['state_dict_keys']} tensors) on {str(device).upper()}"
            bn_line = f"<br><strong>BatchNorm Batches Tracked:</strong> {runtime_info['bn_batches_tracked']:,}" if runtime_info["bn_batches_tracked"] is not None else ""
        else:
            status_text = f"Unavailable ({model_error})"
            bn_line = ""

        mapping_rows = [
            {"Index": idx, "Notebook Label": key, "UI Display Name": CLASS_METADATA[key]["display_name"]}
            for key, idx in CLASS_TO_IDX.items()
        ]
        st.markdown(
            f"""
            <div class="ocean-card">
                <h3 style="margin-top:0; color:#5EEAD4;">Live Runtime & Class Mapping</h3>
                <p style="color:#E0F2FE; line-height:1.6;">
                    <strong>Checkpoint Status:</strong> {status_text}{bn_line}<br>
                    <strong>Hardware Acceleration:</strong> {'CUDA GPU detected' if torch.cuda.is_available() else 'CPU execution'}<br>
                    <strong>Cached Resource:</strong> Loaded once at startup via <code>st.cache_resource</code>
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("<div style='height:0.75rem;'></div>", unsafe_allow_html=True)
        st.dataframe(pd.DataFrame(mapping_rows), width="stretch", hide_index=True)

    st.markdown("<div style='height:1rem;'></div>", unsafe_allow_html=True)
    c3, c4 = st.columns(2, gap="large")
    with c3:
        st.markdown(
            """
            <div class="ocean-card">
                <h3 style="margin-top:0; color:#5EEAD4;">Notebook Training & Test Log (Static Reference)</h3>
                <p style="color:#BAE6FD; line-height:1.65; margin-bottom:0;">
                    In the Colab training notebook, Cell 25 re-initialized <code>timm</code> ResNet50 without
                    freezing backbone layers, so Stage 1 trained all layers for 12 epochs (<code>lr=1e-3</code>,
                    early-stopped; best Stage 1 val loss <code>0.1577</code> at Epoch 6), and Stage 2 froze earlier
                    blocks to fine-tune <code>layer4</code> + classifier head for 11 epochs (<code>lr=1e-4</code>;
                    best val loss <code>0.1318</code> at Fine Epoch 5) on a balanced 1,200-image subset
                    (840 train / 180 val / 180 test).<br><br>
                    <strong>Note on Test Metrics:</strong> The Colab notebook logged <strong>93.33% test accuracy</strong>
                    (macro F1: <strong>0.934</strong>) on its 180-image held-out split. Those test metrics are reported from
                    the notebook output log and are <em>not dynamically re-evaluated locally</em> because the 180-image
                    test dataset and <code>training_history.csv</code> are not stored in this workspace.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c4:
        st.markdown(
            """
            <div class="ocean-card">
                <h3 style="margin-top:0; color:#5EEAD4;">Adaptive MPRNet Image Refinement</h3>
                <p style="color:#BAE6FD; line-height:1.65; margin-bottom:0;">
                    The training notebook includes a pretrained <strong>MPRNet</strong> underwater denoising setup
                    (<code>swz30/MPRNet</code> with Hugging Face <code>deepinv/MPRNet</code> <code>model_denoising.pth</code>,
                    exposed via <code>enhance_coral_image()</code>). In the notebook, MPRNet was kept separate from
                    ResNet50 training so sharp images were unaltered. In this app, sharp (<code>Good</code>) photos
                    run directly through ResNet50, while blurry (<code>Moderate</code> / <code>Poor</code>) uploads
                    are automatically refined by MPRNet and displayed side-by-side before classification.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_prediction_history_page() -> None:
    st.markdown(
        '<div class="hero-banner"><h1 class="hero-title">Prediction History</h1>'
        '<p class="hero-subtitle">Saved Coral Reef Image Analyses & Confidence Logs</p></div>',
        unsafe_allow_html=True,
    )

    history = st.session_state.get("prediction_history", [])
    if not history:
        st.info(
            "No saved predictions yet. Upload a coral reef image on **Home & Classifier** and click "
            "**Predict Coral Health** to record results here."
        )
        return

    df = pd.DataFrame(history)

    # Summary metrics
    m1, m2, m3, m4 = st.columns(4, gap="small")
    m1.metric("Total Analyses", len(df))
    m2.metric("Healthy Coral", int((df["predicted_key"] == "healthy").sum()))
    m3.metric("Bleached Coral", int((df["predicted_key"] == "bleached").sum()))
    m4.metric("Dead Coral", int((df["predicted_key"] == "dead").sum()))

    st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)

    f_col1, f_col2, f_col3 = st.columns([1.4, 1.0, 0.8], gap="small")
    with f_col1:
        search_query = st.text_input(
            "Search by image filename",
            placeholder="e.g. reef_01.png",
        ).strip().lower()
    with f_col2:
        class_filter = st.selectbox(
            "Filter by predicted class",
            options=["All Classes", "Healthy Coral", "Bleached Coral", "Dead Coral"],
        )
    with f_col3:
        st.markdown("<div style='height:1.7rem;'></div>", unsafe_allow_html=True)
        if st.button("Clear History", type="secondary", width="stretch"):
            st.session_state["prediction_history"] = clear_prediction_history()
            st.rerun()

    filtered = df.copy()
    if search_query:
        filtered = filtered[filtered["filename"].str.lower().str.contains(search_query, na=False)]
    if class_filter != "All Classes":
        filtered = filtered[filtered["predicted_class"] == class_filter]

    display_df = filtered[
        [
            "timestamp",
            "filename",
            "predicted_class",
            "confidence_pct",
            "healthy_pct",
            "bleached_pct",
            "dead_pct",
            "image_quality",
            "resolution",
        ]
    ].rename(
        columns={
            "timestamp": "Timestamp",
            "filename": "Image File",
            "predicted_class": "Predicted Class",
            "confidence_pct": "Confidence (%)",
            "healthy_pct": "Healthy (%)",
            "bleached_pct": "Bleached (%)",
            "dead_pct": "Dead (%)",
            "image_quality": "Image Quality",
            "resolution": "Resolution",
        }
    )

    st.dataframe(display_df, width="stretch", hide_index=True)

    csv_bytes = display_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download History as CSV",
        data=csv_bytes,
        file_name="coral_prediction_history.csv",
        mime="text/csv",
    )


def render_about_page() -> None:
    st.markdown(
        '<div class="hero-banner"><h1 class="hero-title">About &amp; Limitations</h1>'
        '<p class="hero-subtitle">Scientific Context, Methodology, Evaluation Summary, and Project Scope</p></div>',
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown(
            """
            <div class="ocean-card">
                <h3 style="margin-top:0; color:#5EEAD4;">1. Project Overview &amp; Objective</h3>
                <p style="color:#E0F2FE; line-height:1.65;">
                    The <strong>Coral Reef Health Monitoring System</strong> applies deep learning to underwater coral
                    photographs to automatically classify reef condition into three standardized categories:
                    <strong>Healthy Coral</strong>, <strong>Bleached Coral</strong>, and <strong>Dead Coral</strong>.
                    Its objective is to support rapid visual screening, explainable predictions via Grad-CAM, and
                    structured exportable reporting.
                </p>
                <h4 style="color:#99F6E4; margin-top:1rem;">2. Coral Reef Monitoring Motivation</h4>
                <p style="color:#BAE6FD; line-height:1.65; margin-bottom:0;">
                    Coral reefs sustain roughly a quarter of marine biodiversity and protect coastal shorelines, yet
                    marine heatwaves, ocean acidification, and local stressors trigger rapid bleaching and mortality.
                    Automated image screening helps teams triage large underwater survey collections before expert ecological review.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c2:
        st.markdown(
            """
            <div class="ocean-card">
                <h3 style="margin-top:0; color:#5EEAD4;">3. Dataset &amp; Classification Categories</h3>
                <p style="color:#BAE6FD; line-height:1.65;">
                    <strong>Source Dataset:</strong> Derived from the public Hugging Face
                    <code>kuwaak/coral-health-classification</code> archive (<code>1,599</code> extracted images:
                    661 healthy, 508 bleached/unhealthy, 430 dead). A balanced <strong>1,200-image subset</strong>
                    (400 images per class, <code>SEED=42</code>) was stratified into <strong>840 train</strong> (70%),
                    <strong>180 validation</strong> (15%), and <strong>180 test</strong> (15%) images.
                </p>
                <ul style="color:#E0F2FE; line-height:1.65; padding-left:1.2rem; margin-bottom:0;">
                    <li><strong>Healthy Coral (Class 0):</strong> Living tissue with intact natural zooxanthellae pigmentation.</li>
                    <li><strong>Bleached Coral (Class 1):</strong> Pale or stark white skeleton resulting from algal expulsion under stress.</li>
                    <li><strong>Dead Coral (Class 2):</strong> Degraded bare skeleton often colonized by turf algae or sediment.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:1rem;'></div>", unsafe_allow_html=True)

    c3, c4 = st.columns(2, gap="large")
    with c3:
        st.markdown(
            """
            <div class="ocean-card">
                <h3 style="margin-top:0; color:#5EEAD4;">4. ResNet50 Model &amp; Training Methodology</h3>
                <ul style="color:#BAE6FD; line-height:1.65; padding-left:1.2rem;">
                    <li><strong>Architecture:</strong> <code>timm</code> ResNet-50 (23.5M parameters) with a <code>Linear(2048 &rarr; 3)</code> classification head.</li>
                    <li><strong>Stage 1 (Full-Network Training):</strong> 12 epochs (<code>AdamW</code>, <code>lr=1e-3</code>, <code>CrossEntropyLoss</code>, early stopping <code>patience=6</code>); best Stage 1 validation loss <code>0.1577</code> at Epoch 6.</li>
                    <li><strong>Stage 2 (Fine-Tuning):</strong> Froze <code>conv1</code>&ndash;<code>layer3</code> gradients and fine-tuned <code>layer4</code> + classifier head for 11 epochs (<code>lr=1e-4</code>); best validation loss <strong><code>0.1318</code></strong> at Fine Epoch 5 (saved as <code>coral_resnet50_best.pth</code>).</li>
                </ul>
                <h4 style="color:#99F6E4; margin-top:0.8rem;">5. Image Preprocessing Summary</h4>
                <p style="color:#BAE6FD; line-height:1.6; margin-bottom:0;">
                    RGB conversion &rarr; <code>Resize((224, 224))</code> &rarr; <code>ToTensor()</code> &rarr;
                    ImageNet normalization (<code>mean=[0.485, 0.456, 0.406]</code>, <code>std=[0.229, 0.224, 0.225]</code>).
                    Training additionally applied random horizontal flip, &plusmn;8&deg; rotation, and mild color jitter.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c4:
        st.markdown(
            """
            <div class="ocean-card">
                <h3 style="margin-top:0; color:#5EEAD4;">6. Notebook-Reported Evaluation &amp; MPRNet Role</h3>
                <p style="color:#BAE6FD; line-height:1.65;">
                    <strong>Evaluation Results (Notebook-Reported, Static Reference):</strong> On the 180-image held-out
                    Colab test split (60 per class), the notebook reported <strong>93.33% test accuracy</strong>,
                    <strong>93.33% balanced accuracy</strong>, and <strong>0.934 macro F1</strong>
                    (Healthy F1: <code>0.974</code>, Bleached F1: <code>0.902</code>, Dead F1: <code>0.926</code>).
                    <em>These metrics come from the Colab notebook log and are not dynamically re-evaluated locally
                    because the Colab test split and manifest are outside this workspace.</em>
                </p>
                <h4 style="color:#99F6E4; margin-top:0.8rem;">7. MPRNet's Role in Notebook &amp; App</h4>
                <p style="color:#BAE6FD; line-height:1.6; margin-bottom:0;">
                    The notebook loaded pretrained <strong>MPRNet</strong> denoising weights
                    (<code>deepinv/MPRNet</code>, <code>model_denoising.pth</code>) as an independent restoration utility
                    without modifying ResNet-50 training. Accordingly, this app passes sharp images directly to
                    ResNet-50 and automatically invokes MPRNet to refine blurry uploads (displaying the refined
                    image) while rejecting only severely degraded unanalyzable frames.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:1rem;'></div>", unsafe_allow_html=True)

    c5, c6 = st.columns(2, gap="large")
    with c5:
        st.markdown(
            """
            <div class="ocean-card" style="border-top: 3px solid #F59E0B;">
                <h3 style="margin-top:0; color:#FBBF24;">8. Important Limitations</h3>
                <ul style="color:#BAE6FD; line-height:1.65; padding-left:1.2rem; margin-bottom:0;">
                    <li><strong>Prototype Dataset Size:</strong> Trained on 400 images per class (1,200 total), which limits coverage across global reef species, depths, and camera hardware.</li>
                    <li><strong>Not Scientifically Validated:</strong> This system is a research/educational prototype, not a certified marine biology diagnostic tool.</li>
                    <li><strong>Confidence &ne; Biological Certainty:</strong> Softmax probabilities reflect relative scores across 3 fixed classes; non-coral or mixed-health images are still forced into one of the three labels.</li>
                    <li><strong>Visual Quality Separation:</strong> Image sharpness/exposure checks measure photographic clarity only, not biological coral health.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c6:
        st.markdown(
            """
            <div class="ocean-card" style="border-top: 3px solid #14B8A6;">
                <h3 style="margin-top:0; color:#5EEAD4;">9. Future Scope</h3>
                <ul style="color:#BAE6FD; line-height:1.65; padding-left:1.2rem; margin-bottom:0;">
                    <li><strong>Paired Restoration Evaluation:</strong> Benchmark ResNet-50 fine-tuned directly on MPRNet-enhanced underwater imagery versus raw inputs.</li>
                    <li><strong>Out-of-Distribution Rejection:</strong> Add a <code>non-coral</code> / uncertain class or confidence calibration to handle non-reef or heavily occluded scenes.</li>
                    <li><strong>Larger Multi-Region Datasets:</strong> Expand training across diverse reef geographies, lighting conditions, and coral genera.</li>
                    <li><strong>Field Validation:</strong> Partner with marine ecologists to validate predictions against standardized benthic transect surveys.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )


def init_session_state() -> None:
    if "uploader_key" not in st.session_state:
        st.session_state["uploader_key"] = 0
    if "prediction_result" not in st.session_state:
        st.session_state["prediction_result"] = None
    if "last_file_sig" not in st.session_state:
        st.session_state["last_file_sig"] = None
    if "prediction_history" not in st.session_state:
        st.session_state["prediction_history"] = load_prediction_history()
    if "gradcam_result" not in st.session_state:
        st.session_state["gradcam_result"] = None
    if "last_img_meta" not in st.session_state:
        st.session_state["last_img_meta"] = None
    if "last_quality_info" not in st.session_state:
        st.session_state["last_quality_info"] = None
    if "last_pil_image" not in st.session_state:
        st.session_state["last_pil_image"] = None
    if "last_refined_image" not in st.session_state:
        st.session_state["last_refined_image"] = None
    if "mprnet_applied" not in st.session_state:
        st.session_state["mprnet_applied"] = False
    if "unanalyzable_reason" not in st.session_state:
        st.session_state["unanalyzable_reason"] = None
    if "cached_upload" not in st.session_state:
        st.session_state["cached_upload"] = None
    if "last_pdf_bytes" not in st.session_state:
        st.session_state["last_pdf_bytes"] = None


def reset_workflow() -> None:
    st.session_state["uploader_key"] += 1
    st.session_state["prediction_result"] = None
    st.session_state["last_file_sig"] = None
    st.session_state["gradcam_result"] = None
    st.session_state["last_img_meta"] = None
    st.session_state["last_quality_info"] = None
    st.session_state["last_pil_image"] = None
    st.session_state["last_refined_image"] = None
    st.session_state["mprnet_applied"] = False
    st.session_state["unanalyzable_reason"] = None
    st.session_state["cached_upload"] = None
    st.session_state["last_pdf_bytes"] = None


def render_home_and_classifier(
    model: Optional[Any],
    device: Optional[torch.device],
    model_error: Optional[str],
    checkpoint_name: str = MODEL_FILENAME,
    model_missing: bool = False,
) -> None:
    render_hero()
    render_category_cards()
    st.markdown("<div style='height: 1.2rem;'></div>", unsafe_allow_html=True)

    model_ready = model_error is None and model is not None and device is not None
    if not model_ready:
        if model_missing:
            render_checkpoint_setup_panel()
        else:
            st.error(
                f"**Model Loading Error:** {model_error}\n\n"
                "If you launched Streamlit outside the project environment, run it with:\n"
                "`.\coral_reef_app\.venv\Scripts\streamlit.exe run coral_reef_app\\app.py`"
            )
        st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)

    st.markdown('<div class="section-heading">Upload Coral Reef Image for Analysis</div>', unsafe_allow_html=True)

    left_col, right_col = st.columns([1.0, 1.15], gap="large")

    with left_col:
        uploaded_file = st.file_uploader(
            "Drag and drop or browse an underwater coral reef image (JPG, JPEG, PNG)",
            type=["jpg", "jpeg", "png"],
            key=f"coral_uploader_{st.session_state['uploader_key']}",
            help="Supported formats: JPG, JPEG, PNG. Images are resized to 224×224 RGB for ResNet50 inference.",
        )

        if uploaded_file is not None:
            file_sig = (uploaded_file.name, uploaded_file.size)
            cached = st.session_state.get("cached_upload")
            if st.session_state["last_file_sig"] != file_sig or cached is None or cached.get("sig") != file_sig:
                st.session_state["last_file_sig"] = file_sig
                st.session_state["prediction_result"] = None
                st.session_state["gradcam_result"] = None
                st.session_state["last_img_meta"] = None
                st.session_state["last_quality_info"] = None
                st.session_state["last_pil_image"] = None
                st.session_state["last_refined_image"] = None
                st.session_state["mprnet_applied"] = False
                st.session_state["unanalyzable_reason"] = None
                st.session_state["last_pdf_bytes"] = None

                try:
                    pil_image, img_meta = load_and_validate_image(uploaded_file)
                except ValueError as err:
                    st.error(f"Invalid image file: {err}")
                    return

                quality_info = analyze_image_quality(pil_image)
                preview_img = pil_image
                pw, ph = pil_image.size
                if max(pw, ph) > 900:
                    from PIL import Image as _PILImage

                    scale = 900.0 / float(max(pw, ph))
                    preview_img = pil_image.resize(
                        (max(32, int(pw * scale)), max(32, int(ph * scale))),
                        _PILImage.Resampling.BILINEAR,
                    )

                cached = {
                    "sig": file_sig,
                    "pil_image": pil_image,
                    "preview_img": preview_img,
                    "img_meta": img_meta,
                    "quality_info": quality_info,
                }
                st.session_state["cached_upload"] = cached
            else:
                pil_image = cached["pil_image"]
                preview_img = cached["preview_img"]
                img_meta = cached["img_meta"]
                quality_info = cached["quality_info"]

            st.image(
                preview_img,
                caption=f"Uploaded Preview — {img_meta['filename']} ({img_meta['width']}×{img_meta['height']} px, {img_meta['file_size_kb']} KB)",
                width="stretch",
            )
            render_image_quality_panel(quality_info)

            st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)
            btn_col1, btn_col2 = st.columns([1.3, 1.0], gap="small")
            with btn_col1:
                predict_clicked = st.button(
                    "Predict Coral Health",
                    type="primary",
                    width="stretch",
                    disabled=not model_ready,
                    help=(
                        "Run inference using the trained ResNet50 model."
                        if model_ready
                        else f"Load {MODEL_FILENAME} above to enable predictions."
                    ),
                )
            with btn_col2:
                st.button(
                    "Reset / Upload Another",
                    type="secondary",
                    width="stretch",
                    on_click=reset_workflow,
                )

            if predict_clicked and model_ready:
                needs_mprnet = should_apply_mprnet(quality_info)
                spinner_msg = (
                    "Blurry image detected — refining with MPRNet and analyzing with ResNet50..."
                    if needs_mprnet
                    else "Analyzing coral reef health with ResNet50..."
                )
                with st.spinner(spinner_msg):
                    try:
                        analysis_image = pil_image
                        refined_img = None
                        mprnet_used = False
                        quality_after = quality_info

                        if needs_mprnet:
                            try:
                                mprnet_model, mprnet_dev = get_cached_mprnet()
                                refined_img = enhance_coral_image_mprnet(
                                    mprnet_model, mprnet_dev, pil_image
                                )
                                analysis_image = refined_img
                                mprnet_used = True
                                quality_after = analyze_image_quality(analysis_image)
                            except Exception:
                                refined_img = None
                                mprnet_used = False
                                analysis_image = pil_image
                                quality_after = quality_info

                        pred_result = predict_coral_health(
                            model=model,
                            device=device,
                            image=analysis_image,
                        )
                        analyzable, unanalyzable_reason = check_model_analyzable(
                            quality_before=quality_info,
                            quality_after=quality_after,
                            pred_result=pred_result,
                            image_size=pil_image.size,
                        )

                        st.session_state["last_img_meta"] = img_meta
                        st.session_state["last_quality_info"] = quality_after if mprnet_used else quality_info
                        st.session_state["last_pil_image"] = pil_image
                        st.session_state["last_refined_image"] = refined_img
                        st.session_state["mprnet_applied"] = mprnet_used

                        if not analyzable:
                            st.session_state["prediction_result"] = None
                            st.session_state["gradcam_result"] = None
                            st.session_state["unanalyzable_reason"] = unanalyzable_reason
                        else:
                            st.session_state["unanalyzable_reason"] = None
                            try:
                                gradcam_out = generate_gradcam(
                                    model=model,
                                    device=device,
                                    image=analysis_image,
                                    target_class_idx=pred_result["predicted_index"],
                                )
                            except Exception:
                                gradcam_out = None

                            st.session_state["prediction_result"] = pred_result
                            st.session_state["gradcam_result"] = gradcam_out
                            st.session_state["last_pdf_bytes"] = None
                            st.session_state["prediction_history"] = append_prediction_history(
                                img_meta=img_meta,
                                quality_info=quality_info,
                                result=pred_result,
                            )
                    except Exception as exc:
                        st.error(f"Inference failed: {exc}")
        else:
            st.session_state["prediction_result"] = None
            st.session_state["last_file_sig"] = None
            st.session_state["gradcam_result"] = None
            st.session_state["last_img_meta"] = None
            st.session_state["last_quality_info"] = None
            st.session_state["last_pil_image"] = None
            st.session_state["last_refined_image"] = None
            st.session_state["mprnet_applied"] = False
            st.session_state["unanalyzable_reason"] = None
            st.session_state["cached_upload"] = None
            st.session_state["last_pdf_bytes"] = None
            st.info(
                "Upload a coral reef image (JPG, JPEG, or PNG) to inspect image quality and run ResNet50 classification."
            )

    with right_col:
        st.markdown('<div class="section-heading">Classification Results</div>', unsafe_allow_html=True)
        unanalyzable_msg = st.session_state.get("unanalyzable_reason")
        result = st.session_state.get("prediction_result")
        if unanalyzable_msg:
            st.error(
                f"**Image Quality Too Poor to Analyze:** {unanalyzable_msg}\n\n"
                "The image quality is too poor for the model to analyze reliably. Please upload another clearer coral reef image.",
                icon="🚫",
            )
        elif result is not None:
            render_prediction_results(
                result=result,
                pil_image=st.session_state.get("last_pil_image"),
                img_meta=st.session_state.get("last_img_meta"),
                quality_info=st.session_state.get("last_quality_info"),
                gradcam_result=st.session_state.get("gradcam_result"),
                checkpoint_name=checkpoint_name,
                device_name=str(device) if device is not None else "CPU",
                refined_image=st.session_state.get("last_refined_image"),
                mprnet_applied=bool(st.session_state.get("mprnet_applied", False)),
            )
        else:
            st.markdown(
                """
                <div class="ocean-card" style="text-align:center; padding: 2.5rem 1.5rem;">
                    <div style="font-size: 2.2rem; margin-bottom: 0.5rem;">🌊</div>
                    <h4 style="color:#F0F9FF; margin: 0 0 0.45rem 0;">Awaiting Coral Image Prediction</h4>
                    <p style="color:#BAE6FD; font-size:0.92rem; line-height:1.6; max-width: 420px; margin: 0 auto;">
                        1. Upload a JPG, JPEG, or PNG coral reef photo on the left.<br>
                        2. Review the automated visual quality indicator.<br>
                        3. Click <strong>Predict Coral Health</strong> to view the ResNet50 class estimate and probabilities.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )


def main() -> None:
    init_session_state()
    inject_ocean_theme()

    model: Optional[Any] = None
    device: Optional[torch.device] = None
    resolved_model_path: Optional[Path] = None
    model_error: Optional[str] = None
    model_missing: bool = False
    try:
        resolved_model_path = resolve_model_path()
        model, device = get_cached_model(
            str(resolved_model_path),
            resolved_model_path.stat().st_mtime_ns,
        )
    except FileNotFoundError as exc:
        model_missing = True
        model_error = str(exc)
    except Exception as exc:
        model_error = str(exc)

    with st.sidebar:
        logo_uri = _file_to_data_uri(LOGO_PATH)
        if logo_uri:
            st.markdown(
                f"""
                <div style="display:flex; align-items:center; gap:0.75rem; margin-bottom:0.8rem;">
                    <img src="{logo_uri}" width="48" height="48" alt="Coral Logo"/>
                    <div>
                        <div style="font-weight:800; font-size:1.02rem; color:#FFFFFF; line-height:1.2;">Coral Reef AI</div>
                        <div style="font-size:0.78rem; color:#5EEAD4;">ResNet50 Classifier</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown("### Coral Reef AI")

        st.divider()
        page = st.radio(
            "Navigation",
            options=[
                "Home & Classifier",
                "Prediction History",
                "Model Information",
                "About Project",
            ],
            index=0,
        )
        st.divider()

        history_count = len(st.session_state.get("prediction_history", []))
        st.markdown("**Model Runtime**")
        if model_error is None and device is not None and resolved_model_path is not None:
            st.success(f"ResNet50 Ready ({str(device).upper()})")
            st.caption(f"Checkpoint: `{resolved_model_path.name}`")
        else:
            st.warning("Model weights not loaded")
            st.caption(f"Expected: `coral_reef_app/{MODEL_FILENAME}`")

        st.caption(
            f"Saved History: {history_count} prediction(s)\n\n"
            "Architecture: ResNet50 Deep Learning (`timm`)\n\n"
            "Classes: Healthy Coral, Bleached Coral, Dead Coral\n\n"
            "Input: 224×224 RGB"
        )

    if page == "Home & Classifier":
        render_home_and_classifier(
            model,
            device,
            model_error,
            checkpoint_name=resolved_model_path.name if resolved_model_path else MODEL_FILENAME,
            model_missing=model_missing,
        )
    elif page == "Prediction History":
        render_prediction_history_page()
    elif page == "Model Information":
        render_model_information_page(
            model,
            model_error is None,
            device,
            resolved_model_path,
            model_error,
        )
    else:
        render_about_page()


if __name__ == "__main__":
    main()
