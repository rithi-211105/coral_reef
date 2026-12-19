"""
Preprocessing, class metadata, image validation, and visual quality analysis utilities
for the Coral Reef Health Monitoring System.
"""

from __future__ import annotations

import io
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

# Exact constants from the training notebook (Coral_Reef_Health_Monitoring_ResNet50_MPRNet)
IMAGE_SIZE: int = 224
IMAGENET_MEAN: Tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: Tuple[float, float, float] = (0.229, 0.224, 0.225)

CLASS_NAMES: List[str] = ["healthy", "bleached", "dead"]
CLASS_TO_IDX: Dict[str, int] = {name: i for i, name in enumerate(CLASS_NAMES)}
IDX_TO_CLASS: Dict[int, str] = {i: name for name, i in CLASS_TO_IDX.items()}

CLASS_METADATA: Dict[str, Dict[str, Any]] = {
    "healthy": {
        "index": 0,
        "display_name": "Healthy Coral",
        "short_description": (
            "Intact coral tissue with natural pigmentation from symbiotic "
            "zooxanthellae algae and clear polyp structure."
        ),
        "prediction_explanation": (
            "The model identified visual patterns consistent with Healthy Coral, "
            "such as rich natural coloration and intact living coral tissue without "
            "widespread pigment loss or skeletal overgrowth."
        ),
        "color": "#10B981",
        "accent_bg": "rgba(16, 185, 129, 0.14)",
        "border": "rgba(16, 185, 129, 0.45)",
    },
    "bleached": {
        "index": 1,
        "display_name": "Bleached Coral",
        "short_description": (
            "Stressed coral showing pale or stark white coloration due to the "
            "expulsion of symbiotic algae under thermal or environmental stress."
        ),
        "prediction_explanation": (
            "The model detected visual features associated with Bleached Coral, "
            "typically characterized by pale, faded, or white coral surfaces where "
            "pigmented symbiotic algae have been lost while skeletal form remains."
        ),
        "color": "#F59E0B",
        "accent_bg": "rgba(245, 158, 11, 0.14)",
        "border": "rgba(245, 158, 11, 0.45)",
    },
    "dead": {
        "index": 2,
        "display_name": "Dead Coral",
        "short_description": (
            "Degraded or bare coral skeleton often colonized by turf algae, "
            "sediment, or bioerosion without living tissue."
        ),
        "prediction_explanation": (
            "The model identified visual patterns associated with Dead Coral, "
            "such as eroded skeletal structures, dull brownish/greyish surfaces, "
            "or algal/sediment colonization indicating absence of living tissue."
        ),
        "color": "#F43F5E",
        "accent_bg": "rgba(244, 63, 94, 0.14)",
        "border": "rgba(244, 63, 94, 0.45)",
    },
}


def get_eval_transforms():
    """Return the exact evaluation transform pipeline used in the training notebook."""
    try:
        from torchvision import transforms
    except ImportError as exc:
        raise RuntimeError(
            "Missing dependency `torchvision`. Please run `pip install -r requirements.txt`."
        ) from exc

    return transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(list(IMAGENET_MEAN), list(IMAGENET_STD)),
        ]
    )


def load_and_validate_image(uploaded_file: Any) -> Tuple[Image.Image, Dict[str, Any]]:
    """
    Safely decode an uploaded JPG/JPEG/PNG file into an RGB PIL Image and metadata.

    Raises:
        ValueError: If the file is empty, unreadable, or not a valid image.
    """
    if uploaded_file is None:
        raise ValueError("No image file was provided.")

    raw_bytes = uploaded_file.getvalue() if hasattr(uploaded_file, "getvalue") else uploaded_file.read()
    if not raw_bytes:
        raise ValueError("The uploaded file is empty (0 bytes).")

    try:
        with Image.open(io.BytesIO(raw_bytes)) as img_check:
            img_format = img_check.format or "Unknown"
            img_check.verify()

        with Image.open(io.BytesIO(raw_bytes)) as img:
            img = ImageOps.exif_transpose(img)
            rgb_image = img.convert("RGB")
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise ValueError(
            "Unable to decode the uploaded file as a valid JPG, JPEG, or PNG image."
        ) from exc

    width, height = rgb_image.size
    if width < 16 or height < 16:
        raise ValueError(
            f"Image dimensions ({width}x{height} px) are too small for analysis."
        )

    metadata = {
        "filename": getattr(uploaded_file, "name", "uploaded_image"),
        "format": img_format,
        "width": width,
        "height": height,
        "file_size_kb": round(len(raw_bytes) / 1024.0, 1),
    }
    return rgb_image, metadata


def analyze_image_quality(image: Image.Image) -> Dict[str, Any]:
    """
    Assess basic visual quality (sharpness, resolution, contrast, exposure).

    Note: This measures photographic/visual clarity only and does NOT represent
    biological coral health.
    """
    orig_w, orig_h = image.size
    min_dim = min(orig_w, orig_h)

    # Standardize analysis size up to 512px max dimension using LANCZOS so fine
    # coral texture is preserved across both thumbnails and high-res photos.
    max_side = max(orig_w, orig_h)
    if max_side > 512:
        scale = 512.0 / max_side
        resized = image.resize(
            (max(16, int(orig_w * scale)), max(16, int(orig_h * scale))),
            Image.Resampling.LANCZOS,
        )
    else:
        resized = image

    gray = np.asarray(resized.convert("L"), dtype=np.float32)

    # 3x3 discrete Laplacian variance for blur/sharpness estimation
    laplacian = (
        gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
        - 4.0 * gray[1:-1, 1:-1]
    )
    global_sharpness = float(np.var(laplacian))

    # Underwater photos often have soft water background around a sharp coral subject.
    # Evaluate 80th-percentile 64x64 tile variance so background bokeh does not trigger
    # false blur warnings while truly out-of-focus images still score low everywhere.
    lh, lw = laplacian.shape
    if lh >= 64 and lw >= 64:
        patch_vars = [
            float(np.var(laplacian[y : y + 64, x : x + 64]))
            for y in range(0, lh - 63, 64)
            for x in range(0, lw - 63, 64)
        ]
        sharpness_score = float(np.percentile(patch_vars, 80)) if patch_vars else global_sharpness
    else:
        sharpness_score = global_sharpness

    mean_brightness = float(np.mean(gray))
    contrast_std = float(np.std(gray))

    issues: List[str] = []
    severity = 0  # 0 = Good, 1 = Moderate, 2 = Poor

    if min_dim < 100:
        issues.append(f"very low resolution ({orig_w}×{orig_h} px)")
        severity = max(severity, 2)
    elif min_dim < 200:
        issues.append(f"below model input resolution ({orig_w}×{orig_h} px < 224×224)")
        severity = max(severity, 1)

    if sharpness_score < 6.0:
        issues.append("excessive blur / too blurry to clearly distinguish coral texture")
        severity = max(severity, 2)
    elif sharpness_score < 14.0:
        issues.append("moderate softness or slight motion blur")
        severity = max(severity, 1)

    if contrast_std < 14.0:
        issues.append("very low contrast (hazy or flat underwater visibility)")
        severity = max(severity, 2)
    elif contrast_std < 22.0:
        issues.append("slightly reduced contrast")
        severity = max(severity, 1)

    if mean_brightness < 25.0:
        issues.append("severely underexposed / very dark lighting")
        severity = max(severity, 2)
    elif mean_brightness > 235.0:
        issues.append("severely overexposed / washed-out highlights")
        severity = max(severity, 2)
    elif mean_brightness < 45.0 or mean_brightness > 215.0:
        issues.append("challenging lighting exposure")
        severity = max(severity, 1)

    if severity == 0:
        status = "Good"
        color = "#10B981"
        summary = "Visual clarity, resolution, and exposure look suitable for model inference."
        warning = None
    elif severity == 1:
        status = "Moderate"
        color = "#F59E0B"
        summary = "Noticeable visual limitations detected: " + "; ".join(issues) + "."
        warning = (
            "Moderate image quality may reduce classification reliability. "
            "If possible, try a sharper, well-lit close-up photo."
        )
    else:
        status = "Poor"
        color = "#F43F5E"
        summary = "Significant image quality issues detected: " + "; ".join(issues) + "."
        warning = (
            "Poor image quality (blur, low resolution, haze, or extreme lighting) "
            "can substantially degrade ResNet50 prediction reliability."
        )

    return {
        "status": status,
        "color": color,
        "sharpness_score": round(sharpness_score, 1),
        "brightness": round(mean_brightness, 1),
        "contrast": round(contrast_std, 1),
        "resolution": f"{orig_w}×{orig_h} px",
        "issues": issues,
        "summary": summary,
        "warning": warning,
    }


def should_apply_mprnet(quality_info: Dict[str, Any]) -> bool:
    """
    Trigger MPRNet restoration when the uploaded image is blurry or visually degraded
    (Moderate or Poor sharpness/clarity), leaving sharp Good images untouched.
    """
    return (
        float(quality_info.get("sharpness_score", 999.0)) < 14.0
        or quality_info.get("status") in {"Moderate", "Poor"}
    )


def check_model_analyzable(
    quality_before: Dict[str, Any],
    quality_after: Dict[str, Any],
    pred_result: Dict[str, Any],
    image_size: Tuple[int, int],
) -> Tuple[bool, Optional[str]]:
    """
    Determine whether the image is so severely degraded that the model cannot
    reliably analyze it, even after MPRNet refinement.

    Only rejects genuinely unanalyzable images (not normal blurry photos).
    """
    min_dim = min(image_size)
    if min_dim < 48:
        return (
            False,
            f"Image resolution ({image_size[0]}×{image_size[1]} px) is far too small for coral analysis.",
        )

    contrast = float(quality_after.get("contrast", 0.0))
    brightness = float(quality_after.get("brightness", 128.0))
    if contrast < 5.0:
        return False, "Image has near-zero visual contrast (blank or completely washed-out frame)."
    if brightness < 8.0 or brightness > 248.0:
        return False, "Image is severely underexposed or overexposed with insufficient visible reef detail."

    post_sharpness = float(quality_after.get("sharpness_score", 0.0))
    if (
        quality_before.get("status") == "Poor"
        and quality_after.get("status") == "Poor"
        and post_sharpness < 5.5
    ):
        return (
            False,
            "Image remains excessively blurry even after MPRNet refinement, leaving no distinguishable coral texture.",
        )

    probs = sorted(pred_result["class_probabilities"].values(), reverse=True)
    margin = float(probs[0] - probs[1]) if len(probs) >= 2 else 1.0
    if quality_after.get("status") == "Poor" and (
        float(pred_result.get("confidence_pct", 0.0)) < 45.0 or margin < 0.12
    ):
        return (
            False,
            "Image quality is too poor and model class confidence is too ambiguous for a reliable prediction.",
        )

    return True, None


DEFAULT_HISTORY_PATH = Path(__file__).resolve().parent / "prediction_history.json"


def load_prediction_history(history_path: Path = DEFAULT_HISTORY_PATH) -> List[Dict[str, Any]]:
    """Load saved coral prediction history records from disk."""
    if not history_path.exists():
        return []
    try:
        data = json.loads(history_path.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception:
        return []


def append_prediction_history(
    img_meta: Dict[str, Any],
    quality_info: Dict[str, Any],
    result: Dict[str, Any],
    history_path: Path = DEFAULT_HISTORY_PATH,
    max_entries: int = 200,
) -> List[Dict[str, Any]]:
    """Append a prediction record to persistent JSON history and return updated list."""
    history = load_prediction_history(history_path)
    probs = result["class_probabilities"]
    entry = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "filename": str(img_meta.get("filename", "uploaded_image")),
        "resolution": str(quality_info.get("resolution", "Unknown")),
        "image_quality": str(quality_info.get("status", "Unknown")),
        "sharpness_score": float(quality_info.get("sharpness_score", 0.0)),
        "predicted_class": str(result["predicted_label"]),
        "predicted_key": str(result["predicted_key"]),
        "confidence_pct": round(float(result["confidence_pct"]), 2),
        "healthy_pct": round(float(probs["healthy"]) * 100.0, 2),
        "bleached_pct": round(float(probs["bleached"]) * 100.0, 2),
        "dead_pct": round(float(probs["dead"]) * 100.0, 2),
    }
    updated = [entry] + history
    updated = updated[:max_entries]
    history_path.parent.mkdir(parents=True, exist_ok=True)
    history_path.write_text(json.dumps(updated, indent=2), encoding="utf-8")
    return updated


def clear_prediction_history(history_path: Path = DEFAULT_HISTORY_PATH) -> List[Dict[str, Any]]:
    """Clear saved prediction history from disk."""
    if history_path.exists():
        history_path.unlink()
    return []


def generate_analysis_pdf_report(
    pil_image: Image.Image,
    img_meta: Dict[str, Any],
    quality_info: Dict[str, Any],
    result: Dict[str, Any],
    gradcam_result: Optional[Dict[str, Any]] = None,
    checkpoint_name: str = "coral_resnet50_best.pth",
    device_name: str = "CPU",
    mprnet_applied: bool = False,
) -> bytes:
    """
    Build a downloadable multi-section PDF AI Analysis Report using actual inference,
    image quality, and Grad-CAM outputs.
    """
    import textwrap
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.figure import Figure
    from matplotlib.patches import FancyBboxPatch

    pred_key = result["predicted_key"]
    meta = CLASS_METADATA[pred_key]
    probs = result["class_probabilities"]
    timestamp_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    filename = str(img_meta.get("filename", "uploaded_image"))

    def _thumb(img_obj: Image.Image, max_side: int = 480) -> Image.Image:
        rgb = img_obj.convert("RGB")
        w, h = rgb.size
        if max(w, h) > max_side:
            s = max_side / float(max(w, h))
            return rgb.resize((max(32, int(w * s)), max(32, int(h * s))), Image.Resampling.BILINEAR)
        return rgb

    buf = io.BytesIO()
    with PdfPages(buf) as pdf:
        # ---------------- PAGE 1: Visual Prediction & Probabilities ----------------
        fig1 = Figure(figsize=(8.5, 11.0), dpi=120)
        fig1.patch.set_facecolor("#FFFFFF")
        ax1 = fig1.add_axes([0, 0, 1, 1])
        ax1.set_xlim(0, 1)
        ax1.set_ylim(0, 1)
        ax1.axis("off")

        # Header banner
        ax1.add_patch(
            FancyBboxPatch(
                (0.05, 0.875),
                0.90,
                0.085,
                boxstyle="round,pad=0.01,rounding_size=0.015",
                facecolor="#04293A",
                edgecolor="#0A7E8C",
                linewidth=1.5,
            )
        )
        ax1.text(
            0.075,
            0.93,
            "Coral Reef Health Monitoring System",
            fontsize=17,
            fontweight="bold",
            color="#FFFFFF",
        )
        ax1.text(
            0.075,
            0.895,
            f"AI Analysis Report  |  Generated: {timestamp_str}  |  Image: {filename}",
            fontsize=8.8,
            color="#99F6E4",
        )

        # Prediction summary card
        ax1.add_patch(
            FancyBboxPatch(
                (0.05, 0.745),
                0.90,
                0.105,
                boxstyle="round,pad=0.008,rounding_size=0.012",
                facecolor="#F0F9FF",
                edgecolor=meta["color"],
                linewidth=2.0,
            )
        )
        ax1.text(
            0.075,
            0.822,
            "PREDICTED CORAL HEALTH CATEGORY (MODEL ESTIMATE)",
            fontsize=8.5,
            fontweight="bold",
            color="#064663",
        )
        ax1.text(
            0.075,
            0.782,
            f"{meta['display_name']}  ({pred_key.upper()})",
            fontsize=16,
            fontweight="bold",
            color="#031926",
        )
        ax1.text(
            0.925,
            0.785,
            f"{result['confidence_pct']:.2f}% Confidence",
            fontsize=13,
            fontweight="bold",
            color=meta["color"],
            ha="right",
        )
        ax1.text(
            0.075,
            0.757,
            f"Model: ResNet50 (timm)  |  Checkpoint: {checkpoint_name}  |  Device: {device_name.upper()}"
            + ("  |  MPRNet Refined: Yes" if mprnet_applied else ""),
            fontsize=8.5,
            color="#334155",
        )

        # Image / Grad-CAM section
        ax1.text(
            0.05,
            0.715,
            "Visual Inspection & Grad-CAM Feature Attribution",
            fontsize=11.5,
            fontweight="bold",
            color="#031926",
        )

        if gradcam_result is not None:
            panels = [
                ("Uploaded Coral Image", _thumb(gradcam_result["original"])),
                ("Grad-CAM Heatmap", _thumb(gradcam_result["heatmap"])),
                ("Grad-CAM Overlay", _thumb(gradcam_result["overlay"])),
            ]
            widths = [0.275, 0.275, 0.275]
            xs = [0.055, 0.362, 0.670]
            for (title_txt, img_obj), x0, w0 in zip(panels, xs, widths):
                img_ax = fig1.add_axes([x0, 0.445, w0, 0.245])
                img_ax.imshow(img_obj)
                img_ax.set_title(title_txt, fontsize=9.5, fontweight="bold", color="#064663", pad=6)
                img_ax.axis("off")
        else:
            img_ax = fig1.add_axes([0.22, 0.445, 0.56, 0.245])
            img_ax.imshow(_thumb(pil_image))
            img_ax.set_title("Uploaded Coral Image (Grad-CAM Unavailable)", fontsize=9.5, fontweight="bold", color="#064663", pad=6)
            img_ax.axis("off")

        # Class Probabilities Chart + Table
        ax1.text(
            0.05,
            0.40,
            "Class Probability Distribution (Softmax Outputs)",
            fontsize=11.5,
            fontweight="bold",
            color="#031926",
        )

        bar_ax = fig1.add_axes([0.19, 0.21, 0.72, 0.165])
        keys_rev = ["dead", "bleached", "healthy"]
        labels_rev = [CLASS_METADATA[k]["display_name"] for k in keys_rev]
        vals_rev = [probs[k] * 100.0 for k in keys_rev]
        cols_rev = [CLASS_METADATA[k]["color"] for k in keys_rev]
        bars = bar_ax.barh(labels_rev, vals_rev, color=cols_rev, edgecolor="#031926", linewidth=0.6, height=0.55)
        bar_ax.set_xlim(0, 115)
        bar_ax.set_xlabel("Model Confidence (%)", fontsize=9, color="#334155")
        bar_ax.grid(axis="x", linestyle="--", alpha=0.35)
        bar_ax.spines["top"].set_visible(False)
        bar_ax.spines["right"].set_visible(False)
        for bar, val in zip(bars, vals_rev):
            bar_ax.text(
                val + 1.8,
                bar.get_y() + bar.get_height() / 2.0,
                f"{val:.2f}%",
                va="center",
                fontsize=9.5,
                fontweight="bold",
                color="#031926",
            )

        # Compact table summary below chart
        ax1.add_patch(
            FancyBboxPatch(
                (0.05, 0.065),
                0.90,
                0.10,
                boxstyle="round,pad=0.008,rounding_size=0.01",
                facecolor="#F8FAFC",
                edgecolor="#CBD5E1",
                linewidth=1.0,
            )
        )
        ax1.text(0.075, 0.142, "Class-wise Softmax Scores:", fontsize=9.5, fontweight="bold", color="#031926")
        ax1.text(
            0.075,
            0.112,
            f"Healthy Coral (idx 0): {probs['healthy']*100:.2f}%    |    "
            f"Bleached Coral (idx 1): {probs['bleached']*100:.2f}%    |    "
            f"Dead Coral (idx 2): {probs['dead']*100:.2f}%",
            fontsize=9.5,
            color="#0F172A",
        )
        ax1.text(
            0.075,
            0.082,
            f"Image Size: {img_meta.get('width', '?')}x{img_meta.get('height', '?')} px  |  "
            f"Format: {img_meta.get('format', 'Unknown')}  |  File Size: {img_meta.get('file_size_kb', '?')} KB",
            fontsize=8.5,
            color="#475569",
        )

        pdf.savefig(fig1, dpi=120)

        # ---------------- PAGE 2: Quality, Model Info, Interpretation & Disclaimer ----------------
        fig2 = Figure(figsize=(8.5, 11.0), dpi=120)
        fig2.patch.set_facecolor("#FFFFFF")
        ax2 = fig2.add_axes([0, 0, 1, 1])
        ax2.set_xlim(0, 1)
        ax2.set_ylim(0, 1)
        ax2.axis("off")

        ax2.text(
            0.05,
            0.945,
            "Coral Reef Health Monitoring System — Technical Details & Limitations",
            fontsize=13.5,
            fontweight="bold",
            color="#04293A",
        )
        ax2.plot([0.05, 0.95], [0.932, 0.932], color="#14B8A6", linewidth=1.8)

        def _draw_section(y_top: float, height: float, title: str, lines: List[str], edge: str = "#CBD5E1", fill: str = "#F8FAFC") -> None:
            ax2.add_patch(
                FancyBboxPatch(
                    (0.05, y_top - height),
                    0.90,
                    height,
                    boxstyle="round,pad=0.008,rounding_size=0.012",
                    facecolor=fill,
                    edgecolor=edge,
                    linewidth=1.2,
                )
            )
            ax2.text(0.072, y_top - 0.030, title, fontsize=11, fontweight="bold", color="#064663")
            y_cursor = y_top - 0.062
            for line in lines:
                wrapped = textwrap.wrap(line, width=92) or [""]
                for w_line in wrapped:
                    ax2.text(0.072, y_cursor, w_line, fontsize=9.2, color="#1E293B")
                    y_cursor -= 0.021
                y_cursor -= 0.005

        quality_lines = [
            f"Quality Indicator: {quality_info.get('status', 'Unknown')}",
            f"Metrics: Resolution {quality_info.get('resolution', '?')} | Sharpness (p80 Laplacian Var): {quality_info.get('sharpness_score', '?')} | Brightness: {quality_info.get('brightness', '?')}/255 | Contrast: {quality_info.get('contrast', '?')}",
            f"Assessment: {quality_info.get('summary', '')}",
            "Note: Image quality reflects photographic clarity only and does NOT represent biological coral health.",
        ]
        if quality_info.get("warning"):
            quality_lines.append(f"Reliability Warning: {quality_info['warning']}")

        _draw_section(0.905, 0.195, "1. Image Quality Assessment", quality_lines, edge="#38BDF8", fill="#F0F9FF")

        interp_lines = [
            f"Predicted Category: {meta['display_name']} ({result['confidence_pct']:.2f}% model confidence)",
            meta["prediction_explanation"],
            "Grad-CAM Note: When displayed on Page 1, warm red/yellow regions indicate image areas with higher gradient-weighted activation in ResNet50's final convolutional block (layer4[-1]) for the predicted class.",
        ]
        _draw_section(0.685, 0.175, "2. Interpretation of Prediction", interp_lines, edge=meta["color"], fill="#F8FAFC")

        model_lines = [
            "Architecture: ResNet50 Deep Learning (timm resnet50, Linear(in_features=2048, out_features=3, bias=True)).",
            f"Loaded Checkpoint: {checkpoint_name} executed in model.eval() with torch.no_grad() on {device_name.upper()}.",
            f"Preprocessing: RGB conversion -> Resize({IMAGE_SIZE}, {IMAGE_SIZE}) -> ToTensor() -> Normalize(mean={list(IMAGENET_MEAN)}, std={list(IMAGENET_STD)}).",
            "Class Mapping: 0 = Healthy Coral (healthy), 1 = Bleached Coral (bleached), 2 = Dead Coral (dead).",
            "Training Reference (Notebook-Reported): Trained on 1,200 balanced images (400/class) from kuwaak/coral-health-classification; Colab notebook logged 93.33% accuracy on its 180-image test split.",
        ]
        _draw_section(0.485, 0.215, "3. Model Information", model_lines, edge="#14B8A6", fill="#F8FAFC")

        disclaimer_lines = [
            "Prototype Classifier: This ResNet50 model is a deep learning prototype trained on 400 images per class and is NOT a scientifically validated marine diagnostic instrument.",
            "Confidence vs. Biological Certainty: Softmax percentages reflect relative model confidence across the three trained classes rather than guaranteed biological certainty.",
            "Out-of-Distribution Sensitivity: Performance may degrade on severe turbidity, extreme color casts, non-coral subjects, or reef morphologies outside the training distribution. Field review by marine biologists is recommended.",
        ]
        _draw_section(0.245, 0.185, "4. Scientific Limitations & Disclaimer", disclaimer_lines, edge="#F59E0B", fill="#FFFBEB")

        pdf.savefig(fig2, dpi=120)

    buf.seek(0)
    return buf.getvalue()
