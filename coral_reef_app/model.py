"""
ResNet50 model loading and inference module for Coral Reef Health Classification.

Matches the exact architecture, normalization, image size, checkpoint format,
and class index mapping from the training notebook:
  - Architecture: timm ResNet-50 (`timm.create_model("resnet50", pretrained=False, num_classes=3)`)
  - Classes: 0 -> healthy, 1 -> bleached, 2 -> dead
  - Checkpoint: `coral_resnet50_best.pth` (state_dict saved via `torch.save(model.state_dict(), ...)`)
"""

from __future__ import annotations

import io
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import streamlit as st
import torch
import torch.nn as nn
from PIL import Image

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from utils import (
    CLASS_METADATA,
    CLASS_NAMES,
    IDX_TO_CLASS,
    get_eval_transforms,
)

MODEL_FILENAME = "coral_resnet50_best.pth"
DEFAULT_MODEL_PATH = APP_DIR / MODEL_FILENAME
NUM_CLASSES = len(CLASS_NAMES)  # 3
MPRNET_DIR = APP_DIR / "mprnet"
MPRNET_WEIGHTS_PATH = MPRNET_DIR / "model_denoising.pth"


def get_candidate_model_paths(explicit_path: Optional[str | Path] = None) -> List[Path]:
    """
    Return relative project locations where `coral_resnet50_best.pth` may reside.
    Avoids hardcoded user-specific system paths.
    """
    candidates: List[Path] = []
    if explicit_path is not None:
        candidates.append(Path(explicit_path))

    env_path = os.environ.get("CORAL_MODEL_PATH")
    if env_path:
        candidates.append(Path(env_path))

    candidates.extend(
        [
            APP_DIR / MODEL_FILENAME,
            APP_DIR.parent / MODEL_FILENAME,
            APP_DIR / "models" / MODEL_FILENAME,
            Path.cwd() / MODEL_FILENAME,
            Path.cwd() / "coral_reef_app" / MODEL_FILENAME,
        ]
    )

    # Deduplicate while preserving order
    unique: List[Path] = []
    seen = set()
    for p in candidates:
        resolved = p.resolve()
        if resolved not in seen:
            seen.add(resolved)
            unique.append(p)
    return unique


def resolve_model_path(explicit_path: Optional[str | Path] = None) -> Path:
    """
    Locate `coral_resnet50_best.pth` in expected project directories.

    Raises:
        FileNotFoundError: If no non-empty checkpoint file is found.
    """
    candidates = get_candidate_model_paths(explicit_path)
    for candidate in candidates:
        if candidate.is_file() and candidate.stat().st_size > 0:
            return candidate

    searched = ", ".join(str(p) for p in candidates[:3])
    raise FileNotFoundError(
        f"Trained model file `{MODEL_FILENAME}` was not found. "
        f"Place your trained `{MODEL_FILENAME}` file inside `coral_reef_app/{MODEL_FILENAME}` "
        f"(checked: {searched})."
    )


def get_device() -> torch.device:
    """Return CUDA GPU device when available, otherwise CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_resnet50_architecture(num_classes: int = NUM_CLASSES) -> nn.Module:
    """
    Construct the exact ResNet50 architecture used during training.

    Uses `pretrained=False` so only the user's trained checkpoint weights are loaded.
    """
    try:
        import timm
    except ImportError as exc:
        raise RuntimeError(
            "Missing dependency `timm`. Please run `pip install -r requirements.txt`."
        ) from exc

    return timm.create_model(
        "resnet50",
        pretrained=False,
        num_classes=num_classes,
    )


def _extract_state_dict(checkpoint: Any) -> Dict[str, torch.Tensor]:
    """
    Extract a clean state_dict from either a raw state_dict or a wrapped checkpoint dict.
    """
    if isinstance(checkpoint, dict):
        if "state_dict" in checkpoint and isinstance(checkpoint["state_dict"], dict):
            state_dict = checkpoint["state_dict"]
        elif "model_state_dict" in checkpoint and isinstance(checkpoint["model_state_dict"], dict):
            state_dict = checkpoint["model_state_dict"]
        else:
            state_dict = checkpoint
    elif hasattr(checkpoint, "state_dict"):
        state_dict = checkpoint.state_dict()
    else:
        raise ValueError(
            "Unsupported checkpoint format. Expected a PyTorch state_dict or checkpoint dictionary."
        )

    cleaned: Dict[str, torch.Tensor] = {}
    for key, value in state_dict.items():
        clean_key = key[7:] if key.startswith("module.") else key
        cleaned[clean_key] = value
    return cleaned


def _torch_load_checkpoint(source: str | Path | io.BytesIO, device: torch.device) -> Any:
    """Load a PyTorch checkpoint safely onto `device`."""
    target = str(source) if isinstance(source, Path) else source
    try:
        return torch.load(target, map_location=device, weights_only=True)
    except Exception:
        if isinstance(source, io.BytesIO):
            source.seek(0)
        return torch.load(target, map_location=device, weights_only=False)


def load_trained_model(
    model_path: Optional[str | Path] = None,
) -> Tuple[nn.Module, torch.device, Path]:
    """
    Locate and load the trained ResNet50 weights from disk and set eval mode.
    """
    resolved_path = resolve_model_path(model_path)
    if resolved_path.stat().st_size == 0:
        raise ValueError(f"Model checkpoint file is empty: {resolved_path}")

    device = get_device()
    model = build_resnet50_architecture(num_classes=NUM_CLASSES)

    checkpoint = _torch_load_checkpoint(resolved_path, device)
    state_dict = _extract_state_dict(checkpoint)
    model.load_state_dict(state_dict, strict=True)
    model.to(device)
    model.eval()
    return model, device, resolved_path


def validate_and_save_checkpoint(
    raw_bytes: bytes,
    target_path: Path = DEFAULT_MODEL_PATH,
) -> Path:
    """
    Verify that uploaded checkpoint bytes match the exact 3-class ResNet50 state_dict
    before writing to `coral_reef_app/coral_resnet50_best.pth`.
    """
    if not raw_bytes:
        raise ValueError("The uploaded checkpoint file is empty (0 bytes).")

    device = get_device()
    model = build_resnet50_architecture(num_classes=NUM_CLASSES)

    buffer = io.BytesIO(raw_bytes)
    checkpoint = _torch_load_checkpoint(buffer, device)
    state_dict = _extract_state_dict(checkpoint)
    model.load_state_dict(state_dict, strict=True)

    target_path.parent.mkdir(parents=True, exist_ok=True)
    target_path.write_bytes(raw_bytes)
    return target_path


@st.cache_resource(show_spinner=False)
def get_cached_model(
    model_path: str,
    file_mtime_ns: int = 0,
) -> Tuple[nn.Module, torch.device]:
    """
    Load and cache the trained ResNet50 model once per Streamlit server process.
    Including `file_mtime_ns` ensures replaced checkpoint files reload automatically.
    """
    _ = file_mtime_ns
    model, device, _ = load_trained_model(model_path)
    return model, device


def get_model_runtime_summary(
    model: nn.Module,
    resolved_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Compute live structural and checkpoint metrics from the loaded PyTorch model."""
    total_params = int(sum(p.numel() for p in model.parameters()))
    state_dict = model.state_dict()
    bn_tracked = int(state_dict["bn1.num_batches_tracked"].item()) if "bn1.num_batches_tracked" in state_dict else None
    classifier = model.get_classifier() if hasattr(model, "get_classifier") else getattr(model, "fc", None)
    file_size_mb = (
        round(resolved_path.stat().st_size / (1024.0 * 1024.0), 2)
        if resolved_path is not None and resolved_path.exists()
        else None
    )
    return {
        "total_params": total_params,
        "state_dict_keys": len(state_dict),
        "classifier_repr": repr(classifier),
        "eval_mode": not model.training,
        "bn_batches_tracked": bn_tracked,
        "file_size_mb": file_size_mb,
    }


def predict_coral_health(
    model: nn.Module,
    device: torch.device,
    image: Image.Image,
) -> Dict[str, Any]:
    """
    Run inference on a validated RGB PIL image and return class probabilities.

    Matches `predict_coral` in the training notebook:
    - RGB conversion
    - `eval_tfms` (Resize 224x224, ToTensor, ImageNet Normalize)
    - `model.eval()` and `torch.no_grad()`
    - Softmax probabilities across the 3 classes
    """
    model.eval()
    eval_tfms = get_eval_transforms()

    rgb_image = image.convert("RGB")
    tensor = eval_tfms(rgb_image).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(tensor)
        probabilities = torch.softmax(logits.float(), dim=1)[0].detach().cpu().numpy()

    predicted_idx = int(np.argmax(probabilities))
    predicted_key = IDX_TO_CLASS[predicted_idx]
    confidence = float(probabilities[predicted_idx])

    class_probabilities = {
        IDX_TO_CLASS[i]: float(probabilities[i]) for i in range(NUM_CLASSES)
    }
    display_probabilities = {
        CLASS_METADATA[IDX_TO_CLASS[i]]["display_name"]: float(probabilities[i])
        for i in range(NUM_CLASSES)
    }

    return {
        "predicted_index": predicted_idx,
        "predicted_key": predicted_key,
        "predicted_label": CLASS_METADATA[predicted_key]["display_name"],
        "confidence": confidence,
        "confidence_pct": confidence * 100.0,
        "class_probabilities": class_probabilities,
        "display_probabilities": display_probabilities,
    }


def generate_gradcam(
    model: nn.Module,
    device: torch.device,
    image: Image.Image,
    target_class_idx: Optional[int] = None,
    alpha: float = 0.45,
    max_viz_side: int = 640,
) -> Dict[str, Any]:
    """
    Compute Grad-CAM using the final residual block (`layer4[-1]`) of the loaded
    trained ResNet50 model without modifying weights or training state.

    Returns:
        Dictionary containing RGB PIL images: `original`, `heatmap`, `overlay`,
        and `target_class_idx`.
    """
    import matplotlib
    import torch.nn.functional as F

    model.eval()
    model.zero_grad(set_to_none=True)

    eval_tfms = get_eval_transforms()
    rgb_full = image.convert("RGB")
    orig_w, orig_h = rgb_full.size
    tensor = eval_tfms(rgb_full).unsqueeze(0).to(device)

    max_dim = max(orig_w, orig_h)
    if max_dim > max_viz_side:
        scale = max_viz_side / float(max_dim)
        viz_w = max(32, int(round(orig_w * scale)))
        viz_h = max(32, int(round(orig_h * scale)))
        rgb_image = rgb_full.resize((viz_w, viz_h), Image.Resampling.LANCZOS)
    else:
        viz_w, viz_h = orig_w, orig_h
        rgb_image = rgb_full

    activations: Dict[str, torch.Tensor] = {}
    gradients: Dict[str, torch.Tensor] = {}

    if not hasattr(model, "layer4") or len(model.layer4) == 0:
        raise RuntimeError("Loaded ResNet50 model does not expose `layer4` for Grad-CAM.")
    target_layer = model.layer4[-1]

    def _forward_hook(_module: nn.Module, _inputs: Any, output: torch.Tensor) -> None:
        activations["value"] = output

        def _grad_hook(grad: torch.Tensor) -> None:
            gradients["value"] = grad

        output.register_hook(_grad_hook)

    handle = target_layer.register_forward_hook(_forward_hook)
    try:
        with torch.enable_grad():
            tensor.requires_grad_(True)
            logits = model(tensor)
            resolved_idx = (
                int(logits.argmax(dim=1).item())
                if target_class_idx is None
                else int(target_class_idx)
            )
            score = logits[0, resolved_idx]
            score.backward()

        acts = activations.get("value")
        grads = gradients.get("value")
        if acts is None or grads is None:
            raise RuntimeError("Failed to capture Grad-CAM feature maps or gradients.")

        weights = grads.detach().mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * acts.detach()).sum(dim=1, keepdim=True))
        cam_upsampled = F.interpolate(
            cam,
            size=(viz_h, viz_w),
            mode="bilinear",
            align_corners=False,
        )[0, 0]

        cam_np = cam_upsampled.cpu().numpy().astype(np.float32)
        cam_min, cam_max = float(cam_np.min()), float(cam_np.max())
        if cam_max - cam_min > 1e-8:
            cam_norm = (cam_np - cam_min) / (cam_max - cam_min)
        else:
            cam_norm = np.zeros_like(cam_np)
    finally:
        handle.remove()
        model.zero_grad(set_to_none=True)

    cmap = matplotlib.colormaps["jet"]
    heatmap_rgba = cmap(cam_norm)
    heatmap_np = (heatmap_rgba[:, :, :3] * 255.0).astype(np.uint8)
    orig_np = np.asarray(rgb_image, dtype=np.float32)
    overlay_np = np.clip(
        (1.0 - alpha) * orig_np + alpha * heatmap_np.astype(np.float32),
        0,
        255,
    ).astype(np.uint8)

    return {
        "original": rgb_image,
        "heatmap": Image.fromarray(heatmap_np),
        "overlay": Image.fromarray(overlay_np),
        "target_class_idx": resolved_idx,
    }


@st.cache_resource(show_spinner=False)
def get_cached_mprnet() -> Tuple[nn.Module, torch.device]:
    """
    Load and cache the pretrained MPRNet image restoration model (`deepinv/MPRNet`).
    Uses local `coral_reef_app/mprnet/` files when present or downloads via Hugging Face.
    """
    mprnet_arch_path = MPRNET_DIR / "MPRNet.py"
    if not mprnet_arch_path.exists():
        raise FileNotFoundError(
            f"MPRNet architecture file not found at: {mprnet_arch_path}"
        )

    if str(MPRNET_DIR) not in sys.path:
        sys.path.insert(0, str(MPRNET_DIR))
    from MPRNet import MPRNet  # type: ignore

    weights_path = MPRNET_WEIGHTS_PATH
    if not weights_path.exists() or weights_path.stat().st_size == 0:
        from huggingface_hub import hf_hub_download

        downloaded = hf_hub_download(
            repo_id="deepinv/MPRNet",
            filename="model_denoising.pth",
            local_dir=str(MPRNET_DIR),
        )
        weights_path = Path(downloaded)

    device = get_device()
    enhance_model = MPRNet().to(device)
    checkpoint = _torch_load_checkpoint(weights_path, device)
    state_dict = checkpoint.get("state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
    cleaned_sd = {
        key[7:] if key.startswith("module.") else key: value
        for key, value in state_dict.items()
    }
    enhance_model.load_state_dict(cleaned_sd)
    enhance_model.eval()
    return enhance_model, device


def enhance_coral_image_mprnet(
    enhance_model: nn.Module,
    device: torch.device,
    image: Image.Image,
    max_side_cpu: int = 256,
) -> Image.Image:
    """
    Apply pretrained MPRNet image restoration to a PIL image (matching Cell 5 of notebook).
    Caps very large images to `max_side_cpu` on CPU for responsive inference.
    """
    import torch.nn.functional as F

    rgb_image = image.convert("RGB")
    w, h = rgb_image.size
    if device.type != "cuda" and max(w, h) > max_side_cpu:
        scale = max_side_cpu / float(max(w, h))
        rgb_image = rgb_image.resize(
            (max(16, int(round(w * scale))), max(16, int(round(h * scale)))),
            Image.Resampling.LANCZOS,
        )

    image_np = np.asarray(rgb_image, dtype=np.float32) / 255.0
    image_tensor = torch.from_numpy(image_np).permute(2, 0, 1).unsqueeze(0).to(device)

    height, width = image_tensor.shape[-2:]
    pad_height = (8 - height % 8) % 8
    pad_width = (8 - width % 8) % 8
    if pad_height or pad_width:
        image_tensor = F.pad(
            image_tensor,
            (0, pad_width, 0, pad_height),
            mode="reflect",
        )

    enhance_model.eval()
    with torch.no_grad():
        outputs = enhance_model(image_tensor)
        restored = outputs[0] if isinstance(outputs, (list, tuple)) else outputs
        restored = torch.clamp(restored, 0.0, 1.0)[:, :, :height, :width]

    restored_np = restored.squeeze(0).permute(1, 2, 0).cpu().numpy()
    restored_np = np.clip(restored_np * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(restored_np)
