"""Step 1 (Analyze): Image quality assessment, preprocessing, and DenseNet-121 inference."""

from __future__ import annotations

import contextlib
import functools
import io
from dataclasses import asdict, dataclass
from typing import BinaryIO

import numpy as np
import torch
import torchxrayvision as xrv
from PIL import Image, ImageOps, UnidentifiedImageError
from skimage import filters, transform

MODEL_WEIGHTS = "densenet121-res224-all"

# Image quality heuristic thresholds
MIN_DIMENSION_PX = 128
MAX_ASPECT_RATIO = 2.5
MIN_CONTRAST_STD = 0.06
MIN_DYNAMIC_RANGE = 0.20
MIN_SHARPNESS_VAR = 1e-4
MAX_CLIPPED_FRACTION = 0.85
MAX_COLOR_DIFF = 0.15


@dataclass(frozen=True)
class ImageQualityReport:
    """Automated chest radiograph image quality diagnostics."""

    is_poor: bool
    issues: list[str]
    width: int
    height: int
    contrast_std: float
    dynamic_range: float
    sharpness: float
    color_diff: float

    @property
    def summary(self) -> str:
        if not self.is_poor:
            return (
                f"Acceptable ({self.width}x{self.height}px, "
                f"contrast std={self.contrast_std:.2f}, range={self.dynamic_range:.2f})."
            )
        return f"Poor ({self.width}x{self.height}px): " + "; ".join(self.issues)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class AnalysisResult:
    """Output of Step 1 (Analyze)."""

    findings: dict[str, float]
    top_findings: list[tuple[str, float]]
    top_finding: str
    top_probability: float
    quality: ImageQualityReport
    model_name: str
    device: str


def _load_pil_image(image_source: bytes | BinaryIO | str) -> Image.Image:
    """Load and validate an image from bytes, file-like object, or path."""
    try:
        if isinstance(image_source, (bytes, bytearray)):
            if not image_source:
                raise ValueError("Uploaded image file is empty.")
            img = Image.open(io.BytesIO(image_source))
        elif isinstance(image_source, str):
            img = Image.open(image_source)
        else:
            raw = image_source.read()
            if not raw:
                raise ValueError("Uploaded image stream is empty.")
            img = Image.open(io.BytesIO(raw))

        img.load()
        img = ImageOps.exif_transpose(img)
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError(
            "Unable to decode image. Please upload a valid PNG or JPG chest X-ray."
        ) from exc

    if img.width <= 0 or img.height <= 0:
        raise ValueError("Image has invalid dimensions.")
    return img


def assess_image_quality(pil_image: Image.Image) -> tuple[ImageQualityReport, np.ndarray]:
    """Compute quality heuristics and return a normalized [0, 255] grayscale array."""
    rgb_img = pil_image.convert("RGB")
    rgb_arr = np.asarray(rgb_img, dtype=np.float32) / 255.0

    # Colorfulness check: radiographs should have near-equal R, G, B channels
    channel_diff = (
        np.abs(rgb_arr[:, :, 0] - rgb_arr[:, :, 1])
        + np.abs(rgb_arr[:, :, 1] - rgb_arr[:, :, 2])
    ) * 0.5
    color_diff = float(np.mean(channel_diff))

    gray_img = pil_image.convert("L")
    gray_255 = np.asarray(gray_img, dtype=np.float32)
    gray_norm = gray_255 / 255.0

    width, height = pil_image.size
    aspect_ratio = max(width / height, height / width)
    contrast_std = float(np.std(gray_norm))
    p1, p99 = np.percentile(gray_norm, [1, 99])
    dynamic_range = float(p99 - p1)

    clipped_frac = float(np.mean((gray_norm <= 0.02) | (gray_norm >= 0.98)))

    # Measure sharpness via Laplacian variance on a standardized 224x224 view
    resized_gray = transform.resize(gray_norm, (224, 224), anti_aliasing=True)
    sharpness = float(np.var(filters.laplace(resized_gray)))

    issues: list[str] = []
    if min(width, height) < MIN_DIMENSION_PX:
        issues.append(f"low resolution ({width}x{height}px < {MIN_DIMENSION_PX}px)")
    if aspect_ratio > MAX_ASPECT_RATIO:
        issues.append(f"unusual aspect ratio ({aspect_ratio:.2f}:1)")
    if contrast_std < MIN_CONTRAST_STD or dynamic_range < MIN_DYNAMIC_RANGE:
        issues.append(
            f"low contrast / flat exposure (std={contrast_std:.2f}, range={dynamic_range:.2f})"
        )
    if clipped_frac > MAX_CLIPPED_FRACTION:
        issues.append(f"severe over/under-exposure ({clipped_frac * 100:.0f}% clipped pixels)")
    if sharpness < MIN_SHARPNESS_VAR:
        issues.append("severely blurry or uniform image")
    if color_diff > MAX_COLOR_DIFF:
        issues.append("high color saturation (may not be a grayscale chest radiograph)")

    report = ImageQualityReport(
        is_poor=len(issues) > 0,
        issues=issues,
        width=width,
        height=height,
        contrast_std=contrast_std,
        dynamic_range=dynamic_range,
        sharpness=sharpness,
        color_diff=color_diff,
    )
    return report, gray_255


@functools.lru_cache(maxsize=1)
def load_densenet_model() -> tuple[torch.nn.Module, str]:
    """Load and cache pretrained torchxrayvision DenseNet-121."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # torchxrayvision writes Unicode block characters (\u2588) to stdout when downloading weights,
    # which fails on Windows cp1252 consoles; redirect stdout during load to keep it safe.
    with contextlib.redirect_stdout(io.StringIO()):
        model = xrv.models.DenseNet(weights=MODEL_WEIGHTS)
    model = model.to(device)
    model.eval()
    return model, device


def _preprocess_for_xrv(gray_255: np.ndarray) -> torch.Tensor:
    """Normalize and resize a 2D [0, 255] grayscale image for DenseNet-121."""
    img = xrv.datasets.normalize(gray_255, 255)
    img = img[None, :, :]  # (1, H, W)
    crop = xrv.datasets.XRayCenterCrop()
    resizer = xrv.datasets.XRayResizer(224)
    img = crop(img)
    img = resizer(img)
    tensor = torch.from_numpy(img).unsqueeze(0).float()
    return tensor


def analyze_image(
    image_source: bytes | BinaryIO | str,
    top_k: int = 8,
) -> AnalysisResult:
    """Run quality checks and pretrained DenseNet-121 pathology scoring on a chest X-ray."""
    pil_image = _load_pil_image(image_source)
    quality_report, gray_255 = assess_image_quality(pil_image)

    model, device = load_densenet_model()
    input_tensor = _preprocess_for_xrv(gray_255).to(device)

    with torch.no_grad():
        preds = model(input_tensor)
        probs = preds[0].detach().cpu().numpy()

    # Clamp safely into [0.0, 1.0] to guard against minor floating-point drift
    raw_findings = {
        str(label): float(np.clip(prob, 0.0, 1.0))
        for label, prob in zip(model.pathologies, probs)
        if str(label).strip()
    }
    sorted_items = sorted(raw_findings.items(), key=lambda pair: pair[1], reverse=True)
    sorted_findings = dict(sorted_items)

    top_finding, top_probability = sorted_items[0] if sorted_items else ("None", 0.0)
    return AnalysisResult(
        findings=sorted_findings,
        top_findings=sorted_items[:top_k],
        top_finding=top_finding,
        top_probability=top_probability,
        quality=quality_report,
        model_name=f"torchxrayvision {MODEL_WEIGHTS}",
        device=device,
    )
