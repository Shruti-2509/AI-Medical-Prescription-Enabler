"""
Reference Handwriting Style Encoder.

Extracts visual style descriptors (stroke width, slant, ink density, contrast,
paper tint, ink tone, and a 32-D normalized style embedding) from a reference
prescription image for style-guided synthetic document rendering.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import torch
import torch.nn as nn


@dataclass
class ReferenceStyleProfile:
    stroke_width: float = 3.2
    slant_deg: float = -6.5
    ink_density: float = 0.08
    contrast: float = 55.0
    curvature: float = 0.35
    paper_tint: tuple[int, int, int] = (252, 252, 250)
    ink_tone: tuple[int, int, int] = (25, 28, 40)
    style_vector: np.ndarray | None = None
    style_name: str = "Extracted Reference Style"


class StyleEncoderCNN(nn.Module):
    """Lightweight CNN projecting a grayscale image patch into a 32-D style embedding."""

    def __init__(self, in_channels: int = 1, style_dim: int = 32) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 4 * 4, style_dim),
            nn.Tanh(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


def _to_rgb_pil(image_input: Image.Image | np.ndarray | str | Path) -> Image.Image:
    if isinstance(image_input, Image.Image):
        return image_input.convert("RGB")
    if isinstance(image_input, np.ndarray):
        arr = image_input
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        return Image.fromarray(arr).convert("RGB")
    return Image.open(image_input).convert("RGB")


class ReferenceStyleEncoder:
    """Extracts geometric and CNN-based handwriting style features."""

    def __init__(self, device: torch.device | str | None = None) -> None:
        self.device = torch.device(device) if device is not None else torch.device("cpu")
        torch.manual_seed(42)
        self.cnn = StyleEncoderCNN(in_channels=1, style_dim=32).to(self.device)
        self.cnn.eval()

    def extract_geometric_style(self, gray_arr: np.ndarray) -> dict[str, float]:
        arr = gray_arr.astype(np.float32)
        threshold = float(np.percentile(arr, 20))
        ink_mask = arr < max(30.0, min(200.0, threshold + 20.0))
        ink_density = float(np.mean(ink_mask))
        contrast = float(np.std(arr))

        # Estimate stroke width from horizontal/vertical run transitions
        gx = np.abs(np.diff(arr, axis=1))
        gy = np.abs(np.diff(arr, axis=0))
        edge_energy = float(np.mean(gx) + np.mean(gy))
        stroke_width = float(np.clip(2.0 + (1.0 / max(edge_energy, 0.25)) * 0.4, 1.4, 4.5))

        # Estimate slant from gradient ratio
        gx_mean = float(np.mean(gx)) + 1e-5
        gy_mean = float(np.mean(gy)) + 1e-5
        slant_deg = float(np.clip(-5.0 + (gx_mean - gy_mean) * 0.2, -14.0, 8.0))
        curvature = float(np.clip(0.25 + ink_density * 1.2, 0.15, 0.75))

        return {
            "stroke_width": round(stroke_width, 2),
            "slant_deg": round(slant_deg, 2),
            "ink_density": round(max(0.02, ink_density), 4),
            "contrast": round(contrast, 2),
            "curvature": round(curvature, 2),
        }

    def encode_image(
        self,
        image_input: Image.Image | np.ndarray | str | Path,
        source_name: str = "Uploaded Reference",
    ) -> ReferenceStyleProfile:
        rgb_img = _to_rgb_pil(image_input)
        rgb_arr = np.asarray(rgb_img, dtype=np.uint8)
        gray_arr = np.asarray(rgb_img.convert("L"), dtype=np.uint8)

        geom = self.extract_geometric_style(gray_arr)

        # Paper tint (top 25% brightest pixels) and ink tone (bottom 10% darkest pixels)
        bright_mask = gray_arr >= np.percentile(gray_arr, 75)
        dark_mask = gray_arr <= np.percentile(gray_arr, 10)
        paper_pixels = rgb_arr[bright_mask] if np.any(bright_mask) else rgb_arr.reshape(-1, 3)
        ink_pixels = rgb_arr[dark_mask] if np.any(dark_mask) else np.array([[25, 28, 40]])

        paper_tint = tuple(int(v) for v in np.median(paper_pixels, axis=0))
        raw_ink = tuple(int(v) for v in np.median(ink_pixels, axis=0))
        # Ensure ink tone stays dark enough for legible rendering
        if sum(raw_ink) > 420:
            raw_ink = (25, 28, 40)

        # Compute deterministic 32-D style vector
        patch = rgb_img.convert("L").resize((64, 64), Image.Resampling.BILINEAR)
        tensor = torch.from_numpy(np.asarray(patch, dtype=np.float32) / 255.0).unsqueeze(0).unsqueeze(0)
        with torch.no_grad():
            vec = self.cnn(tensor.to(self.device)).squeeze(0).cpu().numpy().astype(np.float32)

        slant_desc = "Slanted" if geom["slant_deg"] < -3.0 else "Upright"
        stroke_desc = "Fine" if geom["stroke_width"] < 2.2 else ("Bold" if geom["stroke_width"] > 3.2 else "Medium")
        style_name = f"Gentle {slant_desc} {stroke_desc} Stroke ({source_name})"

        return ReferenceStyleProfile(
            stroke_width=geom["stroke_width"],
            slant_deg=geom["slant_deg"],
            ink_density=geom["ink_density"],
            contrast=geom["contrast"],
            curvature=geom["curvature"],
            paper_tint=paper_tint,  # type: ignore[arg-type]
            ink_tone=raw_ink,  # type: ignore[arg-type]
            style_vector=vec,
            style_name=style_name,
        )

    @staticmethod
    def get_preset_style(preset_name: str = "default") -> ReferenceStyleProfile:
        presets: dict[str, dict[str, Any]] = {
            "cursive": {
                "stroke_width": 2.4,
                "slant_deg": -7.5,
                "ink_density": 0.08,
                "curvature": 0.45,
                "ink_tone": (22, 34, 92),
                "style_name": "Cursive Physician Ink",
            },
            "fine": {
                "stroke_width": 1.8,
                "slant_deg": -3.0,
                "ink_density": 0.05,
                "curvature": 0.30,
                "ink_tone": (30, 32, 38),
                "style_name": "Fine Pen Print",
            },
        }
        cfg = presets.get(preset_name.lower(), {})
        return ReferenceStyleProfile(**cfg)
