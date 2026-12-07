"""
Reference Document Analyzer.

Analyzes one or more reference prescription images to extract paper color, ink shade,
ruled lines, aspect ratio, header/footer layout structure, and handwriting style.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image

from models.reference_style_encoder import ReferenceStyleEncoder


@dataclass
class ReferenceProfile:
    paper_color: tuple[int, int, int] = (252, 252, 250)
    ink_color: tuple[int, int, int] = (25, 28, 38)
    ink_density: float = 0.12
    stroke_width: float = 2.4
    has_ruled_lines: bool = False
    ruled_line_spacing: int = 40
    aspect_ratio: float = 1.35
    contrast: float = 65.0
    brightness: float = 242.0
    layout_style: str = "Standard Prescription Form"
    reference_source: str = "Default Archetype"
    noise_texture_level: float = 0.04
    has_dual_header: bool = False
    has_split_columns: bool = True
    has_bottom_footer: bool = True
    header_separator_y: int = 155
    footer_separator_y: int = 975
    handwriting_style: Any | None = None


def _open_rgb(image_input: Image.Image | str | Path) -> Image.Image:
    if isinstance(image_input, Image.Image):
        return image_input.convert("RGB")
    return Image.open(image_input).convert("RGB")


def analyze_reference_document(
    image_input: Image.Image | str | Path,
    source_name: str = "Uploaded Reference",
) -> ReferenceProfile:
    """Extracts a visual and layout ReferenceProfile from a single reference image."""
    img = _open_rgb(image_input)
    width, height = img.size
    rgb_arr = np.asarray(img, dtype=np.uint8)
    gray_arr = np.asarray(img.convert("L"), dtype=np.float32)

    encoder = ReferenceStyleEncoder()
    style_profile = encoder.encode_image(img, source_name=source_name)

    paper_color = style_profile.paper_tint
    ink_color = style_profile.ink_tone
    brightness = float(np.mean(gray_arr))
    contrast = float(np.std(gray_arr))

    # Detect horizontal ruled lines via row-wise dark pixel density
    dark_threshold = max(40.0, brightness - max(25.0, contrast))
    dark_mask = gray_arr < dark_threshold
    ink_density = float(np.mean(dark_mask))

    row_dark = np.mean(dark_mask, axis=1)
    ruled_rows = np.where(row_dark > 0.35)[0]
    has_ruled_lines = len(ruled_rows) >= 4
    ruled_spacing = 40
    if len(ruled_rows) >= 2:
        diffs = np.diff(ruled_rows)
        large_diffs = diffs[diffs > 12]
        if len(large_diffs) > 0:
            ruled_spacing = int(np.clip(np.median(large_diffs), 20, 80))

    # Detect dual/split layout cues from column dark density
    col_dark = np.mean(dark_mask, axis=0)
    mid = width // 2
    left_activity = float(np.mean(col_dark[:mid]))
    right_activity = float(np.mean(col_dark[mid:]))
    has_split_columns = left_activity > 0.015 and right_activity > 0.015
    has_dual_header = bool(np.mean(row_dark[: max(1, height // 5)]) > 0.05)
    has_bottom_footer = bool(np.mean(row_dark[int(height * 0.85) :]) > 0.03)

    aspect_ratio = round(height / max(1, width), 3)
    if has_ruled_lines:
        layout_style = "Ruled Clinical Prescription Sheet"
    elif has_split_columns:
        layout_style = "Dual-Column OPD Clinical Slip"
    else:
        layout_style = "Standard Prescription Slip"

    bright_pixels = gray_arr[gray_arr >= np.percentile(gray_arr, 60)]
    noise_std = float(np.std(bright_pixels)) if bright_pixels.size > 0 else 0.0
    noise_level = round(float(np.clip(noise_std / 255.0, 0.0, 0.08)), 4)

    return ReferenceProfile(
        paper_color=paper_color,
        ink_color=ink_color,
        ink_density=round(max(0.04, ink_density), 4),
        stroke_width=round(float(np.clip(style_profile.stroke_width, 1.5, 4.0)), 2),
        has_ruled_lines=has_ruled_lines,
        ruled_line_spacing=ruled_spacing,
        aspect_ratio=aspect_ratio,
        contrast=round(contrast, 2),
        brightness=round(brightness, 2),
        layout_style=layout_style,
        reference_source=source_name,
        noise_texture_level=noise_level,
        has_dual_header=has_dual_header,
        has_split_columns=has_split_columns,
        has_bottom_footer=has_bottom_footer,
        header_separator_y=int(height * 0.15),
        footer_separator_y=int(height * 0.95),
        handwriting_style=style_profile,
    )


def analyze_multiple_references(
    image_inputs: Sequence[Image.Image | str | Path],
) -> ReferenceProfile:
    """Aggregates visual style metrics across multiple reference images."""
    if not image_inputs:
        return ReferenceProfile()

    profiles = [
        analyze_reference_document(inp, source_name=f"Reference #{idx + 1}")
        for idx, inp in enumerate(image_inputs)
    ]
    if len(profiles) == 1:
        return profiles[0]

    paper_color = tuple(int(round(np.mean([p.paper_color[i] for p in profiles]))) for i in range(3))
    ink_color = tuple(int(round(np.mean([p.ink_color[i] for p in profiles]))) for i in range(3))

    return ReferenceProfile(
        paper_color=paper_color,  # type: ignore[arg-type]
        ink_color=ink_color,  # type: ignore[arg-type]
        ink_density=round(float(np.mean([p.ink_density for p in profiles])), 4),
        stroke_width=round(float(np.mean([p.stroke_width for p in profiles])), 2),
        has_ruled_lines=any(p.has_ruled_lines for p in profiles),
        ruled_line_spacing=int(round(np.mean([p.ruled_line_spacing for p in profiles]))),
        aspect_ratio=round(float(np.mean([p.aspect_ratio for p in profiles])), 3),
        contrast=round(float(np.mean([p.contrast for p in profiles])), 2),
        brightness=round(float(np.mean([p.brightness for p in profiles])), 2),
        layout_style=profiles[0].layout_style,
        reference_source=f"Composite Analysis ({len(profiles)} references)",
        noise_texture_level=round(float(np.mean([p.noise_texture_level for p in profiles])), 4),
        has_dual_header=any(p.has_dual_header for p in profiles),
        has_split_columns=any(p.has_split_columns for p in profiles),
        has_bottom_footer=any(p.has_bottom_footer for p in profiles),
        header_separator_y=int(round(np.mean([p.header_separator_y for p in profiles]))),
        footer_separator_y=int(round(np.mean([p.footer_separator_y for p in profiles]))),
        handwriting_style=profiles[0].handwriting_style,
    )
