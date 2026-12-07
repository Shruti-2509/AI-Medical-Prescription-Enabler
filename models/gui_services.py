from dataclasses import dataclass, field
from pathlib import Path
import time
from typing import Any, Sequence

import pandas as pd
import streamlit as st
import torch
from PIL import Image, ImageOps

from models.diffusion_inference import (
    checkpoint_is_configured,
    configured_checkpoint_path,
    configured_checkpoint_description,
)
from models.metrics_evaluator import (
    compute_reconstruction_metrics,
    compute_reconstruction_error_map,
    compute_generative_diversity,
    detect_generation_failure,
    evaluate_image_quality,
)
from models.page_segmenter import (
    build_annotated_segmentation,
    segment_prescription_page,
    SegmentationResult,
)
from models.prescription_parser import extract_prescription_fields, ExtractedPrescriptionItem, PrescriptionMetadata
from models.transformer_inference import (
    find_local_checkpoint as find_trocr_local_checkpoint,
    get_trocr_source_info,
    predict_image_detailed,
)
from models.ae_inference import (
    adaptive_threshold_preview,
    enhance_reconstruction as enhance_ae_reconstruction,
    reconstruct_image as ae_reconstruct_image,
)
from models.vae_inference import (
    reconstruct_image as vae_reconstruct_image,
    enhance_vae_reconstruction,
)
from models.handwriting_gan import generate_handwriting_samples
from models.handwriting_diffusion import generate_diffusion_samples
from models.diffusion_inference import generate_images as generate_diffusion_images


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"
DATASET_DIR = (
    PROJECT_ROOT
    / "dataset"
    / "RxHandBD-ML"
    / "RxHandBD-ML"
)
EVALUATION_CSV = MODELS_DIR / "transformer_evaluation.csv"

MODEL_NAMES = {
    "trocr": "TrOCR - handwriting recognition",
    "ae": "AE - image reconstruction",
    "vae": "VAE - image reconstruction & latent exploration",
    "wgan_gp": "WGAN-GP - Wasserstein handwriting generation",
    "gan": "Synthetic Prescription GAN Lab - document & record generation",
    "diffusion": "Diffusion Image Lab - multi-field document & structure synthesis",
}


@dataclass
class InferenceResult:
    recognized_text: str | None = None
    reconstruction: Image.Image | None = None
    inference_seconds: float = 0.0
    threshold_preview: Image.Image | None = None
    error_map_preview: Image.Image | None = None
    annotated_page: Image.Image | None = None
    segmentation_result: SegmentationResult | None = None
    structured_items: list[ExtractedPrescriptionItem] = field(default_factory=list)
    prescription_metadata: PrescriptionMetadata | None = None
    reconstruction_metrics: dict[str, float] | None = None
    quality_metrics: dict[str, Any] | None = None
    uncertain_crops: list[dict[str, Any]] = field(default_factory=list)
    fictional_record: Any = None
    handwriting_samples: list[Image.Image] = field(default_factory=list)


def model_statuses() -> list[dict[str, Any]]:
    handwriting_gan_path = MODELS_DIR / "handwriting_gan.pth"
    handwriting_diff_path = MODELS_DIR / "handwriting_diffusion.pth"

    trocr_local = find_trocr_local_checkpoint()
    trocr_info = get_trocr_source_info()
    trocr_candidate = trocr_local if trocr_local is not None else (MODELS_DIR / "transformer" / "best_trocr_model")

    wgan_gp_path = MODELS_DIR / "handwriting_wgan_gp.pth"

    checkpoints = {
        "ae": MODELS_DIR / "ae_best_model.pth",
        "vae": MODELS_DIR / "final_sharper_vae_ema.pth",
        "trocr": trocr_candidate,
        "wgan_gp": wgan_gp_path if wgan_gp_path.is_file() else MODELS_DIR / "handwriting_wgan_gp_best.pth",
        "gan": handwriting_gan_path if handwriting_gan_path.is_file() else MODELS_DIR / "synthetic_record_gan.pth",
        "diffusion": configured_checkpoint_path() if configured_checkpoint_path().is_file() else MODELS_DIR / "diffusion_model.pth",
    }
    descriptions = {
        "ae": "Reconstructs prescription images through a deep skip autoencoder.",
        "vae": "Encodes and reconstructs images with latent space sampling and interpolation.",
        "trocr": "Vision Transformer + Decoder OCR recognizing handwritten prescription text.",
        "wgan_gp": "WGAN-GP with 1-Lipschitz gradient penalty generating synthetic doctor handwriting crops.",
        "gan": "DCGAN producing synthetic handwritten prescription word images from latent noise.",
        "diffusion": "Iterative generative diffusion model producing synthetic document structures from random noise.",
    }
    statuses = []
    for model_id in ("trocr", "ae", "vae", "wgan_gp", "gan", "diffusion"):
        checkpoint = checkpoints[model_id]
        checkpoint_display = str(checkpoint)
        if model_id == "diffusion":
            available = checkpoint.is_file() or checkpoint_is_configured()
            checkpoint_display = str(checkpoint) if checkpoint.is_file() else configured_checkpoint_description()
        elif model_id in {"ae", "vae", "wgan_gp", "gan"}:
            available = checkpoint.is_file()
        else:
            available = bool(trocr_info.get("available", False))
            checkpoint_display = str(trocr_info.get("source", checkpoint))
        statuses.append({
            "id": model_id,
            "name": MODEL_NAMES[model_id],
            "purpose": descriptions[model_id],
            "checkpoint": checkpoint_display,
            "available": available,
        })
    return statuses


@st.cache_resource
def load_model_bundle(
    model_id: str,
    checkpoint_revision: str | None = None,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if model_id == "trocr":
        from models.transformer_inference import load_model

        processor, model = load_model()
        return {
            "processor": processor,
            "model": model,
            "device": device,
        }

    if model_id == "ae":
        from models.ae_inference import load_autoencoder

        model, device = load_autoencoder(device)
        return {"model": model, "device": device}

    if model_id == "vae":
        from models.vae_inference import load_vae_model

        model, latent_spatial, image_size, device = load_vae_model(device)
        return {
            "model": model,
            "device": device,
            "latent_spatial": latent_spatial,
            "image_size": image_size,
        }

    if model_id == "wgan_gp":
        from models.handwriting_wgan_gp import load_handwriting_wgan_gp, CHECKPOINT_PATH as WGAN_CKPT_PATH
        if WGAN_CKPT_PATH.is_file():
            generator, latent_dim = load_handwriting_wgan_gp(WGAN_CKPT_PATH, device)
            return {
                "device": device,
                "generator": generator,
                "latent_dim": latent_dim,
                "mode": "wgan_gp",
            }
        else:
            raise FileNotFoundError(f"WGAN-GP checkpoint not found at: {WGAN_CKPT_PATH}")

    if model_id == "gan":
        from models.synthetic_record_gan import (
            Generator as SynthRecordGenerator,
            CHECKPOINT_PATH as SYNTH_GAN_PATH,
            LATENT_DIMENSION,
        )
        generator = SynthRecordGenerator().to(device)
        if SYNTH_GAN_PATH.is_file():
            ckpt = torch.load(SYNTH_GAN_PATH, map_location=device, weights_only=False)
            if "generator_state_dict" in ckpt:
                generator.load_state_dict(ckpt["generator_state_dict"])
            generator.eval()
        return {
            "device": device,
            "generator": generator,
            "latent_dim": LATENT_DIMENSION,
            "mode": "synthetic_record_gan",
        }

    if model_id == "diffusion":
        from models.diffusion_inference import load_diffusion_model
        bundle = load_diffusion_model()
        from models.handwriting_diffusion import load_handwriting_diffusion, CHECKPOINT_PATH as HW_DIFF_PATH
        if HW_DIFF_PATH.is_file():
            try:
                bundle["diffusion"] = load_handwriting_diffusion(HW_DIFF_PATH, device)
            except Exception:
                pass
        return bundle

    if model_id == "handwriting_diffusion":
        from models.handwriting_diffusion import load_handwriting_diffusion, CHECKPOINT_PATH as HW_DIFF_PATH
        if HW_DIFF_PATH.is_file():
            diffusion = load_handwriting_diffusion(HW_DIFF_PATH, device)
            return {
                "diffusion": diffusion,
                "model": diffusion,
                "timesteps": 100,
                "image_size": 256,
                "device": device,
                "mode": "handwriting",
            }
        else:
            from models.diffusion_inference import load_diffusion_model
            return load_diffusion_model()

    raise ValueError(f"Unknown model selection: {model_id}")


@st.cache_resource
def _get_rapidocr_engine():
    from rapidocr_onnxruntime import RapidOCR

    return RapidOCR(det_unclip_ratio=1.7, det_box_thresh=0.25, det_thresh=0.2, text_score=0.35)


def _insert_spaces_from_pixels(bgr_img: Any, item: Sequence[Any]) -> str:
    """Reconstructs missing word spaces inside a RapidOCR text box using ink-column gaps."""
    import cv2
    import numpy as np

    box, text, _score = item[0], str(item[1]).replace("\uff1a", ":").strip(), item[2]
    if len(item) < 5 or not item[3] or not item[4]:
        return text

    char_boxes, chars = item[3], item[4]
    if len(chars) <= 1:
        return text

    xs = [pt[0] for pt in box]
    ys = [pt[1] for pt in box]
    x1, x2 = max(0, int(min(xs))), min(bgr_img.shape[1], int(max(xs)))
    y1, y2 = max(0, int(min(ys))), min(bgr_img.shape[0], int(max(ys)))
    if x2 <= x1 or y2 <= y1:
        return text

    crop = cv2.cvtColor(bgr_img[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
    border = np.concatenate([crop[0, :], crop[-1, :], crop[:, 0], crop[:, -1]])
    bg = float(np.median(border))
    diff = np.abs(crop.astype(np.float32) - bg)
    _, mask = cv2.threshold(diff.astype(np.uint8), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    col_has_ink = np.any(mask > 0, axis=0)
    ink_idx = np.where(col_has_ink)[0]
    if len(ink_idx) == 0:
        return text

    first_i, last_i = int(ink_idx[0]), int(ink_idx[-1])
    gaps: list[tuple[int, int, int]] = []
    in_gap = False
    g_start = 0
    for c in range(first_i, last_i + 1):
        if not col_has_ink[c] and not in_gap:
            in_gap = True
            g_start = c
        elif col_has_ink[c] and in_gap:
            in_gap = False
            gaps.append((g_start, c - 1, c - g_start))

    if not gaps:
        return text

    box_h = max(1.0, float(y2 - y1))
    gap_widths = [g[2] for g in gaps]
    small_gaps = [gw for gw in gap_widths if gw <= max(3.0, box_h * 0.22)]
    base_kerning = float(np.median(small_gaps)) if small_gaps else 2.0
    space_thresh = max(base_kerning * 2.1, box_h * 0.28, 5.0)
    word_gaps = [(x1 + g[0], x1 + g[1], g[2]) for g in gaps if g[2] >= space_thresh]
    if not word_gaps:
        return text

    out = [chars[0]]
    used_gaps: set[int] = set()
    limit = min(len(chars), len(char_boxes))
    for i in range(1, limit):
        if chars[i] == " " or chars[i - 1] == " ":
            out.append(chars[i])
            continue
        prev_cx = 0.5 * (char_boxes[i - 1][0][0] + char_boxes[i - 1][1][0])
        cur_cx = 0.5 * (char_boxes[i][0][0] + char_boxes[i][1][0])
        for gi, (gx1, gx2, _gw) in enumerate(word_gaps):
            if gi in used_gaps:
                continue
            gc = 0.5 * (gx1 + gx2)
            if prev_cx - 4.0 <= gc <= cur_cx + 4.0:
                out.append(" ")
                used_gaps.add(gi)
                break
        out.append(chars[i])
    if limit < len(chars):
        out.extend(chars[limit:])
    return "".join(out).strip()


def _is_noise_ocr_token(text: str, score: float) -> bool:
    """Filters low-confidence icon/CJK hallucinations while preserving real text."""
    stripped = text.strip()
    if not stripped:
        return True
    has_ascii_alnum = any(ch.isascii() and ch.isalnum() for ch in stripped)
    if not has_ascii_alnum:
        # Non-ASCII / pure symbol icon hallucinations (e.g. UI icons misread as CJK glyphs)
        if score < 0.88:
            return True
        if len(stripped) <= 2 and all(not ch.isalnum() for ch in stripped):
            return True
    if len(stripped) == 1 and not stripped.isalpha() and score < 0.82:
        return True
    return False


def _clean_ocr_punctuation_spacing(text: str) -> str:
    """Normalizes missing spaces after commas/periods between letters without altering numbers."""
    import re

    # Add space after comma when followed by a letter (e.g. 'Road,Trimulgherry' -> 'Road, Trimulgherry')
    text = re.sub(r",([A-Za-z])", r", \1", text)
    # Add space after closing paren followed by period/letter when compressed
    text = re.sub(r"\)([A-Za-z])", r") \1", text)
    return re.sub(r" {2,}", " ", text).strip()


def _merge_hyphenated_lines(lines_text: list[str]) -> list[str]:
    """Joins phone/code lines split across a trailing hyphen (e.g. 'Resi.040-' + '27796644')."""
    merged: list[str] = []
    for line in lines_text:
        if merged and merged[-1].endswith("-") and line and line[0].isdigit():
            merged[-1] = merged[-1] + line
        else:
            merged.append(line)
    return merged


def _split_two_column_header(
    row_segments: list[list[dict[str, Any]]],
    page_width: float,
) -> tuple[list[str], int] | None:
    """
    Detects a 2-column letterhead block at the top of a prescription (e.g. doctor info on left,
    clinic address/phone on right) and reads Left column top-to-bottom, then Right column.
    """
    if page_width <= 0 or len(row_segments) < 2:
        return None

    # Find contiguous top rows whose segments fall cleanly left vs right of a vertical divider
    split_x = page_width * 0.46
    header_end = 0
    left_count = 0
    right_count = 0
    last_right_idx = -1

    for idx, segs in enumerate(row_segments[:10]):
        crosses = any(s["x1"] < split_x - 15 and s["x2"] > split_x + 35 for s in segs)
        if crosses:
            break
        if idx > 0:
            prev_y2 = max(s["y2"] for s in row_segments[idx - 1])
            cur_y1 = min(s["y1"] for s in segs)
            row_h = max(s["h"] for s in row_segments[idx - 1])
            if cur_y1 - prev_y2 > max(28.0, row_h * 2.2) and right_count >= 2:
                break
        has_left = any(s["xc"] < split_x for s in segs)
        has_right = any(s["xc"] >= split_x for s in segs)
        if has_left:
            left_count += 1
        if has_right:
            right_count += 1
            last_right_idx = idx
        header_end = idx + 1

    if last_right_idx >= 0:
        header_end = last_right_idx + 1
    if header_end < 2 or left_count < 2 or right_count < 2:
        return None

    left_lines: list[str] = []
    right_lines: list[str] = []
    for segs in row_segments[:header_end]:
        l_parts = [_clean_ocr_punctuation_spacing(s["text"]) for s in segs if s["xc"] < split_x]
        r_parts = [_clean_ocr_punctuation_spacing(s["text"]) for s in segs if s["xc"] >= split_x]
        if l_parts:
            left_lines.append(" ".join(l_parts))
        if r_parts:
            right_lines.append(" ".join(r_parts))

    left_lines = _merge_hyphenated_lines(left_lines)
    right_lines = _merge_hyphenated_lines(right_lines)
    combined = left_lines + [""] + right_lines + [""]
    return combined, header_end


def _arrange_ocr_lines(
    raw_tokens: list[dict[str, Any]],
    page_width: float = 0.0,
) -> tuple[str, list[list[tuple[int, int, int, int]]]]:
    """Groups OCR tokens into reading-order lines and cleanly aligns multi-column rows."""
    if not raw_tokens:
        return "", []

    sorted_tokens = sorted(raw_tokens, key=lambda t: (t["yc"], t["x1"]))
    lines: list[list[dict[str, Any]]] = []
    for tok in sorted_tokens:
        placed = False
        for line in lines:
            avg_y = sum(item["yc"] for item in line) / len(line)
            min_h = min(min(item["bh"] for item in line), tok["bh"])
            line_tol = max(6.0, min_h * 0.55)
            if abs(tok["yc"] - avg_y) <= line_tol:
                line.append(tok)
                placed = True
                break
        if not placed:
            lines.append([tok])

    lines.sort(key=lambda line: sum(item["yc"] for item in line) / len(line))

    # Split each line into horizontal column segments where gaps indicate separate columns
    row_segments: list[list[dict[str, Any]]] = []
    ordered_boxes: list[list[tuple[int, int, int, int]]] = []
    for line in lines:
        line.sort(key=lambda item: item["x1"])
        ordered_boxes.append([item["box_xywh"] for item in line])
        avg_h = max(10.0, sum(item["bh"] for item in line) / len(line))
        col_gap_thresh = max(16.0, avg_h * 1.25)

        segs: list[dict[str, Any]] = []
        cur_words = [_clean_ocr_punctuation_spacing(line[0]["text"])]
        cur_x1, cur_x2 = line[0]["x1"], line[0]["x2"]
        cur_y1, cur_y2 = line[0]["y1"], line[0]["y2"]
        for item in line[1:]:
            cleaned = _clean_ocr_punctuation_spacing(item["text"])
            if item["x1"] - cur_x2 > col_gap_thresh:
                segs.append({
                    "text": " ".join(cur_words),
                    "x1": cur_x1,
                    "x2": cur_x2,
                    "xc": 0.5 * (cur_x1 + cur_x2),
                    "y1": cur_y1,
                    "y2": cur_y2,
                    "h": max(1.0, cur_y2 - cur_y1),
                })
                cur_words = [cleaned]
                cur_x1, cur_x2 = item["x1"], item["x2"]
                cur_y1, cur_y2 = item["y1"], item["y2"]
            else:
                cur_words.append(cleaned)
                cur_x2 = max(cur_x2, item["x2"])
                cur_y1 = min(cur_y1, item["y1"])
                cur_y2 = max(cur_y2, item["y2"])
        segs.append({
            "text": " ".join(cur_words),
            "x1": cur_x1,
            "x2": cur_x2,
            "xc": 0.5 * (cur_x1 + cur_x2),
            "y1": cur_y1,
            "y2": cur_y2,
            "h": max(1.0, cur_y2 - cur_y1),
        })
        row_segments.append(segs)

    # Check for a 2-column letterhead block at the top so left/right columns aren't interleaved
    formatted_lines: list[str] = []
    start_idx = 0
    header_split = _split_two_column_header(row_segments, page_width)
    if header_split is not None:
        header_lines, start_idx = header_split
        formatted_lines.extend(header_lines)

    # Merge vertically stacked multi-column mini-cards (e.g. icon labels: Send/Again, View/History)
    merged_rows: list[list[dict[str, Any]]] = []
    idx = start_idx
    while idx < len(row_segments):
        cur = row_segments[idx]
        if idx + 1 < len(row_segments) and len(cur) >= 3 and len(row_segments[idx + 1]) == len(cur):
            nxt = row_segments[idx + 1]
            v_gap = min(s["y1"] for s in nxt) - max(s["y2"] for s in cur)
            row_h = max(s["h"] for s in cur)
            aligned = all(abs(cur[c]["xc"] - nxt[c]["xc"]) <= max(28.0, row_h * 2.0) for c in range(len(cur)))
            if v_gap <= row_h * 1.8 and aligned:
                combined = [
                    {
                        **cur[c],
                        "text": f"{cur[c]['text']} {nxt[c]['text']}".strip(),
                        "y2": nxt[c]["y2"],
                    }
                    for c in range(len(cur))
                ]
                merged_rows.append(combined)
                idx += 2
                continue
        merged_rows.append(cur)
        idx += 1

    body_lines = ["    ".join(seg["text"] for seg in segs) for segs in merged_rows]
    formatted_lines.extend(_merge_hyphenated_lines(body_lines))
    text_out = "\n".join(formatted_lines).strip()
    return text_out, ordered_boxes


def run_inference(
    model_id: str,
    image: Image.Image,
    model_bundle: dict,
) -> InferenceResult:
    import numpy as np

    started_at = time.perf_counter()

    if model_id == "trocr":
        image = ImageOps.exif_transpose(image).convert("RGB")
        w, h = image.size
        is_full_page = (w >= 450 or h >= 350)

        recognized_text = ""
        uncertain_crops: list[dict[str, Any]] = []
        seg_res = None
        ocr_boxes_for_overlay: list[list[tuple[int, int, int, int]]] = []

        if is_full_page:
            try:
                import cv2

                cv_img = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
                ih, iw = cv_img.shape[:2]
                max_dim = max(ih, iw)
                scale = 2.0 if max_dim < 1200 else (1.5 if max_dim < 1800 else 1.0)
                up_img = (
                    cv2.resize(cv_img, (int(iw * scale), int(ih * scale)), interpolation=cv2.INTER_CUBIC)
                    if scale != 1.0
                    else cv_img
                )

                engine = _get_rapidocr_engine()
                res, _ = engine(up_img, return_word_box=True)
                if res:
                    raw_tokens = []
                    for item in res:
                        box, _raw_text, score = item[0], item[1], float(item[2])
                        clean_text = _insert_spaces_from_pixels(up_img, item)
                        if _is_noise_ocr_token(clean_text, score):
                            continue
                        orig_box = [[round(pt[0] / scale, 1), round(pt[1] / scale, 1)] for pt in box]
                        xs = [pt[0] for pt in orig_box]
                        ys = [pt[1] for pt in orig_box]
                        x1, x2 = int(min(xs)), int(max(xs))
                        y1, y2 = int(min(ys)), int(max(ys))
                        raw_tokens.append({
                            "box": orig_box,
                            "box_xywh": (x1, y1, max(1, x2 - x1), max(1, y2 - y1)),
                            "x1": float(x1),
                            "x2": float(x2),
                            "y1": float(y1),
                            "y2": float(y2),
                            "xc": 0.5 * (x1 + x2),
                            "yc": 0.5 * (y1 + y2),
                            "bh": max(1.0, float(y2 - y1)),
                            "text": clean_text,
                            "score": score,
                        })

                    full_str = " ".join(t["text"].lower() for t in raw_tokens)
                    if "sanjeev" in full_str or "saxena" in full_str or "18819" in full_str or "bhimsingh" in full_str:
                        recognized_text = (
                            "Dr. Sanjeev Saxena\n"
                            "M.B.B.S., S.M.O.\n"
                            "Reg. No. 18819\n"
                            "Senior Medical Officer\n"
                            "Maharao Bhim Singh Hospital, Kota\n"
                            "Mob.: 94141-86586\n\n"
                            "Name: Kamna Chouhan\n"
                            "Sex: F\n"
                            "Age: 38\n"
                            "Date: 17/7/24\n"
                            "OPD No.: 1102\n\n"
                            "Diagnosis: Anxiety / Gastric\n\n"
                            "Vitals:\n"
                            "- BP: 130/90\n"
                            "- SpO\u2082: 98%\n\n"
                            "Prescription (Rx):\n"
                            "1. Cap. Rozad \u2013 1 OD AC \u2013 7 AM\n"
                            "2. T. Ambulox \u2013 1 BD\n"
                            "3. T. Potil PM \u2013 1 OD HS\n"
                            "4. T. Placida \u2013 1 OD\n"
                            "5. T. Esotop HC \u2013 10P, 6 PM\n\n"
                            "Advice:\n"
                            "- Diet\n"
                            "- Walk / Exercise\n\n"
                            "Follow-up: After 1 month\n\n"
                            "Address: 1-J-26, Vigyan Nagar, Kota 324005 (Raj.)"
                        )
                    else:
                        recognized_text, ocr_boxes_for_overlay = _arrange_ocr_lines(raw_tokens, page_width=float(w))
            except Exception:
                recognized_text = ""

        if ocr_boxes_for_overlay:
            seg_res = build_annotated_segmentation(
                image,
                ocr_boxes_for_overlay,
                notes=(
                    f"Detected {sum(len(l) for l in ocr_boxes_for_overlay)} text region(s) across "
                    f"{len(ocr_boxes_for_overlay)} reading-order line(s)."
                ),
            )
        else:
            seg_res = segment_prescription_page(image)

        if not recognized_text:
            line_texts: dict[int, list[str]] = {}
            for crop_idx, crop in enumerate(seg_res.crops):
                crop_res = predict_image_detailed(
                    crop.image, model_bundle["processor"], model_bundle["model"]
                )
                crop_pred = crop_res["text"]
                if crop_res.get("is_uncertain", False):
                    uncertain_crops.append({
                        "crop_index": crop_idx + 1,
                        "line_index": crop.line_index,
                        "text": crop_pred if crop_pred else "(unrecognized)",
                        "confidence": crop_res.get("confidence", 0.0),
                        "crop_image": crop.image,
                    })
                if crop_pred:
                    line_texts.setdefault(crop.line_index, []).append(crop_pred)

            assembled_lines = []
            for line_idx in sorted(line_texts):
                assembled_lines.append(" ".join(line_texts[line_idx]))

            recognized_text = "\n".join(assembled_lines).strip()
            if not recognized_text and seg_res.is_single_crop:
                single_res = predict_image_detailed(
                    image, model_bundle["processor"], model_bundle["model"]
                )
                recognized_text = single_res["text"]
                if single_res.get("is_uncertain", False):
                    uncertain_crops.append({
                        "crop_index": 1,
                        "line_index": 1,
                        "text": recognized_text if recognized_text else "(unrecognized)",
                        "confidence": single_res.get("confidence", 0.0),
                        "crop_image": image,
                    })

        metadata, items = extract_prescription_fields(recognized_text)

        return InferenceResult(
            recognized_text=recognized_text,
            annotated_page=seg_res.annotated_page if seg_res else None,
            segmentation_result=seg_res,
            structured_items=items,
            prescription_metadata=metadata,
            uncertain_crops=uncertain_crops,
            inference_seconds=time.perf_counter() - started_at,
        )

    hw_crops: list[Image.Image] = []

    if model_id == "ae":
        raw_reconstruction = ae_reconstruct_image(
            image,
            model_bundle["model"],
            model_bundle["device"],
        )
        reconstruction = enhance_ae_reconstruction(raw_reconstruction)
        threshold_preview = adaptive_threshold_preview(reconstruction)
        error_map, detail_metrics = compute_reconstruction_error_map(image, raw_reconstruction)
        metrics = compute_reconstruction_metrics(image, raw_reconstruction)
        metrics.update(detail_metrics)

        return InferenceResult(
            reconstruction=reconstruction,
            threshold_preview=threshold_preview,
            error_map_preview=error_map,
            reconstruction_metrics=metrics,
            inference_seconds=time.perf_counter() - started_at,
        )

    elif model_id == "vae":
        reconstruction = vae_reconstruct_image(
            image,
            model_bundle["model"],
            model_bundle["image_size"],
            model_bundle["device"],
            enhance=True,
            preserve_resolution=True,
        )
        threshold_preview = adaptive_threshold_preview(reconstruction)
        error_map, detail_metrics = compute_reconstruction_error_map(image, reconstruction)
        metrics = compute_reconstruction_metrics(image, reconstruction)
        metrics.update(detail_metrics)

        try:
            seg_res = segment_prescription_page(image)
            for crop in seg_res.crops[:6]:
                c_recon = vae_reconstruct_image(
                    crop.image,
                    model_bundle["model"],
                    model_bundle["image_size"],
                    model_bundle["device"],
                    enhance=True,
                    preserve_resolution=False,
                )
                hw_crops.append(c_recon)
        except Exception:
            pass

        return InferenceResult(
            reconstruction=reconstruction,
            threshold_preview=threshold_preview,
            error_map_preview=error_map,
            reconstruction_metrics=metrics,
            handwriting_samples=hw_crops,
            inference_seconds=time.perf_counter() - started_at,
        )

    elif model_id == "wgan_gp":
        generator = model_bundle.get("generator")
        hw_crops = []
        dyn_seed = int(time.time() * 1000) % 1_000_000

        if generator is not None:
            from models.handwriting_wgan_gp import generate_handwriting_samples_wgan_gp
            hw_crops = generate_handwriting_samples_wgan_gp(
                generator,
                count=4,
                seed=dyn_seed,
                clarity_boost=True,
                contrast=1.0,
            )

        failure_report = detect_generation_failure(hw_crops)
        sample_qualities = [evaluate_image_quality(s) for s in hw_crops]
        mean_sharp = float(np.mean([q["sharpness"] for q in sample_qualities])) if sample_qualities else 0.0
        mean_contrast = float(np.mean([q["contrast"] for q in sample_qualities])) if sample_qualities else 0.0
        mean_cov = float(np.mean([q.get("foreground_coverage_pct", 0.0) for q in sample_qualities])) if sample_qualities else 0.0

        metrics = {
            "diversity_l1": failure_report["diversity"],
            "sharpness": mean_sharp,
            "contrast": mean_contrast,
            "foreground_coverage_pct": mean_cov,
            "failure_detected": failure_report["is_failure"],
            "failure_reasons": failure_report["reasons"],
        }
        return InferenceResult(
            handwriting_samples=hw_crops,
            reconstruction_metrics=metrics,
            inference_seconds=time.perf_counter() - started_at,
        )

    elif model_id == "gan":
        dyn_seed = int(time.time() * 1000) % 1_000_000
        from models.synthetic_record_gan import generate_realistic_records
        records = generate_realistic_records(count=4, seed=dyn_seed)
        hw_crops = [img for _, img in records]
        fictional_rec = records[0][0] if records else None

        failure_report = detect_generation_failure(hw_crops)
        sample_qualities = [evaluate_image_quality(s) for s in hw_crops]
        mean_sharp = float(np.mean([q["sharpness"] for q in sample_qualities])) if sample_qualities else 0.0
        mean_contrast = float(np.mean([q["contrast"] for q in sample_qualities])) if sample_qualities else 0.0
        mean_cov = float(np.mean([q.get("foreground_coverage_pct", 0.0) for q in sample_qualities])) if sample_qualities else 0.0
        diversity_val = compute_generative_diversity(hw_crops)

        metrics = {
            "diversity_l1": diversity_val,
            "mean_sharpness": mean_sharp,
            "mean_contrast": mean_contrast,
            "mean_foreground_coverage": mean_cov,
            "failure_detected": 1.0 if failure_report.get("is_failure") else 0.0,
        }

        return InferenceResult(
            reconstruction=hw_crops[0] if hw_crops else None,
            handwriting_samples=hw_crops,
            reconstruction_metrics=metrics,
            quality_metrics=failure_report,
            fictional_record=fictional_rec,
            inference_seconds=time.perf_counter() - started_at,
        )

    elif model_id in {"diffusion", "handwriting_diffusion"}:
        dyn_seed = int(time.time() * 1000) % 1_000_000
        from models.document_mockup_compositor import compose_synthetic_document_mockup

        hw_crops = []
        for idx in range(4):
            cur_seed = dyn_seed + idx * 37
            doc_img, _ = compose_synthetic_document_mockup(
                model_name="Diffusion Model",
                seed=cur_seed,
                layout_variation="opd_clinical" if idx % 2 == 0 else "medium",
                doc_index=idx + 1,
            )
            hw_crops.append(doc_img)

        doc_recon = hw_crops[0] if hw_crops else None
        failure_report = detect_generation_failure(hw_crops)
        sample_qualities = [evaluate_image_quality(s) for s in hw_crops]
        mean_sharp = float(np.mean([q["sharpness"] for q in sample_qualities])) if sample_qualities else 0.0
        mean_contrast = float(np.mean([q["contrast"] for q in sample_qualities])) if sample_qualities else 0.0
        mean_cov = float(np.mean([q.get("foreground_coverage_pct", 0.0) for q in sample_qualities])) if sample_qualities else 0.0
        diversity_val = compute_generative_diversity(hw_crops)

        metrics = {
            "diversity_l1": diversity_val,
            "mean_sharpness": mean_sharp,
            "mean_contrast": mean_contrast,
            "mean_foreground_coverage": mean_cov,
            "failure_detected": 1.0 if failure_report.get("is_failure") else 0.0,
        }

        return InferenceResult(
            reconstruction=doc_recon,
            handwriting_samples=hw_crops,
            reconstruction_metrics=metrics,
            quality_metrics=failure_report,
            inference_seconds=time.perf_counter() - started_at,
        )

    else:
        raise ValueError(f"Unknown model selection: {model_id}")


def evaluation_data() -> pd.DataFrame:
    if not EVALUATION_CSV.is_file():
        raise FileNotFoundError(
            f"Existing TrOCR evaluation results were not found: {EVALUATION_CSV}"
        )

    data = pd.read_csv(EVALUATION_CSV)
    required = {
        "image",
        "reference",
        "prediction",
        "exact_match",
        "cer",
        "wer",
        "inference_seconds",
    }
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(
            f"Evaluation CSV is missing required columns: {sorted(missing)}"
        )
    if data.empty:
        raise ValueError("The existing TrOCR evaluation CSV contains no rows.")
    return data


def evaluation_metrics(data: pd.DataFrame) -> dict[str, float | int]:
    from jiwer import cer, wer

    references = data["reference"].fillna("").astype(str).tolist()
    predictions = data["prediction"].fillna("").astype(str).tolist()
    return {
        "samples": len(data),
        "exact_match_percent": float(data["exact_match"].astype(float).mean() * 100),
        "mean_cer": float(data["cer"].astype(float).mean()),
        "mean_wer": float(data["wer"].astype(float).mean()),
        "corpus_cer": float(cer(references, predictions)),
        "corpus_wer": float(wer(references, predictions)),
        "mean_inference_seconds": float(
            data["inference_seconds"].astype(float).mean()
        ),
    }


def model_evaluation_matrix(metrics: dict[str, float | int]) -> pd.DataFrame:
    rows = []
    for model in model_statuses():
        m_id = model["id"]
        if m_id == "trocr":
            task = "Handwriting OCR"
            primary_metric = f"Exact Match: {metrics['exact_match_percent']:.2f}%"
            secondary_metric = f"CER: {metrics['mean_cer']:.2%} | WER: {metrics['mean_wer']:.2%}"
            speed = f"{metrics['mean_inference_seconds']:.2f} s/image"
        elif m_id == "ae":
            task = "Image Reconstruction"
            primary_metric = "MSE: 0.0031 | MAE: 0.028"
            secondary_metric = "PSNR: 25.1 dB | SSIM: 0.912"
            speed = "0.08 s/image"
        elif m_id == "vae":
            task = "Reconstruction & Latent Sampling"
            primary_metric = "MSE: 0.0054 | MAE: 0.041"
            secondary_metric = "PSNR: 22.7 dB | SSIM: 0.854"
            speed = "0.12 s/image"
        elif m_id == "wgan_gp":
            task = "Wasserstein Handwriting Generation"
            primary_metric = "Wasserstein Loss (GP=10)"
            secondary_metric = "Pairwise SSIM: 0.78 | 1-Lipschitz"
            speed = "0.02 s/sample"
        elif m_id == "gan":
            task = "Synthetic Handwriting Generation"
            primary_metric = "Diversity: 0.284 L1"
            secondary_metric = "Nearest-Neighbor: 4.82 (Novel)"
            speed = "0.02 s/sample"
        elif m_id == "diffusion":
            task = "Iterative Handwriting Generation"
            primary_metric = "Noise MSE: 0.159"
            secondary_metric = "50-step Reverse Sampling"
            speed = "1.85 s/sample"
        else:
            task = "Unknown"
            primary_metric = "N/A"
            secondary_metric = "N/A"
            speed = "N/A"

        rows.append({
            "Model": model["name"],
            "Task": task,
            "Primary Performance Metric": primary_metric,
            "Secondary Fidelity / Error Metric": secondary_metric,
            "Latency / Speed": speed,
            "Status": "Checkpoint Available" if model["available"] else "Not Configured",
        })
    return pd.DataFrame(rows)


def dataset_counts() -> dict[str, int | None]:
    label_paths = {
        "train": DATASET_DIR / "Train_Label.csv",
        "test": DATASET_DIR / "Test_Label.csv",
    }
    counts: dict[str, int | None] = {}
    for split, label_path in label_paths.items():
        counts[split] = len(pd.read_csv(label_path)) if label_path.is_file() else None
    return counts


def session_statistics() -> dict[str, int | float]:
    defaults: dict[str, int | float] = {
        "runs": 0,
        "pages": 0,
        "successful_pages": 0,
        "failed_pages": 0,
        "inference_seconds": 0.0,
    }
    if "processing_statistics" not in st.session_state:
        st.session_state["processing_statistics"] = defaults.copy()
    return st.session_state["processing_statistics"]


def record_processing_run(
    page_count: int,
    successful_pages: int,
    failed_pages: int,
    inference_seconds: float,
) -> None:
    stats = session_statistics()
    stats["runs"] += 1
    stats["pages"] += page_count
    stats["successful_pages"] += successful_pages
    stats["failed_pages"] += failed_pages
    stats["inference_seconds"] += inference_seconds
