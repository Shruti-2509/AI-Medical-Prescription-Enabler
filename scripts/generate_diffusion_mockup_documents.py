"""
Script: generate_diffusion_mockup_documents.py
Executes Phase 5:
- Synthesizes 4 distinct fictional medical prescription document mockups.
- Integrates the trained DDPM handwriting diffusion crops into each document.
- Varies document layouts (OPD, Academic Clinic, Ruled Hospital, Comparative Specimen).
- Varies paper texture, ink shades, and handwriting styles.
- Enforces Zero-PHI and non-actionable placeholder data.
- Permanently stamps 'SYNTHETIC — NOT A VALID PRESCRIPTION'.
- Exports individual high-resolution PNGs, a multi-page PDF, and a 2x2 overview.
"""

from pathlib import Path
import random
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from PIL import Image, ImageDraw, ImageFont

from models.document_mockup_compositor import compose_synthetic_document_mockup
from models.reference_document_analyzer import ReferenceProfile

DOC_OUT_DIR = PROJECT_ROOT / "generated_images" / "diffusion_documents"
DOC_OUT_DIR.mkdir(parents=True, exist_ok=True)
ARTIFACT_DIR = DOC_OUT_DIR

print("Generating 4 complete fictional prescription document mockups with Diffusion handwriting...")

document_configs = [
    {
        "id": "specimen_01_opd_diffusion",
        "title": "Specimen 1: Bilingual OPD Clinical Consultation Slip",
        "layout": "opd_clinical",
        "seed": 101,
        "ink_color": (20, 30, 85),  # Deep Navy Ink
        "paper_color": (253, 252, 248),  # Warm Cream
    },
    {
        "id": "specimen_02_academic_clinic_diffusion",
        "title": "Specimen 2: Academic Outpatient Consultation Record",
        "layout": "medium",
        "seed": 202,
        "ink_color": (25, 25, 35),  # Classic Carbon Black Ink
        "paper_color": (255, 255, 255),  # Crisp White Paper
    },
    {
        "id": "specimen_03_ruled_hospital_diffusion",
        "title": "Specimen 3: Hospital Inpatient Observation Chart",
        "layout": "ruled",
        "seed": 303,
        "ink_color": (15, 65, 75),  # Dark Teal Clinical Ink
        "paper_color": (251, 250, 244),  # Vintage Hospital Pad
    },
    {
        "id": "specimen_04_comparative_medical_diffusion",
        "title": "Specimen 4: Comparative Medical Prescription Specimen",
        "layout": "high",
        "seed": 404,
        "ink_color": (80, 20, 35),  # Burgundy / Sepia Tone
        "paper_color": (252, 253, 254),  # Soft Cool Slate White
    },
]

generated_docs: list[Image.Image] = []
metadata_list: list[dict] = []

for idx, cfg in enumerate(document_configs, start=1):
    t_start = time.time()
    profile = ReferenceProfile()
    profile.ink_color = cfg["ink_color"]
    profile.paper_color = cfg["paper_color"]
    
    doc_img, meta = compose_synthetic_document_mockup(
        reference_profile=profile,
        model_name="Diffusion Model",
        seed=cfg["seed"],
        layout_variation=cfg["layout"],
        custom_ink_color=cfg["ink_color"],
        custom_paper_color=cfg["paper_color"],
        doc_index=idx,
    )
    
    # Save individual document image
    save_path = DOC_OUT_DIR / f"{cfg['id']}.png"
    doc_img.save(save_path)
    if ARTIFACT_DIR.is_dir():
        doc_img.save(ARTIFACT_DIR / f"{cfg['id']}.png")
    
    generated_docs.append(doc_img)
    metadata_list.append(meta)
    print(f"Generated {cfg['title']} ({doc_img.width}x{doc_img.height}) in {time.time() - t_start:.2f}s")

# -------------------------------------------------------------
# Save Multi-page PDF
# -------------------------------------------------------------
pdf_path = DOC_OUT_DIR / "diffusion_fictional_prescriptions_multipage.pdf"
rgb_docs = [img.convert("RGB") for img in generated_docs]
rgb_docs[0].save(
    pdf_path,
    save_all=True,
    append_images=rgb_docs[1:],
    resolution=150.0,
)
if ARTIFACT_DIR.is_dir():
    rgb_docs[0].save(
        ARTIFACT_DIR / "diffusion_fictional_prescriptions_multipage.pdf",
        save_all=True,
        append_images=rgb_docs[1:],
        resolution=150.0,
    )
print(f"Exported multi-page PDF to {pdf_path}")

# -------------------------------------------------------------
# Create 2x2 Overview Grid of the 4 Documents
# -------------------------------------------------------------
thumb_w, thumb_h = 384, 512
overview_img = Image.new("RGB", (thumb_w * 2 + 30, thumb_h * 2 + 90), color=(245, 247, 250))
d_ov = ImageDraw.Draw(overview_img)

# Header
d_ov.rectangle((0, 0, thumb_w * 2 + 30, 60), fill=(22, 125, 120))
try:
    f_title = ImageFont.truetype("arialbd.ttf", 18)
    f_sub = ImageFont.truetype("arial.ttf", 11)
except Exception:
    f_title = ImageFont.load_default()
    f_sub = ImageFont.load_default()

d_ov.text(((thumb_w * 2 + 30) // 2, 20), "AI PRESCRIPTION ANALYZER — 4 SYNTHETIC PRESCRIPTION SPECIMENS", fill=(255, 255, 255), font=f_title, anchor="mm")
d_ov.text(((thumb_w * 2 + 30) // 2, 42), "INTEGRATED DDPM HANDWRITING DIFFUSION • SYNTHETIC — NOT A VALID PRESCRIPTION", fill=(225, 245, 240), font=f_sub, anchor="mm")

positions = [(10, 70), (thumb_w + 20, 70), (10, thumb_h + 80), (thumb_w + 20, thumb_h + 80)]
for idx, (doc, pos) in enumerate(zip(generated_docs, positions)):
    thumb = doc.resize((thumb_w, thumb_h), Image.Resampling.LANCZOS)
    overview_img.paste(thumb, pos)
    d_ov.rectangle((pos[0], pos[1], pos[0] + thumb_w, pos[1] + thumb_h), outline=(190, 200, 210), width=1)

overview_path = DOC_OUT_DIR / "diffusion_fictional_specimens_overview.png"
overview_img.save(overview_path)
if ARTIFACT_DIR.is_dir():
    overview_img.save(ARTIFACT_DIR / "diffusion_fictional_specimens_overview.png")
print(f"Saved 2x2 overview to {overview_path}")
