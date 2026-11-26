import io
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image

from models.ae_inference import enhance_reconstruction, load_autoencoder, reconstruct_image as ae_reconstruct
from models.gui_services import load_model_bundle, model_statuses
from models.metrics_evaluator import (
    compute_reconstruction_metrics,
    compute_reconstruction_error_map,
)
from models.vae_inference import (
    compute_vae_loss_components,
    interpolate_latent,
    load_vae_model,
    reconstruct_image as vae_reconstruct,
    sample_latent,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = PROJECT_ROOT / "dataset" / "RxHandBD-ML" / "RxHandBD-ML"
TEST_SET_DIR = DATASET_DIR / "Test_Set"

st.markdown(
    """
    <style>
    section[data-testid="stMain"] > div[data-testid="stMainBlockContainer"] {
        max-width: 1440px !important;
        padding-left: 1.25rem;
        padding-right: 1.25rem;
    }
    div[data-testid="stMetricLabel"] > div {
        overflow: visible !important;
        white-space: normal !important;
        word-break: break-word !important;
        line-height: 1.25 !important;
    }
    div[data-testid="stMetricValue"] > div {
        overflow: visible !important;
        white-space: normal !important;
        font-size: 1.3rem !important;
    }
    div[data-testid="stMetric"] {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 8px;
        padding: 10px 14px;
        min-height: 95px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div style="margin-bottom:1.2rem;">
      <div style="font-size:.76rem; text-transform:uppercase; letter-spacing:.12em;
          font-weight:700; color:#167d78;">Module B · Reconstruction &amp; Latent Studio</div>
      <h1 style="margin:.45rem 0 .25rem;">Handwriting Reconstruction &amp; Latent Studio</h1>
      <p style="max-width:850px; margin:0; color:#587579;">
        Explore, reconstruct, and analyze handwritten prescription text images across
        Autoencoder (AE) and Variational Autoencoder (VAE) neural architectures.
      </p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.info(
    "Architecture Clarification: The Transformer model in this repository is TrOCR (Vision Transformer + Decoder) "
    "specifically designed for handwriting OCR (transcription). It is evaluated on the Model Evaluation Dashboard. "
    "Handwriting reconstruction and latent space exploration are performed by the Autoencoder (AE) and Variational Autoencoder (VAE) below."
)

# Select Model Architecture
model_tab_choice = st.radio(
    "Choose Reconstruction Architecture",
    [
        "Autoencoder (AE Reconstruction)",
        "Variational Autoencoder (VAE)",
    ],
    horizontal=True,
)

# -------------------------------------------------------------
# 1. Autoencoder (AE) Studio
# -------------------------------------------------------------
if model_tab_choice == "Autoencoder (AE Reconstruction)":
    st.subheader("Skip-Autoencoder: Full Prescription Image Reconstruction")
    st.markdown(
        "Reconstructs high-resolution handwriting and form structures through a deep encoder-decoder "
        "network with multi-scale skip connections preserving fine ink strokes."
    )

    sample_images = list(TEST_SET_DIR.glob("*.jpg"))[:8] if TEST_SET_DIR.is_dir() else []
    if sample_images:
        chosen_file = st.selectbox("Select Test Image to Reconstruct (AE)", [p.name for p in sample_images], key="ae_select")
        test_img = Image.open(TEST_SET_DIR / chosen_file)
    else:
        test_img = Image.new("RGB", (256, 256), color=(245, 245, 245))

    c1, c2, c3 = st.columns(3)
    c1.image(test_img, caption="Input Test Scan", use_container_width=True)

    if st.button("Run AE Reconstruction", type="primary", use_container_width=True):
        with st.spinner("Executing skip autoencoder forward pass..."):
            ae_bundle = load_model_bundle("ae")
            raw_recon = ae_reconstruct(test_img, ae_bundle["model"], ae_bundle["device"])
            enhanced_recon = enhance_reconstruction(raw_recon)
            metrics = compute_reconstruction_metrics(test_img, raw_recon)
            err_map, d_metrics = compute_reconstruction_error_map(test_img, raw_recon)
            metrics.update(d_metrics)

            c2.image(enhanced_recon, caption="AE Reconstructed Image", use_container_width=True)
            c3.image(err_map, caption="Lost Detail Heatmap (Red = Residual Error)", use_container_width=True)

            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("MSE", f"{metrics['mse']:.4f}")
            m2.metric("PSNR", f"{metrics['psnr_db']:.2f} dB")
            m3.metric("SSIM", f"{metrics['ssim']:.4f}")
            m4.metric("Sharpness Change", f"{metrics.get('sharpness_change_pct', 0.0):+.1f}%")
            m5.metric("Edge Detail Loss", f"{metrics.get('edge_loss_pct', 0.0):.1f}%")

            st.caption(
                "Accuracy Observation: The Skip-Autoencoder preserves fine ink edges and structure through direct encoder-decoder "
                "residual pathways. The error map highlights the minor differences where stroke boundaries were subtly smoothed."
            )

# -------------------------------------------------------------
# 2. Variational Autoencoder (VAE) Studio
# -------------------------------------------------------------
elif model_tab_choice == "Variational Autoencoder (VAE)":
    st.subheader("Variational Autoencoder (VAE): Latent Space Exploration")
    st.markdown(
        "The VAE maps handwriting crops into a smooth, continuous latent Gaussian distribution $\\mathcal{N}(\\mu, \\sigma^2)$, "
        "enabling both faithful image reconstruction and smooth latent space interpolation between distinct prescription styles."
    )

    vae_sub = st.radio("VAE Task Mode", ["Image Reconstruction", "Random Latent Sampling", "Latent Space Linear Interpolation"], horizontal=True)

    if vae_sub == "Image Reconstruction":
        sample_images = list(TEST_SET_DIR.glob("*.jpg"))[:8] if TEST_SET_DIR.is_dir() else []
        if sample_images:
            chosen_file = st.selectbox("Select Test Image to Reconstruct", [p.name for p in sample_images])
            test_img = Image.open(TEST_SET_DIR / chosen_file)
        else:
            test_img = Image.new("RGB", (256, 256), color=(245, 245, 245))

        enable_vae_enhancement = st.checkbox(
            "Apply Adaptive Stroke Sharpening & CLAHE Ink Boost",
            value=True,
            help="Applies bilateral edge-preserving smoothing, CLAHE contrast enhancement, and ink gamma deepening for crisp handwriting.",
            key="vae_enh_toggle",
        )

        c1, c2, c3 = st.columns(3)
        c1.image(test_img, caption="Input Test Handwriting", use_container_width=True)

        if st.button("Run VAE Reconstruction", type="primary", use_container_width=True):
            with st.spinner("Encoding to latent distribution and decoding..."):
                vae_bundle = load_model_bundle("vae")
                reconstructed = vae_reconstruct(
                    test_img,
                    vae_bundle["model"],
                    vae_bundle["image_size"],
                    vae_bundle["device"],
                    enhance=enable_vae_enhancement,
                )
                metrics = compute_reconstruction_metrics(test_img, reconstructed)
                err_map, d_metrics = compute_reconstruction_error_map(test_img, reconstructed)
                metrics.update(d_metrics)
                recon_mse, kl_div = compute_vae_loss_components(test_img, vae_bundle["model"], vae_bundle["image_size"], vae_bundle["device"])

                c2.image(reconstructed, caption="VAE Reconstructed Image", use_container_width=True)
                c3.image(err_map, caption="Lost Detail Heatmap (Red = High Loss)", use_container_width=True)

                m1, m2, m3, m4, m5, m6 = st.columns(6)
                m1.metric("MSE", f"{metrics['mse']:.4f}")
                m2.metric("PSNR", f"{metrics['psnr_db']:.2f} dB")
                m3.metric("SSIM", f"{metrics['ssim']:.4f}")
                m4.metric("Sharpness Change", f"{metrics.get('sharpness_change_pct', 0.0):+.1f}%")
                m5.metric("Edge Loss", f"{metrics.get('edge_loss_pct', 0.0):.1f}%")
                m6.metric("KL Divergence", f"{kl_div:.4f}")

                st.caption(
                    f"Objective breakdown: Reconstruction MSE = {recon_mse:.5f} measures pixel-level fidelity. "
                    f"KL Divergence D_KL = {kl_div:.4f} measures divergence from the standard normal prior N(0, I). "
                    "Accuracy Observation: The VAE bottleneck compresses information into a 32-channel Gaussian prior, "
                    "which naturally induces slight stroke softening compared to uncompressed inputs."
                )

    elif vae_sub == "Random Latent Sampling":
        st.markdown("Samples novel handwriting features directly from the prior $z \\sim \\mathcal{N}(0, I)$.")
        s_count = st.slider("Number of Samples", 1, 8, 4)
        s_seed = st.number_input("Prior Sampling Seed", 0, 999999, 42)
        if st.button("Sample VAE Prior", type="primary", use_container_width=True):
            with st.spinner("Sampling latent space..."):
                vae_bundle = load_model_bundle("vae")
                samples = sample_latent(
                    model=vae_bundle["model"],
                    count=s_count,
                    latent_spatial=vae_bundle["latent_spatial"],
                    seed=int(s_seed),
                    device=vae_bundle["device"],
                )
                cols = st.columns(len(samples))
                for i, img in enumerate(samples):
                    cols[i].image(img, caption=f"Prior Sample #{i+1}", use_container_width=True)
                    buf = io.BytesIO()
                    img.save(buf, format="PNG")
                    cols[i].download_button(
                        label=f"Download #{i+1}",
                        data=buf.getvalue(),
                        file_name=f"vae_sample_{i+1}.png",
                        mime="image/png",
                        key=f"dl_vae_{i}",
                    )

    elif vae_sub == "Latent Space Linear Interpolation":
        st.markdown("Performs continuous linear interpolation $z_\\alpha = (1-\\alpha) z_A + \\alpha z_B$ between two latent handwriting vectors.")
        sample_images = list(TEST_SET_DIR.glob("*.jpg"))[:6] if TEST_SET_DIR.is_dir() else []
        if len(sample_images) >= 2:
            col_a, col_b = st.columns(2)
            sel_a = col_a.selectbox("Source Word A", [p.name for p in sample_images], index=0)
            sel_b = col_b.selectbox("Target Word B", [p.name for p in sample_images], index=1)
            img_a = Image.open(TEST_SET_DIR / sel_a)
            img_b = Image.open(TEST_SET_DIR / sel_b)
            col_a.image(img_a, caption="Word A (Source)", width=200)
            col_b.image(img_b, caption="Word B (Target)", width=200)

            interp_steps = st.slider("Interpolation Steps", 3, 9, 5)
            if st.button("Generate Latent Trajectory", type="primary", use_container_width=True):
                with st.spinner("Computing geodesic interpolation trajectory in latent space..."):
                    vae_bundle = load_model_bundle("vae")
                    interpolated_imgs = interpolate_latent(
                        model=vae_bundle["model"],
                        image1=img_a,
                        image2=img_b,
                        steps=interp_steps,
                        image_size=vae_bundle["image_size"],
                        device=vae_bundle["device"],
                    )
                    st.markdown("##### Latent Transition Trajectory: $A \\longrightarrow B$")
                    t_cols = st.columns(len(interpolated_imgs))
                    for idx, img in enumerate(interpolated_imgs):
                        alpha = idx / (len(interpolated_imgs) - 1)
                        t_cols[idx].image(img, caption=f"$\\alpha = {alpha:.2f}$", use_container_width=True)
