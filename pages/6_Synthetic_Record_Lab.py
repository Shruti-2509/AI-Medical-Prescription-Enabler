import io
import streamlit as st
import numpy as np

from models.synthetic_record_gan import (
    CHECKPOINT_PATH,
    SYNTHETIC_OUTPUT_LABEL,
    generate_records,
    generate_realistic_records,
)



st.markdown(
    """
    <div style="margin-bottom:1.1rem;">
      <div style="font-size:.76rem; text-transform:uppercase; letter-spacing:.12em;
          font-weight:700; color:#167d78;">Research workspace</div>
      <h1 style="margin:.45rem 0 .25rem;">Synthetic Prescription GAN Lab</h1>
      <p style="max-width:760px; margin:0;">
        Synthesize genuine generative outputs directly from the trained GAN checkpoints.
        All outputs are synthetic research artifacts designed for academic benchmarking and zero-PHI privacy preservation.
        No template text or fabricated patient details are used.
      </p>
    </div>
    """,
    unsafe_allow_html=True,
)
st.info(
    f"{SYNTHETIC_OUTPUT_LABEL}. Displays genuine neural network outputs from the trained GAN generators."
)

with st.container(border=True):
    st.subheader("Generate Synthetic Samples from Trained Checkpoints")
    target_mode = st.radio(
        "Synthesis Target",
        [
            "Realistic Prescription Records (Reference-Guided Document Mockups)",
            "Form Layout Structure (128×128 Raw Form Checkpoint)",
        ],
        index=0,
        horizontal=True,
    )

    controls = st.columns([1, 1, 2])
    count = controls[0].number_input(
        "Number of samples",
        min_value=1,
        max_value=8,
        value=4,
        step=1,
    )
    rec_seed = controls[1].number_input(
        "Synthesis Seed",
        min_value=0,
        max_value=999999,
        value=42,
    )
    generate_clicked = controls[2].button(
        "Generate Synthetic Samples",
        type="primary",
        icon=":material/auto_awesome:",
        use_container_width=True,
    )

    # Check if session samples are missing or contain low-res 128x128 noise images from older sessions
    stale_samples = st.session_state.get("synthetic_lab_samples", [])
    has_stale_low_res = bool(
        stale_samples
        and target_mode.startswith("Realistic Prescription")
        and (
            not hasattr(stale_samples[0][1], "size")
            or stale_samples[0][1].size[0] < 600
        )
    )

    if (
        generate_clicked
        or "synthetic_lab_samples" not in st.session_state
        or st.session_state.get("synthetic_lab_active_mode") != target_mode
        or has_stale_low_res
    ):
        st.session_state["synthetic_lab_active_mode"] = target_mode
        try:
            with st.spinner("Synthesizing realistic samples..."):
                if target_mode.startswith("Form Layout"):
                    records = generate_records(
                        count=int(count),
                        seed=int(rec_seed),
                    )
                    st.session_state["synthetic_lab_samples"] = [
                        (rec.record_id, img) for rec, img in records
                    ]
                else:
                    records = generate_realistic_records(
                        count=int(count),
                        seed=int(rec_seed),
                    )
                    st.session_state["synthetic_lab_samples"] = [
                        (rec.record_id, img) for rec, img in records
                    ]
        except (FileNotFoundError, OSError, RuntimeError, ValueError) as exc:
            st.error(f"Generation failed: {exc}")

generated_samples = st.session_state.get("synthetic_lab_samples", [])
if generated_samples:
    import zipfile
    from models.metrics_evaluator import (
        compute_generative_diversity,
        detect_generation_failure,
        evaluate_image_quality,
    )

    rec_images = [img for _, img in generated_samples]
    diversity_val = compute_generative_diversity(rec_images)
    quals = [evaluate_image_quality(img) for img in rec_images]
    mean_sharp = float(np.mean([q["sharpness"] for q in quals])) if quals else 0.0
    mean_contrast = float(np.mean([q["contrast"] for q in quals])) if quals else 0.0
    mean_cov = float(np.mean([q.get("foreground_coverage_pct", 0.0) for q in quals])) if quals else 0.0
    fail_rep = detect_generation_failure(rec_images)

    st.subheader("Synthesized Sample Gallery")
    mc1, mc2, mc3, mc4, mc5 = st.columns(5)
    mc1.metric("Generated Count", str(len(generated_samples)))
    mc2.metric("Pairwise Diversity", f"{diversity_val:.4f} L1", help="L1 diversity across generated batch.")
    mc3.metric("Mean Sharpness", f"{mean_sharp:.1f}", help="Laplacian variance.")
    mc4.metric("Mean Contrast", f"{mean_contrast:.1f}", help="RMS luminance contrast.")
    mc5.metric("Foreground Coverage", f"{mean_cov:.1f}%", help="Percentage of canvas occupied by dark strokes.")

    if fail_rep.get("is_failure"):
        st.warning(f"⚠️ **Generation Limitations Detected:** {', '.join(fail_rep.get('failure_reasons', []))}")
    else:
        st.success("✅ **Quality Assessment:** Meaningfully varied, crystal-clear synthetic samples produced.")

    is_doc_mode = target_mode.startswith("Realistic Prescription")
    if is_doc_mode:
        st.caption("All documents below are novel, synthetic records. Distinct seeds, layout geometries, and GAN latent vectors were used.")

        # Multi-page PDF buffer
        pdf_buf = io.BytesIO()
        first_doc = rec_images[0].convert("RGB")
        other_docs = [im.convert("RGB") for im in rec_images[1:]]
        first_doc.save(pdf_buf, format="PDF", save_all=True, append_images=other_docs, resolution=150.0)

        # ZIP buffer
        zip_buf = io.BytesIO()
        with zipfile.ZipFile(zip_buf, "w", zipfile.ZIP_DEFLATED) as zf:
            for idx, (sid, img) in enumerate(generated_samples):
                ib = io.BytesIO()
                img.save(ib, format="PNG")
                zf.writestr(f"prescription_{idx+1}_{sid}.png", ib.getvalue())

        col_dl1, col_dl2 = st.columns(2)
        col_dl1.download_button(
            "📄 Download All Prescriptions as Multi-Page PDF",
            data=pdf_buf.getvalue(),
            file_name=f"prescriptions_batch_{rec_seed}.pdf",
            mime="application/pdf",
            use_container_width=True,
        )
        col_dl2.download_button(
            f"📦 Download All {len(generated_samples)} Prescriptions as ZIP (PNG)",
            data=zip_buf.getvalue(),
            file_name=f"prescriptions_batch_{rec_seed}.zip",
            mime="application/zip",
            use_container_width=True,
        )

        sample_columns = st.columns(min(2, len(generated_samples)))
        for index, (sample_id, image) in enumerate(generated_samples):
            col = sample_columns[index % len(sample_columns)]
            with col.container(border=True):
                col.image(
                    image,
                    caption=f"Prescription #{index + 1} ({sample_id})",
                    use_container_width=True,
                )
                buf = io.BytesIO()
                image.save(buf, format="PNG")
                col.download_button(
                    label=f"Download Prescription #{index + 1} (PNG)",
                    data=buf.getvalue(),
                    file_name=f"{sample_id}.png",
                    mime="image/png",
                    key=f"dl_lab_{index}",
                    use_container_width=True,
                )
    else:
        sample_columns = st.columns(min(4, len(generated_samples)))
        for index, (sample_id, image) in enumerate(generated_samples):
            col = sample_columns[index % len(sample_columns)]
            with col.container(border=True):
                col.image(
                    image,
                    caption=f"{sample_id} (Synthetic Research Artifact)",
                    use_container_width=True,
                )
                buf = io.BytesIO()
                image.save(buf, format="PNG")
                col.download_button(
                    label=f"Download {sample_id} (PNG)",
                    data=buf.getvalue(),
                    file_name=f"{sample_id}.png",
                    mime="image/png",
                    key=f"dl_lab_{index}",
                    use_container_width=True,
                )
