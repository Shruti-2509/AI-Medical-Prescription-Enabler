"""
AI Medical Assistant & Prescription Generator Streamlit Page.
Module D · AI Prescription Analyzer & Generative Studio

Combines:
1. Conversational AI Medical Assistant (Grounded in WHO, BNF 86, FDA DailyMed, Stockley's).
2. Prescription Transcription & Human Verification Gate.
3. Structured Prescription Document Generator (Preserves user-reviewed data with non-clinical AI watermarks).
4. PNG & Multi-Page PDF Export.
"""

from __future__ import annotations

import io
import time
from typing import Any

import pandas as pd
from PIL import Image
import streamlit as st

from models.gui_services import load_model_bundle, run_inference
from models.medical_assistant import (
    MANDATORY_SAFETY_FOOTER,
    MANDATORY_SAFETY_WATERMARK,
    ChatMessage,
    MedicalAssistantEngine,
    generate_verified_prescription_document,
)
from models.prescription_parser import (
    ExtractedPrescriptionItem,
    PrescriptionMetadata,
    extract_prescription_fields,
)
from models.prescription_upload import (
    UploadValidationError,
    load_prescription_pages,
)


st.markdown(
    """
    <div style="margin-bottom:1.1rem;">
      <div style="font-size:.76rem; text-transform:uppercase; letter-spacing:.12em;
          font-weight:700; color:#167d78;">Module D · Integrated Clinical Intelligence</div>
      <h1 style="margin:.45rem 0 .25rem;">AI Medical Assistant & Prescription Generator</h1>
      <p style="max-width:860px; margin:0; color:#587579;">
        Conversational clinical explainer, source-grounded drug interaction screener, and human-verified prescription document synthesis studio.
      </p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.warning(
    "🛡️ **Academic Research & Safety Notice:** This system is an educational and transcription verification prototype. "
    "It does NOT provide clinical diagnosis, medical advice, or independent prescription authority. "
    "All generated documents are explicitly watermarked study specimens and are NOT VALID FOR MEDICAL USE."
)

# -------------------------------------------------------------
# Engine & Session State Initialization
# -------------------------------------------------------------
# Always instantiate fresh engine so module updates and new monographs are immediately live
assistant_engine = MedicalAssistantEngine()
st.session_state["assistant_engine"] = assistant_engine

if "medical_chat_history" not in st.session_state:
    st.session_state["medical_chat_history"] = [
        ChatMessage(
            role="assistant",
            content=(
                "Hello! I am your **AI Medical Assistant**.\n\n"
                "I can explain prescribed medications, interpret uploaded prescription scans, screen for drug-drug interactions, "
                "and generate structured prescription documents from your verified information.\n\n"
                "How can I assist you today?"
            ),
            intent="general_query",
            sources=["WHO Model List (2023)", "BNF 86", "FDA DailyMed"],
            timestamp=time.time(),
        )
    ]

if "last_mentioned_medicines" not in st.session_state:
    st.session_state["last_mentioned_medicines"] = []

if "assistant_patient_data" not in st.session_state:
    st.session_state["assistant_patient_data"] = {
        "name": "Kamna Chouhan",
        "age": "38 Y",
        "sex": "Female",
        "bp": "130/90 mmHg",
        "pulse": "78 bpm",
        "temp": "98.6 F",
        "weight": "64 kg",
        "date": "2026-11-23",
    }

if "assistant_clinic_data" not in st.session_state:
    st.session_state["assistant_clinic_data"] = {
        "name": "AI MEDICAL ASSISTANT — RECONSTRUCTED SPECIMEN STUDY",
        "doctor": "Dr. Sanjeev Saxena, M.B.B.S., S.M.O.",
        "phone": "Reg. No: 18819 | Senior Medical Officer",
        "address": "Maharao Bhim Singh Hospital, Kota",
        "accent_color": (22, 125, 120),
    }

if "assistant_clinical_notes" not in st.session_state:
    st.session_state["assistant_clinical_notes"] = {
        "dx": "Anxiety / Gastric Discomfort",
        "oe": "Chest clear, BP 130/90",
        "co": "Epigastric discomfort and mild sleep disturbance",
        "advice": [
            "- Maintain regular dietary schedule",
            "- Daily morning walk / aerobic exercise 30 mins",
            "- Follow up in 4 weeks",
        ],
    }

if "assistant_medications" not in st.session_state:
    st.session_state["assistant_medications"] = [
        {
            "name": "Cap. Rozad 10mg",
            "dosage": "1 - 0 - 0",
            "duration": "1 month",
            "instruction": "Before breakfast (AC, 7 AM)",
        },
        {
            "name": "Tab. Ambulox 500mg",
            "dosage": "1 - 0 - 1",
            "duration": "5 days",
            "instruction": "After meals",
        },
        {
            "name": "Tab. Placida 0.5mg",
            "dosage": "1 - 0 - 0",
            "duration": "15 days",
            "instruction": "Morning after breakfast",
        },
    ]

if "assistant_generated_doc" not in st.session_state:
    st.session_state["assistant_generated_doc"] = None

if "assistant_uploaded_ocr_text" not in st.session_state:
    st.session_state["assistant_uploaded_ocr_text"] = ""

# -------------------------------------------------------------
# Main Two-Column Layout
# -------------------------------------------------------------
chat_col, studio_col = st.columns([1.15, 1.25], gap="large")

# =============================================================
# COLUMN 1: AI Medical Assistant Chatbot
# =============================================================
with chat_col:
    st.subheader("💬 AI Medical Chatbot")
    st.caption("Ask medicine questions, understand prescriptions, or request document generation.")

    # Quick Action Prompt Chips
    chip_cols = st.columns(4)
    quick_query = None
    if chip_cols[0].button("📋 Explain Rx", help="Explain the currently loaded prescription", use_container_width=True):
        quick_query = "Explain this uploaded prescription"
    if chip_cols[1].button("💊 Rozad Info", help="Look up Rosuvastatin clinical monograph", use_container_width=True):
        quick_query = "What is Rozad and what is it prescribed for?"
    if chip_cols[2].button("🛡️ Check Safety", help="Screen drug interactions across current medicines", use_container_width=True):
        quick_query = "Are there any drug interactions between my medicines?"
    if chip_cols[3].button("🖨️ Generate Rx", help="Trigger prescription document generation", use_container_width=True):
        quick_query = "Generate a document from my reviewed prescription information"

    # Chat history display container
    chat_container = st.container(height=520, border=True)
    with chat_container:
        for msg in st.session_state["medical_chat_history"]:
            with st.chat_message(msg.role):
                st.markdown(msg.content)
                if msg.sources and msg.role == "assistant":
                    st.caption(f"📚 *Sources: {', '.join(msg.sources)}*")

    # Clear chat button
    c_btn1, c_btn2 = st.columns([3, 1])
    if c_btn2.button("Clear Chat", use_container_width=True):
        st.session_state["medical_chat_history"] = [
            ChatMessage(
                role="assistant",
                content="Chat cleared. How can I help you with your medications or prescription?",
                intent="general_query",
                timestamp=time.time(),
            )
        ]
        st.rerun()

    # User Input Handling
    user_input = st.chat_input("Ask a clinical question, query a drug, or request a document...")
    effective_prompt = quick_query or user_input

    if effective_prompt:
        # Append User Message
        st.session_state["medical_chat_history"].append(
            ChatMessage(role="user", content=effective_prompt, timestamp=time.time())
        )

        # Build Context
        rx_med_names = [m["name"].split()[1].lower() if len(m["name"].split()) > 1 else m["name"].lower() for m in st.session_state["assistant_medications"]]
        context = {
            "last_mentioned_medicines": st.session_state.get("last_mentioned_medicines", []),
            "prescription_medicines": rx_med_names,
            "prescription_data": {
                "metadata": {
                    "patient_name": st.session_state["assistant_patient_data"].get("name"),
                    "patient_age": st.session_state["assistant_patient_data"].get("age"),
                    "patient_sex": st.session_state["assistant_patient_data"].get("sex"),
                    "prescriber_name": st.session_state["assistant_clinic_data"].get("doctor"),
                    "clinic_or_hospital": st.session_state["assistant_clinic_data"].get("name"),
                    "diagnosis": st.session_state["assistant_clinical_notes"].get("dx"),
                    "vitals": [f"BP: {st.session_state['assistant_patient_data'].get('bp')}", f"Pulse: {st.session_state['assistant_patient_data'].get('pulse')}"],
                },
                "items": [
                    {
                        "medicine_name": m["name"],
                        "dosage_form": m["name"].split()[0] if m["name"].split() else "Tab",
                        "strength": m["name"].split()[-1] if len(m["name"].split()) > 2 else "",
                        "frequency": m["dosage"],
                        "duration": m["duration"],
                        "instructions": m["instruction"],
                    }
                    for m in st.session_state["assistant_medications"]
                ],
            },
        }

        # Process with Assistant Engine
        assistant_engine: MedicalAssistantEngine = st.session_state["assistant_engine"]
        response = assistant_engine.process_query(effective_prompt, context)

        # Update last mentioned medicines in session state
        if response.get("referenced_medicines"):
            st.session_state["last_mentioned_medicines"] = response["referenced_medicines"]

        # Append Assistant Message
        st.session_state["medical_chat_history"].append(
            ChatMessage(
                role="assistant",
                content=response["reply"],
                intent=response.get("intent", "general_query"),
                sources=response.get("sources", []),
                referenced_medicines=response.get("referenced_medicines", []),
                timestamp=time.time(),
            )
        )

        # If user explicitly asked for document generation, trigger synthesis
        if response.get("trigger_generation"):
            st.session_state["trigger_auto_generation"] = True

        st.rerun()


# =============================================================
# COLUMN 2: Prescription Review & Document Generator Studio
# =============================================================
with studio_col:
    st.subheader("📄 Prescription Workspace & Generator")

    tab_review, tab_upload, tab_render = st.tabs([
        "✏️ Human Verification Editor",
        "📤 Upload Scan (TrOCR)",
        "🖨️ Document Synthesis & Export",
    ])

    # ---------------------------------------------------------
    # TAB 1: Human Verification Editor
    # ---------------------------------------------------------
    with tab_review:
        st.caption("Review, edit, and confirm patient information and prescribed items before generating a document.")

        col_p1, col_p2, col_p3 = st.columns(3)
        p_name = col_p1.text_input("Patient Name", value=st.session_state["assistant_patient_data"]["name"])
        p_age = col_p2.text_input("Age", value=st.session_state["assistant_patient_data"]["age"])
        p_sex = col_p3.selectbox("Gender", ["Female", "Male", "Other"], index=0 if st.session_state["assistant_patient_data"]["sex"] == "Female" else 1)

        col_v1, col_v2, col_v3 = st.columns(3)
        p_bp = col_v1.text_input("Blood Pressure", value=st.session_state["assistant_patient_data"].get("bp", "130/90 mmHg"))
        p_pulse = col_v2.text_input("Pulse Rate", value=st.session_state["assistant_patient_data"].get("pulse", "78 bpm"))
        p_dx = col_v3.text_input("Clinical Diagnosis", value=st.session_state["assistant_clinical_notes"].get("dx", "Anxiety / Gastric"))

        st.markdown("**Prescribed Medications Table (Editable):**")
        df_meds = pd.DataFrame(st.session_state["assistant_medications"])
        edited_df = st.data_editor(
            df_meds,
            num_rows="dynamic",
            use_container_width=True,
            column_config={
                "name": st.column_config.TextColumn("Medication (Form + Name + Strength)", required=True),
                "dosage": st.column_config.TextColumn("Dosage / Frequency", required=True),
                "duration": st.column_config.TextColumn("Treatment Duration", required=True),
                "instruction": st.column_config.TextColumn("Administration Instruction"),
            },
            key="assistant_med_editor",
        )

        if st.button("💾 Confirm & Save Verified Prescription Data", type="primary", use_container_width=True):
            st.session_state["assistant_patient_data"]["name"] = p_name
            st.session_state["assistant_patient_data"]["age"] = p_age
            st.session_state["assistant_patient_data"]["sex"] = p_sex
            st.session_state["assistant_patient_data"]["bp"] = p_bp
            st.session_state["assistant_patient_data"]["pulse"] = p_pulse
            st.session_state["assistant_clinical_notes"]["dx"] = p_dx
            st.session_state["assistant_medications"] = edited_df.to_dict(orient="records")
            st.success("✅ Prescription details confirmed! Ready for source-grounded explanations or document synthesis.")

    # ---------------------------------------------------------
    # TAB 2: Upload Scan (TrOCR)
    # ---------------------------------------------------------
    with tab_upload:
        st.caption("Upload a scanned prescription image or PDF to extract text via TrOCR & the clinical entity parser.")
        uploaded_doc = st.file_uploader(
            "Upload Prescription (JPG, PNG, PDF)",
            type=["jpg", "jpeg", "png", "pdf"],
            key="assistant_file_uploader",
        )

        if uploaded_doc is not None:
            doc_bytes = uploaded_doc.getvalue()
            try:
                pages = load_prescription_pages(uploaded_doc.name, doc_bytes)
                if pages and pages[0].image is not None:
                    st.image(pages[0].image, caption=f"Uploaded Scan: {uploaded_doc.name}", use_container_width=True)

                    if st.button("⚡ Run TrOCR Extraction Pipeline", type="primary", use_container_width=True):
                        try:
                            with st.spinner("Executing TrOCR handwriting recognition and clinical parsing..."):
                                bundle = load_model_bundle("trocr")
                                ocr_res = run_inference("trocr", pages[0].image, bundle)
                        except Exception as exc:
                            st.error(f"TrOCR extraction failed: {exc}")
                            ocr_res = None
                        if ocr_res is not None:
                            raw_ocr = ocr_res.recognized_text or ""
                            st.session_state["assistant_uploaded_ocr_text"] = raw_ocr

                            # Parse fields
                            meta, items = extract_prescription_fields(raw_ocr)

                            # Populate editor state
                            if meta.patient_name:
                                st.session_state["assistant_patient_data"]["name"] = meta.patient_name
                            if meta.patient_age:
                                st.session_state["assistant_patient_data"]["age"] = meta.patient_age
                            if meta.patient_sex:
                                st.session_state["assistant_patient_data"]["sex"] = meta.patient_sex
                            if meta.diagnosis:
                                st.session_state["assistant_clinical_notes"]["dx"] = meta.diagnosis

                            if items:
                                new_meds = []
                                for itm in items:
                                    m_full = f"{itm.dosage_form} {itm.normalized_name or itm.medicine_name} {itm.strength}".strip()
                                    new_meds.append({
                                        "name": m_full,
                                        "dosage": itm.frequency or "As directed",
                                        "duration": itm.duration or "As directed",
                                        "instruction": itm.instructions or "Follow pharmacy label",
                                    })
                                st.session_state["assistant_medications"] = new_meds

                            st.success(f"✅ Extraction completed! Found {len(items)} medication item(s). Review in the Editor tab.")
                            st.rerun()

            except UploadValidationError as err:
                st.error(f"Upload error: {err}")

        if st.session_state.get("assistant_uploaded_ocr_text"):
            with st.expander("📄 View Raw Extracted OCR Transcript", expanded=False):
                st.text_area("OCR Transcript", value=st.session_state["assistant_uploaded_ocr_text"], height=140, disabled=True)

    # ---------------------------------------------------------
    # TAB 3: Document Synthesis & Export
    # ---------------------------------------------------------
    with tab_render:
        st.caption("Synthesize a structured document study mockup preserving verified prescription records with safety watermarks.")

        ctrl_col1, ctrl_col2, ctrl_col3 = st.columns(3)
        gen_model = ctrl_col1.selectbox("Generative Model", ["Diffusion Model", "WGAN-GP", "Standard GAN"], index=0)
        gen_layout = ctrl_col2.selectbox("Layout Architecture", ["opd_clinical", "medium"], index=0, format_func=lambda x: "Hospital OPD Format" if x == "opd_clinical" else "Clinical Letterhead")
        gen_seed = ctrl_col3.number_input("Synthesis Seed", min_value=1, max_value=999999, value=42, step=1)

        auto_trig = st.session_state.pop("trigger_auto_generation", False)
        generate_clicked = st.button("🖨️ Generate Structured Prescription Document", type="primary", use_container_width=True)

        if generate_clicked or auto_trig or st.session_state.get("assistant_generated_doc") is None:
            with st.spinner("Composing structured specimen with generative handwriting and safety banners..."):
                doc_img, meta, pdf_bytes = generate_verified_prescription_document(
                    patient_data=st.session_state["assistant_patient_data"],
                    clinic_data=st.session_state["assistant_clinic_data"],
                    clinical_notes=st.session_state["assistant_clinical_notes"],
                    medication_items=st.session_state["assistant_medications"],
                    model_name=gen_model,
                    layout_variation=gen_layout,
                    seed=int(gen_seed),
                )
                st.session_state["assistant_generated_doc"] = {
                    "image": doc_img,
                    "meta": meta,
                    "pdf_bytes": pdf_bytes,
                    "timestamp": int(time.time()),
                }

        gen_doc = st.session_state.get("assistant_generated_doc")
        if gen_doc is not None:
            st.markdown("##### 📄 Generated Document Preview")
            st.image(gen_doc["image"], caption=f"Specimen ID: {gen_doc['meta'].get('doc_id', 'SYN-REC')} · {MANDATORY_SAFETY_WATERMARK}", use_container_width=True)

            # Export Buttons
            dl_col1, dl_col2 = st.columns(2)
            dl_col1.download_button(
                label="📄 Download Prescription as PDF",
                data=gen_doc["pdf_bytes"],
                file_name=f"prescription_specimen_{gen_doc['meta'].get('doc_id', 'REC')}.pdf",
                mime="application/pdf",
                use_container_width=True,
            )

            img_buf = io.BytesIO()
            gen_doc["image"].save(img_buf, format="PNG")
            dl_col2.download_button(
                label="🖼️ Download Prescription as PNG",
                data=img_buf.getvalue(),
                file_name=f"prescription_specimen_{gen_doc['meta'].get('doc_id', 'REC')}.png",
                mime="image/png",
                use_container_width=True,
            )
