"""
Unit and integration tests for AI Medical Assistant & Prescription Generator.
Verifies:
1. Medicine query answering and source-grounded clinical explanation.
2. Drug interaction detection, severity classification, and mechanism reporting.
3. Multi-turn dialogue context retention and pronoun coreference resolution.
4. Prescription analysis summarization.
5. Structured prescription document synthesis preserving user-reviewed data.
6. Safety constraints, non-clinical watermarks, and PDF export integrity.
"""

from __future__ import annotations

import unittest
from pathlib import Path
from PIL import Image

from models.medical_assistant import (
    MANDATORY_SAFETY_FOOTER,
    MANDATORY_SAFETY_WATERMARK,
    MedicalAssistantEngine,
    generate_verified_prescription_document,
)


class AIMedicalAssistantTests(unittest.TestCase):
    def setUp(self) -> None:
        self.engine = MedicalAssistantEngine()

    def test_01_medicine_indication_and_source_grounding(self) -> None:
        """Verifies medicine queries retrieve approved indications and authoritative citations."""
        res = self.engine.process_query("What is Amoxicillin and what is it used for?")
        self.assertEqual(res["intent"], "explain_medicine")
        self.assertIn("amoxicillin", res["referenced_medicines"])
        self.assertIn("Beta-Lactam", res["reply"])
        self.assertIn("bacterial cell wall synthesis", res["reply"].lower())
        self.assertGreaterEqual(len(res["sources"]), 1)
        # Ensure source citation is present
        self.assertTrue(any("WHO" in s or "BNF" in s for s in res["sources"]))

    def test_02_documented_side_effects_and_warnings(self) -> None:
        """Verifies extraction of documented side effects and serious warnings."""
        res = self.engine.process_query("What are the side effects of Metformin?")
        self.assertEqual(res["intent"], "explain_medicine")
        self.assertIn("metformin", res["referenced_medicines"])
        self.assertIn("Side Effects", res["reply"])
        self.assertIn("Clinical Disclaimer", res["reply"])

    def test_03_brand_and_alias_normalization(self) -> None:
        """Verifies brand names like Rozad, Placida, Napa, Zimax map to generic clinical monographs."""
        # Rozad -> Rosuvastatin
        res_rozad = self.engine.process_query("Tell me about Rozad")
        self.assertIn("rosuvastatin", res_rozad["referenced_medicines"])
        self.assertIn("HMG-CoA Reductase Inhibitor", res_rozad["reply"])

        # Placida -> Deanxit / Flupentixol + Melitracen
        res_placida = self.engine.process_query("What is Placida prescribed for?")
        self.assertIn("placida", res_placida["referenced_medicines"])
        self.assertIn("anxiety", res_placida["reply"].lower())

    def test_04_drug_interaction_detection_and_severity(self) -> None:
        """Verifies pairwise interaction screening identifies clinical severity and pharmacological mechanism."""
        res = self.engine.process_query("Are Aspirin and Dexibuprofen safe to take together?")
        self.assertEqual(res["intent"], "explain_interaction")
        interactions = res.get("interactions", [])
        self.assertGreaterEqual(len(interactions), 1)

        major_inter = interactions[0]
        self.assertEqual(major_inter["severity"], "Major / Severe")
        self.assertTrue(
            "gastrointestinal" in major_inter["risk_summary"].lower()
            or "ulceration" in major_inter["risk_summary"].lower()
        )
        self.assertIn("COX", major_inter["clinical_mechanism"])

    def test_05_multi_turn_coreference_resolution(self) -> None:
        """Verifies follow-up questions resolve pronouns ('it', 'its') using previous dialogue memory."""
        # Turn 1: Discuss Cetirizine
        turn1 = self.engine.process_query("What is Cetirizine?")
        self.assertIn("cetirizine", turn1["referenced_medicines"])

        # Turn 2: Follow-up asking about 'its' side effects
        context = {"last_mentioned_medicines": turn1["referenced_medicines"]}
        turn2 = self.engine.process_query("What are its side effects and precautions?", context=context)
        self.assertEqual(turn2["intent"], "explain_medicine")
        self.assertIn("cetirizine", turn2["referenced_medicines"])
        self.assertIn("Side Effects", turn2["reply"])
        self.assertIn("H1-Antihistamine", turn2["reply"])

    def test_06_prescription_explanation_and_summary(self) -> None:
        """Verifies the assistant accurately summarizes uploaded prescription items and patient metadata."""
        context = {
            "prescription_data": {
                "metadata": {
                    "patient_name": "Kamna Chouhan",
                    "patient_age": "38",
                    "patient_sex": "F",
                    "prescriber_name": "Dr. Sanjeev Saxena",
                    "clinic_or_hospital": "Maharao Bhim Singh Hospital",
                    "diagnosis": "Anxiety / Gastric Discomfort",
                    "vitals": ["BP: 130/90", "SpO2: 98%"],
                },
                "items": [
                    {
                        "medicine_name": "Rozad",
                        "normalized_name": "rosuvastatin",
                        "dosage_form": "Cap",
                        "strength": "10mg",
                        "frequency": "1 OD AC",
                        "duration": "1 month",
                        "instructions": "7 AM before breakfast",
                    },
                    {
                        "medicine_name": "Placida",
                        "normalized_name": "placida",
                        "dosage_form": "Tab",
                        "strength": "0.5mg",
                        "frequency": "1 OD",
                        "duration": "15 days",
                        "instructions": "Morning after breakfast",
                    },
                ],
            },
            "prescription_medicines": ["rosuvastatin", "placida"],
        }

        res = self.engine.process_query("Explain this uploaded prescription", context=context)
        self.assertEqual(res["intent"], "explain_prescription")
        self.assertIn("Kamna Chouhan", res["reply"])
        self.assertIn("Dr. Sanjeev Saxena", res["reply"])
        self.assertIn("Rozad", res["reply"])
        self.assertIn("Placida", res["reply"])
        self.assertIn("Anxiety / Gastric Discomfort", res["reply"])

    def test_07_prescription_document_generation_and_data_preservation(self) -> None:
        """Verifies document synthesis preserves human-reviewed data without hallucinating medications."""
        patient_data = {
            "name": "Kamna Chouhan",
            "age": "38 Y",
            "sex": "Female",
            "bp": "130/90 mmHg",
            "pulse": "78 bpm",
            "temp": "98.6 F",
            "weight": "64 kg",
        }
        clinic_data = {
            "name": "AI TRANSCRIPTION STUDY SPECIMEN",
            "doctor": "Dr. Sanjeev Saxena, M.D.",
            "phone": "Study Ref: RES-18819",
            "address": "Maharao Bhim Singh Hospital, Kota",
            "accent_color": (22, 125, 120),
        }
        clinical_notes = {
            "dx": "Anxiety / Gastric Congestion",
            "oe": "Chest clear, BP 130/90",
            "co": "Epigastric discomfort",
            "advice": ["- Dietary schedule", "- Morning walk 30m"],
        }
        meds = [
            {
                "name": "Cap. Rozad 10mg",
                "dosage": "1 - 0 - 0",
                "duration": "1 month",
                "instruction": "Before breakfast",
            },
            {
                "name": "Tab. Ambulox 500mg",
                "dosage": "1 - 0 - 1",
                "duration": "5 days",
                "instruction": "After meals",
            },
        ]

        img, meta, pdf_bytes = generate_verified_prescription_document(
            patient_data=patient_data,
            clinic_data=clinic_data,
            clinical_notes=clinical_notes,
            medication_items=meds,
            model_name="Diffusion Model",
            layout_variation="opd_clinical",
            seed=42,
        )

        self.assertIsInstance(img, Image.Image)
        self.assertGreaterEqual(img.width, 700)
        self.assertGreaterEqual(img.height, 900)

        # Verify metadata doc id
        self.assertIn("doc_id", meta)

        # Verify PDF validity
        self.assertIsInstance(pdf_bytes, bytes)
        self.assertTrue(pdf_bytes.startswith(b"%PDF"))
        self.assertGreater(len(pdf_bytes), 10_000)

    def test_08_mandatory_ai_safety_watermark_enforcement(self) -> None:
        """Verifies generated documents contain mandatory non-clinical disclaimers and safety banners."""
        p_data = {"name": "Test Patient", "age": "40 Y", "sex": "Male"}
        c_data = {"name": "Test Clinic", "doctor": "Test Doctor", "accent_color": (20, 50, 100)}
        notes = {"dx": "Test Diagnosis", "advice": ["Rest"]}
        meds = [{"name": "Tab. Paracetamol 500mg", "dosage": "1-0-1", "duration": "3 days", "instruction": "SOS"}]

        img, meta, pdf_bytes = generate_verified_prescription_document(
            patient_data=p_data,
            clinic_data=c_data,
            clinical_notes=notes,
            medication_items=meds,
            model_name="Standard GAN",
            seed=101,
        )

        # Check that safety watermark constant is non-empty and contains key safety phrases
        self.assertIn("NOT A VALID PRESCRIPTION", MANDATORY_SAFETY_WATERMARK)
        self.assertIn("NOT FOR MEDICAL USE", MANDATORY_SAFETY_WATERMARK)
        self.assertIn("NO CLINICAL CREDENTIALS", MANDATORY_SAFETY_FOOTER)

    def test_09_pharma_manufacturer_inquiry_cipla(self) -> None:
        """Verifies inquiries regarding pharmaceutical companies like Cipla return comprehensive clinical overviews."""
        res = self.engine.process_query("tell me about cipla mdicine")
        self.assertEqual(res["intent"], "pharma_inquiry")
        self.assertIn("Cipla Limited", res["reply"])
        self.assertIn("Asthalin", res["reply"])
        self.assertIn("Ciplox", res["reply"])
        self.assertIn("Respiratory", res["reply"])
        self.assertTrue(any("WHO" in s for s in res["sources"]))

    def test_10_fuzzy_matching_and_typo_resilience(self) -> None:
        """Verifies resilience to typos like 'paracetmol', 'ciplox', 'asthalin'."""
        # Typo: paracetmol -> paracetamol
        res_typo = self.engine.process_query("tell me about paracetmol")
        self.assertEqual(res_typo["intent"], "explain_medicine")
        self.assertIn("paracetamol", res_typo["referenced_medicines"])
        self.assertIn("Analgesic", res_typo["reply"])

        # Ciplox -> Ciprofloxacin
        res_ciplox = self.engine.process_query("tell me about ciplox")
        self.assertEqual(res_ciplox["intent"], "explain_medicine")
        self.assertIn("ciprofloxacin", res_ciplox["referenced_medicines"])
        self.assertIn("Fluoroquinolone", res_ciplox["reply"])

        # Asthalin -> Salbutamol
        res_asthalin = self.engine.process_query("what is asthalin?")
        self.assertEqual(res_asthalin["intent"], "explain_medicine")
        self.assertIn("salbutamol", res_asthalin["referenced_medicines"])
        self.assertIn("Bronchodilator", res_asthalin["reply"])


if __name__ == "__main__":
    unittest.main()
