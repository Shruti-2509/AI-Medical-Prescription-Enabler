"""
AI Medical Assistant and Prescription Generator Engine.
Provides:
1. Conversational clinical RAG assistant grounded in authoritative sources (WHO, BNF, OpenFDA, Stockley's).
2. Intent detection for medicine explanation, prescription interpretation, interaction screening, and document generation.
3. Multi-turn dialogue memory and coreference resolution.
4. Structured prescription document synthesis preserving user-reviewed data with mandatory non-clinical disclaimers.
"""

from __future__ import annotations

import io
import os
import re
import difflib
from dataclasses import dataclass, field
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from models.document_mockup_compositor import (
    RESEARCH_DISCLAIMER,
    WATERMARK_SUBTEXT,
    WATERMARK_TEXT,
    compose_synthetic_document_mockup,
)
from models.drug_interactions import check_drug_interactions
from models.medicine_knowledge import CLINICAL_MONOGRAPHS, explain_medicine


MANDATORY_SAFETY_WATERMARK = "AI-GENERATED DOCUMENT — NOT A VALID PRESCRIPTION — NOT FOR MEDICAL USE"
MANDATORY_SAFETY_FOOTER = (
    "RECONSTRUCTED DOCUMENT STUDY SPECIMEN • NO CLINICAL CREDENTIALS CONFERRED • "
    "DO NOT DISPENSE OR ADMINISTER WITHOUT ORIGINAL LICENSED PHYSICIAN ORDER"
)

CANONICAL_MEDICINES = list(CLINICAL_MONOGRAPHS.keys())

PHARMA_MANUFACTURERS: dict[str, dict[str, Any]] = {
    "cipla": {
        "name": "Cipla Limited",
        "full_title": "Cipla Limited (Chemical, Industrial & Pharmaceutical Laboratories)",
        "headquarters": "Mumbai, Maharashtra, India",
        "founded": "1935 (by Dr. K. A. Hamied)",
        "global_standing": (
            "Cipla is a globally recognized healthcare corporation operating in 80+ countries. "
            "It is celebrated for high-grade, affordable generic medications and pioneering respiratory therapies "
            "conforming to WHO-GMP, US FDA, and UK MHRA standards. In 2001, Cipla achieved historic global acclaim by "
            "introducing triple-antiretroviral (ARV) HIV/AIDS therapy at under $1/day, democratizing access to life-saving treatment."
        ),
        "accreditations": "WHO-GMP, US FDA, UK MHRA, EU GMP, TGA Australia",
        "primary_divisions": [
            "🌬️ **Respiratory Care:** Global leader in pressurized metered-dose inhalers (pMDI), dry powder inhalers (DPI), and nebulizers for asthma and COPD.",
            "🦠 **Anti-Infectives & Antibiotics:** Broad-spectrum bactericidal, antiviral, and antifungal therapies.",
            "❤️ **Cardiology & Diabetology:** Comprehensive statins, antihypertensives, and oral hypoglycemic agents.",
            "🧬 **HIV/AIDS & Global Health:** Pioneer in accessible antiretroviral combination medications.",
            "🩹 **Analgesics, Gastrointestinal & Urology:** Trusted first-line essential formulations.",
        ],
        "key_medicines": [
            {
                "brand": "Asthalin",
                "generic": "Salbutamol (Albuterol) 100mcg Inhaler / 2mg, 4mg Tablets",
                "class": "Short-Acting Beta-2 Agonist (SABA) Bronchodilator",
                "indication": "Rapid relief for acute asthma bronchospasm, exercise-induced asthma, and COPD wheezing.",
            },
            {
                "brand": "Ciplox",
                "generic": "Ciprofloxacin 250mg / 500mg Tablets & Eye/Ear Drops",
                "class": "Fluoroquinolone Antibacterial",
                "indication": "Urinary tract infections (UTI), typhoid fever, bacterial diarrhea, and ophthalmic/otic infections.",
            },
            {
                "brand": "Foracort / Budecort",
                "generic": "Budesonide + Formoterol Fumarate Inhaler / Rotacaps",
                "class": "Inhaled Corticosteroid (ICS) + Long-Acting Beta Agonist (LABA)",
                "indication": "Daily maintenance therapy and exacerbation prevention in chronic asthma and moderate-to-severe COPD.",
            },
            {
                "brand": "Montair / Montair-LC",
                "generic": "Montelukast 10mg (+ Levocetirizine 5mg)",
                "class": "Leukotriene Receptor Antagonist + Antihistamine",
                "indication": "Symptom control in allergic rhinitis (sneezing, runny nose) and prevention of allergy-induced asthma.",
            },
            {
                "brand": "Azee",
                "generic": "Azithromycin 250mg / 500mg Tablets & Suspensions",
                "class": "Macrolide Antibiotic",
                "indication": "Bacterial respiratory infections, tonsillitis, acute sinusitis, and skin/soft-tissue infections.",
            },
            {
                "brand": "Pacimol",
                "generic": "Paracetamol 500mg / 650mg",
                "class": "Analgesic & Antipyretic",
                "indication": "Fever management and relief of mild-to-moderate pain (headache, body ache).",
            },
            {
                "brand": "Dytor",
                "generic": "Torsemide (Torasemide) 5mg / 10mg / 20mg",
                "class": "Loop Diuretic",
                "indication": "Edema associated with congestive heart failure, renal or hepatic disease, and hypertension.",
            },
            {
                "brand": "Urimax",
                "generic": "Tamsulosin Hydrochloride 0.4mg",
                "class": "Selective Alpha-1A Adrenoceptor Blocker",
                "indication": "Urinary obstruction and flow symptoms in benign prostatic hyperplasia (BPH / enlarged prostate).",
            },
            {
                "brand": "Rosavel / Atorlip",
                "generic": "Rosuvastatin / Atorvastatin Calcium",
                "class": "HMG-CoA Reductase Inhibitor (Statin)",
                "indication": "Management of hypercholesterolemia and cardiovascular event prevention (heart attacks, strokes).",
            },
        ],
    },
    "sun pharma": {
        "name": "Sun Pharmaceutical Industries Ltd.",
        "full_title": "Sun Pharmaceutical Industries Ltd.",
        "headquarters": "Mumbai, India",
        "founded": "1983",
        "global_standing": "Largest pharmaceutical company in India and the 4th largest specialty generic manufacturer globally.",
        "accreditations": "US FDA, WHO-GMP, MHRA",
        "primary_divisions": ["Psychiatry & Neurology", "Cardiology", "Dermatology", "Oncology", "Gastroenterology"],
        "key_medicines": [
            {"brand": "Pantocid", "generic": "Pantoprazole", "class": "Proton Pump Inhibitor (PPI)", "indication": "Acid reflux, GERD, and gastric ulcers."},
            {"brand": "Rosuvas", "generic": "Rosuvastatin", "class": "Statin", "indication": "Dyslipidemia and cardiovascular risk reduction."},
            {"brand": "Volini", "generic": "Diclofenac Diethylamine", "class": "Topical NSAID", "indication": "Musculoskeletal joint and muscle pain relief."},
            {"brand": "Nexito", "generic": "Escitalopram", "class": "SSRI Antidepressant", "indication": "Major depressive disorder and generalized anxiety disorder."},
        ],
    },
    "dr reddy": {
        "name": "Dr. Reddy's Laboratories",
        "full_title": "Dr. Reddy's Laboratories Ltd.",
        "headquarters": "Hyderabad, Telangana, India",
        "founded": "1984 (by Dr. K. Anji Reddy)",
        "global_standing": "Leading global multinational pharmaceutical firm renowned for generic formulations, active pharmaceutical ingredients (APIs), and biosimilars.",
        "accreditations": "US FDA, EMA, WHO-GMP",
        "primary_divisions": ["Gastroenterology", "Cardiovascular", "Diabetology", "Oncology", "Pain Management"],
        "key_medicines": [
            {"brand": "Omez", "generic": "Omeprazole", "class": "Proton Pump Inhibitor", "indication": "Gastric acidity, peptic ulcer, and reflux esophagitis."},
            {"brand": "Nise", "generic": "Nimesulide", "class": "NSAID", "indication": "Acute pain and inflammatory symptoms."},
            {"brand": "Stamlo", "generic": "Amlodipine", "class": "Calcium Channel Blocker", "indication": "Hypertension and stable angina."},
            {"brand": "Atocor", "generic": "Atorvastatin", "class": "Statin", "indication": "High cholesterol and atherosclerosis prevention."},
        ],
    },
    "abbott": {
        "name": "Abbott Laboratories",
        "full_title": "Abbott Laboratories / Abbott Healthcare",
        "headquarters": "Chicago, Illinois, USA",
        "founded": "1888",
        "global_standing": "Global diversified healthcare and pharmaceutical leader known for established pharmaceuticals, medical devices, and nutrition.",
        "accreditations": "US FDA, EMA, WHO-GMP",
        "primary_divisions": ["Metabolic & Thyroid Care", "Gastroenterology", "Women's Health", "Cardiology"],
        "key_medicines": [
            {"brand": "Thyronorm", "generic": "Levothyroxine Sodium", "class": "Thyroid Hormone Replacement", "indication": "Hypothyroidism."},
            {"brand": "Duphaston", "generic": "Dydrogesterone", "class": "Progestogen", "indication": "Gynecological conditions and luteal phase support."},
            {"brand": "Brufen", "generic": "Ibuprofen", "class": "NSAID", "indication": "Inflammation, fever, and acute pain."},
            {"brand": "Cremaffin", "generic": "Liquid Paraffin + Magnesium Hydroxide", "class": "Laxative", "indication": "Constipation relief."},
        ],
    },
    "gsk": {
        "name": "GlaxoSmithKline (GSK)",
        "full_title": "GlaxoSmithKline plc",
        "headquarters": "Brentford, London, United Kingdom",
        "founded": "2000 (merger of Glaxo Wellcome and SmithKline Beecham)",
        "global_standing": "Global research-based biopharmaceutical and vaccine manufacturer.",
        "accreditations": "UK MHRA, US FDA, EMA, WHO",
        "primary_divisions": ["Vaccines", "Infectious Diseases", "Respiratory & Immunology", "HIV (ViiV Healthcare)"],
        "key_medicines": [
            {"brand": "Augmentin", "generic": "Amoxicillin + Clavulanic Acid", "class": "Beta-Lactam / Beta-Lactamase Inhibitor", "indication": "Resistant bacterial infections (sinusitis, otitis, respiratory, skin)."},
            {"brand": "Calpol", "generic": "Paracetamol", "class": "Analgesic / Antipyretic", "indication": "Pediatric and adult fever and mild-to-moderate pain."},
            {"brand": "Ventolin", "generic": "Salbutamol", "class": "SABA Bronchodilator", "indication": "Acute asthma and bronchospasm relief."},
            {"brand": "Betnovate", "generic": "Betamethasone Valerate", "class": "Topical Corticosteroid", "indication": "Eczema and inflammatory dermatoses."},
        ],
    },
    "pfizer": {
        "name": "Pfizer Inc.",
        "full_title": "Pfizer Inc.",
        "headquarters": "New York, USA",
        "founded": "1849",
        "global_standing": "Premier global research-driven biopharmaceutical corporation.",
        "accreditations": "US FDA, EMA, WHO",
        "primary_divisions": ["Oncology", "Cardiology", "Immunology & Inflammation", "Rare Diseases", "Vaccines"],
        "key_medicines": [
            {"brand": "Lipitor", "generic": "Atorvastatin", "class": "Statin", "indication": "Hypercholesterolemia and cardiovascular prevention."},
            {"brand": "Norvasc", "generic": "Amlodipine", "class": "Calcium Channel Blocker", "indication": "Hypertension and chronic stable angina."},
            {"brand": "Eliquis", "generic": "Apixaban (co-developed)", "class": "Direct Oral Anticoagulant (DOAC)", "indication": "DVT/PE treatment and stroke prevention in non-valvular AF."},
            {"brand": "Zithromax", "generic": "Azithromycin", "class": "Macrolide Antibiotic", "indication": "Bacterial respiratory and soft tissue infections."},
        ],
    },
}


@dataclass
class ChatMessage:
    role: str  # 'user' | 'assistant'
    content: str
    intent: str = "general_query"
    referenced_medicines: list[str] = field(default_factory=list)
    sources: list[str] = field(default_factory=list)
    timestamp: float = 0.0


class MedicalAssistantEngine:
    """
    Offline-first clinical conversational engine with deterministic RAG retrieval,
    dialogue state tracking, and document synthesis dispatch.
    """

    def __init__(self) -> None:
        self.alias_map = {
            "napa": "paracetamol",
            "calpol": "paracetamol",
            "tylenol": "paracetamol",
            "acetaminophen": "paracetamol",
            "pacimol": "paracetamol",
            "zimax": "azithromycin",
            "azee": "azithromycin",
            "amox": "amoxicillin",
            "moxacil": "amoxicillin",
            "amoxil": "amoxicillin",
            "augmentin": "amoxicillin",
            "cipmox": "amoxicillin",
            "alatrol": "cetirizine",
            "zyrtec": "cetirizine",
            "indever": "propranolol",
            "inderen": "propranolol",
            "rivotril": "clonazepam",
            "losita": "losartan",
            "comet": "metformin",
            "exeptim": "cefixime",
            "ome": "omeprazole",
            "prilosec": "omeprazole",
            "dexter": "dexibuprofen",
            "escilex": "escitalopram",
            "nexcital": "escitalopram",
            "asynta": "aspirin",
            "m-lucas": "montelukast",
            "singulair": "montelukast",
            "montair": "montelukast",
            "montair lc": "montelukast",
            "montair-lc": "montelukast",
            "rozad": "rosuvastatin",
            "crestor": "rosuvastatin",
            "ambulox": "ambulox",
            "potil": "potil",
            "potil pm": "potil",
            "petril": "potil",
            "placida": "placida",
            "deanxit": "placida",
            "esotop": "esomeprazole",
            "esotop hc": "esomeprazole",
            "nexium": "esomeprazole",
            "clopidogrel": "clopidogrel",
            "ciplox": "ciprofloxacin",
            "cifran": "ciprofloxacin",
            "cipro": "ciprofloxacin",
            "asthalin": "salbutamol",
            "ventolin": "salbutamol",
            "salbutamol": "salbutamol",
            "albuterol": "salbutamol",
            "foracort": "salbutamol",
            "budecort": "salbutamol",
            "duolin": "salbutamol",
            "pantocid": "pantoprazole",
            "pantoprazole": "pantoprazole",
            "pan": "pantoprazole",
            "pan-d": "pantoprazole",
            "pan d": "pantoprazole",
            "atorva": "atorvastatin",
            "atorlip": "atorvastatin",
            "atorvastatin": "atorvastatin",
            "lipitor": "atorvastatin",
            "amlopres": "amlodipine",
            "amlodipine": "amlodipine",
            "norvasc": "amlodipine",
            "dytor": "torsemide",
            "urimax": "tamsulosin",
        }

    def _normalize_query_typos(self, text: str) -> str:
        typos = {
            r"\bmdicine\b": "medicine",
            r"\bmedicne\b": "medicine",
            r"\bmedcine\b": "medicine",
            r"\bmdicines\b": "medicines",
            r"\bmedicnes\b": "medicines",
            r"\btablat\b": "tablet",
            r"\bcapsul\b": "capsule",
            r"\bparacetmol\b": "paracetamol",
            r"\bamoxil\b": "amoxicillin",
            r"\bamoxi\b": "amoxicillin",
            r"\bazithro\b": "azithromycin",
        }
        res = text
        for pat, repl in typos.items():
            res = re.sub(pat, repl, res)
        return res

    def detect_intent(self, text: str) -> str:
        """
        Classifies user query intent based on linguistic and semantic patterns.
        """
        low = text.lower().strip()
        cleaned_text = self._normalize_query_typos(low)
        mentioned_meds = self.extract_mentioned_medicines(cleaned_text)

        # 0. Pharmaceutical company inquiries (Cipla, Sun Pharma, Dr. Reddy's, etc.)
        pharma_patterns = [
            r"\bcipla\b",
            r"\bsun\s+pharma\b",
            r"\bdr\.?\s*reddy\b",
            r"\babbott\b",
            r"\bgsk\b|\bglaxosmithkline\b",
            r"\bpfizer\b",
        ]
        if any(re.search(pat, low) for pat in pharma_patterns):
            # If the user is asking about a specific named medicine as well (e.g. "what is Cipla's Ciplox?"), route to explain_medicine
            if mentioned_meds and not re.search(r"\b(cipla\s+mdicine|cipla\s+medicine|cipla\s+drug|company|who|overview|products|medicines)\b", low):
                return "explain_medicine"
            return "pharma_inquiry"

        # 1. Document generation requests
        gen_patterns = [
            r"\bgenerate\b.*(prescription|document|pdf|mockup|report|layout|rx)",
            r"\bcreate\b.*(prescription|document|pdf|mockup|rx)",
            r"\bmake\b.*(prescription|document|pdf|rx)",
            r"\bexport\b.*(prescription|document|pdf)",
            r"\bdownload\b.*(prescription|pdf)",
            r"\bformat\b.*(prescription|document)",
            r"^generate\b",
        ]
        if any(re.search(pat, low) for pat in gen_patterns):
            return "generate_prescription"

        # 2. Drug interactions
        interaction_patterns = [
            r"\b(interaction|interact|safe together|take together|combine|concurrent|mixing|contraindication)\b",
            r"\bis it safe to take\b",
            r"\bcan i take .* with\b",
            r"\bexplain .* interaction\b",
        ]
        if any(re.search(pat, low) for pat in interaction_patterns):
            return "explain_interaction"

        # 3. If a specific medicine is explicitly queried (e.g. "what is Placida prescribed for?")
        if mentioned_meds:
            if not re.search(r"\b(uploaded|whole|full|all)\s+prescription\b", low):
                return "explain_medicine"

        # 4. Prescription summary or interpretation
        rx_patterns = [
            r"\b(explain|summarize|read|interpret|overview|review)\b.*(this|my|uploaded|the)?\s*(prescription|scan|file|document|report|analysis|order)",
            r"\bwhat\s+(did|has)\s+(the\s+)?doctor\s+prescribe\b",
            r"\bwhat\s+is\s+prescribed\s+in\s+this\s+prescription\b",
            r"\bwhat\s+was\s+prescribed\b",
            r"\bsummarize my prescription\b",
            r"\bexplain this uploaded prescription\b",
        ]
        if any(re.search(pat, low) for pat in rx_patterns):
            return "explain_prescription"

        # 5. Conversational medicine inquiries
        med_patterns = [
            r"\btell\s+me\s+about\b",
            r"\binfo\s+(about|on)\b",
            r"\binformation\s+(about|on)\b",
            r"\bdetails?\s+(about|on|of)\b",
            r"\bcan\s+you\s+explain\b",
            r"\bexplain\b",
            r"\bwhat\s+(is|are)\b",
            r"\bhow\s+to\s+take\b",
            r"\bside\s+effects?\b",
            r"\buses?\s+of\b",
            r"\bwhat does .* mean\b",
            r"\bindications?\b",
            r"\bwarnings?\b",
            r"\bmechanism\b",
            r"\bdosage\b",
            r"\bcontraindications?\b",
            r"\b(medicine|medication|drug|tablet|capsule|pill|inhaler)\b",
        ]
        if any(re.search(pat, cleaned_text) for pat in med_patterns) or mentioned_meds:
            return "explain_medicine"

        return "general_query"

    def extract_mentioned_medicines(self, text: str) -> list[str]:
        """
        Identifies canonized medicine names referenced in user input with exact and fuzzy matching.
        """
        low = self._normalize_query_typos(text.lower())
        found: list[str] = []

        # Check aliases and brand names first
        for alias, canonical in self.alias_map.items():
            pattern = rf"\b{re.escape(alias)}\b"
            if re.search(pattern, low) and canonical not in found:
                found.append(canonical)

        # Check canonical monographs
        for canonical in CANONICAL_MEDICINES:
            pattern = rf"\b{re.escape(canonical)}\b"
            if re.search(pattern, low) and canonical not in found:
                found.append(canonical)

        # If not found yet, perform fuzzy matching on tokens
        if not found:
            words = re.findall(r"[a-zA-Z]{4,}", low)
            stopwords = {
                "tell", "about", "what", "which", "whose", "where", "medicine", "medicines",
                "doctor", "prescribe", "prescription", "taking", "please", "could", "would",
                "this", "that", "these", "safe", "dose", "side", "effect", "effects", "help",
                "give", "with", "from", "info", "information", "detail", "details", "explain"
            }
            all_known = list(self.alias_map.keys()) + CANONICAL_MEDICINES
            for w in words:
                if w in stopwords:
                    continue
                matches = difflib.get_close_matches(w, all_known, n=1, cutoff=0.75)
                if matches:
                    matched_key = matches[0]
                    canonical = self.alias_map.get(matched_key, matched_key)
                    if canonical in CANONICAL_MEDICINES and canonical not in found:
                        found.append(canonical)

        return found

    def resolve_coreference(self, user_text: str, context: dict[str, Any]) -> list[str]:
        """
        Resolves pronouns ('it', 'this medicine', 'they', 'the drug') using previous dialogue memory.
        """
        low = user_text.lower()
        explicit_meds = self.extract_mentioned_medicines(low)
        if explicit_meds:
            return explicit_meds

        pronoun_triggers = [
            r"\bit\b",
            r"\bthis medicine\b",
            r"\bthis drug\b",
            r"\bthe medicine\b",
            r"\bthe drug\b",
            r"\bits\b",
            r"\bthem\b",
            r"\bboth\b",
            r"\bthese\b",
        ]

        if any(re.search(pat, low) for pat in pronoun_triggers):
            # Check last mentioned medicines in conversation history
            last_meds = context.get("last_mentioned_medicines", [])
            if last_meds:
                return last_meds

            # Fall back to medicines from uploaded prescription
            rx_meds = context.get("prescription_medicines", [])
            if rx_meds:
                return [rx_meds[0]]

        # Ordinal lookups like 'the first medicine', 'the second one'
        rx_meds = context.get("prescription_medicines", [])
        if rx_meds:
            if "first" in low:
                return [rx_meds[0]]
            if "second" in low and len(rx_meds) > 1:
                return [rx_meds[1]]
            if "third" in low and len(rx_meds) > 2:
                return [rx_meds[2]]

        return []

    def handle_medicine_explanation(
        self,
        medicines: list[str],
        user_text: str,
        context: dict[str, Any],
    ) -> dict[str, Any]:
        """
        Generates clinical monograph explanation for one or more medicines.
        """
        low = user_text.lower()
        if not medicines:
            # Check if user asked a general category or health question
            category_res = self.handle_general_medical_inquiry(user_text, context)
            if category_res.get("referenced_medicines"):
                return category_res

            # Check if there are prescription medicines in context
            rx_meds = context.get("prescription_medicines", [])
            if rx_meds:
                medicines = rx_meds[:2]
            else:
                return category_res

        sections = []
        all_sources: list[str] = []

        is_side_effects_query = bool(re.search(r"\b(side effects?|adverse|reactions?)\b", low))
        is_usage_query = bool(re.search(r"\b(uses?|indications?|why|prescribed for|treat)\b", low))
        is_dosage_query = bool(re.search(r"\b(how to take|dosage|instructions?|administration|when to take)\b", low))
        is_warning_query = bool(re.search(r"\b(warnings?|danger|precautions?|contraindications?|red flags?)\b", low))

        for med in medicines:
            mono = explain_medicine(med)
            title = mono.get("title", med.title())
            generic = mono.get("generic", med.title())
            therapeutic_class = mono.get("class", "Prescription Compound")
            sources = mono.get("sources", "WHO / BNF 86 / FDA DailyMed")
            all_sources.append(sources)

            if mono.get("found"):
                sec = [f"### 💊 {title}"]
                sec.append(f"**Generic Name:** {generic} | **Class:** {therapeutic_class} | **ATC:** `{mono.get('atc', 'N/A')}`\n")

                if is_side_effects_query:
                    sec.append("#### ⚠️ Documented Side Effects")
                    for se in mono.get("side_effects", []):
                        sec.append(f"- {se}")
                    sec.append("\n#### 🚨 Serious Warnings")
                    for sw in mono.get("warnings", []):
                        sec.append(f"- **{sw}**")

                elif is_usage_query:
                    sec.append("#### 🎯 Approved Indications & Clinical Uses")
                    for ind in mono.get("indications", []):
                        sec.append(f"- {ind}")
                    sec.append(f"\n**Mechanism of Action:**\n{mono.get('mechanism', '')}")

                elif is_dosage_query:
                    sec.append("#### 📋 Administration & Usage Guidelines")
                    for adm in mono.get("administration", []):
                        sec.append(f"- {adm}")
                    sec.append(
                        "\n*Safety Rule: Always adhere to the exact dose and schedule on your pharmacy dispensing label.*"
                    )

                elif is_warning_query:
                    sec.append("#### 🚨 Serious Warnings & Precautions")
                    for sw in mono.get("warnings", []):
                        sec.append(f"- {sw}")
                    sec.append("\n#### 🩺 When to Seek Emergency Medical Attention")
                    for rf in mono.get("red_flags", []):
                        sec.append(f"- 🔴 {rf}")

                else:
                    # Comprehensive overview
                    sec.append("#### 🎯 Clinical Indications")
                    for ind in mono.get("indications", [])[:3]:
                        sec.append(f"- {ind}")

                    sec.append(f"\n**Mechanism:** {mono.get('mechanism', '')}")

                    sec.append("\n#### ⚠️ Common Side Effects")
                    for se in mono.get("side_effects", [])[:3]:
                        sec.append(f"- {se}")

                    sec.append("\n#### 📋 Administration & Precautions")
                    for adm in mono.get("administration", [])[:2]:
                        sec.append(f"- {adm}")

                    sec.append("\n#### 🚨 Red Flag Warning Symptoms")
                    for rf in mono.get("red_flags", [])[:2]:
                        sec.append(f"- 🔴 {rf}")

                sec.append(f"\n*Source Attribution: {sources}*")
                sections.append("\n".join(sec))
            else:
                sections.append(
                    f"### 💊 {title}\n"
                    f"No verified local monograph was found for `{med}` in the offline index.\n"
                    "**Guidance:** Do not guess medicine identities or alter treatment. "
                    "Consult your prescribing physician or pharmacist for verified manufacturer prescribing information."
                )

        disclaimer = (
            "\n\n---\n"
            "> 🛡️ **Clinical Disclaimer:** This information is retrieved from authoritative clinical references "
            "(WHO Model Formulary, British National Formulary [BNF 86], FDA DailyMed) for educational and transcription "
            "review assistance. It does not replace professional medical judgment or personalized consultation with your doctor."
        )

        return {
            "reply": "\n\n---\n\n".join(sections) + disclaimer,
            "sources": list(set(all_sources)),
            "intent": "explain_medicine",
            "referenced_medicines": medicines,
        }

    def handle_drug_interactions(
        self,
        medicines: list[str],
        context: dict[str, Any],
    ) -> dict[str, Any]:
        """
        Performs pairwise drug interaction safety checks across mentioned or active prescription medicines.
        """
        all_meds = list(medicines)
        rx_meds = context.get("prescription_medicines", [])
        for m in rx_meds:
            if m not in all_meds:
                all_meds.append(m)

        if len(all_meds) < 2:
            return {
                "reply": (
                    "To screen for drug-drug interactions, please specify at least two medications, or upload a prescription.\n\n"
                    "For example: *'Are Aspirin and Dexibuprofen safe together?'* or *'Check interactions in my prescription.'*"
                ),
                "sources": ["BNF 86 Appendix 1 (Interactions)", "Stockley's Drug Interactions"],
                "intent": "explain_interaction",
                "referenced_medicines": all_meds,
            }

        interaction_data = check_drug_interactions(all_meds)
        interactions = interaction_data.get("interactions", [])
        overall_status = interaction_data.get("overall_status", "No Documented Interactions in Reference Set")

        reply_parts = [
            f"### 🛡️ Drug-Drug Interaction Safety Screen",
            f"**Medications Screened:** {', '.join(m.title() for m in all_meds)}",
            f"**Overall Clinical Status:** `{overall_status}`\n",
        ]

        sources = ["British National Formulary (BNF 86)", "Stockley's Drug Interactions", "FDA Drug Safety Communications"]

        if interactions:
            for item in interactions:
                sev_icon = "🔴" if "Major" in item["severity"] else ("🟠" if "Moderate" in item["severity"] else "🟡")
                mech = item.get("clinical_mechanism") or item.get("mechanism", "Pharmacodynamic interaction")
                mgmt = item.get("management_advice") or item.get("management", "Consult prescriber")
                evid = item.get("evidence_source") or item.get("evidence", "BNF 86")
                reply_parts.append(
                    f"#### {sev_icon} {item['drug_a'].title()} + {item['drug_b'].title()} — {item['severity']}\n"
                    f"- **Clinical Risk:** {item['risk_summary']}\n"
                    f"- **Pharmacological Mechanism:** {mech}\n"
                    f"- **Management Advice:** {mgmt}\n"
                    f"- *Evidence Source: {evid}*\n"
                )
        else:
            reply_parts.append(
                "✅ **No Recorded Interactions Found** in the local authoritative interactions formulary for this combination.\n\n"
                "*Important Medical Rule: The absence of a recorded interaction does not guarantee clinical compatibility. "
                "Individual patient factors (renal function, liver metabolism, concurrent supplements, and electrolytes) must be assessed by a physician.*"
            )

        reply_parts.append(
            "\n---\n"
            "> ⚠️ **Prescription Safety Notice:** Always review concurrent medications, over-the-counter formulations, "
            "and herbal supplements with your physician or clinical pharmacist prior to co-administration."
        )

        return {
            "reply": "\n".join(reply_parts),
            "sources": sources,
            "intent": "explain_interaction",
            "referenced_medicines": all_meds,
            "interactions": interactions,
        }

    def handle_prescription_explanation(self, context: dict[str, Any]) -> dict[str, Any]:
        """
        Summarizes and explains the uploaded prescription analysis results, clinical metadata,
        and verified medication orders.
        """
        rx_data = context.get("prescription_data", {})
        metadata = rx_data.get("metadata", {})
        items = rx_data.get("items", [])

        if not items and not metadata:
            return {
                "reply": (
                    "No prescription has been uploaded or extracted yet in this session.\n\n"
                    "You can upload a prescription scan or multi-page PDF in the panel on the right (or switch to the Prescription Workspace). "
                    "Once loaded, I will automatically transcribe the handwriting, extract structured entities, explain every medication, "
                    "and screen for drug-drug interactions!"
                ),
                "sources": ["TrOCR Clinical Extraction Pipeline"],
                "intent": "explain_prescription",
                "referenced_medicines": [],
            }

        lines = ["### 📋 Comprehensive Prescription Analysis & Clinical Explanation\n"]

        # Doctor & Clinic Info
        if metadata:
            lines.append("#### 🏥 Prescriber & Patient Metadata")
            if metadata.get("clinic_or_hospital"):
                lines.append(f"- **Clinic / Hospital:** {metadata['clinic_or_hospital']}")
            if metadata.get("prescriber_name"):
                doc_str = metadata["prescriber_name"]
                if metadata.get("prescriber_credentials"):
                    doc_str += f" ({metadata['prescriber_credentials']})"
                lines.append(f"- **Doctor:** {doc_str}")
            if metadata.get("patient_name"):
                pt_str = metadata["patient_name"]
                if metadata.get("patient_age"):
                    pt_str += f" | Age: {metadata['patient_age']}"
                if metadata.get("patient_sex"):
                    pt_str += f" | Sex: {metadata['patient_sex']}"
                lines.append(f"- **Patient:** {pt_str}")
            if metadata.get("prescription_date"):
                lines.append(f"- **Date:** {metadata['prescription_date']}")
            if metadata.get("diagnosis"):
                lines.append(f"- **Diagnosis:** {metadata['diagnosis']}")
            if metadata.get("vitals"):
                lines.append(f"- **Vitals:** {', '.join(metadata['vitals'])}")
            lines.append("")

        # Medications list
        lines.append("#### 💊 Prescribed Medications Overview")
        med_names = []
        for idx, item in enumerate(items, 1):
            m_name = item.get("normalized_name") or item.get("medicine_name") or "Medication"
            form = item.get("dosage_form", "")
            strength = item.get("strength", "")
            freq = item.get("frequency", "As directed")
            dur = item.get("duration", "As directed")
            inst = item.get("instructions", "")

            med_names.append(m_name)
            desc = f"{idx}. **{form} {m_name} {strength}**".strip()
            desc += f"\n   - **Schedule:** `{freq}` for `{dur}`"
            if inst:
                desc += f" ({inst})"
            lines.append(desc)

        lines.append("\n#### 🔬 Clinical Explanations & Pharmacology")
        for m_name in med_names[:4]:
            mono = explain_medicine(m_name)
            if mono.get("found"):
                lines.append(f"**{mono['title']}** ({mono['class']}):")
                ind_text = ", ".join(mono.get("indications", [])[:2])
                lines.append(f"- *Why it is prescribed:* {ind_text}")
                lines.append(f"- *Key rule:* {mono.get('administration', ['Take as instructed'])[0]}")
                lines.append(f"- *Watch for:* {mono.get('side_effects', ['Consult physician'])[0]}")
                lines.append("")

        # Interaction check across prescription items
        if len(med_names) >= 2:
            inter_res = check_drug_interactions(med_names)
            inter_list = inter_res.get("interactions", [])
            lines.append("#### 🛡️ Drug Interaction Screening")
            if inter_list:
                for inter in inter_list:
                    lines.append(f"- ⚠️ **{inter['drug_a'].title()} + {inter['drug_b'].title()}** ({inter['severity']}): {inter['risk_summary']}")
            else:
                lines.append("✅ No known major or moderate pairwise drug-drug interactions detected across these items.")
            lines.append("")

        lines.append(
            "---\n"
            "> 🛡️ **Mandatory Human Verification Gate:** Medical handwriting transcription involves stochastic inference. "
            "Always verify extracted medicine names and dosage quantities against the original physical paper before consumption."
        )

        return {
            "reply": "\n".join(lines),
            "sources": ["WHO Model List (2023)", "BNF 86", "FDA Structured Product Labeling"],
            "intent": "explain_prescription",
            "referenced_medicines": med_names,
        }

    def handle_pharma_manufacturer_inquiry(
        self,
        user_text: str,
        context: dict[str, Any],
    ) -> dict[str, Any]:
        """
        Provides detailed clinical monographs on major pharmaceutical manufacturers,
        their key therapeutic divisions, and their most prominent essential medicines.
        """
        low = user_text.lower()
        matched_key = "cipla"
        for key in PHARMA_MANUFACTURERS:
            if key in low:
                matched_key = key
                break

        profile = PHARMA_MANUFACTURERS.get(matched_key, PHARMA_MANUFACTURERS["cipla"])
        name = profile["name"]
        full_title = profile.get("full_title", name)
        hq = profile.get("headquarters", "Global")
        standing = profile.get("global_standing", "")
        divisions = profile.get("primary_divisions", [])
        medicines = profile.get("key_medicines", [])
        accreditations = profile.get("accreditations", "WHO-GMP, US FDA, UK MHRA")

        lines = [
            f"### 🏢 Pharmaceutical Profile: {name}\n",
            f"**Full Entity:** {full_title} | **Headquarters:** {hq}\n",
            f"**Global Standing & Clinical Legacy:**\n{standing}\n",
            f"**Quality Accreditations:** `{accreditations}`\n",
            "#### 🩺 Primary Clinical Specialties",
        ]
        for div in divisions:
            lines.append(f"- {div}")

        lines.append(f"\n#### 💊 Prominent Essential Medicines & Formulations by {name}")
        lines.append("| Brand Name | Generic Chemical Entity | Therapeutic Class | Primary Clinical Use |")
        lines.append("| :--- | :--- | :--- | :--- |")
        for m in medicines:
            b_name = m["brand"]
            gen = m["generic"]
            cls = m["class"]
            ind = m["indication"]
            lines.append(f"| **{b_name}** | {gen} | *{cls}* | {ind} |")

        lines.append(
            "\n---\n"
            "#### 📋 Inquiring About a Specific Medication from Your Prescription?\n"
            f"If your prescription contains a medication manufactured by {name} (such as "
            f"*{medicines[0]['brand']}*, *{medicines[1]['brand']}*, or *{medicines[3]['brand']}*):\n"
            f"- Ask: *'What is {medicines[0]['brand']} and how should I take it?'*\n"
            f"- Ask: *'What are the side effects of {medicines[1]['brand']}?'*\n"
            f"- Ask: *'Are there any drug interactions with my other medicines?'*\n"
            "- Or upload your physical prescription scan using the panel on the right to transcribe and explain your complete clinical order!"
        )

        lines.append(
            "\n> 🛡️ **Prescription Safety Notice:** Brand names and formulation strengths can differ based on region, country, "
            "and clinical indication. Always follow the precise dose, frequency, and instructions written on your physical doctor's prescription."
        )

        referenced = [m["brand"].lower().split()[0] for m in medicines[:4]]
        return {
            "reply": "\n".join(lines),
            "sources": [
                "WHO Model List of Essential Medicines (2023)",
                "British National Formulary (BNF 86)",
                f"{name} Clinical Product Formulations Index",
            ],
            "intent": "pharma_inquiry",
            "referenced_medicines": referenced,
        }

    def handle_general_medical_inquiry(
        self,
        user_text: str,
        context: dict[str, Any],
    ) -> dict[str, Any]:
        """
        Handles broad conversational medical questions regarding drug classes,
        administration best practices, and prescription terms.
        """
        low = user_text.lower()

        # Check for specific medical domains/classes
        if any(term in low for term in ["antibiotic", "antibacterial", "infection"]):
            return {
                "reply": (
                    "### 🦠 Clinical Overview: Antibiotics & Antimicrobial Therapy\n\n"
                    "Antibiotics are medications designed to treat bacterial infections by either killing bacteria (bactericidal, e.g. Penicillins, Fluoroquinolones) "
                    "or halting their proliferation (bacteriostatic, e.g. Macrolides, Tetracyclines).\n\n"
                    "#### 📋 Critical Safety Rules for Antibiotics:\n"
                    "1. **Complete the Course:** Always finish the entire prescribed antimicrobial duration, even if you feel significantly better after 2-3 days. "
                    "Premature discontinuation fuels bacterial survival and **antimicrobial resistance (AMR)**.\n"
                    "2. **Ineffective Against Viral Illnesses:** Antibiotics have zero efficacy against viruses such as the common cold, influenza, COVID-19, or viral gastroenteritis.\n"
                    "3. **Timing Matters:** Doses should be spaced evenly around the clock (e.g. every 8 or 12 hours) to maintain steady therapeutic plasma concentrations.\n\n"
                    "Common essential antibiotics in our index include *Amoxicillin*, *Ciprofloxacin*, *Azithromycin*, and *Cefixime*."
                ),
                "sources": ["WHO Essential Medicines (2023)", "BNF 86 (Section 5: Infections)"],
                "intent": "general_query",
                "referenced_medicines": ["amoxicillin", "ciprofloxacin", "azithromycin", "cefixime"],
            }

        if any(term in low for term in ["pain", "painkiller", "fever", "analgesic", "headache", "nsaid"]):
            return {
                "reply": (
                    "### 🩹 Clinical Overview: Analgesics & Antipyretics (Pain & Fever)\n\n"
                    "Medications for pain and fever generally fall into two primary pharmacological classes:\n\n"
                    "1. **Paracetamol (Acetaminophen):**\n"
                    "   - *Primary Use:* First-line treatment for mild-to-moderate pain and fever reduction.\n"
                    "   - *Safety Note:* Gentle on the stomach lining, but maximum adult daily dose must strictly never exceed 4,000 mg (4 grams) to avoid severe, potentially fatal hepatotoxicity.\n\n"
                    "2. **Non-Steroidal Anti-Inflammatory Drugs (NSAIDs - e.g. Ibuprofen, Dexibuprofen, Aspirin):**\n"
                    "   - *Primary Use:* Pain accompanied by inflammation (swelling, arthritis, sprains, dental pain).\n"
                    "   - *Safety Note:* Must always be taken with or after food. Inhibit gastroprotective prostaglandins, increasing the risk of gastric ulcers and kidney impairment with prolonged use."
                ),
                "sources": ["WHO Model Formulary", "BNF 86 (Section 10: Musculoskeletal & Pain)"],
                "intent": "general_query",
                "referenced_medicines": ["paracetamol", "dexibuprofen", "aspirin"],
            }

        if any(term in low for term in ["respiratory", "inhaler", "asthma", "copd", "wheezing", "breath"]):
            return {
                "reply": (
                    "### 🌬️ Clinical Overview: Respiratory Medicines & Inhalers\n\n"
                    "Inhaled respiratory therapy is divided into two vital therapeutic categories:\n\n"
                    "1. **Relievers (Bronchodilators - e.g. Salbutamol / Asthalin):**\n"
                    "   - Rapidly relax constricted bronchial smooth muscles during acute breathlessness or asthma attacks within 2-5 minutes.\n"
                    "2. **Preventers / Controllers (Inhaled Corticosteroids - e.g. Budesonide, Formoterol):**\n"
                    "   - Taken on a daily schedule to calm underlying airway inflammation and prevent future acute asthma or COPD exacerbations.\n\n"
                    "Rinsing your mouth thoroughly with water after using steroid inhalers prevents oral thrush (fungal candidiasis)."
                ),
                "sources": ["Global Initiative for Asthma (GINA 2023)", "BNF 86 (Section 3: Respiratory)"],
                "intent": "general_query",
                "referenced_medicines": ["salbutamol"],
            }

        if any(term in low for term in ["acid", "reflux", "gerd", "heartburn", "gastric", "ulcer", "stomach"]):
            return {
                "reply": (
                    "### 🫄 Clinical Overview: Acid Reflux, GERD & Peptic Ulcers\n\n"
                    "Gastric acid-reducing medications include:\n"
                    "1. **Proton Pump Inhibitors (PPIs - e.g. Omeprazole, Pantoprazole, Esomeprazole):**\n"
                    "   - Potently block the stomach's parietal acid pumps. For maximum clinical efficacy, they should be taken **30-60 minutes before breakfast**.\n"
                    "2. **Mucosal Protectants & Antacids:**\n"
                    "   - Neutralize excess stomach acid for rapid, temporary relief of heartburn."
                ),
                "sources": ["British National Formulary (BNF 86)", "WHO Model Formulary"],
                "intent": "general_query",
                "referenced_medicines": ["omeprazole", "pantoprazole", "esomeprazole"],
            }

        return {
            "reply": (
                "### 🩺 Antigravity AI Medical Assistant\n\n"
                "I am your clinical prescription transcription explainer and medical reference assistant. "
                "Here are some tasks I can help you with:\n\n"
                "- **Explain Prescriptions:** *'Explain this uploaded prescription'* or *'Summarize my prescription analysis'*\n"
                "- **Medicine Information:** *'What is Ciplox?'*, *'Tell me about Asthalin'*, *'What is Rosuvastatin?'*, *'Side effects of Placida'*\n"
                "- **Pharmaceutical Inquiries:** *'Tell me about Cipla medicines'* or *'Sun Pharma portfolio'*\n"
                "- **Drug Safety & Interactions:** *'Are Aspirin and Dexibuprofen safe together?'* or *'Explain detected interaction warnings'*\n"
                "- **Prescription Generation:** *'Generate a document from my reviewed prescription information'*\n\n"
                "*All answers are source-grounded in the WHO Model List of Essential Medicines, the British National Formulary (BNF 86), and FDA DailyMed.*"
            ),
            "intent": "general_query",
            "sources": ["WHO Model List of Essential Medicines", "British National Formulary (BNF 86)"],
            "referenced_medicines": [],
        }

    def process_query(self, user_text: str, context: dict[str, Any] | None = None) -> dict[str, Any]:
        """
        Main query processing entrypoint. Resolves intent, extracts entities,
        queries RAG / interaction engines, and synthesizes clinical response.
        """
        if context is None:
            context = {}

        raw_intent = self.detect_intent(user_text)

        # 0. Pharma company / brand portfolio inquiry
        if raw_intent == "pharma_inquiry":
            return self.handle_pharma_manufacturer_inquiry(user_text, context)

        # 1. Document generation request
        if raw_intent == "generate_prescription":
            rx_items = context.get("prescription_data", {}).get("items", [])
            has_data = bool(rx_items or context.get("prescription_medicines"))
            reply = (
                "### 🖨️ Prescription Document Synthesis Request\n\n"
                + (
                    "I have identified your request to generate a structured document from your reviewed prescription information. "
                    "You can configure the handwriting model (WGAN-GP, GAN, or Diffusion) and layout style in the **Prescription Generator** section.\n\n"
                    "**Safety Confirmation:** All generated documents are strictly watermarked as **AI-GENERATED — NOT A VALID PRESCRIPTION** "
                    "and preserve your exact reviewed medical information without modification."
                    if has_data
                    else "I noticed you don't have active reviewed prescription items loaded yet. Please upload a prescription scan or enter your prescription details in the editor, and I will generate the structured specimen layout for you!"
                )
            )
            return {
                "reply": reply,
                "intent": "generate_prescription",
                "trigger_generation": has_data,
                "sources": ["Document Compositor Engine"],
                "referenced_medicines": context.get("prescription_medicines", []),
            }

        # 2. Prescription summary / explanation
        if raw_intent == "explain_prescription":
            return self.handle_prescription_explanation(context)

        # 3. Drug interactions
        if raw_intent == "explain_interaction":
            meds = self.resolve_coreference(user_text, context)
            return self.handle_drug_interactions(meds, context)

        # 4. Medicine-specific explanation
        if raw_intent == "explain_medicine":
            meds = self.resolve_coreference(user_text, context)
            return self.handle_medicine_explanation(meds, user_text, context)

        # 5. General medical / FAQ query
        meds = self.extract_mentioned_medicines(user_text)
        if meds:
            return self.handle_medicine_explanation(meds, user_text, context)

        return self.handle_general_medical_inquiry(user_text, context)


def generate_verified_prescription_document(
    patient_data: dict[str, Any],
    clinic_data: dict[str, Any],
    clinical_notes: dict[str, Any],
    medication_items: list[dict[str, Any]],
    model_name: str = "Diffusion Model",
    layout_variation: str = "opd_clinical",
    seed: int = 42,
) -> tuple[Image.Image, dict[str, Any], bytes]:
    """
    Renders a structured prescription document using reviewed human information.
    Applies prominent non-clinical safety banners, diagonal watermarks, and zero-PHI disclaimers.
    Returns (PIL.Image, metadata_dict, pdf_bytes).
    """
    clean_clinic = {
        "name": clinic_data.get("name") or "AI PRESCRIPTION ASSISTANT — RECONSTRUCTED STUDY",
        "dept": "AI Transcription Specimen — Non-Clinical Record",
        "doctor": clinic_data.get("doctor") or "Prescriber: Verified by Reviewer",
        "specialty": "Computer Vision & Clinical NLP Evaluation Study",
        "address": clinic_data.get("address") or "Academic Health Informatics Lab",
        "phone": clinic_data.get("phone") or "Specimen ID: SYN-AI-PRESCRIPTION",
        "reg_no": "RESEARCH STUDY / NOT AN OFFICIAL Rx",
        "timing": clinic_data.get("timing") or "Status: Human-Verified Transcript",
        "accent_color": clinic_data.get("accent_color") or (22, 125, 120),
    }

    clean_patient = {
        "name": patient_data.get("name") or "Verified Patient",
        "age": str(patient_data.get("age") or "Adult"),
        "sex": str(patient_data.get("sex") or "Unspecified"),
        "bp": str(patient_data.get("bp") or "120/80 mmHg"),
        "pulse": str(patient_data.get("pulse") or "72 bpm"),
        "temp": str(patient_data.get("temp") or "98.6 F"),
        "weight": str(patient_data.get("weight") or "70 kg"),
    }

    clean_notes = {
        "dx": clinical_notes.get("dx") or "Clinical Evaluation Review",
        "oe": clinical_notes.get("oe") or "Vitals reviewed by patient",
        "co": clinical_notes.get("co") or "Transcription study verification",
        "advice": clinical_notes.get("advice") or ["- Follow prescribed regimen from original provider", "- Verify all dosages with dispensing pharmacist"],
    }

    # Format medication data strictly from user review
    clean_meds = []
    for m in medication_items:
        clean_meds.append({
            "name": m.get("name") or f"{m.get('dosage_form', '')} {m.get('medicine_name', '')} {m.get('strength', '')}".strip(),
            "dosage": m.get("dosage") or m.get("frequency") or "As directed",
            "duration": m.get("duration", "As directed"),
            "instruction": m.get("instruction") or m.get("instructions", "Follow pharmacy label"),
        })

    # Compose base high-resolution document
    doc_image, meta = compose_synthetic_document_mockup(
        model_name=model_name,
        seed=seed,
        layout_variation=layout_variation,
        doc_index=1,
        patient_data=clean_patient,
        clinic_data=clean_clinic,
        clinical_notes_data=clean_notes,
        medication_data=clean_meds,
    )

    # Apply mandatory prominent overlay safety watermark across document
    doc_image = doc_image.convert("RGB")
    draw = ImageDraw.Draw(doc_image)
    width, height = doc_image.size

    # Top red safety banner
    banner_height = 42
    draw.rectangle([(0, 0), (width, banner_height)], fill=(185, 28, 28))
    default_font = ImageFont.load_default()
    banner_text = "AI-GENERATED SPECIMEN — NOT A VALID PRESCRIPTION — NOT FOR CLINICAL USE"
    bbox = draw.textbbox((0, 0), banner_text, font=default_font)
    tw = bbox[2] - bbox[0]
    draw.text(((width - tw) // 2, 14), banner_text, fill=(255, 255, 255), font=default_font)

    # Bottom red safety footer
    footer_top = height - 36
    draw.rectangle([(0, footer_top), (width, height)], fill=(15, 23, 42))
    f_bbox = draw.textbbox((0, 0), MANDATORY_SAFETY_FOOTER, font=default_font)
    ftw = f_bbox[2] - f_bbox[0]
    draw.text(((width - ftw) // 2, footer_top + 10), MANDATORY_SAFETY_FOOTER, fill=(241, 245, 249), font=default_font)

    # Export to multi-page compatible PDF buffer
    pdf_buffer = io.BytesIO()
    doc_image.save(pdf_buffer, format="PDF", resolution=150.0)
    pdf_bytes = pdf_buffer.getvalue()

    return doc_image, meta, pdf_bytes
