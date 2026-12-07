"""
Prescription Information Extraction and Medicine Normalization Engine.
Extracts clinical prescription entities (medicine, strength, form, frequency, duration,
route, instructions, prescriber, date) and matches medicine names against an authoritative
reference dictionary using fuzzy similarity scoring with human-in-the-loop verification.

IMPORTANT SAFETY CONSTRAINTS:
- Never silently replace an unclear medicine name with a guessed name.
- Do NOT infer missing dosages, frequencies, or treatment durations.
- Ambiguous medicine names must display the original OCR text and offer possible matches
  supported by the reference data for manual human verification.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from difflib import SequenceMatcher
from typing import Any


@dataclass
class ExtractedPrescriptionItem:
    raw_text: str
    medicine_name: str
    normalized_name: str | None
    generic_name: str | None
    match_confidence: float
    status: str  # 'Verified Exact', 'Likely Match', 'Uncertain / Review Needed'
    dosage_form: str
    strength: str
    frequency: str
    duration: str
    route: str
    instructions: str
    candidate_matches: list[dict[str, Any]] = field(default_factory=list)
    user_confirmed: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PrescriptionMetadata:
    prescriber_name: str | None = None
    prescriber_credentials: str | None = None
    registration_number: str | None = None
    clinic_or_hospital: str | None = None
    prescriber_contact: str | None = None
    clinic_address: str | None = None
    prescription_date: str | None = None
    patient_name: str | None = None
    patient_sex: str | None = None
    patient_age: str | None = None
    opd_number: str | None = None
    vitals: list[str] = field(default_factory=list)
    diagnosis: str | None = None
    advice: list[str] = field(default_factory=list)
    follow_up: str | None = None
    patient_info: str | None = None


MEDICINE_REFERENCE_DB: dict[str, dict[str, Any]] = {
    # RxHandBD-ML Dataset Medicines
    "napa": {"generic": "Paracetamol", "class": "Analgesic / Antipyretic", "common_forms": ["Tablet", "Syrup", "Suppository"], "common_strengths": ["500mg", "120mg/5ml", "60ml"]},
    "rivotril": {"generic": "Clonazepam", "class": "Anticonvulsant / Anxiolytic (Benzodiazepine)", "common_forms": ["Tablet"], "common_strengths": ["0.5mg", "1mg", "2mg"]},
    "algin": {"generic": "Sodium Alginate + Magnesium Carbonate", "class": "Antacid / Reflux Suppressant", "common_forms": ["Suspension", "Tablet"], "common_strengths": ["200ml", "500mg"]},
    "losita": {"generic": "Losartan Potassium", "class": "Antihypertensive (ARB)", "common_forms": ["Tablet"], "common_strengths": ["25mg", "50mg", "100mg"]},
    "indever": {"generic": "Propranolol Hydrochloride", "class": "Non-selective Beta-blocker", "common_forms": ["Tablet"], "common_strengths": ["10mg", "40mg"]},
    "inderen": {"generic": "Propranolol Hydrochloride", "class": "Non-selective Beta-blocker", "common_forms": ["Tablet"], "common_strengths": ["10mg", "40mg"]},
    "dexter": {"generic": "Dexibuprofen", "class": "NSAID", "common_forms": ["Tablet"], "common_strengths": ["200mg", "300mg", "400mg"]},
    "zimax": {"generic": "Azithromycin", "class": "Macrolide Antibiotic", "common_forms": ["Capsule", "Suspension", "Tablet"], "common_strengths": ["250mg", "500mg", "200mg/5ml"]},
    "econate": {"generic": "Econazole Nitrate", "class": "Antifungal", "common_forms": ["Cream", "Ointment"], "common_strengths": ["1%", "10g", "20g"]},
    "exeptim": {"generic": "Cefixime", "class": "3rd Gen Cephalosporin Antibiotic", "common_forms": ["Capsule", "Suspension"], "common_strengths": ["200mg", "400mg", "100mg/5ml"]},
    "kacin": {"generic": "Amikacin", "class": "Aminoglycoside Antibiotic", "common_forms": ["Injection"], "common_strengths": ["100mg", "250mg", "500mg"]},
    "lubilay": {"generic": "Lubiprostone", "class": "Chloride Channel Activator", "common_forms": ["Capsule"], "common_strengths": ["8mcg", "24mcg"]},
    "hulilax": {"generic": "Lubiprostone", "class": "Chloride Channel Activator", "common_forms": ["Capsule"], "common_strengths": ["24mcg"]},
    "t-cef": {"generic": "Ceftriaxone", "class": "3rd Gen Cephalosporin Antibiotic", "common_forms": ["Injection"], "common_strengths": ["250mg", "500mg", "1g", "2g"]},
    "escilex": {"generic": "Escitalopram", "class": "Antidepressant (SSRI)", "common_forms": ["Tablet"], "common_strengths": ["5mg", "10mg", "20mg"]},
    "traxy": {"generic": "Tranexamic Acid", "class": "Antifibrinolytic Hemostatic", "common_forms": ["Capsule", "Injection"], "common_strengths": ["500mg"]},
    "setra": {"generic": "Sertraline", "class": "Antidepressant (SSRI)", "common_forms": ["Tablet"], "common_strengths": ["25mg", "50mg", "100mg"]},
    "hpr ds": {"generic": "Hydroxyzine Pamoate", "class": "First-generation Antihistamine", "common_forms": ["Tablet", "Syrup"], "common_strengths": ["25mg", "50mg"]},
    "delfian": {"generic": "Deflazacort", "class": "Corticosteroid", "common_forms": ["Tablet"], "common_strengths": ["6mg", "18mg", "30mg"]},
    "clacef": {"generic": "Cefaclor", "class": "2nd Gen Cephalosporin Antibiotic", "common_forms": ["Capsule", "Suspension"], "common_strengths": ["250mg", "500mg", "125mg/5ml"]},
    "paloxi": {"generic": "Palonosetron", "class": "Antiemetic (5-HT3 Antagonist)", "common_forms": ["Tablet", "Injection"], "common_strengths": ["0.5mg", "0.25mg/5ml"]},
    "dominos": {"generic": "Domperidone", "class": "Dopamine D2 Receptor Antagonist (Prokinetic)", "common_forms": ["Tablet", "Suspension"], "common_strengths": ["10mg"]},
    "m-lucas": {"generic": "Montelukast Sodium", "class": "Leukotriene Receptor Antagonist", "common_forms": ["Tablet", "Chewable Tablet"], "common_strengths": ["4mg", "5mg", "10mg"]},
    "clavusef": {"generic": "Cefuroxime Axetil + Clavulanic Acid", "class": "Cephalosporin + Beta-lactamase Inhibitor", "common_forms": ["Tablet"], "common_strengths": ["250mg", "500mg"]},
    "dophyllin": {"generic": "Doxofylline", "class": "Xanthine Bronchodilator", "common_forms": ["Tablet", "Syrup"], "common_strengths": ["400mg", "100mg/5ml"]},
    "uliv": {"generic": "Ursodeoxycholic Acid", "class": "Hepatoprotective / Bile Acid", "common_forms": ["Tablet", "Capsule"], "common_strengths": ["150mg", "300mg"]},
    "comet": {"generic": "Metformin Hydrochloride", "class": "Biguanide Antidiabetic", "common_forms": ["Tablet"], "common_strengths": ["500mg", "850mg", "1000mg"]},
    "nexcital": {"generic": "Escitalopram", "class": "Antidepressant (SSRI)", "common_forms": ["Tablet"], "common_strengths": ["5mg", "10mg", "20mg"]},
    "asynta": {"generic": "Aspirin (Acetylsalicylic Acid)", "class": "Antiplatelet / NSAID", "common_forms": ["Tablet"], "common_strengths": ["75mg", "100mg", "300mg"]},

    # Target Doctor Prescription Medications
    "rozad": {"generic": "Rosuvastatin", "class": "HMG-CoA Reductase Inhibitor (Statin)", "common_forms": ["Capsule", "Tablet"], "common_strengths": ["5mg", "10mg", "20mg", "40mg"]},
    "ambulox": {"generic": "Ambroxol + Amoxicillin", "class": "Mucolytic + Penicillin Antibiotic", "common_forms": ["Tablet", "Capsule"], "common_strengths": ["15mg/250mg", "30mg/500mg"]},
    "potil": {"generic": "Clonazepam", "class": "Benzodiazepine Anxiolytic", "common_forms": ["Tablet"], "common_strengths": ["0.25mg", "0.5mg", "1mg"]},
    "potil pm": {"generic": "Clonazepam + Paroxetine", "class": "Anxiolytic / Antidepressant", "common_forms": ["Tablet"], "common_strengths": ["0.5mg/10mg", "0.5mg/12.5mg"]},
    "placida": {"generic": "Flupentixol + Melitracen", "class": "Anxiolytic / Psychotropic", "common_forms": ["Tablet"], "common_strengths": ["0.5mg/10mg"]},
    "esotop": {"generic": "Esomeprazole", "class": "Proton Pump Inhibitor (PPI)", "common_forms": ["Tablet", "Capsule"], "common_strengths": ["20mg", "40mg"]},
    "esotop hc": {"generic": "Esomeprazole", "class": "Proton Pump Inhibitor (PPI)", "common_forms": ["Tablet", "Capsule"], "common_strengths": ["40mg"]},

    # Analgesics, Antipyretics & NSAIDs
    "paracetamol": {"generic": "Paracetamol", "class": "Analgesic / Antipyretic", "common_forms": ["Tablet", "Syrup", "IV Infusion"], "common_strengths": ["500mg", "650mg", "120mg/5ml"]},
    "dolo": {"generic": "Paracetamol", "class": "Analgesic / Antipyretic", "common_forms": ["Tablet"], "common_strengths": ["500mg", "650mg"]},
    "dolo 650": {"generic": "Paracetamol", "class": "Analgesic / Antipyretic", "common_forms": ["Tablet"], "common_strengths": ["650mg"]},
    "calpol": {"generic": "Paracetamol", "class": "Analgesic / Antipyretic", "common_forms": ["Tablet", "Syrup"], "common_strengths": ["500mg", "650mg", "120mg/5ml", "250mg/5ml"]},
    "crocin": {"generic": "Paracetamol", "class": "Analgesic / Antipyretic", "common_forms": ["Tablet", "Syrup", "Drops"], "common_strengths": ["500mg", "650mg", "100mg/ml"]},
    "pacimol": {"generic": "Paracetamol", "class": "Analgesic / Antipyretic", "common_forms": ["Tablet", "Syrup"], "common_strengths": ["500mg", "650mg"]},
    "sumo": {"generic": "Paracetamol + Nimesulide", "class": "NSAID Combination", "common_forms": ["Tablet"], "common_strengths": ["325mg/100mg"]},
    "ibuprofen": {"generic": "Ibuprofen", "class": "NSAID", "common_forms": ["Tablet", "Syrup"], "common_strengths": ["200mg", "400mg", "600mg"]},
    "brufen": {"generic": "Ibuprofen", "class": "NSAID", "common_forms": ["Tablet", "Syrup"], "common_strengths": ["200mg", "400mg"]},
    "combiflam": {"generic": "Ibuprofen + Paracetamol", "class": "NSAID Combination", "common_forms": ["Tablet", "Suspension"], "common_strengths": ["400mg/325mg"]},
    "diclofenac": {"generic": "Diclofenac Sodium", "class": "NSAID", "common_forms": ["Tablet", "Injection", "Gel"], "common_strengths": ["50mg", "75mg", "1%"]},
    "voveran": {"generic": "Diclofenac Sodium", "class": "NSAID", "common_forms": ["Tablet", "Injection", "Gel"], "common_strengths": ["50mg", "75mg"]},
    "dynapar": {"generic": "Diclofenac + Paracetamol", "class": "NSAID Combination", "common_forms": ["Tablet", "Injection"], "common_strengths": ["50mg/325mg", "75mg/ml"]},
    "aceclofenac": {"generic": "Aceclofenac", "class": "NSAID", "common_forms": ["Tablet"], "common_strengths": ["100mg", "200mg"]},
    "zerodol": {"generic": "Aceclofenac", "class": "NSAID", "common_forms": ["Tablet"], "common_strengths": ["100mg", "200mg"]},
    "zerodol-p": {"generic": "Aceclofenac + Paracetamol", "class": "NSAID Combination", "common_forms": ["Tablet"], "common_strengths": ["100mg/325mg"]},
    "zerodol-sp": {"generic": "Aceclofenac + Paracetamol + Serratiopeptidase", "class": "NSAID + Proteolytic Enzyme", "common_forms": ["Tablet"], "common_strengths": ["100mg/325mg/15mg"]},
    "hifenac": {"generic": "Aceclofenac", "class": "NSAID", "common_forms": ["Tablet"], "common_strengths": ["100mg"]},
    "hifenac-p": {"generic": "Aceclofenac + Paracetamol", "class": "NSAID Combination", "common_forms": ["Tablet"], "common_strengths": ["100mg/325mg"]},
    "tramadol": {"generic": "Tramadol Hydrochloride", "class": "Opioid Analgesic", "common_forms": ["Capsule", "Injection", "Tablet"], "common_strengths": ["50mg", "100mg"]},
    "ultracet": {"generic": "Tramadol + Paracetamol", "class": "Analgesic Combination", "common_forms": ["Tablet"], "common_strengths": ["37.5mg/325mg"]},
    "mefenamic acid": {"generic": "Mefenamic Acid", "class": "NSAID Antispasmodic", "common_forms": ["Tablet", "Suspension"], "common_strengths": ["250mg", "500mg"]},
    "meftal": {"generic": "Mefenamic Acid", "class": "NSAID Antispasmodic", "common_forms": ["Tablet", "Suspension"], "common_strengths": ["250mg", "500mg"]},
    "meftal-spas": {"generic": "Mefenamic Acid + Dicyclomine", "class": "NSAID + Antispasmodic", "common_forms": ["Tablet", "Drops"], "common_strengths": ["250mg/10mg", "500mg/20mg"]},
    "meftal spas": {"generic": "Mefenamic Acid + Dicyclomine", "class": "NSAID + Antispasmodic", "common_forms": ["Tablet", "Drops"], "common_strengths": ["250mg/10mg", "500mg/20mg"]},
    "naproxen": {"generic": "Naproxen Sodium", "class": "NSAID", "common_forms": ["Tablet"], "common_strengths": ["250mg", "500mg"]},
    "naprosyn": {"generic": "Naproxen", "class": "NSAID", "common_forms": ["Tablet"], "common_strengths": ["250mg", "500mg"]},
    "aspirin": {"generic": "Aspirin (Acetylsalicylic Acid)", "class": "Antiplatelet / NSAID", "common_forms": ["Tablet"], "common_strengths": ["75mg", "100mg", "150mg", "300mg"]},
    "ecospirin": {"generic": "Aspirin (Enteric Coated)", "class": "Antiplatelet / Salicylate", "common_forms": ["Tablet"], "common_strengths": ["75mg", "150mg"]},
    "piroxicam": {"generic": "Piroxicam", "class": "NSAID", "common_forms": ["Capsule", "Gel"], "common_strengths": ["20mg"]},
    "ketorolac": {"generic": "Ketorolac Tromethamine", "class": "NSAID", "common_forms": ["Tablet", "Injection", "Eye Drops"], "common_strengths": ["10mg", "30mg/ml", "0.5%"]},
    "ketorol": {"generic": "Ketorolac Tromethamine", "class": "NSAID", "common_forms": ["Tablet", "Injection"], "common_strengths": ["10mg", "30mg/ml"]},

    # Antibiotics & Antimicrobials
    "amoxicillin": {"generic": "Amoxicillin", "class": "Aminopenicillin Antibiotic", "common_forms": ["Capsule", "Suspension"], "common_strengths": ["250mg", "500mg", "875mg"]},
    "moxacil": {"generic": "Amoxicillin", "class": "Aminopenicillin Antibiotic", "common_forms": ["Capsule", "Suspension"], "common_strengths": ["250mg", "500mg"]},
    "amoxil": {"generic": "Amoxicillin", "class": "Aminopenicillin Antibiotic", "common_forms": ["Capsule", "Suspension"], "common_strengths": ["250mg", "500mg"]},
    "cipmox": {"generic": "Amoxicillin", "class": "Aminopenicillin Antibiotic", "common_forms": ["Capsule"], "common_strengths": ["250mg", "500mg"]},
    "moxikind": {"generic": "Amoxicillin", "class": "Aminopenicillin Antibiotic", "common_forms": ["Capsule"], "common_strengths": ["250mg", "500mg"]},
    "augmentin": {"generic": "Amoxicillin + Clavulanic Acid", "class": "Beta-lactam + Beta-lactamase Inhibitor", "common_forms": ["Tablet", "Suspension", "Injection"], "common_strengths": ["375mg", "625mg", "1g"]},
    "clavam": {"generic": "Amoxicillin + Clavulanic Acid", "class": "Beta-lactam + Beta-lactamase Inhibitor", "common_forms": ["Tablet", "Suspension"], "common_strengths": ["375mg", "625mg"]},
    "moxikind-cv": {"generic": "Amoxicillin + Clavulanic Acid", "class": "Beta-lactam + Beta-lactamase Inhibitor", "common_forms": ["Tablet", "Dry Syrup"], "common_strengths": ["625mg"]},
    "azithromycin": {"generic": "Azithromycin", "class": "Macrolide Antibiotic", "common_forms": ["Tablet", "Suspension"], "common_strengths": ["250mg", "500mg"]},
    "azithral": {"generic": "Azithromycin", "class": "Macrolide Antibiotic", "common_forms": ["Tablet", "Suspension"], "common_strengths": ["250mg", "500mg"]},
    "azee": {"generic": "Azithromycin", "class": "Macrolide Antibiotic", "common_forms": ["Tablet", "Suspension"], "common_strengths": ["250mg", "500mg"]},
    "zithrox": {"generic": "Azithromycin", "class": "Macrolide Antibiotic", "common_forms": ["Tablet"], "common_strengths": ["250mg", "500mg"]},
    "ciprofloxacin": {"generic": "Ciprofloxacin", "class": "Fluoroquinolone Antibiotic", "common_forms": ["Tablet", "Eye Drops", "IV Infusion"], "common_strengths": ["250mg", "500mg", "750mg"]},
    "ciplox": {"generic": "Ciprofloxacin", "class": "Fluoroquinolone Antibiotic", "common_forms": ["Tablet", "Eye/Ear Drops", "IV"], "common_strengths": ["250mg", "500mg"]},
    "cifran": {"generic": "Ciprofloxacin", "class": "Fluoroquinolone Antibiotic", "common_forms": ["Tablet"], "common_strengths": ["250mg", "500mg"]},
    "cipro": {"generic": "Ciprofloxacin", "class": "Fluoroquinolone Antibiotic", "common_forms": ["Tablet"], "common_strengths": ["250mg", "500mg"]},
    "cefixime": {"generic": "Cefixime", "class": "3rd Gen Cephalosporin Antibiotic", "common_forms": ["Capsule", "Suspension", "Tablet"], "common_strengths": ["100mg", "200mg", "400mg"]},
    "taxim-o": {"generic": "Cefixime", "class": "3rd Gen Cephalosporin Antibiotic", "common_forms": ["Tablet", "Dry Syrup"], "common_strengths": ["100mg", "200mg"]},
    "taxim o": {"generic": "Cefixime", "class": "3rd Gen Cephalosporin Antibiotic", "common_forms": ["Tablet", "Dry Syrup"], "common_strengths": ["100mg", "200mg"]},
    "zifi": {"generic": "Cefixime", "class": "3rd Gen Cephalosporin Antibiotic", "common_forms": ["Tablet", "Dry Syrup"], "common_strengths": ["100mg", "200mg"]},
    "mahacef": {"generic": "Cefixime", "class": "3rd Gen Cephalosporin Antibiotic", "common_forms": ["Tablet"], "common_strengths": ["200mg"]},
    "ceftriaxone": {"generic": "Ceftriaxone", "class": "3rd Gen Cephalosporin Antibiotic", "common_forms": ["Injection (IV/IM)"], "common_strengths": ["250mg", "500mg", "1g", "2g"]},
    "monocef": {"generic": "Ceftriaxone", "class": "3rd Gen Cephalosporin Antibiotic", "common_forms": ["Injection (IV/IM)"], "common_strengths": ["500mg", "1g", "2g"]},
    "cefpodoxime": {"generic": "Cefpodoxime Proxetil", "class": "3rd Gen Cephalosporin Antibiotic", "common_forms": ["Tablet", "Dry Syrup"], "common_strengths": ["100mg", "200mg"]},
    "doxcef": {"generic": "Cefpodoxime Proxetil", "class": "3rd Gen Cephalosporin Antibiotic", "common_forms": ["Tablet"], "common_strengths": ["100mg", "200mg"]},
    "gudcef": {"generic": "Cefpodoxime Proxetil", "class": "3rd Gen Cephalosporin Antibiotic", "common_forms": ["Tablet", "Dry Syrup"], "common_strengths": ["100mg", "200mg"]},
    "cefuroxime": {"generic": "Cefuroxime Axetil", "class": "2nd Gen Cephalosporin Antibiotic", "common_forms": ["Tablet", "Suspension", "Injection"], "common_strengths": ["250mg", "500mg", "750mg"]},
    "ceftum": {"generic": "Cefuroxime Axetil", "class": "2nd Gen Cephalosporin Antibiotic", "common_forms": ["Tablet"], "common_strengths": ["250mg", "500mg"]},
    "doxycycline": {"generic": "Doxycycline Hyclate", "class": "Tetracycline Antibiotic", "common_forms": ["Capsule", "Tablet"], "common_strengths": ["100mg"]},
    "dox-1": {"generic": "Doxycycline", "class": "Tetracycline Antibiotic", "common_forms": ["Capsule"], "common_strengths": ["100mg"]},
    "metronidazole": {"generic": "Metronidazole", "class": "Nitroimidazole Antimicrobial", "common_forms": ["Tablet", "Suspension", "IV Infusion"], "common_strengths": ["200mg", "400mg", "500mg"]},
    "flagyl": {"generic": "Metronidazole", "class": "Nitroimidazole Antimicrobial", "common_forms": ["Tablet", "Suspension"], "common_strengths": ["200mg", "400mg"]},
    "metrogyl": {"generic": "Metronidazole", "class": "Nitroimidazole Antimicrobial", "common_forms": ["Tablet", "IV Infusion", "Gel"], "common_strengths": ["200mg", "400mg"]},
    "levofloxacin": {"generic": "Levofloxacin", "class": "Fluoroquinolone Antibiotic", "common_forms": ["Tablet", "Infusion"], "common_strengths": ["250mg", "500mg", "750mg"]},
    "levomac": {"generic": "Levofloxacin", "class": "Fluoroquinolone Antibiotic", "common_forms": ["Tablet"], "common_strengths": ["500mg"]},
    "ofloxacin": {"generic": "Ofloxacin", "class": "Fluoroquinolone Antibiotic", "common_forms": ["Tablet", "Eye/Ear Drops"], "common_strengths": ["200mg", "400mg"]},
    "zanocin": {"generic": "Ofloxacin", "class": "Fluoroquinolone Antibiotic", "common_forms": ["Tablet"], "common_strengths": ["200mg", "400mg"]},
    "oflox": {"generic": "Ofloxacin", "class": "Fluoroquinolone Antibiotic", "common_forms": ["Tablet"], "common_strengths": ["200mg"]},
    "o2": {"generic": "Ofloxacin + Ornidazole", "class": "Antimicrobial Combination", "common_forms": ["Tablet", "Suspension"], "common_strengths": ["200mg/500mg"]},
    "norfloxacin": {"generic": "Norfloxacin", "class": "Fluoroquinolone Antibiotic", "common_forms": ["Tablet"], "common_strengths": ["400mg"]},
    "norflox-tz": {"generic": "Norfloxacin + Tinidazole", "class": "Antimicrobial Combination", "common_forms": ["Tablet"], "common_strengths": ["400mg/600mg"]},
    "clindamycin": {"generic": "Clindamycin Hydrochloride", "class": "Lincosamide Antibiotic", "common_forms": ["Capsule", "Gel", "Injection"], "common_strengths": ["150mg", "300mg", "1%"]},
    "clarithromycin": {"generic": "Clarithromycin", "class": "Macrolide Antibiotic", "common_forms": ["Tablet", "Suspension"], "common_strengths": ["250mg", "500mg"]},
    "gentamicin": {"generic": "Gentamicin Sulfate", "class": "Aminoglycoside Antibiotic", "common_forms": ["Injection", "Eye/Ear Drops"], "common_strengths": ["80mg/2ml", "0.3%"]},

    # Gastrointestinal & PPIs
    "pantoprazole": {"generic": "Pantoprazole", "class": "Proton Pump Inhibitor (PPI)", "common_forms": ["Tablet", "Injection"], "common_strengths": ["20mg", "40mg"]},
    "pan": {"generic": "Pantoprazole", "class": "Proton Pump Inhibitor (PPI)", "common_forms": ["Tablet"], "common_strengths": ["40mg"]},
    "pan-d": {"generic": "Pantoprazole + Domperidone", "class": "PPI + Prokinetic Combination", "common_forms": ["Capsule", "Tablet"], "common_strengths": ["40mg/30mg"]},
    "pan d": {"generic": "Pantoprazole + Domperidone", "class": "PPI + Prokinetic Combination", "common_forms": ["Capsule", "Tablet"], "common_strengths": ["40mg/30mg"]},
    "pan-40": {"generic": "Pantoprazole", "class": "Proton Pump Inhibitor (PPI)", "common_forms": ["Tablet"], "common_strengths": ["40mg"]},
    "pantocid": {"generic": "Pantoprazole", "class": "Proton Pump Inhibitor (PPI)", "common_forms": ["Tablet", "Injection"], "common_strengths": ["20mg", "40mg"]},
    "pantocid-dsr": {"generic": "Pantoprazole + Domperidone SR", "class": "PPI + Prokinetic", "common_forms": ["Capsule"], "common_strengths": ["40mg/30mg"]},
    "pantop": {"generic": "Pantoprazole", "class": "Proton Pump Inhibitor (PPI)", "common_forms": ["Tablet"], "common_strengths": ["40mg"]},
    "pantosec": {"generic": "Pantoprazole", "class": "Proton Pump Inhibitor (PPI)", "common_forms": ["Tablet"], "common_strengths": ["40mg"]},
    "omeprazole": {"generic": "Omeprazole", "class": "Proton Pump Inhibitor (PPI)", "common_forms": ["Capsule", "Injection"], "common_strengths": ["20mg", "40mg"]},
    "ome": {"generic": "Omeprazole", "class": "Proton Pump Inhibitor (PPI)", "common_forms": ["Capsule"], "common_strengths": ["20mg"]},
    "prilosec": {"generic": "Omeprazole", "class": "Proton Pump Inhibitor (PPI)", "common_forms": ["Capsule"], "common_strengths": ["20mg", "40mg"]},
    "omez": {"generic": "Omeprazole", "class": "Proton Pump Inhibitor (PPI)", "common_forms": ["Capsule", "Injection"], "common_strengths": ["20mg", "40mg"]},
    "omez-d": {"generic": "Omeprazole + Domperidone", "class": "PPI + Prokinetic", "common_forms": ["Capsule"], "common_strengths": ["20mg/10mg"]},
    "rabeprazole": {"generic": "Rabeprazole Sodium", "class": "Proton Pump Inhibitor (PPI)", "common_forms": ["Tablet"], "common_strengths": ["10mg", "20mg"]},
    "razo": {"generic": "Rabeprazole Sodium", "class": "Proton Pump Inhibitor (PPI)", "common_forms": ["Tablet"], "common_strengths": ["20mg"]},
    "razo-d": {"generic": "Rabeprazole + Domperidone", "class": "PPI + Prokinetic", "common_forms": ["Capsule"], "common_strengths": ["20mg/30mg"]},
    "rabekind": {"generic": "Rabeprazole Sodium", "class": "Proton Pump Inhibitor (PPI)", "common_forms": ["Tablet"], "common_strengths": ["20mg"]},
    "esomeprazole": {"generic": "Esomeprazole", "class": "Proton Pump Inhibitor (PPI)", "common_forms": ["Tablet", "Capsule", "Injection"], "common_strengths": ["20mg", "40mg"]},
    "nexium": {"generic": "Esomeprazole Magnesium", "class": "Proton Pump Inhibitor (PPI)", "common_forms": ["Tablet", "Capsule"], "common_strengths": ["20mg", "40mg"]},
    "esomac": {"generic": "Esomeprazole", "class": "Proton Pump Inhibitor (PPI)", "common_forms": ["Tablet"], "common_strengths": ["20mg", "40mg"]},
    "ranitidine": {"generic": "Ranitidine Hydrochloride", "class": "H2 Receptor Antagonist", "common_forms": ["Tablet", "Injection"], "common_strengths": ["150mg", "300mg"]},
    "rantac": {"generic": "Ranitidine", "class": "H2 Receptor Antagonist", "common_forms": ["Tablet", "Injection"], "common_strengths": ["150mg", "300mg"]},
    "famotidine": {"generic": "Famotidine", "class": "H2 Receptor Antagonist", "common_forms": ["Tablet"], "common_strengths": ["20mg", "40mg"]},
    "sucralfate": {"generic": "Sucralfate", "class": "Mucosal Protective Agent", "common_forms": ["Suspension", "Tablet"], "common_strengths": ["1g", "500mg/5ml"]},
    "mucaine": {"generic": "Oxetacaine + Aluminium + Magnesium Hydroxide", "class": "Local Anesthetic Antacid", "common_forms": ["Gel / Suspension"], "common_strengths": ["200ml"]},
    "gelusil": {"generic": "Aluminium Hydroxide + Magnesium Silicate + Simethicone", "class": "Antacid Antiflatulent", "common_forms": ["Chewable Tablet", "Liquid"], "common_strengths": ["200ml"]},
    "digene": {"generic": "Magnesium Hydroxide + Aluminium Hydroxide + Simethicone", "class": "Antacid Antiflatulent", "common_forms": ["Chewable Tablet", "Liquid"], "common_strengths": ["200ml"]},
    "domperidone": {"generic": "Domperidone", "class": "Dopamine D2 Receptor Antagonist (Prokinetic)", "common_forms": ["Tablet", "Suspension"], "common_strengths": ["10mg"]},
    "vomistop": {"generic": "Domperidone", "class": "Prokinetic Antiemetic", "common_forms": ["Tablet"], "common_strengths": ["10mg"]},
    "ondansetron": {"generic": "Ondansetron Hydrochloride", "class": "5-HT3 Receptor Antagonist (Antiemetic)", "common_forms": ["Tablet", "Injection", "Syrup"], "common_strengths": ["4mg", "8mg", "2mg/ml"]},
    "emeset": {"generic": "Ondansetron", "class": "5-HT3 Antiemetic", "common_forms": ["Tablet", "Injection"], "common_strengths": ["4mg", "8mg", "2mg/ml"]},
    "ondem": {"generic": "Ondansetron", "class": "5-HT3 Antiemetic", "common_forms": ["Tablet", "Syrup"], "common_strengths": ["4mg", "8mg"]},
    "metoclopramide": {"generic": "Metoclopramide Hydrochloride", "class": "Prokinetic / Antiemetic", "common_forms": ["Tablet", "Injection"], "common_strengths": ["10mg"]},
    "reglan": {"generic": "Metoclopramide", "class": "Prokinetic / Antiemetic", "common_forms": ["Tablet"], "common_strengths": ["10mg"]},
    "cremaffin": {"generic": "Liquid Paraffin + Magnesium Hydroxide", "class": "Laxative", "common_forms": ["Syrup / Emulsion"], "common_strengths": ["200ml"]},
    "duphalac": {"generic": "Lactulose", "class": "Osmotic Laxative", "common_forms": ["Syrup"], "common_strengths": ["10g/15ml"]},
    "lactulose": {"generic": "Lactulose", "class": "Osmotic Laxative", "common_forms": ["Syrup"], "common_strengths": ["10g/15ml"]},

    # Cardiovascular & Antihypertensives
    "amlodipine": {"generic": "Amlodipine Besylate", "class": "Dihydropyridine Calcium Channel Blocker", "common_forms": ["Tablet"], "common_strengths": ["2.5mg", "5mg", "10mg"]},
    "amlopres": {"generic": "Amlodipine", "class": "Calcium Channel Blocker", "common_forms": ["Tablet"], "common_strengths": ["2.5mg", "5mg", "10mg"]},
    "amlong": {"generic": "Amlodipine", "class": "Calcium Channel Blocker", "common_forms": ["Tablet"], "common_strengths": ["2.5mg", "5mg", "10mg"]},
    "stamlo": {"generic": "Amlodipine", "class": "Calcium Channel Blocker", "common_forms": ["Tablet"], "common_strengths": ["2.5mg", "5mg"]},
    "norvasc": {"generic": "Amlodipine", "class": "Calcium Channel Blocker", "common_forms": ["Tablet"], "common_strengths": ["5mg", "10mg"]},
    "telmisartan": {"generic": "Telmisartan", "class": "Angiotensin II Receptor Blocker (ARB)", "common_forms": ["Tablet"], "common_strengths": ["20mg", "40mg", "80mg"]},
    "telma": {"generic": "Telmisartan", "class": "Angiotensin II Receptor Blocker (ARB)", "common_forms": ["Tablet"], "common_strengths": ["20mg", "40mg", "80mg"]},
    "telma-h": {"generic": "Telmisartan + Hydrochlorothiazide", "class": "ARB + Diuretic Combination", "common_forms": ["Tablet"], "common_strengths": ["40mg/12.5mg", "80mg/12.5mg"]},
    "telma h": {"generic": "Telmisartan + Hydrochlorothiazide", "class": "ARB + Diuretic Combination", "common_forms": ["Tablet"], "common_strengths": ["40mg/12.5mg", "80mg/12.5mg"]},
    "telmikind": {"generic": "Telmisartan", "class": "Angiotensin II Receptor Blocker (ARB)", "common_forms": ["Tablet"], "common_strengths": ["20mg", "40mg"]},
    "cresar": {"generic": "Telmisartan", "class": "Angiotensin II Receptor Blocker (ARB)", "common_forms": ["Tablet"], "common_strengths": ["40mg"]},
    "losartan": {"generic": "Losartan Potassium", "class": "Angiotensin II Receptor Blocker (ARB)", "common_forms": ["Tablet"], "common_strengths": ["25mg", "50mg", "100mg"]},
    "losar": {"generic": "Losartan Potassium", "class": "Angiotensin II Receptor Blocker (ARB)", "common_forms": ["Tablet"], "common_strengths": ["25mg", "50mg"]},
    "olmesartan": {"generic": "Olmesartan Medoxomil", "class": "Angiotensin II Receptor Blocker (ARB)", "common_forms": ["Tablet"], "common_strengths": ["20mg", "40mg"]},
    "olvance": {"generic": "Olmesartan", "class": "Angiotensin II Receptor Blocker (ARB)", "common_forms": ["Tablet"], "common_strengths": ["20mg", "40mg"]},
    "ramipril": {"generic": "Ramipril", "class": "ACE Inhibitor", "common_forms": ["Capsule", "Tablet"], "common_strengths": ["2.5mg", "5mg", "10mg"]},
    "cardace": {"generic": "Ramipril", "class": "ACE Inhibitor", "common_forms": ["Tablet"], "common_strengths": ["2.5mg", "5mg", "10mg"]},
    "enalapril": {"generic": "Enalapril Maleate", "class": "ACE Inhibitor", "common_forms": ["Tablet"], "common_strengths": ["2.5mg", "5mg", "10mg"]},
    "envas": {"generic": "Enalapril", "class": "ACE Inhibitor", "common_forms": ["Tablet"], "common_strengths": ["2.5mg", "5mg"]},
    "atenolol": {"generic": "Atenolol", "class": "Cardioselective Beta-1 Blocker", "common_forms": ["Tablet"], "common_strengths": ["25mg", "50mg", "100mg"]},
    "tenormin": {"generic": "Atenolol", "class": "Cardioselective Beta Blocker", "common_forms": ["Tablet"], "common_strengths": ["25mg", "50mg"]},
    "metoprolol": {"generic": "Metoprolol Succinate / Tartrate", "class": "Cardioselective Beta-1 Blocker", "common_forms": ["Tablet", "ER Tablet"], "common_strengths": ["25mg", "50mg", "100mg"]},
    "betaloc": {"generic": "Metoprolol", "class": "Cardioselective Beta Blocker", "common_forms": ["Tablet", "Injection"], "common_strengths": ["25mg", "50mg"]},
    "metolar": {"generic": "Metoprolol", "class": "Cardioselective Beta Blocker", "common_forms": ["Tablet"], "common_strengths": ["25mg", "50mg"]},
    "propranolol": {"generic": "Propranolol Hydrochloride", "class": "Non-selective Beta-blocker", "common_forms": ["Tablet"], "common_strengths": ["10mg", "20mg", "40mg"]},
    "inderal": {"generic": "Propranolol", "class": "Non-selective Beta Blocker", "common_forms": ["Tablet"], "common_strengths": ["10mg", "40mg"]},
    "bisoprolol": {"generic": "Bisoprolol Fumarate", "class": "Cardioselective Beta Blocker", "common_forms": ["Tablet"], "common_strengths": ["2.5mg", "5mg", "10mg"]},
    "concor": {"generic": "Bisoprolol", "class": "Cardioselective Beta Blocker", "common_forms": ["Tablet"], "common_strengths": ["2.5mg", "5mg"]},
    "nebivolol": {"generic": "Nebivolol Hydrochloride", "class": "Third-Generation Beta Blocker", "common_forms": ["Tablet"], "common_strengths": ["2.5mg", "5mg"]},
    "nebicard": {"generic": "Nebivolol", "class": "Beta Blocker", "common_forms": ["Tablet"], "common_strengths": ["2.5mg", "5mg"]},
    "furosemide": {"generic": "Furosemide", "class": "Loop Diuretic", "common_forms": ["Tablet", "Injection"], "common_strengths": ["20mg", "40mg"]},
    "lasix": {"generic": "Furosemide", "class": "Loop Diuretic", "common_forms": ["Tablet", "Injection"], "common_strengths": ["20mg", "40mg"]},
    "torsemide": {"generic": "Torsemide (Torasemide)", "class": "Loop Diuretic", "common_forms": ["Tablet", "Injection"], "common_strengths": ["5mg", "10mg", "20mg", "40mg"]},
    "dytor": {"generic": "Torsemide", "class": "Loop Diuretic", "common_forms": ["Tablet"], "common_strengths": ["5mg", "10mg", "20mg"]},
    "spironolactone": {"generic": "Spironolactone", "class": "Potassium-Sparing Aldosterone Antagonist", "common_forms": ["Tablet"], "common_strengths": ["25mg", "50mg", "100mg"]},
    "aldactone": {"generic": "Spironolactone", "class": "Aldosterone Antagonist", "common_forms": ["Tablet"], "common_strengths": ["25mg", "50mg"]},
    "chlorthalidone": {"generic": "Chlorthalidone", "class": "Thiazide-like Diuretic", "common_forms": ["Tablet"], "common_strengths": ["6.25mg", "12.5mg", "25mg"]},
    "hydrochlorothiazide": {"generic": "Hydrochlorothiazide", "class": "Thiazide Diuretic", "common_forms": ["Tablet"], "common_strengths": ["12.5mg", "25mg"]},
    "clopidogrel": {"generic": "Clopidogrel Bisulfate", "class": "P2Y12 Platelet Inhibitor", "common_forms": ["Tablet"], "common_strengths": ["75mg"]},
    "plavix": {"generic": "Clopidogrel", "class": "P2Y12 Platelet Inhibitor", "common_forms": ["Tablet"], "common_strengths": ["75mg"]},
    "deplatt": {"generic": "Clopidogrel", "class": "Antiplatelet", "common_forms": ["Tablet"], "common_strengths": ["75mg"]},
    "diltiazem": {"generic": "Diltiazem Hydrochloride", "class": "Non-Dihydropyridine CCB", "common_forms": ["Tablet", "SR Capsule"], "common_strengths": ["30mg", "60mg", "90mg"]},
    "dilzem": {"generic": "Diltiazem", "class": "Calcium Channel Blocker", "common_forms": ["Tablet"], "common_strengths": ["30mg", "60mg"]},

    # Statins & Lipid Regulating
    "atorvastatin": {"generic": "Atorvastatin", "class": "HMG-CoA Reductase Inhibitor (Statin)", "common_forms": ["Tablet"], "common_strengths": ["10mg", "20mg", "40mg", "80mg"]},
    "atorva": {"generic": "Atorvastatin", "class": "Statin", "common_forms": ["Tablet"], "common_strengths": ["10mg", "20mg", "40mg"]},
    "atorlip": {"generic": "Atorvastatin", "class": "Statin", "common_forms": ["Tablet"], "common_strengths": ["10mg", "20mg"]},
    "lipitor": {"generic": "Atorvastatin", "class": "Statin", "common_forms": ["Tablet"], "common_strengths": ["10mg", "20mg", "40mg"]},
    "atocor": {"generic": "Atorvastatin", "class": "Statin", "common_forms": ["Tablet"], "common_strengths": ["10mg", "20mg"]},
    "storvas": {"generic": "Atorvastatin", "class": "Statin", "common_forms": ["Tablet"], "common_strengths": ["10mg", "20mg"]},
    "rosuvastatin": {"generic": "Rosuvastatin", "class": "HMG-CoA Reductase Inhibitor (Statin)", "common_forms": ["Tablet"], "common_strengths": ["5mg", "10mg", "20mg", "40mg"]},
    "rosuvas": {"generic": "Rosuvastatin", "class": "Statin", "common_forms": ["Tablet"], "common_strengths": ["5mg", "10mg", "20mg"]},
    "crestor": {"generic": "Rosuvastatin", "class": "Statin", "common_forms": ["Tablet"], "common_strengths": ["5mg", "10mg", "20mg"]},
    "rosavel": {"generic": "Rosuvastatin", "class": "Statin", "common_forms": ["Tablet"], "common_strengths": ["5mg", "10mg", "20mg"]},
    "fenofibrate": {"generic": "Fenofibrate", "class": "Fibrate Lipid Regulator", "common_forms": ["Tablet", "Capsule"], "common_strengths": ["145mg", "160mg", "200mg"]},

    # Antidiabetic
    "metformin": {"generic": "Metformin Hydrochloride", "class": "Biguanide Antidiabetic", "common_forms": ["Tablet", "SR Tablet"], "common_strengths": ["500mg", "850mg", "1000mg"]},
    "glycomet": {"generic": "Metformin Hydrochloride", "class": "Biguanide Antidiabetic", "common_forms": ["Tablet", "SR Tablet"], "common_strengths": ["500mg", "850mg", "1000mg"]},
    "glucophage": {"generic": "Metformin", "class": "Biguanide Antidiabetic", "common_forms": ["Tablet"], "common_strengths": ["500mg", "850mg"]},
    "glimepiride": {"generic": "Glimepiride", "class": "Sulfonylurea Antidiabetic", "common_forms": ["Tablet"], "common_strengths": ["1mg", "2mg", "3mg", "4mg"]},
    "amaryl": {"generic": "Glimepiride", "class": "Sulfonylurea Antidiabetic", "common_forms": ["Tablet"], "common_strengths": ["1mg", "2mg"]},
    "glimestar": {"generic": "Glimepiride", "class": "Sulfonylurea Antidiabetic", "common_forms": ["Tablet"], "common_strengths": ["1mg", "2mg"]},
    "gliclazide": {"generic": "Gliclazide", "class": "Sulfonylurea Antidiabetic", "common_forms": ["Tablet", "MR Tablet"], "common_strengths": ["40mg", "80mg", "30mg MR", "60mg MR"]},
    "diamicron": {"generic": "Gliclazide", "class": "Sulfonylurea Antidiabetic", "common_forms": ["MR Tablet"], "common_strengths": ["30mg", "60mg"]},
    "vildagliptin": {"generic": "Vildagliptin", "class": "DPP-4 Inhibitor", "common_forms": ["Tablet"], "common_strengths": ["50mg"]},
    "galvus": {"generic": "Vildagliptin", "class": "DPP-4 Inhibitor", "common_forms": ["Tablet"], "common_strengths": ["50mg"]},
    "galvus met": {"generic": "Vildagliptin + Metformin", "class": "DPP-4 + Biguanide Combination", "common_forms": ["Tablet"], "common_strengths": ["50mg/500mg", "50mg/850mg", "50mg/1000mg"]},
    "sitagliptin": {"generic": "Sitagliptin Phosphate", "class": "DPP-4 Inhibitor", "common_forms": ["Tablet"], "common_strengths": ["25mg", "50mg", "100mg"]},
    "januvia": {"generic": "Sitagliptin", "class": "DPP-4 Inhibitor", "common_forms": ["Tablet"], "common_strengths": ["50mg", "100mg"]},
    "janumet": {"generic": "Sitagliptin + Metformin", "class": "DPP-4 + Biguanide Combination", "common_forms": ["Tablet"], "common_strengths": ["50mg/500mg", "50mg/1000mg"]},
    "teneligliptin": {"generic": "Teneligliptin", "class": "DPP-4 Inhibitor", "common_forms": ["Tablet"], "common_strengths": ["20mg"]},
    "ziten": {"generic": "Teneligliptin", "class": "DPP-4 Inhibitor", "common_forms": ["Tablet"], "common_strengths": ["20mg"]},
    "dapagliflozin": {"generic": "Dapagliflozin", "class": "SGLT2 Inhibitor", "common_forms": ["Tablet"], "common_strengths": ["5mg", "10mg"]},
    "forxiga": {"generic": "Dapagliflozin", "class": "SGLT2 Inhibitor", "common_forms": ["Tablet"], "common_strengths": ["5mg", "10mg"]},
    "oxra": {"generic": "Dapagliflozin", "class": "SGLT2 Inhibitor", "common_forms": ["Tablet"], "common_strengths": ["10mg"]},
    "empagliflozin": {"generic": "Empagliflozin", "class": "SGLT2 Inhibitor", "common_forms": ["Tablet"], "common_strengths": ["10mg", "25mg"]},
    "jardiance": {"generic": "Empagliflozin", "class": "SGLT2 Inhibitor", "common_forms": ["Tablet"], "common_strengths": ["10mg", "25mg"]},
    "pioglitazone": {"generic": "Pioglitazone Hydrochloride", "class": "Thiazolidinedione Antidiabetic", "common_forms": ["Tablet"], "common_strengths": ["15mg", "30mg"]},
    "pioz": {"generic": "Pioglitazone", "class": "Thiazolidinedione Antidiabetic", "common_forms": ["Tablet"], "common_strengths": ["15mg", "30mg"]},
    "voglibose": {"generic": "Voglibose", "class": "Alpha-Glucosidase Inhibitor", "common_forms": ["Tablet"], "common_strengths": ["0.2mg", "0.3mg"]},
    "volibo": {"generic": "Voglibose", "class": "Alpha-Glucosidase Inhibitor", "common_forms": ["Tablet"], "common_strengths": ["0.2mg", "0.3mg"]},

    # Respiratory, Antiasthmatic & Antiallergic
    "salbutamol": {"generic": "Salbutamol", "class": "Short-acting Beta-2 Agonist Bronchodilator", "common_forms": ["Inhaler", "Syrup", "Nebulizer Solution", "Tablet"], "common_strengths": ["100mcg/puff", "2mg", "4mg", "2mg/5ml"]},
    "asthalin": {"generic": "Salbutamol", "class": "SABA Bronchodilator", "common_forms": ["Inhaler", "Tablet", "Respules", "Syrup"], "common_strengths": ["100mcg", "2mg", "4mg"]},
    "ventolin": {"generic": "Salbutamol", "class": "SABA Bronchodilator", "common_forms": ["Inhaler", "Nebules"], "common_strengths": ["100mcg"]},
    "levosalbutamol": {"generic": "Levosalbutamol (Levalbuterol)", "class": "SABA Bronchodilator", "common_forms": ["Inhaler", "Respules", "Syrup"], "common_strengths": ["50mcg", "0.63mg", "1.25mg"]},
    "levolin": {"generic": "Levosalbutamol", "class": "SABA Bronchodilator", "common_forms": ["Inhaler", "Respules", "Syrup"], "common_strengths": ["50mcg", "0.63mg", "1.25mg"]},
    "budesonide": {"generic": "Budesonide", "class": "Inhaled Corticosteroid (ICS)", "common_forms": ["Inhaler", "Respules", "Nasal Spray"], "common_strengths": ["100mcg", "200mcg", "400mcg", "0.5mg/2ml"]},
    "budecort": {"generic": "Budesonide", "class": "Inhaled Corticosteroid (ICS)", "common_forms": ["Inhaler", "Respules"], "common_strengths": ["100mcg", "200mcg", "400mcg", "0.5mg"]},
    "pulmicort": {"generic": "Budesonide", "class": "Inhaled Corticosteroid", "common_forms": ["Turbuhaler", "Respules"], "common_strengths": ["100mcg", "200mcg"]},
    "formoterol": {"generic": "Formoterol Fumarate", "class": "Long-acting Beta-2 Agonist (LABA)", "common_forms": ["Inhaler", "Rotacaps"], "common_strengths": ["6mcg", "12mcg"]},
    "foracort": {"generic": "Formoterol + Budesonide", "class": "LABA + ICS Combination", "common_forms": ["Inhaler", "Rotacaps"], "common_strengths": ["200mcg/6mcg", "400mcg/6mcg"]},
    "beclomethasone": {"generic": "Beclomethasone Dipropionate", "class": "Inhaled Corticosteroid", "common_forms": ["Inhaler", "Rotacaps"], "common_strengths": ["100mcg", "200mcg"]},
    "aerocort": {"generic": "Levosalbutamol + Beclomethasone", "class": "Bronchodilator + Corticosteroid", "common_forms": ["Inhaler", "Rotacaps"], "common_strengths": ["50mcg/50mcg"]},
    "ipratropium": {"generic": "Ipratropium Bromide", "class": "Anticholinergic Bronchodilator", "common_forms": ["Inhaler", "Respules"], "common_strengths": ["20mcg", "250mcg", "500mcg"]},
    "duolin": {"generic": "Levosalbutamol + Ipratropium", "class": "SABA + Anticholinergic", "common_forms": ["Respules", "Inhaler"], "common_strengths": ["1.25mg/500mcg"]},
    "tiotropium": {"generic": "Tiotropium Bromide", "class": "Long-acting Muscarinic Antagonist (LAMA)", "common_forms": ["Rotacaps", "Inhaler"], "common_strengths": ["9mcg", "18mcg"]},
    "tiova": {"generic": "Tiotropium", "class": "LAMA Bronchodilator", "common_forms": ["Rotacaps", "Inhaler"], "common_strengths": ["9mcg", "18mcg"]},
    "montelukast": {"generic": "Montelukast Sodium", "class": "Leukotriene Receptor Antagonist", "common_forms": ["Tablet", "Chewable"], "common_strengths": ["4mg", "5mg", "10mg"]},
    "montair": {"generic": "Montelukast", "class": "Leukotriene Antagonist", "common_forms": ["Tablet", "Chewable"], "common_strengths": ["4mg", "5mg", "10mg"]},
    "montair-lc": {"generic": "Montelukast + Levocetirizine", "class": "Leukotriene Antagonist + Antihistamine", "common_forms": ["Tablet", "Kid Syrup"], "common_strengths": ["10mg/5mg"]},
    "montair lc": {"generic": "Montelukast + Levocetirizine", "class": "Leukotriene Antagonist + Antihistamine", "common_forms": ["Tablet", "Kid Syrup"], "common_strengths": ["10mg/5mg"]},
    "telekast": {"generic": "Montelukast", "class": "Leukotriene Antagonist", "common_forms": ["Tablet"], "common_strengths": ["10mg"]},
    "singulair": {"generic": "Montelukast", "class": "Leukotriene Antagonist", "common_forms": ["Tablet"], "common_strengths": ["10mg"]},
    "cetirizine": {"generic": "Cetirizine Hydrochloride", "class": "Second-generation Antihistamine", "common_forms": ["Tablet", "Syrup"], "common_strengths": ["10mg", "5mg/5ml"]},
    "alatrol": {"generic": "Cetirizine", "class": "Antihistamine", "common_forms": ["Tablet", "Syrup"], "common_strengths": ["10mg", "5mg/5ml"]},
    "zyrtec": {"generic": "Cetirizine", "class": "Antihistamine", "common_forms": ["Tablet"], "common_strengths": ["10mg"]},
    "cetzine": {"generic": "Cetirizine", "class": "Antihistamine", "common_forms": ["Tablet", "Syrup"], "common_strengths": ["10mg", "5mg/5ml"]},
    "okacet": {"generic": "Cetirizine", "class": "Antihistamine", "common_forms": ["Tablet"], "common_strengths": ["10mg"]},
    "levocetirizine": {"generic": "Levocetirizine Dihydrochloride", "class": "Second-generation Antihistamine", "common_forms": ["Tablet", "Syrup"], "common_strengths": ["2.5mg", "5mg"]},
    "levocet": {"generic": "Levocetirizine", "class": "Antihistamine", "common_forms": ["Tablet"], "common_strengths": ["5mg"]},
    "fexofenadine": {"generic": "Fexofenadine Hydrochloride", "class": "Second-generation Antihistamine", "common_forms": ["Tablet", "Suspension"], "common_strengths": ["60mg", "120mg", "180mg"]},
    "allegra": {"generic": "Fexofenadine Hydrochloride", "class": "Antihistamine", "common_forms": ["Tablet", "Suspension"], "common_strengths": ["120mg", "180mg"]},
    "bilastine": {"generic": "Bilastine", "class": "Non-sedating Antihistamine", "common_forms": ["Tablet"], "common_strengths": ["20mg"]},
    "bilashine": {"generic": "Bilastine", "class": "Non-sedating Antihistamine", "common_forms": ["Tablet"], "common_strengths": ["20mg"]},
    "atarax": {"generic": "Hydroxyzine Hydrochloride", "class": "First-generation Antihistamine / Anxiolytic", "common_forms": ["Tablet", "Syrup"], "common_strengths": ["10mg", "25mg"]},
    "ascoril": {"generic": "Levosalbutamol + Ambroxol + Guaiphenesin", "class": "Expectorant Cough Syrup", "common_forms": ["Syrup"], "common_strengths": ["100ml"]},
    "ascoril-d": {"generic": "Dextromethorphan + Phenylephrine + Chlorpheniramine", "class": "Dry Cough Formula", "common_forms": ["Syrup"], "common_strengths": ["100ml"]},
    "ambroxol": {"generic": "Ambroxol Hydrochloride", "class": "Mucolytic Expectorant", "common_forms": ["Tablet", "Syrup"], "common_strengths": ["30mg", "30mg/5ml"]},
    "acetylcysteine": {"generic": "Acetylcysteine (N-Acetylcysteine / NAC)", "class": "Mucolytic Agent", "common_forms": ["Effervescent Tablet", "Injection"], "common_strengths": ["600mg"]},
    "mucomix": {"generic": "Acetylcysteine", "class": "Mucolytic", "common_forms": ["Injection", "Inhalation"], "common_strengths": ["200mg/ml"]},
    "doxofylline": {"generic": "Doxofylline", "class": "Xanthine Bronchodilator", "common_forms": ["Tablet", "Syrup"], "common_strengths": ["400mg", "100mg/5ml"]},
    "deriphyllin": {"generic": "Etofylline + Theophylline", "class": "Bronchodilator Combination", "common_forms": ["Tablet", "Injection", "Syrup"], "common_strengths": ["150mg", "300mg"]},
    "deflazacort": {"generic": "Deflazacort", "class": "Corticosteroid", "common_forms": ["Tablet", "Suspension"], "common_strengths": ["6mg", "18mg", "30mg"]},

    # Neurology & Psychiatric
    "clonazepam": {"generic": "Clonazepam", "class": "Benzodiazepine Anticonvulsant / Anxiolytic", "common_forms": ["Tablet"], "common_strengths": ["0.25mg", "0.5mg", "1mg", "2mg"]},
    "zapiz": {"generic": "Clonazepam", "class": "Benzodiazepine Anxiolytic", "common_forms": ["Tablet", "Mouth Dissolving"], "common_strengths": ["0.25mg", "0.5mg", "1mg"]},
    "clonotril": {"generic": "Clonazepam", "class": "Benzodiazepine Anxiolytic", "common_forms": ["Tablet"], "common_strengths": ["0.5mg", "1mg"]},
    "petril": {"generic": "Clonazepam", "class": "Benzodiazepine Anxiolytic", "common_forms": ["Tablet"], "common_strengths": ["0.5mg"]},
    "alprazolam": {"generic": "Alprazolam", "class": "Benzodiazepine Anxiolytic", "common_forms": ["Tablet"], "common_strengths": ["0.25mg", "0.5mg", "1mg"]},
    "alprax": {"generic": "Alprazolam", "class": "Benzodiazepine Anxiolytic", "common_forms": ["Tablet"], "common_strengths": ["0.25mg", "0.5mg"]},
    "restyl": {"generic": "Alprazolam", "class": "Benzodiazepine Anxiolytic", "common_forms": ["Tablet"], "common_strengths": ["0.25mg", "0.5mg"]},
    "diazepam": {"generic": "Diazepam", "class": "Benzodiazepine Anxiolytic / Muscle Relaxant", "common_forms": ["Tablet", "Injection"], "common_strengths": ["5mg", "10mg"]},
    "valium": {"generic": "Diazepam", "class": "Benzodiazepine", "common_forms": ["Tablet", "Injection"], "common_strengths": ["5mg", "10mg"]},
    "lorazepam": {"generic": "Lorazepam", "class": "Benzodiazepine Anxiolytic / Sedative", "common_forms": ["Tablet", "Injection"], "common_strengths": ["1mg", "2mg"]},
    "ativan": {"generic": "Lorazepam", "class": "Benzodiazepine Anxiolytic", "common_forms": ["Tablet", "Injection"], "common_strengths": ["1mg", "2mg"]},
    "escitalopram": {"generic": "Escitalopram", "class": "Antidepressant (SSRI)", "common_forms": ["Tablet"], "common_strengths": ["5mg", "10mg", "20mg"]},
    "nexito": {"generic": "Escitalopram", "class": "Antidepressant (SSRI)", "common_forms": ["Tablet"], "common_strengths": ["5mg", "10mg", "20mg"]},
    "sertraline": {"generic": "Sertraline Hydrochloride", "class": "Antidepressant (SSRI)", "common_forms": ["Tablet"], "common_strengths": ["25mg", "50mg", "100mg"]},
    "serlift": {"generic": "Sertraline", "class": "Antidepressant (SSRI)", "common_forms": ["Tablet"], "common_strengths": ["50mg", "100mg"]},
    "fluoxetine": {"generic": "Fluoxetine Hydrochloride", "class": "Antidepressant (SSRI)", "common_forms": ["Capsule", "Tablet"], "common_strengths": ["20mg", "40mg"]},
    "flunil": {"generic": "Fluoxetine", "class": "Antidepressant (SSRI)", "common_forms": ["Capsule"], "common_strengths": ["20mg"]},
    "paroxetine": {"generic": "Paroxetine", "class": "Antidepressant (SSRI)", "common_forms": ["Tablet", "CR Tablet"], "common_strengths": ["12.5mg", "25mg", "20mg"]},
    "pari": {"generic": "Paroxetine", "class": "Antidepressant (SSRI)", "common_forms": ["CR Tablet"], "common_strengths": ["12.5mg", "25mg"]},
    "deanxit": {"generic": "Flupentixol + Melitracen", "class": "Anxiolytic / Antidepressant", "common_forms": ["Tablet"], "common_strengths": ["0.5mg/10mg"]},
    "amitriptyline": {"generic": "Amitriptyline Hydrochloride", "class": "Tricyclic Antidepressant (TCA)", "common_forms": ["Tablet"], "common_strengths": ["10mg", "25mg", "50mg"]},
    "tryptomer": {"generic": "Amitriptyline", "class": "Tricyclic Antidepressant", "common_forms": ["Tablet"], "common_strengths": ["10mg", "25mg"]},
    "duloxetine": {"generic": "Duloxetine Hydrochloride", "class": "SNRI Antidepressant / Neuropathic Pain", "common_forms": ["Capsule"], "common_strengths": ["20mg", "30mg", "60mg"]},
    "duzela": {"generic": "Duloxetine", "class": "SNRI Antidepressant", "common_forms": ["Capsule"], "common_strengths": ["20mg", "30mg", "60mg"]},
    "gabapentin": {"generic": "Gabapentin", "class": "GABA Analog / Neuropathic Pain", "common_forms": ["Capsule", "Tablet"], "common_strengths": ["100mg", "300mg", "400mg"]},
    "gabapin": {"generic": "Gabapentin", "class": "Neuropathic Pain Agent", "common_forms": ["Capsule"], "common_strengths": ["100mg", "300mg"]},
    "pregabalin": {"generic": "Pregabalin", "class": "GABA Analog / Neuropathic Pain / Anxiolytic", "common_forms": ["Capsule"], "common_strengths": ["75mg", "150mg", "300mg"]},
    "pregeb": {"generic": "Pregabalin", "class": "Neuropathic Pain Agent", "common_forms": ["Capsule"], "common_strengths": ["75mg", "150mg"]},
    "lyrica": {"generic": "Pregabalin", "class": "Neuropathic Pain / Anticonvulsant", "common_forms": ["Capsule"], "common_strengths": ["75mg", "150mg"]},
    "levetiracetam": {"generic": "Levetiracetam", "class": "Anticonvulsant", "common_forms": ["Tablet", "Syrup", "Injection"], "common_strengths": ["250mg", "500mg", "750mg", "1000mg"]},
    "levipil": {"generic": "Levetiracetam", "class": "Anticonvulsant", "common_forms": ["Tablet"], "common_strengths": ["250mg", "500mg"]},
    "sodium valproate": {"generic": "Sodium Valproate", "class": "Anticonvulsant / Mood Stabilizer", "common_forms": ["Tablet", "CR Tablet", "Syrup"], "common_strengths": ["200mg", "300mg", "500mg"]},
    "encorate": {"generic": "Sodium Valproate", "class": "Anticonvulsant", "common_forms": ["CR Tablet"], "common_strengths": ["200mg", "300mg", "500mg"]},
    "carbamazepine": {"generic": "Carbamazepine", "class": "Anticonvulsant / Trigeminal Neuralgia", "common_forms": ["Tablet", "CR Tablet"], "common_strengths": ["100mg", "200mg", "400mg"]},
    "tegretol": {"generic": "Carbamazepine", "class": "Anticonvulsant", "common_forms": ["Tablet", "CR Tablet"], "common_strengths": ["100mg", "200mg"]},

    # Vitamins, Minerals & Supplements
    "calcium": {"generic": "Calcium Carbonate + Vitamin D3", "class": "Mineral Supplement", "common_forms": ["Tablet"], "common_strengths": ["500mg/250IU", "500mg/400IU"]},
    "shelcal": {"generic": "Calcium Carbonate + Vitamin D3", "class": "Calcium Supplement", "common_forms": ["Tablet", "Syrup"], "common_strengths": ["500mg", "250mg"]},
    "shelcal-500": {"generic": "Calcium Carbonate + Vitamin D3", "class": "Calcium Supplement", "common_forms": ["Tablet"], "common_strengths": ["500mg"]},
    "cipcal": {"generic": "Calcium Carbonate + Vitamin D3", "class": "Calcium Supplement", "common_forms": ["Tablet"], "common_strengths": ["500mg"]},
    "gemcal": {"generic": "Calcitriol + Calcium Carbonate + Zinc", "class": "Bone Health Supplement", "common_forms": ["Capsule"], "common_strengths": ["500mg"]},
    "vitamin d3": {"generic": "Cholecalciferol (Vitamin D3)", "class": "Vitamin Supplement", "common_forms": ["Capsule", "Sachet", "Drops"], "common_strengths": ["60,000 IU", "1000 IU", "2000 IU"]},
    "calcirol": {"generic": "Cholecalciferol (Vitamin D3)", "class": "Vitamin D Supplement", "common_forms": ["Sachet", "Capsule"], "common_strengths": ["60,000 IU"]},
    "cholecalciferol": {"generic": "Cholecalciferol", "class": "Vitamin D3 Supplement", "common_forms": ["Granules", "Capsule"], "common_strengths": ["60,000 IU"]},
    "d-rise": {"generic": "Cholecalciferol", "class": "Vitamin D3 Supplement", "common_forms": ["Capsule", "Sachet"], "common_strengths": ["60,000 IU"]},
    "becosules": {"generic": "Vitamin B-Complex + Vitamin C", "class": "Multivitamin", "common_forms": ["Capsule"], "common_strengths": ["Standard"]},
    "neurobion": {"generic": "Vitamin B1 + B6 + B12", "class": "Neurotropic B-Vitamins", "common_forms": ["Tablet", "Injection"], "common_strengths": ["Forte"]},
    "neurobion forte": {"generic": "Vitamin B-Complex with B12", "class": "Neurotropic B-Vitamins", "common_forms": ["Tablet"], "common_strengths": ["Forte"]},
    "methylcobalamin": {"generic": "Methylcobalamin (Vitamin B12)", "class": "Vitamin B12 Analog", "common_forms": ["Tablet", "Injection"], "common_strengths": ["500mcg", "1500mcg"]},
    "methycobal": {"generic": "Methylcobalamin", "class": "Vitamin B12", "common_forms": ["Tablet", "Injection"], "common_strengths": ["500mcg"]},
    "nurokind": {"generic": "Methylcobalamin", "class": "Vitamin B12", "common_forms": ["Tablet", "Injection"], "common_strengths": ["500mcg", "1500mcg"]},
    "nurokind-plus": {"generic": "Methylcobalamin + Alpha Lipoic Acid + Folic Acid", "class": "Neuropathy Supplement", "common_forms": ["Capsule"], "common_strengths": ["Standard"]},
    "zinc": {"generic": "Zinc Sulfate / Gluconate", "class": "Essential Trace Mineral", "common_forms": ["Tablet", "Syrup"], "common_strengths": ["20mg", "50mg"]},
    "zinconia": {"generic": "Zinc Acetate", "class": "Mineral Supplement", "common_forms": ["Tablet", "Syrup"], "common_strengths": ["50mg", "20mg/5ml"]},
    "iron": {"generic": "Ferrous Ascorbate + Folic Acid", "class": "Hematinic Iron Supplement", "common_forms": ["Tablet", "Syrup"], "common_strengths": ["100mg/1.5mg"]},
    "orofer-xt": {"generic": "Ferrous Ascorbate + Folic Acid", "class": "Hematinic", "common_forms": ["Tablet", "Syrup"], "common_strengths": ["100mg/1.5mg"]},
    "orofer xt": {"generic": "Ferrous Ascorbate + Folic Acid", "class": "Hematinic", "common_forms": ["Tablet", "Syrup"], "common_strengths": ["100mg/1.5mg"]},
    "autrin": {"generic": "Ferrous Fumarate + Vitamin B12 + Folic Acid", "class": "Hematinic", "common_forms": ["Capsule"], "common_strengths": ["Standard"]},
    "fefol": {"generic": "Iron + Folic Acid", "class": "Hematinic", "common_forms": ["Capsule"], "common_strengths": ["Standard"]},
    "limcee": {"generic": "Ascorbic Acid (Vitamin C)", "class": "Antioxidant Vitamin", "common_forms": ["Chewable Tablet"], "common_strengths": ["500mg"]},
    "celin": {"generic": "Vitamin C", "class": "Vitamin Supplement", "common_forms": ["Chewable Tablet"], "common_strengths": ["500mg"]},
    "evion": {"generic": "Tocopheryl Acetate (Vitamin E)", "class": "Antioxidant Vitamin", "common_forms": ["Capsule"], "common_strengths": ["200mg", "400mg", "600mg"]},
    "folic acid": {"generic": "Folic Acid (Vitamin B9)", "class": "Essential B-Vitamin", "common_forms": ["Tablet"], "common_strengths": ["5mg"]},
    "folvite": {"generic": "Folic Acid", "class": "Vitamin Supplement", "common_forms": ["Tablet"], "common_strengths": ["5mg"]},

    # Thyroid & Urology
    "levothyroxine": {"generic": "Levothyroxine Sodium", "class": "Thyroid Hormone Replacement", "common_forms": ["Tablet"], "common_strengths": ["25mcg", "50mcg", "75mcg", "100mcg", "125mcg"]},
    "thyronorm": {"generic": "Levothyroxine Sodium", "class": "Thyroid Hormone", "common_forms": ["Tablet"], "common_strengths": ["25mcg", "50mcg", "75mcg", "100mcg", "125mcg"]},
    "eltroxin": {"generic": "Levothyroxine Sodium", "class": "Thyroid Hormone", "common_forms": ["Tablet"], "common_strengths": ["25mcg", "50mcg", "100mcg"]},
    "tamsulosin": {"generic": "Tamsulosin Hydrochloride", "class": "Alpha-1A Adrenoceptor Blocker", "common_forms": ["Capsule", "MR Tablet"], "common_strengths": ["0.4mg"]},
    "urimax": {"generic": "Tamsulosin Hydrochloride", "class": "Alpha-1A Blocker", "common_forms": ["Capsule"], "common_strengths": ["0.4mg"]},
    "silodosin": {"generic": "Silodosin", "class": "Alpha-1A Adrenoceptor Blocker", "common_forms": ["Capsule"], "common_strengths": ["4mg", "8mg"]},
    "silodal": {"generic": "Silodosin", "class": "Alpha-1A Blocker", "common_forms": ["Capsule"], "common_strengths": ["4mg", "8mg"]},
    "finasteride": {"generic": "Finasteride", "class": "5-Alpha Reductase Inhibitor", "common_forms": ["Tablet"], "common_strengths": ["1mg", "5mg"]},

    # Rehydration, IV Fluids & Emergency Care
    "ors": {"generic": "Oral Rehydration Salts", "class": "Oral Electrolyte & Fluid Replenishment", "common_forms": ["Sachet", "Solution"], "common_strengths": ["20.5g", "21.8g"]},
    "oral rehydration salts": {"generic": "Oral Rehydration Salts", "class": "Oral Electrolyte & Fluid Replenishment", "common_forms": ["Sachet"], "common_strengths": ["20.5g"]},
    "electral": {"generic": "Oral Rehydration Salts", "class": "Oral Electrolyte & Fluid Replenishment", "common_forms": ["Sachet", "Liquid"], "common_strengths": ["21.8g"]},
    "dextrose": {"generic": "Dextrose Intravenous Solution", "class": "IV Carbohydrate & Fluid Replacement", "common_forms": ["IV Infusion"], "common_strengths": ["5%", "10%", "25%"]},
    "5% dextrose": {"generic": "Dextrose 5% (D5W)", "class": "IV Carbohydrate & Fluid Replacement", "common_forms": ["IV Infusion"], "common_strengths": ["5%", "500ml"]},
    "d5w": {"generic": "Dextrose 5% in Water", "class": "IV Fluid Replacement", "common_forms": ["IV Infusion"], "common_strengths": ["5%", "500ml"]},
    "dns": {"generic": "Dextrose 5% + Normal Saline 0.9%", "class": "IV Fluid & Electrolyte Replacement", "common_forms": ["IV Infusion"], "common_strengths": ["500ml", "1000ml"]},
    "normal saline": {"generic": "Sodium Chloride 0.9%", "class": "Isotonic IV Crystalloid", "common_forms": ["IV Infusion"], "common_strengths": ["0.9%", "500ml"]},
    "ringer lactate": {"generic": "Compound Sodium Lactate", "class": "Isotonic IV Crystalloid", "common_forms": ["IV Infusion"], "common_strengths": ["500ml"]},
    "hydrocortisone": {"generic": "Hydrocortisone Sodium Succinate", "class": "Systemic Corticosteroid", "common_forms": ["Injection", "Tablet", "Cream"], "common_strengths": ["100mg", "10mg"]},
    "dexamethasone": {"generic": "Dexamethasone", "class": "Systemic Corticosteroid", "common_forms": ["Tablet", "Injection"], "common_strengths": ["0.5mg", "4mg/ml"]},
    "dexona": {"generic": "Dexamethasone", "class": "Systemic Corticosteroid", "common_forms": ["Tablet", "Injection"], "common_strengths": ["0.5mg", "4mg/ml"]},
    "avil": {"generic": "Pheniramine Maleate", "class": "First-generation Antihistamine", "common_forms": ["Tablet", "Injection"], "common_strengths": ["25mg", "50mg", "22.75mg/ml"]},

    # Additional Psychiatry & Neurology
    "risperidone": {"generic": "Risperidone", "class": "Atypical Antipsychotic", "common_forms": ["Tablet", "Syrup"], "common_strengths": ["1mg", "2mg", "3mg", "4mg"]},
    "risdone": {"generic": "Risperidone", "class": "Atypical Antipsychotic", "common_forms": ["Tablet"], "common_strengths": ["1mg", "2mg"]},
    "olanzapine": {"generic": "Olanzapine", "class": "Atypical Antipsychotic", "common_forms": ["Tablet", "MD Tablet"], "common_strengths": ["2.5mg", "5mg", "10mg"]},
    "olanex": {"generic": "Olanzapine", "class": "Atypical Antipsychotic", "common_forms": ["Tablet"], "common_strengths": ["5mg", "10mg"]},
    "quetiapine": {"generic": "Quetiapine Fumarate", "class": "Atypical Antipsychotic", "common_forms": ["Tablet", "SR Tablet"], "common_strengths": ["25mg", "50mg", "100mg", "200mg"]},
    "qutipin": {"generic": "Quetiapine", "class": "Atypical Antipsychotic", "common_forms": ["Tablet"], "common_strengths": ["25mg", "50mg", "100mg"]},
    "haloperidol": {"generic": "Haloperidol", "class": "Typical Antipsychotic", "common_forms": ["Tablet", "Injection"], "common_strengths": ["1.5mg", "5mg", "5mg/ml"]},
    "serenace": {"generic": "Haloperidol", "class": "Typical Antipsychotic", "common_forms": ["Tablet", "Injection"], "common_strengths": ["1.5mg", "5mg"]},
    "trihexyphenidyl": {"generic": "Trihexyphenidyl Hydrochloride", "class": "Anticholinergic / Antiparkinsonian", "common_forms": ["Tablet"], "common_strengths": ["2mg"]},
    "pacitane": {"generic": "Trihexyphenidyl Hydrochloride", "class": "Anticholinergic / Antiparkinsonian", "common_forms": ["Tablet"], "common_strengths": ["2mg"]},
    "phenytoin": {"generic": "Phenytoin Sodium", "class": "Anticonvulsant", "common_forms": ["Tablet", "Capsule", "Injection"], "common_strengths": ["100mg", "50mg/ml"]},
    "eptoin": {"generic": "Phenytoin Sodium", "class": "Anticonvulsant", "common_forms": ["Tablet"], "common_strengths": ["100mg"]},
    "lithium": {"generic": "Lithium Carbonate", "class": "Mood Stabilizer", "common_forms": ["Tablet", "SR Tablet"], "common_strengths": ["300mg", "400mg"]},
    "betahistine": {"generic": "Betahistine Dihydrochloride", "class": "Histamine H1 Agonist (Antivertigo)", "common_forms": ["Tablet"], "common_strengths": ["8mg", "16mg", "24mg"]},
    "vertin": {"generic": "Betahistine", "class": "Antivertigo Agent", "common_forms": ["Tablet"], "common_strengths": ["8mg", "16mg"]},
}


def normalize_medicine_name(candidate_text: str, similarity_threshold: float = 0.65) -> dict[str, Any]:
    """
    Compares candidate OCR text against the medicine reference database.
    Computes fuzzy similarity ratios, compiles top candidate matches, and classifies status.

    Rules:
    - If similarity >= 0.90: 'Verified Exact'
    - If 0.65 <= similarity < 0.90: 'Likely Match'
    - If similarity < 0.65: 'Uncertain / Review Needed' (matched_name is NOT guessed)
    """
    clean_text = candidate_text.strip().lower()
    clean_text = re.sub(r"^(tab|cap|inj|syr|susp|drop|drp|ointment|crm|tablet|capsule|t|c)\.?\s*", "", clean_text)
    clean_medicine_word = re.sub(r"\s+\d+.*$", "", clean_text).strip()

    if not clean_medicine_word:
        clean_medicine_word = clean_text

    # Calculate similarity scores across all database entries
    scored_candidates: list[tuple[str, float]] = []
    for db_key in MEDICINE_REFERENCE_DB:
        if clean_medicine_word == db_key:
            scored_candidates.append((db_key, 1.0))
        else:
            score = SequenceMatcher(None, clean_medicine_word, db_key).ratio()
            scored_candidates.append((db_key, score))

    scored_candidates.sort(key=lambda x: x[1], reverse=True)

    best_match_key = None
    best_score = 0.0
    if scored_candidates:
        best_match_key, best_score = scored_candidates[0]

    # Collect top candidates above 0.45 threshold to present to the user
    candidate_matches = []
    for cand_key, score in scored_candidates[:4]:
        if score >= 0.45:
            candidate_matches.append({
                "candidate_name": cand_key.title(),
                "generic_name": MEDICINE_REFERENCE_DB[cand_key]["generic"],
                "therapeutic_class": MEDICINE_REFERENCE_DB[cand_key]["class"],
                "similarity_score": round(score, 3),
            })

    if best_score >= 0.90:
        status = "Verified Exact"
        final_matched_name = best_match_key.title() if best_match_key else None
        final_generic = MEDICINE_REFERENCE_DB[best_match_key]["generic"] if best_match_key else None
        final_class = MEDICINE_REFERENCE_DB[best_match_key]["class"] if best_match_key else None
    elif best_score >= similarity_threshold:
        status = "Likely Match"
        final_matched_name = best_match_key.title() if best_match_key else None
        final_generic = MEDICINE_REFERENCE_DB[best_match_key]["generic"] if best_match_key else None
        final_class = MEDICINE_REFERENCE_DB[best_match_key]["class"] if best_match_key else None
    else:
        # Never silently replace an unclear medicine name with a guessed name
        status = "Uncertain / Review Needed"
        final_matched_name = None
        final_generic = None
        final_class = None

    # Length guard: For very short tokens (<= 2 characters), fuzzy ratio matching
    # produces statistical false-positives (e.g. 'PR' matching 'Pari', 'Cipro').
    # Only allow exact matches; otherwise classify as Uncertain and clear spurious candidates.
    if len(clean_medicine_word) <= 2 and clean_medicine_word != best_match_key:
        status = "Uncertain / Review Needed"
        final_matched_name = None
        final_generic = None
        final_class = None
        candidate_matches = []

    return {
        "candidate": candidate_text,
        "clean_query": clean_medicine_word,
        "matched_name": final_matched_name,
        "generic_name": final_generic,
        "therapeutic_class": final_class,
        "similarity_score": round(best_score, 3),
        "status": status,
        "candidate_matches": candidate_matches,
        "common_forms": MEDICINE_REFERENCE_DB[best_match_key]["common_forms"] if (best_match_key and status != "Uncertain / Review Needed") else [],
        "common_strengths": MEDICINE_REFERENCE_DB[best_match_key]["common_strengths"] if (best_match_key and status != "Uncertain / Review Needed") else [],
    }


def extract_prescription_fields(ocr_text: str) -> tuple[PrescriptionMetadata, list[ExtractedPrescriptionItem]]:
    """
    Parses OCR transcription lines into structured prescription entities.

    SAFETY CONSTRAINT:
    Does NOT infer missing dosages, frequencies, routes, instructions, or durations.
    Missing fields are marked explicitly as 'Not specified'.
    """
    lines = [line.strip() for line in ocr_text.splitlines() if line.strip()]
    metadata = PrescriptionMetadata()
    items: list[ExtractedPrescriptionItem] = []

    date_pattern = re.compile(r"\b(\d{1,2}[-/.](?:\d{1,2}|[A-Za-z]{3})[-/.](?:\d{2,4}))\b", re.IGNORECASE)
    prescriber_pattern = re.compile(r"\b(Dr\.?|Doctor|Prof\.?)\b", re.IGNORECASE)
    credentials_pattern = re.compile(r"\b(M\.?B\.?B\.?S\.?|S\.?M\.?O\.?|F\.?C\.?P\.?S\.?|M\.?D\.?|M\.?S\.?|F\.?R\.?C\.?P\.?)\b", re.IGNORECASE)
    reg_pattern = re.compile(r"\b([RA]eg(?:\.|d|istration)?\s*(?:No\.?)?[:\s]*[A-Za-z0-9\-\.\s\(\)\/]+(?:\)|\b))", re.IGNORECASE)
    hospital_pattern = re.compile(r"\b(Hospital|Clinic|Healthcare|Dispensary|Nursing\s+Home|Medical\s+Centre)\b", re.IGNORECASE)
    title_pattern = re.compile(r"\b(Senior\s+Medical\s+Officer|Medical\s+Officer|Consultant|Surgeon|Physician|Specialist)\b", re.IGNORECASE)
    contact_pattern = re.compile(
        r"\b(Mob(?:ile)?\.?|Phone|Telephone|Tel|Cell)[:\s]*(?:Resi\.?|Off\.?|Clinic)?[:\s]*([0-9\-\+\s]{7,18})\b",
        re.IGNORECASE,
    )

    patient_name_pat = re.compile(r"^Name[:\s]+(.*)$", re.IGNORECASE)
    patient_honorific_pat = re.compile(r"^(?:Mr\.?|Mrs\.?|Ms\.?|Miss|Master)\s+([A-Za-z][A-Za-z\s\.]{1,40})$", re.IGNORECASE)
    sex_pat = re.compile(r"^Sex[:\s]+(.*)$", re.IGNORECASE)
    age_pat = re.compile(r"^Age[:\s]+(.*)$", re.IGNORECASE)
    opd_pat = re.compile(r"^OPD\s*(?:No\.?)?[:\s]+(.*)$", re.IGNORECASE)

    diag_pat = re.compile(r"^Diagnosis[:\s]+(.*)$", re.IGNORECASE)
    vitals_header = re.compile(r"^Vitals[:\s]*$", re.IGNORECASE)
    vital_line_pat = re.compile(
        r"^(?:-\s*)?(BP|SpO[2₂]|Pulse(?:\s*Rate)?|PR|HR|Heart\s*Rate|RR|Temp(?:erature)?|Weight|Wt)\b[:\s]*(.*)$|"
        r"\b(\d{2,3}\/\d{2,3}\s*(?:mmHg)?|\d{2,3}\s*bpm|\d{2,3}\s*\/min)\b",
        re.IGNORECASE,
    )

    rx_header = re.compile(r"^(?:Prescription\s*\(Rx\)|Rx|Prescription)[:\s]*$", re.IGNORECASE)
    advice_header = re.compile(r"^Advice[:\s]*$", re.IGNORECASE)
    advice_line_pat = re.compile(
        r"^(?:-\s*)?(Diet|Walk(?:\s*\/\s*Exercise)?|Exercise|Rest|Bed\s+rest|Adequate\s+fluid\s+intake|Fluid\s+intake|Plenty\s+of\s+fluids|Avoid\s+oily\s+food)\b",
        re.IGNORECASE,
    )
    followup_pat = re.compile(r"^(?:Follow-?up|Review)[:\s]+(.*)$", re.IGNORECASE)
    address_pat = re.compile(r"^(?:Address[:\s]+)?([0-9A-Za-z\-\/,\s]+(?:Nagar|Road|Street|Kota|Raj|Delhi|Mumbai|Colony|Lane|\d{6}).*)$", re.IGNORECASE)

    strength_pattern = re.compile(r"\b(\d+(?:\.\d+)?\s*(?:mg|g|mcg|ml|iu|%|mg\/5ml|mcg\/puff))\b", re.IGNORECASE)
    form_pattern = re.compile(r"\b(Tab(?:let)?s?|Cap(?:sule)?s?|Syr(?:up)?|Susp(?:ension)?|Inj(?:ection)?|Drops?|Ointment|Cream|Inhaler|Suppository|Sachets?|Infusion|Vial|Ampoule|T|Cap|Tab)\b\.?", re.IGNORECASE)
    frequency_pattern = re.compile(r"\b(\d-\d-\d|\d\+\d\+\d|once\s+daily|twice\s+daily|three\s+times\s+daily|b\.?i\.?d\.?|t\.?i\.?d\.?|q\.?i\.?d\.?|o\.?d\.?|q8h|q12h|prn|sos|stat|at\s+bedtime|1\s*BD|1\s*OD(?:\s*AC|\s*HS)?|10P)\b", re.IGNORECASE)
    duration_pattern = re.compile(r"\b(\d+\s*(?:days?|weeks?|months?|d|wks?|mths?))\b", re.IGNORECASE)
    route_pattern = re.compile(r"\b(oral|topical|sublingual|ophthalmic|otic|inhalation|iv|im|intravenous|intramuscular)\b", re.IGNORECASE)
    instructions_pattern = re.compile(r"\b(before\s+food|after\s+food|with\s+food|empty\s+stomach|a\.?c\.?|p\.?c\.?|at\s+night|morning|\d{1,2}\s*(?:AM|PM))\b", re.IGNORECASE)

    form_norm_map = {
        "tab": "Tablet",
        "tabs": "Tablet",
        "tablet": "Tablet",
        "tablets": "Tablet",
        "t": "Tablet",
        "cap": "Capsule",
        "caps": "Capsule",
        "capsule": "Capsule",
        "capsules": "Capsule",
        "syr": "Syrup",
        "syrup": "Syrup",
        "susp": "Suspension",
        "suspension": "Suspension",
        "inj": "Injection",
        "injection": "Injection",
        "drops": "Drops",
        "drop": "Drops",
        "ointment": "Ointment",
        "cream": "Cream",
        "inhaler": "Inhaler",
        "suppository": "Suppository",
        "sachet": "Sachet",
        "sachets": "Sachet",
        "infusion": "IV Infusion",
        "vial": "Vial",
        "ampoule": "Ampoule",
    }

    in_advice_section = False

    for line in lines:
        # Check section headers
        if vitals_header.match(line):
            continue
        if rx_header.match(line):
            in_advice_section = False
            continue
        if advice_header.match(line):
            in_advice_section = True
            continue

        # Prescriber info
        if prescriber_pattern.search(line) and not metadata.prescriber_name:
            metadata.prescriber_name = line
            continue
        if credentials_pattern.search(line) and not form_pattern.search(line):
            if not metadata.prescriber_credentials:
                metadata.prescriber_credentials = line
            continue
        if title_pattern.search(line) and not form_pattern.search(line):
            if metadata.prescriber_credentials:
                metadata.prescriber_credentials += f", {line}"
            else:
                metadata.prescriber_credentials = line
            continue
        if reg_pattern.search(line):
            reg_match = reg_pattern.search(line)
            if reg_match:
                metadata.registration_number = reg_match.group(1)
            continue
        if hospital_pattern.search(line) and not form_pattern.search(line):
            if not metadata.clinic_or_hospital:
                metadata.clinic_or_hospital = line
            continue
        if contact_pattern.search(line):
            c_match = contact_pattern.search(line)
            if c_match:
                metadata.prescriber_contact = c_match.group(0)
            continue

        # Patient Info
        if patient_name_pat.match(line):
            metadata.patient_name = patient_name_pat.match(line).group(1).strip()
            continue
        if (
            not metadata.patient_name
            and patient_honorific_pat.match(line)
            and not prescriber_pattern.search(line)
            and not form_pattern.search(line)
        ):
            metadata.patient_name = line.strip()
            continue
        if sex_pat.match(line):
            metadata.patient_sex = sex_pat.match(line).group(1).strip()
            continue
        if age_pat.match(line):
            metadata.patient_age = age_pat.match(line).group(1).strip()
            continue
        if opd_pat.match(line):
            metadata.opd_number = opd_pat.match(line).group(1).strip()
            continue
        if date_pattern.search(line):
            d_match = date_pattern.search(line)
            if not metadata.prescription_date:
                metadata.prescription_date = d_match.group(1)
            if line.lower().startswith("date") or len(line) < 20:
                continue

        # Clinical Assessment
        if diag_pat.match(line):
            metadata.diagnosis = diag_pat.match(line).group(1).strip()
            continue

        # Vitals
        if vital_line_pat.search(line) and not form_pattern.search(line):
            metadata.vitals.append(line.lstrip("- ").strip())
            continue

        # Advice & Follow-up
        if followup_pat.match(line):
            metadata.follow_up = followup_pat.match(line).group(1).strip()
            continue
        if in_advice_section and (line.startswith("-") or advice_line_pat.search(line)):
            metadata.advice.append(line.lstrip("- ").strip())
            continue
        if not in_advice_section and advice_line_pat.search(line) and not form_pattern.search(line):
            metadata.advice.append(line.lstrip("- ").strip())
            continue

        # Address and Clinic Location Detection
        address_markers = [
            r"\b(plot\s*#?|colony|road|rd\.?|street|st\.?|lane|avenue|marg|sector|enclave|block|floor|bhavan)\b",
            r"\b(secunderabad|hyderabad|trimulgherry|bengaluru|bangalore|mumbai|delhi|kolkata|chennai|pune|kota|jaipur|raj(?:asthan)?|telangana|andhra|gujarat)\b",
            r"\b[1-9]\d{5}\b",  # 6-digit postal pin code (e.g. 500015, 324005)
            r"^address[:\s]+",
            r"\b(near|opposite|opp\.?|behind|beside)\b",
        ]
        if any(re.search(pat, line, re.IGNORECASE) for pat in address_markers) and not form_pattern.search(line):
            addr_text = re.sub(r"^Address[:\s]+", "", line, flags=re.IGNORECASE).strip()
            if metadata.clinic_address:
                if addr_text.lower() not in metadata.clinic_address.lower():
                    metadata.clinic_address += f", {addr_text}"
            else:
                metadata.clinic_address = addr_text
            continue

        # Clinic timing and working hours
        timing_pattern = re.compile(
            r"\b(timing|timings|working\s+hours|clinic\s+hours|closed|sunday|mon(?:day)?\s*-\s*sat(?:urday)?|\d{1,2}(?::\d{2})?\s*(?:am|pm)\s*-\s*\d{1,2}(?::\d{2})?\s*(?:am|pm))\b",
            re.IGNORECASE,
        )
        if timing_pattern.search(line) and not form_pattern.search(line) and not frequency_pattern.search(line):
            continue

        # Extract Item fields - DO NOT INFER MISSING VALUES
        form_match = form_pattern.search(line)
        if form_match:
            raw_form = form_match.group(1).lower()
            dosage_form = form_norm_map.get(raw_form, form_match.group(1).title())
        else:
            dosage_form = "Not specified"

        strength_match = strength_pattern.search(line)
        strength = strength_match.group(1) if strength_match else "Not specified"

        freq_match = frequency_pattern.search(line)
        frequency = freq_match.group(1) if freq_match else "Not specified"

        duration_match = duration_pattern.search(line)
        duration = duration_match.group(1) if duration_match else "Not specified"

        route_match = route_pattern.search(line)
        route = route_match.group(1).title() if route_match else "Not specified"

        inst_match = instructions_pattern.search(line)
        instructions = inst_match.group(1).title() if inst_match else "Not specified"

        # Candidate medicine word: strip recognized tokens
        candidate_words = line
        for pat in (form_pattern, strength_pattern, frequency_pattern, duration_pattern, route_pattern, instructions_pattern):
            candidate_words = pat.sub("", candidate_words)
        cleaned_candidate = re.sub(r"^[0-9\.\-\)\s–]+", "", candidate_words).strip()
        cleaned_candidate = re.sub(r"[,\;:\–\-]", " ", cleaned_candidate).strip()
        cleaned_candidate = re.sub(r"\s+", " ", cleaned_candidate)

        if len(cleaned_candidate) < 2:
            cleaned_candidate = line.split()[0] if line.split() else "Unknown"

        norm_res = normalize_medicine_name(cleaned_candidate)

        # Safety Gate: Filter out non-medicine noise
        # A legitimate medicine line MUST have medical dosage syntax OR be a recognized medicine name
        has_medical_syntax = bool(
            form_match or strength_match or freq_match or duration_match or inst_match
        )
        is_known_drug = bool(
            norm_res["status"] in ("Verified Exact", "Likely Match") and norm_res["similarity_score"] >= 0.60
        )

        if not has_medical_syntax and not is_known_drug:
            # Drop arbitrary non-medical header lines, phone numbers, or addresses that leaked through
            continue

        item = ExtractedPrescriptionItem(
            raw_text=line,
            medicine_name=cleaned_candidate,
            normalized_name=norm_res["matched_name"],
            generic_name=norm_res["generic_name"],
            match_confidence=norm_res["similarity_score"],
            status=norm_res["status"],
            dosage_form=dosage_form,
            strength=strength,
            frequency=frequency,
            duration=duration,
            route=route,
            instructions=instructions,
            candidate_matches=norm_res.get("candidate_matches", []),
            user_confirmed=False,
        )
        items.append(item)

    # Maintain patient_info string for backwards compatibility
    parts = []
    if metadata.patient_name:
        parts.append(metadata.patient_name)
    if metadata.patient_sex:
        parts.append(metadata.patient_sex)
    if metadata.patient_age:
        parts.append(metadata.patient_age)
    if parts:
        metadata.patient_info = ", ".join(parts)

    return metadata, items


CLINICAL_PHRASE_LEXICON: dict[str, tuple[str, str]] = {
    "adequate fluid intake": ("Adequate fluid intake", "Clinical Advice"),
    "fluid intake": ("fluid intake", "Clinical Advice"),
    "plenty of fluids": ("plenty of fluids", "Clinical Advice"),
    "oral rehydration salts": ("Oral Rehydration Salts", "Medicine / Rehydration"),
    "oral rehydration": ("oral rehydration", "Clinical Advice"),
    "5% dextrose": ("5% Dextrose", "Medicine / IV Fluid"),
    "dextrose": ("Dextrose", "Medicine / IV Fluid"),
    "normal saline": ("Normal Saline", "Medicine / IV Fluid"),
    "ringer lactate": ("Ringer Lactate", "Medicine / IV Fluid"),
    "sachets": ("sachets", "Dosage Form"),
    "sachet": ("sachet", "Dosage Form"),
    "tablet": ("Tablet", "Dosage Form"),
    "capsule": ("Capsule", "Dosage Form"),
    "injection": ("Injection", "Dosage Form"),
    "syrup": ("Syrup", "Dosage Form"),
    "giddiness": ("giddiness", "Symptom / Complaint"),
    "restlessness": ("restlessness", "Symptom / Complaint"),
    "hypoglycemia": ("hypoglycemia", "Diagnosis / Assessment"),
    "hyperglycemia": ("hyperglycemia", "Diagnosis / Assessment"),
    "hypertension": ("hypertension", "Diagnosis / Assessment"),
    "dehydration": ("dehydration", "Diagnosis / Assessment"),
    "schizophrenia": ("schizophrenia", "Diagnosis / Assessment"),
    "breathlessness": ("breathlessness", "Symptom / Complaint"),
    "palpitations": ("palpitations", "Symptom / Complaint"),
    "headache": ("headache", "Symptom / Complaint"),
    "vomiting": ("vomiting", "Symptom / Complaint"),
    "diarrhea": ("diarrhea", "Symptom / Complaint"),
    "weakness": ("weakness", "Symptom / Complaint"),
    "adequate": ("Adequate", "Clinical Advice"),
    "after food": ("after food", "Administration Instruction"),
    "before food": ("before food", "Administration Instruction"),
    "empty stomach": ("empty stomach", "Administration Instruction"),
    "at bedtime": ("at bedtime", "Administration Instruction"),
    "twice daily": ("twice daily", "Frequency"),
    "once daily": ("once daily", "Frequency"),
    "follow up": ("Follow up", "Clinical Advice"),
    "bed rest": ("bed rest", "Clinical Advice"),
    "signature of doctor": ("Signature of Doctor", "Prescriber"),
}

_PROTECTED_SAFE_WORDS = {
    "dr", "mr", "mrs", "ms", "opd", "ip", "no", "id", "rx", "pr", "bp", "rbs",
    "spo2", "hr", "rr", "wt", "iv", "im", "od", "bd", "tds", "qid", "hs", "ac",
    "pc", "sos", "stat", "ors", "dns", "d5w", "rl", "ns", "name", "age", "sex",
    "date", "adv", "imp", "oe", "co", "signature", "of", "doctor", "hospital",
    "university", "research", "centre", "center", "colony", "road", "nagar",
}


def _ocr_skeleton(text: str) -> str:
    """Normalizes common handwritten-OCR character confusions for fuzzy matching."""
    s = text.lower().strip()
    replacements = [
        ("ph", "f"),
        ("tnb", "int"),
        ("nb", "nt"),
        ("rn", "m"),
        ("vv", "w"),
        ("cl", "d"),
        ("ck", "ch"),
        ("ek", "et"),
        ("0", "o"),
        ("1", "i"),
        ("5", "s"),
        ("8", "b"),
        ("@", "a"),
    ]
    for src, dst in replacements:
        s = s.replace(src, dst)
    return re.sub(r"[^a-z]", "", s)


def _match_clinical_candidate(token_text: str) -> tuple[str, str, float] | None:
    """Finds the best clinical phrase or medicine guess for a noisy OCR token/n-gram."""
    if "/" in token_text or "@" in token_text:
        return None
    raw_clean = re.sub(r"[^A-Za-z0-9%\s\-]", "", token_text).strip()
    if len(raw_clean) < 4:
        return None
    low = raw_clean.lower()

    # Exact match already correct -> no suggestion needed
    if low in _PROTECTED_SAFE_WORDS or low in CLINICAL_PHRASE_LEXICON or low in MEDICINE_REFERENCE_DB:
        return None
    # Do not alter pure numbers, dates, phone numbers, or short alphanumeric IDs
    if sum(ch.isdigit() for ch in raw_clean) > len(raw_clean) * 0.45:
        return None

    # Handle numeric prefix attached to noisy word like "2ocleks" / "2g0cheks" -> "2 sachets"
    num_prefix = ""
    match_target = raw_clean
    m_pref = re.match(r"^(\d{1,2})\s*([A-Za-z0-9]{4,})$", raw_clean)
    if m_pref:
        num_prefix = m_pref.group(1) + " "
        match_target = m_pref.group(2)

    skel = _ocr_skeleton(match_target)
    if len(skel) < 4:
        return None

    best_score = 0.0
    best_display = ""
    best_cat = ""

    # Search clinical phrases
    for key, (display, category) in CLINICAL_PHRASE_LEXICON.items():
        if abs(len(key.replace(" ", "")) - len(match_target.replace(" ", ""))) > max(4, len(key) // 2):
            continue
        s1 = SequenceMatcher(None, match_target.lower(), key).ratio()
        s2 = SequenceMatcher(None, skel, _ocr_skeleton(key)).ratio()
        score = 0.40 * s1 + 0.60 * s2
        if score > best_score:
            best_score = score
            best_display = f"{num_prefix}{display}".strip()
            best_cat = category

    # Search expanded medicine reference DB (stricter threshold to avoid header false positives)
    for med_key, info in MEDICINE_REFERENCE_DB.items():
        if len(med_key) < 4:
            continue
        if abs(len(med_key) - len(match_target)) > max(3, len(med_key) // 2):
            continue
        s1 = SequenceMatcher(None, match_target.lower(), med_key).ratio()
        s2 = SequenceMatcher(None, skel, _ocr_skeleton(med_key)).ratio()
        score = 0.55 * s1 + 0.45 * s2
        if score >= 0.72 and score > best_score:
            best_score = score
            best_display = f"{num_prefix}{med_key.title()} ({info['generic']})".strip()
            best_cat = "Medicine Guess"

    if best_score >= 0.64 and best_display.lower() != low:
        return best_display, best_cat, round(best_score, 3)
    return None


def suggest_clinical_corrections(ocr_text: str) -> tuple[str, list[dict[str, str]]]:
    """
    Analyzes raw OCR text for probable misread medicines, dosage forms, symptoms,
    and instructions (e.g. 'PHluid tnbake' -> 'fluid intake', '2ocleks' -> '2 sachets').

    SAFETY: Returns a separate suggested text and explicit diff list for human review;
    does NOT silently overwrite raw OCR inside extract_prescription_fields.
    """
    if not ocr_text or not ocr_text.strip():
        return ocr_text or "", []

    suggestions: list[dict[str, str]] = []
    seen_pairs: set[tuple[str, str]] = set()
    new_lines: list[str] = []

    for line in ocr_text.splitlines():
        words = line.split()
        if not words:
            new_lines.append(line)
            continue

        out_words: list[str] = []
        i = 0
        while i < len(words):
            matched_span = False
            # Try 3-word and 2-word phrases first (e.g. "Adeauak PHluid tnbake", "PHluid tnbake")
            for span in (3, 2):
                if i + span <= len(words):
                    phrase = " ".join(words[i : i + span])
                    # Skip if all words in phrase are already clean short protected words
                    clean_parts = [re.sub(r"[^A-Za-z0-9]", "", w).lower() for w in words[i : i + span]]
                    if all(cp in _PROTECTED_SAFE_WORDS or cp in MEDICINE_REFERENCE_DB for cp in clean_parts if cp):
                        continue
                    cand = _match_clinical_candidate(phrase)
                    if cand is not None and cand[2] >= 0.68:
                        sugg_text, cat, conf = cand
                        trailing = ""
                        if words[i + span - 1][-1] in ",.;:":
                            trailing = words[i + span - 1][-1]
                        # For medicine guesses with "(Generic)", insert clean name into text
                        clean_replace = sugg_text.split(" (")[0] if "Medicine Guess" in cat else sugg_text
                        out_words.append(clean_replace + trailing)
                        key_pair = (phrase.rstrip(",.;:"), sugg_text)
                        if key_pair not in seen_pairs:
                            seen_pairs.add(key_pair)
                            suggestions.append({
                                "original": phrase.rstrip(",.;:"),
                                "suggested": sugg_text,
                                "category": cat,
                                "confidence": f"{conf:.0%}",
                            })
                        i += span
                        matched_span = True
                        break
            if matched_span:
                continue

            # Try single word
            w = words[i]
            punct_prefix = ""
            punct_suffix = ""
            core = w
            while core and core[0] in "([{-":
                punct_prefix += core[0]
                core = core[1:]
            while core and core[-1] in ",.;:)]}":
                punct_suffix = core[-1] + punct_suffix
                core = core[:-1]

            cand = _match_clinical_candidate(core) if core else None
            if cand is not None and cand[2] >= 0.64:
                sugg_text, cat, conf = cand
                clean_replace = sugg_text.split(" (")[0] if "Medicine Guess" in cat else sugg_text
                out_words.append(f"{punct_prefix}{clean_replace}{punct_suffix}")
                key_pair = (core, sugg_text)
                if key_pair not in seen_pairs:
                    seen_pairs.add(key_pair)
                    suggestions.append({
                        "original": core,
                        "suggested": sugg_text,
                        "category": cat,
                        "confidence": f"{conf:.0%}",
                    })
            else:
                out_words.append(w)
            i += 1

        new_lines.append(" ".join(out_words))

    return "\n".join(new_lines), suggestions


def format_organized_ocr_text(
    ocr_text: str,
    metadata: PrescriptionMetadata | None = None,
    structured_items: list[ExtractedPrescriptionItem] | None = None,
) -> str:
    """
    Formats extracted OCR text and parsed clinical entities into cleanly separated,
    human-readable sections without inventing or altering clinical values.
    """
    raw = (ocr_text or "").strip()
    if metadata is None or structured_items is None:
        parsed_meta, parsed_items = extract_prescription_fields(raw)
        metadata = metadata or parsed_meta
        structured_items = structured_items if structured_items is not None else parsed_items

    suggested_text, suggestions = suggest_clinical_corrections(raw)
    if suggestions:
        sugg_meta, sugg_items = extract_prescription_fields(suggested_text)
        # Enrich missing sections with guessed fields only for clearly labeled suggestion display
        if not metadata.diagnosis and sugg_meta.diagnosis:
            metadata = PrescriptionMetadata(**{**asdict(metadata), "diagnosis": f"{sugg_meta.diagnosis} (Suggested)"})
        if not metadata.advice and sugg_meta.advice:
            metadata = PrescriptionMetadata(**{**asdict(metadata), "advice": sugg_meta.advice})
        if not structured_items and sugg_items:
            structured_items = sugg_items

    sections: list[str] = []

    prescriber_lines: list[str] = []
    if metadata.prescriber_name:
        prescriber_lines.append(f"Doctor:         {metadata.prescriber_name}")
    if metadata.prescriber_credentials:
        prescriber_lines.append(f"Qualifications: {metadata.prescriber_credentials}")
    if metadata.registration_number:
        prescriber_lines.append(f"Registration:   {metadata.registration_number}")
    if metadata.clinic_or_hospital:
        prescriber_lines.append(f"Clinic:         {metadata.clinic_or_hospital}")
    if metadata.clinic_address:
        prescriber_lines.append(f"Address:        {metadata.clinic_address}")
    if metadata.prescriber_contact:
        prescriber_lines.append(f"Contact:        {metadata.prescriber_contact}")
    if prescriber_lines:
        sections.append("1. PRESCRIBER & CLINIC DETAILS\n" + "\n".join(prescriber_lines))

    patient_lines: list[str] = []
    if metadata.patient_name:
        patient_lines.append(f"Patient:        {metadata.patient_name}")
    demog = []
    if metadata.patient_sex:
        demog.append(f"Sex: {metadata.patient_sex}")
    if metadata.patient_age:
        demog.append(f"Age: {metadata.patient_age}")
    if demog:
        patient_lines.append(f"Demographics:   {', '.join(demog)}")
    if metadata.prescription_date:
        patient_lines.append(f"Date:           {metadata.prescription_date}")
    if metadata.opd_number:
        patient_lines.append(f"OPD No.:        {metadata.opd_number}")
    if metadata.diagnosis:
        patient_lines.append(f"Diagnosis:      {metadata.diagnosis}")
    if metadata.vitals:
        patient_lines.append(f"Vitals:         {', '.join(metadata.vitals)}")
    if patient_lines:
        sections.append("2. PATIENT & CLINICAL SUMMARY\n" + "\n".join(patient_lines))

    if structured_items:
        med_lines: list[str] = []
        for idx, item in enumerate(structured_items, start=1):
            label = item.normalized_name or item.medicine_name
            generic_note = f" ({item.generic_name})" if item.generic_name else ""
            med_lines.append(f"{idx}. {label}{generic_note}  [{item.status}]")
            med_lines.append(
                f"   Form: {item.dosage_form} | Strength: {item.strength} | "
                f"Frequency: {item.frequency} | Duration: {item.duration}"
            )
            if item.instructions != "Not specified" or item.route != "Not specified":
                med_lines.append(f"   Route: {item.route} | Instructions: {item.instructions}")
            if item.raw_text and item.raw_text.strip() != label:
                med_lines.append(f"   OCR Source: {item.raw_text.strip()}")
        sections.append("3. EXTRACTED MEDICATIONS (Rx)\n" + "\n".join(med_lines))

    if metadata.advice or metadata.follow_up:
        adv_lines = [f"- {adv}" for adv in metadata.advice]
        if metadata.follow_up:
            adv_lines.append(f"Follow-up: {metadata.follow_up}")
        sections.append("4. ADVICE & FOLLOW-UP\n" + "\n".join(adv_lines))

    if suggestions:
        sugg_lines = [
            f"- \"{s['original']}\"  ->  \"{s['suggested']}\"  ({s['category']}, {s['confidence']} match)"
            for s in suggestions
        ]
        sec_num = len(sections) + 1
        sections.append(
            f"{sec_num}. AI-SUGGESTED OCR CORRECTIONS (VERIFY AGAINST SCAN)\n"
            + "\n".join(sugg_lines)
            + "\n\nSuggested Organised Transcript:\n"
            + suggested_text
        )

    transcript_lines = [ln.rstrip() for ln in raw.splitlines()]
    while transcript_lines and not transcript_lines[-1].strip():
        transcript_lines.pop()
    if transcript_lines:
        sec_num = len(sections) + 1
        sections.append(f"{sec_num}. COMPLETE READING-ORDER TRANSCRIPTION (RAW)\n" + "\n".join(transcript_lines))

    return "\n\n".join(sections).strip()


def _load_report_font(size: int = 14, bold: bool = False):
    from PIL import ImageFont

    candidates = (
        [
            "DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "C:/Windows/Fonts/arialbd.ttf",
            "arialbd.ttf",
        ]
        if bold
        else [
            "DejaVuSans.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "C:/Windows/Fonts/arial.ttf",
            "arial.ttf",
        ]
    )
    for path in candidates:
        try:
            return ImageFont.truetype(path, size=size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _wrap_pdf_line(draw, text: str, font, max_width: int) -> list[str]:
    if not text.strip():
        return [""]
    words = text.split(" ")
    wrapped: list[str] = []
    current = ""
    for word in words:
        trial = word if not current else f"{current} {word}"
        bbox = draw.textbbox((0, 0), trial, font=font)
        if (bbox[2] - bbox[0]) <= max_width:
            current = trial
        else:
            if current:
                wrapped.append(current)
                current = word
            else:
                # Hard wrap single long token (e.g. long transaction ID)
                chunk = ""
                for ch in word:
                    c_trial = chunk + ch
                    c_bbox = draw.textbbox((0, 0), c_trial, font=font)
                    if (c_bbox[2] - c_bbox[0]) <= max_width or not chunk:
                        chunk = c_trial
                    else:
                        wrapped.append(chunk)
                        chunk = ch
                current = chunk
    if current:
        wrapped.append(current)
    return wrapped or [""]


def generate_organized_ocr_pdf(
    ocr_text: str,
    metadata: PrescriptionMetadata | None = None,
    structured_items: list[ExtractedPrescriptionItem] | None = None,
    source_filename: str = "prescription",
) -> bytes:
    """
    Renders a nicely organised, multi-page PDF summary of the extracted OCR text
    and structured clinical fields.
    """
    import io
    from datetime import datetime
    from PIL import Image, ImageDraw

    organized_text = format_organized_ocr_text(
        ocr_text=ocr_text,
        metadata=metadata,
        structured_items=structured_items,
    )
    if not organized_text:
        organized_text = "No OCR text available."

    width, height = 1190, 1684  # Crisp A4 @ ~150 DPI
    margin_x = 76
    top_y = 148
    bottom_limit = height - 92
    content_width = width - 2 * margin_x

    f_title = _load_report_font(28, bold=True)
    f_subtitle = _load_report_font(16, bold=False)
    f_section = _load_report_font(20, bold=True)
    f_body = _load_report_font(17, bold=False)
    f_body_bold = _load_report_font(17, bold=True)
    f_footer = _load_report_font(14, bold=False)

    pages: list[Image.Image] = []

    def new_page(page_num: int) -> tuple[Image.Image, ImageDraw.ImageDraw, int]:
        page = Image.new("RGB", (width, height), (255, 255, 255))
        d = ImageDraw.Draw(page)
        # Header band
        d.rectangle([(0, 0), (width, 114)], fill=(22, 125, 120))
        d.text((margin_x, 26), "AI Prescription Analyzer - Organised OCR Report", fill=(255, 255, 255), font=f_title)
        meta_line = f"Source: {source_filename}   |   Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}   |   Page {page_num}"
        d.text((margin_x, 70), meta_line, fill=(224, 245, 243), font=f_subtitle)
        # Footer band
        d.line([(margin_x, height - 66), (width - margin_x, height - 66)], fill=(215, 228, 227), width=2)
        d.text(
            (margin_x, height - 50),
            "Transcription aid only — verify all text, dosages, and medicine names with a qualified clinician or pharmacist.",
            fill=(110, 125, 130),
            font=f_footer,
        )
        return page, d, top_y

    page, draw, y = new_page(1)
    pages.append(page)

    blocks = [blk.strip() for blk in organized_text.split("\n\n") if blk.strip()]
    for blk in blocks:
        blk_lines = blk.splitlines()
        heading = blk_lines[0]
        body_lines = blk_lines[1:]

        wrapped_rows: list[tuple[str, bool]] = []
        for raw_ln in body_lines:
            is_item_title = bool(re.match(r"^\d+\.\s", raw_ln))
            for wln in _wrap_pdf_line(draw, raw_ln, f_body_bold if is_item_title else f_body, content_width - 36):
                wrapped_rows.append((wln, is_item_title))

        # Estimate section header + first lines height so headings aren't orphaned at page bottom
        if y + 95 > bottom_limit:
            page, draw, y = new_page(len(pages) + 1)
            pages.append(page)

        # Draw section heading pill bar
        draw.rounded_rectangle([(margin_x, y), (width - margin_x, y + 40)], radius=8, fill=(235, 246, 245))
        draw.text((margin_x + 16, y + 8), heading, fill=(16, 100, 95), font=f_section)
        y += 52

        for wln, is_bold in wrapped_rows:
            if y + 28 > bottom_limit:
                page, draw, y = new_page(len(pages) + 1)
                pages.append(page)
                draw.rounded_rectangle([(margin_x, y), (width - margin_x, y + 36)], radius=8, fill=(242, 248, 248))
                draw.text((margin_x + 16, y + 7), f"{heading} (cont.)", fill=(16, 100, 95), font=f_subtitle)
                y += 46
            if not wln.strip():
                y += 12
                continue
            font_to_use = f_body_bold if is_bold else f_body
            color_to_use = (25, 56, 60) if is_bold else (48, 68, 72)
            draw.text((margin_x + 18, y), wln, fill=color_to_use, font=font_to_use)
            y += 27

        y += 18

    pdf_buf = io.BytesIO()
    pages[0].save(
        pdf_buf,
        format="PDF",
        save_all=True,
        append_images=pages[1:],
        resolution=150.0,
    )
    return pdf_buf.getvalue()
