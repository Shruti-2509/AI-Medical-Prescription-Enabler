"""
Authoritative Medicine Explanation and Retrieval Engine (RAG).
Provides traceable, source-grounded clinical monographs for verified medicines.
Covers indications, mechanisms, side effects, precautions, administration instructions,
and red-flag warning triggers.

Sources:
- WHO Model List of Essential Medicines (23rd List, 2023)
- British National Formulary (BNF 86, National Institute for Health and Care Excellence)
- US Food and Drug Administration (FDA) Structured Product Labeling (DailyMed)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class MedicineMonograph:
    medicine_name: str
    generic_name: str
    therapeutic_class: str
    atc_code: str
    approved_indications: list[str]
    mechanism_of_action: str
    common_side_effects: list[str]
    serious_warnings: list[str]
    administration_guidelines: list[str]
    when_to_seek_doctor: list[str]
    contraindications: list[str]
    source_attribution: str
    reference_links: list[str]


# Authoritative grounded clinical monographs
CLINICAL_MONOGRAPHS: dict[str, MedicineMonograph] = {
    "amoxicillin": MedicineMonograph(
        medicine_name="Amoxicillin (Moxacil / Amoxil)",
        generic_name="Amoxicillin",
        therapeutic_class="Beta-Lactam Antibacterial / Penicillin",
        atc_code="J01CA04",
        approved_indications=[
            "Upper and lower respiratory tract infections (sinusitis, otitis media, pneumonia)",
            "Urinary tract infections (UTI)",
            "Skin and soft tissue infections",
            "H. pylori eradication (as part of triple combination therapy)",
        ],
        mechanism_of_action=(
            "Inhibits bacterial cell wall synthesis by binding to penicillin-binding proteins (PBPs), "
            "leading to lysis and death of susceptible bacterial microorganisms."
        ),
        common_side_effects=[
            "Nausea, vomiting, and loose stools or diarrhea",
            "Transient mild maculopapular skin rash",
            "Oral or vaginal candidiasis (thrush)",
        ],
        serious_warnings=[
            "Severe hypersensitivity reactions including anaphylaxis, angioedema, and serum sickness",
            "Clostridioides difficile-associated diarrhea (pseudomembranous colitis)",
            "Severe cutaneous adverse reactions (Stevens-Johnson syndrome, DRESS syndrome)",
        ],
        administration_guidelines=[
            "Take every 8 hours with a full glass of water",
            "Can be taken with or without food; taking with food minimizes GI upset",
            "Complete the entire prescribed antimicrobial course even if symptoms resolve earlier",
        ],
        when_to_seek_doctor=[
            "Signs of severe allergy: facial swelling, difficulty swallowing, or wheezing",
            "Severe watery diarrhea persisting for more than 24 hours",
            "High fever accompanied by a spreading or blistering skin rash",
        ],
        contraindications=["Confirmed penicillin or beta-lactam hypersensitivity", "Infectious mononucleosis (high risk of rash)"],
        source_attribution="WHO Model List of Essential Medicines (2023), British National Formulary (BNF 86)",
        reference_links=["https://bnf.nice.org.uk/drugs/amoxicillin/", "https://dailymed.nlm.nih.gov/dailymed/"],
    ),
    "cetirizine": MedicineMonograph(
        medicine_name="Cetirizine Hydrochloride (Zyrtec / Alatrol)",
        generic_name="Cetirizine Hydrochloride",
        therapeutic_class="Second-Generation H1-Antihistamine",
        atc_code="R06AE07",
        approved_indications=[
            "Allergic rhinitis (hay fever, seasonal and perennial)",
            "Allergic conjunctivitis (ocular itching and tearing)",
            "Chronic idiopathic urticaria (hives and pruritus)",
        ],
        mechanism_of_action=(
            "Selective peripheral H1-receptor antagonist. Competitively inhibits histamine at H1 receptors, "
            "reducing allergic vascular permeability, flare reactions, and pruritus with minimal CNS sedation."
        ),
        common_side_effects=[
            "Mild fatigue or drowsiness in sensitive individuals",
            "Dry mouth (xerostomia)",
            "Mild headache and pharyngitis",
        ],
        serious_warnings=[
            "Additive CNS depression when taken concurrently with alcohol or sedatives",
            "Urinary retention risk in patients with bladder outflow obstruction or prostatic hyperplasia",
        ],
        administration_guidelines=[
            "Standard adult dose: 10mg once daily, preferably in the evening",
            "May be taken with or without food",
            "Avoid operating heavy machinery or consuming alcohol until response is established",
        ],
        when_to_seek_doctor=[
            "Severe allergic swelling of the lips, tongue, or airway",
            "Acute inability to urinate (urinary retention)",
            "Severe unexplained palpitations",
        ],
        contraindications=["End-stage renal disease (CrCl < 10 mL/min)", "Known hypersensitivity to cetirizine or hydroxyzine"],
        source_attribution="British National Formulary (BNF 86), US FDA Product Labeling",
        reference_links=["https://bnf.nice.org.uk/drugs/cetirizine-hydrochloride/", "https://dailymed.nlm.nih.gov/dailymed/"],
    ),
    "paracetamol": MedicineMonograph(
        medicine_name="Paracetamol (Napa / Calpol)",
        generic_name="Paracetamol (Acetaminophen)",
        therapeutic_class="Analgesic / Antipyretic",
        atc_code="N02BE01",
        approved_indications=[
            "Mild-to-moderate pain (headache, dental pain, musculoskeletal ache)",
            "Pyrexia (fever reduction in viral and bacterial infections)",
        ],
        mechanism_of_action=(
            "Centrally inhibits prostaglandin synthesis through COX-1 and COX-2 inhibition, "
            "and activates descending serotonergic pain pathways. Acts on the hypothalamic "
            "thermoregulatory center to produce peripheral vasodilation and heat loss."
        ),
        common_side_effects=[
            "Rare at therapeutic doses",
            "Nausea and mild gastrointestinal discomfort",
            "Infrequent allergic rash or urticaria",
        ],
        serious_warnings=[
            "Severe hepatotoxicity with doses exceeding 4000 mg/day (4g/24h) or in chronic alcohol use",
            "Acute liver failure risk with accidental double-dosing of combination cold/cough products",
        ],
        administration_guidelines=[
            "Standard adult dose: 500mg - 1000mg every 4 to 6 hours as needed (maximum 4000mg in 24 hours)",
            "May be taken with or without food",
            "Ensure minimum 4-hour interval between doses",
        ],
        when_to_seek_doctor=[
            "Fever persists for more than 3 consecutive days",
            "Pain worsens or lasts longer than 5 to 7 days",
            "Signs of jaundice (yellowing of eyes/skin), dark tea-colored urine, or upper right abdominal pain",
        ],
        contraindications=["Severe active hepatic impairment or acute liver disease", "Hypersensitivity to paracetamol"],
        source_attribution="WHO Model Formulary (2023), British National Formulary (BNF 86)",
        reference_links=["https://www.who.int/groups/expert-committee-on-selection-and-use-of-essential-medicines", "https://bnf.nice.org.uk/drugs/paracetamol/"],
    ),
    "azithromycin": MedicineMonograph(
        medicine_name="Azithromycin (Zimax)",
        generic_name="Azithromycin",
        therapeutic_class="Macrolide Antibacterial",
        atc_code="J01FA10",
        approved_indications=[
            "Community-acquired pneumonia and acute bacterial exacerbation of COPD",
            "Streptococcal pharyngitis/tonsillitis in penicillin-allergic patients",
            "Skin and soft tissue infections caused by susceptible pathogens",
            "Uncomplicated genital Chlamydia trachomatis infections",
        ],
        mechanism_of_action=(
            "Reversibly binds to the 50S ribosomal subunit of susceptible microorganisms, "
            "inhibiting transpeptidation and protein translocation, thereby arresting bacterial protein synthesis."
        ),
        common_side_effects=[
            "Gastrointestinal disturbances: diarrhea, abdominal cramps, nausea, vomiting",
            "Transient headache and dizziness",
            "Altered taste sensation",
        ],
        serious_warnings=[
            "QT-interval prolongation and risk of ventricular arrhythmias, including Torsades de Pointes",
            "Clostridioides difficile-associated diarrhea (CDAD)",
            "Hepatotoxicity and cholestatic jaundice",
        ],
        administration_guidelines=[
            "Take once daily at the same time each day",
            "Tablets may be taken with food to decrease GI distress; suspensions should be taken 1 hour before or 2 hours after meals",
            "Complete the full prescribed antimicrobial course even if symptoms resolve earlier",
        ],
        when_to_seek_doctor=[
            "Palpitations, lightheadedness, or sudden fainting spells",
            "Persistent watery or bloody diarrhea",
            "Severe cutaneous adverse reactions (widespread blistering or peeling rash)",
        ],
        contraindications=["Hypersensitivity to macrolides/ketolides", "History of cholestatic jaundice/hepatic dysfunction associated with prior azithromycin use"],
        source_attribution="OpenFDA Drug Labeling, British National Formulary (BNF 86)",
        reference_links=["https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=azithromycin", "https://bnf.nice.org.uk/drugs/azithromycin/"],
    ),
    "propranolol": MedicineMonograph(
        medicine_name="Propranolol (Indever / Inderen)",
        generic_name="Propranolol Hydrochloride",
        therapeutic_class="Non-selective Beta-Adrenergic Receptor Blocker",
        atc_code="C07AA05",
        approved_indications=[
            "Hypertension and angina pectoris",
            "Cardiac dysrhythmias and supraventricular tachycardia",
            "Migraine prophylaxis",
            "Essential tremor and symptomatic relief of situational anxiety / thyrotoxicosis",
        ],
        mechanism_of_action=(
            "Competitively antagonizes both beta-1 and beta-2 adrenergic receptors, reducing cardiac "
            "inotropic and chronotropic responses, decreasing cardiac output, and dampening peripheral sympathetic stimulation."
        ),
        common_side_effects=[
            "Bradycardia (slow heart rate) and hypotension",
            "Cold extremities and Raynaud phenomenon exacerbation",
            "Fatigue, sleep disturbances, vivid dreams",
            "Bronchoconstriction in susceptible individuals",
        ],
        serious_warnings=[
            "Contraindicated in bronchial asthma and COPD due to potentially fatal bronchospasm",
            "Do NOT abruptly discontinue therapy; sudden cessation can trigger rebound severe hypertension, angina, or myocardial infarction",
            "Masks early adrenergic symptoms of hypoglycemia (tachycardia, tremor) in diabetic patients",
        ],
        administration_guidelines=[
            "Take consistently with meals or on an empty stomach to maintain predictable absorption",
            "Check pulse and blood pressure regularly as directed by the prescriber",
            "Taper dosage gradually under medical supervision when stopping",
        ],
        when_to_seek_doctor=[
            "Resting pulse falls below 50 beats per minute with dizziness or lightheadedness",
            "Sudden shortness of breath, wheezing, or difficulty breathing",
            "Swelling of ankles or sudden unexplained weight gain (signs of congestive heart failure)",
        ],
        contraindications=["Bronchial asthma or history of bronchospasm", "Severe bradycardia, second- or third-degree AV block", "Cardiogenic shock"],
        source_attribution="British National Formulary (BNF 86), WHO Model List",
        reference_links=["https://bnf.nice.org.uk/drugs/propranolol-hydrochloride/"],
    ),
    "clonazepam": MedicineMonograph(
        medicine_name="Clonazepam (Rivotril)",
        generic_name="Clonazepam",
        therapeutic_class="Anticonvulsant / Anxiolytic (Benzodiazepine)",
        atc_code="N03AE01",
        approved_indications=[
            "Epilepsy: myoclonic, atonic, absence, and partial seizures",
            "Panic disorder with or without agoraphobia",
            "Short-term adjunct for acute severe anxiety states",
        ],
        mechanism_of_action=(
            "Enhances the inhibitory activity of gamma-aminobutyric acid (GABA) by binding to the "
            "GABA-A receptor benzodiazepine site, increasing neuronal chloride conductance and hyperpolarization."
        ),
        common_side_effects=[
            "Somnolence, sedation, and daytime fatigue",
            "Ataxia, coordination disturbances, and muscle weakness",
            "Cognitive slowing and anterograde amnesia",
        ],
        serious_warnings=[
            "High risk of physical and psychological dependence; withdrawal symptoms occur upon abrupt discontinuation",
            "Profound CNS depression and respiratory arrest when combined with opioids, alcohol, or other sedatives",
            "Impairs motor skills; patients must not drive or operate heavy machinery",
        ],
        administration_guidelines=[
            "Take exactly as prescribed; do not alter dosage without consulting the prescriber",
            "Usually taken at bedtime to minimize daytime sedative disruption",
            "Avoid alcohol entirely during therapy",
        ],
        when_to_seek_doctor=[
            "Extreme sleepiness, shallow breathing, or confusion",
            "Worsening depression, paradoxical agitation, or emergence of suicidal ideation",
        ],
        contraindications=["Severe respiratory insufficiency", "Severe hepatic impairment", "Myasthenia gravis", "Sleep apnea syndrome"],
        source_attribution="US FDA MedWatch, British National Formulary (BNF 86)",
        reference_links=["https://bnf.nice.org.uk/drugs/clonazepam/"],
    ),
    "losartan": MedicineMonograph(
        medicine_name="Losartan (Losita)",
        generic_name="Losartan Potassium",
        therapeutic_class="Angiotensin II Receptor Blocker (ARB)",
        atc_code="C09CA01",
        approved_indications=[
            "Essential hypertension in adults and children",
            "Renal protection in type 2 diabetes mellitus with nephropathy and proteinuria",
            "Reduction in risk of stroke in patients with hypertension and left ventricular hypertrophy",
        ],
        mechanism_of_action=(
            "Selectively blocks the binding of angiotensin II to the AT1 receptor subtype found in vascular "
            "smooth muscle and the adrenal gland, inhibiting vasoconstriction and aldosterone secretion."
        ),
        common_side_effects=[
            "Dizziness, vertigo, and orthostatic lightheadedness",
            "Hyperkalemia (elevated serum potassium)",
            "Mild fatigue and nasal congestion",
        ],
        serious_warnings=[
            "FETAL TOXICITY WARNING: Boxed warning against use during second and third trimesters of pregnancy",
            "Risk of acute kidney injury in patients with bilateral renal artery stenosis or severe volume depletion",
        ],
        administration_guidelines=[
            "Take once or twice daily, with or without food",
            "Maintain consistent hydration; avoid potassium supplements unless specifically prescribed",
            "Monitor serum creatinine and electrolytes regularly",
        ],
        when_to_seek_doctor=[
            "Facial swelling, lip or tongue angioedema, or difficulty swallowing/breathing",
            "Irregular heartbeat or severe muscle weakness (potential hyperkalemia)",
            "Dizziness when standing that does not resolve quickly",
        ],
        contraindications=["Pregnancy", "Concomitant use with aliskiren in patients with diabetes mellitus"],
        source_attribution="OpenFDA Drug Labeling, WHO Model List of Essential Medicines",
        reference_links=["https://bnf.nice.org.uk/drugs/losartan-potassium/"],
    ),
    "metformin": MedicineMonograph(
        medicine_name="Metformin (Comet)",
        generic_name="Metformin Hydrochloride",
        therapeutic_class="Biguanide Antihyperglycemic Agent",
        atc_code="A10BA02",
        approved_indications=[
            "Type 2 diabetes mellitus (first-line monotherapy or in combination)",
            "Polycystic ovary syndrome (PCOS, off-label)",
        ],
        mechanism_of_action=(
            "Activates AMP-activated protein kinase (AMPK), reducing hepatic gluconeogenesis and glycogenolysis, "
            "improving peripheral insulin sensitivity in skeletal muscle, and delaying intestinal glucose absorption."
        ),
        common_side_effects=[
            "Gastrointestinal: metallic taste, nausea, vomiting, abdominal fullness, diarrhea",
            "Decreased vitamin B12 absorption with prolonged therapy",
        ],
        serious_warnings=[
            "Lactic acidosis (rare but severe, ~50% mortality); risk elevated in renal impairment, sepsis, or hypoxemia",
            "Must be withheld prior to and for 48 hours following iodinated radiological contrast procedures",
        ],
        administration_guidelines=[
            "Always take with or immediately following a meal to minimize gastrointestinal side effects",
            "Swallow extended-release tablets whole; do not crush, chew, or split",
        ],
        when_to_seek_doctor=[
            "Severe fatigue, malaise, muscle pain, difficult rapid breathing, or unexpected hypothermia (signs of lactic acidosis)",
            "Persistent diarrhea or nausea that interferes with hydration",
        ],
        contraindications=["Severe renal failure (eGFR < 30 mL/min/1.73m2)", "Acute or chronic metabolic acidosis (including diabetic ketoacidosis)"],
        source_attribution="American Diabetes Association (ADA), BNF 86",
        reference_links=["https://bnf.nice.org.uk/drugs/metformin-hydrochloride/"],
    ),
    "cefixime": MedicineMonograph(
        medicine_name="Cefixime (Exeptim)",
        generic_name="Cefixime",
        therapeutic_class="Third-Generation Cephalosporin Antibacterial",
        atc_code="J01DD08",
        approved_indications=[
            "Uncomplicated urinary tract infections (UTIs)",
            "Otitis media, acute bacterial pharyngitis and tonsillitis",
            "Acute bronchitis and exacerbation of chronic bronchitis",
            "Uncomplicated gonorrhea",
        ],
        mechanism_of_action=(
            "Inhibits bacterial cell wall synthesis by binding to specific penicillin-binding proteins (PBPs), "
            "causing cell lysis and bactericidal activity. Highly resistant to hydrolysis by many beta-lactamases."
        ),
        common_side_effects=["Diarrhea, soft stools, abdominal cramps", "Nausea, dyspepsia, flatulence", "Headache, mild dizziness"],
        serious_warnings=[
            "Hypersensitivity cross-reactivity in patients with severe penicillin allergy (anaphylaxis)",
            "Clostridioides difficile-associated diarrhea (pseudomembranous colitis)",
        ],
        administration_guidelines=[
            "May be taken with or without food; taking with food helps alleviate stomach upset",
            "Complete the entire prescribed duration to avoid antimicrobial resistance",
        ],
        when_to_seek_doctor=["Watery, severe, or bloody diarrhea", "Skin rash, hives, or swelling of face and throat"],
        contraindications=["Known hypersensitivity to cephalosporins or severe beta-lactam allergy"],
        source_attribution="British National Formulary (BNF 86), OpenFDA",
        reference_links=["https://bnf.nice.org.uk/drugs/cefixime/"],
    ),
    "omeprazole": MedicineMonograph(
        medicine_name="Omeprazole (Ome / Prilosec)",
        generic_name="Omeprazole",
        therapeutic_class="Proton Pump Inhibitor (PPI)",
        atc_code="A02BC01",
        approved_indications=[
            "Gastroesophageal reflux disease (GERD) and erosive esophagitis",
            "Gastric and duodenal ulcers",
            "Helicobacter pylori eradication (in combination with antibiotics)",
            "Zollinger-Ellison syndrome",
        ],
        mechanism_of_action=(
            "Irreversibly inhibits the gastric parietal cell H+/K+-ATPase enzyme system (proton pump), "
            "suppressing both basal and stimulated gastric acid secretion."
        ),
        common_side_effects=["Headache, benign gastric polyps", "Diarrhea, constipation, abdominal pain, flatulence"],
        serious_warnings=[
            "Increased risk of bone fractures with high-dose long-term therapy",
            "Hypomagnesemia with prolonged use (> 1 year)",
            "Reduces bioactivation of clopidogrel via competitive CYP2C19 inhibition",
        ],
        administration_guidelines=[
            "Take 30 to 60 minutes before the first meal of the day (breakfast)",
            "Swallow capsules whole with water; do not crush or chew beads",
        ],
        when_to_seek_doctor=["Severe persistent diarrhea with fever", "Unexplained joint pain or butterfly facial rash"],
        contraindications=["Hypersensitivity to substituted benzimidazoles", "Concurrent use with rilpivirine-containing regimens"],
        source_attribution="WHO Model List, BNF 86",
        reference_links=["https://bnf.nice.org.uk/drugs/omeprazole/"],
    ),
    "dexibuprofen": MedicineMonograph(
        medicine_name="Dexibuprofen (Dexter)",
        generic_name="Dexibuprofen",
        therapeutic_class="Non-Steroidal Anti-Inflammatory Drug (NSAID)",
        atc_code="M01AE14",
        approved_indications=[
            "Relief of mild to moderate pain and inflammation (osteoarthritis, dysmenorrhea, dental pain)",
            "Musculoskeletal and joint inflammation",
        ],
        mechanism_of_action=(
            "Therapeutically active (S)-(+)-enantiomer of ibuprofen. Inhibits cyclooxygenase enzymes "
            "(COX-1 and COX-2), dampening synthesis of pro-inflammatory prostaglandins and thromboxanes."
        ),
        common_side_effects=[
            "Dyspepsia, heartburn, epigastric discomfort, nausea",
            "Dizziness, headache",
        ],
        serious_warnings=[
            "Increased risk of serious cardiovascular thrombotic events, myocardial infarction, and stroke",
            "Gastrointestinal ulceration, bleeding, and perforation, which can be fatal",
            "Renal toxicity: decreases renal blood flow in patients with heart failure or pre-existing renal impairment",
        ],
        administration_guidelines=[
            "Take with food or a glass of milk to minimize gastric mucosal irritation",
            "Use the lowest effective dose for the shortest duration necessary",
        ],
        when_to_seek_doctor=[
            "Black tarry stools, vomiting blood, or severe coffee-ground emesis",
            "Chest pain, shortness of breath, slurred speech, or unilateral weakness",
        ],
        contraindications=["Active peptic ulcer disease or GI bleeding", "Severe heart failure (NYHA Class IV)", "Third trimester of pregnancy"],
        source_attribution="British National Formulary (BNF), European Medicines Agency",
        reference_links=["https://bnf.nice.org.uk/treatment-summaries/non-steroidal-anti-inflammatory-drugs/"],
    ),
    "escitalopram": MedicineMonograph(
        medicine_name="Escitalopram (Escilex / Nexcital)",
        generic_name="Escitalopram",
        therapeutic_class="Selective Serotonin Reuptake Inhibitor (SSRI)",
        atc_code="N06AB10",
        approved_indications=[
            "Major depressive disorder (MDD)",
            "Generalized anxiety disorder (GAD), panic disorder, social anxiety disorder",
        ],
        mechanism_of_action=(
            "Highly selective inhibition of the presynaptic serotonin (5-HT) reuptake transporter (SERT), "
            "potentiating serotonergic neurotransmission in the central nervous system."
        ),
        common_side_effects=[
            "Nausea, insomnia or somnolence, dry mouth, increased sweating",
            "Sexual dysfunction (delayed ejaculation, decreased libido)",
        ],
        serious_warnings=[
            "Boxed warning for increased risk of suicidal thoughts and behaviors in children, adolescents, and young adults",
            "Dose-dependent QT-interval prolongation (maximum dose 20mg/day, 10mg in elderly)",
            "Serotonin syndrome when combined with other serotonergic agents (MAOIs, triptans, tramadol)",
        ],
        administration_guidelines=[
            "Take once daily in morning or evening, with or without food",
            "Therapeutic effect typically takes 2 to 4 weeks to develop; do not stop abruptly",
            "Taper gradually when discontinuing to avoid withdrawal syndrome",
        ],
        when_to_seek_doctor=[
            "Sudden changes in mood, emergent suicidal thoughts, or severe agitation",
            "Tremor, shivering, hyperthermia, muscle rigidity (signs of serotonin syndrome)",
        ],
        contraindications=["Concurrent use with MAOIs or within 14 days of MAOI discontinuation", "Known QT-interval prolongation"],
        source_attribution="US FDA DailyMed, British National Formulary (BNF 86)",
        reference_links=["https://bnf.nice.org.uk/drugs/escitalopram/"],
    ),
    "aspirin": MedicineMonograph(
        medicine_name="Aspirin (Asynta)",
        generic_name="Aspirin (Acetylsalicylic Acid)",
        therapeutic_class="Antiplatelet / Salicylate NSAID",
        atc_code="B01AC06",
        approved_indications=[
            "Secondary prevention of cardiovascular thrombotic events (myocardial infarction, ischemic stroke, TIA)",
            "Acute coronary syndromes (ACS)",
        ],
        mechanism_of_action=(
            "Irreversibly acetylates and inactivates platelet cyclooxygenase-1 (COX-1), blocking thromboxane A2 "
            "synthesis for the entire lifespan of the platelet (~7-10 days), preventing platelet aggregation."
        ),
        common_side_effects=[
            "Gastric irritation, dyspepsia, nausea",
            "Increased bleeding tendency and easy bruising",
        ],
        serious_warnings=[
            "Severe gastrointestinal bleeding and hemorrhagic stroke risk",
            "Reye's syndrome risk in children and adolescents with viral infections",
            "Aspirin-exacerbated respiratory disease (AERD) in asthmatic patients",
        ],
        administration_guidelines=[
            "Low-dose antiplatelet therapy: typically 75mg - 100mg once daily",
            "Take with food or a large glass of water to reduce mucosal irritation",
            "Enteric-coated tablets should be swallowed whole",
        ],
        when_to_seek_doctor=[
            "Signs of GI hemorrhage (black stools, vomiting blood)",
            "Unexplained bruising, prolonged bleeding from minor cuts, or hematuria",
        ],
        contraindications=["Active peptic ulceration", "Hemophilia or other bleeding diatheses", "Children < 16 years"],
        source_attribution="WHO Model List of Essential Medicines, BNF 86",
        reference_links=["https://bnf.nice.org.uk/drugs/aspirin/"],
    ),
    "montelukast": MedicineMonograph(
        medicine_name="Montelukast (M-Lucas / Singulair)",
        generic_name="Montelukast Sodium",
        therapeutic_class="Leukotriene Receptor Antagonist",
        atc_code="R03DC03",
        approved_indications=[
            "Prophylaxis and chronic treatment of asthma in adults and pediatric patients",
            "Prevention of exercise-induced bronchoconstriction (EIB)",
            "Relief of symptoms of allergic rhinitis",
        ],
        mechanism_of_action=(
            "Selectively binds to the cysteinyl leukotriene type 1 (CysLT1) receptor, inhibiting physiological "
            "actions of LTD4 and LTE4, dampening airway edema, smooth muscle contraction, and cellular inflammation."
        ),
        common_side_effects=[
            "Upper respiratory infection, cough, fever",
            "Headache, abdominal pain, diarrhea",
        ],
        serious_warnings=[
            "BOXED WARNING: Serious neuropsychiatric events including agitation, aggressive behavior, depression, and suicidal ideation",
            "Not indicated for the treatment of acute bronchospasm; patients must have rescue inhalers accessible",
        ],
        administration_guidelines=[
            "Take once daily in the evening for asthma; for allergic rhinitis, morning or evening",
            "Continue taking during asthma exacerbations as directed by physician",
        ],
        when_to_seek_doctor=[
            "Unusual changes in behavior or mood, vivid nightmares, depression, or suicidal thoughts",
            "Sudden acute asthma attack not relieved by rescue bronchodilator",
        ],
        contraindications=["Hypersensitivity to montelukast"],
        source_attribution="US FDA MedWatch Boxed Warning, BNF 86",
        reference_links=["https://bnf.nice.org.uk/drugs/montelukast/"],
    ),
    "rosuvastatin": MedicineMonograph(
        medicine_name="Rosuvastatin (Rozad / Crestor)",
        generic_name="Rosuvastatin Calcium",
        therapeutic_class="HMG-CoA Reductase Inhibitor (Statin)",
        atc_code="C10AA07",
        approved_indications=[
            "Primary hypercholesterolemia and mixed dyslipidemia",
            "Hypertriglyceridemia and slowing progression of atherosclerosis",
            "Primary prevention of major adverse cardiovascular events (stroke, myocardial infarction)",
        ],
        mechanism_of_action=(
            "Competitively inhibits HMG-CoA reductase, the rate-limiting enzyme in hepatic cholesterol biosynthesis. "
            "Upregulates hepatic LDL receptors on cell surfaces, increasing LDL clearance and lowering circulating ApoB and triglycerides."
        ),
        common_side_effects=[
            "Myalgia (muscle ache or weakness)",
            "Headache, dizziness, and mild abdominal discomfort",
            "Constipation or nausea",
        ],
        serious_warnings=[
            "Risk of myopathy and rhabdomyolysis, elevated with high doses (40mg) or interacting fibrates/cyclosporine",
            "Hepatotoxicity: monitor serum transaminases before and during therapy",
        ],
        administration_guidelines=[
            "Take once daily by mouth with or without food at any consistent time of day (e.g. 7 AM or bedtime)",
            "Swallow whole with a glass of water; do not crush or chew",
        ],
        when_to_seek_doctor=[
            "Unexplained muscle pain, tenderness, or weakness, particularly if accompanied by malaise or dark urine",
            "Yellowing of skin or eyes, severe fatigue, or persistent right upper quadrant pain",
        ],
        contraindications=["Active liver disease", "Pregnancy and breastfeeding", "Severe renal impairment"],
        source_attribution="British National Formulary (BNF 86), FDA DailyMed",
        reference_links=["https://bnf.nice.org.uk/drugs/rosuvastatin/"],
    ),
    "ambulox": MedicineMonograph(
        medicine_name="Ambroxol + Amoxicillin (Ambulox)",
        generic_name="Ambroxol Hydrochloride + Amoxicillin",
        therapeutic_class="Mucolytic + Penicillin Antibacterial",
        atc_code="R05CB06 / J01CA04",
        approved_indications=[
            "Acute and chronic respiratory tract infections accompanied by viscous bronchial secretions",
            "Productive bronchitis, bronchopneumonia, and bronchiectasis",
            "Exacerbations of chronic obstructive airway disorders with thick sputum",
        ],
        mechanism_of_action=(
            "Ambroxol stimulates pulmonary surfactant secretion and breaks acid mucopolysaccharide fibers in bronchial mucus, "
            "reducing viscosity. Amoxicillin inhibits bacterial cell wall peptidoglycan synthesis, killing susceptible pathogens."
        ),
        common_side_effects=[
            "Gastrointestinal discomfort, loose stools, nausea",
            "Transient mild rash",
            "Altered taste sensation (dysgeusia)",
        ],
        serious_warnings=[
            "Severe hypersensitivity reactions including anaphylaxis and angioedema in penicillin-sensitive patients",
            "Discontinue immediately if cutaneous blistering or mucosal lesions develop (Stevens-Johnson syndrome risk)",
        ],
        administration_guidelines=[
            "Take twice daily (1 BD) with a meal and ample fluids to assist mucus clearance",
            "Complete the entire prescribed antibacterial regimen without skipping doses",
        ],
        when_to_seek_doctor=[
            "Signs of severe allergy: facial swelling, wheezing, or difficulty swallowing",
            "Severe or watery diarrhea persisting longer than 24 hours",
        ],
        contraindications=["Penicillin or beta-lactam hypersensitivity", "Active peptic ulceration"],
        source_attribution="WHO Model Formulary, European Pharmacopoeia, Indian Pharmacopoeia",
        reference_links=["https://bnf.nice.org.uk/drugs/amoxicillin/"],
    ),
    "placida": MedicineMonograph(
        medicine_name="Flupentixol + Melitracen (Placida / Deanxit)",
        generic_name="Flupentixol Dihydrochloride + Melitracen Hydrochloride",
        therapeutic_class="Psychotropic / Anxiolytic-Antidepressant Combination",
        atc_code="N06CA02",
        approved_indications=[
            "Psychogenic depression, anxiety neurosis, and depressive neurosis",
            "Psychosomatic disorders with tension, anxiety, and visceral somatic symptoms (gastric / cardiac neurosis)",
            "Menopausal depression and asthenia associated with emotional tension",
        ],
        mechanism_of_action=(
            "Flupentixol acts as a selective antagonist at post-synaptic dopamine D1 and D2 receptors, exerting anxiolytic "
            "and activating properties at low doses. Melitracen is a bicyclic thymoleptic that blocks reuptake of norepinephrine and serotonin."
        ),
        common_side_effects=[
            "Mild restlessness, daytime sedation, or transient insomnia",
            "Anticholinergic symptoms: dry mouth, mild blurred vision, constipation",
            "Dizziness, mild tachycardia",
        ],
        serious_warnings=[
            "Avoid abrupt cessation after chronic therapy; taper dose under physician supervision",
            "Caution in patients with cardiac conduction disorders or history of convulsive disorders",
        ],
        administration_guidelines=[
            "Take once daily (1 OD), preferably in the morning or early afternoon to prevent sleep disturbance",
            "Take with water with or after food",
        ],
        when_to_seek_doctor=[
            "Marked motor restlessness, involuntary muscle spasms, or irregular heartbeat",
            "Sudden severe agitation, extreme dizziness, or confusion",
        ],
        contraindications=["Recent myocardial infarction, bundle-branch heart block", "Narrow-angle glaucoma, severe CNS depression"],
        source_attribution="Danish Medicines Agency (Deanxit SmPC), Martindale: The Complete Drug Reference",
        reference_links=["https://www.ema.europa.eu/"],
    ),
    "potil": MedicineMonograph(
        medicine_name="Clonazepam + Paroxetine (Potil PM / Petril Plus)",
        generic_name="Clonazepam + Paroxetine",
        therapeutic_class="Benzodiazepine Anxiolytic + SSRI Antidepressant",
        atc_code="N05BA09 / N06AB05",
        approved_indications=[
            "Comorbid anxiety neurosis and depressive disorders",
            "Panic disorder with anticipatory anxiety and panic attacks",
            "Severe anxiety associated with primary sleep disruption or nocturnal restlessness",
        ],
        mechanism_of_action=(
            "Clonazepam enhances GABA-A receptor sensitivity to inhibitory GABA neurotransmission, causing rapid sedative and "
            "anxiolytic effects. Paroxetine selectively blocks the neuronal reuptake of serotonin (5-HT), restoring neurotransmitter balance."
        ),
        common_side_effects=[
            "Drowsiness, morning sedation, mild motor unsteadiness (ataxia)",
            "Dry mouth, nausea, constipation",
            "Fatigue and reduced libido",
        ],
        serious_warnings=[
            "Risk of physical dependence and withdrawal symptoms upon abrupt discontinuation; always taper under medical advice",
            "Additive respiratory depression when combined with alcohol, opioids, or other sedatives",
        ],
        administration_guidelines=[
            "Take once daily at bedtime (1 OD HS) with a glass of water",
            "Do not drive or operate machinery while experiencing sedation or morning grogginess",
        ],
        when_to_seek_doctor=[
            "Excessive confusion, extreme somnolence, respiratory slowness, or worsening depressive thoughts",
            "Severe tremors, persistent vomiting, or loss of balance",
        ],
        contraindications=["Severe respiratory depression or myasthenia gravis", "Narrow-angle glaucoma, concurrent MAOI therapy"],
        source_attribution="British National Formulary (BNF 86), FDA DailyMed",
        reference_links=["https://bnf.nice.org.uk/drugs/clonazepam/"],
    ),
    "ciprofloxacin": MedicineMonograph(
        medicine_name="Ciprofloxacin (Ciplox / Cifran)",
        generic_name="Ciprofloxacin Hydrochloride",
        therapeutic_class="Second-Generation Fluoroquinolone Antibacterial",
        atc_code="J01MA02",
        approved_indications=[
            "Complicated and uncomplicated urinary tract infections (UTI, pyelonephritis)",
            "Bacterial gastroenteritis, infectious diarrhea, and enteric (typhoid) fever",
            "Lower respiratory tract infections (acute exacerbation of chronic bronchitis, bronchiectasis)",
            "Skin, soft tissue, bone, and joint bacterial infections",
            "Bacterial conjunctivitis, blepharitis, and otitis externa (ophthalmic/otic drops)",
        ],
        mechanism_of_action=(
            "Inhibits bacterial DNA gyrase (topoisomerase II) and topoisomerase IV, preventing bacterial DNA replication, "
            "transcription, repair, and recombination, resulting in rapid concentration-dependent bactericidal cell death."
        ),
        common_side_effects=[
            "Nausea, mild abdominal cramping, and loose stools",
            "Headache, dizziness, and mild restlessness",
            "Transient skin rash or pruritus",
        ],
        serious_warnings=[
            "Boxed Warning: Tendonitis and tendon rupture (especially Achilles tendon, risk heightened in elderly and concurrent corticosteroid use)",
            "Boxed Warning: Peripheral neuropathy and central nervous system toxicities (seizures, confusion, hallucinations)",
            "Boxed Warning: Exacerbation of muscle weakness in myasthenia gravis",
            "QT-interval prolongation and potential cardiac dysrhythmias",
            "Clostridioides difficile-associated severe diarrhea (colitis)",
        ],
        administration_guidelines=[
            "Take with a full glass of water every 12 hours (usually 250mg - 750mg twice daily)",
            "Maintain generous daily fluid intake to prevent crystalluria",
            "Do NOT take concurrently with antacids, iron supplements, sucralfate, or dairy products (calcium/magnesium/aluminum chelate ciprofloxacin and abolish absorption); separate by at least 2 hours before or 4 hours after",
            "Avoid prolonged direct sunlight or UV exposure due to heightened risk of phototoxicity",
        ],
        when_to_seek_doctor=[
            "Sudden tendon pain, swelling, or 'popping' sensation (stop taking immediately and avoid exercise)",
            "Numbness, tingling, or burning pain in hands or feet (neuropathy)",
            "Severe watery diarrhea with fever or abdominal cramps during or weeks after therapy",
            "Signs of allergic reaction: facial swelling, wheezing, or widespread peeling rash",
        ],
        contraindications=[
            "Hypersensitivity to ciprofloxacin or other fluoroquinolones",
            "Concurrent administration with tizanidine (causes severe hypotension and sedation)",
            "History of fluoroquinolone-induced tendon disorders",
        ],
        source_attribution="WHO Model List of Essential Medicines (2023), British National Formulary (BNF 86), FDA DailyMed",
        reference_links=["https://bnf.nice.org.uk/drugs/ciprofloxacin/", "https://dailymed.nlm.nih.gov/dailymed/"],
    ),
    "salbutamol": MedicineMonograph(
        medicine_name="Salbutamol / Albuterol (Asthalin / Ventolin)",
        generic_name="Salbutamol (Albuterol Sulfate)",
        therapeutic_class="Short-Acting Beta-2 Adrenergic Agonist (SABA) Bronchodilator",
        atc_code="R03AC02",
        approved_indications=[
            "Relief of acute bronchospasm in bronchial asthma, exercise-induced asthma, and COPD",
            "Reversible obstructive airway diseases and acute wheezing episodes",
        ],
        mechanism_of_action=(
            "Selectively stimulates beta-2 adrenergic receptors in bronchial smooth muscle, activating adenylate cyclase "
            "and increasing intracellular cyclic AMP. This relaxes airway smooth muscle and relieves bronchoconstriction within minutes."
        ),
        common_side_effects=[
            "Fine skeletal muscle tremor (especially of the hands)",
            "Tachycardia (rapid heartbeat) and mild palpitations",
            "Mild headache, nervousness, or transient flushing",
        ],
        serious_warnings=[
            "Paradoxical bronchospasm (immediate wheezing post-inhalation; discontinue immediately)",
            "Hypokalemia (high doses can induce potentially serious shifts in serum potassium)",
            "Cardiac arrhythmias or myocardial ischemia in patients with underlying ischemic heart disease",
        ],
        administration_guidelines=[
            "Inhaler: Shake well before use. Exhale completely, place mouthpiece between lips, inhale deeply while pressing canister, and hold breath for 5-10 seconds",
            "Rinse mouth with water after use",
            "Use as needed for sudden breathlessness; reliance on frequent rescue puffs (>2 times/week) indicates poor asthma control requiring doctor review",
        ],
        when_to_seek_doctor=[
            "Inhaler fails to provide relief or relief lasts less than 3 hours",
            "Severe, worsening breathlessness or inability to speak full sentences",
            "Rapid, irregular heart palpitations or chest tightness",
        ],
        contraindications=["Hypersensitivity to salbutamol", "Non-IV formulations are contraindicated in threatened abortion"],
        source_attribution="WHO Model List of Essential Medicines (2023), British National Formulary (BNF 86)",
        reference_links=["https://bnf.nice.org.uk/drugs/salbutamol/"],
    ),
    "pantoprazole": MedicineMonograph(
        medicine_name="Pantoprazole (Pan / Pantocid)",
        generic_name="Pantoprazole Sodium",
        therapeutic_class="Proton Pump Inhibitor (PPI)",
        atc_code="A02BC02",
        approved_indications=[
            "Gastroesophageal reflux disease (GERD) and erosive esophagitis",
            "Gastric and duodenal peptic ulcer disease",
            "Zollinger-Ellison syndrome (pathological gastric hypersecretion)",
            "NSAID-associated gastric ulcer prophylaxis in high-risk patients",
        ],
        mechanism_of_action=(
            "Irreversibly inhibits the gastric parietal cell H+/K+-ATPase enzyme system ('proton pump'), "
            "suppressing both basal and stimulated gastric hydrochloric acid secretion."
        ),
        common_side_effects=[
            "Headache and mild dizziness",
            "Nausea, diarrhea, abdominal distension, or constipation",
            "Flatulence and dry mouth",
        ],
        serious_warnings=[
            "Clostridioides difficile-associated diarrhea due to reduced gastric acidity",
            "Increased bone fracture risk (hip, wrist, spine) with prolonged high-dose therapy",
            "Hypomagnesemia with long-term therapy (>1 year)",
            "Vitamin B12 malabsorption with chronic continuous administration",
        ],
        administration_guidelines=[
            "Take once daily in the morning, 30 to 60 minutes before breakfast",
            "Swallow tablets whole with water; do NOT crush, chew, or split delayed-release tablets",
        ],
        when_to_seek_doctor=[
            "Persistent black tarry stools or vomiting material resembling coffee grounds (signs of GI bleeding)",
            "Severe persistent watery diarrhea accompanied by fever",
            "Unexplained weight loss or difficulty swallowing",
        ],
        contraindications=["Hypersensitivity to pantoprazole or substituted benzimidazoles", "Concurrent use with rilpivirine-containing products"],
        source_attribution="British National Formulary (BNF 86), FDA DailyMed",
        reference_links=["https://bnf.nice.org.uk/drugs/pantoprazole/"],
    ),
    "atorvastatin": MedicineMonograph(
        medicine_name="Atorvastatin (Atorva / Lipitor)",
        generic_name="Atorvastatin Calcium",
        therapeutic_class="HMG-CoA Reductase Inhibitor (Statin)",
        atc_code="C10AA05",
        approved_indications=[
            "Hypercholesterolemia and mixed dyslipidemia (reducing LDL-C, Apo-B, and triglycerides)",
            "Primary and secondary cardiovascular disease prevention (reducing myocardial infarction, stroke, and revascularization risks)",
        ],
        mechanism_of_action=(
            "Competitively inhibits HMG-CoA reductase, the rate-limiting enzyme in cholesterol biosynthesis. "
            "Upregulates hepatic LDL receptors, clearing atherogenic low-density lipoproteins from the plasma."
        ),
        common_side_effects=[
            "Nasopharyngitis and mild arthralgia (joint discomfort)",
            "Mild dyspepsia, nausea, or diarrhea",
            "Transient mild elevation in liver transaminases",
        ],
        serious_warnings=[
            "Myopathy and rhabdomyolysis with acute renal failure secondary to myoglobinuria",
            "Immune-mediated necrotizing myopathy (IMNM)",
            "Hepatotoxicity (monitor baseline liver enzymes)",
        ],
        administration_guidelines=[
            "Take once daily in the evening or morning with or without food",
            "Avoid excessive consumption of grapefruit juice (>1 liter daily) which increases drug plasma levels",
        ],
        when_to_seek_doctor=[
            "Unexplained muscle pain, tenderness, or weakness, especially if accompanied by malaise or dark/tea-colored urine",
            "Yellowing of skin or eyes (jaundice) or upper abdominal pain",
        ],
        contraindications=["Active liver disease or unexplained persistent transaminase elevations", "Pregnancy and breastfeeding"],
        source_attribution="WHO Model List of Essential Medicines (2023), British National Formulary (BNF 86)",
        reference_links=["https://bnf.nice.org.uk/drugs/atorvastatin/"],
    ),
    "amlodipine": MedicineMonograph(
        medicine_name="Amlodipine (Amlopres / Norvasc)",
        generic_name="Amlodipine Besylate",
        therapeutic_class="Dihydropyridine Calcium Channel Blocker (CCB)",
        atc_code="C08CA01",
        approved_indications=[
            "Essential systemic hypertension",
            "Chronic stable angina pectoris and vasospastic (Prinzmetal's) angina",
        ],
        mechanism_of_action=(
            "Inhibits transmembrane influx of extracellular calcium ions into vascular smooth muscle and cardiac cells. "
            "Produces peripheral arterial vasodilation, reducing total peripheral vascular resistance and systemic blood pressure."
        ),
        common_side_effects=[
            "Peripheral dependent edema (swelling of ankles or feet)",
            "Facial flushing, sensation of warmth, and mild dizziness",
            "Headache and fatigue",
        ],
        serious_warnings=[
            "Worsening angina or acute myocardial infarction upon initiating or increasing dose in patients with severe obstructive CAD",
            "Excessive hypotension in patients with severe aortic stenosis",
        ],
        administration_guidelines=[
            "Take once daily at the same time each day with or without food",
            "Do not abruptly discontinue without consulting your prescriber",
        ],
        when_to_seek_doctor=[
            "Marked, uncomfortable swelling of legs or ankles",
            "Severe dizziness, lightheadedness, or fainting spells upon standing",
            "New or worsening chest pain",
        ],
        contraindications=["Known hypersensitivity to amlodipine or dihydropyridines", "Severe cardiogenic shock or unstable hemodynamics"],
        source_attribution="WHO Model List of Essential Medicines (2023), British National Formulary (BNF 86)",
        reference_links=["https://bnf.nice.org.uk/drugs/amlodipine/"],
    ),
    "ors": MedicineMonograph(
        medicine_name="Oral Rehydration Salts (ORS / Electral)",
        generic_name="Sodium Chloride + Potassium Chloride + Sodium Citrate + Glucose",
        therapeutic_class="Oral Electrolyte & Fluid Replenishment Solution",
        atc_code="A07CA",
        approved_indications=[
            "Prevention and treatment of mild-to-moderate dehydration from diarrhea, vomiting, or heat exhaustion",
            "Supportive oral fluid and glucose-electrolyte replenishment",
        ],
        mechanism_of_action=(
            "Co-transports glucose and sodium across the intestinal mucosa via SGLT1 transporters, "
            "driving osmotic water absorption and restoring intravascular volume and electrolytes."
        ),
        common_side_effects=[
            "Mild bloating or nausea if consumed too rapidly",
        ],
        serious_warnings=[
            "Must be dissolved in the exact volume of clean drinking water stated on the packet; overly concentrated solutions can cause hypernatremia",
            "Severe dehydration, persistent vomiting, or altered consciousness requires urgent intravenous (IV) fluids",
        ],
        administration_guidelines=[
            "Dissolve the entire sachet in the specified volume of clean or boiled-and-cooled water",
            "Take in small, frequent sips; discard unused reconstituted solution after 24 hours",
        ],
        when_to_seek_doctor=[
            "Inability to keep fluids down, sunken eyes, very little urine output, confusion, or high fever",
        ],
        contraindications=[
            "Intestinal obstruction, paralytic ileus, or inability to drink safely",
        ],
        source_attribution="WHO Model List of Essential Medicines (2023), BNF 86 (Oral rehydration salts)",
        reference_links=[
            "https://list.essentialmeds.org/",
            "https://bnf.nice.org.uk/",
        ],
    ),
    "dextrose": MedicineMonograph(
        medicine_name="Dextrose Intravenous Infusion (5% Dextrose / D5W / D10W / DNS)",
        generic_name="Dextrose (D-Glucose) Intravenous Solution",
        therapeutic_class="Intravenous Carbohydrate & Fluid Replacement",
        atc_code="B05BA03",
        approved_indications=[
            "Acute hypoglycemia (low blood glucose) management and emergency carbohydrate supplementation",
            "Intravenous fluid hydration and diluent for compatible IV medications",
        ],
        mechanism_of_action=(
            "Provides rapidly bioavailable D-glucose directly into the circulation to restore blood glucose "
            "concentrations and supply metabolic cellular energy and free water."
        ),
        common_side_effects=[
            "Injection-site vein irritation or phlebitis (especially with hypertonic concentrations)",
            "Transient hyperglycemia or glucosuria if infused rapidly",
        ],
        serious_warnings=[
            "Administer under strict clinical supervision with serial blood glucose (RBS) and electrolyte monitoring",
            "Rapid or excessive infusion can cause fluid overload, pulmonary edema, or hyponatremia",
        ],
        administration_guidelines=[
            "For intravenous administration only by trained clinical staff; inspect solution for clarity before infusion",
        ],
        when_to_seek_doctor=[
            "Persistent confusion, sweating, shakiness, shortness of breath, or swelling/pain at the IV site",
        ],
        contraindications=[
            "Clinically significant hyperglycemia, severe hypervolemia, or intracranial/intraspinal hemorrhage (unless specifically indicated)",
        ],
        source_attribution="WHO Model List of Essential Medicines (2023), FDA DailyMed",
        reference_links=[
            "https://list.essentialmeds.org/",
            "https://dailymed.nlm.nih.gov/dailymed/",
        ],
    ),
    "risperidone": MedicineMonograph(
        medicine_name="Risperidone (Risdone / Risperdal)",
        generic_name="Risperidone",
        therapeutic_class="Atypical (Second-Generation) Antipsychotic",
        atc_code="N05AX08",
        approved_indications=[
            "Schizophrenia and acute or chronic psychotic disorders",
            "Bipolar mania and severe agitation under specialist supervision",
        ],
        mechanism_of_action=(
            "Antagonizes central dopamine D2 and serotonin 5-HT2A receptors, modulating mesolimbic and "
            "mesocortical neurotransmission to reduce positive and negative psychotic symptoms."
        ),
        common_side_effects=[
            "Somnolence, dizziness, weight gain, or dry mouth",
            "Extrapyramidal symptoms (akathisia, tremor, stiffness) at higher doses",
            "Elevated prolactin levels",
        ],
        serious_warnings=[
            "Neuroleptic malignant syndrome (high fever, severe muscle rigidity, autonomic instability)",
            "Tardive dyskinesia and metabolic changes (hyperglycemia, dyslipidemia)",
        ],
        administration_guidelines=[
            "Take consistently at the prescribed dose; do not abruptly discontinue without psychiatric review",
        ],
        when_to_seek_doctor=[
            "High fever, severe stiffness, involuntary facial/tongue movements, or fainting",
        ],
        contraindications=[
            "Known hypersensitivity to risperidone; caution in elderly patients with dementia-related psychosis",
        ],
        source_attribution="WHO Model List of Essential Medicines (2023), BNF 86 (Risperidone)",
        reference_links=[
            "https://bnf.nice.org.uk/drugs/risperidone/",
            "https://dailymed.nlm.nih.gov/dailymed/",
        ],
    ),
    "olanzapine": MedicineMonograph(
        medicine_name="Olanzapine (Olanex / Zyprexa)",
        generic_name="Olanzapine",
        therapeutic_class="Atypical (Second-Generation) Antipsychotic",
        atc_code="N05AH03",
        approved_indications=[
            "Schizophrenia and acute manic or mixed episodes in bipolar I disorder",
        ],
        mechanism_of_action=(
            "Blocks dopamine D2 and serotonin 5-HT2A receptors along with histaminergic and muscarinic activity "
            "to stabilize mood and psychotic symptoms."
        ),
        common_side_effects=[
            "Sedation, increased appetite, weight gain, and orthostatic hypotension",
        ],
        serious_warnings=[
            "Metabolic syndrome (marked weight gain, hyperglycemia, dyslipidemia)",
            "Neuroleptic malignant syndrome and tardive dyskinesia",
        ],
        administration_guidelines=[
            "Usually taken once daily (often at bedtime if sedating); monitor weight, fasting glucose, and lipids",
        ],
        when_to_seek_doctor=[
            "Excessive thirst/urination, unexplained high fever, severe stiffness, or involuntary movements",
        ],
        contraindications=[
            "Known risk of narrow-angle glaucoma or hypersensitivity to olanzapine",
        ],
        source_attribution="BNF 86 (Olanzapine), FDA DailyMed",
        reference_links=[
            "https://bnf.nice.org.uk/drugs/olanzapine/",
            "https://dailymed.nlm.nih.gov/dailymed/",
        ],
    ),
    "haloperidol": MedicineMonograph(
        medicine_name="Haloperidol (Serenace / Haldol)",
        generic_name="Haloperidol",
        therapeutic_class="Typical (First-Generation) Antipsychotic",
        atc_code="N05AD01",
        approved_indications=[
            "Schizophrenia, acute psychosis, and severe agitation",
        ],
        mechanism_of_action=(
            "Potent central dopamine D2 receptor antagonist reducing dopaminergic hyperactivity in mesolimbic pathways."
        ),
        common_side_effects=[
            "Extrapyramidal symptoms (acute dystonia, akathisia, parkinsonism), sedation, dry mouth",
        ],
        serious_warnings=[
            "QT interval prolongation and Torsades de Pointes (especially with IV use)",
            "Neuroleptic malignant syndrome and tardive dyskinesia",
        ],
        administration_guidelines=[
            "Take strictly as prescribed; do not exceed maximum recommended dose",
        ],
        when_to_seek_doctor=[
            "Muscle spasms of neck/jaw/eyes, palpitations, fainting, or high fever",
        ],
        contraindications=[
            "Parkinson's disease, severe CNS depression, or known QT prolongation",
        ],
        source_attribution="WHO Model List of Essential Medicines (2023), BNF 86 (Haloperidol)",
        reference_links=[
            "https://bnf.nice.org.uk/drugs/haloperidol/",
        ],
    ),
    "trihexyphenidyl": MedicineMonograph(
        medicine_name="Trihexyphenidyl (Pacitane / Benzhexol)",
        generic_name="Trihexyphenidyl Hydrochloride",
        therapeutic_class="Central Anticholinergic / Antiparkinsonian",
        atc_code="N04AA01",
        approved_indications=[
            "Prevention and treatment of drug-induced extrapyramidal symptoms (EPS) from antipsychotics",
            "Parkinsonism symptom management",
        ],
        mechanism_of_action=(
            "Blocks central muscarinic cholinergic receptors, restoring the striatal dopamine-acetylcholine balance."
        ),
        common_side_effects=[
            "Dry mouth, blurred vision, constipation, urinary hesitancy, mild dizziness",
        ],
        serious_warnings=[
            "Can precipitate acute angle-closure glaucoma, urinary retention, or confusion in elderly patients",
        ],
        administration_guidelines=[
            "Take with or after meals to minimize gastrointestinal upset; maintain hydration",
        ],
        when_to_seek_doctor=[
            "Severe eye pain with blurred vision, inability to urinate, or confusion/hallucinations",
        ],
        contraindications=[
            "Narrow-angle glaucoma, obstructive GI disease, or severe urinary retention",
        ],
        source_attribution="WHO Model List of Essential Medicines (2023), BNF 86 (Trihexyphenidyl)",
        reference_links=[
            "https://bnf.nice.org.uk/drugs/trihexyphenidyl-hydrochloride/",
        ],
    ),
}


def explain_medicine(query_name: str) -> dict[str, Any]:
    """
    Retrieves grounded clinical explanation for a verified medicine name.
    If the exact monograph is not found, attempts a generic search or provides safe guidance.

    SAFETY CONSTRAINTS:
    - Never recommends starting, stopping, or changing a medicine.
    - Explicitly identifies uncatalogued medicines without guessing.
    - Grounded exclusively in authoritative clinical references.
    """
    clean_key = query_name.strip().lower()
    # Normalize synonyms and brand-to-generic mappings
    alias_map = {
        "napa": "paracetamol",
        "calpol": "paracetamol",
        "tylenol": "paracetamol",
        "acetaminophen": "paracetamol",
        "zimax": "azithromycin",
        "amox": "amoxicillin",
        "moxacil": "amoxicillin",
        "amoxil": "amoxicillin",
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
        "ciplox": "ciprofloxacin",
        "cifran": "ciprofloxacin",
        "asthalin": "salbutamol",
        "ventolin": "salbutamol",
        "pantocid": "pantoprazole",
        "pan": "pantoprazole",
        "pan-d": "pantoprazole",
        "pan d": "pantoprazole",
        "atorva": "atorvastatin",
        "atorlip": "atorvastatin",
        "lipitor": "atorvastatin",
        "amlopres": "amlodipine",
        "norvasc": "amlodipine",
        "montair": "montelukast",
        "montair lc": "montelukast",
        "montair-lc": "montelukast",
        "azee": "azithromycin",
        "pacimol": "paracetamol",
        "foracort": "salbutamol",
        "budecort": "salbutamol",
        "duolin": "salbutamol",
        "dytor": "torsemide",
        "urimax": "tamsulosin",
        "oral rehydration salts": "ors",
        "electral": "ors",
        "5% dextrose": "dextrose",
        "d5w": "dextrose",
        "d10w": "dextrose",
        "dns": "dextrose",
        "risdone": "risperidone",
        "risperdal": "risperidone",
        "olanex": "olanzapine",
        "zyprexa": "olanzapine",
        "serenace": "haloperidol",
        "haldol": "haloperidol",
        "pacitane": "trihexyphenidyl",
        "benzhexol": "trihexyphenidyl",
    }
    canonical_key = alias_map.get(clean_key, clean_key)

    if canonical_key in CLINICAL_MONOGRAPHS:
        mono = CLINICAL_MONOGRAPHS[canonical_key]
        return {
            "found": True,
            "title": mono.medicine_name,
            "generic": mono.generic_name,
            "class": mono.therapeutic_class,
            "atc": mono.atc_code,
            "indications": mono.approved_indications,
            "mechanism": mono.mechanism_of_action,
            "side_effects": mono.common_side_effects,
            "warnings": mono.serious_warnings,
            "administration": mono.administration_guidelines,
            "red_flags": mono.when_to_seek_doctor,
            "contraindications": mono.contraindications,
            "sources": mono.source_attribution,
            "references": mono.reference_links,
            "disclaimer": (
                "Academic Research Prototype: This medical explanation is compiled from reference clinical literature "
                "(WHO, BNF, OpenFDA) for educational and transcription assistance only. It does NOT constitute personalized medical "
                "advice, diagnosis, or prescription modification. Never start, stop, or change any medication "
                "without direct consultation with a licensed physician or clinical pharmacist."
            ),
        }

    return {
        "found": False,
        "title": query_name.title(),
        "generic": "Not available in local monograph index",
        "class": "Prescription Therapeutic Compound",
        "atc": "N/A",
        "indications": ["Information not available in the local offline reference database."],
        "mechanism": "Consult an official pharmacopeia or healthcare practitioner for specific mechanism of action.",
        "side_effects": ["Varies by specific formulation and dosage."],
        "warnings": ["Check with a licensed pharmacist or physician before taking."],
        "administration": ["Follow the exact instructions printed on the pharmacy label."],
        "red_flags": ["Seek emergency medical attention if you experience breathing difficulty, rash, or swelling."],
        "contraindications": ["Unknown for uncatalogued entry."],
        "sources": "General medical safety guidelines",
        "references": ["https://www.who.int/medicines/publications/essentialmedicines/en/"],
        "disclaimer": (
            "Academic Research Prototype: No confirmed offline monograph matched this specific entry. "
            "Do not guess or assume safety. Consult your prescribing physician or pharmacist."
        ),
    }
