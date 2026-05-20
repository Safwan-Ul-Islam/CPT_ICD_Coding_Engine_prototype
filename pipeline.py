"""
CPT / ICD-10 Coding Engine — Phase 1 Data Engineering Pipeline
==============================================================
Run on Google Colab with dataset on Google Drive.

Before running, execute in a Colab cell:
    !pip install -q spacy pandas scikit-learn numpy
    !python -m spacy download en_core_web_sm -q

Then upload this file to Colab and run:
    !python pipeline.py
"""

# ── Imports ────────────────────────────────────────────────────────────────────
import os, re, sys, json, hashlib
import pandas as pd
import numpy as np
from pathlib import Path
from collections import Counter
from sklearn.model_selection import train_test_split

# ── Google Drive Mount ─────────────────────────────────────────────────────────
try:
    from google.colab import drive
    drive.mount('/content/drive')
    COLAB = True
    print("[✓] Google Drive mounted")
except ImportError:
    COLAB = False
    print("[INFO] Not running in Colab — skipping Drive mount")

# ── Config — edit these to match your Drive folder structure ───────────────────
GDRIVE_BASE = '/content/drive/MyDrive/CPT_ICD_Engine'   # folder you created in Drive
INPUT_CSV   = f'{GDRIVE_BASE}/mtsamples.csv'             # upload mtsamples.csv here
OUTPUT_DIR  = Path(f'{GDRIVE_BASE}/processed')
REPORTS_DIR = Path(f'{GDRIVE_BASE}/reports')

MIN_CHAR_LEN = 50    # drop notes with fewer chars than this after cleaning
SPLIT_SEED   = 42
TRAIN_RATIO  = 0.70
VAL_RATIO    = 0.15  # test = 1 - 0.70 - 0.15 = 0.15

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

# ── spaCy ──────────────────────────────────────────────────────────────────────
import spacy
print("[...] Loading spaCy model")
nlp = spacy.load('en_core_web_sm', disable=['parser', 'lemmatizer'])
print("[✓] spaCy loaded")

# ──────────────────────────────────────────────────────────────────────────────
# SPECIALTY NORMALIZATION MAP
# Maps raw mtsamples specialty strings → clean snake_case labels
# ──────────────────────────────────────────────────────────────────────────────
SPECIALTY_MAP = {
    'Allergy / Immunology':          'allergy_immunology',
    'Autopsy':                       'autopsy',
    'Bariatrics':                    'bariatrics',
    'Cardiovascular / Pulmonary':    'cardiovascular_pulmonary',
    'Chiropractic':                  'chiropractic',
    'Consult - History and Phy.':    'consult',
    'Cosmetic / Plastic Surgery':    'cosmetic_plastic_surgery',
    'Dentistry':                     'dentistry',
    'Dermatology':                   'dermatology',
    'Diets and Nutritions':          'nutrition',
    'Discharge Summary':             'discharge_summary',
    'ENT - Otolaryngology':          'ent',
    'Emergency Room Reports':        'emergency',
    'Endocrinology':                 'endocrinology',
    'Gastroenterology':              'gastroenterology',
    'General Medicine':              'general_medicine',
    'Hematology - Oncology':         'hematology_oncology',
    'Hospice - Palliative Care':     'hospice_palliative',
    'IME-QME-Work Comp etc.':        'ime_qme',
    'Lab Medicine - Pathology':      'pathology',
    'Letters':                       'letters',
    'Nephrology':                    'nephrology',
    'Neurology':                     'neurology',
    'Neurosurgery':                  'neurosurgery',
    'Obstetrics / Gynecology':       'obstetrics_gynecology',
    'Office Notes':                  'office_notes',
    'Ophthalmology':                 'ophthalmology',
    'Orthopedic':                    'orthopedic',
    'Pain Management':               'pain_management',
    'Pediatrics - Neonatal':         'pediatrics',
    'Physical Medicine - Rehab':     'physical_medicine',
    'Podiatry':                      'podiatry',
    'Psychiatry / Psychology':       'psychiatry',
    'Radiology':                     'radiology',
    'Rheumatology':                  'rheumatology',
    'SOAP / Chart / Progress Notes': 'soap_notes',
    'Sleep Medicine':                'sleep_medicine',
    'Speech - Language':             'speech_language',
    'Surgery':                       'surgery',
    'Urology':                       'urology',
}

# ──────────────────────────────────────────────────────────────────────────────
# MEDICAL ABBREVIATION EXPANSION MAP
# Pattern → replacement (applied before lowercasing, case-insensitive)
# ──────────────────────────────────────────────────────────────────────────────
ABBREV_MAP = [
    # Chief complaint & history
    (r'\bCC\b',    'chief complaint'),
    (r'\bHPI\b',   'history of present illness'),
    (r'\bPMH\b',   'past medical history'),
    (r'\bPSH\b',   'past surgical history'),
    (r'\bFH\b',    'family history'),
    (r'\bSH\b',    'social history'),
    (r'\bROS\b',   'review of systems'),
    (r'\bHx\b',    'history'),
    (r'\bDx\b',    'diagnosis'),
    (r'\bRx\b',    'prescription'),
    (r'\bTx\b',    'treatment'),
    (r'\bSx\b',    'symptoms'),
    (r'\bc/o\b',   'complains of'),
    (r'\bs/p\b',   'status post'),
    (r'\bh/o\b',   'history of'),
    (r'\br/o\b',   'rule out'),
    (r'\bw/u\b',   'workup'),
    (r'\bw/o\b',   'without'),
    (r'\bA/P\b',   'assessment and plan'),
    (r'\bF/U\b',   'follow up'),
    (r'\bD/C\b',   'discharge'),
    # Vitals
    (r'\bBP\b',    'blood pressure'),
    (r'\bHR\b',    'heart rate'),
    (r'\bRR\b',    'respiratory rate'),
    (r'\bO2\b',    'oxygen'),
    (r'\bSaO2\b',  'oxygen saturation'),
    (r'\bSpO2\b',  'oxygen saturation'),
    (r'\bBMI\b',   'body mass index'),
    # Symptoms
    (r'\bSOB\b',   'shortness of breath'),
    (r'\bDOE\b',   'dyspnea on exertion'),
    (r'\bCP\b',    'chest pain'),
    (r'\bN/V\b',   'nausea and vomiting'),
    (r'\bN/V/D\b', 'nausea vomiting and diarrhea'),
    (r'\bHA\b',    'headache'),
    (r'\bLBP\b',   'lower back pain'),
    (r'\bNAD\b',   'no acute distress'),
    (r'\bWNL\b',   'within normal limits'),
    (r'\bAOx3\b',  'alert and oriented times three'),
    (r'\bAOx4\b',  'alert and oriented times four'),
    # Diagnoses
    (r'\bHTN\b',   'hypertension'),
    (r'\bT2DM\b',  'type 2 diabetes mellitus'),
    (r'\bT1DM\b',  'type 1 diabetes mellitus'),
    (r'\bDM2\b',   'type 2 diabetes mellitus'),
    (r'\bDM\b',    'diabetes mellitus'),
    (r'\bCAD\b',   'coronary artery disease'),
    (r'\bCHF\b',   'congestive heart failure'),
    (r'\bCOPD\b',  'chronic obstructive pulmonary disease'),
    (r'\bCVA\b',   'cerebrovascular accident'),
    (r'\bTIA\b',   'transient ischemic attack'),
    (r'\bMI\b',    'myocardial infarction'),
    (r'\bPE\b',    'pulmonary embolism'),
    (r'\bDVT\b',   'deep vein thrombosis'),
    (r'\bUTI\b',   'urinary tract infection'),
    (r'\bGERD\b',  'gastroesophageal reflux disease'),
    (r'\bOA\b',    'osteoarthritis'),
    (r'\bRA\b',    'rheumatoid arthritis'),
    (r'\bCKD\b',   'chronic kidney disease'),
    (r'\bAKI\b',   'acute kidney injury'),
    (r'\bAfib\b',  'atrial fibrillation'),
    (r'\bAF\b',    'atrial fibrillation'),
    (r'\bHLD\b',   'hyperlipidemia'),
    (r'\bOSA\b',   'obstructive sleep apnea'),
    (r'\bBPH\b',   'benign prostatic hyperplasia'),
    (r'\bMS\b',    'multiple sclerosis'),
    # Medications & routes
    (r'\bPO\b',    'by mouth'),
    (r'\bIV\b',    'intravenous'),
    (r'\bIM\b',    'intramuscular'),
    (r'\bSQ\b',    'subcutaneous'),
    (r'\bprn\b',   'as needed'),
    (r'\bqd\b',    'once daily'),
    (r'\bbid\b',   'twice daily'),
    (r'\btid\b',   'three times daily'),
    (r'\bqid\b',   'four times daily'),
    (r'\bqhs\b',   'at bedtime'),
    (r'\bNPO\b',   'nothing by mouth'),
    # Procedures & labs
    (r'\bECG\b',   'electrocardiogram'),
    (r'\bEKG\b',   'electrocardiogram'),
    (r'\bCXR\b',   'chest x-ray'),
    (r'\bEEG\b',   'electroencephalogram'),
    (r'\bEMG\b',   'electromyogram'),
    (r'\bCBC\b',   'complete blood count'),
    (r'\bBMP\b',   'basic metabolic panel'),
    (r'\bCMP\b',   'comprehensive metabolic panel'),
    (r'\bLFTs\b',  'liver function tests'),
    (r'\bTFTs\b',  'thyroid function tests'),
    (r'\bINR\b',   'international normalized ratio'),
    (r'\bHbA1c\b', 'hemoglobin a1c'),
    (r'\bBUN\b',   'blood urea nitrogen'),
    (r'\bWBC\b',   'white blood cell'),
    (r'\bRBC\b',   'red blood cell'),
    (r'\bLDL\b',   'low-density lipoprotein'),
    (r'\bHDL\b',   'high-density lipoprotein'),
    (r'\bADL\b',   'activities of daily living'),
]

# Pre-compile all patterns once for speed
_ABBREV_COMPILED = [(re.compile(pat, re.IGNORECASE), repl) for pat, repl in ABBREV_MAP]

# ──────────────────────────────────────────────────────────────────────────────
# SOAP SECTION PATTERNS
# ──────────────────────────────────────────────────────────────────────────────
_SOAP_HEADERS = {
    'subjective': re.compile(
        r'SUBJECTIVE\s*[:\-]|CHIEF COMPLAINT\s*[:\-]|HPI\s*[:\-]|'
        r'HISTORY OF PRESENT ILLNESS\s*[:\-]|PRESENTING COMPLAINT\s*[:\-]',
        re.IGNORECASE
    ),
    'objective': re.compile(
        r'OBJECTIVE\s*[:\-]|PHYSICAL EXAM(?:INATION)?\s*[:\-]|'
        r'VITAL SIGNS\s*[:\-]|VITALS\s*[:\-]|EXAM\s*[:\-]',
        re.IGNORECASE
    ),
    'assessment': re.compile(
        r'ASSESSMENT\s*[:\-]|IMPRESSION\s*[:\-]|DIAGNOS(?:IS|ES)\s*[:\-]|'
        r'CLINICAL IMPRESSION\s*[:\-]|ASSESSMENT/PLAN\s*[:\-]',
        re.IGNORECASE
    ),
    'plan': re.compile(
        r'(?<!ASSESSMENT/)PLAN\s*[:\-]|RECOMMENDATIONS\s*[:\-]|'
        r'TREATMENT PLAN\s*[:\-]|MANAGEMENT\s*[:\-]|DISPOSITION\s*[:\-]',
        re.IGNORECASE
    ),
}

# PHI regex patterns (complements spaCy NER)
_PHI_PATTERNS = [
    re.compile(r'\b\d{3}[-.\s]?\d{3}[-.\s]?\d{4}\b'),              # phone
    re.compile(r'\b\d{3}[-\s]?\d{2}[-\s]?\d{4}\b'),                # SSN
    re.compile(r'\b[A-Z]{0,3}\d{6,10}\b'),                         # MRN-like
    re.compile(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'),  # email
    re.compile(r'\b\d{1,2}/\d{1,2}/\d{2,4}\b'),                    # dates MM/DD/YYYY
    re.compile(r'\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s+\d{1,2},?\s+\d{4}\b', re.IGNORECASE),  # dates written out
]

# ──────────────────────────────────────────────────────────────────────────────
# STEP 1: LOAD DATA
# ──────────────────────────────────────────────────────────────────────────────
def load_data(path: str) -> pd.DataFrame:
    print(f"\n[1/8] Loading data from {path}")
    df = pd.read_csv(path, index_col=0)
    print(f"      Loaded {len(df):,} rows, columns: {list(df.columns)}")
    return df

# ──────────────────────────────────────────────────────────────────────────────
# STEP 2: DROP EMPTY & SHORT NOTES
# ──────────────────────────────────────────────────────────────────────────────
def drop_invalid(df: pd.DataFrame) -> pd.DataFrame:
    print(f"\n[2/8] Dropping invalid rows")
    before = len(df)

    df = df.dropna(subset=['transcription'])
    df = df[df['transcription'].str.strip() != '']
    after_empty = len(df)
    print(f"      Dropped {before - after_empty:,} rows with empty transcriptions")

    df = df[df['transcription'].str.len() >= MIN_CHAR_LEN]
    after_short = len(df)
    print(f"      Dropped {after_empty - after_short:,} rows shorter than {MIN_CHAR_LEN} chars")
    print(f"      Remaining: {after_short:,} rows")
    return df.reset_index(drop=True)

# ──────────────────────────────────────────────────────────────────────────────
# STEP 3: DEDUPLICATE
# ──────────────────────────────────────────────────────────────────────────────
def deduplicate(df: pd.DataFrame) -> pd.DataFrame:
    print(f"\n[3/8] Deduplicating")
    before = len(df)

    # Hash each transcription to detect exact duplicates
    df['_hash'] = df['transcription'].apply(
        lambda t: hashlib.md5(t.strip().lower().encode()).hexdigest()
    )
    df = df.drop_duplicates(subset='_hash').drop(columns='_hash')
    after = len(df)
    print(f"      Removed {before - after:,} exact duplicate transcriptions")
    print(f"      Remaining: {after:,} rows")
    return df.reset_index(drop=True)

# ──────────────────────────────────────────────────────────────────────────────
# STEP 4: SPECIALTY NORMALIZATION
# ──────────────────────────────────────────────────────────────────────────────
def normalize_specialty(df: pd.DataFrame) -> pd.DataFrame:
    print(f"\n[4/8] Normalizing specialty labels")
    df['medical_specialty'] = df['medical_specialty'].str.strip()
    unmapped = set(df['medical_specialty'].unique()) - set(SPECIALTY_MAP.keys())
    if unmapped:
        print(f"      [WARN] Unmapped specialties (kept as-is): {unmapped}")
    df['specialty_label'] = df['medical_specialty'].map(SPECIALTY_MAP).fillna(
        df['medical_specialty'].str.lower().str.replace(r'[^a-z0-9]+', '_', regex=True)
    )
    print(f"      {df['specialty_label'].nunique()} unique specialty labels")
    return df

# ──────────────────────────────────────────────────────────────────────────────
# STEP 5: DE-IDENTIFICATION  (spaCy NER + regex)
# ──────────────────────────────────────────────────────────────────────────────
def _deidentify_one(text: str, doc) -> str:
    # Replace NER entities (PERSON, DATE, TIME, GPE, ORG, FAC, LOC)
    redact_types = {'PERSON', 'DATE', 'TIME', 'GPE', 'ORG', 'FAC', 'LOC'}
    redacted = text
    # Rebuild text with entity spans replaced (process in reverse to preserve offsets)
    replacements = [(ent.start_char, ent.end_char) for ent in doc.ents if ent.label_ in redact_types]
    for start, end in sorted(replacements, reverse=True):
        redacted = redacted[:start] + '[REDACTED]' + redacted[end:]
    # Then apply regex patterns
    for pattern in _PHI_PATTERNS:
        redacted = pattern.sub('[REDACTED]', redacted)
    return redacted

def deidentify_batch(df: pd.DataFrame) -> pd.DataFrame:
    print(f"\n[5/8] De-identifying (spaCy NER + regex) — this may take a few minutes")
    texts = df['transcription'].tolist()
    deidentified = []
    batch_size = 50
    total = len(texts)
    for i in range(0, total, batch_size):
        batch = texts[i:i + batch_size]
        docs = list(nlp.pipe(batch, batch_size=batch_size))
        for text, doc in zip(batch, docs):
            deidentified.append(_deidentify_one(text, doc))
        if (i // batch_size) % 10 == 0:
            print(f"      {min(i + batch_size, total):,}/{total:,} notes processed")
    df['deidentified_text'] = deidentified
    print(f"      [✓] De-identification complete")
    return df

# ──────────────────────────────────────────────────────────────────────────────
# STEP 6: TEXT NORMALIZATION  (abbreviation expansion + cleaning)
# ──────────────────────────────────────────────────────────────────────────────
def normalize_text(text: str) -> str:
    # Expand abbreviations first (before lowercasing to match case-sensitive patterns)
    for pattern, replacement in _ABBREV_COMPILED:
        text = pattern.sub(replacement, text)
    # Lowercase
    text = text.lower()
    # Collapse multiple spaces/newlines into single space
    text = re.sub(r'[ \t]+', ' ', text)
    text = re.sub(r'\n+', '\n', text)
    return text.strip()

def normalize_texts(df: pd.DataFrame) -> pd.DataFrame:
    print(f"\n[6/8] Normalizing text (abbreviation expansion + lowercasing)")
    df['clean_text'] = df['deidentified_text'].apply(normalize_text)
    print(f"      [✓] Done")
    return df

# ──────────────────────────────────────────────────────────────────────────────
# STEP 7: SOAP SEGMENTATION
# ──────────────────────────────────────────────────────────────────────────────
def segment_soap(text: str) -> dict:
    sections = {'subjective': '', 'objective': '', 'assessment': '', 'plan': '', 'other': ''}

    # Find all section header positions
    hits = []
    for section, pattern in _SOAP_HEADERS.items():
        for m in pattern.finditer(text):
            hits.append((m.start(), m.end(), section))

    if not hits:
        sections['other'] = text
        return sections

    hits.sort(key=lambda x: x[0])

    # Extract text between headers
    for idx, (start, end, section) in enumerate(hits):
        next_start = hits[idx + 1][0] if idx + 1 < len(hits) else len(text)
        sections[section] += text[end:next_start].strip() + ' '

    # Text before first header goes to 'other'
    if hits[0][0] > 0:
        sections['other'] = text[:hits[0][0]].strip()

    return {k: v.strip() for k, v in sections.items()}

def segment_all(df: pd.DataFrame) -> pd.DataFrame:
    print(f"\n[7/8] Segmenting notes into SOAP sections")
    soap_data = df['clean_text'].apply(segment_soap)
    df['subjective']  = soap_data.apply(lambda x: x['subjective'])
    df['objective']   = soap_data.apply(lambda x: x['objective'])
    df['assessment']  = soap_data.apply(lambda x: x['assessment'])
    df['plan']        = soap_data.apply(lambda x: x['plan'])
    df['other']       = soap_data.apply(lambda x: x['other'])

    structured = df[['subjective', 'objective', 'assessment', 'plan']].apply(
        lambda row: any(row != ''), axis=1
    ).sum()
    print(f"      {structured:,}/{len(df):,} notes have detectable SOAP structure "
          f"({100*structured/len(df):.1f}%)")
    return df

# ──────────────────────────────────────────────────────────────────────────────
# STEP 8: EDA REPORT
# ──────────────────────────────────────────────────────────────────────────────
def run_eda(df: pd.DataFrame) -> dict:
    print(f"\n[8/8] Running EDA")

    char_lengths = df['transcription'].str.len()
    # Rough token estimate: BERT tokenizer averages ~4 chars/token for medical text
    token_estimates = (char_lengths / 4).astype(int)

    specialty_counts = df['specialty_label'].value_counts().to_dict()

    report = {
        'total_notes': len(df),
        'unique_specialties': int(df['specialty_label'].nunique()),
        'note_length_chars': {
            'min':    int(char_lengths.min()),
            'max':    int(char_lengths.max()),
            'mean':   int(char_lengths.mean()),
            'median': int(char_lengths.median()),
            'p90':    int(char_lengths.quantile(0.90)),
            'p95':    int(char_lengths.quantile(0.95)),
            'p99':    int(char_lengths.quantile(0.99)),
        },
        'estimated_bert_tokens': {
            'mean':          int(token_estimates.mean()),
            'median':        int(token_estimates.median()),
            'p95':           int(token_estimates.quantile(0.95)),
            'over_512':      int((token_estimates > 512).sum()),
            'over_512_pct':  round(100 * (token_estimates > 512).mean(), 1),
        },
        'specialty_counts': specialty_counts,
        'class_imbalance_ratio': round(
            max(specialty_counts.values()) / min(specialty_counts.values()), 1
        ),
        'soap_coverage': {
            'subjective': int((df['subjective'] != '').sum()),
            'objective':  int((df['objective']  != '').sum()),
            'assessment': int((df['assessment'] != '').sum()),
            'plan':       int((df['plan']       != '').sum()),
        },
    }

    # Print summary
    print(f"\n  ── EDA Summary ──────────────────────────────")
    print(f"  Total notes           : {report['total_notes']:,}")
    print(f"  Unique specialties    : {report['unique_specialties']}")
    print(f"  Avg note length       : {report['note_length_chars']['mean']:,} chars")
    print(f"  Median note length    : {report['note_length_chars']['median']:,} chars")
    print(f"  P95 note length       : {report['note_length_chars']['p95']:,} chars")
    print(f"  Avg estimated tokens  : {report['estimated_bert_tokens']['mean']:,}")
    print(f"  Notes > 512 tokens    : {report['estimated_bert_tokens']['over_512']:,} "
          f"({report['estimated_bert_tokens']['over_512_pct']}%)  ← need truncation in Phase 2")
    print(f"  Class imbalance ratio : {report['class_imbalance_ratio']}x "
          f"(max/min specialty count)")
    print(f"\n  Top 10 specialties:")
    for spec, cnt in list(specialty_counts.items())[:10]:
        print(f"    {spec:<35} {cnt:>5}")
    print(f"\n  SOAP section coverage:")
    for section, cnt in report['soap_coverage'].items():
        print(f"    {section:<12} {cnt:>5} notes ({100*cnt/len(df):.1f}%)")
    print(f"  ─────────────────────────────────────────────")

    # Save report
    report_path = REPORTS_DIR / 'eda_report.json'
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2)
    print(f"\n  [✓] EDA report saved to {report_path}")
    return report

# ──────────────────────────────────────────────────────────────────────────────
# TRAIN / VAL / TEST SPLIT  (stratified by specialty)
# ──────────────────────────────────────────────────────────────────────────────
def split_and_save(df: pd.DataFrame) -> None:
    print(f"\n[+] Splitting dataset (70/15/15 stratified by specialty_label)")

    # Calculate minimum samples needed per class to survive both stratified splits.
    # First split takes 30% → temp needs ≥2 per class → original needs ≥ ceil(2/0.30) = 7.
    # Add 1 for safety → threshold = 8.
    min_samples = int(np.ceil(2 / (1 - TRAIN_RATIO))) + 1

    counts = df['specialty_label'].value_counts()
    rare = counts[counts < min_samples].index.tolist()
    df = df.copy()
    if rare:
        print(f"    [WARN] {len(rare)} specialties with <{min_samples} samples merged into 'other_rare': {rare}")
        df['_strat_label'] = df['specialty_label'].apply(
            lambda x: 'other_rare' if x in rare else x
        )
    else:
        df['_strat_label'] = df['specialty_label']

    train_df, temp_df = train_test_split(
        df, test_size=(1 - TRAIN_RATIO), stratify=df['_strat_label'], random_state=SPLIT_SEED
    )
    # Re-merge any class that ended up with <2 samples in temp after the first split
    temp_counts = temp_df['_strat_label'].value_counts()
    temp_rare   = temp_counts[temp_counts < 2].index.tolist()
    if temp_rare:
        print(f"    [WARN] {len(temp_rare)} labels with <2 samples in temp — merging into 'other_rare'")
        temp_df = temp_df.copy()
        temp_df['_strat_label'] = temp_df['_strat_label'].apply(
            lambda x: 'other_rare' if x in temp_rare else x
        )

    val_ratio_of_temp = VAL_RATIO / (1 - TRAIN_RATIO)
    val_df, test_df = train_test_split(
        temp_df, test_size=(1 - val_ratio_of_temp), stratify=temp_df['_strat_label'], random_state=SPLIT_SEED
    )

    train_df = train_df.drop(columns='_strat_label')
    val_df   = val_df.drop(columns='_strat_label')
    test_df  = test_df.drop(columns='_strat_label')

    print(f"    Train : {len(train_df):,} notes")
    print(f"    Val   : {len(val_df):,} notes")
    print(f"    Test  : {len(test_df):,} notes")

    train_df.to_csv(OUTPUT_DIR / 'train.csv', index=False)
    val_df.to_csv(OUTPUT_DIR  / 'val.csv',   index=False)
    test_df.to_csv(OUTPUT_DIR / 'test.csv',  index=False)
    print(f"    [✓] Splits saved to {OUTPUT_DIR}")

# ──────────────────────────────────────────────────────────────────────────────
# ASSEMBLE CLEAN DATASET
# ──────────────────────────────────────────────────────────────────────────────
def assemble_output(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame()
    out['note_id']           = df.index.astype(str).str.zfill(6)
    out['original_text']     = df['transcription']
    out['clean_text']        = df['clean_text']
    out['subjective']        = df['subjective']
    out['objective']         = df['objective']
    out['assessment']        = df['assessment']
    out['plan']              = df['plan']
    out['other']             = df['other']
    out['medical_specialty'] = df['medical_specialty']
    out['specialty_label']   = df['specialty_label']
    out['sample_name']       = df['sample_name']
    out['keywords']          = df['keywords']
    # Placeholder label columns — will be populated when AIHCON provides labeled data
    out['cpt_codes']         = '[  ]'
    out['icd10_codes']       = '[  ]'
    return out

# ──────────────────────────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────────────────────────
def main():
    print("=" * 60)
    print("  CPT/ICD-10 Engine — Phase 1 Data Pipeline")
    print("=" * 60)

    df = load_data(INPUT_CSV)
    df = drop_invalid(df)
    df = deduplicate(df)
    df = normalize_specialty(df)
    df = deidentify_batch(df)
    df = normalize_texts(df)
    df = segment_all(df)

    eda_report = run_eda(df)

    out_df = assemble_output(df)
    clean_path = OUTPUT_DIR / 'clean_dataset.csv'
    out_df.to_csv(clean_path, index=False)
    print(f"\n[✓] clean_dataset.csv saved → {clean_path}")

    split_and_save(out_df)

    print("\n" + "=" * 60)
    print("  Phase 1 complete.")
    print(f"  Outputs in: {OUTPUT_DIR}")
    print(f"  EDA report: {REPORTS_DIR / 'eda_report.json'}")
    print("=" * 60)


if __name__ == '__main__':
    main()
