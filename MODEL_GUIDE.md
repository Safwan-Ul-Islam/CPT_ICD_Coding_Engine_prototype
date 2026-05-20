# Model Guide — CPT / ICD-10 Coding Engine

Prepared by: Safwan Ul Islam | AI Engineer | AIHCON Project

---

## Overview

The engine uses **2 fine-tuned models** + **2 inference-only models**.
All training runs on Google Colab (free tier, T4 GPU).

| # | Model | HuggingFace ID | Task | Trainable | Run When |
|---|-------|----------------|------|-----------|----------|
| 1 | **BioBERT** | `dmis-lab/biobert-base-cased-v1.2` | Specialty classifier → ICD-10 multi-label | Yes | Now (specialty) / AIHCON data (ICD-10) |
| 2 | **PubMedBERT** | `microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract` | CPT code prediction | Yes | AIHCON data |
| 3 | **SentBERT-PubMed** | `pritamdeka/S-PubMedBert-MS-MARCO` | Semantic FAISS code search | No (use as-is) | Phase 4 |
| 4 | **BioMistral-7B** | `BioMistral/BioMistral-7B` | Low-confidence fallback | No (4-bit inference) | Phase 4 |

---

## Model 1 — BioBERT Specialty Classifier (Prototype)

**Script:** `train_specialty.py`
**Run:** Now, on mtsamples processed output
**Purpose:** Validates the full training pipeline before AIHCON's labeled data arrives. Same architecture as the ICD-10 classifier — only the number of output classes changes.

### Architecture

```
Input: clean_text (max 512 tokens, truncated)
       ↓
BioBERT (dmis-lab/biobert-base-cased-v1.2)
       ↓
[CLS] token embedding (768-dim)
       ↓
Dropout(0.3)
       ↓
Linear(768 → 40)
       ↓
Softmax → predicted specialty class
```

### Training Config

| Parameter | Value |
|-----------|-------|
| Loss | CrossEntropyLoss |
| Optimizer | AdamW |
| Learning rate | 2e-5 |
| Weight decay | 0.01 |
| Batch size | 16 |
| Max epochs | 5 |
| Warmup ratio | 10% of total steps |
| Early stopping | patience = 2 (val macro-F1) |
| Max token length | 512 (truncate long notes) |

### Expected Output

| Metric | Target |
|--------|--------|
| Val top-1 accuracy | >70% |
| Val macro-F1 | >0.65 |

### Saved Artifacts

```
models/specialty_model/
├── bert/                   ← BioBERT weights (HuggingFace format)
├── classifier_head.pt      ← Linear layer weights
├── label_encoder.pkl       ← sklearn LabelEncoder (40 specialty classes)
└── eval_report.json        ← accuracy, F1, per-class breakdown, training history
```

---

## Model 2 — BioBERT ICD-10 Classifier

**Script:** `train_icd10.py`
**Run:** When AIHCON provides labeled dataset
**Purpose:** Multi-label prediction of ICD-10-CM diagnosis codes from clinical notes.

### Architecture

```
Input: clean_text (long notes → sliding window, stride=256)
       ↓
BioBERT (dmis-lab/biobert-base-cased-v1.2)
       ↓
[CLS] token embedding (768-dim)  ← mean-pooled across windows for long notes
       ↓
Dropout(0.3)
       ↓
Linear(768 → N_icd10_codes)
       ↓
Sigmoid → multi-hot binary vector (one note can have multiple ICD-10 codes)
```

### Long Note Handling (Sliding Window)

Notes longer than 512 tokens are split into overlapping windows:
- Window size: 512 tokens
- Stride: 256 tokens (50% overlap)
- Each window produces a [CLS] embedding
- Embeddings are mean-pooled into a single 768-dim vector

### Training Config

| Parameter | Value |
|-----------|-------|
| Loss | BCEWithLogitsLoss with `pos_weight` |
| pos_weight | `(1 - freq) / freq` per code (upweights rare codes) |
| Optimizer | AdamW |
| Learning rate | 2e-5 |
| Batch size | 16 |
| Max epochs | 5 |
| Early stopping | patience = 2 (val micro-F1) |
| Prediction threshold | 0.5 |

### Expected Output

| Metric | Target |
|--------|--------|
| Top-1 accuracy | >88% |
| Top-3 accuracy | >96% |
| Micro-F1 | >0.82 |
| Macro-F1 | >0.82 |

### Before Running — Update These

In `train_icd10.py`:
```python
INPUT_LABEL_COL = 'icd10_codes'   # update if AIHCON uses a different column name
```

The column must contain a Python list of ICD-10 strings per row, e.g.:
```
["E11.9", "I10", "Z79.4"]
```

### Saved Artifacts

```
models/icd10_model/
├── bert/                   ← BioBERT weights (HuggingFace format)
├── classifier_head.pt      ← Linear layer weights
├── icd10_vocab.json        ← {code: index} mapping for all ICD-10 codes in dataset
└── eval_report_icd10.json  ← micro-F1, macro-F1, top-k accuracy, training history
```

---

## Model 3 — PubMedBERT CPT Classifier

**Script:** `train_cpt.py`
**Run:** When AIHCON provides labeled dataset
**Purpose:** Multi-label prediction of CPT procedure codes. Harder than ICD-10 because CPT requires understanding what was *done*, not just what condition was present. Uses structured patient features alongside note text.

### Architecture

```
Input: clean_text (max 512 tokens)
       ↓
PubMedBERT (microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract)
       ↓
[CLS] token (768-dim)
       ↓ concat with:
specialty_embed   (Embedding → 32-dim)
visit_type_embed  (Embedding → 16-dim)
age_bucket_embed  (Embedding → 16-dim)   age bucketed: <18 / 18-35 / 35-50 / 50-65 / 65-80 / 80+
       ↓
combined vector (768 + 32 + 16 + 16 = 832-dim)
       ↓
Linear(832 → 512) → ReLU → Dropout(0.3) → Linear(512 → N_cpt_codes)
       ↓
Sigmoid → multi-hot binary vector
```

### Why Focal Loss

CPT codes have extreme class imbalance — 99213 (standard office visit) appears in >40% of notes, while rare surgical procedure codes appear in <0.1%. Standard BCE loss lets the model ignore rare codes and still get low loss. Focal loss applies a modulating factor `(1-p)^γ` that reduces loss for easy/confident predictions, forcing the model to focus on hard rare codes.

```
focal_loss = (1 - p_t)^γ * BCE(logits, targets)     γ = 2
```

### Age Bucketing

| Bucket | Age Range | Label |
|--------|-----------|-------|
| 0 | 0–17 | pediatric |
| 1 | 18–34 | young_adult |
| 2 | 35–49 | adult |
| 3 | 50–64 | middle_aged |
| 4 | 65–79 | senior |
| 5 | 80+ | elderly |

### Temperature Scaling (Post-Training Calibration)

After training, the model's raw confidence scores may be poorly calibrated (overconfident or underconfident). Temperature scaling fits a single scalar `T` on the val set:

```
calibrated_logit = raw_logit / T
```

`T > 1` softens probabilities (corrects overconfidence). `T < 1` sharpens them. Fitted using LBFGS on val BCE loss.

### Training Config

| Parameter | Value |
|-----------|-------|
| Loss | Focal BCE (γ=2) |
| Optimizer | AdamW |
| Learning rate | 2e-5 |
| Batch size | 16 |
| Max epochs | 5 |
| Early stopping | patience = 2 (val micro-F1) |
| Calibration | Temperature scaling on val set |

### Expected Output

| Metric | Target |
|--------|--------|
| Top-1 accuracy | >82% |
| Top-3 accuracy | >92% |
| Macro-F1 | >0.82 |

### Before Running — Update These

In `train_cpt.py`:
```python
INPUT_LABEL_COL = 'cpt_codes'       # column with CPT code lists
SPECIALTY_COL   = 'specialty_label' # normalized specialty (from pipeline.py)
VISIT_TYPE_COL  = 'visit_type'      # e.g. "Office Visit", "Emergency", "Telehealth"
AGE_COL         = 'patient_age'     # integer age column
```

### Saved Artifacts

```
models/cpt_model/
├── bert/                   ← PubMedBERT weights (HuggingFace format)
├── heads.pt                ← fusion + embedding layer weights
├── cpt_vocab.json          ← {code: index} mapping for all CPT codes in dataset
├── feature_vocabs.json     ← specialty and visit_type → index mappings
└── eval_report_cpt.json    ← metrics, calibrated temperature, training history
```

---

## Models 3 & 4 — Inference Only (No Training Required)

### SentBERT-PubMed — Semantic Code Search (Phase 4)

Used to build a FAISS index over all 70,000+ ICD-10 and CPT code descriptions. Allows semantic search: given free text, retrieve the closest matching codes.

```python
from sentence_transformers import SentenceTransformer
model = SentenceTransformer('pritamdeka/S-PubMedBert-MS-MARCO')
embeddings = model.encode(code_descriptions)  # shape: (70000+, 768)
# → stored in FAISS IndexFlatL2
```

No fine-tuning needed. Updated quarterly when CMS releases new code tables.

### BioMistral-7B — Low-Confidence Fallback (Phase 4)

Used only when BioBERT/PubMedBERT confidence is below threshold. Runs via 4-bit quantization on T4.

```python
from transformers import AutoModelForCausalLM, BitsAndBytesConfig
config = BitsAndBytesConfig(load_in_4bit=True)
model  = AutoModelForCausalLM.from_pretrained('BioMistral/BioMistral-7B', quantization_config=config)
```

No training — prompt engineering only.

---

## Execution Order

```
Step 1    pipeline.py            → produces train.csv, val.csv, clean_dataset.csv

Step 2    train_specialty.py     → validates full pipeline NOW on mtsamples
                                   saves models/specialty_model/

Step 3    train_icd10.py         → run when AIHCON delivers labeled data
                                   saves models/icd10_model/

Step 4    train_cpt.py           → run when AIHCON delivers labeled data
                                   saves models/cpt_model/

Step 5    (Phase 4) build FAISS  → embed 70k+ code descriptions with SentBERT-PubMed

Step 6    (Phase 6) FastAPI      → wrap all models into /predict-codes endpoint
```

---

## Google Drive Folder Structure

```
CPT_ICD_Engine/              ← GDRIVE_BASE in all scripts
├── mtsamples.csv            ← upload here before running pipeline.py
├── processed/
│   ├── clean_dataset.csv
│   ├── train.csv
│   ├── val.csv
│   └── test.csv
├── models/
│   ├── specialty_model/
│   ├── icd10_model/
│   └── cpt_model/
└── reports/
    └── eda_report.json
```

---

## Colab Setup (Run Once)

```python
!pip install -q transformers torch scikit-learn accelerate spacy
!python -m spacy download en_core_web_sm -q
```

For BioMistral-7B fallback (Phase 4 only):
```python
!pip install -q bitsandbytes
```

---

*This document is confidential and intended solely for use by AIHCON Inc. and DocPro.*
