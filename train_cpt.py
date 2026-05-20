"""
train_cpt.py — Phase 2: CPT Code Classifier
PubMedBERT + structured features, focal loss, temperature scaling

REQUIRES: AIHCON's labeled dataset with 'cpt_codes' column
          (list of CPT codes per note, e.g. ["99213", "93000"])

Before running in Colab:
    !pip install -q transformers torch scikit-learn accelerate

─────────────────────────────────────────────────────────────
HOW TO ADAPT WHEN AIHCON DATA ARRIVES:
  1. Verify column names match INPUT_LABEL_COL, SPECIALTY_COL,
     VISIT_TYPE_COL, AGE_COL in config below
  2. Run build_label_vocab() to generate cpt_vocab.json
  3. Run train()
─────────────────────────────────────────────────────────────
"""

import os, json, ast, pickle
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from transformers import AutoTokenizer, AutoModel, get_linear_schedule_with_warmup
from sklearn.metrics import f1_score
from pathlib import Path

# ── Google Drive Mount ─────────────────────────────────────────────────────────
try:
    from google.colab import drive
    drive.mount('/content/drive')
    print("[✓] Google Drive mounted")
except ImportError:
    print("[INFO] Not in Colab — skipping Drive mount")

# ── Config ─────────────────────────────────────────────────────────────────────
GDRIVE_BASE      = '/content/drive/MyDrive/CPT_ICD_Engine'
TRAIN_CSV        = f'{GDRIVE_BASE}/processed/train.csv'
VAL_CSV          = f'{GDRIVE_BASE}/processed/val.csv'
MODEL_OUT_DIR    = Path(f'{GDRIVE_BASE}/models/cpt_model')
MODEL_OUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_NAME       = 'microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract'
INPUT_LABEL_COL  = 'cpt_codes'         # ← update if AIHCON uses different name
SPECIALTY_COL    = 'specialty_label'   # snake_case specialty from pipeline
VISIT_TYPE_COL   = 'visit_type'        # e.g. "Office Visit", "Emergency", "Telehealth"
AGE_COL          = 'patient_age'       # integer; bucketed into 6 groups

MAX_LEN          = 512
BATCH_SIZE       = 16
EPOCHS           = 5
LR               = 2e-5
WEIGHT_DECAY     = 0.01
WARMUP_RATIO     = 0.10
PATIENCE         = 2
FOCAL_GAMMA      = 2.0     # focal loss focusing parameter
THRESHOLD        = 0.5
SEED             = 42

# Structured feature embedding dims
SPECIALTY_EMBED_DIM  = 32
VISIT_TYPE_EMBED_DIM = 16
AGE_EMBED_DIM        = 16
STRUCT_DIM           = SPECIALTY_EMBED_DIM + VISIT_TYPE_EMBED_DIM + AGE_EMBED_DIM  # 64

torch.manual_seed(SEED)
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"[✓] Device: {DEVICE}")

# ── Age bucketing ──────────────────────────────────────────────────────────────
AGE_BUCKETS = [0, 18, 35, 50, 65, 80, 200]  # produces 6 buckets
AGE_LABELS  = ['pediatric', 'young_adult', 'adult', 'middle_aged', 'senior', 'elderly']

def bucket_age(age) -> int:
    try:
        age = int(age)
    except (ValueError, TypeError):
        return 0   # default to first bucket if missing
    for i in range(len(AGE_BUCKETS) - 1):
        if AGE_BUCKETS[i] <= age < AGE_BUCKETS[i + 1]:
            return i
    return len(AGE_LABELS) - 1

# ── Vocabulary Builders ────────────────────────────────────────────────────────
def build_label_vocab(train_df: pd.DataFrame) -> dict:
    all_codes = set()
    for raw in train_df[INPUT_LABEL_COL].dropna():
        codes = ast.literal_eval(raw) if isinstance(raw, str) else raw
        all_codes.update(codes)
    vocab = {code: idx for idx, code in enumerate(sorted(all_codes))}
    with open(MODEL_OUT_DIR / 'cpt_vocab.json', 'w') as f:
        json.dump(vocab, f, indent=2)
    print(f"[✓] CPT vocab size: {len(vocab)}")
    return vocab

def build_feature_vocabs(train_df: pd.DataFrame) -> tuple[dict, dict]:
    specialties  = ['<UNK>'] + sorted(train_df[SPECIALTY_COL].dropna().unique().tolist())
    spec_vocab   = {s: i for i, s in enumerate(specialties)}

    visit_types  = ['<UNK>'] + sorted(train_df[VISIT_TYPE_COL].dropna().unique().tolist()) \
                   if VISIT_TYPE_COL in train_df.columns else ['<UNK>']
    visit_vocab  = {v: i for i, v in enumerate(visit_types)}

    feature_vocabs = {'specialty': spec_vocab, 'visit_type': visit_vocab}
    with open(MODEL_OUT_DIR / 'feature_vocabs.json', 'w') as f:
        json.dump(feature_vocabs, f, indent=2)
    return spec_vocab, visit_vocab

def encode_labels(raw_codes, vocab: dict) -> np.ndarray:
    vec   = np.zeros(len(vocab), dtype=np.float32)
    codes = ast.literal_eval(raw_codes) if isinstance(raw_codes, str) else raw_codes
    for code in codes:
        if code in vocab:
            vec[vocab[code]] = 1.0
    return vec

# ── Focal Loss ─────────────────────────────────────────────────────────────────
class FocalBCELoss(nn.Module):
    """
    Focal loss for multi-label classification.
    Reduces loss for well-classified (high confidence) examples,
    focusing training on hard/rare CPT codes.
    """
    def __init__(self, gamma: float = 2.0, reduction: str = 'mean'):
        super().__init__()
        self.gamma     = gamma
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs  = torch.sigmoid(logits)
        bce    = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
        p_t    = probs * targets + (1 - probs) * (1 - targets)
        focal  = ((1 - p_t) ** self.gamma) * bce
        return focal.mean() if self.reduction == 'mean' else focal.sum()

# ── Dataset ────────────────────────────────────────────────────────────────────
class CPTDataset(Dataset):
    def __init__(self, df: pd.DataFrame, tokenizer, vocab: dict,
                 spec_vocab: dict, visit_vocab: dict):
        self.texts       = df['clean_text'].fillna('').tolist()
        self.labels      = [encode_labels(row, vocab) for row in df[INPUT_LABEL_COL]]
        self.spec_ids    = df[SPECIALTY_COL].map(lambda x: spec_vocab.get(x, 0)).tolist()
        self.visit_ids   = df[VISIT_TYPE_COL].map(lambda x: visit_vocab.get(x, 0)).tolist() \
                           if VISIT_TYPE_COL in df.columns else [0] * len(df)
        self.age_ids     = df[AGE_COL].apply(bucket_age).tolist() \
                           if AGE_COL in df.columns else [0] * len(df)
        self.tokenizer   = tokenizer

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        enc = self.tokenizer(
            self.texts[idx],
            max_length=MAX_LEN,
            truncation=True,
            padding='max_length',
            return_tensors='pt',
        )
        return {
            'input_ids':      enc['input_ids'].squeeze(0),
            'attention_mask': enc['attention_mask'].squeeze(0),
            'spec_id':        torch.tensor(self.spec_ids[idx],  dtype=torch.long),
            'visit_id':       torch.tensor(self.visit_ids[idx], dtype=torch.long),
            'age_id':         torch.tensor(self.age_ids[idx],   dtype=torch.long),
            'labels':         torch.tensor(self.labels[idx],    dtype=torch.float),
        }

# ── Model ──────────────────────────────────────────────────────────────────────
class CPTClassifier(nn.Module):
    """
    PubMedBERT → [CLS] (768)
    Structured: specialty_embed(32) + visit_type_embed(16) + age_embed(16) = 64
    Concat → Linear(832→512) → ReLU → Dropout(0.3) → Linear(512→N_cpt) → Sigmoid
    """
    def __init__(self, model_name: str, num_labels: int,
                 n_specialties: int, n_visit_types: int,
                 dropout: float = 0.3):
        super().__init__()
        self.bert           = AutoModel.from_pretrained(model_name)
        hidden              = self.bert.config.hidden_size   # 768

        self.spec_embed     = nn.Embedding(n_specialties,  SPECIALTY_EMBED_DIM,  padding_idx=0)
        self.visit_embed    = nn.Embedding(n_visit_types,  VISIT_TYPE_EMBED_DIM, padding_idx=0)
        self.age_embed      = nn.Embedding(len(AGE_LABELS), AGE_EMBED_DIM)

        combined_dim        = hidden + STRUCT_DIM   # 768 + 64 = 832
        self.fusion         = nn.Sequential(
            nn.Linear(combined_dim, 512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(512, num_labels),
        )
        self.dropout        = nn.Dropout(dropout)

    def forward(self, input_ids, attention_mask, spec_id, visit_id, age_id):
        out     = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        cls     = self.dropout(out.last_hidden_state[:, 0, :])  # (batch, 768)

        spec_e  = self.spec_embed(spec_id)    # (batch, 32)
        visit_e = self.visit_embed(visit_id)  # (batch, 16)
        age_e   = self.age_embed(age_id)      # (batch, 16)

        combined = torch.cat([cls, spec_e, visit_e, age_e], dim=-1)  # (batch, 832)
        return self.fusion(combined)   # (batch, num_labels) — raw logits

# ── Temperature Scaling ────────────────────────────────────────────────────────
class TemperatureScaler(nn.Module):
    """Post-hoc confidence calibration: scales logits by a learned temperature."""
    def __init__(self):
        super().__init__()
        self.temperature = nn.Parameter(torch.ones(1))

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        return logits / self.temperature

def calibrate_temperature(model, val_loader) -> float:
    """Find the temperature that minimises BCE loss on val set."""
    scaler    = TemperatureScaler().to(DEVICE)
    optimizer = torch.optim.LBFGS([scaler.temperature], lr=0.01, max_iter=50)
    criterion = nn.BCEWithLogitsLoss()

    logits_list, labels_list = [], []
    model.eval()
    with torch.no_grad():
        for batch in val_loader:
            logits = model(
                batch['input_ids'].to(DEVICE),
                batch['attention_mask'].to(DEVICE),
                batch['spec_id'].to(DEVICE),
                batch['visit_id'].to(DEVICE),
                batch['age_id'].to(DEVICE),
            )
            logits_list.append(logits.cpu())
            labels_list.append(batch['labels'])

    all_logits = torch.cat(logits_list).to(DEVICE)
    all_labels = torch.cat(labels_list).to(DEVICE)

    def _eval():
        optimizer.zero_grad()
        scaled = scaler(all_logits)
        loss   = criterion(scaled, all_labels)
        loss.backward()
        return loss

    optimizer.step(_eval)
    T = scaler.temperature.item()
    print(f"  [✓] Calibrated temperature T = {T:.4f}")
    return T

# ── Metrics ────────────────────────────────────────────────────────────────────
def topk_accuracy(logits, labels, k):
    probs    = torch.sigmoid(logits)
    topk_idx = probs.topk(k, dim=-1).indices
    hit = 0
    for i in range(len(labels)):
        true_idx = (labels[i] == 1).nonzero(as_tuple=True)[0]
        if len(set(true_idx.tolist()) & set(topk_idx[i].tolist())) > 0:
            hit += 1
    return hit / len(labels)

def evaluate(model, loader):
    model.eval()
    all_logits, all_labels = [], []
    with torch.no_grad():
        for batch in loader:
            logits = model(
                batch['input_ids'].to(DEVICE),
                batch['attention_mask'].to(DEVICE),
                batch['spec_id'].to(DEVICE),
                batch['visit_id'].to(DEVICE),
                batch['age_id'].to(DEVICE),
            )
            all_logits.append(logits.cpu())
            all_labels.append(batch['labels'])

    all_logits = torch.cat(all_logits)
    all_labels = torch.cat(all_labels)
    preds      = (torch.sigmoid(all_logits) >= THRESHOLD).float()

    micro_f1 = f1_score(all_labels.numpy(), preds.numpy(), average='micro',  zero_division=0)
    macro_f1 = f1_score(all_labels.numpy(), preds.numpy(), average='macro',  zero_division=0)
    top1     = topk_accuracy(all_logits, all_labels, k=1)
    top3     = topk_accuracy(all_logits, all_labels, k=3)
    return micro_f1, macro_f1, top1, top3

# ── Training ───────────────────────────────────────────────────────────────────
def train():
    print("\n[1/6] Loading data")
    train_df = pd.read_csv(TRAIN_CSV)
    val_df   = pd.read_csv(VAL_CSV)

    if INPUT_LABEL_COL not in train_df.columns:
        raise ValueError(
            f"Column '{INPUT_LABEL_COL}' not found. "
            f"Available: {list(train_df.columns)}\n"
            f"Update INPUT_LABEL_COL to match AIHCON's column name."
        )
    if train_df[INPUT_LABEL_COL].iloc[0] in ('[ ]', '[  ]', '[]', ''):
        raise ValueError(
            "cpt_codes column contains placeholder values. "
            "This script requires AIHCON's labeled dataset with real CPT codes."
        )

    vocab                  = build_label_vocab(train_df)
    spec_vocab, visit_vocab = build_feature_vocabs(train_df)
    num_labels             = len(vocab)

    print(f"      Train: {len(train_df):,}  |  Val: {len(val_df):,}  |  CPT codes: {num_labels}")

    print(f"\n[2/6] Loading tokenizer & model")
    tokenizer    = AutoTokenizer.from_pretrained(MODEL_NAME)
    train_ds     = CPTDataset(train_df, tokenizer, vocab, spec_vocab, visit_vocab)
    val_ds       = CPTDataset(val_df,   tokenizer, vocab, spec_vocab, visit_vocab)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=2, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)

    model        = CPTClassifier(MODEL_NAME, num_labels,
                                 len(spec_vocab), len(visit_vocab)).to(DEVICE)
    criterion    = FocalBCELoss(gamma=FOCAL_GAMMA)
    optimizer    = AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    total_steps  = len(train_loader) * EPOCHS
    scheduler    = get_linear_schedule_with_warmup(
        optimizer, int(total_steps * WARMUP_RATIO), total_steps
    )

    print(f"\n[3/6] Training with focal loss (gamma={FOCAL_GAMMA})")
    print(f"      Targets: top-1 >82%, top-3 >92%, macro-F1 >0.82\n")

    best_micro_f1, patience_count = 0.0, 0
    history = []

    for epoch in range(1, EPOCHS + 1):
        model.train()
        train_loss = 0.0

        for step, batch in enumerate(train_loader, 1):
            optimizer.zero_grad()
            logits = model(
                batch['input_ids'].to(DEVICE),
                batch['attention_mask'].to(DEVICE),
                batch['spec_id'].to(DEVICE),
                batch['visit_id'].to(DEVICE),
                batch['age_id'].to(DEVICE),
            )
            loss = criterion(logits, batch['labels'].to(DEVICE))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            train_loss += loss.item()

            if step % 50 == 0:
                print(f"  Epoch {epoch} | Step {step}/{len(train_loader)} | Loss {loss.item():.4f}")

        micro_f1, macro_f1, top1, top3 = evaluate(model, val_loader)
        avg_loss = train_loss / len(train_loader)
        print(f"\n  Epoch {epoch} | loss={avg_loss:.4f} | "
              f"micro-F1={micro_f1:.4f} | macro-F1={macro_f1:.4f} | "
              f"top-1={top1:.4f} | top-3={top3:.4f}\n")

        history.append({'epoch': epoch, 'train_loss': avg_loss, 'micro_f1': micro_f1,
                        'macro_f1': macro_f1, 'top1_acc': top1, 'top3_acc': top3})

        if micro_f1 > best_micro_f1:
            best_micro_f1 = micro_f1
            patience_count = 0
            model.bert.save_pretrained(MODEL_OUT_DIR / 'bert')
            tokenizer.save_pretrained(MODEL_OUT_DIR / 'bert')
            torch.save({
                'fusion':     model.fusion.state_dict(),
                'spec_embed': model.spec_embed.state_dict(),
                'visit_embed':model.visit_embed.state_dict(),
                'age_embed':  model.age_embed.state_dict(),
            }, MODEL_OUT_DIR / 'heads.pt')
            print(f"  [✓] Best model saved (micro-F1={best_micro_f1:.4f})")
        else:
            patience_count += 1
            if patience_count >= PATIENCE:
                print(f"  [!] Early stopping")
                break

    print(f"\n[4/6] Temperature scaling calibration on val set")
    temperature = calibrate_temperature(model, val_loader)

    print(f"\n[5/6] Final evaluation with calibrated temperature")
    micro_f1, macro_f1, top1, top3 = evaluate(model, val_loader)
    print(f"  micro-F1={micro_f1:.4f} | macro-F1={macro_f1:.4f} | "
          f"top-1={top1:.4f} | top-3={top3:.4f}")

    print(f"\n[6/6] Saving artifacts")
    with open(MODEL_OUT_DIR / 'eval_report_cpt.json', 'w') as f:
        json.dump({
            'best_micro_f1': best_micro_f1, 'temperature': temperature,
            'final_macro_f1': macro_f1, 'final_top1': top1, 'final_top3': top3,
            'num_labels': num_labels, 'history': history,
        }, f, indent=2)

    print(f"\n[✓] Done. Saved to {MODEL_OUT_DIR}")
    print(f"    Targets: top-1 >0.82 | top-3 >0.92 | macro-F1 >0.82")


if __name__ == '__main__':
    train()
