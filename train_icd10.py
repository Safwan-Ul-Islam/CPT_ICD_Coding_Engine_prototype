"""
train_icd10.py — Phase 2: ICD-10 Multi-Label Classifier
BioBERT fine-tuned for multi-label ICD-10 code prediction

REQUIRES: AIHCON's labeled dataset with 'icd10_codes' column
          (list of ICD-10 codes per note, e.g. ["E11.9", "I10"])

Before running in Colab:
    !pip install -q transformers torch scikit-learn accelerate

─────────────────────────────────────────────────────────────
HOW TO ADAPT WHEN AIHCON DATA ARRIVES:
  1. Set INPUT_LABEL_COL to the actual column name in their CSV
  2. Set N_ICD10_CODES to the number of unique codes in the dataset
  3. Run build_label_vocab() to generate icd10_vocab.json
  4. Run train()
─────────────────────────────────────────────────────────────
"""

import os, json, ast, pickle
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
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
MODEL_OUT_DIR    = Path(f'{GDRIVE_BASE}/models/icd10_model')
MODEL_OUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_NAME       = 'dmis-lab/biobert-base-cased-v1.2'
INPUT_LABEL_COL  = 'icd10_codes'   # ← update if AIHCON uses a different column name
MAX_LEN          = 512
STRIDE           = 256             # sliding window stride for notes > 512 tokens
BATCH_SIZE       = 16
EPOCHS           = 5
LR               = 2e-5
WEIGHT_DECAY     = 0.01
WARMUP_RATIO     = 0.10
PATIENCE         = 2
THRESHOLD        = 0.5             # sigmoid threshold for positive label
SEED             = 42

torch.manual_seed(SEED)
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"[✓] Device: {DEVICE}")

# ── Vocabulary Builder ─────────────────────────────────────────────────────────
def build_label_vocab(train_df: pd.DataFrame) -> dict:
    """Collect all unique ICD-10 codes from the training set and assign indices."""
    all_codes = set()
    for raw in train_df[INPUT_LABEL_COL].dropna():
        codes = ast.literal_eval(raw) if isinstance(raw, str) else raw
        all_codes.update(codes)
    vocab = {code: idx for idx, code in enumerate(sorted(all_codes))}
    with open(MODEL_OUT_DIR / 'icd10_vocab.json', 'w') as f:
        json.dump(vocab, f, indent=2)
    print(f"[✓] ICD-10 vocab size: {len(vocab)}")
    return vocab

def encode_labels(raw_codes, vocab: dict) -> np.ndarray:
    """Convert list of ICD-10 codes to a multi-hot binary vector."""
    vec = np.zeros(len(vocab), dtype=np.float32)
    codes = ast.literal_eval(raw_codes) if isinstance(raw_codes, str) else raw_codes
    for code in codes:
        if code in vocab:
            vec[vocab[code]] = 1.0
    return vec

# ── Dataset ────────────────────────────────────────────────────────────────────
class ICD10Dataset(Dataset):
    def __init__(self, df: pd.DataFrame, tokenizer, vocab: dict):
        self.texts     = df['clean_text'].fillna('').tolist()
        self.labels    = [encode_labels(row, vocab) for row in df[INPUT_LABEL_COL]]
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        enc = self.tokenizer(
            self.texts[idx],
            max_length=MAX_LEN,
            truncation=True,       # long notes are truncated here;
            padding='max_length',  # sliding window handled in model forward()
            return_tensors='pt',
        )
        return {
            'input_ids':      enc['input_ids'].squeeze(0),
            'attention_mask': enc['attention_mask'].squeeze(0),
            'labels':         torch.tensor(self.labels[idx], dtype=torch.float),
        }

# ── Model ──────────────────────────────────────────────────────────────────────
class ICD10Classifier(nn.Module):
    """
    BioBERT → [CLS] → Dropout → Linear → Sigmoid (multi-label)

    Sliding window: for notes > 512 tokens, split into overlapping windows,
    compute a [CLS] embedding per window, then mean-pool across windows.
    This is applied during inference; training uses simple truncation for speed.
    """
    def __init__(self, model_name: str, num_labels: int, dropout: float = 0.3):
        super().__init__()
        self.bert       = AutoModel.from_pretrained(model_name)
        self.dropout    = nn.Dropout(dropout)
        self.classifier = nn.Linear(self.bert.config.hidden_size, num_labels)

    def forward(self, input_ids, attention_mask):
        out  = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        cls  = out.last_hidden_state[:, 0, :]   # (batch, 768)
        cls  = self.dropout(cls)
        return self.classifier(cls)             # (batch, num_labels) — raw logits

    @torch.no_grad()
    def encode_with_sliding_window(self, text: str, tokenizer) -> torch.Tensor:
        """
        Sliding window encoding for a single long note at inference time.
        Returns mean-pooled [CLS] embedding: (1, hidden_size)
        """
        tokens   = tokenizer(text, add_special_tokens=False, return_tensors='pt')
        ids      = tokens['input_ids'][0]
        cls_id   = tokenizer.cls_token_id
        sep_id   = tokenizer.sep_token_id
        win_size = MAX_LEN - 2   # space for [CLS] and [SEP]

        cls_embeds = []
        for start in range(0, len(ids), STRIDE):
            chunk    = ids[start:start + win_size]
            chunk_ids = torch.cat([torch.tensor([cls_id]), chunk, torch.tensor([sep_id])])
            pad_len  = MAX_LEN - len(chunk_ids)
            chunk_ids = torch.cat([chunk_ids, torch.zeros(pad_len, dtype=torch.long)])
            attn      = torch.cat([torch.ones(MAX_LEN - pad_len), torch.zeros(pad_len)])

            out = self.bert(
                input_ids=chunk_ids.unsqueeze(0).to(DEVICE),
                attention_mask=attn.unsqueeze(0).to(DEVICE),
            )
            cls_embeds.append(out.last_hidden_state[:, 0, :])
            if start + win_size >= len(ids):
                break

        pooled = torch.stack(cls_embeds).mean(0)   # (1, 768)
        return self.classifier(self.dropout(pooled))

# ── Metrics ────────────────────────────────────────────────────────────────────
def topk_accuracy(logits: torch.Tensor, labels: torch.Tensor, k: int) -> float:
    """Fraction of samples where at least one of the true codes is in the top-k predictions."""
    probs     = torch.sigmoid(logits)
    topk_idx  = probs.topk(k, dim=-1).indices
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
            )
            all_logits.append(logits.cpu())
            all_labels.append(batch['labels'])

    all_logits = torch.cat(all_logits)
    all_labels = torch.cat(all_labels)
    preds      = (torch.sigmoid(all_logits) >= THRESHOLD).float()

    micro_f1 = f1_score(all_labels.numpy(), preds.numpy(), average='micro',  zero_division=0)
    macro_f1 = f1_score(all_labels.numpy(), preds.numpy(), average='macro',  zero_division=0)
    top1_acc = topk_accuracy(all_logits, all_labels, k=1)
    top3_acc = topk_accuracy(all_logits, all_labels, k=3)
    return micro_f1, macro_f1, top1_acc, top3_acc

# ── Training ───────────────────────────────────────────────────────────────────
def train():
    print("\n[1/5] Loading data")
    train_df = pd.read_csv(TRAIN_CSV)
    val_df   = pd.read_csv(VAL_CSV)

    # Verify label column exists
    if INPUT_LABEL_COL not in train_df.columns:
        raise ValueError(
            f"Column '{INPUT_LABEL_COL}' not found. "
            f"Available columns: {list(train_df.columns)}\n"
            f"Update INPUT_LABEL_COL in config to match AIHCON's column name."
        )
    if train_df[INPUT_LABEL_COL].iloc[0] in ('[ ]', '[  ]', '[]', ''):
        raise ValueError(
            "icd10_codes column contains placeholder values. "
            "This script requires AIHCON's labeled dataset with real ICD-10 codes."
        )

    vocab      = build_label_vocab(train_df)
    num_labels = len(vocab)
    print(f"      Train: {len(train_df):,}  |  Val: {len(val_df):,}  |  Labels: {num_labels}")

    print(f"\n[2/5] Computing class weights for BCEWithLogitsLoss")
    label_matrix = np.stack([encode_labels(row, vocab) for row in train_df[INPUT_LABEL_COL]])
    pos_freq     = label_matrix.mean(axis=0).clip(1e-5)
    pos_weight   = torch.tensor((1 - pos_freq) / pos_freq, dtype=torch.float).to(DEVICE)
    criterion    = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    print(f"\n[3/5] Loading tokenizer & model")
    tokenizer   = AutoTokenizer.from_pretrained(MODEL_NAME)
    train_ds    = ICD10Dataset(train_df, tokenizer, vocab)
    val_ds      = ICD10Dataset(val_df,   tokenizer, vocab)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=2, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)

    model        = ICD10Classifier(MODEL_NAME, num_labels).to(DEVICE)
    optimizer    = AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    total_steps  = len(train_loader) * EPOCHS
    warmup_steps = int(total_steps * WARMUP_RATIO)
    scheduler    = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    print(f"\n[4/5] Training — targets: top-1 >88%, top-3 >96%\n")
    best_micro_f1, patience_count = 0.0, 0
    history = []

    for epoch in range(1, EPOCHS + 1):
        model.train()
        train_loss = 0.0

        for step, batch in enumerate(train_loader, 1):
            input_ids      = batch['input_ids'].to(DEVICE)
            attention_mask = batch['attention_mask'].to(DEVICE)
            labels         = batch['labels'].to(DEVICE)

            optimizer.zero_grad()
            logits = model(input_ids, attention_mask)
            loss   = criterion(logits, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            train_loss += loss.item()

            if step % 50 == 0:
                print(f"  Epoch {epoch} | Step {step}/{len(train_loader)} | Loss {loss.item():.4f}")

        micro_f1, macro_f1, top1, top3 = evaluate(model, val_loader)
        avg_loss = train_loss / len(train_loader)

        print(f"\n  Epoch {epoch} | train_loss={avg_loss:.4f} | "
              f"micro-F1={micro_f1:.4f} | macro-F1={macro_f1:.4f} | "
              f"top-1={top1:.4f} | top-3={top3:.4f}")

        history.append({'epoch': epoch, 'train_loss': avg_loss, 'micro_f1': micro_f1,
                        'macro_f1': macro_f1, 'top1_acc': top1, 'top3_acc': top3})

        if micro_f1 > best_micro_f1:
            best_micro_f1 = micro_f1
            patience_count = 0
            model.bert.save_pretrained(MODEL_OUT_DIR / 'bert')
            tokenizer.save_pretrained(MODEL_OUT_DIR / 'bert')
            torch.save(model.classifier.state_dict(), MODEL_OUT_DIR / 'classifier_head.pt')
            print(f"  [✓] Best model saved (micro-F1={best_micro_f1:.4f})")
        else:
            patience_count += 1
            if patience_count >= PATIENCE:
                print(f"  [!] Early stopping")
                break

    print(f"\n[5/5] Saving eval report")
    with open(MODEL_OUT_DIR / 'eval_report_icd10.json', 'w') as f:
        json.dump({'best_micro_f1': best_micro_f1, 'history': history,
                   'num_labels': num_labels, 'threshold': THRESHOLD}, f, indent=2)

    print(f"\n[✓] Done. Saved to {MODEL_OUT_DIR}")
    print(f"    Targets: top-1 >0.88 | top-3 >0.96 | micro-F1 >0.82")


if __name__ == '__main__':
    train()
