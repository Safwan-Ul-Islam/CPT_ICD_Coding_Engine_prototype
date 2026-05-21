"""
train_specialty.py — Phase 2 Prototype (v6)
Bio_ClinicalBERT fine-tuned for 40-class medical specialty classification

Changes from v5:
  - Augment: rare-but-learnable classes (3–20 raw samples) upsampled to 50
             via sentence shuffle + random word deletion
  - Merge: truly hopeless classes (<3 raw samples) collapsed to 'other_rare'

Before running in Colab:
    !pip install -q transformers torch scikit-learn accelerate
"""

import os, json, pickle, re, random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from transformers import AutoTokenizer, AutoModel, get_linear_schedule_with_warmup
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import accuracy_score, f1_score, classification_report
from pathlib import Path

# ── Google Drive Mount ─────────────────────────────────────────────────────────
try:
    from google.colab import drive
    drive.mount('/content/drive')
    print("[✓] Google Drive mounted")
except ImportError:
    print("[INFO] Not in Colab — skipping Drive mount")

# ── Config ─────────────────────────────────────────────────────────────────────
GDRIVE_BASE   = '/content/drive/MyDrive/CPT_ICD_Engine'
TRAIN_CSV     = f'{GDRIVE_BASE}/processed/train.csv'
VAL_CSV       = f'{GDRIVE_BASE}/processed/val.csv'
MODEL_OUT_DIR = Path(f'{GDRIVE_BASE}/models/specialty_model')
MODEL_OUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_NAME      = 'emilyalsentzer/Bio_ClinicalBERT'  # MIMIC-III trained — closer to MTSamples
MAX_LEN         = 512
BATCH_SIZE      = 16
EPOCHS          = 15
LR_HEAD         = 1e-3   # LR while BERT is frozen (head-only phase)
LR_FULL         = 3e-5   # raised from 2e-5
WEIGHT_DECAY    = 0.01
WARMUP_RATIO    = 0.10
FREEZE_EPOCHS   = 4      # head still improving at epoch 4 — don't cut short
PATIENCE        = 4      # raised: weighted loss causes val F1 to fluctuate more
LABEL_SMOOTHING = 0.1    # prevents overconfidence on surgery/radiology
DROPOUT         = 0.4    # raised from 0.3 — was overfitting on frequent classes
MIN_RAW_SAMPLES   = 3    # classes with <3 raw train rows → merged to 'other_rare'
AUGMENT_TARGET    = 100  # bring every learnable class up to this many train rows
SEED            = 42

torch.manual_seed(SEED)
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"[✓] Device: {DEVICE}")

# ── Dataset ────────────────────────────────────────────────────────────────────
class SpecialtyDataset(Dataset):
    def __init__(self, df: pd.DataFrame, tokenizer, label_encoder: LabelEncoder):
        # Priority order: keywords → assessment → plan → full text
        # assessment+plan are the most diagnostically specific sections and
        # must appear within the first 512 tokens even when notes are long
        keywords   = df['keywords'].fillna('').str.strip()
        assessment = df['assessment'].fillna('').str.strip()
        plan       = df['plan'].fillna('').str.strip()
        clean_text = df['clean_text'].fillna('').str.strip()
        self.texts  = (keywords + ' . ' + assessment + ' . ' + plan + ' . ' + clean_text).tolist()
        self.labels = label_encoder.transform(df['specialty_label'].tolist())
        self.tokenizer = tokenizer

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
            'label':          torch.tensor(self.labels[idx], dtype=torch.long),
        }

# ── Model — deeper head ────────────────────────────────────────────────────────
class SpecialtyClassifier(nn.Module):
    def __init__(self, model_name: str, num_classes: int, dropout: float = DROPOUT):
        super().__init__()
        self.bert = AutoModel.from_pretrained(model_name)
        hidden    = self.bert.config.hidden_size   # 768

        self.classifier = nn.Sequential(
            nn.Linear(hidden, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, input_ids, attention_mask):
        out = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        cls = out.last_hidden_state[:, 0, :]   # [CLS] token (batch, 768)
        return self.classifier(cls)

    def freeze_bert(self):
        for param in self.bert.parameters():
            param.requires_grad = False

    def unfreeze_bert(self):
        for param in self.bert.parameters():
            param.requires_grad = True

# ── Class weights (sklearn balanced) ──────────────────────────────────────────
def compute_class_weights(train_df: pd.DataFrame, le: LabelEncoder) -> torch.Tensor:
    # Formula: n_samples / (n_classes * count_per_class)
    # More principled than custom sqrt; handles zeros gracefully
    labels  = le.transform(train_df['specialty_label'].tolist())
    weights = compute_class_weight(
        class_weight='balanced',
        classes=np.arange(len(le.classes_)),
        y=labels,
    )
    return torch.tensor(weights, dtype=torch.float)

# ── Evaluation ─────────────────────────────────────────────────────────────────
def evaluate(model, loader, criterion):
    model.eval()
    all_preds, all_labels, total_loss = [], [], 0.0

    with torch.no_grad():
        for batch in loader:
            input_ids      = batch['input_ids'].to(DEVICE)
            attention_mask = batch['attention_mask'].to(DEVICE)
            labels         = batch['label'].to(DEVICE)

            logits = model(input_ids, attention_mask)
            loss   = criterion(logits, labels)
            total_loss += loss.item()

            preds = logits.argmax(dim=-1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.cpu().numpy())

    acc      = accuracy_score(all_labels, all_preds)
    macro_f1 = f1_score(all_labels, all_preds, average='macro', zero_division=0)
    avg_loss = total_loss / len(loader)
    return avg_loss, acc, macro_f1, all_labels, all_preds

# ── Text Augmentation ─────────────────────────────────────────────────────────
def _augment(text: str, seed: int) -> str:
    """Sentence shuffle + random word deletion for rare-class augmentation."""
    if not text or not text.strip():
        return text
    rng = random.Random(seed)
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    if len(sentences) > 2:
        rng.shuffle(sentences)
    words = ' '.join(sentences).split()
    words = [w for w in words if rng.random() > 0.15]
    return ' '.join(words) if words else text

# ── Training ───────────────────────────────────────────────────────────────────
def train():
    print("\n[1/5] Loading data")
    train_df = pd.read_csv(TRAIN_CSV)
    val_df   = pd.read_csv(VAL_CSV)
    print(f"      Train: {len(train_df):,}  |  Val: {len(val_df):,}")

    # Step 1 — Merge hopeless classes (fewer than MIN_RAW_SAMPLES raw train rows)
    raw_counts  = train_df['specialty_label'].value_counts()
    rare_labels = set(raw_counts[raw_counts < MIN_RAW_SAMPLES].index)
    if rare_labels:
        print(f"      Merging {len(rare_labels)} hopeless classes → 'other_rare': {sorted(rare_labels)}")
        train_df['specialty_label'] = train_df['specialty_label'].apply(
            lambda x: 'other_rare' if x in rare_labels else x
        )
        val_df['specialty_label'] = val_df['specialty_label'].apply(
            lambda x: 'other_rare' if x in rare_labels else x
        )

    # Step 2 — Augment every class below AUGMENT_TARGET up to AUGMENT_TARGET rows
    aug_rows = []
    for label, group in train_df.groupby('specialty_label'):
        n = len(group)
        if n < AUGMENT_TARGET:
            needed = AUGMENT_TARGET - n
            print(f"        augmenting '{label}': {n} → {AUGMENT_TARGET}")
            for i in range(needed):
                row = group.iloc[i % n].copy()
                row['clean_text'] = _augment(str(row.get('clean_text', '')), seed=SEED + i)
                row['assessment'] = _augment(str(row.get('assessment', '')), seed=SEED + i + 1)
                row['plan']       = _augment(str(row.get('plan', '')),       seed=SEED + i + 2)
                aug_rows.append(row)
    if aug_rows:
        train_df = pd.concat([train_df, pd.DataFrame(aug_rows)], ignore_index=True).sample(
            frac=1, random_state=SEED).reset_index(drop=True)
        print(f"      After augmentation: {len(train_df):,} rows")

    le = LabelEncoder()
    le.fit(train_df['specialty_label'])
    num_classes = len(le.classes_)
    print(f"      Classes: {num_classes}")

    with open(MODEL_OUT_DIR / 'label_encoder.pkl', 'wb') as f:
        pickle.dump(le, f)

    print(f"\n[2/5] Loading tokenizer & model ({MODEL_NAME})")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    train_ds  = SpecialtyDataset(train_df, tokenizer, le)
    val_ds    = SpecialtyDataset(val_df,   tokenizer, le)

    # WeightedRandomSampler: rare specialties appear proportionally in every batch
    class_weights_cpu = compute_class_weights(train_df, le)
    sample_weights    = class_weights_cpu[torch.tensor(train_ds.labels)]
    sampler           = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True,
    )
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, sampler=sampler,  num_workers=2, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)

    model = SpecialtyClassifier(MODEL_NAME, num_classes).to(DEVICE)

    # Weighted loss + label smoothing (reuse weights already computed for sampler)
    class_weights = class_weights_cpu.to(DEVICE)
    criterion     = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=LABEL_SMOOTHING)
    print(f"      Class weight range: {class_weights.min():.3f} – {class_weights.max():.3f}  (sklearn balanced)")

    # ── Phase 1: freeze BERT, train head only ──────────────────────────────────
    print(f"\n[3/5] Phase 1 — freeze BERT, train head only ({FREEZE_EPOCHS} epochs)")
    model.freeze_bert()
    optimizer = AdamW(filter(lambda p: p.requires_grad, model.parameters()),
                      lr=LR_HEAD, weight_decay=WEIGHT_DECAY)
    plateau_scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=0.5,
                                          patience=1)

    best_f1, patience_count = 0.0, 0
    history = []

    for epoch in range(1, FREEZE_EPOCHS + 1):
        model.train()
        train_loss = 0.0
        for step, batch in enumerate(train_loader, 1):
            optimizer.zero_grad()
            logits = model(batch['input_ids'].to(DEVICE), batch['attention_mask'].to(DEVICE))
            loss   = criterion(logits, batch['label'].to(DEVICE))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_loss += loss.item()
            if step % 50 == 0:
                print(f"  [frozen] Epoch {epoch} | Step {step}/{len(train_loader)} | Loss {loss.item():.4f}")

        avg_loss = train_loss / len(train_loader)
        val_loss, val_acc, val_f1, _, _ = evaluate(model, val_loader, criterion)
        plateau_scheduler.step(val_f1)

        print(f"\n  [frozen] Epoch {epoch} | train_loss={avg_loss:.4f} | "
              f"val_acc={val_acc:.4f} | val_F1={val_f1:.4f}\n")
        history.append({'epoch': epoch, 'phase': 'frozen', 'train_loss': avg_loss,
                        'val_acc': val_acc, 'val_f1': val_f1})

        if val_f1 > best_f1:
            best_f1 = val_f1

    # ── Phase 2: unfreeze BERT, full fine-tune ─────────────────────────────────
    print(f"\n  Phase 2 — unfreeze BERT, full fine-tune (up to {EPOCHS - FREEZE_EPOCHS} more epochs)")
    model.unfreeze_bert()
    optimizer    = AdamW(model.parameters(), lr=LR_FULL, weight_decay=WEIGHT_DECAY)
    remaining    = EPOCHS - FREEZE_EPOCHS
    total_steps  = len(train_loader) * remaining
    warmup_steps = int(total_steps * WARMUP_RATIO)
    warmup_sched = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    plateau_scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=0.5,
                                           patience=2)
    patience_count = 0

    for epoch in range(FREEZE_EPOCHS + 1, EPOCHS + 1):
        model.train()
        train_loss = 0.0
        for step, batch in enumerate(train_loader, 1):
            optimizer.zero_grad()
            logits = model(batch['input_ids'].to(DEVICE), batch['attention_mask'].to(DEVICE))
            loss   = criterion(logits, batch['label'].to(DEVICE))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            warmup_sched.step()
            train_loss += loss.item()
            if step % 50 == 0:
                print(f"  Epoch {epoch} | Step {step}/{len(train_loader)} | Loss {loss.item():.4f}")

        avg_loss = train_loss / len(train_loader)
        val_loss, val_acc, val_f1, _, _ = evaluate(model, val_loader, criterion)
        plateau_scheduler.step(val_f1)

        is_best = val_f1 > best_f1
        print(f"\n  Epoch {epoch} | train_loss={avg_loss:.4f} | "
              f"val_acc={val_acc:.4f} | val_F1={val_f1:.4f}"
              f"{'  ← best' if is_best else ''}\n")
        history.append({'epoch': epoch, 'phase': 'unfrozen', 'train_loss': avg_loss,
                        'val_acc': val_acc, 'val_f1': val_f1})

        if is_best:
            best_f1 = val_f1
            patience_count = 0
            model.bert.save_pretrained(MODEL_OUT_DIR / 'bert')
            tokenizer.save_pretrained(MODEL_OUT_DIR / 'bert')
            torch.save(model.classifier.state_dict(), MODEL_OUT_DIR / 'classifier_head.pt')
            print(f"  [✓] Best model saved (val macro-F1 = {best_f1:.4f})")
        else:
            patience_count += 1
            if patience_count >= PATIENCE:
                print(f"  [!] Early stopping — no improvement for {PATIENCE} epochs")
                break

    # ── Final eval ─────────────────────────────────────────────────────────────
    print(f"\n[4/5] Final evaluation on val set with best model")
    model.bert = AutoModel.from_pretrained(MODEL_OUT_DIR / 'bert').to(DEVICE)
    model.classifier.load_state_dict(torch.load(MODEL_OUT_DIR / 'classifier_head.pt',
                                                  map_location=DEVICE))

    _, val_acc, val_f1, all_labels, all_preds = evaluate(model, val_loader, criterion)
    report = classification_report(
        all_labels, all_preds,
        labels=list(range(len(le.classes_))),
        target_names=le.classes_,
        zero_division=0,
        output_dict=True,
    )
    class_f1 = {cls: report[cls]['f1-score'] for cls in le.classes_ if cls in report}

    print(f"  Val accuracy  : {val_acc:.4f}")
    print(f"  Val macro-F1  : {val_f1:.4f}")
    print(f"\n  Per-class F1 — bottom 10 (hardest):")
    for cls, f1 in sorted(class_f1.items(), key=lambda x: x[1])[:10]:
        print(f"    {cls:<35} F1={f1:.3f}")
    print(f"\n  Per-class F1 — top 10 (easiest):")
    for cls, f1 in sorted(class_f1.items(), key=lambda x: x[1], reverse=True)[:10]:
        print(f"    {cls:<35} F1={f1:.3f}")

    print(f"\n[5/5] Saving artifacts")
    with open(MODEL_OUT_DIR / 'eval_report.json', 'w') as f:
        json.dump({
            'best_val_macro_f1': best_f1,
            'best_val_accuracy': val_acc,
            'num_classes': num_classes,
            'class_names': le.classes_.tolist(),
            'history': history,
            'per_class_f1': class_f1,
        }, f, indent=2)

    print(f"\n[✓] Done. Model at: {MODEL_OUT_DIR}")
    print(f"    best val macro-F1 = {best_f1:.4f}")


if __name__ == '__main__':
    train()
