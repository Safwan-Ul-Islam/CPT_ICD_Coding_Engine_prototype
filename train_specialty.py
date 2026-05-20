"""
train_specialty.py — Phase 2 Prototype
BioBERT fine-tuned for 40-class medical specialty classification
Runs NOW on mtsamples processed output (train.csv / val.csv)

Before running in Colab:
    !pip install -q transformers torch scikit-learn accelerate
"""

# ── Imports ────────────────────────────────────────────────────────────────────
import os, json, pickle
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from transformers import AutoTokenizer, AutoModel, get_linear_schedule_with_warmup
from sklearn.preprocessing import LabelEncoder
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

MODEL_NAME    = 'dmis-lab/biobert-base-cased-v1.2'
MAX_LEN       = 512
BATCH_SIZE    = 16    # safe for T4 16GB with BioBERT
EPOCHS        = 10
LR            = 2e-5
WEIGHT_DECAY  = 0.01
WARMUP_RATIO  = 0.10   # 10% of total steps
PATIENCE      = 2      # early stopping patience (val macro-F1)
SEED          = 42

torch.manual_seed(SEED)
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"[✓] Device: {DEVICE}")

# ── Dataset ────────────────────────────────────────────────────────────────────
class SpecialtyDataset(Dataset):
    def __init__(self, df: pd.DataFrame, tokenizer, label_encoder: LabelEncoder):
        self.texts  = df['clean_text'].fillna('').tolist()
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

# ── Model ──────────────────────────────────────────────────────────────────────
class SpecialtyClassifier(nn.Module):
    def __init__(self, model_name: str, num_classes: int, dropout: float = 0.3):
        super().__init__()
        self.bert       = AutoModel.from_pretrained(model_name)
        self.dropout    = nn.Dropout(dropout)
        self.classifier = nn.Linear(self.bert.config.hidden_size, num_classes)

    def forward(self, input_ids, attention_mask):
        out  = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        cls  = out.last_hidden_state[:, 0, :]   # [CLS] token → (batch, 768)
        cls  = self.dropout(cls)
        return self.classifier(cls)              # (batch, num_classes)

# ── Evaluation ─────────────────────────────────────────────────────────────────
def evaluate(model, loader, criterion, label_encoder):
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

# ── Training Loop ──────────────────────────────────────────────────────────────
def train():
    print("\n[1/5] Loading data")
    train_df = pd.read_csv(TRAIN_CSV)
    val_df   = pd.read_csv(VAL_CSV)
    print(f"      Train: {len(train_df):,}  |  Val: {len(val_df):,}")

    # Fit label encoder on train set
    le = LabelEncoder()
    le.fit(train_df['specialty_label'])
    num_classes = len(le.classes_)
    print(f"      Classes: {num_classes}")

    # Save encoder alongside model
    with open(MODEL_OUT_DIR / 'label_encoder.pkl', 'wb') as f:
        pickle.dump(le, f)

    print(f"\n[2/5] Loading tokenizer & model ({MODEL_NAME})")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    train_ds = SpecialtyDataset(train_df, tokenizer, le)
    val_ds   = SpecialtyDataset(val_df,   tokenizer, le)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=2, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)

    model = SpecialtyClassifier(MODEL_NAME, num_classes).to(DEVICE)

    criterion = nn.CrossEntropyLoss()
    optimizer = AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    total_steps  = len(train_loader) * EPOCHS
    warmup_steps = int(total_steps * WARMUP_RATIO)
    scheduler    = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    print(f"      Total steps: {total_steps}  |  Warmup: {warmup_steps}")

    best_f1, patience_count = 0.0, 0
    history = []

    print(f"\n[3/5] Training for up to {EPOCHS} epochs (early stop patience={PATIENCE})\n")

    for epoch in range(1, EPOCHS + 1):
        model.train()
        train_loss = 0.0

        for step, batch in enumerate(train_loader, 1):
            input_ids      = batch['input_ids'].to(DEVICE)
            attention_mask = batch['attention_mask'].to(DEVICE)
            labels         = batch['label'].to(DEVICE)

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

        avg_train_loss = train_loss / len(train_loader)
        val_loss, val_acc, val_f1, _, _ = evaluate(model, val_loader, criterion, le)

        print(f"\n  Epoch {epoch} Summary:")
        print(f"    Train loss : {avg_train_loss:.4f}")
        print(f"    Val loss   : {val_loss:.4f}")
        print(f"    Val acc    : {val_acc:.4f}")
        print(f"    Val F1     : {val_f1:.4f}  {'← best' if val_f1 > best_f1 else ''}\n")

        history.append({
            'epoch': epoch, 'train_loss': avg_train_loss,
            'val_loss': val_loss, 'val_acc': val_acc, 'val_f1': val_f1
        })

        if val_f1 > best_f1:
            best_f1 = val_f1
            patience_count = 0
            # Save best model
            model.bert.save_pretrained(MODEL_OUT_DIR / 'bert')
            tokenizer.save_pretrained(MODEL_OUT_DIR / 'bert')
            torch.save(model.classifier.state_dict(), MODEL_OUT_DIR / 'classifier_head.pt')
            print(f"  [✓] Best model saved (val macro-F1 = {best_f1:.4f})")
        else:
            patience_count += 1
            if patience_count >= PATIENCE:
                print(f"  [!] Early stopping — no improvement for {PATIENCE} epochs")
                break

    print(f"\n[4/5] Full evaluation on val set with best model")
    # Reload best model for final eval
    model.bert = AutoModel.from_pretrained(MODEL_OUT_DIR / 'bert').to(DEVICE)
    model.classifier.load_state_dict(torch.load(MODEL_OUT_DIR / 'classifier_head.pt'))

    _, val_acc, val_f1, all_labels, all_preds = evaluate(model, val_loader, criterion, le)
    report = classification_report(
        all_labels, all_preds,
        labels=list(range(len(le.classes_))),
        target_names=le.classes_,
        zero_division=0,
        output_dict=True
    )

    print(f"  Val accuracy  : {val_acc:.4f}")
    print(f"  Val macro-F1  : {val_f1:.4f}")
    print(f"\n  Per-class F1 (bottom 10 — hardest specialties):")
    class_f1 = {cls: report[cls]['f1-score'] for cls in le.classes_ if cls in report}
    for cls, f1 in sorted(class_f1.items(), key=lambda x: x[1])[:10]:
        print(f"    {cls:<35} F1={f1:.3f}")

    print(f"\n[5/5] Saving training artifacts")
    eval_out = {
        'best_val_macro_f1': best_f1,
        'best_val_accuracy': val_acc,
        'num_classes': num_classes,
        'class_names': le.classes_.tolist(),
        'history': history,
        'per_class_f1': class_f1,
    }
    with open(MODEL_OUT_DIR / 'eval_report.json', 'w') as f:
        json.dump(eval_out, f, indent=2)

    print(f"\n[✓] Done. Model saved to: {MODEL_OUT_DIR}")
    print(f"    best val macro-F1 = {best_f1:.4f}")
    print(f"\n    To load the model later:")
    print(f"    >>> tokenizer = AutoTokenizer.from_pretrained('{MODEL_OUT_DIR}/bert')")
    print(f"    >>> bert      = AutoModel.from_pretrained('{MODEL_OUT_DIR}/bert')")


if __name__ == '__main__':
    train()
