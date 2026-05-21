"""
test_model.py — Interactive specialty prediction
Run in Colab after train_specialty.py completes.

    !python test_model.py
"""

import pickle, torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModel
from pathlib import Path

try:
    from google.colab import drive
    drive.mount('/content/drive')
except ImportError:
    pass

MODEL_DIR = Path('/content/drive/MyDrive/CPT_ICD_Engine/models/specialty_model')
DEVICE    = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Load
print("Loading model...")
tokenizer  = AutoTokenizer.from_pretrained(MODEL_DIR / 'bert')
bert       = AutoModel.from_pretrained(MODEL_DIR / 'bert').to(DEVICE)
with open(MODEL_DIR / 'label_encoder.pkl', 'rb') as f:
    le = pickle.load(f)
classifier = nn.Sequential(
    nn.Linear(bert.config.hidden_size, 256),
    nn.ReLU(),
    nn.Dropout(0.4),
    nn.Linear(256, len(le.classes_)),
).to(DEVICE)
classifier.load_state_dict(torch.load(MODEL_DIR / 'classifier_head.pt', map_location=DEVICE))
bert.eval()
classifier.eval()
print(f"Ready. ({len(le.classes_)} specialties)\n")

def predict(note: str):
    enc = tokenizer(note, max_length=512, truncation=True, padding='max_length', return_tensors='pt')
    with torch.no_grad():
        cls    = bert(input_ids=enc['input_ids'].to(DEVICE),
                      attention_mask=enc['attention_mask'].to(DEVICE)).last_hidden_state[:, 0, :]
        probs  = torch.softmax(classifier(cls), dim=-1)[0].cpu()
    top_probs, top_idx = probs.topk(3)
    for i, (p, idx) in enumerate(zip(top_probs, top_idx), 1):
        print(f"  {i}. {le.inverse_transform([idx.item()])[0]:<35} {p.item()*100:.1f}%")

print("Type a clinical note and press Enter. Type 'quit' to exit.\n")
while True:
    note = input("Note: ").strip()
    if note.lower() in ('quit', 'exit', 'q', ''):
        break
    print("Prediction:")
    predict(note)
    print()
