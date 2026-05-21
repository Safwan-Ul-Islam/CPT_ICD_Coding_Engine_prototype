"""
app.py — ClinCode Specialty Classifier Web App
FastAPI backend + inline HTML frontend

Run in Colab:
    !pip install -q fastapi uvicorn pyngrok nest-asyncio
    !python app.py

Or run the cell below in a Colab notebook:
    ──────────────────────────────────────────────────────────
    !pip install -q fastapi uvicorn pyngrok nest-asyncio

    import nest_asyncio, uvicorn, threading
    from pyngrok import ngrok

    nest_asyncio.apply()
    ngrok.set_auth_token("YOUR_NGROK_TOKEN")   # free at ngrok.com
    public_url = ngrok.connect(8000)
    print("Open this URL:", public_url)

    threading.Thread(target=uvicorn.run,
                     kwargs={"app": "app:app", "host": "0.0.0.0", "port": 8000},
                     daemon=True).start()
    ──────────────────────────────────────────────────────────
"""

import pickle, torch
import torch.nn as nn
from pathlib import Path
from transformers import AutoTokenizer, AutoModel
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

# ── Google Drive mount ─────────────────────────────────────────────────────────
try:
    from google.colab import drive
    drive.mount('/content/drive')
    print("[✓] Google Drive mounted")
except ImportError:
    pass  # not in Colab

# ── Model config ───────────────────────────────────────────────────────────────
MODEL_DIR = Path('/content/drive/MyDrive/models/specialty_model')
DEVICE    = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
MAX_LEN   = 512

# ── Load model at startup ──────────────────────────────────────────────────────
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
print(f"Model ready — {len(le.classes_)} specialties | Device: {DEVICE}")

# ── Inference ──────────────────────────────────────────────────────────────────
def run_predict(note: str):
    enc = tokenizer(
        note,
        max_length=MAX_LEN,
        truncation=True,
        padding='max_length',
        return_tensors='pt',
    )
    with torch.no_grad():
        cls   = bert(input_ids=enc['input_ids'].to(DEVICE),
                     attention_mask=enc['attention_mask'].to(DEVICE)).last_hidden_state[:, 0, :]
        probs = torch.softmax(classifier(cls), dim=-1)[0].cpu()

    top_probs, top_idx = probs.topk(5)
    return [
        {
            'specialty':   le.inverse_transform([idx.item()])[0],
            'confidence':  round(p.item() * 100, 1),
        }
        for p, idx in zip(top_probs, top_idx)
    ]

# ── FastAPI app ────────────────────────────────────────────────────────────────
app = FastAPI(title='ClinCode Specialty Classifier')

class NoteRequest(BaseModel):
    note: str

@app.post('/predict')
async def predict(req: NoteRequest):
    if not req.note.strip():
        raise HTTPException(status_code=400, detail='Note is empty.')
    predictions = run_predict(req.note.strip())
    return {'predictions': predictions}

# ── Frontend ───────────────────────────────────────────────────────────────────
HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1.0"/>
  <title>ClinCode — Specialty Classifier</title>
  <style>
    * { box-sizing: border-box; margin: 0; padding: 0; }

    body {
      font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
      background: #f0f4f8;
      min-height: 100vh;
    }

    header {
      background: linear-gradient(135deg, #0d2b6e 0%, #1a4da8 100%);
      color: white;
      padding: 24px 32px;
      display: flex;
      align-items: center;
      gap: 14px;
      box-shadow: 0 2px 12px rgba(0,0,0,0.2);
    }
    header svg { flex-shrink: 0; }
    header h1 { font-size: 1.6rem; font-weight: 700; letter-spacing: -0.3px; }
    header p  { font-size: 0.85rem; opacity: 0.75; margin-top: 2px; }

    main {
      max-width: 860px;
      margin: 36px auto;
      padding: 0 20px;
      display: grid;
      gap: 24px;
    }

    .card {
      background: white;
      border-radius: 12px;
      padding: 28px;
      box-shadow: 0 1px 4px rgba(0,0,0,0.08), 0 4px 16px rgba(0,0,0,0.05);
    }

    .card h2 {
      font-size: 0.85rem;
      font-weight: 600;
      text-transform: uppercase;
      letter-spacing: 0.8px;
      color: #64748b;
      margin-bottom: 14px;
    }

    textarea {
      width: 100%;
      min-height: 200px;
      border: 1.5px solid #e2e8f0;
      border-radius: 8px;
      padding: 14px;
      font-size: 0.95rem;
      line-height: 1.6;
      color: #1e293b;
      resize: vertical;
      transition: border-color 0.2s;
      font-family: inherit;
    }
    textarea:focus { outline: none; border-color: #1a4da8; }
    textarea::placeholder { color: #94a3b8; }

    .actions {
      display: flex;
      gap: 10px;
      margin-top: 14px;
      align-items: center;
    }

    button#predictBtn {
      background: #1a4da8;
      color: white;
      border: none;
      padding: 11px 28px;
      border-radius: 8px;
      font-size: 0.95rem;
      font-weight: 600;
      cursor: pointer;
      transition: background 0.2s, transform 0.1s;
      display: flex;
      align-items: center;
      gap: 8px;
    }
    button#predictBtn:hover { background: #163f8a; }
    button#predictBtn:active { transform: scale(0.98); }
    button#predictBtn:disabled { background: #94a3b8; cursor: not-allowed; }

    button#clearBtn {
      background: none;
      border: 1.5px solid #e2e8f0;
      color: #64748b;
      padding: 11px 18px;
      border-radius: 8px;
      font-size: 0.9rem;
      cursor: pointer;
      transition: border-color 0.2s, color 0.2s;
    }
    button#clearBtn:hover { border-color: #94a3b8; color: #1e293b; }

    #charCount { font-size: 0.8rem; color: #94a3b8; margin-left: auto; }

    /* Spinner */
    .spinner {
      width: 18px; height: 18px;
      border: 2.5px solid rgba(255,255,255,0.4);
      border-top-color: white;
      border-radius: 50%;
      animation: spin 0.7s linear infinite;
      display: none;
    }
    @keyframes spin { to { transform: rotate(360deg); } }

    /* Results */
    #resultsCard { display: none; }

    .top-result {
      display: flex;
      align-items: center;
      gap: 14px;
      padding: 18px;
      background: #f0f7ff;
      border: 1.5px solid #bfdbfe;
      border-radius: 10px;
      margin-bottom: 20px;
    }
    .top-result .icon {
      width: 44px; height: 44px;
      background: #1a4da8;
      border-radius: 50%;
      display: flex;
      align-items: center;
      justify-content: center;
      flex-shrink: 0;
    }
    .top-result .label { font-size: 0.75rem; color: #64748b; text-transform: uppercase; letter-spacing: 0.6px; }
    .top-result .name  { font-size: 1.2rem; font-weight: 700; color: #0d2b6e; margin-top: 2px; }
    .top-result .conf  { margin-left: auto; text-align: right; }
    .top-result .conf .pct { font-size: 1.6rem; font-weight: 800; color: #1a4da8; }
    .top-result .conf .sub { font-size: 0.75rem; color: #64748b; }

    .other-list { display: grid; gap: 10px; }

    .pred-row { display: flex; flex-direction: column; gap: 4px; }
    .pred-row .meta { display: flex; justify-content: space-between; align-items: center; }
    .pred-row .spec { font-size: 0.9rem; font-weight: 500; color: #334155; }
    .pred-row .pct  { font-size: 0.85rem; font-weight: 600; }

    .bar-bg {
      height: 8px;
      background: #f1f5f9;
      border-radius: 4px;
      overflow: hidden;
    }
    .bar-fill {
      height: 100%;
      border-radius: 4px;
      transition: width 0.6s ease;
    }

    .conf-high   { color: #16a34a; }
    .conf-medium { color: #d97706; }
    .conf-low    { color: #dc2626; }
    .bar-high    { background: #16a34a; }
    .bar-medium  { background: #d97706; }
    .bar-low     { background: #dc2626; }

    .badge {
      display: inline-block;
      font-size: 0.7rem;
      font-weight: 600;
      padding: 2px 8px;
      border-radius: 999px;
      margin-left: 8px;
    }
    .badge-high   { background: #dcfce7; color: #15803d; }
    .badge-medium { background: #fef3c7; color: #b45309; }
    .badge-low    { background: #fee2e2; color: #b91c1c; }

    .error-box {
      padding: 14px 18px;
      background: #fef2f2;
      border: 1.5px solid #fecaca;
      border-radius: 8px;
      color: #dc2626;
      font-size: 0.9rem;
      display: none;
    }

    .hint {
      font-size: 0.8rem;
      color: #94a3b8;
      margin-top: 10px;
      line-height: 1.5;
    }

    footer {
      text-align: center;
      padding: 24px;
      font-size: 0.78rem;
      color: #94a3b8;
    }
  </style>
</head>
<body>

<header>
  <svg width="36" height="36" viewBox="0 0 36 36" fill="none">
    <rect width="36" height="36" rx="8" fill="white" fill-opacity="0.15"/>
    <path d="M18 8v20M8 18h20" stroke="white" stroke-width="3" stroke-linecap="round"/>
    <circle cx="18" cy="18" r="5" stroke="white" stroke-width="2.5" fill="none"/>
  </svg>
  <div>
    <h1>ClinCode</h1>
    <p>Medical Specialty Classifier — Bio_ClinicalBERT v6 · 34 specialties · 90.3% accuracy</p>
  </div>
</header>

<main>

  <div class="card">
    <h2>Clinical Note Input</h2>
    <textarea id="noteInput"
      placeholder="Paste a clinical note here...&#10;&#10;Example: Patient is a 62-year-old male with acute chest pain radiating to the left arm. ECG shows ST elevation. Assessment: Inferior STEMI. Plan: emergent cardiac catheterization, aspirin 325mg, heparin drip."></textarea>

    <div class="actions">
      <button id="predictBtn" onclick="predict()">
        <svg width="16" height="16" viewBox="0 0 16 16" fill="none">
          <path d="M3 8h10M9 4l4 4-4 4" stroke="white" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>
        </svg>
        Predict Specialty
        <div class="spinner" id="spinner"></div>
      </button>
      <button id="clearBtn" onclick="clearAll()">Clear</button>
      <span id="charCount">0 chars</span>
    </div>
    <p class="hint">Top-5 specialties will be shown with confidence scores. Confidence &gt;85% = strong prediction · 60–85% = reasonable · &lt;60% = ambiguous note.</p>
  </div>

  <div class="error-box" id="errorBox"></div>

  <div class="card" id="resultsCard">
    <h2>Prediction Results</h2>

    <div class="top-result" id="topResult">
      <div class="icon">
        <svg width="22" height="22" viewBox="0 0 22 22" fill="none">
          <path d="M11 3v16M3 11h16" stroke="white" stroke-width="2.2" stroke-linecap="round"/>
        </svg>
      </div>
      <div>
        <div class="label">Top Prediction</div>
        <div class="name" id="topName">—</div>
      </div>
      <div class="conf">
        <div class="pct" id="topPct">—</div>
        <div class="sub">confidence</div>
      </div>
    </div>

    <div class="other-list" id="otherList"></div>
  </div>

</main>

<footer>ClinCode · Phase 2 Prototype · AIHCON Inc.</footer>

<script>
  const noteInput = document.getElementById('noteInput');
  const charCount = document.getElementById('charCount');

  noteInput.addEventListener('input', () => {
    charCount.textContent = noteInput.value.length.toLocaleString() + ' chars';
  });

  function confClass(pct) {
    if (pct >= 85) return 'high';
    if (pct >= 60) return 'medium';
    return 'low';
  }

  function badgeLabel(pct) {
    if (pct >= 85) return 'Strong';
    if (pct >= 60) return 'Moderate';
    return 'Uncertain';
  }

  function formatSpecialty(s) {
    return s.replace(/_/g, ' ').replace(/\b\w/g, c => c.toUpperCase());
  }

  async function predict() {
    const note = noteInput.value.trim();
    if (!note) { showError('Please paste a clinical note first.'); return; }

    const btn     = document.getElementById('predictBtn');
    const spinner = document.getElementById('spinner');
    const results = document.getElementById('resultsCard');
    const errBox  = document.getElementById('errorBox');

    btn.disabled     = true;
    spinner.style.display = 'block';
    results.style.display = 'none';
    errBox.style.display  = 'none';

    try {
      const res = await fetch('/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ note }),
      });
      if (!res.ok) {
        const err = await res.json();
        throw new Error(err.detail || 'Server error');
      }
      const data = await res.json();
      showResults(data.predictions);
    } catch (e) {
      showError(e.message);
    } finally {
      btn.disabled = false;
      spinner.style.display = 'none';
    }
  }

  function showResults(preds) {
    const top = preds[0];
    const cls = confClass(top.confidence);

    document.getElementById('topName').textContent = formatSpecialty(top.specialty);
    const topPct = document.getElementById('topPct');
    topPct.textContent = top.confidence + '%';
    topPct.className   = 'pct conf-' + cls;

    const topResult = document.getElementById('topResult');
    topResult.style.borderColor = cls === 'high' ? '#86efac' : cls === 'medium' ? '#fcd34d' : '#fca5a5';
    topResult.style.background  = cls === 'high' ? '#f0fdf4' : cls === 'medium' ? '#fffbeb' : '#fef2f2';

    const list = document.getElementById('otherList');
    list.innerHTML = '';
    preds.slice(1).forEach(p => {
      const c = confClass(p.confidence);
      list.innerHTML += `
        <div class="pred-row">
          <div class="meta">
            <span class="spec">
              ${formatSpecialty(p.specialty)}
              <span class="badge badge-${c}">${badgeLabel(p.confidence)}</span>
            </span>
            <span class="pct conf-${c}">${p.confidence}%</span>
          </div>
          <div class="bar-bg">
            <div class="bar-fill bar-${c}" style="width:${p.confidence}%"></div>
          </div>
        </div>`;
    });

    document.getElementById('resultsCard').style.display = 'block';
    document.getElementById('resultsCard').scrollIntoView({ behavior: 'smooth', block: 'nearest' });
  }

  function showError(msg) {
    const box = document.getElementById('errorBox');
    box.textContent = '⚠ ' + msg;
    box.style.display = 'block';
  }

  function clearAll() {
    noteInput.value = '';
    charCount.textContent = '0 chars';
    document.getElementById('resultsCard').style.display = 'none';
    document.getElementById('errorBox').style.display  = 'none';
    noteInput.focus();
  }

  // Allow Ctrl+Enter to predict
  noteInput.addEventListener('keydown', e => {
    if (e.ctrlKey && e.key === 'Enter') predict();
  });
</script>
</body>
</html>
"""

@app.get('/', response_class=HTMLResponse)
async def index():
    return HTML


if __name__ == '__main__':
    import uvicorn
    uvicorn.run(app, host='0.0.0.0', port=8000)
