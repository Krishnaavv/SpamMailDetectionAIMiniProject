# 🛡️ Agentic Spam & Phishing Email Detection System

An end-to-end spam & phishing email classification, inspection, and explanation platform combining **two complementary ML engines**—a classical 57-feature **UCI Spambase Random Forest** and a **TF-IDF + Calibrated LinearSVC NLP classifier** trained on Enron-Spam + curated university phishing emails—with **exact Saabas tree-path attributions**, **`.eml` header & defanged URL security analysis**, **modern phishing risk scoring**, **Pydantic v2 validation**, an **NVIDIA NIM tool-calling LLM agent**, a **Starlette REST API**, and a **4-tab Streamlit dashboard**.

---

## ✨ Key Highlights

- **Dual-Engine Classification (Classical Tabular + Modern TF-IDF NLP):**
  - **Classical ML (UCI Spambase):** 57 canonical numerical features with `char_freq_(` vs. `char_freq_[` schema resolution, **391 duplicate rows dropped** prior to splitting, `np.log1p` skew correction, and 5-fold stratified `GridSearchCV`.
  - **TF-IDF NLP Classifier (`src/nlp_model.py`):** Word `(1, 2)`-gram TF-IDF pipelines trained on **30,786 deduplicated emails** combining the **Enron-Spam** corpus and **curated university phishing examples** (Stanford, Lehigh, UW), delivering token-level n-gram explanations.
- **Model-Faithful Local Explanations:** Exact **Saabas tree-path decomposition** (`src/predict.py`) for Random Forest / Decision Tree predictions plus per-email TF-IDF n-gram token attributions (`src/nlp_model.py`).
- **`.eml` Security Inspection (`src/email_parser.py`):** Parses RFC-2822 `.eml` uploads and raw text to detect `From` vs. `Reply-To` spoofing, risky attachments (`.exe`, `.js`, `.zip`, etc.), HTML-only payloads, and suspicious links (IP literals, URL shorteners, punycode, `@` obfuscation) with automatic **URL defanging** (`hxxps://...` / `[.]`).
- **Modern Phishing Risk Scoring & Inline Highlighting (`src/modern_signals.py`):** Scores credential/MFA phishing, urgency/coercion, financial/crypto lures, and zero-width Unicode obfuscation into a **Modern Phishing Score** and **Combined Risk Tier** (`Safe`, `Suspicious`, `High Risk`), with XSS-safe inline phrase highlighting.
- **Hardened NVIDIA NIM Tool-Calling Agent (`src/agent.py`):** Uses `classify_email`, `explain_prediction`, and `inspect_email_security` tools inside `<untrusted_email>` prompt-injection delimiters, caches single-pass inference across tool calls, validates JSON outputs with Pydantic v2, and falls back deterministically with surfaced error reasons.
- **Batch Scanner & Human Feedback (`src/batch.py`, `src/feedback.py`):** Bulk-scans `.csv` or multi-`.eml`/`.txt` uploads with risk-tier filtering, CSV/JSON audit downloads, and persistent verdict feedback logging (`data/feedback_log.jsonl`).
- **REST API & CI (`src/api.py`, `Dockerfile`, `.github/workflows/ci.yml`):** Production ASGI REST service backed by **42 Pytest tests**, container packaging, and automated GitHub Actions CI.

---

## 📊 Dataset & Model Performance

### 1. Classical UCI Spambase Benchmark (`data/spambase.csv`)
- **Dataset:** 4,601 raw rows → **391 duplicates dropped** → **4,210 clean rows** (`1,679` spam / `2,531` ham; 80/20 split: `3,368` train / `842` test).

| Model | 5-Fold CV F1 | Accuracy | Spam Precision | Recall | F1 Score | ROC-AUC | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** *(Selected)* | **0.9342** | **0.9406** | **0.9281** | 0.9226 | **0.9254** | **0.9888** | **0.9824** |
| Gradient Boosting | 0.9336 | 0.9394 | 0.9279 | 0.9196 | 0.9238 | 0.9856 | 0.9774 |
| Logistic Regression | 0.9080 | 0.9382 | 0.9277 | 0.9167 | 0.9222 | 0.9764 | 0.9586 |
| K-Nearest Neighbors | 0.8955 | 0.9181 | 0.9108 | 0.8810 | 0.8956 | 0.9723 | 0.9577 |
| Decision Tree | 0.8872 | 0.9062 | 0.8882 | 0.8750 | 0.8816 | 0.9197 | 0.8833 |
| Multinomial Naive Bayes | 0.8500 | 0.8658 | 0.7611 | **0.9673** | 0.8519 | 0.9691 | 0.9484 |
| Gaussian Naive Bayes | 0.8102 | 0.8207 | 0.7024 | 0.9554 | 0.8096 | 0.9398 | 0.8783 |

### 2. TF-IDF NLP Benchmark (`data/modern_email_corpus.csv.gz`)
- **Dataset:** Enron-Spam + curated university phishing examples (`33,991` raw → **3,205 duplicates dropped** → **30,786 clean rows**: `14,714` spam/phishing, `16,072` ham; 80/20 split: `24,628` train / `6,158` test).

| Model | 3-Fold CV F1 | Accuracy | Spam Precision | Recall | F1 Score | ROC-AUC | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **TF-IDF + Calibrated LinearSVC** *(Selected)* | **0.9903** | **0.9929** | **0.9892** | 0.9959 | **0.9925** | **0.9995** | **0.9994** |
| TF-IDF + Logistic Regression | 0.9886 | 0.9911 | 0.9842 | **0.9973** | 0.9907 | 0.9993 | 0.9993 |
| TF-IDF + Complement Naive Bayes | 0.9847 | 0.9880 | 0.9851 | 0.9898 | 0.9875 | 0.9988 | 0.9986 |

*(See `models/nlp_evaluation_results.json` for exact 3-fold CV F1 scores per model.)*

---

## 📁 Project Structure

```text
AI-MINIPROJECT-SPAM_MAIL_DETECTION/
├── .github/workflows/ci.yml      # GitHub Actions CI (compileall + pytest)
├── data/
│   ├── spambase.data             # Raw UCI Spambase data (4,601 rows)
│   ├── spambase.names            # Official UCI attribute documentation
│   ├── spambase.csv              # Clean CSV with canonical 58-column header
│   └── modern_email_corpus.csv.gz # Deduplicated Enron-Spam + curated phishing corpus
├── models/
│   ├── best_spam_model.joblib    # Serialized Spambase Random Forest pipeline
│   ├── evaluation_results.json   # Spambase CV/test metrics, ROC/PR curves, sweeps
│   ├── tfidf_spam_model.joblib   # Serialized TF-IDF + Calibrated LinearSVC pipeline
│   └── nlp_evaluation_results.json # NLP benchmark metrics & ROC/PR curves
├── notebooks/
│   └── eda.ipynb                 # Lab-style EDA, preprocessing & model evaluation
├── paper/                        # IEEE conference paper (.tex, .docx, figures)
├── src/
│   ├── constants.py              # Canonical 57 Spambase feature definitions
│   ├── schemas.py                # Pydantic v2 schemas for ML, NLP, API, batch & agent
│   ├── features.py               # Raw email text -> 57 Spambase feature extractor
│   ├── email_parser.py           # .eml parser, header mismatch & URL defanging
│   ├── modern_signals.py         # Modern phishing risk scorer & safe HTML highlighter
│   ├── preprocessing.py          # Deduplication, log1p(capital runs), StandardScaler
│   ├── train.py                  # Spambase 5-fold CV training & evaluation
│   ├── nlp_model.py              # Enron+phishing corpus builder & TF-IDF NLP training
│   ├── predict.py                # Spambase inference, threshold control & tree-path SHAP
│   ├── agent.py                  # Hardened NVIDIA NIM tool-calling agent + fallback
│   ├── batch.py                  # Bulk email scanner & CSV/JSON audit export
│   ├── feedback.py               # Human-in-the-loop JSONL verdict feedback logger
│   └── api.py                    # Starlette ASGI REST microservice
├── tests/                        # 42 Pytest tests across all modules
├── app.py                        # 4-tab Streamlit web application
├── Dockerfile                    # Container image for Streamlit / API
├── requirements.txt
└── .env.example
```

---

## 🚀 Quickstart

### 1. Create & Activate Virtual Environment
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. (Optional) Configure NVIDIA NIM API Key
The app runs out of the box in **Offline Fallback** mode without an API key. To enable live LLM reasoning via NVIDIA NIM:
```powershell
Copy-Item .env.example .env
# Edit .env and set NVIDIA_API_KEY=nvapi-your-actual-key
```

### 3. Launch the Streamlit Application
```powershell
streamlit run app.py
```

### 4. Run Tests or Retrain Models
```powershell
# Run the full Pytest suite (42 tests)
pytest -v

# Re-train classical Spambase models (7 classifiers)
python -m src.train

# Re-train TF-IDF NLP models (Enron-Spam + curated phishing)
python -m src.nlp_model
```

---

## 🌐 REST API (`src/api.py`)

Start the ASGI microservice with Uvicorn:
```powershell
uvicorn src.api:app --host 0.0.0.0 --port 8000
```

| Endpoint | Method | Request Body | Description |
| :--- | :---: | :--- | :--- |
| `/health` | `GET` | — | Service status + active Spambase & NLP model metrics |
| `/predict` | `POST` | `{"text": "...", "threshold": 0.5}` | Spambase ML prediction, TF-IDF NLP prediction, `.eml`/URL security signals, and modern risk score |
| `/analyze` | `POST` | `{"text": "...", "threshold": 0.5, "nim_model": null}` | Full `/predict` output plus NIM tool-calling agent verdict and second opinion |
| `/batch` | `POST` | `{"emails": [{"id": "1", "text": "..."}], "threshold": 0.5}` | Bulk classification, risk tiers, and aggregated `BatchScanSummary` |

Example request:
```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "Urgent: verify your account within 24 hours at https://bit.ly/verify", "threshold": 0.5}'
```

### Docker Usage
```powershell
docker build -t spam-detection-agent .
docker run -p 8501:8501 spam-detection-agent
# Or launch the REST API container:
docker run -p 8000:8000 spam-detection-agent uvicorn src.api:app --host 0.0.0.0 --port 8000
```

---

## 🖥️ Using the 4-Tab Streamlit Dashboard

1. **🔍 Email Analyzer & AI Agent:** Paste raw text or upload an `.eml` / `.txt` file, tune the sidebar **Spam Threshold** (`0.10`–`0.95`), inspect both **Spambase ML** and **TF-IDF NLP** verdicts, view **Combined Risk Tier** + **Modern Phishing Score**, review **Inline Highlighted Cues** and **Defanged URLs**, inspect tree-path & TF-IDF n-gram contributions, ask follow-up questions, and submit human feedback.
2. **📊 Model Comparison Dashboard:** Compare all 7 Spambase models and 3 TF-IDF NLP models, switch between **ROC** and **Precision-Recall** curves, view confusion matrices, and explore **Decision Threshold Trade-Offs**.
3. **🗂️ Dataset Explorer (EDA):** Inspect deduplication audit metrics, class balance, separating feature means, `log1p` capital-run box plots, and feature correlations.
4. **📦 Batch Scanner & Audit Export:** Upload a `.csv` (selecting text/ID columns) or multiple `.eml` / `.txt` files, filter by risk tier (`Safe`, `Suspicious`, `High Risk`), and download **CSV** or **JSON** audit reports.
