# 🗒️ Project Notes & Quick-Run Cheat Sheet

**Project:** Agentic Spam & Phishing Email Detection System  
**Location:** `AI-MINIPROJECT-SPAM_MAIL_DETECTION`  
**Core Idea:** Pair **deterministic ML + TF-IDF NLP classifiers** (fast, calibrated, mathematically explainable) with an **NVIDIA NIM tool-calling LLM agent** (plain-English reasoning, independent second opinion, and follow-up Q&A) plus **`.eml` email security checks**.

---

## ⚡ Quick Commands (How to Run Everything)

### 1. First-Time Setup (Windows PowerShell)
```powershell
# Create & activate Python 3.12 virtual environment
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install all dependencies
pip install -r requirements.txt
```

### 2. (Optional) Enable Live NVIDIA NIM LLM Mode
Without an API key, the app automatically runs in **Offline Fallback** mode (rule-based second opinion). To enable live Llama 3.1 tool-calling:
```powershell
Copy-Item .env.example .env
# Open .env and replace nvapi-your-key-here with your real NVIDIA_API_KEY
```
*(Or paste the `nvapi-...` key directly in the Streamlit sidebar.)*

### 3. Run the 4-Tab Streamlit Web App
```powershell
.\.venv\Scripts\Activate.ps1
streamlit run app.py
```
Opens at `http://localhost:8501`.

### 4. Run the REST API Microservice
```powershell
.\.venv\Scripts\Activate.ps1
uvicorn src.api:app --host 0.0.0.0 --port 8000
```
Test it in another terminal:
```powershell
curl http://127.0.0.1:8000/health
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d "{\"text\":\"Urgent: verify your account at https://bit.ly/verify\",\"threshold\":0.5}"
```

### 5. Run the Test Suite (42 Pytest Tests)
```powershell
.\.venv\Scripts\Activate.ps1
pytest -v
```

### 6. Retrain Models from Scratch (Only Needed If Code/Data Changes)
```powershell
# Retrain 7 classical Spambase models -> models/best_spam_model.joblib + evaluation_results.json
python -m src.train

# Retrain 3 TF-IDF NLP models -> models/tfidf_spam_model.joblib + nlp_evaluation_results.json
python -m src.nlp_model
```

### 7. Run with Docker
```powershell
docker build -t spam-detection-agent .

# Streamlit UI (port 8501)
docker run -p 8501:8501 spam-detection-agent

# REST API (port 8000)
docker run -p 8000:8000 spam-detection-agent uvicorn src.api:app --host 0.0.0.0 --port 8000
```

---

## 🧠 Architecture & How One Email Flows Through the System

```text
Raw Email / .eml Upload
   │
   ├─► 1. Email Parser (src/email_parser.py)
   │      • Extracts Subject, From, Reply-To, body text, attachments
   │      • Checks From vs Reply-To mismatch & risky file extensions
   │      • Extracts & defangs URLs (https:// -> hxxps://, . -> [.])
   │
   ├─► 2. Engine A: Classical Spambase ML (src/features.py + src/predict.py)
   │      • Converts text -> exact 57 UCI Spambase numerical features
   │      • Runs Random Forest pipeline (log1p on capital runs)
   │      • Computes exact Saabas tree-path feature contributions
   │
   ├─► 3. Engine B: TF-IDF NLP Model (src/nlp_model.py)
   │      • Word (1, 2)-gram TF-IDF + Calibrated LinearSVC
   │      • Trained on 30,786 Enron-Spam + university phishing emails
   │      • Extracts top contributing n-gram tokens for that email
   │
   ├─► 4. Modern Phishing Risk Layer (src/modern_signals.py)
   │      • Checks credential/MFA lures, urgency, crypto/gift cards, zero-width chars
   │      • Combines ML/NLP probabilities + security flags -> Safe / Suspicious / High Risk
   │      • Renders XSS-safe inline highlighted email preview
   │
   └─► 5. NVIDIA NIM Agent (src/agent.py)
          • Wraps email in <untrusted_email>...</untrusted_email> (anti-prompt-injection)
          • Calls tools: classify_email, explain_prediction, inspect_email_security
          • Anchors ML probability from verified tool output (prevents hallucination)
          • Emits Pydantic-validated JSON verdict + second opinion + follow-up Q&A
```

---

## 📁 File-by-File Memory Map (`src/` and Key Folders)

| File / Folder | What It Does |
| :--- | :--- |
| [app.py](file:///c:/Users/JV/Documents/AI-MINIPROJECT-SPAM_MAIL_DETECTION/app.py) | 4-tab Streamlit UI: Analyzer & Agent, Model Comparison, EDA Explorer, Batch Scanner & Audit Export. |
| [src/constants.py](file:///c:/Users/JV/Documents/AI-MINIPROJECT-SPAM_MAIL_DETECTION/src/constants.py) | Canonical 57 UCI Spambase column names (`word_freq_*`, `char_freq_*`, `capital_run_length_*`) & display names. |
| [src/schemas.py](file:///c:/Users/JV/Documents/AI-MINIPROJECT-SPAM_MAIL_DETECTION/src/schemas.py) | Pydantic v2 validation contracts for inputs, 57 features, predictions, NLP tokens, `.eml` security, batch, API, and agent outputs. |
| [src/features.py](file:///c:/Users/JV/Documents/AI-MINIPROJECT-SPAM_MAIL_DETECTION/src/features.py) | Converts arbitrary raw email text into the 57 Spambase numerical percentages & capital-run stats. |
| [src/preprocessing.py](file:///c:/Users/JV/Documents/AI-MINIPROJECT-SPAM_MAIL_DETECTION/src/preprocessing.py) | Deduplicates `spambase.csv` (drops 391 duplicates), builds `log1p` + `StandardScaler` `ColumnTransformer`. |
| [src/train.py](file:///c:/Users/JV/Documents/AI-MINIPROJECT-SPAM_MAIL_DETECTION/src/train.py) | Benchmarks 7 classical models via 5-fold `GridSearchCV`; saves best model, ROC/PR curves, and threshold sweeps. |
| [src/predict.py](file:///c:/Users/JV/Documents/AI-MINIPROJECT-SPAM_MAIL_DETECTION/src/predict.py) | Loads `best_spam_model.joblib`, supports custom probability threshold, and computes exact Saabas tree-path contributions. |
| [src/nlp_model.py](file:///c:/Users/JV/Documents/AI-MINIPROJECT-SPAM_MAIL_DETECTION/src/nlp_model.py) | Builds `modern_email_corpus.csv.gz` (Enron-Spam + curated phishing), trains 3 TF-IDF models, runs `predict_email_nlp()`. |
| [src/email_parser.py](file:///c:/Users/JV/Documents/AI-MINIPROJECT-SPAM_MAIL_DETECTION/src/email_parser.py) | Parses `.eml` files & raw text, checks `From` vs `Reply-To` spoofing, risky attachments, and defangs suspicious URLs. |
| [src/modern_signals.py](file:///c:/Users/JV/Documents/AI-MINIPROJECT-SPAM_MAIL_DETECTION/src/modern_signals.py) | Computes modern phishing heuristic score, `Combined Risk Tier`, and HTML-escaped inline phrase highlighting. |
| [src/agent.py](file:///c:/Users/JV/Documents/AI-MINIPROJECT-SPAM_MAIL_DETECTION/src/agent.py) | NVIDIA NIM tool-calling loop (`classify_email`, `explain_prediction`, `inspect_email_security`), prompt-injection wrapping, and offline fallback. |
| [src/batch.py](file:///c:/Users/JV/Documents/AI-MINIPROJECT-SPAM_MAIL_DETECTION/src/batch.py) | Bulk email scanner for CSV and multi-file `.eml`/`.txt` uploads with CSV/JSON audit export. |
| [src/feedback.py](file:///c:/Users/JV/Documents/AI-MINIPROJECT-SPAM_MAIL_DETECTION/src/feedback.py) | Logs user verdict feedback (`confirm`, `false_positive`, `false_negative`) to `data/feedback_log.jsonl`. |
| [src/api.py](file:///c:/Users/JV/Documents/AI-MINIPROJECT-SPAM_MAIL_DETECTION/src/api.py) | Starlette ASGI REST API (`/health`, `/predict`, `/analyze`, `/batch`). |
| [tests/](file:///c:/Users/JV/Documents/AI-MINIPROJECT-SPAM_MAIL_DETECTION/tests/) | 42 Pytest unit & integration tests covering all modules. |
| [notebooks/eda.ipynb](file:///c:/Users/JV/Documents/AI-MINIPROJECT-SPAM_MAIL_DETECTION/notebooks/eda.ipynb) | Lab-style EDA, preprocessing, and model evaluation notebook. |
| [paper/](file:///c:/Users/JV/Documents/AI-MINIPROJECT-SPAM_MAIL_DETECTION/paper/) | IEEE conference paper (`main.tex`, `IEEE_Spam_Detection_Report.docx`) and high-DPI figures. |

---

## 🎯 Key Facts & Design Decisions to Remember

1. **Why two datasets & two ML models?**
   - **UCI Spambase (`data/spambase.csv`)** is the classic 1999 HP Labs tabular benchmark (`4,601` raw → `4,210` clean rows after dropping `391` duplicates). Good for structured feature engineering, but its 57 tokens (`george`, `hp`, `650`, `1999`) are from 1999.
   - **Enron-Spam + Curated University Phishing (`data/modern_email_corpus.csv.gz`)** adds `30,786` deduplicated real emails (`3,205` duplicates dropped) so the **TF-IDF + Calibrated LinearSVC** model handles modern phishing and diverse vocabulary.
2. **Headline Benchmark Numbers (Test Set):**
   - **Classical Spambase (Random Forest):** `Accuracy = 94.06%`, `Spam Precision = 92.81%`, `Recall = 92.26%`, `F1 = 0.9254`, `ROC-AUC = 0.9888`, `PR-AUC = 0.9824`.
   - **TF-IDF NLP (Calibrated LinearSVC):** `Accuracy = 99.29%`, `Spam Precision = 98.92%`, `Recall = 99.59%`, `F1 = 0.9925`, `ROC-AUC = 0.9995`, `PR-AUC = 0.9994`.
3. **Why Spam Precision matters:** False positives (flagging a real email as spam) cost users more than a missed spam email—that's why the sidebar includes a **Spam Threshold** slider (`0.10`–`0.95`) and Tab 2 plots **Precision-Recall curves** and **Threshold Trade-offs**.
4. **Why we fixed `char_freq_(` vs `char_freq_[`:** Informal copies of Spambase often misname `char_freq_(` and `char_freq_[`; `src/constants.py` and `src/schemas.py` enforce the exact official `spambase.names` 57-feature spec.
5. **Why `np.log1p` is applied inside `Pipeline`:** `capital_run_length_*` columns are heavily right-skewed; applying `log1p` + `StandardScaler` inside `ColumnTransformer` prevents data leakage across CV folds.
6. **How prompt injection is prevented:** Untrusted email text is wrapped in `<untrusted_email>...</untrusted_email>` tags, and ML ground-truth fields (`ml_label`, `ml_spam_probability`) are overwritten from the verified ML tool output before returning `AgentAnalysisResponse`.
7. **Where `.eml` safety comes from:** Detected URLs are always **defanged** (`hxxps://domain[.]com/path`) and inline cue highlighting escapes HTML (`html.escape`) before rendering `<mark>` tags.

---

## 🛠️ Troubleshooting Quick Fixes

- **`Trained model not found`:** Run `python -m src.train` (and `python -m src.nlp_model` for the TF-IDF model). Note: `app.py` also auto-trains Spambase if `models/best_spam_model.joblib` is missing.
- **NIM Live Mode falls back to Rule-Based:** Check `.env` has a valid `NVIDIA_API_KEY=nvapi-...`; the UI displays a warning banner with the exact `fallback_reason` if the API fails or hits a rate limit.
- **Port already in use:** Run `streamlit run app.py --server.port 8502` or `uvicorn src.api:app --port 8001`.
