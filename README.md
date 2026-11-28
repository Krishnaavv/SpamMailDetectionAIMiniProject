# 🛡️ Agentic Spam Email Detection System

An end-to-end spam email classification and explanation platform that pairs **classical supervised machine learning** (trained on the UCI Spambase dataset) with a **raw-text 57-feature extractor**, **Pydantic v2 validation**, **Pytest verification**, an **NVIDIA NIM tool-calling LLM agent**, and an interactive **3-tab Streamlit dashboard**.

---

## ✨ Key Highlights

- **Canonical Dataset Hygiene:** Uses the **UCI Spambase** corpus (Hopkins et al., Hewlett-Packard Labs, 1999) with all 57 canonical features (`word_freq_make` through `capital_run_length_total`), fixing the `char_freq_(` vs. `char_freq_[` naming ambiguity and removing **391 duplicate rows** prior to splitting to prevent data leakage.
- **Raw Email → 57 Features Extractor:** Converts arbitrary pasted email text into the exact 57 Spambase numerical ratios (48 word percentages, 6 special-character percentages, and 3 capital-run-length statistics).
- **7-Model Benchmarking & Tuning:** Compares 7 classical classifiers via 5-fold stratified `GridSearchCV` with `np.log1p` skew correction on capital-run features and `StandardScaler` inside leakage-free scikit-learn pipelines, prioritizing **Spam Precision** to minimize false positives on legitimate emails.
- **Strict Engineering Layer:** Validates raw inputs, 57-feature vectors, ML predictions, and structured LLM responses with **Pydantic v2**, backed by **26 Pytest tests**.
- **NVIDIA NIM Tool-Calling Agent:** Connects to NIM-hosted models (default: `meta/llama-3.1-8b-instruct`) with `classify_email` and `explain_prediction` tools to deliver plain-English verdicts, an independent LLM second opinion, and interactive follow-up Q&A—plus a built-in deterministic offline fallback when no API key is configured.
- **Interactive Streamlit Dashboard:** Three dedicated tabs for live email analysis, model benchmarking, and exploratory data analysis.

---

## 📊 Dataset & Model Performance

### Dataset Summary (`data/spambase.csv`)
| Metric | Value |
| :--- | :--- |
| Raw Instances | 4,601 (`1,813` spam / `2,788` ham) |
| Missing Values | 0 |
| Duplicate Rows Dropped | 391 |
| Clean Instances | 4,210 (`1,679` spam — **39.88%** / `2,531` ham — **60.12%**) |
| Stratified Split (80/20) | 3,368 train / 842 test |
| Features | 57 numerical features |

### Stratified Test Set Benchmark (842 Emails)
| Model | 5-Fold CV F1 | Accuracy | Spam Precision | Recall | F1 Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** *(Selected)* | **0.9342** | **0.9406** | **0.9281** | 0.9226 | **0.9254** | **0.9888** |
| Gradient Boosting | 0.9336 | 0.9394 | 0.9279 | 0.9196 | 0.9238 | 0.9856 |
| Logistic Regression | 0.9080 | 0.9382 | 0.9277 | 0.9167 | 0.9222 | 0.9764 |
| K-Nearest Neighbors | 0.8955 | 0.9181 | 0.9108 | 0.8810 | 0.8956 | 0.9723 |
| Decision Tree | 0.8872 | 0.9062 | 0.8882 | 0.8750 | 0.8816 | 0.9197 |
| Multinomial Naive Bayes | 0.8500 | 0.8658 | 0.7611 | **0.9673** | 0.8519 | 0.9691 |
| Gaussian Naive Bayes | 0.8102 | 0.8207 | 0.7024 | 0.9554 | 0.8096 | 0.9398 |

---

## 📁 Project Structure

```text
AI-MINIPROJECT-SPAM_MAIL_DETECTION/
├── data/
│   ├── spambase.data             # Raw UCI Spambase data (4,601 rows)
│   ├── spambase.names            # Official UCI attribute documentation
│   └── spambase.csv              # Clean CSV with canonical 58-column header
├── models/
│   ├── best_spam_model.joblib    # Serialized Random Forest pipeline + metadata
│   └── evaluation_results.json   # CV/test metrics, ROC curves, confusion matrices
├── notebooks/
│   └── eda.ipynb                 # Lab-style EDA, preprocessing & model evaluation
├── src/
│   ├── constants.py              # Canonical 57 feature definitions & display names
│   ├── schemas.py                # Pydantic v2 schemas for inputs, ML & agent outputs
│   ├── features.py               # Raw email text -> 57 Spambase feature extractor
│   ├── preprocessing.py          # Deduplication, log1p(capital runs), StandardScaler
│   ├── train.py                  # 5-fold CV GridSearchCV training & evaluation
│   ├── predict.py                # Inference & per-email local feature contributions
│   └── agent.py                  # NVIDIA NIM tool-calling agent + offline fallback
├── tests/
│   ├── test_features.py          # Feature extractor unit & edge-case tests
│   ├── test_schemas.py           # Pydantic validation & rejection tests
│   ├── test_model_and_predict.py # Inference & F1/precision sanity checks
│   └── test_agent.py             # Tool execution, mocked NIM loop & fallback tests
├── app.py                        # 3-tab Streamlit web application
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
Alternatively, paste your `nvapi-...` key directly into the **NVIDIA API Key** field in the Streamlit sidebar.

### 3. Launch the Streamlit Application
```powershell
streamlit run app.py
```

### 4. Run Tests or Retrain Models
```powershell
# Run the full Pytest suite (26 tests)
pytest -v

# Re-train and benchmark all 7 models from scratch
python -m src.train
```

---

## 🖥️ Using the Application

1. **🔍 Email Analyzer & AI Agent:** Paste any raw email subject and body (or click **Load Sample Spam** / **Load Sample Ham**), click **Analyze Email**, and review the spam probability gauge, top contributing features, plain-English agent verdict, ML vs. LLM second-opinion comparison, and follow-up Q&A chat.
2. **📊 Model Comparison Dashboard:** Compare all 7 tuned models, inspect overlaid ROC curves, explore per-model confusion matrices, and view Random Forest importances alongside Logistic Regression coefficients.
3. **🗂️ Dataset Explorer (EDA):** Inspect dataset deduplication statistics, class balance, top separating features, capital-run-length box plots (`log1p` scale), and feature correlations.
