# HIREGUARD — AI-Based Fake Job and Internship Detection System

![Python](https://img.shields.io/badge/Python-3.10%2B-1D4ED8)
![Flask](https://img.shields.io/badge/Backend-Flask-0EA5E9)
![Scikit-Learn](https://img.shields.io/badge/ML-Scikit--Learn-2563EB)
![Database](https://img.shields.io/badge/Database-SQLite%20%7C%20MySQL-1E40AF)

## Project Overview

**HireGuard** is a full-stack web application and Machine Learning system designed to identify fraudulent job advertisements and fake internships. Built for B.Tech academic submission and live demonstration, it combines Natural Language Processing (NLTK), TF-IDF feature engineering, supervised Machine Learning classification (Logistic Regression & Random Forest), and explainable recruitment-scam indicator checks.

---

## Problem Statement

With the rapid growth of online job portals and social recruitment channels, students and job seekers increasingly encounter fraudulent job and internship postings. These scams often lure candidates with unrealistic salaries, immediate joining without interviews, or work-from-home promises in order to extract upfront registration/training fees or sensitive personal/banking details. Manual verification is slow and error-prone, creating a clear need for an automated, explainable screening tool.

---

## Objectives

1. Preprocess and normalize real-world job posting text using **NLTK** (cleaning, tokenization, stopword removal, lemmatization).
2. Convert job advertisements into numerical feature vectors using **TF-IDF Vectorizer**.
3. Train, evaluate, and compare **Logistic Regression** and **Random Forest** classifiers on the Kaggle Fake Job Postings dataset using Accuracy, Precision, Recall, F1-score, and Confusion Matrix.
4. Surface human-readable **suspicious indicators** (e.g., upfront fee requests, WhatsApp/Telegram recruitment, free webmail domains, missing company websites) alongside prediction confidence and a clear verification disclaimer.
5. Persist every analysis in **SQLite** (default) with an architecture compatible with **MySQL**, and present live analytics on an interactive dashboard.

---

## Technology Stack

| Layer | Technologies |
| :--- | :--- |
| **Programming Language** | Python |
| **Frontend** | HTML5, CSS3, Vanilla JavaScript |
| **Backend** | Flask (Modular Application Factory + REST API) |
| **Machine Learning & NLP** | Scikit-learn, NLTK, Pandas, NumPy, TF-IDF Vectorizer, Logistic Regression, Random Forest, Joblib |
| **Database** | SQLite (default) with MySQL-compatible schema and PyMySQL support |
| **Testing & Tooling** | Pytest, Jupyter Notebook / Google Colab, VS Code, Git & GitHub |
| **Dataset** | Fake Job Postings Dataset (Kaggle / EMSCAD) |

---

## System Workflow

1. **Input Submission:** The user submits job title, company name, location, salary, company website, employment type, and job description via the Web UI (`/detect`) or JSON API (`/api/analyze`).
2. **Validation & Sanitization:** Inputs are validated server-side and client-side for required length and safe URL schemes (`http`/`https`).
3. **NLP Preprocessing:** HTML tags/entities are stripped, URLs/emails are normalized, stopwords are filtered via NLTK, and tokens are lemmatized.
4. **ML Prediction & Heuristic Indicators:** The persisted TF-IDF vectorizer and best trained classifier score fraud probability, while `indicator_analyzer.py` extracts explainable scam red flags and trust signals.
5. **Persistence & Visualization:** Results are stored in SQLite/MySQL (`job_analyses` table), rendered on the Results page (`/result/<id>`), and aggregated on the Dashboard (`/dashboard`).

---

## Project Structure

```text
HireGuard/
├── app.py                          # Flask application factory, web routes, REST API, error handlers
├── config.py                       # Environment-driven configuration (SQLite / MySQL, model paths)
├── train_model.py                  # End-to-end ML training, evaluation, comparison, and artifact export
├── requirements.txt                # Python dependencies
├── .env.example                    # Example environment configuration
├── .gitignore                      # Excludes venv, .env, .db, raw CSV datasets, and cache files
├── README.md                       # Project documentation
├── database/
│   ├── __init__.py
│   └── db.py                       # Unified SQLite & MySQL DatabaseManager with auto-schema creation
├── utils/
│   ├── __init__.py
│   ├── text_preprocessing.py       # NLTK text cleaning, tokenization, stopword removal, lemmatization
│   ├── indicator_analyzer.py       # Explainable suspicious indicator and trust signal extractor
│   ├── predictor.py                # Model/vectorizer loader, prediction engine, transparent Demo Mode
│   └── validators.py               # Input sanitization and field validation
├── models/
│   ├── .gitkeep
│   └── model_metrics.json          # Actual recorded training & evaluation metrics (generated on train)
├── dataset/
│   └── README.md                   # Dataset download and placement instructions
├── notebooks/
│   └── HireGuard_ML_Pipeline.ipynb # Jupyter / Colab notebook for EDA and model training
├── templates/
│   ├── base.html
│   ├── index.html                  # Home page
│   ├── detect.html                 # Job & internship submission form
│   ├── result.html                 # Classification verdict, confidence, indicators & disclaimer
│   ├── dashboard.html              # Analytics stats, model benchmark, and recent history
│   ├── about.html                  # Project overview, objectives, stack, and methodology
│   └── error.html                  # Clean 404 / 500 error page
├── static/
│   ├── css/style.css               # Professional blue & white responsive theme
│   ├── js/main.js                  # Mobile nav toggle, demo preset autofill, client validation
│   └── images/hireguard-logo.svg   # Brand logo icon
└── tests/
    ├── __init__.py
    └── test_app.py                 # Pytest suite for routes, ML/demo prediction, DB, and API
```

---

## Dataset Setup Instructions

Large CSV datasets are excluded from Git via `.gitignore`. To train the Machine Learning models locally:

1. Download `fake_job_postings.csv` from Kaggle:  
   https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction
2. Place the file at:
   ```text
   dataset/fake_job_postings.csv
   ```
3. *(Optional)* If you do not place the dataset yet, HireGuard runs in a clearly labeled **Demo Mode** using transparent heuristic checks without fabricating ML accuracy scores.

---

## Installation & Localhost Execution (VS Code)

Open the `HireGuard` folder in VS Code and run the following commands in the integrated terminal:

### 1. Create and Activate a Virtual Environment

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure Environment Variables (Optional)

Copy `.env.example` to `.env` if you want to customize settings or switch `DB_ENGINE=mysql`:

```powershell
Copy-Item .env.example .env
```

### 4. Train the Machine Learning Models

*(Requires `dataset/fake_job_postings.csv`)*

```bash
python train_model.py
```

This preprocesses the dataset with NLTK, trains both **Logistic Regression** and **Random Forest**, compares their metrics, selects the best model, and saves `models/best_model.joblib`, `models/tfidf_vectorizer.joblib`, and `models/model_metrics.json`.

### 5. Run the Flask Application

```bash
python app.py
```

Open your browser and visit:

- **Application URL:** `http://127.0.0.1:5000`

### 6. Run Automated Tests

```bash
pytest -v
```

---

## Machine Learning Methodology

- **Dataset:** Real or Fake? Fake Job Posting Prediction (17,880 rows, highly imbalanced toward genuine listings).
- **Text Preprocessing:** Missing values filled with empty strings; title, company profile, location, salary, employment type, description, requirements, and benefits merged; HTML/URLs/emails normalized; stopwords removed and words lemmatized via NLTK.
- **Vectorization:** `TfidfVectorizer(max_features=15000, ngram_range=(1, 2), min_df=2, sublinear_tf=True)`.
- **Class Imbalance Handling:** Both `LogisticRegression(class_weight="balanced")` and `RandomForestClassifier(class_weight="balanced_subsample")` weight minority fraudulent examples during training.
- **Evaluation Metrics:** Accuracy, Precision, Recall, F1-score (Fraudulent class), and Confusion Matrix on a stratified 80/20 train/test split (14,304 train / 3,576 test postings). Model selection prioritizes F1-score on the fraudulent class.

### Measured Evaluation Results (`fake_job_postings.csv`, 17,880 rows)

| Model | Accuracy | Precision (Fraud) | Recall (Fraud) | F1-Score (Fraud) | Confusion Matrix (TN / FP / FN / TP) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression (Selected)** | **98.80%** | **85.33%** | **90.75%** | **87.96%** | `3376 / 27 / 16 / 157` |
| Random Forest | 97.93% | 88.98% | 65.32% | 75.33% | `3389 / 14 / 60 / 113` |

---

## Screenshots

*(Add screenshots from your local demonstration here before final submission)*

- Home Page (`/`): Hero overview, workflow steps, and live activity summary.
- Job Detection Page (`/detect`): Structured submission form with validation and demo presets.
- Detection Results Page (`/result/<id>`): Verdict badge, confidence bar, suspicious indicators, and disclaimer.
- Dashboard (`/dashboard`): Aggregate counts, model benchmark table, and analysis history.

---

## Future Scope

- Company domain age / WHOIS and SSL verification checks for submitted company websites.
- Multilingual job posting support and transformer-based embeddings (e.g., DistilBERT) for richer semantic detection.
- Browser extension to flag suspicious listings directly on live job boards.
- Role-based admin review queue and user feedback loop for continuous retraining.

---

## Disclaimer

HireGuard predictions are automated decision-support outputs generated by Machine Learning and heuristic analysis. They may occasionally produce false positives or false negatives and **must not replace independent verification** of an employer's official careers site and hiring process.
