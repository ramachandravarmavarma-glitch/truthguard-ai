# TruthGuard AI

**Intelligent News Analysis – Data‑Driven Decisions**

## Overview

TruthGuard AI is a premium‑looking web application that demonstrates **supervised learning** concepts (MLP neural network) for fake‑news detection. It includes a full ML pipeline, a SQLite database, a Flask backend, and a futuristic dark UI built with Tailwind CSS and Chart.js.

## Features

- Text input for headlines/articles → real/fake prediction
- Prediction confidence and probability breakdown
- Dashboard with key statistics, charts and recent predictions
- Dataset upload & validation (CSV)
- Model training UI with configurable MLP hyper‑parameters
- Model Lab showing optimizer education simulations
- History page with searchable, paginated predictions
- Automatic model & vectorizer persistence (`joblib`)
- Comprehensive evaluation metrics (accuracy, precision, recall, F1, confusion matrix, ROC‑AUC, PR curve)
- Comparison with baseline classifiers (Logistic Regression, Naive Bayes, Linear SVM)
- Full test suite (`pytest`)

## Architecture

```
truthguard-ai/
├─ app.py                     # Flask entry point
├─ config.py                  # Configuration handling
├─ requirements.txt           # Python dependencies
├─ README.md                  # This file
├─ .env.example               # Example environment variables
├─ .gitignore                 # Ignored files
├─ data/                      # Dataset files
│   ├─ raw/                   # Uploaded CSVs
│   ├─ processed/             # Pre‑processed version
│   └─ demo/                  # Small demo dataset
├─ models/                    # Trained model artefacts
│   ├─ mlp_model.joblib
│   ├─ tfidf_vectorizer.joblib
│   └─ model_metadata.json
├─ ml/                        # Machine‑learning pipeline
│   ├─ __init__.py
│   ├─ preprocessing.py
│   ├─ dataset.py
│   ├─ train.py
│   ├─ predict.py
│   ├─ evaluate.py
│   ├─ model_comparison.py
│   └─ optimizer_lab.py
├─ database/                  # SQLite & ORM layer
│   ├─ __init__.py
│   ├─ db.py
│   └─ models.py
├─ routes/                    # Flask blueprints
│   ├─ __init__.py
│   ├─ dashboard.py
│   ├─ prediction.py
│   ├─ training.py
│   ├─ analytics.py
│   ├─ model_lab.py
│   └─ dataset.py
├─ templates/                 # Jinja2 HTML templates
│   ├─ base.html
│   ├─ dashboard.html
│   ├─ analyzer.html
│   ├─ history.html
│   ├─ analytics.html
│   ├─ model_lab.html
│   ├─ dataset.html
│   ├─ training.html
│   └─ about.html
├─ static/
│   ├─ css/
│   │   └─ style.css
│   ├─ js/
│   │   ├─ common.js
│   │   ├─ dashboard.js
│   │   ├─ analyzer.js
│   │   ├─ analytics.js
│   │   ├─ training.js
│   │   └─ model_lab.js
│   └─ assets/                # icons, placeholder images
├─ instance/                  # SQLite DB (created at runtime)
└─ tests/                     # Automated tests
    ├─ test_preprocessing.py
    ├─ test_dataset.py
    ├─ test_prediction.py
    ├─ test_api.py
    └─ test_training.py
```

## Installation (Windows)

```powershell
# 1. Clone the repo (or copy the project folder)
git clone https://github.com/yourusername/truthguard-ai.git
cd truthguard-ai

# 2. Create a virtual environment
python -m venv .venv

# 3. Activate the venv (PowerShell may need execution‑policy change)
.\.venv\Scripts\Activate.ps1   # or   .venv\Scripts\activate.bat

# 4. Install dependencies
.venv\Scripts\python.exe -m pip install -r requirements.txt

# 5. Create a .env file (copy from .env.example)
copy .env.example .env
#   Edit .env if you want a custom SECRET_KEY

# 6. Run the app
.venv\Scripts\python.exe app.py
```

The app will start on **http://127.0.0.1:5000**.

## Quick Start

1. Open the web UI. The dashboard shows zero stats.
2. Click **Train Demo Model** on the Dashboard – the demo dataset (included) is loaded, the MLP is trained, and model files appear in `models/`.
3. Navigate to **News Analyzer**, paste a headline, hit **ANALYZE NEWS**, and see the prediction with confidence.
4. The prediction is automatically stored; view it on the **Prediction History** page.
5. Explore **Analytics**, **Model Lab**, and **Dataset** pages for deeper insight.

## Dataset Format

The CSV must contain at least one text column and a label column. Accepted column names:
- `text`, `title`, `headline`, `content`
- `label`

Labels can be `0/1`, `real/fake`, `True/False` (case‑insensitive). The loader normalises them to `0` (real) and `1` (fake).

## API Endpoints

| Method | Route | Description |
|--------|-------|-------------|
| GET | `/` | Home – redirects to dashboard |
| GET | `/dashboard` | Render dashboard page |
| GET | `/api/dashboard/stats` | JSON stats for dashboard cards |
| GET | `/analyzer` | Render news analyzer page |
| POST | `/api/predict` | JSON body `{ "text": "..." }` → prediction response |
| GET | `/history` | Render prediction history page |
| GET | `/api/history` | JSON list of past predictions |
| GET | `/dataset` | Render dataset management page |
| POST | `/api/dataset/upload` | Upload CSV file |
| GET | `/training` | Render training UI |
| POST | `/api/train` | Trigger training with hyper‑parameters |
| GET | `/model-lab` | Optimizer educational lab |
| GET | `/analytics` | Render analytics page |
| GET | `/api/analytics` | JSON with evaluation metrics and curves |
| GET | `/about` | Project information page |
| GET | `/api/health` | Simple health check (`{"status":"ok"}`) |

## Testing

```bash
# From the project root
pytest -q
```
All tests should pass.

## Limitations & Future Work

- Uses a classic MLP + TF‑IDF; does **not** incorporate transformer models.
- No external fact‑checking APIs – predictions are purely model‑based.
- Dataset quality directly impacts performance; a real‑world deployment needs a curated, balanced dataset.
- Future extensions could add multilingual support, BERT models, browser extensions, and explainable AI visualisations.

---

*Enjoy experimenting with TruthGuard AI and feel free to modify hyper‑parameters or extend the UI!*
