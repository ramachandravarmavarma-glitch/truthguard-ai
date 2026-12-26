# TruthGuard AI Project Implementation Plan

## Goal Description

Build a complete, functional, and visually premium web application named **TruthGuard AI** that demonstrates supervised learning concepts (MLP neural network for fake news detection) as an academic project. The system must include data handling, model training, prediction API, rich dashboard UI, analytics, model lab, dataset management, history tracking, testing, and documentation, all adhering to the detailed specifications provided.

## User Review Required

> [!IMPORTANT]
> Review the proposed file structure, technology choices, and optional features (e.g., authentication). Approve to proceed with implementation.

## Open Questions

- **Authentication**: Do you require any user authentication/login system, or should the app be open to any user?
- **Demo Dataset Size**: Preferred number of demo records (e.g., 20‑30) for quick training?
- **Background Training**: Should model training run synchronously (blocking) or be off‑loaded to a background thread/process?
- **Docker/Deployment**: Do you need Dockerfile or deployment scripts, or is a simple `python app.py` sufficient?
- **Port Preference**: Any specific port you want the Flask app to listen on (default 5000)?

## Proposed Changes

---
### Project Layout

#### [NEW] Project root
- `app.py` – Flask application entry point.
- `config.py` – Configuration handling (environment variables, defaults).
- `requirements.txt` – Python dependencies.
- `README.md` – Full project documentation.
- `.env.example` – Example environment file.
- `.gitignore` – Ignored files (e.g., `__pycache__/`, `instance/`, `models/*.joblib`).

---
### Data Directories

#### [NEW] `data/`
- `raw/` – Place for user‑uploaded raw CSVs.
- `processed/` – Pre‑processed version of the dataset.
- `demo/` – Small demo CSV shipped with the repo.

---
### Model Artifacts

#### [NEW] `models/`
- `mlp_model.joblib` – Trained MLP classifier.
- `tfidf_vectorizer.joblib` – Saved TF‑IDF vectorizer.
- `model_metadata.json` – JSON with hyper‑parameters, training metrics, version.

---
### Machine‑Learning Package (`ml/`)

- `__init__.py`
- `preprocessing.py` – Text cleaning, tokenisation, TF‑IDF.
- `dataset.py` – Loading, validation, label normalisation.
- `train.py` – Training pipeline, model saving, metric calculation.
- `predict.py` – Prediction wrapper that loads artifacts.
- `evaluate.py` – Functions to compute confusion matrix, classification report, ROC‑AUC, etc.
- `model_comparison.py` – Train baseline classifiers and compare.
- `optimizer_lab.py` – Small educational simulation of optimizers.

---
### Database Layer (`database/`)

- `__init__.py`
- `db.py` – SQLAlchemy engine & session creation.
- `models.py` – ORM definitions for `Prediction`, `TrainingRun`, `Dataset`, `SystemLog`.

---
### Flask Routes (`routes/`)

- `__init__.py`
- `dashboard.py` – Dashboard page + stats API.
- `prediction.py` – Analyzer page and `/api/predict` endpoint.
- `training.py` – Training UI and `/api/train` endpoint.
- `analytics.py` – Analytics visualisations.
- `model_lab.py` – Optimizer lab UI.
- `dataset.py` – Dataset upload & management UI.

---
### Templates (`templates/`)

- `base.html` – Common layout, sidebar, top‑bar, dark glassmorphism styling.
- `dashboard.html`
- `analyzer.html`
- `history.html`
- `analytics.html`
- `model_lab.html`
- `dataset.html`
- `training.html`
- `about.html`

---
### Static Assets (`static/`)

- `css/style.css` – Tailwind‑generated custom utilities + glassmorphism.
- `js/common.js` – Helper functions (API wrappers, toast, loading spinner).
- `js/dashboard.js`, `js/analyzer.js`, `js/analytics.js`, `js/training.js`, `js/model_lab.js` – Page‑specific scripts.
- `assets/` – Icons, placeholder images, background particle script.

---
### Tests (`tests/`)

- `test_preprocessing.py`
- `test_dataset.py`
- `test_prediction.py`
- `test_api.py`
- `test_training.py`

---
### Environment

- `.env.example` with `FLASK_APP=app.py` and `SECRET_KEY=` placeholder.

## Verification Plan

### Automated Tests
- Run `pytest -q` to ensure all unit tests pass.

### Manual Checks
- Start Flask (`python -m flask run`).
- Verify dashboard loads, shows zero stats initially.
- Upload demo dataset, trigger "Train Demo Model".
- Confirm model files appear in `models/` and metrics are displayed.
- Use Analyzer to submit a sample headline, verify prediction, confidence, and that a new entry appears in History.
- Open Analytics and Model Lab pages, ensure charts render with real data.
- Check SQLite `instance/truthguard.db` for populated tables.
- Test on Windows PowerShell using the provided commands.

---
**Next Steps**

1. Await your answers to the open questions.
2. Upon approval, begin creating the directory structure and core files.

*All files will be created under the artifact directory `C:/Users/ramac/.gemini/antigravity/brain/272ce086-002e-428e-a374-80343fe23960`.*
