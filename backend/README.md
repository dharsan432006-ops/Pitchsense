# PitchSense — Backend

This is the FastAPI backend for PitchSense, serving the ML model's
win-probability predictions, explanations, and match replay data.

## Setup

```bash
cd backend
pip install -r requirements.txt
```

## Development

```bash
uvicorn app.main:app --reload --port 8000
```

API docs are available at http://localhost:8000/docs.

## Testing

```bash
pytest
```

## Tech Stack

- FastAPI
- Pydantic
- Uvicorn
- scikit-learn / XGBoost (inference only)
- SHAP (explainability)
