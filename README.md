# PitchSense

**Explainable IPL win-probability replay system.**

PitchSense is a portfolio-grade application that lets you replay historical IPL
matches ball by ball, watching the batting team's win probability evolve after
every legal delivery — with plain-English explanations of why each probability
change occurred.

---

## Status

✅ **Phase 0 — Repository scaffold:** Complete
✅ **Phase 1 — Data audit:** Complete
✅ **Phase 2 — Match-State Reconstruction:** Complete
🔜 **Phase 3 — Feature Engineering & Splitting:** Next

## Dataset Summary

| Metric | Value |
|--------|-------|
| Dataset | [IPL Dataset 2008–2025](https://www.kaggle.com/datasets/chaitu20/ipl-dataset2008-2025) (Kaggle) |
| Seasons | 2008–2026 (19 seasons) |
| Matches | 1,243 |
| Rows | 295,732 |
| Columns | 64 |
| Teams | 19 |
| Venues | 60 |
| Format | T20 (6 balls/over, 20 overs/innings) |

**Scope decision:** STRATEGY A — Expanded Historical Dataset.
**Modelling approach:** Start with second-innings chase model.
**Split strategy:** Chronological holdout (train: 2008–2023, validate: 2024, test: 2025).

## Where to Start

1. Dataset is already downloaded at `data/raw/IPL.csv`.
2. Full audit report: `docs/data_audit_report.md`.
3. Ready for Phase 2 — Match-State Reconstruction.

## Architecture

```mermaid
flowchart LR
    A[IPL Ball-by-Ball CSV] --> B[Schema and Data Audit]
    B --> C[Match-State Reconstruction]
    C --> D[Leakage-Safe Feature Engineering]
    D --> E[Match-Level Split]
    E --> F[Baseline Models]
    F --> G[Calibration and Evaluation]
    G --> H[Versioned Model Artifacts]
    H --> I[Inference Service]
    H --> J[Feature Attribution]
    J --> K[Explanation Template Engine]
    C --> L[Historical Replay Dataset]
    I --> M[FastAPI Backend]
    K --> M
    L --> M
    M --> N[React Replay Dashboard]
```

## Technology Stack

- **ML:** Python, pandas, scikit-learn, XGBoost, SHAP
- **Backend:** FastAPI, Pydantic, Uvicorn
- **Frontend:** React, TypeScript, Vite, Tailwind CSS, Recharts
- **Quality:** Ruff, Strict TypeScript, pytest

*(More details to follow as the project progresses.)*

---

*Built as a portfolio project demonstrating end-to-end ML engineering,
backend API design, and interactive frontend development.*
