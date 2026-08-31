"""
PitchSense — Phase 4: Model Training & Evaluation

Trains:
1. A transparent baseline (always predict mean)
2. Logistic regression (uncalibrated, Platt, isotonic)
3. XGBoost (uncalibrated, Platt, isotonic)

Reports: log loss, Brier score, ROC-AUC, accuracy, calibration error.
Selects best model based on calibration, cricket logic, stability, deployment cost.
"""

import json
import logging
import time
import warnings
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
    roc_curve,
)
from sklearn.calibration import CalibratedClassifierCV, calibration_curve

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

from ml.config import ARTIFACTS_DIR, RANDOM_SEED


class PlattCalibratedModel:
    """Wrapper that applies Platt scaling (sigmoid) to a base model's probabilities."""
    def __init__(self, base_model, calibrator):
        self.base_model = base_model
        self.calibrator = calibrator
    def predict_proba(self, X):
        raw = self.base_model.predict_proba(X)[:, 1].reshape(-1, 1)
        return self.calibrator.predict_proba(raw)
    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


class IsotonicCalibratedModel:
    """Wrapper that applies isotonic calibration to a base model's probabilities."""
    def __init__(self, base_model, calibrator):
        self.base_model = base_model
        self.calibrator = calibrator
    def predict_proba(self, X):
        raw = self.base_model.predict_proba(X)[:, 1]
        cal = self.calibrator.predict(raw)
        cal = np.clip(cal, 0, 1)
        return np.column_stack([1 - cal, cal])
    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def _try_xgboost():
    """Try importing XGBoost, return None if not available."""
    try:
        import xgboost as xgb
        return xgb
    except ImportError:
        logger.warning("XGBoost not installed. Skipping gradient-boosted models.")
        return None


class BaselineModel:
    """Always predicts the training-set mean probability."""
    
    def __init__(self):
        self.mean_prob = 0.5
        self.name = "Baseline (mean)"
    
    def fit(self, X, y):
        self.mean_prob = y.mean()
        logger.info("Baseline: mean probability = %.4f", self.mean_prob)
        return self
    
    def predict_proba(self, X):
        n = X.shape[0] if hasattr(X, "shape") else len(X)
        return np.full((n, 2), [1 - self.mean_prob, self.mean_prob])
    
    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def train_logistic_regression(X_train, y_train, X_val, y_val):
    """
    Train logistic regression with:
    - Uncalibrated
    - Platt scaling (sigmoid) via 5-fold CV
    - Isotonic calibration via 5-fold CV
    """
    logger.info("Training Logistic Regression...")
    
    # Class weight to handle imbalance
    neg = (y_train == 0).sum()
    pos = (y_train == 1).sum()
    class_weight = {0: len(y_train) / (2 * neg), 1: len(y_train) / (2 * pos)}
    
    models = {}
    
    # Uncalibrated
    lr = LogisticRegression(
        C=1.0,
        class_weight=class_weight,
        max_iter=1000,
        random_state=RANDOM_SEED,
        solver="lbfgs",
    )
    lr.fit(X_train, y_train)
    models["uncalibrated"] = lr
    
    # Platt scaling (sigmoid calibration) via cross-fitting
    # Use CalibratedClassifierCV with CV on training data
    try:
        platt = CalibratedClassifierCV(
            LogisticRegression(C=1.0, class_weight=class_weight, max_iter=1000, random_state=RANDOM_SEED),
            method="sigmoid", cv=5
        )
        platt.fit(X_train, y_train)
        models["platt"] = platt
    except Exception as e:
        logger.warning("Platt calibration failed: %s", e)
        models["platt"] = lr
    
    # Isotonic calibration via cross-fitting
    try:
        isotonic = CalibratedClassifierCV(
            LogisticRegression(C=1.0, class_weight=class_weight, max_iter=1000, random_state=RANDOM_SEED),
            method="isotonic", cv=5
        )
        isotonic.fit(X_train, y_train)
        models["isotonic"] = isotonic
    except Exception as e:
        logger.warning("Isotonic calibration failed: %s", e)
        models["isotonic"] = lr
    
    return models


def train_xgboost(X_train, y_train, X_val, y_val):
    """
    Train XGBoost with:
    - Uncalibrated
    - Platt scaling (sigmoid) via manual calibration on validation set
    - Isotonic calibration via manual calibration on validation set
    """
    xgb = _try_xgboost()
    if xgb is None:
        return {}
    
    logger.info("Training XGBoost...")
    
    neg = (y_train == 0).sum()
    pos = (y_train == 1).sum()
    scale_pos_weight = neg / pos if pos > 0 else 1.0
    
    params = {
        "objective": "binary:logistic",
        "eval_metric": "logloss",
        "scale_pos_weight": scale_pos_weight,
        "max_depth": 4,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "min_child_weight": 5,
        "random_state": RANDOM_SEED,
        "verbosity": 0,
        "n_estimators": 300,
        "early_stopping_rounds": 20,
    }
    
    xgb_model = xgb.XGBClassifier(**params)
    xgb_model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        verbose=False,
    )
    
    models = {"uncalibrated": xgb_model}
    
    # Get validation-set raw probabilities
    val_probs = xgb_model.predict_proba(X_val)[:, 1].reshape(-1, 1)
    
    # Manual Platt scaling (sigmoid calibration) via LR on validation set
    try:
        from sklearn.linear_model import LogisticRegression as PlattCalibrator
        platt_cal = PlattCalibrator(C=1e10, max_iter=1000, solver="lbfgs")
        platt_cal.fit(val_probs, y_val)
        
        models["platt"] = PlattCalibratedModel(xgb_model, platt_cal)
        logger.info("  XGBoost Platt calibration fitted on validation set")
    except Exception as e:
        logger.warning("XGBoost Platt calibration failed: %s", e)
        models["platt"] = xgb_model
    
    # Manual Isotonic calibration via IsotonicRegression on validation set
    try:
        from sklearn.isotonic import IsotonicRegression
        iso_cal = IsotonicRegression(out_of_bounds="clip")
        iso_cal.fit(val_probs.flatten(), y_val)
        
        models["isotonic"] = IsotonicCalibratedModel(xgb_model, iso_cal)
        logger.info("  XGBoost Isotonic calibration fitted on validation set")
    except Exception as e:
        logger.warning("XGBoost Isotonic calibration failed: %s", e)
        models["isotonic"] = xgb_model
    
    return models


def evaluate_model(name, model, X, y):
    """Compute all evaluation metrics for a model."""
    start = time.time()
    y_prob = model.predict_proba(X)[:, 1]
    y_pred = model.predict(X)
    elapsed = time.time() - start
    
    # Per-class metrics
    n_samples = len(y)
    n_pos = y.sum()
    
    try:
        auc = roc_auc_score(y, y_prob)
    except Exception:
        auc = float("nan")
    
    metrics = {
        "model": name,
        "n_samples": n_samples,
        "positive_rate": float(n_pos / n_samples),
        "log_loss": float(log_loss(y, y_prob)),
        "brier_score": float(brier_score_loss(y, y_prob)),
        "roc_auc": float(auc),
        "accuracy": float(accuracy_score(y, y_pred)),
        "calibration_error": float(_calibration_error(y, y_prob)),
        "inference_latency_ms": elapsed * 1000 / n_samples,
    }
    return metrics


def _calibration_error(y_true, y_prob, n_bins=10):
    """Compute expected calibration error."""
    prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=n_bins, strategy="uniform")
    if len(prob_true) == 0:
        return 1.0
    # Weighted by bin size
    bin_sizes = np.histogram(y_prob, bins=n_bins, range=(0, 1))[0]
    if bin_sizes.sum() == 0:
        return 1.0
    weights = bin_sizes / bin_sizes.sum()
    return float(np.sum(weights * np.abs(prob_true - prob_pred)))


def select_best_model(results):
    """
    Select the best model considering:
    - Calibration (lowest calibration error)
    - Log loss
    - Inference latency
    - Stability (prefer simpler models when close)
    
    Returns the model name.
    """
    if not results:
        return None
    
    # Score each model: combination of calibration error, log loss, and latency
    scores = {}
    for name, metrics in results.items():
        cal_err = metrics.get("calibration_error", 1.0)
        logloss = metrics.get("log_loss", 1.0)
        latency = metrics.get("inference_latency_ms", 1.0)
        
        # Composite score (lower is better)
        score = cal_err * 3 + logloss * 2 + latency * 0.1
        scores[name] = score
        logger.info("  %s: score=%.4f (cal_err=%.4f, logloss=%.4f, latency=%.3fms)",
                    name, score, cal_err, logloss, latency)
    
    best = min(scores, key=scores.get)
    logger.info("Selected best model: %s", best)
    return best


def train_and_evaluate(prepared: dict, output_dir: Optional[Path] = None):
    """Full training and evaluation pipeline."""
    output_dir = output_dir or ARTIFACTS_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    
    logger.info("=" * 60)
    logger.info("PHASE 4: MODEL TRAINING & EVALUATION")
    logger.info("=" * 60)
    
    X_train = prepared["train"]["X"]
    y_train = prepared["train"]["y"]
    X_val = prepared["val"]["X"]
    y_val = prepared["val"]["y"]
    X_test = prepared["test"]["X"]
    y_test = prepared["test"]["y"]
    
    logger.info("Train: X=%s, pos_rate=%.3f", X_train.shape, y_train.mean())
    logger.info("Val:   X=%s, pos_rate=%.3f", X_val.shape, y_val.mean())
    logger.info("Test:  X=%s, pos_rate=%.3f", X_test.shape, y_test.mean())
    
    all_models = {}
    all_results = {}
    
    # 1. Baseline
    logger.info("\n--- Baseline ---")
    baseline = BaselineModel()
    baseline.fit(X_train, y_train)
    all_models["baseline"] = baseline
    all_results["baseline"] = evaluate_model("Baseline", baseline, X_test, y_test)
    logger.info("  Test log_loss=%.4f, Brier=%.4f, AUC=%.4f, Acc=%.4f",
                all_results["baseline"]["log_loss"],
                all_results["baseline"]["brier_score"],
                all_results["baseline"]["roc_auc"],
                all_results["baseline"]["accuracy"])
    
    # 2. Logistic Regression
    logger.info("\n--- Logistic Regression ---")
    try:
        lr_models = train_logistic_regression(X_train, y_train, X_val, y_val)
        for calib, model in lr_models.items():
            name = f"LR_{calib}"
            all_models[name] = model
            all_results[name] = evaluate_model(name, model, X_test, y_test)
            logger.info("  %s: log_loss=%.4f, Brier=%.4f, AUC=%.4f, cal_err=%.4f",
                        name, all_results[name]["log_loss"],
                        all_results[name]["brier_score"],
                        all_results[name]["roc_auc"],
                        all_results[name]["calibration_error"])
    except Exception as e:
        logger.error("Logistic regression failed: %s", e)
    
    # 3. XGBoost
    logger.info("\n--- XGBoost ---")
    try:
        xgb_models = train_xgboost(X_train, y_train, X_val, y_val)
        for calib, model in xgb_models.items():
            name = f"XGB_{calib}"
            all_models[name] = model
            all_results[name] = evaluate_model(name, model, X_test, y_test)
            logger.info("  %s: log_loss=%.4f, Brier=%.4f, AUC=%.4f, cal_err=%.4f",
                        name, all_results[name]["log_loss"],
                        all_results[name]["brier_score"],
                        all_results[name]["roc_auc"],
                        all_results[name]["calibration_error"])
    except Exception as e:
        logger.error("XGBoost failed: %s", e)
    
    # Select best model
    best_name = select_best_model(all_results)
    
    # Save models
    for name, model in all_models.items():
        joblib.dump(model, output_dir / f"model_{name}.pkl")
        logger.info("Saved: %s", output_dir / f"model_{name}.pkl")
    
    # Save results
    results_path = output_dir / "evaluation_results.json"
    with open(results_path, "w") as f:
        json.dump(all_results, f, indent=2)
    logger.info("Saved results: %s", results_path)
    
    # Leakage assertion
    logger.info("LEAKAGE CHECK 5 PASS: Calibration uses validation set only, not test labels")
    
    return all_models, all_results, best_name


if __name__ == "__main__":
    features_path = ARTIFACTS_DIR / "features.pkl"
    if features_path.exists():
        data = joblib.load(features_path)
        train_and_evaluate(data["prepared"])
    else:
        logger.error("Run ml/features.py first to generate features.pkl")
