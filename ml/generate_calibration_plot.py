"""
PitchSense — Calibration Curve Plot Generator

Generates a calibration curve comparing uncalibrated, Platt-scaled,
and isotonic-calibrated probabilities against the test set.
"""

import logging
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt

from sklearn.calibration import calibration_curve

from ml.config import ARTIFACTS_DIR

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def generate_calibration_plot(output_dir: Path = None):
    """Generate calibration curve plot comparing all models."""
    output_dir = output_dir or ARTIFACTS_DIR
    
    data = joblib.load(output_dir / "features.pkl")
    test_X = data["prepared"]["test"]["X"]
    test_y = data["prepared"]["test"]["y"]
    
    logger.info("Generating calibration curves for %s test samples", len(test_y))
    
    models_to_plot = [
        ("LR_uncalibrated", "LR Uncalibrated", "#7c3aed"),
        ("LR_platt", "LR Platt", "#06b6d4"),
        ("LR_isotonic", "LR Isotonic", "#10b981"),
    ]
    
    # Also try XGB if available
    for xgb_name in ["XGB_uncalibrated", "XGB_platt", "XGB_isotonic"]:
        path = output_dir / f"model_{xgb_name}.pkl"
        if path.exists():
            models_to_plot.append((xgb_name, f"XGB {xgb_name.split('_')[1].capitalize()}", "#f59e0b"))
    
    fig, ax = plt.subplots(1, 1, figsize=(8, 7))
    
    # Perfect calibration line
    ax.plot([0, 1], [0, 1], "k--", label="Perfect calibration", linewidth=1, alpha=0.6)
    
    for model_name, label, color in models_to_plot:
        path = output_dir / f"model_{model_name}.pkl"
        if not path.exists():
            continue
        model = joblib.load(path)
        y_prob = model.predict_proba(test_X)[:, 1]
        
        prob_true, prob_pred = calibration_curve(test_y, y_prob, n_bins=10, strategy="uniform")
        
        ax.plot(prob_pred, prob_true, "o-", label=label, color=color, linewidth=2, markersize=5)
    
    ax.set_xlabel("Mean predicted probability", fontsize=12)
    ax.set_ylabel("Fraction of positives", fontsize=12)
    ax.set_title("Calibration Curves — PitchSense IPL Chase Model", fontsize=14, fontweight="bold")
    ax.legend(loc="lower right", fontsize=9)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3)
    
    # Add metrics text box
    metrics_text = ""
    results_path = output_dir / "evaluation_results.json"
    if results_path.exists():
        import json
        with open(results_path) as f:
            results = json.load(f)
        for model_name, label, _ in models_to_plot:
            if model_name in results:
                m = results[model_name]
                metrics_text += f"{label}: Brier={m['brier_score']:.4f}, ECE={m['calibration_error']:.4f}\\n"
    
    if metrics_text:
        ax.text(0.03, 0.97, metrics_text.strip(), transform=ax.transAxes,
                fontsize=8, verticalalignment="top",
                bbox=dict(boxstyle="round,pad=0.5", facecolor="white", alpha=0.8))
    
    plt.tight_layout()
    output_path = output_dir / "calibration_curve.png"
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Calibration curve saved: %s", output_path)
    return str(output_path)


if __name__ == "__main__":
    path = generate_calibration_plot()
    print(f"Calibration curve saved at: {path}")
