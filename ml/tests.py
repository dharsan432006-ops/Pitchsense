"""
PitchSense — Phase 5: Cricket-Logic Sanity Tests

Tests that the model's predictions align with cricket domain knowledge:

1. Lower required runs → higher probability
2. Higher required rate → lower probability
3. More balls remaining → higher probability
4. More wickets remaining → higher probability
5. A wicket reduces probability
6. A late wicket matters more than an early wicket
7. Reaching target → terminal winning state
8. All-out → terminal losing state
9. Two identical states → same probability
"""

import json
import logging
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

from ml.config import ARTIFACTS_DIR, MATCH_PHASE_MAP


def _make_state(runs_required=50, balls_remaining=36, wickets_remaining=6,
                target=150, current_runs=100, wickets_lost=4,
                balls_bowled=84, current_run_rate=7.14,
                match_phase="middle", runs_last_6=8, wickets_last_6=0,
                runs_last_12=20, wickets_last_12=1,
                batting_team="Mumbai Indians", bowling_team="Chennai Super Kings",
                venue="Wankhede Stadium"):
    """Create a raw state dictionary (values NOT normalized)."""
    rrr = runs_required / balls_remaining * 6 if balls_remaining > 0 else 99.0
    rr_diff = rrr - current_run_rate
    target_pct = current_runs / target * 100 if target > 0 else 0.0
    phase_enc = MATCH_PHASE_MAP.get(match_phase, 1)
    
    return {
        "cumulative_runs": current_runs,
        "wickets_lost": wickets_lost,
        "wickets_remaining": wickets_remaining,
        "balls_bowled": balls_bowled,
        "balls_remaining": balls_remaining,
        "target": target,
        "runs_required": runs_required,
        "current_run_rate": current_run_rate,
        "required_run_rate": rrr,
        "rr_difference": rr_diff,
        "target_completion_pct": target_pct,
        "runs_last_6": runs_last_6,
        "wickets_last_6": wickets_last_6,
        "runs_last_12": runs_last_12,
        "wickets_last_12": wickets_last_12,
        "match_phase_encoded": phase_enc,
        "batting_team_encoded": 0.55,
        "bowling_team_encoded": 0.45,
        "venue_encoded": 0.50,
    }


def _predict(model, state: dict, feature_names: list, means: dict, stds: dict, numeric_features: list) -> float:
    """Get win probability for a state, applying saved normalization."""
    row = {}
    for fn in feature_names:
        if fn.endswith("_norm"):
            base = fn.replace("_norm", "")
            if base in means:
                raw_val = state.get(base, 0.0)
                mean = means.get(base, 0.0)
                std = stds.get(base, 1.0)
                row[fn] = (raw_val - mean) / std if std != 0 else 0.0
            else:
                row[fn] = state.get(fn, 0.0)
        else:
            row[fn] = state.get(fn, 0.50)  # encoded categoricals
    X = pd.DataFrame([row])
    prob = model.predict_proba(X)[0, 1]
    return float(prob)


def run_sanity_tests(model, feature_names: list, means: dict, stds: dict, numeric_features: list) -> dict:
    """Run all cricket-logic sanity tests and return results."""
    results = {}
    
    # === Test 1: Lower required runs → higher probability ===
    state_a = _make_state(runs_required=50)
    state_b = _make_state(runs_required=30)
    p_a = _predict(model, state_a, feature_names, means, stds, numeric_features)
    p_b = _predict(model, state_b, feature_names, means, stds, numeric_features)
    results["test1_lower_rr_higher_prob"] = {
        "pass": bool(p_b >= p_a),
        "details": f"runs_required=50 → {p_a:.4f}, runs_required=30 → {p_b:.4f}",
    }
    
    # === Test 2: Higher required rate → lower probability ===
    state_a = _make_state(runs_required=40, balls_remaining=48)  # RRR = 5.0
    state_b = _make_state(runs_required=40, balls_remaining=24)  # RRR = 10.0
    p_a = _predict(model, state_a, feature_names, means, stds, numeric_features)
    p_b = _predict(model, state_b, feature_names, means, stds, numeric_features)
    results["test2_lower_rrr_higher_prob"] = {
        "pass": bool(p_a >= p_b),
        "details": f"RRR=5.0 → {p_a:.4f}, RRR=10.0 → {p_b:.4f}",
    }
    
    # === Test 3: More balls remaining → higher probability ===
    state_a = _make_state(balls_remaining=36)
    state_b = _make_state(balls_remaining=18)
    p_a = _predict(model, state_a, feature_names, means, stds, numeric_features)
    p_b = _predict(model, state_b, feature_names, means, stds, numeric_features)
    results["test3_more_balls_higher_prob"] = {
        "pass": bool(p_a >= p_b),
        "details": f"balls_remaining=36 → {p_a:.4f}, balls_remaining=18 → {p_b:.4f}",
    }
    
    # === Test 4: More wickets remaining → higher probability ===
    state_a = _make_state(wickets_remaining=8)
    state_b = _make_state(wickets_remaining=3)
    p_a = _predict(model, state_a, feature_names, means, stds, numeric_features)
    p_b = _predict(model, state_b, feature_names, means, stds, numeric_features)
    results["test4_more_wkts_higher_prob"] = {
        "pass": bool(p_a >= p_b),
        "details": f"wkts_rem=8 → {p_a:.4f}, wkts_rem=3 → {p_b:.4f}",
    }
    
    # === Test 5: A wicket reduces probability ===
    state_no_wkt = _make_state(wickets_lost=4, wickets_remaining=6,
                                runs_last_6=8, wickets_last_6=0,
                                runs_last_12=20, wickets_last_12=1)
    state_wkt = _make_state(wickets_lost=5, wickets_remaining=5,
                            runs_last_6=8, wickets_last_6=1,
                            runs_last_12=20, wickets_last_12=2)
    p_no_wkt = _predict(model, state_no_wkt, feature_names, means, stds, numeric_features)
    p_wkt = _predict(model, state_wkt, feature_names, means, stds, numeric_features)
    results["test5_wicket_reduces_prob"] = {
        "pass": bool(p_no_wkt >= p_wkt),
        "details": f"no wicket → {p_no_wkt:.4f}, wicket → {p_wkt:.4f}",
    }
    
    # === Test 6: Late wicket matters more than early wicket ===
    early_no = _make_state(wickets_lost=3, wickets_remaining=7,
                           balls_remaining=108, balls_bowled=12,
                           current_runs=15, target=160,
                           current_run_rate=7.5,
                           runs_required=145, match_phase="powerplay")
    early_wkt = _make_state(wickets_lost=4, wickets_remaining=6,
                            balls_remaining=108, balls_bowled=12,
                            current_runs=15, target=160,
                            current_run_rate=7.5,
                            runs_required=145, match_phase="powerplay",
                            wickets_last_6=1)
    late_no = _make_state(wickets_lost=6, wickets_remaining=4,
                          balls_remaining=12, balls_bowled=108,
                          current_runs=130, target=160,
                          current_run_rate=7.22,
                          runs_required=30, match_phase="death")
    late_wkt = _make_state(wickets_lost=7, wickets_remaining=3,
                           balls_remaining=12, balls_bowled=108,
                           current_runs=130, target=160,
                           current_run_rate=7.22,
                           runs_required=30, match_phase="death",
                           wickets_last_6=1)
    
    p_early_no = _predict(model, early_no, feature_names, means, stds, numeric_features)
    p_early_wkt = _predict(model, early_wkt, feature_names, means, stds, numeric_features)
    p_late_no = _predict(model, late_no, feature_names, means, stds, numeric_features)
    p_late_wkt = _predict(model, late_wkt, feature_names, means, stds, numeric_features)
    
    early_delta = p_early_no - p_early_wkt
    late_delta = p_late_no - p_late_wkt
    results["test6_late_wicket_matters_more"] = {
        "pass": bool(late_delta >= early_delta or abs(late_delta - early_delta) < 0.02),
        "details": f"early delta={early_delta:.4f}, late delta={late_delta:.4f}",
    }
    
    # === Test 7: Reaching target → terminal winning state ===
    state_winning = _make_state(runs_required=0, target=150, current_runs=150,
                                balls_remaining=30)
    p_win = _predict(model, state_winning, feature_names, means, stds, numeric_features)
    results["test7_reaching_target_winning"] = {
        "pass": bool(p_win >= 0.85),
        "details": f"runs_required=0 → {p_win:.4f} (expected >= 0.85)",
    }
    
    # === Test 8: All-out → terminal losing state ===
    state_all_out = _make_state(wickets_lost=10, wickets_remaining=0,
                                runs_required=30, balls_remaining=18)
    p_lose = _predict(model, state_all_out, feature_names, means, stds, numeric_features)
    results["test8_all_out_losing"] = {
        "pass": bool(p_lose <= 0.15),
        "details": f"wkts_rem=0 → {p_lose:.4f} (expected <= 0.15)",
    }
    
    # === Test 9: Identical states → same probability ===
    s1 = _make_state()
    s2 = _make_state()
    p1 = _predict(model, s1, feature_names, means, stds, numeric_features)
    p2 = _predict(model, s2, feature_names, means, stds, numeric_features)
    results["test9_identical_states"] = {
        "pass": bool(abs(p1 - p2) < 0.001),
        "details": f"state1 → {p1:.4f}, state2 → {p2:.4f}, diff={abs(p1-p2):.6f}",
    }
    
    # Summary
    n_pass = sum(1 for v in results.values() if v["pass"])
    n_total = len(results)
    logger.info("Sanity tests: %s / %s passed", n_pass, n_total)
    for name, r in results.items():
        status = "PASS" if r["pass"] else "FAIL"
        logger.info("  %s: %s - %s", status, name, r["details"])
    
    return results


def run_all_tests(model_name: str, output_dir: Optional[Path] = None):
    """Run all sanity tests for a trained model."""
    output_dir = output_dir or ARTIFACTS_DIR
    
    logger.info("=" * 60)
    logger.info("PHASE 5: CRICKET-LOGIC SANITY TESTS")
    logger.info("=" * 60)
    
    model_path = output_dir / f"model_{model_name}.pkl"
    if not model_path.exists():
        logger.error("Model not found: %s", model_path)
        return {}
    
    model = joblib.load(model_path)
    data = joblib.load(output_dir / "features.pkl")
    
    feature_names = data["feature_names"]
    means = data.get("means", {})
    stds = data.get("stds", {})
    numeric_features = data.get("numeric_features", [])
    
    logger.info("Testing model: %s", model_name)
    logger.info("Loaded normalization params for %s numeric features", len(numeric_features))
    
    results = run_sanity_tests(model, feature_names, means, stds, numeric_features)
    
    output_path = output_dir / "sanity_test_results.json"
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    logger.info("Saved sanity test results: %s", output_path)
    
    n_pass = sum(1 for v in results.values() if v["pass"])
    n_total = len(results)
    logger.info("Sanity tests: %s / %s passed (%.0f%%)", n_pass, n_total, n_pass / n_total * 100)
    
    failed = [n for n, v in results.items() if not v["pass"]]
    if failed:
        logger.warning("FAILED TESTS: %s", failed)
    
    return results


if __name__ == "__main__":
    import sys
    model_name = sys.argv[1] if len(sys.argv) > 1 else ""
    if model_name:
        run_all_tests(model_name)
    else:
        logger.info("Usage: python tests.py <model_name>")
        logger.info("Available models: check ml/artifacts/ for model_*.pkl files")
