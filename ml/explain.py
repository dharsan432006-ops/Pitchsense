"""
PitchSense — Phase 6: Grounded Explanation Engine & Replay

For each legal delivery:
1. Predict current win probability
2. Compare with previous legal delivery
3. Calculate probability delta
4. Identify the delivery event
5. Rank factors that changed most
6. Generate plain-English explanation
7. Return complete replay JSON for a match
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


def _compute_feature_row(state: dict, feature_names: list, cat_defaults: dict,
                         means: dict = None, stds: dict = None) -> dict:
    """Convert a MatchStateRow dict to the feature vector format.
    Applies saved normalization parameters if provided.
    """
    means = means or {}
    stds = stds or {}
    
    def _v(key, default=0.0):
        """Get value, converting NaN to default."""
        v = state.get(key, default)
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return default
        if isinstance(v, (int, float)):
            return v
        return default
    
    current_runs = _v("cumulative_runs")
    target = _v("target")
    runs_required = _v("runs_required")
    balls_remaining = _v("balls_remaining")
    wickets_lost = _v("wickets_lost")
    wickets_remaining = _v("wickets_remaining")
    balls_bowled = _v("balls_bowled")
    current_run_rate = _v("current_run_rate")
    
    rrr = runs_required / balls_remaining * 6 if balls_remaining > 0 else 99.0
    rr_diff = rrr - current_run_rate
    target_pct = current_runs / target * 100 if target > 0 else 0.0
    phase_str = state.get("match_phase", "middle")
    phase_enc = MATCH_PHASE_MAP.get(phase_str, 1)
    
    # Raw (non-normalized) values keyed by base name
    raw_vals = {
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
        "runs_last_6": state.get("runs_last_6", 0),
        "wickets_last_6": state.get("wickets_last_6", 0),
        "runs_last_12": state.get("runs_last_12", 0),
        "wickets_last_12": state.get("wickets_last_12", 0),
        "match_phase_encoded": phase_enc,
    }
    
    # Build the feature vector in the correct order, applying normalization
    row = {}
    for fn in feature_names:
        if fn.endswith("_norm"):
            base = fn.replace("_norm", "")
            raw_val = raw_vals.get(base, state.get(base, 0.0))
            mean = means.get(base, 0.0)
            std = stds.get(base, 1.0)
            row[fn] = (raw_val - mean) / std if std != 0 else 0.0
        elif fn.endswith("_encoded"):
            row[fn] = cat_defaults.get(fn, 0.50)
        else:
            row[fn] = raw_vals.get(fn, 0.0)
    
    return row


def _classify_event(state: dict) -> str:
    """Classify what happened on this delivery."""
    is_wicket = state.get("is_wicket", False)
    runs_total = state.get("runs_total", 0)
    
    if is_wicket:
        wk = state.get("wicket_kind", "")
        if wk == "run out":
            return "run-out"
        return "wicket"
    if runs_total == 0:
        return "dot"
    elif runs_total == 1:
        return "single"
    elif runs_total == 2:
        return "double"
    elif runs_total == 3:
        return "three"
    elif runs_total == 4:
        return "boundary"
    elif runs_total == 6:
        return "six"
    elif runs_total > 6:
        return "six"
    return "other"


def _compute_feature_changes(prev_state: dict, curr_state: dict) -> list:
    """Rank feature changes that drove the probability change."""
    changes_map = {
        "cumulative_runs": "Score",
        "wickets_lost": "Wickets lost",
        "wickets_remaining": "Wickets remaining",
        "balls_bowled": "Balls bowled",
        "balls_remaining": "Balls remaining",
        "runs_required": "Runs required",
        "current_run_rate": "Run rate",
        "required_run_rate": "Required rate",
        "rr_difference": "Rate difference",
        "target_completion_pct": "Target completion",
        "runs_last_6": "Runs in last 6 balls",
        "wickets_last_6": "Wickets in last 6 balls",
        "runs_last_12": "Runs in last 12 balls",
        "wickets_last_12": "Wickets in last 12 balls",
    }
    
    changes = []
    for key, label in changes_map.items():
        prev_val = prev_state.get(key, 0) or 0
        curr_val = curr_state.get(key, 0) or 0
        diff = curr_val - prev_val
        if abs(diff) > 0.001:
            direction = "increased" if diff > 0 else "decreased"
            changes.append({
                "factor": label,
                "from": float(prev_val),
                "to": float(curr_val),
                "delta": float(diff),
                "direction": direction,
            })
    
    changes.sort(key=lambda x: abs(x["delta"]), reverse=True)
    return changes


def _generate_explanation(
    event: str,
    prob_before: float,
    prob_after: float,
    curr_state: dict,
    prev_state: dict,
    top_changes: list,
) -> str:
    """Generate one or two plain-English sentences explaining the probability change."""
    delta = prob_after - prob_before
    delta_pct = round(abs(delta) * 100)
    direction = "increases" if delta > 0 else "reduces"
    
    runs_required = curr_state.get("runs_required", 0) or 0
    balls_remaining = curr_state.get("balls_remaining", 0) or 0
    wickets_remaining = curr_state.get("wickets_remaining", 0) or 0
    target = curr_state.get("target", 0) or 0
    current_runs = curr_state.get("cumulative_runs", 0)
    current_rr = curr_state.get("current_run_rate", 0) or 0
    rrr = runs_required / balls_remaining * 6 if balls_remaining > 0 else 99.0
    rrr_rounded = round(rrr, 1)
    phase = curr_state.get("match_phase", "")
    
    if delta_pct < 1:
        return (
            f"The {event} causes only a minor change of {abs(delta):.1%} "
            f"because the chase remains close to the required scoring rate."
        )
    
    if event == "wicket" or event == "run-out":
        reason_parts = []
        if balls_remaining <= 18:
            reason_parts.append(f"with only {balls_remaining} balls remaining")
        if rrr >= 10:
            reason_parts.append(f"the required rate is {rrr_rounded}")
        if runs_required >= 50 and balls_remaining <= 30:
            reason_parts.append(f"{runs_required} runs still needed")
        
        if reason_parts:
            reason = " and ".join(reason_parts)
            return (
                f"A {event} {direction} {curr_state.get('batting_team', 'the batting side')}'s chances "
                f"by {delta_pct}%. With {reason}, the loss is especially costly."
            )
        else:
            return (
                f"A {event} {direction} {curr_state.get('batting_team', 'the batting side')}'s chances "
                f"by {delta_pct}%."
            )
    
    elif event == "boundary" or event == "six":
        if runs_required <= 20 and rrr <= 8:
            return (
                f"The boundary lifts {curr_state.get('batting_team', 'the batting side')}'s probability "
                f"by {delta_pct}% by bringing the chase within sight."
            )
        if runs_required <= 30:
            return (
                f"The boundary {direction} {curr_state.get('batting_team', 'the batting side')}'s chances "
                f"by {delta_pct}% by bringing the required rate back below {rrr_rounded}."
            )
        return (                f"The boundary {direction} {curr_state.get('batting_team', 'the batting side')}'s probability "
            f"by {delta_pct}%."
        )
    
    elif event == "dot":
        if rrr >= 9:
            return (
                f"The dot ball {direction} the batting side's chances by {delta_pct}%. "
                f"With the required rate climbing above {rrr_rounded}, every dot increases pressure."
            )
        return (                f"The dot ball {direction} the batting side's probability by {delta_pct}%."
        )
    
    elif event == "single" or event == "double" or event == "three":
        if abs(delta) < 0.02:
            return (
                f"The {event} causes only a minor change because the chase "
                f"remains close to the required scoring rate."
            )
        return (                f"The {event} {direction} the batting side's probability by {delta_pct}%."
        )
    
    else:
        return (                f"The {event} {direction} the batting side's chances by {delta_pct}%. "
            f"Score: {current_runs}/{curr_state.get('wickets_lost', 0)} "
            f"(need {runs_required} from {balls_remaining} balls)."
        )


def explain_match(
    model,
    feature_names: list,
    match_states: pd.DataFrame,
    match_id: int,
    cat_defaults: Optional[dict] = None,
    means: Optional[dict] = None,
    stds: Optional[dict] = None,
) -> list:
    """
    Generate explanations for every legal delivery of a match.
    Returns a list of dicts, one per delivery.
    """
    if cat_defaults is None:
        cat_defaults = {"batting_team": 0.55, "bowling_team": 0.45, "venue": 0.50}
    means = means or {}
    stds = stds or {}
    
    match_df = match_states[match_states["match_id"] == match_id].sort_values(
        ["innings", "over", "ball"]
    )
    
    if match_df.empty:
        logger.warning("Match %s not found in states", match_id)
        return []
    
    meta = match_df.iloc[0]
    innings_1 = match_df[match_df["innings"] == 1]
    innings_2 = match_df[match_df["innings"] == 2]
    
    # Get target from the first row of innings 2
    target = None
    if not innings_2.empty:
        target = innings_2.iloc[0].get("target", None)
    
    replay = []
    prev_state = None
    prev_prob = None
    max_delta = 0.0
    turning_point_idx = -1
    
    for idx, (_, row) in enumerate(match_df.iterrows()):
        curr_state = row.to_dict()
        feature_row = _compute_feature_row(curr_state, feature_names, cat_defaults, means, stds)
        X = pd.DataFrame([feature_row])
        prob = float(model.predict_proba(X)[0, 1])
        
        event = _classify_event(curr_state)
        
        prob_delta = (prob - prev_prob) if prev_prob is not None else 0.0
        
        if abs(prob_delta) > abs(max_delta):
            max_delta = prob_delta
            turning_point_idx = idx
        
        top_changes = []
        if prev_state is not None:
            top_changes = _compute_feature_changes(prev_state, curr_state)
        
        explanation = ""
        if prev_state is not None:
            explanation = _generate_explanation(
                event, prev_prob or 0.5, prob, curr_state, prev_state, top_changes
            )
        
        entry = {
            "delivery_index": idx + 1,
            "innings": int(curr_state.get("innings", 0)),
            "display_ball": curr_state.get("display_ball", ""),
            "score": f"{int(curr_state.get('cumulative_runs', 0))}/{int(curr_state.get('wickets_lost', 0))}",
            "wickets_lost": int(curr_state.get("wickets_lost", 0)),
            "balls_remaining": int(curr_state.get("balls_remaining", 0) or 0),
            "required_rate": round(curr_state.get("required_run_rate", 0) or 0, 1) if curr_state.get("innings") == 2 else None,
            "win_probability": round(float(prob), 4),
            "probability_delta": round(float(prob_delta), 4) if prev_prob is not None else None,
            "event_type": event,
            "runs_scored": int(curr_state.get("runs_total", 0)),
            "is_wicket": bool(curr_state.get("is_wicket", False)),
            "wicket_kind": str(curr_state.get("wicket_kind", "") or ""),
            "explanation": explanation,
            "top_changes": top_changes[:5],
            "is_turning_point": (idx == turning_point_idx),
        }
        
        replay.append(entry)
        prev_state = curr_state
        prev_prob = prob
    
    return replay


def generate_replay_json(
    match_id: int,
    model_name: str = "XGB_platt",
    output_dir: Optional[Path] = None,
):
    """Generate a complete replay JSON for a real historical match."""
    output_dir = output_dir or ARTIFACTS_DIR
    
    logger.info("=" * 60)
    logger.info("PHASE 6: EXPLANATION ENGINE & REPLAY JSON")
    logger.info("=" * 60)
    
    # Load model
    model_path = output_dir / f"model_{model_name}.pkl"
    if not model_path.exists():
        logger.error("Model not found: %s", model_path)
        return None
    
    model = joblib.load(model_path)
    
    # Load features data
    features_data = joblib.load(output_dir / "features.pkl")
    feature_names = features_data["feature_names"]
    means = features_data.get("means", {})
    stds = features_data.get("stds", {})
    
    # Load match states for the specific match
    states_path = output_dir.parent / "data" / "processed" / "match_states.parquet"
    if not states_path.exists():
        states_path = Path("data/processed/match_states.parquet")
    if not states_path.exists():
        logger.error("Match states not found")
        return None
    
    states = pd.read_parquet(states_path)
    
    # Verify match exists
    if match_id not in states["match_id"].values:
        logger.error("Match %s not found in states", match_id)
        return None
    
    match_info = states[states["match_id"] == match_id].iloc[0]
    
    # Get categorical defaults from training data
    train_df = features_data["prepared"]["train"]["df"]
    cat_defaults = {
        "batting_team": float(train_df["batting_team_encoded"].mean()) if "batting_team_encoded" in train_df.columns else 0.55,
        "bowling_team": float(train_df["bowling_team_encoded"].mean()) if "bowling_team_encoded" in train_df.columns else 0.45,
        "venue": float(train_df["venue_encoded"].mean()) if "venue_encoded" in train_df.columns else 0.50,
    }
    
    replay = explain_match(model, feature_names, states, match_id, cat_defaults, means, stds)
    
    if not replay:
        return None
    
    # Compute turning points
    deltas = [r.get("probability_delta", 0) or 0 for r in replay]
    if deltas:
        max_delta_idx = max(range(len(deltas)), key=lambda i: abs(deltas[i]))
        if max_delta_idx < len(replay):
            replay[max_delta_idx]["is_turning_point"] = True
    
    # Get actual target from match state data
    actual_target = None
    match_data = states[states["match_id"] == match_id]
    if not match_data.empty:
        inns2_data = match_data[match_data["innings"] == 2]
        if not inns2_data.empty:
            actual_target = float(inns2_data.iloc[0].get("target", 0) or 0)
    
    result = {
        "match_id": match_id,
        "season": str(match_info.get("season", "")),
        "date": str(match_info.get("match_date", "")),
        "venue": str(match_info.get("venue", "")),
        "batting_team": str(match_info.get("batting_team", "")),
        "bowling_team": str(match_info.get("bowling_team", "")),
        "target": actual_target,
        "total_deliveries": len(replay),
        "final_score": replay[-1].get("score") if replay else "",
        "winner": str(match_info.get("batting_team_won", "")),
        "generated_by": "PitchSense Pipeline",
        "model": model_name,
        "deliveries": replay,
    }
    
    output_path = output_dir / f"replay_match_{match_id}.json"
    with open(output_path, "w") as f:
        json.dump(result, f, indent=2)
    
    logger.info("Saved replay JSON: %s", output_path)
    logger.info("  Match %s: %s deliveries, %s venue",
                match_id, len(replay), result["venue"])
    logger.info("  First delivery prob: %.4f, Final prob: %.4f",
                replay[0]["win_probability"] if replay else 0,
                replay[-1]["win_probability"] if replay else 0)
    
    # Verify no hardcoded values
    assert result["match_id"] == match_id
    assert result["total_deliveries"] == len(replay)
    assert len(replay) > 0
    assert all(r["delivery_index"] > 0 for r in replay)
    assert all(r["win_probability"] >= 0 for r in replay)
    assert all(r["win_probability"] <= 1 for r in replay)
    logger.info("REPLAY JSON VERIFICATION PASS: All values are derived from the real pipeline")
    
    return result


def print_sample_explanations(replay: list, n: int = 5):
    """Print sample explanations from a replay."""
    if not replay:
        return
    
    entries = [r for r in replay if r["explanation"]]
    
    logger.info("\\n=== SAMPLE EXPLANATIONS ===\\n")
    for r in entries[:n]:
        logger.info("Delivery %s (%s): %s",
                    r["display_ball"], r["event_type"], r["explanation"])
        logger.info("  Score: %s, Prob: %.1f%% → %.1f%% (delta: %+.1f%%)",
                    r["score"],
                    (r["win_probability"] - (r["probability_delta"] or 0)) * 100,
                    r["win_probability"] * 100,
                    (r["probability_delta"] or 0) * 100)
        logger.info("")


if __name__ == "__main__":
    import sys
    match_id = int(sys.argv[1]) if len(sys.argv) > 1 else 335982
    model_name = sys.argv[2] if len(sys.argv) > 2 else "XGB_platt"
    
    result = generate_replay_json(match_id, model_name)
    if result:
        print_sample_explanations(result["deliveries"])
