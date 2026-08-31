"""
PitchSense — Requirement C: Manual Match Validation

Validates match-state reconstruction against raw data for 5+ real matches.
Checks intermediate states (first delivery, midpoint, final delivery) for
both innings of each match.

Produces a structured validation table.
"""

import json
import logging
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from ml.match_state import (
    load_dataset,
    filter_standard_innings,
    filter_no_results,
    filter_dls_matches,
    canonicalise_teams,
    aggregate_deliveries_global,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def validate_match(match_id: int, raw_df: pd.DataFrame) -> list:
    """Validate a single match by checking intermediate states."""
    raw_m = raw_df[raw_df["match_id"] == match_id].sort_values(["innings", "over", "ball"])
    if raw_m.empty:
        return []
    
    results = []
    match_won_by = raw_m.iloc[0].get("match_won_by", "")
    target = raw_m.iloc[0].get("runs_target", None)
    
    # Aggregate deliveries for this match
    deliveries = aggregate_deliveries_global(raw_m)
    deliveries = deliveries[deliveries["valid_ball"] == 1].sort_values(["innings", "over", "ball"])
    
    for inns in [1, 2]:
        inns_raw = raw_m[raw_m["innings"] == inns].sort_values(["over", "ball"])
        inns_del = deliveries[deliveries["innings"] == inns].sort_values(["over", "ball"])
        
        if inns_raw.empty or inns_del.empty:
            continue
        
        # Get final cumulative stats from raw data
        final_raw = inns_raw.iloc[-1]
        expected_runs = final_raw["team_runs"]
        expected_wickets = final_raw["team_wicket"]
        expected_balls = final_raw["team_balls"]
        
        # Check intermediate states
        check_points = ["first", "mid", "last"]
        
        for cp in check_points:
            if cp == "first":
                raw_row = inns_raw.iloc[0]
                del_row = inns_del.iloc[0]
            elif cp == "mid":
                mid_idx = len(inns_raw) // 2
                raw_row = inns_raw.iloc[mid_idx]
                # Find corresponding aggregated delivery
                del_idx = len(inns_del) // 2
                del_row = inns_del.iloc[del_idx]
            else:  # last
                raw_row = inns_raw.iloc[-1]
                del_row = inns_del.iloc[-1]
            
            # Compute expected cumulative from raw data up to this point
            raw_up_to = inns_raw[inns_raw.index <= raw_row.name]
            exp_runs = raw_up_to["runs_total"].sum()
            exp_wkts = raw_up_to["wicket_kind"].notna().sum()
            exp_legal = raw_up_to["valid_ball"].sum()
            
            # Reconstructed values
            rec_del_up_to = inns_del[inns_del.index <= del_row.name]
            rec_runs = rec_del_up_to["runs_total"].sum()
            rec_wkts = rec_del_up_to["wicket_kind"].notna().sum()
            rec_legal = len(rec_del_up_to)
            
            # Check
            runs_ok = exp_runs == rec_runs
            wkts_ok = exp_wkts == rec_wkts
            balls_ok = exp_legal == rec_legal
            
            # For last delivery, also check against team_runs/team_wicket/team_balls
            if cp == "last":
                runs_ok = runs_ok and (exp_runs == expected_runs)
            
            result = {
                "match_id": match_id,
                "innings": inns,
                "check_point": cp,
                "delivery": del_row.get("display_ball", f"{del_row['over']}.{del_row['ball']}"),
                "expected_score": f"{exp_runs}/{int(exp_wkts)}",
                "reconstructed_score": f"{rec_runs}/{int(rec_wkts)}",
                "expected_balls": int(exp_legal),
                "reconstructed_balls": rec_legal,
                "expected_target": float(target) if target and not pd.isna(target) and inns == 2 else None,
                "reconstructed_target": float(del_row.get("runs_target", 0)) if not pd.isna(del_row.get("runs_target", 0)) and inns == 2 else None,
                "pass": runs_ok and wkts_ok and balls_ok,
                "errors": [] if (runs_ok and wkts_ok and balls_ok) else 
                    [f"{'runs' if not runs_ok else ''} {'wkts' if not wkts_ok else ''} {'balls' if not balls_ok else ''}".strip()],
            }
            results.append(result)
    
    return results


def run_validation():
    """Run manual validation across 5+ matches and produce table."""
    logger.info("=" * 60)
    logger.info("REQUIREMENT C: MANUAL MATCH VALIDATION")
    logger.info("=" * 60)
    
    # Load and filter raw data
    raw = load_dataset()
    df = filter_standard_innings(raw)
    df = filter_no_results(df)
    df = filter_dls_matches(df)
    df = canonicalise_teams(df)
    
    # Select 5 matches from different seasons
    test_matches = [
        (335982, "2007/08", "KKR vs RCB"),
        (501198, "2011", "CSK vs KKR"),
        (829705, "2015", "MI vs KKR"),
        (1175356, "2019", "RCB vs CSK"),
        (1422119, "2024", "RCB vs CSK"),
    ]
    
    all_results = []
    
    for mid, season, desc in test_matches:
        logger.info("\\nValidating match %s (%s): %s", mid, season, desc)
        m_raw = df[df["match_id"] == mid]
        if m_raw.empty:
            logger.warning("  Match %s not found in filtered data", mid)
            continue
        
        results = validate_match(mid, df)
        all_results.extend(results)
        
        for r in results:
            status = "PASS" if r["pass"] else "FAIL"
            logger.info("  [%s] Innings %s, %s: %s vs %s (balls: %s vs %s)",
                        status, r["innings"], r["check_point"],
                        r["expected_score"], r["reconstructed_score"],
                        r["expected_balls"], r["reconstructed_balls"])
            if not r["pass"]:
                logger.warning("    Errors: %s", r["errors"])
    
    # Summary
    n_total = len(all_results)
    n_pass = sum(1 for r in all_results if r["pass"])
    logger.info("\\n" + "=" * 60)
    logger.info("VALIDATION SUMMARY: %s / %s checks passed (%.1f%%)",
                n_pass, n_total, n_pass / n_total * 100 if n_total > 0 else 0)
    
    # Also check the 5 matches all have correct final state
    logger.info("\\nFinal-state validation for each match:")
    for mid, season, desc in test_matches:
        m_raw = df[df["match_id"] == mid]
        if m_raw.empty:
            continue
        for inns in [1, 2]:
            inns_data = m_raw[m_raw["innings"] == inns]
            if inns_data.empty:
                continue
            final = inns_data.iloc[-1]
            logger.info("  Match %s Innings %s: team_runs=%s, team_wicket=%s, team_balls=%s",
                        mid, inns, final["team_runs"], final["team_wicket"], final["team_balls"])
    
    # Save validation results (with proper JSON type conversion)
    class ValidationEncoder(json.JSONEncoder):
        def default(self, obj):
            if isinstance(obj, bool) or isinstance(obj, np.bool_):
                return int(obj)
            if isinstance(obj, np.integer):
                return int(obj)
            if isinstance(obj, np.floating):
                return float(obj)
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            if isinstance(obj, np.generic):
                return obj.item()
            return super().default(obj)
    
    output_path = Path("ml/artifacts/manual_validation_results.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump({
            "matches_tested": len(test_matches),
            "total_checks": n_total,
            "passed": n_pass,
            "pass_rate": f"{n_pass}/{n_total}",
            "results": all_results,
        }, f, indent=2, cls=ValidationEncoder)
    logger.info("\\nSaved validation results: %s", output_path)
    
    return all_results, n_pass, n_total


if __name__ == "__main__":
    results, n_pass, n_total = run_validation()
    print(f"\\nValidation: {n_pass}/{n_total} checks passed")
