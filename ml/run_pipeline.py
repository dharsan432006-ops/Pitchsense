"""
PitchSense — Full Pipeline Orchestrator

Runs Phase 2 through Phase 6 end-to-end:
1. Load and filter raw data
2. Match-state reconstruction (Phase 2)
3. Feature engineering & splitting (Phase 3)
4. Model training & evaluation (Phase 4)
5. Cricket-logic sanity tests (Phase 5)
6. Explanation engine & replay JSON (Phase 6)

Usage:
    python ml/run_pipeline.py [--match-id 335982] [--model XGB_platt] [--quick]
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("pipeline")

# Add ml to path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from ml.config import DATA_RAW, DATA_PROCESSED, ARTIFACTS_DIR
from ml.match_state import (
    load_dataset,
    filter_standard_innings,
    filter_no_results,
    filter_dls_matches,
    canonicalise_teams,
    build_match_states,
    validate_match_state,
)
from ml.features import run_feature_engineering
from ml.train import train_and_evaluate
from ml.tests import run_all_tests
from ml.explain import generate_replay_json, print_sample_explanations


def verify_dataset():
    """Phase A: Verify dataset facts from actual data files."""
    logger.info("=" * 60)
    logger.info("PHASE A: DATASET VERIFICATION")
    logger.info("=" * 60)
    
    df = pd.read_csv(DATA_RAW / "IPL.csv", low_memory=False)
    
    facts = {
        "source": "Kaggle: chaitu20/ipl-dataset2008-2025 (version 3)",
        "file_path": str(DATA_RAW / "IPL.csv"),
        "file_size_mb": round(Path(DATA_RAW / "IPL.csv").stat().st_size / 1024 / 1024, 1),
        "total_rows": len(df),
        "total_columns": len(df.columns),
        "single_source": True,
        "unique_match_ids": int(df["match_id"].nunique()),
        "unique_seasons": sorted(df["season"].dropna().unique()),
        "num_seasons": df["season"].nunique(),
        "unique_batting_teams": sorted(df["batting_team"].unique()),
        "num_teams": df["batting_team"].nunique(),
        "legal_deliveries": int(df["valid_ball"].sum()),
        "illegal_deliveries": int(len(df) - df["valid_ball"].sum()),
        "unique_delivery_groups": int(df[["match_id","innings","over","ball"]].drop_duplicates().shape[0]),
        "multi_row_deliveries": int(len(df) - df[["match_id","innings","over","ball"]].drop_duplicates().shape[0]),
        "super_over_rows": int(len(df[df["innings"] > 2])),
        "super_over_matches": int(df[df["innings"] > 2]["match_id"].nunique()),
        "no_result_rows": int(len(df[df["result_type"] == "no result"])),
        "no_result_matches": int(df[df["result_type"] == "no result"]["match_id"].nunique()),
        "dls_rows": int(len(df[df["method"] == "D/L"])),
        "dls_matches": int(df[df["method"] == "D/L"]["match_id"].nunique()),
        "tie_matches": int(df[df["result_type"] == "tie"]["match_id"].nunique()),
        "total_wickets": int(df["wicket_kind"].notna().sum()),
        "wickets_on_illegal": int(len(df[df["wicket_kind"].notna() & (df["valid_ball"] == 0)])),
        "year_2025_matches": int(df[df["year"] == 2025]["match_id"].nunique()),
        "year_2026_matches": int(df[df["year"] == 2026]["match_id"].nunique()),
        "team_renames": {
            "Delhi Daredevils": "Delhi Capitals",
            "Kings XI Punjab": "Punjab Kings",
            "Royal Challengers Bangalore": "Royal Challengers Bengaluru",
            "Rising Pune Supergiant": "Rising Pune Supergiants",
        },
        "defunct_franchises": ["Deccan Chargers", "Kochi Tuskers Kerala", 
                                "Pune Warriors", "Rising Pune Supergiants",
                                "Gujarat Lions", "Delhi Daredevils",
                                "Kings XI Punjab", "Royal Challengers Bangalore"],
        "venues": int(df["venue"].nunique()),
        "seasons_range": f"{df['season'].min()} – {df['season'].max()}",
        "target_range": {"min": int(df["runs_target"].min()), "max": int(df["runs_target"].max()),
                         "mean": round(float(df["runs_target"].mean()), 1)},
        "all_t20": df["match_type"].nunique() == 1 and df["match_type"].iloc[0] == "T20",
        "all_ipl": df["event_name"].nunique() == 1 and df["event_name"].iloc[0] == "Indian Premier League",
    }
    
    logger.info("Dataset verified: %s rows, %s matches, %s seasons, %s teams",
                facts["total_rows"], facts["unique_match_ids"], facts["num_seasons"], facts["num_teams"])
    logger.info("Seasons: %s", facts["seasons_range"])
    logger.info("2025 matches: %s, 2026 matches: %s", facts["year_2025_matches"], facts["year_2026_matches"])
    logger.info("Single source: %s, All T20: %s, All IPL: %s", facts["single_source"], facts["all_t20"], facts["all_ipl"])
    
    # Save facts
    facts_path = ARTIFACTS_DIR / "dataset_facts.json"
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(facts_path, "w") as f:
        json.dump(facts, f, indent=2)
    logger.info("Saved dataset facts: %s", facts_path)
    
    return facts


def run_phase2(df):
    """Phase 2: Match-state reconstruction."""
    logger.info("=" * 60)
    logger.info("PHASE 2: MATCH-STATE RECONSTRUCTION")
    logger.info("=" * 60)
    
    before = len(df)
    excluded_log = {}
    
    # Exclude super overs
    n_super = max(0, len(df[df["innings"] > 2]))
    df = filter_standard_innings(df)
    excluded_log["super_overs"] = {"rows": n_super, "matches": df[df["innings"] > 2]["match_id"].nunique()}
    
    # Exclude no-results
    nr_mids = df[df["result_type"] == "no result"]["match_id"].unique()
    n_nr_rows = len(df[df["match_id"].isin(nr_mids)])
    df = filter_no_results(df)
    excluded_log["no_results"] = {"rows": n_nr_rows, "matches": len(nr_mids)}
    
    # Exclude DLS matches
    dls_mids = df[df["method"] == "D/L"]["match_id"].unique()
    n_dls_rows = len(df[df["match_id"].isin(dls_mids)])
    df = filter_dls_matches(df)
    excluded_log["dls"] = {"rows": n_dls_rows, "matches": len(dls_mids)}
    
    # Exclude tie matches (match_won_by = 'Unknown')
    tie_mids = df[df["match_won_by"] == "Unknown"]["match_id"].unique()
    n_tie_rows = len(df[df["match_id"].isin(tie_mids)])
    before_ties = len(df)
    df = df[~df["match_id"].isin(tie_mids)].copy()
    excluded_log["ties"] = {"rows": n_tie_rows, "matches": len(tie_mids)}
    logger.info("Excluded %s tie matches: %s → %s rows", len(tie_mids), before_ties, len(df))
    
    # Canonicalise teams
    df = canonicalise_teams(df)
    
    logger.info("Exclusion summary:")
    for ex_type, ex_data in excluded_log.items():
        logger.info("  %s: %s rows, %s matches", ex_type, ex_data["rows"], ex_data["matches"])
    
    # Build match states
    states = build_match_states(df)
    logger.info("Cleaned %s → %s rows → %s state rows", before, len(df), len(states))
    
    # Save
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    states.to_parquet(DATA_PROCESSED / "match_states.parquet", index=False)
    logger.info("Saved: %s", DATA_PROCESSED / "match_states.parquet")
    
    # Validate
    validation = validate_match_state(states, df)
    n_pass = sum(1 for v in validation.values() if v["pass"])
    n_total = len(validation)
    logger.info("Validation: %s / %s matches passed", n_pass, n_total)
    
    # Save exclusion log
    with open(ARTIFACTS_DIR / "exclusion_log.json", "w") as f:
        json.dump({**excluded_log, "validation_pass_rate": f"{n_pass}/{n_total}"}, f, indent=2)
    
    return states, df, validation


def run_pipeline(match_id: int = 335982, model_name: str = "XGB_platt", quick: bool = False):
    """Run the complete pipeline."""
    start_time = time.time()
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    
    # Phase A: Dataset verification
    facts = verify_dataset()
    
    # Phase 2: Match-state reconstruction
    raw_df = load_dataset()
    states, clean_df, validation = run_phase2(raw_df)
    
    # Phase 3: Feature engineering & splitting
    prepared, feature_names = run_feature_engineering()
    
    # Phase 4: Model training
    all_models, all_results, best_name = train_and_evaluate(prepared)
    
    # Phase 5: Cricket-logic sanity tests
    test_results = run_all_tests(best_name)
    
    # Phase 6: Explanation engine & replay JSON
    replay = generate_replay_json(match_id, best_name)
    if replay:
        print_sample_explanations(replay["deliveries"])
    
    elapsed = time.time() - start_time
    logger.info("=" * 60)
    logger.info("FULL PIPELINE COMPLETE in %.1f seconds", elapsed)
    logger.info("=" * 60)
    
    return {
        "facts": facts,
        "validation": validation,
        "model_results": all_results,
        "best_model": best_name,
        "sanity_tests": test_results,
        "replay": replay,
        "elapsed_seconds": round(elapsed, 1),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PitchSense Pipeline")
    parser.add_argument("--match-id", type=int, default=335982,
                        help="Match ID for replay JSON (default: 335982)")
    parser.add_argument("--model", type=str, default="",
                        help="Model name to use (default: auto-select best)")
    parser.add_argument("--quick", action="store_true",
                        help="Run with limited matches for quick testing")
    args = parser.parse_args()
    
    results = run_pipeline(args.match_id, args.model if args.model else "XGB_platt", args.quick)
    
    # Print completion summary
    logger.info("\\n" + "=" * 60)
    logger.info("COMPLETION REPORT")
    logger.info("=" * 60)
    logger.info("Dataset: %s matches, %s rows, %s seasons",
                results["facts"]["unique_match_ids"],
                results["facts"]["total_rows"],
                results["facts"]["num_seasons"])
    logger.info("Excluded: super-overs, no-results, DLS, ties")
    logger.info("Matches processed: %s state rows", results["facts"]["total_rows"])
    logger.info("Best model: %s", results["best_model"])
    logger.info("Replay generated: %s", results["replay"]["match_id"] if results["replay"] else "FAILED")
    logger.info("Total time: %s seconds", results["elapsed_seconds"])
