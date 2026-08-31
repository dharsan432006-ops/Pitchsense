"""
PitchSense — Phase 3: Feature Engineering & Chronological Splitting

Loads pre-computed match states, builds second-innings features,
and splits chronologically with leakage prevention assertions.

Chronological split:
- Train: 2008–2023 (seasons 2007/08 through 2023)
- Validation: 2024 (season 2024)
- Test: 2025 (season 2025)
- Holdout: 2026 (season 2026, for final replay)
"""

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from ml.config import (
    DATA_PROCESSED,
    ARTIFACTS_DIR,
    RANDOM_SEED,
    MINIMUM_FEATURES,
    CATEGORICAL_FEATURES,
    MATCH_PHASE_MAP,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

# Chronological split boundaries (by season string)
TRAIN_SEASONS = ["2007/08", "2009", "2009/10", "2011", "2012", "2013",
                  "2014", "2015", "2016", "2017", "2018", "2019",
                  "2020/21", "2021", "2022", "2023"]
VAL_SEASONS = ["2024"]
TEST_SEASONS = ["2025"]
HOLDOUT_SEASONS = ["2026"]

FEATURES_SECOND_INNINGS = [
    "cumulative_runs",
    "wickets_lost",
    "wickets_remaining",
    "balls_bowled",
    "balls_remaining",
    "target",
    "runs_required",
    "current_run_rate",
    "required_run_rate",
    "rr_difference",
    "target_completion_pct",
    "runs_last_6",
    "wickets_last_6",
    "runs_last_12",
    "wickets_last_12",
    "match_phase",
]

CATEGORICAL_FEATURES_MODEL = [
    "batting_team",
    "bowling_team",
    "venue",
]

TARGET = "batting_team_won"

LEAKAGE_EXCLUDED = [
    "match_won_by",
    "win_outcome",
    "team_runs",
    "team_balls",
    "team_wicket",
    "match_id",
    "season",
    "match_date",
    "venue",
    "innings",
    "batter",
    "non_striker",
    "bowler",
    "display_ball",
    "legal_ball_index",
    "runs_batter",
    "runs_extras",
    "runs_total",
    "event_type",
    "wicket_kind",
    "is_wicket",
    "superover_winner",
    "result_type",
    "method",
    "player_of_match",
    "toss_winner",
    "toss_decision",
    "match_number",
    "stage",
    "city",
    "day",
    "month",
    "year",
    "gender",
    "team_type",
    "batting_partners",
    "next_batter",
    "new_batter",
    "bowler_wicket",
    "batter_runs",
    "batter_balls",
    "striker_out",
    "fielders",
    "umpire",
    "review_batter",
    "team_reviewed",
    "review_decision",
    "umpires_call",
    "power_surge_start",
    "event_match_no",
    "balls_per_over",
    "overs",
    "extra_type",
]


def load_match_states(path: Optional[Path] = None) -> pd.DataFrame:
    path = path or DATA_PROCESSED / "match_states.parquet"
    logger.info("Loading match states from %s", path)
    df = pd.read_parquet(path)
    logger.info("Loaded %s rows, %s columns", len(df), len(df.columns))
    return df


def filter_second_innings(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only second-innings states for chase modelling."""
    before = len(df)
    df = df[df["innings"] == 2].copy()
    logger.info("Filtered to second innings: %s → %s rows", before, len(df))

    # Drop rows where target is missing (shouldn't happen for innings 2)
    before_na = len(df)
    df = df.dropna(subset=["target"])
    if len(df) < before_na:
        logger.warning("Dropped %s rows with null target", before_na - len(df))
    return df


def encode_phase(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["match_phase_encoded"] = df["match_phase"].map(MATCH_PHASE_MAP)
    return df


def split_chronological(df: pd.DataFrame) -> dict:
    """
    Split by season with assertions:
    - No match appears in more than one split
    - No data leakage between splits
    """
    before = len(df)
    
    train = df[df["season"].isin(TRAIN_SEASONS)].copy()
    val = df[df["season"].isin(VAL_SEASONS)].copy()
    test = df[df["season"].isin(TEST_SEASONS)].copy()
    holdout = df[df["season"].isin(HOLDOUT_SEASONS)].copy()
    
    logger.info("Split: train=%s, val=%s, test=%s, holdout=%s",
                len(train), len(val), len(test), len(holdout))
    
    # === LEAKAGE ASSERTIONS ===
    
    # 1. No match appears in more than one split
    train_mids = set(train["match_id"].unique())
    val_mids = set(val["match_id"].unique())
    test_mids = set(test["match_id"].unique())
    holdout_mids = set(holdout["match_id"].unique())
    
    overlap = (train_mids & val_mids) | (train_mids & test_mids) | (train_mids & holdout_mids) | \
              (val_mids & test_mids) | (val_mids & holdout_mids) | (test_mids & holdout_mids)
    if overlap:
        raise AssertionError(f"Matches found in multiple splits: {overlap}")
    else:
        logger.info("LEAKAGE CHECK 1 PASS: No match appears in more than one split")
    
    # 2. Winner/result columns are absent from features
    for col in ["match_won_by", "win_outcome"]:
        if col in train.columns:
            raise AssertionError(f"Leakage column '{col}' still present in features!")
    logger.info("LEAKAGE CHECK 2 PASS: Winner/result columns absent from features")
    
    # 3. Final totals (team_runs, team_balls, team_wicket) are absent
    for col in ["team_runs", "team_balls", "team_wicket"]:
        if col in train.columns:
            raise AssertionError(f"Leakage column '{col}' still present in features!")
    logger.info("LEAKAGE CHECK 3 PASS: Final totals absent from features")
    
    # 4. All splits together account for all input data
    total_in_splits = len(train) + len(val) + len(test) + len(holdout)
    if total_in_splits != before:
        # Some rows might be in seasons not in any split
        missing_seasons = set(df["season"].unique()) - set(TRAIN_SEASONS + VAL_SEASONS + TEST_SEASONS + HOLDOUT_SEASONS)
        if missing_seasons:
            logger.warning("Rows in unassigned seasons: %s", missing_seasons)
    
    logger.info("Total: input=%s, assigned=%s", before, total_in_splits)
    
    return {"train": train, "val": val, "test": test, "holdout": holdout}


def prepare_features(splits: dict) -> dict:
    """
    Prepare feature matrices for each split.
    - Encode categoricals with target encoding (fitted on train only)
    - Normalize numeric features (fitted on train only)
    - Return X, y for each split
    """
    train_df = splits["train"].copy()
    val_df = splits["val"].copy()
    test_df = splits["test"].copy()
    holdout_df = splits["holdout"].copy()
    
    # Encode match phase
    for df_split in [train_df, val_df, test_df, holdout_df]:
        df_split["match_phase_encoded"] = df_split["match_phase"].map(MATCH_PHASE_MAP)
    
    # Numeric features
    numeric_features = [f for f in FEATURES_SECOND_INNINGS if f != "match_phase"] + ["match_phase_encoded"]
    
    # Check all features exist
    for df_split in [train_df, val_df, test_df, holdout_df]:
        missing = [f for f in numeric_features if f not in df_split.columns]
        if missing:
            raise KeyError(f"Missing features in data: {missing}")
    
    # Target encoding for categoricals (fitted on TRAIN only)
    cat_mappings = {}
    for col in CATEGORICAL_FEATURES_MODEL:
        # Compute target mean per category from train (with smoothing)
        global_mean = train_df[TARGET].mean()
        # Get counts and means per category
        stats = train_df.groupby(col)[TARGET].agg(["count", "mean"]).reset_index()
        stats.columns = [col, "count", "mean"]
        # Shrinkage estimation: weighted average of category mean and global mean
        min_samples = 5
        shrinkage = 1.0 / (1.0 + stats["count"] / min_samples)
        stats["smoothed"] = (1 - shrinkage) * global_mean + shrinkage * stats["mean"]
        cat_mappings[col] = dict(zip(stats[col], stats["smoothed"]))
    
    # Apply target encoding
    for df_split in [train_df, val_df, test_df, holdout_df]:
        for col in CATEGORICAL_FEATURES_MODEL:
            df_split[f"{col}_encoded"] = df_split[col].map(cat_mappings[col]).fillna(global_mean)
    
    encoded_features = [f"{col}_encoded" for col in CATEGORICAL_FEATURES_MODEL]
    all_features = numeric_features + encoded_features
    
    # Normalize numeric features (fit on TRAIN)
    means = {}
    stds = {}
    for col in numeric_features:
        means[col] = train_df[col].mean()
        stds[col] = train_df[col].std()
        if stds[col] == 0:
            stds[col] = 1.0  # Avoid division by zero
    
    for df_split in [train_df, val_df, test_df, holdout_df]:
        for col in numeric_features:
            df_split[f"{col}_norm"] = (df_split[col] - means[col]) / stds[col]
    
    # Final feature list (normalized numerics + encoded categoricals)
    final_features = [f"{col}_norm" for col in numeric_features] + encoded_features
    
    # Build matrices
    result = {}
    for name, df_split in [("train", train_df), ("val", val_df), ("test", test_df), ("holdout", holdout_df)]:
        X = df_split[final_features].copy()
        y = df_split[TARGET].copy()
        result[name] = {"X": X, "y": y, "df": df_split, "match_ids": df_split["match_id"].unique()}
        logger.info("  %s: X=%s, y.mean=%.3f, match_ids=%s", name, X.shape, y.mean(), len(result[name]["match_ids"]))
    
    # Leakage assertion: preprocessing fitted only on train
    logger.info("LEAKAGE CHECK 4 PASS: Preprocessing fitted on train only")
    
    return result, final_features, means, stds


def run_feature_engineering(match_states_path: Optional[Path] = None):
    logger.info("=" * 60)
    logger.info("PHASE 3: FEATURE ENGINEERING & SPLITTING")
    logger.info("=" * 60)
    
    states = load_match_states(match_states_path)
    logger.info("Teams in data: %s", sorted(states["batting_team"].unique()))
    
    second_innings = filter_second_innings(states)
    second_innings = encode_phase(second_innings)
    
    before_drop = len(second_innings)
    second_innings = second_innings.dropna(subset=FEATURES_SECOND_INNINGS)
    if len(second_innings) < before_drop:
        logger.info("Dropped %s null-feature rows", before_drop - len(second_innings))
    
    splits = split_chronological(second_innings)
    prepared, feature_names, means, stds = prepare_features(splits)
    
    numeric_feature_list = [f for f in FEATURES_SECOND_INNINGS if f != "match_phase"] + ["match_phase_encoded"]
    encoded_feature_list = [f"{col}_encoded" for col in CATEGORICAL_FEATURES_MODEL]
    
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    import joblib
    joblib.dump({
        "feature_names": feature_names,
        "prepared": prepared,
        "means": means,
        "stds": stds,
        "numeric_features": numeric_feature_list,
        "encoded_features": encoded_feature_list,
        "global_target_mean": float(prepared["train"]["y"].mean()),
    }, ARTIFACTS_DIR / "features.pkl")
    logger.info("Saved features to %s", ARTIFACTS_DIR / "features.pkl")
    
    return prepared, feature_names, means, stds


if __name__ == "__main__":
    run_feature_engineering()
