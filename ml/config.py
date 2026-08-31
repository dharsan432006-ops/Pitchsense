"""
PitchSense — ML Configuration

Central configuration for data paths, model parameters, and feature definitions.
"""

from pathlib import Path

# Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_INTERIM = PROJECT_ROOT / "data" / "interim"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
ARTIFACTS_DIR = PROJECT_ROOT / "ml" / "artifacts"

# Dataset
DATA_FILE = DATA_RAW / "IPL.csv"

# Random seed for reproducibility
RANDOM_SEED = 42

# Prediction definition
# The probability that the team currently batting will win the match.

# Second-innings MVP feature set (to be confirmed after data audit)
MINIMUM_FEATURES = [
    "current_score",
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

# Categorical features (to be encoded via target/one-hot encoding)
# Note: match_phase is excluded because it uses ordinal encoding
# via MATCH_PHASE_MAP and lives in MINIMUM_FEATURES.
CATEGORICAL_FEATURES = [
    "batting_team",
    "bowling_team",
    "venue",
]

# Match phases (numeric mapping for ordinal encoding)
MATCH_PHASE_MAP = {
    "powerplay": 0,     # Overs 1-6
    "middle": 1,        # Overs 7-15
    "death": 2,         # Overs 16-20
}

# Match-phase over boundaries
POWERPLAY_CUTOFF = 6
MIDDLE_OVERS_CUTOFF = 16  # overs 7-15 are middle overs
