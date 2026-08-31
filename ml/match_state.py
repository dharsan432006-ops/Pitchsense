"""
PitchSense — Phase 2: Match-State Reconstruction

Converts raw IPL ball-by-ball data into normalized match-state rows,
one per legal delivery, with all state fields for modelling.

Performance: Multi-row deliveries (wide + legal ball) are aggregated
globally via a single vectorized groupby, not per-match.
"""

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from ml.config import (
    DATA_FILE,
    DATA_PROCESSED,
    POWERPLAY_CUTOFF,
    MIDDLE_OVERS_CUTOFF,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

BALLS_PER_OVER = 6
MAX_OVERS = 20
MAX_BALLS = MAX_OVERS * BALLS_PER_OVER

TEAM_RENAME_MAP = {
    "Delhi Daredevils": "Delhi Capitals",
    "Kings XI Punjab": "Punjab Kings",
    "Rising Pune Supergiant": "Rising Pune Supergiants",
    "Royal Challengers Bangalore": "Royal Challengers Bengaluru",
}

NON_WICKET_DISMISSALS = {"retired hurt"}


@dataclass
class MatchStateRow:
    match_id: int
    season: str
    match_date: str
    venue: str
    innings: int
    batting_team: str
    bowling_team: str
    over: int
    ball: int
    display_ball: str
    legal_ball_index: int
    batter: str
    non_striker: str
    bowler: str
    runs_batter: int
    runs_extras: int
    runs_total: int
    cumulative_runs: int
    wickets_lost: int
    wickets_remaining: int
    balls_bowled: int
    balls_remaining: int
    current_run_rate: float
    target: Optional[float]
    runs_required: Optional[float]
    required_run_rate: Optional[float]
    rr_difference: Optional[float]
    target_completion_pct: Optional[float]
    runs_last_6: int = 0
    wickets_last_6: int = 0
    runs_last_12: int = 0
    wickets_last_12: int = 0
    match_phase: str = ""
    event_type: str = ""
    wicket_kind: Optional[str] = None
    is_wicket: bool = False
    batting_team_won: Optional[int] = None


# ---------------------------------------------------------------------------
#  Loading & filtering
# ---------------------------------------------------------------------------


def load_dataset(path: Path = DATA_FILE) -> pd.DataFrame:
    logger.info("Loading dataset from %s", path)
    df = pd.read_csv(path, low_memory=False)
    logger.info("Loaded %s rows, %s columns", len(df), len(df.columns))
    return df


def filter_standard_innings(df: pd.DataFrame) -> pd.DataFrame:
    before = len(df)
    df = df[df["innings"].isin([1, 2])].copy()
    logger.info("Excluded super overs: %s → %s rows", before, len(df))
    return df


def filter_no_results(df: pd.DataFrame) -> pd.DataFrame:
    nr = df.loc[df["result_type"] == "no result", "match_id"].unique()
    before = len(df)
    df = df[~df["match_id"].isin(nr)].copy()
    logger.info("Excluded %s no-result matches: %s → %s rows", len(nr), before, len(df))
    return df


def filter_dls_matches(df: pd.DataFrame) -> pd.DataFrame:
    dls = df.loc[df["method"] == "D/L", "match_id"].unique()
    before = len(df)
    df = df[~df["match_id"].isin(dls)].copy()
    if len(dls) > 0:
        logger.info("Excluded %s DLS matches: %s → %s rows", len(dls), before, len(df))
    return df


def canonicalise_teams(df: pd.DataFrame) -> pd.DataFrame:
    for col in ["batting_team", "bowling_team", "match_won_by", "toss_winner"]:
        if col in df.columns:
            df[col] = df[col].replace(TEAM_RENAME_MAP)
    return df


# ---------------------------------------------------------------------------
#  Global delivery aggregation (fast, vectorized)
# ---------------------------------------------------------------------------


def aggregate_deliveries_global(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate multi-row deliveries globally across the entire dataset.
    Each (match_id, innings, over, ball) group becomes one delivery row.

    Returns a DataFrame with one row per delivery group.
    """
    gp = df.groupby(["match_id", "innings", "over", "ball"], sort=False)

    # Vectorized aggregations
    agg = gp.agg(
        batting_team=("batting_team", "first"),
        bowling_team=("bowling_team", "first"),
        batter=("batter", "first"),
        non_striker=("non_striker", "first"),
        bowler=("bowler", "first"),
        runs_total=("runs_total", "sum"),
        runs_batter=("runs_batter", "max"),
        runs_extras=("runs_extras", "sum"),
        valid_ball=("valid_ball", "max"),  # 1 if any row is legal
        runs_target=("runs_target", "first"),
        match_won_by=("match_won_by", "first"),
        date=("date", "first"),
        season=("season", "first"),
        venue=("venue", "first"),
    ).reset_index()

    # Wicket kind: non-null values excluding retired hurt
    def _wicket_kind(s: pd.Series) -> Optional[str]:
        for v in s.dropna():
            if v not in NON_WICKET_DISMISSALS:
                return v
        return None

    wk = gp["wicket_kind"].apply(_wicket_kind).reset_index(name="wicket_kind")
    agg["wicket_kind"] = wk["wicket_kind"]

    # Extra type: comma-joined unique extras
    def _extra_type(s: pd.Series) -> str:
        vals = s.dropna().unique()
        vals = [v for v in vals if v != ""]
        return ",".join(vals) if vals else ""

    et = gp["extra_type"].apply(_extra_type).reset_index(name="extra_type")
    agg["extra_type"] = et["extra_type"]

    return agg


# ---------------------------------------------------------------------------
#  State reconstruction from aggregated deliveries
# ---------------------------------------------------------------------------


def classify_event(runs_total: int, is_wicket: bool) -> str:
    if is_wicket:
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
    elif runs_total >= 6:
        return "six"
    return "other"


def compute_phase(over: int) -> str:
    if over < POWERPLAY_CUTOFF:
        return "powerplay"
    elif over < MIDDLE_OVERS_CUTOFF:
        return "middle"
    else:
        return "death"


def reconstruct_match(deliveries: pd.DataFrame) -> list[MatchStateRow]:
    """
    Build state rows from pre-aggregated deliveries for one match.
    `deliveries` is a DataFrame already aggregated and filtered to legal balls.
    """
    if deliveries.empty:
        return []

    meta = deliveries.iloc[0]
    match_id = int(meta["match_id"])
    season = str(meta.get("season", ""))
    match_date = str(meta.get("date", ""))
    venue = str(meta.get("venue", ""))
    winner = str(meta.get("match_won_by", ""))

    rows: list[MatchStateRow] = []

    for inns in [1, 2]:
        inns_df = deliveries[deliveries["innings"] == inns].sort_values(["over", "ball"])
        if inns_df.empty:
            continue

        cum_runs = 0
        cum_wickets = 0
        legal_ball_count = 0
        innings_over = False

        recent_runs_6: list[int] = []
        recent_wickets_6: list[int] = []
        recent_runs_12: list[int] = []
        recent_wickets_12: list[int] = []

        target_series = inns_df["runs_target"].dropna()
        target_val: Optional[float] = float(target_series.iloc[0]) if not target_series.empty else None

        for _, d in inns_df.iterrows():
            if innings_over:
                break

            runs_total = int(d["runs_total"])
            is_wicket = pd.notna(d.get("wicket_kind"))

            cum_runs += runs_total
            if is_wicket:
                cum_wickets += 1

            if cum_wickets >= 10:
                innings_over = True
            if inns == 2 and target_val is not None and cum_runs >= target_val:
                innings_over = True

            legal_ball_count += 1
            balls_bowled = legal_ball_count
            balls_remaining = MAX_BALLS - legal_ball_count
            wickets_remaining = 10 - cum_wickets

            crr = (cum_runs / balls_bowled * BALLS_PER_OVER) if balls_bowled > 0 else 0.0

            runs_required: Optional[float] = None
            rrr: Optional[float] = None
            rr_diff: Optional[float] = None
            target_pct: Optional[float] = None
            if target_val is not None and inns == 2:
                runs_required = max(0.0, target_val - cum_runs)
                rrr = (runs_required / balls_remaining * BALLS_PER_OVER) if balls_remaining > 0 else 0.0
                rr_diff = round(rrr - crr, 2)
                target_pct = round(cum_runs / target_val * 100, 1) if target_val > 0 else 0.0

            # Rolling windows (state BEFORE this ball)
            r6 = sum(recent_runs_6)
            w6 = sum(recent_wickets_6)
            r12 = sum(recent_runs_12)
            w12 = sum(recent_wickets_12)

            recent_runs_6.append(runs_total)
            recent_wickets_6.append(1 if is_wicket else 0)
            recent_runs_12.append(runs_total)
            recent_wickets_12.append(1 if is_wicket else 0)
            if len(recent_runs_6) > 6:
                recent_runs_6.pop(0)
                recent_wickets_6.pop(0)
            if len(recent_runs_12) > 12:
                recent_runs_12.pop(0)
                recent_wickets_12.pop(0)

            over = int(d["over"])
            ball = int(d["ball"])
            phase = compute_phase(over)
            event_type = classify_event(runs_total, is_wicket)

            batting_team = str(d.get("batting_team", ""))
            bat_won: Optional[int] = None
            if winner and batting_team:
                bat_won = 1 if winner == batting_team else 0

            rows.append(MatchStateRow(
                match_id=match_id,
                season=season,
                match_date=match_date,
                venue=venue,
                innings=inns,
                batting_team=batting_team,
                bowling_team=str(d.get("bowling_team", "")),
                over=over,
                ball=ball,
                display_ball=f"{over}.{ball}",
                legal_ball_index=legal_ball_count,
                batter=str(d.get("batter", "")),
                non_striker=str(d.get("non_striker", "")),
                bowler=str(d.get("bowler", "")),
                runs_batter=int(d.get("runs_batter", 0)),
                runs_extras=int(d.get("runs_extras", 0)),
                runs_total=runs_total,
                cumulative_runs=cum_runs,
                wickets_lost=cum_wickets,
                wickets_remaining=wickets_remaining,
                balls_bowled=balls_bowled,
                balls_remaining=balls_remaining,
                current_run_rate=round(crr, 2),
                target=target_val,
                runs_required=round(runs_required, 1) if runs_required is not None else None,
                required_run_rate=round(rrr, 2) if rrr is not None else None,
                rr_difference=rr_diff,
                target_completion_pct=target_pct,
                runs_last_6=r6,
                wickets_last_6=w6,
                runs_last_12=r12,
                wickets_last_12=w12,
                match_phase=phase,
                event_type=event_type,
                wicket_kind=str(d.get("wicket_kind")) if pd.notna(d.get("wicket_kind")) else None,
                is_wicket=is_wicket,
                batting_team_won=bat_won,
            ))

    return rows


# ---------------------------------------------------------------------------
#  Bulk processing & validation
# ---------------------------------------------------------------------------


def build_match_states(df: pd.DataFrame, max_matches: Optional[int] = None) -> pd.DataFrame:
    """
    Reconstruct match states:
    1. Aggregate multi-row deliveries globally (single fast groupby)
    2. Keep only legal deliveries (valid_ball == 1)
    3. Reconstruct state per match
    """
    logger.info("Aggregating deliveries globally...")
    deliveries = aggregate_deliveries_global(df)
    logger.info("  %s aggregated delivery groups", len(deliveries))

    deliveries = deliveries[deliveries["valid_ball"] == 1].copy()
    logger.info("  %s legal deliveries after filtering", len(deliveries))

    match_ids = deliveries["match_id"].unique()
    if max_matches:
        match_ids = match_ids[:max_matches]

    n_matches = len(match_ids)
    logger.info("Reconstructing %s matches...", n_matches)

    all_rows: list[MatchStateRow] = []
    for i, mid in enumerate(match_ids):
        if i > 0 and i % 200 == 0:
            logger.info("  Progress: %s / %s matches", i, n_matches)
        mid_deliveries = deliveries[deliveries["match_id"] == mid]
        rows = reconstruct_match(mid_deliveries)
        all_rows.extend(rows)

    result = pd.DataFrame([r.__dict__ for r in all_rows])
    logger.info("Reconstructed %s state rows from %s matches", len(result), n_matches)
    return result


def validate_match_state(result_df: pd.DataFrame, raw_df: pd.DataFrame) -> dict:
    validation = {}
    match_ids = result_df["match_id"].unique()[:10]

    for mid in match_ids:
        state = result_df[result_df["match_id"] == mid]
        raw = raw_df[raw_df["match_id"] == mid]
        issues = []

        for inns in [1, 2]:
            s_inns = state[state["innings"] == inns]
            r_inns = raw[raw["innings"] == inns]
            if s_inns.empty or r_inns.empty:
                continue

            s_final = s_inns.iloc[-1]
            r_final = r_inns.iloc[-1]

            if s_final["cumulative_runs"] != r_final["team_runs"]:
                issues.append(f"Innings {inns}: cum_runs {s_final['cumulative_runs']} != team_runs {r_final['team_runs']}")
            if s_final["wickets_lost"] != r_final["team_wicket"]:
                issues.append(f"Innings {inns}: wickets_lost {s_final['wickets_lost']} != team_wicket {r_final['team_wicket']}")
            if s_final["balls_bowled"] != r_final["team_balls"]:
                issues.append(f"Innings {inns}: balls_bowled {s_final['balls_bowled']} != team_balls {r_final['team_balls']}")

        validation[int(mid)] = {"state_rows": len(state), "raw_rows": len(raw), "issues": issues, "pass": len(issues) == 0}
    return validation


# ---------------------------------------------------------------------------
#  Main
# ---------------------------------------------------------------------------


def main() -> None:
    df = load_dataset()
    before = len(df)

    df = filter_standard_innings(df)
    df = filter_no_results(df)
    df = filter_dls_matches(df)
    df = canonicalise_teams(df)

    states = build_match_states(df)
    logger.info("Cleaned %s → %s rows → %s state rows", before, len(df), len(states))

    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    parquet_path = DATA_PROCESSED / "match_states.parquet"
    states.to_parquet(parquet_path, index=False)
    logger.info("Saved parquet: %s", parquet_path)

    csv_path = DATA_PROCESSED / "match_states.csv"
    states.to_csv(csv_path, index=False)
    logger.info("Saved CSV: %s", csv_path)

    validation = validate_match_state(states, df)
    n_pass = sum(1 for v in validation.values() if v["pass"])
    n_total = len(validation)
    logger.info("Validation: %s / %s matches passed", n_pass, n_total)
    for mid, v in sorted(validation.items()):
        status = "PASS" if v["pass"] else "FAIL"
        logger.info("  Match %s: %s (%s state rows)", mid, status, v["state_rows"])
        for issue in v["issues"]:
            logger.warning("    - %s", issue)

    logger.info("Phase 2 complete.")


if __name__ == "__main__":
    main()
