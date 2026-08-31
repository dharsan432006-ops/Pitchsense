# PitchSense — Phase 1: Data Audit Report

**Dataset:** `C:\Users\dhars\OneDrive\Desktop\PitchSense\data\raw\IPL.csv`
**Size:** 103.84 MB
**Source:** Kaggle — [chaitu20/ipl-dataset2008-2025](https://www.kaggle.com/datasets/chaitu20/ipl-dataset2008-2025)
**License:** CC0-1.0
**Seasons claimed:** 2008–2025

---

## 1. Basic Statistics

| Metric | Value |
| --- | --- |
| Total rows | 295,732 |
| Total columns | 64 |
| File size | 103.84 MB |
| Memory usage | 553.27 MB |

## 2. Column Names and Data Types

| # | Column | Dtype | Unique | Nulls | Null% | Sample |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | match_id | int64 | 1243 | 0 | 0.0% | 335982 |
| 1 | date | str | 947 | 0 | 0.0% | 2008-04-18 |
| 2 | match_type | str | 1 | 0 | 0.0% | T20 |
| 3 | event_name | str | 1 | 0 | 0.0% | Indian Premier League |
| 4 | innings | int64 | 6 | 0 | 0.0% | 1 |
| 5 | batting_team | str | 19 | 0 | 0.0% | Kolkata Knight Riders |
| 6 | bowling_team | str | 19 | 0 | 0.0% | Royal Challengers Bangalore |
| 7 | over | int64 | 20 | 0 | 0.0% | 0 |
| 8 | ball | int64 | 7 | 0 | 0.0% | 1 |
| 9 | ball_no | float64 | 123 | 0 | 0.0% | 0.1 |
| 10 | batter | str | 738 | 0 | 0.0% | SC Ganguly |
| 11 | bat_pos | int64 | 11 | 0 | 0.0% | 1 |
| 12 | runs_batter | int64 | 7 | 0 | 0.0% | 0 |
| 13 | balls_faced | int64 | 2 | 0 | 0.0% | 1 |
| 14 | bowler | str | 577 | 0 | 0.0% | P Kumar |
| 15 | valid_ball | int64 | 2 | 0 | 0.0% | 1 |
| 16 | runs_extras | int64 | 7 | 0 | 0.0% | 1 |
| 17 | runs_total | int64 | 8 | 0 | 0.0% | 1 |
| 18 | runs_bowler | int64 | 8 | 0 | 0.0% | 0 |
| 19 | runs_not_boundary | bool | 2 | 0 | 0.0% | False |
| 20 | extra_type | str | 8 | 279,505 | 94.5% | legbyes |
| 21 | non_striker | str | 727 | 0 | 0.0% | BB McCullum |
| 22 | non_striker_pos | int64 | 11 | 0 | 0.0% | 2 |
| 23 | wicket_kind | str | 10 | 281,027 | 95.0% | caught |
| 24 | player_out | str | 686 | 281,027 | 95.0% | SC Ganguly |
| 25 | fielders | str | 1150 | 285,011 | 96.4% | JH Kallis |
| 26 | runs_target | float64 | 184 | 153,429 | 51.9% | 223.0 |
| 27 | review_batter | str | 221 | 294,742 | 99.7% | E Lewis |
| 28 | team_reviewed | str | 13 | 294,742 | 99.7% | Mumbai Indians |
| 29 | review_decision | str | 2 | 294,742 | 99.7% | struck down |
| 30 | umpire | str | 53 | 294,742 | 99.7% | CB Gaffaney |
| 31 | umpires_call | bool | 2 | 0 | 0.0% | False |
| 32 | player_of_match | str | 322 | 0 | 0.0% | BB McCullum |
| 33 | match_won_by | str | 20 | 0 | 0.0% | Kolkata Knight Riders |
| 34 | win_outcome | str | 114 | 4,980 | 1.7% | 140 runs |
| 35 | toss_winner | str | 19 | 0 | 0.0% | Royal Challengers Bangalore |
| 36 | toss_decision | str | 2 | 0 | 0.0% | field |
| 37 | venue | str | 60 | 0 | 0.0% | M Chinnaswamy Stadium |
| 38 | city | str | 38 | 0 | 0.0% | Bangalore |
| 39 | day | int64 | 31 | 0 | 0.0% | 18 |
| 40 | month | int64 | 7 | 0 | 0.0% | 4 |
| 41 | year | int64 | 19 | 0 | 0.0% | 2008 |
| 42 | season | str | 19 | 0 | 0.0% | 2007/08 |
| 43 | gender | str | 1 | 0 | 0.0% | male |
| 44 | team_type | str | 1 | 0 | 0.0% | club |
| 45 | superover_winner | str | 7 | 291,580 | 98.6% | Rajasthan Royals |
| 46 | result_type | str | 2 | 290,752 | 98.3% | tie |
| 47 | method | str | 1 | 291,601 | 98.6% | D/L |
| 48 | balls_per_over | int64 | 1 | 0 | 0.0% | 6 |
| 49 | overs | int64 | 1 | 0 | 0.0% | 20 |
| 50 | event_match_no | str | 73 | 0 | 0.0% | 1 |
| 51 | stage | str | 8 | 0 | 0.0% | Unknown |
| 52 | match_number | str | 1 | 0 | 0.0% | Unknown |
| 53 | team_runs | int64 | 283 | 0 | 0.0% | 1 |
| 54 | team_balls | int64 | 122 | 0 | 0.0% | 1 |
| 55 | team_wicket | int64 | 11 | 0 | 0.0% | 0 |
| 56 | new_batter | str | 697 | 281,569 | 95.2% | RT Ponting |
| 57 | power_surge_start | float64 | 0 | 295,732 | 100.0% | (empty) |
| 58 | batter_runs | int64 | 164 | 0 | 0.0% | 0 |
| 59 | batter_balls | int64 | 74 | 0 | 0.0% | 1 |
| 60 | bowler_wicket | int64 | 2 | 0 | 0.0% | 0 |
| 61 | batting_partners | str | 5411 | 0 | 0.0% | BB McCullum|SC Ganguly |
| 62 | striker_out | int64 | 2 | 0 | 0.0% | 0 |
| 63 | next_batter | str | 697 | 281,569 | 95.2% | RT Ponting |

## 3. Row Sorting Verification

Checking that rows are sorted correctly by (match_id, innings, over, ball)...

- **Rows are already sorted** by match_id, innings, over, ball. No reordering needed.

- **Ball numbering:** Appears correct and monotonic within sampled matches.

## 4. Match-Level Statistics

- **Unique match IDs:** 1,243

- **Seasons present:** ['2007/08', '2009', '2009/10', '2011', '2012', '2013', '2014', '2015', '2016', '2017', '2018', '2019', '2020/21', '2021', '2022', '2023', '2024', '2025', '2026']
- **Season range:** 2007/08 to 2026

- **Earliest match date:** 2008-04-18 00:00:00
- **Latest match date:** 2026-05-31 00:00:00
- **Date range span:** 6617 days

- **Batting teams (19):** ['Chennai Super Kings', 'Deccan Chargers', 'Delhi Capitals', 'Delhi Daredevils', 'Gujarat Lions', 'Gujarat Titans', 'Kings XI Punjab', 'Kochi Tuskers Kerala', 'Kolkata Knight Riders', 'Lucknow Super Giants', 'Mumbai Indians', 'Pune Warriors', 'Punjab Kings', 'Rajasthan Royals', 'Rising Pune Supergiant', 'Rising Pune Supergiants', 'Royal Challengers Bangalore', 'Royal Challengers Bengaluru', 'Sunrisers Hyderabad']
- **Bowling teams (19):** ['Chennai Super Kings', 'Deccan Chargers', 'Delhi Capitals', 'Delhi Daredevils', 'Gujarat Lions', 'Gujarat Titans', 'Kings XI Punjab', 'Kochi Tuskers Kerala', 'Kolkata Knight Riders', 'Lucknow Super Giants', 'Mumbai Indians', 'Pune Warriors', 'Punjab Kings', 'Rajasthan Royals', 'Rising Pune Supergiant', 'Rising Pune Supergiants', 'Royal Challengers Bangalore', 'Royal Challengers Bengaluru', 'Sunrisers Hyderabad']
- **Total unique teams:** 19

- **Team renames detected:**
  - `Delhi Daredevils` renamed to `Delhi Capitals` (both present in data)
  - `Royal Challengers Bangalore` renamed to `Royal Challengers Bengaluru` (both present in data)
  - `Kings XI Punjab` renamed to `Punjab Kings` (both present in data)
  - `Rising Pune Supergiant` renamed to `Rising Pune Supergiants` (both present in data)

- **Venues (60):** 60 unique after normalization
  - Raw count: 60

- **Innings values present:** [np.int64(1), np.int64(2), np.int64(3), np.int64(4), np.int64(5), np.int64(6)]
  - Standard (1, 2): present
  - Super over innings ([np.int64(3), np.int64(4), np.int64(5), np.int64(6)]): present

- **Match types:** ['T20']

- **Result types:** ['tie', 'no result']

## 5. Duplicate Analysis

- **Exact duplicate rows:** 0

- **Duplicate deliveries (same match/innings/over/ball):** 21,493
  - Groups with duplicates: 10418
  - Max copies of same delivery: 6
  - Examples (first 5 groups):
    - match_id=335982, inns=1, over=0, ball=3 (2 copies)
    - match_id=335982, inns=1, over=3, ball=1 (2 copies)
    - match_id=335982, inns=1, over=12, ball=5 (2 copies)
    - match_id=335982, inns=1, over=14, ball=5 (2 copies)
    - match_id=335982, inns=2, over=0, ball=2 (2 copies)
  - Duplicates by innings: {1: 11172, 2: 10301, 3: 8, 4: 8, 5: 4}

## 6. Missing Value Deep Dive

| Column | Nulls | % Missing |
| --- | --- | --- |
| power_surge_start | 295,732 | 100.00% |
| team_reviewed | 294,742 | 99.67% |
| review_batter | 294,742 | 99.67% |
| review_decision | 294,742 | 99.67% |
| umpire | 294,742 | 99.67% |
| method | 291,601 | 98.60% |
| superover_winner | 291,580 | 98.60% |
| result_type | 290,752 | 98.32% |
| fielders | 285,011 | 96.37% |
| new_batter | 281,569 | 95.21% |
| next_batter | 281,569 | 95.21% |
| wicket_kind | 281,027 | 95.03% |
| player_out | 281,027 | 95.03% |
| extra_type | 279,505 | 94.51% |
| runs_target | 153,429 | 51.88% |
| win_outcome | 4,980 | 1.68% |


## 7. Innings & Delivery Structure

- **Balls per over values:** [np.int64(6)]

- **Overs-per-innings values:** [np.int64(20)]

- **Valid ball distribution:**
  - `0`: 11,102 (3.8%)
  - `1`: 284,630 (96.2%)

- **Extra type distribution:**
  - `(no extras)`: 279,505
  - `wides`: 9,875
  - `legbyes`: 4,394
  - `noballs`: 1,199
  - `byes`: 730
  - `byes, noballs`: 15
  - `legbyes, noballs`: 12
  - `penalty`: 1
  - `penalty, wides`: 1

- **Wicket kind distribution:**
  - `(no wicket)`: 281,027
  - `caught`: 9,321
  - `bowled`: 2,460
  - `run out`: 1,194
  - `lbw`: 883
  - `caught and bowled`: 410
  - `stumped`: 388
  - `hit wicket`: 20
  - `retired hurt`: 19
  - `retired out`: 6
  - `obstructing the field`: 4

- **Rows with both runs AND wicket:** 501
  - This confirms a single delivery can include both runs and a wicket (e.g., run-out off a wide)

## 8. Target & Result Analysis

- **Target (runs_target):**
  - Mean: 171.5
  - Median: 170
  - Min: 43
  - Max: 288
  - Null count: 153,429

- **Win outcome entries:** 115 unique values
  - Null/NaN: 4,980
  - Top 5: ['6 wickets', '7 wickets', '5 wickets', '8 wickets', '4 wickets']

- **Match won by (top 10):**
  - `Mumbai Indians`: 37,151
  - `Chennai Super Kings`: 35,839
  - `Kolkata Knight Riders`: 32,921
  - `Rajasthan Royals`: 29,528
  - `Royal Challengers Bangalore`: 26,801
  - `Sunrisers Hyderabad`: 24,431
  - `Kings XI Punjab`: 20,162
  - `Delhi Daredevils`: 15,709
  - `Delhi Capitals`: 14,008
  - `Gujarat Titans`: 11,339

## 9. Toss Information

- **Toss winner teams (19):** present
- **Toss decisions:**
  - `field`: 196,230
  - `bat`: 99,502

## 10. DLS & Special Conditions

- **Method (DLS indicator):**
  - `(none)`: 291,601
  - `D/L`: 4,131

- **Super over entries:** 8 unique winners
  - Total super-over rows: 4,152

## 11. Pre-Computed Cumulative Statistics

- **`team_runs`:** mean=78.1, min=0, max=287, nulls=0
- **`team_balls`:** mean=58.6, min=0, max=121, nulls=0
- **`team_wicket`:** mean=2.5, min=0, max=10, nulls=0

**Implication:** The dataset already includes running totals for runs, balls, and wickets per innings.
This means we can skip manual accumulation in most cases, but verification is still required.

## 12. Manual Match Verification

Two complete matches are reconstructed from raw deliveries and verified against known outcomes.

**Standard T20 deliveries** (innings 1 or 2 only): 295,557 / 295,732

### Match 1: match_id = 335982 — 2007/08

- **Date:** 2008-04-18
- **Event:** Indian Premier League
- **Venue:** M Chinnaswamy Stadium
- **Toss:** Royal Challengers Bangalore won, chose to field
- **Winner:** Kolkata Knight Riders (140 runs)

  **Innings 1 — Kolkata Knight Riders vs Royal Challengers Bangalore:**
  - Deliveries: 124 rows, 120 legal balls
  - First delivery: over 0.1, runs=1, valid=1
  - Final state: 222/3 in 120 balls
  **Innings 2 — Royal Challengers Bangalore vs Kolkata Knight Riders:**
  - Deliveries: 101 rows, 91 legal balls
  - First delivery: over 0.1, runs=1, valid=1
  - Final state: 82/10 in 91 balls

    - Innings 1: team_runs matches manual runs_total cumsum: OK
    - Innings 1: team_balls matches valid_ball cumsum: OK
    - Innings 1: team_wicket matches wicket_kind cumsum: OK
    - Innings 1: legal balls (120) = final team_balls (120): OK
    - Innings 1: illegal balls (wides/noballs): 4 rows
    - Innings 1: batting_team_won (label) = 1
    - Innings 2: team_runs matches manual runs_total cumsum: OK
    - Innings 2: team_balls matches valid_ball cumsum: OK
    - Innings 2: team_wicket matches wicket_kind cumsum: OK
    - Innings 2: legal balls (91) = final team_balls (91): OK
    - Innings 2: illegal balls (wides/noballs): 10 rows
    - Innings 2: Target = 223.0
    - Innings 2: All out (82/10)
    - Innings 2: batting_team_won (label) = 0

  **Match 1: All cumulative stats verified correctly ✓**

---

### Match 2: match_id = 1304047 — 2022

- **Date:** 2022-03-26
- **Event:** Indian Premier League
- **Venue:** Wankhede Stadium, Mumbai
- **Toss:** Kolkata Knight Riders won, chose to field
- **Winner:** Kolkata Knight Riders (6 wickets)

  **Innings 1 — Chennai Super Kings vs Kolkata Knight Riders:**
  - Deliveries: 126 rows, 120 legal balls
  - First delivery: over 0.1, runs=1, valid=0
  - Final state: 131/5 in 120 balls
  **Innings 2 — Kolkata Knight Riders vs Chennai Super Kings:**
  - Deliveries: 111 rows, 111 legal balls
  - First delivery: over 0.1, runs=0, valid=1
  - Final state: 133/4 in 111 balls

    - Innings 1: team_runs matches manual runs_total cumsum: OK
    - Innings 1: team_balls matches valid_ball cumsum: OK
    - Innings 1: team_wicket matches wicket_kind cumsum: OK
    - Innings 1: legal balls (120) = final team_balls (120): OK
    - Innings 1: illegal balls (wides/noballs): 6 rows
    - Innings 1: batting_team_won (label) = 0
    - Innings 2: team_runs matches manual runs_total cumsum: OK
    - Innings 2: team_balls matches valid_ball cumsum: OK
    - Innings 2: team_wicket matches wicket_kind cumsum: OK
    - Innings 2: legal balls (111) = final team_balls (111): OK
    - Innings 2: Target = 132.0
    - Innings 2: Chase successful (133/4)
    - Innings 2: batting_team_won (label) = 1

  **Match 2: All cumulative stats verified correctly ✓**

---

## 13. Data Quality Assessment


**Negative values:** None found in numeric columns

- **Zero targets:** 0 rows
- **First innings rows (no target expected):** 153,254

## 14. Safe Assumptions


Based on the audit, the following assumptions are safe:

1. **`match_id` uniquely identifies a match** — no duplicate match IDs detected.
2. **`valid_ball` correctly distinguishes legal/illegal deliveries** — 0=illegal (wide, noball), 1=legal.
3. **`team_runs`, `team_balls`, `team_wicket` are running cumulative stats** within each innings.
4. **`runs_target` is the chase target** and is null in first innings.
5. **`match_won_by` is the match winner** — consistent with win_outcome.
6. **`innings` values 1 and 2 are main innings**; values ≥ 3 are super overs.
7. **Standard T20 format** — 6 balls per over, 20 overs per innings.
8. **`extra_type` identifies the type** of extra (wides/noballs/byes/legbyes/penalty).
9. **`wicket_kind` identifies dismissals** — null means no wicket on this delivery.
10. **Date-based chronology is usable** — dates parse correctly and span 2008-2026.

## 15. Unsafe Assumptions — Requiring Verification


The following assumptions need testing before relying on them:

1. **`team_runs` always equals cumulative `runs_total`** — needs verification per match.
2. **`team_balls` always equals cumulative count of `valid_ball == 1`** — needs verification.
3. **`team_wicket` always equals cumulative count of non-null `wicket_kind`** — needs verification.
4. **Duplicate deliveries (same match/innings/over/ball) are harmless** — need to understand why they exist.
5. **Venue names are consistent** — detected 60 raw venues, need canonical mapping for aliases.
6. **`win_outcome` is reliable for identifying ties/no-results** — some values may be null.
7. **Pre-computed cumulative stats are accurate for ALL matches** — spot-checked 2, need broader validation.

## 16. Cleaning Decisions


Proposed cleaning steps before modelling:

1. **Exclude super overs:** Remove rows where `innings > 2`.
   - Affected rows: 175
   - Affected matches: 16

2. **Exclude no-result matches:** Remove matches where `result_type == 'no result'`.
   - Affected matches: 9

3. **DLS-affected matches:** Optionally flag or exclude. Currently 4131 rows with method='D/L'.
   - Affected rows: 4,131

4. **Venue alias normalization:** Map venue name variants to canonical names.
   - E.g., 'M Chinnaswamy Stadium' vs 'M Chinnaswamy Stadium, Bengaluru' vs 'M.Chinnaswamy Stadium'

5. **Duplicate delivery rows:** Investigate root cause of 21,493 duplicate (match/innings/over/ball) rows.
   - May be super-over multi-innings or data entry issues.

6. **Final estimated usable rows:** ~293,424 (after exclusions)

## 17. Exclusion Rules (MVP)


For the initial MVP, the following exclusion rules apply:

| Rule | Scope | Reason |
| --- | --- | --- |
| Inn > 2 | Super over rows | Not standard T20 gameplay |
| result_type == 'no result' | Whole match | Cannot determine winner |
| method == 'D/L' | Whole match | Adjusted target, non-standard state |
| Duplicate deliveries | Specific rows | Could skew feature calculation |

## 18. Key Findings & Recommendations

### A. Historical Data Sufficiency

**Seasons available:** 19 seasons (2007/08–2026)
**Total matches:** 1,243

**Match count by season:**
- 2007/08: 58 matches
- 2009: 57 matches
- 2009/10: 60 matches
- 2011: 73 matches
- 2012: 74 matches
- 2013: 76 matches
- 2014: 60 matches
- 2015: 59 matches
- 2016: 60 matches
- 2017: 59 matches
- 2018: 60 matches
- 2019: 60 matches
- 2020/21: 60 matches
- 2021: 60 matches
- 2022: 74 matches
- 2023: 74 matches
- 2024: 71 matches
- 2025: 74 matches
- 2026: 74 matches

**Recommendation: STRATEGY A — Expanded Historical Dataset**

With 19 seasons of data (2008–2026), we have sufficient historical data to:
- Build reliable team-strength priors from previous seasons
- Use chronological train/validation/test splits by date
- Include first-innings modelling with historical venue context
- Derive stable player and team features from earlier matches
### B. Modelling Scope

**Recommendation: Start with second-innings chase model, add first-innings later.**
- Second-innings modelling is more intuitive and explainable (known target, required rate)
- First-innings model requires projected score which adds complexity
- Dataset supports both, but MVP should focus on the more impactful replay experience
- Second innings is where the most dramatic probability swings occur
### C. Split Strategy

**Recommendation: Chronological holdout**
- Train: 2008–2023 (1,066 matches)
- Validate: 2024 (71 matches)
- Test: 2025 (74 matches)
- This simulates real-world deployment on future, unseen matches
- 2026 data (74 matches) reserved for final demo / held-out evaluation
### D. Leakage Risks

Critical leakage risks identified:

1. **`match_won_by` contains the match outcome** — must NEVER be used as a feature.
2. **`win_outcome` contains result description** — must be excluded from features.
3. **`runs_target` is only valid for second innings** — must be nulled or excluded in first-innings features.
4. **`team_runs`, `team_balls`, `team_wicket` are cumulative** — safe if using only current-row values.
5. **Historical aggregates must exclude the current match** — use date-based filtering.
6. **Preprocessing (scaling, encoding) must be fit on training data only.**
7. **Calibration must not use test labels.**

Automated leakage assertions will be added to the pipeline.
### E. Feature Set Recommendation

**Second-innings minimum feature set (MVP):**

  - current_score (team_runs)
  - wickets_lost (team_wicket)
  - wickets_remaining (10 - team_wicket)
  - balls_remaining (120 - team_balls)
  - target (runs_target)
  - runs_required (target - current_score)
  - required_run_rate (runs_required / balls_remaining * 6)
  - current_run_rate (current_score / balls_bowled * 6)
  - rr_difference (required_run_rate - current_run_rate)
  - target_completion_pct (current_score / target)
  - runs_last_6 (rolling window)
  - wickets_last_6 (rolling window)
  - runs_last_12 (rolling window)
  - wickets_last_12 (rolling window)
  - match_phase (powerplay/middle/death)
  - batting_team (categorical)
  - bowling_team (categorical)
  - venue (categorical, if well-represented)
### F. Edge Cases & Exclusions

- **Super overs:** Identifiable via innings > 2 — excluded
- **DLS matches:** Identifiable via method == 'D/L' — excluded initially
- **No-result matches:** Identifiable via result_type == 'no result' — excluded
- **Ties:** Identifiable via win_outcome — handle as special case
- **Wickets on illegal deliveries:** Rare (run-outs on wides) — handle in wicket counting
- **Both runs + wicket on same ball:** Confirmed present — correctly handle both
- **Duplicate deliveries:** Need investigation — may need deduplication logic
### G. Blockers

**None identified.**

The dataset is complete with:
- 1,243 matches across 19 seasons
- All 64 expected columns present
- Both innings available for all matches
- Legal/illegal delivery flag (`valid_ball`)
- Pre-computed cumulative stats (`team_runs`, `team_balls`, `team_wicket`)
- Target and winner information available
- Match dates usable for chronological splitting

The project can proceed to Phase 2 (Match-State Reconstruction).