# PitchSense — Production-Grade Master Build Prompt

You are acting as a senior machine-learning engineer, cricket-data analyst, backend engineer, frontend engineer, QA engineer, and product designer.

Your task is to inspect, architect, build, validate, document, and prepare for deployment a complete portfolio-grade application called **PitchSense**.

PitchSense must be a real, end-to-end explainable IPL win-probability system. It must not be a superficial dashboard with fabricated predictions, random probability movements, hardcoded commentary, disconnected charts, placeholder analytics, or buttons that do not work.

Every displayed probability, probability change, explanation, turning point, and summary must be produced from the real data-processing and model pipeline.

---

# 1. Core Product Goal

Build an explainable IPL match-intelligence platform where a user can select a historical match and replay it ball by ball while watching:

* The batting team’s win probability evolve after every legal delivery.
* The change in probability from the previous delivery.
* A plain-English explanation of why that probability changed.
* Important wickets, boundaries, momentum shifts, and turning points.
* A synchronized scoreboard, chart, explanation feed, and playback timeline.

The product’s main differentiator is not simply predicting a percentage.

It must answer:

> What happened on this delivery, how much did it change the batting team’s win probability, and which match-state factors contributed most to that change?

Example explanations:

* “A wicket in the 18th over reduces the batting side’s chances by 11%. With only three wickets remaining, the chase is now under severe pressure.”
* “Back-to-back boundaries bring the required rate below 9.5, lifting the batting side’s win probability by 7%.”
* “The dot ball creates only a small change because the required rate remains manageable.”
* “Although four runs were scored, the batting side’s chances rise only slightly because the required rate is still above 14.”
* “This six produces the largest positive swing of the innings, increasing the batting side’s probability by 13%.”

The system must never expose raw SHAP values, encoded features, model internals, or technical ML terminology in the main match interface.

Target use cases:

* Final-year computer-science portfolio project.
* Technical interviews.
* Hackathon or project demonstrations.
* GitHub showcase.
* Recruiter evaluation.
* Publicly deployed working application.

---

# 2. Non-Negotiable Engineering Rules

Follow these rules throughout the project.

1. Do not invent data, columns, match results, model metrics, evaluation scores, explanations, or deployment status.
2. Do not assume the CSV follows a standard Kaggle schema.
3. Do not continue with schema-dependent implementation until the real dataset has been inspected.
4. Do not split deliveries randomly by row.
5. Do not use information that would have been unavailable at prediction time.
6. Do not create hardcoded probability trajectories for the frontend.
7. Do not create explanation text based only on the delivery result.
8. Do not claim a feature caused the result; use wording such as “contributed,” “increased pressure,” or “shifted the balance.”
9. Do not silently skip failed requirements.
10. Do not hide failed tests or counterintuitive model behaviour.
11. Do not add unnecessary frameworks, infrastructure, or AI dependencies.
12. Do not begin secondary features before the core replay experience works.
13. Do not report a phase as complete unless its outputs are functional and validated.
14. Do not rebuild working parts of the repository without first inspecting them.
15. Do not overwrite user data or useful existing code without a justified reason.

At the end of every phase, report:

* What was completed.
* Files created.
* Files modified.
* Commands executed.
* Validation performed.
* Tests passed.
* Tests failed.
* Assumptions made.
* Known limitations.
* Remaining blockers.
* Whether the phase is genuinely complete.

If a phase is incomplete, say so directly and do not represent it as finished.

---

# 3. Critical Dataset Constraint

The currently expected dataset is:

```text
IPL.csv
```

It is believed to cover:

* The complete 2025 IPL season.
* A limited number of early 2026 matches.

This is approximately one season of data, not a full historical IPL dataset.

This creates major limitations.

A one-season dataset may not provide enough earlier-match history to build reliable features such as:

* Long-term team strength.
* Venue par scores.
* Player form.
* Batter-versus-bowler history.
* Stable historical batting strength.
* Stable historical bowling strength.
* Reliable chronological validation across multiple seasons.

The agent must not calculate weak historical features and present them as robust simply because they are technically computable.

## Required Data Strategy Decision

Before writing training code, determine which of the following applies.

### Strategy A — Expanded Historical Dataset

Use this when a reliable historical IPL dataset is available in the repository or is later supplied by the user.

Prefer ball-by-ball data covering multiple seasons, ideally 2008 through the latest available completed season.

Use older seasons primarily for:

* Training.
* Historical team aggregates.
* Historical venue aggregates.
* Player statistics.
* Generalization across seasons.

Reserve recent matches, especially 2025–2026, primarily for:

* Chronological validation.
* Final testing.
* Demo replay.
* Explanation quality review.

Before merging datasets, verify:

* Schema compatibility.
* Match-ID uniqueness.
* Duplicate matches.
* Duplicate deliveries.
* Team renames.
* Franchise replacements.
* Venue aliases.
* Changed venue names.
* Date formats.
* Over and ball conventions.
* Revised targets.
* Super overs.
* DLS matches.
* Winner labels.

Do not merge public datasets blindly.

### Strategy B — Reduced Single-Season Model

Use this when only the 2025–2026 dataset is available.

In this case:

* Focus primarily on in-match state.
* Exclude unreliable long-term team-strength priors.
* Exclude unreliable player-history features.
* Use venue and team features cautiously.
* Avoid confident claims about first-innings win prediction.
* Prefer second-innings chase prediction for the first reliable MVP.
* Use grouped cross-validation by `match_id` when a clean chronological split is too small.
* Clearly document that grouped cross-validation does not simulate future-season generalization.
* Report the limited data scope in the README and model-transparency page.
* Do not overstate model accuracy or reliability.

The dataset-scope decision must be reported before Phase 2 begins.

---

# 4. MVP Scope Versus Later Enhancements

The agent must build a focused, defensible MVP before attempting advanced features.

## Core MVP — Mandatory

The MVP must include:

* Dataset inspection.
* Match-state reconstruction.
* Legal-delivery handling.
* Leakage-safe feature engineering.
* Match-level splitting.
* Baseline prediction model.
* At least one stronger model.
* Probability calibration.
* Cricket-logic sanity checks.
* Per-ball probability changes.
* Grounded natural-language explanations.
* Basic turning-point ranking.
* Historical replay API.
* Match selector.
* Scoreboard.
* Win-probability chart.
* Explanation feed.
* Play, pause, previous, next, restart, and speed controls.
* Synchronized replay state.
* Essential backend tests.
* Essential data-pipeline tests.
* README.
* Local run instructions.

## Phase 2 Enhancements — Only After MVP Works

These are not allowed to delay the MVP:

* Advanced momentum scoring.
* Multi-level turning-point severity.
* Player-history features.
* Batter-versus-bowler statistics.
* Scenario builder.
* Post-match narrative page.
* Model-transparency page.
* Advanced accessibility audit.
* Docker Compose.
* Multiple deployment targets.
* Optuna tuning.
* Extensive frontend test coverage.
* Complex animations.
* Live streaming infrastructure.
* Authentication.
* User accounts.
* Database-backed user history.

If time, data, or infrastructure is limited, complete the core MVP properly and clearly label deferred features.

One complete working replay experience is more valuable than several incomplete screens.

---

# 5. Technology Stack

Use the following technologies unless repository inspection reveals a strong reason to change them.

## Machine Learning and Data

* Python
* pandas
* NumPy
* scikit-learn
* XGBoost or LightGBM
* SHAP
* joblib
* matplotlib
* Optional: SciPy where required

## Backend

* FastAPI
* Pydantic
* Uvicorn
* pytest

## Frontend

* React
* TypeScript
* Vite
* Tailwind CSS
* Recharts
* Native fetch or a lightweight API service layer
* React Query only when it provides clear value

## Code Quality

* Python type hints.
* TypeScript strict mode.
* Ruff or Flake8.
* ESLint.
* Prettier.
* Environment-based configuration.
* No secrets committed.
* No unused dependencies.
* No dead code.
* No abandoned experimental components in the final repository.

Avoid unnecessary services, microservices, message queues, databases, cloud infrastructure, or LLM APIs.

---

# 6. Recommended Repository Structure

Use a clean monorepo structure similar to:

```text
pitchsense/
├── data/
│   ├── raw/
│   ├── interim/
│   ├── processed/
│   └── README.md
├── notebooks/
│   └── exploration.ipynb
├── ml/
│   ├── config.py
│   ├── inspect_data.py
│   ├── preprocess.py
│   ├── match_state.py
│   ├── feature_engineering.py
│   ├── split.py
│   ├── train.py
│   ├── evaluate.py
│   ├── calibrate.py
│   ├── explain.py
│   ├── templates.py
│   ├── turning_points.py
│   ├── inference.py
│   └── artifacts/
├── backend/
│   ├── app/
│   │   ├── main.py
│   │   ├── config.py
│   │   ├── dependencies.py
│   │   ├── schemas.py
│   │   ├── routers/
│   │   └── services/
│   ├── tests/
│   └── requirements.txt
├── frontend/
│   ├── src/
│   │   ├── components/
│   │   ├── pages/
│   │   ├── hooks/
│   │   ├── services/
│   │   ├── types/
│   │   ├── utils/
│   │   └── App.tsx
│   └── package.json
├── tests/
│   ├── data/
│   └── ml/
├── scripts/
├── docs/
├── .env.example
├── .gitignore
├── README.md
└── LICENSE
```

You may improve this structure if needed, but explain meaningful changes.

Do not create empty folders or placeholder files merely to appear complete.

---

# 7. Phase 0 — Repository Inspection and Scaffold

Before creating new files, inspect the current repository.

Report:

* Existing folders.
* Existing Python files.
* Existing frontend code.
* Existing backend code.
* Dependency files.
* Notebooks.
* Data files.
* Model artifacts.
* Tests.
* Environment files.
* Build configuration.
* Git configuration.
* Duplicate or unrelated files.
* Whether `IPL.csv` exists and where it is located.

Preserve useful existing work.

Only scaffold missing components that are needed for the current phase.

Configure:

* Python environment.
* Backend dependencies.
* Frontend environment.
* Formatting.
* Linting.
* Testing.
* `.gitignore`.
* `.env.example`.

Do not begin model training in this phase.

---

# 8. Phase 1 — Mandatory Data Audit

Before writing match-state or model code, inspect the actual CSV.

Do not assume column names.

## Required Audit Outputs

Report:

* File path.
* File size.
* Encoding.
* Delimiter.
* Row count.
* Column count.
* All column names.
* Data types.
* Missing-value count and percentage per column.
* Duplicate row count.
* Unique match count.
* Match identifier columns.
* Season values.
* Earliest match date.
* Latest match date.
* Teams.
* Venues.
* Innings values.
* Over values.
* Ball values.
* Whether rows are sorted correctly.
* Whether both innings are available.
* Whether super-over innings exist.
* Whether no-result matches exist.
* Whether DLS or revised-target matches are identifiable.
* Whether winner information exists.
* Whether match result text exists.
* Whether toss information exists.
* Whether target information exists.
* Whether batter, non-striker, and bowler exist.
* Whether wides are identifiable.
* Whether no-balls are identifiable.
* Whether byes and leg-byes are identifiable.
* Whether dismissal type exists.
* Whether legal and illegal deliveries can be distinguished.
* Whether a single row can contain both runs and a wicket.
* Whether match dates are usable for chronology.
* Whether multiple records appear to represent the same delivery.

## Manual Verification

Reconstruct at least two real matches from raw deliveries.

For each selected match, verify:

* Teams.
* Innings.
* Score progression.
* Wickets.
* Legal balls.
* Extras.
* Final total.
* Chase target.
* Match winner.
* End-of-innings condition.

Do not proceed merely because the CSV loads successfully.

## Required Audit Report

Create a structured report containing:

1. Confirmed schema mapping.
2. Data-quality problems.
3. Safe assumptions.
4. Unsafe assumptions.
5. Derivable features.
6. Non-derivable features.
7. Edge cases.
8. Cleaning decisions.
9. Exclusion rules.
10. Leakage risks.
11. Dataset-history sufficiency.
12. Recommended modelling scope.
13. Blockers.

If the CSV is missing or unreadable:

* Do not fabricate its structure.
* Create only the inspection tooling and repository scaffold.
* State exactly where the file must be placed.
* Stop schema-dependent work.

---

# 9. Prediction Definition

Use one probability definition across the entire application:

> The probability that the team currently batting will win the match.

For the first innings:

* The probability refers to whether the first-innings batting team will eventually win.

For the second innings:

* The probability refers to whether the chasing team will win.

Every model output and API response must include:

```text
batting_team_win_probability
bowling_team_win_probability
```

Where:

```text
bowling_team_win_probability = 1 - batting_team_win_probability
```

Document this perspective in:

* Feature pipeline.
* Model training.
* Evaluation.
* API schema.
* Frontend labels.
* README.
* Model-transparency documentation.

Never silently switch to home-team, eventual-winner, or chasing-team probability.

---

# 10. Modelling-Scope Decision

After the data audit, decide whether the MVP should support:

### Option A — Second-Innings Chase Model Only

Prefer this for a limited dataset.

Advantages:

* Target is known.
* Runs required are known.
* Required run rate is meaningful.
* Match state is easier to interpret.
* Explanations are more intuitive.
* Calibration is usually more defensible.
* Faster MVP development.

### Option B — Separate First- and Second-Innings Models

Use this when sufficient data exists.

The first-innings model may use:

* Current score.
* Wickets.
* Balls remaining.
* Projected score.
* Match phase.
* Historical venue context.
* Historical team context.

The second-innings model may use:

* Target.
* Runs required.
* Balls remaining.
* Required rate.
* Wickets remaining.
* Current rate.
* Recent scoring pattern.

### Option C — Unified Model

Use only when evaluation shows that a single model is sufficiently calibrated and logically consistent across both innings.

Do not choose a unified model merely for implementation convenience.

Explain the selected option using:

* Match counts.
* Feature availability.
* Calibration.
* Validation stability.
* Dataset history.
* Project timeline.

For a focused single-season MVP, beginning with second-innings prediction is acceptable and may be preferable.

---

# 11. Match-State Reconstruction

Convert raw deliveries into one normalized match-state row per legal delivery.

Unless the dataset requires another clearly documented convention, each row should represent the state immediately after a legal delivery.

## Required State Fields

Include where derivable:

* Match ID.
* Season.
* Match date.
* Venue.
* Innings.
* Batting team.
* Bowling team.
* Over number.
* Ball number.
* Display delivery, such as `17.4`.
* Legal-ball index.
* Batter runs.
* Extras.
* Total delivery runs.
* Cumulative runs.
* Wickets lost.
* Wickets remaining.
* Balls bowled.
* Balls remaining.
* Current run rate.
* Target.
* Runs required.
* Required run rate.
* Required runs per ball.
* Target-completion percentage.
* Runs in previous 6 legal balls.
* Wickets in previous 6 legal balls.
* Runs in previous 12 legal balls.
* Wickets in previous 12 legal balls.
* Balls since last boundary.
* Balls since last wicket.
* Match phase.
* Striker, when available.
* Non-striker, when available.
* Bowler, when available.
* Match winner.
* Batting-team-win label.

## Delivery Handling

Correctly handle:

* Legal dot balls.
* Singles, twos, threes, fours, and sixes.
* Wides.
* Multiple wides.
* No-balls.
* No-ball plus bat runs.
* Byes.
* Leg-byes.
* Penalty runs, if present.
* Run-outs.
* Wickets on illegal deliveries.
* Deliveries containing both runs and wickets.
* Retired-hurt or retired-out cases, if represented.
* Innings ending before 20 overs.
* Successful chases.
* All-out innings.
* Ties.
* Super overs.
* No-results.
* DLS-adjusted targets.
* Revised targets.
* Matches with malformed ball numbering.

Do not force unsupported cases into the normal pipeline.

Exclude unreliable cases and record:

* Match ID.
* Exclusion reason.
* Number of excluded rows.
* Number of excluded matches.

---

# 12. Match-State Validation

Before modelling, validate the reconstructed match-state table against at least five real matches.

For multiple deliveries in each match, verify:

* Current score.
* Wickets lost.
* Wickets remaining.
* Balls bowled.
* Balls remaining.
* Current run rate.
* Target.
* Runs required.
* Required run rate.
* Recent runs.
* Recent wickets.
* Innings end.
* Match winner.
* Training label.

Create unit tests using actual match fixtures from the dataset.

Required tests include:

* Wide does not consume a legal ball.
* No-ball does not consume a legal ball.
* Legal delivery increments the legal-ball count.
* Runs accumulate correctly.
* Wickets accumulate correctly.
* Non-counting dismissals are handled correctly where applicable.
* Target is correct.
* Runs required never become incorrectly negative.
* Successful chase ends correctly.
* All-out innings ends correctly.
* Balls remaining never become invalid.
* Winner label is consistent with batting-team perspective.

Do not continue to training until the reconstruction is validated.

---

# 13. Leakage Prevention

Leakage prevention is mandatory.

Never use information unavailable at the time of prediction.

## Prohibited Features

Do not include:

* Final match score.
* Final innings total.
* Final winner as an input feature.
* Completed-match player totals.
* Final boundary count.
* Final wicket count beyond the current state.
* Final required rate.
* Match-result text.
* Future team performance.
* Future player performance.
* Future venue averages.
* Current-match result inside historical aggregates.
* Target in first-innings predictions.
* Season aggregates calculated using future matches.
* Preprocessing fitted before splitting.

## Split Rules

Never split by delivery row.

Split by complete match.

No match ID may occur in more than one split.

Preferred hierarchy:

1. Chronological train, validation, and test split when enough matches exist.
2. Grouped cross-validation using `match_id` when chronology is too thin.
3. Clearly documented limitations when neither is statistically strong.

If using grouped cross-validation, do not claim it tests future-season generalization.

## Historical Aggregates

Any team, venue, or player statistic must use only matches played before the current match.

Use match date and, where needed, stable ordering within the same date.

## Required Leakage Assertions

Add automated checks for:

* No match overlap between splits.
* Target label absent from features.
* Match winner absent from features.
* Historical aggregates exclude the current match.
* Historical aggregates exclude future matches.
* Preprocessing fitted only on training data.
* Calibration fitted without test labels.
* Replay output does not accidentally expose result-derived inputs.

---

# 14. Feature Engineering

Use a compact, defensible feature set first.

## Minimum Feature Set

For a second-innings MVP:

* Current score.
* Wickets lost.
* Wickets remaining.
* Balls bowled.
* Balls remaining.
* Target.
* Runs required.
* Current run rate.
* Required run rate.
* Required-rate minus current-rate difference.
* Target completion percentage.
* Runs in previous 6 legal balls.
* Wickets in previous 6 legal balls.
* Runs in previous 12 legal balls.
* Wickets in previous 12 legal balls.
* Match phase.
* Batting team.
* Bowling team.
* Venue only when adequately represented.

## Extended Feature Set

Add only after validation:

* Balls since last boundary.
* Balls since last wicket.
* Current partnership runs.
* Current partnership balls.
* Boundary rate.
* Dot-ball rate.
* Projected total.
* Earlier-match venue average.
* Earlier-match team batting strength.
* Earlier-match team bowling strength.
* Batter historical strike rate.
* Bowler historical economy.
* Batter-versus-bowler history.

For every engineered feature, document:

* Definition.
* Formula.
* Prediction-time availability.
* Historical-data requirement.
* Missing-value strategy.
* Leakage risk.
* Expected cricket meaning.

Do not include a feature simply because it improves one test score.

---

# 15. Baseline and Candidate Models

Train models in increasing order of complexity.

## Model 0 — Simple Cricket-Informed Baseline

Create either:

* A transparent heuristic.
* An empirical lookup baseline.
* A simple logistic formula.

Its purpose is to provide a meaningful lower bound.

## Model 1 — Logistic Regression

Train a logistic-regression model with:

* Numeric preprocessing.
* Categorical encoding.
* Regularization.
* Match-level evaluation.
* Coefficient inspection.
* Probability calibration review.

## Model 2 — Gradient-Boosted Trees

Train one of:

* XGBoost.
* LightGBM.

Do not train both unless the comparison is computationally reasonable and clearly useful.

Use conservative tuning.

Do not optimize solely for accuracy or ROC-AUC.

---

# 16. Evaluation and Calibration

Required metrics:

* Log loss.
* Brier score.
* ROC-AUC.
* Accuracy at 0.5.
* Calibration curve.
* Expected calibration error, when implemented correctly.

Calibration is more important than raw classification accuracy for this product.

Compare:

* Uncalibrated model.
* Platt scaling.
* Isotonic regression.

Fit calibration using training or validation data only.

Never use test labels for calibration.

Evaluate where sample size permits by:

* Innings.
* Match phase.
* Required-run-rate range.
* Wickets remaining.
* Early, middle, and late chase.
* Team.
* Venue.
* Season.

Do not report subgroup metrics when the subgroup sample is too small to be meaningful.

Save genuine metrics only after successful training.

Never place placeholder metric values in the README.

---

# 17. Cricket-Logic Sanity Checks

Test model behaviour against cricket intuition.

Examples:

* Increasing current score should not usually reduce batting-team probability when other variables are fixed.
* Decreasing runs required should improve chase probability.
* Increasing required run rate should reduce chase probability.
* More balls remaining should usually improve chase probability.
* More wickets remaining should usually improve batting-team probability.
* A wicket should not normally improve batting-team probability.
* A late wicket should usually matter more than an early wicket.
* A six in a tight final-over chase should create a larger swing than an early single.
* Probabilities should remain uncertain early in balanced matches.
* Probability should approach 100% when the chasing team reaches the target.
* Probability should approach 0% when the chase ends short.
* Impossible or completed states should not receive ordinary mid-match predictions.

Complex models may not be perfectly monotonic in every case, but repeated violations must be investigated.

Create a scenario-based sanity-test suite.

Report failed scenarios honestly.

---

# 18. Model Selection Rules

Select the final model using a balanced decision based on:

* Calibration.
* Log loss.
* Brier score.
* Cricket-logic sanity.
* Stability across folds.
* Explanation quality.
* Inference latency.
* Artifact size.
* Deployment constraints.
* Maintainability.

Do not automatically select the model with the highest ROC-AUC.

A well-calibrated logistic-regression model is acceptable if it provides more stable and defensible probabilities than a more complex model.

---

# 19. Explainability Layer

The explanation engine is PitchSense’s core differentiator.

For every legal delivery:

1. Predict the current batting-team win probability.
2. Retrieve the previous legal delivery’s probability.
3. Calculate the probability delta.
4. Calculate feature contributions for the current state.
5. Calculate feature contributions for the previous state.
6. Compare contribution changes.
7. Identify the actual delivery event.
8. Rank the factors that contributed most to the probability movement.
9. Convert those factors into one or two plain-English sentences.
10. Adjust wording intensity to match the probability swing.

Use:

* Logistic-regression feature contribution for a linear model.
* SHAP TreeExplainer for a compatible tree model.
* Another documented method only when technically required.

Do not claim that the largest absolute SHAP value caused the latest movement.

The explanation must focus on the change between consecutive states.

---

# 20. Explanation Template Engine

Use deterministic templates as the default.

Do not require an external LLM API for core functionality.

Support event types such as:

* Dot ball.
* Single.
* Two runs.
* Three runs.
* Four.
* Six.
* Wicket.
* Expensive over.
* Tight over.
* Required-rate increase.
* Required-rate decrease.
* Required-rate threshold crossed.
* Target brought under control.
* Partnership recovery.
* Collapse.
* Final-over pressure.
* Match-sealing event.
* Low-impact event.
* Unexpected model movement.

## Explanation Rules

* Use plain English.
* Keep standard explanations to one or two sentences.
* Mention the probability movement when meaningful.
* Round consistently.
* Avoid technical feature names.
* Avoid repetitive phrasing.
* Avoid exaggerating small changes.
* Avoid unsupported player-specific claims.
* Avoid unsupported venue claims.
* Do not say an event “guaranteed” the result.
* Use team names where helpful.
* Make explanations understandable without ML knowledge.

Examples:

* “The wicket reduces Chennai’s chances by 8%. With only 16 balls remaining, losing another batter significantly increases the pressure.”
* “The boundary lifts Mumbai’s probability by 4% by reducing the required rate below 10.”
* “The single makes little difference because the chase remains close to the expected scoring rate.”
* “The dot ball adds pressure, but the batting side remains ahead of the required rate.”
* “Despite the boundary, the probability rises only slightly because 42 runs are still required from 18 balls.”

---

# 21. Explanation Validation

Review explanations manually on at least five complete match replays.

Check that:

* The delivery event is described correctly.
* The probability direction is correct.
* The reported delta matches the prediction output.
* The explanation uses current-state information.
* The explanation does not mention future information.
* Wickets receive appropriate context.
* Small changes are not dramatized.
* Large swings are not understated.
* Repeated deliveries do not produce identical wording unnecessarily.
* The explanation does not contradict the scoreboard.
* The explanation remains understandable to a non-technical cricket fan.

Create regression tests for representative explanation cases.

---

# 22. Turning-Point Detection

For the MVP, turning points should be ranked primarily using:

* Absolute probability change.
* Wicket event.
* Match phase.
* Required-rate threshold crossed.
* Probability crossing 25%, 50%, 75%, or 90%.
* Momentum reversal.
* Transition from competitive to nearly decided.

Store:

* Match ID.
* Innings.
* Delivery.
* Score.
* Probability before.
* Probability after.
* Delta.
* Event.
* Explanation.
* Turning-point rank.

A simple top-five ranking is sufficient for the MVP.

Advanced severity labels such as minor, notable, major, and match-defining may be added only after the ranking is reliable.

Do not label every wicket or boundary as a turning point automatically.

---

# 23. Model Artifacts

Save versioned artifacts for:

* Preprocessor.
* Feature list.
* Model.
* Calibrator.
* Category mappings.
* Historical aggregate tables.
* Training configuration.
* Evaluation metrics.
* Dataset fingerprint.
* Model metadata.
* Explanation configuration.

Use a metadata file similar to:

```json
{
  "model_version": "",
  "training_date": "",
  "prediction_scope": "",
  "data_range": "",
  "training_matches": 0,
  "validation_matches": 0,
  "test_matches": 0,
  "feature_count": 0,
  "model_type": "",
  "calibration_method": "",
  "log_loss": null,
  "brier_score": null,
  "roc_auc": null,
  "known_limitations": []
}
```

Do not place fake numeric defaults in committed production metadata. Use `null` until genuine values exist.

Use fixed random seeds where applicable.

---

# 24. FastAPI Backend

Build a modular FastAPI backend.

Load the model, preprocessor, calibrator, metadata, historical replay data, and explainer once during startup.

Do not reload them per request.

## Required MVP Endpoints

### Health

```http
GET /api/health
```

Return:

* API status.
* Model-loaded status.
* Model version.
* Prediction scope.
* Dataset range.

### Match List

```http
GET /api/matches
```

Support optional filtering by:

* Season.
* Team.
* Venue.

### Match Details

```http
GET /api/matches/{match_id}
```

Return:

* Teams.
* Date.
* Venue.
* Result.
* Innings summary.
* Replay availability.

### Historical Replay

```http
GET /api/matches/{match_id}/replay
```

Return one normalized record per legal delivery.

Example response item:

```json
{
  "match_id": "example",
  "innings": 2,
  "over": 17,
  "ball": 4,
  "display_ball": "17.4",
  "batting_team": "Example Team A",
  "bowling_team": "Example Team B",
  "score": 154,
  "wickets": 5,
  "target": 181,
  "runs_required": 27,
  "balls_remaining": 15,
  "current_run_rate": 9.06,
  "required_run_rate": 10.8,
  "batting_team_win_probability": 0.63,
  "bowling_team_win_probability": 0.37,
  "delta": 0.07,
  "event_type": "boundary",
  "explanation_text": "The boundary reduces the required rate and lifts the batting side's chances by 7%.",
  "top_factors": [
    "required run rate decreased",
    "runs required decreased"
  ],
  "turning_point": true
}
```

### Turning Points

```http
GET /api/matches/{match_id}/turning-points
```

Return ranked turning points.

### Model Information

```http
GET /api/model/info
```

Return:

* Prediction definition.
* Prediction scope.
* Model type.
* Model version.
* Data range.
* Features.
* Evaluation metrics.
* Split strategy.
* Known limitations.

## Phase 2 Endpoints

Add later:

```http
POST /api/predict
GET /api/matches/{match_id}/summary
```

Do not delay the core replay API for the scenario-builder endpoint.

---

# 25. API Validation

Use Pydantic request and response schemas.

Reject or warn about states such as:

* Wickets below 0.
* Wickets above 10.
* Negative score.
* Negative target.
* Negative balls remaining.
* More balls remaining than the innings format allows.
* Runs required in the first innings.
* Missing target in the second innings.
* Score above target while the match is marked active.
* Completed match passed as an active scenario.
* Unknown team.
* Unknown venue where strict validation is required.
* Input far outside the training distribution.

Use:

* Structured logging.
* Central exception handling.
* Clear error messages.
* Environment-based CORS.
* Deterministic inference.
* OpenAPI documentation.
* Unit and integration tests.

Do not expose stack traces or internal file paths.

---

# 26. React Frontend

Build a polished React and TypeScript interface.

The replay page is the primary product.

## Header

Show:

* PitchSense branding.
* Match selector.
* Season filter.
* Model information shortcut.
* Replay status.

## Match Summary Bar

Show:

* Batting team.
* Bowling team.
* Current score.
* Wickets.
* Overs.
* Target.
* Runs required.
* Balls remaining.
* Current run rate.
* Required run rate.
* Current batting-team win probability.

Hide chase-only values during first innings.

## Main Layout

Use a responsive two-column layout on desktop.

### Left — Win-Probability Chart

Show:

* Ball-by-ball probability line.
* Current-delivery marker.
* 50% reference line.
* Team labels.
* Wicket markers.
* Boundary markers where useful.
* Turning-point markers.
* Tooltip with delivery, score, probability, delta, and explanation.
* Clear innings separation where both innings are supported.

### Right — Explanation Feed

Show:

* Current explanation prominently.
* Previous delivery explanations.
* Probability delta.
* Delivery event.
* Turning-point badge.
* Auto-scroll during playback.
* Click-to-jump behaviour.

The chart, feed, scoreboard, and controls must use one synchronized replay state.

---

# 27. Playback Controls

Required controls:

* Play.
* Pause.
* Restart.
* Previous delivery.
* Next delivery.
* Playback speed.
* Timeline scrubber.

Recommended speeds:

* 0.5×
* 1×
* 2×
* 4×

Playback must not use overlapping unmanaged timers.

Ensure:

* Pause is immediate.
* Speed changes do not create duplicate playback loops.
* Restart returns to the initial state.
* Scrubbing updates every component.
* Clicking commentary jumps to the correct delivery.
* End-of-replay state is handled cleanly.
* Match changes reset playback correctly.

---

# 28. Visual Design

Use a professional sports-analytics visual direction.

Recommended:

* Dark navy or near-black background.
* Restrained team-color accents.
* Clear typography.
* Strong probability hierarchy.
* Subtle gradients.
* Clean card borders.
* Minimal glow.
* Smooth restrained animation.
* High information clarity.

Avoid:

* Excessive glassmorphism.
* Neon-heavy interfaces.
* Generic AI imagery.
* Large decorative headings.
* Constant motion.
* Cluttered gauges.
* Fake stadium backgrounds.
* Low-contrast text.
* Over-designed charts.
* Animations that delay interaction.

The interface should look like a real sports-data product, not a generic AI landing page.

---

# 29. Accessibility and Responsiveness

For the MVP:

* Support desktop, tablet, and mobile.
* Ensure keyboard-accessible controls.
* Provide visible focus states.
* Avoid relying only on red and green.
* Use readable text contrast.
* Respect reduced-motion preferences.
* Add loading states.
* Add empty states.
* Add error states.
* Prevent horizontal overflow.
* Provide text equivalents for key chart values.

A full formal accessibility audit may be completed later, but basic accessibility is mandatory.

---

# 30. Testing Strategy

## Data and ML Tests

Test:

* File loading.
* Schema validation.
* Match grouping.
* Delivery ordering.
* Legal-ball counting.
* Score accumulation.
* Wicket accumulation.
* Target reconstruction.
* Runs-required calculation.
* Required-run-rate calculation.
* Recent-window features.
* Match-phase calculation.
* Batting-team label.
* Split isolation.
* Leakage assertions.
* Probability bounds.
* Calibration output.
* Explanation selection.
* Turning-point ranking.

## Backend Tests

Test:

* Model startup.
* Health endpoint.
* Match listing.
* Match details.
* Replay endpoint.
* Missing match.
* Invalid request.
* Response schema.
* Probability range.
* Probability complement.
* Delta consistency.

## Frontend MVP Tests

At minimum test:

* Initial page rendering.
* Match selection.
* Play and pause.
* Previous and next.
* Restart.
* Speed change.
* Scoreboard synchronization.
* Chart synchronization.
* Explanation synchronization.
* API error state.

Use representative real-match fixtures whenever possible.

---

# 31. Deployment

Deployment is required only after the MVP works locally.

Possible targets:

* Frontend: Vercel, Netlify, or Cloudflare Pages.
* Backend: Render, Railway, Fly.io, or another appropriate Python host.

Before selecting a host, inspect:

* Model artifact size.
* Memory usage.
* Startup time.
* SHAP computation latency.
* Replay-data size.
* Cold-start behaviour.
* Free-tier limitations.
* CORS configuration.

Create:

* Production build commands.
* `.env.example`.
* Frontend API URL configuration.
* Health check.
* Deployment instructions.
* Local development commands.

Docker is optional for the MVP unless deployment specifically requires it.

Do not claim deployment succeeded unless the deployed application has been tested.

---

# 32. README Requirements

Create a professional README containing:

1. Project title.
2. One-sentence value proposition.
3. Demo screenshot or GIF.
4. Core features.
5. Architecture.
6. Technology stack.
7. Dataset description.
8. Data limitations.
9. Match-state reconstruction.
10. Feature engineering.
11. Leakage-prevention strategy.
12. Model comparison.
13. Calibration results.
14. Explainability method.
15. API endpoints.
16. Local setup.
17. Training commands.
18. Backend run commands.
19. Frontend run commands.
20. Testing commands.
21. Deployment instructions.
22. Known limitations.
23. Future improvements.

Only include genuine metrics after training.

Do not insert invented screenshots, links, performance claims, or deployment URLs.

---

# 33. Required Architecture

The implementation should follow this general flow:

```mermaid
flowchart LR
    A[IPL Ball-by-Ball CSV] --> B[Schema and Data Audit]
    B --> C[Match-State Reconstruction]
    C --> D[Leakage-Safe Feature Engineering]
    D --> E[Match-Level Split]
    E --> F[Baseline Models]
    F --> G[Calibration and Evaluation]
    G --> H[Versioned Model Artifacts]
    H --> I[Inference Service]
    H --> J[Feature Attribution]
    J --> K[Explanation Template Engine]
    C --> L[Historical Replay Dataset]
    I --> M[FastAPI Backend]
    K --> M
    L --> M
    M --> N[React Replay Dashboard]
```

Update the final architecture diagram to reflect the actual implementation.

---

# 34. Build Phases

## Phase 0 — Repository Inspection and Scaffold

* Inspect repository.
* Preserve useful code.
* Configure environments.
* Add linting and formatting.
* Add `.gitignore`.
* Add `.env.example`.

## Phase 1 — Dataset Audit and Scope Decision

* Inspect `IPL.csv`.
* Report exact schema.
* Validate match structure.
* Determine historical-data sufficiency.
* Choose expanded-history or reduced single-season strategy.
* Decide whether the MVP should begin with second innings only.

Do not proceed beyond Phase 1 until the audit is complete.

## Phase 2 — Match-State Reconstruction

* Build normalized legal-delivery states.
* Handle extras and wickets.
* Handle innings completion.
* Validate real matches.
* Add unit tests.

## Phase 3 — Leakage-Safe Features and Splitting

* Build minimum feature set.
* Add match-level split.
* Add historical aggregates only where justified.
* Add leakage assertions.

## Phase 4 — Baseline Models

* Build heuristic baseline.
* Train logistic regression.
* Evaluate calibration.
* Run sanity tests.

## Phase 5 — Stronger Model and Calibration

* Train XGBoost or LightGBM.
* Compare against logistic regression.
* Compare calibration approaches.
* Select the final model using defined criteria.

## Phase 6 — Explanation Engine

* Generate feature contributions.
* Compare consecutive states.
* Build explanation templates.
* Validate explanations on real matches.

## Phase 7 — Turning Points

* Rank probability swings.
* Add turning-point endpoint.
* Validate top events.

## Phase 8 — Backend

* Load artifacts once.
* Implement core endpoints.
* Add schemas and validation.
* Add tests.

## Phase 9 — Frontend Replay MVP

* Build match selector.
* Build scoreboard.
* Build chart.
* Build explanation feed.
* Build synchronized playback.
* Add loading and error states.

## Phase 10 — MVP Polish and Deployment

* Improve responsiveness.
* Complete README.
* Add deployment configuration.
* Verify local and deployed builds.

## Phase 11 — Optional Enhancements

Only after the MVP is complete:

* Scenario builder.
* Post-match summary.
* Advanced momentum indicator.
* Turning-point severity.
* Model-transparency page.
* Player features.
* Advanced accessibility.
* Docker.
* Extended frontend tests.

---

# 35. Definition of Done

The project is complete only when:

* The real dataset has been inspected.
* Dataset limitations are documented.
* Match states are accurately reconstructed.
* Legal balls are handled correctly.
* Real matches have been manually validated.
* Unit tests cover key state calculations.
* Splits are performed by match.
* Leakage assertions pass.
* At least one baseline and one stronger model are evaluated.
* The final model is selected using calibration and cricket logic, not only accuracy.
* Probabilities are calibrated.
* Sanity tests are reported.
* Every replay probability comes from the real model pipeline.
* Every explanation is grounded in the delivery, state, delta, and attribution change.
* Turning points are ranked from real probability movements.
* The backend loads artifacts once.
* Core API endpoints work.
* API tests pass.
* The chart, feed, scoreboard, and controls remain synchronized.
* No hardcoded prediction sequence remains.
* No major button is non-functional.
* README instructions reproduce the local application.
* No fabricated metric, result, screenshot, or deployment claim remains.
* Known limitations are stated honestly.

---

# 36. Start Now

Begin with **Phase 0 and Phase 1 only**.

Your first response must:

1. Inspect the current repository.
2. Locate `IPL.csv`.
3. Report existing code, folders, dependencies, tests, and artifacts.
4. Report the exact CSV schema.
5. Report row count, match count, teams, venues, seasons, and date range.
6. Report missing values and duplicates.
7. Verify whether legal deliveries, extras, wickets, targets, and winners can be reconstructed.
8. Manually inspect at least two matches.
9. Determine whether a larger historical dataset is available.
10. Select the expanded-history or reduced single-season strategy.
11. Recommend second-innings-only, separate-innings, or unified modelling.
12. Recommend chronological holdout or grouped cross-validation based on actual match counts.
13. Identify leakage risks from the actual columns.
14. Propose the normalized match-state schema.
15. Propose the minimum MVP feature set.
16. List unsupported edge cases.
17. List blockers.
18. Stop after presenting the audit and architecture recommendation.

Do not write training code during the first response.

Do not fabricate dataset findings.

If `IPL.csv` is unavailable, create only the repository scaffold and dataset-inspection tooling, clearly state the blocker, and stop schema-dependent work.
