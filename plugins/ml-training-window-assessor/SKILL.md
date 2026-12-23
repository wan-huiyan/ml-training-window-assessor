---
name: ml-training-window-assessor
description: >
  Works out how many usable training months each model output really has once its labels have had
  time to arrive, and whether older data can safely be added. Use when the user asks "can we train
  on more data?", "how far back can we go?", "can we extend the training window?", "our model only
  has N months of data", "not enough historical data", "how many complete seasonal cycles?",
  "which data source is the bottleneck for training history?", or about lookforward windows
  eating into training months. Not for judging whether one field should be added
  (use ml-feature-evaluator).
author: wan-huiyan
version: 3.1.0
date: 2026-12-23
---

# ML Training Window Assessor

Evaluate whether and how far a model's training window can be extended by incorporating
a new data source or removing a data dependency bottleneck.

## Problem

Multi-output temporal models (e.g., upgrade, renewal and cancellation predictions) often have training
windows that are shorter than they appear. A nominal date range of "10 months" may actually
be 3 months for one output and 9 months for another, due to dynamic lookforward windows
and label validity constraints. This leads to:

- Models that have never seen a complete seasonal cycle for some outputs
- Overconfident claims about training data sufficiency
- Missed opportunities to extend the window by swapping data sources

## Context / Trigger Conditions

Use this skill when:
- The user asks "can we train on more data?", "how far back can we go?" or "can we extend the training window?"
- The user says the model "only has X months of training data"
- Training data is bottlenecked by one data source (e.g., behavioral events start recently)
- A multi-output model has per-output lookforward windows of different lengths
- The user asks about using CRM/static features to train on older data
- Seasonal patterns exist but training doesn't cover full cycles
- Someone wants to train on pre-launch data by dropping behavioral features
- The user wants to include older records or historical data by adding a new data source
- Lookforward windows eat into the effective training months
- There is "barely any training data", or one output has much less data than the others
- "Should we add older data from before the tracking pixel was installed?" or "from before [system] was set up?"

## Solution

### Step 1: Compute Per-Output Valid Training Months

The effective training window is NOT `end_date - start_date`. A monthly target date `d` counts for
an output only when its whole label window was observed:

```
d >= start_date
d >= labels_recorded_from            (or the date labels were backfilled to)
d + lookforward[output] <= data_available_through
valid_months[output] = number of first-of-month dates d that satisfy all three
```

Where `lookforward[output]` is the number of days needed for the label to materialize. With one
data cut-off, the longest lookforward ends earliest. If lookforward changes with the target date,
pass the longest value, or compute a label end date per row and apply the same rule.

Run the script that ships with this skill rather than doing the date arithmetic by hand:

```bash
python3 "${CLAUDE_SKILL_DIR}/scripts/valid_months.py" \
  --start 2025-01-01 --extended-start 2023-01-01 \
  --labels-from 2023-01-01 --data-through 2025-12-31 \
  --output upgrade=90 --output renew=180 --output cancel=270
```

Always report per-output figures, never a single aggregate.

### Step 2: Identify the Binding Constraint

Check BOTH sides:

1. **Feature availability:** When does each data source have meaningful volume?
   - Query: `SELECT DATE_TRUNC(created_date, MONTH), COUNT(*) GROUP BY 1 ORDER BY 1`
   - Look for the month where volume becomes "meaningful" (hundreds+ per month)

2. **Label availability:** When do outcome labels begin?
   - Query: `SELECT DATE_TRUNC(label_date, MONTH), COUNT(*) GROUP BY 1 ORDER BY 1`
   - Labels may be sparse initially — check if volume is enough to learn from

The earliest valid target_date = `max(feature_start + lookback, label_start)`, where
`label_start` is the date outcome recording began or was backfilled to.

**Either side can be the bottleneck:**
- Current model may be feature-bound (e.g., behavioral events start recently)
- Extended model may be label-bound (e.g., CRM features go back years but labels don't)

### Step 3: Check That Lookforward Does Not Reach Into Unrecorded Time

It is tempting to say a lookforward window "bridges" a gap: a `target_date` before labels begin,
whose window ends after they begin. **Do not count it.** Outcomes that happened before recording
started are missing, so those rows look like negatives when they were not.

Example: labels are recorded from 2024-03-01, `target_date = 2024-01-01`, lookforward 270 days.
The window runs to 2024-09-27, but January and February outcomes were never written. The date is
valid only if those outcomes were backfilled, which you confirm by counting label events in the
gap and comparing with the same months a year later.

### Step 4: Quantify the Extension Benefit

For each output, compute:

| Metric | Current | Extended | Gain |
|--------|---------|----------|------|
| Valid training months | X | Y | Y-X |
| Complete seasonal cycles | N | M | M-N |
| Label volume in extension period | - | K | new data |

The most compelling argument is usually **complete seasonal cycles gained** — going from
0 to 1 complete annual cycle for one output is more valuable than one more month for another.

### Step 5: Drift-Aware Feature Validation in Extension Period

Run three checks before accepting extension data. See `references/drift-validation.md`
for code, SQL queries, and implementation details. Compute PSI with
`scripts/psi.py` (bins come from the current period, with open ends).

**5a: PSI per feature.** Compute Population Stability Index between extension and current
periods. Thresholds: <0.10 safe, 0.10-0.25 caution, >0.25 investigate. If >20% of features
exceed 0.25, treat it as evidence against extending (Step 6).

**5b: Label distribution stability.** Check positive rate per quarter per output. Shift
>5pp warrants investigation. If correlated with seasonal patterns → expected. If not → halt
extension for that output.

**5c: Feature-outcome relationship stability.** Compute per-period univariate AUC for top
features. If any feature's AUC flips direction between periods, that's concept drift at
the feature level.

### Step 5.5: Temporal Stability Test via Purged Walk-Forward CV

Standard k-fold CV on temporal data leaks information. Use purged walk-forward CV with
embargo = max(lookforward) across all outputs. See `references/drift-validation.md` for
implementation with `timeseriescv` or manual purge logic.

Run twice: (1) current window baseline, (2) extended window. If AUC degrades >0.01 on
recent test folds, the extension is hurting.

### Step 6: Choose Architecture (Drift-Informed)

**Option A: Extended Training Window (single model)**
- Change `start_date` to the earlier date
- Add `has_[data_source]` binary flag for the data source that's missing in older data
- Tree models (XGBoost, LightGBM) handle missing values natively
- Pro: Simpler. Con: Risk of model learning "no behavioral data" as temporal proxy.

**Option B: Companion Model**
- Train a separate model on the extended window using only universally-available features
- Feed its output as a feature into the main model
- Pro: Clean separation. Con: Two models to maintain.

**Decision heuristic (drift-informed):**

```
IF Step 5a shows <20% of features with PSI > 0.25
   AND Step 5c shows no feature-outcome relationship flips
   AND Step 5.5 shows no AUC degradation on recent test folds:
   → Option A (extend with full data)

ELIF Step 5a shows >50% of features with PSI > 0.25
   OR Step 5c shows multiple relationship flips:
   → Treat Option A as unsafe until shown otherwise. Score Option B (companion model on
     stable features) and "do not extend" on the same purged folds and keep the better one.

ELSE (moderate drift, 20-50% features shifted):
   → Option A with feature selection:
     Exclude features with PSI > 0.25 from extension period rows.
     Keep them as NaN (XGBoost handles natively).
```

Whatever the branch, the purged walk-forward comparison in Step 5.5 decides. These thresholds
only say what to try first.

## Implementation Pitfalls

When implementing Option A, avoid these traps. See `references/pitfalls.md` for full
details, code examples, and references.

1. **`.fillna(0)` destroys XGBoost's NaN routing.** Gate `.fillna(0)` on the data source's
   availability date — only fill 0 for post-tracking rows. Pre-tracking rows must stay NaN
   so XGBoost's sparsity-aware algorithm can learn separate routing per population.

2. **Sentinel values need gating too.** Use `999` (not `-1`) for "never occurred" sentinels.
   Pre-tracking rows should be NaN (not sentinel) — sentinel means "tracking existed but
   event never occurred," which is a different signal than "tracking didn't exist."

3. **Preprocessing parity across pipeline files.** The gated fillna logic must be identical
   in training, serving, dashboard, and export scripts. Extract into a shared function.
   Serving script may not need changes if all served data is post-tracking.

4. **Standard CV on temporal data leaks.** Always use purged CV with embargo matching
   the lookforward window (Step 5.5). Compare purged vs standard CV AUC — if gap > 0.02,
   you have leakage.

## Post-Extension Monitoring

After deploying, monitor for drift. See `references/drift-validation.md` for code.

- **Batch:** Monthly PSI checks. If >20% of features exceed 0.25 → retrain. If positive
  rate shifts >5pp → investigate.
- **Streaming:** Use River's ADWIN for real-time drift detection on prediction confidence.
- **Temporal safety:** Every feature must be computable from data available at
  `target_date - 1 day`. Temporian enforces this by default.

## Verification

After computing per-output training windows:

1. Cross-check against the actual SQL/config:
   - What is `start_date`, `end_date`, `data_available_through`?
   - How is lookforward computed? (static vs dynamic)
   - How is `label_valid` defined?

2. Validate label volume in the extension period:
   - Are there enough positive labels per month to learn from?
   - Is the positive rate stable or does it shift? (Step 5b)

3. Run drift checks on the extension period:
   - PSI for all features (Step 5a)
   - Feature-outcome relationship stability (Step 5c)

4. Test the extended model with proper temporal CV:
   - Use purged walk-forward CV with embargo (Step 5.5)
   - Compare per-output AUC: current window vs extended window
   - Check calibration across both time periods
   - Verify no temporal leakage (compare purged vs standard CV AUC)

5. Validate feature importance across periods:
   - Compare feature importance rankings between pre-extension and post-extension subsets
   - CRM/static features should dominate in pre-extension period (where behavioral = NaN)
   - Behavioral features should add value in post-extension period
   - If behavioral features rank high in the pre-extension period, something is wrong
     (they should be NaN there)
   - Use partial dependence plots for top CRM features — should be similar across periods

## Example

A made-up subscription product with three outputs. Product usage tracking starts 2025-01-01. CRM
fields and outcome labels go back to 2023-01-01. Data is complete through 2025-12-31. This table
is the output of the command in Step 1:

| Output | Lookforward (days) | Last usable target date | Months from 2025-01-01 | Months from 2023-01-01 | Gain |
| --- | --- | --- | --- | --- | --- |
| upgrade | 90 | 2025-10-01 | 10 | 34 | +24 |
| renew | 180 | 2025-07-01 | 7 | 31 | +24 |
| cancel | 270 | 2025-04-01 | 4 | 28 | +24 |

On paper the current window is 12 months. The cancellation output has 4, and none of the three has
a full year. Starting in 2023 gives each output at least two full years. The dates say the
extension is possible, not that it is safe: run Steps 5 and 5.5 on the real data before changing
`start_date`.

## Input / Output Contract

**Input requires:** The user provides (or the skill asks for) the following context:
- Model type (single-output or multi-output) and output names
- Current training window dates (`start_date`, `end_date`, `data_available_through`)
- Lookforward window per output (static or dynamic)
- Data sources and their availability dates (e.g., "CRM since 2022, behavioral since Aug 2024")
- Label definition and when labels begin

**Output produces:** A structured assessment containing:
- Per-output valid training months table (current vs extended)
- Binding constraint identification (features vs labels)
- Drift analysis results (PSI, label stability, feature-outcome AUC)
- Architecture recommendation (Option A / Option B / do not extend)
- Purged walk-forward CV comparison if data is available

## Composability

**Handoff points:**
- Then use `ml-feature-evaluator` to evaluate individual features available in the extension period
- If the user asks "should we add feature X?" suggest using `ml-feature-evaluator` instead
- After this assessment, the next step is implementation (modify training pipeline `start_date` and preprocessing)

**Error handling:** If the assessment fails due to insufficient information (e.g., unknown lookforward windows or missing data source dates), the skill asks clarifying questions before proceeding. If PSI computation fails due to sparse data, it gracefully degrades to qualitative drift assessment.

**Safety:** This skill is safe to re-run multiple times. Running the assessment again with updated dates produces updated results with no side-effects. The analysis is read-only and does not modify any training pipeline or data.

**Dependencies:** Depends on Python with `numpy`, `pandas`, `sklearn` for drift analysis code snippets (`scripts/valid_months.py` and `scripts/psi.py` need only the standard library). The `timeseriescv` package is recommended for purged CV but manual implementation is provided as a fallback. Alternatively, `mlfinlab` provides equivalent CPCV functionality.

**Scope:** This skill is scoped to training window extension decisions only. It is out of scope for feature engineering, model selection, hyperparameter tuning, deployment, or serving pipeline changes.

**Compatibility:** Requires XGBoost >= 1.0, LightGBM >= 3.0, or any scikit-learn compatible model. PSI thresholds (0.10, 0.25) follow industry standard conventions. Requires Python >= 3.8.

## Notes

- This skill complements `ml-feature-evaluator` — that skill asks "was this feature known at prediction time?",
  this one asks "can we extend the training window?"
- The per-output computation is critical for multi-output models. Single-output models
  can use a simpler calculation but should still check label validity.
- `data_available_through` is a moving target — as more time passes, the valid window
  for each output extends. Recompute periodically.
- See also: `ml-feature-evaluator` for the value diagnostic when evaluating
  the features available in the extension period.

## References

See `references/drift-validation.md` and `references/pitfalls.md` for full reference
tables with links and star counts.
