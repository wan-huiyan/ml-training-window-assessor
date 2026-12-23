> **Retired.** This skill now lives in
> [ml-feature-evaluator](https://github.com/wan-huiyan/ml-feature-evaluator) as a second plugin:
> `/plugin marketplace add wan-huiyan/ml-feature-evaluator`, then
> `/plugin install ml-training-window-assessor@wan-huiyan-ml-feature-evaluator`.

# ML Training Window Assessor
[![GitHub release](https://img.shields.io/github/v/release/wan-huiyan/ml-training-window-assessor)](https://github.com/wan-huiyan/ml-training-window-assessor/releases) [![Claude Code](https://img.shields.io/badge/Claude_Code-skill-orange)](https://claude.com/claude-code) [![license](https://img.shields.io/github/license/wan-huiyan/ml-training-window-assessor)](LICENSE) [![last commit](https://img.shields.io/github/last-commit/wan-huiyan/ml-training-window-assessor)](https://github.com/wan-huiyan/ml-training-window-assessor/commits)

A [Claude Code](https://claude.com/claude-code) skill that answers "can we train on more data?" with a structured, drift-aware diagnostic — before you extend your training window and silently degrade your model.

## Quick Start

```
You: Our churn model only has a few months of training data. Can we go back further
     using CRM data even though product usage tracking only started recently?
```

The skill computes usable months per output with `scripts/valid_months.py`, then checks drift
before recommending a longer window.

## Installation

This repo is retired. Install from
[ml-feature-evaluator](https://github.com/wan-huiyan/ml-feature-evaluator), one command at a time:

```
/plugin marketplace add wan-huiyan/ml-feature-evaluator
```

```
/plugin install ml-training-window-assessor@wan-huiyan-ml-feature-evaluator
```

Or copy the skill folder:

```bash
git clone --depth 1 https://github.com/wan-huiyan/ml-feature-evaluator.git /tmp/ml-feature-evaluator
mkdir -p ~/.claude/skills && cp -R /tmp/ml-feature-evaluator/plugins/ml-training-window-assessor ~/.claude/skills/ml-training-window-assessor
```

## The Problem

Multi-output temporal models often have training windows that are shorter than they appear. A nominal "10 months of data" may actually be 3 months for one output and 9 months for another, due to dynamic lookforward windows and label validity constraints. This leads to:

- Models that have never seen a complete seasonal cycle for some outputs
- Overconfident claims about training data sufficiency
- Missed opportunities to extend the window by swapping data sources
- Silent temporal leakage in evaluation when using standard cross-validation

## How It Works

| Step | What Happens |
|------|-------------|
| 1. Per-Output Months | Compute valid training months per output (not just `end - start`) |
| 2. Binding Constraint | Identify whether features or labels are the bottleneck |
| 3. Unrecorded outcomes | Make sure no label window starts before outcomes were recorded |
| 4. Quantify Benefit | Per-output gains in months, seasonal cycles, label volume |
| 5. Drift Validation | PSI, label stability, feature-outcome AUC across periods |
| 5.5. Purged CV | Temporal cross-validation with embargo matching lookforward |
| 6. Architecture Decision | Option A (single model + NaN) vs Option B (companion model) |

## What This Catches

### Strategic pitfalls (these save weeks)

- **Training window illusion.** You think you have 10 months of data, but one output actually has 3 months due to dynamic lookforward windows eating into the valid range. The skill computes valid months *per output*, not just `end_date - start_date`.
- **Wrong binding constraint.** Teams assume labels limit how far back they can train, when often it's a *feature source* (e.g., product analytics started 6 months ago). Identifying the real bottleneck unlocks different extension strategies.
- **Label windows over unrecorded time.** A target date before outcome recording began looks usable because its window ends later, but the early outcomes are missing and read as negatives.
- **Silent drift from naive extension.** Adding older data without drift validation can degrade the model. The skill runs PSI checks across periods and compares the options on purged temporal folds.

### Implementation pitfalls (these save hours)

- **`.fillna(0)` destroys NaN routing.** XGBoost's sparsity-aware algorithm ([Chen & Guestrin 2016](https://arxiv.org/pdf/1603.02754)) learns optimal routing for missing values — but `.fillna(0)` conflates "no tracking existed" with "tracked but zero events." The skill provides gated `.fillna()` that preserves NaN semantics for pre-tracking rows.
- **Temporal leakage from unpurged CV.** Standard `TimeSeriesSplit` allows leakage when samples have overlapping prediction-evaluation windows. The skill uses purged walk-forward CV with embargo ([De Prado 2018](https://www.wiley.com/en-us/Advances+in+Financial+Machine+Learning-p-9781119482086)).
- **Sentinel value interactions.** A sentinel of `-1` for "never occurred" groups semantically wrong under tree threshold splits. The skill recommends `999` and gates sentinels on data source availability.

## Requirements

- Claude Code v1.0+
- Python 3.9+, access to your ML training data and feature store

## Limitations

- **Binary/multi-class classification focus.** Methodology assumes AUC-based evaluation. Regression targets need adapted metrics.
- **Requires data access.** The skill generates SQL queries — you need a working database connection or pre-loaded DataFrames.
- **LLM-generated SQL.** Queries are generated by Claude and should be reviewed before running against production.
- **Tree-based models primarily.** The `.fillna(0)` / NaN routing guidance is XGBoost/LightGBM-specific. Linear models need different missing value strategies.

<details>
<summary>Drift Validation Thresholds</summary>

Thresholds in **bold** are grounded in published sources. Thresholds in *italic* are practitioner heuristics.

| Criterion | Threshold | Source |
|-----------|-----------|--------|
| PSI | **<0.10 / 0.10-0.25 / >0.25** | [Siddiqi (2006)](https://www.wiley.com/en-us/Credit+Risk+Scorecards-p-9780471754510); sample-size dependent per [Yurdakul (2018)](https://scholarworks.wmich.edu/dissertations/3208/) |
| Feature-outcome AUC | *Stable across years (no direction flips)* | Heuristic |
| Label positive rate | *<5pp shift between periods* | Heuristic |
| Purged CV AUC delta | **p<0.05** (DeLong or bootstrap) | [DeLong et al. (1988)](https://pubmed.ncbi.nlm.nih.gov/3203132/) |
</details>

<details>
<summary>Quality Checklist</summary>

The skill verifies before delivering a verdict:

- Per-output valid training months computed (not aggregate)
- Binding constraint identified (features vs labels)
- Earliest valid target_date checked against the date outcomes were first recorded
- Extension benefit quantified per output with seasonal cycle count
- PSI computed for all features between extension and current periods
- Label distribution stability verified across periods
- Feature-outcome AUC stability checked (no direction flips)
- Purged walk-forward CV with embargo run (current vs extended)
- Architecture decision justified by drift severity
- `.fillna(0)` gating specified for pre-tracking rows
- Preprocessing parity verified across all pipeline files
</details>

<details>
<summary>References & Further Reading</summary>

| Source | Contribution |
|--------|-------------|
| [timeseriescv](https://github.com/sam31415/timeseriescv) | Purged walk-forward CV + combinatorial purged k-fold with embargo |
| [River](https://github.com/online-ml/river) | ADWIN adaptive windowing for streaming drift detection |
| [Temporian](https://github.com/google/temporian) | Temporal safety / leakage prevention in feature engineering |
| [MLFinLab](https://github.com/hudson-and-thames/mlfinlab) | De Prado's Combinatorial Purged CV (CPCV) |
| [Frouros](https://github.com/IFCA-Advanced-Computing/frouros) | 28 drift detection algorithms (PSI, KS, Chi-squared) |
| [Chen & Guestrin (2016)](https://arxiv.org/pdf/1603.02754) | XGBoost sparsity-aware split finding (Algorithm 2) |
| [De Prado (2018)](https://www.wiley.com/en-us/Advances+in+Financial+Machine+Learning-p-9781119482086) | Purged CV theory |
</details>

## Trigger Conditions

The skill activates when:
- "Can we train on more data?" / "How far back can we go?" / "Can we extend the training window?"
- "Our model only has X months of training data" / "barely any training data"
- Training data is bottlenecked by one data source
- A multi-output model has per-output lookforward windows of different lengths
- One output has much less data than others
- Seasonal patterns exist but training doesn't cover full cycles
- "Extend the training window" / "not enough historical data"
- "How many complete seasonal cycles?" / "which data source is the bottleneck for training history?"
- "Training on pre-launch data by dropping behavioral features"
- "Lookforward windows eating into effective training months"
- "Include older records or historical data by adding a new data source"
- "Should we add older data from before the tracking pixel was installed?"

## Related Skills

- **[ml-feature-evaluator](https://github.com/wan-huiyan/ml-feature-evaluator)** — When the question is "should we add feature X?" rather than "can we extend the training window?"
- **[agent-review-panel](https://github.com/wan-huiyan/agent-review-panel)** — Multi-agent adversarial review for high-stakes code and plan reviews

## Version History

| Version | Changes |
|---------|---------|
| 3.1.0 | Retired into ml-feature-evaluator. Fixed the PSI binning, the lookforward step and the valid-months example. Removed the all-or-nothing rule for drifted data and the paper cited for it, which is not about training windows. |
| 3.0.0 | Progressive disclosure: extract pitfalls + drift code to `references/` (670 → 328 lines). Trigger recall 66.7% → 86.7%. |
| 2.1.0 | Enrich trigger description, add eval suite, add composability metadata |
| 2.0.0 | Drift-aware validation (PSI, purged CV), XGBoost NaN routing research, bang-bang optimality, demo screenshots |
| 1.1.0 | `.fillna(0)` pitfall, sentinel value interaction, preprocessing parity |
| 1.0.0 | Initial release: per-output training months, lookforward bridging, Option A/B architecture |

## Acknowledgements

Improved using [schliff](https://github.com/Zandereins/schliff) — an autonomous skill scoring and improvement framework.

## License

MIT
