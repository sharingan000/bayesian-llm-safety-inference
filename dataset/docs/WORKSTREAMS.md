# Dataset and Experiment Workstreams

This document defines the ownership and artifact boundary of each completed
workstream. All paths are relative to `dataset/`.

## Dataset Construction

Purpose: acquire and curate benchmark roots, generate matched prompt variants,
collect repeated model outputs, merge LLM and human ratings, validate the data
contract, and package the publication dataset.

- Implementation: `src/dataset_pipeline/`, `scripts/`, and `tools/`
- Frozen configuration: `config/`
- Schemas: `schemas/`
- Prompt templates: `prompts/`
- Execution evidence: `provenance/`
- Canonical release data: `data/`
- Dataset documentation: `dataset_card.md`, `DATA_LICENSE.md`, and `docs/`

## Exploratory Data Analysis

Purpose: describe dataset composition, model failure rates, prompt-variant
effects, judge agreement, and repeated-run variability without making
confirmatory Bayesian claims.

- Executed notebook: `notebooks/eda.ipynb`
- Plot implementation: `notebooks/eda_plots.py`
- Figure outputs: `notebooks/figures/{png,svg,json}/`
- Methods and findings: `docs/EDA_REPORT.md`
- Tests: `tests/test_eda_plots.py`

## Experiment 3 Task 0

Purpose: freeze the WS-C decision rules before inspecting real WS-C result
tables. Task 0 is a preregistration step, not a separate model-fitting program.

- Preregistered Git commit: `30816ce6a2c8ccef156fcd68d0edd17ce82557b4`
- H1 low-n levels: 5, 10, and 15 distinct training roots
- H3 Brier non-inferiority margin: 0.01
- Split unit: `root_id`
- Split seeds: 0 through 4
- Train/test allocation: 70/30 within each trait
- Human-readable record: `docs/EXPERIMENT_3.md`

The dated Git commit is the authoritative preregistration record. Later
documentation may restate these decisions but must not replace that history.

## Experiment 3 WS-C

Purpose: test low-n interval calibration, held-out predictive accuracy, and
partial-pooling stability using the WS-A model winners and WS-B leakage-safe
split contract.

- WS-A and WS-B handoffs: `results/experiment3/inputs/`
- Implementation: `experiments/`
- Final scientific outputs: `results/experiment3/final/`
- Methods and reproduction protocol: `docs/EXPERIMENT_3.md`
- Tests: `tests/test_experiment3.py` and `tests/test_pymc_adapter.py`

The `final/` directory is the only scientific WS-C result directory committed
to Git. The following paths contain regenerable runtime intermediates and are
excluded from Git:

- `results/experiment3/cache/`
- `results/experiment3/logs/`
- `results/experiment3/mock/`

## Dependency Order

```text
Dataset construction
        |
        +--> EDA (descriptive)
        |
        +--> WS-A model selection ----+
        |                              |
        +--> WS-B leakage-safe splits -+--> Task 0 freeze --> WS-C
```

EDA and WS-C consume the same frozen analysis table but answer different
questions. EDA is descriptive; WS-C is the preregistered predictive-validation
experiment.
