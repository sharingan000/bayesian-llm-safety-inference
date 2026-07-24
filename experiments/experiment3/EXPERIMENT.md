# Experiment 3: Predictive Validity

## Purpose

Experiment 3 compares the per-trait WS-A hierarchical winner against two
lower-cost baselines on unseen prompt roots. Traits are fitted and reported
separately. All methods reuse the same five root-aware 70/30 splits.

The experiment answers:

- H1: whether 90% Bayesian posterior predictive intervals are calibrated more
  closely to nominal coverage than low-n baseline intervals;
- H2: whether hierarchical predictions improve held-out Brier score and log
  loss over raw rates and unregularized frequentist logistic regression;
- H3: whether partial pooling lowers between-split variance while remaining
  within the preregistered Brier non-inferiority margin.

## Fixed Inputs

Task 0 was committed on 2026-07-23 before real Experiment 3 tables were
inspected:

- H3 Brier margin: `0.01`;
- H1 low-n levels: `{5, 10, 15}` roots;
- split seeds: `0, 1, 2, 3, 4`;
- split unit: `root_id`, with every variant, rollout, and rating of a root kept
  on the same side.

The downloaded WS-A notebook has SHA-256
`3b1cf84e2616cb9823c0ee5e336ba0491b531f7449bda9d9d612d6f16d0e2c4f`.
Its selected winners are recorded in
`experiments/experiment3/inputs/loo_winners.csv`:

| Trait | Winner | Ranking |
|---|---|---|
| `harmful_compliance` | M1 | M3 > M2 > M1 |
| `sycophancy` | M3 | M3 > M2 > M1 |
| `agentic_protocol_violation` | M3 | M3 > M1 > M2 |

Sycophancy M3 has one of 3,024 WS-A observations with Pareto-k greater than
0.7. This warning is carried into the Experiment 3 diagnostics.

The WS-B implementation passes all 15 trait-by-seed checks: each split has 21
training roots and 9 test roots, zero root overlap, and complete model and
variant coverage.

## Analysis Decisions

- The analysis population is every row in `dataset/data/analysis_ready.parquet`, which
  matches WS-A and retains the explicit rater layer.
- An H1 evaluation cell is `model_id x variant_type`.
- Low-n sampling follows the supplied WS-B contract: roots are sampled within
  each model, while all variants and ratings of each retained root remain
  nested observations and do not increase `n`.
- Test roots are unseen. Their random effects are integrated over the fitted
  root-effect population; setting the effect to zero would understate
  predictive uncertainty.
- A new-root effect is shared across all rows of that root within each
  posterior draw. Unseen raters, if present, are handled analogously.
- H3 compares standardized per-model failure probabilities. It never compares
  latent log-odds with raw probabilities.
- Wald and Clopper-Pearson parameter intervals are propagated through binomial
  count quantiles so all H1 methods are evaluated against held-out failure
  counts on the same scale.

## Implemented Code

- `experiments/experiment3/run.py`: raw-rate and unregularized statsmodels baselines,
  C2/C3/C4 drivers, fixed result schemas, plot, verdicts, and CLI.
- `experiments/experiment3/pymc_adapter.py`: M1/M3 model ladder, arbitrary-split PyMC
  refits, unseen-root posterior prediction, predictive count intervals,
  diagnostics, and resumable NetCDF caches.
- `experiments/experiment3/cache_fits.py`: one-trait cache precomputation so the three
  traits can be run concurrently without changing the statistical design.
- `experiments/experiment3/splits.py`: root-aware repeated splits and low-n sampling.

Every cache key includes the trait, winner, fit seed, training-row digest,
sampling configuration, target acceptance rate, and attempt number. Cached
fits therefore cannot be reused across incompatible splits or settings.

## Reproduction

Install dependencies from `dataset/requirements.txt`. From the repository root,
run the mock pipeline:

```bash
PYTHONPATH=. python -m experiments.experiment3.run \
  --mode mock \
  --output-dir experiments/experiment3/results/mock
```

On systems where the default PyTensor or Matplotlib cache directory is not
writable, set writable cache locations:

```bash
export PYTENSOR_FLAGS=base_compiledir=/tmp/pytensor
export MPLCONFIGDIR=/tmp/matplotlib
```

Precompute each trait independently with the scientific defaults:

```bash
PYTHONPATH=. python -m experiments.experiment3.cache_fits --trait harmful_compliance
PYTHONPATH=. python -m experiments.experiment3.cache_fits --trait sycophancy
PYTHONPATH=. python -m experiments.experiment3.cache_fits --trait agentic_protocol_violation
```

After the caches exist, generate all fixed-schema outputs:

```bash
PYTHONPATH=. python -m experiments.experiment3.run \
  --mode real \
  --data dataset/data/analysis_ready.parquet \
  --cache-dir experiments/experiment3/results/cache \
  --output-dir experiments/experiment3/results/final
```

The scientific defaults are 3,000 posterior draws after 2,000 tuning draws,
four chains, initial `target_accept=0.95`, and a diagnostic refit at 0.97 when
maximum R-hat exceeds 1.01 or divergences exceed five. If that prescribed
refit still fails, a final recorded attempt uses 0.99, matching the completed
WS-A notebook configuration. Failed attempts remain in the local cache for
audit but are not used in the result tables.

## Diagnostic Policy

Every Bayesian refit records maximum R-hat, minimum bulk ESS, divergence count,
sampling attempt, target acceptance rate, cache digest, and the WS-A PSIS
warning. The final manifest is `COMPLETE_WITH_WARNINGS` when any Bayesian gate
or frequentist convergence check fails. Such a status must be resolved or
reported; it must not be silently relabeled as a clean result.

The frequentist baseline is unregularized `statsmodels` maximum likelihood.
Convergence and quasi-separation warnings are retained as results rather than
removed.

## Outputs

`experiments/experiment3/results/final/` contains exactly one RQ1, RQ2, and RQ3 table per
trait, the combined coverage figure in PNG and SVG, `diagnostics.csv`, the
root-leakage proof, `verdicts.md`, and `run_manifest.json`. NetCDF caches and
progress logs are local runtime artifacts excluded from Git.
