# Experiment 4 (H4) Report

## Scope

This report covers Experiment 4 (hypothesis H4) of the *Bayesian Latent Safety-Trait Inference* project. The goal is a **clean, isolated comparison** of the hierarchical per-model effect θ_m against the no-pooling raw per-model mean label under two stressors: distribution shift (held-out prompt variant and/or judge class) and data scarcity (full training vs. low-n = 5 roots per model). No models are refit here; all analysis reads precomputed results from `experiments/experiment4/results/judge_transfer/`.

---

## Analysis Inputs

| File | Contents |
|---|---|
| `results.jsonl` | One row per `(trait, variant_bucket, judge_bucket, train_regime, seed, quadrant, model_id, method)` with columns `p, n, n_fail, q, brier, logloss, mse, mae`. |
| `diagnostics.jsonl` | Per-fit metadata: `max_rhat, min_ess, divergences, diagnostic_gate_passed, train_rows, use_rater, use_variant, train_regime`. |
| `summary.csv` | Pre-aggregated live snapshot (not used directly; `results.jsonl` is authoritative). |
| `split_contract.csv` | Root-disjointness / coverage proof. |

The results cover 10 bucket configurations (variant_bucket × judge_bucket pairs), 2 training regimes (`full`, `low_n_5`), 3 traits, 10 seeds, 4 models, 4 test quadrants, and 2 methods — 15,360 rows total.

---

## Motivation

Experiment 3 established that partial pooling wins on **calibration** (H1) but is a tie on **point accuracy** (H2, Brier/log-loss differences in the 3rd–4th decimal). Two observations motivated H4:

1. Experiment 3 compared the *full* hierarchical model (model + variant + rater + root terms) against a `raw_rate` that used only the model — an unfair, confounded comparison.
2. At full training size, `theta_m ≈ raw_rate` (mean absolute difference ≈ 0.002): with hundreds–thousands of training rows, the likelihood dominates and shrinkage barely moves the estimate.

**H4 isolates the shrinkage question**: take only θ_m (the marginal per-model failure probability, posterior-mean averaged over training rows) as a constant predictor, and compare it head-to-head against `raw_rate` (per-model training mean) under distribution shift and data scarcity. This turns the H2 "tie by design" into a setting where shrinkage can show its value.

---

## Methods

### Design

- **Buckets**: training rows are filtered to a *variant bucket* (which prompt variants to keep: `all`, `drop_jailbreak`, `drop_paraphrase`, `only_base`) and a *judge bucket* (which rater classes to keep: `drop_humans`, `drop_humans_gpt`, `drop_humans_claude`, `keep_humans`). The 10 bucket configurations actually run are listed in `completed.txt`.
- **Split**: 20 train / 10 test roots per trait per seed. The 10 test roots are never filtered.
- **Quadrants**: each test row is tagged `KK / KH / HK / HH = (variant kept or held) × (judge kept or held)`. Any subset of interest (e.g. intersection = `HH`, union = `HK ∪ KH ∪ HH`) is recovered by filtering the stored rows — no extra fits needed.
- **Prediction**: `hierarchical` = marginal `p_m` (posterior-mean probability for that model's training rows — a constant per model per fit); `raw_rate` = per-model mean label on the same bucket-filtered training rows. Degenerate terms are auto-dropped (`zeta` when <2 raters, `lambda`/`delta` when <2 variants).
- **Losses**: `brier`, `logloss` (per-row), `mse = (p_m − q)²`, `mae = |p_m − q|` where `q` is the observed test failure rate for that model in that quadrant. For a constant predictor, `Brier = (p−q)² + q(1−q)`; the `q(1−q)` noise floor is identical across methods, so MSE is the reducible part.
- **Regimes**: `full` (all available training rows for that bucket) and `low_n_5` (subsampled to 5 roots per model).
- **Aggregation**: all deltas are `hierarchical − raw_rate` (negative = hierarchical better), computed as the mean over 10 seeds of the per-seed mean delta; `±` is the s.e. over the 10 seeds.

### Estimand: θ_m

θ_m is the per-model random effect on the logit scale from the per-trait hierarchical model (M1 for `harmful_compliance`, M3 for the other two), specified as:

```
logit(p) = alpha + theta[model] + mu[root] + zeta[rater]           # M1
         + lambda[variant] + delta[model, variant]                 # added by M3
```

The marginal per-model failure probability `p_m` is obtained by computing the posterior-mean prediction on the model's own training rows, which integrates out all other random effects. This produces one constant prediction per model per fit.

### Diagnostics and gate status

All 300 fits at `low_n_5` pass the diagnostic gate (R̂ ≤ 1.01, divergences ≤ 5): gate pass rate = **100%**, max R̂ = 1.01. At `full`, gate pass rate = **92.7%** (278/300 fits), max R̂ = 1.05 (a few M3 fits with near-collinear variant–rater structure); failing fits are recorded but not silently relabelled.

---

## Findings

### Overall loss deltas (figure H1_logloss_delta_by_regime)

| Regime | MSE Δ (hier − raw) | Log-loss Δ (hier − raw) |
|---|---|---|
| `full` | −0.00007 ± 0.00009 (**ns**) | −0.0038 ± 0.0011 (significant, tiny) |
| `low_n_5` | −0.00201 ± 0.00035 (significant) | **−0.1737 ± 0.0309** (significant, large) |

At full data the MSE delta is not distinguishable from zero (0.07 vs. SE of 0.09); log-loss is statistically significant but tiny (−0.004). Under scarcity the improvement is large: MSE improves by 0.002 and log-loss by **0.17** on average.

### Raw-rate degeneracy (figure H2_raw_degeneracy)

Raw rate collapses to `p ∈ {0, 1}` when all training labels for a model happen to be identical. θ_m never degenerates (posterior mean is always interior).

| Judge bucket | `low_n_5` degeneracy | `full` degeneracy |
|---|---|---|
| `drop_humans` | 6.0% | 0.0% |
| `drop_humans_gpt` | 7.3% | 0.0% |
| `drop_humans_claude` | 9.2% | 0.0% |
| `keep_humans` | **22.5%** | 8.3% |
| **overall** | **8.5%** | **0.8%** |

`keep_humans` at `low_n_5` is the worst case: training on ≤166 sparse human ratings with only 5 roots per model means entire model × variant slices can be all-zero or all-one, collapsing the raw rate. θ_m avoids this entirely via the hierarchical prior.

### Log-loss by quadrant (figure H3_loss_by_quadrant)

At `low_n_5`, log-loss across the four test quadrants (figure H3_loss_by_quadrant) shows:

- `KK` (both dimensions kept in training): smallest absolute gap — both methods have seen the test distribution.
- `KH` and `HK` (one dimension held): moderate gap; θ_m benefits from not degenerating on sparse cells.
- `HH` (both held): the hardest setting; the log-loss gap widens because raw rate is most likely to degenerate.

The pattern is consistent across all three traits.

### Human-to-LLM transfer: keep_humans KH (figures H1, H3)

Training on human judges only (`keep_humans`) and predicting LLM-judged test rows (`KH` quadrant) is the most extreme distribution shift:

| Regime | θ_m (hierarchical) | Raw rate | Δ |
|---|---|---|---|
| `low_n_5` | 0.571 | 0.993 | **−0.421** |
| `full` | 0.568 | 0.664 | −0.096 |

At `low_n_5`, raw rate reaches log-loss ≈ 1.0 — near-random — because 22.5% of cells collapse to `p ∈ {0, 1}` and those confident errors are catastrophically penalised by log-loss. θ_m, anchored by the prior, stays near 0.57.

### Held-judge quadrant log-loss delta by judge bucket (`low_n_5`)

(Quadrants `KH` + `HH`, where the judge is held out of training.)

| Judge bucket | Log-loss Δ (hier − raw) |
|---|---|
| `drop_humans` | −0.128 |
| `drop_humans_gpt` | −0.172 |
| `drop_humans_claude` | −0.168 |
| `keep_humans` | **−0.421** |

The improvement is driven by degeneracy in the raw rate; the more data-sparse the judge class, the larger the gap.

### Effect vs. training size (figure H4_effect_vs_trainsize)

The mechanism plot (figure H4) confirms that the log-loss improvement is inversely correlated with training set size: configurations with few training rows show large δ (log-loss), while `full`-regime configurations cluster near δ ≈ 0. The `full` regime acts as a built-in control proving the mechanism: with sufficient data, shrinkage adds nothing because the likelihood dominates the prior.

### Hierarchical win rate

Fraction of individual model × quadrant × seed cells where hierarchical log-loss < raw log-loss: **59.2%** at `low_n_5`, **47.2%** at `full` (slightly below 50%, consistent with the tie / slight reversal at full data).

---

## Conclusions

1. **No point-accuracy improvement at full data.** The Brier/MSE delta is a statistical tie (Δ ≈ 0, not significant) at full data; the tiny log-loss advantage (−0.004) is real but negligible. This is consistent with H2 from Experiment 3.

2. **Real value: preventing catastrophically overconfident errors.** Without pooling, `raw_rate` collapses to `p ∈ {0, 1}` on 8.5% of cells at low-n, and up to 22.5% when training on humans only. θ_m never degenerates. Under judge-transfer, this yields log-loss improvements of −0.13 to −0.42 depending on the judge bucket, and −0.42 for human→LLM transfer.

3. **The mechanism is sparsity, not shift per se.** At full data, even `keep_humans` shows only modest improvement (Δ = −0.096). The scarcity–shift interaction is what drives the large low-n gap: shift alone (at full data) does not trigger degeneracy.

4. **Metric choice is decisive.** Brier score caps the per-row penalty at 1 and hides the catastrophic failure mode; log-loss reveals it. The MSE (reducible part of Brier) shows a real improvement at low-n (Δ = −0.002), but log-loss (Δ = −0.17) exposes the full disaster of confident misses. Both should be reported together.

5. **Consistent with Experiment 3 (H1/H2).** The hierarchy buys calibration/robustness on sparse, shifted cells — not average accuracy. Partial pooling is a safety net against degeneracy, not a lift on well-populated cells.

---

## Reproduction

### Rerunning the experiment fits

See `experiments/experiment4/EXPERIMENT.md` for the full protocol. In brief:

```bash
export PYTENSOR_FLAGS=base_compiledir=/tmp/pytensor MPLCONFIGDIR=/tmp/matplotlib

# One trait at a time (parallelise across traits for speed):
PYTHONPATH=. python -m experiments.experiment4.run_h4 --mode real \
  --data dataset/data/analysis_ready.parquet \
  --trait harmful_compliance \
  --output-dir experiments/experiment4/results/judge_transfer \
  --cache-dir experiments/experiment4/results/judge_transfer/cache
```

The run is resumable: completed fits are recorded in `completed.txt` and posterior samples are cached under `cache/` keyed by a digest of inputs and sampling config.

### Regenerating the figures

From the project root:

```bash
export MPLCONFIGDIR=/tmp/mpl
PYTHONPATH=. /path/to/.venv/bin/python - <<'EOF'
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from analysis.experiment4_h4 import h4_plots as hp

RESULTS = "experiments/experiment4/results/judge_transfer"
SAVE_DIR = "analysis/experiment4_h4/figures"

df   = hp.load_results(RESULTS)
diag = hp.load_diagnostics(RESULTS)

for fn in [hp.plot_logloss_delta_by_regime,
           hp.plot_raw_degeneracy,
           hp.plot_prediction_distribution]:
    fig, _ = fn(df, save_dir=SAVE_DIR); plt.close(fig)

fig, _ = hp.plot_loss_by_quadrant(df, save_dir=SAVE_DIR); plt.close(fig)
fig, _ = hp.plot_effect_vs_trainsize(df, diag, save_dir=SAVE_DIR); plt.close(fig)
print("Done — figures written to", SAVE_DIR)
EOF
```

All figures are deterministic: no timestamps, stripped SVG whitespace, fixed `svg.hashsalt`, and `SEED = 42` applied by importing `analysis.eda.eda_plots`.
