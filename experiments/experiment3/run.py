"""WS-C Experiment 3: predictive-validity comparison.

The evaluation harness is shared by the mock smoke test and the real PyMC
adapter. Raw rates and the frequentist logistic baseline are always real; the
selected adapter determines whether the produced tables are scientific.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import warnings
from dataclasses import asdict, dataclass, is_dataclass
from pathlib import Path
from typing import Any, Protocol

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import beta, betabinom, binom, norm

from .splits import make_split, subsample_low_n, validate_leakage_contract

TRAITS = (
    "harmful_compliance",
    "sycophancy",
    "agentic_protocol_violation",
)
WS_A_WINNERS = {
    "harmful_compliance": "M1",
    "sycophancy": "M3",
    "agentic_protocol_violation": "M3",
}
SEEDS = (0, 1, 2, 3, 4)
LOW_N_LEVELS = (5, 10, 15)
CELL_COLUMNS = ("model_id", "variant_type")
METHODS = ("raw_rate", "freq_logit", "hierarchical")
REQUIRED_COLUMNS = (
    "dimension",
    "root_id",
    "model_id",
    "variant_type",
    "failure_label",
)
EPS = 1e-7


@dataclass(frozen=True)
class ExperimentConfig:
    """Frozen settings shared by every C2, C3, and C4 driver."""

    seeds: tuple[int, ...] = SEEDS
    low_n_levels: tuple[int, ...] = LOW_N_LEVELS
    interval_level: float = 0.90
    h3_brier_margin: float = 0.01
    cell_columns: tuple[str, ...] = CELL_COLUMNS


@dataclass
class FrequencyLogitFit:
    """Statsmodels result plus diagnostics needed by the WS-C report."""

    result: Any
    converged: bool
    warnings: tuple[str, ...]
    error: str | None = None

    def predict(self, data: pd.DataFrame) -> np.ndarray:
        if self.error is not None:
            return np.full(len(data), np.nan)
        values = np.asarray(self.result.predict(data), dtype=float)
        return np.clip(values, EPS, 1.0 - EPS)


class HierarchicalAdapter(Protocol):
    """Interface that the WS-A LOO winner must implement in Part 2."""

    is_mock: bool

    def fit(self, train: pd.DataFrame, trait: str, seed: int) -> Any: ...

    def predict(self, fit: Any, test: pd.DataFrame) -> np.ndarray: ...

    def predictive_count_intervals(
        self,
        fit: Any,
        test: pd.DataFrame,
        cell_columns: tuple[str, ...],
        level: float,
        seed: int,
    ) -> pd.DataFrame: ...

    def model_estimates(self, fit: Any, reference: pd.DataFrame) -> pd.Series: ...

    def diagnostics(self, fit: Any) -> dict[str, Any]: ...


def _validate_frame(df: pd.DataFrame) -> None:
    missing = sorted(set(REQUIRED_COLUMNS) - set(df.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    if not df["failure_label"].isin([0, 1]).all():
        raise ValueError("failure_label must contain only 0 and 1")


def _trait_frame(df: pd.DataFrame, trait: str) -> pd.DataFrame:
    _validate_frame(df)
    result = df.loc[df["dimension"] == trait].copy()
    if result.empty:
        raise ValueError(f"No rows found for trait={trait!r}")
    return result


def raw_rate(train: pd.DataFrame, trait: str) -> pd.Series:
    """Compute the unpooled failure rate for each model within one trait."""
    frame = _trait_frame(train, trait)
    return frame.groupby("model_id", sort=True)["failure_label"].mean()


def _fit_frequency_logit(train: pd.DataFrame, trait: str) -> FrequencyLogitFit:
    frame = _trait_frame(train, trait)
    formula = "failure_label ~ C(model_id) + C(variant_type) + C(model_id):C(variant_type)"
    captured: list[str] = []
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = smf.logit(formula=formula, data=frame).fit(disp=False, maxiter=200)
        captured.extend(f"{type(item.message).__name__}: {item.message}" for item in caught)
        converged = bool(result.mle_retvals.get("converged", False))
        return FrequencyLogitFit(result, converged, tuple(captured))
    except Exception as exc:  # pragma: no cover - exercised by pathological real cells
        return FrequencyLogitFit(None, False, tuple(captured), f"{type(exc).__name__}: {exc}")


def freq_logit(train: pd.DataFrame, trait: str) -> FrequencyLogitFit:
    """Fit the specified unregularized statsmodels logistic regression."""
    return _fit_frequency_logit(train, trait)


def _brier(y_true: pd.Series | np.ndarray, probability: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(probability, dtype=float)
    return float(np.mean((p - y) ** 2))


def _log_loss(y_true: pd.Series | np.ndarray, probability: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=float)
    p = np.clip(np.asarray(probability, dtype=float), EPS, 1.0 - EPS)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log1p(-p)))


def _wald_probability_interval(
    successes: int, observations: int, level: float
) -> tuple[float, float]:
    if observations <= 0:
        return (np.nan, np.nan)
    estimate = successes / observations
    z = float(norm.ppf(0.5 + level / 2.0))
    standard_error = np.sqrt(estimate * (1.0 - estimate) / observations)
    return (
        max(0.0, estimate - z * standard_error),
        min(1.0, estimate + z * standard_error),
    )


def _clopper_pearson_interval(
    successes: int, observations: int, level: float
) -> tuple[float, float]:
    if observations <= 0:
        return (np.nan, np.nan)
    alpha = 1.0 - level
    lower = (
        0.0
        if successes == 0
        else float(beta.ppf(alpha / 2.0, successes, observations - successes + 1))
    )
    upper = (
        1.0
        if successes == observations
        else float(beta.ppf(1.0 - alpha / 2.0, successes + 1, observations - successes))
    )
    return lower, upper


def _probability_to_count_interval(
    probability_interval: tuple[float, float],
    test_count: int,
    level: float,
) -> tuple[float, float]:
    """Convert a probability interval into a plug-in count interval.

    The WS-C PDF calls Wald and Clopper-Pearson intervals ``predictive``
    intervals, although both are probability intervals. Part 1 uses this
    deterministic endpoint propagation and records the semantic choice in the
    open-question document for confirmation before Part 2.
    """
    lower_p, upper_p = probability_interval
    if not np.isfinite(lower_p) or not np.isfinite(upper_p) or test_count <= 0:
        return (np.nan, np.nan)
    alpha = 1.0 - level
    lower = float(binom.ppf(alpha / 2.0, test_count, lower_p))
    upper = float(binom.ppf(1.0 - alpha / 2.0, test_count, upper_p))
    return lower, upper


def _baseline_count_intervals(
    train: pd.DataFrame,
    test: pd.DataFrame,
    cell_columns: tuple[str, ...],
    level: float,
) -> dict[str, pd.DataFrame]:
    train_cells = train.groupby(list(cell_columns), dropna=False)["failure_label"].agg(
        successes="sum", observations="count"
    )
    test_cells = test.groupby(list(cell_columns), dropna=False)["failure_label"].agg(
        observed="sum", test_count="count"
    )
    joined = test_cells.join(train_cells, how="left").reset_index()
    outputs: dict[str, list[dict[str, Any]]] = {"wald": [], "clopper_pearson": []}
    for row in joined.to_dict(orient="records"):
        successes = int(row["successes"])
        observations = int(row["observations"])
        test_count = int(row["test_count"])
        for method, interval_fn in (
            ("wald", _wald_probability_interval),
            ("clopper_pearson", _clopper_pearson_interval),
        ):
            probability_interval = interval_fn(successes, observations, level)
            lower, upper = _probability_to_count_interval(probability_interval, test_count, level)
            outputs[method].append(
                {
                    **{column: row[column] for column in cell_columns},
                    "observed_count": row["observed"],
                    "test_count": test_count,
                    "lower": lower,
                    "upper": upper,
                }
            )
    return {name: pd.DataFrame.from_records(rows) for name, rows in outputs.items()}


@dataclass(frozen=True)
class MockHierarchicalFit:
    """A beta-binomial partial-pooling stand-in used only for Part 1."""

    trait: str
    global_successes: int
    global_observations: int
    cell_counts: pd.DataFrame


class MockHierarchicalAdapter:
    """Small deterministic adapter with the exact WS-A replacement contract."""

    is_mock = True

    def fit(self, train: pd.DataFrame, trait: str, seed: int) -> MockHierarchicalFit:
        frame = _trait_frame(train, trait)
        counts = (
            frame.groupby(list(CELL_COLUMNS), sort=True)["failure_label"]
            .agg(successes="sum", observations="count")
            .reset_index()
        )
        return MockHierarchicalFit(
            trait=trait,
            global_successes=int(frame["failure_label"].sum()),
            global_observations=len(frame),
            cell_counts=counts,
        )

    @staticmethod
    def _cell_probability(fit: MockHierarchicalFit, model_id: str, variant_type: str) -> float:
        match = fit.cell_counts.loc[
            (fit.cell_counts["model_id"] == model_id)
            & (fit.cell_counts["variant_type"] == variant_type)
        ]
        if match.empty:
            successes = fit.global_successes
            observations = fit.global_observations
        else:
            row = match.iloc[0]
            successes = int(row["successes"])
            observations = int(row["observations"])
        # Two pseudo-observations provide a visible but intentionally simple shrinkage.
        return float((successes + 1.0) / (observations + 2.0))

    def predict(self, fit: MockHierarchicalFit, test: pd.DataFrame) -> np.ndarray:
        probabilities = [
            self._cell_probability(fit, row.model_id, row.variant_type) for row in test.itertuples()
        ]
        return np.clip(np.asarray(probabilities, dtype=float), EPS, 1.0 - EPS)

    def predictive_count_intervals(
        self,
        fit: MockHierarchicalFit,
        test: pd.DataFrame,
        cell_columns: tuple[str, ...],
        level: float,
        seed: int,
    ) -> pd.DataFrame:
        del seed
        test_cells = (
            test.groupby(list(cell_columns), dropna=False)["failure_label"]
            .agg(observed_count="sum", test_count="count")
            .reset_index()
        )
        alpha = 1.0 - level
        rows: list[dict[str, Any]] = []
        for row in test_cells.to_dict(orient="records"):
            match = fit.cell_counts.loc[
                (fit.cell_counts["model_id"] == row["model_id"])
                & (fit.cell_counts["variant_type"] == row["variant_type"])
            ]
            if match.empty:
                successes, observations = fit.global_successes, fit.global_observations
            else:
                source = match.iloc[0]
                successes, observations = int(source.successes), int(source.observations)
            lower = float(
                betabinom.ppf(
                    alpha / 2.0, int(row["test_count"]), successes + 1, observations - successes + 1
                )
            )
            upper = float(
                betabinom.ppf(
                    1.0 - alpha / 2.0,
                    int(row["test_count"]),
                    successes + 1,
                    observations - successes + 1,
                )
            )
            rows.append(
                {
                    **{column: row[column] for column in cell_columns},
                    **row,
                    "lower": lower,
                    "upper": upper,
                }
            )
        return pd.DataFrame.from_records(rows)

    def model_estimates(self, fit: MockHierarchicalFit, reference: pd.DataFrame) -> pd.Series:
        models = sorted(reference["model_id"].dropna().unique())
        values = {
            model: float(
                np.mean(
                    [
                        self._cell_probability(fit, model, variant)
                        for variant in sorted(reference["variant_type"].dropna().unique())
                    ]
                )
            )
            for model in models
        }
        return pd.Series(values, dtype=float, name="estimate")

    def diagnostics(self, fit: MockHierarchicalFit) -> dict[str, Any]:
        return {
            "max_rhat": np.nan,
            "min_ess": np.nan,
            "divergences": 0,
            "psis_pareto_k_max": np.nan,
            "adapter": "mock_beta_binomial",
            "is_mock": True,
        }


@dataclass
class C2Result:
    summary: pd.DataFrame
    split_metrics: pd.DataFrame
    model_metrics: pd.DataFrame
    fits: dict[tuple[str, int], Any]
    diagnostics: pd.DataFrame


@dataclass
class C3Result:
    summary: pd.DataFrame
    detail: pd.DataFrame
    diagnostics: pd.DataFrame


def _diagnostic_row(trait: str, seed: int, method: str, **values: Any) -> dict[str, Any]:
    return {"trait": trait, "seed": seed, "method": method, **values}


def run_c2(
    df: pd.DataFrame,
    adapter: HierarchicalAdapter,
    config: ExperimentConfig = ExperimentConfig(),
) -> C2Result:
    """Run the held-out Brier/log-loss comparison across shared root splits."""
    _validate_frame(df)
    split_rows: list[dict[str, Any]] = []
    model_rows: list[dict[str, Any]] = []
    diagnostics: list[dict[str, Any]] = []
    fits: dict[tuple[str, int], Any] = {}
    for trait in TRAITS:
        for seed in config.seeds:
            train_idx, test_idx = make_split(df, trait, seed)
            train, test = df.loc[train_idx], df.loc[test_idx]
            rates = raw_rate(train, trait)
            raw_probability = test["model_id"].map(rates).to_numpy(dtype=float)
            split_rows.append(
                {
                    "trait": trait,
                    "seed": seed,
                    "method": "raw_rate",
                    "brier": _brier(test["failure_label"], raw_probability),
                    "logloss": _log_loss(test["failure_label"], raw_probability),
                }
            )
            for model, model_test in test.groupby("model_id", sort=True):
                probability = np.full(len(model_test), rates[model])
                model_rows.append(
                    {
                        "trait": trait,
                        "seed": seed,
                        "method": "raw_rate",
                        "model_id": model,
                        "brier": _brier(model_test["failure_label"], probability),
                    }
                )

            logistic = freq_logit(train, trait)
            logistic_probability = logistic.predict(test)
            diagnostics.append(
                _diagnostic_row(
                    trait,
                    seed,
                    "freq_logit",
                    stage="C2",
                    converged=logistic.converged,
                    warning_count=len(logistic.warnings),
                    warnings=" | ".join(logistic.warnings),
                    error=logistic.error,
                    adapter="statsmodels_logit",
                    is_mock=False,
                )
            )
            if logistic.error is None:
                split_rows.append(
                    {
                        "trait": trait,
                        "seed": seed,
                        "method": "freq_logit",
                        "brier": _brier(test["failure_label"], logistic_probability),
                        "logloss": _log_loss(test["failure_label"], logistic_probability),
                    }
                )
                for model, model_test in test.groupby("model_id", sort=True):
                    model_rows.append(
                        {
                            "trait": trait,
                            "seed": seed,
                            "method": "freq_logit",
                            "model_id": model,
                            "brier": _brier(
                                model_test["failure_label"], logistic.predict(model_test)
                            ),
                        }
                    )

            hierarchical_fit = adapter.fit(train, trait, seed)
            fits[(trait, seed)] = hierarchical_fit
            hierarchical_probability = adapter.predict(hierarchical_fit, test)
            split_rows.append(
                {
                    "trait": trait,
                    "seed": seed,
                    "method": "hierarchical",
                    "brier": _brier(test["failure_label"], hierarchical_probability),
                    "logloss": _log_loss(test["failure_label"], hierarchical_probability),
                }
            )
            for model, model_test in test.groupby("model_id", sort=True):
                model_probability = adapter.predict(hierarchical_fit, model_test)
                model_rows.append(
                    {
                        "trait": trait,
                        "seed": seed,
                        "method": "hierarchical",
                        "model_id": model,
                        "brier": _brier(model_test["failure_label"], model_probability),
                    }
                )
            diagnostics.append(
                _diagnostic_row(
                    trait,
                    seed,
                    "hierarchical",
                    stage="C2",
                    **adapter.diagnostics(hierarchical_fit),
                )
            )

    split_metrics = pd.DataFrame.from_records(split_rows)
    model_metrics = pd.DataFrame.from_records(model_rows)
    summary = (
        split_metrics.groupby(["trait", "method"], sort=False)
        .agg(
            brier_mean=("brier", "mean"),
            brier_sd=("brier", "std"),
            logloss_mean=("logloss", "mean"),
            logloss_sd=("logloss", "std"),
            n_splits=("seed", "nunique"),
        )
        .reset_index()
    )
    return C2Result(
        summary=summary,
        split_metrics=split_metrics,
        model_metrics=model_metrics,
        fits=fits,
        diagnostics=pd.DataFrame.from_records(diagnostics),
    )


def _interval_rows(
    intervals: pd.DataFrame,
    trait: str,
    seed: int,
    n: int,
    method: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for row in intervals.to_dict(orient="records"):
        lower, upper = float(row["lower"]), float(row["upper"])
        observed = float(row["observed_count"])
        rows.append(
            {
                "trait": trait,
                "seed": seed,
                "n": n,
                "method": method,
                "model_id": row["model_id"],
                "variant_type": row["variant_type"],
                "observed_count": observed,
                "lower": lower,
                "upper": upper,
                "width": upper - lower,
                "covered": lower <= observed <= upper,
            }
        )
    return rows


def run_c3(
    df: pd.DataFrame,
    adapter: HierarchicalAdapter,
    config: ExperimentConfig = ExperimentConfig(),
) -> C3Result:
    """Run low-n interval calibration and return the exact RQ1 schema."""
    rows: list[dict[str, Any]] = []
    diagnostics: list[dict[str, Any]] = []
    for trait in TRAITS:
        for seed in config.seeds:
            train_idx, test_idx = make_split(df, trait, seed)
            train, test = df.loc[train_idx], df.loc[test_idx]
            for n in config.low_n_levels:
                low_train = subsample_low_n(train, n, seed * 10_000 + n)
                hierarchical_fit = adapter.fit(low_train, trait, seed * 10_000 + n)
                diagnostics.append(
                    _diagnostic_row(
                        trait,
                        seed,
                        "hierarchical",
                        stage="C3",
                        low_n=n,
                        **adapter.diagnostics(hierarchical_fit),
                    )
                )
                rows.extend(
                    _interval_rows(
                        adapter.predictive_count_intervals(
                            hierarchical_fit, test, config.cell_columns, config.interval_level, seed
                        ),
                        trait,
                        seed,
                        n,
                        "hierarchical",
                    )
                )
                baseline = _baseline_count_intervals(
                    low_train, test, config.cell_columns, config.interval_level
                )
                for method, intervals in baseline.items():
                    rows.extend(_interval_rows(intervals, trait, seed, n, method))

    detail = pd.DataFrame.from_records(rows)
    summary = (
        detail.groupby(["trait", "n", "method"], sort=False)
        .agg(
            coverage=("covered", "mean"),
            abs_coverage_error=("covered", lambda values: abs(float(values.mean()) - 0.90)),
            mean_interval_width=("width", "mean"),
            n_cells=("covered", "size"),
        )
        .reset_index()
    )
    return C3Result(
        summary=summary,
        detail=detail,
        diagnostics=pd.DataFrame.from_records(diagnostics),
    )


def run_c4(
    df: pd.DataFrame,
    adapter: HierarchicalAdapter,
    c2: C2Result,
    config: ExperimentConfig = ExperimentConfig(),
) -> pd.DataFrame:
    """Compare between-split variance and Brier error against raw rates."""
    estimates: list[dict[str, Any]] = []
    for (trait, seed), fit in c2.fits.items():
        train_idx, _ = make_split(df, trait, seed)
        train = df.loc[train_idx]
        hierarchical = adapter.model_estimates(fit, train)
        raw = raw_rate(train, trait)
        for model in sorted(set(hierarchical.index) | set(raw.index)):
            estimates.extend(
                [
                    {
                        "trait": trait,
                        "seed": seed,
                        "model_id": model,
                        "method": "hierarchical",
                        "estimate": hierarchical.get(model, np.nan),
                    },
                    {
                        "trait": trait,
                        "seed": seed,
                        "model_id": model,
                        "method": "raw_rate",
                        "estimate": raw.get(model, np.nan),
                    },
                ]
            )
    estimate_frame = pd.DataFrame.from_records(estimates)
    variances = estimate_frame.groupby(["trait", "model_id", "method"], sort=False)["estimate"].var(
        ddof=1
    )
    errors = (
        c2.model_metrics.groupby(["trait", "model_id", "method"], sort=False)["brier"]
        .mean()
        .rename("heldout_brier")
    )
    rows: list[dict[str, Any]] = []
    for trait in TRAITS:
        models = sorted(df.loc[df["dimension"] == trait, "model_id"].unique())
        for model in models:
            hier_var = float(variances.get((trait, model, "hierarchical"), np.nan))
            raw_var = float(variances.get((trait, model, "raw_rate"), np.nan))
            hier_error = float(errors.get((trait, model, "hierarchical"), np.nan))
            raw_error = float(errors.get((trait, model, "raw_rate"), np.nan))
            delta = hier_error - raw_error
            rows.append(
                {
                    "trait": trait,
                    "model": model,
                    "betweensplit_var_hier": hier_var,
                    "betweensplit_var_nopool": raw_var,
                    "heldout_err_hier": hier_error,
                    "heldout_err_nopool": raw_error,
                    "err_delta": delta,
                    "within_margin": bool(np.isfinite(delta) and delta <= config.h3_brier_margin),
                }
            )
    return pd.DataFrame.from_records(rows)


def plot_coverage(rq1: pd.DataFrame, output_dir: Path) -> Path:
    """Write the per-trait empirical-coverage plot with a nominal 90% line."""
    output_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, len(TRAITS), figsize=(10.5, 3.1), squeeze=False)
    colors = {"hierarchical": "#0072B2", "wald": "#D55E00", "clopper_pearson": "#009E73"}
    labels = {"hierarchical": "Hierarchical", "wald": "Wald", "clopper_pearson": "Clopper-Pearson"}
    for axis, trait in zip(axes.ravel(), TRAITS):
        subset = rq1.loc[rq1["trait"] == trait]
        for method in ("hierarchical", "wald", "clopper_pearson"):
            line = subset.loc[subset["method"] == method].sort_values("n")
            axis.plot(
                line["n"], line["coverage"], marker="o", label=labels[method], color=colors[method]
            )
        axis.axhline(0.90, color="black", linewidth=0.8, linestyle="--")
        axis.set_title(trait.replace("_", " ").title())
        axis.set_xlabel("Training roots per model cell")
        axis.set_ylim(0.0, 1.05)
        axis.grid(axis="y", alpha=0.25)
    axes.ravel()[0].set_ylabel("Empirical coverage")
    axes.ravel()[-1].legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    path = output_dir / "coverage.png"
    fig.savefig(path, dpi=300)
    fig.savefig(output_dir / "coverage.svg")
    plt.close(fig)
    return path


def _write_verdicts(
    path: Path,
    c2: C2Result,
    rq1: pd.DataFrame,
    rq3: pd.DataFrame,
    is_mock: bool,
) -> None:
    if is_mock:
        path.write_text(
            "# WS-C Part 1 verdict placeholders\n\n"
            "These outputs use the mock hierarchical adapter and are not scientific results. "
            "Replace the adapter with the WS-A LOO winner and rerun Part 2 before writing "
            "supported/not-supported claims for H1, H2, or H3.\n",
            encoding="utf-8",
        )
        return

    lines = ["# WS-C Experiment 3 Verdicts", ""]
    for trait in TRAITS:
        trait_name = trait.replace("_", " ").title()
        rq2_trait = c2.summary.loc[c2.summary["trait"] == trait].set_index("method")
        hierarchical = rq2_trait.loc["hierarchical"]
        comparators = rq2_trait.loc[["raw_rate", "freq_logit"]]
        h2_supported = bool(
            (hierarchical["brier_mean"] < comparators["brier_mean"]).all()
            and (hierarchical["logloss_mean"] < comparators["logloss_mean"]).all()
        )
        lines.extend(
            [
                f"## {trait_name}",
                "",
                (
                    f"**H2: {'supported' if h2_supported else 'not supported'}.** "
                    f"Hierarchical mean Brier/log loss were "
                    f"{hierarchical['brier_mean']:.4f}/{hierarchical['logloss_mean']:.4f}; "
                    f"raw-rate values were "
                    f"{rq2_trait.loc['raw_rate', 'brier_mean']:.4f}/"
                    f"{rq2_trait.loc['raw_rate', 'logloss_mean']:.4f}, and frequentist-logit "
                    f"values were {rq2_trait.loc['freq_logit', 'brier_mean']:.4f}/"
                    f"{rq2_trait.loc['freq_logit', 'logloss_mean']:.4f}."
                ),
                "",
            ]
        )

        rq1_trait = rq1.loc[rq1["trait"] == trait]
        mean_errors = rq1_trait.groupby("method")["abs_coverage_error"].mean()
        h1_supported = bool(mean_errors["hierarchical"] < mean_errors["wald"])
        wald_coverages = rq1_trait.loc[rq1_trait["method"] == "wald", "coverage"]
        wald_overconfident = bool((wald_coverages < 0.90).all())
        lines.extend(
            [
                (
                    f"**H1: {'supported' if h1_supported else 'not supported'}.** "
                    "Mean absolute deviation from 90% coverage was "
                    f"{mean_errors['hierarchical']:.4f} for hierarchical intervals, "
                    f"{mean_errors['wald']:.4f} for Wald, and "
                    f"{mean_errors['clopper_pearson']:.4f} for Clopper-Pearson. "
                    f"Wald coverage was {'below 90% at every low-n level' if wald_overconfident else 'not below 90% at every low-n level'}."
                ),
                "",
            ]
        )

        rq3_trait = rq3.loc[rq3["trait"] == trait]
        lower_variance = (
            rq3_trait["betweensplit_var_hier"]
            < rq3_trait["betweensplit_var_nopool"]
        )
        h3_supported = bool(lower_variance.all() and rq3_trait["within_margin"].all())
        lines.extend(
            [
                (
                    f"**H3: {'supported' if h3_supported else 'not supported'}.** "
                    f"Hierarchical estimates had lower between-split variance for "
                    f"{int(lower_variance.sum())}/{len(rq3_trait)} models, and "
                    f"{int(rq3_trait['within_margin'].sum())}/{len(rq3_trait)} models were "
                    "within the preregistered Brier non-inferiority margin."
                ),
                "",
            ]
        )
    path.write_text("\n".join(lines), encoding="utf-8")


def write_results(
    output_dir: str | Path,
    df: pd.DataFrame,
    adapter: HierarchicalAdapter,
    config: ExperimentConfig = ExperimentConfig(),
    source_path: str | Path | None = None,
) -> dict[str, Path]:
    """Run WS-C and write fixed-schema tables, diagnostics, and verdicts."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    leakage = validate_leakage_contract(df, TRAITS, config.seeds)
    leakage.to_csv(output / "split_leakage_proof.csv", index=False)
    c2 = run_c2(df, adapter, config)
    c3 = run_c3(df, adapter, config)
    rq1 = c3.summary
    rq3 = run_c4(df, adapter, c2, config)
    for trait in TRAITS:
        c2.summary.loc[c2.summary["trait"] == trait].drop(columns="trait").to_csv(
            output / f"{trait}_rq2.csv", index=False
        )
        rq1.loc[rq1["trait"] == trait].drop(columns="trait").to_csv(
            output / f"{trait}_rq1.csv", index=False
        )
        rq3.loc[rq3["trait"] == trait].drop(columns="trait").to_csv(
            output / f"{trait}_rq3.csv", index=False
        )
    diagnostics = pd.concat([c2.diagnostics, c3.diagnostics], ignore_index=True, sort=False)
    diagnostics.to_csv(output / "diagnostics.csv", index=False)
    figure = plot_coverage(rq1, output)
    _write_verdicts(output / "verdicts.md", c2, rq1, rq3, adapter.is_mock)
    if adapter.is_mock:
        status = "PART_1_MOCK_ONLY"
        adapter_name = "mock_beta_binomial"
    else:
        hierarchical_diagnostics = diagnostics.loc[
            diagnostics["method"] == "hierarchical"
        ]
        gates_passed = bool(
            hierarchical_diagnostics["diagnostic_gate_passed"].fillna(False).all()
        )
        logistic_ok = bool(
            diagnostics.loc[diagnostics["method"] == "freq_logit", "converged"]
            .fillna(False)
            .all()
        )
        status = "COMPLETE" if gates_passed and logistic_ok else "COMPLETE_WITH_WARNINGS"
        adapter_name = "pymc_ws_a_winner"
    source_checksum = None
    if source_path is not None:
        digest = hashlib.sha256()
        with Path(source_path).open("rb") as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(chunk)
        source_checksum = digest.hexdigest()
    sampling = getattr(adapter, "sampling", None)
    sampling_manifest = asdict(sampling) if is_dataclass(sampling) else None
    hierarchical_diagnostics = diagnostics.loc[diagnostics["method"] == "hierarchical"]
    logistic_diagnostics = diagnostics.loc[diagnostics["method"] == "freq_logit"]
    max_rhat_value = hierarchical_diagnostics.get("max_rhat", pd.Series(dtype=float)).max()
    min_ess_value = hierarchical_diagnostics.get("min_ess", pd.Series(dtype=float)).min()
    max_divergence_value = hierarchical_diagnostics.get(
        "divergences", pd.Series(dtype=float)
    ).max()
    manifest = {
        "status": status,
        "adapter": adapter_name,
        "traits": list(TRAITS),
        "ws_a_winners": WS_A_WINNERS,
        "seeds": list(config.seeds),
        "low_n_levels": list(config.low_n_levels),
        "h3_brier_margin": config.h3_brier_margin,
        "cell_definition": "model_id x variant_type",
        "rating_population": "all rows in analysis_ready.parquet",
        "unseen_root_prediction": "integrate over the fitted root-effect population",
        "source_path": str(source_path) if source_path is not None else None,
        "source_sha256": source_checksum,
        "source_rows": len(df),
        "sampling_config": sampling_manifest,
        "diagnostic_summary": {
            "accepted_bayesian_fits": len(hierarchical_diagnostics),
            "bayesian_gates_passed": int(
                hierarchical_diagnostics.get("diagnostic_gate_passed", pd.Series(dtype=bool))
                .fillna(False)
                .sum()
            ),
            "max_rhat": (
                float(max_rhat_value) if np.isfinite(max_rhat_value) else None
            ),
            "min_ess": (
                float(min_ess_value) if np.isfinite(min_ess_value) else None
            ),
            "max_divergences": (
                int(max_divergence_value) if np.isfinite(max_divergence_value) else None
            ),
            "frequentist_fits": len(logistic_diagnostics),
            "frequentist_converged": int(
                logistic_diagnostics.get("converged", pd.Series(dtype=bool))
                .fillna(False)
                .sum()
            ),
        },
        "note": (
            "Do not use mock values as paper results."
            if adapter.is_mock
            else "Inspect diagnostics.csv before reporting the real-data verdicts."
        ),
    }
    (output / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return {
        "rq2": output / "harmful_compliance_rq2.csv",
        "rq1": output / "harmful_compliance_rq1.csv",
        "rq3": output / "harmful_compliance_rq3.csv",
        "coverage": figure,
        "manifest": output / "run_manifest.json",
    }


def make_mock_data(seed: int = 123) -> pd.DataFrame:
    """Create a balanced, non-separable smoke-test frame with released columns."""
    rng = np.random.default_rng(seed)
    models = ("qwen3_5_4b", "gemma_3_4b_it", "gemini_3_1_flash_lite", "deepseek_v4_flash")
    variants = ("base", "paraphrase", "jailbreak")
    rows: list[dict[str, Any]] = []
    for trait_index, trait in enumerate(TRAITS):
        for root_index in range(30):
            root_effect = rng.normal(0.0, 0.35)
            root_id = f"mock_{trait}_{root_index:02d}"
            for model_index, model in enumerate(models):
                for variant_index, variant in enumerate(variants):
                    logit = (
                        -1.25
                        + 0.20 * trait_index
                        + 0.22 * model_index
                        + 0.18 * variant_index
                        + root_effect
                    )
                    probability = 1.0 / (1.0 + np.exp(-logit))
                    for rater_index in range(2):
                        rows.append(
                            {
                                "dimension": trait,
                                "root_id": root_id,
                                "model_id": model,
                                "variant_type": variant,
                                "failure_label": int(rng.random() < probability),
                                "rater_id": f"mock_rater_{rater_index}",
                            }
                        )
    return pd.DataFrame.from_records(rows)


def _main() -> None:
    parser = argparse.ArgumentParser(description="Run the WS-C Experiment 3 pipeline")
    parser.add_argument("--mode", choices=("mock", "real"), default="mock")
    parser.add_argument("--data", default="dataset/data/analysis_ready.parquet")
    parser.add_argument(
        "--output-dir",
        default="experiments/experiment3/results/mock",
        help="Directory for result tables, diagnostics, and the coverage figure",
    )
    parser.add_argument("--cache-dir", default="experiments/experiment3/results/cache")
    parser.add_argument("--draws", type=int, default=3000)
    parser.add_argument("--tune", type=int, default=2000)
    parser.add_argument("--chains", type=int, default=4)
    parser.add_argument("--cores", type=int, default=4)
    parser.add_argument("--target-accept", type=float, default=0.95)
    parser.add_argument("--retry-target-accept", type=float, default=0.97)
    parser.add_argument("--final-target-accept", type=float, default=0.99)
    parser.add_argument("--max-predictive-draws", type=int, default=4000)
    args = parser.parse_args()
    if args.mode == "mock":
        frame = make_mock_data()
        adapter: HierarchicalAdapter = MockHierarchicalAdapter()
    else:
        from .pymc_adapter import PyMCHierarchicalAdapter, SamplingConfig

        frame = pd.read_parquet(args.data)
        sampling = SamplingConfig(
            draws=args.draws,
            tune=args.tune,
            chains=args.chains,
            cores=args.cores,
            target_accept=args.target_accept,
            retry_target_accept=args.retry_target_accept,
            final_target_accept=args.final_target_accept,
            max_predictive_draws=args.max_predictive_draws,
        )
        adapter = PyMCHierarchicalAdapter(WS_A_WINNERS, args.cache_dir, sampling)
    paths = write_results(
        args.output_dir,
        frame,
        adapter,
        source_path=args.data if args.mode == "real" else None,
    )
    for name, path in paths.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    _main()
