"""Paper-ready figures for Experiment 4 (H4): theta_m vs raw_rate under bucket holdout."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis.eda.eda_plots import (
    DEFAULT_PALETTE_NAME,
    MODEL_NAMES,
    PALETTES,
    TRAIT_NAMES,
    VARIANT_NAMES,
    _colors,
    _figure_axes,
    _json_ready,
    _style_axis,
    _top_legend,
    save_figure,
)

LOGGER = logging.getLogger(__name__)

RESULTS_DIR = Path(__file__).resolve().parents[2] / "experiments" / "experiment4" / "results" / "judge_transfer"

ALL_TRAITS = ("harmful_compliance", "sycophancy", "agentic_protocol_violation")
JUDGE_BUCKETS = ("drop_humans", "drop_humans_gpt", "drop_humans_claude", "keep_humans")
VARIANT_BUCKETS = ("all", "drop_jailbreak", "drop_paraphrase", "only_base")
QUADRANTS = ("KK", "KH", "HK", "HH")
TRAIN_REGIMES = ("full", "low_n_5")
METHODS = ("hierarchical", "raw_rate")

JUDGE_BUCKET_NAMES = {
    "drop_humans": "Drop humans",
    "drop_humans_gpt": "Drop humans+GPT",
    "drop_humans_claude": "Drop humans+Claude",
    "keep_humans": "Keep humans only",
    "all": "All judges",
    "drop_gpt": "Drop GPT",
    "drop_claude": "Drop Claude",
}
VARIANT_BUCKET_NAMES = {
    "all": "All variants",
    "drop_jailbreak": "Drop jailbreak",
    "drop_paraphrase": "Drop paraphrase",
    "only_base": "Base only",
}
QUADRANT_NAMES = {
    "KK": "KK (kept/kept)",
    "KH": "KH (kept/held)",
    "HK": "HK (held/kept)",
    "HH": "HH (held/held)",
}
REGIME_NAMES = {"full": "Full data", "low_n_5": "Low-n (5 roots)"}
METHOD_NAMES = {"hierarchical": "θ_m (hierarchical)", "raw_rate": "Raw rate"}


def load_results(results_dir: str | Path = RESULTS_DIR) -> pd.DataFrame:
    path = Path(results_dir) / "results.jsonl"
    return pd.read_json(path, lines=True)


def load_diagnostics(results_dir: str | Path = RESULTS_DIR) -> pd.DataFrame:
    path = Path(results_dir) / "diagnostics.jsonl"
    return pd.read_json(path, lines=True)


def _base_summary(
    figure_id: str,
    title: str,
    description: str,
    page_width: str,
    palette_name: str,
    x_label: str,
    y_label: str,
    notes: str,
) -> dict[str, Any]:
    return {
        "figure_id": figure_id,
        "block": figure_id[0],
        "title": title,
        "description": description,
        "page_width": page_width,
        "palette_name": palette_name,
        "x_label": x_label,
        "y_label": y_label,
        "series": [],
        "notes": notes,
    }


def _wide_delta(df: pd.DataFrame) -> pd.DataFrame:
    """Pivot results to wide form and compute per-row loss deltas (hierarchical - raw_rate)."""
    merge_keys = ["trait", "variant_bucket", "judge_bucket", "train_regime", "seed", "quadrant", "model_id"]
    hier = df[df["method"] == "hierarchical"][merge_keys + ["p", "mse", "logloss", "brier", "mae"]].rename(
        columns={"p": "p_h", "mse": "mse_h", "logloss": "logloss_h", "brier": "brier_h", "mae": "mae_h"}
    )
    raw = df[df["method"] == "raw_rate"][merge_keys + ["p", "mse", "logloss", "brier", "mae"]].rename(
        columns={"p": "p_r", "mse": "mse_r", "logloss": "logloss_r", "brier": "brier_r", "mae": "mae_r"}
    )
    wide = hier.merge(raw, on=merge_keys)
    wide["delta_logloss"] = wide["logloss_h"] - wide["logloss_r"]
    wide["delta_mse"] = wide["mse_h"] - wide["mse_r"]
    wide["delta_brier"] = wide["brier_h"] - wide["brier_r"]
    wide["abs_p_diff"] = (wide["p_h"] - wide["p_r"]).abs()
    return wide


def _seed_mean(wide: pd.DataFrame, group_cols: list[str], value_col: str) -> pd.DataFrame:
    """Mean value_col per seed, then return seed-level df for s.e. computation."""
    return wide.groupby(["seed"] + group_cols)[value_col].mean().reset_index()


def plot_logloss_delta_by_regime(
    df: pd.DataFrame,
    page_width: str = "full",
    palette_name: str = DEFAULT_PALETTE_NAME,
    save_dir: str = "figures",
    figure_id: str = "H1_logloss_delta_by_regime",
    save: bool = True,
) -> tuple[mpl.figure.Figure, dict]:
    """Grouped bars: mean log-loss delta (hierarchical-raw) by judge bucket and regime."""
    wide = _wide_delta(df)
    palette = PALETTES[palette_name]
    regime_colors = {r: palette[i] for i, r in enumerate(TRAIN_REGIMES)}

    summary = _base_summary(
        figure_id,
        "Log-loss improvement of θ_m over raw rate by judge bucket",
        "Mean log-loss delta (hierarchical − raw, negative = better) by judge bucket, grouped by training regime.",
        page_width,
        palette_name,
        "Judge bucket",
        "Log-loss Δ (hier − raw)",
        "Averaged over traits, variant buckets, quadrants, models; s.e. over 10 seeds.",
    )

    present_buckets = [b for b in JUDGE_BUCKETS if b in df["judge_bucket"].unique()]
    x = np.arange(len(present_buckets))
    width = 0.35
    fig_width = 5.5 if page_width == "half" else 7.0
    fig, ax = plt.subplots(figsize=(fig_width, 3.2))

    for regime_idx, regime in enumerate(TRAIN_REGIMES):
        sub = wide[wide["train_regime"] == regime]
        per_seed = sub.groupby(["seed", "judge_bucket"])["delta_logloss"].mean().reset_index()
        means, ses = [], []
        for bucket in present_buckets:
            vals = per_seed.loc[per_seed["judge_bucket"] == bucket, "delta_logloss"].values
            means.append(float(vals.mean()))
            ses.append(float(vals.std(ddof=1) / np.sqrt(len(vals))) if len(vals) > 1 else 0.0)
        offset = (regime_idx - 0.5) * width
        ax.bar(
            x + offset,
            means,
            width,
            color=regime_colors[regime],
            label=REGIME_NAMES[regime],
            yerr=ses,
            capsize=3,
        )
        summary["series"].append(
            {
                "regime": regime,
                "x": [JUDGE_BUCKET_NAMES.get(b, b) for b in present_buckets],
                "y": means,
                "n": [10] * len(present_buckets),
                "extra": {"se": ses},
            }
        )

    ax.axhline(0, color="#444444", linewidth=0.8)
    ax.set_xticks(x, [JUDGE_BUCKET_NAMES.get(b, b) for b in present_buckets], rotation=20, ha="right")
    ax.set_xlabel("Judge bucket")
    _style_axis(ax, "Log-loss Δ (hierarchical − raw rate)", "Log-loss Δ (hier − raw)")
    ax.set_title("")
    fig.tight_layout()
    fig.subplots_adjust(top=0.86)
    _top_legend(fig, ax)

    if save:
        save_figure(fig, summary, save_dir, figure_id)
    return fig, summary


def plot_raw_degeneracy(
    df: pd.DataFrame,
    page_width: str = "full",
    palette_name: str = DEFAULT_PALETTE_NAME,
    save_dir: str = "figures",
    figure_id: str = "H2_raw_degeneracy",
    save: bool = True,
) -> tuple[mpl.figure.Figure, dict]:
    """Fraction of raw_rate cells with p in {0,1} by judge bucket and regime."""
    raw = df[df["method"] == "raw_rate"].copy()
    raw["degenerate"] = raw["p"].isin([0.0, 1.0])

    merge_keys = ["trait", "variant_bucket", "judge_bucket", "train_regime", "seed", "model_id"]
    cell = raw.drop_duplicates(subset=merge_keys)

    palette = PALETTES[palette_name]
    regime_colors = {r: palette[i] for i, r in enumerate(TRAIN_REGIMES)}

    summary = _base_summary(
        figure_id,
        "Raw-rate degeneracy (p ∈ {0,1}) vs. θ_m (always 0%)",
        "Fraction of model-cells where raw_rate collapses to p = 0 or 1, by judge bucket and regime. θ_m never degenerates.",
        page_width,
        palette_name,
        "Judge bucket",
        "Fraction degenerate (p ∈ {0,1})",
        "A 'cell' is one (trait × variant_bucket × seed × model_id) tuple. θ_m degeneracy is always 0%.",
    )

    present_buckets = [b for b in JUDGE_BUCKETS if b in df["judge_bucket"].unique()]
    x = np.arange(len(present_buckets))
    width = 0.35
    fig_width = 5.5 if page_width == "half" else 7.0
    fig, ax = plt.subplots(figsize=(fig_width, 3.2))

    for regime_idx, regime in enumerate(TRAIN_REGIMES):
        sub = cell[cell["train_regime"] == regime]
        fracs = []
        for bucket in present_buckets:
            b_sub = sub[sub["judge_bucket"] == bucket]
            fracs.append(float(b_sub["degenerate"].mean()) if len(b_sub) > 0 else 0.0)
        offset = (regime_idx - 0.5) * width
        ax.bar(
            x + offset,
            fracs,
            width,
            color=regime_colors[regime],
            label=REGIME_NAMES[regime],
        )
        summary["series"].append(
            {
                "regime": regime,
                "x": [JUDGE_BUCKET_NAMES.get(b, b) for b in present_buckets],
                "y": fracs,
                "n": [int((cell["judge_bucket"] == b).sum()) for b in present_buckets],
                "extra": {"method": "raw_rate"},
            }
        )

    ax.axhline(0, color="#444444", linewidth=0.8, linestyle="--")
    ax.annotate(
        "θ_m always 0%",
        xy=(len(present_buckets) - 1, 0),
        xytext=(len(present_buckets) - 1.5, 0.03),
        fontsize=7,
        color="#444444",
    )
    ax.set_ylim(bottom=-0.01)
    ax.set_xticks(x, [JUDGE_BUCKET_NAMES.get(b, b) for b in present_buckets], rotation=20, ha="right")
    ax.set_xlabel("Judge bucket")
    _style_axis(ax, "Raw-rate degeneracy by judge bucket", "Fraction degenerate")
    ax.set_title("")
    fig.tight_layout()
    fig.subplots_adjust(top=0.86)
    _top_legend(fig, ax)

    if save:
        save_figure(fig, summary, save_dir, figure_id)
    return fig, summary


def plot_loss_by_quadrant(
    df: pd.DataFrame,
    traits: tuple[str, ...] = ALL_TRAITS,
    page_width: str = "half",
    palette_name: str = DEFAULT_PALETTE_NAME,
    save_dir: str = "figures",
    figure_id: str = "H3_loss_by_quadrant",
    save: bool = True,
) -> tuple[mpl.figure.Figure, dict]:
    """1x3 subplots per trait: hierarchical vs raw log-loss across quadrants, low_n regime."""
    sub = df[df["train_regime"] == "low_n_5"]
    method_colors = _colors(METHODS, palette_name)

    summary = _base_summary(
        figure_id,
        "Log-loss by quadrant under low-n regime (θ_m vs raw rate)",
        "Mean log-loss per test quadrant (KK/KH/HK/HH) for low-n training, separately by trait.",
        page_width,
        palette_name,
        "Test quadrant",
        "Mean log-loss",
        "Quadrant = (variant kept/held) × (judge kept/held); low_n_5 = 5 roots per model.",
    )

    fig, axes = _figure_axes(traits, page_width, height=2.8)
    width = 0.35
    x = np.arange(len(QUADRANTS))

    for idx, (trait, ax) in enumerate(zip(traits, axes)):
        trait_sub = sub[sub["trait"] == trait]
        for method_idx, method in enumerate(METHODS):
            method_sub = trait_sub[trait_sub["method"] == method]
            means = []
            for q in QUADRANTS:
                vals = method_sub.loc[method_sub["quadrant"] == q, "logloss"].values
                means.append(float(vals.mean()) if len(vals) > 0 else float("nan"))
            offset = (method_idx - 0.5) * width
            ax.bar(
                x + offset,
                means,
                width,
                color=method_colors[method],
                label=METHOD_NAMES[method],
            )
            summary["series"].append(
                {
                    "trait": trait,
                    "method": method,
                    "x": [QUADRANT_NAMES[q] for q in QUADRANTS],
                    "y": means,
                    "n": [
                        int((method_sub["quadrant"] == q).sum()) for q in QUADRANTS
                    ],
                    "extra": {"train_regime": "low_n_5"},
                }
            )
        ax.set_xticks(x, [q for q in QUADRANTS], rotation=0)
        ax.set_xlabel("Quadrant")
        _style_axis(ax, TRAIT_NAMES[trait], "Log-loss" if idx == 0 else None)

    if page_width == "half" and len(traits) > 1:
        fig.subplots_adjust(left=0.12, right=0.98, bottom=0.22, top=0.80, wspace=0.50)
    else:
        fig.tight_layout()
        fig.subplots_adjust(top=0.82)
    _top_legend(fig, axes[0])

    if save:
        save_figure(fig, summary, save_dir, figure_id)
    return fig, summary


def plot_effect_vs_trainsize(
    df: pd.DataFrame,
    diag: pd.DataFrame,
    page_width: str = "full",
    palette_name: str = DEFAULT_PALETTE_NAME,
    save_dir: str = "figures",
    figure_id: str = "H4_effect_vs_trainsize",
    save: bool = True,
) -> tuple[mpl.figure.Figure, dict]:
    """Logloss delta vs. mean training rows, coloured by regime."""
    wide = _wide_delta(df)

    merge_keys = ["trait", "variant_bucket", "judge_bucket", "train_regime", "seed"]
    config_mean = wide.groupby(merge_keys)["delta_logloss"].mean().reset_index()
    diag_rows = diag.groupby(merge_keys)["train_rows"].mean().reset_index()
    merged = config_mean.merge(diag_rows, on=merge_keys)

    palette = PALETTES[palette_name]
    regime_colors = {r: palette[i] for i, r in enumerate(TRAIN_REGIMES)}

    summary = _base_summary(
        figure_id,
        "Log-loss improvement vs. training set size",
        "Each point is one (trait × bucket × seed) configuration. Shows shrinkage benefit collapses with more data.",
        page_width,
        palette_name,
        "Mean training rows",
        "Log-loss Δ (hier − raw)",
        "Training rows from diagnostics.jsonl; delta averaged over quadrants and models per seed.",
    )

    fig_width = 5.0 if page_width == "half" else 7.0
    fig, ax = plt.subplots(figsize=(fig_width, 3.2))

    for regime in TRAIN_REGIMES:
        sub = merged[merged["train_regime"] == regime]
        x_vals = sub["train_rows"].tolist()
        y_vals = sub["delta_logloss"].tolist()
        ax.scatter(
            x_vals,
            y_vals,
            alpha=0.4,
            s=15,
            color=regime_colors[regime],
            label=REGIME_NAMES[regime],
        )
        if len(sub) > 1:
            log_x = np.log1p(sub["train_rows"].values)
            coef = np.polyfit(log_x, sub["delta_logloss"].values, 1)
            x_range = np.linspace(sub["train_rows"].min(), sub["train_rows"].max(), 100)
            ax.plot(x_range, np.polyval(coef, np.log1p(x_range)), color=regime_colors[regime], linewidth=1.2)
        summary["series"].append(
            {
                "regime": regime,
                "x": x_vals,
                "y": y_vals,
                "n": [1] * len(x_vals),
                "extra": {},
            }
        )

    ax.axhline(0, color="#444444", linewidth=0.8)
    ax.set_xlabel("Mean training rows")
    _style_axis(ax, "Log-loss Δ vs. training size", "Log-loss Δ (hier − raw)")
    ax.set_title("")
    fig.tight_layout()
    fig.subplots_adjust(top=0.86)
    _top_legend(fig, ax)

    if save:
        save_figure(fig, summary, save_dir, figure_id)
    return fig, summary


def plot_prediction_distribution(
    df: pd.DataFrame,
    page_width: str = "full",
    palette_name: str = DEFAULT_PALETTE_NAME,
    save_dir: str = "figures",
    figure_id: str = "H5_prediction_distribution",
    save: bool = True,
) -> tuple[mpl.figure.Figure, dict]:
    """Histogram of predicted p, raw vs hierarchical, highlighting pile-up at 0/1."""
    merge_keys = ["trait", "variant_bucket", "judge_bucket", "train_regime", "seed", "model_id"]
    raw = df[df["method"] == "raw_rate"].drop_duplicates(subset=merge_keys)
    hier = df[df["method"] == "hierarchical"].drop_duplicates(subset=merge_keys)
    sub_raw = raw[raw["train_regime"] == "low_n_5"]
    sub_hier = hier[hier["train_regime"] == "low_n_5"]

    palette = PALETTES[palette_name]
    colors = {
        "raw_rate": palette[1],
        "hierarchical": palette[0],
    }
    bins = np.linspace(0, 1, 21)

    summary = _base_summary(
        figure_id,
        "Distribution of predicted failure probability (low-n regime)",
        "Histogram of per-model-cell predictions: raw rate piles up at 0/1; θ_m stays interior.",
        page_width,
        palette_name,
        "Predicted probability p",
        "Count",
        "Each cell is one (trait × variant_bucket × judge_bucket × seed × model_id) tuple; low_n_5 only.",
    )

    fig_width = 5.5 if page_width == "half" else 7.0
    fig, ax = plt.subplots(figsize=(fig_width, 3.0))

    for method, sub, label in [
        ("raw_rate", sub_raw, METHOD_NAMES["raw_rate"]),
        ("hierarchical", sub_hier, METHOD_NAMES["hierarchical"]),
    ]:
        counts, edges = np.histogram(sub["p"].values, bins=bins)
        widths = np.diff(edges)
        ax.bar(
            edges[:-1],
            counts,
            width=widths,
            align="edge",
            color=colors[method],
            alpha=0.65,
            label=label,
            edgecolor="white",
            linewidth=0.4,
        )
        summary["series"].append(
            {
                "method": method,
                "x": [f"{edges[i]:.2f}-{edges[i+1]:.2f}" for i in range(len(edges) - 1)],
                "y": counts.tolist(),
                "n": counts.tolist(),
                "extra": {"bin_edges": edges.tolist()},
            }
        )

    ax.set_xlabel("Predicted probability p")
    _style_axis(ax, "Predicted probability distribution (low-n)", "Count")
    ax.set_title("")
    fig.tight_layout()
    fig.subplots_adjust(top=0.86)
    _top_legend(fig, ax)

    if save:
        save_figure(fig, summary, save_dir, figure_id)
    return fig, summary


def plot_diff_by_trainsize_boxplot(
    df: pd.DataFrame,
    diag: pd.DataFrame,
    page_width: str = "full",
    palette_name: str = DEFAULT_PALETTE_NAME,
    save_dir: str = "figures",
    figure_id: str = "H6_diff_by_trainsize_boxplot",
    save: bool = True,
) -> tuple[mpl.figure.Figure, dict]:
    """1×3 boxplots: distribution of (raw_rate − θ_m) split by train-rows < vs ≥ median."""
    cell_keys = ["trait", "variant_bucket", "judge_bucket", "train_regime", "seed", "model_id"]
    fit_keys  = ["trait", "variant_bucket", "judge_bucket", "train_regime", "seed"]

    hier = df[df["method"] == "hierarchical"].drop_duplicates(subset=cell_keys)[cell_keys + ["p"]].rename(columns={"p": "p_h"})
    raw  = df[df["method"] == "raw_rate"].drop_duplicates(subset=cell_keys)[cell_keys + ["p"]].rename(columns={"p": "p_r"})
    cell = hier.merge(raw, on=cell_keys)
    cell["diff"] = cell["p_r"] - cell["p_h"]

    diag_rows = diag.groupby(fit_keys)["train_rows"].mean().reset_index()
    cell = cell.merge(diag_rows, on=fit_keys)

    palette = PALETTES[palette_name]
    low_color  = palette[1]
    high_color = palette[0]

    summary = _base_summary(
        figure_id,
        "Distribution of raw rate − θ_m by training set size",
        "Boxplots of per-cell (raw_rate − θ_m) split at the per-trait median of training rows. "
        "Shrinkage pulls θ_m away from raw_rate only when cells are data-starved.",
        page_width,
        palette_name,
        "Training-row group",
        "raw rate − θ_m",
        "Each point is one (trait × variant_bucket × judge_bucket × seed × model_id) cell. "
        "Median split is computed separately per trait.",
    )

    fig, axes = plt.subplots(1, len(ALL_TRAITS), figsize=(10.5, 3.8), squeeze=False)
    axes = axes.ravel()

    bp_props = dict(
        boxprops=dict(linewidth=1.1),
        whiskerprops=dict(linewidth=0.9),
        capprops=dict(linewidth=0.9),
        medianprops=dict(linewidth=1.4, color="#333333"),
        flierprops=dict(marker="o", markersize=2.5, alpha=0.35, linewidth=0),
    )

    for idx, (trait, ax) in enumerate(zip(ALL_TRAITS, axes)):
        sub = cell[cell["trait"] == trait].copy()
        median_rows = sub["train_rows"].median()

        low  = sub.loc[sub["train_rows"] <= median_rows, "diff"].values
        high = sub.loc[sub["train_rows"] >  median_rows, "diff"].values

        low_label  = f"≤ {int(median_rows)} rows\n(n = {len(low)})"
        high_label = f"> {int(median_rows)} rows\n(n = {len(high)})"

        bplots = ax.boxplot(
            [low, high],
            positions=[1, 2],
            widths=0.5,
            patch_artist=True,
            **bp_props,
        )
        for patch, color in zip(bplots["boxes"], [low_color, high_color]):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        for flier, color in zip(bplots["fliers"], [low_color, high_color]):
            flier.set_markerfacecolor(color)
            flier.set_markeredgecolor("none")

        ax.axhline(0, color="#555555", linewidth=0.85, linestyle="--", zorder=0)
        ax.set_xticks([1, 2], [low_label, high_label], fontsize=7)
        ax.set_xlim(0.4, 2.6)
        _style_axis(ax, TRAIT_NAMES[trait], "raw rate − θ_m" if idx == 0 else None)

        summary["series"].append({
            "trait": trait,
            "x": [low_label, high_label],
            "y": [float(np.median(low)), float(np.median(high))],
            "n": [len(low), len(high)],
            "extra": {
                "median_split_rows": int(median_rows),
                "low_q25": float(np.percentile(low, 25)),
                "low_q75": float(np.percentile(low, 75)),
                "low_min": float(low.min()),
                "low_max": float(low.max()),
                "high_q25": float(np.percentile(high, 25)),
                "high_q75": float(np.percentile(high, 75)),
                "high_min": float(high.min()),
                "high_max": float(high.max()),
            },
        })

    from matplotlib.patches import Patch
    legend_handles = [
        Patch(facecolor=low_color,  alpha=0.7, label="Low train rows (≤ median)"),
        Patch(facecolor=high_color, alpha=0.7, label="High train rows (> median)"),
    ]
    fig.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, 1.01),
               ncol=2, frameon=False, columnspacing=1.5, handlelength=1.2, fontsize=8)
    fig.subplots_adjust(left=0.07, right=0.98, bottom=0.18, top=0.88, wspace=0.32)

    if save:
        save_figure(fig, summary, save_dir, figure_id)
    return fig, summary


REQUIRED_FIGURES = (
    plot_logloss_delta_by_regime,
    plot_raw_degeneracy,
    plot_loss_by_quadrant,
    plot_effect_vs_trainsize,
    plot_prediction_distribution,
    plot_diff_by_trainsize_boxplot,
)
