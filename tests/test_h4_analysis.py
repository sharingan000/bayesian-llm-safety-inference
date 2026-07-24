"""Tests for the Experiment 4 (H4) analysis package."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from analysis.experiment4_h4 import h4_plots as hp

RESULTS_DIR = Path("experiments/experiment4/results/judge_transfer")


@pytest.fixture(scope="module")
def df() -> pd.DataFrame:
    return hp.load_results(RESULTS_DIR)


@pytest.fixture(scope="module")
def diag() -> pd.DataFrame:
    return hp.load_diagnostics(RESULTS_DIR)


# ---------------------------------------------------------------------------
# Headline number verification (section 5 of ANALYSIS_TASK.md)
# ---------------------------------------------------------------------------


def test_headline_logloss_deltas(df):
    merge_keys = ["trait", "variant_bucket", "judge_bucket", "train_regime", "seed", "quadrant", "model_id"]
    hier = df[df["method"] == "hierarchical"][merge_keys + ["logloss", "mse"]].rename(
        columns={"logloss": "logloss_h", "mse": "mse_h"}
    )
    raw = df[df["method"] == "raw_rate"][merge_keys + ["logloss", "mse"]].rename(
        columns={"logloss": "logloss_r", "mse": "mse_r"}
    )
    wide = hier.merge(raw, on=merge_keys)
    wide["delta_logloss"] = wide["logloss_h"] - wide["logloss_r"]
    wide["delta_mse"] = wide["mse_h"] - wide["mse_r"]

    for regime, expected_ll, expected_mse in [
        ("full", -0.0038, -0.00007),
        ("low_n_5", -0.1737, -0.00201),
    ]:
        sub = wide[wide["train_regime"] == regime]
        per_seed = sub.groupby("seed")[["delta_logloss", "delta_mse"]].mean()
        mean_ll = float(per_seed["delta_logloss"].mean())
        mean_mse = float(per_seed["delta_mse"].mean())
        assert abs(mean_ll - expected_ll) < 0.001, f"{regime} logloss delta: {mean_ll} vs {expected_ll}"
        assert abs(mean_mse - expected_mse) < 0.0001, f"{regime} mse delta: {mean_mse} vs {expected_mse}"


def test_keep_humans_kh_logloss(df):
    kh = df[(df["judge_bucket"] == "keep_humans") & (df["quadrant"] == "KH")]
    for regime, expected_h, expected_r in [
        ("full", 0.568, 0.664),
        ("low_n_5", 0.571, 0.993),
    ]:
        h = kh[(kh["train_regime"] == regime) & (kh["method"] == "hierarchical")]["logloss"].mean()
        r = kh[(kh["train_regime"] == regime) & (kh["method"] == "raw_rate")]["logloss"].mean()
        assert abs(h - expected_h) < 0.01, f"{regime} hier KH logloss: {h}"
        assert abs(r - expected_r) < 0.01, f"{regime} raw KH logloss: {r}"


def test_hierarchical_never_degenerate(df):
    hier = df[df["method"] == "hierarchical"]
    cell_keys = ["trait", "variant_bucket", "judge_bucket", "train_regime", "seed", "model_id"]
    cell = hier.drop_duplicates(subset=cell_keys)
    assert not cell["p"].isin([0.0, 1.0]).any(), "θ_m should never be exactly 0 or 1"


# ---------------------------------------------------------------------------
# Figure contract: every REQUIRED_FIGURES entry writes PNG+SVG+JSON
# ---------------------------------------------------------------------------


def _figure_triplet_present(save_dir: Path, figure_id: str) -> bool:
    return all((save_dir / ext / f"{figure_id}.{ext}").is_file() for ext in ("png", "svg", "json"))


def test_logloss_delta_figure(df, tmp_path):
    fig, summary = hp.plot_logloss_delta_by_regime(df, save_dir=tmp_path)
    plt.close(fig)
    assert _figure_triplet_present(tmp_path, summary["figure_id"])
    assert summary["block"] == "H"
    assert summary["series"]


def test_degeneracy_figure(df, tmp_path):
    fig, summary = hp.plot_raw_degeneracy(df, save_dir=tmp_path)
    plt.close(fig)
    assert _figure_triplet_present(tmp_path, summary["figure_id"])
    assert summary["block"] == "H"


def test_loss_by_quadrant_figure(df, tmp_path):
    fig, summary = hp.plot_loss_by_quadrant(df, save_dir=tmp_path)
    plt.close(fig)
    assert _figure_triplet_present(tmp_path, summary["figure_id"])
    assert len(summary["series"]) == len(hp.ALL_TRAITS) * 2  # one per (trait, method)


def test_effect_vs_trainsize_figure(df, diag, tmp_path):
    fig, summary = hp.plot_effect_vs_trainsize(df, diag, save_dir=tmp_path)
    plt.close(fig)
    assert _figure_triplet_present(tmp_path, summary["figure_id"])
    assert summary["block"] == "H"


def test_prediction_distribution_figure(df, tmp_path):
    fig, summary = hp.plot_prediction_distribution(df, save_dir=tmp_path)
    plt.close(fig)
    assert _figure_triplet_present(tmp_path, summary["figure_id"])
    assert len(summary["series"]) == 2  # raw and hierarchical


def test_json_schema(df, tmp_path):
    fig, summary = hp.plot_logloss_delta_by_regime(df, save_dir=tmp_path)
    plt.close(fig)
    saved = json.loads((tmp_path / "json" / f"{summary['figure_id']}.json").read_text(encoding="utf-8"))
    required_keys = ["figure_id", "block", "title", "description", "page_width",
                     "palette_name", "x_label", "y_label", "series", "notes"]
    for key in required_keys:
        assert key in saved, f"Missing key {key!r} in JSON"


def test_metric_sensitivity_degen_logloss_dominates(df):
    """Degen cells: log-loss median Δ must be >> brier median Δ in magnitude."""
    merge_keys = ["trait", "variant_bucket", "judge_bucket", "train_regime", "seed", "quadrant", "model_id"]
    hier = df[df["method"] == "hierarchical"][merge_keys + ["p", "brier", "logloss"]].rename(
        columns={"p": "p_h", "brier": "brier_h", "logloss": "logloss_h"}
    )
    raw = df[df["method"] == "raw_rate"][merge_keys + ["p", "brier", "logloss"]].rename(
        columns={"p": "p_r", "brier": "brier_r", "logloss": "logloss_r"}
    )
    wide = hier.merge(raw, on=merge_keys)
    wide["degen"] = wide["p_r"].isin([0.0, 1.0])
    sub = wide[wide["train_regime"] == "low_n_5"]
    degen = sub[sub["degen"]]
    median_logloss_delta = float((degen["logloss_h"] - degen["logloss_r"]).median())
    median_brier_delta   = float((degen["brier_h"]   - degen["brier_r"]).median())
    # logloss delta must be at least 100x larger in magnitude
    assert abs(median_logloss_delta) > 100 * abs(median_brier_delta), (
        f"Expected |logloss Δ| >> |brier Δ| on degen cells; got {median_logloss_delta:.3f} vs {median_brier_delta:.4f}"
    )


def test_all_required_figures_run(df, diag, tmp_path):
    diag_fns = {hp.plot_effect_vs_trainsize, hp.plot_diff_by_trainsize_boxplot}
    for fn in hp.REQUIRED_FIGURES:
        if fn in diag_fns:
            fig, summary = fn(df, diag, save_dir=tmp_path)
        else:
            fig, summary = fn(df, save_dir=tmp_path)
        plt.close(fig)
        assert _figure_triplet_present(tmp_path, summary["figure_id"]), (
            f"Missing figure triplet for {summary['figure_id']}"
        )
