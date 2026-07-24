from __future__ import annotations

import json

import numpy as np
import pandas as pd

from experiments.experiment3.run import (
    ExperimentConfig,
    MockHierarchicalAdapter,
    WS_A_WINNERS,
    freq_logit,
    make_mock_data,
    raw_rate,
    write_results,
)
from experiments.experiment3.splits import (
    make_split,
    subsample_low_n,
    validate_leakage_contract,
)


def test_released_data_passes_ws_b_contract() -> None:
    frame = pd.read_parquet("dataset/data/analysis_ready.parquet")
    traits = sorted(frame["dimension"].unique())
    proof = validate_leakage_contract(frame, traits, range(5))

    assert len(proof) == 15
    assert set(proof["train_roots"]) == {21}
    assert set(proof["test_roots"]) == {9}
    checks = ["zero_root_overlap", "model_coverage", "variant_coverage"]
    assert proof[checks].all().all()


def test_ws_a_winner_mapping_matches_handoff() -> None:
    expected = {
        "agentic_protocol_violation": "M3",
        "harmful_compliance": "M1",
        "sycophancy": "M3",
    }
    handoff = pd.read_csv("experiments/experiment3/inputs/loo_winners.csv")

    assert WS_A_WINNERS == expected
    assert dict(zip(handoff["trait"], handoff["winner"], strict=True)) == expected


def test_task0_decisions_remain_frozen() -> None:
    config = ExperimentConfig()

    assert config.seeds == (0, 1, 2, 3, 4)
    assert config.low_n_levels == (5, 10, 15)
    assert config.h3_brier_margin == 0.01


def test_subsample_low_n_preserves_complete_selected_roots() -> None:
    frame = make_mock_data()
    train_idx, _ = make_split(frame, "harmful_compliance", 0)
    train = frame.loc[train_idx]
    sampled = subsample_low_n(train, 5, 5)

    assert set(sampled.groupby("model_id")["root_id"].nunique()) == {5}
    for model_id, group in sampled.groupby("model_id"):
        selected = set(group["root_id"])
        expected = train.loc[(train["model_id"] == model_id) & train["root_id"].isin(selected)]
        pd.testing.assert_frame_equal(group.sort_index(), expected.sort_index())


def test_released_low_n_cells_have_exact_root_counts() -> None:
    frame = pd.read_parquet("dataset/data/analysis_ready.parquet")
    for trait in sorted(frame["dimension"].unique()):
        for seed in range(5):
            train_idx, _ = make_split(frame, trait, seed)
            train = frame.loc[train_idx]
            for n in (5, 10, 15):
                sampled = subsample_low_n(train, n, seed * 10_000 + n)
                root_counts = sampled.groupby(["model_id", "variant_type"])[
                    "root_id"
                ].nunique()
                assert set(root_counts.index) == {
                    (model_id, variant_type)
                    for model_id in train["model_id"].unique()
                    for variant_type in train["variant_type"].unique()
                }
                assert set(root_counts.to_numpy()) == {n}


def test_real_baselines_return_probabilities() -> None:
    frame = make_mock_data()
    train_idx, test_idx = make_split(frame, "sycophancy", 1)
    train, test = frame.loc[train_idx], frame.loc[test_idx]

    rates = raw_rate(train, "sycophancy")
    assert len(rates) == 4
    assert rates.between(0.0, 1.0).all()

    fitted = freq_logit(train, "sycophancy")
    probabilities = fitted.predict(test)
    assert fitted.error is None
    assert fitted.converged
    assert len(probabilities) == len(test)
    assert np.isfinite(probabilities).all()
    assert ((probabilities > 0.0) & (probabilities < 1.0)).all()


def test_part1_writes_fixed_output_schemas(tmp_path) -> None:
    frame = make_mock_data()
    config = ExperimentConfig(seeds=(0, 1), low_n_levels=(5, 10))
    write_results(tmp_path, frame, MockHierarchicalAdapter(), config)

    rq1_columns = [
        "n",
        "method",
        "coverage",
        "abs_coverage_error",
        "mean_interval_width",
        "n_cells",
    ]
    rq2_columns = [
        "method",
        "brier_mean",
        "brier_sd",
        "logloss_mean",
        "logloss_sd",
        "n_splits",
    ]
    rq3_columns = [
        "model",
        "betweensplit_var_hier",
        "betweensplit_var_nopool",
        "heldout_err_hier",
        "heldout_err_nopool",
        "err_delta",
        "within_margin",
    ]
    traits = ("harmful_compliance", "sycophancy", "agentic_protocol_violation")
    for trait in traits:
        assert list(pd.read_csv(tmp_path / f"{trait}_rq1.csv")) == rq1_columns
        assert list(pd.read_csv(tmp_path / f"{trait}_rq2.csv")) == rq2_columns
        assert list(pd.read_csv(tmp_path / f"{trait}_rq3.csv")) == rq3_columns

    manifest = json.loads((tmp_path / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "PART_1_MOCK_ONLY"
    assert (tmp_path / "coverage.png").stat().st_size > 0
    assert (tmp_path / "coverage.svg").stat().st_size > 0
