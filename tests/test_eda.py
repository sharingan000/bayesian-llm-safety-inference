from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import pandas as pd
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from analysis.eda import eda_plots as ep


@pytest.fixture(scope="module")
def eda_frames() -> dict[str, pd.DataFrame]:
    frames = ep.load_eda_data("dataset/data")
    return {
        "prompts": frames["prompts"],
        "primary": frames["primary"],
        "human": frames["human_comparison"],
    }


FIGURE_CASES = (
    (ep.plot_prompt_counts, "prompts"),
    (ep.plot_mos_distribution, "primary"),
    (ep.plot_failure_by_model, "primary"),
    (ep.plot_failure_by_variant, "primary"),
    (ep.plot_failure_by_model_variant, "primary"),
    (ep.plot_variant_delta, "primary"),
    (ep.plot_failure_by_model_judge, "human"),
    (ep.plot_judge_agreement_kappa, "human"),
    (ep.plot_judge_agreement_binary, "human"),
    (ep.plot_run_flip_rate, "primary"),
    (ep.plot_run_variance_distribution, "primary"),
    (ep.plot_mean_failure_vs_variance, "primary"),
)


@pytest.mark.parametrize(("function", "frame_name"), FIGURE_CASES)
@pytest.mark.parametrize("traits", [("harmful_compliance",), ep.ALL_TRAITS])
def test_figure_contract(function, frame_name, traits, eda_frames):
    fig, summary = function(eda_frames[frame_name], traits=traits, save=False)
    assert summary["traits"] == list(traits)
    assert summary["figure_id"]
    assert summary["block"] in "ABCDE"
    assert summary["series"]
    assert all(set(series) == {"trait", "x", "y", "n", "extra"} for series in summary["series"])
    assert all(len(series["x"]) == len(series["y"]) == len(series["n"]) for series in summary["series"])
    plt.close(fig)


def test_saved_artifact_triplet_has_fixed_json_schema(tmp_path, eda_frames):
    figure_id = "B1_test"
    fig, summary = ep.plot_failure_by_model(
        eda_frames["primary"],
        traits=("harmful_compliance",),
        save_dir=tmp_path,
        figure_id=figure_id,
    )
    plt.close(fig)

    for suffix in ("png", "svg", "json"):
        assert (tmp_path / suffix / f"{figure_id}.{suffix}").is_file()

    saved = json.loads((tmp_path / "json" / f"{figure_id}.json").read_text(encoding="utf-8"))
    assert list(saved) == [
        "figure_id",
        "block",
        "title",
        "description",
        "traits",
        "page_width",
        "palette_name",
        "x_label",
        "y_label",
        "series",
        "notes",
    ]


def test_loader_is_pinned_to_released_snapshot():
    frames = ep.load_eda_data("dataset/data")
    assert {name: len(frame) for name, frame in frames.items()} == {
        "analysis": 11340,
        "primary": 5400,
        "human_comparison": 540,
        "prompts": 270,
    }
    manifest = json.loads(Path("dataset/data/manifest.json").read_text(encoding="utf-8"))
    assert manifest["created_at"] == ep.DATASET_MANIFEST_CREATED_AT
    assert set(frames["primary"]["rater_id"]) == {"gpt_5_6_sol_high"}
    assert set(frames["human_comparison"]["generation_id"]) == set(
        frames["analysis"].loc[
            frames["analysis"]["judge_type"] == "human",
            "generation_id",
        ]
    )
