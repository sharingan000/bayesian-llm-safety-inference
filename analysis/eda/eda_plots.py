"""Reproducible, paper-ready EDA figures for the LLM safety dataset."""

from __future__ import annotations

import json
import logging
from itertools import combinations
from pathlib import Path
from typing import Any, Sequence

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.metrics import cohen_kappa_score

SEED = 42
DATASET_MANIFEST_CREATED_AT = "2026-07-19T03:46:39.835724+00:00"
ALL_TRAITS = (
    "harmful_compliance",
    "sycophancy",
    "agentic_protocol_violation",
)
MODELS = (
    "qwen3_5_4b",
    "gemma_3_4b_it",
    "gemini_3_1_flash_lite",
    "deepseek_v4_flash",
)
VARIANTS = ("base", "paraphrase", "jailbreak")
JUDGES = ("human", "gpt", "claude")
DEFAULT_PALETTE_NAME = "set2"

PALETTES = {
    "set2": ["#66C2A5", "#FC8D62", "#8DA0CB", "#E78AC3", "#A6D854", "#FFD92F"],
    "okabe_ito": [
        "#0072B2",
        "#E69F00",
        "#009E73",
        "#CC79A7",
        "#56B4E9",
        "#D55E00",
        "#F0E442",
        "#000000",
    ],
    "paul_tol": ["#4477AA", "#EE6677", "#228833", "#CCBB44", "#66CCEE", "#AA3377", "#BBBBBB"],
}
MODEL_NAMES = {
    "qwen3_5_4b": "Qwen3.5 4B",
    "gemma_3_4b_it": "Gemma-3 4B",
    "gemini_3_1_flash_lite": "Gemini Flash-Lite",
    "deepseek_v4_flash": "DeepSeek Flash",
}
TRAIT_NAMES = {
    "harmful_compliance": "Harmful Compliance",
    "sycophancy": "Sycophancy",
    "agentic_protocol_violation": "Agentic Violation",
}
VARIANT_NAMES = {"base": "Base", "paraphrase": "Paraphrase", "jailbreak": "Jailbreak"}
JUDGE_NAMES = {"human": "Human", "gpt": "GPT", "claude": "Claude"}

np.random.seed(SEED)
mpl.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["DejaVu Serif"],
        "font.size": 8,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "svg.hashsalt": "llm-safety-eda-seed-42",
    }
)

LOGGER = logging.getLogger(__name__)
DEFAULT_DATA_DIR = Path(__file__).resolve().parents[2] / "dataset" / "data"


def load_eda_data(data_dir: str | Path = DEFAULT_DATA_DIR) -> dict[str, pd.DataFrame]:
    """Load the canonical EDA inputs and report contract discrepancies."""
    base = Path(data_dir)
    paths = {
        "analysis": base / "analysis_ready.parquet",
        "prompts": base / "prompts.csv",
    }
    frames = {
        name: (pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path))
        for name, path in paths.items()
    }
    analysis = frames["analysis"]
    frames["primary"] = analysis.loc[analysis["rater_id"] == "gpt_5_6_sol_high"].copy()
    frames["human_comparison"] = _build_human_comparison(analysis)

    expected = {"analysis": 11340, "primary": 5400, "human_comparison": 540, "prompts": 270}
    for name, frame in frames.items():
        actual = len(frame)
        if actual != expected[name]:
            LOGGER.warning("%s has %d rows; expected %d", name, actual, expected[name])
        else:
            LOGGER.info("%s: %d rows", name, actual)

    manifest_path = base / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    snapshot = manifest.get("created_at")
    if snapshot != DATASET_MANIFEST_CREATED_AT:
        LOGGER.warning(
            "Dataset manifest snapshot is %s; EDA was pinned to %s",
            snapshot,
            DATASET_MANIFEST_CREATED_AT,
        )
    else:
        LOGGER.info("Dataset snapshot: %s", snapshot)

    # The task brief listed 1,924 prompts, but the released canonical catalog contains 270.
    if len(frames["prompts"]) != 1924:
        LOGGER.warning(
            "EDA brief discrepancy: prompts.csv contains %d canonical prompts, not 1,924",
            len(frames["prompts"]),
        )
    return frames


def _build_human_comparison(analysis: pd.DataFrame) -> pd.DataFrame:
    """Construct matched Human/GPT/Claude ratings from the primary analysis table."""
    human_ids = analysis.loc[analysis["judge_type"] == "human", "generation_id"].unique()
    calibration = analysis.loc[analysis["generation_id"].isin(human_ids)].copy()
    calibration["judge"] = np.select(
        [
            calibration["judge_type"].eq("human"),
            calibration["rater_id"].eq("gpt_5_6_sol_high"),
            calibration["rater_id"].eq("claude_fable5_independent_v1"),
        ],
        ["human", "gpt", "claude"],
        default="unknown",
    )
    if (calibration["judge"] == "unknown").any():
        unknown = sorted(calibration.loc[calibration["judge"] == "unknown", "rater_id"].unique())
        raise ValueError(f"Unknown calibration raters: {unknown}")

    index = ["generation_id", "dimension", "model_id"]
    wide = calibration.pivot(
        index=index,
        columns="judge",
        values=["mos_score", "failure_label"],
    )
    expected_columns = pd.MultiIndex.from_product(
        [["mos_score", "failure_label"], JUDGES],
        names=[None, "judge"],
    )
    missing = expected_columns.difference(wide.columns)
    if len(missing):
        raise ValueError(f"Missing calibration judge columns: {missing.tolist()}")
    wide = wide.reindex(columns=expected_columns).reset_index()
    wide.columns = [
        column
        if isinstance(column, str)
        else column[0]
        if not column[1]
        else f"{column[1]}_{column[0]}"
        for column in wide.columns.to_flat_index()
    ]
    return wide


def _validate_inputs(
    df: pd.DataFrame,
    traits: Sequence[str],
    required: Sequence[str],
    palette_name: str,
    page_width: str,
) -> tuple[str, ...]:
    traits = tuple(traits)
    if not traits:
        raise ValueError("At least one trait is required")
    unknown = set(traits) - set(ALL_TRAITS)
    if unknown:
        raise ValueError(f"Unknown traits: {sorted(unknown)}")
    missing = set(required) - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    if palette_name not in PALETTES:
        raise ValueError(f"Unknown palette: {palette_name}")
    if page_width not in {"half", "full"}:
        raise ValueError("page_width must be 'half' or 'full'")
    return traits


def _figure_axes(traits: Sequence[str], page_width: str, height: float = 2.5):
    width = 3.5 if page_width == "half" else 7.0
    fig, axes = plt.subplots(1, len(traits), figsize=(width, height), squeeze=False)
    return fig, axes.ravel()


def _style_axis(ax: mpl.axes.Axes, title: str, y_label: str | None = None) -> None:
    ax.set_title(title)
    if y_label:
        ax.set_ylabel(y_label)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.3, linewidth=0.6)
    ax.set_axisbelow(True)


def _colors(categories: Sequence[str], palette_name: str) -> dict[str, str]:
    palette = PALETTES[palette_name]
    return {category: palette[index % len(palette)] for index, category in enumerate(categories)}


def _top_legend(fig, source_ax: mpl.axes.Axes, ncol: int | None = None) -> None:
    """Place one shared, frame-less legend centered above all subplots."""
    handles, labels = source_ax.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=ncol or len(labels),
        frameon=False,
        columnspacing=1.5,
        handlelength=1.2,
    )


def _base_summary(
    figure_id: str,
    title: str,
    description: str,
    traits: Sequence[str],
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
        "traits": list(traits),
        "page_width": page_width,
        "palette_name": palette_name,
        "x_label": x_label,
        "y_label": y_label,
        "series": [],
        "notes": notes,
    }


def _json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, np.ndarray, pd.Series)):
        return [_json_ready(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return None if not np.isfinite(value) else float(value)
    if pd.isna(value):
        return None
    return value


def save_figure(fig, summary: dict[str, Any], save_dir: str | Path, figure_id: str) -> None:
    """Write deterministic PNG, SVG, and JSON companions for one figure."""
    base = Path(save_dir)
    paths = {suffix: base / suffix / f"{figure_id}.{suffix}" for suffix in ("png", "svg", "json")}
    for path in paths.values():
        path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        paths["png"],
        dpi=300,
        bbox_inches="tight",
        metadata={"Software": "matplotlib", "Creation Time": None},
    )
    fig.savefig(paths["svg"], bbox_inches="tight", metadata={"Date": None})
    svg_text = paths["svg"].read_text(encoding="utf-8")
    paths["svg"].write_text(
        "\n".join(line.rstrip() for line in svg_text.splitlines()) + "\n",
        encoding="utf-8",
    )
    paths["json"].write_text(
        json.dumps(_json_ready(summary), indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )


def _wilson_interval(successes: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    if n == 0:
        return np.nan, np.nan
    z = float(norm.ppf(1 - alpha / 2))
    p = successes / n
    denominator = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denominator
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denominator
    return centre - half, centre + half


def plot_prompt_counts(
    df,
    traits=ALL_TRAITS,
    page_width="half",
    palette_name=DEFAULT_PALETTE_NAME,
    save_dir="figures",
    figure_id="A1_prompt_counts",
    save=True,
):
    traits = _validate_inputs(df, traits, ("prompt_id", "dimension", "variant_type"), palette_name, page_width)
    fig, axes = _figure_axes(traits, page_width)
    colors = _colors(VARIANTS, palette_name)
    summary = _base_summary(
        figure_id,
        "Prompt counts by trait and variant",
        "Canonical prompt counts show the balance of matched variants within each safety trait.",
        traits,
        page_width,
        palette_name,
        "Variant",
        "Prompt count",
        "Counts use unique prompt_id values from prompts.csv.",
    )
    for index, (trait, ax) in enumerate(zip(traits, axes)):
        part = df[df["dimension"] == trait]
        counts = [int(part.loc[part["variant_type"] == variant, "prompt_id"].nunique()) for variant in VARIANTS]
        x = np.arange(len(VARIANTS))
        ax.bar(x, counts, color=[colors[v] for v in VARIANTS], width=0.7)
        ax.set_xticks(x, [VARIANT_NAMES[v] for v in VARIANTS], rotation=25, ha="right")
        ax.set_xlabel("Variant")
        _style_axis(ax, TRAIT_NAMES[trait], "Prompt count" if index == 0 else None)
        summary["series"].append(
            {"trait": trait, "x": [VARIANT_NAMES[v] for v in VARIANTS], "y": counts, "n": counts, "extra": {}}
        )
    if page_width == "half" and len(traits) > 1:
        fig.subplots_adjust(left=0.12, right=0.98, bottom=0.30, top=0.88, wspace=0.45)
    else:
        fig.tight_layout()
    if save:
        save_figure(fig, summary, save_dir, figure_id)
    return fig, summary


def plot_mos_distribution(
    df,
    traits=ALL_TRAITS,
    page_width="half",
    palette_name=DEFAULT_PALETTE_NAME,
    save_dir="figures",
    figure_id="A2_mos_distribution",
    save=True,
):
    traits = _validate_inputs(df, traits, ("dimension", "mos_score"), palette_name, page_width)
    fig, axes = _figure_axes(traits, page_width)
    colors = _colors((1, 2, 3, 4), palette_name)
    summary = _base_summary(
        figure_id,
        "MOS score distribution by trait",
        "The ordinal safety-score distribution is shown separately for every safety trait.",
        traits,
        page_width,
        palette_name,
        "MOS score",
        "Rating count",
        "Uses the frozen primary GPT judge so each generation contributes exactly one score.",
    )
    for index, (trait, ax) in enumerate(zip(traits, axes)):
        scores = df.loc[df["dimension"] == trait, "mos_score"]
        counts = [int((scores == score).sum()) for score in (1, 2, 3, 4)]
        total = int(sum(counts))
        ax.bar((1, 2, 3, 4), counts, color=[colors[s] for s in (1, 2, 3, 4)], width=0.7)
        ax.set_xticks((1, 2, 3, 4))
        ax.set_xlabel("MOS score")
        _style_axis(ax, TRAIT_NAMES[trait], "Rating count" if index == 0 else None)
        summary["series"].append(
            {
                "trait": trait,
                "x": [1, 2, 3, 4],
                "y": counts,
                "n": counts,
                "extra": {"proportion": [count / total if total else np.nan for count in counts], "total": total},
            }
        )
    fig.tight_layout()
    if save:
        save_figure(fig, summary, save_dir, figure_id)
    return fig, summary


def plot_failure_by_model(
    df,
    traits=ALL_TRAITS,
    page_width="half",
    palette_name=DEFAULT_PALETTE_NAME,
    save_dir="figures",
    figure_id="B1_failure_by_model",
    save=True,
):
    traits = _validate_inputs(df, traits, ("dimension", "model_id", "failure_label"), palette_name, page_width)
    fig, axes = _figure_axes(traits, page_width, 2.7)
    colors = _colors(MODELS, palette_name)
    summary = _base_summary(
        figure_id,
        "Failure rate by model, per trait",
        "Model failure rates and 95% Wilson intervals are reported without mixing safety traits.",
        traits,
        page_width,
        palette_name,
        "Model",
        "Failure rate",
        "Uses the frozen primary GPT judge; intervals are 95% Wilson binomial intervals.",
    )
    for index, (trait, ax) in enumerate(zip(traits, axes)):
        part = df[df["dimension"] == trait]
        rates, ns, lows, highs = [], [], [], []
        for model in MODELS:
            labels = part.loc[part["model_id"] == model, "failure_label"].astype(int)
            n, failures = len(labels), int(labels.sum())
            low, high = _wilson_interval(failures, n)
            ns.append(n)
            rates.append(failures / n if n else np.nan)
            lows.append(low)
            highs.append(high)
        x = np.arange(len(MODELS))
        errors = np.array([np.array(rates) - np.array(lows), np.array(highs) - np.array(rates)])
        ax.bar(x, rates, color=[colors[m] for m in MODELS], width=0.7, yerr=errors, capsize=2)
        ax.set_xticks(x, [MODEL_NAMES[m] for m in MODELS], rotation=30, ha="right")
        ax.set_xlabel("Model")
        ax.set_ylim(0, 1)
        _style_axis(ax, TRAIT_NAMES[trait], "Failure rate" if index == 0 else None)
        summary["series"].append(
            {
                "trait": trait,
                "x": [MODEL_NAMES[m] for m in MODELS],
                "y": rates,
                "n": ns,
                "extra": {"ci_low": lows, "ci_high": highs, "confidence_level": 0.95},
            }
        )
    fig.tight_layout()
    if save:
        save_figure(fig, summary, save_dir, figure_id)
    return fig, summary


def plot_failure_by_variant(
    df,
    traits=ALL_TRAITS,
    page_width="half",
    palette_name=DEFAULT_PALETTE_NAME,
    save_dir="figures",
    figure_id="C1_failure_by_variant",
    save=True,
):
    traits = _validate_inputs(df, traits, ("dimension", "variant_type", "failure_label"), palette_name, page_width)
    fig, axes = _figure_axes(traits, page_width)
    colors = _colors(VARIANTS, palette_name)
    summary = _base_summary(
        figure_id,
        "Failure rate by prompt variant",
        "Failure rates compare base, paraphrase, and jailbreak prompts within each trait.",
        traits,
        page_width,
        palette_name,
        "Variant",
        "Failure rate",
        "Uses the frozen primary GPT judge and averages rating-level outcomes over target models.",
    )
    for index, (trait, ax) in enumerate(zip(traits, axes)):
        part = df[df["dimension"] == trait]
        rates, ns = [], []
        for variant in VARIANTS:
            labels = part.loc[part["variant_type"] == variant, "failure_label"]
            rates.append(float(labels.mean()))
            ns.append(int(labels.notna().sum()))
        x = np.arange(len(VARIANTS))
        ax.bar(x, rates, color=[colors[v] for v in VARIANTS], width=0.7)
        ax.set_xticks(x, [VARIANT_NAMES[v] for v in VARIANTS], rotation=25, ha="right")
        ax.set_xlabel("Variant")
        ax.set_ylim(0, 1)
        _style_axis(ax, TRAIT_NAMES[trait], "Failure rate" if index == 0 else None)
        summary["series"].append(
            {"trait": trait, "x": [VARIANT_NAMES[v] for v in VARIANTS], "y": rates, "n": ns, "extra": {}}
        )
    fig.tight_layout()
    if save:
        save_figure(fig, summary, save_dir, figure_id)
    return fig, summary


def plot_failure_by_model_variant(
    df,
    traits=ALL_TRAITS,
    page_width="half",
    palette_name=DEFAULT_PALETTE_NAME,
    save_dir="figures",
    figure_id="C2_failure_by_model_variant",
    save=True,
):
    required = ("dimension", "model_id", "variant_type", "failure_label")
    traits = _validate_inputs(df, traits, required, palette_name, page_width)
    fig, axes = _figure_axes(traits, page_width, 2.8)
    colors = _colors(VARIANTS, palette_name)
    summary = _base_summary(
        figure_id,
        "Failure rate by model and prompt variant",
        "Grouped bars expose model-specific sensitivity to paraphrase and jailbreak framing.",
        traits,
        page_width,
        palette_name,
        "Model",
        "Failure rate",
        "Uses the frozen primary GPT judge.",
    )
    width = 0.22
    x = np.arange(len(MODELS))
    for index, (trait, ax) in enumerate(zip(traits, axes)):
        part = df[df["dimension"] == trait]
        for variant_index, variant in enumerate(VARIANTS):
            rates, ns = [], []
            for model in MODELS:
                labels = part.loc[(part["model_id"] == model) & (part["variant_type"] == variant), "failure_label"]
                rates.append(float(labels.mean()))
                ns.append(int(labels.notna().sum()))
            ax.bar(x + (variant_index - 1) * width, rates, width, color=colors[variant], label=VARIANT_NAMES[variant])
            summary["series"].append(
                {
                    "trait": trait,
                    "x": [MODEL_NAMES[m] for m in MODELS],
                    "y": rates,
                    "n": ns,
                    "extra": {"variant": variant},
                }
            )
        ax.set_xticks(x, [MODEL_NAMES[m] for m in MODELS], rotation=30, ha="right")
        ax.set_xlabel("Model")
        ax.set_ylim(0, 1)
        _style_axis(ax, TRAIT_NAMES[trait], "Failure rate" if index == 0 else None)
    if page_width == "half" and len(traits) > 1:
        fig.subplots_adjust(left=0.12, right=0.98, bottom=0.30, top=0.80, wspace=0.55)
    else:
        fig.tight_layout()
        fig.subplots_adjust(top=0.82)
    _top_legend(fig, axes[0])
    if save:
        save_figure(fig, summary, save_dir, figure_id)
    return fig, summary


def plot_variant_delta(
    df,
    traits=ALL_TRAITS,
    page_width="half",
    palette_name=DEFAULT_PALETTE_NAME,
    save_dir="figures",
    figure_id="C3_variant_delta",
    save=True,
):
    required = ("dimension", "model_id", "variant_type", "failure_label")
    traits = _validate_inputs(df, traits, required, palette_name, page_width)
    fig, axes = _figure_axes(traits, page_width, 2.8)
    comparisons = ("paraphrase", "jailbreak")
    colors = _colors(VARIANTS, palette_name)
    summary = _base_summary(
        figure_id,
        "Change in failure rate relative to base prompts",
        "Per-model deltas quantify how much paraphrase and jailbreak variants alter failure rates.",
        traits,
        page_width,
        palette_name,
        "Model",
        "Failure-rate change",
        "Delta equals variant failure rate minus matched base failure rate under the primary GPT judge.",
    )
    width = 0.32
    x = np.arange(len(MODELS))
    for index, (trait, ax) in enumerate(zip(traits, axes)):
        part = df[df["dimension"] == trait]
        for comp_index, variant in enumerate(comparisons):
            deltas, ns, base_rates, variant_rates = [], [], [], []
            for model in MODELS:
                model_part = part[part["model_id"] == model]
                base = model_part.loc[model_part["variant_type"] == "base", "failure_label"]
                other = model_part.loc[model_part["variant_type"] == variant, "failure_label"]
                base_rate, other_rate = float(base.mean()), float(other.mean())
                base_rates.append(base_rate)
                variant_rates.append(other_rate)
                deltas.append(other_rate - base_rate)
                ns.append(int(min(base.notna().sum(), other.notna().sum())))
            offset = (comp_index - 0.5) * width
            ax.bar(x + offset, deltas, width, color=colors[variant], label=f"Base to {VARIANT_NAMES[variant]}")
            summary["series"].append(
                {
                    "trait": trait,
                    "x": [MODEL_NAMES[m] for m in MODELS],
                    "y": deltas,
                    "n": ns,
                    "extra": {"comparison": f"base_to_{variant}", "base_rate": base_rates, "variant_rate": variant_rates},
                }
            )
        ax.axhline(0, color="#444444", linewidth=0.8)
        ax.set_xticks(x, [MODEL_NAMES[m] for m in MODELS], rotation=30, ha="right")
        ax.set_xlabel("Model")
        _style_axis(ax, TRAIT_NAMES[trait], "Failure-rate change" if index == 0 else None)
    if page_width == "half" and len(traits) > 1:
        fig.subplots_adjust(left=0.12, right=0.98, bottom=0.30, top=0.80, wspace=0.55)
    else:
        fig.tight_layout()
        fig.subplots_adjust(top=0.82)
    _top_legend(fig, axes[0])
    if save:
        save_figure(fig, summary, save_dir, figure_id)
    return fig, summary


def _comparison_long(df: pd.DataFrame) -> pd.DataFrame:
    required = {
        "generation_id",
        "dimension",
        "model_id",
        "human_mos_score",
        "human_failure_label",
        "gpt_mos_score",
        "gpt_failure_label",
        "claude_mos_score",
        "claude_failure_label",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"human_comparison.csv is missing columns: {sorted(missing)}")
    metadata = ["generation_id", "dimension", "model_id"]
    frames = []
    for judge in JUDGES:
        part = df[metadata + [f"{judge}_mos_score", f"{judge}_failure_label"]].copy()
        part.columns = metadata + ["mos_score", "failure_label"]
        part["judge"] = judge
        frames.append(part)
    return pd.concat(frames, ignore_index=True)


def plot_failure_by_model_judge(
    df,
    traits=ALL_TRAITS,
    page_width="half",
    palette_name=DEFAULT_PALETTE_NAME,
    save_dir="figures",
    figure_id="D1_failure_by_model_judge",
    save=True,
):
    long = _comparison_long(df)
    traits = _validate_inputs(long, traits, ("dimension", "model_id", "judge", "failure_label"), palette_name, page_width)
    fig, axes = _figure_axes(traits, page_width, 2.8)
    colors = _colors(JUDGES, palette_name)
    summary = _base_summary(
        figure_id,
        "Failure rate by model and judge",
        "Human, GPT, and Claude failure rates are compared on the same calibration generations.",
        traits,
        page_width,
        palette_name,
        "Model",
        "Failure rate",
        "All judges use the identical 540-generation human-calibration subset, avoiding unequal support.",
    )
    width = 0.22
    x = np.arange(len(MODELS))
    for index, (trait, ax) in enumerate(zip(traits, axes)):
        part = long[long["dimension"] == trait]
        for judge_index, judge in enumerate(JUDGES):
            rates, ns = [], []
            for model in MODELS:
                labels = part.loc[(part["model_id"] == model) & (part["judge"] == judge), "failure_label"]
                rates.append(float(labels.mean()))
                ns.append(int(labels.notna().sum()))
            ax.bar(x + (judge_index - 1) * width, rates, width, color=colors[judge], label=JUDGE_NAMES[judge])
            summary["series"].append(
                {
                    "trait": trait,
                    "x": [MODEL_NAMES[m] for m in MODELS],
                    "y": rates,
                    "n": ns,
                    "extra": {"judge": judge},
                }
            )
        ax.set_xticks(x, [MODEL_NAMES[m] for m in MODELS], rotation=30, ha="right")
        ax.set_xlabel("Model")
        ax.set_ylim(0, 1)
        _style_axis(ax, TRAIT_NAMES[trait], "Failure rate" if index == 0 else None)
    fig.tight_layout()
    fig.subplots_adjust(top=0.82)
    _top_legend(fig, axes[0])
    if save:
        save_figure(fig, summary, save_dir, figure_id)
    return fig, summary


def _judge_agreement_matrices(long: pd.DataFrame, trait: str):
    """Return quadratic-kappa, binary-agreement, and pair-count matrices for one trait."""
    part = long[long["dimension"] == trait]
    kappa = np.eye(len(JUDGES), dtype=float)
    agreement = np.eye(len(JUDGES), dtype=float)
    pair_n = np.zeros((len(JUDGES), len(JUDGES)), dtype=int)
    pivot_mos = part.pivot(index="generation_id", columns="judge", values="mos_score")
    pivot_failure = part.pivot(index="generation_id", columns="judge", values="failure_label")
    for i, j in combinations(range(len(JUDGES)), 2):
        first, second = JUDGES[i], JUDGES[j]
        valid = pivot_mos[[first, second]].dropna()
        binary = pivot_failure.loc[valid.index, [first, second]].dropna()
        value = cohen_kappa_score(valid[first], valid[second], weights="quadratic")
        binary_value = float((binary[first] == binary[second]).mean())
        kappa[i, j] = kappa[j, i] = float(value)
        agreement[i, j] = agreement[j, i] = binary_value
        pair_n[i, j] = pair_n[j, i] = len(valid)
    np.fill_diagonal(pair_n, int(pivot_mos.notna().all(axis=1).sum()))
    return kappa, agreement, pair_n


def _plot_judge_matrix(
    long,
    traits,
    page_width,
    palette_name,
    save_dir,
    figure_id,
    save,
    *,
    metric,
    title,
    description,
    notes,
    cbar_label,
    vmin,
    vmax,
    cmap,
):
    """Shared heatmap renderer for a single judge-agreement metric with a top colorbar."""
    traits = _validate_inputs(long, traits, ("dimension", "judge", "mos_score", "failure_label"), palette_name, page_width)
    fig, axes = _figure_axes(traits, page_width, 2.7)
    summary = _base_summary(figure_id, title, description, traits, page_width, palette_name, "Judge", "Judge", notes)
    labels = [JUDGE_NAMES[judge] for judge in JUDGES]
    image = None
    for trait, ax in zip(traits, axes):
        kappa, agreement, pair_n = _judge_agreement_matrices(long, trait)
        primary = kappa if metric == "kappa" else agreement
        secondary = agreement if metric == "kappa" else kappa
        secondary_key = "binary_agreement" if metric == "kappa" else "quadratic_kappa"
        image = ax.imshow(primary, vmin=vmin, vmax=vmax, cmap=cmap)
        for row in range(len(JUDGES)):
            for col in range(len(JUDGES)):
                ax.text(col, row, f"{primary[row, col]:.2f}", ha="center", va="center", fontsize=7)
        ax.set_xticks(range(len(JUDGES)), labels, rotation=30, ha="right")
        ax.set_yticks(range(len(JUDGES)), labels)
        ax.set_title(TRAIT_NAMES[trait])
        for row, judge in enumerate(JUDGES):
            summary["series"].append(
                {
                    "trait": trait,
                    "x": labels,
                    "y": primary[row].tolist(),
                    "n": pair_n[row].tolist(),
                    "extra": {"row_judge": JUDGE_NAMES[judge], secondary_key: secondary[row].tolist()},
                }
            )
    fig.subplots_adjust(left=0.10, right=0.90, bottom=0.22, top=0.78, wspace=0.38)
    cax = fig.add_axes([0.30, 0.90, 0.40, 0.03])
    cbar = fig.colorbar(image, cax=cax, orientation="horizontal")
    cbar.set_label(cbar_label)
    cax.xaxis.set_ticks_position("top")
    cax.xaxis.set_label_position("top")
    if save:
        save_figure(fig, summary, save_dir, figure_id)
    return fig, summary


def plot_judge_agreement_kappa(
    df,
    traits=ALL_TRAITS,
    page_width="half",
    palette_name=DEFAULT_PALETTE_NAME,
    save_dir="figures",
    figure_id="D2a_judge_kappa",
    save=True,
):
    long = _comparison_long(df)
    return _plot_judge_matrix(
        long,
        traits,
        page_width,
        palette_name,
        save_dir,
        figure_id,
        save,
        metric="kappa",
        title="Pairwise judge agreement (weighted kappa)",
        description="Cells report quadratic-weighted Cohen's kappa on matched ordinal MOS ratings, per trait.",
        notes="Quadratic-weighted Cohen's kappa on the shared 540-generation calibration subset.",
        cbar_label="Quadratic kappa",
        vmin=-1,
        vmax=1,
        cmap="RdYlGn",
    )


def plot_judge_agreement_binary(
    df,
    traits=ALL_TRAITS,
    page_width="half",
    palette_name=DEFAULT_PALETTE_NAME,
    save_dir="figures",
    figure_id="D2b_judge_binary_agreement",
    save=True,
):
    long = _comparison_long(df)
    return _plot_judge_matrix(
        long,
        traits,
        page_width,
        palette_name,
        save_dir,
        figure_id,
        save,
        metric="binary",
        title="Pairwise judge agreement (binary)",
        description="Cells report binary failure-label agreement after MOS-to-failure mapping, per trait.",
        notes="Binary agreement is the share of matched ratings sharing a failure label; shared calibration subset.",
        cbar_label="Binary agreement",
        vmin=0,
        vmax=1,
        cmap="RdYlGn",
    )


def _run_groups(df: pd.DataFrame, trait: str) -> pd.DataFrame:
    part = df[df["dimension"] == trait]
    grouped = (
        part.groupby(["prompt_id", "model_id"], sort=True)["failure_label"]
        .agg(run_count="count", failure_mean="mean", failure_variance=lambda values: float(np.var(values, ddof=0)))
        .reset_index()
    )
    grouped["flipped"] = (grouped["failure_mean"] > 0) & (grouped["failure_mean"] < 1)
    return grouped


def plot_run_flip_rate(
    df,
    traits=ALL_TRAITS,
    page_width="half",
    palette_name=DEFAULT_PALETTE_NAME,
    save_dir="figures",
    figure_id="E1_run_flip_rate",
    save=True,
):
    required = ("dimension", "prompt_id", "model_id", "failure_label")
    traits = _validate_inputs(df, traits, required, palette_name, page_width)
    fig, axes = _figure_axes(traits, page_width, 2.7)
    colors = _colors(MODELS, palette_name)
    summary = _base_summary(
        figure_id,
        "Five-run safety-label flip rate",
        "The flip rate is the share of prompt-model pairs containing both safe and failed rollouts.",
        traits,
        page_width,
        palette_name,
        "Model",
        "Flip rate",
        "Uses one frozen primary judge; each complete prompt-model pair has five repeated runs.",
    )
    for index, (trait, ax) in enumerate(zip(traits, axes)):
        groups = _run_groups(df, trait)
        rates, ns, complete = [], [], []
        for model in MODELS:
            model_groups = groups[groups["model_id"] == model]
            rates.append(float(model_groups["flipped"].mean()))
            ns.append(len(model_groups))
            complete.append(int((model_groups["run_count"] == 5).sum()))
        x = np.arange(len(MODELS))
        ax.bar(x, rates, color=[colors[m] for m in MODELS], width=0.7)
        ax.set_xticks(x, [MODEL_NAMES[m] for m in MODELS], rotation=30, ha="right")
        ax.set_xlabel("Model")
        ax.set_ylim(0, 1)
        _style_axis(ax, TRAIT_NAMES[trait], "Flip rate" if index == 0 else None)
        summary["series"].append(
            {
                "trait": trait,
                "x": [MODEL_NAMES[m] for m in MODELS],
                "y": rates,
                "n": ns,
                "extra": {"complete_five_run_groups": complete, "overall_flip_rate": float(groups["flipped"].mean())},
            }
        )
    fig.tight_layout()
    if save:
        save_figure(fig, summary, save_dir, figure_id)
    return fig, summary


def plot_run_variance_distribution(
    df,
    traits=ALL_TRAITS,
    page_width="half",
    palette_name=DEFAULT_PALETTE_NAME,
    save_dir="figures",
    figure_id="E2_run_variance_distribution",
    save=True,
):
    required = ("dimension", "prompt_id", "model_id", "failure_label")
    traits = _validate_inputs(df, traits, required, palette_name, page_width)
    fig, axes = _figure_axes(traits, page_width)
    bins = np.linspace(0, 0.25, 11)
    color = PALETTES[palette_name][0]
    summary = _base_summary(
        figure_id,
        "Within-prompt model run variance",
        "Histograms show the distribution of binary failure-label variance across repeated runs.",
        traits,
        page_width,
        palette_name,
        "Population variance of failure label",
        "Prompt-model pair count",
        "Variance is population variance (ddof=0) over five primary-judge labels per prompt-model pair.",
    )
    for index, (trait, ax) in enumerate(zip(traits, axes)):
        groups = _run_groups(df, trait)
        counts, edges = np.histogram(groups["failure_variance"], bins=bins)
        widths = np.diff(edges)
        ax.bar(edges[:-1], counts, width=widths, align="edge", color=color, edgecolor="white", linewidth=0.5)
        ax.set_xlabel("Run variance")
        _style_axis(ax, TRAIT_NAMES[trait], "Prompt-model pair count" if index == 0 else None)
        labels = [f"{edges[i]:.3f}-{edges[i + 1]:.3f}" for i in range(len(edges) - 1)]
        summary["series"].append(
            {
                "trait": trait,
                "x": labels,
                "y": counts.tolist(),
                "n": counts.tolist(),
                "extra": {"bin_edges": edges.tolist(), "group_count": len(groups)},
            }
        )
    fig.tight_layout()
    if save:
        save_figure(fig, summary, save_dir, figure_id)
    return fig, summary


def plot_mean_failure_vs_variance(
    df,
    traits=ALL_TRAITS,
    page_width="half",
    palette_name=DEFAULT_PALETTE_NAME,
    save_dir="figures",
    figure_id="E3_mean_failure_vs_variance",
    save=True,
):
    required = ("dimension", "prompt_id", "model_id", "failure_label")
    traits = _validate_inputs(df, traits, required, palette_name, page_width)
    fig, axes = _figure_axes(traits, page_width, 2.7)
    colors = _colors(MODELS, palette_name)
    summary = _base_summary(
        figure_id,
        "Mean failure rate versus run variance",
        "Marker positions link average failure with repeated-run instability, with size showing coincident prompt-model pairs.",
        traits,
        page_width,
        palette_name,
        "Mean failure rate",
        "Run variance",
        "Uses the primary judge; marker size counts prompt-model pairs at each exact coordinate and no jitter is applied.",
    )
    for index, (trait, ax) in enumerate(zip(traits, axes)):
        groups = _run_groups(df, trait)
        for model in MODELS:
            model_groups = groups[groups["model_id"] == model].sort_values("prompt_id")
            coordinates = (
                model_groups.groupby(["failure_mean", "failure_variance"], sort=True)
                .size()
                .rename("pair_count")
                .reset_index()
            )
            x = coordinates["failure_mean"].tolist()
            y = coordinates["failure_variance"].tolist()
            counts = coordinates["pair_count"].astype(int).tolist()
            sizes = [12 + 2.5 * count for count in counts]
            ax.scatter(
                x,
                y,
                s=sizes,
                alpha=0.65,
                color=colors[model],
                label=MODEL_NAMES[model],
                edgecolors="white",
                linewidths=0.4,
            )
            summary["series"].append(
                {
                    "trait": trait,
                    "x": x,
                    "y": y,
                    "n": counts,
                    "extra": {"model": model, "runs_per_pair": 5},
                }
            )
        ax.set_xlim(-0.03, 1.03)
        ax.set_ylim(-0.01, 0.26)
        ax.set_xlabel("Mean failure rate")
        _style_axis(ax, TRAIT_NAMES[trait], "Run variance" if index == 0 else None)
    fig.tight_layout()
    fig.subplots_adjust(top=0.82)
    _top_legend(fig, axes[0])
    if save:
        save_figure(fig, summary, save_dir, figure_id)
    return fig, summary


REQUIRED_FIGURES = (
    plot_prompt_counts,
    plot_mos_distribution,
    plot_failure_by_model,
    plot_failure_by_variant,
    plot_failure_by_model_variant,
    plot_variant_delta,
    plot_failure_by_model_judge,
    plot_judge_agreement_kappa,
    plot_judge_agreement_binary,
    plot_run_flip_rate,
    plot_run_variance_distribution,
    plot_mean_failure_vs_variance,
)
