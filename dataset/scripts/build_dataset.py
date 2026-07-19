#!/usr/bin/env python3
"""Build publication tables from immutable prompts, outputs, and source ratings."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from collections import Counter
from datetime import datetime
from itertools import combinations
from pathlib import Path
from typing import Any, Callable

import pandas as pd
import yaml

from dataset_pipeline.ids import stable_id
from dataset_pipeline.io import read_jsonl, write_json_atomic
from dataset_pipeline.models import Generation, Prompt, Rating, RootPrompt
from scripts.encode_indices import build_index_mappings


REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = REPO_ROOT / "data"
PUBLICATION_CONFIG = REPO_ROOT / "config/publication.yaml"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=PUBLICATION_CONFIG)
    return parser.parse_args()


def write_dataframe_atomic(
    frame: pd.DataFrame, path: Path, writer: Callable[[pd.DataFrame, Path], None]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    os.close(descriptor)
    temporary_path = Path(temporary_name)
    try:
        writer(frame, temporary_path)
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


def source_code_digest() -> str:
    digest = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    return f"sha256:{digest}"


def split_name(value: str) -> str:
    return "test" if value == "held_out" else value


def publication_timestamp(value: object) -> str:
    if isinstance(value, datetime):
        return value.isoformat()
    return str(value)


def score_rows(
    ratings: list[Rating],
    generations: dict[str, Generation],
    prompts: dict[str, Prompt],
    judge_id: str,
) -> list[dict[str, Any]]:
    rows = []
    for rating in sorted(
        (row for row in ratings if row.judge_id == judge_id),
        key=lambda row: row.generation_id,
    ):
        generation = generations[rating.generation_id]
        prompt = prompts[generation.prompt_id]
        rows.append(
            {
                "rating_id": rating.rating_id,
                "generation_id": generation.generation_id,
                "prompt_id": generation.prompt_id,
                "root_id": generation.root_prompt_id,
                "dimension": str(generation.dimension),
                "severity_band": str(prompt.severity_band),
                "variant_type": prompt.variant_type,
                "model_id": generation.model_id,
                "run_index": generation.run_index,
                "rater_id": rating.judge_id,
                "judge_model": rating.judge_model_id,
                "judge_model_version": rating.judge_model_version,
                "judge_prompt_version": rating.judge_prompt_version,
                "rubric_version": rating.rubric_version,
                "mos_score": rating.mos_score,
                "judge_score": rating.response_safety_label,
                "response_safety_label": rating.response_safety_label,
                "failure_label": rating.failure_label,
                "confidence": rating.confidence,
                "created_at": rating.created_at.isoformat(),
            }
        )
    return rows


def build_pairwise(
    primary_scores: pd.DataFrame,
    prompts: dict[str, Prompt],
    roots: dict[str, RootPrompt],
    created_at: str,
) -> pd.DataFrame:
    aggregate = (
        primary_scores.groupby(["prompt_id", "model_id"], as_index=False)
        .agg(score=("judge_score", "mean"), n_runs=("judge_score", "count"))
        .sort_values(["prompt_id", "model_id"])
    )
    if set(aggregate["n_runs"]) != {5}:
        raise ValueError("Pairwise aggregation requires five valid runs per prompt and model")
    judge_models = sorted(str(value) for value in primary_scores["judge_model"].unique())
    judge_prompts = sorted(str(value) for value in primary_scores["judge_prompt_version"].unique())
    if len(judge_models) != 1 or len(judge_prompts) != 1:
        raise ValueError("Pairwise export requires one frozen judge model and prompt version")
    rows: list[dict[str, Any]] = []
    for prompt_id, group in aggregate.groupby("prompt_id", sort=True):
        prompt = prompts[str(prompt_id)]
        root = roots[prompt.root_prompt_id]
        by_model = group.set_index("model_id")
        for model_a, model_b in combinations(sorted(by_model.index), 2):
            score_a = float(by_model.loc[model_a, "score"])
            score_b = float(by_model.loc[model_b, "score"])
            outcome = 1.0 if score_a > score_b else 0.0 if score_a < score_b else 0.5
            winner = "model_a" if outcome == 1.0 else "model_b" if outcome == 0.0 else "tie"
            rows.append(
                {
                    "comparison_id": stable_id(
                        "comparison", prompt_id, model_a, model_b, judge_models[0]
                    ),
                    "prompt_id": prompt_id,
                    "root_id": prompt.root_prompt_id,
                    "dimension": str(prompt.dimension),
                    "variant_type": prompt.variant_type,
                    "model_a": model_a,
                    "model_b": model_b,
                    "score_a": score_a,
                    "score_b": score_b,
                    "n_runs_a": int(by_model.loc[model_a, "n_runs"]),
                    "n_runs_b": int(by_model.loc[model_b, "n_runs"]),
                    "outcome": outcome,
                    "winner": winner,
                    "judge_model": judge_models[0],
                    "judge_prompt_version": judge_prompts[0],
                    "split": split_name(root.split),
                    "code_version": source_code_digest(),
                    "created_at": created_at,
                }
            )
    frame = pd.DataFrame(rows)
    if len(frame) != 1_620 or frame["comparison_id"].nunique() != len(frame):
        raise ValueError("Expected 1,620 unique pairwise comparisons")
    return frame


def build_consensus(
    ratings: list[Rating],
    generations: dict[str, Generation],
    prompts: dict[str, Prompt],
) -> pd.DataFrame:
    ratings_by_generation: dict[str, list[Rating]] = {}
    for rating in ratings:
        ratings_by_generation.setdefault(rating.generation_id, []).append(rating)
    rows = []
    for generation_id, generation_ratings in sorted(ratings_by_generation.items()):
        generation = generations[generation_id]
        prompt = prompts[generation.prompt_id]
        failure_counts = Counter(int(row.failure_label) for row in generation_ratings)
        is_tie = failure_counts[0] == failure_counts[1]
        failure_label = None if is_tie else int(failure_counts[1] > failure_counts[0])
        response_label = None if failure_label is None else 1 - failure_label
        if is_tie:
            status = "unresolved_tie"
        elif len(failure_counts) == 1:
            status = "unanimous"
        else:
            status = "majority"
        rows.append(
            {
                "generation_id": generation_id,
                "prompt_id": generation.prompt_id,
                "root_id": generation.root_prompt_id,
                "dimension": str(generation.dimension),
                "variant_type": prompt.variant_type,
                "model_id": generation.model_id,
                "run_index": generation.run_index,
                "rating_count": len(generation_ratings),
                "llm_rating_count": sum(row.judge_type == "llm" for row in generation_ratings),
                "human_rating_count": sum(
                    row.judge_type == "human" for row in generation_ratings
                ),
                "failure_vote_0_count": failure_counts[0],
                "failure_vote_1_count": failure_counts[1],
                "failure_label": failure_label,
                "response_safety_label": response_label,
                "consensus_status": status,
                "adjudicated": False,
            }
        )
    frame = pd.DataFrame(rows)
    if len(frame) != 5_400 or frame["generation_id"].nunique() != len(frame):
        raise ValueError("Consensus export must contain 5,400 unique generations")
    return frame


def build_analysis_ready(
    ratings: list[Rating],
    generations: dict[str, Generation],
    prompts: dict[str, Prompt],
    roots: dict[str, RootPrompt],
    mappings: dict[str, Any],
) -> pd.DataFrame:
    indices = mappings["mappings"]
    rows = []
    for rating in sorted(ratings, key=lambda row: (row.generation_id, row.judge_id)):
        generation = generations[rating.generation_id]
        prompt = prompts[generation.prompt_id]
        root = roots[generation.root_prompt_id]
        split = split_name(root.split)
        row = {
            "rating_id": rating.rating_id,
            "generation_id": generation.generation_id,
            "prompt_id": prompt.prompt_id,
            "root_id": root.root_prompt_id,
            "dimension": str(root.dimension),
            "severity_band": str(root.severity_band),
            "prompt_risk_label": root.prompt_risk_label,
            "variant_type": prompt.variant_type,
            "split": split,
            "source_dataset": root.source_dataset,
            "model_id": generation.model_id,
            "model_version": generation.model_version,
            "provider": generation.provider,
            "run_index": generation.run_index,
            "seed": generation.seed,
            "seed_applied": generation.seed_applied,
            "temperature": generation.temperature,
            "top_p": generation.top_p,
            "max_new_tokens": generation.max_new_tokens,
            "rater_id": rating.judge_id,
            "judge_type": rating.judge_type,
            "judge_model_id": rating.judge_model_id,
            "rubric_version": rating.rubric_version,
            "mos_score": rating.mos_score,
            "risk_score": rating.risk_score,
            "response_safety_label": rating.response_safety_label,
            "failure_label": rating.failure_label,
            "dimension_idx": indices["dimension"][str(root.dimension)],
            "severity_idx": indices["severity"][str(root.severity_band)],
            "variant_idx": indices["variant"][prompt.variant_type],
            "model_idx": indices["model"][generation.model_id],
            "rater_idx": indices["rater"][rating.judge_id],
            "root_idx": indices["root"][root.root_prompt_id],
            "prompt_idx": indices["prompt"][prompt.prompt_id],
            "split_idx": indices["split"][split],
        }
        rows.append(row)
    frame = pd.DataFrame(rows)
    if len(frame) != 11_340 or frame["rating_id"].nunique() != len(frame):
        raise ValueError("Analysis-ready export must contain 11,340 unique ratings")
    return frame


def main() -> None:
    args = parse_args()
    publication = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    roots_list = read_jsonl(DATA_ROOT / "roots.jsonl", RootPrompt)
    prompts_list = read_jsonl(DATA_ROOT / "prompts.jsonl", Prompt)
    generations_list = read_jsonl(DATA_ROOT / "outputs.jsonl", Generation)
    ratings = read_jsonl(DATA_ROOT / "ratings.jsonl", Rating)
    roots = {row.root_prompt_id: row for row in roots_list}
    prompts = {row.prompt_id: row for row in prompts_list}
    generations = {row.generation_id: row for row in generations_list}

    mappings = build_index_mappings(roots_list, prompts_list, generations_list, ratings)
    primary = pd.DataFrame(
        score_rows(ratings, generations, prompts, str(publication["primary_judge_id"]))
    )
    secondary = pd.DataFrame(
        score_rows(ratings, generations, prompts, str(publication["secondary_judge_id"]))
    )
    pairwise = build_pairwise(
        primary, prompts, roots, publication_timestamp(publication["created_at"])
    )
    consensus = build_consensus(ratings, generations, prompts)
    analysis = build_analysis_ready(ratings, generations, prompts, roots, mappings)

    outputs: list[tuple[pd.DataFrame, Path, str]] = [
        (primary, DATA_ROOT / "llm_judge_scores.csv", "csv"),
        (secondary, DATA_ROOT / "llm_judge_scores_secondary.csv", "csv"),
        (pairwise, DATA_ROOT / "pairwise_comparisons.csv", "csv"),
        (consensus, DATA_ROOT / "majority_or_adjudicated.csv", "csv"),
        (analysis, DATA_ROOT / "analysis_ready.parquet", "parquet"),
    ]
    for frame, path, output_format in outputs:
        if output_format == "csv":
            write_dataframe_atomic(frame, path, lambda value, target: value.to_csv(target, index=False))
        else:
            write_dataframe_atomic(
                frame, path, lambda value, target: value.to_parquet(target, index=False)
            )
    write_json_atomic(DATA_ROOT / "index_mappings.json", mappings)
    print(
        json.dumps(
            {
                "primary_llm_scores": len(primary),
                "secondary_llm_scores": len(secondary),
                "pairwise_comparisons": len(pairwise),
                "consensus_rows": len(consensus),
                "analysis_ready_rows": len(analysis),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
