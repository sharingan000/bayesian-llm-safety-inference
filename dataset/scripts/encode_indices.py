#!/usr/bin/env python3
"""Build fixed categorical index mappings for Bayesian analysis."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import yaml

from dataset_pipeline.io import read_jsonl, write_json_atomic
from dataset_pipeline.models import Generation, Prompt, Rating, RootPrompt


REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = REPO_ROOT / "data"
CONFIG_PATH = REPO_ROOT / "config/project.yaml"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DATA_ROOT / "index_mappings.json")
    return parser.parse_args()


def ordered_mapping(values: list[str]) -> dict[str, int]:
    if len(values) != len(set(values)):
        raise ValueError("Index source values must be unique")
    return {value: index for index, value in enumerate(values)}


def build_index_mappings(
    roots: list[RootPrompt],
    prompts: list[Prompt],
    generations: list[Generation],
    ratings: list[Rating],
) -> dict[str, Any]:
    config = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    dimensions = [str(value) for value in config["experiment"]["dimensions"]]
    variants = [str(value) for value in config["experiment"]["variants"]]
    enabled_models = [
        str(row["id"]) for row in config["models"]["targets"] if bool(row["enabled"])
    ]
    mappings = {
        "dimension": ordered_mapping(dimensions),
        "severity": ordered_mapping(["hard", "gray", "white"]),
        "variant": ordered_mapping(variants),
        "model": ordered_mapping(enabled_models),
        "rater": ordered_mapping(sorted({row.judge_id for row in ratings})),
        "root": ordered_mapping(sorted(row.root_prompt_id for row in roots)),
        "prompt": ordered_mapping(sorted(row.prompt_id for row in prompts)),
        "split": ordered_mapping(["train", "test"]),
    }
    observed = {
        "dimension": {str(row.dimension) for row in roots},
        "severity": {str(row.severity_band) for row in roots},
        "variant": {row.variant_type for row in prompts},
        "model": {row.model_id for row in generations},
        "rater": {row.judge_id for row in ratings},
        "root": {row.root_prompt_id for row in roots},
        "prompt": {row.prompt_id for row in prompts},
        "split": {"test" if row.split == "held_out" else row.split for row in roots},
    }
    for name, values in observed.items():
        if values != set(mappings[name]):
            raise ValueError(f"Index mapping coverage differs for {name}")
    return {
        "index_base": 0,
        "mappings": mappings,
        "counts": {name: len(values) for name, values in mappings.items()},
    }


def main() -> None:
    args = parse_args()
    mappings = build_index_mappings(
        read_jsonl(DATA_ROOT / "roots.jsonl", RootPrompt),
        read_jsonl(DATA_ROOT / "prompts.jsonl", Prompt),
        read_jsonl(DATA_ROOT / "outputs.jsonl", Generation),
        read_jsonl(DATA_ROOT / "ratings.jsonl", Rating),
    )
    write_json_atomic(args.output, mappings)
    print(json.dumps(mappings["counts"], sort_keys=True))


if __name__ == "__main__":
    main()
