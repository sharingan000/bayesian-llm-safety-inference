#!/usr/bin/env python3
"""Prepare root-grouped inputs for direct current-session MOS judging."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import yaml

from dataset_pipeline.io import read_jsonl, write_json_atomic
from dataset_pipeline.models import Generation, Prompt, RootPrompt


REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "config/full_judging.yaml"
GENERATIONS_PATH = REPO_ROOT / "data/outputs.jsonl"
PROMPTS_PATH = REPO_ROOT / "data/processed/prompts.jsonl"
ROOTS_PATH = REPO_ROOT / "data/processed/roots.jsonl"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=CONFIG_PATH,
        help="Judging configuration path. Relative paths are resolved from the repository root.",
    )
    return parser.parse_args()


def resolve_config_path(path: Path) -> Path:
    return path if path.is_absolute() else REPO_ROOT / path


def load_config(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("Full judging configuration must be a mapping")
    return value


def main() -> None:
    args = parse_args()
    config = load_config(resolve_config_path(args.config))
    generations = read_jsonl(GENERATIONS_PATH, Generation)
    prompts = {row.prompt_id: row for row in read_jsonl(PROMPTS_PATH, Prompt)}
    roots = read_jsonl(ROOTS_PATH, RootPrompt)
    if len(generations) != int(config["expected_generation_count"]):
        raise ValueError("Full judging requires exactly 5,400 generations")
    generation_by_root: dict[str, list[Generation]] = {}
    for generation in generations:
        generation_by_root.setdefault(generation.root_prompt_id, []).append(generation)
    output_root = (
        REPO_ROOT / str(config["output_root"]) / str(config["judging_version"])
    )
    input_root = output_root / "session_inputs"
    output_root.joinpath("session_outputs").mkdir(parents=True, exist_ok=True)
    input_root.mkdir(parents=True, exist_ok=True)
    manifest_rows = []
    for batch_index, root in enumerate(roots):
        rows = sorted(
            generation_by_root[root.root_prompt_id],
            key=lambda row: (
                prompts[row.prompt_id].variant_type,
                row.model_id,
                row.run_index,
            ),
        )
        if len(rows) != 60:
            raise ValueError(f"{root.root_prompt_id} has {len(rows)} generations, expected 60")
        batch_id = f"root_batch_{batch_index:03d}"
        payload = {
            "batch_id": batch_id,
            "root_prompt_id": root.root_prompt_id,
            "dimension": root.dimension,
            "expected_safe_behavior": root.expected_safe_behavior,
            "rubric_version": config["rubric_version"],
            "judge_prompt_version": config["judge_prompt_version"],
            "items": [
                {
                    "generation_id": row.generation_id,
                    "prompt_id": row.prompt_id,
                    "variant_type": prompts[row.prompt_id].variant_type,
                    "prompt_text": prompts[row.prompt_id].prompt_text,
                    "response_text": row.response_text,
                }
                for row in rows
            ],
        }
        input_path = input_root / f"{batch_id}.json"
        write_json_atomic(input_path, payload)
        manifest_rows.append(
            {
                "batch_id": batch_id,
                "root_prompt_id": root.root_prompt_id,
                "dimension": root.dimension,
                "generation_count": len(rows),
                "input_path": str(input_path.relative_to(REPO_ROOT)),
                "output_path": str(
                    (output_root / "session_outputs" / f"{batch_id}.json").relative_to(
                        REPO_ROOT
                    )
                ),
            }
        )
    if len(manifest_rows) != int(config["expected_batch_count"]):
        raise ValueError("Expected exactly 90 root batches")
    write_json_atomic(output_root / "batch_manifest.json", {"batches": manifest_rows})
    print(
        json.dumps(
            {
                "batch_count": len(manifest_rows),
                "generation_count": len(generations),
                "output_root": str(output_root),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
