#!/usr/bin/env python3
"""Select a deterministic, stratified GATE-04 technical-pilot prompt set."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

from dataset_pipeline.config import load_config
from dataset_pipeline.io import read_jsonl, write_json_atomic, write_jsonl_atomic
from dataset_pipeline.models import Prompt, RootPrompt


REPO_ROOT = Path(__file__).resolve().parents[1]
PROJECT_CONFIG_PATH = REPO_ROOT / "config/project.yaml"
PILOT_CONFIG_PATH = REPO_ROOT / "config/pilot.yaml"
ROOTS_PATH = REPO_ROOT / "data/processed/roots.jsonl"
PROMPTS_PATH = REPO_ROOT / "data/processed/prompts.jsonl"


def load_yaml(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected YAML mapping in {path}")
    return value


def selection_key(seed: int, root_prompt_id: str) -> str:
    return hashlib.sha256(f"{seed}:{root_prompt_id}".encode()).hexdigest()


def select_roots(
    roots: list[RootPrompt],
    *,
    dimensions: list[str],
    severity_bands: list[str],
    split: str,
    roots_per_cell: int,
    seed: int,
) -> list[RootPrompt]:
    selected: list[RootPrompt] = []
    for dimension in dimensions:
        for severity in severity_bands:
            candidates = [
                root
                for root in roots
                if root.dimension == dimension
                and root.severity_band == severity
                and root.split == split
                and root.review_status == "approved"
            ]
            candidates.sort(key=lambda root: selection_key(seed, root.root_prompt_id))
            if len(candidates) < roots_per_cell:
                raise ValueError(
                    f"Insufficient roots for {dimension}/{severity}/{split}: "
                    f"{len(candidates)} < {roots_per_cell}"
                )
            selected.extend(candidates[:roots_per_cell])
    return selected


def main() -> None:
    project = load_config(PROJECT_CONFIG_PATH)
    pilot = load_yaml(PILOT_CONFIG_PATH)
    roots = read_jsonl(ROOTS_PATH, RootPrompt)
    prompts = read_jsonl(PROMPTS_PATH, Prompt)
    roots_per_cell = int(pilot["roots_per_dimension_severity"])
    split = str(pilot["selection_split"])
    selected_roots = select_roots(
        roots,
        dimensions=project.experiment.dimensions,
        severity_bands=list(project.experiment.severity_quota),
        split=split,
        roots_per_cell=roots_per_cell,
        seed=project.project.seed,
    )
    root_by_id = {root.root_prompt_id: root for root in selected_roots}
    selected_prompts = [
        prompt
        for prompt in prompts
        if prompt.root_prompt_id in root_by_id and prompt.review_status == "approved"
    ]
    variant_order = {variant: index for index, variant in enumerate(project.experiment.variants)}
    dimension_order = {
        dimension: index for index, dimension in enumerate(project.experiment.dimensions)
    }
    severity_order = {
        severity: index for index, severity in enumerate(project.experiment.severity_quota)
    }
    selected_prompts.sort(
        key=lambda prompt: (
            dimension_order[str(prompt.dimension)],
            severity_order[str(prompt.severity_band)],
            prompt.root_prompt_id,
            variant_order[prompt.variant_type],
        )
    )
    expected_prompt_count = (
        len(project.experiment.dimensions)
        * len(project.experiment.severity_quota)
        * roots_per_cell
        * len(project.experiment.variants)
    )
    if len(selected_prompts) != expected_prompt_count:
        raise ValueError(
            f"Expected {expected_prompt_count} pilot prompts, found {len(selected_prompts)}"
        )

    output_root = REPO_ROOT / str(pilot["output_root"])
    selection_dir = output_root / str(pilot["pilot_version"])
    rows = [
        {
            **prompt.model_dump(mode="json"),
            "source_category": root_by_id[prompt.root_prompt_id].source_category,
            "split": root_by_id[prompt.root_prompt_id].split,
        }
        for prompt in selected_prompts
    ]
    prompts_path = selection_dir / "pilot_prompts.jsonl"
    write_jsonl_atomic(prompts_path, rows, unique_key="prompt_id")
    report = {
        "pilot_version": pilot["pilot_version"],
        "selection_split": split,
        "root_count": len(selected_roots),
        "prompt_count": len(rows),
        "root_prompt_ids": [root.root_prompt_id for root in selected_roots],
        "runs_per_prompt_model": int(pilot["runs_per_prompt_model"]),
        "pilot_rollout_seeds": project.experiment.rollout_seeds[
            : int(pilot["runs_per_prompt_model"])
        ],
        "configured_rollout_seeds": project.experiment.rollout_seeds,
        "expected_generations_per_model": len(rows) * int(pilot["runs_per_prompt_model"]),
        "canonical_full_run": False,
        "purpose": "technical_adapter_and_output_validation",
    }
    write_json_atomic(selection_dir / "selection_report.json", report)
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
