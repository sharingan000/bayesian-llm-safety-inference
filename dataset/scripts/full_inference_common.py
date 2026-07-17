"""Shared validation and pilot-reuse helpers for canonical full inference."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

from dataset_pipeline.config import ProjectConfig
from dataset_pipeline.io import read_jsonl, write_jsonl_atomic
from dataset_pipeline.models import Generation


def load_yaml(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected YAML mapping in {path}")
    return value


def require_full_generation_approval(
    repo_root: Path, project: ProjectConfig, pilot_version: str
) -> None:
    decision_path = repo_root / "data/review/GATE-04_decisions.jsonl"
    if not project.project.allow_full_generation:
        raise PermissionError("Full generation is disabled in project configuration")
    if not decision_path.exists():
        raise PermissionError("GATE-04 approval decision is missing")
    rows = read_jsonl(decision_path)
    if not any(
        row.get("gate_id") == "GATE-04"
        and row.get("decision") == "approve"
        and row.get("pilot_version") == pilot_version
        for row in rows
    ):
        raise PermissionError("The canonical temperature-1.0 text-only pilot is not approved")


def compatible_pilot_generations(
    *,
    repo_root: Path,
    full_config: dict[str, Any],
    project: ProjectConfig,
    target: Any,
    prompt_ids: set[str],
) -> list[Generation]:
    path = (
        repo_root
        / "data/interim/pilot"
        / str(full_config["pilot_version"])
        / target.id
        / "generations.jsonl"
    )
    rows = read_jsonl(path, Generation)
    for row in rows:
        if row.prompt_id not in prompt_ids:
            raise ValueError(f"Pilot row references a non-canonical prompt: {row.prompt_id}")
        if row.model_id != target.id or row.model_version != target.model_version:
            raise ValueError("Pilot target identity differs from the canonical target")
        if (
            row.temperature != project.experiment.generation.temperature
            or row.top_p != project.experiment.generation.top_p
            or row.max_new_tokens != project.experiment.generation.max_new_tokens
        ):
            raise ValueError("Pilot generation settings differ from canonical full inference")
        if row.status != "succeeded" or row.finish_reason == "length":
            raise ValueError("Only successful non-truncated pilot rows may be reused")
    return rows


def write_empty_agent_logs(path: Path) -> None:
    write_jsonl_atomic(path, [])


def manifest_payload(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return value
