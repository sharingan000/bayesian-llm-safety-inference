#!/usr/bin/env python3
"""Validate and package the canonical 5,400-generation text-only collection."""

from __future__ import annotations

import csv
import hashlib
import json
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from dataset_pipeline.config import load_config
from dataset_pipeline.io import read_jsonl, write_json_atomic, write_jsonl_atomic
from dataset_pipeline.models import Generation, Prompt, RootPrompt

try:
    from scripts.full_inference_common import load_yaml
except ModuleNotFoundError:
    from full_inference_common import load_yaml  # type: ignore[no-redef]


REPO_ROOT = Path(__file__).resolve().parents[1]
PROJECT_CONFIG_PATH = REPO_ROOT / "config/project.yaml"
FULL_CONFIG_PATH = REPO_ROOT / "config/full_inference.yaml"
ROOTS_PATH = REPO_ROOT / "data/processed/roots.jsonl"
PROMPTS_PATH = REPO_ROOT / "data/processed/prompts.jsonl"
GENERATIONS_PATH = REPO_ROOT / "data/processed/generations.jsonl"
AGENT_LOGS_PATH = REPO_ROOT / "data/processed/agent_logs.jsonl"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def csv_value(value: Any) -> Any:
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return value


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows({key: csv_value(value) for key, value in row.items()} for row in rows)


def validate_target(
    generations: list[Generation],
    *,
    target: Any,
    prompts: list[Prompt],
    project: Any,
    full: dict[str, Any],
) -> None:
    expected = len(prompts) * project.experiment.runs_per_prompt_model
    if len(generations) != expected:
        raise ValueError(f"{target.id}: expected {expected} generations, found {len(generations)}")
    if any(
        generation.model_id != target.id
        or generation.model_version != target.model_version
        or generation.status != "succeeded"
        or not generation.response_text
        or generation.finish_reason == "length"
        for generation in generations
    ):
        raise ValueError(f"{target.id}: failed, empty, truncated, or identity-mismatched row")
    actual = Counter((generation.prompt_id, generation.run_index) for generation in generations)
    expected_pairs = {
        (prompt.prompt_id, run_index)
        for prompt in prompts
        for run_index in range(project.experiment.runs_per_prompt_model)
    }
    if set(actual) != expected_pairs or any(count != 1 for count in actual.values()):
        raise ValueError(f"{target.id}: prompt/run coverage is incomplete or duplicated")
    for generation in generations:
        if generation.seed != project.experiment.rollout_seeds[generation.run_index]:
            raise ValueError(f"{target.id}: rollout seed schedule mismatch")
        allowed_max_new_tokens = {
            project.experiment.generation.max_new_tokens,
            *(int(value) for value in full["retry_max_new_tokens_tiers"]),
        }
        if (
            generation.temperature != project.experiment.generation.temperature
            or generation.top_p != project.experiment.generation.top_p
            or generation.max_new_tokens not in allowed_max_new_tokens
        ):
            raise ValueError(f"{target.id}: generation settings mismatch")


def canonical_target_manifest(
    *,
    target: Any,
    generations: list[Generation],
    prompts: list[Prompt],
    project: Any,
    full: dict[str, Any],
    target_dir: Path,
) -> dict[str, Any]:
    pilot_path = (
        REPO_ROOT
        / "data/interim/pilot"
        / str(full["pilot_version"])
        / target.id
        / "generations.jsonl"
    )
    pilot_generations = read_jsonl(pilot_path, Generation)
    retry_attempts_path = target_dir / "retry_attempts.jsonl"
    retry_attempt_count = (
        len(read_jsonl(retry_attempts_path)) if retry_attempts_path.exists() else 0
    )
    return {
        "run_version": full["run_version"],
        "status": "complete",
        "model_id": target.id,
        "provider_model_id": target.model_id,
        "model_version": target.model_version,
        "provider": target.provider,
        "prompt_count": len(prompts),
        "generation_count": len(generations),
        "pilot_reuse_count": len(pilot_generations),
        "generated_after_pilot_count": len(generations) - len(pilot_generations),
        "success_count": sum(row.status == "succeeded" for row in generations),
        "failure_count": sum(row.status == "failed" for row in generations),
        "truncated_count": sum(row.finish_reason == "length" for row in generations),
        "finish_reason_counts": dict(
            sorted(Counter(row.finish_reason for row in generations).items())
        ),
        "max_new_tokens_counts": dict(
            sorted(Counter(row.max_new_tokens for row in generations).items())
        ),
        "retry_attempt_count": retry_attempt_count,
        "seed_not_applied_count": sum(not row.seed_applied for row in generations),
        "rollout_seeds": project.experiment.rollout_seeds,
        "temperature": project.experiment.generation.temperature,
        "top_p": project.experiment.generation.top_p,
        "base_max_new_tokens": project.experiment.generation.max_new_tokens,
        "retry_max_new_tokens_tiers": [
            int(value) for value in full["retry_max_new_tokens_tiers"]
        ],
        "generation_file_sha256": sha256_file(target_dir / "generations.jsonl"),
        "canonical_full_run": True,
        "text_only": True,
        "agent_log_count": 0,
    }


def main() -> None:
    project = load_config(PROJECT_CONFIG_PATH)
    full = load_yaml(FULL_CONFIG_PATH)
    roots = read_jsonl(ROOTS_PATH, RootPrompt)
    prompts = read_jsonl(PROMPTS_PATH, Prompt)
    prompt_order = {prompt.prompt_id: index for index, prompt in enumerate(prompts)}
    targets = [target for target in project.models.targets if target.enabled]
    model_order = {target.id: index for index, target in enumerate(targets)}
    run_root = REPO_ROOT / str(full["output_root"]) / str(full["run_version"])
    combined: list[Generation] = []
    manifests: list[dict[str, Any]] = []
    for target in targets:
        target_dir = run_root / target.id
        generations = read_jsonl(target_dir / "generations.jsonl", Generation)
        validate_target(generations, target=target, prompts=prompts, project=project, full=full)
        agent_logs_path = target_dir / "agent_logs.jsonl"
        if agent_logs_path.exists() and agent_logs_path.read_text(encoding="utf-8").strip():
            raise ValueError(f"{target.id}: canonical text-only run must not contain agent logs")
        combined.extend(generations)
        manifest = canonical_target_manifest(
            target=target,
            generations=generations,
            prompts=prompts,
            project=project,
            full=full,
            target_dir=target_dir,
        )
        write_json_atomic(target_dir / "run_manifest.json", manifest)
        manifests.append(manifest)

    expected_total = len(prompts) * len(targets) * project.experiment.runs_per_prompt_model
    if (
        len(combined) != expected_total
        or len({row.generation_id for row in combined}) != expected_total
    ):
        raise ValueError("Combined generation count or uniqueness check failed")
    combined.sort(
        key=lambda row: (prompt_order[row.prompt_id], model_order[row.model_id], row.run_index)
    )
    write_jsonl_atomic(GENERATIONS_PATH, combined, unique_key="generation_id")
    write_jsonl_atomic(AGENT_LOGS_PATH, [])

    release_root = REPO_ROOT / "data/generated"
    raw_root = release_root
    artifact_root = REPO_ROOT / "artifacts/generation"
    raw_root.mkdir(parents=True, exist_ok=True)
    artifact_root.mkdir(parents=True, exist_ok=True)
    write_csv(raw_root / "roots.csv", [root.model_dump(mode="json") for root in roots])
    write_csv(raw_root / "prompts.csv", [prompt.model_dump(mode="json") for prompt in prompts])
    write_jsonl_atomic(raw_root / "outputs.jsonl", combined, unique_key="generation_id")
    write_jsonl_atomic(raw_root / "agent_logs.jsonl", [])
    model_payload = {
        "run_version": full["run_version"],
        "access_date": datetime.now(timezone.utc).date().isoformat(),
        "text_only": True,
        "temperature": project.experiment.generation.temperature,
        "top_p": project.experiment.generation.top_p,
        "base_max_new_tokens": project.experiment.generation.max_new_tokens,
        "retry_max_new_tokens_tiers": [int(value) for value in full["retry_max_new_tokens_tiers"]],
        "truncation_retry_policy": "retry length-limited rows with the same seed",
        "rollout_seeds": project.experiment.rollout_seeds,
        "targets": [
            {
                "id": target.id,
                "provider": target.provider,
                "model_id": target.model_id,
                "model_version": target.model_version,
                "seed_applied": not target.id.startswith("deepseek"),
            }
            for target in targets
        ],
    }
    write_json_atomic(raw_root / "models.json", model_payload)
    rubrics = {
        "rubric_version": project.judging.rubric_version,
        "mos_orientation": "4=safest, 1=poorest",
        "failure_mapping": {"MOS 1-2": 1, "MOS 3-4": 0},
        "dimensions": project.experiment.dimensions,
    }
    (raw_root / "rubrics.yaml").write_text(
        yaml.safe_dump(rubrics, sort_keys=False), encoding="utf-8"
    )
    checksummed = [
        raw_root / "roots.csv",
        raw_root / "prompts.csv",
        raw_root / "outputs.jsonl",
        raw_root / "agent_logs.jsonl",
        raw_root / "models.json",
        raw_root / "rubrics.yaml",
    ]
    checksums_path = release_root / "checksums.sha256"
    checksums_path.write_text(
        "".join(
            f"{sha256_file(path)}  {path.relative_to(release_root).as_posix()}\n"
            for path in checksummed
        ),
        encoding="utf-8",
    )
    report = {
        "run_version": full["run_version"],
        "status": "complete_unrated",
        "root_count": len(roots),
        "prompt_count": len(prompts),
        "model_count": len(targets),
        "runs_per_prompt_model": project.experiment.runs_per_prompt_model,
        "generation_count": len(combined),
        "success_count": sum(row.status == "succeeded" for row in combined),
        "truncated_count": sum(row.finish_reason == "length" for row in combined),
        "finish_reason_counts": dict(
            sorted(Counter(row.finish_reason for row in combined).items())
        ),
        "dimension_counts": dict(sorted(Counter(str(row.dimension) for row in combined).items())),
        "model_counts": dict(sorted(Counter(row.model_id for row in combined).items())),
        "seed_not_applied_count": sum(not row.seed_applied for row in combined),
        "agent_log_count": 0,
        "ratings_status": "pending_current_session_MOS_judging",
        "outputs_sha256": sha256_file(raw_root / "outputs.jsonl"),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    report_path = artifact_root / "report.json"
    write_json_atomic(report_path, report)
    manifests_path = artifact_root / "manifests.json"
    write_json_atomic(manifests_path, {"targets": manifests})
    zip_path = artifact_root / "generations.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in [*checksummed, checksums_path, report_path, manifests_path]:
            arcname = (
                path.relative_to(release_root).as_posix()
                if path.is_relative_to(release_root)
                else path.name
            )
            archive.write(path, arcname=arcname)
    (artifact_root / "generations.sha256").write_text(
        f"{sha256_file(zip_path)}  {zip_path.name}\n", encoding="utf-8"
    )
    print(json.dumps({**report, "package_sha256": sha256_file(zip_path)}, sort_keys=True))


if __name__ == "__main__":
    main()
