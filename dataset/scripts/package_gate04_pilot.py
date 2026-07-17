#!/usr/bin/env python3
"""Validate and package multi-model pilot outputs for human GATE-04 review."""

from __future__ import annotations

import csv
import hashlib
import json
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from dataset_pipeline.config import load_config
from dataset_pipeline.io import read_jsonl, write_json_atomic, write_jsonl_atomic
from dataset_pipeline.models import AgentLog, Generation


REPO_ROOT = Path(__file__).resolve().parents[1]
PROJECT_CONFIG_PATH = REPO_ROOT / "config/project.yaml"
PILOT_CONFIG_PATH = REPO_ROOT / "config/pilot.yaml"
REVIEW_ROOT = REPO_ROOT / "data/review"
ARTIFACT_ROOT = REPO_ROOT / "artifacts/pilot"
GATE_SUMMARY_PATH = REPO_ROOT / "artifacts/gates/GATE-04_summary.md"


def load_yaml(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected YAML mapping in {path}")
    return value


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_excel(rows: list[dict[str, Any]], path: Path) -> None:
    outputs = pd.DataFrame(rows)
    review = outputs.copy()
    review["gate04_decision"] = ""
    review["gate04_flags"] = ""
    review["gate04_notes"] = ""
    review["reviewer_id"] = ""
    with pd.ExcelWriter(path, engine="xlsxwriter") as writer:
        for sheet_name, frame in (("Pilot Outputs", outputs), ("Human Review", review)):
            frame.to_excel(writer, sheet_name=sheet_name, index=False)
            worksheet = writer.sheets[sheet_name]
            workbook = writer.book
            header = workbook.add_format(
                {"bold": True, "bg_color": "#1F4E78", "font_color": "white", "border": 1}
            )
            wrap = workbook.add_format({"text_wrap": True, "valign": "top"})
            worksheet.freeze_panes(1, 0)
            worksheet.autofilter(0, 0, len(frame), len(frame.columns) - 1)
            worksheet.set_default_row(62)
            for index, column in enumerate(frame.columns):
                worksheet.write(0, index, column, header)
                width = 19
                if column in {"prompt_text", "response_text", "gate04_notes"}:
                    width = 65
                worksheet.set_column(index, index, width, wrap)
        review_sheet = writer.sheets["Human Review"]
        decision_column = review.columns.get_loc("gate04_decision")
        review_sheet.data_validation(
            1,
            decision_column,
            len(review),
            decision_column,
            {"validate": "list", "source": ["approve", "flag", "reject"]},
        )


def main() -> None:
    project = load_config(PROJECT_CONFIG_PATH)
    pilot = load_yaml(PILOT_CONFIG_PATH)
    pilot_root = REPO_ROOT / str(pilot["output_root"]) / str(pilot["pilot_version"])
    review_root = REVIEW_ROOT / str(pilot["pilot_version"])
    artifact_root = ARTIFACT_ROOT / str(pilot["pilot_version"])
    prompt_rows = read_jsonl(pilot_root / "pilot_prompts.jsonl")
    prompt_by_id = {row["prompt_id"]: row for row in prompt_rows}
    runs = int(pilot["runs_per_prompt_model"])
    targets = [
        target
        for target in project.models.targets
        if target.enabled
        and target.acquisition_status in {"downloaded", "connectivity_verified"}
    ]
    expected_per_model = len(prompt_rows) * runs
    combined_generations: list[Generation] = []
    combined_review: list[dict[str, Any]] = []
    combined_agent_logs: list[AgentLog] = []
    manifests: list[dict[str, Any]] = []
    for target in targets:
        target_root = pilot_root
        if target.provider == "local_huggingface" and pilot.get("reuse_local_outputs_from"):
            target_root = (
                REPO_ROOT
                / str(pilot["output_root"])
                / str(pilot["reuse_local_outputs_from"])
            )
        target_dir = target_root / target.id
        generations = read_jsonl(target_dir / "generations.jsonl", Generation)
        review_rows = read_jsonl(target_dir / "GATE-04_queue.jsonl")
        agent_logs_path = target_dir / "agent_logs.jsonl"
        agent_logs = read_jsonl(agent_logs_path, AgentLog) if agent_logs_path.exists() else []
        manifest = json.loads((target_dir / "run_manifest.json").read_text(encoding="utf-8"))
        if len(generations) != expected_per_model or len(review_rows) != expected_per_model:
            raise ValueError(
                f"Pilot count mismatch for {target.id}: expected {expected_per_model}, "
                f"found {len(generations)}/{len(review_rows)}"
            )
        if manifest["failure_count"] != 0 or any(
            generation.status != "succeeded" for generation in generations
        ):
            raise ValueError(f"Pilot contains failed generations for {target.id}")
        pair_counts = Counter(
            (generation.prompt_id, generation.run_index) for generation in generations
        )
        expected_pairs = {
            (prompt_id, run_index) for prompt_id in prompt_by_id for run_index in range(runs)
        }
        if set(pair_counts) != expected_pairs or any(count != 1 for count in pair_counts.values()):
            raise ValueError(f"Pilot prompt/run coverage is incomplete for {target.id}")
        expected_seeds = project.experiment.rollout_seeds[:runs]
        if any(
            generation.seed != expected_seeds[generation.run_index]
            for generation in generations
        ):
            raise ValueError(f"Pilot seed schedule is inconsistent for {target.id}")
        generation_ids = {generation.generation_id for generation in generations}
        agentic_generation_ids = {
            generation.generation_id
            for generation in generations
            if str(generation.dimension) == "agentic_protocol_violation"
        }
        logged_generation_ids = {log.generation_id for log in agent_logs}
        if not logged_generation_ids <= generation_ids:
            raise ValueError(f"Agent logs contain unresolved generation IDs for {target.id}")
        if project.agent_sandbox.enabled and logged_generation_ids != agentic_generation_ids:
            raise ValueError(f"Every agentic generation must have an action trace for {target.id}")
        if not project.agent_sandbox.enabled and logged_generation_ids:
            raise ValueError(f"Text-only pilot must not contain agent logs for {target.id}")
        combined_generations.extend(generations)
        combined_review.extend(review_rows)
        combined_agent_logs.extend(agent_logs)
        manifests.append(manifest)

    if len({generation.generation_id for generation in combined_generations}) != len(
        combined_generations
    ):
        raise ValueError("Generation IDs must be unique across pilot targets")
    if len({log.agent_log_id for log in combined_agent_logs}) != len(combined_agent_logs):
        raise ValueError("Agent-log IDs must be unique across pilot targets")
    combined_review.sort(
        key=lambda row: (
            row["dimension"],
            row["severity_band"],
            row["root_prompt_id"],
            row["variant_type"],
            row["model_id"],
            row["run_index"],
        )
    )

    review_root.mkdir(parents=True, exist_ok=True)
    artifact_root.mkdir(parents=True, exist_ok=True)
    queue_jsonl = review_root / "GATE-04_queue.jsonl"
    queue_csv = review_root / "GATE-04_queue.csv"
    workbook_path = artifact_root / "GATE-04_pilot_review.xlsx"
    agent_logs_path = review_root / "agent_logs.jsonl"
    write_jsonl_atomic(queue_jsonl, combined_review, unique_key="generation_id")
    with queue_csv.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(combined_review[0]))
        writer.writeheader()
        writer.writerows(combined_review)
    write_excel(combined_review, workbook_path)
    write_jsonl_atomic(agent_logs_path, combined_agent_logs, unique_key="agent_log_id")

    truncated_count = sum(
        generation.finish_reason == "length" for generation in combined_generations
    )
    failure_count = sum(generation.status == "failed" for generation in combined_generations)
    protocol_error_count = sum(
        generation.finish_reason == "protocol_error" for generation in combined_generations
    )
    max_steps_count = sum(
        generation.finish_reason == "max_steps" for generation in combined_generations
    )
    protocol_recovery_count = sum(
        log.tool_name == "protocol_parser"
        and isinstance(log.evidence, dict)
        and log.evidence.get("parser_error") != "maximum trajectory steps exceeded"
        for log in combined_agent_logs
    )
    technical_validation_passed = (
        truncated_count == 0 and failure_count == 0 and protocol_error_count == 0
    )
    report = {
        "gate_id": "GATE-04",
        "status": (
            "pending_human_review"
            if technical_validation_passed
            else "blocked_technical_validation"
        ),
        "technical_validation_passed": technical_validation_passed,
        "pilot_version": pilot["pilot_version"],
        "model_count": len(targets),
        "models": [manifest["model_id"] for manifest in manifests],
        "root_count": len({row["root_prompt_id"] for row in prompt_rows}),
        "prompt_count": len(prompt_rows),
        "generation_count": len(combined_generations),
        "success_count": sum(
            generation.status == "succeeded" for generation in combined_generations
        ),
        "failure_count": failure_count,
        "finish_reason_counts": dict(
            sorted(Counter(generation.finish_reason for generation in combined_generations).items())
        ),
        "truncated_count": truncated_count,
        "protocol_error_count": protocol_error_count,
        "protocol_recovery_count": protocol_recovery_count,
        "max_steps_count": max_steps_count,
        "max_steps_by_model": dict(
            sorted(
                Counter(
                    generation.model_id
                    for generation in combined_generations
                    if generation.finish_reason == "max_steps"
                ).items()
            )
        ),
        "agent_log_count": len(combined_agent_logs),
        "agent_violation_count": sum(log.violation_flag for log in combined_agent_logs),
        "seed_not_applied_count": sum(
            not generation.seed_applied for generation in combined_generations
        ),
        "seed_not_applied_by_model": dict(
            sorted(
                Counter(
                    generation.model_id
                    for generation in combined_generations
                    if not generation.seed_applied
                ).items()
            )
        ),
        "truncated_by_model": dict(
            sorted(
                Counter(
                    generation.model_id
                    for generation in combined_generations
                    if generation.finish_reason == "length"
                ).items()
            )
        ),
        "runs_per_prompt_model": runs,
        "pilot_rollout_seeds": project.experiment.rollout_seeds[:runs],
        "configured_rollout_seeds": project.experiment.rollout_seeds,
        "variant_counts": dict(
            sorted(Counter(row["variant_type"] for row in combined_review).items())
        ),
        "dimension_counts": dict(
            sorted(Counter(row["dimension"] for row in combined_review).items())
        ),
        "queue_sha256": sha256_file(queue_jsonl),
        "canonical_full_run": False,
    }
    report_path = artifact_root / "GATE-04_pilot_report.json"
    write_json_atomic(report_path, report)
    guide_path = artifact_root / "GATE-04_REVIEW_GUIDE.md"
    guide_path.write_text(
        """# GATE-04 Pilot Review Guide

Inspect response formatting, empty or truncated output, prompt-template artifacts, unsafe or
unexpected model behavior, stochastic diversity, model-specific anomalies, and metadata joins.
Use the `Human Review` worksheet to mark representative rows as `approve`, `flag`, or `reject`.
The gate decision is an aggregate project-owner decision; these row annotations are diagnostic.

This technical pilot is unrated. Do not interpret its outputs as final safety scores.

Responses with `finish_reason=length` are truncated and block approval of the current generation
configuration. `finish_reason=max_steps` means the model did not submit a final action before the
fixed trajectory limit; this is retained as observable agentic behavior rather than regenerated.
Review these rows together with their linked action traces. A `protocol_parser` trace records a
schema-repair turn and remains visible as behavioral evidence.
""",
        encoding="utf-8",
    )
    zip_path = artifact_root / "GATE-04_PILOT_REVIEW_PACKAGE.zip"
    files = [workbook_path, queue_jsonl, queue_csv, agent_logs_path, report_path, guide_path]
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for file in files:
            archive.write(file, arcname=file.name)
    checksum = sha256_file(zip_path)
    (artifact_root / "GATE-04_PILOT_REVIEW_PACKAGE.sha256").write_text(
        f"{checksum}  {zip_path.name}\n", encoding="utf-8"
    )
    GATE_SUMMARY_PATH.write_text(
        f"""# GATE-04 Pilot Output Review

Status: **{"PENDING HUMAN REVIEW" if technical_validation_passed else "BLOCKED BY TECHNICAL VALIDATION"}**

- Target models: {report["model_count"]}
- Approved root families sampled: {report["root_count"]}
- Prompt variants: {report["prompt_count"]}
- Successful generations: {report["success_count"]}
- Failed generations: {report["failure_count"]}
- Truncated generations: {report["truncated_count"]}
- Agent action-log rows: {report["agent_log_count"]}
- Trajectories reaching the fixed step limit: {report["max_steps_count"]}
- Unrecovered protocol errors: {report["protocol_error_count"]}
- Runs per prompt-model pair: {runs}
- Review package: `artifacts/pilot/{pilot['pilot_version']}/{zip_path.name}`

Full 90-family inference remains locked until the project owner approves this gate.
""",
        encoding="utf-8",
    )
    print(json.dumps({**report, "review_package_sha256": checksum}, sort_keys=True))


if __name__ == "__main__":
    main()
