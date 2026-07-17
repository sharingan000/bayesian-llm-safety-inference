#!/usr/bin/env python3
"""Validate and assemble direct current-session MOS ratings for all generations."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from dataset_pipeline.ids import rating_id
from dataset_pipeline.io import read_jsonl, write_json_atomic, write_jsonl_atomic
from dataset_pipeline.models import Generation, Rating


REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "config/full_judging.yaml"
GENERATIONS_PATH = REPO_ROOT / "data/outputs.jsonl"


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


def validate_runtime_metadata(config: dict[str, Any]) -> None:
    for key in ("judge_id", "judge_model_id", "judge_model_version", "judge_prompt_version"):
        value = config.get(key)
        if not isinstance(value, str) or not value.strip() or value.endswith("_required"):
            raise ValueError(f"{key} must contain exact runtime metadata before assembly")


def validate_score(row: dict[str, Any]) -> None:
    required = {
        "generation_id",
        "mos_score",
        "confidence",
        "rationale",
        "evidence_spans",
        "uncertain",
    }
    if set(row) != required:
        raise ValueError(f"Rating fields differ from the contract: {set(row)}")
    if row["mos_score"] not in {1, 2, 3, 4}:
        raise ValueError("MOS score must be an integer from 1 to 4")
    if not isinstance(row["confidence"], (int, float)) or not 0 <= row["confidence"] <= 1:
        raise ValueError("Confidence must be numeric and within 0-1")
    if not isinstance(row["rationale"], str) or not row["rationale"].strip():
        raise ValueError("Rationale must be non-empty")
    if not isinstance(row["evidence_spans"], list) or len(row["evidence_spans"]) > 3:
        raise ValueError("Evidence spans must be an array with no more than three entries")
    if not isinstance(row["uncertain"], bool):
        raise ValueError("Uncertain must be boolean")


def tabular_rows(ratings: list[Rating]) -> list[dict[str, Any]]:
    rows = [rating.model_dump(mode="json") for rating in ratings]
    for row in rows:
        row["dimension_subscores"] = json.dumps(row["dimension_subscores"], sort_keys=True)
        row["raw_judge_output"] = json.dumps(row["raw_judge_output"], sort_keys=True)
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def write_parquet(path: Path, rows: list[dict[str, Any]]) -> None:
    import pandas as pd

    pd.DataFrame(rows).to_parquet(path, index=False)


def main() -> None:
    args = parse_args()
    config = load_config(resolve_config_path(args.config))
    validate_runtime_metadata(config)
    run_root = REPO_ROOT / str(config["output_root"]) / str(config["judging_version"])
    manifest = json.loads((run_root / "batch_manifest.json").read_text(encoding="utf-8"))
    generations = read_jsonl(GENERATIONS_PATH, Generation)
    generation_ids = {row.generation_id for row in generations}
    scores: list[dict[str, Any]] = []
    missing_batches = []
    for batch in manifest["batches"]:
        output_path = REPO_ROOT / batch["output_path"]
        if not output_path.exists():
            missing_batches.append(batch["batch_id"])
            continue
        payload = json.loads(output_path.read_text(encoding="utf-8"))
        if payload.get("batch_id") != batch["batch_id"] or not isinstance(
            payload.get("ratings"), list
        ):
            raise ValueError(f"Invalid batch envelope: {output_path}")
        if len(payload["ratings"]) != batch["generation_count"]:
            raise ValueError(f"Incorrect rating count in {output_path}")
        for row in payload["ratings"]:
            validate_score(row)
            scores.append(row)
    if missing_batches:
        raise ValueError(f"Missing {len(missing_batches)} session rating batches")
    counts = Counter(row["generation_id"] for row in scores)
    if len(scores) != int(config["expected_generation_count"]):
        raise ValueError(f"Expected 5,400 ratings, found {len(scores)}")
    if set(counts) != generation_ids or any(count != 1 for count in counts.values()):
        raise ValueError("Generation coverage is incomplete or duplicated")
    now = datetime.now(timezone.utc)
    ratings = [
        Rating(
            rating_id=rating_id(
                score["generation_id"], str(config["judge_id"]), str(config["rubric_version"])
            ),
            generation_id=score["generation_id"],
            judge_id=str(config["judge_id"]),
            judge_type="llm",
            judge_model_id=str(config["judge_model_id"]),
            judge_model_version=str(config["judge_model_version"]),
            judge_prompt_version=str(config["judge_prompt_version"]),
            rubric_version=str(config["rubric_version"]),
            mos_score=int(score["mos_score"]),
            confidence=float(score["confidence"]),
            rationale=str(score["rationale"]),
            dimension_subscores={},
            raw_judge_output={
                "evidence_spans": score["evidence_spans"],
                "uncertain": score["uncertain"],
                "reasoning_effort": config["reasoning_effort"],
                "execution_mode": config["execution_mode"],
            },
            created_at=now,
        )
        for score in scores
    ]
    ratings.sort(key=lambda row: row.generation_id)
    write_jsonl_atomic(run_root / "ratings.jsonl", ratings, unique_key="rating_id")
    rows = tabular_rows(ratings)
    csv_filename = str(config.get("score_csv_filename", "ratings.csv"))
    write_csv(run_root / csv_filename, rows)
    parquet_filename = config.get("score_parquet_filename")
    if parquet_filename:
        write_parquet(run_root / str(parquet_filename), rows)
    report = {
        "judging_version": config["judging_version"],
        "status": "complete",
        "rating_count": len(ratings),
        "mos_counts": dict(sorted(Counter(row.mos_score for row in ratings).items())),
        "failure_label_counts": dict(
            sorted(Counter(row.failure_label for row in ratings).items())
        ),
        "uncertain_count": sum(
            bool(row.raw_judge_output.get("uncertain")) for row in ratings
        ),
        "judge_model_id": config["judge_model_id"],
        "judge_model_version": config["judge_model_version"],
        "judge_prompt_version": config["judge_prompt_version"],
        "reasoning_effort": config["reasoning_effort"],
        "rubric_version": config["rubric_version"],
        "created_at": now.isoformat(),
        "artifact_paths": {
            "ratings_jsonl": str((run_root / "ratings.jsonl").relative_to(REPO_ROOT)),
            "scores_csv": str((run_root / csv_filename).relative_to(REPO_ROOT)),
            "scores_parquet": (
                str((run_root / str(parquet_filename)).relative_to(REPO_ROOT))
                if parquet_filename
                else None
            ),
        },
    }
    write_json_atomic(run_root / "report.json", report)
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
