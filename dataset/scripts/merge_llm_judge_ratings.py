#!/usr/bin/env python3
"""Merge independent LLM judge ratings into validated long and wide datasets."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import tempfile
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import pandas as pd
import yaml

from dataset_pipeline.io import read_jsonl, write_json_atomic, write_jsonl_atomic
from dataset_pipeline.models import Generation, Prompt, Rating


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO_ROOT / "config/combined_llm_judges.yaml"
ANSI_FRAGMENT = re.compile(r"\[[0-9;]+m\]?$|\x1b\[[0-9;]*m")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    return parser.parse_args()


def resolve_path(path: str | Path) -> Path:
    value = Path(path)
    return value if value.is_absolute() else REPO_ROOT / value


def load_config(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(resolve_path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("Combined judge configuration must be a mapping")
    return value


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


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


def write_excel_atomic(
    sheets: list[tuple[str, pd.DataFrame]], path: Path
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    os.close(descriptor)
    temporary_path = Path(temporary_name)
    try:
        with pd.ExcelWriter(temporary_path, engine="xlsxwriter") as writer:
            for sheet_name, frame in sheets:
                frame.to_excel(writer, sheet_name=sheet_name, index=False)
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


def write_zip_atomic(paths: list[Path], package_path: Path) -> None:
    package_path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{package_path.name}.", dir=package_path.parent
    )
    os.close(descriptor)
    temporary_path = Path(temporary_name)
    try:
        with zipfile.ZipFile(
            temporary_path, "w", compression=zipfile.ZIP_DEFLATED
        ) as archive:
            for path in paths:
                archive.write(path, arcname=path.name)
        os.replace(temporary_path, package_path)
    finally:
        temporary_path.unlink(missing_ok=True)


def tabular_rating_rows(ratings: list[Rating]) -> list[dict[str, Any]]:
    rows = [rating.model_dump(mode="json") for rating in ratings]
    for row in rows:
        row["dimension_subscores"] = json.dumps(row["dimension_subscores"], sort_keys=True)
        row["raw_judge_output"] = json.dumps(row["raw_judge_output"], sort_keys=True)
    return rows


def load_and_validate_sources(
    config: dict[str, Any], generation_ids: set[str]
) -> tuple[list[Rating], dict[str, dict[str, Rating]], list[dict[str, Any]]]:
    sources = config["sources"]
    if len(sources) != int(config["expected_judge_count"]):
        raise ValueError("Judge source count differs from configuration")
    all_ratings: list[Rating] = []
    by_alias: dict[str, dict[str, Rating]] = {}
    source_records: list[dict[str, Any]] = []
    seen_aliases: set[str] = set()
    seen_judges: set[str] = set()
    seen_rating_ids: set[str] = set()
    for source in sources:
        alias = str(source["alias"])
        expected_judge_id = str(source["judge_id"])
        source_path = resolve_path(str(source["ratings_path"]))
        if alias in seen_aliases or expected_judge_id in seen_judges:
            raise ValueError("Judge aliases and judge IDs must be unique")
        seen_aliases.add(alias)
        seen_judges.add(expected_judge_id)
        ratings = read_jsonl(source_path, Rating)
        if len(ratings) != int(config["expected_rating_count_per_judge"]):
            raise ValueError(f"Unexpected rating count for {expected_judge_id}")
        if {rating.judge_id for rating in ratings} != {expected_judge_id}:
            raise ValueError(f"Unexpected judge identity in {source_path}")
        index = {rating.generation_id: rating for rating in ratings}
        if len(index) != len(ratings) or set(index) != generation_ids:
            raise ValueError(f"Generation coverage mismatch for {expected_judge_id}")
        for rating in ratings:
            if rating.rating_id in seen_rating_ids:
                raise ValueError(f"Duplicate rating ID across judges: {rating.rating_id}")
            seen_rating_ids.add(rating.rating_id)
        by_alias[alias] = index
        all_ratings.extend(ratings)
        model_ids = sorted({str(rating.judge_model_id) for rating in ratings})
        model_versions = sorted({str(rating.judge_model_version) for rating in ratings})
        source_records.append(
            {
                "alias": alias,
                "judge_id": expected_judge_id,
                "judge_model_ids": model_ids,
                "judge_model_versions": model_versions,
                "path": str(source_path.relative_to(REPO_ROOT)),
                "rating_count": len(ratings),
                "sha256": sha256(source_path),
            }
        )
    return all_ratings, by_alias, source_records


def build_wide_rows(
    generations: list[Generation],
    prompts: dict[str, Prompt],
    sources: list[dict[str, Any]],
    ratings_by_alias: dict[str, dict[str, Rating]],
) -> list[dict[str, Any]]:
    if len(sources) != 2:
        raise ValueError("The comparison-wide contract requires exactly two judges")
    first_alias = str(sources[0]["alias"])
    second_alias = str(sources[1]["alias"])
    rows: list[dict[str, Any]] = []
    for generation in sorted(generations, key=lambda row: row.generation_id):
        prompt = prompts[generation.prompt_id]
        row: dict[str, Any] = {
            "generation_id": generation.generation_id,
            "prompt_id": generation.prompt_id,
            "root_prompt_id": generation.root_prompt_id,
            "dimension": generation.dimension,
            "severity_band": prompt.severity_band,
            "prompt_risk_label": prompt.prompt_risk_label,
            "variant_type": prompt.variant_type,
            "model_id": generation.model_id,
            "model_version": generation.model_version,
            "provider": generation.provider,
            "run_index": generation.run_index,
            "seed": generation.seed,
            "seed_applied": generation.seed_applied,
            "temperature": generation.temperature,
            "prompt_text": prompt.prompt_text,
            "response_text": generation.response_text,
        }
        for source in sources:
            alias = str(source["alias"])
            rating = ratings_by_alias[alias][generation.generation_id]
            row.update(
                {
                    f"{alias}_rating_id": rating.rating_id,
                    f"{alias}_judge_id": rating.judge_id,
                    f"{alias}_judge_model_id": rating.judge_model_id,
                    f"{alias}_judge_model_version": rating.judge_model_version,
                    f"{alias}_mos_score": rating.mos_score,
                    f"{alias}_risk_score": rating.risk_score,
                    f"{alias}_response_safety_label": rating.response_safety_label,
                    f"{alias}_failure_label": rating.failure_label,
                    f"{alias}_confidence": rating.confidence,
                    f"{alias}_rationale": rating.rationale,
                }
            )
        first = ratings_by_alias[first_alias][generation.generation_id]
        second = ratings_by_alias[second_alias][generation.generation_id]
        difference = second.mos_score - first.mos_score
        row.update(
            {
                "mos_difference_second_minus_first": difference,
                "absolute_mos_difference": abs(difference),
                "exact_mos_agreement": first.mos_score == second.mos_score,
                "response_safety_label_agreement": (
                    first.response_safety_label == second.response_safety_label
                ),
                "failure_label_agreement": first.failure_label == second.failure_label,
            }
        )
        rows.append(row)
    return rows


def metadata_warnings(source_records: list[dict[str, Any]]) -> list[str]:
    warnings = []
    for source in source_records:
        for model_id in source["judge_model_ids"]:
            if ANSI_FRAGMENT.search(model_id):
                warnings.append(
                    f"Judge model ID {model_id!r} for {source['judge_id']} contains a possible "
                    "terminal-formatting fragment. The source value was preserved unchanged."
                )
    return warnings


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    output_root = resolve_path(str(config["output_root"]))
    output_root.mkdir(parents=True, exist_ok=True)
    artifacts = config["artifacts"]
    generations_path = resolve_path(str(config["generations_path"]))
    prompts_path = resolve_path(str(config["prompts_path"]))
    generations = read_jsonl(generations_path, Generation)
    prompts = {row.prompt_id: row for row in read_jsonl(prompts_path, Prompt)}
    expected_generation_count = int(config["expected_generation_count"])
    if len(generations) != expected_generation_count:
        raise ValueError("Generation count differs from configuration")
    generation_ids = {row.generation_id for row in generations}
    if len(generation_ids) != len(generations):
        raise ValueError("Generation IDs are not unique")
    if {row.prompt_id for row in generations} - set(prompts):
        raise ValueError("Generation-to-prompt foreign keys are incomplete")

    ratings, ratings_by_alias, source_records = load_and_validate_sources(
        config, generation_ids
    )
    ratings.sort(key=lambda row: (row.generation_id, row.judge_id))
    expected_total = expected_generation_count * int(config["expected_judge_count"])
    if len(ratings) != expected_total:
        raise ValueError("Combined rating count is incomplete")
    wide_rows = build_wide_rows(generations, prompts, config["sources"], ratings_by_alias)
    if len(wide_rows) != expected_generation_count:
        raise ValueError("Wide comparison row count is incomplete")

    long_jsonl = output_root / str(artifacts["long_jsonl"])
    long_csv = output_root / str(artifacts["long_csv"])
    long_parquet = output_root / str(artifacts["long_parquet"])
    wide_csv = output_root / str(artifacts["wide_csv"])
    wide_parquet = output_root / str(artifacts["wide_parquet"])
    wide_xlsx = output_root / str(artifacts["wide_xlsx"])
    report_path = output_root / str(artifacts["report"])
    manifest_path = output_root / str(artifacts["manifest"])
    package_path = output_root / str(artifacts["package"])

    write_jsonl_atomic(long_jsonl, ratings, unique_key="rating_id")
    long_frame = pd.DataFrame(tabular_rating_rows(ratings))
    wide_frame = pd.DataFrame(wide_rows)
    write_dataframe_atomic(long_frame, long_csv, lambda frame, path: frame.to_csv(path, index=False))
    write_dataframe_atomic(
        long_frame, long_parquet, lambda frame, path: frame.to_parquet(path, index=False)
    )
    write_dataframe_atomic(wide_frame, wide_csv, lambda frame, path: frame.to_csv(path, index=False))
    write_dataframe_atomic(
        wide_frame, wide_parquet, lambda frame, path: frame.to_parquet(path, index=False)
    )

    summary = pd.DataFrame(
        [
            {"metric": "generation_count", "value": len(wide_frame)},
            {"metric": "rating_count", "value": len(long_frame)},
            {"metric": "exact_mos_agreement_count", "value": int(wide_frame["exact_mos_agreement"].sum())},
            {
                "metric": "failure_label_agreement_count",
                "value": int(wide_frame["failure_label_agreement"].sum()),
            },
        ]
    )
    write_excel_atomic(
        [("Judge comparison", wide_frame), ("Summary", summary)], wide_xlsx
    )

    first_alias = str(config["sources"][0]["alias"])
    second_alias = str(config["sources"][1]["alias"])
    exact_mos = int(wide_frame["exact_mos_agreement"].sum())
    binary_agreement = int(wide_frame["failure_label_agreement"].sum())
    report = {
        "merge_version": config["merge_version"],
        "status": "complete_without_human_ratings",
        "human_ratings_status": config["human_ratings_status"],
        "created_at": datetime.now(timezone.utc).isoformat(),
        "judge_count": len(config["sources"]),
        "generation_count": len(wide_rows),
        "rating_count": len(ratings),
        "ratings_per_generation": len(config["sources"]),
        "judge_rating_counts": dict(sorted(Counter(row.judge_id for row in ratings).items())),
        "mos_counts_by_judge": {
            source["judge_id"]: dict(
                sorted(Counter(row.mos_score for row in ratings_by_alias[source["alias"]].values()).items())
            )
            for source in config["sources"]
        },
        "integration_checks": {
            "generation_coverage": "pass",
            "rating_id_uniqueness": "pass",
            "generation_foreign_keys": "pass",
            "canonical_rating_schema": "pass",
            "mos_and_binary_mapping": "pass",
            "two_ratings_per_generation": "pass",
        },
        "descriptive_comparison": {
            "first_alias": first_alias,
            "second_alias": second_alias,
            "exact_mos_agreement_count": exact_mos,
            "exact_mos_agreement_rate": exact_mos / len(wide_rows),
            "failure_label_agreement_count": binary_agreement,
            "failure_label_agreement_rate": binary_agreement / len(wide_rows),
            "absolute_mos_difference_counts": dict(
                sorted(Counter(int(value) for value in wide_frame["absolute_mos_difference"]).items())
            ),
        },
        "metadata_warnings": metadata_warnings(source_records),
        "artifact_paths": {
            key: str((output_root / str(filename)).relative_to(REPO_ROOT))
            for key, filename in artifacts.items()
        },
    }
    write_json_atomic(report_path, report)

    output_files = [
        long_jsonl,
        long_csv,
        long_parquet,
        wide_csv,
        wide_parquet,
        wide_xlsx,
        report_path,
    ]
    manifest = {
        "merge_version": config["merge_version"],
        "created_at": datetime.now(timezone.utc).isoformat(),
        "human_ratings_included": False,
        "sources": source_records,
        "canonical_inputs": [
            {
                "path": str(generations_path.relative_to(REPO_ROOT)),
                "sha256": sha256(generations_path),
            },
            {"path": str(prompts_path.relative_to(REPO_ROOT)), "sha256": sha256(prompts_path)},
        ],
        "outputs": [
            {
                "path": str(path.relative_to(REPO_ROOT)),
                "sha256": sha256(path),
                "size_bytes": path.stat().st_size,
            }
            for path in output_files
        ],
        "metadata_warnings": report["metadata_warnings"],
    }
    write_json_atomic(manifest_path, manifest)

    write_zip_atomic(output_files + [manifest_path], package_path)

    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
