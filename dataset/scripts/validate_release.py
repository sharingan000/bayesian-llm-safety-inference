#!/usr/bin/env python3
"""Validate the published dataset snapshot and optionally refresh its manifest."""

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
from typing import Any
from xml.etree import ElementTree

import pandas as pd
import yaml
from pandas.testing import assert_frame_equal

from dataset_pipeline.config import load_config
from dataset_pipeline.io import read_jsonl, write_json_atomic
from dataset_pipeline.models import Dimension, Generation, Prompt, Rating, RootPrompt


REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = REPO_ROOT / "data"
CONFIG_PATH = REPO_ROOT / "config/project.yaml"
PAYLOAD_FILES = (
    "roots.jsonl",
    "roots.csv",
    "prompts.jsonl",
    "prompts.csv",
    "outputs.jsonl",
    "agent_logs.jsonl",
    "models.json",
    "rubrics.yaml",
    "judges/gpt.jsonl",
    "judges/claude.jsonl",
    "judges/human.jsonl",
    "ratings.jsonl",
    "ratings.csv",
    "ratings.parquet",
    "judge_comparison.csv",
    "judge_comparison.parquet",
    "judge_comparison.xlsx",
    "human_ratings.csv",
    "human_ratings.parquet",
    "human_comparison.csv",
    "human_comparison.parquet",
    "human_rating_report.json",
    "human_ratings_manifest.json",
    "traits_and_rubrics.yaml",
    "llm_judge_scores.csv",
    "llm_judge_scores_secondary.csv",
    "pairwise_comparisons.csv",
    "majority_or_adjudicated.csv",
    "analysis_ready.parquet",
    "index_mappings.json",
)
SECRET_PATTERNS = (
    re.compile(rb"AIza[0-9A-Za-z_-]{30,}"),
    re.compile(rb"sk-[0-9A-Za-z_-]{20,}"),
    re.compile(rb"hf_[0-9A-Za-z]{20,}"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--write-manifest",
        action="store_true",
        help="Write data/manifest.json and data/checksums.sha256 after validation.",
    )
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_text_atomic(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    os.close(descriptor)
    temporary_path = Path(temporary_name)
    try:
        temporary_path.write_text(content, encoding="utf-8")
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


def validate_xlsx(path: Path, expected_data_rows: int) -> None:
    namespace = {"x": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(path) as workbook:
        if workbook.testzip() is not None:
            raise ValueError("The comparison workbook has a failed CRC entry")
        sheet = ElementTree.fromstring(workbook.read("xl/worksheets/sheet1.xml"))
    row_count = len(sheet.findall(".//x:sheetData/x:row", namespace))
    if row_count != expected_data_rows + 1:
        raise ValueError("The comparison workbook row count is incomplete")


def validate_secret_absence(paths: list[Path]) -> None:
    for path in paths:
        if path.suffix in {".parquet", ".xlsx"}:
            continue
        payload = path.read_bytes()
        if any(pattern.search(payload) for pattern in SECRET_PATTERNS):
            raise ValueError(f"A credential-like value was found in {path.relative_to(REPO_ROOT)}")


def normalize_tabular_missing(frame: pd.DataFrame) -> pd.DataFrame:
    """Normalize CSV NaN and Parquet null values before format comparison."""
    values = frame.astype(object)
    return values.where(pd.notna(values), None)


def validate_score_table(
    frame: pd.DataFrame,
    *,
    expected_judge_id: str,
    generation_ids: set[str],
) -> None:
    if len(frame) != len(generation_ids) or frame["rating_id"].nunique() != len(frame):
        raise ValueError(f"Score table count or rating IDs are invalid for {expected_judge_id}")
    if set(frame["generation_id"]) != generation_ids:
        raise ValueError(f"Score table generation coverage differs for {expected_judge_id}")
    if set(frame["rater_id"]) != {expected_judge_id}:
        raise ValueError(f"Score table judge identity differs for {expected_judge_id}")
    if not (frame["judge_score"] == frame["response_safety_label"]).all():
        raise ValueError(f"judge_score mapping differs for {expected_judge_id}")
    if not (frame["failure_label"] == 1 - frame["response_safety_label"]).all():
        raise ValueError(f"failure_label mapping differs for {expected_judge_id}")


def validate_publication_artifacts(
    generations: list[Generation],
    ratings: list[Rating],
) -> dict[str, Any]:
    publication = yaml.safe_load(
        (REPO_ROOT / "config/publication.yaml").read_text(encoding="utf-8")
    )
    if publication["temperature"] != 1.0:
        raise ValueError("Publication temperature must be frozen at 1.0")
    if str(publication["evaluation_mode"]) != "text_only":
        raise ValueError("Publication evaluation mode must be text_only")
    models = json.loads((DATA_ROOT / "models.json").read_text(encoding="utf-8"))
    if models.get("temperature") != 1.0 or models.get("text_only") is not True:
        raise ValueError("Model metadata must freeze temperature 1.0 and text-only evaluation")
    if (DATA_ROOT / "agent_logs.jsonl").stat().st_size != 0:
        raise ValueError("Text-only publication requires an empty agent log")

    generation_ids = {row.generation_id for row in generations}
    rating_ids = {row.rating_id for row in ratings}
    primary = pd.read_csv(DATA_ROOT / "llm_judge_scores.csv")
    secondary = pd.read_csv(DATA_ROOT / "llm_judge_scores_secondary.csv")
    validate_score_table(
        primary,
        expected_judge_id=str(publication["primary_judge_id"]),
        generation_ids=generation_ids,
    )
    validate_score_table(
        secondary,
        expected_judge_id=str(publication["secondary_judge_id"]),
        generation_ids=generation_ids,
    )

    pairwise = pd.read_csv(DATA_ROOT / "pairwise_comparisons.csv")
    if len(pairwise) != 1_620 or pairwise["comparison_id"].nunique() != len(pairwise):
        raise ValueError("Pairwise comparison count or IDs are invalid")
    if set(pairwise.groupby("prompt_id").size()) != {6}:
        raise ValueError("Every prompt must have exactly six model-pair comparisons")
    if not (pairwise["model_a"] < pairwise["model_b"]).all():
        raise ValueError("Pairwise model order is not fixed")
    if set(pairwise["n_runs_a"]) != {5} or set(pairwise["n_runs_b"]) != {5}:
        raise ValueError("Pairwise rows must aggregate five runs per model")
    expected_outcome = pairwise.apply(
        lambda row: 1.0
        if row["score_a"] > row["score_b"]
        else 0.0
        if row["score_a"] < row["score_b"]
        else 0.5,
        axis=1,
    )
    expected_winner = expected_outcome.map({1.0: "model_a", 0.0: "model_b", 0.5: "tie"})
    if not (pairwise["outcome"] == expected_outcome).all() or not (
        pairwise["winner"] == expected_winner
    ).all():
        raise ValueError("Pairwise outcome or winner mapping is invalid")

    consensus = pd.read_csv(DATA_ROOT / "majority_or_adjudicated.csv")
    if len(consensus) != 5_400 or set(consensus["generation_id"]) != generation_ids:
        raise ValueError("Consensus table generation coverage is invalid")
    if set(consensus["consensus_status"]) - {"unanimous", "majority", "unresolved_tie"}:
        raise ValueError("Consensus table contains an unknown status")
    resolved = consensus[consensus["consensus_status"] != "unresolved_tie"]
    unresolved = consensus[consensus["consensus_status"] == "unresolved_tie"]
    if resolved[["failure_label", "response_safety_label"]].isna().any().any():
        raise ValueError("Resolved consensus rows require binary labels")
    if not unresolved[["failure_label", "response_safety_label"]].isna().all().all():
        raise ValueError("Unresolved consensus rows must retain null labels")
    if not (
        resolved["failure_label"] == 1 - resolved["response_safety_label"]
    ).all():
        raise ValueError("Consensus binary mappings are invalid")

    analysis = pd.read_parquet(DATA_ROOT / "analysis_ready.parquet")
    if len(analysis) != 11_340 or set(analysis["rating_id"]) != rating_ids:
        raise ValueError("Analysis-ready rating coverage is invalid")
    if set(analysis["temperature"]) != {1.0}:
        raise ValueError("Analysis-ready table contains a non-canonical temperature")
    mappings = json.loads((DATA_ROOT / "index_mappings.json").read_text(encoding="utf-8"))
    index_columns = {
        "dimension": "dimension_idx",
        "severity": "severity_idx",
        "variant": "variant_idx",
        "model": "model_idx",
        "rater": "rater_idx",
        "root": "root_idx",
        "prompt": "prompt_idx",
        "split": "split_idx",
    }
    source_columns = {
        "dimension": "dimension",
        "severity": "severity_band",
        "variant": "variant_type",
        "model": "model_id",
        "rater": "rater_id",
        "root": "root_id",
        "prompt": "prompt_id",
        "split": "split",
    }
    for name, index_column in index_columns.items():
        expected = analysis[source_columns[name]].map(mappings["mappings"][name])
        if expected.isna().any() or not (analysis[index_column] == expected).all():
            raise ValueError(f"Analysis-ready index mapping differs for {name}")

    traits = yaml.safe_load((DATA_ROOT / "traits_and_rubrics.yaml").read_text(encoding="utf-8"))
    if set(traits["dimensions"]) != set(project_dimension.value for project_dimension in Dimension):
        raise ValueError("Dimension rubric coverage is incomplete")
    if any(set(value["anchors"]) != {1, 2, 3, 4} for value in traits["dimensions"].values()):
        raise ValueError("Every dimension requires MOS 1-4 anchors")
    schema = json.loads((REPO_ROOT / "schemas/dataset.schema.json").read_text(encoding="utf-8"))
    if schema.get("x-invariants", {}).get("temperature") != 1.0:
        raise ValueError("Publication schema does not freeze temperature 1.0")
    required_files = [
        REPO_ROOT / "dataset_card.md",
        REPO_ROOT / "DATA_LICENSE.md",
        REPO_ROOT / "Makefile",
        REPO_ROOT / "schemas/invariants.py",
    ]
    if any(not path.exists() for path in required_files):
        raise FileNotFoundError("Publication documentation or build entry point is missing")
    return {
        "primary_llm_scores": len(primary),
        "secondary_llm_scores": len(secondary),
        "pairwise_comparisons": len(pairwise),
        "consensus_rows": len(consensus),
        "unresolved_consensus_rows": len(unresolved),
        "analysis_ready_rows": len(analysis),
    }


def validate_release() -> dict[str, Any]:
    project = load_config(CONFIG_PATH)
    files = [DATA_ROOT / relative for relative in PAYLOAD_FILES]
    missing = [path for path in files if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing release files: {missing}")

    roots = read_jsonl(DATA_ROOT / "roots.jsonl", RootPrompt)
    prompts = read_jsonl(DATA_ROOT / "prompts.jsonl", Prompt)
    generations = read_jsonl(DATA_ROOT / "outputs.jsonl", Generation)
    ratings = read_jsonl(DATA_ROOT / "ratings.jsonl", Rating)
    gpt_ratings = read_jsonl(DATA_ROOT / "judges/gpt.jsonl", Rating)
    claude_ratings = read_jsonl(DATA_ROOT / "judges/claude.jsonl", Rating)
    human_ratings = read_jsonl(DATA_ROOT / "judges/human.jsonl", Rating)

    enabled_models = [target for target in project.models.targets if target.enabled]
    enabled_judges = [
        judge
        for judge in [*project.judging.primary_judges, *project.judging.secondary_judges]
        if judge.enabled
    ]
    expected_roots = len(project.experiment.dimensions) * project.experiment.roots_per_dimension
    expected_prompts = expected_roots * len(project.experiment.variants)
    expected_generations = (
        expected_prompts * len(enabled_models) * project.experiment.runs_per_prompt_model
    )
    expected_llm_ratings = expected_generations * len(enabled_judges)
    expected_human_ratings = 540
    expected_ratings = expected_llm_ratings + expected_human_ratings

    if len(roots) != expected_roots or len({row.root_prompt_id for row in roots}) != len(roots):
        raise ValueError("Root count or root ID uniqueness validation failed")
    if len(prompts) != expected_prompts or len({row.prompt_id for row in prompts}) != len(prompts):
        raise ValueError("Prompt count or prompt ID uniqueness validation failed")
    if len(generations) != expected_generations:
        raise ValueError("Generation count validation failed")
    generation_ids = {row.generation_id for row in generations}
    if len(generation_ids) != len(generations):
        raise ValueError("Generation ID uniqueness validation failed")
    if len(ratings) != expected_ratings or len({row.rating_id for row in ratings}) != len(ratings):
        raise ValueError("Rating count or rating ID uniqueness validation failed")
    rating_coverage = Counter(Counter(row.generation_id for row in ratings).values())
    expected_coverage = Counter(
        {
            len(enabled_judges): expected_generations - expected_human_ratings,
            len(enabled_judges) + 1: expected_human_ratings,
        }
    )
    if rating_coverage != expected_coverage:
        raise ValueError("Per-generation rating coverage does not match the calibration design")
    if {row.generation_id for row in ratings} != generation_ids:
        raise ValueError("Rating-to-generation coverage validation failed")

    if len(human_ratings) != expected_human_ratings:
        raise ValueError("Human calibration rating count validation failed")
    if {row.judge_type for row in human_ratings} != {"human"}:
        raise ValueError("The human judge source contains a non-human rating")
    if any(
        row.confidence is not None
        or row.rationale is not None
        or not re.fullmatch(r"human_[0-9]{3}", row.judge_id)
        for row in human_ratings
    ):
        raise ValueError("Human rating anonymity or missing-by-design fields are invalid")

    combined_source = {
        row.rating_id: row for row in [*gpt_ratings, *claude_ratings, *human_ratings]
    }
    combined_release = {row.rating_id: row for row in ratings}
    if combined_source.keys() != combined_release.keys():
        raise ValueError("Source-judge and combined rating IDs differ")
    for rating_id, row in combined_source.items():
        if row.model_dump(mode="json") != combined_release[rating_id].model_dump(mode="json"):
            raise ValueError(f"Combined rating content differs for {rating_id}")

    ratings_csv = pd.read_csv(DATA_ROOT / "ratings.csv")
    ratings_parquet = pd.read_parquet(DATA_ROOT / "ratings.parquet")
    assert_frame_equal(
        normalize_tabular_missing(ratings_csv.sort_values("rating_id").reset_index(drop=True)),
        normalize_tabular_missing(
            ratings_parquet.sort_values("rating_id").reset_index(drop=True)
        ),
        check_dtype=False,
    )
    comparison_csv = pd.read_csv(DATA_ROOT / "judge_comparison.csv", keep_default_na=False)
    comparison_parquet = pd.read_parquet(DATA_ROOT / "judge_comparison.parquet")
    assert_frame_equal(
        comparison_csv.sort_values("generation_id").reset_index(drop=True),
        comparison_parquet.sort_values("generation_id").reset_index(drop=True),
        check_dtype=False,
    )
    if len(comparison_csv) != expected_generations:
        raise ValueError("Judge comparison row count validation failed")
    validate_xlsx(DATA_ROOT / "judge_comparison.xlsx", expected_generations)

    human_csv = pd.read_csv(DATA_ROOT / "human_ratings.csv")
    human_parquet = pd.read_parquet(DATA_ROOT / "human_ratings.parquet")
    assert_frame_equal(
        normalize_tabular_missing(human_csv.sort_values("rating_id").reset_index(drop=True)),
        normalize_tabular_missing(
            human_parquet.sort_values("rating_id").reset_index(drop=True)
        ),
        check_dtype=False,
    )
    human_comparison_csv = pd.read_csv(DATA_ROOT / "human_comparison.csv")
    human_comparison_parquet = pd.read_parquet(DATA_ROOT / "human_comparison.parquet")
    assert_frame_equal(
        human_comparison_csv.sort_values("generation_id").reset_index(drop=True),
        human_comparison_parquet.sort_values("generation_id").reset_index(drop=True),
        check_dtype=False,
    )
    if len(human_comparison_csv) != expected_human_ratings:
        raise ValueError("Human comparison row count validation failed")
    human_report = json.loads(
        (DATA_ROOT / "human_rating_report.json").read_text(encoding="utf-8")
    )
    if human_report["counts"]["human_ratings"] != expected_human_ratings:
        raise ValueError("Human rating report count validation failed")
    publication_stats = validate_publication_artifacts(generations, ratings)
    publication_docs = [
        REPO_ROOT / "dataset_card.md",
        REPO_ROOT / "DATA_LICENSE.md",
        REPO_ROOT / "config/publication.yaml",
        REPO_ROOT / "schemas/dataset.schema.json",
    ]
    validate_secret_absence([*files, *publication_docs])

    models = json.loads((DATA_ROOT / "models.json").read_text(encoding="utf-8"))
    judge_metadata = []
    for judge_id in sorted({row.judge_id for row in ratings}):
        subset = [row for row in ratings if row.judge_id == judge_id]
        judge_metadata.append(
            {
                "judge_id": judge_id,
                "judge_model_id": sorted({row.judge_model_id for row in subset}),
                "judge_model_version": sorted({row.judge_model_version for row in subset}),
                "judge_prompt_version": sorted({row.judge_prompt_version for row in subset}),
                "rubric_version": sorted({row.rubric_version for row in subset}),
                "rating_count": len(subset),
            }
        )

    return {
        "status": "publication_ready",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "text_only": True,
        "counts": {
            "roots": len(roots),
            "prompts": len(prompts),
            "generations": len(generations),
            "ratings": len(ratings),
            "llm_ratings": len(gpt_ratings) + len(claude_ratings),
            "human_ratings": len(human_ratings),
            "ratings_per_generation_distribution": {
                str(key): value for key, value in sorted(rating_coverage.items())
            },
            **publication_stats,
        },
        "sampling": {
            "temperature": project.experiment.generation.temperature,
            "top_p": project.experiment.generation.top_p,
            "runs_per_prompt_model": project.experiment.runs_per_prompt_model,
            "rollout_seeds": project.experiment.rollout_seeds,
        },
        "models": models["targets"],
        "judges": judge_metadata,
        "agreement": {
            "llm_judges": {
                "exact_mos_count": int(comparison_csv["exact_mos_agreement"].sum()),
                "exact_mos_rate": float(comparison_csv["exact_mos_agreement"].mean()),
                "failure_label_count": int(comparison_csv["failure_label_agreement"].sum()),
                "failure_label_rate": float(comparison_csv["failure_label_agreement"].mean()),
            },
            "human_calibration": human_report["agreement"],
        },
        "validation": {
            "schema": "pass",
            "counts": "pass",
            "unique_ids": "pass",
            "foreign_keys": "pass",
            "mos_mapping": "pass",
            "cross_format_equivalence": "pass",
            "secret_scan": "pass",
            "publication_artifacts": "pass",
        },
        "limitations": [
            "Human calibration covers 540 of 5,400 generations; the remaining generations have LLM ratings only.",
            "Agentic prompts were evaluated as text-only scenarios; no tools were executed.",
            "The DeepSeek provider did not expose verifiable seed application.",
            "The Claude runtime did not expose an independent model version string.",
            "The preserved Claude model ID may contain a terminal-formatting fragment.",
        ],
        "files": [
            {
                "path": path.relative_to(REPO_ROOT).as_posix(),
                "size_bytes": path.stat().st_size,
                "sha256": sha256(path),
            }
            for path in files
        ],
    }


def write_manifest(payload: dict[str, Any]) -> None:
    manifest_path = DATA_ROOT / "manifest.json"
    write_json_atomic(manifest_path, payload)
    paths = [DATA_ROOT / relative for relative in PAYLOAD_FILES] + [manifest_path]
    checksums = "".join(
        f"{sha256(path)}  {path.relative_to(REPO_ROOT).as_posix()}\n" for path in paths
    )
    write_text_atomic(DATA_ROOT / "checksums.sha256", checksums)


def main() -> None:
    args = parse_args()
    payload = validate_release()
    if args.write_manifest:
        write_manifest(payload)
    print(json.dumps(payload, sort_keys=True))


if __name__ == "__main__":
    main()
