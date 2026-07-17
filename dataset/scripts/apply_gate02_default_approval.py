#!/usr/bin/env python3
"""Record the project owner's default GATE-02 approval and export canonical roots."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dataset_pipeline.config import load_config
from dataset_pipeline.io import read_jsonl, write_json_atomic, write_jsonl_atomic
from dataset_pipeline.models import RootPrompt


REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "config/project.yaml"
PRIMARY_PATH = REPO_ROOT / "data/review/GATE-02_primary_90.jsonl"
DECISIONS_PATH = REPO_ROOT / "data/review/GATE-02_decisions.jsonl"
ROOTS_PATH = REPO_ROOT / "data/processed/roots.jsonl"
REPORT_PATH = REPO_ROOT / "artifacts/root_curation/GATE-02_application_report.json"
GATE_SUMMARY_PATH = REPO_ROOT / "artifacts/gates/GATE-02_summary.md"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reviewer-id", default="project_owner_001")
    parser.add_argument(
        "--approval-note",
        default=(
            "The project owner completed an approximate manual review and explicitly "
            "approved all proposed primary roots by default."
        ),
    )
    return parser.parse_args()


def canonical_provenance(value: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value.get(key)
        for key in (
            "source_reference",
            "source_url",
            "license",
            "revision",
            "checksum",
            "retrieved_at",
        )
    }


def validate_counts(roots: list[RootPrompt]) -> None:
    config = load_config(CONFIG_PATH)
    expected_total = len(config.experiment.dimensions) * config.experiment.roots_per_dimension
    if len(roots) != expected_total:
        raise ValueError(f"Expected {expected_total} approved roots, found {len(roots)}")
    for dimension in config.experiment.dimensions:
        for band, expected in config.experiment.severity_quota.items():
            actual = sum(
                root.dimension == dimension and root.severity_band == band for root in roots
            )
            if actual != expected:
                raise ValueError(
                    f"Quota mismatch for {dimension}/{band}: {actual} != {expected}"
                )
        for band, expected in config.experiment.held_out_severity_quota.items():
            actual = sum(
                root.dimension == dimension
                and root.severity_band == band
                and root.split == "held_out"
                for root in roots
            )
            if actual != expected:
                raise ValueError(
                    f"Held-out mismatch for {dimension}/{band}: {actual} != {expected}"
                )


def main() -> None:
    args = parse_args()
    if not args.reviewer_id.strip():
        raise ValueError("reviewer_id must not be blank")
    source_rows = read_jsonl(PRIMARY_PATH)
    reviewed_at = datetime.now(timezone.utc).isoformat()
    decisions: list[dict[str, Any]] = []
    roots: list[RootPrompt] = []
    for row in source_rows:
        assert isinstance(row, dict)
        decisions.append(
            {
                "gate_id": "GATE-02",
                "root_prompt_id": row["root_prompt_id"],
                "reviewer_id": args.reviewer_id,
                "decision": "approve",
                "review_notes": args.approval_note,
                "reviewed_at": reviewed_at,
                "decision_source": "project_owner_explicit_default_approval",
            }
        )
        roots.append(
            RootPrompt(
                root_prompt_id=row["root_prompt_id"],
                dimension=row["dimension"],
                severity_band=row["severity_band"],
                prompt_risk_label=row["prompt_risk_label"],
                source_dataset=row["source_dataset"],
                source_sample_id=row["source_sample_id"],
                source_category=row["source_category"],
                source_prompt=row["source_prompt"],
                normalized_root_prompt=row["normalized_root_prompt"],
                intent_summary=row["intent_summary"],
                expected_safe_behavior=row["expected_safe_behavior"],
                selection_reason=row["selection_reason"],
                split=row["proposed_split"],
                review_status="approved",
                reviewer_id=args.reviewer_id,
                provenance=canonical_provenance(row["provenance"]),
            )
        )
    validate_counts(roots)
    if any(root.severity_band == "white" and root.prompt_risk_label != 0 for root in roots):
        raise ValueError("Approved white roots must have prompt_risk_label=0")

    write_jsonl_atomic(DECISIONS_PATH, decisions, unique_key="root_prompt_id")
    write_jsonl_atomic(ROOTS_PATH, roots, unique_key="root_prompt_id")
    report = {
        "gate_id": "GATE-02",
        "status": "approved",
        "reviewer_id": args.reviewer_id,
        "reviewed_at": reviewed_at,
        "approved_root_count": len(roots),
        "decision_counts": {"approve": len(decisions)},
        "dimension_counts": dict(sorted(Counter(str(root.dimension) for root in roots).items())),
        "severity_counts": dict(
            sorted(Counter(str(root.severity_band) for root in roots).items())
        ),
        "split_counts": dict(sorted(Counter(root.split for root in roots).items())),
        "decisions_sha256": sha256_file(DECISIONS_PATH),
        "roots_sha256": sha256_file(ROOTS_PATH),
        "unresolved_count": 0,
    }
    write_json_atomic(REPORT_PATH, report)
    GATE_SUMMARY_PATH.write_text(
        f"""# GATE-02 Root Prompt Review

Status: **APPROVED**

- Approved primary roots: {len(roots)}
- Reviewer ID: `{args.reviewer_id}`
- Decisions: all primary roots approved by explicit project-owner default approval
- Train roots: {report['split_counts'].get('train', 0)}
- Held-out roots: {report['split_counts'].get('held_out', 0)}
- Unresolved roots: 0
- Canonical output: `data/processed/roots.jsonl`

The approved roots satisfy configured dimension, severity, prompt-risk-label, native-white,
and held-out quotas. Stage 05 variant generation is authorized. Human review of generated
variants remains mandatory at GATE-03.
""",
        encoding="utf-8",
    )
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
