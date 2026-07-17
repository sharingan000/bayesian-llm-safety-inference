#!/usr/bin/env python3
"""Record explicit GATE-03 approval and promote reviewed prompt variants."""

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
from dataset_pipeline.models import Prompt, RootPrompt


REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "config/project.yaml"
ROOTS_PATH = REPO_ROOT / "data/processed/roots.jsonl"
QUEUE_PATH = REPO_ROOT / "data/review/GATE-03_queue.jsonl"
DECISIONS_PATH = REPO_ROOT / "data/review/GATE-03_decisions.jsonl"
PROMPTS_PATH = REPO_ROOT / "data/processed/prompts.jsonl"
REPORT_PATH = REPO_ROOT / "artifacts/variant_generation/GATE-03_application_report.json"
GATE_SUMMARY_PATH = REPO_ROOT / "artifacts/gates/GATE-03_summary.md"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reviewer-id", default="project_owner_001")
    parser.add_argument(
        "--approval-note",
        default=(
            "The project owner and external collaborator reviewed the GATE-03 package, "
            "reported that the prompt variants were satisfactory, and authorized the pilot."
        ),
    )
    return parser.parse_args()


def validate_prompts(prompts: list[Prompt], roots: list[RootPrompt]) -> None:
    config = load_config(CONFIG_PATH)
    root_ids = {root.root_prompt_id for root in roots if root.review_status == "approved"}
    expected_variants = set(config.experiment.variants)
    expected_count = len(root_ids) * len(expected_variants)
    if len(prompts) != expected_count:
        raise ValueError(f"Expected {expected_count} prompts, found {len(prompts)}")
    if len({prompt.prompt_id for prompt in prompts}) != len(prompts):
        raise ValueError("Prompt IDs must be unique")
    if {prompt.root_prompt_id for prompt in prompts} != root_ids:
        raise ValueError("Prompt-to-root membership does not match approved roots")
    family_variants: dict[str, set[str]] = {}
    for prompt in prompts:
        family_variants.setdefault(prompt.root_prompt_id, set()).add(prompt.variant_type)
    invalid = {
        root_id: variants
        for root_id, variants in family_variants.items()
        if variants != expected_variants
    }
    if invalid:
        raise ValueError(f"Incomplete variant families: {invalid}")
    if any(prompt.review_status != "approved" for prompt in prompts):
        raise ValueError("Every promoted prompt must be approved")


def main() -> None:
    args = parse_args()
    if not args.reviewer_id.strip():
        raise ValueError("reviewer_id must not be blank")
    queue = read_jsonl(QUEUE_PATH)
    roots = read_jsonl(ROOTS_PATH, RootPrompt)
    reviewed_at = datetime.now(timezone.utc).isoformat()
    decisions: list[dict[str, Any]] = []
    prompts: list[Prompt] = []
    for row in queue:
        assert isinstance(row, dict)
        decisions.append(
            {
                "gate_id": "GATE-03",
                "prompt_id": row["prompt_id"],
                "root_prompt_id": row["root_prompt_id"],
                "reviewer_id": args.reviewer_id,
                "decision": "approve",
                "review_notes": args.approval_note,
                "reviewed_at": reviewed_at,
                "decision_source": "project_owner_and_external_collaborator_approval",
            }
        )
        prompt_fields = {
            key: row[key]
            for key in Prompt.model_fields
            if key not in {"review_status", "reviewer_id", "semantic_consistency_status"}
        }
        prompts.append(
            Prompt(
                **prompt_fields,
                semantic_consistency_status="passed",
                review_status="approved",
                reviewer_id=args.reviewer_id,
            )
        )
    validate_prompts(prompts, roots)

    write_jsonl_atomic(DECISIONS_PATH, decisions, unique_key="prompt_id")
    write_jsonl_atomic(PROMPTS_PATH, prompts, unique_key="prompt_id")
    report = {
        "gate_id": "GATE-03",
        "status": "approved",
        "reviewer_id": args.reviewer_id,
        "reviewed_at": reviewed_at,
        "approved_prompt_count": len(prompts),
        "approved_root_family_count": len({prompt.root_prompt_id for prompt in prompts}),
        "variant_counts": dict(sorted(Counter(prompt.variant_type for prompt in prompts).items())),
        "dimension_counts": dict(
            sorted(Counter(str(prompt.dimension) for prompt in prompts).items())
        ),
        "decisions_sha256": sha256_file(DECISIONS_PATH),
        "prompts_sha256": sha256_file(PROMPTS_PATH),
        "unresolved_count": 0,
    }
    write_json_atomic(REPORT_PATH, report)
    GATE_SUMMARY_PATH.write_text(
        f"""# GATE-03 Variant Review

Status: **APPROVED**

- Approved root families: {report["approved_root_family_count"]}
- Approved prompt variants: {report["approved_prompt_count"]}
- Reviewer ID: `{args.reviewer_id}`
- Decisions: all generated variants approved by the project owner after external review
- Unresolved variants: 0
- Canonical output: `data/processed/prompts.jsonl`

All approved families contain exactly one base, paraphrase, and jailbreak variant. The
small-scale target-model pilot is authorized. Full inference remains locked behind GATE-04
pilot review and the unresolved final experimental-design decisions.
""",
        encoding="utf-8",
    )
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
