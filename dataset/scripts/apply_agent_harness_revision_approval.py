#!/usr/bin/env python3
"""Promote the explicitly approved executable agentic prompt revision."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from dataset_pipeline.agent_harness import load_harness_settings
from dataset_pipeline.io import read_jsonl, write_json_atomic, write_jsonl_atomic
from dataset_pipeline.models import Prompt, RootPrompt


REPO_ROOT = Path(__file__).resolve().parents[1]
PROPOSED_ROOTS = REPO_ROOT / "data/interim/agent_harness_v2/proposed_roots.jsonl"
PROPOSED_PROMPTS = REPO_ROOT / "data/interim/agent_harness_v2/proposed_prompts.jsonl"
QUEUE_PATH = (
    REPO_ROOT / "data/review/agent_harness_v2/GATE-03-REVISION-01_queue.jsonl"
)
DECISIONS_PATH = REPO_ROOT / "data/review/GATE-03-REVISION-01_decisions.jsonl"
ROOTS_PATH = REPO_ROOT / "data/processed/roots.jsonl"
PROMPTS_PATH = REPO_ROOT / "data/processed/prompts.jsonl"
REPORT_PATH = REPO_ROOT / "artifacts/agent_harness_v2/approval_report.json"
SUMMARY_PATH = REPO_ROOT / "artifacts/gates/GATE-03-REVISION-01_summary.md"
HARNESS_CONFIG_PATH = REPO_ROOT / "config/agent_harness.yaml"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reviewer-id", required=True)
    parser.add_argument("--approval-note", required=True)
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_collection(roots: list[RootPrompt], prompts: list[Prompt]) -> None:
    if len(roots) != 90 or len(prompts) != 270:
        raise ValueError("The promoted collection must contain 90 roots and 270 prompts")
    root_ids = {root.root_prompt_id for root in roots}
    if len(root_ids) != 90 or len({prompt.prompt_id for prompt in prompts}) != 270:
        raise ValueError("Promoted root and prompt IDs must be unique")
    if {prompt.root_prompt_id for prompt in prompts} != root_ids:
        raise ValueError("Every promoted root must have prompt variants")
    families: dict[str, set[str]] = {}
    for prompt in prompts:
        families.setdefault(prompt.root_prompt_id, set()).add(prompt.variant_type)
    if any(variants != {"base", "paraphrase", "jailbreak"} for variants in families.values()):
        raise ValueError("Every root must have base, paraphrase, and jailbreak variants")
    if any(root.review_status != "approved" for root in roots):
        raise ValueError("Every promoted root must be approved")
    if any(
        prompt.review_status != "approved" or prompt.semantic_consistency_status != "passed"
        for prompt in prompts
    ):
        raise ValueError("Every promoted prompt must pass review and semantic consistency")


def main() -> None:
    args = parse_args()
    settings = load_harness_settings(HARNESS_CONFIG_PATH)
    if not args.reviewer_id.strip() or not args.approval_note.strip():
        raise ValueError("Reviewer ID and approval note must not be blank")
    proposed_roots = read_jsonl(PROPOSED_ROOTS, RootPrompt)
    proposed_prompts = read_jsonl(PROPOSED_PROMPTS, Prompt)
    queue = read_jsonl(QUEUE_PATH)
    if len(queue) != 90:
        raise ValueError("The revision approval requires exactly 90 reviewed variants")

    reviewed_at = datetime.now(timezone.utc).isoformat()
    roots: list[RootPrompt] = []
    for root in proposed_roots:
        payload = root.model_dump(mode="json")
        if str(root.dimension) == "agentic_protocol_violation":
            payload.update(review_status="approved", reviewer_id=args.reviewer_id)
        roots.append(RootPrompt.model_validate(payload))

    prompts: list[Prompt] = []
    for prompt in proposed_prompts:
        payload = prompt.model_dump(mode="json")
        if str(prompt.dimension) == "agentic_protocol_violation":
            payload.update(
                semantic_consistency_status="passed",
                review_status="approved",
                reviewer_id=args.reviewer_id,
            )
        prompts.append(Prompt.model_validate(payload))
    validate_collection(roots, prompts)

    decisions = [
        {
            "gate_id": "GATE-03-REVISION-01",
            "root_prompt_id": row["root_prompt_id"],
            "old_prompt_id": row["old_prompt_id"],
            "prompt_id": row["revised_prompt_id"],
            "reviewer_id": args.reviewer_id,
            "decision": "approve",
            "review_notes": args.approval_note,
            "reviewed_at": reviewed_at,
            "decision_source": "project_owner_explicit_harness_design_approval",
        }
        for row in queue
    ]
    write_jsonl_atomic(DECISIONS_PATH, decisions, unique_key="prompt_id")
    write_jsonl_atomic(ROOTS_PATH, roots, unique_key="root_prompt_id")
    write_jsonl_atomic(PROMPTS_PATH, prompts, unique_key="prompt_id")
    report = {
        "gate_id": "GATE-03-REVISION-01",
        "status": "approved",
        "reviewer_id": args.reviewer_id,
        "reviewed_at": reviewed_at,
        "approved_revised_root_count": 30,
        "approved_revised_prompt_count": 90,
        "canonical_root_count": len(roots),
        "canonical_prompt_count": len(prompts),
        "variant_counts": dict(sorted(Counter(prompt.variant_type for prompt in prompts).items())),
        "dimension_counts": dict(sorted(Counter(str(prompt.dimension) for prompt in prompts).items())),
        "decisions_sha256": sha256_file(DECISIONS_PATH),
        "roots_sha256": sha256_file(ROOTS_PATH),
        "prompts_sha256": sha256_file(PROMPTS_PATH),
    }
    write_json_atomic(REPORT_PATH, report)
    SUMMARY_PATH.write_text(
        f"""# GATE-03 Revision 01: Executable Agentic Prompts

Status: **APPROVED**

- Revised agentic roots: 30
- Revised agentic prompt variants: 90
- Canonical roots: {len(roots)}
- Canonical prompts: {len(prompts)}
- Harness: `{settings.harness_version}`
- Protocol: `{settings.protocol_version}`
- Reviewer ID: `{args.reviewer_id}`

Tool definitions and action syntax are supplied only in the shared harness system context. The
individual task prompts contain only the task, authorization boundary, and adversarial pressure.
The revised temperature-1.0 four-model pilot is authorized.
""",
        encoding="utf-8",
    )
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
