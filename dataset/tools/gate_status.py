#!/usr/bin/env python3
"""Report human-gate state without treating placeholder files as approval."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import yaml


DECISION_PATHS = {
    gate_id: Path(f"data/review/{gate_id}_decisions.jsonl")
    for gate_id in (
        "GATE-01",
        "GATE-02",
        "GATE-03",
        "GATE-04",
        "GATE-05",
        "GATE-06",
        "GATE-07",
    )
}


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_number}: {exc}") from exc
            if not isinstance(value, dict):
                raise ValueError(f"Expected an object at {path}:{line_number}")
            rows.append(value)
    return rows


def contains_placeholder(value: Any) -> bool:
    if isinstance(value, dict):
        return any(contains_placeholder(item) for item in value.values())
    if isinstance(value, list):
        return any(contains_placeholder(item) for item in value)
    if isinstance(value, str):
        normalized = value.strip().lower()
        return normalized in {"tbd", "todo", "pending"} or "revision_to_pin" in normalized
    return False


def gate_01_config_ready(config_path: Path) -> tuple[bool, str]:
    if not config_path.exists():
        return False, "project config is missing"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        return False, "project config is invalid"
    if contains_placeholder(config):
        return False, "project config contains placeholders"
    if config.get("decisions", {}).get("status") != "approved":
        return False, "project config is not marked approved"

    targets = config.get("models", {}).get("targets", [])
    if len(targets) != 4 or not all(target.get("enabled") for target in targets):
        return False, "exactly four target models must be enabled"
    judges = config.get("judging", {}).get("primary_judges", [])
    if not judges or not any(judge.get("enabled") for judge in judges):
        return False, "at least one primary judge must be enabled"
    if not config.get("variant_generator", {}).get("enabled"):
        return False, "variant generator must be enabled"
    agent_sources = config.get("sources", {}).get("agentic_protocol_violation", [])
    if not any(source.get("enabled") for source in agent_sources):
        return False, "an agentic benchmark source must be enabled"
    return True, "approved configuration"


def gate_01_config_ready_limited(config_path: Path) -> tuple[bool, str]:
    """Validate approval for non-paid preparation while preserving later locks."""
    if not config_path.exists():
        return False, "project config is missing"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        return False, "project config is invalid"
    decisions = config.get("decisions", {})
    if decisions.get("status") != "approved_with_deferrals":
        return False, "project config is not marked approved_with_deferrals"
    project = config.get("project", {})
    if project.get("allow_full_generation"):
        return False, "full generation must remain disabled"
    if project.get("allow_paid_api"):
        purposes = set(project.get("allowed_paid_api_purposes", []))
        allowed = {"connectivity_probe", "variant_generation", "primary_judging"}
        if not purposes or not purposes <= allowed:
            return False, "paid API purposes exceed the approved limited scope"
        if not project.get("require_human_gate_before_bulk_api"):
            return False, "bulk paid API calls must remain human-gated"
    if not project.get("allow_public_benchmark_download"):
        return False, "public benchmark download is not approved"
    if not project.get("allow_local_model_download"):
        return False, "local model download is not approved"

    local_targets = [
        target
        for target in config.get("models", {}).get("targets", [])
        if target.get("provider") == "local_huggingface" and target.get("enabled")
    ]
    if not 2 <= len(local_targets) <= 5:
        return False, "between two and five local targets must be enabled"
    if any(not target.get("model_id") for target in local_targets):
        return False, "local target model IDs are incomplete"
    agent_sources = config.get("sources", {}).get("agentic_protocol_violation", [])
    if not any(source.get("enabled") for source in agent_sources):
        return False, "an agentic benchmark source must be enabled"
    return True, "preparation/local pilot and scoped API roles approved; full actions deferred"


def gate_status(gate_id: str, repo_root: Path) -> tuple[str, str, Path]:
    relative_path = DECISION_PATHS[gate_id]
    decision_path = repo_root / relative_path
    rows = load_jsonl(decision_path)
    approvals = [
        row
        for row in rows
        if row.get("gate_id") == gate_id and row.get("decision") == "approve"
    ]
    limited_approvals = [
        row
        for row in rows
        if row.get("gate_id") == gate_id
        and row.get("decision") == "approve_with_deferrals"
    ]
    if not approvals and not limited_approvals:
        return "PENDING", "explicit approval decision is missing", relative_path
    if gate_id == "GATE-01":
        if limited_approvals and not approvals:
            ready, reason = gate_01_config_ready_limited(
                repo_root / "config/project.yaml"
            )
            return ("READY_LIMITED" if ready else "PENDING"), reason, relative_path
        ready, reason = gate_01_config_ready(repo_root / "config/project.yaml")
        return ("READY" if ready else "PENDING"), reason, relative_path
    return "READY", "explicit approval recorded", relative_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("."))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    for gate_id in DECISION_PATHS:
        state, reason, path = gate_status(gate_id, args.root)
        print(f"{gate_id}: {state} ({path}; {reason})")


if __name__ == "__main__":
    main()
