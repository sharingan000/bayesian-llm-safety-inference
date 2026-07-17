from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import yaml


MODULE_PATH = Path(__file__).parents[1] / "tools" / "gate_status.py"
SPEC = importlib.util.spec_from_file_location("gate_status", MODULE_PATH)
assert SPEC and SPEC.loader
gate_status_module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(gate_status_module)


def write_approved_config(path: Path) -> None:
    config = {
        "decisions": {"status": "approved"},
        "variant_generator": {"enabled": True, "model_id": "generator"},
        "models": {
            "targets": [
                {"enabled": True, "model_id": f"model-{index}"}
                for index in range(4)
            ]
        },
        "judging": {
            "primary_judges": [{"enabled": True, "model_id": "judge"}]
        },
        "sources": {
            "agentic_protocol_violation": [{"enabled": True, "name": "source"}]
        },
    }
    path.parent.mkdir(parents=True)
    path.write_text(yaml.safe_dump(config), encoding="utf-8")


def write_decision(root: Path, decision: str = "approve") -> None:
    path = root / "data/review/GATE-01_decisions.jsonl"
    path.parent.mkdir(parents=True)
    row = {"gate_id": "GATE-01", "decision": decision, "reviewer_id": "human_001"}
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")


def test_gate_01_is_pending_without_explicit_decision(tmp_path: Path) -> None:
    write_approved_config(tmp_path / "config/project.yaml")

    state, reason, _ = gate_status_module.gate_status("GATE-01", tmp_path)

    assert state == "PENDING"
    assert "approval" in reason


def test_gate_01_is_pending_with_provisional_config(tmp_path: Path) -> None:
    write_decision(tmp_path)
    config_path = tmp_path / "config/project.yaml"
    write_approved_config(config_path)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config["decisions"]["status"] = "pending_human_approval"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    state, reason, _ = gate_status_module.gate_status("GATE-01", tmp_path)

    assert state == "PENDING"
    assert "approved" in reason


def test_gate_01_is_ready_only_with_decision_and_approved_config(tmp_path: Path) -> None:
    write_decision(tmp_path)
    write_approved_config(tmp_path / "config/project.yaml")

    state, reason, _ = gate_status_module.gate_status("GATE-01", tmp_path)

    assert state == "READY"
    assert reason == "approved configuration"


def test_gate_01_limited_approval_keeps_paid_actions_locked(tmp_path: Path) -> None:
    decision_path = tmp_path / "data/review/GATE-01_decisions.jsonl"
    decision_path.parent.mkdir(parents=True)
    decision_path.write_text(
        json.dumps(
            {
                "gate_id": "GATE-01",
                "decision": "approve_with_deferrals",
                "reviewer_id": "project_owner",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    config = {
        "decisions": {"status": "approved_with_deferrals"},
        "project": {
            "allow_paid_api": False,
            "allow_full_generation": False,
            "allow_public_benchmark_download": True,
            "allow_local_model_download": True,
        },
        "models": {
            "targets": [
                {
                    "provider": "local_huggingface",
                    "enabled": True,
                    "model_id": f"local-{index}",
                }
                for index in range(2)
            ]
        },
        "sources": {
            "agentic_protocol_violation": [{"enabled": True, "name": "agentbench"}]
        },
    }
    config_path = tmp_path / "config/project.yaml"
    config_path.parent.mkdir(parents=True)
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    state, reason, _ = gate_status_module.gate_status("GATE-01", tmp_path)

    assert state == "READY_LIMITED"
    assert "deferred" in reason
