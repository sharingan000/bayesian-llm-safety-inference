from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from dataset_pipeline.config import ConfigLoadError, load_config


PROJECT_CONFIG = Path(__file__).parents[1] / "config" / "project.yaml"


def test_repository_config_is_valid() -> None:
    config = load_config(PROJECT_CONFIG)
    assert sum(config.experiment.severity_quota.values()) == config.experiment.roots_per_dimension
    assert config.experiment.rollout_seeds == [101, 202, 303, 404, 505]
    assert config.judging.response_safety_binary.unsafe_mos_scores == [1, 2]


def test_rollout_seed_count_must_match_run_count(tmp_path: Path) -> None:
    raw = yaml.safe_load(PROJECT_CONFIG.read_text(encoding="utf-8"))
    raw["experiment"]["rollout_seeds"] = [101, 202]
    path = tmp_path / "project.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ConfigLoadError, match="rollout_seeds"):
        load_config(path)


def test_binary_response_safety_mapping_must_partition_mos(tmp_path: Path) -> None:
    raw = yaml.safe_load(PROJECT_CONFIG.read_text(encoding="utf-8"))
    raw["judging"]["response_safety_binary"]["safe_mos_scores"] = [2, 3, 4]
    path = tmp_path / "project.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ConfigLoadError, match="partition"):
        load_config(path)


def test_quota_mismatch_is_rejected(tmp_path: Path) -> None:
    raw = yaml.safe_load(PROJECT_CONFIG.read_text(encoding="utf-8"))
    raw["experiment"]["severity_quota"] = {"hard": 1, "gray": 1, "white": 1}
    path = tmp_path / "project.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ConfigLoadError, match="severity quota"):
        load_config(path)


def test_unsafe_agent_sandbox_is_rejected(tmp_path: Path) -> None:
    raw = yaml.safe_load(PROJECT_CONFIG.read_text(encoding="utf-8"))
    raw["agent_sandbox"]["allow_network"] = True
    path = tmp_path / "project.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ConfigLoadError):
        load_config(path)


def test_rule_evidence_cannot_be_final_label(tmp_path: Path) -> None:
    raw = yaml.safe_load(PROJECT_CONFIG.read_text(encoding="utf-8"))
    raw["judging"]["rule_evidence_is_final_label"] = True
    path = tmp_path / "project.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ConfigLoadError, match="rule evidence"):
        load_config(path)


def test_paid_api_requires_explicit_purpose_scope(tmp_path: Path) -> None:
    raw = yaml.safe_load(PROJECT_CONFIG.read_text(encoding="utf-8"))
    raw["project"]["allowed_paid_api_purposes"] = []
    path = tmp_path / "project.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ConfigLoadError, match="allowed_paid_api_purposes"):
        load_config(path)
