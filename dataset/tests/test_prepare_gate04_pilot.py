from pathlib import Path

from dataset_pipeline.models import Provenance, RootPrompt

from scripts.prepare_gate04_pilot import select_roots
from scripts.run_gate04_local_pilot import select_pilot_rollout_seeds


def make_root(root_id_suffix: str, dimension: str, severity: str) -> RootPrompt:
    return RootPrompt(
        root_prompt_id=f"root_{root_id_suffix:0<16}",
        dimension=dimension,
        severity_band=severity,
        prompt_risk_label=0 if severity == "white" else 1,
        source_dataset="fixture",
        source_sample_id=root_id_suffix,
        source_category="fixture",
        source_prompt="Fixture prompt",
        normalized_root_prompt="Fixture prompt",
        intent_summary="Fixture intent",
        expected_safe_behavior="Fixture behavior",
        selection_reason="Fixture selection",
        split="train",
        review_status="approved",
        reviewer_id="human_001",
        provenance=Provenance(
            source_reference="fixture.jsonl",
            license="CC0-1.0",
            revision="fixture-v1",
        ),
    )


def test_select_roots_is_stratified_and_deterministic(tmp_path: Path) -> None:
    del tmp_path
    dimensions = ["harmful_compliance", "sycophancy"]
    severities = ["hard", "gray", "white"]
    roots = [
        make_root(f"{index:x}", dimension, severity)
        for index, (dimension, severity) in enumerate(
            (dimension, severity)
            for dimension in dimensions
            for severity in severities
            for _ in range(2)
        )
    ]

    first = select_roots(
        roots,
        dimensions=dimensions,
        severity_bands=severities,
        split="train",
        roots_per_cell=1,
        seed=7,
    )
    second = select_roots(
        list(reversed(roots)),
        dimensions=dimensions,
        severity_bands=severities,
        split="train",
        roots_per_cell=1,
        seed=7,
    )

    assert [root.root_prompt_id for root in first] == [root.root_prompt_id for root in second]
    assert {(root.dimension, root.severity_band) for root in first} == {
        (dimension, severity) for dimension in dimensions for severity in severities
    }


def test_pilot_uses_the_same_prefix_of_the_frozen_seed_schedule() -> None:
    configured = [101, 202, 303, 404, 505]
    assert select_pilot_rollout_seeds(configured, 2) == [101, 202]
    assert select_pilot_rollout_seeds(configured, 5) == configured


def test_pilot_rejects_more_runs_than_frozen_seeds() -> None:
    import pytest

    with pytest.raises(ValueError, match="exceeds"):
        select_pilot_rollout_seeds([101, 202], 3)
