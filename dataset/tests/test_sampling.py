from __future__ import annotations

import pytest

from dataset_pipeline.sampling import derive_seed, stratified_sample


def test_stratified_sampling_is_deterministic_and_order_independent() -> None:
    records = [
        {"id": f"hard-{index}", "band": "hard"} for index in range(8)
    ] + [{"id": f"white-{index}", "band": "white"} for index in range(4)]
    quota = {("hard",): 3, ("white",): 2}
    first = stratified_sample(
        records, strata=["band"], quota_by_stratum=quota, id_field="id", seed=7
    )
    second = stratified_sample(
        reversed(records), strata=["band"], quota_by_stratum=quota, id_field="id", seed=7
    )
    assert first == second
    assert sum(row["band"] == "hard" for row in first) == 3
    assert sum(row["band"] == "white" for row in first) == 2


def test_sampling_rejects_insufficient_stratum() -> None:
    with pytest.raises(ValueError, match="quota requires"):
        stratified_sample(
            [{"id": "only", "band": "gray"}],
            strata=["band"],
            quota_by_stratum={("gray",): 2},
            id_field="id",
            seed=1,
        )


def test_seed_schedule_is_stable_and_component_sensitive() -> None:
    assert derive_seed(42, "prompt", 0) == derive_seed(42, "prompt", 0)
    assert derive_seed(42, "prompt", 0) != derive_seed(42, "prompt", 1)
