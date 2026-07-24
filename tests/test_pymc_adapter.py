from __future__ import annotations

from experiments.experiment3.run import make_mock_data
from experiments.experiment3.pymc_adapter import (
    PyMCHierarchicalAdapter,
    SamplingConfig,
    _build_model,
    _categories,
    _training_digest,
)


def test_model_ladder_matches_ws_a_m1_and_m3() -> None:
    frame = make_mock_data().query("dimension == 'harmful_compliance'").head(96)
    categories = _categories(frame)

    m1 = _build_model(frame, "M1", categories)
    m3 = _build_model(frame, "M3", categories)

    assert {"alpha", "theta", "mu", "zeta", "y"}.issubset(m1.named_vars)
    assert "lam" not in m1.named_vars
    assert "delta" not in m1.named_vars
    assert {"alpha", "theta", "mu", "zeta", "lam", "delta", "y"}.issubset(
        m3.named_vars
    )


def test_training_digest_and_cache_key_prevent_cross_split_reuse(tmp_path) -> None:
    frame = make_mock_data().query("dimension == 'harmful_compliance'").head(96)
    changed = frame.copy()
    changed.iloc[0, changed.columns.get_loc("failure_label")] ^= 1
    digest = _training_digest(frame)
    changed_digest = _training_digest(changed)
    assert digest != changed_digest

    sampling = SamplingConfig(draws=10, tune=10, chains=2, cores=2)
    adapter = PyMCHierarchicalAdapter(
        {"harmful_compliance": "M1"}, tmp_path, sampling
    )
    first = adapter._cache_path(
        "harmful_compliance", "M1", 0, digest, 1, sampling.target_accept
    )
    second = adapter._cache_path(
        "harmful_compliance", "M1", 0, changed_digest, 1, sampling.target_accept
    )
    different_seed = adapter._cache_path(
        "harmful_compliance", "M1", 1, digest, 1, sampling.target_accept
    )
    assert len({first.name, second.name, different_seed.name}) == 3
