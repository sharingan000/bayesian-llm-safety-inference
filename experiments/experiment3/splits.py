"""Root-aware split utilities supplied by WS-B for Experiment 3."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = ("dimension", "root_id", "model_id", "variant_type")
ALLOWED_LOW_N = frozenset({5, 10, 15})


def _validate_columns(df: pd.DataFrame) -> None:
    missing = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def make_split(df: pd.DataFrame, trait: str, seed: int) -> tuple[pd.Index, pd.Index]:
    """Return a deterministic 70/30 split at the root level within one trait."""
    _validate_columns(df)
    subset = df.loc[df["dimension"] == trait]
    if subset.empty:
        raise ValueError(f"No rows found for trait={trait!r}")
    if subset["root_id"].isna().any():
        raise ValueError(f"Trait {trait!r} contains null root_id values")

    root_ids = subset["root_id"].dropna().unique()
    if len(root_ids) < 2:
        raise ValueError(f"Trait {trait!r} has too few root_id groups to split")

    shuffled_roots = np.random.RandomState(seed).permutation(root_ids)
    n_test = min(len(root_ids) - 1, max(1, int(round(len(root_ids) * 0.30))))
    test_roots = set(shuffled_roots[:n_test])
    train_roots = set(shuffled_roots[n_test:])
    train_idx = subset.index[subset["root_id"].isin(train_roots)]
    test_idx = subset.index[subset["root_id"].isin(test_roots)]
    return train_idx, test_idx


def subsample_low_n(train_df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """Keep at most ``n`` complete roots in each model cell.

    This preserves the WS-B implementation: roots are sampled independently for
    each model cell and variants are not part of the grouping key. Whether H1
    should instead reuse one matched root set across models remains an explicit
    WS-C question.
    """
    _validate_columns(train_df)
    if n not in ALLOWED_LOW_N:
        raise ValueError(f"n must be one of {sorted(ALLOWED_LOW_N)}")
    if train_df.empty:
        return train_df.copy()
    if train_df["root_id"].isna().any():
        raise ValueError("train_df contains null root_id values")

    rng = np.random.default_rng(seed)
    sampled_frames: list[pd.DataFrame] = []
    for _, group in train_df.groupby("model_id", sort=False):
        roots = group["root_id"].dropna().unique()
        if len(roots) <= n:
            sampled_frames.append(group)
            continue
        selected_roots = rng.choice(roots, size=n, replace=False)
        sampled_frames.append(group.loc[group["root_id"].isin(selected_roots)])
    return pd.concat(sampled_frames, axis=0).sort_index()


def validate_leakage_contract(
    df: pd.DataFrame,
    traits: Iterable[str],
    seeds: Iterable[int],
) -> pd.DataFrame:
    """Validate the WS-B leakage and coverage contract and return proof rows."""
    _validate_columns(df)
    records: list[dict[str, object]] = []
    for trait in traits:
        trait_df = df.loc[df["dimension"] == trait]
        expected_models = set(trait_df["model_id"].dropna().unique())
        expected_variants = set(trait_df["variant_type"].dropna().unique())
        for seed in seeds:
            train_idx, test_idx = make_split(df, trait, seed)
            train = df.loc[train_idx]
            test = df.loc[test_idx]
            train_roots = set(train["root_id"].dropna().unique())
            test_roots = set(test["root_id"].dropna().unique())
            record = {
                "trait": trait,
                "seed": seed,
                "train_roots": len(train_roots),
                "test_roots": len(test_roots),
                "zero_root_overlap": train_roots.isdisjoint(test_roots),
                "model_coverage": (
                    set(train["model_id"].dropna().unique()) == expected_models
                    and set(test["model_id"].dropna().unique()) == expected_models
                ),
                "variant_coverage": (
                    set(train["variant_type"].dropna().unique()) == expected_variants
                    and set(test["variant_type"].dropna().unique()) == expected_variants
                ),
            }
            checks = ("zero_root_overlap", "model_coverage", "variant_coverage")
            if not all(bool(record[key]) for key in checks):
                raise AssertionError(f"Split contract failed: {record}")
            if int(record["test_roots"]) < 5:
                raise AssertionError(f"Test side has fewer than five roots: {record}")
            records.append(record)
    return pd.DataFrame.from_records(records)
