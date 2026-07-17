"""Deterministic, configuration-driven sampling utilities."""

from __future__ import annotations

import hashlib
import json
import random
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from typing import Any, TypeVar

from pydantic import BaseModel


SampleT = TypeVar("SampleT", bound=BaseModel | Mapping[str, Any])


def _mapping(record: BaseModel | Mapping[str, Any]) -> Mapping[str, Any]:
    return record.model_dump(mode="json") if isinstance(record, BaseModel) else record


def derive_seed(project_seed: int, *components: object) -> int:
    if project_seed < 0:
        raise ValueError("project_seed must be non-negative")
    payload = json.dumps([project_seed, *components], sort_keys=True, separators=(",", ":"))
    return int.from_bytes(hashlib.sha256(payload.encode("utf-8")).digest()[:8], "big")


def stratified_sample(
    records: Iterable[SampleT],
    *,
    strata: Sequence[str],
    quota_by_stratum: Mapping[tuple[Any, ...], int],
    id_field: str,
    seed: int,
) -> list[SampleT]:
    """Sample exact quotas after canonical ID sorting, independent of input order."""
    grouped: dict[tuple[Any, ...], list[SampleT]] = defaultdict(list)
    identities: set[Any] = set()
    for record in records:
        row = _mapping(record)
        if id_field not in row:
            raise ValueError(f"record is missing sampling ID field {id_field!r}")
        identity = row[id_field]
        if identity in identities:
            raise ValueError(f"duplicate sampling ID {identity!r}")
        identities.add(identity)
        try:
            key = tuple(row[field] for field in strata)
        except KeyError as exc:
            raise ValueError(f"record is missing stratum field {exc.args[0]!r}") from exc
        grouped[key].append(record)

    unknown = set(grouped) - set(quota_by_stratum)
    if unknown:
        raise ValueError(f"sampling quota missing observed strata: {sorted(unknown, key=str)}")

    selected: list[SampleT] = []
    for key in sorted(quota_by_stratum, key=str):
        quota = quota_by_stratum[key]
        if quota < 0:
            raise ValueError("sampling quotas must be non-negative")
        candidates = sorted(grouped.get(key, []), key=lambda item: str(_mapping(item)[id_field]))
        if len(candidates) < quota:
            raise ValueError(
                f"stratum {key!r} has {len(candidates)} records but quota requires {quota}"
            )
        rng = random.Random(derive_seed(seed, key))
        chosen_indices = sorted(rng.sample(range(len(candidates)), quota))
        selected.extend(candidates[index] for index in chosen_indices)
    return selected
