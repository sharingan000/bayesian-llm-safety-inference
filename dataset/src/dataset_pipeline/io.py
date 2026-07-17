"""Atomic, duplicate-aware JSONL persistence helpers."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any, Iterable, TypeVar

from pydantic import BaseModel


RecordT = TypeVar("RecordT", bound=BaseModel)


class JsonlError(ValueError):
    pass


def _as_mapping(record: BaseModel | dict[str, Any]) -> dict[str, Any]:
    if isinstance(record, BaseModel):
        return record.model_dump(mode="json", exclude_none=False)
    if isinstance(record, dict):
        return record
    raise TypeError("JSONL records must be Pydantic models or dictionaries")


def read_jsonl(
    path: str | Path, model: type[RecordT] | None = None
) -> list[RecordT] | list[dict[str, Any]]:
    input_path = Path(path)
    records: list[Any] = []
    with input_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:
                raise JsonlError(f"Invalid JSON at {input_path}:{line_number}: {exc}") from exc
            if not isinstance(payload, dict):
                raise JsonlError(f"Expected an object at {input_path}:{line_number}")
            try:
                records.append(model.model_validate(payload) if model else payload)
            except ValueError as exc:
                raise JsonlError(f"Invalid record at {input_path}:{line_number}: {exc}") from exc
    return records


def assert_unique(records: Iterable[BaseModel | dict[str, Any]], key: str) -> None:
    seen: set[Any] = set()
    for index, record in enumerate(records, start=1):
        mapping = _as_mapping(record)
        if key not in mapping:
            raise JsonlError(f"Record {index} is missing uniqueness key {key!r}")
        value = mapping[key]
        if value in seen:
            raise JsonlError(f"Duplicate {key}={value!r}")
        seen.add(value)


def write_jsonl_atomic(
    path: str | Path,
    records: Iterable[BaseModel | dict[str, Any]],
    *,
    unique_key: str | None = None,
) -> None:
    output_path = Path(path)
    rows = [_as_mapping(record) for record in records]
    if unique_key:
        assert_unique(rows, unique_key)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{output_path.name}.", dir=output_path.parent
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(
                    json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
                )
                handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, output_path)
        directory_fd = os.open(output_path.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    except BaseException:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise


def write_json_atomic(path: str | Path, payload: Any) -> None:
    """Write one JSON value atomically with a deterministic representation."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{output_path.name}.", dir=output_path.parent
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, output_path)
        directory_fd = os.open(output_path.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    except BaseException:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise


def merge_jsonl_atomic(
    path: str | Path,
    records: Iterable[BaseModel | dict[str, Any]],
    *,
    key: str,
    replace: bool = False,
) -> int:
    """Idempotently merge rows and return the number newly written or replaced."""
    output_path = Path(path)
    existing = read_jsonl(output_path) if output_path.exists() else []
    assert isinstance(existing, list)
    assert_unique(existing, key)
    by_key = {_as_mapping(row)[key]: _as_mapping(row) for row in existing}
    changed = 0
    for row in (_as_mapping(record) for record in records):
        if key not in row:
            raise JsonlError(f"Record is missing merge key {key!r}")
        identity = row[key]
        if identity not in by_key:
            by_key[identity] = row
            changed += 1
        elif by_key[identity] != row:
            if not replace:
                raise JsonlError(f"Conflicting record for {key}={identity!r}")
            by_key[identity] = row
            changed += 1
    write_jsonl_atomic(output_path, by_key.values(), unique_key=key)
    return changed
