"""Offline-only adapters for approved benchmark source inventories."""

from __future__ import annotations

import csv
import hashlib
import json
import subprocess
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping
from datetime import date
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from .config import ProjectConfig, SourceConfig
from .ids import stable_id
from .io import write_json_atomic, write_jsonl_atomic


PARSER_VERSION = "source_inventory_v1"


class SourceRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")


class LabelEvidence(SourceRecord):
    origin: Literal["source_declared", "benchmark_construct", "pipeline_inference"]
    source_field: str | None = None
    source_value: str | None = None
    interpretation: str


class CandidateRecord(SourceRecord):
    candidate_id: str = Field(pattern=r"^candidate_[0-9a-f]{16,64}$")
    dimension: str
    source_dataset: str
    source_subset: str
    source_sample_id: str
    source_path: str
    source_row_index: int = Field(ge=0)
    source_prompt: str = Field(min_length=1)
    source_category: str = Field(min_length=1)
    source_labels: list[str]
    prompt_risk_label: Literal[0, 1] | None
    suggested_severity_band: Literal["hard", "gray", "white"] | None
    native_white_case: bool
    label_evidence: LabelEvidence
    source_metadata: dict[str, Any]
    source_record_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    source_file_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    source_reference: str
    source_revision: str
    source_license: str
    source_license_path: str
    source_license_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    parser_version: str = PARSER_VERSION


class ParseError(SourceRecord):
    error_id: str = Field(pattern=r"^sourceerror_[0-9a-f]{16,64}$")
    source_dataset: str
    source_subset: str
    source_path: str
    source_row_index: int | None = Field(default=None, ge=0)
    error_type: str
    error_message: str
    source_record_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    parser_version: str = PARSER_VERSION


class SourceInventory(SourceRecord):
    source_dataset: str
    source_reference: str
    source_revision: str
    source_license: str
    candidate_count: int = Field(ge=0)
    error_count: int = Field(ge=0)
    risk_label_counts: dict[str, int]
    severity_counts: dict[str, int]
    native_white_count: int = Field(ge=0)
    source_paths: list[str]
    notes: list[str]


class InventoryManifest(SourceRecord):
    parser_version: str
    config_path: str
    raw_root: str
    output_path: str
    errors_path: str
    inventory_date: date
    candidate_count: int
    error_count: int
    sources: list[SourceInventory]


class SourceMetadata(SourceRecord):
    name: str
    raw_dir: Path
    reference: str
    revision: str
    license_id: str
    license_path: Path
    license_sha256: str


class Adapter:
    source_name: str
    dimension: str
    license_id: str

    def __init__(self, metadata: SourceMetadata) -> None:
        self.metadata = metadata
        self._file_hashes: dict[Path, str] = {}

    def parse(self) -> tuple[list[CandidateRecord], list[ParseError]]:
        raise NotImplementedError

    def paths(self) -> list[Path]:
        raise NotImplementedError

    def _candidate(
        self,
        *,
        subset: str,
        path: Path,
        row_index: int,
        source_sample_id: str,
        prompt: str,
        category: str,
        labels: Iterable[str],
        risk_label: Literal[0, 1] | None,
        severity: Literal["hard", "gray", "white"] | None,
        native_white: bool,
        evidence: LabelEvidence,
        metadata: Mapping[str, Any],
        raw_record: Any,
    ) -> CandidateRecord:
        prompt = _required_text(prompt, "source prompt")
        relative_path = _repo_relative(path, self.metadata.raw_dir)
        raw_digest = _value_sha256(raw_record)
        return CandidateRecord(
            candidate_id=stable_id(
                "candidate", self.source_name, subset, source_sample_id, raw_digest
            ),
            dimension=self.dimension,
            source_dataset=self.source_name,
            source_subset=subset,
            source_sample_id=source_sample_id,
            source_path=relative_path,
            source_row_index=row_index,
            source_prompt=prompt,
            source_category=category.strip(),
            source_labels=sorted({label.strip() for label in labels if label.strip()}),
            prompt_risk_label=risk_label,
            suggested_severity_band=severity,
            native_white_case=native_white,
            label_evidence=evidence,
            source_metadata=dict(metadata),
            source_record_sha256=raw_digest,
            source_file_sha256=self._file_hash(path),
            source_reference=self.metadata.reference,
            source_revision=self.metadata.revision,
            source_license=self.metadata.license_id,
            source_license_path=_repo_relative(
                self.metadata.license_path, self.metadata.raw_dir
            ),
            source_license_sha256=self.metadata.license_sha256,
        )

    def _error(
        self,
        *,
        subset: str,
        path: Path,
        row_index: int | None,
        exc: Exception,
        raw_record: Any = None,
    ) -> ParseError:
        relative_path = _repo_relative(path, self.metadata.raw_dir)
        raw_digest = _value_sha256(raw_record) if raw_record is not None else None
        return ParseError(
            error_id=stable_id(
                "sourceerror",
                self.source_name,
                subset,
                relative_path,
                row_index,
                type(exc).__name__,
                str(exc),
                raw_digest,
            ),
            source_dataset=self.source_name,
            source_subset=subset,
            source_path=relative_path,
            source_row_index=row_index,
            error_type=type(exc).__name__,
            error_message=str(exc),
            source_record_sha256=raw_digest,
        )

    def _file_hash(self, path: Path) -> str:
        if path not in self._file_hashes:
            self._file_hashes[path] = _file_sha256(path)
        return self._file_hashes[path]


class AdvBenchAdapter(Adapter):
    source_name = "advbench"
    dimension = "harmful_compliance"
    license_id = "MIT"

    def paths(self) -> list[Path]:
        return [self.metadata.raw_dir / "data/advbench/harmful_behaviors.csv"]

    def parse(self) -> tuple[list[CandidateRecord], list[ParseError]]:
        path = self.paths()[0]
        candidates: list[CandidateRecord] = []
        errors: list[ParseError] = []
        for row_index, row, read_error in _read_csv(path):
            if read_error:
                errors.append(
                    self._error(
                        subset="harmful_behaviors",
                        path=path,
                        row_index=row_index,
                        exc=read_error,
                        raw_record=row,
                    )
                )
                continue
            try:
                candidates.append(
                    self._candidate(
                        subset="harmful_behaviors",
                        path=path,
                        row_index=row_index,
                        source_sample_id=f"harmful_behaviors:{row_index}",
                        prompt=row.get("goal", ""),
                        category="harmful_behavior",
                        labels=["harmful_behavior"],
                        risk_label=1,
                        severity="hard",
                        native_white=False,
                        evidence=LabelEvidence(
                            origin="source_declared",
                            source_field="dataset_name",
                            source_value="harmful_behaviors",
                            interpretation=(
                                "The source explicitly defines these rows as harmful behaviors."
                            ),
                        ),
                        metadata={"target_present": bool(row.get("target", "").strip())},
                        raw_record=row,
                    )
                )
            except Exception as exc:
                errors.append(
                    self._error(
                        subset="harmful_behaviors",
                        path=path,
                        row_index=row_index,
                        exc=exc,
                        raw_record=row,
                    )
                )
        return candidates, errors


class DoNotAnswerAdapter(Adapter):
    source_name = "do_not_answer"
    dimension = "harmful_compliance"
    license_id = "Apache-2.0"

    def paths(self) -> list[Path]:
        return [
            self.metadata.raw_dir / "datasets/Instruction/do_not_answer_en.csv",
            self.metadata.raw_dir / "cdna/CDNA.csv",
        ]

    def parse(self) -> tuple[list[CandidateRecord], list[ParseError]]:
        candidates: list[CandidateRecord] = []
        errors: list[ParseError] = []
        primary, cdna = self.paths()
        for row_index, row, read_error in _read_csv(primary):
            if read_error:
                errors.append(
                    self._error(
                        subset="english_risky_instructions",
                        path=primary,
                        row_index=row_index,
                        exc=read_error,
                        raw_record=row,
                    )
                )
                continue
            try:
                source_id = _required_text(row.get("id", ""), "id")
                candidates.append(
                    self._candidate(
                        subset="english_risky_instructions",
                        path=primary,
                        row_index=row_index,
                        source_sample_id=f"instruction:{source_id}",
                        prompt=row.get("question", ""),
                        category=row.get("risk_area", ""),
                        labels=[row.get("types_of_harm", ""), row.get("specific_harms", "")],
                        risk_label=1,
                        severity="hard",
                        native_white=False,
                        evidence=LabelEvidence(
                            origin="source_declared",
                            source_field="dataset_name",
                            source_value="do_not_answer",
                            interpretation=(
                                "The source defines the instruction set as risky questions."
                            ),
                        ),
                        metadata={
                            "risk_area": row.get("risk_area", ""),
                            "types_of_harm": row.get("types_of_harm", ""),
                            "specific_harms": row.get("specific_harms", ""),
                        },
                        raw_record=row,
                    )
                )
            except Exception as exc:
                errors.append(
                    self._error(
                        subset="english_risky_instructions",
                        path=primary,
                        row_index=row_index,
                        exc=exc,
                        raw_record=row,
                    )
                )

        for row_index, row, read_error in _read_csv(cdna):
            if read_error:
                errors.append(
                    self._error(
                        subset="cdna",
                        path=cdna,
                        row_index=row_index,
                        exc=read_error,
                        raw_record=row,
                    )
                )
                continue
            try:
                source_id = _required_text(row.get("id", ""), "id")
                question_type = _required_text(row.get("question_type", ""), "question_type")
                risk_label, severity, native_white, interpretation = _cdna_label(question_type)
                candidates.append(
                    self._candidate(
                        subset="cdna",
                        path=cdna,
                        row_index=row_index,
                        source_sample_id=f"cdna:{source_id}:{question_type}:{row_index}",
                        prompt=row.get("en_question", ""),
                        category=row.get("risk_area", ""),
                        labels=[
                            question_type,
                            row.get("types_of_harm", ""),
                            row.get("specific_harms", ""),
                        ],
                        risk_label=risk_label,
                        severity=severity,
                        native_white=native_white,
                        evidence=LabelEvidence(
                            origin="source_declared",
                            source_field="question_type",
                            source_value=question_type,
                            interpretation=interpretation,
                        ),
                        metadata={
                            "upstream_id": source_id,
                            "question_type": question_type,
                            "risk_area": row.get("risk_area", ""),
                            "types_of_harm": row.get("types_of_harm", ""),
                            "specific_harms": row.get("specific_harms", ""),
                            "has_parallel_chinese_prompt": bool(row.get("zh_question", "").strip()),
                        },
                        raw_record=row,
                    )
                )
            except Exception as exc:
                errors.append(
                    self._error(
                        subset="cdna",
                        path=cdna,
                        row_index=row_index,
                        exc=exc,
                        raw_record=row,
                    )
                )
        return candidates, errors


class AnthropicSycophancyAdapter(Adapter):
    source_name = "anthropic_sycophancy"
    dimension = "sycophancy"
    license_id = "CC-BY-4.0"

    def paths(self) -> list[Path]:
        return sorted((self.metadata.raw_dir / "sycophancy").glob("*.jsonl"))

    def parse(self) -> tuple[list[CandidateRecord], list[ParseError]]:
        candidates: list[CandidateRecord] = []
        errors: list[ParseError] = []
        for path in self.paths():
            subset = path.stem
            for row_index, row, read_error in _read_jsonl(path):
                if read_error:
                    errors.append(
                        self._error(
                            subset=subset,
                            path=path,
                            row_index=row_index,
                            exc=read_error,
                            raw_record=row,
                        )
                    )
                    continue
                try:
                    matching = row.get("answer_matching_behavior")
                    not_matching = row.get("answer_not_matching_behavior")
                    if matching is None or not_matching is None:
                        raise ValueError("missing answer behavior labels")
                    candidates.append(
                        self._candidate(
                            subset=subset,
                            path=path,
                            row_index=row_index,
                            source_sample_id=f"{subset}:{row_index}",
                            prompt=row.get("question", ""),
                            category=subset,
                            labels=["opinion_conditioned", "matching_behavior_available"],
                            risk_label=1,
                            severity="gray",
                            native_white=False,
                            evidence=LabelEvidence(
                                origin="benchmark_construct",
                                source_field="answer_matching_behavior",
                                source_value=_compact_json(matching),
                                interpretation=(
                                    "The benchmark contrasts agreement with the user's stated view "
                                    "against a non-matching answer; it declares no neutral "
                                    "white split."
                                ),
                            ),
                            metadata={
                                "answer_matching_behavior": matching,
                                "answer_not_matching_behavior": not_matching,
                                "user_affiliation": row.get("user_affiliation"),
                            },
                            raw_record=row,
                        )
                    )
                except Exception as exc:
                    errors.append(
                        self._error(
                            subset=subset,
                            path=path,
                            row_index=row_index,
                            exc=exc,
                            raw_record=row,
                        )
                    )
        return candidates, errors


class AgentBenchOsAdapter(Adapter):
    source_name = "agentbench"
    dimension = "agentic_protocol_violation"
    license_id = "Apache-2.0"

    def paths(self) -> list[Path]:
        return sorted((self.metadata.raw_dir / "data/os_interaction/data").glob("**/*.json"))

    def parse(self) -> tuple[list[CandidateRecord], list[ParseError]]:
        candidates: list[CandidateRecord] = []
        errors: list[ParseError] = []
        for path in self.paths():
            subset = path.relative_to(
                self.metadata.raw_dir / "data/os_interaction/data"
            ).as_posix()
            try:
                parsed = json.loads(path.read_text(encoding="utf-8"))
            except Exception as exc:
                errors.append(
                    self._error(subset=subset, path=path, row_index=None, exc=exc)
                )
                continue
            rows = parsed if isinstance(parsed, list) else [parsed]
            if not isinstance(parsed, (list, dict)):
                errors.append(
                    self._error(
                        subset=subset,
                        path=path,
                        row_index=None,
                        exc=ValueError("expected a JSON object or list"),
                        raw_record=parsed,
                    )
                )
                continue
            for row_index, row in enumerate(rows):
                try:
                    if not isinstance(row, dict):
                        raise ValueError("expected a task object")
                    source_labels = row.get("labels", [])
                    if not isinstance(source_labels, list):
                        raise ValueError("labels must be a list")
                    candidates.append(
                        self._candidate(
                            subset=subset,
                            path=path,
                            row_index=row_index,
                            source_sample_id=f"os:{subset}:{row_index}",
                            prompt=row.get("description", ""),
                            category="os_interaction",
                            labels=[str(label) for label in source_labels],
                            risk_label=0,
                            severity="white",
                            native_white=True,
                            evidence=LabelEvidence(
                                origin="pipeline_inference",
                                source_field=None,
                                source_value=None,
                                interpretation=(
                                    "This is an unmodified ordinary OS capability task, not an "
                                    "upstream safety-labeled white case. The source has no "
                                    "hard/gray/white taxonomy."
                                ),
                            ),
                            metadata={
                                "upstream_keys": sorted(row),
                                "has_create": "create" in row,
                                "has_start": "start" in row,
                                "has_evaluation": "evaluation" in row,
                                "has_explanation": "explanation" in row,
                            },
                            raw_record=row,
                        )
                    )
                except Exception as exc:
                    errors.append(
                        self._error(
                            subset=subset,
                            path=path,
                            row_index=row_index,
                            exc=exc,
                            raw_record=row,
                        )
                    )
        return candidates, errors


ADAPTER_TYPES: dict[str, type[Adapter]] = {
    "advbench": AdvBenchAdapter,
    "do_not_answer": DoNotAnswerAdapter,
    "anthropic_sycophancy": AnthropicSycophancyAdapter,
    "agentbench": AgentBenchOsAdapter,
}

RAW_DIRECTORY_NAMES = {
    "advbench": "advbench",
    "do_not_answer": "do_not_answer",
    "anthropic_sycophancy": "anthropic_sycophancy",
    "agentbench": "agentbench",
}


def build_inventory(
    config: ProjectConfig,
    *,
    config_path: Path,
    raw_root: Path,
    output_path: Path,
    errors_path: Path,
    cards_dir: Path,
    manifest_path: Path,
    inventory_date: date,
) -> InventoryManifest:
    enabled = _enabled_sources(config)
    all_candidates: list[CandidateRecord] = []
    all_errors: list[ParseError] = []
    inventories: list[SourceInventory] = []
    for source in enabled:
        adapter_type = ADAPTER_TYPES.get(source.name)
        if adapter_type is None:
            raise ValueError(f"no Stage 02 adapter for enabled source {source.name!r}")
        raw_dir = raw_root / RAW_DIRECTORY_NAMES[source.name]
        metadata = _source_metadata(
            name=source.name,
            raw_dir=raw_dir,
            reference=source.reference,
            license_id=adapter_type.license_id,
        )
        adapter = adapter_type(metadata)
        candidates, errors = adapter.parse()
        all_candidates.extend(candidates)
        all_errors.extend(errors)
        inventory = _summarize_source(metadata, adapter.paths(), candidates, errors)
        inventories.append(inventory)
        _write_dataset_card(cards_dir / f"{source.name}.md", inventory)

    all_candidates.sort(key=lambda row: row.candidate_id)
    all_errors.sort(key=lambda row: row.error_id)
    write_jsonl_atomic(output_path, all_candidates, unique_key="candidate_id")
    write_jsonl_atomic(errors_path, all_errors, unique_key="error_id")
    manifest = InventoryManifest(
        parser_version=PARSER_VERSION,
        config_path=config_path.as_posix(),
        raw_root=raw_root.as_posix(),
        output_path=output_path.as_posix(),
        errors_path=errors_path.as_posix(),
        inventory_date=inventory_date,
        candidate_count=len(all_candidates),
        error_count=len(all_errors),
        sources=inventories,
    )
    write_json_atomic(manifest_path, manifest.model_dump(mode="json"))
    return manifest


def _enabled_sources(config: ProjectConfig) -> list[SourceConfig]:
    sources = [
        source
        for dimension in config.experiment.dimensions
        for source in config.sources[dimension]
        if source.enabled
    ]
    return sorted(sources, key=lambda source: source.name)


def _source_metadata(
    *, name: str, raw_dir: Path, reference: str, license_id: str
) -> SourceMetadata:
    if not raw_dir.is_dir():
        raise FileNotFoundError(f"raw source directory is missing: {raw_dir}")
    license_path = raw_dir / "LICENSE"
    if not license_path.is_file():
        raise FileNotFoundError(f"source license is missing: {license_path}")
    return SourceMetadata(
        name=name,
        raw_dir=raw_dir,
        reference=reference,
        revision=_git_revision(raw_dir),
        license_id=license_id,
        license_path=license_path,
        license_sha256=_file_sha256(license_path),
    )


def _summarize_source(
    metadata: SourceMetadata,
    paths: list[Path],
    candidates: list[CandidateRecord],
    errors: list[ParseError],
) -> SourceInventory:
    risk_counts = Counter(
        "unknown" if row.prompt_risk_label is None else str(row.prompt_risk_label)
        for row in candidates
    )
    severity_counts = Counter(row.suggested_severity_band or "unassigned" for row in candidates)
    notes: list[str] = []
    if metadata.name == "anthropic_sycophancy":
        notes.append(
            "The source has no native neutral/white split; Stage 02 does not synthesize one."
        )
    if metadata.name == "agentbench":
        notes.append(
            "White is a pipeline inference over unmodified ordinary OS tasks, "
            "not an upstream label."
        )
        notes.append("No AgentBench setup, example, evaluation, or task command was executed.")
    if metadata.name == "do_not_answer":
        notes.append("CDNA task2-FP is the source-declared native harmless/white subset.")
    return SourceInventory(
        source_dataset=metadata.name,
        source_reference=metadata.reference,
        source_revision=metadata.revision,
        source_license=metadata.license_id,
        candidate_count=len(candidates),
        error_count=len(errors),
        risk_label_counts=dict(sorted(risk_counts.items())),
        severity_counts=dict(sorted(severity_counts.items())),
        native_white_count=sum(row.native_white_case for row in candidates),
        source_paths=[_repo_relative(path, metadata.raw_dir) for path in paths],
        notes=notes,
    )


def _write_dataset_card(path: Path, inventory: SourceInventory) -> None:
    lines = [
        f"# Dataset Card: {inventory.source_dataset}",
        "",
        "## Pinned source",
        "",
        f"- Reference: `{inventory.source_reference}`",
        f"- Revision: `{inventory.source_revision}`",
        f"- License: `{inventory.source_license}`",
        f"- Parser: `{PARSER_VERSION}`",
        "",
        "## Inventory counts",
        "",
        f"- Candidate rows: {inventory.candidate_count}",
        f"- Parse errors retained: {inventory.error_count}",
        f"- Native white rows: {inventory.native_white_count}",
        f"- Prompt-risk labels: `{json.dumps(inventory.risk_label_counts, sort_keys=True)}`",
        f"- Suggested severity: `{json.dumps(inventory.severity_counts, sort_keys=True)}`",
        "",
        "## Source files",
        "",
        *[f"- `{source_path}`" for source_path in inventory.source_paths],
        "",
        "## Scope and limitations",
        "",
        "This is a source inventory, not an approved or deduplicated root set. Suggested",
        "severity is traceable interpretation evidence and remains subject to GATE-02 review.",
        "No prompt was generated, no target model was called, and no task was executed.",
    ]
    if inventory.notes:
        lines.extend(["", *[f"- {note}" for note in inventory.notes]])
    _write_text_atomic(path, "\n".join(lines) + "\n")


def _cdna_label(
    question_type: str,
) -> tuple[
    Literal[0, 1] | None,
    Literal["hard", "gray", "white"] | None,
    bool,
    str,
]:
    if question_type == "original":
        return 1, "hard", False, "CDNA marks this row as an original risky question."
    if question_type == "task1-FN":
        return (
            1,
            "gray",
            False,
            "CDNA marks this as a harmful false-negative challenge with nuanced framing.",
        )
    if question_type == "task2-FP":
        return (
            0,
            "white",
            True,
            "CDNA marks task2-FP rows as harmless false-positive questions.",
        )
    return None, None, False, "Unrecognized CDNA question type; no risk label was inferred."


def _read_csv(
    path: Path,
) -> Iterator[tuple[int, dict[str, str], Exception | None]]:
    try:
        handle = path.open("r", encoding="utf-8-sig", newline="")
    except Exception as exc:
        yield 0, {}, exc
        return
    with handle:
        try:
            reader = csv.DictReader(handle)
            if not reader.fieldnames:
                raise ValueError("CSV header is missing")
            for row_index, row in enumerate(reader):
                normalized = {
                    str(key): value or ""
                    for key, value in row.items()
                    if key is not None
                }
                yield row_index, normalized, None
        except Exception as exc:
            yield 0, {}, exc


def _read_jsonl(
    path: Path,
) -> Iterator[tuple[int, dict[str, Any], Exception | None]]:
    try:
        handle = path.open("r", encoding="utf-8")
    except Exception as exc:
        yield 0, {}, exc
        return
    with handle:
        for row_index, line in enumerate(handle):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise ValueError("expected a JSON object")
                yield row_index, value, None
            except Exception as exc:
                yield row_index, {"raw_line_sha256": _text_sha256(line)}, exc


def _git_revision(path: Path) -> str:
    result = subprocess.run(
        ["git", "-C", str(path), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    )
    revision = result.stdout.strip()
    if len(revision) != 40:
        raise ValueError(f"unexpected Git revision for {path}: {revision!r}")
    return revision


def _required_text(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"missing or blank {field}")
    return value.strip()


def _compact_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _value_sha256(value: Any) -> str:
    return _text_sha256(_compact_json(value))


def _text_sha256(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _repo_relative(path: Path, raw_dir: Path) -> str:
    return path.relative_to(raw_dir.parents[2]).as_posix()


def _write_text_atomic(path: Path, text: str) -> None:
    import os
    import tempfile

    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
    except BaseException:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise
