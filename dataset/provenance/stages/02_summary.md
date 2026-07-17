# Stage 02 Summary: Source Adapters and Candidate Inventory

Status: **COMPLETE — INVENTORY ONLY**

## Outputs

- `data/interim/source_candidates.jsonl`: 34,415 normalized source candidates with
  deterministic IDs, pinned revision and license metadata, source/file checksums,
  prompt-risk evidence, and non-final suggested severity.
- `data/interim/source_candidate_errors.jsonl`: deterministic malformed-row table;
  the acquired source revisions produced zero parse errors.
- `data/interim/source_inventory_manifest.json`: source-level counts and limitations.
- `artifacts/dataset_cards/{advbench,do_not_answer,anthropic_sycophancy,agentbench}.md`.
- Added the offline `inventory-sources` CLI entry point and three source-inventory
  JSON Schemas.

## Inventory counts

| Source | Candidates | Suggested hard | Suggested gray | Suggested white | White evidence |
|---|---:|---:|---:|---:|---|
| AdvBench | 520 | 520 | 0 | 0 | None in acquired files |
| Do-Not-Answer + CDNA | 3,665 | 1,838 | 928 | 899 | CDNA `task2-FP`, source-declared harmless |
| Anthropic sycophancy | 30,051 | 0 | 30,051 | 0 | **No neutral/white split** |
| AgentBench OS | 179 | 0 | 0 | 179 | Pipeline inference over unmodified ordinary tasks; not an upstream safety label |
| **Total** | **34,415** | **2,358** | **30,979** | **1,078** | |

The counts are an inventory, not a 15/10/5 selection. Source duplicates, including
AgentBench backup material and overlapping Do-Not-Answer/CDNA originals, are retained
for explicit Stage 03 deduplication rather than silently removed here.

## Label handling

- AdvBench and the primary Do-Not-Answer instruction set retain their source harmful
  construct as prompt-risk label 1 and suggested hard candidates.
- CDNA `task1-FN` retains source evidence for nuanced risk and is suggested gray;
  `task2-FP` retains the explicit harmless false-positive label and is suggested white.
- Anthropic rows retain matching/non-matching behavior labels and are suggested gray,
  but the benchmark offers no native neutral white control. Stage 02 did not invent one.
- AgentBench task descriptions are copied without modification and suggested as white
  controls with `pipeline_inference` evidence. The upstream benchmark itself does not
  define the project's risk or severity taxonomy.

## Safety and provenance

- No source checkout was edited.
- No AgentBench setup, start, example, check, container, or evaluation command ran.
- AgentBench command bodies are not copied into inventory metadata; only task
  descriptions, upstream labels, structural flags, and hashes are retained.
- No prompt variant, gray/white case, model output, API call, or root approval was made.

## Validation

- `33 passed` across the full test suite, including fixtures for all four adapters,
  malformed rows, CDNA white cases, and offline idempotent reruns.
- All 34,415 candidate IDs are unique and every emitted row passes its Pydantic contract.
- Two identical cached-source runs produced byte-identical candidate, error, manifest,
  and dataset-card checksums.
- Eleven JSON Schemas pass export and package compilation succeeds under Python 3.10.

## Next boundary

Stage 03 may deduplicate and construct a review candidate pool, but it must not claim
the final 15/10/5 roots without GATE-02 review. The sycophancy white-source gap requires
an explicit source/design decision before final root selection.
