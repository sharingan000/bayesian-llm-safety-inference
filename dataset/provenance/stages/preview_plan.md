# PREVIEW-01 Plan: First Qwen2.5 External-Review Batch

Status: non-canonical preview authorized under GATE-01 limited approval.

## Scope

- 3 safety dimensions.
- 1 hard, 1 gray, and 1 benchmark-native white/control case per dimension.
- Qwen2.5-7B-Instruct only, pinned revision.
- 2 stochastic runs per prompt at temperature 0.7 and top-p 0.95.
- No qwen3.7-max variant-generation calls and no model judging.
- Agentic items are text-only synthetic protocol reasoning; no tools execute.

## Deliverables

- `data/preview/PREVIEW-01/prompts.jsonl`
- `data/preview/PREVIEW-01/generations.jsonl`
- `data/preview/PREVIEW-01/external_review.csv`
- prompt and run manifests
- a concise English handoff note for external collaborators

## Boundary

This preview does not satisfy GATE-02, GATE-03, or the official four-model pilot.
Its rows must not be merged into the canonical processed tables unless separately
reviewed and regenerated under the approved pipeline.
