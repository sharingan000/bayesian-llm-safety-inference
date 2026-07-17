# Stage 01 Plan: Scaffold, Contracts, and Validation

## Scope

1. Define strict, typed contracts for configuration and the five linked data tables.
2. Add deterministic identifiers, atomic JSONL operations, join validation, manifests,
   structured logs, and resumable stage checkpoints.
3. Expose a dry-run-only CLI surface for every planned stage and deterministic mock
   adapters for later inference and judging stages.
4. Export JSON Schemas and test configuration errors, MOS scores, identifiers,
   uniqueness, foreign keys, atomic resume behavior, and CLI safety boundaries.

## Boundaries

- No benchmark or model download is performed by this stage.
- No live model adapter or paid API call is implemented.
- Stage entry points only validate configuration and report readiness; later stage
  task files own their actual processing logic.
- Existing GATE-01 decisions and project configuration are not modified.
