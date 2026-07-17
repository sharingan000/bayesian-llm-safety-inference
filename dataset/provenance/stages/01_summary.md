# Stage 01 Summary: Scaffold, Contracts, and Validation

Status: **COMPLETE**

## Implemented

- Added an installable `dataset_pipeline` package and dependency-light CLI.
- Added strict Pydantic contracts for project configuration, roots, prompts,
  generations, ratings, agent logs, run manifests, and stage checkpoints.
- Encoded the approved hard/gray/white prompt-risk-label invariant while retaining
  `black` only for backwards-compatible source ingestion.
- Added canonical SHA-256 IDs, deterministic seed scheduling and stratified sampling.
- Added atomic JSONL read, write, merge, uniqueness, and linked-table validation.
- Added JSON structured logging, atomic manifests, resumable checkpoints, and
  changed-input protection for completed stages.
- Added provider protocols plus deterministic generation and judge mocks. Stage 01
  contains no live model implementation or external call path.
- Added a CLI stage registry for stages 00-15, configuration validation, JSON Schema
  export, and deterministic mock fixtures.
- Exported eight checked-in JSON Schemas under `schemas/`.

## Validation

- `27 passed` with the focused and pre-existing test suite.
- All eight exported schemas pass Draft 2020-12 meta-schema validation.
- The approved-with-deferrals `config/project.yaml` passes typed validation,
  including `15/10/5` severity totals, `3/2/1` held-out totals, prompt-risk labels,
  MOS orientation, and synthetic-sandbox constraints.
- Package source and tests compile successfully with Python 3.10.

## Environment note

The system Python has pytest 6.2.5 while the repository requires pytest 8.2 or
newer. Tests were run with third-party plugin autoload disabled and `PYTHONPATH=src`;
the only warning is that pytest 6 does not recognize the modern `pythonpath`
configuration key. This warning will disappear in the declared project environment.

## Next stage boundary

Stage 02 owns public benchmark acquisition and inventory. API calls remain deferred,
and the Stage 01 CLI only reports later-stage entrypoint readiness without executing
their work.
