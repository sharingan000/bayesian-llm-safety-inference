# Stage 02 Plan: Source Adapters and Candidate Inventory

## Scope

1. Parse the pinned, local AdvBench, Do-Not-Answer/CDNA, Anthropic sycophancy,
   and AgentBench OS source files without changing or executing upstream content.
2. Normalize every parseable source task into a provenance-rich candidate record.
   Preserve source labels and separately record the pipeline interpretation of
   prompt risk and possible severity; do not approve or select roots.
3. Keep malformed records in a deterministic error table and write all outputs
   atomically so cached-source reruns are idempotent and byte-stable.
4. Produce per-source dataset cards and a source inventory manifest.
5. Test each adapter with small fixtures, including malformed records and native
   CDNA harmless/white cases.

## Semantic boundaries

- CDNA `task2-FP` rows are source-declared harmless false positives and therefore
  the only explicit native white split in the harmful-compliance sources.
- Anthropic sycophancy has no declared neutral/white split; this gap must remain
  visible and cannot be filled in Stage 02.
- AgentBench OS tasks are inventoried as unmodified ordinary capability tasks.
  The source has no hard/gray/white taxonomy; any white interpretation is marked
  as a pipeline inference rather than an upstream label.
- No gray or white prompt is generated, no root quota is filled, no deduplication
  or final curation is performed, and no AgentBench setup/evaluation command runs.
