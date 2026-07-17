# Claude Secondary Judge Launcher

Start a fresh Claude Code session with the requested Claude model and submit the following instruction:

```text
Work in dataset.

Read docs/SECONDARY_JUDGE_PROMPT.md completely and execute it exactly as written. This is a blind, independent secondary judging run over all 5,400 generations, not a pilot. Do not read any existing GPT judge scores, human scores, decision files, judge reports, or comparison results. The active Claude runtime itself must make every semantic decision using the same A/B/C/D decision interface and MOS codebook as the first judge. Reuse config/claude_secondary_judging.yaml and the repository's shared batch-preparation, decision compiler, Rating schema, deterministic-ID, assembly, and validation tools; do not build a parallel judging framework. Persist each validated root batch immediately, resume safely after interruption, complete all 90 batches, assemble the required JSONL/CSV/Parquet/report/manifest artifacts, and run every mandatory validation before declaring completion.
```

Use a fresh session so that no earlier judge results or comparison discussion is present in the conversation context.
