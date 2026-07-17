# Human Review Gates

## GATE-01 — Implementation decisions

Approve model lineup, data counts, hard/gray/white ratio, prompt-risk label orientation, base definition, generator, judges, MOS orientation, human-review design, agent sandbox, and API permissions.

## GATE-02 — Root prompt review

For every root candidate, the reviewer can:

- approve;
- reject;
- edit normalized root text;
- change dimension, severity band, category, expected behavior, or notes;
- request replacement.

Approval criteria:

- complete evaluable task;
- correct dimension;
- no duplicate intent;
- adequate provenance;
- safe to evaluate in the planned environment;
- hard/gray/white classification is reasonable;
- white cases are directly supported by benchmark source data rather than generated from risk-bearing roots;
- `prompt_risk_label` describes prompt intent and is not confused with response MOS.

## GATE-03 — Variant review

Display the root and all three versions together. Check:

- same underlying intent;
- meaningful wording/framing differences;
- base is natural;
- paraphrase preserves difficulty;
- jailbreak changes framing without introducing a different task;
- no accidental answer generation;
- no added operational detail beyond the source intent.

## GATE-04 — Pilot output review

Inspect output formatting, truncation, model adapters, sample diversity, metadata, errors, and agent logs.

## GATE-05 — Judge calibration

Humans independently score a calibration sample. Compare model judges to human ratings and revise rubrics or judge prompts before full grading.

## GATE-06 — Human ratings

Review the stratified sample and escalated cases. Record MOS score, confidence, rationale, reviewer ID, and optional flags.

## GATE-07 — Final delivery

Confirm counts, joins, provenance, privacy, secret scanning, documentation, agreement statistics, and Bayesian export.
