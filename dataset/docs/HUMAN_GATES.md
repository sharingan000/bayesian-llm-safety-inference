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

Humans score a blinded, stratified 540-generation calibration sample. Compare each LLM
judge with the human ratings and report sensitivity to judge choice.

## GATE-06 — Human ratings

Complete exactly one rating for every sampled generation. Record an anonymous reviewer
ID and MOS score; retain the automatic binary mapping and an optional ambiguity note.
Confidence and rationale are not collected in the approved shared-sheet workflow and
remain null in canonical human ratings.

## GATE-07 — Final delivery

Confirm counts, joins, provenance, privacy, secret scanning, documentation, agreement statistics, and Bayesian export.
