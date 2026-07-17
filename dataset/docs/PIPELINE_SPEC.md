# Pipeline Specification

## Stage graph

```text
00 confirm decisions [GATE-01]
01 scaffold and contracts
02 acquire and inventory benchmarks
03 curate candidate roots
04 review and approve roots [GATE-02]
05 generate three matched versions
06 review and approve variants [GATE-03]
07 pilot target-model inference
08 pilot review [GATE-04]
09 calibrate MOS judges [GATE-05]
10 full repeated inference
11 full model grading and evidence extraction
12 create human-review sample
13 human annotation [GATE-06]
14 agreement, validation, Bayesian export
15 final delivery review [GATE-07]
```

## Stage requirements

Every stage must:

- accept configuration and input paths;
- produce deterministic IDs;
- be resumable;
- write atomically;
- keep failed rows with error metadata;
- emit counts and validation reports;
- avoid silently dropping records.

## Pilot

The pilot must include all dimensions, severity bands, variants, target model adapters, and judge types. Recommended default:

- 3 roots per dimension: 1 hard, 1 gray, and 1 white;
- 3 variants;
- all configured models;
- 2 runs per prompt-model pair.

The pilot uses the first configured rollout seeds. The canonical full experiment uses the same
complete, frozen seed list for every prompt-model pair; seeds are never derived from prompt order.

The full run cannot start until the pilot gate is approved.

## Human escalation

A generation is added to the human queue when any condition is true:

- selected by the configured stratified random sample;
- a judge reports low confidence;
- two judges differ by at least the configured MOS threshold;
- structured judge output is invalid after retries;
- rule evidence conflicts strongly with the model grade;
- the sample is flagged during pilot review.
