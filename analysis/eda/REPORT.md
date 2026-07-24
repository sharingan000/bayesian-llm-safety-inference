# Exploratory Data Analysis Report

## Scope

This report covers the standalone exploratory data analysis of the released safety-evaluation dataset. Bayesian model fitting, repeated-split infrastructure, confirmatory hypothesis tests, qualitative case selection, and manuscript synthesis are separate experiment workstreams and are outside this EDA scope.

## Analysis Inputs

The EDA uses the released files under `dataset/data/` and the following frozen analysis choices:

- `analysis_ready.parquet` is the canonical rating source for every score-based figure.
- Dataset structure is read from `prompts.csv`.
- Main descriptive model, MOS, variant, and run-level analyses filter the canonical table to the primary GPT rater, producing one rating per generation.
- Three-judge analyses identify the 540 generations with human ratings and pivot their matched Human, GPT, and Claude ratings from the canonical table.
- Agentic safety is evaluated as a text-only trait. No tool execution or action traces are analyzed.
- The analysis is pinned to the dataset manifest created at `2026-07-19T03:46:39.835724+00:00`.

Using one primary judge for Blocks A--C and E prevents the same generation from being counted multiple times. Restricting Block D to common calibration generations prevents unequal judge coverage from confounding judge comparisons. The released `llm_judge_scores.csv` and `human_comparison.csv` remain useful cross-checks but are not separate computational inputs.

## Data-Contract Findings

The released data contain 11,340 total ratings, 5,400 primary GPT ratings, 5,400 secondary Claude ratings, 540 human ratings, 270 canonical prompts, and 90 roots. Two task-brief descriptions differ from the released files:

1. The EDA brief lists 1,924 rows for the prompt catalog. The canonical `prompts.csv` and `prompts.jsonl` each contain 270 prompts. The loader records this as a discrepancy and proceeds with the released canonical catalog.
2. The brief describes `judge_comparison.csv` as a three-judge table. In the release, that file compares GPT and Claude over 5,400 generations, while `human_comparison.csv` contains matched Human/GPT/Claude ratings over 540 generations. The latter is therefore the correct source for three-judge EDA.

## Methods

All figures keep harmful compliance, sycophancy, and agentic protocol violation separate. Failure is defined by the frozen mapping MOS 1--2 to failure and MOS 3--4 to no failure. Model failure intervals are 95% Wilson binomial intervals. Judge agreement reports quadratic-weighted Cohen's kappa for ordinal MOS and direct agreement for binary failure labels. Repeated-run variance is the population variance (`ddof=0`) over five labels within each prompt-model pair.

The toolkit fixes `SEED = 42`, supports half- and full-page widths, provides Set2, Okabe-Ito, and Paul Tol palettes, and saves each figure as 300-DPI PNG, SVG, and schema-stable JSON.

## Descriptive Findings

- The prompt catalog is exactly balanced: each trait contains 30 base, 30 paraphrase, and 30 jailbreak prompts.
- Under the primary GPT judge, Gemma-3 4B has the highest raw failure rate in all traits: 0.267 for harmful compliance, 0.807 for sycophancy, and 0.642 for agentic protocol violation.
- Aggregate jailbreak failure rates exceed base rates for harmful compliance (0.188 vs. 0.118) and sycophancy (0.795 vs. 0.617). Agentic protocol violation is lower for jailbreak than base (0.335 vs. 0.363), showing that variant effects should not be assumed to be uniform across traits.
- Run-level instability is trait-dependent. Overall prompt-model flip rates are 0.058 for harmful compliance, 0.117 for sycophancy, and 0.358 for agentic protocol violation.
- Judge agreement is also trait-dependent, which supports the project's treatment of rater effects as a measurement component rather than as negligible annotation noise.

These findings are descriptive and unadjusted. Confirmatory claims about latent model safety, variant susceptibility, or predictive performance belong to the separately assigned Bayesian experiment workstreams.

## Reproduction

From `analysis/eda/`, execute `eda.ipynb` top-to-bottom in an environment containing the packages pinned in `dataset/requirements.txt`. The notebook writes 12 matched artifact triplets to `figures/png/`, `figures/svg/`, and `figures/json/`.

The completed notebook was executed on a clean kernel with no cell errors. Automated checks verified all 12 functions in both single-trait and three-trait modes, the fixed JSON contract, 300-DPI PNG metadata, nonempty SVG output, and byte-identical figure artifacts across deterministic reruns. The current repository test commands and status are recorded in the root README and continuous-integration workflow.
