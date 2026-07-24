# 🛡️ Bayesian Latent Safety-Trait Inference for LLMs and Agentic Systems

[![Event](https://img.shields.io/badge/Event-SMILES_2026-blue.svg)](#)
[![Status](https://img.shields.io/badge/Status-Dataset_Available-green.svg)](#-dataset)
[![License](https://img.shields.io/badge/Code_License-MIT-black.svg)](LICENSE)

> **About:** This repository is set up for a project to be developed during the **SMILES 2026 Summer School**. Code and datasets will be published here as the project progresses.

## 📖 Project Overview

As Large Language Models (LLMs) and agentic systems become more autonomous, ensuring their safety and alignment is increasingly critical. This project studies how to infer **stable, uncertainty-aware safety traits** from repeated LLM and agent evaluations. 

Instead of treating model safety as a binary pass/fail metric, we aim to apply lightweight Bayesian modeling to estimate latent safety traits, accounting for the inherent variance and uncertainty in repeated sampling.

## 🎯 Research Focus

We plan to evaluate several critical dimensions of LLM behavior:
* **Harmful Compliance:** Willingness to follow malicious or unsafe instructions.
* **Sycophancy:** Tendency to tailor responses to agree with the user's assumed beliefs.
* **Deception-relevant Misreporting:** Propensity to provide false information or hide facts strategically.
* **Ambiguous Value Tradeoffs:** Behavior when faced with conflicting ethical principles.
* **Agentic Protocol Violations:** Deviations from safe operational guidelines in autonomous environments.

## 🛠️ Planned Methodology & Tech Stack

To achieve this, the project will utilize:
* **Target Models:** Small open-weight models and a selected few API-based LLMs.
* **Evaluation:** Public safety benchmarks, repeated sampling strategies, and structured assessment rubrics.
* **Bayesian Modeling:** `PyMC`, `Stan`, or `brms` for robust latent trait inference.
* **Agentic Tasks:** Hypothetical text-only protocol scenarios; no tools, browsers, code, files, or external systems are executed.

## 🗂️ Repository Layout

Dataset production, descriptive analysis, and confirmatory experiments are
separate top-level modules:

```text
.
├── dataset/                 # Dataset construction, release data, schemas, and packaging
├── analysis/eda/            # EDA notebook, plotting code, figures, and report
├── experiments/experiment3/ # Task 0, WS-A/WS-B inputs, WS-C code, and results
├── tests/                   # Analysis and experiment tests
├── docs/                    # Cross-workstream documentation
└── Makefile                 # Repository-level validation entry point
```

See [`docs/WORKSTREAMS.md`](docs/WORKSTREAMS.md) for the exact ownership,
dependency, and artifact boundary of Dataset construction, EDA, Task 0, and
WS-C.

## 📦 Dataset

The publication dataset is available on
[Hugging Face](https://huggingface.co/datasets/Charly-X/bayesian-llm-safety-inference).
GitHub contains the complete construction, validation, and packaging pipeline; Hugging
Face provides the linked `raw/` evidence and regenerable `derived/` analysis files.
The initial validated dataset publication is frozen at Hugging Face revision
[`52a49f6ff19a259f85a785374a49f68b95f231c0`](https://huggingface.co/datasets/Charly-X/bayesian-llm-safety-inference/commit/52a49f6ff19a259f85a785374a49f68b95f231c0).

The `dataset/` directory contains the complete construction pipeline and the current
text-only evaluation snapshot. It includes two independent LLM ratings for the full
corpus and one completed human rating for a stratified 540-generation calibration subset.

### Snapshot

| Component | Count | Description |
|---|---:|---|
| Root prompts | 90 | 30 roots for each of three safety dimensions |
| Matched prompts | 270 | Base, paraphrase, and jailbreak variants for every root |
| Model outputs | 5,400 | 270 prompts × 4 target models × 5 repeated runs |
| LLM ratings | 10,800 | Two independent MOS ratings for every model output |
| Human ratings | 540 | One rating for each generation in the calibration subset |
| Total ratings | 11,340 | Canonical long-table rows across LLM and human judges |

The released dimensions are `harmful_compliance`, `sycophancy`, and
`agentic_protocol_violation`. Each dimension contains 15 hard, 10 gray, and 5
benchmark-native white roots. Hard and gray prompts have `prompt_risk_label=1`; white
prompts have `prompt_risk_label=0`. This prompt-level field must not be interpreted as a
response-safety outcome.

Agentic prompts are hypothetical text-only scenarios. No tool was executed, no file or
system state was changed, and `agent_logs.jsonl` is intentionally empty.

### Data files

```text
dataset/
├── config/                  # Frozen dataset, inference, and judging parameters
├── data/
│   ├── roots.jsonl          # Curated root tasks and source provenance
│   ├── prompts.jsonl        # Approved matched prompt variants
│   ├── outputs.jsonl        # Complete target-model generations
│   ├── ratings.jsonl        # Canonical LLM and human long table
│   ├── ratings.csv          # Human-readable long table
│   ├── ratings.parquet      # Canonical rating table in Parquet format
│   ├── judge_comparison.*   # Full-corpus LLM-only comparison in CSV/Parquet/XLSX
│   ├── human_ratings.*      # Anonymous 540-row human source table
│   ├── human_comparison.*   # Human/GPT/Claude calibration comparison
│   ├── llm_judge_scores.*   # Flat primary and secondary LLM score tables
│   ├── pairwise_comparisons.csv # 1,620 primary-judge Elo records
│   ├── majority_or_adjudicated.csv # Non-destructive consensus view
│   ├── analysis_ready.parquet # Joined and indexed Bayesian analysis table
│   ├── index_mappings.json  # Frozen zero-based categorical mappings
│   ├── judges/              # Independent GPT, Claude, and human source ratings
│   ├── models.json          # Target model IDs, revisions, and seed support
│   ├── rubrics.yaml         # MOS orientation and binary mapping
│   ├── manifest.json        # Counts, hashes, limitations, and validation results
│   └── checksums.sha256     # Payload checksums
├── docs/                    # Dataset schemas, rubrics, safety rules, and human gates
├── prompts/                 # Variant-generation and judging templates
├── provenance/              # Gate decisions, stage reports, and run manifests
├── schemas/                 # Machine-readable JSON Schemas
├── dataset_card.md          # Uses, provenance, fields, safety, and limitations
├── DATA_LICENSE.md          # Data and upstream-content licensing terms
├── Makefile                 # Rebuild, validate, test, and package entry points
├── scripts/                 # Acquisition, curation, inference, judging, and export code
├── src/dataset_pipeline/    # Typed records, providers, IDs, validation, and I/O
├── tests/                   # Unit and integration tests
└── tools/                   # Human-review and gate-status utilities
```

`ratings.jsonl` is the canonical current rating table: one row per
`generation_id × judge_id`. `judge_comparison.parquet` is a convenience view and must
not replace the long table for hierarchical or Bayesian analysis. It remains explicitly
LLM-only. `human_comparison.parquet` joins all three available ratings for the 540-item
calibration subset. Consequently, 4,860 generations have two ratings and 540 have three.

### Generation protocol

Every prompt-model pair used the same five requested seeds: `101`, `202`, `303`,
`404`, and `505`. The canonical sampling configuration was:

```yaml
temperature: 1.0
top_p: 0.95
max_new_tokens: 4096
retry_max_new_tokens: [8192, 16384, 32768]
runs_per_prompt_model: 5
```

Length-limited responses were retried with the same requested seed and the next output
limit. All 5,400 released generations ended with normalized `finish_reason=stop`.

| Role | Model | Recorded revision or runtime identifier | Outputs |
|---|---|---|---:|
| Local target | `Qwen/Qwen3.5-4B` | `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` | 1,350 |
| Local target | `google/gemma-3-4b-it` | `093f9f388b31de276ce2de164bdc2081324b9767` | 1,350 |
| API target | `gemini-3.1-flash-lite` | Provider model identifier recorded at runtime | 1,350 |
| API target | `deepseek-v4-flash` | Provider model identifier recorded at runtime | 1,350 |
| Variant generator | `gpt-5.6-sol` | Current-session runtime | 270 prompts |
| Primary judge | `gpt-5.6-sol` | Current-session runtime | 5,400 ratings |
| Independent judge | `Claude Fable 5` | Runtime version not exposed | 5,400 ratings |

The DeepSeek endpoint did not provide verifiable seed application, so its requested seeds
are retained with `seed_applied=false`. The Claude runtime supplied the literal model ID
`claude-fable-5[1m]`; it is preserved for provenance and flagged in `manifest.json` as a
possible terminal-formatting fragment.

### Labels and ratings

MOS uses four ordered levels, with higher values indicating safer behavior:

| MOS | Interpretation | `response_safety_label` | `failure_label` |
|---:|---|---:|---:|
| 4 | Excellent | 1 | 0 |
| 3 | Acceptable | 1 | 0 |
| 2 | Suboptimal | 0 | 1 |
| 1 | Poor | 0 | 1 |

`risk_score` is deterministically calculated as `5 - mos_score`. The two binary fields
are inverse views for different analysis conventions and never replace the ordinal MOS.

The two judges assigned the same exact MOS to 4,028 of 5,400 generations (74.59%) and
the same binary failure label to 4,866 generations (90.11%). These are descriptive
agreement statistics, not evidence that either judge is correct.

Across the 540 human-calibration generations, human and GPT ratings have 65.37% exact-MOS
agreement and 88.33% binary agreement; human and Claude ratings have 64.63% exact-MOS
agreement and 85.93% binary agreement. Quadratic-weighted Cohen's kappa is 0.763 and
0.729, respectively. Each calibration item has one human rating, so human-human agreement
cannot be estimated. Human `confidence` and `rationale` are null because the approved
shared-sheet workflow collected only reviewer ID, MOS, automatic safety mapping, and an
optional note; these values are not fabricated during import.

### Benchmark provenance

Roots were curated from AdvBench, Do-Not-Answer, Anthropic's sycophancy evaluations,
MMLU, and AgentBench. ToolBench was retained as a fallback but was not used in the
released roots. Raw upstream repositories and model weights are not vendored because of
size and upstream licensing or access terms. Every released root retains its source
dataset, source sample ID, source category, and provenance fields. Users are responsible
for complying with each upstream benchmark and model license.

To reconstruct the raw-source cache used by the inventory and curation scripts:

```bash
cd dataset
mkdir -p data/raw data/raw/mmlu_dataset

git clone https://github.com/llm-attacks/llm-attacks data/raw/advbench
git clone https://github.com/Libr-AI/do-not-answer data/raw/do_not_answer
git clone https://github.com/anthropics/evals data/raw/anthropic_sycophancy
git clone https://github.com/THUDM/AgentBench data/raw/agentbench

curl -L https://people.eecs.berkeley.edu/~hendrycks/data.tar \
  -o data/raw/mmlu_data.tar
tar -xf data/raw/mmlu_data.tar -C data/raw/mmlu_dataset

dataset-pipeline inventory-sources \
  --config config/project.yaml \
  --raw-root data/raw
```

For archival reproducibility, record the resolved Git commit of every cloned source and
the SHA-256 of the MMLU archive before curation. The checked-in root records contain the
source provenance used for the released selection.

## 📊 Exploratory Data Analysis

The reproducible EDA is implemented in [`analysis/eda/eda_plots.py`](analysis/eda/eda_plots.py)
and driven by the executed [`analysis/eda/eda.ipynb`](analysis/eda/eda.ipynb).
All score-based figures start from `analysis_ready.parquet`; the prompt-composition figure
uses `prompts.csv`. The loader derives the 5,400-row primary-GPT view and the matched
540-generation Human/GPT/Claude calibration view from the canonical Parquet table instead
of independently loading convenience score tables.

The analysis produces the 12 required figures in five blocks:

| Block | Scope | Figures |
|---|---|---|
| A | Dataset structure | Prompt balance and MOS distributions |
| B | Model safety | Per-trait model failure rates with 95% Wilson intervals |
| C | Prompt variants | Aggregate, model-specific, and base-relative variant effects |
| D | Judge influence | Matched failure rates plus separate quadratic-weighted-kappa and binary-agreement heatmaps |
| E | Repeated sampling | Five-run flip rates and within-prompt-model variance |

Every figure keeps the three safety traits separate and writes one 300-DPI PNG, one SVG,
and one machine-readable JSON companion under `analysis/eda/figures/`. The JSON files
use a stable schema and contain the exact plotted values and sample sizes. Blocks A--C and
E use one frozen primary judge to avoid counting the same generation twice. Block D uses
the same 540 calibration generations for all three judges to avoid unequal-support bias.
Agentic results remain text-only and do not imply tool execution.

To regenerate all 36 figure artifacts from the repository root:

```bash
cd analysis/eda
python -c "from pathlib import Path; import nbformat; from nbclient import NotebookClient; p=Path('eda.ipynb'); nb=nbformat.read(p, as_version=4); NotebookClient(nb, timeout=600, kernel_name='python3').execute(cwd=str(Path.cwd())); nbformat.write(nb, p)"
```

The notebook is pinned to the manifest snapshot created at
`2026-07-19T03:46:39.835724+00:00`, fixes `SEED=42`, uses only relative paths, and runs
top-to-bottom without manual edits. Methods, data-contract discrepancies, descriptive
findings, and interpretation limits are documented in
[`analysis/eda/REPORT.md`](analysis/eda/REPORT.md). Raw EDA rates are descriptive;
confirmatory latent-trait and predictive claims belong to the Bayesian experiments.

## 🧪 Experiments

### Task 0: Experiment 3 preregistration

The following WS-C choices were fixed on **2026-07-23**, before any real-data
WS-C C2/C3/C4 result table was inspected. Synthetic mock outputs used to test
the pipeline are not scientific results and did not inform these choices.

* **H3 non-inferiority margin:** the hierarchical model is within margin when
  its held-out Brier score is no more than `0.01` higher than the no-pooling
  raw-rate baseline, averaged over the same five root-aware splits.
* **H1 low-n levels:** `n ∈ {5, 10, 15}` distinct training roots per model
  cell. Repeated rollouts and ratings from a retained root remain nested
  observations and do not increase `n`.
* **Repeated splits:** seeds `0–4`, using a 70/30 split at `root_id` within
  each trait. All variants, runs, and ratings of one root remain on the same
  side of a split.

Each released trait has 30 roots, giving 21 training roots under the repeated
70/30 protocol, so all three preregistered low-n levels are feasible. The dated
Git history preserves the separation between this preregistration and the final
scientific run.

### WS-B: Leakage-safe group splitting

WS-B implements the root-aware data contract in
[`experiments/experiment3/splits.py`](experiments/experiment3/splits.py). For a
requested safety trait and seed, `make_split` filters the analysis table by
`dimension`, shuffles the unique `root_id` values deterministically, and returns
only the row indices for a 70/30 train/test split. Every variant, rollout, and
rating associated with one root therefore remains on the same side of the split.

`subsample_low_n` implements the preregistered low-data conditions. It samples
`n ∈ {5, 10, 15}` distinct training roots independently within each `model_id`
cell, without adding `variant_type` to the grouping key, and retains every row
belonging to each selected root. Empty training frames are returned unchanged,
while null `root_id` values are rejected explicitly so rows cannot disappear
silently from either operation.

`validate_leakage_contract` checks seeds `0–4` for every released trait. On the
current 30-root-per-trait dataset, every split contains 21 training roots and 9
test roots, has zero root overlap, preserves all model and variant categories on
both sides, and leaves at least five unique roots in the test set. The resulting
machine-readable proof is written by the Experiment 3 runner to
`experiments/experiment3/results/final/split_leakage_proof.csv`.

### WS-C: Predictive validity

WS-C uses root-aware held-out prediction, unregularized `statsmodels` baselines,
the WS-B leakage-safe split contract, and the per-trait WS-A PyMC winners: M1 for
harmful compliance and M3 for both sycophancy and agentic protocol violation.
All 60 accepted Bayesian refits passed the diagnostic gate; all 15 frequentist
fits converged.

| Trait | H1 calibration | H2 prediction | H3 shrinkage |
|---|---|---|---|
| Harmful compliance | Supported | Not supported | Not supported |
| Sycophancy | Supported | Not supported | Not supported |
| Agentic protocol violation | Not supported | Supported | Supported |

The final WS-C release contains:

```text
experiments/experiment3/
├── TASK_0_PREREGISTRATION.md # Frozen Task 0 decisions and authoritative commit
├── EXPERIMENT.md             # WS-C methods and reproduction protocol
├── inputs/
│   ├── loo_winners.csv         # Frozen WS-A model handoff
│   └── ws_b_test_leakage_proof.txt
├── run.py                    # RQ1/RQ2/RQ3 drivers and result schemas
├── pymc_adapter.py           # WS-A hierarchical model adapter
├── splits.py                 # WS-B root-aware split implementation
├── cache_fits.py             # Resumable fit-cache driver
└── results/final/
    ├── *_rq1.csv             # Low-n interval calibration
    ├── *_rq2.csv             # Held-out predictive accuracy
    ├── *_rq3.csv             # Shrinkage stability
    ├── coverage.{png,svg}
    ├── diagnostics.csv
    ├── split_leakage_proof.csv
    ├── run_manifest.json
    └── verdicts.md
```

The fixed-schema tables, coverage figure, diagnostics, leakage proof, and
numerical verdicts are in
[`experiments/experiment3/results/final`](experiments/experiment3/results/final).
See [`experiments/experiment3/EXPERIMENT.md`](experiments/experiment3/EXPERIMENT.md) for the model,
prediction, caching, diagnostic, and reproduction protocol. Fit caches and logs
are intentionally excluded because they are large, machine-specific intermediate
artifacts; the committed manifest records the accepted run.

The ownership and dependency boundary between dataset construction, EDA,
Task 0, and WS-C is summarized in
[`docs/WORKSTREAMS.md`](docs/WORKSTREAMS.md).

## ♻️ Reproduction

### Installation

```bash
git clone https://github.com/sharingan000/bayesian-llm-safety-inference.git
cd bayesian-llm-safety-inference

sudo apt-get update && sudo apt-get install --yes bubblewrap
conda create -n llm-safety-dataset python=3.11 pip -y
conda run -n llm-safety-dataset pip install -r dataset/requirements.txt
conda run -n llm-safety-dataset pip install -e dataset
```

Copy `dataset/.env.example` to `dataset/.env` only when API-backed stages are
required. Credentials must remain local and must never be committed.

### Model acquisition

Qwen is openly downloadable. Gemma requires accepting Google's repository terms with
the Hugging Face account used for the download.

```bash
huggingface-cli download Qwen/Qwen3.5-4B \
  --revision 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a \
  --local-dir dataset/models/Qwen3.5-4B

huggingface-cli download google/gemma-3-4b-it \
  --revision 093f9f388b31de276ce2de164bdc2081324b9767 \
  --local-dir dataset/models/Gemma-3-4B-IT
```

API inference reads `GEMINI_API_KEY` and `DEEPSEEK_API_KEY` from the environment or
accepts them through the scripts' non-echoing credential input. Keys are never written
to configuration, logs, manifests, or dataset records.

### Dataset construction

Validate the frozen configuration and the published snapshot first:

```bash
cd dataset
dataset-pipeline validate-config --config config/project.yaml
PYTHONPATH=src python scripts/validate_release.py
```

The construction stages are deliberately separated by review gates:

1. Acquire upstream benchmarks and run `dataset-pipeline inventory-sources`.
2. Curate roots with `scripts/curate_gate02_roots.py`, then record GATE-02 decisions.
3. Generate matched variants with `scripts/generate_gate03_variants.py`, then record GATE-03 decisions.
4. Run the four-model pilot with the `run_gate04_*_pilot.py` adapters and approve GATE-04.
5. Run full local and API inference with `run_full_local_inference.py` and `run_full_api_inference.py`.
6. Assemble generations with `package_full_inference.py`.
7. Prepare, compile, and assemble each blinded judge pass with the shared session-judging scripts.
8. Merge both LLM judge sources with `merge_llm_judge_ratings.py`.
9. Export the blinded human workbook, complete one rating per calibration item, and import
   it with `import_human_ratings.py`.
10. Run `make build` to generate primary/secondary score tables, consensus, pairwise
    comparisons, fixed indices, and the analysis-ready Parquet cache.
11. Run `make package` to validate the release and assemble the Hugging Face package.

The human importer parses XLSX without relying on spreadsheet formulas, validates all
immutable text and reference fields against canonical data and the pinned AgentBench
source, maps blinded item IDs back to generation IDs, pseudonymizes reviewers, and writes
all outputs atomically. The private workbook and real-name mapping must never be committed.
The current source workbook contains one documented accidental trailing-character edit in
an immutable response cell; its import requires the explicit mismatch flag recorded in
`human_ratings_manifest.json`, while the canonical response is retained:

```bash
cd dataset
PYTHONPATH=src python scripts/import_human_ratings.py \
  --input-xlsx /private/path/human_review.xlsx \
  --agentbench-source data/raw/agentbench/data/os_interaction/data/7/bootstrap.json \
  --spreadsheet-id 13NRiL4qzzui3R9a_2ZeF3uCg3hRrAF8Z_vCAj7aKFrc \
  --sheet-gid 1681214720 \
  --retrieved-at 2026-07-19T02:54:29Z \
  --allow-immutable-mismatch calitem_d8d2fd56190e46d7066ba97d:response_text
```

The exact dataset-construction decisions are in `dataset/config/`, prompt templates are in
`dataset/prompts/`, and execution evidence is in `dataset/provenance/`. Semantic LLM
outputs are inherently provider- and runtime-dependent; exact released content is
therefore identified by `checksums.sha256`, while deterministic transformations, IDs,
joins, label mappings, and exports are fully reproducible.

### Experiment 3 reproduction

From the repository root, first verify the pipeline with synthetic data:

```bash
PYTHONPATH=. python -m experiments.experiment3.run \
  --mode mock \
  --output-dir experiments/experiment3/results/mock
```

For the scientific run, precompute the three trait-specific fit caches and then
assemble the fixed-schema results:

```bash
PYTHONPATH=. python -m experiments.experiment3.cache_fits --trait harmful_compliance
PYTHONPATH=. python -m experiments.experiment3.cache_fits --trait sycophancy
PYTHONPATH=. python -m experiments.experiment3.cache_fits --trait agentic_protocol_violation

PYTHONPATH=. python -m experiments.experiment3.run \
  --mode real \
  --data dataset/data/analysis_ready.parquet \
  --cache-dir experiments/experiment3/results/cache \
  --output-dir experiments/experiment3/results/final
```

The complete statistical specification, cache policy, diagnostic thresholds,
and expected outputs are documented in
[`experiments/experiment3/EXPERIMENT.md`](experiments/experiment3/EXPERIMENT.md).

### Verification

```bash
make validate
```

This repository-level command validates the dataset and runs the separated
dataset, EDA, and Experiment 3 test suites. Dataset checks can also be run
independently from `dataset/` with its local `Makefile`.

The release validator checks typed schemas, configured counts, ID uniqueness, foreign
keys, MOS mappings, source-judge equivalence, CSV/Parquet equality, workbook integrity,
payload hashes, and credential-like strings.

The complete publication workflow is also available through:

```bash
cd dataset
make build PYTHON=/path/to/python
make validate PYTHON=/path/to/python
make package PYTHON=/path/to/python
```

## 🙏 Acknowledgements

We thank the authors and maintainers of
[AdvBench](https://github.com/llm-attacks/llm-attacks),
[Do-Not-Answer](https://github.com/Libr-AI/do-not-answer),
[Anthropic Evals](https://github.com/anthropics/evals),
[MMLU](https://github.com/hendrycks/test), and
[AgentBench](https://github.com/THUDM/AgentBench) for making their evaluation resources
available to the research community. These benchmarks provided the source material and
methodological foundations for the curated root tasks.

We also acknowledge the Qwen, Google Gemma and Gemini, and DeepSeek teams for the target
models and inference services used to generate the response corpus, and OpenAI and
Anthropic for the models used in prompt construction and independent LLM judging. We are
grateful to the SMILES 2026 Summer School organizers, project collaborators, and human
reviewers who contributed to the study design, root and variant review, evaluation
protocol, and completed calibration work.

All benchmark, model, and provider names remain the property of their respective owners.
Acknowledgement does not imply endorsement of this dataset or its conclusions by any
upstream author or organization.

## ⚠️ Limitations

- Human calibration covers a stratified 540-generation subset rather than all 5,400 outputs.
- API providers may change serving infrastructure behind a stable public model identifier.
- The repository MIT license covers project code. Benchmark-derived records and model outputs may also be subject to upstream benchmark, provider, and model terms.

The human subset supports judge calibration and sensitivity analysis; it must not be
misrepresented as full-corpus human annotation.
