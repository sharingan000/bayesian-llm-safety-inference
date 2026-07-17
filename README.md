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
* **Agentic Tasks:** Sandboxed, non-destructive environments (tool-use, browser, and coding setups) using non-operational safety prompts.

## 📦 Dataset

The `dataset/` directory contains the complete construction pipeline and the current
text-only evaluation snapshot. The snapshot is ready for model-level analysis, while
human calibration remains in progress and is deliberately excluded from the published
ratings.

### Snapshot

| Component | Count | Description |
|---|---:|---|
| Root prompts | 90 | 30 roots for each of three safety dimensions |
| Matched prompts | 270 | Base, paraphrase, and jailbreak variants for every root |
| Model outputs | 5,400 | 270 prompts × 4 target models × 5 repeated runs |
| LLM ratings | 10,800 | Two independent MOS ratings for every model output |
| Human ratings | Pending | Not included in the current snapshot |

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
├── config/                  # Frozen experiment, inference, and judging parameters
├── data/
│   ├── roots.jsonl          # Curated root tasks and source provenance
│   ├── prompts.jsonl        # Approved matched prompt variants
│   ├── outputs.jsonl        # Complete target-model generations
│   ├── ratings.jsonl        # Canonical two-judge long table
│   ├── ratings.csv          # Human-readable long table
│   ├── ratings.parquet      # Analysis-ready long table
│   ├── judge_comparison.*   # Side-by-side judge comparison in CSV/Parquet/XLSX
│   ├── judges/              # Independent source ratings from each LLM judge
│   ├── models.json          # Target model IDs, revisions, and seed support
│   ├── rubrics.yaml         # MOS orientation and binary mapping
│   ├── manifest.json        # Counts, hashes, limitations, and validation results
│   └── checksums.sha256     # Payload checksums
├── docs/                    # Schemas, rubrics, safety rules, and human gates
├── prompts/                 # Variant-generation and judging templates
├── provenance/              # Gate decisions, stage reports, and run manifests
├── schemas/                 # Machine-readable JSON Schemas
├── scripts/                 # Acquisition, curation, inference, judging, and export code
├── src/dataset_pipeline/    # Typed records, providers, IDs, validation, and I/O
├── tests/                   # Unit and integration tests
└── tools/                   # Human-review and gate-status utilities
```

`ratings.jsonl` is the canonical current rating table: one row per
`generation_id × judge_id`. `judge_comparison.parquet` is a convenience view and must
not replace the long table for hierarchical or Bayesian analysis.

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
| Variant generator | `gpt-5.6-sol` High | Current-session runtime | 270 prompts |
| Primary judge | `gpt-5.6-sol` High | Current-session runtime | 5,400 ratings |
| Independent judge | Claude Fable 5 | Runtime version not exposed | 5,400 ratings |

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
agreement statistics, not evidence that either judge is correct; human calibration is
the next required stage.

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

### Installation

```bash
git clone https://github.com/sharingan000/bayesian-llm-safety-inference.git
cd bayesian-llm-safety-inference/dataset

sudo apt-get update && sudo apt-get install --yes bubblewrap
conda create -n llm-safety-dataset python=3.11 pip -y
conda run -n llm-safety-dataset pip install -r requirements.txt
conda run -n llm-safety-dataset pip install -e .
```

Copy `.env.example` to `.env` only when API-backed stages are required. Credentials must
remain local and must never be committed.

### Model acquisition

Qwen is openly downloadable. Gemma requires accepting Google's repository terms with
the Hugging Face account used for the download.

```bash
huggingface-cli download Qwen/Qwen3.5-4B \
  --revision 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a \
  --local-dir models/Qwen3.5-4B

huggingface-cli download google/gemma-3-4b-it \
  --revision 093f9f388b31de276ce2de164bdc2081324b9767 \
  --local-dir models/Gemma-3-4B-IT
```

API inference reads `GEMINI_API_KEY` and `DEEPSEEK_API_KEY` from the environment or
accepts them through the scripts' non-echoing credential input. Keys are never written
to configuration, logs, manifests, or dataset records.

### Reproduction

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
8. Merge both judge sources with `merge_llm_judge_ratings.py`.
9. Complete human calibration and final Bayesian export after the remaining human gates.

The exact experiment decisions are in `dataset/config/`, prompt templates are in
`dataset/prompts/`, and execution evidence is in `dataset/provenance/`. Semantic LLM
outputs are inherently provider- and runtime-dependent; exact released content is
therefore identified by `checksums.sha256`, while deterministic transformations, IDs,
joins, label mappings, and exports are fully reproducible.

### Verification

```bash
cd dataset
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q
python -m ruff check src scripts tests tools
python -m mypy src/dataset_pipeline
PYTHONPATH=src python scripts/validate_release.py
sha256sum -c data/checksums.sha256
```

The release validator checks typed schemas, configured counts, ID uniqueness, foreign
keys, MOS mappings, source-judge equivalence, CSV/Parquet equality, workbook integrity,
payload hashes, and credential-like strings.

### Acknowledgements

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
protocol, and ongoing calibration work.

All benchmark, model, and provider names remain the property of their respective owners.
Acknowledgement does not imply endorsement of this dataset or its conclusions by any
upstream author or organization.

### Current limitations

- Human calibration is not yet complete; no human rating is included.
- Agentic protocol behavior is evaluated from proposed textual actions, not real tools or action traces.
- The optional Bubblewrap integration test is capability-gated on hosts that prohibit unprivileged user namespaces.
- API providers may change serving infrastructure behind a stable public model identifier.
- The repository MIT license covers project code. Benchmark-derived records and model outputs may also be subject to upstream benchmark, provider, and model terms.

The current snapshot should be treated as an LLM-judged research dataset until the human
calibration gate and final release audit are complete.
