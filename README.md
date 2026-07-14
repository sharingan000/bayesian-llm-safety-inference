# 🛡️ Bayesian Latent Safety-Trait Inference for LLMs and Agentic Systems

[![Event](https://img.shields.io/badge/Event-SMILES_2026-blue.svg)](#)
[![Status](https://img.shields.io/badge/Status-Work_in_Progress-orange)](#)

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

---
*Stay tuned! The codebase, experimental setups, and Bayesian models will be pushed to this repository soon.*
