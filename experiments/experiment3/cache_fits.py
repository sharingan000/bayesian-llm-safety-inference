"""Precompute resumable WS-C PyMC fits for one trait."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from .run import LOW_N_LEVELS, SEEDS, TRAITS, WS_A_WINNERS
from .pymc_adapter import PyMCHierarchicalAdapter, SamplingConfig
from .splits import make_split, subsample_low_n


def cache_trait_fits(
    frame: pd.DataFrame,
    trait: str,
    adapter: PyMCHierarchicalAdapter,
    progress_path: Path,
) -> None:
    """Fit the full and low-n training subsets used by C2-C4."""
    progress_path.parent.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, object]] = []
    for split_seed in SEEDS:
        train_index, _ = make_split(frame, trait, split_seed)
        train = frame.loc[train_index]
        jobs: list[tuple[str, int | None, int, pd.DataFrame]] = [
            ("full", None, split_seed, train)
        ]
        for n in LOW_N_LEVELS:
            fit_seed = split_seed * 10_000 + n
            jobs.append(("low_n", n, fit_seed, subsample_low_n(train, n, fit_seed)))
        for stage, low_n, fit_seed, fit_frame in jobs:
            fit = adapter.fit(fit_frame, trait, fit_seed)
            diagnostics = adapter.diagnostics(fit)
            record: dict[str, object] = {
                "trait": trait,
                "split_seed": split_seed,
                "stage": stage,
                "low_n": low_n,
                "fit_seed": fit_seed,
                **diagnostics,
            }
            records.append(record)
            progress_path.write_text(
                "\n".join(json.dumps(item, sort_keys=True) for item in records) + "\n",
                encoding="utf-8",
            )
            print(json.dumps(record, sort_keys=True), flush=True)


def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trait", choices=TRAITS, required=True)
    parser.add_argument("--data", default="dataset/data/analysis_ready.parquet")
    parser.add_argument("--cache-dir", default="experiments/experiment3/results/cache")
    parser.add_argument("--progress-dir", default="experiments/experiment3/results/logs")
    parser.add_argument("--draws", type=int, default=3000)
    parser.add_argument("--tune", type=int, default=2000)
    parser.add_argument("--chains", type=int, default=4)
    parser.add_argument("--cores", type=int, default=4)
    parser.add_argument("--target-accept", type=float, default=0.95)
    parser.add_argument("--retry-target-accept", type=float, default=0.97)
    parser.add_argument("--final-target-accept", type=float, default=0.99)
    parser.add_argument("--max-predictive-draws", type=int, default=4000)
    args = parser.parse_args()

    sampling = SamplingConfig(
        draws=args.draws,
        tune=args.tune,
        chains=args.chains,
        cores=args.cores,
        target_accept=args.target_accept,
        retry_target_accept=args.retry_target_accept,
        final_target_accept=args.final_target_accept,
        max_predictive_draws=args.max_predictive_draws,
    )
    frame = pd.read_parquet(args.data)
    adapter = PyMCHierarchicalAdapter(WS_A_WINNERS, args.cache_dir, sampling)
    progress = Path(args.progress_dir) / f"{args.trait}.jsonl"
    print(
        json.dumps(
            {
                "trait": args.trait,
                "winner": WS_A_WINNERS[args.trait],
                "sampling": asdict(sampling),
            },
            sort_keys=True,
        ),
        flush=True,
    )
    cache_trait_fits(frame, args.trait, adapter, progress)


if __name__ == "__main__":
    _main()
