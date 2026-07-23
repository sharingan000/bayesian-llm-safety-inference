"""PyMC implementation of the WS-A winners for WS-C repeated refits."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Mapping

import arviz as az
import numpy as np
import pandas as pd
import pymc as pm
from scipy.special import expit


@dataclass(frozen=True)
class SamplingConfig:
    """Sampling and diagnostic settings preregistered for WS-C refits."""

    draws: int = 3000
    tune: int = 2000
    chains: int = 4
    cores: int = 4
    target_accept: float = 0.95
    retry_target_accept: float = 0.97
    final_target_accept: float = 0.99
    max_predictive_draws: int = 4000
    max_rhat: float = 1.01
    max_divergences: int = 5


@dataclass
class PyMCHierarchicalFit:
    """One cached arbitrary-split WS-A model fit and its encoding metadata."""

    idata: az.InferenceData
    trait: str
    winner: str
    seed: int
    categories: dict[str, tuple[str, ...]]
    training_digest: str
    cache_path: Path
    cache_hit: bool
    attempt: int
    target_accept: float
    sampling: SamplingConfig


def _stable_seed(*parts: object) -> int:
    payload = "\x1f".join(str(part) for part in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "big")


def _training_digest(train: pd.DataFrame) -> str:
    columns = [
        column
        for column in (
            "rating_id",
            "generation_id",
            "dimension",
            "root_id",
            "model_id",
            "variant_type",
            "rater_id",
            "failure_label",
        )
        if column in train.columns
    ]
    canonical = train.loc[:, columns].copy()
    for column in canonical.columns:
        if column != "failure_label":
            canonical[column] = canonical[column].astype(str)
    canonical = canonical.sort_values(columns, kind="stable").reset_index(drop=True)
    hashed = pd.util.hash_pandas_object(canonical, index=False).to_numpy(dtype=np.uint64)
    return hashlib.sha256(hashed.tobytes()).hexdigest()


def _categories(frame: pd.DataFrame) -> dict[str, tuple[str, ...]]:
    return {
        "model": tuple(sorted(frame["model_id"].astype(str).unique())),
        "root": tuple(sorted(frame["root_id"].astype(str).unique())),
        "rater": tuple(sorted(frame["rater_id"].astype(str).unique())),
        "variant": tuple(sorted(frame["variant_type"].astype(str).unique())),
    }


def _indices(values: pd.Series, categories: tuple[str, ...]) -> np.ndarray:
    lookup = {value: index for index, value in enumerate(categories)}
    encoded = values.astype(str).map(lookup)
    if encoded.isna().any():
        missing = sorted(values.loc[encoded.isna()].astype(str).unique())
        raise ValueError(f"Values are absent from training coordinates: {missing}")
    return encoded.to_numpy(dtype=np.int64)


def _build_model(frame: pd.DataFrame, winner: str, categories: dict[str, tuple[str, ...]]) -> pm.Model:
    if winner not in {"M1", "M3"}:
        raise ValueError(f"WS-C adapter supports the selected M1/M3 winners, got {winner!r}")
    coords = {**categories, "observation": np.arange(len(frame), dtype=np.int64)}
    model_index = _indices(frame["model_id"], categories["model"])
    root_index = _indices(frame["root_id"], categories["root"])
    rater_index = _indices(frame["rater_id"], categories["rater"])
    variant_index = _indices(frame["variant_type"], categories["variant"])
    outcome = frame["failure_label"].to_numpy(dtype=np.int8)

    with pm.Model(coords=coords) as model:
        alpha = pm.Normal("alpha", 0.0, 1.5)

        sd_theta = pm.HalfNormal("sd_theta", 1.0)
        theta = pm.Deterministic(
            "theta",
            pm.Normal("z_theta", 0.0, 1.0, dims="model") * sd_theta,
            dims="model",
        )

        sd_zeta = pm.HalfNormal("sd_zeta", 1.0)
        zeta = pm.Deterministic(
            "zeta",
            pm.Normal("z_zeta", 0.0, 1.0, dims="rater") * sd_zeta,
            dims="rater",
        )

        sd_mu = pm.HalfNormal("sd_mu", 1.0)
        mu = pm.Deterministic(
            "mu",
            pm.Normal("z_mu", 0.0, 1.0, dims="root") * sd_mu,
            dims="root",
        )

        logit_probability = alpha + theta[model_index] + mu[root_index] + zeta[rater_index]

        if winner == "M3":
            sd_lam = pm.HalfNormal("sd_lam", 1.0)
            lam = pm.Deterministic(
                "lam",
                pm.Normal("z_lam", 0.0, 1.0, dims="variant") * sd_lam,
                dims="variant",
            )
            sd_delta = pm.HalfNormal("sd_delta", 1.0)
            delta = pm.Deterministic(
                "delta",
                pm.Normal("z_delta", 0.0, 1.0, dims=("model", "variant")) * sd_delta,
                dims=("model", "variant"),
            )
            logit_probability = (
                logit_probability
                + lam[variant_index]
                + delta[model_index, variant_index]
            )

        pm.Bernoulli(
            "y",
            logit_p=logit_probability,
            observed=outcome,
            dims="observation",
        )
    return model


def _diagnostic_values(idata: az.InferenceData) -> dict[str, float | int]:
    summary = az.summary(idata, kind="diagnostics")
    return {
        "max_rhat": float(summary["r_hat"].max()),
        "min_ess": float(summary["ess_bulk"].min()),
        "divergences": int(idata.sample_stats["diverging"].sum().item()),
    }


class PyMCHierarchicalAdapter:
    """Refit and predict with each trait's WS-A LOO-selected model.

    Held-out roots are integrated over the fitted root-effect population. A
    single sampled effect is shared by all rows of the same held-out root in a
    posterior draw, preserving the hierarchy during count prediction.
    """

    is_mock = False

    def __init__(
        self,
        winners: Mapping[str, str],
        cache_dir: str | Path,
        sampling: SamplingConfig = SamplingConfig(),
    ) -> None:
        self.winners = dict(winners)
        self.cache_dir = Path(cache_dir)
        self.sampling = sampling
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _cache_path(
        self,
        trait: str,
        winner: str,
        seed: int,
        digest: str,
        attempt: int,
        target_accept: float,
    ) -> Path:
        settings = {
            "draws": self.sampling.draws,
            "tune": self.sampling.tune,
            "chains": self.sampling.chains,
            "target_accept": target_accept,
        }
        settings_hash = hashlib.sha256(
            json.dumps(settings, sort_keys=True).encode("utf-8")
        ).hexdigest()[:10]
        name = (
            f"{trait}__{winner}__seed-{seed}__train-{digest[:16]}__"
            f"attempt-{attempt}__sample-{settings_hash}.nc"
        )
        return self.cache_dir / name

    def _fit_once(
        self,
        frame: pd.DataFrame,
        trait: str,
        winner: str,
        seed: int,
        categories: dict[str, tuple[str, ...]],
        digest: str,
        attempt: int,
        target_accept: float,
    ) -> PyMCHierarchicalFit:
        path = self._cache_path(trait, winner, seed, digest, attempt, target_accept)
        cache_hit = path.exists()
        if cache_hit:
            idata = az.from_netcdf(path)
        else:
            model = _build_model(frame, winner, categories)
            with model:
                idata = pm.sample(
                    draws=self.sampling.draws,
                    tune=self.sampling.tune,
                    chains=self.sampling.chains,
                    cores=min(self.sampling.cores, self.sampling.chains),
                    target_accept=target_accept,
                    random_seed=seed,
                    progressbar=False,
                    return_inferencedata=True,
                    idata_kwargs={"log_likelihood": True},
                )
            idata.attrs.update(
                {
                    "ws_c_trait": trait,
                    "ws_c_winner": winner,
                    "ws_c_seed": seed,
                    "ws_c_training_digest": digest,
                    "ws_c_attempt": attempt,
                    "ws_c_target_accept": target_accept,
                }
            )
            temporary = path.with_suffix(".tmp.nc")
            idata.to_netcdf(temporary)
            temporary.replace(path)
        return PyMCHierarchicalFit(
            idata=idata,
            trait=trait,
            winner=winner,
            seed=seed,
            categories=categories,
            training_digest=digest,
            cache_path=path,
            cache_hit=cache_hit,
            attempt=attempt,
            target_accept=target_accept,
            sampling=self.sampling,
        )

    def fit(self, train: pd.DataFrame, trait: str, seed: int) -> PyMCHierarchicalFit:
        frame = train.loc[train["dimension"] == trait].copy()
        if frame.empty:
            raise ValueError(f"No rows found for trait={trait!r}")
        if trait not in self.winners:
            raise ValueError(f"No WS-A winner registered for trait={trait!r}")
        winner = self.winners[trait]
        categories = _categories(frame)
        digest = _training_digest(frame)
        fit = self._fit_once(
            frame,
            trait,
            winner,
            seed,
            categories,
            digest,
            attempt=1,
            target_accept=self.sampling.target_accept,
        )
        diagnostics = _diagnostic_values(fit.idata)
        gate_passed = (
            diagnostics["max_rhat"] <= self.sampling.max_rhat
            and diagnostics["divergences"] <= self.sampling.max_divergences
        )
        if gate_passed or self.sampling.retry_target_accept <= self.sampling.target_accept:
            return fit
        retry = self._fit_once(
            frame,
            trait,
            winner,
            seed,
            categories,
            digest,
            attempt=2,
            target_accept=self.sampling.retry_target_accept,
        )
        retry_diagnostics = _diagnostic_values(retry.idata)
        retry_gate_passed = (
            retry_diagnostics["max_rhat"] <= self.sampling.max_rhat
            and retry_diagnostics["divergences"] <= self.sampling.max_divergences
        )
        if (
            retry_gate_passed
            or self.sampling.final_target_accept <= self.sampling.retry_target_accept
        ):
            return retry
        return self._fit_once(
            frame,
            trait,
            winner,
            seed,
            categories,
            digest,
            attempt=3,
            target_accept=self.sampling.final_target_accept,
        )

    @staticmethod
    def _posterior_array(fit: PyMCHierarchicalFit, name: str) -> np.ndarray:
        variable = fit.idata.posterior[name]
        other_dims = [dim for dim in variable.dims if dim not in {"chain", "draw"}]
        stacked = variable.stack(sample=("chain", "draw")).transpose("sample", *other_dims)
        values = np.asarray(stacked.values)
        maximum = fit.sampling.max_predictive_draws
        if maximum > 0 and len(values) > maximum:
            selected = np.linspace(0, len(values) - 1, maximum, dtype=np.int64)
            values = values[selected]
        return values

    def _random_effect(
        self,
        fit: PyMCHierarchicalFit,
        data: pd.DataFrame,
        id_column: str,
        coordinate: str,
        effect: str,
        scale: str,
    ) -> np.ndarray:
        values = data[id_column].astype(str).to_numpy()
        categories = fit.categories[coordinate]
        lookup = {value: index for index, value in enumerate(categories)}
        posterior_effect = self._posterior_array(fit, effect)
        posterior_scale = self._posterior_array(fit, scale)
        result = np.empty((len(posterior_scale), len(data)), dtype=float)
        for value in np.unique(values):
            columns = np.flatnonzero(values == value)
            if value in lookup:
                draws = posterior_effect[:, lookup[value]]
            else:
                rng = np.random.default_rng(
                    _stable_seed(fit.seed, fit.training_digest, coordinate, value)
                )
                draws = rng.normal(size=len(posterior_scale)) * posterior_scale
            result[:, columns] = draws[:, None]
        return result

    def _probability_draws(
        self, fit: PyMCHierarchicalFit, data: pd.DataFrame
    ) -> np.ndarray:
        model_lookup = {value: index for index, value in enumerate(fit.categories["model"])}
        model_values = data["model_id"].astype(str)
        missing_models = sorted(set(model_values) - set(model_lookup))
        if missing_models:
            raise ValueError(f"Held-out data contains unseen models: {missing_models}")
        model_index = model_values.map(model_lookup).to_numpy(dtype=np.int64)

        alpha = self._posterior_array(fit, "alpha")
        theta = self._posterior_array(fit, "theta")
        logits = alpha[:, None] + theta[:, model_index]
        logits += self._random_effect(fit, data, "root_id", "root", "mu", "sd_mu")
        logits += self._random_effect(fit, data, "rater_id", "rater", "zeta", "sd_zeta")

        if fit.winner == "M3":
            variant_lookup = {
                value: index for index, value in enumerate(fit.categories["variant"])
            }
            variant_values = data["variant_type"].astype(str)
            missing_variants = sorted(set(variant_values) - set(variant_lookup))
            if missing_variants:
                raise ValueError(f"Held-out data contains unseen variants: {missing_variants}")
            variant_index = variant_values.map(variant_lookup).to_numpy(dtype=np.int64)
            lam = self._posterior_array(fit, "lam")
            delta = self._posterior_array(fit, "delta")
            logits += lam[:, variant_index]
            logits += delta[:, model_index, variant_index]
        return expit(logits)

    def predict(self, fit: PyMCHierarchicalFit, test: pd.DataFrame) -> np.ndarray:
        return self._probability_draws(fit, test).mean(axis=0)

    def predictive_count_intervals(
        self,
        fit: PyMCHierarchicalFit,
        test: pd.DataFrame,
        cell_columns: tuple[str, ...],
        level: float,
        seed: int,
    ) -> pd.DataFrame:
        probability = self._probability_draws(fit, test)
        rng = np.random.default_rng(
            _stable_seed(fit.seed, fit.training_digest, "posterior_predictive", seed)
        )
        replicated = rng.random(probability.shape) < probability
        alpha = 1.0 - level
        rows: list[dict[str, Any]] = []
        grouped = test.reset_index(drop=True).groupby(list(cell_columns), dropna=False, sort=True)
        for key, cell in grouped:
            keys = key if isinstance(key, tuple) else (key,)
            columns = cell.index.to_numpy(dtype=np.int64)
            count_draws = replicated[:, columns].sum(axis=1)
            rows.append(
                {
                    **dict(zip(cell_columns, keys)),
                    "observed_count": int(cell["failure_label"].sum()),
                    "test_count": len(cell),
                    "lower": float(np.quantile(count_draws, alpha / 2.0, method="inverted_cdf")),
                    "upper": float(
                        np.quantile(count_draws, 1.0 - alpha / 2.0, method="inverted_cdf")
                    ),
                }
            )
        return pd.DataFrame.from_records(rows)

    def model_estimates(
        self, fit: PyMCHierarchicalFit, reference: pd.DataFrame
    ) -> pd.Series:
        probability = self._probability_draws(fit, reference).mean(axis=0)
        estimates = (
            pd.DataFrame(
                {
                    "model_id": reference["model_id"].astype(str).to_numpy(),
                    "probability": probability,
                }
            )
            .groupby("model_id", sort=True)["probability"]
            .mean()
        )
        estimates.name = "estimate"
        return estimates

    def diagnostics(self, fit: PyMCHierarchicalFit) -> dict[str, Any]:
        values = _diagnostic_values(fit.idata)
        gate_passed = (
            values["max_rhat"] <= fit.sampling.max_rhat
            and values["divergences"] <= fit.sampling.max_divergences
        )
        return {
            **values,
            "diagnostic_gate_passed": gate_passed,
            "psis_pareto_k_max": np.nan,
            "ws_a_psis_warning": fit.trait == "sycophancy" and fit.winner == "M3",
            "adapter": "pymc_ws_a_winner",
            "winner": fit.winner,
            "attempt": fit.attempt,
            "target_accept": fit.target_accept,
            "cache_hit": fit.cache_hit,
            "cache_path": str(fit.cache_path),
            "training_digest": fit.training_digest,
            "is_mock": False,
            "sampling_config": json.dumps(asdict(fit.sampling), sort_keys=True),
        }


def quick_sampling_config() -> SamplingConfig:
    """Return a non-scientific configuration for adapter integration tests."""
    return replace(
        SamplingConfig(),
        draws=100,
        tune=100,
        chains=2,
        cores=2,
        max_predictive_draws=200,
        max_rhat=1.20,
        retry_target_accept=0.95,
        final_target_accept=0.95,
    )
