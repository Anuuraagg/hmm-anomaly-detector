"""Model selection and training for Gaussian Hidden Markov Models."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from sklearn.preprocessing import StandardScaler

from .config import ModelSelectionConfig


@dataclass(frozen=True)
class CandidateResult:
    """Evaluation metrics for a candidate number of hidden states."""

    n_states: int
    n_params: int
    train_log_likelihood: float
    train_ll_per_sample: float
    val_log_likelihood: float
    val_ll_per_sample: float
    bic: float
    aic: float
    converged: bool


@dataclass
class ModelSelectionOutcome:
    """Winning GaussianHMM, fitted scaler, and full candidate benchmark table."""

    best_model: GaussianHMM
    scaler: StandardScaler
    best_n_states: int
    results: list[CandidateResult]

    def to_dataframe(self) -> pd.DataFrame:
        """Return candidate metrics as a sorted DataFrame."""
        return pd.DataFrame([asdict(r) for r in self.results]).sort_values("n_states")


def count_gaussian_hmm_params(
    n_states: int, n_features: int, covariance_type: str = "full"
) -> int:
    """Compute the number of free parameters in a GaussianHMM."""
    start_params = n_states - 1
    trans_params = n_states * (n_states - 1)
    mean_params = n_states * n_features

    if covariance_type == "full":
        cov_params = n_states * (n_features * (n_features + 1) // 2)
    elif covariance_type == "diag":
        cov_params = n_states * n_features
    elif covariance_type == "spherical":
        cov_params = n_states
    elif covariance_type == "tied":
        cov_params = n_features * (n_features + 1) // 2
    else:
        raise ValueError(f"Unsupported covariance_type: {covariance_type}")

    return start_params + trans_params + mean_params + cov_params


def select_and_train_hmm(
    X_train: np.ndarray,
    train_lengths: list[int],
    X_val: np.ndarray,
    val_lengths: list[int],
    config: ModelSelectionConfig = ModelSelectionConfig(),
) -> ModelSelectionOutcome:
    """Fit StandardScaler on normal training data and select K via BIC across candidates."""
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)

    n_samples, n_features = X_train_scaled.shape
    results: list[CandidateResult] = []
    fitted_models: dict[int, GaussianHMM] = {}

    for k in config.state_candidates:
        best_restart_model: GaussianHMM | None = None
        best_restart_ll = -np.inf

        for restart in range(config.n_restarts):
            seed = config.random_state + restart * 101 + k
            candidate = GaussianHMM(
                n_components=k,
                covariance_type=config.covariance_type,
                n_iter=config.n_iter,
                tol=config.tol,
                random_state=seed,
            )
            candidate.fit(X_train_scaled, lengths=train_lengths)
            train_ll = float(candidate.score(X_train_scaled, lengths=train_lengths))
            if train_ll > best_restart_ll:
                best_restart_ll = train_ll
                best_restart_model = candidate

        assert best_restart_model is not None
        val_ll = float(best_restart_model.score(X_val_scaled, lengths=val_lengths))
        n_params = count_gaussian_hmm_params(k, n_features, config.covariance_type)
        bic = -2.0 * best_restart_ll + n_params * float(np.log(n_samples))
        aic = -2.0 * best_restart_ll + 2.0 * n_params

        results.append(
            CandidateResult(
                n_states=k,
                n_params=n_params,
                train_log_likelihood=best_restart_ll,
                train_ll_per_sample=best_restart_ll / n_samples,
                val_log_likelihood=val_ll,
                val_ll_per_sample=val_ll / len(X_val_scaled),
                bic=bic,
                aic=aic,
                converged=bool(best_restart_model.monitor_.converged),
            )
        )
        fitted_models[k] = best_restart_model

    best_candidate = min(results, key=lambda r: r.bic)
    return ModelSelectionOutcome(
        best_model=fitted_models[best_candidate.n_states],
        scaler=scaler,
        best_n_states=best_candidate.n_states,
        results=results,
    )
