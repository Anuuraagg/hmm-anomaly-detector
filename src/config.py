"""Configuration constants and dataclasses for the HMM anomaly detector."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
REPORTS_DIR = PROJECT_ROOT / "reports"

FEATURE_COLUMNS: tuple[str, ...] = ("vibration_rms", "temperature_c")
REGIME_NAMES: tuple[str, ...] = ("Idle", "Ramp-Up", "Steady Load", "Cooldown")


@dataclass(frozen=True)
class SimulationConfig:
    """Parameters controlling synthetic multi-regime machine sensor generation."""

    random_state: int = 42
    n_train_sequences: int = 24
    n_val_sequences: int = 6
    sequence_length: int = 250
    n_test_normal_sequences: int = 6
    n_test_anomaly_sequences: int = 4
    test_sequence_length: int = 150
    stream_length: int = 1400


@dataclass(frozen=True)
class ModelSelectionConfig:
    """Parameters controlling GaussianHMM candidate search and selection."""

    state_candidates: tuple[int, ...] = (2, 3, 4, 5, 6, 7, 8)
    covariance_type: str = "full"
    n_iter: int = 200
    tol: float = 1e-4
    n_restarts: int = 3
    random_state: int = 42


@dataclass(frozen=True)
class DetectionConfig:
    """Parameters controlling sliding-window scoring and thresholding."""

    window_size: int = 25
    step_size: int = 1
    threshold_quantile: float = 0.005  # 0.5th percentile of normal training window LLs
    sigma_multiplier: float = 3.5      # Reference parametric rule: mean - 3.5 * std
    sequence_threshold_quantile: float = 0.01
    min_anomaly_run: int = 3           # Debounce single-point noise if > 1; kept configurable
