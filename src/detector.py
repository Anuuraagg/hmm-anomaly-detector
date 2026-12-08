"""Real-time sliding-window and sequence-level HMM anomaly detector."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score
from sklearn.preprocessing import StandardScaler

from .config import DetectionConfig, FEATURE_COLUMNS


@dataclass(frozen=True)
class StreamStepResult:
    """Single-step output produced by the real-time sliding-window detector."""

    timestep: int
    ready: bool
    log_likelihood: float | None
    normalized_ll: float | None
    is_anomaly: bool
    decoded_state: int | None


@dataclass(frozen=True)
class AnomalyInterval:
    """Contiguous flagged anomaly interval in a sensor stream."""

    start_timestep: int
    end_timestep: int
    duration: int
    min_normalized_ll: float
    peak_timestep: int


def compute_sliding_window_scores(
    model: GaussianHMM,
    X_scaled: np.ndarray,
    lengths: list[int],
    window_size: int,
    step_size: int = 1,
) -> np.ndarray:
    """Compute length-normalized log-likelihoods for all sliding windows within sequences."""
    scores: list[float] = []
    offset = 0
    for seq_len in lengths:
        seq = X_scaled[offset : offset + seq_len]
        offset += seq_len
        if seq_len < window_size:
            continue
        for start in range(0, seq_len - window_size + 1, step_size):
            window = seq[start : start + window_size]
            scores.append(float(model.score(window)) / window_size)
    return np.asarray(scores, dtype=float)


def compute_sequence_scores(
    model: GaussianHMM,
    scaler: StandardScaler,
    df: pd.DataFrame,
) -> pd.DataFrame:
    """Score each discrete sequence in a DataFrame and return per-sequence log-likelihoods."""
    rows: list[dict[str, float | int | bool]] = []
    for seq_id, group in df.groupby("sequence_id", sort=True):
        ordered = group.sort_values("timestep")
        raw = ordered[list(FEATURE_COLUMNS)].to_numpy(dtype=float)
        scaled = scaler.transform(raw)
        total_ll = float(model.score(scaled))
        norm_ll = total_ll / len(scaled)
        row: dict[str, float | int | bool] = {
            "sequence_id": int(seq_id),
            "length": int(len(scaled)),
            "total_log_likelihood": total_ll,
            "normalized_ll": norm_ll,
        }
        if "sequence_is_anomaly" in ordered.columns:
            row["true_is_anomaly"] = int(ordered["sequence_is_anomaly"].iloc[0])
        if "anomaly_type" in ordered.columns:
            faults = [t for t in ordered["anomaly_type"].unique() if t != "normal"]
            row["anomaly_type"] = faults[0] if faults else "normal"
        rows.append(row)
    return pd.DataFrame(rows)


def extract_anomaly_intervals(
    timesteps: np.ndarray,
    is_anomaly: np.ndarray,
    normalized_lls: np.ndarray,
    min_run: int = 1,
) -> list[AnomalyInterval]:
    """Merge consecutive flagged timesteps into contiguous AnomalyInterval objects."""
    intervals: list[AnomalyInterval] = []
    n = len(timesteps)
    i = 0
    while i < n:
        if not bool(is_anomaly[i]):
            i += 1
            continue
        j = i
        while j < n and bool(is_anomaly[j]):
            j += 1
        if (j - i) >= min_run:
            seg_lls = normalized_lls[i:j]
            local_min_idx = int(np.nanargmin(seg_lls))
            intervals.append(
                AnomalyInterval(
                    start_timestep=int(timesteps[i]),
                    end_timestep=int(timesteps[j - 1]),
                    duration=int(j - i),
                    min_normalized_ll=float(seg_lls[local_min_idx]),
                    peak_timestep=int(timesteps[i + local_min_idx]),
                )
            )
        i = j
    return intervals


class RealTimeHMMAnomalyDetector:
    """Streaming Gaussian HMM anomaly detector using a fixed-capacity sliding window."""

    def __init__(
        self,
        model: GaussianHMM,
        scaler: StandardScaler,
        window_size: int,
        window_threshold: float,
        sequence_threshold: float,
        training_window_stats: dict[str, float],
        training_sequence_stats: dict[str, float],
    ) -> None:
        self.model = model
        self.scaler = scaler
        self.window_size = window_size
        self.window_threshold = window_threshold
        self.sequence_threshold = sequence_threshold
        self.training_window_stats = training_window_stats
        self.training_sequence_stats = training_sequence_stats

        self._buffer: deque[np.ndarray] = deque(maxlen=window_size)
        self._timestep: int = 0

    @classmethod
    def from_training_data(
        cls,
        model: GaussianHMM,
        scaler: StandardScaler,
        train_df: pd.DataFrame,
        X_train_scaled: np.ndarray,
        train_lengths: list[int],
        config: DetectionConfig = DetectionConfig(),
    ) -> RealTimeHMMAnomalyDetector:
        """Calibrate window and sequence thresholds from normal training likelihoods."""
        train_win_lls = compute_sliding_window_scores(
            model=model,
            X_scaled=X_train_scaled,
            lengths=train_lengths,
            window_size=config.window_size,
            step_size=config.step_size,
        )
        win_mean = float(np.mean(train_win_lls))
        win_std = float(np.std(train_win_lls))
        win_quantile = float(np.quantile(train_win_lls, config.threshold_quantile))
        win_sigma = win_mean - config.sigma_multiplier * win_std
        # Conservative lower bound from training distribution
        window_threshold = min(win_quantile, win_sigma)

        train_seq_scores = compute_sequence_scores(model, scaler, train_df)
        seq_lls = train_seq_scores["normalized_ll"].to_numpy(dtype=float)
        seq_mean = float(np.mean(seq_lls))
        seq_std = float(np.std(seq_lls))
        seq_quantile = float(np.quantile(seq_lls, config.sequence_threshold_quantile))
        seq_sigma = seq_mean - config.sigma_multiplier * seq_std
        sequence_threshold = min(seq_quantile, seq_sigma)

        return cls(
            model=model,
            scaler=scaler,
            window_size=config.window_size,
            window_threshold=window_threshold,
            sequence_threshold=sequence_threshold,
            training_window_stats={
                "mean": win_mean,
                "std": win_std,
                "min": float(np.min(train_win_lls)),
                "p005": win_quantile,
                "p01": float(np.quantile(train_win_lls, 0.01)),
                "mean_minus_3_5_std": win_sigma,
                "n_windows": int(len(train_win_lls)),
            },
            training_sequence_stats={
                "mean": seq_mean,
                "std": seq_std,
                "min": float(np.min(seq_lls)),
                "p01": seq_quantile,
                "mean_minus_3_5_std": seq_sigma,
                "n_sequences": int(len(seq_lls)),
            },
        )

    def reset_stream(self) -> None:
        """Clear the internal sliding window buffer before a new stream."""
        self._buffer.clear()
        self._timestep = 0

    def update(self, sample: np.ndarray | list[float] | tuple[float, ...]) -> StreamStepResult:
        """Ingest one sensor reading and score the active window in real time."""
        vec = np.asarray(sample, dtype=float)
        if vec.ndim != 1:
            raise ValueError(f"Expected 1D observation vector, got shape {vec.shape}")

        self._buffer.append(vec)
        current_t = self._timestep
        self._timestep += 1

        if len(self._buffer) < self.window_size:
            return StreamStepResult(
                timestep=current_t,
                ready=False,
                log_likelihood=None,
                normalized_ll=None,
                is_anomaly=False,
                decoded_state=None,
            )

        window_raw = np.vstack(self._buffer)
        window_scaled = self.scaler.transform(window_raw)
        total_ll = float(self.model.score(window_scaled))
        norm_ll = total_ll / self.window_size
        is_anom = bool(norm_ll < self.window_threshold)
        decoded_state = int(self.model.predict(window_scaled)[-1])

        return StreamStepResult(
            timestep=current_t,
            ready=True,
            log_likelihood=total_ll,
            normalized_ll=norm_ll,
            is_anomaly=is_anom,
            decoded_state=decoded_state,
        )

    def score_stream(self, stream_df: pd.DataFrame) -> pd.DataFrame:
        """Process a continuous sensor stream sequentially via update()."""
        ordered = stream_df.sort_values("timestep").reset_index(drop=True)
        features = ordered[list(FEATURE_COLUMNS)].to_numpy(dtype=float)

        self.reset_stream()
        results = [self.update(row) for row in features]

        out = ordered.copy()
        out["window_ready"] = [r.ready for r in results]
        out["window_ll"] = [r.log_likelihood if r.ready else np.nan for r in results]
        out["normalized_ll"] = [r.normalized_ll if r.ready else np.nan for r in results]
        out["predicted_anomaly"] = [r.is_anomaly for r in results]
        out["decoded_state"] = [r.decoded_state if r.ready else -1 for r in results]
        return out

    def score_test_sequences(self, test_sequences_df: pd.DataFrame) -> pd.DataFrame:
        """Compute sequence-level log-likelihoods and flag sequences below threshold."""
        scored = compute_sequence_scores(self.model, self.scaler, test_sequences_df)
        scored["predicted_anomaly"] = scored["normalized_ll"] < self.sequence_threshold
        return scored


def evaluate_stream_detection(
    scored_stream: pd.DataFrame,
    window_size: int,
    X_train_raw: np.ndarray,
    z_threshold: float = 3.0,
) -> dict[str, object]:
    """Evaluate HMM sliding-window performance and compare against a static Z-score baseline."""
    ready_df = scored_stream[scored_stream["window_ready"]].copy()
    y_true_point = ready_df["is_anomaly"].to_numpy(dtype=int)
    y_pred_hmm = ready_df["predicted_anomaly"].to_numpy(dtype=int)
    scores_hmm = -ready_df["normalized_ll"].to_numpy(dtype=float)  # higher = more anomalous

    # Window-overlap ground truth: a window [t-W+1..t] is anomalous if any sample inside is faulty
    all_labels = scored_stream["is_anomaly"].to_numpy(dtype=int)
    overlap_labels = np.array(
        [
            int(np.any(all_labels[max(0, idx - window_size + 1) : idx + 1] == 1))
            for idx in range(len(all_labels))
        ],
        dtype=int,
    )
    y_true_window = overlap_labels[scored_stream["window_ready"].to_numpy(dtype=bool)]

    p_pt, r_pt, f1_pt, _ = precision_recall_fscore_support(
        y_true_point, y_pred_hmm, average="binary", zero_division=0
    )
    p_win, r_win, f1_win, _ = precision_recall_fscore_support(
        y_true_window, y_pred_hmm, average="binary", zero_division=0
    )
    roc_point = float(roc_auc_score(y_true_point, scores_hmm))
    roc_window = float(roc_auc_score(y_true_window, scores_hmm))

    # Static per-feature Z-score baseline fitted on normal training readings
    train_mean = X_train_raw.mean(axis=0)
    train_std = X_train_raw.std(axis=0)
    raw_stream = ready_df[list(FEATURE_COLUMNS)].to_numpy(dtype=float)
    z_scores = np.max(np.abs((raw_stream - train_mean) / train_std), axis=1)
    y_pred_z = (z_scores > z_threshold).astype(int)
    p_z, r_z, f1_z, _ = precision_recall_fscore_support(
        y_true_point, y_pred_z, average="binary", zero_division=0
    )

    # Recall breakdown by fault type (especially contextual_coupling)
    fault_recall: dict[str, dict[str, float]] = {}
    for fault_name in sorted(t for t in ready_df["anomaly_type"].unique() if t != "normal"):
        mask = (ready_df["anomaly_type"] == fault_name).to_numpy()
        fault_recall[fault_name] = {
            "hmm_recall": float(np.mean(y_pred_hmm[mask] == 1)),
            "zscore_recall": float(np.mean(y_pred_z[mask] == 1)),
        }

    return {
        "point_metrics": {
            "precision": float(p_pt),
            "recall": float(r_pt),
            "f1": float(f1_pt),
            "roc_auc": roc_point,
        },
        "window_overlap_metrics": {
            "precision": float(p_win),
            "recall": float(r_win),
            "f1": float(f1_win),
            "roc_auc": roc_window,
        },
        "zscore_baseline_point_metrics": {
            "precision": float(p_z),
            "recall": float(r_z),
            "f1": float(f1_z),
        },
        "fault_type_recall": fault_recall,
    }
