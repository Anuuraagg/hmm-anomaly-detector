"""Synthetic multi-regime industrial sensor generator with normal and faulty streams."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .config import DATA_DIR, FEATURE_COLUMNS, REGIME_NAMES, SimulationConfig


# True 4-state Markov operating regimes: Idle -> Ramp-Up -> Steady Load -> Cooldown
TRUE_START_PROBS = np.array([0.70, 0.20, 0.05, 0.05], dtype=float)

TRUE_TRANSITION_MATRIX = np.array(
    [
        [0.93, 0.07, 0.00, 0.00],  # Idle -> Ramp-Up
        [0.00, 0.88, 0.12, 0.00],  # Ramp-Up -> Steady Load
        [0.00, 0.00, 0.94, 0.06],  # Steady Load -> Cooldown
        [0.10, 0.00, 0.00, 0.90],  # Cooldown -> Idle
    ],
    dtype=float,
)

TRUE_MEANS = np.array(
    [
        [0.45, 38.0],  # Idle
        [1.10, 48.0],  # Ramp-Up
        [1.75, 58.5],  # Steady Load
        [0.80, 44.0],  # Cooldown
    ],
    dtype=float,
)

TRUE_COVS = np.array(
    [
        [[0.008, 0.018], [0.018, 0.40]],
        [[0.014, 0.045], [0.045, 0.65]],
        [[0.012, 0.030], [0.030, 0.60]],
        [[0.012, 0.035], [0.035, 0.50]],
    ],
    dtype=float,
)


@dataclass(frozen=True)
class AnomalySegment:
    """Metadata describing an injected fault interval in a sensor stream."""

    start: int
    end: int
    anomaly_type: str
    description: str


def _simulate_normal_sequence(
    length: int,
    rng: np.random.Generator,
    start_state: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample a single normal multivariate sensor sequence from the Markov regime model."""
    n_states = len(TRUE_START_PROBS)
    states = np.empty(length, dtype=int)
    observations = np.empty((length, len(FEATURE_COLUMNS)), dtype=float)

    current_state = (
        int(rng.choice(n_states, p=TRUE_START_PROBS))
        if start_state is None
        else start_state
    )

    for t in range(length):
        states[t] = current_state
        observations[t] = rng.multivariate_normal(
            TRUE_MEANS[current_state], TRUE_COVS[current_state]
        )
        current_state = int(rng.choice(n_states, p=TRUE_TRANSITION_MATRIX[current_state]))

    observations[:, 0] = np.clip(observations[:, 0], 0.05, None)
    return observations, states


def _inject_anomaly(
    observations: np.ndarray,
    states: np.ndarray,
    segment: AnomalySegment,
    rng: np.random.Generator,
) -> None:
    """Inject a realistic machine fault into observations in-place over [start, end)."""
    s, e = segment.start, segment.end
    span = e - s

    if segment.anomaly_type == "vibration_spike":
        burst = 1.75 + rng.normal(0.0, 0.30, size=span)
        observations[s:e, 0] += burst
        observations[s:e, 1] += np.linspace(0.0, 2.5, span)
    elif segment.anomaly_type == "contextual_coupling":
        # Values remain inside marginal global bounds, but violate state coupling & dynamics:
        # high vibration paired with cold Idle temperature and rapid regime oscillation.
        for offset in range(span):
            idx = s + offset
            states[idx] = 2 if offset % 2 == 0 else 0
            observations[idx, 0] = 1.72 + rng.normal(0.0, 0.09)
            observations[idx, 1] = 38.2 + rng.normal(0.0, 0.55)
    elif segment.anomaly_type == "thermal_runaway":
        ramp = np.linspace(3.0, 14.5, span)
        observations[s:e, 1] += ramp + rng.normal(0.0, 0.7, size=span)
        observations[s:e, 0] += rng.normal(0.15, 0.25, size=span)
    elif segment.anomaly_type == "bearing_wear":
        observations[s:e, 0] += 0.90 + rng.normal(0.0, 0.22, size=span)
        observations[s:e, 1] += 4.5 + rng.normal(0.0, 0.8, size=span)
    else:
        raise ValueError(f"Unsupported anomaly_type: {segment.anomaly_type}")

    observations[s:e, 0] = np.clip(observations[s:e, 0], 0.05, None)


def _sequences_to_dataframe(
    sequences: list[np.ndarray],
    state_seqs: list[np.ndarray],
    labels: list[np.ndarray] | None = None,
    anomaly_types: list[list[str]] | None = None,
    seq_labels: list[int] | None = None,
) -> pd.DataFrame:
    """Convert a list of sensor sequences into a tidy indexed DataFrame."""
    frames: list[pd.DataFrame] = []
    for seq_id, (obs, states) in enumerate(zip(sequences, state_seqs)):
        length = len(obs)
        df = pd.DataFrame(
            {
                "sequence_id": seq_id,
                "timestep": np.arange(length, dtype=int),
                FEATURE_COLUMNS[0]: np.round(obs[:, 0], 5),
                FEATURE_COLUMNS[1]: np.round(obs[:, 1], 5),
                "true_state": states,
                "true_regime": [REGIME_NAMES[s] for s in states],
            }
        )
        if labels is not None:
            df["is_anomaly"] = labels[seq_id].astype(int)
        if anomaly_types is not None:
            df["anomaly_type"] = anomaly_types[seq_id]
        if seq_labels is not None:
            df["sequence_is_anomaly"] = int(seq_labels[seq_id])
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def generate_datasets(
    config: SimulationConfig = SimulationConfig(),
    output_dir: Path = DATA_DIR,
    save: bool = True,
) -> dict[str, pd.DataFrame]:
    """Generate normal train/val sequences, labeled test sequences, and a continuous test stream."""
    rng = np.random.default_rng(config.random_state)

    # 1. Normal training sequences
    train_obs, train_states = [], []
    for _ in range(config.n_train_sequences):
        obs, st = _simulate_normal_sequence(config.sequence_length, rng)
        train_obs.append(obs)
        train_states.append(st)
    train_df = _sequences_to_dataframe(train_obs, train_states)

    # 2. Normal held-out validation sequences (for unbiased model selection & FPR check)
    val_obs, val_states = [], []
    for _ in range(config.n_val_sequences):
        obs, st = _simulate_normal_sequence(config.sequence_length, rng)
        val_obs.append(obs)
        val_states.append(st)
    val_df = _sequences_to_dataframe(val_obs, val_states)

    # 3. Sequence-level test set (6 normal + 4 anomalous sequences)
    fault_cycle = [
        ("vibration_spike", "High-frequency vibration shock"),
        ("contextual_coupling", "Cold temperature paired with high vibration & erratic jumps"),
        ("thermal_runaway", "Progressive overheating from lubrication loss"),
        ("bearing_wear", "Sustained vibration & temperature drift from bearing wear"),
    ]
    test_seq_obs, test_seq_states, test_seq_point_labels = [], [], []
    test_seq_types: list[list[str]] = []
    test_seq_flags: list[int] = []

    for _ in range(config.n_test_normal_sequences):
        obs, st = _simulate_normal_sequence(config.test_sequence_length, rng)
        test_seq_obs.append(obs)
        test_seq_states.append(st)
        test_seq_point_labels.append(np.zeros(config.test_sequence_length, dtype=int))
        test_seq_types.append(["normal"] * config.test_sequence_length)
        test_seq_flags.append(0)

    for fault_name, fault_desc in fault_cycle[: config.n_test_anomaly_sequences]:
        obs, st = _simulate_normal_sequence(config.test_sequence_length, rng)
        seg = AnomalySegment(start=45, end=105, anomaly_type=fault_name, description=fault_desc)
        _inject_anomaly(obs, st, seg, rng)
        pt_lbl = np.zeros(config.test_sequence_length, dtype=int)
        pt_lbl[seg.start : seg.end] = 1
        pt_types = ["normal"] * config.test_sequence_length
        for idx in range(seg.start, seg.end):
            pt_types[idx] = fault_name
        test_seq_obs.append(obs)
        test_seq_states.append(st)
        test_seq_point_labels.append(pt_lbl)
        test_seq_types.append(pt_types)
        test_seq_flags.append(1)

    test_sequences_df = _sequences_to_dataframe(
        test_seq_obs,
        test_seq_states,
        labels=test_seq_point_labels,
        anomaly_types=test_seq_types,
        seq_labels=test_seq_flags,
    )

    # 4. Continuous real-time test stream with 4 distinct anomaly regions
    stream_obs, stream_states = _simulate_normal_sequence(config.stream_length, rng, start_state=0)
    stream_labels = np.zeros(config.stream_length, dtype=int)
    stream_types = ["normal"] * config.stream_length

    stream_segments = [
        AnomalySegment(250, 275, "vibration_spike", "Sudden mechanical impact spike"),
        AnomalySegment(
            540,
            600,
            "contextual_coupling",
            "Contextual fault: high vibration while temperature remains at Idle level",
        ),
        AnomalySegment(860, 925, "thermal_runaway", "Lubrication failure causing thermal runaway"),
        AnomalySegment(1150, 1215, "bearing_wear", "Sustained bearing wear vibration & heat drift"),
    ]
    for seg in stream_segments:
        if seg.end <= config.stream_length:
            _inject_anomaly(stream_obs, stream_states, seg, rng)
            stream_labels[seg.start : seg.end] = 1
            for idx in range(seg.start, seg.end):
                stream_types[idx] = seg.anomaly_type

    test_stream_df = _sequences_to_dataframe(
        [stream_obs],
        [stream_states],
        labels=[stream_labels],
        anomaly_types=[stream_types],
    )

    datasets = {
        "normal_train": train_df,
        "normal_val": val_df,
        "test_sequences": test_sequences_df,
        "test_stream": test_stream_df,
    }

    if save:
        output_dir.mkdir(parents=True, exist_ok=True)
        for name, df in datasets.items():
            df.to_csv(output_dir / f"{name}.csv", index=False)

    return datasets


def extract_sequences(df: pd.DataFrame) -> tuple[np.ndarray, list[int]]:
    """Convert a grouped sequence DataFrame into concatenated array and sequence lengths."""
    arrays: list[np.ndarray] = []
    lengths: list[int] = []
    for _, group in df.groupby("sequence_id", sort=True):
        arr = group.sort_values("timestep")[list(FEATURE_COLUMNS)].to_numpy(dtype=float)
        arrays.append(arr)
        lengths.append(len(arr))
    return np.vstack(arrays), lengths
