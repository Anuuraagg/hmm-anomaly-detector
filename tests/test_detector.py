"""Unit and integration tests for the Gaussian HMM anomaly detection pipeline."""

from __future__ import annotations

import numpy as np
import pytest

from src.config import DetectionConfig, ModelSelectionConfig, SimulationConfig
from src.data_generator import extract_sequences, generate_datasets
from src.detector import (
    RealTimeHMMAnomalyDetector,
    evaluate_stream_detection,
    extract_anomaly_intervals,
)
from src.model_selection import select_and_train_hmm
from src.visualization import (
    plot_anomaly_overlay,
    plot_likelihood_distributions,
    plot_model_selection,
)


@pytest.fixture(scope="module")
def trained_artifacts():
    """Generate deterministic datasets, select HMM, and calibrate detector once per module."""
    sim_cfg = SimulationConfig(random_state=42)
    datasets = generate_datasets(config=sim_cfg, save=False)

    X_train, train_lengths = extract_sequences(datasets["normal_train"])
    X_val, val_lengths = extract_sequences(datasets["normal_val"])

    ms_cfg = ModelSelectionConfig(state_candidates=(2, 3, 4, 5, 6), n_restarts=2)
    selection = select_and_train_hmm(
        X_train=X_train,
        train_lengths=train_lengths,
        X_val=X_val,
        val_lengths=val_lengths,
        config=ms_cfg,
    )

    det_cfg = DetectionConfig()
    X_train_scaled = selection.scaler.transform(X_train)
    detector = RealTimeHMMAnomalyDetector.from_training_data(
        model=selection.best_model,
        scaler=selection.scaler,
        train_df=datasets["normal_train"],
        X_train_scaled=X_train_scaled,
        train_lengths=train_lengths,
        config=det_cfg,
    )
    return datasets, X_train, train_lengths, selection, detector, det_cfg


def test_generate_datasets_structure(trained_artifacts) -> None:
    datasets, *_ = trained_artifacts
    assert set(datasets.keys()) == {"normal_train", "normal_val", "test_sequences", "test_stream"}

    stream = datasets["test_stream"]
    assert len(stream) == SimulationConfig().stream_length
    assert set(stream["anomaly_type"].unique()) == {
        "normal",
        "vibration_spike",
        "contextual_coupling",
        "thermal_runaway",
        "bearing_wear",
    }

    test_seqs = datasets["test_sequences"]
    assert test_seqs["sequence_id"].nunique() == 10
    seq_labels = test_seqs.groupby("sequence_id")["sequence_is_anomaly"].first()
    assert int(seq_labels.sum()) == 4


def test_model_selection_chooses_true_regime_count(trained_artifacts) -> None:
    *_, selection, _, _ = trained_artifacts
    df = selection.to_dataframe()
    assert list(df["n_states"]) == [2, 3, 4, 5, 6]
    assert bool(df["converged"].all())
    assert selection.best_n_states == 4


def test_realtime_update_matches_score_stream(trained_artifacts) -> None:
    datasets, _, _, _, detector, det_cfg = trained_artifacts
    stream_df = datasets["test_stream"].iloc[:120].copy()

    batch_df = detector.score_stream(stream_df)

    detector.reset_stream()
    manual_results = [
        detector.update([row["vibration_rms"], row["temperature_c"]])
        for _, row in stream_df.iterrows()
    ]

    assert all(not r.ready for r in manual_results[: det_cfg.window_size - 1])
    assert all(r.ready for r in manual_results[det_cfg.window_size - 1 :])

    manual_lls = np.array(
        [r.normalized_ll if r.ready else np.nan for r in manual_results], dtype=float
    )
    np.testing.assert_allclose(
        batch_df["normalized_ll"].to_numpy(dtype=float),
        manual_lls,
        equal_nan=True,
    )
    assert list(batch_df["predicted_anomaly"]) == [r.is_anomaly for r in manual_results]


def test_sequence_and_stream_anomaly_detection(trained_artifacts) -> None:
    datasets, X_train, _, _, detector, det_cfg = trained_artifacts

    scored_seqs = detector.score_test_sequences(datasets["test_sequences"])
    accuracy = float(
        np.mean(scored_seqs["predicted_anomaly"].astype(int) == scored_seqs["true_is_anomaly"].astype(int))
    )
    assert accuracy == 1.0

    scored_stream = detector.score_stream(datasets["test_stream"])
    intervals = extract_anomaly_intervals(
        timesteps=scored_stream["timestep"].to_numpy(),
        is_anomaly=scored_stream["predicted_anomaly"].to_numpy(dtype=bool),
        normalized_lls=scored_stream["normalized_ll"].to_numpy(dtype=float),
        min_run=det_cfg.min_anomaly_run,
    )
    # All 4 injected fault intervals must be flagged
    assert len(intervals) >= 4

    eval_metrics = evaluate_stream_detection(
        scored_stream=scored_stream,
        window_size=det_cfg.window_size,
        X_train_raw=X_train,
    )
    assert eval_metrics["point_metrics"]["roc_auc"] > 0.95
    # Contextual fault must be caught strongly by HMM while missed by static Z-score
    ctx_recall = eval_metrics["fault_type_recall"]["contextual_coupling"]
    assert ctx_recall["hmm_recall"] > 0.80
    assert ctx_recall["hmm_recall"] > ctx_recall["zscore_recall"]


def test_visualization_outputs_created(tmp_path, trained_artifacts) -> None:
    datasets, _, train_lengths, selection, detector, det_cfg = trained_artifacts
    X_train_scaled = selection.scaler.transform(
        datasets["normal_train"][["vibration_rms", "temperature_c"]].to_numpy()
    )
    scored_stream = detector.score_stream(datasets["test_stream"])
    scored_seqs = detector.score_test_sequences(datasets["test_sequences"])
    intervals = extract_anomaly_intervals(
        timesteps=scored_stream["timestep"].to_numpy(),
        is_anomaly=scored_stream["predicted_anomaly"].to_numpy(dtype=bool),
        normalized_lls=scored_stream["normalized_ll"].to_numpy(dtype=float),
        min_run=det_cfg.min_anomaly_run,
    )

    p1 = plot_model_selection(selection.to_dataframe(), selection.best_n_states, tmp_path / "ms.png")
    p2 = plot_anomaly_overlay(
        scored_stream, intervals, detector.window_threshold, det_cfg.window_size, tmp_path / "overlay.png"
    )
    p3 = plot_likelihood_distributions(
        selection.best_model,
        X_train_scaled,
        train_lengths,
        scored_stream,
        scored_seqs,
        detector.window_threshold,
        detector.sequence_threshold,
        det_cfg.window_size,
        tmp_path / "dist.png",
    )

    for p in (p1, p2, p3):
        assert p.exists() and p.stat().st_size > 10_000
