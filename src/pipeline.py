"""End-to-end training, model selection, real-time scoring, evaluation, and reporting."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import joblib
import numpy as np

from .config import (
    ARTIFACTS_DIR,
    DATA_DIR,
    DetectionConfig,
    FEATURE_COLUMNS,
    ModelSelectionConfig,
    REPORTS_DIR,
    SimulationConfig,
)
from .data_generator import extract_sequences, generate_datasets
from .detector import (
    RealTimeHMMAnomalyDetector,
    evaluate_stream_detection,
    extract_anomaly_intervals,
)
from .model_selection import select_and_train_hmm
from .visualization import (
    plot_anomaly_overlay,
    plot_likelihood_distributions,
    plot_model_selection,
)


def run_pipeline(
    sim_cfg: SimulationConfig = SimulationConfig(),
    ms_cfg: ModelSelectionConfig = ModelSelectionConfig(),
    det_cfg: DetectionConfig = DetectionConfig(),
    data_dir: Path = DATA_DIR,
    artifacts_dir: Path = ARTIFACTS_DIR,
    reports_dir: Path = REPORTS_DIR,
) -> dict[str, object]:
    """Execute the full HMM anomaly detection workflow and persist outputs."""
    data_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    # 1. Generate synthetic multi-regime sensor datasets
    datasets = generate_datasets(config=sim_cfg, output_dir=data_dir, save=True)
    train_df = datasets["normal_train"]
    val_df = datasets["normal_val"]
    test_sequences_df = datasets["test_sequences"]
    test_stream_df = datasets["test_stream"]

    X_train, train_lengths = extract_sequences(train_df)
    X_val, val_lengths = extract_sequences(val_df)

    # 2. Model selection across K=2..8 using BIC on normal training data
    selection = select_and_train_hmm(
        X_train=X_train,
        train_lengths=train_lengths,
        X_val=X_val,
        val_lengths=val_lengths,
        config=ms_cfg,
    )
    selection_df = selection.to_dataframe()
    selection_df.to_csv(reports_dir / "model_selection_metrics.csv", index=False)

    X_train_scaled = selection.scaler.transform(X_train)

    # 3. Calibrate anomaly thresholds from normal training likelihood distributions
    detector = RealTimeHMMAnomalyDetector.from_training_data(
        model=selection.best_model,
        scaler=selection.scaler,
        train_df=train_df,
        X_train_scaled=X_train_scaled,
        train_lengths=train_lengths,
        config=det_cfg,
    )

    # 4. Score discrete test sequences and evaluate sequence-level classification
    scored_sequences = detector.score_test_sequences(test_sequences_df)
    scored_sequences.to_csv(reports_dir / "test_sequence_scores.csv", index=False)
    seq_accuracy = float(
        np.mean(scored_sequences["predicted_anomaly"].astype(int) == scored_sequences["true_is_anomaly"].astype(int))
    )

    # 5. Process continuous test stream via real-time sliding-window detector
    scored_stream = detector.score_stream(test_stream_df)
    scored_stream.to_csv(reports_dir / "scored_test_stream.csv", index=False)

    detected_intervals = extract_anomaly_intervals(
        timesteps=scored_stream["timestep"].to_numpy(),
        is_anomaly=scored_stream["predicted_anomaly"].to_numpy(dtype=bool),
        normalized_lls=scored_stream["normalized_ll"].to_numpy(dtype=float),
        min_run=det_cfg.min_anomaly_run,
    )

    # Check false positive rate on normal validation stream too
    val_stream_scored = detector.score_stream(val_df[val_df["sequence_id"] == 0])
    val_ready = val_stream_scored[val_stream_scored["window_ready"]]
    val_fpr = float(np.mean(val_ready["predicted_anomaly"].to_numpy(dtype=float)))

    stream_eval = evaluate_stream_detection(
        scored_stream=scored_stream,
        window_size=det_cfg.window_size,
        X_train_raw=X_train,
    )

    # 6. Generate visualizations
    plot_model_selection(
        selection_df=selection_df,
        best_n_states=selection.best_n_states,
        output_path=reports_dir / "model_selection.png",
    )
    plot_anomaly_overlay(
        scored_stream=scored_stream,
        detected_intervals=detected_intervals,
        window_threshold=detector.window_threshold,
        window_size=det_cfg.window_size,
        output_path=reports_dir / "anomaly_detection_overlay.png",
    )
    plot_likelihood_distributions(
        model=selection.best_model,
        X_train_scaled=X_train_scaled,
        train_lengths=train_lengths,
        scored_stream=scored_stream,
        scored_sequences=scored_sequences,
        window_threshold=detector.window_threshold,
        sequence_threshold=detector.sequence_threshold,
        window_size=det_cfg.window_size,
        output_path=reports_dir / "likelihood_distributions.png",
    )

    # 7. Persist trained detector & summary report JSON
    joblib.dump(detector, artifacts_dir / "hmm_anomaly_detector.joblib")

    summary: dict[str, object] = {
        "features": list(FEATURE_COLUMNS),
        "selected_n_states": selection.best_n_states,
        "window_size": det_cfg.window_size,
        "window_threshold": detector.window_threshold,
        "sequence_threshold": detector.sequence_threshold,
        "training_window_stats": detector.training_window_stats,
        "training_sequence_stats": detector.training_sequence_stats,
        "test_sequence_accuracy": seq_accuracy,
        "validation_normal_fpr": val_fpr,
        "detected_intervals": [asdict(iv) for iv in detected_intervals],
        "stream_evaluation": stream_eval,
    }
    (reports_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    results = run_pipeline()
    print(json.dumps(results, indent=2))
