"""Matplotlib visualizations for HMM model selection, likelihoods, and anomaly overlays."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .detector import AnomalyInterval, compute_sliding_window_scores


def _shade_intervals(
    ax: plt.Axes,
    intervals: list[AnomalyInterval],
    color: str = "#e63946",
    alpha: float = 0.20,
    label: str | None = None,
) -> None:
    """Add vertical shaded spans for detected anomaly intervals."""
    for idx, interval in enumerate(intervals):
        ax.axvspan(
            interval.start_timestep,
            interval.end_timestep,
            color=color,
            alpha=alpha,
            label=label if idx == 0 else None,
        )


def plot_anomaly_overlay(
    scored_stream: pd.DataFrame,
    detected_intervals: list[AnomalyInterval],
    window_threshold: float,
    window_size: int,
    output_path: Path,
) -> Path:
    """Plot raw sensor readings overlaid with detected anomaly regions and window likelihood."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    t = scored_stream["timestep"].to_numpy()
    vib = scored_stream["vibration_rms"].to_numpy()
    temp = scored_stream["temperature_c"].to_numpy()
    norm_ll = scored_stream["normalized_ll"].to_numpy()
    true_anom = scored_stream["is_anomaly"].to_numpy(dtype=bool)

    fig, axes = plt.subplots(
        3,
        1,
        figsize=(15, 10),
        sharex=True,
        gridspec_kw={"height_ratios": [1.0, 1.0, 1.05]},
    )

    # Identify ground-truth fault spans for clean reference markers
    gt_intervals = []
    i = 0
    while i < len(t):
        if true_anom[i]:
            j = i
            while j < len(t) and true_anom[j]:
                j += 1
            fault_name = str(scored_stream["anomaly_type"].iloc[i]).replace("_", " ").title()
            gt_intervals.append((int(t[i]), int(t[j - 1]), fault_name))
            i = j
        else:
            i += 1

    # Panel 1: Vibration RMS
    ax0 = axes[0]
    ax0.plot(t, vib, color="#1d3557", linewidth=1.1, label="Vibration RMS (mm/s)")
    _shade_intervals(ax0, detected_intervals, label="HMM Detected Anomaly")
    y_max = float(np.max(vib)) * 1.15
    ax0.set_ylim(-0.05, y_max)
    for idx, (gs, ge, fname) in enumerate(gt_intervals):
        ax0.axvspan(
            gs,
            ge,
            ymin=0.0,
            ymax=0.08,
            color="#f4a261",
            alpha=0.95,
            label="Ground-Truth Fault Window" if idx == 0 else None,
        )
        ax0.text(
            (gs + ge) / 2.0,
            y_max * 0.95,
            fname,
            ha="center",
            va="top",
            fontsize=8.5,
            fontweight="bold",
            color="#9b2226",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="#e63946", alpha=0.9),
        )
    ax0.set_ylabel("Vibration RMS\n(mm/s)", fontsize=10)
    ax0.set_title(
        f"Real-Time Gaussian HMM Anomaly Detection Overlay (Sliding Window W={window_size})",
        fontsize=13,
        fontweight="bold",
        pad=30,
    )
    ax0.grid(alpha=0.25, linestyle="--")
    ax0.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=3,
        fontsize=9,
        frameon=True,
    )

    # Panel 2: Bearing Temperature
    ax1 = axes[1]
    ax1.plot(t, temp, color="#2a9d8f", linewidth=1.1, label="Bearing Temperature (°C)")
    _shade_intervals(ax1, detected_intervals)
    for gs, ge, _ in gt_intervals:
        ax1.axvspan(gs, ge, ymin=0.0, ymax=0.08, color="#f4a261", alpha=0.95)
    ax1.set_ylabel("Temperature\n(°C)", fontsize=10)
    ax1.grid(alpha=0.25, linestyle="--")
    ax1.legend(loc="upper left", fontsize=9, frameon=True)

    # Panel 3: Sliding-Window Normalized Log-Likelihood
    ax2 = axes[2]
    ax2.plot(t, norm_ll, color="#457b9d", linewidth=1.15, label="Window Normalized Log-Likelihood")
    ax2.axhline(
        window_threshold,
        color="#d62828",
        linestyle="--",
        linewidth=1.5,
        label=f"Anomaly Threshold ({window_threshold:.3f})",
    )
    _shade_intervals(ax2, detected_intervals)
    below_mask = np.isfinite(norm_ll) & (norm_ll < window_threshold)
    ax2.fill_between(
        t,
        norm_ll,
        window_threshold,
        where=below_mask,
        interpolate=True,
        color="#e63946",
        alpha=0.45,
        label="Below-Threshold Excursion",
    )
    ax2.set_ylabel("Normalized\nLog-Likelihood", fontsize=10)
    ax2.set_xlabel("Timestep (t)", fontsize=11)
    ax2.grid(alpha=0.25, linestyle="--")
    ax2.legend(loc="lower left", ncol=2, fontsize=9, frameon=True)

    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_model_selection(
    selection_df: pd.DataFrame,
    best_n_states: int,
    output_path: Path,
) -> Path:
    """Plot BIC, AIC, and Train/Val log-likelihood per sample across hidden state counts."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ks = selection_df["n_states"].to_numpy()

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(12.5, 4.8))

    # Left: Information Criteria
    ax0.plot(ks, selection_df["bic"], marker="o", linewidth=2, color="#1d3557", label="BIC (Selection Criterion)")
    ax0.plot(ks, selection_df["aic"], marker="s", linewidth=1.6, linestyle="--", color="#457b9d", label="AIC")
    best_bic = float(selection_df.loc[selection_df["n_states"] == best_n_states, "bic"].iloc[0])
    ax0.axvline(best_n_states, color="#2a9d8f", linestyle=":", linewidth=1.6)
    ax0.scatter([best_n_states], [best_bic], s=140, color="#2a9d8f", zorder=5, label=f"Selected K={best_n_states}")
    ax0.set_title("Model Selection: Information Criteria vs. Hidden States", fontsize=11.5, fontweight="bold")
    ax0.set_xlabel("Number of Hidden States (K)")
    ax0.set_ylabel("Information Criterion (Lower is Better)")
    ax0.set_xticks(ks)
    ax0.grid(alpha=0.25, linestyle="--")
    ax0.legend(frameon=True)

    # Right: Normalized Log-Likelihood
    ax1.plot(ks, selection_df["train_ll_per_sample"], marker="o", linewidth=2, color="#264653", label="Train LL / sample")
    ax1.plot(ks, selection_df["val_ll_per_sample"], marker="^", linewidth=2, color="#e76f51", label="Validation LL / sample")
    ax1.axvline(best_n_states, color="#2a9d8f", linestyle=":", linewidth=1.6, label=f"Selected K={best_n_states}")
    ax1.set_title("Train vs. Validation Log-Likelihood per Sample", fontsize=11.5, fontweight="bold")
    ax1.set_xlabel("Number of Hidden States (K)")
    ax1.set_ylabel("Mean Log-Likelihood per Timestep")
    ax1.set_xticks(ks)
    ax1.grid(alpha=0.25, linestyle="--")
    ax1.legend(frameon=True)

    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_likelihood_distributions(
    model,
    X_train_scaled: np.ndarray,
    train_lengths: list[int],
    scored_stream: pd.DataFrame,
    scored_sequences: pd.DataFrame,
    window_threshold: float,
    sequence_threshold: float,
    window_size: int,
    output_path: Path,
) -> Path:
    """Plot training window LL distribution vs. test stream and sequence-level scores."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    train_win_lls = compute_sliding_window_scores(model, X_train_scaled, train_lengths, window_size)

    ready = scored_stream[scored_stream["window_ready"]]
    test_normal_lls = ready.loc[ready["is_anomaly"] == 0, "normalized_ll"].to_numpy()
    test_anom_lls = ready.loc[ready["is_anomaly"] == 1, "normalized_ll"].to_numpy()

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(13, 4.8))

    # Left: Window log-likelihood histogram
    low_clip = max(float(np.percentile(test_anom_lls, 5)) if len(test_anom_lls) else -10.0, window_threshold - 8.0)
    bins = np.linspace(low_clip, float(np.max(train_win_lls)) + 0.3, 45)
    ax0.hist(train_win_lls, bins=bins, density=True, alpha=0.55, color="#2a9d8f", label="Normal Train Windows")
    ax0.hist(test_normal_lls, bins=bins, density=True, alpha=0.45, color="#457b9d", label="Test Stream Normal")
    if len(test_anom_lls):
        clipped_anom = np.clip(test_anom_lls, low_clip, None)
        ax0.hist(clipped_anom, bins=bins, density=True, alpha=0.55, color="#e63946", label="Test Stream Anomalous (clipped)")
    ax0.axvline(window_threshold, color="#d62828", linestyle="--", linewidth=1.8, label=f"Threshold ({window_threshold:.3f})")
    ax0.set_title("Sliding-Window Log-Likelihood Distribution", fontsize=11.5, fontweight="bold")
    ax0.set_xlabel("Normalized Window Log-Likelihood")
    ax0.set_ylabel("Density")
    ax0.grid(alpha=0.25, linestyle="--")
    ax0.legend(fontsize=8.5, frameon=True)

    # Right: Sequence-level test set bar chart
    seq_ids = scored_sequences["sequence_id"].to_numpy()
    seq_lls = scored_sequences["normalized_ll"].to_numpy()
    is_anom_seq = scored_sequences["true_is_anomaly"].to_numpy(dtype=bool)
    colors = ["#e63946" if flag else "#2a9d8f" for flag in is_anom_seq]
    ax1.bar(seq_ids, seq_lls, color=colors, edgecolor="#1d3557", alpha=0.85)
    ax1.axhline(sequence_threshold, color="#d62828", linestyle="--", linewidth=1.8, label=f"Sequence Threshold ({sequence_threshold:.3f})")
    ax1.set_title("Test Set Sequence Normalized Log-Likelihoods", fontsize=11.5, fontweight="bold")
    ax1.set_xlabel("Test Sequence ID (0–5 Normal, 6–9 Faulty)")
    ax1.set_ylabel("Sequence Normalized Log-Likelihood")
    ax1.set_xticks(seq_ids)
    ax1.grid(axis="y", alpha=0.25, linestyle="--")
    ax1.legend(frameon=True)

    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return output_path
