# Real-Time Anomaly Detection with Gaussian Hidden Markov Models

End-to-end real-time anomaly detection system for sequential machine sensor telemetry using **Gaussian Hidden Markov Models (`hmmlearn`)**, **BIC-based model selection**, **training-distribution thresholding**, **sliding-window streaming inference**, and **matplotlib overlays**.

## Project Structure

```text
hmm_anomaly_detector/
├── data/                         # Generated normal train/val, test sequences, and test stream CSVs
├── artifacts/                    # Saved calibrated RealTimeHMMAnomalyDetector (.joblib)
├── reports/                      # Metrics CSV/JSON and diagnostic visualizations (.png)
├── src/
│   ├── config.py                 # Simulation, model selection, detection configs & paths
│   ├── data_generator.py         # Multi-regime sensor simulator + 4 realistic fault types
│   ├── model_selection.py        # StandardScaler + GaussianHMM BIC/AIC/Val-LL selection
│   ├── detector.py               # RealTimeHMMAnomalyDetector (deque sliding window + sequence scoring)
│   ├── visualization.py          # Sensor + anomaly overlay, model selection & LL distribution plots
│   └── pipeline.py               # End-to-end training, evaluation & reporting entry point
├── tests/
│   └── test_detector.py          # Unit & integration tests for streaming parity, selection & plots
└── requirements.txt
```

## Architecture & Methodology

### 1. Simulated Multi-Regime Sensor Data (`src/data_generator.py`)
The simulator models a rotating industrial asset (e.g., CNC spindle / turbine bearing) monitoring two correlated channels:
- `vibration_rms` (mm/s)
- `temperature_c` (°C)

Normal operation follows a 4-state cyclic Markov chain:
`Idle` → `Ramp-Up` → `Steady Load` → `Cooldown` → `Idle`

To evaluate both magnitude-based and temporal/relational anomaly detection, the test stream and test sequences inject four distinct fault scenarios:
1. **Vibration Spike (`vibration_spike`)**: Sudden high-frequency mechanical impact burst.
2. **Contextual Coupling Fault (`contextual_coupling`)**: Vibration stays near `Steady Load` (~1.72 mm/s) while temperature stays at `Idle` (~38.2 °C) with rapid regime oscillation. Individual sensor values remain inside global min/max bounds, so static per-feature Z-score thresholds fail to detect it, whereas the Gaussian HMM flags the improbable joint emission and transition sequence.
3. **Thermal Runaway (`thermal_runaway`)**: Progressive bearing overheating from lubrication loss.
4. **Bearing Wear (`bearing_wear`)**: Sustained upward drift and elevated vibration noise.

### 2. Model Selection Process (`src/model_selection.py`)
1. Features are standardized using `StandardScaler` fitted strictly on normal training data.
2. Candidate `GaussianHMM` models with `covariance_type="full"` are trained across hidden state counts $K \in \{2, 3, 4, 5, 6, 7, 8\}$ using 3 EM random restarts per $K$ (selecting the highest training log-likelihood restart).
3. For each candidate $K$, we compute:
   - Training and held-out normal validation log-likelihood per sample
   - **Akaike Information Criterion (AIC)**: $-2\ell + 2p$
   - **Bayesian Information Criterion (BIC)**: $-2\ell + p \ln N$, where $p = (K - 1) + K(K - 1) + K d + K \frac{d(d + 1)}{2}$
4. **Rationale for Chosen $K$**: Model selection chooses the $K$ that minimizes **BIC**. Below the true regime count ($K < 4$), emission mixtures collapse distinct operating regimes, hurting likelihood; above it ($K > 4$), extra transition and full-covariance parameters ($O(K^2)$) yield negligible validation likelihood gain while incurring a steep BIC complexity penalty. Thus BIC recovers the parsimonious 4-state operating structure.

### 3. Threshold Calibration & Sliding-Window Real-Time Scoring (`src/detector.py`)
- **Length-Normalized Scoring**: Both sequence-level and sliding-window scores use length-normalized log-likelihood $\bar{\ell} = \frac{1}{W}\log P(x_{t-W+1:t} \mid \lambda)$ so scores remain comparable across sequence lengths.
- **Training-Based Threshold**: `RealTimeHMMAnomalyDetector.from_training_data` evaluates all non-straddling sliding windows ($W=25$, step 1) across normal training sequences and sets the threshold conservatively from the training distribution (`min(quantile_0.005, mean - 3.5 * std)`), with an analogous threshold for whole-sequence scoring.
- **Real-Time Streaming**: `RealTimeHMMAnomalyDetector.update(sample)` maintains a fixed-capacity `collections.deque(maxlen=W)` buffer. Once warmed up ($t \ge W - 1$), each incoming sample triggers exact forward-algorithm window scoring and Viterbi current-state decoding, flagging windows with $\bar{\ell} < \text{threshold}$. Contiguous flags are merged by `extract_anomaly_intervals`.

### 4. Visualizations (`src/visualization.py`)
Running the pipeline generates three diagnostic plots in `reports/`:
- `reports/anomaly_detection_overlay.png`: Raw `vibration_rms` and `temperature_c` traces overlaid with shaded HMM-detected anomaly intervals, ground-truth fault spans, and the sliding-window normalized log-likelihood curve against the threshold.
- `reports/model_selection.png`: BIC, AIC, and Train/Validation log-likelihood curves across $K = 2 \dots 8$.
- `reports/likelihood_distributions.png`: Training vs. test window log-likelihood histograms and test-sequence bar chart.

## Observed Model Selection & Evaluation Results

### Hidden State Selection (`reports/model_selection_metrics.csv`)

| $K$ | Free Params ($p$) | Train LL / Sample | Val LL / Sample | AIC | BIC | Selected |
|---:|---:|---:|---:|---:|---:|:---:|
| 2 | 13 | -0.0970 | -0.0518 | 1,189.43 | 1,276.52 | |
| 3 | 23 | 0.5793 | 0.6916 | -6,905.81 | -6,751.72 | |
| **4** | **35** | **1.0286** | **1.0396** | **-12,273.23** | **-12,038.75** | **Yes** |
| 5 | 49 | 1.0298 | 1.0392 | -12,259.58 | -11,931.30 | |
| 6 | 65 | 1.0304 | 1.0364 | -12,235.28 | -11,799.81 | |
| 7 | 83 | 1.0321 | 1.0346 | -12,219.49 | -11,663.43 | |
| 8 | 103 | 1.0340 | 1.0351 | -12,201.81 | -11,511.76 | |

Both **BIC** (-12,038.75) and **Validation LL / sample** (1.0396) peak at **$K = 4$**, accurately recovering the 4 underlying operating regimes without overfitting.

### Detection Performance (`reports/summary.json`)
- **Calibrated Thresholds**: Window threshold = `0.0410` (`min(p0.005, mean - 3.5*std)` over 5,424 normal windows); sequence threshold = `0.7741`.
- **Test Sequences (10 sequences)**: **100% accuracy** (all 6 normal sequences ≥ `0.940`, all 4 faulty sequences ≤ `-11.032`).
- **Validation Normal Stream FPR**: **0.0%** false positives.
- **Continuous Test Stream (`W = 25`)**:
  - Detected all 4 injected fault intervals (`[250, 298]`, `[540, 623]`, `[861, 948]`, `[1151, 1238]`) with 0–1 timestep onset latency and 0 false-alarm intervals.
  - Window-overlap metrics: Precision = `1.000`, Recall = `0.994`, F1 = `0.997`, ROC-AUC = `1.000`.
  - Point-level metrics: Precision = `0.689` (due to the 24-step trailing window flush after fault end), Recall = `0.991`, F1 = `0.813`, ROC-AUC = `0.965`.
  - **Comparison vs. Static Z-Score Baseline ($|z| > 3.0$)**: Static Z-score achieved only `0.088` overall recall (`0.162` F1) and `0.000` recall on both `contextual_coupling` and `thermal_runaway`, whereas the Gaussian HMM achieved `1.000` and `0.985` recall respectively.

## Quickstart

From `hmm_anomaly_detector/`:

```bash
# Install dependencies
python -m pip install -r requirements.txt

# Run end-to-end training, model selection, evaluation, and plotting
python -m src.pipeline

# Run unit and integration tests
pytest -v
```
