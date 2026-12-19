# 🏎️ F1 2024 — Lap Time & Race Outcome Prediction

Two-stage machine learning on real **2024 Formula 1 timing data** from [FastF1](https://docs.fastf1.dev/):

1. **Lap time regression.** Predict how long a lap will take from tyre compound, tyre age, fuel load, driver, team, circuit and weather. XGBoost reaches an **R² of 0.92 and an MAE of 1.13 s**.
2. **Race outcome forecast.** A bidirectional LSTM reads the first half of a driver's race and predicts their finishing group (P1–P4 … P17–P20). It gets **49% top-1 accuracy** on held-out races, against 45% for a grid-position baseline. Inputs include the XGBoost model's lap-time predictions and residuals.

![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-3.2-189fdd)
![PyTorch](https://img.shields.io/badge/PyTorch-BiLSTM-EE4C2C?logo=pytorch&logoColor=white)
![FastF1](https://img.shields.io/badge/data-FastF1-e10600)

---

## Results

### Lap time regression (10,457 laps, rounds 1–10, 80/20 split)

| Model | MAE | RMSE | R² |
|---|---|---|---|
| Linear Regression | 5.34 s | 7.43 s | 0.429 |
| Random Forest | 1.24 s | 3.07 s | 0.903 |
| **XGBoost** | **1.13 s** | **2.86 s** | **0.916** |

![Lap time model comparison](results.png)

Track and air temperature rank as the most important features. Each circuit has a fairly distinctive weather profile, so temperature acts partly as a stand-in for the circuit itself. Lap number (fuel burn-off) and tyre age come next.

### Race outcome LSTM (mid-race forecast, 2024 season, 5 held-out races)

The model predicts the finishing group from the first half of the race: **49.0% top-1 accuracy vs 44.9% for a grid-position baseline**.

| First 50% of each race (98 driver-races) | Top-1 | Top-2 | Within one bucket |
|---|---|---|---|
| **LSTM** | **49.0%** | **77.6%** | **84.7%** |
| Grid-position baseline | 44.9% | — | 81.6% |
| Majority-class baseline | 20.4% | — | 40.8% |
| Random | 20% | 40% | — |

The margin over the grid baseline is 4 drivers out of 98, which is within noise. Repeating the training with five other seeds gave 41.8–51.0% top-1 (mean 46.3%), so this model has not been shown to beat "everyone finishes where they started".

| Share of race observed | Top-1 | Top-2 | Within one bucket | Grid-baseline top-1 |
|---|---|---|---|---|
| 25% | 48.0% | 68.4% | 79.6% | 44.9% |
| 50% | 49.0% | 77.6% | 84.7% | 44.9% |
| 75% | 48.0% | 73.5% | 86.7% | 44.9% |

Seeing more of the race does not measurably improve top-1 accuracy. The validation races are also used for early stopping and there is no separate test set, so these figures lean optimistic.

<p align="center"><img src="lstm_confusion.png" width="520" alt="Confusion matrix"></p>

![LSTM training curves](lstm_training.png)

Validation loss bottoms out around epoch 20 and then rises while training loss keeps falling, so the model overfits quickly. The saved checkpoint is the one with the lowest validation loss, and the confusion matrix above uses it.

---

## Quick start

```bash
git clone https://github.com/atomicdecay314/f1-lap-prediction.git
cd f1-lap-prediction
pip install -r requirements.txt
jupyter notebook
```

Run **`f1_lap_prediction.ipynb` first**, then **`lstm_extension.ipynb`**. The second notebook loads the encoders and XGBoost model saved by the first.

> The first run downloads FastF1 session data, which takes 5–10 minutes. Later runs read from the local `cache/` folder. The repo already includes the trained models and `laps_raw.csv`, so you can go straight to the inference cells.

---

## Project Structure

```
├── f1_lap_prediction.ipynb   # Notebook 1 — Lap time regression
├── lstm_extension.ipynb      # Notebook 2 — Race outcome LSTM (run Notebook 1 first)
├── xgb_model.pkl             # Trained XGBoost model (saved by Notebook 1)
├── encoders.pkl              # Label encoders for categorical features (saved by Notebook 1)
├── lstm_best.pt              # Best LSTM checkpoint (saved by Notebook 2)
├── laps_raw.csv              # Cached raw lap data (avoids re-downloading)
├── cache/                    # FastF1 session cache directory
├── results.png               # Notebook 1 model comparison plots
├── lstm_training.png         # Notebook 2 training curves
├── lstm_confusion.png        # Notebook 2 confusion matrix
└── lstm_cutoff_results.csv   # Notebook 2 cutoff sweep
```

---

## Notebook 1 — Lap Time Regression

**Goal:** Given a snapshot of a single lap (driver, team, circuit, tyre type, tyre age, weather), predict the lap time in seconds.

### Features

| Feature | What it captures |
|---|---|
| `LapNumber` | Fuel burn-off — cars get faster as fuel depletes |
| `LapFrac` | Normalised lap position across different race lengths |
| `TyreLife` | How many laps the current tyre has been on |
| `TyreLife²` | Non-linear tyre degradation curve |
| `Compound` | SOFT / MEDIUM / HARD — different grip and wear profiles |
| `Driver` | Individual driver pace delta |
| `Team` | Car performance baseline |
| `EventName` | Circuit-specific lap time baseline |
| `TrackTemp` | Higher track temperature increases grip but also tyre wear |
| `AirTemp` | Affects engine cooling and aerodynamic performance |

### Models Trained

| Model | Notes |
|---|---|
| Linear Regression | Baseline — fast, interpretable |
| Random Forest | 200 trees, max depth 12 |
| XGBoost | 300 estimators, learning rate 0.05 — best performer |

**Metrics:** MAE, RMSE, R² on an 80/20 train/test split.

### Inference

```python
predict_lap_time(
    driver="VER", team="Red Bull Racing", event="Bahrain Grand Prix",
    compound="MEDIUM", lap_number=20, tyre_life=10,
    total_laps=57, track_temp=38.0, air_temp=26.0
)
# → e.g. 93.4 seconds
```

Handles unseen drivers/circuits gracefully via median-index fallback.

### Saved Artifacts

Running this notebook saves:
- `xgb_model.pkl` — the trained XGBoost regressor
- `encoders.pkl` — LabelEncoders for Compound, Driver, Team, EventName
- `laps_raw.csv` — raw lap data cache
- `results.png` — model comparison plots

---

## Notebook 2 — Race Outcome LSTM

**Goal:** Given a driver's laps from the first part of a race (50% by default), predict which finishing position group (bucket) they end up in.

> **Prerequisite:** Run Notebook 1 first — this notebook loads `encoders.pkl` and `xgb_model.pkl`.

### Position Buckets

Rather than predicting the exact finishing position (too noisy), drivers are grouped into 5 buckets:

| Bucket | Positions |
|---|---|
| 0 | P1 – P4 |
| 1 | P5 – P8 |
| 2 | P9 – P12 |
| 3 | P13 – P16 |
| 4 | P17 – P20 |

### Features (10 per lap)

Sequences are truncated to `LapNumber <= ceil(OBSERVE_FRAC × total race laps)`, where total race laps is the highest lap number of any driver in that race. Sequences with fewer than 3 laps are dropped. Each remaining lap is a 10-dimensional vector:

| # | Feature | Notes |
|---|---|---|
| 1 | `LapNumber` | Current lap count |
| 2 | `LapTimeNorm` | Lap time normalised against the median of the observed laps |
| 3 | `TyreLife` | Laps on current tyre set |
| 4 | `Compound_enc` | Encoded tyre compound |
| 5 | `IsPit` | Binary flag — did the driver pit this lap? |
| 6 | `Driver_enc` | Encoded driver identifier (constant across laps) |
| 7 | `Team_enc` | Encoded team (constant across laps) |
| 8 | `GridPosition` | Starting grid slot, pit-lane start = 20 (constant across laps) |
| 9 | `XGB_PredNorm` | XGBoost predicted lap time, normalised — captures expected pace |
| 10 | `XGB_Residual` | Actual − predicted — captures pace deviation from model |

Track position is left out because late-race positions give away the result. The XGBoost model is used as saved by Notebook 1, which trained it on a random split of laps from rounds 1–10, so for those rounds its predictions have seen some lap times from the same race.

### Model Architecture

```
Input  (batch, observed_laps, 10 features)
  │
  ▼
BiLSTM Layer 1  (hidden=64 per direction → 128 combined, dropout=0.3)
  │
BiLSTM Layer 2  (hidden=32 per direction → 64 combined)
  │  take last timestep output
  ▼
LayerNorm(64) → Dropout(0.3)
  │
Linear(64 → 5)
  │
Softmax → P(bucket 0), P(bucket 1), ..., P(bucket 4)
```

The **bidirectional** design reads the observed laps in both directions. Laps after the cutoff are never part of the input.

**Split:** `GroupShuffleSplit` by round, so whole races are held out. The feature scaler and class weights are fitted on the training races only.

**Training:** up to 100 epochs with early stopping (patience 15), Adam optimizer with CosineAnnealingLR scheduling, class-weighted CrossEntropyLoss to handle bucket imbalance. Best checkpoint saved to `lstm_best.pt`.

### Inference

```python
predict_finish_position(driver="VER", round_number=5, top_k=3)

# 🏎️  Driver: VER | Round: 5 (training race, laps 1–28)
#    Actual finish : P1  →  P1–P4
#    Predicted (top 3):
#      1. P1–P4       (55.5%) ✓
#      2. P5–P8       (39.3%)
#      3. P17–P20     (2.3%)
```

### Evaluation Outputs

- `lstm_training.png` — loss, Top-1 accuracy, and Top-2 accuracy curves for each epoch trained
- `lstm_confusion.png` — 5×5 confusion matrix of predicted vs actual buckets
- `lstm_cutoff_results.csv` — accuracy at 25%, 50% and 75% of race distance

---

## Configuration

**Notebook 1** — top of imports cell:
```python
ROUNDS = list(range(1, 11))   # Change to range(1, 25) for the full 2024 season
```

**Notebook 2** — top of Cell A:
```python
ROUNDS = list(range(1, 25))   # Full season; reduce for faster iteration
N_BUCKETS = 5                  # Number of finishing position buckets
OBSERVE_FRAC = 0.5             # Fraction of each race the model sees
DROP_POSITION_FEATURES = True  # Leave per-lap track position out
CUTOFFS = [0.25, 0.5, 0.75]    # Cutoffs compared in the sweep
```

Both notebooks use `CACHE_DIR = Path("cache")` for FastF1 session caching.

---

## Data Source

All data comes from [FastF1](https://docs.fastf1.dev/), an open-source Python library for accessing official F1 timing, telemetry, and session data. No manual data collection required — the library handles authentication and download automatically.

---

## Limitations and next steps

- **Unseen drivers or circuits** get the middle encoder index. Target or one-hot encoding would handle them more cleanly.
- **Next ideas:** train the regressor on the full season, add safety-car and track-status flags, and include qualifying pace as a feature.
