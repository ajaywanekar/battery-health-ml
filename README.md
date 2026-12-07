# Lithium-Ion Battery Health and Remaining-Life Prediction

Predicts the **State of Health (SOH)** and **Remaining Useful Life (RUL)** of lithium-ion cells from
NASA Ames charge/discharge ageing data, using only signals a battery management system can see in normal use.
Every result is measured on a battery the model **never saw in training**.

Why it matters: in Battery Energy Storage Systems (BESS) and EVs, knowing how healthy each cell is and how many
cycles it has left lets operators plan replacement and maintenance before a cell fails.

![Predicted vs measured State of Health for each held-out battery](docs/soh_predictions.png)

## Results (leave-one-battery-out, 4 cells, 636 discharge cycles)

| Model | SOH RMSE (percentage points) | SOH MAE | R² |
|---|---|---|---|
| **XGBoost** | **3.13** | 2.73 | 0.86 |
| Random Forest | 3.21 | 2.72 | 0.86 |
| Linear Regression | 3.32 | 3.08 | 0.87 |
| Gaussian Process | 3.71 | 2.87 | 0.81 |

- **RUL:** mean absolute error of **20.5 cycles** when predicting at 50% and 75% of each battery's life (cells reached end of life after 97–125 cycles).
- **Uncertainty:** the calibrated Gaussian Process 95% band contains the true SOH for **92%** of cycles, but it is wide (±16 points on average) because only four cells are available to learn from.

**Live dashboard:** https://ajaywanekar.github.io/battery-health-ml/results/dashboard.html (source: [`results/dashboard.html`](results/dashboard.html)). It shows each battery's health trend, the predictions, the uncertainty band and the RUL checks.

## Data

NASA Ames Prognostics Center of Excellence, Li-ion Battery Ageing dataset: cells **B0005, B0006, B0007 and B0018**. These are 18650 cells (rated capacity 2.0 Ah) at 24 °C, with the following test cycle:

1. Charge at constant current (1.5 A) to 4.2 V.
2. Hold at constant voltage until the current falls to 20 mA.
3. Discharge at 2 A to 2.7, 2.5, 2.2 or 2.5 V, depending on the cell.

The cells were cycled until about 30% capacity loss. **SOH = measured capacity / 2.0 Ah**. **End of life = SOH 70% (1.4 Ah)**.

The `.mat` files are not stored in this repo. Put `B0005.mat`, `B0006.mat`, `B0007.mat` and `B0018.mat` in `data_raw/`.
Source: NASA Open Data Portal ("Li-ion Battery Aging Datasets"). The official page currently lists no files, so a public mirror is used:
`https://media.githubusercontent.com/media/USTC-AI4EEE/RUL-Mamba/main/Data/NASA_Data/B0005.mat` (same path for the other cells).

## Method

1. **Features** (`src/extract_features.py`): one row per discharge cycle. The features use only partial or early signals, never the full-discharge capacity, because that would leak the answer:
   - time for the voltage to fall from 3.8 V to 3.5 V;
   - mean voltage, voltage drop and temperature rise in the first 500 s;
   - time in constant-current charging before 4.2 V, from the preceding charge.

   Time-to-peak-temperature was tested and removed. The peak occurs at the end of a full discharge, so it is effectively the capacity.
2. **Models** (`src/train_evaluate.py`): Linear Regression, Random Forest, XGBoost and Gaussian Process Regression. Each is trained on three cells and tested on the fourth, repeated for all four cells.
3. **RUL:** at a given cycle, take the mean of the last 10 predicted SOH values. Then divide the margin above 70% by the average fade rate of the training cells. Extrapolating each battery's own short-term trend was tried first, but it was less stable, because these cells partly recover capacity after rest periods.
4. **Uncertainty:** Gaussian Process standard deviations are rescaled so that 95% of held-out *training* cells fall inside the band. The test cell is never used for calibration.

## Limitations

- **Only four cells, all tested at one temperature.** B0006 starts above its rated capacity and has the largest error (about 5 points). More cells and temperatures would narrow the uncertainty band.
- **Tree models (XGBoost, Random Forest) cannot predict below the SOH range they were trained on**, so their predictions flatten near end of life. Linear and Gaussian Process models extrapolate better there.
- **RUL assumes a roughly constant fade rate.** Real BESS cells, with mixed duty cycles and temperatures, need a richer degradation model.

## Run

```
pip install -r requirements.txt
python src/extract_features.py     # -> data/features.csv
python src/train_evaluate.py       # -> results/*.csv
python src/dashboard.py            # -> results/dashboard.html
python src/plots.py                # -> docs/soh_predictions.png
pip install pytest && pytest -q    # unit tests (no data needed)
```

Tests run automatically on GitHub Actions for every push.

Author: Ajay Devidas Wanekar (M.Tech Energy Science and Technology, IIT Hyderabad). Licence: MIT.
