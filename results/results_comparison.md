# Artificial Pancreas Control Comparison: Classic PID vs. Fuzzy Logic

Simulation duration: **24 hours (1440 min)** | Target glucose: **$90\text{ mg/dL}$** | Meals: Breakfast ($t=120$), Lunch ($t=480$), Dinner ($t=900$).

## Summary Comparison Table

| Scenario | Controller | RMSE (mg/dL) | MAE (mg/dL) | Mean Settling Time (min) | Max Settling Time (min) | Peak Glucose (mg/dL) | Max Overshoot (mg/dL) | Oscillation Count | Min Glucose (mg/dL) | Hypoglycemia (<70 mg/dL) | TIR 70-140 mg/dL (%) | Time <70 mg/dL (%) | Time >140 mg/dL (%) | Total Insulin (U/24h) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Nominal | Classic PID | 13.33 | 8.41 | 131.7 | 265.0 | 146.91 | 56.91 | 5 | 78.93 | No | 98.96 | 0.0 | 1.04 | 32.79 |
| Nominal | Fuzzy Logic | 14.7 | 9.47 | 124.0 | 145.0 | 148.31 | 58.31 | 2 | 86.09 | No | 98.68 | 0.0 | 1.32 | 31.09 |
| Resistant (-20% p1, p3) | Classic PID | 15.81 | 10.21 | 263.7 | 307.0 | 153.84 | 63.84 | 5 | 76.14 | No | 96.88 | 0.0 | 3.12 | 34.76 |
| Resistant (-20% p1, p3) | Fuzzy Logic | 17.7 | 10.8 | 151.3 | 166.0 | 156.44 | 66.44 | 2 | 84.43 | No | 97.43 | 0.0 | 2.57 | 32.59 |
| Sensitive (+20% p1, p3) | Classic PID | 11.59 | 7.22 | 59.7 | 61.0 | 141.33 | 51.33 | 5 | 80.21 | No | 99.58 | 0.0 | 0.42 | 31.44 |
| Sensitive (+20% p1, p3) | Fuzzy Logic | 12.2 | 7.75 | 202.7 | 330.0 | 139.88 | 49.88 | 10 | 82.06 | No | 100.0 | 0.0 | 0.0 | 30.29 |

## Metric Definitions

- **Accuracy**: `RMSE` and `MAE` measured against the target glucose of `90 mg/dL` over 24 hours.
- **Speed**: **Settling Time** is the duration (minutes) after each meal until glucose returns and remains within `90 +/- 10 mg/dL` (`80–100 mg/dL`).
- **Stability**: **Peak Glucose / Max Overshoot** above `90 mg/dL` and **Oscillation Count** (hysteresis crossings across `90 +/- 2 mg/dL`).
- **Safety**: **Min Glucose** (`< 70 mg/dL` indicates hypoglycemia) and **Time in Range (TIR)** (`70–140 mg/dL`).
