"""
Performance Metrics Calculation and Comparison Table Export (CSV & Markdown).

Metrics covered:
    1. Accuracy : RMSE and MAE from target 90 mg/dL
    2. Speed    : Post-meal settling time (minutes to return & stay within 90 +/- 10 mg/dL)
    3. Stability: Maximum post-meal glucose peak (Overshoot) and oscillation count
    4. Safety   : Minimum glucose reached (hypoglycemia < 70 mg/dL check) and Time in Range (70-140 mg/dL)
"""

from __future__ import annotations

from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd

from src.simulation import SimulationResult


TARGET_GLUCOSE = 90.0
SETTLING_BAND = 10.0     # 90 +/- 10 mg/dL => [80, 100] mg/dL
HYPO_THRESHOLD = 70.0
TIR_LOW = 70.0
TIR_HIGH = 140.0


def compute_post_meal_settling_times(
    result: SimulationResult,
    target: float = TARGET_GLUCOSE,
    band: float = SETTLING_BAND,
) -> dict[str, float]:
    """
    Calculate settling time [min] after each meal to return within target +/- band
    and remain inside that band until the next meal (or end of simulation).
    """
    t = result.time_min
    G = result.glucose_mg_dl
    meals = sorted(result.meals, key=lambda m: m.time_min)
    settling_times: dict[str, float] = {}

    for i, meal in enumerate(meals):
        t_start = meal.time_min
        t_end = meals[i + 1].time_min if i + 1 < len(meals) else t[-1]
        mask = (t >= t_start) & (t < t_end if i + 1 < len(meals) else t <= t_end)
        t_win = t[mask]
        g_win = G[mask]

        outside_idx = np.where(np.abs(g_win - target) > band)[0]
        if len(outside_idx) == 0:
            settling_times[meal.name] = 0.0
        else:
            last_out = int(outside_idx[-1])
            if last_out + 1 < len(t_win):
                settling_times[meal.name] = float(t_win[last_out + 1] - t_start)
            else:
                # Did not settle within target +/- band before the next meal / end
                settling_times[meal.name] = float(t_win[-1] - t_start)

    return settling_times


def compute_oscillation_count(
    glucose: np.ndarray,
    target: float = TARGET_GLUCOSE,
    hysteresis: float = 2.0,
) -> int:
    """
    Count significant oscillations around target glucose using a hysteresis band
    (target +/- hysteresis) to ignore numerical micro-ripples.

    Each crossing from above (target + hysteresis) to below (target - hysteresis),
    or vice versa, counts as one half-cycle crossing.
    """
    state = 0  # +1 above upper band, -1 below lower band
    crossings = 0
    upper = target + hysteresis
    lower = target - hysteresis

    for val in glucose:
        if val > upper:
            if state == -1:
                crossings += 1
            state = 1
        elif val < lower:
            if state == 1:
                crossings += 1
            state = -1

    return int(crossings)


def compute_metrics(result: SimulationResult) -> dict[str, object]:
    """Compute all 4 categories of performance metrics for a SimulationResult."""
    G = result.glucose_mg_dl
    err = G - TARGET_GLUCOSE

    # 1. Accuracy
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))

    # 2. Speed
    meal_settling = compute_post_meal_settling_times(result)
    mean_settling = float(np.mean(list(meal_settling.values())))
    max_settling = float(np.max(list(meal_settling.values())))

    # 3. Stability
    max_peak = float(np.max(G))
    overshoot = float(max_peak - TARGET_GLUCOSE)
    oscillations = compute_oscillation_count(G, target=TARGET_GLUCOSE, hysteresis=2.0)

    # 4. Safety
    min_glucose = float(np.min(G))
    hypo_flag = "Yes" if min_glucose < HYPO_THRESHOLD else "No"
    tir_pct = float(np.mean((G >= TIR_LOW) & (G <= TIR_HIGH)) * 100.0)
    tbr_pct = float(np.mean(G < HYPO_THRESHOLD) * 100.0)
    tar_pct = float(np.mean(G > TIR_HIGH) * 100.0)
    total_insulin_u = float(np.trapezoid(result.insulin_rate_mu_min, result.time_min) / 1000.0)

    return {
        "Scenario": result.scenario_name,
        "Controller": result.controller_name,
        "RMSE (mg/dL)": round(rmse, 2),
        "MAE (mg/dL)": round(mae, 2),
        "Mean Settling Time (min)": round(mean_settling, 1),
        "Max Settling Time (min)": round(max_settling, 1),
        "Peak Glucose (mg/dL)": round(max_peak, 2),
        "Max Overshoot (mg/dL)": round(overshoot, 2),
        "Oscillation Count": int(oscillations),
        "Min Glucose (mg/dL)": round(min_glucose, 2),
        "Hypoglycemia (<70 mg/dL)": hypo_flag,
        "TIR 70-140 mg/dL (%)": round(tir_pct, 2),
        "Time <70 mg/dL (%)": round(tbr_pct, 2),
        "Time >140 mg/dL (%)": round(tar_pct, 2),
        "Total Insulin (U/24h)": round(total_insulin_u, 2),
    }


def build_comparison_table(
    all_results: Mapping[str, Mapping[str, SimulationResult]],
) -> pd.DataFrame:
    """Aggregate metrics for all scenarios and controllers into a DataFrame."""
    rows = []
    for scen_key, ctrl_map in all_results.items():
        for ctrl_name, sim_res in ctrl_map.items():
            rows.append(compute_metrics(sim_res))
    return pd.DataFrame(rows)


def save_comparison_tables(
    df: pd.DataFrame,
    csv_path: Path,
    md_path: Path,
) -> None:
    """Save comparison metrics table to both CSV and formatted Markdown."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(csv_path, index=False)

    # Build clean Markdown report table
    headers = list(df.columns)
    sep = ["---"] * len(headers)
    lines = [
        "# Artificial Pancreas Control Comparison: Classic PID vs. Fuzzy Logic",
        "",
        "Simulation duration: **24 hours (1440 min)** | Target glucose: **$90\\text{ mg/dL}$** | "
        "Meals: Breakfast ($t=120$), Lunch ($t=480$), Dinner ($t=900$).",
        "",
        "## Summary Comparison Table",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(sep) + " |",
    ]
    for _, row in df.iterrows():
        vals = [str(row[col]) for col in headers]
        lines.append("| " + " | ".join(vals) + " |")

    lines.extend([
        "",
        "## Metric Definitions",
        "",
        "- **Accuracy**: `RMSE` and `MAE` measured against the target glucose of `90 mg/dL` over 24 hours.",
        "- **Speed**: **Settling Time** is the duration (minutes) after each meal until glucose returns and remains within `90 +/- 10 mg/dL` (`80–100 mg/dL`).",
        "- **Stability**: **Peak Glucose / Max Overshoot** above `90 mg/dL` and **Oscillation Count** (hysteresis crossings across `90 +/- 2 mg/dL`).",
        "- **Safety**: **Min Glucose** (`< 70 mg/dL` indicates hypoglycemia) and **Time in Range (TIR)** (`70–140 mg/dL`).",
        "",
    ])

    md_path.write_text("\n".join(lines), encoding="utf-8")
