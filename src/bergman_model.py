"""
Bergman Minimal Model for Type 1 Diabetes Mellitus (T1DM) with Meal Disturbances.

State equations:
    dG/dt = -p1 * (G - Gb) - X * G + D(t)
    dX/dt = -p2 * X + p3 * (I - Ib)
    dI/dt = -n * (I - Ib) + (u(t) - u_basal) / V_I
          = -n * I + u(t) / V_I   (since u_basal = n * V_I * Ib)

Units:
    G(t) : Plasma glucose concentration [mg/dL]
    X(t) : Remote insulin action [1/min]
    I(t) : Plasma insulin concentration [mU/L] (equivalent to uU/mL)
    u(t) : Exogenous insulin pump infusion rate [mU/min] (u(t) >= 0)
    D(t) : Exogenous meal glucose rate of appearance [mg/(dL*min)]
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class PatientParameters:
    """Physiological parameters for the Bergman Minimal Model (T1DM)."""

    name: str = "Nominal Patient"
    Gb: float = 90.0          # Basal / target glucose [mg/dL]
    Ib: float = 15.0          # Basal plasma insulin [mU/L]
    p1: float = 0.010         # Glucose effectiveness (T1DM) [1/min]
    p2: float = 0.028         # Insulin action decay rate [1/min]
    p3: float = 5.0e-5        # Insulin sensitivity factor [1/(min^2 * mU/L)]
    n: float = 5.0 / 54.0     # First-order plasma insulin clearance [1/min] (~0.09259)
    V_I: float = 12.0         # Insulin distribution volume [L]
    V_G: float = 120.0        # Glucose distribution volume [dL] (12 L)

    @property
    def u_basal(self) -> float:
        """Basal exogenous insulin infusion rate [mU/min] required at G=Gb, I=Ib."""
        return self.n * self.V_I * self.Ib

    def with_sensitivity_variation(self, factor: float, label: str | None = None) -> "PatientParameters":
        """
        Create a new patient profile scaling insulin sensitivity parameters (p1 and p3).

        Args:
            factor: Multiplicative scaling factor (e.g., 0.8 for -20%, 1.2 for +20%).
            label: Optional descriptive name for the varied patient.
        """
        pct = round((factor - 1.0) * 100)
        sign = "+" if pct >= 0 else ""
        resolved_name = label or f"Varied Patient ({sign}{pct}% p1, p3)"
        return PatientParameters(
            name=resolved_name,
            Gb=self.Gb,
            Ib=self.Ib,
            p1=self.p1 * factor,
            p2=self.p2,
            p3=self.p3 * factor,
            n=self.n,
            V_I=self.V_I,
            V_G=self.V_G,
        )


@dataclass(frozen=True)
class MealEvent:
    """Single carbohydrate meal disturbance modeled via two-compartment gut absorption."""

    name: str
    time_min: float           # Meal onset time [min]
    carbs_g: float            # Carbohydrate mass [g]
    tau_min: float = 45.0     # Time-to-peak absorption constant [min]
    bioavailability: float = 0.8  # Absorbed fraction of ingested carbohydrate


def default_meal_schedule() -> list[MealEvent]:
    """
    Standard 24-hour 3-meal schedule:
        - Breakfast at t = 120 min (55 g carbs)
        - Lunch at t = 480 min (85 g carbs)
        - Dinner at t = 900 min (70 g carbs)
    """
    return [
        MealEvent(name="Breakfast", time_min=120.0, carbs_g=55.0, tau_min=40.0),
        MealEvent(name="Lunch", time_min=480.0, carbs_g=85.0, tau_min=45.0),
        MealEvent(name="Dinner", time_min=900.0, carbs_g=70.0, tau_min=45.0),
    ]


def meal_disturbance(t: float, meals: Sequence[MealEvent], V_G: float = 120.0) -> float:
    """
    Compute total exogenous glucose appearance rate D(t) [mg/(dL*min)] at time t.

    Uses a smooth gamma/alpha gut-absorption impulse response:
        D_i(t) = (A_i / tau_i^2) * (t - t_i) * exp(-(t - t_i) / tau_i),  t >= t_i
    where A_i = (carbs_g * 1000 * bioavailability) / V_G [mg/dL].
    """
    d_total = 0.0
    for meal in meals:
        dt = t - meal.time_min
        if dt > 0.0:
            amp_mg_dl = (meal.carbs_g * 1000.0 * meal.bioavailability) / V_G
            tau = meal.tau_min
            d_total += (amp_mg_dl / (tau * tau)) * dt * np.exp(-dt / tau)
    return float(d_total)


def bergman_derivatives(
    state: np.ndarray,
    t: float,
    u_insulin: float,
    params: PatientParameters,
    meals: Sequence[MealEvent],
) -> np.ndarray:
    """
    Compute time derivatives [dG/dt, dX/dt, dI/dt] for the Bergman Minimal Model.

    Args:
        state: Array [G, X, I].
        t: Current simulation time [min].
        u_insulin: Total insulin infusion rate [mU/min] (clamped >= 0).
        params: Patient physiological parameters.
        meals: Sequence of scheduled meals.
    """
    G, X, I = float(state[0]), float(state[1]), float(state[2])
    u_clamped = max(0.0, float(u_insulin))
    D_t = meal_disturbance(t, meals, V_G=params.V_G)

    dG_dt = -params.p1 * (G - params.Gb) - X * G + D_t
    dX_dt = -params.p2 * X + params.p3 * (I - params.Ib)
    dI_dt = -params.n * I + u_clamped / params.V_I

    return np.array([dG_dt, dX_dt, dI_dt], dtype=float)


def step_rk4(
    state: np.ndarray,
    t: float,
    dt: float,
    u_insulin: float,
    params: PatientParameters,
    meals: Sequence[MealEvent],
    substeps: int = 5,
) -> np.ndarray:
    """
    Advance the Bergman Minimal Model state by dt minutes using fixed-step RK4.

    Control input u_insulin is held constant over [t, t + dt] (Zero-Order Hold).
    """
    h = dt / substeps
    y = np.array(state, dtype=float)
    cur_t = float(t)

    for _ in range(substeps):
        k1 = bergman_derivatives(y, cur_t, u_insulin, params, meals)
        k2 = bergman_derivatives(y + 0.5 * h * k1, cur_t + 0.5 * h, u_insulin, params, meals)
        k3 = bergman_derivatives(y + 0.5 * h * k2, cur_t + 0.5 * h, u_insulin, params, meals)
        k4 = bergman_derivatives(y + h * k3, cur_t + h, u_insulin, params, meals)
        y = y + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        # Physical non-negativity guards on plasma concentrations
        y[0] = max(1.0, y[0])
        y[2] = max(0.0, y[2])
        cur_t += h

    return y
