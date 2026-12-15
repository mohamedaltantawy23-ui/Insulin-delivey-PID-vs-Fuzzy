"""
Closed-loop simulation runner for Nominal and Patient Variability scenarios.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

from src.bergman_model import (
    MealEvent,
    PatientParameters,
    default_meal_schedule,
    meal_disturbance,
    step_rk4,
)


@dataclass
class SimulationResult:
    """Container for one 24-hour closed-loop Artificial Pancreas simulation."""

    scenario_name: str
    controller_name: str
    patient: PatientParameters
    time_min: np.ndarray
    glucose_mg_dl: np.ndarray
    insulin_action_x: np.ndarray
    plasma_insulin_i: np.ndarray
    insulin_rate_mu_min: np.ndarray
    meal_disturbance_rate: np.ndarray
    meals: list[MealEvent]


def run_simulation(
    controller,
    controller_name: str,
    patient: PatientParameters,
    scenario_name: str,
    meals: Sequence[MealEvent] | None = None,
    duration_min: int = 1440,
    control_dt_min: int = 5,
) -> SimulationResult:
    """
    Run a closed-loop simulation over [0, duration_min] minutes.

    The CGM measurement and insulin pump command update every `control_dt_min`
    minutes (default: 5 min, standard clinical CGM loop interval), while the
    physiological ODE states are logged at 1-minute resolution via RK4 integration.
    """
    meal_list = list(meals) if meals is not None else default_meal_schedule()
    controller.reset()

    time_arr = np.arange(0, duration_min + 1, dtype=float)
    n_minutes = int(duration_min)

    G_arr = np.zeros(n_minutes + 1, dtype=float)
    X_arr = np.zeros(n_minutes + 1, dtype=float)
    I_arr = np.zeros(n_minutes + 1, dtype=float)
    u_arr = np.zeros(n_minutes + 1, dtype=float)
    D_arr = np.zeros(n_minutes + 1, dtype=float)

    # Start patient at basal steady state: G = Gb, X = 0, I = Ib
    state = np.array([patient.Gb, 0.0, patient.Ib], dtype=float)
    G_arr[0], X_arr[0], I_arr[0] = state
    D_arr[0] = meal_disturbance(0.0, meal_list, V_G=patient.V_G)

    current_u = controller.compute(state[0], dt=float(control_dt_min))
    u_arr[0] = current_u

    for minute in range(n_minutes):
        if minute > 0 and minute % control_dt_min == 0:
            current_u = controller.compute(state[0], dt=float(control_dt_min))

        u_arr[minute] = current_u
        state = step_rk4(state, float(minute), 1.0, current_u, patient, meal_list, substeps=5)
        G_arr[minute + 1], X_arr[minute + 1], I_arr[minute + 1] = state
        D_arr[minute + 1] = meal_disturbance(float(minute + 1), meal_list, V_G=patient.V_G)

    u_arr[-1] = controller.compute(state[0], dt=float(control_dt_min))

    return SimulationResult(
        scenario_name=scenario_name,
        controller_name=controller_name,
        patient=patient,
        time_min=time_arr,
        glucose_mg_dl=G_arr,
        insulin_action_x=X_arr,
        plasma_insulin_i=I_arr,
        insulin_rate_mu_min=u_arr,
        meal_disturbance_rate=D_arr,
        meals=meal_list,
    )


def build_scenarios() -> dict[str, PatientParameters]:
    """
    Create the standard Nominal scenario and the +/-20% sensitivity variability scenarios.
    """
    nominal = PatientParameters(name="Nominal")
    return {
        "Nominal": nominal,
        "Resistant (-20% p1, p3)": nominal.with_sensitivity_variation(
            0.80, label="Insulin Resistant (-20% p1, p3)"
        ),
        "Sensitive (+20% p1, p3)": nominal.with_sensitivity_variation(
            1.20, label="Insulin Sensitive (+20% p1, p3)"
        ),
    }


def run_all_scenarios(
    controller_factories: dict[str, Callable[[], object]],
    duration_min: int = 1440,
    control_dt_min: int = 5,
) -> dict[str, dict[str, SimulationResult]]:
    """
    Execute every controller (without re-tuning) across Nominal and +/-20% scenarios.
    Returns nested dict: results[scenario_key][controller_name] = SimulationResult.
    """
    scenarios = build_scenarios()
    meals = default_meal_schedule()
    results: dict[str, dict[str, SimulationResult]] = {}

    for scen_key, patient in scenarios.items():
        results[scen_key] = {}
        for ctrl_name, make_ctrl in controller_factories.items():
            ctrl = make_ctrl()
            results[scen_key][ctrl_name] = run_simulation(
                controller=ctrl,
                controller_name=ctrl_name,
                patient=patient,
                scenario_name=scen_key,
                meals=meals,
                duration_min=duration_min,
                control_dt_min=control_dt_min,
            )
    return results
