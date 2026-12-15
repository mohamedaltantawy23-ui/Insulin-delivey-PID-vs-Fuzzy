"""
Closed-loop Insulin Delivery Controllers for the Artificial Pancreas:
    1. Classic PID Controller (with anti-windup and filtered derivative)
    2. Mamdani Fuzzy Logic Controller (implemented with scikit-fuzzy)
"""

from __future__ import annotations

import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl


class PIDController:
    """
    Discrete-time Classic PID Controller with conditional-integration anti-windup
    and filtered derivative action.

    Control law (deviation from basal insulin u_basal):
        e(t) = G(t) - target_glucose
        u(t) = u_basal + Kp * e(t) + Ki * integral(e) + Kd * (dG/dt)_filtered
        u(t) = clip(u(t), u_min, u_max)
    """

    def __init__(
        self,
        kp: float = 0.75,
        ki: float = 0.0050,
        kd: float = 14.0,
        target_glucose: float = 90.0,
        u_basal: float = 16.6667,
        u_min: float = 0.0,
        u_max: float = 120.0,
        derivative_tau: float = 5.0,
    ) -> None:
        self.kp = float(kp)
        self.ki = float(ki)
        self.kd = float(kd)
        self.target_glucose = float(target_glucose)
        self.u_basal = float(u_basal)
        self.u_min = float(u_min)
        self.u_max = float(u_max)
        self.derivative_tau = float(derivative_tau)

        self._integral: float = 0.0
        self._prev_glucose: float | None = None
        self._filtered_deriv: float = 0.0

    def reset(self) -> None:
        """Reset internal controller state before starting a new simulation."""
        self._integral = 0.0
        self._prev_glucose = None
        self._filtered_deriv = 0.0

    def compute(self, glucose: float, dt: float = 5.0) -> float:
        """Compute total insulin infusion rate [mU/min] given current glucose [mg/dL]."""
        error = float(glucose) - self.target_glucose

        # Filtered derivative on measurement (avoids setpoint kick)
        if self._prev_glucose is None:
            raw_deriv = 0.0
        else:
            raw_deriv = (float(glucose) - self._prev_glucose) / dt

        alpha = dt / (self.derivative_tau + dt) if self.derivative_tau > 0 else 1.0
        self._filtered_deriv = (1.0 - alpha) * self._filtered_deriv + alpha * raw_deriv
        self._prev_glucose = float(glucose)

        p_term = self.kp * error
        d_term = self.kd * self._filtered_deriv
        tentative_i = self._integral + self.ki * error * dt
        u_unsat = self.u_basal + p_term + tentative_i + d_term

        # Conditional-integration anti-windup
        if u_unsat > self.u_max and error > 0.0:
            pass
        elif u_unsat < self.u_min and error < 0.0:
            pass
        else:
            self._integral = tentative_i

        u_out = self.u_basal + p_term + self._integral + d_term
        return float(np.clip(u_out, self.u_min, self.u_max))


class FuzzyLogicController:
    """
    Mamdani Fuzzy Logic Controller for Artificial Pancreas insulin delivery
    using scikit-fuzzy.

    Inputs:
        - glucose_error: e(t) = G(t) - target_glucose [mg/dL]
        - glucose_rate:  dG/dt [mg/(dL*min)]
    Output:
        - insulin_rate:  u(t) [mU/min]
    """

    def __init__(
        self,
        target_glucose: float = 90.0,
        u_basal: float = 16.6667,
        u_min: float = 0.0,
        u_max: float = 120.0,
        rate_tau: float = 6.0,
    ) -> None:
        self.target_glucose = float(target_glucose)
        self.u_basal = float(u_basal)
        self.u_min = float(u_min)
        self.u_max = float(u_max)
        self.rate_tau = float(rate_tau)

        self._prev_glucose: float | None = None
        self._filtered_rate: float = 0.0

        self._build_fuzzy_system()

    def _build_fuzzy_system(self) -> None:
        """Construct universes, membership functions, and 5x5 Mamdani rule base."""
        e_univ = np.linspace(-60.0, 160.0, 221)
        r_univ = np.linspace(-3.0, 3.0, 121)
        u_univ = np.linspace(self.u_min, self.u_max, 241)

        self.error_var = ctrl.Antecedent(e_univ, "glucose_error")
        self.rate_var = ctrl.Antecedent(r_univ, "glucose_rate")
        self.insulin_var = ctrl.Consequent(u_univ, "insulin_rate", defuzzify_method="centroid")

        # Input 1: Glucose Error e = G - 90 [mg/dL]
        self.error_var["NL"] = fuzz.trapmf(e_univ, [-60.0, -60.0, -28.0, -14.0])
        self.error_var["NS"] = fuzz.trimf(e_univ, [-26.0, -12.0, -2.0])
        self.error_var["ZE"] = fuzz.trimf(e_univ, [-10.0, 0.0, 12.0])
        self.error_var["PS"] = fuzz.trimf(e_univ, [8.0, 34.0, 68.0])
        self.error_var["PL"] = fuzz.trapmf(e_univ, [50.0, 82.0, 160.0, 160.0])

        # Input 2: Glucose Rate of Change dG/dt [mg/(dL*min)]
        self.rate_var["NB"] = fuzz.trapmf(r_univ, [-3.0, -3.0, -1.4, -0.55])
        self.rate_var["NS"] = fuzz.trimf(r_univ, [-1.1, -0.45, 0.0])
        self.rate_var["ZE"] = fuzz.trimf(r_univ, [-0.35, 0.0, 0.35])
        self.rate_var["PS"] = fuzz.trimf(r_univ, [0.0, 0.45, 1.1])
        self.rate_var["PB"] = fuzz.trapmf(r_univ, [0.55, 1.4, 3.0, 3.0])

        # Output: Insulin Infusion Rate u(t) [mU/min]
        ub = self.u_basal
        self.insulin_var["Stop"] = fuzz.trimf(u_univ, [0.0, 0.0, 4.0])
        self.insulin_var["VeryLow"] = fuzz.trimf(u_univ, [0.0, 0.55 * ub, ub])
        self.insulin_var["Basal"] = fuzz.trimf(u_univ, [0.65 * ub, ub, 1.35 * ub])
        self.insulin_var["Medium"] = fuzz.trimf(u_univ, [ub, 37.0, 56.0])
        self.insulin_var["High"] = fuzz.trimf(u_univ, [46.0, 72.0, 98.0])
        self.insulin_var["VeryHigh"] = fuzz.trapmf(u_univ, [86.0, 104.0, self.u_max, self.u_max])

        # Complete 5x5 Rule Matrix: rule_table[error_term][rate_term] -> output_term
        rule_table = {
            "NL": {"NB": "Stop",    "NS": "Stop",    "ZE": "Stop",    "PS": "VeryLow",  "PB": "Basal"},
            "NS": {"NB": "Stop",    "NS": "VeryLow", "ZE": "VeryLow", "PS": "Basal",    "PB": "Basal"},
            "ZE": {"NB": "VeryLow", "NS": "Basal",   "ZE": "Basal",   "PS": "Basal",    "PB": "Medium"},
            "PS": {"NB": "Basal",   "NS": "Basal",   "ZE": "Medium",  "PS": "Medium",   "PB": "High"},
            "PL": {"NB": "Basal",   "NS": "Medium",  "ZE": "High",    "PS": "VeryHigh", "PB": "VeryHigh"},
        }

        self.rules = [
            ctrl.Rule(
                self.error_var[err_term] & self.rate_var[rate_term],
                self.insulin_var[out_term],
            )
            for err_term, rate_map in rule_table.items()
            for rate_term, out_term in rate_map.items()
        ]
        self.control_system = ctrl.ControlSystem(self.rules)
        self.sim = ctrl.ControlSystemSimulation(self.control_system)

    def reset(self) -> None:
        """Reset internal derivative filter state and fuzzy simulation state."""
        self._prev_glucose = None
        self._filtered_rate = 0.0
        self.sim.reset()

    def compute(self, glucose: float, dt: float = 5.0) -> float:
        """Compute total insulin infusion rate [mU/min] using fuzzy inference."""
        error = float(glucose) - self.target_glucose

        if self._prev_glucose is None:
            raw_rate = 0.0
        else:
            raw_rate = (float(glucose) - self._prev_glucose) / dt

        alpha = dt / (self.rate_tau + dt) if self.rate_tau > 0 else 1.0
        self._filtered_rate = (1.0 - alpha) * self._filtered_rate + alpha * raw_rate
        self._prev_glucose = float(glucose)

        # Clip inputs to universe bounds
        e_in = float(np.clip(error, self.error_var.universe[0], self.error_var.universe[-1]))
        r_in = float(np.clip(self._filtered_rate, self.rate_var.universe[0], self.rate_var.universe[-1]))

        self.sim.input["glucose_error"] = e_in
        self.sim.input["glucose_rate"] = r_in
        self.sim.compute()

        u_out = float(self.sim.output["insulin_rate"])
        return float(np.clip(u_out, self.u_min, self.u_max))
