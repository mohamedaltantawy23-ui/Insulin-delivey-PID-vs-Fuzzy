"""
High-resolution (300 DPI) visualizations for Word report inclusion:
    1_nominal_glucose_comparison.png
    2_insulin_infusion_rate.png
    3_patient_variability_robustness.png
    4_fuzzy_membership_functions.png
"""

from __future__ import annotations

from pathlib import Path
from typing import Mapping

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.controllers import FuzzyLogicController
from src.metrics import HYPO_THRESHOLD, TARGET_GLUCOSE, TIR_HIGH, TIR_LOW
from src.simulation import SimulationResult


# Publication-ready matplotlib styling
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "axes.labelweight": "bold",
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 9.5,
    "figure.titlesize": 13.5,
    "figure.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
})

COLOR_PID = "#1f77b4"      # Classic blue
COLOR_FUZZY = "#d62728"    # Crisp crimson/red
COLOR_NOM = "#2c3e50"      # Dark slate
COLOR_RES = "#e67e22"      # Warm amber/orange (-20% resistant)
COLOR_SEN = "#16a085"      # Teal (+20% sensitive)


def _add_meal_markers(ax: plt.Axes, result: SimulationResult, y_frac: float = 0.96) -> None:
    """Annotate Breakfast, Lunch, and Dinner onset times on a 24h axis."""
    ymin, ymax = ax.get_ylim()
    y_text = ymin + y_frac * (ymax - ymin)
    for meal in result.meals:
        ax.axvline(meal.time_min, color="#6c757d", linestyle=":", linewidth=1.1, alpha=0.8)
        ax.text(
            meal.time_min + 10,
            y_text,
            f"{meal.name}\n({int(meal.carbs_g)}g)",
            fontsize=8.5,
            color="#495057",
            va="top",
            ha="left",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="none", alpha=0.75),
        )


def _configure_24h_xaxis(ax: plt.Axes) -> None:
    """Format 0-1440 min x-axis with clean 2-hour (120-min) tick spacing."""
    ax.set_xlim(0, 1440)
    ax.set_xticks(np.arange(0, 1441, 120))
    ax.grid(True, linestyle="--", alpha=0.35)


def plot_nominal_glucose_comparison(
    nominal_results: Mapping[str, SimulationResult],
    output_path: Path,
) -> None:
    """1_nominal_glucose_comparison.png: PID vs Fuzzy glucose curve over 24h with safe zone shaded."""
    pid_res = nominal_results["Classic PID"]
    fuzzy_res = nominal_results["Fuzzy Logic"]

    fig, ax = plt.subplots(figsize=(10.5, 5.4))

    # Shaded Normoglycemic Safe Zone (70-140 mg/dL)
    ax.axhspan(TIR_LOW, TIR_HIGH, color="#2ecc71", alpha=0.14, label="Safe Zone (70–140 mg/dL)")
    ax.axhline(TARGET_GLUCOSE, color="#27ae60", linestyle="--", linewidth=1.3, label="Target Glucose (90 mg/dL)")
    ax.axhline(HYPO_THRESHOLD, color="#c0392b", linestyle="-.", linewidth=1.1, alpha=0.85, label="Hypoglycemia Threshold (70 mg/dL)")
    ax.axhline(TIR_HIGH, color="#e67e22", linestyle="-.", linewidth=1.0, alpha=0.75, label="Hyperglycemia Threshold (140 mg/dL)")

    ax.plot(pid_res.time_min, pid_res.glucose_mg_dl, color=COLOR_PID, linewidth=2.1, label="Classic PID Controller")
    ax.plot(fuzzy_res.time_min, fuzzy_res.glucose_mg_dl, color=COLOR_FUZZY, linewidth=2.2, label="Fuzzy Logic Controller")

    y_max = max(float(np.max(pid_res.glucose_mg_dl)), float(np.max(fuzzy_res.glucose_mg_dl)), 160.0) + 20.0
    y_min = min(float(np.min(pid_res.glucose_mg_dl)), float(np.min(fuzzy_res.glucose_mg_dl)), 65.0) - 5.0
    ax.set_ylim(max(45.0, y_min), y_max)
    _configure_24h_xaxis(ax)
    _add_meal_markers(ax, pid_res, y_frac=0.97)

    ax.set_title("Nominal 24-Hour Blood Glucose Regulation: Classic PID vs. Fuzzy Logic", pad=44)
    ax.set_xlabel("Time (minutes)")
    ax.set_ylabel("Plasma Glucose Concentration (mg/dL)")
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        frameon=True,
        facecolor="white",
        framealpha=0.95,
        ncol=3,
        fontsize=8.8,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_insulin_infusion_rate(
    nominal_results: Mapping[str, SimulationResult],
    output_path: Path,
) -> None:
    """2_insulin_infusion_rate.png: Insulin pump delivery rate over 24h."""
    pid_res = nominal_results["Classic PID"]
    fuzzy_res = nominal_results["Fuzzy Logic"]
    u_basal = pid_res.patient.u_basal

    fig, ax = plt.subplots(figsize=(10.5, 5.2))

    ax.axhline(
        u_basal,
        color="#27ae60",
        linestyle="--",
        linewidth=1.3,
        label=f"Basal Rate ({u_basal:.2f} mU/min = {u_basal * 60 / 1000:.2f} U/h)",
    )
    ax.step(
        pid_res.time_min,
        pid_res.insulin_rate_mu_min,
        where="post",
        color=COLOR_PID,
        linewidth=1.9,
        alpha=0.9,
        label="Classic PID Pump Rate",
    )
    ax.step(
        fuzzy_res.time_min,
        fuzzy_res.insulin_rate_mu_min,
        where="post",
        color=COLOR_FUZZY,
        linewidth=2.0,
        alpha=0.92,
        label="Fuzzy Logic Pump Rate",
    )

    u_peak = max(float(np.max(pid_res.insulin_rate_mu_min)), float(np.max(fuzzy_res.insulin_rate_mu_min)), 50.0)
    ax.set_ylim(-2.0, u_peak * 1.18)
    _configure_24h_xaxis(ax)
    _add_meal_markers(ax, pid_res, y_frac=0.97)

    ax.set_title("Insulin Pump Delivery Rate Over 24 Hours (Nominal Scenario)", pad=32)
    ax.set_xlabel("Time (minutes)")
    ax.set_ylabel("Insulin Infusion Rate (mU/min)")

    # Secondary y-axis in clinical U/hour
    ax_uh = ax.twinx()
    ax_uh.spines["top"].set_visible(False)
    ymin, ymax = ax.get_ylim()
    ax_uh.set_ylim(ymin * 60.0 / 1000.0, ymax * 60.0 / 1000.0)
    ax_uh.set_ylabel("Insulin Infusion Rate (U/hour)")

    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        frameon=True,
        facecolor="white",
        framealpha=0.95,
        ncol=3,
        fontsize=9.0,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_patient_variability_robustness(
    all_results: Mapping[str, Mapping[str, SimulationResult]],
    output_path: Path,
) -> None:
    """3_patient_variability_robustness.png: Comparing PID vs Fuzzy under +/-20% parameter variation."""
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.2), sharey=True)

    scen_styles = [
        ("Nominal", "Nominal (Baseline p1, p3)", COLOR_NOM, "-", 2.0),
        ("Resistant (-20% p1, p3)", "Insulin Resistant (-20% p1, p3)", COLOR_RES, "--", 2.0),
        ("Sensitive (+20% p1, p3)", "Insulin Sensitive (+20% p1, p3)", COLOR_SEN, "-.", 2.0),
    ]

    all_g = [
        res.glucose_mg_dl
        for scen_map in all_results.values()
        for res in scen_map.values()
    ]
    y_max = max(float(np.max(g)) for g in all_g) + 15.0
    y_min = min(min(float(np.min(g)) for g in all_g), 64.0) - 4.0

    for ax, ctrl_name in zip(axes, ["Classic PID", "Fuzzy Logic"]):
        ax.axhspan(TIR_LOW, TIR_HIGH, color="#2ecc71", alpha=0.14, label="Safe Zone (70–140 mg/dL)")
        ax.axhline(TARGET_GLUCOSE, color="#27ae60", linestyle=":", linewidth=1.2, label="Target (90 mg/dL)")
        ax.axhline(HYPO_THRESHOLD, color="#c0392b", linestyle=":", linewidth=1.1, alpha=0.85)

        for scen_key, label, color, ls, lw in scen_styles:
            res = all_results[scen_key][ctrl_name]
            ax.plot(res.time_min, res.glucose_mg_dl, color=color, linestyle=ls, linewidth=lw, label=label)

        ax.set_ylim(max(45.0, y_min), y_max)
        _configure_24h_xaxis(ax)
        _add_meal_markers(ax, all_results["Nominal"][ctrl_name], y_frac=0.97)
        ax.set_title(f"{ctrl_name}: Sensitivity Robustness")
        ax.set_xlabel("Time (minutes)")

    handles, labels = axes[0].get_legend_handles_labels()
    axes[0].set_ylabel("Plasma Glucose Concentration (mg/dL)")
    fig.suptitle("Robustness Under ±20% Insulin Sensitivity Variation (p1, p3) Without Re-Tuning", y=0.99)
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.935),
        ncol=3,
        frameon=True,
        facecolor="white",
        framealpha=0.95,
        fontsize=9.0,
    )
    fig.subplots_adjust(top=0.77, wspace=0.10)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fuzzy_membership_functions(
    fuzzy_ctrl: FuzzyLogicController,
    output_path: Path,
) -> None:
    """4_fuzzy_membership_functions.png: Input/Output membership functions of the Fuzzy controller."""
    fig, axes = plt.subplots(3, 1, figsize=(9.5, 9.2))

    variables = [
        (
            axes[0],
            fuzzy_ctrl.error_var,
            "Input 1: Glucose Error  e(t) = G(t) - 90 (mg/dL)",
            "Glucose Error (mg/dL)",
        ),
        (
            axes[1],
            fuzzy_ctrl.rate_var,
            "Input 2: Glucose Rate of Change  dG/dt (mg/(dL·min))",
            "Glucose Rate dG/dt (mg/(dL·min))",
        ),
        (
            axes[2],
            fuzzy_ctrl.insulin_var,
            "Output: Insulin Pump Infusion Rate  u(t) (mU/min)",
            "Insulin Infusion Rate (mU/min)",
        ),
    ]

    palette = ["#c0392b", "#e67e22", "#27ae60", "#2980b9", "#8e44ad", "#2c3e50"]

    for ax, var, title, xlabel in variables:
        univ = var.universe
        for idx, (term_name, term_obj) in enumerate(var.terms.items()):
            color = palette[idx % len(palette)]
            ax.plot(univ, term_obj.mf, color=color, linewidth=2.0, label=term_name)
            ax.fill_between(univ, 0.0, term_obj.mf, color=color, alpha=0.10)

        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Membership (μ)")
        ax.set_xlim(univ[0], univ[-1])
        ax.set_ylim(-0.03, 1.08)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(loc="center right", frameon=True, facecolor="white", framealpha=0.92, ncol=2)

    fig.suptitle("Mamdani Fuzzy Logic Controller Membership Functions", y=1.01)
    fig.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def generate_all_figures(
    all_results: Mapping[str, Mapping[str, SimulationResult]],
    fuzzy_ctrl: FuzzyLogicController,
    figures_dir: Path,
) -> list[Path]:
    """Generate all 4 required 300-DPI figures and return their file paths."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    paths = [
        figures_dir / "1_nominal_glucose_comparison.png",
        figures_dir / "2_insulin_infusion_rate.png",
        figures_dir / "3_patient_variability_robustness.png",
        figures_dir / "4_fuzzy_membership_functions.png",
    ]
    plot_nominal_glucose_comparison(all_results["Nominal"], paths[0])
    plot_insulin_infusion_rate(all_results["Nominal"], paths[1])
    plot_patient_variability_robustness(all_results, paths[2])
    plot_fuzzy_membership_functions(fuzzy_ctrl, paths[3])
    return paths
