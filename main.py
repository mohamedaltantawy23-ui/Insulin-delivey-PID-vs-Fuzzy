"""
Main entry point for the Artificial Pancreas Simulation Project:
Classic PID vs. Fuzzy Logic Controller (scikit-fuzzy) on the Bergman Minimal Model.

Runs:
    1. Nominal 24-hour (1440 min) scenario with 3 meals (t=120, 480, 900 min)
    2. Robustness scenario (+/-20% variation in p1 and p3 without re-tuning)
    3. Metrics calculation & export (results_comparison.csv and results_comparison.md)
    4. Four 300-DPI publication-ready figures in results/figures/
"""

from __future__ import annotations

from pathlib import Path

from src.bergman_model import PatientParameters
from src.controllers import FuzzyLogicController, PIDController
from src.metrics import build_comparison_table, save_comparison_tables
from src.simulation import run_all_scenarios
from src.visualization import generate_all_figures


def main() -> None:
    project_root = Path(__file__).resolve().parent
    results_dir = project_root / "results"
    figures_dir = results_dir / "figures"

    nominal_patient = PatientParameters()
    u_basal = nominal_patient.u_basal

    # Instantiate fresh controllers with fixed parameters (no re-tuning across scenarios)
    controller_factories = {
        "Classic PID": lambda: PIDController(
            kp=0.75,
            ki=0.0050,
            kd=14.0,
            target_glucose=nominal_patient.Gb,
            u_basal=u_basal,
            u_min=0.0,
            u_max=120.0,
            derivative_tau=5.0,
        ),
        "Fuzzy Logic": lambda: FuzzyLogicController(
            target_glucose=nominal_patient.Gb,
            u_basal=u_basal,
            u_min=0.0,
            u_max=120.0,
            rate_tau=6.0,
        ),
    }

    print("Running 24-hour Bergman Minimal Model simulations (Nominal and +/-20% p1, p3)...")
    all_results = run_all_scenarios(
        controller_factories=controller_factories,
        duration_min=1440,
        control_dt_min=5,
    )

    df_comparison = build_comparison_table(all_results)
    csv_path = results_dir / "results_comparison.csv"
    md_path = results_dir / "results_comparison.md"
    save_comparison_tables(df_comparison, csv_path=csv_path, md_path=md_path)

    fuzzy_for_plot = controller_factories["Fuzzy Logic"]()
    figure_paths = generate_all_figures(
        all_results=all_results,
        fuzzy_ctrl=fuzzy_for_plot,
        figures_dir=figures_dir,
    )

    print("\n=== Performance Metrics Comparison ===")
    print(df_comparison.to_string(index=False))
    print(f"\nSaved comparison CSV : {csv_path}")
    print(f"Saved comparison MD  : {md_path}")
    for path in figure_paths:
        print(f"Saved 300-DPI figure : {path}")


if __name__ == "__main__":
    main()
