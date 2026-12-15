# Artificial Pancreas Simulation: Classic PID vs. Fuzzy Logic Controller

A Python biomedical control simulation project comparing a **Classic PID Controller** and a **Mamdani Fuzzy Logic Controller** (`scikit-fuzzy`) for closed-loop insulin delivery in a Type 1 Diabetes Mellitus (T1DM) patient modeled using the **Bergman Minimal Model**.

### Team & Authors
- **Team Name:** Team Infinity
- **Authors:** Mohamed Ahmed Altantawy, Ahmed Ramzy Elshazly, Ahmed Mohamed Abdellatif, Kareem Magdy Sabry, and Youssef Hazem Mohamed
- **Affiliation:** Faculty of Artificial Intelligence, Kafr El-Sheikh University, Kafr El-Sheikh, Egypt

---

## Project Structure

```text
Project/
├── main.py                                   # Main entry point running simulations, metrics & plots
├── requirements.txt                          # Python package dependencies
├── README.md                                 # Project documentation & run instructions
├── .gitignore                                # Excludes .venv/, __pycache__/, and temporary files
├── PID_vs_Fuzzy_Insulin_Delivery_T1D_Paper.pdf  # Final IEEE-style research paper (PDF)
├── Presentation.pptx                         # Project defense presentation (PowerPoint)
├── Presentation.pdf                          # Project defense presentation (PDF)
├── resources/                                # Reference IEEE/scientific literature (PDFs)
├── src/
│   ├── __init__.py
│   ├── bergman_model.py                      # Bergman Minimal Model ODEs, RK4 solver & meal profiles
│   ├── controllers.py                        # Classic PID (anti-windup) & Fuzzy Logic (scikit-fuzzy)
│   ├── simulation.py                         # 24-hour closed-loop runner (Nominal & ±20% scenarios)
│   ├── metrics.py                            # Accuracy, Speed, Transient Behavior, Safety + CSV/MD export
│   └── visualization.py                      # High-resolution (300 DPI) plots for reports
└── results/
    ├── results_comparison.csv                # Full metrics table (CSV)
    ├── results_comparison.md                 # Full metrics table (Markdown)
    └── figures/
        ├── 1_nominal_glucose_comparison.png  # 24h glucose curve (PID vs. Fuzzy + tight range)
        ├── 2_insulin_infusion_rate.png       # 24h insulin pump delivery rate (mU/min & U/h)
        ├── 3_patient_variability_robustness.png  # Robustness under ±20% p1, p3 variation
        └── 4_fuzzy_membership_functions.png  # Fuzzy input/output membership functions
```

---

## Physiological Model & Scenarios

### Bergman Minimal Model (Type 1 Diabetes)
The closed-loop plant is governed by the three-state Bergman Minimal Model with exogenous meal absorption $D(t)$:

$$\frac{dG(t)}{dt} = -p_1\,[G(t) - G_b] - X(t)\,G(t) + D(t)$$

$$\frac{dX(t)}{dt} = -p_2\,X(t) + p_3\,[I(t) - I_b]$$

$$\frac{dI(t)}{dt} = -n\,I(t) + \frac{u(t)}{V_I}$$

- **Target / Basal Glucose**: $G_b = 90\ \text{mg/dL}$, $I_b = 15\ \text{mU/L}$, $u_{\text{basal}} = n V_I I_b = 16.67\ \text{mU/min}\ (1.00\ \text{U/h})$
- **Control Interval**: 5-minute CGM sensor & pump update loop (`control_dt_min = 5`), integrated with 1-minute logging using 5-substep RK4.

### Simulation Scenarios (24 Hours = 1440 Minutes)
1. **Nominal Patient**: Standard T1DM parameters ($p_1 = 0.010\ \text{min}^{-1}$, $p_2 = 0.028\ \text{min}^{-1}$, $p_3 = 5.0 \times 10^{-5}\ \text{min}^{-2}/(\text{mU/L})$) with three carbohydrate meals:
   - **Breakfast**: $t = 120\ \text{min}$ (55 g carbs)
   - **Lunch**: $t = 480\ \text{min}$ (85 g carbs)
   - **Dinner**: $t = 900\ \text{min}$ (70 g carbs)
2. **Robustness Scenario (Patient Variability)**: Without re-tuning either controller, insulin sensitivity parameters ($p_1$ and $p_3$) are scaled by **$-20\%$** (Insulin Resistant) and **$+20\%$** (Insulin Sensitive).

---

## Controllers

1. **Classic PID Controller (`PIDController`)**:
   - Discrete PID with derivative-on-measurement filtering ($\tau_d = 5\ \text{min}$) and conditional-integration anti-windup.
   - Tuned gains: $K_p = 0.75$, $K_i = 0.0050$, $K_d = 14.0$, pump limits $[0, 120]\ \text{mU/min}$.
2. **Mamdani Fuzzy Logic Controller (`FuzzyLogicController`)**:
   - Built with `scikit-fuzzy` (`Antecedent`, `Consequent`, `ControlSystemSimulation`, centroid defuzzification).
   - **Inputs**: Glucose Error $e(t) = G(t) - 90$ (`NL, NS, ZE, PS, PL`) and Glucose Rate $dG/dt$ (`NB, NS, ZE, PS, PB`).
   - **Output**: Insulin Infusion Rate $u(t)$ (`Stop, VeryLow, Basal, Medium, High, VeryHigh`).
   - Uses a complete $5 \times 5$ clinical rule base that increases insulin proactively during postprandial rises and tapers rapidly when glucose declines to prevent hypoglycemia.

---

## How to Run

### 1. Create / Activate Virtual Environment
If you already have `.venv` in the project directory:

```powershell
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
```

Or create a fresh environment and install dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Run the Full Simulation
```powershell
python main.py
```

*(Or directly without activating the shell: `.\.venv\Scripts\python.exe main.py`)*

---

## Outputs Generated

- **Metrics Tables**:
  - `results/results_comparison.csv`
  - `results/results_comparison.md`
  - Covers **Accuracy** (`RMSE`, `MAE`), **Speed** (post-meal settling time to within $90 \pm 10\ \text{mg/dL}$), **Stability** (peak glucose / overshoot and oscillation count), and **Safety** (minimum glucose / hypoglycemia $< 70\ \text{mg/dL}$ check and Time in Range `70–140 mg/dL`).
- **300 DPI Visualizations (`results/figures/`)**:
  - `1_nominal_glucose_comparison.png`
  - `2_insulin_infusion_rate.png`
  - `3_patient_variability_robustness.png`
  - `4_fuzzy_membership_functions.png`
