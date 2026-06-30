"""
run_pid_baseline.py — BBController (basal-bolus) baseline on all adult patients.

The BBController is SimGlucose's reference rule-based controller. It implements
the standard clinical basal-bolus regimen (fixed basal rate + meal-time bolus)
and serves as the performance floor that the PPO agent needs to exceed.

Run:
    conda activate rl-env
    cd ~/Desktop/Machine_learning_projects/rl-clinical-agent
    python scripts/run_pid_baseline.py

Output:
    results/pid_baseline/pid_metrics.csv  — per-patient metric table
    Console table of TIR, TBR, TAR for each adult patient
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
from datetime import timedelta, datetime
from pathlib import Path
from tqdm import tqdm

from simglucose.controller.basal_bolus_ctrller import BBController
from simglucose.simulation.env import T1DSimEnv as _SimEnv
from simglucose.patient.t1dpatient import T1DPatient
from simglucose.sensor.cgm import CGMSensor
from simglucose.actuator.pump import InsulinPump
from simglucose.simulation.scenario import CustomScenario
from simglucose.simulation.sim_engine import SimObj, sim

from src.utils.metrics import compute_clinical_metrics, metrics_summary_str
from src.envs.glucose_env import ADULT_IDS, STANDARD_MEAL_SCHEDULE

RESULTS_DIR = Path("results/pid_baseline")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def run_one_patient(patient_name: str, seed: int = 42) -> dict:
    """
    Run a 24h BBController simulation for one patient.

    Uses the SimObj/sim API (not gymnasium) because BBController is a rule-based
    controller that doesn't follow the gym step interface — it runs the full
    differential equation model internally.

    The sim() function returns a DataFrame with columns:
        ['BG', 'CGM', 'CHO', 'insulin', 'LBGI', 'HBGI', 'Risk']
    Shape: (481, 7) — 480 steps + initial state row.

    We use 'BG' (true glucose) not 'CGM' (noisy sensor) for clinical metrics.
    """
    start_time = datetime(2018, 1, 1, 0, 0, 0)
    scenario = CustomScenario(
        start_time=start_time, scenario=STANDARD_MEAL_SCHEDULE
    )

    patient = T1DPatient.withName(patient_name)
    sensor  = CGMSensor.withName("Dexcom", seed=seed)
    pump    = InsulinPump.withName("Insulet")
    env     = _SimEnv(patient, sensor, pump, scenario)

    controller = BBController()

    patient_save_dir = RESULTS_DIR / patient_name.replace("#", "_")
    patient_save_dir.mkdir(parents=True, exist_ok=True)

    sim_obj = SimObj(
        env,
        controller,
        timedelta(hours=24),
        animate=False,        # must be False on macOS (no concurrent rendering)
        path=str(patient_save_dir),
    )

    results_df = sim(sim_obj)

    # Use true BG (not noisy CGM) for all clinical metrics
    bg_trace = results_df["BG"].values
    metrics = compute_clinical_metrics(bg_trace)
    metrics["patient"] = patient_name
    metrics["total_insulin_U"] = float(results_df["insulin"].sum())
    metrics["mean_risk"] = float(results_df["Risk"].mean())

    return metrics


def main():
    print("=" * 65)
    print("BBController Baseline — Adult Patients (n=10)")
    print("=" * 65)
    print(f"Saving per-patient CSVs to: {RESULTS_DIR}")
    print()

    all_metrics = []
    for patient_name in tqdm(ADULT_IDS, desc="Patients"):
        m = run_one_patient(patient_name)
        all_metrics.append(m)
        print(f"  {patient_name}: {metrics_summary_str(m)}")

    df = pd.DataFrame(all_metrics).set_index("patient")

    print()
    print("=" * 65)
    print("Summary")
    print("=" * 65)

    display_cols = ["TIR", "TBR_L1", "TBR_L2", "TAR_L1", "TAR_L2", "mean_bg", "cv"]
    print(df[display_cols].round(1).to_string())

    print()
    print(f"  Mean TIR:    {df['TIR'].mean():.1f}% ± {df['TIR'].std():.1f}%")
    print(f"  Mean TBR-L1: {df['TBR_L1'].mean():.1f}%  (target < 4%)")
    print(f"  Mean TBR-L2: {df['TBR_L2'].mean():.1f}%  (target < 1%)")
    print(f"  Mean Mean-BG:{df['mean_bg'].mean():.0f} mg/dL")

    csv_path = RESULTS_DIR / "pid_metrics.csv"
    df.to_csv(csv_path)
    print(f"\nSaved to: {csv_path}")

    return df


if __name__ == "__main__":
    main()
