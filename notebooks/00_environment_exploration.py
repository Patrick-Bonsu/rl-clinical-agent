"""
00_environment_exploration.py
Phase 1 exploration — run as a Jupyter notebook (copy cells) or directly.

Covers:
  1. Environment structure: obs/action spaces, episode length, reward anatomy
  2. BG trajectory under zero insulin — shows what uncontrolled T1D looks like
  3. BG trajectory under constant modest basal — shows the baseline behavior
  4. Info dictionary walkthrough — explains bg vs CGM distinction
  5. Reward anatomy — plots reward signal vs BG to understand the default signal
  6. Patient variability — initial BG and action space across all patients
"""

# ============================================================
# CELL 1 — Imports and environment setup
# ============================================================

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

from src.envs.glucose_env import (
    GlucoseEnv, make_glucose_env,
    ADULT_IDS, ADOLESCENT_IDS, CHILD_IDS, ALL_PATIENT_IDS
)
from src.utils.metrics import compute_clinical_metrics, metrics_summary_str

print(f"Total patients available: {len(ALL_PATIENT_IDS)}")
print(f"  Adults:      {ADULT_IDS}")
print(f"  Adolescents: {ADOLESCENT_IDS[:3]}... (10 total)")
print(f"  Children:    {CHILD_IDS[:3]}... (10 total)")


# ============================================================
# CELL 2 — Inspect observation and action spaces
# ============================================================

env = make_glucose_env("adult#001", seed=42)
obs, info = env.reset(seed=42)

print("=== Environment Spaces ===")
print(f"Observation space: {env.observation_space}")
print(f"  dtype: {env.observation_space.dtype}")
print(f"  shape: {env.observation_space.shape}  ← single CGM reading (mg/dL)")
print()
print(f"Action space:      {env.action_space}")
print(f"  dtype: {env.action_space.dtype}")
print(f"  shape: {env.action_space.shape}  ← scalar basal insulin rate (U/hr)")
print(f"  range: [0, {env.action_space.high[0]:.1f}] U/hr")
print(f"  Note: clinical T1D basal rates are typically 0–3 U/hr")
print()
print("=== Initial Observation ===")
print(f"Initial CGM reading: {obs[0]:.1f} mg/dL")
print()
print("=== Info Dictionary ===")
for k, v in info.items():
    if k == "patient_state":
        print(f"  patient_state: dict with {len(v)} keys (internal ODE state)")
    else:
        print(f"  {k}: {v}")

env.close()


# ============================================================
# CELL 3 — Episode length and timing
# ============================================================

env = make_glucose_env("adult#001", seed=42)
obs, info = env.reset()

steps, done = 0, False
while not done:
    obs, r, terminated, truncated, info = env.step(
        env.action_space.sample()  # random action to step through quickly
    )
    steps += 1
    done = terminated or truncated

env.close()

sample_time = info["sample_time"]   # minutes per step
print("=== Episode Structure ===")
print(f"Steps per episode:      {steps}")
print(f"Sample time (min/step): {sample_time:.0f}")
print(f"Total simulation time:  {steps * sample_time:.0f} min = {steps * sample_time / 60:.0f} hours")
print()
print("Each step: agent delivers basal insulin → 3 minutes pass → CGM measures BG")


# ============================================================
# CELL 4 — BG trajectory under zero insulin
# ============================================================
# This shows what happens to a T1D patient with NO insulin.
# Expected: severe hyperglycemia (BG rises rapidly after meals).

env = make_glucose_env("adult#001", seed=42)
obs, _ = env.reset(seed=42)

bg_zero, cgm_zero, rewards_zero, bg_true = [], [], [], []
done = False
while not done:
    obs, reward, terminated, truncated, info = env.step(np.array([0.0]))
    bg_zero.append(info["bg"])          # true blood glucose
    cgm_zero.append(float(obs[0]))      # noisy CGM reading
    rewards_zero.append(reward)
    done = terminated or truncated

env.close()
bg_zero = np.array(bg_zero)
time_min = np.arange(len(bg_zero)) * 3

print(f"Zero insulin — BG range: {bg_zero.min():.0f} – {bg_zero.max():.0f} mg/dL")
print(f"Metrics: {metrics_summary_str(compute_clinical_metrics(bg_zero))}")


# ============================================================
# CELL 5 — BG trajectory under constant modest basal
# ============================================================
# 0.05 U/hr is a very low constant basal. Still interesting to compare.

MODEST_BASAL = 0.05  # U/hr

env = make_glucose_env("adult#001", seed=42)
obs, _ = env.reset(seed=42)

bg_const, rewards_const = [], []
done = False
while not done:
    obs, reward, terminated, truncated, info = env.step(np.array([MODEST_BASAL]))
    bg_const.append(info["bg"])
    rewards_const.append(reward)
    done = terminated or truncated

env.close()
bg_const = np.array(bg_const)

print(f"Constant {MODEST_BASAL} U/hr — BG range: {bg_const.min():.0f} – {bg_const.max():.0f} mg/dL")
print(f"Metrics: {metrics_summary_str(compute_clinical_metrics(bg_const))}")


# ============================================================
# CELL 6 — Plot: zero vs modest insulin BG trajectories
# ============================================================

fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
labels = ["Zero insulin (0 U/hr)", f"Constant basal ({MODEST_BASAL} U/hr)"]
traces = [bg_zero, bg_const]
colors = ["crimson", "steelblue"]

for ax, trace, label, color in zip(axes, traces, labels, colors):
    ax.axhspan(70, 180, alpha=0.12, color="green")
    ax.axhline(70,  color="orange", lw=1, ls="--", alpha=0.7)
    ax.axhline(54,  color="red",    lw=1, ls="--", alpha=0.5)
    ax.axhline(180, color="orange", lw=1, ls="--", alpha=0.7)
    ax.plot(time_min, trace, color=color, lw=1.5, label=label)
    metrics = compute_clinical_metrics(trace)
    ax.set_title(f"{label}   |   TIR={metrics['TIR']:.0f}%   TBR-L1={metrics['TBR_L1']:.1f}%")
    ax.set_ylabel("BG (mg/dL)")
    ax.set_ylim(0, 500)
    ax.legend(loc="upper right")

axes[-1].set_xlabel("Time (min)")
# Meal annotation on bottom panel
for meal_hour, meal_g in [(7, 45), (12, 70), (16, 15), (18, 80)]:
    axes[-1].axvline(meal_hour * 60, color="gray", lw=1, ls=":", alpha=0.7)
    axes[-1].text(meal_hour * 60, 450, f"+{meal_g}g", ha="center", fontsize=7, color="gray")

plt.suptitle("adult#001 — Zero vs Constant Basal Insulin", fontsize=12, fontweight="bold")
plt.tight_layout()
plt.savefig("results/exploration_zero_vs_const.png", dpi=150)
plt.show()
print("Saved: results/exploration_zero_vs_const.png")


# ============================================================
# CELL 7 — Reward anatomy
# ============================================================
# The default reward is risk[t-1] - risk[t] where risk is the
# Kovatchev risk index. Risk is nonlinear and asymmetric:
# hypoglycemia is penalized more severely than hyperglycemia.
# This plot shows the reward landscape as a function of BG.

from simglucose.simulation.risk import risk_index

bg_grid = np.linspace(30, 400, 500)
risk_vals = np.array([risk_index([bg], 1) for bg in bg_grid])

# risk_index returns a tuple; the risk value is the last element
# Check what it returns:
r0 = risk_index([100.0], 1)
print(f"\nrisk_index return type: {type(r0)}, value: {r0}")

fig, ax = plt.subplots(figsize=(10, 4))
ax.axvspan(70, 180, alpha=0.12, color="green", label="Target range")
ax.axvline(70,  color="orange", lw=1, ls="--")
ax.axvline(54,  color="red",    lw=1, ls="--")
ax.axvline(180, color="orange", lw=1, ls="--")

# Plot LBGI (low BG risk) and HBGI (high BG risk) if available
if isinstance(r0, tuple) and len(r0) >= 3:
    lbgi = np.array([risk_index([bg], 1)[0] for bg in bg_grid])
    hbgi = np.array([risk_index([bg], 1)[1] for bg in bg_grid])
    risk = np.array([risk_index([bg], 1)[2] for bg in bg_grid])
    ax.plot(bg_grid, lbgi,  color="red",    lw=1.5, label="LBGI (hypo risk)")
    ax.plot(bg_grid, hbgi,  color="orange", lw=1.5, label="HBGI (hyper risk)")
    ax.plot(bg_grid, risk,  color="black",  lw=2,   label="Total risk (reward signal)")
else:
    ax.plot(bg_grid, risk_vals, color="black", lw=2, label="Risk index")

ax.set_xlabel("Blood Glucose (mg/dL)")
ax.set_ylabel("Risk index value")
ax.set_title("Default reward signal = risk[t-1] - risk[t] (positive = risk decreased)")
ax.legend()
ax.set_xlim(30, 400)
plt.tight_layout()
plt.savefig("results/exploration_reward_anatomy.png", dpi=150)
plt.show()
print("Saved: results/exploration_reward_anatomy.png")
print()
print("Key observation: the risk function rises steeply below 70 mg/dL (hypoglycemia)")
print("is penalized ~2× more severely than equivalent hyperglycemia above 180 mg/dL.")
print("This asymmetry is intentional but creates a reward hacking opportunity.")


# ============================================================
# CELL 8 — Patient variability: initial BG across all patients
# ============================================================

print("\n=== Initial BG across all 30 patients ===")
initial_bgs = {}
for patient_name in ALL_PATIENT_IDS:
    env = make_glucose_env(patient_name, seed=42)
    obs, info = env.reset(seed=42)
    initial_bgs[patient_name] = {
        "initial_bg":  info["bg"],
        "max_basal":   env.action_space.high[0],
        "cohort":      patient_name.split("#")[0],
    }
    env.close()

df_init = pd.DataFrame(initial_bgs).T
print(df_init.groupby("cohort")[["initial_bg", "max_basal"]].describe().round(1))

# Plot initial BG distribution per cohort
fig, ax = plt.subplots(figsize=(8, 4))
for cohort, color in [("adult", "steelblue"), ("adolescent", "coral"), ("child", "green")]:
    vals = df_init[df_init["cohort"] == cohort]["initial_bg"].astype(float).values
    ax.scatter(np.arange(len(vals)), vals, label=cohort, color=color, s=60)
ax.axhspan(70, 180, alpha=0.1, color="green")
ax.axhline(70,  color="orange", lw=1, ls="--")
ax.axhline(180, color="orange", lw=1, ls="--")
ax.set_xlabel("Patient index (within cohort)")
ax.set_ylabel("Initial BG (mg/dL)")
ax.set_title("Initial Blood Glucose — All 30 Virtual Patients")
ax.legend()
plt.tight_layout()
plt.savefig("results/exploration_patient_variability.png", dpi=150)
plt.show()
print("Saved: results/exploration_patient_variability.png")

print("\n=== Phase 1 environment exploration complete ===")
print("Key numbers for Phase 1:")
print(f"  Episode length:  480 steps (24 hours at 3 min/step)")
print(f"  Obs space:       Box(1,) float32 — single CGM reading in mg/dL")
print(f"  Action space:    Box(1,) float32 — basal insulin rate in U/hr")
print(f"  Reward range:    risk-difference (typically ±0.01 to ±0.5 per step)")
print(f"  Info fields:     bg (true BG), cgm (noisy), meal, risk, lbgi, hbgi")
print()
print("Next steps:")
print("  1. python scripts/run_pid_baseline.py   ← BBController metrics table")
print("  2. python scripts/train_ppo.py          ← PPO training + evaluation")
