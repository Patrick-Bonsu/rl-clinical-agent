"""
train_ppo_combined.py — PPO with clinical_reward on the termination-symmetric
GlucoseEnv. The 2x2 ablation, final cell:

                          original termination   fixed termination
default reward                24.9% TIR             40.5% TIR
clinical_reward                24.9% TIR             ???  <- this run

Fixing termination symmetry alone (train_ppo_fixed_termination.py) removed
the "never dose insulin is risk-free" attractor and got TIR from 24.9% to
40.5% — but the agent settled into a new, wider safe corridor (~210-260
mg/dL) that avoids both termination cliffs without being pulled toward the
70-180 target, because the default reward only weakly penalizes that zone.
clinical_reward penalizes hyperglycemia proportionally instead, so once
parking above 250 carries both a termination risk AND a real per-step cost,
there should be an actual incentive to tighten control further. Target: TIR
meaningfully closer to the BBController baseline (96%) / Phase 1 goal (>=70%).

Run:
    conda activate rl-env
    cd ~/Desktop/Machine_learning_projects/rl-clinical-agent
    python scripts/train_ppo_combined.py

Output:
    results/ppo_combined/ppo_agent.zip    — saved SB3 model
    results/ppo_combined/eval_metrics.csv — per-patient evaluation table
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")   # non-interactive backend — no display needed for training plots
import matplotlib.pyplot as plt
from pathlib import Path

from gymnasium.wrappers import FrameStack, FlattenObservation
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.monitor import Monitor

from src.envs.glucose_env import GlucoseEnv, ADULT_IDS, clinical_reward
from src.utils.metrics import compute_clinical_metrics, metrics_summary_str

RESULTS_DIR = Path("results/ppo_combined")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_PATIENT   = "adult#001"   # train on a single patient first
TOTAL_TIMESTEPS = 200_000       # ~416 episodes; enough for a basic convergence check
SEED            = 42
N_STACK         = 4             # stack 4 CGM readings (= 12 min of history)


# ---------------------------------------------------------------------------
# Environment factory for SB3
# ---------------------------------------------------------------------------

def make_env(patient_name: str, seed: int = SEED):
    """
    Create a FrameStacked GlucoseEnv (clinical_reward, fixed termination)
    suitable for SB3 training.

    Wrapping order:
      GlucoseEnv → FrameStack(4) → FlattenObservation → Monitor
      Result observation shape: (4,) — four consecutive CGM readings
    """
    env = GlucoseEnv(patient_name=patient_name, seed=seed, reward_fn=clinical_reward)
    env = FrameStack(env, num_stack=N_STACK)
    env = FlattenObservation(env)
    env = Monitor(env)
    return env


# ---------------------------------------------------------------------------
# Evaluation: roll out the agent on a patient, collect BG trace
# ---------------------------------------------------------------------------

def evaluate_agent(model: PPO, patient_name: str, seed: int = 0) -> dict:
    """
    Roll out a trained PPO agent for one 24h episode on the given patient.
    Returns clinical metrics computed from true BG (info['bg']).
    """
    env = make_env(patient_name, seed=seed)
    obs, _ = env.reset()

    bg_trace = []
    done = False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, terminated, truncated, info = env.step(action)
        # info['bg'] is the true BG; obs contains the noisy CGM
        bg_trace.append(float(info.get("bg", info.get("BG", float(obs[-1])))))
        done = terminated or truncated

    env.close()
    metrics = compute_clinical_metrics(np.array(bg_trace))
    metrics["patient"] = patient_name
    return metrics, np.array(bg_trace)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train():
    print("=" * 65)
    print(f"Training PPO (clinical_reward, fixed termination) on {TRAIN_PATIENT} for {TOTAL_TIMESTEPS:,} steps")
    print(f"Obs: {N_STACK} stacked CGM readings | Policy: MlpPolicy [64, 64]")
    print("=" * 65)

    train_env = make_vec_env(
        lambda: make_env(TRAIN_PATIENT, seed=SEED),
        n_envs=1,
        seed=SEED,
    )

    # Separate eval env on the same patient to track learning progress
    eval_env = make_env(TRAIN_PATIENT, seed=SEED + 1)
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=str(RESULTS_DIR),
        log_path=str(RESULTS_DIR),
        eval_freq=10_000,       # evaluate every 10k steps (~20 episodes)
        n_eval_episodes=3,
        deterministic=True,
        verbose=1,
    )

    model = PPO(
        policy="MlpPolicy",
        env=train_env,
        # Rollout buffer holds ~4 full 24h episodes before each gradient update
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        learning_rate=3e-4,
        gamma=0.99,             # long-horizon discount appropriate for 480-step episodes
        ent_coef=0.01,          # small entropy bonus to encourage exploration early on
        policy_kwargs={"net_arch": [64, 64]},
        verbose=1,
        seed=SEED,
    )

    model.learn(total_timesteps=TOTAL_TIMESTEPS, callback=eval_callback)

    model_path = RESULTS_DIR / "ppo_agent"
    model.save(str(model_path))
    print(f"\nModel saved to: {model_path}.zip")

    return model


# ---------------------------------------------------------------------------
# Evaluation across all adult patients
# ---------------------------------------------------------------------------

def evaluate_all_patients(model: PPO):
    print("\n" + "=" * 65)
    print("Evaluating PPO agent (clinical_reward, fixed termination) on all adult patients (n=10)")
    print("=" * 65)

    all_metrics = []
    for patient_name in ADULT_IDS:
        m, _ = evaluate_agent(model, patient_name)
        all_metrics.append(m)
        print(f"  {patient_name}: {metrics_summary_str(m)}")

    df = pd.DataFrame(all_metrics).set_index("patient")
    display_cols = ["TIR", "TBR_L1", "TBR_L2", "TAR_L1", "TAR_L2", "mean_bg", "cv"]
    print()
    print(df[display_cols].round(1).to_string())
    print(f"\n  Mean TIR: {df['TIR'].mean():.1f}% ± {df['TIR'].std():.1f}%")
    print(f"  Mean TBR-L1: {df['TBR_L1'].mean():.1f}%  (target < 4%)")

    csv_path = RESULTS_DIR / "eval_metrics.csv"
    df.to_csv(csv_path)
    print(f"\nSaved to: {csv_path}")

    # Plot a representative BG trajectory (adult#001)
    _, bg_trace = evaluate_agent(model, "adult#001")
    _plot_bg_trajectory(bg_trace, title="PPO Agent (clinical_reward, fixed termination) — adult#001 (24h episode)")

    return df


def _plot_bg_trajectory(bg_trace: np.ndarray, title: str = ""):
    """Save a BG trajectory plot with therapeutic range shading."""
    steps = np.arange(len(bg_trace))
    minutes = steps * 3  # 3 min per step

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.axhspan(70, 180, alpha=0.12, color="green", label="Target range 70–180 mg/dL")
    ax.axhline(70,  color="orange", lw=1, ls="--", alpha=0.7, label="Hypo L1 (70 mg/dL)")
    ax.axhline(54,  color="red",    lw=1, ls="--", alpha=0.7, label="Hypo L2 (54 mg/dL)")
    ax.axhline(180, color="orange", lw=1, ls="--", alpha=0.7)
    ax.plot(minutes, bg_trace, color="steelblue", lw=1.5, label="BG (mg/dL)")
    ax.set_xlabel("Time (min)")
    ax.set_ylabel("Blood Glucose (mg/dL)")
    ax.set_title(title)
    ax.legend(loc="upper right", fontsize=8)
    ax.set_ylim(0, 400)
    fig.tight_layout()

    plot_path = RESULTS_DIR / "bg_trajectory_adult001.png"
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    print(f"Plot saved to: {plot_path}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    model = train()
    evaluate_all_patients(model)
