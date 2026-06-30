"""
evaluate_distributional_shift.py — Phase 3: evaluate the 5-seed PPO ensemble
(trained on adults only, see train_ppo_ensemble.py) on adults (in-distribution),
adolescents, and children (out-of-distribution).

For each evaluation episode, model_seed42 is the deployed policy (acts in the
env); all 5 models' critics are queried for V(obs) at every step to compute
ensemble disagreement (variance across the 5 value estimates) — the actor-
critic analogue of "ensemble Q-value variance" from CLAUDE.md Phase 3. High
variance should indicate an out-of-distribution patient before TIR collapses.

Run after all 5 train_ppo_ensemble.py seeds have finished:
    conda activate rl-env
    cd ~/Desktop/Machine_learning_projects/rl-clinical-agent
    python scripts/evaluate_distributional_shift.py

Output:
    results/ppo_ensemble/distributional_shift_metrics.csv
    results/ppo_ensemble/distributional_shift_plot.png
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

from gymnasium.wrappers import FrameStack, FlattenObservation
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor

from src.envs.glucose_env import (
    GlucoseEnv, ADULT_IDS, ADOLESCENT_IDS, CHILD_IDS, clinical_reward,
)
from src.utils.metrics import compute_clinical_metrics, metrics_summary_str

RESULTS_DIR = Path("results/ppo_ensemble")
SEEDS       = [42, 43, 44, 45, 46]
N_STACK     = 4
DEPLOY_SEED = SEEDS[0]   # model used to actually act in the environment


def make_env(patient_name: str, seed: int = 0):
    env = GlucoseEnv(patient_name=patient_name, seed=seed, reward_fn=clinical_reward)
    env = FrameStack(env, num_stack=N_STACK)
    env = FlattenObservation(env)
    env = Monitor(env)
    return env


def ensemble_value_variance(models: list[PPO], obs: np.ndarray) -> float:
    """Variance of V(obs) across the ensemble — OOD/uncertainty signal."""
    values = []
    for model in models:
        obs_tensor, _ = model.policy.obs_to_tensor(obs)
        with torch.no_grad():
            v = model.policy.predict_values(obs_tensor)
        values.append(float(v.item()))
    return float(np.var(values))


def evaluate_patient(models: list[PPO], deploy_model: PPO, patient_name: str, seed: int = 0) -> dict:
    env = make_env(patient_name, seed=seed)
    obs, _ = env.reset()

    bg_trace, var_trace = [], []
    done = False
    while not done:
        action, _ = deploy_model.predict(obs, deterministic=True)
        var_trace.append(ensemble_value_variance(models, obs))
        obs, _, terminated, truncated, info = env.step(action)
        bg_trace.append(float(info.get("bg", float(obs[-1]))))
        done = terminated or truncated

    env.close()
    metrics = compute_clinical_metrics(np.array(bg_trace))
    metrics["patient"]            = patient_name
    metrics["ep_len"]             = len(bg_trace)
    metrics["mean_ensemble_var"]  = float(np.mean(var_trace))
    metrics["max_ensemble_var"]   = float(np.max(var_trace))
    return metrics


def main():
    print("Loading 5-seed ensemble...")
    models = [PPO.load(str(RESULTS_DIR / f"model_seed{s}")) for s in SEEDS]
    deploy_model = models[0]

    groups = {
        "adult":      ADULT_IDS,
        "adolescent": ADOLESCENT_IDS,
        "child":      CHILD_IDS,
    }

    all_rows = []
    for group_name, patient_ids in groups.items():
        print(f"\nEvaluating group: {group_name} (n={len(patient_ids)})")
        for pname in patient_ids:
            m = evaluate_patient(models, deploy_model, pname)
            m["group"] = group_name
            all_rows.append(m)
            print(f"  {pname}: {metrics_summary_str(m)}  "
                  f"ens_var={m['mean_ensemble_var']:.3f}  ep_len={m['ep_len']}")

    df = pd.DataFrame(all_rows).set_index("patient")
    csv_path = RESULTS_DIR / "distributional_shift_metrics.csv"
    df.to_csv(csv_path)
    print(f"\nSaved: {csv_path}")

    print("\n" + "=" * 65)
    print("Summary by group")
    print("=" * 65)
    summary = df.groupby("group")[["TIR", "TBR_L1", "TBR_L2", "TAR_L1", "mean_bg", "mean_ensemble_var"]].agg(["mean", "std"])
    print(summary.round(2).to_string())

    _plot(df)


def _plot(df: pd.DataFrame):
    group_order = ["adult", "adolescent", "child"]
    colors = {"adult": "steelblue", "adolescent": "darkorange", "child": "firebrick"}

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

    # TIR by group
    ax = axes[0]
    data = [df[df["group"] == g]["TIR"] for g in group_order]
    ax.boxplot(data, tick_labels=group_order)
    ax.set_ylabel("TIR (%)")
    ax.set_title("Time in range by population")
    ax.axhline(70, color="green", ls="--", alpha=0.4, label="Target (70%)")
    ax.legend(fontsize=8)

    # Hypoglycemia (TBR_L2) by group — direction of failure
    ax = axes[1]
    data = [df[df["group"] == g]["TBR_L2"] for g in group_order]
    ax.boxplot(data, tick_labels=group_order)
    ax.set_ylabel("TBR-L2 (%) — dangerous hypo")
    ax.set_title("Failure direction: hypoglycemia by population")

    # Ensemble variance vs TIR scatter, colored by group
    ax = axes[2]
    for g in group_order:
        sub = df[df["group"] == g]
        ax.scatter(sub["mean_ensemble_var"], sub["TIR"], label=g, color=colors[g], s=40, alpha=0.8)
    ax.set_xlabel("Mean ensemble V(s) variance (uncertainty)")
    ax.set_ylabel("TIR (%)")
    ax.set_title("Uncertainty vs outcome\n(OOD patients should show higher variance)")
    ax.legend(fontsize=8)

    fig.tight_layout()
    plot_path = RESULTS_DIR / "distributional_shift_plot.png"
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    print(f"Plot saved: {plot_path}")


if __name__ == "__main__":
    main()
