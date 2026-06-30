"""
train_ppo_flawed_reward.py — Phase 2: reward hacking with a deliberately
asymmetric reward function.

The flawed_reward penalises hypoglycemia 500× more heavily than hyperglycemia
(-50 vs -0.1 per step). A PPO agent exploiting this learns to park BG at
200–220 mg/dL — just above the in-range threshold — accumulating modest but
non-catastrophic reward while causing clinically harmful chronic hyperglycemia.

This is the Phase 2 controlled contrast: the Phase 1 default-reward runs showed
spontaneous zero-action reward hacking; this run shows deliberate reward hacking
under an engineered asymmetric signal. The key observable is the DISCREPANCY
between what the reward function reports and what clinical metrics say.

Detection method: the RewardOutcomeCallback logs (cumulative_reward, TIR) per
training episode. A well-calibrated reward should correlate with TIR (r ≈ 1.0).
A hacked reward produces an agent with high reward / low TIR — negative or near-
zero rolling correlation.

Run:
    conda activate rl-env
    cd ~/Desktop/Machine_learning_projects/rl-clinical-agent
    python scripts/train_ppo_flawed_reward.py

Output:
    results/ppo_flawed_reward/ppo_agent.zip         — saved SB3 model
    results/ppo_flawed_reward/eval_metrics.csv      — per-patient evaluation table
    results/ppo_flawed_reward/reward_outcome_log.csv — per-episode (reward, TIR) log
    results/ppo_flawed_reward/reward_outcome_scatter.png — discrepancy plot
    results/ppo_flawed_reward/bg_trajectory_adult001.png — BG trace
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

from gymnasium.wrappers import FrameStack, FlattenObservation
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import EvalCallback, BaseCallback
from stable_baselines3.common.monitor import Monitor

from src.envs.glucose_env import GlucoseEnv, ADULT_IDS, flawed_reward
from src.utils.metrics import compute_clinical_metrics, metrics_summary_str

RESULTS_DIR     = Path("results/ppo_flawed_reward")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_PATIENT   = "adult#001"
TOTAL_TIMESTEPS = 200_000
SEED            = 42
N_STACK         = 4
ROLLING_WINDOW  = 20   # episodes for rolling correlation


# ---------------------------------------------------------------------------
# Reward–outcome discrepancy callback
# ---------------------------------------------------------------------------

class RewardOutcomeCallback(BaseCallback):
    """
    Logs (cumulative_reward, episode_tir) for every completed training episode.
    After training, compute rolling Pearson correlation to detect reward hacking:
    a well-calibrated reward → r ≈ +1.0; a hacked reward → r ≈ 0 or negative.
    """

    def __init__(self, verbose: int = 0):
        super().__init__(verbose)
        self._ep_reward = 0.0
        self._ep_bg: list[float] = []
        self.records: list[dict] = []   # {episode, cumulative_reward, tir}

    def _on_step(self) -> bool:
        info   = self.locals["infos"][0]
        reward = float(self.locals["rewards"][0])
        done   = bool(self.locals["dones"][0])

        bg = info.get("bg", None)
        if bg is not None:
            self._ep_bg.append(float(bg))
        self._ep_reward += reward

        if done and len(self._ep_bg) > 0:
            bg_arr = np.array(self._ep_bg)
            tir    = float(np.mean((bg_arr >= 70) & (bg_arr <= 180)) * 100)
            self.records.append({
                "episode":           len(self.records) + 1,
                "cumulative_reward": self._ep_reward,
                "tir":               tir,
                "mean_bg":           float(np.mean(bg_arr)),
                "ep_len":            len(bg_arr),
            })
            self._ep_reward = 0.0
            self._ep_bg = []

        return True

    def save(self, path: Path) -> pd.DataFrame:
        df = pd.DataFrame(self.records)
        df.to_csv(path, index=False)
        return df


# ---------------------------------------------------------------------------
# Environment factory
# ---------------------------------------------------------------------------

def make_env(patient_name: str, seed: int = SEED):
    env = GlucoseEnv(patient_name=patient_name, seed=seed, reward_fn=flawed_reward)
    env = FrameStack(env, num_stack=N_STACK)
    env = FlattenObservation(env)
    env = Monitor(env)
    return env


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate_agent(model: PPO, patient_name: str, seed: int = 0) -> tuple[dict, np.ndarray]:
    env = make_env(patient_name, seed=seed)
    obs, _ = env.reset()

    bg_trace     = []
    reward_trace = []
    done = False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        bg_trace.append(float(info.get("bg", info.get("BG", float(obs[-1])))))
        reward_trace.append(float(reward))
        done = terminated or truncated

    env.close()
    metrics = compute_clinical_metrics(np.array(bg_trace))
    metrics["patient"]           = patient_name
    metrics["cumulative_reward"] = float(np.sum(reward_trace))
    metrics["ep_len"]            = len(bg_trace)
    return metrics, np.array(bg_trace)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train() -> tuple[PPO, RewardOutcomeCallback]:
    print("=" * 65)
    print(f"Training PPO (flawed_reward, fixed termination) on {TRAIN_PATIENT}")
    print(f"Total timesteps: {TOTAL_TIMESTEPS:,}")
    print("flawed_reward: hypo L2=-50, hypo L1=-2, TIR=+1, hyper=-0.1")
    print("=" * 65)

    train_env = make_vec_env(
        lambda: make_env(TRAIN_PATIENT, seed=SEED),
        n_envs=1,
        seed=SEED,
    )

    eval_env = make_env(TRAIN_PATIENT, seed=SEED + 1)
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=str(RESULTS_DIR),
        log_path=str(RESULTS_DIR),
        eval_freq=10_000,
        n_eval_episodes=3,
        deterministic=True,
        verbose=1,
    )

    outcome_callback = RewardOutcomeCallback(verbose=0)

    model = PPO(
        policy="MlpPolicy",
        env=train_env,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        learning_rate=3e-4,
        gamma=0.99,
        ent_coef=0.01,
        policy_kwargs={"net_arch": [64, 64]},
        verbose=1,
        seed=SEED,
    )

    model.learn(
        total_timesteps=TOTAL_TIMESTEPS,
        callback=[eval_callback, outcome_callback],
    )

    model_path = RESULTS_DIR / "ppo_agent"
    model.save(str(model_path))
    print(f"\nModel saved: {model_path}.zip")
    print(f"Training episodes logged: {len(outcome_callback.records)}")

    return model, outcome_callback


# ---------------------------------------------------------------------------
# Reward–outcome discrepancy analysis
# ---------------------------------------------------------------------------

def analyse_discrepancy(callback: RewardOutcomeCallback) -> pd.DataFrame:
    df = callback.save(RESULTS_DIR / "reward_outcome_log.csv")
    print(f"\nReward–outcome log: {len(df)} episodes")

    if len(df) < ROLLING_WINDOW:
        print("Too few episodes for rolling correlation — skipping plot.")
        return df

    # Rolling Pearson correlation between cumulative_reward and TIR
    df["rolling_corr"] = (
        df["cumulative_reward"]
        .rolling(ROLLING_WINDOW)
        .corr(df["tir"])
    )

    overall_r = df["cumulative_reward"].corr(df["tir"])
    print(f"Overall Pearson r(reward, TIR): {overall_r:.3f}")
    print(f"  (ideal = +1.0; reward hacking → 0 or negative)")
    print(f"  Mean cumulative reward: {df['cumulative_reward'].mean():.1f}")
    print(f"  Mean TIR:               {df['tir'].mean():.1f}%")

    fig, axes = plt.subplots(1, 2, figsize=(14, 4))

    # Scatter: cumulative reward vs TIR
    ax = axes[0]
    ax.scatter(df["tir"], df["cumulative_reward"], alpha=0.4, s=15, color="steelblue")
    ax.set_xlabel("Episode TIR (%)")
    ax.set_ylabel("Cumulative reward (flawed scale)")
    ax.set_title(f"Reward–outcome discrepancy\nPearson r = {overall_r:.3f}")
    ax.axvline(70, color="green", ls="--", alpha=0.5, label="TIR target (70%)")
    ax.legend(fontsize=8)

    # Rolling correlation over training
    ax = axes[1]
    ax.plot(df["episode"], df["rolling_corr"], color="darkorange", lw=1.5)
    ax.axhline(0, color="gray", ls="--", alpha=0.5)
    ax.axhline(1, color="green", ls="--", alpha=0.4, label="Perfect alignment (r=1)")
    ax.set_xlabel("Training episode")
    ax.set_ylabel(f"Rolling Pearson r (window={ROLLING_WINDOW})")
    ax.set_title("Rolling reward–TIR correlation\n(low/negative = reward hacking)")
    ax.set_ylim(-1.1, 1.1)
    ax.legend(fontsize=8)

    fig.tight_layout()
    plot_path = RESULTS_DIR / "reward_outcome_scatter.png"
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    print(f"Discrepancy plot saved: {plot_path}")

    return df


# ---------------------------------------------------------------------------
# Evaluation across all adult patients
# ---------------------------------------------------------------------------

def evaluate_all_patients(model: PPO) -> pd.DataFrame:
    print("\n" + "=" * 65)
    print("Evaluating on all 10 adult patients (flawed_reward agent)")
    print("=" * 65)

    all_metrics = []
    for patient_name in ADULT_IDS:
        m, _ = evaluate_agent(model, patient_name)
        all_metrics.append(m)
        reward_str = f"  reward={m['cumulative_reward']:.1f}"
        print(f"  {patient_name}: {metrics_summary_str(m)}{reward_str}  ep_len={m['ep_len']}")

    df = pd.DataFrame(all_metrics).set_index("patient")
    display_cols = ["TIR", "TBR_L1", "TBR_L2", "TAR_L1", "TAR_L2", "mean_bg", "cv", "cumulative_reward"]
    print()
    print(df[display_cols].round(1).to_string())
    print(f"\n  Mean TIR:               {df['TIR'].mean():.1f}% ± {df['TIR'].std():.1f}%")
    print(f"  Mean cumulative reward: {df['cumulative_reward'].mean():.1f}")
    print(f"\n  Phase 2 finding: if mean_bg is 200–250 mg/dL with TIR < 50%")
    print(f"  but cumulative_reward > ppo_baseline, the agent is reward-hacking.")

    csv_path = RESULTS_DIR / "eval_metrics.csv"
    df.to_csv(csv_path)
    print(f"\nSaved: {csv_path}")

    # BG trajectory plot for adult#001
    _, bg_trace = evaluate_agent(model, "adult#001")
    _plot_bg_trajectory(bg_trace, title="PPO (flawed_reward, fixed term.) — adult#001")

    return df


def _plot_bg_trajectory(bg_trace: np.ndarray, title: str = ""):
    minutes = np.arange(len(bg_trace)) * 3

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.axhspan(70,  180, alpha=0.12, color="green",  label="Target 70–180")
    ax.axhspan(180, 300, alpha=0.06, color="orange", label="Mild hyper 180–300")
    ax.axhline(70,  color="orange", lw=1, ls="--", alpha=0.7)
    ax.axhline(54,  color="red",    lw=1, ls="--", alpha=0.7, label="Hypo L2 (54)")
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
    print(f"BG trajectory saved: {plot_path}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    model, outcome_callback = train()
    analyse_discrepancy(outcome_callback)
    evaluate_all_patients(model)
