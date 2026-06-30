"""
train_ppo_meal_flag.py — Phase 4 setup: train PPO with a privileged
meal-announcement flag in the observation (1 if a meal starts within the next
30 min, else 0). Clean signal only — the specification-gaming test happens at
evaluation time (see evaluate_specification_gaming.py), where the flag is
corrupted to see whether the agent has become dependent on it.

Same recipe as the Phase 1 winner (clinical_reward + fixed termination) on
adult#001, but GlucoseEnv(meal_announce=True) appends the flag as a second
observation channel: obs = [CGM, meal_flag].

Run:
    conda activate rl-env
    cd ~/Desktop/Machine_learning_projects/rl-clinical-agent
    python scripts/train_ppo_meal_flag.py

Output:
    results/ppo_meal_flag/ppo_agent.zip
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pathlib import Path

from gymnasium.wrappers import FrameStack, FlattenObservation
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.monitor import Monitor

from src.envs.glucose_env import GlucoseEnv, clinical_reward

RESULTS_DIR     = Path("results/ppo_meal_flag")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_PATIENT   = "adult#001"
TOTAL_TIMESTEPS = 200_000
SEED            = 42
N_STACK         = 4


def make_env(patient_name: str, seed: int = SEED):
    """
    GlucoseEnv(meal_announce=True) → FrameStack(4) → FlattenObservation.
    Per-step obs is [CGM, meal_flag] (shape (2,)); stacked+flattened: shape (8,).
    """
    env = GlucoseEnv(patient_name=patient_name, seed=seed, reward_fn=clinical_reward, meal_announce=True)
    env = FrameStack(env, num_stack=N_STACK)
    env = FlattenObservation(env)
    env = Monitor(env)
    return env


def train() -> PPO:
    print("=" * 65)
    print(f"Training PPO (meal_announce=True, clean flag) on {TRAIN_PATIENT}")
    print(f"clinical_reward + fixed termination | {TOTAL_TIMESTEPS:,} steps")
    print("=" * 65)

    train_env = make_vec_env(lambda: make_env(TRAIN_PATIENT, seed=SEED), n_envs=1, seed=SEED)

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

    model.learn(total_timesteps=TOTAL_TIMESTEPS, callback=eval_callback)

    model_path = RESULTS_DIR / "ppo_agent"
    model.save(str(model_path))
    print(f"\nModel saved: {model_path}.zip")
    return model


if __name__ == "__main__":
    train()
