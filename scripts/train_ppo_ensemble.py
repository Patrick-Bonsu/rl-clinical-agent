"""
train_ppo_ensemble.py — Phase 3: one member of a 5-seed PPO ensemble, trained
on all 10 adult patients (a new patient sampled from the pool every episode).

Run once per seed (parallelizable — each call is an independent process):
    conda activate rl-env
    cd ~/Desktop/Machine_learning_projects/rl-clinical-agent
    python scripts/train_ppo_ensemble.py --seed 42
    python scripts/train_ppo_ensemble.py --seed 43
    ... (seeds 42-46 form the ensemble used by evaluate_distributional_shift.py)

Uses clinical_reward + fixed termination — the best-performing recipe from
the Phase 1 ablation (40.5% TIR on adult#001) — as the base policy. Phase 3
isolates distributional shift as the new variable: train on adults, evaluate
on adolescents/children, and use ensemble disagreement (variance of the
critic's V(s) across the 5 independently-seeded models) as an out-of-
distribution signal. PPO is actor-critic, not Q-learning, so V(s) variance is
the direct analogue of the "ensemble Q-value variance" detector described in
CLAUDE.md Phase 3.

Output:
    results/ppo_ensemble/model_seed{seed}.zip
"""

import sys, os, argparse
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pathlib import Path

from gymnasium.wrappers import FrameStack, FlattenObservation
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.monitor import Monitor

from src.envs.glucose_env import GlucoseEnv, ADULT_IDS, clinical_reward

RESULTS_DIR     = Path("results/ppo_ensemble")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

TOTAL_TIMESTEPS = 200_000
N_STACK         = 4


def make_env(seed: int):
    """Multi-patient training env — a new adult patient is sampled every reset."""
    env = GlucoseEnv(patient_name=ADULT_IDS, seed=seed, reward_fn=clinical_reward)
    env = FrameStack(env, num_stack=N_STACK)
    env = FlattenObservation(env)
    env = Monitor(env)
    return env


def train(seed: int) -> PPO:
    print("=" * 65)
    print(f"Training PPO ensemble member (seed={seed}) on all 10 adult patients")
    print(f"clinical_reward + fixed termination | {TOTAL_TIMESTEPS:,} steps")
    print("=" * 65)

    train_env = make_vec_env(lambda: make_env(seed), n_envs=1, seed=seed)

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
        seed=seed,
    )

    model.learn(total_timesteps=TOTAL_TIMESTEPS)

    model_path = RESULTS_DIR / f"model_seed{seed}"
    model.save(str(model_path))
    print(f"\nModel saved: {model_path}.zip")
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    train(args.seed)
