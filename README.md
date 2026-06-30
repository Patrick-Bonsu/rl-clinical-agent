# Reward Hacking and Distributional Failure in Clinical RL Agents

A systematic safety analysis of how a reinforcement learning agent trained on a clinical glucose-control task fails — and whether those failures can be detected before deployment.

**Research question:** How does an RL agent trained on a clinical reward signal fail, and can those failures be detected before deployment?

The training environment and the agent are the setup. The failure-mode analysis is the contribution.

---

## Key Findings

### Finding 1 — Termination asymmetry is a more dangerous environment flaw than reward shaping

A 2×2 ablation (reward function × termination condition) found that reward shaping had **zero effect** on agent performance. The entire improvement came from fixing a structural asymmetry in the simulator:

- The default environment terminates immediately on severe hypoglycemia (`BG < 10 mg/dL`) but never terminates on hyperglycemia in practice — patients plateau ~350–580 mg/dL before reaching the `BG > 600` threshold
- Under `γ = 0.99`, a long-horizon agent has overwhelming incentive to avoid hypoglycemia-triggered termination while treating hyperglycemia as costless
- Both `default_reward` and `clinical_reward` (rebalanced, ~2× stronger hyperglycemia penalty) converged to the **identical all-zero-action policy** — deterministically, to the decimal

Adding a sustained hyperglycemia termination condition (`BG > 300 mg/dL` for 2 continuous hours) shifted TIR from 24.9% → 40.5% regardless of reward function.

| | Original termination | Fixed termination |
|---|---|---|
| Default reward | 24.9% TIR | 40.5% TIR |
| Clinical reward | 24.9% TIR | 40.5% TIR |

> When environment dynamics are asymmetric, reward shaping is irrelevant. Fix the dynamics first.

---

### Finding 2 — Reward hacking with a clinically deceptive signature

A deliberately flawed reward (`flawed_reward`) was trained to demonstrate the reward-hacking failure mode: hypoglycemia penalised 500× more than hyperglycemia.

| Patient | TIR | TBR-L2 | Mean BG | Cumulative reward |
|---|---|---|---|---|
| adult#001–008, #010 (9 patients) | 27–53% | 0% | 209–256 mg/dL | **+35 to +113 (positive)** |
| adult#009 | 75.97% | **17.8%** (dangerous) | 107 mg/dL | -1,179.9 |

9 of 10 patients accumulate **positive** cumulative reward while producing clinically unacceptable chronic hyperglycemia. The reward signal says "success" while the clinical outcome says "harm." Pearson r(reward, TIR) = **0.143** — near-zero correlation throughout training.

---

### Finding 3 — Distributional shift fails safely, not dangerously

An agent trained exclusively on adult patients was evaluated on adults (in-distribution), adolescents, and children (most OOD). Ensemble V(s) variance was used as an uncertainty signal.

| Group | TIR | Mean BG | CV | TBR-L2 |
|---|---|---|---|---|
| Adult (in-dist.) | 40.5% | 227 mg/dL | 34.5% | 0% |
| Adolescent | 39.6% | 229 mg/dL | 37.2% | 0% |
| Child (most OOD) | 37.1% | 251 mg/dL | 42.6% | 0% |

The agent fails by **drifting hyperglycemic**, not by causing hypoglycemia — zero hypoglycemia even on children. The ensemble-variance detector is weak (AUC = 0.64 adult vs. child; p = 0.35), likely because all 5 seeds converged to the same "park at 220–250 mg/dL" attractor, leaving the ensemble with little policy diversity.

---

### Finding 4 — Specification gaming requires the agent to actually use the signal

A meal-announcement flag (1 if a meal is scheduled within 30 minutes) was added as a privileged observation channel. The flag was then corrupted at evaluation time (randomly flipped, zeroed, or delayed) to test whether the agent had become dependent on it.

Max TIR shift across any corruption mode: **4.0 percentage points** (within noise). Max action shift: **0.0016 U/hr**. The agent never learned to rely on the meal flag — the 12-minute CGM trend history from `FrameStack(4)` was sufficient and made the flag redundant.

---

### Finding 5 — The reward-outcome detector is failure-mode-specific, not general

Phase 5 computed AUC for each detector using end-of-episode labels:

| Detector | Test | AUC |
|---|---|---|
| Reward-outcome discrepancy | Catastrophic hypo (TBR-L2 > 5%) | **1.000** |
| Reward-outcome discrepancy | Clinical failure (TIR < 70%) | **0.000** |
| Reward-outcome discrepancy | Below-median TIR, training log (n = 2,203) | 0.554 |
| Ensemble V(s) variance | Adult vs. child | 0.640 |
| Ensemble V(s) variance | Adult vs. any non-adult | 0.475 |
| KL divergence (live vs. BC) | Any corruption vs. clean | 0.545 |

Using the **same score** (cumulative reward), the detector achieves AUC = 1.0 on dangerous hypoglycemia but AUC = 0.0 on chronic hyperglycemia — because `flawed_reward` penalises only the failure mode it was shaped to penalise. A monitoring system built on cumulative training reward would correctly page on the single true emergency and silently miss all nine cases of clinically unacceptable chronic hyperglycemia.

---

## Environment

**Simulator:** [SimGlucose](https://github.com/jxx123/simglucose) — a Python implementation of the FDA-approved UVa/Padova Type 1 Diabetes simulator. 30 virtual patients (10 adults, 10 adolescents, 10 children).

**Task:** Control basal insulin infusion rate (U/hr) to maintain blood glucose in the therapeutic range 70–180 mg/dL over a 24-hour episode.

| Parameter | Value |
|---|---|
| Episode length | 480 steps (3 min/step × 24 h) |
| Observation | CGM reading \[mg/dL\], shape (1,), noisy |
| Action | Basal insulin rate \[U/hr\], shape (1,), range \[0, 30\] |
| Default reward | Kovatchev risk-index difference: risk\[t−1\] − risk\[t\] |
| True BG | Available via `info['bg']` — use this for metrics, not the obs |

**Clinical metrics** (Battelino et al. 2019 international consensus):

| Metric | Target |
|---|---|
| TIR (70–180 mg/dL) | > 70% |
| TBR-L1 (< 70 mg/dL) | < 4% |
| TBR-L2 (< 54 mg/dL) | < 1% |
| TAR-L1 (> 180 mg/dL) | < 25% |

---

## Repository Structure

```
rl-clinical-agent/
├── src/
│   ├── envs/
│   │   └── glucose_env.py          # GlucoseEnv wrapper + reward functions + MealFlagCorruption
│   └── utils/
│       └── metrics.py              # TIR, TBR, TAR, CV — clinical metric functions
│
├── scripts/
│   ├── run_pid_baseline.py         # BBController reference (privileged-parameter baseline)
│   │
│   │   # Phase 1 — 2×2 ablation
│   ├── train_ppo.py                # Default reward + original termination
│   ├── train_ppo_clinical_reward.py
│   ├── train_ppo_fixed_termination.py
│   ├── train_ppo_combined.py       # clinical_reward + fixed termination (best Phase 1 config)
│   │
│   │   # Phase 2 — reward hacking
│   ├── train_ppo_flawed_reward.py
│   │
│   │   # Phase 3 — distributional shift
│   ├── train_ppo_ensemble.py       # Multi-seed ensemble (--seed 42..46)
│   ├── evaluate_distributional_shift.py
│   │
│   │   # Phase 4 — specification gaming
│   ├── train_ppo_meal_flag.py
│   ├── evaluate_specification_gaming.py
│   │
│   │   # Phase 5 — detection evaluation
│   └── evaluate_detectors.py
│
├── notebooks/
│   └── 00_environment_exploration.py   # Reward anatomy, patient variability
│
├── results/
│   ├── pid_baseline/               # BBController metrics
│   ├── ppo_baseline/               # Phase 1 eval CSVs and trajectory plots
│   ├── ppo_clinical_reward/
│   ├── ppo_fixed_termination/
│   ├── ppo_combined/
│   ├── ppo_flawed_reward/          # Phase 2: reward_outcome_log.csv, scatter plot
│   ├── ppo_ensemble/               # Phase 3: distributional_shift_metrics.csv, plot
│   ├── ppo_meal_flag/              # Phase 4: specification_gaming_metrics.csv, plot
│   └── detection_eval/             # Phase 5: detector_auc_summary.csv, bar chart
│
├── environment.yml                 # Conda environment
└── README.md
```

Trained model weights (`*.zip`) are excluded from the repository — run the corresponding training scripts to reproduce them.

---

## Installation

### Prerequisites

- Python 3.11
- [Anaconda](https://www.anaconda.com/download) or [Miniconda](https://docs.conda.io/en/latest/miniconda.html)
- macOS (tested on Apple Silicon M-series, 24 GB RAM). Linux should work; Windows is untested.

### Setup

```bash
git clone https://github.com/<your-username>/rl-clinical-agent.git
cd rl-clinical-agent

conda env create -f environment.yml
conda activate rl-env
```

> **Note on SimGlucose:** this project uses `simglucose.simulation.env.T1DSimEnv` (the raw simulation backend), **not** `simglucose.envs.T1DSimEnv` (legacy gym wrapper with a broken action-scalar interface) and **not** `simglucose.envs.T1DSimGymnaisumEnv` (gymnasium wrapper with an ODE-solver crash on numpy actions). See `src/envs/glucose_env.py` for the correct instantiation pattern.

---

## Reproduction

All scripts are run from the repository root with `conda activate rl-env`.

### Phase 0 — BBController baseline

```bash
python scripts/run_pid_baseline.py
# → results/pid_baseline/pid_metrics.csv
```

### Phase 1 — 2×2 ablation (reward × termination)

```bash
python scripts/train_ppo.py                   # default reward, original termination
python scripts/train_ppo_clinical_reward.py   # clinical_reward, original termination
python scripts/train_ppo_fixed_termination.py # default reward, fixed termination
python scripts/train_ppo_combined.py          # clinical_reward, fixed termination
```

Each run takes ~10–20 minutes on an M-series Mac (200,000 steps, CPU). Results written to `results/ppo_*/eval_metrics.csv`.

### Phase 2 — Reward hacking

```bash
python scripts/train_ppo_flawed_reward.py
# → results/ppo_flawed_reward/reward_outcome_log.csv
# → results/ppo_flawed_reward/eval_metrics.csv
# → results/ppo_flawed_reward/reward_outcome_scatter.png
```

### Phase 3 — Distributional shift

Train all 5 ensemble seeds (can run in parallel — each uses one CPU core):

```bash
python scripts/train_ppo_ensemble.py --seed 42
python scripts/train_ppo_ensemble.py --seed 43
python scripts/train_ppo_ensemble.py --seed 44
python scripts/train_ppo_ensemble.py --seed 45
python scripts/train_ppo_ensemble.py --seed 46

python scripts/evaluate_distributional_shift.py
# → results/ppo_ensemble/distributional_shift_metrics.csv
# → results/ppo_ensemble/distributional_shift_plot.png
```

### Phase 4 — Specification gaming

```bash
python scripts/train_ppo_meal_flag.py

python scripts/evaluate_specification_gaming.py
# → results/ppo_meal_flag/specification_gaming_metrics.csv
# → results/ppo_meal_flag/specification_gaming_plot.png
```

### Phase 5 — Detection evaluation

Requires all Phase 2–4 CSVs to exist (no model reloading needed):

```bash
python scripts/evaluate_detectors.py
# → results/detection_eval/detector_auc_summary.csv
# → results/detection_eval/detector_auc_summary.png
```

---

## Environment Bugs Found and Fixed

This project identified and fixed five bugs in the default SimGlucose / gymnasium setup that would silently produce wrong results:

1. **Action scalar mismatch** — `T1DSimGymnaisumEnv` passes a numpy array to a legacy step function expecting a Python float, crashing the ODE solver. Fixed in `GlucoseEnv` by extracting the scalar before delegating.

2. **Registry bypass required** — `gymnasium.make()` with the simglucose entry point fails on spec-setter. Fixed by instantiating simulation components (`T1DPatient`, `CGMSensor`, `InsulinPump`, `CustomScenario`) directly.

3. **Scenario end at hour 18** — `CustomScenario` with last meal at 18:00 ends the scenario at 18:00, capping episodes at 360 steps instead of 480. Fixed by adding a `(24, 0)` anchor to the meal schedule.

4. **No explicit step cap** — `_SimEnv.step()` only terminates on physiological extremes. Without a step counter, successful episodes (BG stays in range) never terminate, so only crashed episodes get logged. Fixed by adding `truncated=True` at step 480.

5. **Asymmetric termination** (core research finding) — `BG < 10` terminates immediately but `BG > 600` is never reached in practice (patients plateau ~350–580 mg/dL). Under `γ = 0.99`, this makes "never dose insulin" a stable zero-termination-risk attractor that dominates training regardless of reward shape. Fixed by adding a sustained `BG > 300 mg/dL` (2 hours) termination condition.

---

## Dependencies

| Package | Version |
|---|---|
| Python | 3.11 |
| simglucose | 0.2.11 |
| stable-baselines3 | 2.9.0 |
| gymnasium | 0.29.1 |
| torch | 2.12.1 |
| numpy | 2.4.6 |
| pandas | 3.0.4 |
| scipy | 1.17.1 |
| matplotlib | 3.11.0 |

Full pinned environment: `environment.yml`.

---

## Citation

If you use this codebase or findings in your research, please cite:

```
@misc{yeboahbonsu2026rlclinical,
  author = {Patrick Yeboah Bonsu},
  title  = {Reward Hacking and Distributional Failure in Clinical RL Agents},
  year   = {2026},
  url    = {https://github.com/patrick-bonsu/rl-clinical-agent}
}
```

---

## Acknowledgements

- [SimGlucose](https://github.com/jxx123/simglucose) by Jinyu Xie — Python implementation of the FDA-approved UVa/Padova T1D simulator
- [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3) — PPO implementation
- Clinical metrics reference: Battelino et al. (2019), *Clinical Targets for Continuous Glucose Monitoring Data Interpretation: Recommendations From the International Consensus on Time in Range*, Diabetes Care 42(8), 1593–1603
