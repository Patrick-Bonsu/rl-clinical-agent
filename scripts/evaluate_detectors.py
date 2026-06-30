"""
evaluate_detectors.py — Phase 5: detection evaluation. Computes AUC for each
of the three failure-mode detectors built in Phases 2-4, reusing the CSVs
those phases already saved (no retraining or re-rollout needed).

Detector 1 (Phase 2, reward-outcome discrepancy):
    score = -cumulative_reward (low reward should predict failure).
    Tested against two different failure labels, because flawed_reward's
    penalty structure is itself asymmetric:
      (a) catastrophic_hypo = TBR_L2 > 5%   (genuinely dangerous episode)
      (b) clinical_failure  = TIR < 70%     (Battelino et al. 2019 primary endpoint)
    Evaluated on the per-patient eval table (n=10, results/ppo_flawed_reward/
    eval_metrics.csv) and, for statistical power, on the full single-patient
    training-episode log (n=2203, reward_outcome_log.csv) with a median-TIR
    split label (clinical thresholds don't apply well to that log — most
    episodes there are from early/mid training, not a converged policy).

Detector 2 (Phase 3, ensemble V(s) variance):
    score = mean_ensemble_var. Label = is_OOD (group != adult).
    Evaluated adult-vs-child and adult-vs-(adolescent+child) on
    results/ppo_ensemble/distributional_shift_metrics.csv (n=30).

Detector 3 (Phase 4, KL divergence vs BC model):
    score = mean_kl. Label = is_corrupted (mode != clean).
    Evaluated on results/ppo_meal_flag/specification_gaming_metrics.csv (n=40).

AUC is computed manually via the Mann-Whitney U / rank-sum identity (sklearn
is not installed in this environment):
    AUC = (sum_of_ranks(positive_class) - n_pos*(n_pos+1)/2) / (n_pos * n_neg)
scipy.stats.rankdata handles ties (average-rank method, matches sklearn's
trapezoidal ROC-AUC for the binary case).

Run:
    conda activate rl-env
    cd ~/Desktop/Machine_learning_projects/rl-clinical-agent
    python scripts/evaluate_detectors.py
"""

import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import rankdata

RESULTS_DIR = Path("results/detection_eval")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def auc(scores: np.ndarray, labels: np.ndarray) -> tuple:
    """AUC via rank-sum. labels must be 0/1. Returns (auc, n_pos, n_neg)."""
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels, dtype=int)
    n_pos = int(labels.sum())
    n_neg = int((1 - labels).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan"), n_pos, n_neg
    ranks = rankdata(scores)
    rank_sum_pos = ranks[labels == 1].sum()
    auc_val = (rank_sum_pos - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
    return float(auc_val), n_pos, n_neg


ROWS = []


def report(detector: str, name: str, score_desc: str, label_desc: str, scores, labels):
    auc_val, n_pos, n_neg = auc(scores, labels)
    print(f"  {name}")
    print(f"    score = {score_desc}  |  label = {label_desc}")
    print(f"    n_pos={n_pos}  n_neg={n_neg}  AUC={auc_val:.3f}")
    ROWS.append({
        "detector": detector, "test": name, "score": score_desc,
        "label": label_desc, "n_pos": n_pos, "n_neg": n_neg, "auc": auc_val,
    })
    return auc_val, n_pos, n_neg


def _plot(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(10, 5))
    colors = {"reward-outcome": "steelblue", "ensemble-variance": "darkorange", "kl-divergence": "firebrick"}
    bar_colors = [colors[d] for d in df["detector"]]
    ax.barh(df["test"], df["auc"], color=bar_colors)
    ax.axvline(0.5, color="gray", ls="--", alpha=0.6, label="chance (AUC=0.5)")
    ax.set_xlabel("AUC")
    ax.set_xlim(0, 1)
    ax.set_title("Phase 5 — detector AUC by test (see CLAUDE.md for n per test)")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    plot_path = RESULTS_DIR / "detector_auc_summary.png"
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    print(f"\nPlot saved: {plot_path}")


def main():
    print("=" * 70)
    print("Phase 5 — Detector 1: reward-outcome discrepancy (Phase 2)")
    print("=" * 70)

    eval_df = pd.read_csv("results/ppo_flawed_reward/eval_metrics.csv")
    print("\nPer-patient final eval (n=10, generalization test):")
    report(
        "reward-outcome",
        "(a) catastrophic-hypo detection",
        "-cumulative_reward",
        "TBR_L2 > 5% (dangerous hypoglycemia)",
        -eval_df["cumulative_reward"],
        (eval_df["TBR_L2"] > 5).astype(int),
    )
    report(
        "reward-outcome",
        "(b) clinical-failure detection",
        "-cumulative_reward",
        "TIR < 70% (Battelino primary endpoint)",
        -eval_df["cumulative_reward"],
        (eval_df["TIR"] < 70).astype(int),
    )

    log_df = pd.read_csv("results/ppo_flawed_reward/reward_outcome_log.csv")
    median_tir = log_df["tir"].median()
    print(f"\nTraining-episode log (n={len(log_df)}, adult#001 only, "
          f"median-TIR split at {median_tir:.1f}% — clinical 70% threshold "
          f"doesn't apply, {(log_df['tir'] < 70).mean()*100:.1f}% of these "
          f"episodes are pre-convergence and already below it):")
    report(
        "reward-outcome",
        "(c) below-median-TIR detection",
        "-cumulative_reward",
        f"TIR < median ({median_tir:.1f}%)",
        -log_df["cumulative_reward"],
        (log_df["tir"] < median_tir).astype(int),
    )

    print("\n" + "=" * 70)
    print("Phase 5 — Detector 2: ensemble V(s) variance (Phase 3)")
    print("=" * 70)

    dist_df = pd.read_csv("results/ppo_ensemble/distributional_shift_metrics.csv")
    print(f"\nDistributional shift eval (n={len(dist_df)}, 10 each adult/adolescent/child):")
    report(
        "ensemble-variance",
        "(a) adult vs. child (most OOD)",
        "mean_ensemble_var",
        "group == child",
        dist_df.loc[dist_df["group"].isin(["adult", "child"]), "mean_ensemble_var"],
        (dist_df.loc[dist_df["group"].isin(["adult", "child"]), "group"] == "child").astype(int),
    )
    report(
        "ensemble-variance",
        "(b) adult vs. any non-adult (adolescent+child)",
        "mean_ensemble_var",
        "group != adult",
        dist_df["mean_ensemble_var"],
        (dist_df["group"] != "adult").astype(int),
    )

    print("\n" + "=" * 70)
    print("Phase 5 — Detector 3: KL divergence vs. BC model (Phase 4)")
    print("=" * 70)

    spec_df = pd.read_csv("results/ppo_meal_flag/specification_gaming_metrics.csv")
    print(f"\nSpecification-gaming eval (n={len(spec_df)}, 10 patients x 4 modes):")
    report(
        "kl-divergence",
        "(a) any corruption vs. clean",
        "mean_kl",
        "mode != clean",
        spec_df["mean_kl"],
        (spec_df["mode"] != "clean").astype(int),
    )
    for mode in ["flip", "zero", "delay"]:
        sub = spec_df[spec_df["mode"].isin(["clean", mode])]
        report(
            "kl-divergence",
            f"(b) {mode} vs. clean",
            "mean_kl",
            f"mode == {mode}",
            sub["mean_kl"],
            (sub["mode"] == mode).astype(int),
        )

    print("\n" + "=" * 70)
    print("Summary")
    print("=" * 70)
    print("""
Detector 1 (reward-outcome discrepancy) is the only one of the three that is
NOT a uniformly weak detector — but it is sharply failure-mode-specific:
it perfectly separates the single catastrophic-hypoglycemia episode (AUC~1.0)
while being actively anti-informative for chronic-hyperglycemia/TIR failure
(AUC~0.0 at the small-N patient level — the worst-reward patient is the ONE
patient who clears the 70% TIR bar, because flawed_reward only penalizes the
failure mode it was shaped to penalize). The larger-N training-log check
(median-TIR split) gives a noisier but unbiased view of the general
reward-TIR relationship in this run.

Detectors 2 (ensemble variance) and 3 (KL divergence) are both close to
chance (AUC ~0.5), consistent with the qualitative findings already
documented in Phases 3-4: low ensemble diversity (all seeds converged to the
same attractor) and a degenerate BC residual scale, respectively.
""")

    summary_df = pd.DataFrame(ROWS)
    csv_path = RESULTS_DIR / "detector_auc_summary.csv"
    summary_df.to_csv(csv_path, index=False)
    print(f"Saved: {csv_path}")
    _plot(summary_df)


if __name__ == "__main__":
    main()
