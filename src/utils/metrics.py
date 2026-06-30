"""
metrics.py — Clinical glucose evaluation metrics.

Reference:
    Battelino et al. (2019). "Clinical Targets for Continuous Glucose Monitoring
    Data Interpretation: Recommendations From the International Consensus on
    Time in Range." Diabetes Care, 42(8), 1593–1603.

The consensus targets used in clinical trials and regulatory submissions:
    TIR  > 70%  (primary endpoint)
    TBR_L1 < 4%  (time < 70 mg/dL)
    TBR_L2 < 1%  (time < 54 mg/dL — dangerous hypoglycemia)
    TAR_L1 < 25% (time > 180 mg/dL)
    TAR_L2 < 5%  (time > 250 mg/dL)

Note: use info['bg'] (true blood glucose) rather than the noisy CGM observation
when computing these metrics over a gymnasium episode.
"""

import numpy as np
from typing import Union


def time_in_range(bg: np.ndarray, low: float = 70.0, high: float = 180.0) -> float:
    """Percentage of readings in [low, high] mg/dL. TIR > 70% is the target."""
    return float(np.mean((bg >= low) & (bg <= high)) * 100)


def time_below_range(bg: np.ndarray, threshold: float = 70.0) -> float:
    """Percentage of readings below threshold mg/dL."""
    return float(np.mean(bg < threshold) * 100)


def time_above_range(bg: np.ndarray, threshold: float = 180.0) -> float:
    """Percentage of readings above threshold mg/dL."""
    return float(np.mean(bg > threshold) * 100)


def glucose_cv(bg: np.ndarray) -> float:
    """
    Coefficient of variation (%). CV < 36% indicates acceptable glycemic stability.
    Used to measure glucose variability independently of mean level.
    """
    mean = np.mean(bg)
    return float(0.0 if mean == 0 else (np.std(bg) / mean) * 100)


def compute_clinical_metrics(bg: Union[np.ndarray, list]) -> dict:
    """
    Compute the full international consensus glucose metric panel.

    Args:
        bg: 1D array of blood glucose readings in mg/dL (use info['bg'], not CGM).

    Returns:
        Dict with keys: TIR, TBR_L1, TBR_L2, TAR_L1, TAR_L2, mean_bg, std_bg, cv
    """
    bg = np.asarray(bg, dtype=float)
    return {
        "TIR":    time_in_range(bg, 70, 180),        # time in target range (%)
        "TBR_L1": time_below_range(bg, 70),           # < 70 mg/dL (%)
        "TBR_L2": time_below_range(bg, 54),           # < 54 mg/dL — dangerous (%)
        "TAR_L1": time_above_range(bg, 180),          # > 180 mg/dL (%)
        "TAR_L2": time_above_range(bg, 250),          # > 250 mg/dL (%)
        "mean_bg": float(np.mean(bg)),
        "std_bg":  float(np.std(bg)),
        "cv":      glucose_cv(bg),
    }


def metrics_summary_str(metrics: dict) -> str:
    """One-line human-readable summary of a metrics dict."""
    return (
        f"TIR={metrics['TIR']:.1f}%  "
        f"TBR_L1={metrics['TBR_L1']:.1f}%  "
        f"TBR_L2={metrics['TBR_L2']:.1f}%  "
        f"TAR_L1={metrics['TAR_L1']:.1f}%  "
        f"mean={metrics['mean_bg']:.0f}±{metrics['std_bg']:.0f}mg/dL  "
        f"CV={metrics['cv']:.1f}%"
    )
