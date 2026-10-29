"""ACC, macro-F1, confusion matrix and bootstrap 95% CIs (manual §8.1, §13.1).

Clips from the same trial are not independent, so the default bootstrap resamples
whole groups (trials). Clip-level resampling would give CIs that are too narrow.
"""
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score


def scores(y_true, y_pred) -> dict:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return {
        "acc": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", labels=[0, 1], zero_division=0)),
        "confusion": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),  # rows true T/D, cols pred T/D
        "n": int(len(y_true)),
    }


def bootstrap_ci(y_true, y_pred, groups=None, n_boot: int = 2000, seed: int = 0, alpha: float = 0.05) -> dict:
    """Percentile CI for acc and macro-F1. If groups is given, resample groups (cluster bootstrap)."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    rng = np.random.default_rng(seed)
    if groups is None:
        units = [np.array([i]) for i in range(len(y_true))]
    else:
        groups = np.asarray(groups)
        units = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    accs, f1s = [], []
    for _ in range(n_boot):
        idx = np.concatenate([units[i] for i in rng.integers(0, len(units), len(units))])
        accs.append(accuracy_score(y_true[idx], y_pred[idx]))
        f1s.append(f1_score(y_true[idx], y_pred[idx], average="macro", labels=[0, 1], zero_division=0))
    lo, hi = 100 * alpha / 2, 100 * (1 - alpha / 2)
    return {"acc_ci": [float(np.percentile(accs, lo)), float(np.percentile(accs, hi))],
            "macro_f1_ci": [float(np.percentile(f1s, lo)), float(np.percentile(f1s, hi))]}


def report(y_true, y_pred, groups=None, seed: int = 0) -> dict:
    return {**scores(y_true, y_pred), **bootstrap_ci(y_true, y_pred, groups, seed=seed)}
