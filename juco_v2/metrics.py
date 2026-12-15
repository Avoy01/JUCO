"""Honest clinical evaluation metrics, selective prediction AURCs, calibration diagnostics,
fast O(N log N) Sun-Xu DeLong test, and patient-clustered paired bootstrap.
"""

from __future__ import annotations

from typing import Callable, Dict, Tuple

import numpy as np
from scipy.stats import norm, rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score


def binary_ece_uniform(y_true: np.ndarray, p1: np.ndarray, n_bins: int = 15) -> float:
    """Positive-class Expected Calibration Error with equal-width bins over [0, 1]."""
    p = np.clip(np.asarray(p1, dtype=np.float64), 0.0, 1.0)
    y = np.asarray(y_true, dtype=np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y)
    for i in range(n_bins):
        if i == 0:
            m = (p >= edges[i]) & (p <= edges[i + 1])
        else:
            m = (p > edges[i]) & (p <= edges[i + 1])
        cnt = int(m.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(y[m].mean()) - float(p[m].mean()))
    return float(ece)


def binary_ece_adaptive(y_true: np.ndarray, p1: np.ndarray, n_bins: int = 15) -> float:
    """Equal-mass (quantile-binned) positive-class Adaptive Calibration Error (ACE)."""
    p = np.clip(np.asarray(p1, dtype=np.float64), 0.0, 1.0)
    y = np.asarray(y_true, dtype=np.float64)
    order = np.argsort(p, kind="mergesort")
    p_s = p[order]
    y_s = y[order]
    bins_p = np.array_split(p_s, n_bins)
    bins_y = np.array_split(y_s, n_bins)
    ece = 0.0
    n = len(y)
    for bp, by in zip(bins_p, bins_y):
        if len(bp) > 0:
            ece += (len(bp) / n) * abs(float(by.mean()) - float(bp.mean()))
    return float(ece)


def top_label_ece(y_true: np.ndarray, p1: np.ndarray, n_bins: int = 15) -> float:
    """Top-label ECE (retained only for legacy Track A comparability)."""
    p = np.clip(np.asarray(p1, dtype=np.float64), 0.0, 1.0)
    proba = np.column_stack([1.0 - p, p])
    conf = np.max(proba, axis=1)
    pred = np.argmax(proba, axis=1)
    acc = (pred == y_true).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        m = (conf > edges[i]) & (conf <= edges[i + 1])
        cnt = int(m.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(acc[m].mean()) - float(conf[m].mean()))
    return float(ece)


def calibration_intercept_slope(y_true: np.ndarray, p1: np.ndarray) -> Tuple[float, float]:
    """Logistic calibration intercept and slope."""
    p = np.clip(np.asarray(p1, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    logit_p = np.log(p / (1.0 - p))
    lr = LogisticRegression(C=1e9, max_iter=1000, solver="lbfgs")
    lr.fit(logit_p.reshape(-1, 1), y_true)
    return float(lr.intercept_[0]), float(lr.coef_[0, 0])


def selective_brier_aurc(y_true: np.ndarray, p1: np.ndarray, uncertainty: np.ndarray) -> float:
    """Area Under the Risk-Coverage Curve using proper Brier risk (p1 - y)^2 ranked by increasing uncertainty."""
    order = np.argsort(uncertainty, kind="mergesort")
    losses = ((p1[order] - y_true[order]) ** 2).astype(np.float64)
    n = len(losses)
    cov = np.arange(1, n + 1) / n
    risk = np.cumsum(losses) / np.arange(1, n + 1)
    return float(np.trapezoid(risk, cov))


def selective_nll_aurc(y_true: np.ndarray, p1: np.ndarray, uncertainty: np.ndarray) -> float:
    """Area Under the Risk-Coverage Curve using proper Log-Loss (NLL) ranked by increasing uncertainty."""
    p = np.clip(np.asarray(p1, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    order = np.argsort(uncertainty, kind="mergesort")
    y_s = y_true[order]
    p_s = p[order]
    losses = -(y_s * np.log(p_s) + (1.0 - y_s) * np.log(1.0 - p_s))
    n = len(losses)
    cov = np.arange(1, n + 1) / n
    risk = np.cumsum(losses) / np.arange(1, n + 1)
    return float(np.trapezoid(risk, cov))


def selective_auroc_at_coverage(
    y_true: np.ndarray,
    p1: np.ndarray,
    uncertainty: np.ndarray,
    coverage: float = 0.90,
) -> float:
    """AUROC among the most confident `coverage` fraction of patients."""
    order = np.argsort(uncertainty, kind="mergesort")
    k = max(10, int(round(coverage * len(y_true))))
    idx = order[:k]
    if len(np.unique(y_true[idx])) < 2:
        return np.nan
    return float(roc_auc_score(y_true[idx], p1[idx]))


def selective_cost_aurc(
    y_true: np.ndarray,
    p1: np.ndarray,
    uncertainty: np.ndarray,
    theta_star: float,
) -> float:
    """Decision-theoretic cost-weighted error AURC at threshold theta_star (FN cost = 1-theta*, FP cost = theta*)."""
    order = np.argsort(uncertainty, kind="mergesort")
    y_s = y_true[order]
    pred_s = (p1[order] >= theta_star).astype(int)
    fn_cost = 1.0 - theta_star
    fp_cost = theta_star
    losses = np.where((pred_s == 0) & (y_s == 1), fn_cost, np.where((pred_s == 1) & (y_s == 0), fp_cost, 0.0))
    n = len(losses)
    cov = np.arange(1, n + 1) / n
    risk = np.cumsum(losses) / np.arange(1, n + 1)
    return float(np.trapezoid(risk, cov))


def evaluate_all_metrics(
    y_true: np.ndarray,
    p1: np.ndarray,
    uncertainty: np.ndarray,
    theta_star: float = 0.20,
) -> Dict[str, float]:
    """Compute complete honest discrimination, calibration, and selective prediction metrics."""
    p = np.clip(np.asarray(p1, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    y = np.asarray(y_true, dtype=int)
    intercept, slope = calibration_intercept_slope(y, p)
    return {
        "AUROC": float(roc_auc_score(y, p)),
        "AUPRC": float(average_precision_score(y, p)),
        "Brier": float(brier_score_loss(y, p)),
        "NLL": float(log_loss(y, p)),
        "ECE_unif": binary_ece_uniform(y, p, n_bins=15),
        "ECE_adapt": binary_ece_adaptive(y, p, n_bins=15),
        "Cal_Intercept": intercept,
        "Cal_Slope": slope,
        "AURC_Brier": selective_brier_aurc(y, p, uncertainty),
        "AURC_NLL": selective_nll_aurc(y, p, uncertainty),
        "AURC_Cost": selective_cost_aurc(y, p, uncertainty, theta_star),
        "Sel_AUROC@90": selective_auroc_at_coverage(y, p, uncertainty, 0.90),
        "Sel_AUROC@80": selective_auroc_at_coverage(y, p, uncertainty, 0.80),
        "Sel_AUROC@70": selective_auroc_at_coverage(y, p, uncertainty, 0.70),
    }


def fast_delong_test(y_true: np.ndarray, score_a: np.ndarray, score_b: np.ndarray) -> Tuple[float, float, float, float]:
    """O(N log N) Sun & Xu (2014) fast DeLong test for two correlated AUROCs.

    Returns (auc_a, auc_b, z_stat, p_value).
    """
    y = np.asarray(y_true, dtype=int)
    pos = y == 1
    m = int(pos.sum())
    n = int((~pos).sum())
    if m < 2 or n < 2:
        return 0.5, 0.5, 0.0, 1.0

    aucs = []
    v10_list = []
    v01_list = []
    for s in (np.asarray(score_a, dtype=np.float64), np.asarray(score_b, dtype=np.float64)):
        tx = rankdata(s[pos], method="average")
        ty = rankdata(s[~pos], method="average")
        tz = rankdata(s, method="average")
        auc = (tz[pos].sum() - m * (m + 1) / 2.0) / (m * n)
        v10 = (tz[pos] - tx) / n
        v01 = 1.0 - (tz[~pos] - ty) / m
        aucs.append(float(auc))
        v10_list.append(v10)
        v01_list.append(v01)

    v10 = np.vstack(v10_list)
    v01 = np.vstack(v01_list)
    s10 = np.cov(v10)
    s01 = np.cov(v01)
    S = s10 / m + s01 / n
    diff = aucs[0] - aucs[1]
    var = float(S[0, 0] + S[1, 1] - 2.0 * S[0, 1])
    if var <= 1e-15:
        return aucs[0], aucs[1], 0.0, 1.0
    z = diff / np.sqrt(var)
    p = float(2.0 * (1.0 - norm.cdf(abs(z))))
    return aucs[0], aucs[1], float(z), p


def patient_clustered_bootstrap(
    y_true: np.ndarray,
    groups: np.ndarray,
    score_a: np.ndarray,
    score_b: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    n_boot: int = 500,
    seed: int = 42,
) -> Dict[str, float]:
    """Patient-clustered paired bootstrap for delta = metric(A) - metric(B)."""
    rng = np.random.RandomState(seed)
    uniq_g, inv = np.unique(groups, return_inverse=True)
    # Pre-index rows per patient for O(n) resampling
    order = np.argsort(inv)
    sorted_inv = inv[order]
    splits = np.flatnonzero(np.diff(sorted_inv)) + 1
    patient_rows = np.split(order, splits)
    n_pat = len(patient_rows)

    deltas = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        chosen = rng.randint(0, n_pat, size=n_pat)
        idx = np.concatenate([patient_rows[c] for c in chosen])
        deltas[b] = metric_fn(y_true[idx], score_a[idx]) - metric_fn(y_true[idx], score_b[idx])

    lo, hi = np.percentile(deltas, [2.5, 97.5])
    p_two = 2.0 * min(float(np.mean(deltas <= 0.0)), float(np.mean(deltas >= 0.0)))
    return {
        "delta_mean": float(np.mean(deltas)),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "p_value": min(1.0, p_two),
    }
