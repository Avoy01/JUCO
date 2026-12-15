"""Test-time clinical missingness & panel-dropout stress generators (zero training corruption)."""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
import pandas as pd

from .config import CLINICAL_PANELS, HARMONIZED_LABS, HARMONIZED_VITALS, LAB_STATS, VITAL_STATS


def drop_clinical_panels(df: pd.DataFrame, panels: List[str]) -> Tuple[pd.DataFrame, np.ndarray]:
    """Drop all analytes in specified clinical panels at test time and set *_count = 0.

    Returns (df_corrupted, is_dropped_row_mask).
    """
    out = df.copy()
    for p in panels:
        analytes = CLINICAL_PANELS[p]
        for an in analytes:
            if an in HARMONIZED_VITALS:
                for st in VITAL_STATS:
                    col = f"{an}_{st}"
                    if col in out.columns:
                        out[col] = np.nan
            elif an in HARMONIZED_LABS:
                for st in LAB_STATS:
                    col = f"{an}_{st}"
                    if col in out.columns:
                        out[col] = 0.0 if st == "count" else np.nan
    return out, np.ones(len(out), dtype=bool)


def apply_partial_hospital_panel_shift(
    df: pd.DataFrame,
    candidate_panels: List[str] = ("ABG", "Liver", "Coagulation"),
    drop_prob: float = 0.50,
    seed: int = 42,
) -> Tuple[pd.DataFrame, np.ndarray]:
    """Simulate a hospital shift where `drop_prob` fraction of test patients lack 1-3 lab panels.

    Returns (df_shifted, is_panel_deprived_mask) for Panel-Dropout OOD Detection AUROC.
    """
    rng = np.random.RandomState(seed)
    out = df.copy()
    n = len(out)
    deprived = np.zeros(n, dtype=bool)

    for p in candidate_panels:
        mask_p = rng.rand(n) < drop_prob
        deprived |= mask_p
        for an in CLINICAL_PANELS[p]:
            for st in LAB_STATS:
                col = f"{an}_{st}"
                if col in out.columns:
                    vals = out[col].to_numpy(copy=True)
                    vals[mask_p] = 0.0 if st == "count" else np.nan
                    out[col] = vals
    return out, deprived


def apply_test_time_mnar_dropout(
    df_test: pd.DataFrame,
    df_train_ref: pd.DataFrame,
    rate: float,
    beta: float = -1.0,
    seed: int = 42,
) -> pd.DataFrame:
    """Apply robust IQR-clipped logistic MNAR dropout strictly at test time across labs & vitals
    (never masking age/gender), updating *_count = 0 consistently.
    """
    if rate <= 0.0:
        return df_test.copy()
    rng = np.random.RandomState(seed)
    out = df_test.copy()
    all_analytes = list(HARMONIZED_VITALS.keys()) + list(HARMONIZED_LABS.keys())

    for j, an in enumerate(all_analytes):
        ref_vals = df_train_ref[f"{an}_last"].dropna().to_numpy()
        if len(ref_vals) < 10:
            continue
        q05, q95 = np.percentile(ref_vals, [5.0, 95.0])
        span = max(float(q95 - q05), 1e-6)

        cur_last = out[f"{an}_last"].to_numpy()
        obs = ~np.isnan(cur_last)
        if obs.sum() == 0:
            continue
        norm_v = np.clip((cur_last[obs] - q05) / span, 0.0, 1.0)
        raw_p = 1.0 / (1.0 + np.exp(-(beta * norm_v)))
        raw_p = np.clip(raw_p * (rate / max(float(raw_p.mean()), 1e-6)), 0.0, 0.95)
        drop = rng.binomial(1, raw_p).astype(bool)
        drop_idx = np.where(obs)[0][drop]

        if len(drop_idx) == 0:
            continue
        if an in HARMONIZED_VITALS:
            for st in VITAL_STATS:
                col = f"{an}_{st}"
                if col in out.columns:
                    arr = out[col].to_numpy(copy=True)
                    arr[drop_idx] = np.nan
                    out[col] = arr
        else:
            for st in LAB_STATS:
                col = f"{an}_{st}"
                if col in out.columns:
                    arr = out[col].to_numpy(copy=True)
                    arr[drop_idx] = 0.0 if st == "count" else np.nan
                    out[col] = arr
    return out


def apply_generic_mcar_mask(X_sc: np.ndarray, mask_rate: float = 0.25, seed: int = 42) -> np.ndarray:
    """Generic feature-level MCAR masking on scaled calibration data (D_cal2) for Phase 4 tuning."""
    rng = np.random.RandomState(seed)
    X_m = X_sc.copy()
    # Only mask non-binary columns; callers pass mask of continuous cols if desired,
    # here mask any observed continuous feature randomly
    obs = ~np.isnan(X_m)
    drop = obs & (rng.rand(*X_m.shape) < mask_rate)
    X_m[drop] = np.nan
    return X_m
