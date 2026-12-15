"""Leakage-free patient-level splitting and fold-internal feature engineering/scaling."""

from __future__ import annotations

from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedShuffleSplit

from .config import (
    ASYMMETRIC_MIN_ANALYTES,
    CLINICAL_PANELS,
    CROSS_RATIO_DEFS,
    HARMONIZED_LABS,
    HARMONIZED_VITALS,
    LAB_IMPUTE_STATS,
    VITAL_IMPUTE_STATS,
)
from .etl import get_trackB_feature_columns


def make_outer_folds(
    y: np.ndarray,
    groups: np.ndarray,
    n_splits: int = 5,
    seed: int = 42,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Patient-level StratifiedGroupKFold."""
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    X_dummy = np.zeros((len(y), 1), dtype=np.float32)
    return list(sgkf.split(X_dummy, y, groups=groups))


def four_way_inner_split(
    y_train: np.ndarray,
    groups_train: np.ndarray,
    ratios: Tuple[float, float, float, float] = (0.60, 0.15, 0.15, 0.10),
    seed: int = 42,
) -> Dict[str, np.ndarray]:
    """Split outer-train stays into patient-disjoint (tr, val, cal1, cal2) index arrays."""
    assert abs(sum(ratios) - 1.0) < 1e-6, f"Ratios must sum to 1, got {ratios}"
    r_tr, r_val, r_cal1, r_cal2 = ratios

    df_grp = pd.DataFrame({"g": groups_train, "y": y_train}).groupby("g", sort=False)["y"].max()
    uniq_g = df_grp.index.to_numpy()
    uniq_y = df_grp.to_numpy()

    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=(r_val + r_cal1 + r_cal2), random_state=seed)
    tr_pos, rest_pos = next(sss1.split(uniq_g, uniq_y))

    rest_g, rest_y = uniq_g[rest_pos], uniq_y[rest_pos]
    val_frac_of_rest = r_val / (r_val + r_cal1 + r_cal2)
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=(1.0 - val_frac_of_rest), random_state=seed + 1)
    val_rel, cal_rel = next(sss2.split(rest_g, rest_y))

    cal_g, cal_y = rest_g[cal_rel], rest_y[cal_rel]
    cal1_frac_of_cal = r_cal1 / (r_cal1 + r_cal2)
    sss3 = StratifiedShuffleSplit(n_splits=1, test_size=(1.0 - cal1_frac_of_cal), random_state=seed + 2)
    cal1_rel, cal2_rel = next(sss3.split(cal_g, cal_y))

    tr_set = set(uniq_g[tr_pos])
    val_set = set(rest_g[val_rel])
    cal1_set = set(cal_g[cal1_rel])
    cal2_set = set(cal_g[cal2_rel])

    assert len(tr_set & val_set) == 0
    assert len(tr_set & cal1_set) == 0
    assert len(tr_set & cal2_set) == 0
    assert len(val_set & cal1_set) == 0
    assert len(val_set & cal2_set) == 0
    assert len(cal1_set & cal2_set) == 0

    g_series = pd.Series(groups_train)
    return {
        "tr": np.where(g_series.isin(tr_set).to_numpy())[0],
        "val": np.where(g_series.isin(val_set).to_numpy())[0],
        "cal1": np.where(g_series.isin(cal1_set).to_numpy())[0],
        "cal2": np.where(g_series.isin(cal2_set).to_numpy())[0],
    }


def _infer_analyte_and_panel(col_name: str) -> Tuple[str, str]:
    if col_name in ("age", "gender"):
        return col_name, "Demographics"
    if col_name in CROSS_RATIO_DEFS:
        return col_name, "CrossRatios"
    if col_name.startswith("panel_") or col_name == "overall_lab_miss_rate":
        return "__meta_miss__", "MissingnessMeta"
    if col_name.endswith("_missing"):
        base = col_name[: -len("_missing")]
        panel = HARMONIZED_VITALS.get(base, HARMONIZED_LABS.get(base, {})).get("panel", "Unknown")
        return base, panel
    for analyte in list(HARMONIZED_VITALS.keys()) + list(HARMONIZED_LABS.keys()):
        if col_name.startswith(analyte + "_"):
            panel = HARMONIZED_VITALS.get(analyte, HARMONIZED_LABS.get(analyte))["panel"]
            return analyte, panel
    return col_name, "Unknown"


def _infer_analyte_set(col_name: str) -> Set[str]:
    if col_name in CROSS_RATIO_DEFS:
        return set(CROSS_RATIO_DEFS[col_name])
    an, _ = _infer_analyte_and_panel(col_name)
    return {an}


class FoldFeatureBuilder:
    """Fold-internal feature constructor: cross-ratios, missingness indicators, panel rates, and NaN-aware RobustIQR scaling."""

    def __init__(self, min_indicator_miss_rate: float = 0.005, include_mnar_indicators: bool = True):
        self.min_indicator_miss_rate = min_indicator_miss_rate
        self.include_mnar_indicators = include_mnar_indicators
        self.base_cols: List[str] = get_trackB_feature_columns()
        self.indicator_analytes_: List[str] = []
        self.col_names_: List[str] = []
        self.col_analyte_: List[str] = []
        self.col_analyte_set_: List[Set[str]] = []
        self.col_panel_: List[str] = []
        self.last_col_indices_: List[int] = []
        self.is_binary_: np.ndarray = np.array([], dtype=bool)
        self.is_continuous_scaled_: np.ndarray = np.array([], dtype=bool)
        self.impute_target_mask_: np.ndarray = np.array([], dtype=bool)
        self.medians_: np.ndarray = np.array([], dtype=np.float32)
        self.scales_: np.ndarray = np.array([], dtype=np.float32)
        self.fitted_: bool = False

    def fit(self, df_tr: pd.DataFrame) -> "FoldFeatureBuilder":
        # Identify analytes with missingness > threshold STRICTLY on D_tr
        all_analytes = list(HARMONIZED_VITALS.keys()) + list(HARMONIZED_LABS.keys())
        self.indicator_analytes_ = []
        if self.include_mnar_indicators:
            for a in all_analytes:
                miss_rate = float(df_tr[f"{a}_last"].isna().mean())
                if miss_rate > self.min_indicator_miss_rate:
                    self.indicator_analytes_.append(a)

        X_raw, col_names = self._assemble_raw_matrix(df_tr)
        self.col_names_ = col_names
        self.col_analyte_ = []
        self.col_analyte_set_ = []
        self.col_panel_ = []
        self.last_col_indices_ = []
        is_binary = []
        is_scaled = []
        is_imp_target = []

        imp_target_set = set()
        for v in HARMONIZED_VITALS:
            for st in VITAL_IMPUTE_STATS:
                imp_target_set.add(f"{v}_{st}")
        for lab in HARMONIZED_LABS:
            for st in LAB_IMPUTE_STATS:
                imp_target_set.add(f"{lab}_{st}")
        for an in ASYMMETRIC_MIN_ANALYTES:
            imp_target_set.add(f"{an}_min")

        for idx_c, c in enumerate(col_names):
            an, pan = _infer_analyte_and_panel(c)
            self.col_analyte_.append(an)
            self.col_analyte_set_.append(_infer_analyte_set(c))
            self.col_panel_.append(pan)
            if c.endswith("_last"):
                self.last_col_indices_.append(idx_c)
            binary = (c == "gender") or c.endswith("_missing")
            meta_rate = c.startswith("panel_") or c == "overall_lab_miss_rate"
            is_binary.append(binary)
            is_scaled.append((not binary) and (not meta_rate))
            # Canonical summaries (~65 targets)
            is_imp_target.append(c in imp_target_set)

        self.is_binary_ = np.array(is_binary, dtype=bool)
        self.is_continuous_scaled_ = np.array(is_scaled, dtype=bool)
        self.impute_target_mask_ = np.array(is_imp_target, dtype=bool)

        p = X_raw.shape[1]
        self.medians_ = np.zeros(p, dtype=np.float32)
        self.scales_ = np.ones(p, dtype=np.float32)

        for j in range(p):
            if not self.is_continuous_scaled_[j]:
                continue
            obs = X_raw[:, j]
            obs = obs[~np.isnan(obs)]
            if len(obs) == 0:
                self.medians_[j] = 0.0
                self.scales_[j] = 1.0
                continue
            med = float(np.median(obs))
            q25, q75 = np.percentile(obs, [25.0, 75.0])
            iqr_sc = float(q75 - q25) / 1.34898
            sd = float(np.std(obs))
            scale = iqr_sc if iqr_sc > 1e-6 else (sd if sd > 1e-6 else 1.0)
            self.medians_[j] = np.float32(med)
            self.scales_[j] = np.float32(scale)

        self.fitted_ = True
        return self

    def _assemble_raw_matrix(self, df: pd.DataFrame) -> Tuple[np.ndarray, List[str]]:
        parts = [df[self.base_cols].to_numpy(dtype=np.float32)]
        names = list(self.base_cols)

        # Fair physiological cross-ratios passed identically to JUCO and ALL baselines
        hr = df["heart_rate_last"].to_numpy(dtype=np.float32)
        sbp = df["sbp_last"].to_numpy(dtype=np.float32)
        dbp = df["dbp_last"].to_numpy(dtype=np.float32)
        bun = df["bun_last"].to_numpy(dtype=np.float32)
        cr = df["creatinine_last"].to_numpy(dtype=np.float32)
        ast = df["ast_last"].to_numpy(dtype=np.float32)
        alt = df["alt_last"].to_numpy(dtype=np.float32)
        spo2 = df["spo2_last"].to_numpy(dtype=np.float32)
        rr = df["resp_rate_last"].to_numpy(dtype=np.float32)
        with np.errstate(divide="ignore", invalid="ignore"):
            shock_index = np.clip(hr / np.clip(sbp, 20.0, 350.0), 0.05, 6.0)
            pulse_pressure = np.clip(sbp - dbp, -50.0, 200.0)
            bun_cr_ratio = np.clip(bun / np.clip(cr, 0.1, 30.0), 0.5, 250.0)
            ast_alt_ratio = np.clip(ast / np.clip(alt, 1.0, 10000.0), 0.02, 50.0)
            spo2_rr_ratio = np.clip(spo2 / np.clip(rr, 2.0, 80.0), 0.2, 50.0)
        ratios_mat = np.column_stack([
            shock_index, pulse_pressure, bun_cr_ratio, ast_alt_ratio, spo2_rr_ratio
        ]).astype(np.float32)
        parts.append(ratios_mat)
        names.extend(["shock_index", "pulse_pressure", "bun_cr_ratio", "ast_alt_ratio", "spo2_rr_ratio"])

        if self.include_mnar_indicators:
            if self.indicator_analytes_:
                miss_ind = np.column_stack([
                    df[f"{a}_last"].isna().to_numpy(dtype=np.float32)
                    for a in self.indicator_analytes_
                ])
                parts.append(miss_ind)
                names.extend([f"{a}_missing" for a in self.indicator_analytes_])

            panel_rates = []
            for p_name, analytes in CLINICAL_PANELS.items():
                mat = np.column_stack([df[f"{a}_last"].isna().to_numpy(dtype=np.float32) for a in analytes])
                panel_rates.append(mat.mean(axis=1))
                names.append(f"panel_{p_name}_miss_rate")
            all_labs = [a for a in HARMONIZED_LABS]
            lab_mat = np.column_stack([df[f"{a}_last"].isna().to_numpy(dtype=np.float32) for a in all_labs])
            panel_rates.append(lab_mat.mean(axis=1))
            names.append("overall_lab_miss_rate")
            parts.append(np.column_stack(panel_rates).astype(np.float32))

        X = np.hstack(parts).astype(np.float32)
        return X, names

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        assert self.fitted_, "FoldFeatureBuilder must be fit on D_tr before transform."
        X_raw, _ = self._assemble_raw_matrix(df)
        X_out = X_raw.copy()
        idx = np.where(self.is_continuous_scaled_)[0]
        X_out[:, idx] = (X_raw[:, idx] - self.medians_[None, idx]) / self.scales_[None, idx]
        return X_out.astype(np.float32)
