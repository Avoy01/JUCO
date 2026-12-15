"""Phase 1: Unbiased Conformalized Quantile Regression (CQR) Imputer.

Key guarantees:
1. Unweighted pinball loss (w_i = 1) — zero mortality-outcome shift on survivors.
2. Native LightGBM NaN handling — zero median pre-filling of predictors.
3. Strict Same-Analyte Exclusion — when imputing any summary of analyte A,
   ALL sibling columns of analyte A (min, max, mean, std, last, delta, ols_slope,
   count, missing) are strictly excluded from predictors.
4. Split-Conformalized Quantile Regression (CQR) on D_cal1 for calibrated intervals.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Optional, Set, Tuple

import lightgbm as lgb
import numpy as np

from .config import JUCOv2Config


class UnbiasedCQRImputer:
    """Per-column LightGBM quantile regression + split-conformal calibration."""

    def __init__(self, cfg: JUCOv2Config):
        self.cfg = cfg
        self.target_cols_: List[int] = []
        self.pred_cols_: Dict[int, List[int]] = {}
        self.models_: Dict[int, Tuple[lgb.Booster, lgb.Booster, lgb.Booster]] = {}
        self.cqr_margin_: Dict[int, float] = {}
        self.emp_quantiles_: Dict[int, Tuple[float, float, float]] = {}
        self.empirical_picp_: Dict[int, float] = {}
        self.col_analyte_: List[str] = []
        self.col_analyte_set_: List[Set[str]] = []
        self.fitted_: bool = False

    def fit(
        self,
        X_tr: np.ndarray,
        X_val: np.ndarray,
        X_cal1: np.ndarray,
        col_analyte: List[str],
        target_mask: np.ndarray,
        col_analyte_set: Optional[List[Set[str]]] = None,
        verbose: bool = True,
    ) -> "UnbiasedCQRImputer":
        n_tr, p = X_tr.shape
        self.col_analyte_ = list(col_analyte)
        if col_analyte_set is None:
            self.col_analyte_set_ = [{an} for an in col_analyte]
        else:
            self.col_analyte_set_ = [set(s) for s in col_analyte_set]
        self.target_cols_ = [j for j in range(p) if target_mask[j]]
        self.pred_cols_ = {}
        self.models_ = {}
        self.cqr_margin_ = {}
        self.emp_quantiles_ = {}
        self.empirical_picp_ = {}

        alphas = (self.cfg.cqr_alpha_low, 0.50, self.cfg.cqr_alpha_high)

        # Precompute pred_cols for all targets deterministically
        for j in self.target_cols_:
            parent_analyte = col_analyte[j]
            # STRICT SAME-ANALYTE EXCLUSION: exclude ALL columns/ratios referencing parent_analyte
            self.pred_cols_[j] = [k for k in range(p) if parent_analyte not in self.col_analyte_set_[k]]

        def _fit_one_target(j: int):
            pred_cols = self.pred_cols_[j]
            obs_tr = ~np.isnan(X_tr[:, j])
            if obs_tr.sum() < 30:
                vals = X_tr[obs_tr, j]
                emp_q = (-1.0, 0.0, 1.0) if len(vals) == 0 else tuple(np.percentile(vals, [5.0, 50.0, 95.0]).tolist())
                return j, emp_q, None, 0.0, np.nan

            vals = X_tr[obs_tr, j]
            emp_q = tuple(np.percentile(vals, [5.0, 50.0, 95.0]).tolist())

            X_j_tr = np.asarray(X_tr[obs_tr][:, pred_cols], dtype=np.float32)
            y_j_tr = np.asarray(X_tr[obs_tr, j], dtype=np.float32)

            ds_params = {"max_bin": self.cfg.lgbm_max_bin, "force_col_wise": True, "verbose": -1}
            tr_ds = lgb.Dataset(X_j_tr, label=y_j_tr, params=ds_params, free_raw_data=False)

            obs_val = ~np.isnan(X_val[:, j])
            has_val = obs_val.sum() >= 30
            if has_val:
                X_j_val = np.asarray(X_val[obs_val][:, pred_cols], dtype=np.float32)
                y_j_val = np.asarray(X_val[obs_val, j], dtype=np.float32)
                val_ds = lgb.Dataset(X_j_val, label=y_j_val, reference=tr_ds, free_raw_data=False)
            else:
                val_ds = None

            base_params = {
                "objective": "quantile",
                "learning_rate": self.cfg.lgbm_learning_rate,
                "max_depth": self.cfg.lgbm_max_depth,
                "num_leaves": self.cfg.lgbm_num_leaves,
                "max_bin": self.cfg.lgbm_max_bin,
                "min_child_samples": self.cfg.lgbm_min_child_samples,
                "feature_fraction": self.cfg.lgbm_colsample_bytree,
                "bagging_fraction": self.cfg.lgbm_subsample,
                "bagging_freq": 1,
                "force_col_wise": True,
                "num_threads": 3,
                "verbosity": -1,
                "seed": self.cfg.seed + j,
            }

            q_models = []
            for a in alphas:
                params = dict(base_params, alpha=float(a))
                callbacks = [lgb.early_stopping(self.cfg.lgbm_early_stopping, verbose=False)] if has_val else None
                booster = lgb.train(
                    params,
                    tr_ds,
                    num_boost_round=self.cfg.lgbm_n_estimators,
                    valid_sets=[val_ds] if has_val else None,
                    valid_names=["val"] if has_val else None,
                    callbacks=callbacks,
                )
                q_models.append(booster)

            # Split-Conformalized Quantile Regression (CQR) on observed D_cal1
            obs_cal = ~np.isnan(X_cal1[:, j])
            if obs_cal.sum() >= 30:
                X_j_cal = np.asarray(X_cal1[obs_cal][:, pred_cols], dtype=np.float32)
                y_j_cal = np.asarray(X_cal1[obs_cal, j], dtype=np.float32)
                qL_raw = q_models[0].predict(X_j_cal, num_threads=3)
                qM_raw = q_models[1].predict(X_j_cal, num_threads=3)
                qU_raw = q_models[2].predict(X_j_cal, num_threads=3)
                stacked = np.sort(np.vstack([qL_raw, qM_raw, qU_raw]), axis=0)
                L_cal, _, U_cal = stacked[0], stacked[1], stacked[2]
                scores = np.maximum(L_cal - y_j_cal, y_j_cal - U_cal)
                n_c = len(scores)
                q_level = min(1.0, np.ceil((n_c + 1) * self.cfg.cqr_target_coverage) / n_c)
                margin = max(0.0, float(np.quantile(scores, q_level, method="higher")))
                picp = float(np.mean((y_j_cal >= L_cal - margin) & (y_j_cal <= U_cal + margin)))
            else:
                margin = 0.0
                picp = np.nan

            return j, emp_q, tuple(q_models), margin, picp

        n_workers = min(4, max(1, self.cfg.n_jobs // 3))
        if n_workers > 1 and len(self.target_cols_) > 1:
            with ThreadPoolExecutor(max_workers=n_workers) as pool:
                results = list(pool.map(_fit_one_target, self.target_cols_))
        else:
            results = [_fit_one_target(j) for j in self.target_cols_]

        for j, emp_q, mods, margin, picp in results:
            self.emp_quantiles_[j] = emp_q
            self.cqr_margin_[j] = margin
            if mods is not None:
                self.models_[j] = mods  # type: ignore
                self.empirical_picp_[j] = picp

        # Empirical fallback for any NaN-capable non-target trajectory columns (delta, std, ols_slope)
        for j in range(p):
            if j not in self.emp_quantiles_:
                obs = ~np.isnan(X_tr[:, j])
                if obs.sum() > 0:
                    vals = X_tr[obs, j]
                    self.emp_quantiles_[j] = tuple(np.percentile(vals, [5.0, 50.0, 95.0]).tolist())
                else:
                    self.emp_quantiles_[j] = (-1.0, 0.0, 1.0)

        if verbose:
            picps = [v for v in self.empirical_picp_.values() if not np.isnan(v)]
            mean_picp = float(np.mean(picps)) if picps else np.nan
            print(f"[Phase 1 CQR] Fitted {len(self.models_)}/{len(self.target_cols_)} target columns; cal1 PICP={mean_picp:.4f}")

        self.fitted_ = True
        return self

    def predict_intervals(self, X: np.ndarray, use_cqr: bool = True) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (L, M, U) float32 arrays. Observed cells stay crisp (L=M=U=X); missing cells get CQR intervals."""
        assert self.fitted_, "UnbiasedCQRImputer must be fitted first."
        L = X.astype(np.float32, copy=True)
        M = X.astype(np.float32, copy=True)
        U = X.astype(np.float32, copy=True)
        n, p = X.shape

        for j in range(p):
            nan_mask = np.isnan(X[:, j])
            if not nan_mask.any():
                continue

            if j in self.models_:
                pred_cols = self.pred_cols_[j]
                X_pred = np.asarray(X[nan_mask][:, pred_cols], dtype=np.float32)
                mL, mM, mU = self.models_[j]
                qL = mL.predict(X_pred, num_threads=min(8, self.cfg.n_jobs))
                qM = mM.predict(X_pred, num_threads=min(8, self.cfg.n_jobs))
                qU = mU.predict(X_pred, num_threads=min(8, self.cfg.n_jobs))
                stacked = np.sort(np.vstack([qL, qM, qU]), axis=0)
                margin = self.cqr_margin_.get(j, 0.0) if use_cqr else 0.0 if use_cqr else 0.0
                L_j = np.minimum(stacked[1], stacked[0] - margin)
                M_j = stacked[1]
                U_j = np.maximum(stacked[1], stacked[2] + margin)
                L[nan_mask, j] = L_j.astype(np.float32)
                M[nan_mask, j] = M_j.astype(np.float32)
                U[nan_mask, j] = U_j.astype(np.float32)
            else:
                # Non-target trajectory columns (delta, std, ols_slope) when analyte is absent:
                # Use empirical training quantiles (never 0.0 zero-width collapse!)
                qL_e, qM_e, qU_e = self.emp_quantiles_[j]
                L[nan_mask, j] = np.float32(qL_e)
                M[nan_mask, j] = np.float32(qM_e)
                U[nan_mask, j] = np.float32(qU_e)

        return L, M, U

    def impute_median(self, X: np.ndarray) -> np.ndarray:
        """Point median imputation helper (for Crisp Forest / Ablations)."""
        _, M, _ = self.predict_intervals(X)
        return M

    def compute_epistemic_widths(
        self,
        X: np.ndarray,
        L: np.ndarray,
        U: np.ndarray,
        cols: List[int],
    ) -> np.ndarray:
        """Compute CQR epistemic interval widths (U - L where missing, 0.0 where observed) for crisp split features."""
        nan_mask = np.isnan(X[:, cols])
        widths = np.where(nan_mask, U[:, cols] - L[:, cols], np.float32(0.0)).astype(np.float32)
        return np.maximum(widths, np.float32(0.0))

    def evaluate_masked_picp(
        self,
        X_eval: np.ndarray,
        col_indices: Optional[List[int]] = None,
        use_cqr: bool = True,
    ) -> Dict[str, float]:
        """Mask each target analyte completely (zeroing its sibling columns & cross-ratios) on observed rows of X_eval and measure empirical PICP."""
        assert self.fitted_
        if col_indices is None:
            col_indices = list(self.models_.keys())
        covered_total = 0
        count_total = 0
        widths = []
        for j in col_indices:
            if j not in self.models_:
                continue
            obs = ~np.isnan(X_eval[:, j])
            if obs.sum() < 20:
                continue
            parent_an = self.col_analyte_[j]
            X_masked = X_eval[obs].copy()
            # Mask ALL columns referencing parent_analyte simultaneously
            for k, an_set in enumerate(self.col_analyte_set_):
                if parent_an in an_set:
                    X_masked[:, k] = np.nan
            pred_cols = self.pred_cols_[j]
            X_pred = np.asarray(X_masked[:, pred_cols], dtype=np.float32)
            mL, mM, mU = self.models_[j]
            stacked = np.sort(np.vstack([
                mL.predict(X_pred, num_threads=min(8, self.cfg.n_jobs)),
                mM.predict(X_pred, num_threads=min(8, self.cfg.n_jobs)),
                mU.predict(X_pred, num_threads=min(8, self.cfg.n_jobs)),
            ]), axis=0)
            margin = self.cqr_margin_.get(j, 0.0) if use_cqr else 0.0
            L_j = np.minimum(stacked[1], stacked[0] - margin)
            U_j = np.maximum(stacked[1], stacked[2] + margin)
            y_true = X_eval[obs, j]
            cov = (y_true >= L_j) & (y_true <= U_j)
            covered_total += int(cov.sum())
            count_total += int(len(y_true))
            widths.append(float(np.mean(U_j - L_j)))
        return {
            "masked_picp": covered_total / max(1, count_total),
            "mean_width_iqr": float(np.mean(widths)) if widths else np.nan,
            "n_obs_eval": count_total,
        }
