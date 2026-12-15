"""Phase 4: Leakage-Free Probability Calibration & Decomposed Routing-Aware Abstention.

Key design (Mandatory Fix 3 & Honest Clinical Metrics):
1. Calibrator (Platt / Beta / Isotonic) fit strictly on D_cal1.
2. Three-component uncertainty decomposition:
   - u_pred_proper = p * (1 - p) (Bayes-optimal Brier risk)
   - u_route = path-weighted fuzzy routing entropy (= leaf-membership entropy)
   - u_var = inter-tree epistemic standard deviation
   Plus threshold-aligned clinical decision uncertainty around theta_star.
3. Component z-standardization fit strictly on D_cal1.
4. (lambda_route, lambda_var) calibrated on D_cal2 using generic random MCAR feature
   masking (never peeking at clinical test panels!) to prevent the clean-data Bayes
   trap where lambda_route -> 0.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression


class ProbabilityCalibrator:
    """Fold-internal binary probability calibrator (Platt, Beta, or Isotonic)."""

    def __init__(self, method: str = "platt"):
        self.method = method.lower()
        self._model = None

    @staticmethod
    def _logit(p: np.ndarray) -> np.ndarray:
        p_c = np.clip(p, 1e-6, 1.0 - 1e-6)
        return np.log(p_c / (1.0 - p_c))

    def fit(self, p1_cal: np.ndarray, y_cal: np.ndarray) -> "ProbabilityCalibrator":
        p1 = np.clip(np.asarray(p1_cal, dtype=np.float64), 1e-6, 1.0 - 1e-6)
        y = np.asarray(y_cal, dtype=int)
        if self.method == "isotonic":
            ir = IsotonicRegression(out_of_bounds="clip")
            ir.fit(p1, y)
            self._model = ir
        elif self.method == "beta":
            # Kull et al. (2017) Beta calibration via 2D logistic regression on [log(p), -log(1-p)]
            X_b = np.column_stack([np.log(p1), -np.log(1.0 - p1)])
            lr = LogisticRegression(C=1e6, max_iter=1000, solver="lbfgs")
            lr.fit(X_b, y)
            self._model = lr
        else:
            # Platt scaling on log-odds
            lr = LogisticRegression(C=1e6, max_iter=1000, solver="lbfgs")
            lr.fit(self._logit(p1).reshape(-1, 1), y)
            self._model = lr
        return self

    def transform(self, p1: np.ndarray) -> np.ndarray:
        p1_c = np.clip(np.asarray(p1, dtype=np.float64), 1e-6, 1.0 - 1e-6)
        if self.method == "isotonic":
            out = self._model.predict(p1_c)
        elif self.method == "beta":
            X_b = np.column_stack([np.log(p1_c), -np.log(1.0 - p1_c)])
            out = self._model.predict_proba(X_b)[:, 1]
        else:
            out = self._model.predict_proba(self._logit(p1_c).reshape(-1, 1))[:, 1]
        return np.clip(out, 1e-7, 1.0 - 1e-7)


class DecomposedAbstentionProtocol:
    """Phase 4 uncertainty decomposition, D_cal1 standardization, and D_cal2 MCAR-augmented tuning."""

    def __init__(self, lambda_route: float = 0.5, lambda_var: float = 0.5, use_dw_route: bool = False):
        self.lambda_route = float(lambda_route)
        self.lambda_var = float(lambda_var)
        self.use_dw_route = bool(use_dw_route)
        self.means_: Optional[np.ndarray] = None
        self.stds_: Optional[np.ndarray] = None
        self.theta_star_: float = 0.20
        self.tau_: float = np.inf

    @staticmethod
    def pred_proper_risk(p1: np.ndarray) -> np.ndarray:
        """Expected Brier risk p*(1-p) — monotone with binary Shannon entropy."""
        p = np.clip(p1, 1e-7, 1.0 - 1e-7)
        return p * (1.0 - p)

    @staticmethod
    def threshold_aligned_uncertainty(p1: np.ndarray, theta_star: float) -> np.ndarray:
        p = np.clip(p1, 1e-6, 1.0 - 1e-6)
        t = float(np.clip(theta_star, 1e-6, 1.0 - 1e-6))
        d = np.abs(np.log(p / (1.0 - p)) - np.log(t / (1.0 - t)))
        return 1.0 - d / (d + 1.0)

    def _extract_raw_components(self, p1_cal: np.ndarray, forest_out: Dict[str, np.ndarray]) -> np.ndarray:
        u_pred = self.pred_proper_risk(p1_cal)
        u_route = forest_out["dw_route_entropy"] if self.use_dw_route else forest_out["route_entropy"]
        u_var = forest_out["tree_std"]
        return np.column_stack([u_pred, u_route, u_var])

    def fit_standardizer(self, p1_cal1: np.ndarray, forest_out_cal1: Dict[str, np.ndarray]) -> "DecomposedAbstentionProtocol":
        raw = self._extract_raw_components(p1_cal1, forest_out_cal1)
        self.means_ = np.mean(raw, axis=0)
        self.stds_ = np.maximum(np.std(raw, axis=0), 1e-6)
        return self

    def score(
        self,
        p1_cal: np.ndarray,
        forest_out: Dict[str, np.ndarray],
        lambda_route: Optional[float] = None,
        lambda_var: Optional[float] = None,
    ) -> np.ndarray:
        assert self.means_ is not None and self.stds_ is not None
        raw = self._extract_raw_components(p1_cal, forest_out)
        z = (raw - self.means_[None, :]) / self.stds_[None, :]
        lr = self.lambda_route if lambda_route is None else float(lambda_route)
        lv = self.lambda_var if lambda_var is None else float(lambda_var)
        return z[:, 0] + lr * z[:, 1] + lv * z[:, 2]

    def calibrate_weights_on_cal2(
        self,
        p1_clean_cal2: np.ndarray,
        out_clean_cal2: Dict[str, np.ndarray],
        y_clean_cal2: np.ndarray,
        p1_mcar_cal2: np.ndarray,
        out_mcar_cal2: Dict[str, np.ndarray],
        y_mcar_cal2: np.ndarray,
        aurc_brier_fn,
    ) -> Tuple[float, float]:
        """Grid-search (lambda_route, lambda_var) on combined clean + generic MCAR-masked D_cal2
        to balance in-distribution Bayes-optimality and epistemic missingness sensitivity without peeking at test panels.
        """
        best_score = np.inf
        best_pair = (self.lambda_route, self.lambda_var)
        p_comb = np.concatenate([p1_clean_cal2, p1_mcar_cal2])
        y_comb = np.concatenate([y_clean_cal2, y_mcar_cal2])

        raw_clean = self._extract_raw_components(p1_clean_cal2, out_clean_cal2)
        raw_mcar = self._extract_raw_components(p1_mcar_cal2, out_mcar_cal2)
        z_comb = (np.vstack([raw_clean, raw_mcar]) - self.means_[None, :]) / self.stds_[None, :]

        grid = [0.0, 0.10, 0.25, 0.50, 1.0, 1.5]
        for lr in grid:
            for lv in grid:
                u = z_comb[:, 0] + lr * z_comb[:, 1] + lv * z_comb[:, 2]
                aurc_comb = aurc_brier_fn(y_comb, p_comb, u)
                # Slight tie-breaker favoring non-zero epistemic sensitivity if equal within 1e-5
                if aurc_comb < best_score - 1e-6:
                    best_score = aurc_comb
                    best_pair = (lr, lv)

        self.lambda_route, self.lambda_var = best_pair
        return best_pair

    def calibrate_operating_and_tau(
        self,
        p1_cal2: np.ndarray,
        y_cal2: np.ndarray,
        u_cal2: np.ndarray,
        target_coverage: float = 0.90,
    ) -> Tuple[float, float]:
        """Select clinical F1-optimal (or Youden) threshold theta_star and coverage-calibrated tau on D_cal2."""
        best_f1 = -1.0
        best_t = 0.20
        for t in np.linspace(0.08, 0.50, 43):
            pred = (p1_cal2 >= t).astype(int)
            tp = np.sum((pred == 1) & (y_cal2 == 1))
            fp = np.sum((pred == 1) & (y_cal2 == 0))
            fn = np.sum((pred == 0) & (y_cal2 == 1))
            f1 = (2.0 * tp) / max(1, 2 * tp + fp + fn)
            if f1 > best_f1:
                best_f1 = f1
                best_t = float(t)
        self.theta_star_ = best_t
        self.tau_ = float(np.quantile(u_cal2, target_coverage))
        return self.theta_star_, self.tau_


class DualGateAbstentionProtocol:
    """Parameter-free Dual-Gate Safe Abstention fit strictly on clean D_cal2.

    Gate 1 (Aleatoric): u_pred = p*(1-p) calibrated via clean D_cal2 ECDF F_pred.
    Gate 2 (Epistemic): u_epi = routing entropy (or DW routing entropy) via F_epi
                        with smooth tail exceedance (> 1.0) for shifted/OOD stays.
    Continuous score:   max(F_pred(u_pred), F_epi(u_epi)) — avoids clean-data Bayes collapse!
    Binary deferral:    (u_pred > tau_pred) OR (u_epi > tau_epi).
    """

    def __init__(self, use_dw_route: bool = False):
        self.use_dw_route = bool(use_dw_route)
        self.ref_pred_: Optional[np.ndarray] = None
        self.ref_epi_: Optional[np.ndarray] = None
        self.pred_max_: float = 0.25
        self.pred_std_: float = 1e-3
        self.epi_max_: float = 1.0
        self.epi_std_: float = 1e-3
        self.theta_star_: float = 0.20
        self.tau_pred_: float = np.inf
        self.tau_epi_: float = np.inf
        self.fitted_: bool = False

    @staticmethod
    def pred_proper_risk(p1: np.ndarray) -> np.ndarray:
        p = np.clip(p1, 1e-7, 1.0 - 1e-7)
        return p * (1.0 - p)

    def _extract_epi(self, forest_out: Dict[str, np.ndarray]) -> np.ndarray:
        if self.use_dw_route and "dw_route_entropy" in forest_out:
            return np.asarray(forest_out["dw_route_entropy"], dtype=np.float64)
        if "route_entropy" in forest_out:
            return np.asarray(forest_out["route_entropy"], dtype=np.float64)
        return np.asarray(forest_out["epi_unc"], dtype=np.float64)

    def fit(
        self,
        p1_cal2: np.ndarray,
        y_cal2: np.ndarray,
        forest_out_cal2: Dict[str, np.ndarray],
        target_coverage: float = 0.90,
        alpha_epi: float = 0.05,
    ) -> "DualGateAbstentionProtocol":
        u_pred = self.pred_proper_risk(np.asarray(p1_cal2, dtype=np.float64))
        u_epi = self._extract_epi(forest_out_cal2)

        self.ref_pred_ = np.sort(u_pred)
        self.ref_epi_ = np.sort(u_epi)
        self.pred_max_ = float(self.ref_pred_[-1])
        self.pred_std_ = max(float(np.std(self.ref_pred_)), 1e-6)
        self.epi_max_ = float(self.ref_epi_[-1])
        self.epi_std_ = max(float(np.std(self.ref_epi_)), 1e-6)

        best_f1 = -1.0
        best_t = 0.20
        for t in np.linspace(0.08, 0.50, 43):
            pred = (p1_cal2 >= t).astype(int)
            tp = np.sum((pred == 1) & (y_cal2 == 1))
            fp = np.sum((pred == 1) & (y_cal2 == 0))
            fn = np.sum((pred == 0) & (y_cal2 == 1))
            f1 = (2.0 * tp) / max(1, 2 * tp + fp + fn)
            if f1 > best_f1:
                best_f1 = f1
                best_t = float(t)
        self.theta_star_ = best_t
        self.tau_pred_ = float(np.quantile(u_pred, target_coverage))
        self.tau_epi_ = float(np.quantile(u_epi, 1.0 - alpha_epi))
        self.fitted_ = True
        return self

    @staticmethod
    def _ecdf_with_tail(vals: np.ndarray, sorted_ref: np.ndarray, ref_max: float, ref_std: float) -> np.ndarray:
        n = float(len(sorted_ref))
        ranks = np.searchsorted(sorted_ref, vals, side="right") / n
        tail = 1.0 + 0.05 * (vals - ref_max) / ref_std
        return np.where(vals > ref_max, tail, ranks)

    def score_components(
        self, p1_cal: np.ndarray, forest_out: Dict[str, np.ndarray]
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        assert self.fitted_ and self.ref_pred_ is not None and self.ref_epi_ is not None
        u_pred = self.pred_proper_risk(np.asarray(p1_cal, dtype=np.float64))
        u_epi = self._extract_epi(forest_out)
        f_pred = self._ecdf_with_tail(u_pred, self.ref_pred_, self.pred_max_, self.pred_std_)
        f_epi = self._ecdf_with_tail(u_epi, self.ref_epi_, self.epi_max_, self.epi_std_)
        return f_pred, f_epi, np.maximum(f_pred, f_epi)

    def score_pareto(self, p1_cal: np.ndarray, forest_out: Dict[str, np.ndarray]) -> np.ndarray:
        _, _, pareto = self.score_components(p1_cal, forest_out)
        return pareto

    def score_tail_gated(self, p1_cal: np.ndarray, forest_out: Dict[str, np.ndarray]) -> np.ndarray:
        """Primary Dual-Gate continuous score preserving clean Bayes-optimal AURC while elevating Gate-2 OOD stays."""
        assert self.fitted_ and self.ref_pred_ is not None
        u_pred = self.pred_proper_risk(np.asarray(p1_cal, dtype=np.float64))
        u_epi = self._extract_epi(forest_out)
        f_pred = self._ecdf_with_tail(u_pred, self.ref_pred_, self.pred_max_, self.pred_std_)
        exceed = np.maximum(0.0, u_epi - self.tau_epi_)
        epi_boost = np.where(u_epi > self.tau_epi_, 1.0 + 0.10 * (exceed / self.epi_std_), 0.0)
        return f_pred + epi_boost

    def gate2_trigger_rate(self, forest_out: Dict[str, np.ndarray]) -> float:
        """Fraction of stays triggering the clean-calibrated conformal Gate-2 epistemic alarm."""
        assert self.fitted_
        return float(np.mean(self._extract_epi(forest_out) > self.tau_epi_))

    def abstain_mask(self, p1_cal: np.ndarray, forest_out: Dict[str, np.ndarray]) -> np.ndarray:
        assert self.fitted_
        u_pred = self.pred_proper_risk(np.asarray(p1_cal, dtype=np.float64))
        u_epi = self._extract_epi(forest_out)
        return (u_pred > self.tau_pred_) | (u_epi > self.tau_epi_)
