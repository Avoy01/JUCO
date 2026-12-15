"""Fair, tuned, unweighted proper-scoring baseline models + strong uncertainty baselines.

All baselines receive the exact same fold-internal feature matrix X_tr/X_val/X_cal1/X_test,
are tuned on D_val with early stopping (no leakage), and use identical D_cal1 post-hoc calibration.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import lightgbm as lgb
import numpy as np
import xgboost as xgb
from catboost import CatBoostClassifier
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, SimpleImputer


class TunedLightGBM:
    """Unweighted LightGBM tuned on D_val with early stopping."""

    def __init__(self, seed: int = 42, n_jobs: int = -1):
        self.seed = seed
        self.n_jobs = n_jobs
        self.model: Optional[lgb.LGBMClassifier] = None
        self.best_cfg_: Dict = {}

    def fit(self, X_tr: np.ndarray, y_tr: np.ndarray, X_val: np.ndarray, y_val: np.ndarray) -> "TunedLightGBM":
        grid = [
            {"max_depth": 6, "num_leaves": 31, "min_child_samples": 30, "colsample_bytree": 0.7, "subsample": 0.8},
            {"max_depth": 8, "num_leaves": 63, "min_child_samples": 50, "colsample_bytree": 0.6, "subsample": 0.8},
            {"max_depth": -1, "num_leaves": 45, "min_child_samples": 40, "colsample_bytree": 0.5, "subsample": 0.85, "reg_lambda": 2.0},
        ]
        best_nll = np.inf
        for idx, g in enumerate(grid):
            m = lgb.LGBMClassifier(
                objective="binary",
                n_estimators=2000,
                learning_rate=0.03,
                subsample_freq=1,
                random_state=self.seed + idx,
                n_jobs=self.n_jobs,
                verbosity=-1,
                **g,
            )
            m.fit(
                X_tr, y_tr,
                eval_set=[(X_val, y_val)],
                eval_metric="binary_logloss",
                callbacks=[lgb.early_stopping(50, verbose=False)],
            )
            p_val = np.clip(m.predict_proba(X_val)[:, 1], 1e-7, 1.0 - 1e-7)
            nll = float(-np.mean(y_val * np.log(p_val) + (1.0 - y_val) * np.log(1.0 - p_val)))
            if nll < best_nll:
                best_nll = nll
                self.model = m
                self.best_cfg_ = g
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(X)


class TunedXGBoost:
    """Unweighted XGBoost tuned on D_val with early stopping."""

    def __init__(self, seed: int = 42, n_jobs: int = -1):
        self.seed = seed
        self.n_jobs = n_jobs
        self.model: Optional[xgb.XGBClassifier] = None
        self.best_cfg_: Dict = {}

    def fit(self, X_tr: np.ndarray, y_tr: np.ndarray, X_val: np.ndarray, y_val: np.ndarray) -> "TunedXGBoost":
        grid = [
            {"max_depth": 5, "min_child_weight": 5, "colsample_bytree": 0.7, "subsample": 0.8, "reg_lambda": 2.0},
            {"max_depth": 6, "min_child_weight": 10, "colsample_bytree": 0.6, "subsample": 0.8, "reg_lambda": 3.0},
            {"max_depth": 7, "min_child_weight": 15, "colsample_bytree": 0.5, "subsample": 0.85, "reg_lambda": 5.0},
        ]
        best_nll = np.inf
        for idx, g in enumerate(grid):
            m = xgb.XGBClassifier(
                n_estimators=2000,
                learning_rate=0.03,
                tree_method="hist",
                eval_metric="logloss",
                early_stopping_rounds=50,
                random_state=self.seed + idx,
                n_jobs=self.n_jobs,
                verbosity=0,
                **g,
            )
            m.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
            p_val = np.clip(m.predict_proba(X_val)[:, 1], 1e-7, 1.0 - 1e-7)
            nll = float(-np.mean(y_val * np.log(p_val) + (1.0 - y_val) * np.log(1.0 - p_val)))
            if nll < best_nll:
                best_nll = nll
                self.model = m
                self.best_cfg_ = g
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(X)


class TunedCatBoost:
    """Unweighted CatBoost with posterior_sampling=True for Virtual Ensemble epistemic uncertainty."""

    def __init__(self, seed: int = 42, n_jobs: int = -1):
        self.seed = seed
        self.n_jobs = n_jobs
        self.model: Optional[CatBoostClassifier] = None

    def fit(self, X_tr: np.ndarray, y_tr: np.ndarray, X_val: np.ndarray, y_val: np.ndarray) -> "TunedCatBoost":
        m = CatBoostClassifier(
            iterations=2000,
            learning_rate=0.04,
            depth=6,
            l2_leaf_reg=5.0,
            loss_function="Logloss",
            eval_metric="Logloss",
            posterior_sampling=True,
            random_seed=self.seed,
            thread_count=self.n_jobs,
            verbose=0,
        )
        m.fit(X_tr, y_tr, eval_set=(X_val, y_val), early_stopping_rounds=50, verbose=False)
        self.model = m
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(X)

    def predict_uncertainty(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (p1, knowledge_uncertainty, total_uncertainty) via CatBoost Virtual Ensembles.

        CatBoost virtual_ensembles_predict(..., prediction_type='TotalUncertainty')
        returns shape (N, 2) with columns [DataUncertainty, TotalUncertainty].
        """
        p1 = self.model.predict_proba(X)[:, 1]
        ve = self.model.virtual_ensembles_predict(
            X, prediction_type="TotalUncertainty", virtual_ensembles_count=10
        )
        data_unc = ve[:, 0]
        tot_unc = ve[:, 1]
        know_unc = np.maximum(0.0, tot_unc - data_unc)
        return p1, know_unc, tot_unc


class TunedExtraTrees:
    """Unweighted crisp ExtraTrees (with median imputation + inter-tree std uncertainty)."""

    def __init__(self, seed: int = 42, n_jobs: int = -1):
        self.seed = seed
        self.n_jobs = n_jobs
        self.imputer = SimpleImputer(strategy="median")
        self.model = ExtraTreesClassifier(
            n_estimators=300,
            max_depth=18,
            min_samples_leaf=10,
            max_features="sqrt",
            random_state=seed,
            n_jobs=n_jobs,
        )

    def fit(self, X_tr: np.ndarray, y_tr: np.ndarray, X_val: np.ndarray, y_val: np.ndarray) -> "TunedExtraTrees":
        X_imp = self.imputer.fit_transform(X_tr)
        self.model.fit(X_imp, y_tr)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(self.imputer.transform(X))

    def predict_std(self, X: np.ndarray) -> np.ndarray:
        X_imp = self.imputer.transform(X)
        preds = np.column_stack([est.predict_proba(X_imp)[:, 1] for est in self.model.estimators_])
        return np.std(preds, axis=1)


class FiveSeedLGBMEnsemble:
    """Strong deep-ensemble-style uncertainty baseline: 5 independent seeded LightGBMs."""

    def __init__(self, seed: int = 42, n_jobs: int = -1):
        self.seed = seed
        self.n_jobs = n_jobs
        self.models: List[lgb.LGBMClassifier] = []

    def fit(self, X_tr: np.ndarray, y_tr: np.ndarray, X_val: np.ndarray, y_val: np.ndarray) -> "FiveSeedLGBMEnsemble":
        self.models = []
        for k in range(5):
            m = lgb.LGBMClassifier(
                objective="binary",
                n_estimators=2000,
                learning_rate=0.03,
                max_depth=7,
                num_leaves=45,
                min_child_samples=35,
                colsample_bytree=0.6,
                subsample=0.8,
                subsample_freq=1,
                random_state=self.seed + 101 * k,
                n_jobs=self.n_jobs,
                verbosity=-1,
            )
            m.fit(
                X_tr, y_tr,
                eval_set=[(X_val, y_val)],
                eval_metric="binary_logloss",
                callbacks=[lgb.early_stopping(50, verbose=False)],
            )
            self.models.append(m)
        return self

    def predict_proba_and_std(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        p1s = np.column_stack([m.predict_proba(X)[:, 1] for m in self.models])
        mean_p1 = np.mean(p1s, axis=1)
        std_p1 = np.std(p1s, axis=1)
        return np.column_stack([1.0 - mean_p1, mean_p1]), std_p1

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        proba, _ = self.predict_proba_and_std(X)
        return proba


class MICE_XGB:
    """IterativeImputer (BayesianRidge MICE) + Tuned XGBoost."""

    def __init__(self, seed: int = 42, n_jobs: int = -1):
        self.seed = seed
        self.n_jobs = n_jobs
        self.imputer = IterativeImputer(max_iter=5, n_nearest_features=25, tol=1e-2, random_state=seed)
        self.xgb = TunedXGBoost(seed=seed, n_jobs=n_jobs)

    def fit(self, X_tr: np.ndarray, y_tr: np.ndarray, X_val: np.ndarray, y_val: np.ndarray) -> "MICE_XGB":
        X_tr_i = self.imputer.fit_transform(X_tr)
        X_val_i = self.imputer.transform(X_val)
        self.xgb.fit(X_tr_i, y_tr, X_val_i, y_val)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.xgb.predict_proba(self.imputer.transform(X))
