"""Nested 2D Differential Evolution for (eta, gamma) using precomputed Phase 1 CQR intervals
and uncalibrated out-of-sample validation Brier + NLL on D_val (zero LEAK-01, zero calibrator optimism).
"""

from __future__ import annotations

import time
from typing import Dict, Tuple

import numpy as np
from scipy.optimize import differential_evolution

from .config import JUCOv2Config
from .phase2_fuzzy import AsymmetricTrapezoidTransformer
from .phase3_forest import FuzzyDecisionForestV2


class NestedFuzzyOptimizer:
    """Tune (eta, gamma) strictly inside a fold's (D_tr, D_val) without refitting Phase 1."""

    BOUNDS = [
        (0.02, 0.45),  # eta (fuzzy core ratio)
        (1.0, 8.0),    # gamma (routing sharpness scale)
    ]

    def __init__(self, cfg: JUCOv2Config):
        self.cfg = cfg
        self.best_params_: Dict[str, float] = {}
        self.history_: list = []

    def optimize(
        self,
        X_tr_sc: np.ndarray,
        L_tr: np.ndarray,
        M_tr: np.ndarray,
        U_tr: np.ndarray,
        y_tr: np.ndarray,
        X_val_sc: np.ndarray,
        L_val: np.ndarray,
        M_val: np.ndarray,
        U_val: np.ndarray,
        y_val: np.ndarray,
        criterion: str = "hellinger",
        split_mode: str = "quantile",
        verbose: bool = True,
    ) -> Dict[str, float]:
        t0 = time.time()
        rng = np.random.RandomState(self.cfg.seed)

        # Stratified subsample of D_tr for fast DE proxy evaluations
        max_n = self.cfg.de_proxy_samples
        if len(y_tr) > max_n:
            pos_idx = np.where(y_tr == 1)[0]
            neg_idx = np.where(y_tr == 0)[0]
            n_pos = max(1, int(round(max_n * len(pos_idx) / len(y_tr))))
            n_neg = max_n - n_pos
            sub = np.concatenate([
                rng.choice(pos_idx, min(n_pos, len(pos_idx)), replace=False),
                rng.choice(neg_idx, min(n_neg, len(neg_idx)), replace=False),
            ])
            rng.shuffle(sub)
        else:
            sub = np.arange(len(y_tr))

        X_tr_s = X_tr_sc[sub]
        L_tr_s, M_tr_s, U_tr_s = L_tr[sub], M_tr[sub], U_tr[sub]
        y_tr_s = y_tr[sub]

        self.history_ = []

        def _fitness(params: np.ndarray) -> float:
            eta, gamma = float(params[0]), float(params[1])
            trf = AsymmetricTrapezoidTransformer(eta=eta)
            a_t, b_t, c_t, d_t, fz_t = trf.transform(X_tr_s, L_tr_s, M_tr_s, U_tr_s)
            a_v, b_v, c_v, d_v, fz_v = trf.transform(X_val_sc, L_val, M_val, U_val)

            forest = FuzzyDecisionForestV2(
                n_trees=self.cfg.de_proxy_trees,
                max_depth=self.cfg.de_proxy_depth,
                min_leaf_samples=self.cfg.min_leaf_samples,
                subsample_ratio=self.cfg.subsample_ratio,
                mtry_mode="ratio",
                mtry_ratio=self.cfg.de_proxy_mtry_ratio,
                n_quantiles=self.cfg.n_quantiles,
                split_mode=split_mode,
                criterion=criterion,
                eta=eta,
                gamma=gamma,
                laplace_alpha=self.cfg.laplace_alpha,
                active_weight_eps=self.cfg.active_weight_eps,
                seed=self.cfg.seed,
            )
            forest.fit(a_t, b_t, c_t, d_t, fz_t, y_tr_s)
            p1 = forest.predict_full(a_v, b_v, c_v, d_v, fz_v)["p1"]
            p1 = np.clip(p1, 1e-6, 1.0 - 1e-6)
            brier = float(np.mean((p1 - y_val) ** 2))
            nll = float(-np.mean(y_val * np.log(p1) + (1.0 - y_val) * np.log(1.0 - p1)))
            loss = brier + 0.25 * nll
            self.history_.append((eta, gamma, brier, nll, loss))
            return loss

        best_fun = [np.inf]
        no_imp = [0]

        def _early_stop_cb(intermediate_result) -> bool:
            cur_fun = float(intermediate_result.fun)
            if cur_fun < best_fun[0] - 1e-4:
                best_fun[0] = cur_fun
                no_imp[0] = 0
            else:
                no_imp[0] += 1
            return no_imp[0] >= self.cfg.de_patience

        res = differential_evolution(
            func=_fitness,
            bounds=self.BOUNDS,
            maxiter=self.cfg.de_maxiter,
            popsize=self.cfg.de_popsize,
            tol=1e-4,
            mutation=(0.5, 1.0),
            recombination=0.7,
            seed=self.cfg.seed,
            polish=False,
            workers=1,  # Numba parallelizes across cores inside each forest evaluation!
            callback=_early_stop_cb,
        )

        self.best_params_ = {
            "eta": float(res.x[0]),
            "gamma": float(res.x[1]),
            "val_loss": float(res.fun),
            "n_evals": len(self.history_),
            "elapsed_s": time.time() - t0,
        }
        if verbose:
            print(
                f"[Nested DE] eta={self.best_params_['eta']:.4f}, gamma={self.best_params_['gamma']:.4f}, "
                f"val_loss={self.best_params_['val_loss']:.5f}, evals={self.best_params_['n_evals']}, "
                f"time={self.best_params_['elapsed_s']:.1f}s"
            )
        return self.best_params_
