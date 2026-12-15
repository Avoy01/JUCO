"""Stage 3B Resumable Master Experiment Suite:
- Part 1: 5-Fold MIMIC-IV Track B (JUCO-v2 DualGate-DWroute vs Fair Tuned Baselines & MICE+XGB & Ablations A0-A6)
- Part 2: 5-Fold Test-Time Stress Suites (Progressive MNAR 0%-70% + Clinical Panel Dropout + OOD Detection)
- Part 3A: True Zero-Shot MIMIC-IV -> eICU External Transfer (130,853 stays; Raw + 15% Disjoint Platt Recalibration + A6 No-MNAR)
- Part 3B: 5-Fold eICU Internal CV (Primary In-Hospital Mortality + ICU Mortality Sensitivity + Panel-Dropout OOD)
- Part 4: Out-of-Fold Sun-Xu DeLong + 1,000-Resample Patient-Clustered Paired Bootstrap + Holm-Bonferroni Correction
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
import warnings
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit

warnings.filterwarnings("ignore", category=UserWarning)

SCRIPTS_DIR = os.path.abspath(os.path.dirname(__file__))
BASE_DIR = os.path.abspath(os.path.join(SCRIPTS_DIR, ".."))
for _p in (BASE_DIR, SCRIPTS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from juco_v2.baselines import (
    FiveSeedLGBMEnsemble,
    MICE_XGB,
    TunedCatBoost,
    TunedExtraTrees,
    TunedLightGBM,
    TunedXGBoost,
)
from juco_v2.config import JUCOv2Config
from juco_v2.etl import load_eicu_trackB, load_mimic_trackB
from juco_v2.metrics import (
    binary_ece_uniform,
    evaluate_all_metrics,
    fast_delong_test,
    selective_brier_aurc,
)
from juco_v2.optimizer import NestedFuzzyOptimizer
from juco_v2.phase1_cqr import UnbiasedCQRImputer
from juco_v2.phase2_fuzzy import AsymmetricTrapezoidTransformer, append_crisp_features
from juco_v2.phase3_forest import FuzzyDecisionForestV2
from juco_v2.phase4_abstention import DualGateAbstentionProtocol, ProbabilityCalibrator
from juco_v2.splitting import FoldFeatureBuilder, four_way_inner_split, make_outer_folds
from juco_v2.stress import (
    apply_partial_hospital_panel_shift,
    apply_test_time_mnar_dropout,
    drop_clinical_panels,
)

# Winning architecture verified in Stage 3A.5
WIN_MAX_DEPTH = 16
WIN_MIN_LEAF = 15
WIN_MTRY_RATIO = 0.25
WIN_N_TREES = 300


def _predict_juco_chunked(
    imp: UnbiasedCQRImputer,
    trf: AsymmetricTrapezoidTransformer,
    forest: FuzzyDecisionForestV2,
    X_sc: np.ndarray,
    use_cqr: bool = True,
    use_widths: bool = True,
    width_cols: Optional[List[int]] = None,
    use_crisp_median: bool = False,
    chunk_size: int = 45000,
) -> Dict[str, np.ndarray]:
    """Memory-safe chunked Phase 1 -> Phase 2 -> Phase 3 inference (supports 130k+ stays easily)."""
    n = X_sc.shape[0]
    p1_list, std_list, r_list, dw_list = [], [], [], []
    for start in range(0, n, chunk_size):
        end = min(n, start + chunk_size)
        Xc = X_sc[start:end]
        Lc, Mc, Uc = imp.predict_intervals(Xc, use_cqr=use_cqr)
        if use_crisp_median:
            a, b, c, d, fz = trf.transform(Mc, Mc, Mc, Mc)
        else:
            a, b, c, d, fz = trf.transform(Xc, Lc, Mc, Uc)
            if use_widths and width_cols is not None:
                wc = imp.compute_epistemic_widths(Xc, Lc, Uc, width_cols)
                a, b, c, d, fz = append_crisp_features(a, b, c, d, fz, wc)
        out = forest.predict_full(a, b, c, d, fz)
        p1_list.append(out["p1"])
        std_list.append(out["tree_std"])
        r_list.append(out["route_entropy"])
        dw_list.append(out["dw_route_entropy"])
    return {
        "p1": np.concatenate(p1_list),
        "tree_std": np.concatenate(std_list),
        "route_entropy": np.concatenate(r_list),
        "dw_route_entropy": np.concatenate(dw_list),
    }


def _build_juco_bundle(
    name: str,
    cfg: JUCOv2Config,
    fb: FoldFeatureBuilder,
    imp: UnbiasedCQRImputer,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_c1: np.ndarray,
    y_c1: np.ndarray,
    X_c2: np.ndarray,
    y_c2: np.ndarray,
    eta: float,
    gamma: float,
    criterion: str = "ig",
    use_cqr: bool = True,
    use_widths: bool = True,
    use_crisp_median: bool = False,
    use_dual_gate: bool = True,
    use_dw_route: bool = True,
    seed_offset: int = 0,
    reuse_bundle: Optional[Dict] = None,
) -> Dict:
    """Train (or reuse for A5) a complete JUCO forest + calibrator + Phase-4 DualGate bundle."""
    if reuse_bundle is not None:
        return {
            "name": name,
            "kind": "juco",
            "fb": reuse_bundle["fb"],
            "imp": reuse_bundle["imp"],
            "trf": reuse_bundle["trf"],
            "forest": reuse_bundle["forest"],
            "cal": reuse_bundle["cal"],
            "dg": None,
            "use_cqr": reuse_bundle["use_cqr"],
            "use_widths": reuse_bundle["use_widths"],
            "use_crisp_median": reuse_bundle["use_crisp_median"],
            "use_dual_gate": use_dual_gate,
            "use_dw_route": use_dw_route,
            "train_s": 0.0,
        }

    t0 = time.time()
    trf = AsymmetricTrapezoidTransformer(eta=eta)
    Lc_t, Mc_t, Uc_t = imp.predict_intervals(X_tr, use_cqr=use_cqr)
    if use_crisp_median:
        a_t, b_t, c_t, d_t, fz_t = trf.transform(Mc_t, Mc_t, Mc_t, Mc_t)
    else:
        a_t, b_t, c_t, d_t, fz_t = trf.transform(X_tr, Lc_t, Mc_t, Uc_t)
        if use_widths:
            w_t = imp.compute_epistemic_widths(X_tr, Lc_t, Uc_t, fb.last_col_indices_)
            a_t, b_t, c_t, d_t, fz_t = append_crisp_features(a_t, b_t, c_t, d_t, fz_t, w_t)

    forest = FuzzyDecisionForestV2(
        n_trees=WIN_N_TREES,
        max_depth=WIN_MAX_DEPTH,
        min_leaf_samples=WIN_MIN_LEAF,
        subsample_ratio=cfg.subsample_ratio,
        mtry_mode="ratio",
        mtry_ratio=WIN_MTRY_RATIO,
        n_quantiles=cfg.n_quantiles,
        split_mode="quantile",
        criterion=criterion,
        eta=eta,
        gamma=gamma,
        laplace_alpha=cfg.laplace_alpha,
        active_weight_eps=cfg.active_weight_eps,
        seed=cfg.seed + seed_offset,
    ).fit(a_t, b_t, c_t, d_t, fz_t, y_tr)
    train_s = time.time() - t0
    del Lc_t, Mc_t, Uc_t, a_t, b_t, c_t, d_t, fz_t

    out_c1 = _predict_juco_chunked(
        imp, trf, forest, X_c1, use_cqr=use_cqr, use_widths=use_widths,
        width_cols=fb.last_col_indices_, use_crisp_median=use_crisp_median,
    )
    out_c2 = _predict_juco_chunked(
        imp, trf, forest, X_c2, use_cqr=use_cqr, use_widths=use_widths,
        width_cols=fb.last_col_indices_, use_crisp_median=use_crisp_median,
    )
    cal = ProbabilityCalibrator(cfg.calibrator_type).fit(out_c1["p1"], y_c1)
    pc_c2 = cal.transform(out_c2["p1"])
    dg = None
    if use_dual_gate:
        dg = DualGateAbstentionProtocol(use_dw_route=use_dw_route).fit(pc_c2, y_c2, out_c2)

    return {
        "name": name,
        "kind": "juco",
        "fb": fb,
        "imp": imp,
        "trf": trf,
        "forest": forest,
        "cal": cal,
        "dg": dg,
        "use_cqr": use_cqr,
        "use_widths": use_widths,
        "use_crisp_median": use_crisp_median,
        "use_dual_gate": use_dual_gate,
        "use_dw_route": use_dw_route,
        "train_s": train_s,
    }


def _predict_bundle(bundle: Dict, X_sc: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Return (pc_calibrated, continuous_abstention_unc, raw_epistemic_score, gate2_trigger_rate)."""
    kind = bundle["kind"]
    if kind == "juco":
        out = _predict_juco_chunked(
            bundle["imp"], bundle["trf"], bundle["forest"], X_sc,
            use_cqr=bundle["use_cqr"], use_widths=bundle["use_widths"],
            width_cols=bundle["fb"].last_col_indices_,
            use_crisp_median=bundle["use_crisp_median"],
        )
        pc = bundle["cal"].transform(out["p1"])
        if bundle["dg"] is not None:
            dg: DualGateAbstentionProtocol = bundle["dg"]
            u_cont = dg.score_tail_gated(pc, out)
            epi = out["dw_route_entropy"] if bundle["use_dw_route"] else out["route_entropy"]
            trig = dg.gate2_trigger_rate(out)
        else:
            u_cont = pc * (1.0 - pc)
            epi = u_cont.copy()
            trig = float("nan")
        return pc, u_cont, epi, trig

    m = bundle["model"]
    cal = bundle["cal"]
    dg = bundle.get("dg")
    if kind in ("lgb", "xgb", "mice"):
        p_raw = m.predict_proba(X_sc)[:, 1]
        pc = cal.transform(p_raw)
        u_cont = pc * (1.0 - pc)
        return pc, u_cont, u_cont.copy(), float("nan")
    if kind == "cat":
        p_raw, ku, _ = m.predict_uncertainty(X_sc)
        pc = cal.transform(p_raw)
        u_cont = dg.score_tail_gated(pc, {"epi_unc": ku})
        trig = dg.gate2_trigger_rate({"epi_unc": ku})
        return pc, u_cont, ku, trig
    if kind == "ens":
        pr, std = m.predict_proba_and_std(X_sc)
        pc = cal.transform(pr[:, 1])
        u_cont = dg.score_tail_gated(pc, {"epi_unc": std})
        trig = dg.gate2_trigger_rate({"epi_unc": std})
        return pc, u_cont, std, trig
    if kind == "et":
        pc = cal.transform(m.predict_proba(X_sc)[:, 1])
        std = m.predict_std(X_sc)
        u_cont = dg.score_tail_gated(pc, {"epi_unc": std})
        trig = dg.gate2_trigger_rate({"epi_unc": std})
        return pc, u_cont, std, trig
    raise ValueError(f"Unknown bundle kind: {kind}")


def _train_baselines(
    cfg: JUCOv2Config,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_c1: np.ndarray,
    y_c1: np.ndarray,
    X_c2: np.ndarray,
    y_c2: np.ndarray,
    seed_fold: int,
    include_mice: bool = True,
) -> List[Dict]:
    """Fit all fairly tuned baselines on identical fold splits & feature matrices."""
    bundles = []

    t0 = time.time()
    m_lgb = TunedLightGBM(seed=seed_fold, n_jobs=cfg.n_jobs).fit(X_tr, y_tr, X_val, y_val)
    cal_l = ProbabilityCalibrator(cfg.calibrator_type).fit(m_lgb.predict_proba(X_c1)[:, 1], y_c1)
    bundles.append({"name": "TunedLightGBM", "kind": "lgb", "model": m_lgb, "cal": cal_l, "train_s": time.time() - t0})

    t0 = time.time()
    m_xgb = TunedXGBoost(seed=seed_fold, n_jobs=cfg.n_jobs).fit(X_tr, y_tr, X_val, y_val)
    cal_x = ProbabilityCalibrator(cfg.calibrator_type).fit(m_xgb.predict_proba(X_c1)[:, 1], y_c1)
    bundles.append({"name": "TunedXGBoost", "kind": "xgb", "model": m_xgb, "cal": cal_x, "train_s": time.time() - t0})

    t0 = time.time()
    m_cat = TunedCatBoost(seed=seed_fold, n_jobs=cfg.n_jobs).fit(X_tr, y_tr, X_val, y_val)
    cal_c = ProbabilityCalibrator(cfg.calibrator_type).fit(m_cat.predict_proba(X_c1)[:, 1], y_c1)
    p_c2, ku_c2, _ = m_cat.predict_uncertainty(X_c2)
    dg_c = DualGateAbstentionProtocol().fit(cal_c.transform(p_c2), y_c2, {"epi_unc": ku_c2})
    bundles.append({"name": "TunedCatBoost (DualGate-VE)", "kind": "cat", "model": m_cat, "cal": cal_c, "dg": dg_c, "train_s": time.time() - t0})

    t0 = time.time()
    m_ens = FiveSeedLGBMEnsemble(seed=seed_fold, n_jobs=cfg.n_jobs).fit(X_tr, y_tr, X_val, y_val)
    cal_e = ProbabilityCalibrator(cfg.calibrator_type).fit(m_ens.predict_proba(X_c1)[:, 1], y_c1)
    pr_c2, std_c2 = m_ens.predict_proba_and_std(X_c2)
    dg_e = DualGateAbstentionProtocol().fit(cal_e.transform(pr_c2[:, 1]), y_c2, {"epi_unc": std_c2})
    bundles.append({"name": "5-Seed LGBM Ensemble (DualGate)", "kind": "ens", "model": m_ens, "cal": cal_e, "dg": dg_e, "train_s": time.time() - t0})

    t0 = time.time()
    m_et = TunedExtraTrees(seed=seed_fold, n_jobs=cfg.n_jobs).fit(X_tr, y_tr, X_val, y_val)
    cal_et = ProbabilityCalibrator(cfg.calibrator_type).fit(m_et.predict_proba(X_c1)[:, 1], y_c1)
    pc_c2_et = cal_et.transform(m_et.predict_proba(X_c2)[:, 1])
    dg_et = DualGateAbstentionProtocol().fit(pc_c2_et, y_c2, {"epi_unc": m_et.predict_std(X_c2)})
    bundles.append({"name": "TunedExtraTrees (DualGate)", "kind": "et", "model": m_et, "cal": cal_et, "dg": dg_et, "train_s": time.time() - t0})

    if include_mice:
        t0 = time.time()
        m_mice = MICE_XGB(seed=seed_fold, n_jobs=cfg.n_jobs).fit(X_tr, y_tr, X_val, y_val)
        cal_m = ProbabilityCalibrator(cfg.calibrator_type).fit(m_mice.predict_proba(X_c1)[:, 1], y_c1)
        bundles.append({"name": "MICE+XGBoost", "kind": "mice", "model": m_mice, "cal": cal_m, "train_s": time.time() - t0})

    return bundles


def run_mimic_fold(
    k: int,
    cfg: JUCOv2Config,
    df_mimic: pd.DataFrame,
    df_eicu: Optional[pd.DataFrame],
    folds: List[Tuple[np.ndarray, np.ndarray]],
    ckpt_dir: str,
) -> None:
    """Execute Part 1 + Part 2 + fold-k Part 3A zero-shot eICU predictions for MIMIC fold k."""
    meta_path = os.path.join(ckpt_dir, f"mimic_fold_{k}_meta.json")
    metrics_path = os.path.join(ckpt_dir, f"mimic_fold_{k}_metrics.csv")
    oof_path = os.path.join(ckpt_dir, f"mimic_fold_{k}_oof.npz")
    eicu_zs_path = os.path.join(ckpt_dir, f"mimic_fold_{k}_eicu_zs.npz")

    if os.path.exists(meta_path) and os.path.exists(metrics_path) and os.path.exists(oof_path) and (df_eicu is None or os.path.exists(eicu_zs_path)):
        print(f"[MIMIC Fold {k}] Found existing complete checkpoint — skipping.", flush=True)
        return

    t_fold0 = time.time()
    seed_k = cfg.seed + k
    cfg_k = JUCOv2Config(**{**cfg.__dict__, "seed": seed_k})
    print(f"\n================ MIMIC-IV FOLD {k} (seed={seed_k}) ================", flush=True)

    y_all = df_mimic["mortality"].to_numpy(dtype=np.int32)
    g_all = df_mimic["subject_id"].to_numpy()
    outer_tr_idx, outer_te_idx = folds[k]
    inner = four_way_inner_split(y_all[outer_tr_idx], g_all[outer_tr_idx], ratios=cfg.inner_ratios, seed=seed_k)

    df_tr = df_mimic.iloc[outer_tr_idx[inner["tr"]]].reset_index(drop=True)
    df_val = df_mimic.iloc[outer_tr_idx[inner["val"]]].reset_index(drop=True)
    df_cal1 = df_mimic.iloc[outer_tr_idx[inner["cal1"]]].reset_index(drop=True)
    df_cal2 = df_mimic.iloc[outer_tr_idx[inner["cal2"]]].reset_index(drop=True)
    df_test = df_mimic.iloc[outer_te_idx].reset_index(drop=True)

    y_tr = df_tr["mortality"].to_numpy(dtype=np.int32)
    y_val = df_val["mortality"].to_numpy(dtype=np.int32)
    y_cal1 = df_cal1["mortality"].to_numpy(dtype=np.int32)
    y_cal2 = df_cal2["mortality"].to_numpy(dtype=np.int32)
    y_test = df_test["mortality"].to_numpy(dtype=np.int32)
    subj_test = df_test["subject_id"].to_numpy()

    fb = FoldFeatureBuilder(min_indicator_miss_rate=cfg.min_indicator_miss_rate, include_mnar_indicators=True).fit(df_tr)
    X_tr = fb.transform(df_tr)
    X_val = fb.transform(df_val)
    X_c1 = fb.transform(df_cal1)
    X_c2 = fb.transform(df_cal2)

    # Phase 1 CQR
    t_p1 = time.time()
    imp = UnbiasedCQRImputer(cfg_k).fit(
        X_tr, X_val, X_c1, fb.col_analyte_, fb.impute_target_mask_,
        col_analyte_set=fb.col_analyte_set_, verbose=True,
    )
    p1_s = time.time() - t_p1
    masked_picp = imp.evaluate_masked_picp(X_c2)
    cal1_picp = float(np.nanmean(list(imp.empirical_picp_.values())))
    print(f"  [Phase 1] {p1_s:.1f}s | cal1 PICP={cal1_picp:.4f} | cal2 masked PICP={masked_picp['masked_picp']:.4f}", flush=True)

    # Nested 2D DE
    L_tr, M_tr, U_tr = imp.predict_intervals(X_tr)
    L_val, M_val, U_val = imp.predict_intervals(X_val)
    opt = NestedFuzzyOptimizer(cfg_k)
    de_params = opt.optimize(X_tr, L_tr, M_tr, U_tr, y_tr, X_val, L_val, M_val, U_val, y_val, criterion="ig", verbose=True)
    eta_k, gamma_k, de_s = de_params["eta"], de_params["gamma"], de_params["elapsed_s"]
    del L_tr, M_tr, U_tr, L_val, M_val, U_val

    # Main JUCO-v2 + Ablations A0..A5
    b_juco = _build_juco_bundle(
        "JUCO-v2 (DualGate-DW)", cfg_k, fb, imp, X_tr, y_tr, X_c1, y_cal1, X_c2, y_cal2,
        eta=eta_k, gamma=gamma_k, criterion="ig", use_cqr=True, use_widths=True,
        use_crisp_median=False, use_dual_gate=True, use_dw_route=True, seed_offset=0,
    )
    b_a0 = _build_juco_bundle(
        "A0: Crisp Median Forest", cfg_k, fb, imp, X_tr, y_tr, X_c1, y_cal1, X_c2, y_cal2,
        eta=eta_k, gamma=gamma_k, criterion="ig", use_cqr=False, use_widths=False,
        use_crisp_median=True, use_dual_gate=False, seed_offset=10,
    )
    b_a1 = _build_juco_bundle(
        "A1: Fixed Params (No DE)", cfg_k, fb, imp, X_tr, y_tr, X_c1, y_cal1, X_c2, y_cal2,
        eta=cfg.eta_default, gamma=cfg.gamma_default, criterion="ig", use_cqr=True, use_widths=True,
        use_crisp_median=False, use_dual_gate=True, use_dw_route=True, seed_offset=20,
    )
    b_a2 = _build_juco_bundle(
        "A2: No Epistemic Widths (-W)", cfg_k, fb, imp, X_tr, y_tr, X_c1, y_cal1, X_c2, y_cal2,
        eta=eta_k, gamma=gamma_k, criterion="ig", use_cqr=True, use_widths=False,
        use_crisp_median=False, use_dual_gate=True, use_dw_route=True, seed_offset=30,
    )
    b_a3 = _build_juco_bundle(
        "A3: No CQR Margin", cfg_k, fb, imp, X_tr, y_tr, X_c1, y_cal1, X_c2, y_cal2,
        eta=eta_k, gamma=gamma_k, criterion="ig", use_cqr=False, use_widths=True,
        use_crisp_median=False, use_dual_gate=True, use_dw_route=True, seed_offset=40,
    )
    b_a4 = _build_juco_bundle(
        "A4: Hellinger Criterion", cfg_k, fb, imp, X_tr, y_tr, X_c1, y_cal1, X_c2, y_cal2,
        eta=eta_k, gamma=gamma_k, criterion="hellinger", use_cqr=True, use_widths=True,
        use_crisp_median=False, use_dual_gate=True, use_dw_route=True, seed_offset=50,
    )
    b_a5 = _build_juco_bundle(
        "A5: Entropy-Only Abstention", cfg_k, fb, imp, X_tr, y_tr, X_c1, y_cal1, X_c2, y_cal2,
        eta=eta_k, gamma=gamma_k, use_dual_gate=False, reuse_bundle=b_juco,
    )

    # Tuned baselines on identical 214-feature matrix
    base_bundles = _train_baselines(cfg_k, X_tr, y_tr, X_val, y_val, X_c1, y_cal1, X_c2, y_cal2, seed_k, include_mice=True)

    # Separate A6: No MNAR Indicators
    fb_a6 = FoldFeatureBuilder(include_mnar_indicators=False).fit(df_tr)
    X_tr_a6 = fb_a6.transform(df_tr)
    X_val_a6 = fb_a6.transform(df_val)
    X_c1_a6 = fb_a6.transform(df_cal1)
    X_c2_a6 = fb_a6.transform(df_cal2)
    t_a6_p1 = time.time()
    imp_a6 = UnbiasedCQRImputer(cfg_k).fit(
        X_tr_a6, X_val_a6, X_c1_a6, fb_a6.col_analyte_, fb_a6.impute_target_mask_,
        col_analyte_set=fb_a6.col_analyte_set_, verbose=False,
    )
    a6_p1_s = time.time() - t_a6_p1
    b_a6 = _build_juco_bundle(
        "A6: No MNAR Indicators", cfg_k, fb_a6, imp_a6, X_tr_a6, y_tr, X_c1_a6, y_cal1, X_c2_a6, y_cal2,
        eta=eta_k, gamma=gamma_k, criterion="ig", use_cqr=True, use_widths=True,
        use_crisp_median=False, use_dual_gate=True, use_dw_route=True, seed_offset=60,
    )
    b_a6["train_s"] += a6_p1_s

    all_bundles = [b_juco] + base_bundles + [b_a0, b_a1, b_a2, b_a3, b_a4, b_a5, b_a6]
    del X_tr, X_val, X_c1, X_c2, X_tr_a6, X_val_a6, X_c1_a6, X_c2_a6
    gc.collect()

    # Build test stress scenarios once cleanly
    scenarios: List[Tuple[str, str, pd.DataFrame, Optional[np.ndarray]]] = [
        ("clean", "Clean", df_test, None),
    ]
    for rate in (0.10, 0.20, 0.30, 0.50, 0.70):
        df_m = apply_test_time_mnar_dropout(df_test, df_tr, rate=rate, beta=-1.0, seed=seed_k * 100 + int(rate * 100))
        scenarios.append(("mnar", f"MNAR_{int(rate*100)}", df_m, None))
    for p_name in ("ABG", "Liver", "Coagulation"):
        df_d, _ = drop_clinical_panels(df_test, [p_name])
        scenarios.append(("panel", f"Drop_{p_name}", df_d, None))
    df_d3, _ = drop_clinical_panels(df_test, ["ABG", "Liver", "Coagulation"])
    scenarios.append(("panel", "Drop_ABG_Liver_Coag", df_d3, None))
    df_part, is_deprived = apply_partial_hospital_panel_shift(df_test, ["ABG", "Liver", "Coagulation"], drop_prob=0.50, seed=seed_k)
    scenarios.append(("ood", "Partial_Shift", df_part, is_deprived.astype(np.int32)))

    rows = []
    oof_dict: Dict[str, np.ndarray] = {
        "y_test": y_test,
        "subject_id": subj_test,
        "is_deprived": is_deprived.astype(np.int32),
    }
    clean_auroc_cache: Dict[str, float] = {}

    for suite, scen_name, df_s, ood_lbl in scenarios:
        X_s = fb.transform(df_s)
        X_s_a6 = fb_a6.transform(df_s)
        for b in all_bundles:
            X_in = X_s_a6 if b["name"].startswith("A6") else X_s
            pc, u_cont, epi, trig = _predict_bundle(b, X_in)
            theta_s = b["dg"].theta_star_ if b.get("dg") is not None else 0.20
            m = evaluate_all_metrics(y_test, pc, u_cont, theta_star=theta_s)
            if scen_name == "Clean":
                clean_auroc_cache[b["name"]] = m["AUROC"]
                oof_dict[f"clean_p__{b['name']}"] = pc.astype(np.float32)
                oof_dict[f"clean_u__{b['name']}"] = u_cont.astype(np.float32)
            elif scen_name == "Drop_ABG_Liver_Coag":
                oof_dict[f"drop3_p__{b['name']}"] = pc.astype(np.float32)
                oof_dict[f"drop3_u__{b['name']}"] = u_cont.astype(np.float32)
            elif scen_name == "Partial_Shift" and ood_lbl is not None:
                oof_dict[f"part_epi__{b['name']}"] = epi.astype(np.float32)
                oof_dict[f"part_tail__{b['name']}"] = u_cont.astype(np.float32)

            row = {
                "fold": k,
                "suite": suite,
                "scenario": scen_name,
                "Model": b["name"],
                **m,
                "Delta_AUROC": m["AUROC"] - clean_auroc_cache.get(b["name"], m["AUROC"]),
                "Gate2_Trig": trig,
                "Epi_OOD_AUROC": float(roc_auc_score(ood_lbl, epi)) if ood_lbl is not None else float("nan"),
                "Tail_OOD_AUROC": float(roc_auc_score(ood_lbl, u_cont)) if ood_lbl is not None else float("nan"),
                "Train_s": b["train_s"] if scen_name == "Clean" else 0.0,
            }
            rows.append(row)
        print(f"  [Scenario {scen_name:<20s}] JUCO AUROC={rows[-len(all_bundles)]['AUROC']:.4f} "
              f"ECE={rows[-len(all_bundles)]['ECE_unif']:.4f} "
              f"AURC_B={rows[-len(all_bundles)]['AURC_Brier']:.4f}", flush=True)

    pd.DataFrame(rows).to_csv(metrics_path, index=False)
    np.savez_compressed(oof_path, **oof_dict)

    # Fold-k Zero-Shot Transfer to eICU (130,853 stays)
    if df_eicu is not None:
        t_zs = time.time()
        zs_bundles = [b for b in ([b_juco, b_a6] + base_bundles) if b["name"] != "MICE+XGBoost"]
        X_e_std = fb.transform(df_eicu)
        X_e_a6 = fb_a6.transform(df_eicu)
        zs_dict: Dict[str, np.ndarray] = {}
        for b in zs_bundles:
            X_in = X_e_a6 if b["name"].startswith("A6") else X_e_std
            pc_e, u_e, epi_e, trig_e = _predict_bundle(b, X_in)
            zs_dict[f"p__{b['name']}"] = pc_e.astype(np.float32)
            zs_dict[f"u__{b['name']}"] = u_e.astype(np.float32)
            zs_dict[f"epi__{b['name']}"] = epi_e.astype(np.float32)
            zs_dict[f"trig__{b['name']}"] = np.array([trig_e], dtype=np.float32)
            if b.get("dg") is not None:
                zs_dict[f"tau_epi__{b['name']}"] = np.array([b["dg"].tau_epi_], dtype=np.float32)
        np.savez_compressed(eicu_zs_path, **zs_dict)
        print(f"  [Zero-Shot MIMIC F{k} -> eICU] Evaluated {len(zs_bundles)} models on {len(df_eicu)} stays in {time.time() - t_zs:.1f}s", flush=True)
        del X_e_std, X_e_a6

    meta = {
        "fold": k,
        "seed": seed_k,
        "n_features": int(fb.is_binary_.shape[0]),
        "n_targets": int(fb.impute_target_mask_.sum()),
        "p1_fit_s": float(p1_s),
        "de_s": float(de_s),
        "eta": float(eta_k),
        "gamma": float(gamma_k),
        "cal1_picp": float(cal1_picp),
        "cal2_masked_picp": float(masked_picp["masked_picp"]),
        "fold_elapsed_s": float(time.time() - t_fold0),
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"  [MIMIC Fold {k} DONE] eta={eta_k:.4f}, gamma={gamma_k:.4f}, total={meta['fold_elapsed_s']:.1f}s", flush=True)
    del all_bundles, b_juco, b_a0, b_a1, b_a2, b_a3, b_a4, b_a5, b_a6, base_bundles, imp, imp_a6
    gc.collect()


def run_eicu_fold(
    k: int,
    cfg: JUCOv2Config,
    df_eicu: pd.DataFrame,
    folds: List[Tuple[np.ndarray, np.ndarray]],
    eta_frozen: float,
    gamma_frozen: float,
    ckpt_dir: str,
) -> None:
    """Execute Part 3B: eICU 5-fold internal CV (primary in-hospital + ICU sensitivity + OOD)."""
    meta_path = os.path.join(ckpt_dir, f"eicu_fold_{k}_meta.json")
    metrics_path = os.path.join(ckpt_dir, f"eicu_fold_{k}_metrics.csv")
    oof_path = os.path.join(ckpt_dir, f"eicu_fold_{k}_oof.npz")

    if os.path.exists(meta_path) and os.path.exists(metrics_path) and os.path.exists(oof_path):
        print(f"[eICU Fold {k}] Found existing checkpoint — skipping.", flush=True)
        return

    t0 = time.time()
    seed_k = cfg.seed + 100 + k
    cfg_k = JUCOv2Config(**{**cfg.__dict__, "seed": seed_k})
    print(f"\n================ eICU FOLD {k} (frozen eta={eta_frozen:.4f}, gamma={gamma_frozen:.4f}) ================", flush=True)

    y_all = df_eicu["mortality"].to_numpy(dtype=np.int32)
    g_all = df_eicu["subject_id"].to_numpy()
    outer_tr_idx, outer_te_idx = folds[k]
    inner = four_way_inner_split(y_all[outer_tr_idx], g_all[outer_tr_idx], ratios=cfg.inner_ratios, seed=seed_k)

    df_tr = df_eicu.iloc[outer_tr_idx[inner["tr"]]].reset_index(drop=True)
    df_val = df_eicu.iloc[outer_tr_idx[inner["val"]]].reset_index(drop=True)
    df_cal1 = df_eicu.iloc[outer_tr_idx[inner["cal1"]]].reset_index(drop=True)
    df_cal2 = df_eicu.iloc[outer_tr_idx[inner["cal2"]]].reset_index(drop=True)
    df_test = df_eicu.iloc[outer_te_idx].reset_index(drop=True)

    y_tr = df_tr["mortality"].to_numpy(dtype=np.int32)
    y_val = df_val["mortality"].to_numpy(dtype=np.int32)
    y_c1 = df_cal1["mortality"].to_numpy(dtype=np.int32)
    y_c1_icu = df_cal1["icu_mortality"].to_numpy(dtype=np.int32)
    y_c2 = df_cal2["mortality"].to_numpy(dtype=np.int32)
    y_test = df_test["mortality"].to_numpy(dtype=np.int32)
    y_test_icu = df_test["icu_mortality"].to_numpy(dtype=np.int32)
    subj_test = df_test["subject_id"].to_numpy()

    fb = FoldFeatureBuilder(min_indicator_miss_rate=cfg.min_indicator_miss_rate).fit(df_tr)
    X_tr = fb.transform(df_tr)
    X_val = fb.transform(df_val)
    X_c1 = fb.transform(df_cal1)
    X_c2 = fb.transform(df_cal2)

    t_p1 = time.time()
    imp = UnbiasedCQRImputer(cfg_k).fit(
        X_tr, X_val, X_c1, fb.col_analyte_, fb.impute_target_mask_,
        col_analyte_set=fb.col_analyte_set_, verbose=True,
    )
    p1_s = time.time() - t_p1
    masked_picp = imp.evaluate_masked_picp(X_c2)
    print(f"  [eICU Phase 1] {p1_s:.1f}s | cal2 masked PICP={masked_picp['masked_picp']:.4f}", flush=True)

    b_juco = _build_juco_bundle(
        "JUCO-v2 (DualGate-DW)", cfg_k, fb, imp, X_tr, y_tr, X_c1, y_c1, X_c2, y_c2,
        eta=eta_frozen, gamma=gamma_frozen, criterion="ig", use_cqr=True, use_widths=True,
        use_crisp_median=False, use_dual_gate=True, use_dw_route=True, seed_offset=0,
    )
    base_bundles = _train_baselines(cfg_k, X_tr, y_tr, X_val, y_val, X_c1, y_c1, X_c2, y_c2, seed_k, include_mice=False)
    all_bundles = [b_juco] + base_bundles

    # Also fit ICU-mortality calibrators strictly on D_cal1 for sensitivity check
    icu_cals = {}
    for b in all_bundles:
        if b["kind"] == "juco":
            p_c1_raw = _predict_juco_chunked(
                b["imp"], b["trf"], b["forest"], X_c1,
                use_cqr=True, use_widths=True, width_cols=fb.last_col_indices_,
            )["p1"]
        elif b["kind"] == "cat":
            p_c1_raw = b["model"].predict_proba(X_c1)[:, 1]
        elif b["kind"] == "ens":
            p_c1_raw = b["model"].predict_proba(X_c1)[:, 1]
        else:
            p_c1_raw = b["model"].predict_proba(X_c1)[:, 1]
        icu_cals[b["name"]] = ProbabilityCalibrator(cfg.calibrator_type).fit(p_c1_raw, y_c1_icu)

    del X_tr, X_val, X_c2
    gc.collect()

    df_d3, _ = drop_clinical_panels(df_test, ["ABG", "Liver", "Coagulation"])
    df_part, is_deprived = apply_partial_hospital_panel_shift(df_test, ["ABG", "Liver", "Coagulation"], drop_prob=0.50, seed=seed_k)

    rows = []
    oof_dict: Dict[str, np.ndarray] = {
        "y_test": y_test,
        "y_icu": y_test_icu,
        "subject_id": subj_test,
        "is_deprived": is_deprived.astype(np.int32),
    }
    clean_auc = {}
    for scen_name, df_s, ood_lbl in [
        ("Clean", df_test, None),
        ("Drop_ABG_Liver_Coag", df_d3, None),
        ("Partial_Shift", df_part, is_deprived.astype(np.int32)),
    ]:
        X_s = fb.transform(df_s)
        for b in all_bundles:
            pc, u_cont, epi, trig = _predict_bundle(b, X_s)
            theta_s = b["dg"].theta_star_ if b.get("dg") is not None else 0.20
            m = evaluate_all_metrics(y_test, pc, u_cont, theta_star=theta_s)
            if scen_name == "Clean":
                clean_auc[b["name"]] = m["AUROC"]
                oof_dict[f"clean_p__{b['name']}"] = pc.astype(np.float32)
                oof_dict[f"clean_u__{b['name']}"] = u_cont.astype(np.float32)
                # ICU sensitivity
                if b["kind"] == "juco":
                    raw_p = _predict_juco_chunked(b["imp"], b["trf"], b["forest"], X_s, use_cqr=True, use_widths=True, width_cols=fb.last_col_indices_)["p1"]
                else:
                    raw_p = b["model"].predict_proba(X_s)[:, 1]
                pc_icu = icu_cals[b["name"]].transform(raw_p)
                m_icu = evaluate_all_metrics(y_test_icu, pc_icu, u_cont, theta_star=theta_s)
                rows.append({
                    "fold": k, "endpoint": "icu_mortality", "scenario": "Clean_ICU_Sens", "Model": b["name"],
                    **m_icu, "Delta_AUROC": 0.0, "Gate2_Trig": trig, "Epi_OOD_AUROC": float("nan"), "Train_s": 0.0,
                })
                oof_dict[f"icu_p__{b['name']}"] = pc_icu.astype(np.float32)
            elif scen_name == "Drop_ABG_Liver_Coag":
                oof_dict[f"drop3_p__{b['name']}"] = pc.astype(np.float32)
                oof_dict[f"drop3_u__{b['name']}"] = u_cont.astype(np.float32)
            elif scen_name == "Partial_Shift" and ood_lbl is not None:
                oof_dict[f"part_epi__{b['name']}"] = epi.astype(np.float32)

            rows.append({
                "fold": k, "endpoint": "inhosp_mortality", "scenario": scen_name, "Model": b["name"],
                **m, "Delta_AUROC": m["AUROC"] - clean_auc.get(b["name"], m["AUROC"]),
                "Gate2_Trig": trig,
                "Epi_OOD_AUROC": float(roc_auc_score(ood_lbl, epi)) if ood_lbl is not None else float("nan"),
                "Train_s": b["train_s"] if scen_name == "Clean" else 0.0,
            })

    pd.DataFrame(rows).to_csv(metrics_path, index=False)
    np.savez_compressed(oof_path, **oof_dict)
    meta = {
        "fold": k, "eta_frozen": float(eta_frozen), "gamma_frozen": float(gamma_frozen),
        "p1_fit_s": float(p1_s), "cal2_masked_picp": float(masked_picp["masked_picp"]),
        "fold_elapsed_s": float(time.time() - t0),
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"  [eICU Fold {k} DONE] total={meta['fold_elapsed_s']:.1f}s", flush=True)
    del all_bundles, imp
    gc.collect()


def _holm_bonferroni(pvals: List[float]) -> List[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=np.float64)
    prev = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, max(prev, (m - rank) * pvals[idx]))
        adj[idx] = val
        prev = val
    return adj.tolist()


def _format_mean_std(df: pd.DataFrame, group_cols: List[str], metric_cols: List[str]) -> pd.DataFrame:
    agg = []
    for keys, sub in df.groupby(group_cols, sort=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = {c: v for c, v in zip(group_cols, keys)}
        for mc in metric_cols:
            vals = sub[mc].dropna().to_numpy()
            if len(vals) == 0:
                row[f"{mc}_mean"] = float("nan")
                row[f"{mc}_std"] = float("nan")
            else:
                row[f"{mc}_mean"] = float(np.mean(vals))
                row[f"{mc}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        agg.append(row)
    return pd.DataFrame(agg)


def _run_oof_stats(
    oof_files: List[str],
    ref_model: str,
    out_csv: str,
    n_boot: int = 1000,
    seed: int = 42,
) -> pd.DataFrame:
    """Fast DeLong + 1,000-resample patient-clustered bootstrap sharing identical bootstrap indices across metrics."""
    if os.path.exists(out_csv):
        print(f"[Stats] Found existing {out_csv} — skipping recompute.", flush=True)
        return pd.read_csv(out_csv)
    loaded = [np.load(f, allow_pickle=True) for f in oof_files]
    y_all = np.concatenate([z["y_test"] for z in loaded])
    g_all = np.concatenate([z["subject_id"].astype(str) for z in loaded])
    dep_all = np.concatenate([z["is_deprived"] for z in loaded])

    models = sorted({k.split("clean_p__")[1] for k in loaded[0].files if k.startswith("clean_p__") and k.split("clean_p__")[1] != ref_model})
    all_models = [ref_model] + models

    clean_p = {m: np.concatenate([z[f"clean_p__{m}"] for z in loaded]).astype(np.float64) for m in all_models}
    clean_u = {m: np.concatenate([z[f"clean_u__{m}"] for z in loaded]).astype(np.float64) for m in all_models}
    drop3_p = {m: np.concatenate([z[f"drop3_p__{m}"] for z in loaded]).astype(np.float64) for m in all_models}
    part_epi = {m: np.concatenate([z[f"part_epi__{m}"] for z in loaded]).astype(np.float64) for m in all_models}

    # Precompute patient-clustered groups once
    _, inv = np.unique(g_all, return_inverse=True)
    order = np.argsort(inv)
    sorted_inv = inv[order]
    splits = np.flatnonzero(np.diff(sorted_inv)) + 1
    patient_rows = np.split(order, splits)
    n_pat = len(patient_rows)

    rng = np.random.RandomState(seed)

    # Compute point deltas + 1000 paired bootstrap deltas across key metrics (streaming idx -> ~1MB RAM)
    metrics_spec: List[Tuple[str, Dict[str, np.ndarray], Callable[[np.ndarray, np.ndarray], float]]] = [
        ("AUPRC", clean_p, lambda y, s: float(average_precision_score(y, s))),
        ("Brier", clean_p, lambda y, s: float(brier_score_loss(y, s))),
        ("ECE_unif", clean_p, lambda y, s: binary_ece_uniform(y, s, 15)),
        ("Drop3_ECE_unif", drop3_p, lambda y, s: binary_ece_uniform(y, s, 15)),
    ]

    deltas_store: Dict[str, Dict[str, np.ndarray]] = {
        m: {ms[0]: np.empty(n_boot, dtype=np.float64) for ms in metrics_spec}
        for m in models
    }
    for m in models:
        deltas_store[m]["AURC_Brier"] = np.empty(n_boot, dtype=np.float64)
        deltas_store[m]["Panel_OOD_AUROC"] = np.empty(n_boot, dtype=np.float64)

    for b_idx in range(n_boot):
        chosen = rng.randint(0, n_pat, size=n_pat)
        idx = np.concatenate([patient_rows[c] for c in chosen])
        yb = y_all[idx]
        db = dep_all[idx]
        ref_vals = {name: fn(yb, arr[ref_model][idx]) for name, arr, fn in metrics_spec}
        ref_aurc = selective_brier_aurc(yb, clean_p[ref_model][idx], clean_u[ref_model][idx])
        ref_ood = float(roc_auc_score(db, part_epi[ref_model][idx]))
        for m in models:
            for name, arr, fn in metrics_spec:
                deltas_store[m][name][b_idx] = ref_vals[name] - fn(yb, arr[m][idx])
            deltas_store[m]["AURC_Brier"][b_idx] = ref_aurc - selective_brier_aurc(yb, clean_p[m][idx], clean_u[m][idx])
            deltas_store[m]["Panel_OOD_AUROC"][b_idx] = ref_ood - float(roc_auc_score(db, part_epi[m][idx]))

    rows = []
    raw_auroc_p = []
    for m in models:
        auc_r, auc_m, z_dl, p_dl = fast_delong_test(y_all, clean_p[ref_model], clean_p[m])
        raw_auroc_p.append(p_dl)
        row: Dict = {
            "Comparator": m,
            "OOF_AUROC_Ref": round(auc_r, 4),
            "OOF_AUROC_Comp": round(auc_m, 4),
            "AUROC_Delta": round(auc_r - auc_m, 4),
            "DeLong_z": round(z_dl, 2),
            "AUROC_p_raw": p_dl,
        }
        for mname in ["AUPRC", "Brier", "ECE_unif", "AURC_Brier", "Drop3_ECE_unif", "Panel_OOD_AUROC"]:
            ds = deltas_store[m][mname]
            lo, hi = np.percentile(ds, [2.5, 97.5])
            p_two = 2.0 * min(float(np.mean(ds <= 0.0)), float(np.mean(ds >= 0.0)))
            row[f"{mname}_Delta"] = round(float(np.mean(ds)), 4)
            row[f"{mname}_CI95"] = f"[{lo:+.4f}, {hi:+.4f}]"
            row[f"{mname}_p_raw"] = max(p_two, 1.0 / n_boot)
        rows.append(row)

    df_stats = pd.DataFrame(rows)
    df_stats["AUROC_p_Holm"] = _holm_bonferroni(df_stats["AUROC_p_raw"].tolist())
    for mname in ["AUPRC", "Brier", "ECE_unif", "AURC_Brier", "Drop3_ECE_unif", "Panel_OOD_AUROC"]:
        df_stats[f"{mname}_p_Holm"] = _holm_bonferroni(df_stats[f"{mname}_p_raw"].tolist())

    df_stats.to_csv(out_csv, index=False)
    print(f"[Stats] Saved {out_csv} ({len(df_stats)} comparators, {n_boot} clustered boots).", flush=True)
    return df_stats


def aggregate_and_report(cfg: JUCOv2Config, df_eicu: pd.DataFrame, ckpt_dir: str, out_dir: str) -> None:
    """Aggregate all MIMIC, Zero-Shot eICU, eICU CV CSVs and compute Part 4 statistical tests."""
    # 1. MIMIC 5-Fold Aggregation
    mimic_metric_files = [os.path.join(ckpt_dir, f"mimic_fold_{k}_metrics.csv") for k in range(cfg.n_folds)]
    df_m_all = pd.concat([pd.read_csv(f) for f in mimic_metric_files], ignore_index=True)
    key_cols = ["AUROC", "AUPRC", "Brier", "NLL", "ECE_unif", "ECE_adapt", "Cal_Intercept", "Cal_Slope",
                "AURC_Brier", "AURC_NLL", "AURC_Cost", "Sel_AUROC@90", "Sel_AUROC@80", "Delta_AUROC",
                "Gate2_Trig", "Epi_OOD_AUROC", "Tail_OOD_AUROC", "Train_s"]

    df_m_clean = _format_mean_std(df_m_all[df_m_all["scenario"] == "Clean"], ["Model"], key_cols)
    df_m_mnar = _format_mean_std(df_m_all[df_m_all["suite"].isin(["clean", "mnar"])], ["scenario", "Model"], key_cols)
    df_m_panel = _format_mean_std(df_m_all[df_m_all["suite"].isin(["clean", "panel", "ood"])], ["scenario", "Model"], key_cols)

    df_m_clean.to_csv(os.path.join(out_dir, "mimic_5fold_clean.csv"), index=False)
    df_m_mnar.to_csv(os.path.join(out_dir, "mimic_5fold_mnar.csv"), index=False)
    df_m_panel.to_csv(os.path.join(out_dir, "mimic_5fold_panels.csv"), index=False)

    # 2. Zero-Shot MIMIC -> eICU External Validation
    zs_files = [os.path.join(ckpt_dir, f"mimic_fold_{k}_eicu_zs.npz") for k in range(cfg.n_folds)]
    zs_loaded = [np.load(f, allow_pickle=False) for f in zs_files]
    y_e = df_eicu["mortality"].to_numpy(dtype=np.int32)
    g_e = df_eicu["subject_id"].to_numpy()
    zs_models = sorted({k.split("p__")[1] for k in zs_loaded[0].files if k.startswith("p__")})

    # Patient-disjoint 15% recal / 85% eval split on eICU for Platt recalibrated transfer
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.85, random_state=cfg.seed)
    _, inv_e = np.unique(g_e, return_inverse=True)
    pat_y = pd.DataFrame({"g": inv_e, "y": y_e}).groupby("g")["y"].max().to_numpy()
    rec_pat, ev_pat = next(sss.split(np.arange(len(pat_y)), pat_y))
    rec_mask = np.isin(inv_e, rec_pat)
    ev_mask = ~rec_mask

    zs_rows = []
    for m in zs_models:
        fold_ps = np.stack([z[f"p__{m}"] for z in zs_loaded], axis=0).astype(np.float64)
        fold_us = np.stack([z[f"u__{m}"] for z in zs_loaded], axis=0).astype(np.float64)
        fold_epis = np.stack([z[f"epi__{m}"] for z in zs_loaded], axis=0).astype(np.float64)
        p_ens = np.mean(fold_ps, axis=0)
        u_ens = np.mean(fold_us, axis=0)
        epi_ens = np.mean(fold_epis, axis=0)

        tau_keys = [z[f"tau_epi__{m}"][0] for z in zs_loaded if f"tau_epi__{m}" in z.files]
        trig_rate = float(np.mean(epi_ens > np.mean(tau_keys))) if tau_keys else float("nan")

        m_raw = evaluate_all_metrics(y_e, p_ens, u_ens, theta_star=0.20)
        zs_rows.append({"Transfer_Mode": "Raw_ZeroShot_All_130k", "Model": m, **{k: round(v, 4) for k, v in m_raw.items()}, "Gate2_Trig": round(trig_rate, 4)})

        # Recalibrated (15% eICU fit -> 85% patient-disjoint eval)
        cal_rec = ProbabilityCalibrator("platt").fit(p_ens[rec_mask], y_e[rec_mask])
        p_rec_ev = cal_rec.transform(p_ens[ev_mask])
        m_rec = evaluate_all_metrics(y_e[ev_mask], p_rec_ev, u_ens[ev_mask], theta_star=0.20)
        zs_rows.append({"Transfer_Mode": "Platt_15pct_Recal_85pct_Eval", "Model": m, **{k: round(v, 4) for k, v in m_rec.items()}, "Gate2_Trig": round(trig_rate, 4)})

        # Per-fold mean+-std summary on Raw ZeroShot
        fold_aucs = [roc_auc_score(y_e, fold_ps[f_i]) for f_i in range(cfg.n_folds)]
        fold_eces = [binary_ece_uniform(y_e, fold_ps[f_i], 15) for f_i in range(cfg.n_folds)]
        zs_rows.append({
            "Transfer_Mode": "SingleFold_MeanStd_130k",
            "Model": m,
            "AUROC": round(float(np.mean(fold_aucs)), 4),
            "AUPRC": round(float(np.mean([average_precision_score(y_e, fold_ps[f_i]) for f_i in range(cfg.n_folds)])), 4),
            "Brier": round(float(np.mean([brier_score_loss(y_e, fold_ps[f_i]) for f_i in range(cfg.n_folds)])), 4),
            "ECE_unif": round(float(np.mean(fold_eces)), 4),
            "Gate2_Trig": round(trig_rate, 4),
        })
    pd.DataFrame(zs_rows).to_csv(os.path.join(out_dir, "eicu_zeroshot.csv"), index=False)

    # 3. eICU 5-Fold Internal CV Aggregation
    eicu_metric_files = [os.path.join(ckpt_dir, f"eicu_fold_{k}_metrics.csv") for k in range(cfg.n_folds)]
    df_e_all = pd.concat([pd.read_csv(f) for f in eicu_metric_files], ignore_index=True)
    e_cols = ["AUROC", "AUPRC", "Brier", "NLL", "ECE_unif", "ECE_adapt", "Cal_Intercept", "Cal_Slope",
              "AURC_Brier", "AURC_NLL", "Sel_AUROC@90", "Delta_AUROC", "Gate2_Trig", "Epi_OOD_AUROC", "Train_s"]
    df_e_inh = _format_mean_std(df_e_all[df_e_all["endpoint"] == "inhosp_mortality"], ["scenario", "Model"], e_cols)
    df_e_icu = _format_mean_std(df_e_all[df_e_all["endpoint"] == "icu_mortality"], ["scenario", "Model"], e_cols)
    df_e_inh.to_csv(os.path.join(out_dir, "eicu_5fold_inhosp.csv"), index=False)
    df_e_icu.to_csv(os.path.join(out_dir, "eicu_5fold_icu_sens.csv"), index=False)

    # 4. Runtime Summary
    m_metas = [json.load(open(os.path.join(ckpt_dir, f"mimic_fold_{k}_meta.json"))) for k in range(cfg.n_folds)]
    e_metas = [json.load(open(os.path.join(ckpt_dir, f"eicu_fold_{k}_meta.json"))) for k in range(cfg.n_folds)]
    rt_rows = [{"cohort": "MIMIC-IV", **mm} for mm in m_metas] + [{"cohort": "eICU", **em} for em in e_metas]
    pd.DataFrame(rt_rows).to_csv(os.path.join(out_dir, "runtime_summary.csv"), index=False)

    # 5. Fast Sun-Xu DeLong + 1,000-resample patient-clustered paired bootstrap + Holm-Bonferroni
    mimic_oofs = [os.path.join(ckpt_dir, f"mimic_fold_{k}_oof.npz") for k in range(cfg.n_folds)]
    eicu_oofs = [os.path.join(ckpt_dir, f"eicu_fold_{k}_oof.npz") for k in range(cfg.n_folds)]
    _run_oof_stats(mimic_oofs, "JUCO-v2 (DualGate-DW)", os.path.join(out_dir, "stats_mimic_delong_and_bootstrap.csv"), n_boot=1000, seed=cfg.seed)
    _run_oof_stats(eicu_oofs, "JUCO-v2 (DualGate-DW)", os.path.join(out_dir, "stats_eicu_delong_and_bootstrap.csv"), n_boot=1000, seed=cfg.seed + 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["mimic", "eicu", "aggregate", "all"], default="all")
    parser.add_argument("--folds", type=int, nargs="*", default=None)
    args = parser.parse_args()

    cfg = JUCOv2Config()
    out_dir = os.path.join(BASE_DIR, "results", "stage3b")
    ckpt_dir = os.path.join(out_dir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    cfg.output_dir = out_dir

    t_start = time.time()
    df_mimic = load_mimic_trackB(cfg) if args.phase in ("mimic", "all") else None
    df_eicu = load_eicu_trackB(cfg)

    fold_list = args.folds if args.folds is not None else list(range(cfg.n_folds))

    if args.phase in ("mimic", "all"):
        assert df_mimic is not None
        y_m = df_mimic["mortality"].to_numpy(dtype=np.int32)
        g_m = df_mimic["subject_id"].to_numpy()
        m_folds = make_outer_folds(y_m, g_m, n_splits=cfg.n_folds, seed=cfg.seed)
        for k in fold_list:
            run_mimic_fold(k, cfg, df_mimic, df_eicu, m_folds, ckpt_dir)

    if args.phase in ("eicu", "all"):
        # Compute frozen median (eta*, gamma*) from completed MIMIC folds
        metas = [json.load(open(os.path.join(ckpt_dir, f"mimic_fold_{k}_meta.json"))) for k in range(cfg.n_folds)]
        eta_frozen = float(np.median([m["eta"] for m in metas]))
        gamma_frozen = float(np.median([m["gamma"] for m in metas]))
        y_e = df_eicu["mortality"].to_numpy(dtype=np.int32)
        g_e = df_eicu["subject_id"].to_numpy()
        e_folds = make_outer_folds(y_e, g_e, n_splits=cfg.n_folds, seed=cfg.seed + 100)
        for k in fold_list:
            run_eicu_fold(k, cfg, df_eicu, e_folds, eta_frozen, gamma_frozen, ckpt_dir)

    if args.phase in ("aggregate", "all"):
        aggregate_and_report(cfg, df_eicu, ckpt_dir, out_dir)

    print(f"\n[Stage 3B phase={args.phase} COMPLETED in {time.time() - t_start:.1f}s]", flush=True)


if __name__ == "__main__":
    main()
