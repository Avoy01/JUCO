"""Stage 3A Execution Runner:
1. ETL + MIMIC-IV vs eICU Parity Audit (cached)
2. Track B Fold 1 Sanity Benchmark (Clean + Drop ABG+Liver+Coag + Panel-Dropout OOD)
3. Track A Diagnostic Bridge (Fold 1: A-0 -> A-5)
"""

from __future__ import annotations

import os
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

SCRIPTS_DIR = os.path.abspath(os.path.dirname(__file__))
BASE_DIR = os.path.abspath(os.path.join(SCRIPTS_DIR, ".."))
for _p in (BASE_DIR, SCRIPTS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from juco_v2.baselines import (
    FiveSeedLGBMEnsemble,
    TunedCatBoost,
    TunedExtraTrees,
    TunedLightGBM,
    TunedXGBoost,
)
from juco_v2.config import JUCOv2Config
from juco_v2.etl import (
    load_eicu_trackB,
    load_mimic_legacy_trackA,
    load_mimic_trackB,
    run_etl_parity_audit,
)
from juco_v2.metrics import evaluate_all_metrics, fast_delong_test, selective_brier_aurc
from juco_v2.optimizer import NestedFuzzyOptimizer
from juco_v2.phase1_cqr import UnbiasedCQRImputer
from juco_v2.phase2_fuzzy import AsymmetricTrapezoidTransformer
from juco_v2.phase3_forest import FuzzyDecisionForestV2
from juco_v2.phase4_abstention import DecomposedAbstentionProtocol, ProbabilityCalibrator
from juco_v2.splitting import FoldFeatureBuilder, four_way_inner_split, make_outer_folds
from juco_v2.stress import (
    apply_partial_hospital_panel_shift,
    apply_test_time_mnar_dropout,
    drop_clinical_panels,
)


def run_trackB_fold1_benchmark(cfg: JUCOv2Config, df_mimic: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict]:
    """Run clean Track B MIMIC-IV Fold 1 sanity benchmark + Drop ABG+Liver+Coag + Partial-Hospital OOD."""
    print("\n" + "=" * 75, flush=True)
    print("  TRACK B FOLD 1 BENCHMARK (Clean MIMIC-IV + Panel Dropout + OOD)", flush=True)
    print("=" * 75, flush=True)

    y_all = df_mimic["mortality"].to_numpy(dtype=np.int32)
    g_all = df_mimic["subject_id"].to_numpy()
    folds = make_outer_folds(y_all, g_all, n_splits=cfg.n_folds, seed=cfg.seed)
    outer_tr_idx, outer_te_idx = folds[0]
    inner = four_way_inner_split(y_all[outer_tr_idx], g_all[outer_tr_idx], ratios=cfg.inner_ratios, seed=cfg.seed)

    df_tr = df_mimic.iloc[outer_tr_idx[inner["tr"]]].reset_index(drop=True)
    df_val = df_mimic.iloc[outer_tr_idx[inner["val"]]].reset_index(drop=True)
    df_cal1 = df_mimic.iloc[outer_tr_idx[inner["cal1"]]].reset_index(drop=True)
    df_cal2 = df_mimic.iloc[outer_tr_idx[inner["cal2"]]].reset_index(drop=True)
    df_test_clean = df_mimic.iloc[outer_te_idx].reset_index(drop=True)

    y_tr = df_tr["mortality"].to_numpy(dtype=np.int32)
    y_val = df_val["mortality"].to_numpy(dtype=np.int32)
    y_cal1 = df_cal1["mortality"].to_numpy(dtype=np.int32)
    y_cal2 = df_cal2["mortality"].to_numpy(dtype=np.int32)
    y_test = df_test_clean["mortality"].to_numpy(dtype=np.int32)

    # Consistent generic MCAR on D_cal2 (beta=0.0, updates *_count and *_missing consistently!)
    df_cal2_mcar = apply_test_time_mnar_dropout(df_cal2, df_tr, rate=cfg.abstain_mcar_rate, beta=0.0, seed=cfg.seed + 77)

    # Corrupted test scenarios (zero training corruption!)
    df_test_drop3, _ = drop_clinical_panels(df_test_clean, ["ABG", "Liver", "Coagulation"])
    df_test_partial, is_panel_deprived = apply_partial_hospital_panel_shift(
        df_test_clean, ["ABG", "Liver", "Coagulation"], drop_prob=0.50, seed=cfg.seed
    )

    fb = FoldFeatureBuilder(min_indicator_miss_rate=cfg.min_indicator_miss_rate).fit(df_tr)
    X_tr = fb.transform(df_tr)
    X_val = fb.transform(df_val)
    X_cal1 = fb.transform(df_cal1)
    X_cal2 = fb.transform(df_cal2)
    X_cal2_mcar = fb.transform(df_cal2_mcar)
    X_te_clean = fb.transform(df_test_clean)
    X_te_drop3 = fb.transform(df_test_drop3)
    X_te_part = fb.transform(df_test_partial)
    print(f"[Features] {X_tr.shape[1]} total features; splits: tr={len(y_tr)}, val={len(y_val)}, cal1={len(y_cal1)}, cal2={len(y_cal2)}, test={len(y_test)}", flush=True)

    # Phase 1: Unbiased CQR Imputer (fit once!)
    t_p1 = time.time()
    imp = UnbiasedCQRImputer(cfg).fit(X_tr, X_val, X_cal1, fb.col_analyte_, fb.impute_target_mask_, verbose=True)
    masked_picp = imp.evaluate_masked_picp(X_cal2)
    p1_time = time.time() - t_p1
    print(f"[Phase 1 Held-Out Analyte PICP on D_cal2] PICP={masked_picp['masked_picp']:.4f}, mean_width={masked_picp['mean_width_iqr']:.3f} IQR ({p1_time:.1f}s)", flush=True)

    L_tr, M_tr, U_tr = imp.predict_intervals(X_tr)
    L_val, M_val, U_val = imp.predict_intervals(X_val)
    L_c1, M_c1, U_c1 = imp.predict_intervals(X_cal1)
    L_c2, M_c2, U_c2 = imp.predict_intervals(X_cal2)
    L_c2m, M_c2m, U_c2m = imp.predict_intervals(X_cal2_mcar)
    L_tec, M_tec, U_tec = imp.predict_intervals(X_te_clean)
    L_ted, M_ted, U_ted = imp.predict_intervals(X_te_drop3)
    L_tep, M_tep, U_tep = imp.predict_intervals(X_te_part)

    # Nested 2D DE for (eta, gamma)
    opt = NestedFuzzyOptimizer(cfg)
    de_params = opt.optimize(X_tr, L_tr, M_tr, U_tr, y_tr, X_val, L_val, M_val, U_val, y_val, criterion="hellinger", verbose=True)

    clean_rows = []
    drop_rows = []
    ood_rows = []
    test_preds_clean = {}

    def _eval_and_record(
        name: str,
        p1_cal1: np.ndarray,
        p1_clean: np.ndarray,
        p1_drop: np.ndarray,
        p1_part: np.ndarray,
        unc_clean: np.ndarray,
        unc_drop: np.ndarray,
        unc_part_ood: np.ndarray,
        fit_time_s: float,
        theta_star: float = 0.20,
    ):
        cal = ProbabilityCalibrator(cfg.calibrator_type).fit(p1_cal1, y_cal1)
        pc = cal.transform(p1_clean)
        pd_ = cal.transform(p1_drop)
        test_preds_clean[name] = pc

        mc = evaluate_all_metrics(y_test, pc, unc_clean, theta_star=theta_star)
        md = evaluate_all_metrics(y_test, pd_, unc_drop, theta_star=theta_star)
        ood_auc = float(roc_auc_score(is_panel_deprived.astype(int), unc_part_ood))

        clean_rows.append({"Model": name, **{k: round(v, 4) for k, v in mc.items()}, "Train_s": round(fit_time_s, 1)})
        drop_rows.append({
            "Model": name,
            "AUROC": round(md["AUROC"], 4),
            "Delta_AUROC": round(md["AUROC"] - mc["AUROC"], 4),
            "AUPRC": round(md["AUPRC"], 4),
            "Brier": round(md["Brier"], 4),
            "ECE_unif": round(md["ECE_unif"], 4),
            "AURC_Brier": round(md["AURC_Brier"], 4),
            "AURC_NLL": round(md["AURC_NLL"], 4),
            "Sel_AUROC@90": round(md["Sel_AUROC@90"], 4),
            "Sel_AUROC@80": round(md["Sel_AUROC@80"], 4),
        })
        ood_rows.append({"Model": name, "Panel_OOD_AUROC": round(ood_auc, 4)})
        print(
            f"  {name:<42s} Clean AUROC={mc['AUROC']:.4f} AUPRC={mc['AUPRC']:.4f} ECE={mc['ECE_unif']:.4f} AURC_B={mc['AURC_Brier']:.4f} "
            f"| Drop3 AUROC={md['AUROC']:.4f} ({md['AUROC']-mc['AUROC']:+.4f}) | OOD_AUC={ood_auc:.4f} ({fit_time_s:.1f}s)",
            flush=True,
        )

    def _fit_and_eval_juco(
        label: str,
        eta: float,
        gamma: float,
        criterion: str = "hellinger",
        split_mode: str = "quantile",
        max_depth: int = 14,
        min_leaf_samples: int = 15,
        n_trees: int = 300,
        use_crisp_median: bool = False,
        eval_abstention_modes: List[Tuple[str, bool, bool]] = (("Calib", True, False),),
    ):
        tf0 = time.time()
        if use_crisp_median:
            trf = AsymmetricTrapezoidTransformer(eta=0.02)
            a_t, b_t, c_t, d_t, fz_t = trf.transform(M_tr, M_tr, M_tr, M_tr)
            a_c1, b_c1, c_c1, d_c1, fz_c1 = trf.transform(M_c1, M_c1, M_c1, M_c1)
            a_c2, b_c2, c_c2, d_c2, fz_c2 = trf.transform(M_c2, M_c2, M_c2, M_c2)
            a_c2m, b_c2m, c_c2m, d_c2m, fz_c2m = trf.transform(M_c2m, M_c2m, M_c2m, M_c2m)
            a_tec, b_tec, c_tec, d_tec, fz_tec = trf.transform(M_tec, M_tec, M_tec, M_tec)
            a_ted, b_ted, c_ted, d_ted, fz_ted = trf.transform(M_ted, M_ted, M_ted, M_ted)
            a_tep, b_tep, c_tep, d_tep, fz_tep = trf.transform(M_tep, M_tep, M_tep, M_tep)
        else:
            trf = AsymmetricTrapezoidTransformer(eta=eta)
            a_t, b_t, c_t, d_t, fz_t = trf.transform(X_tr, L_tr, M_tr, U_tr)
            a_c1, b_c1, c_c1, d_c1, fz_c1 = trf.transform(X_cal1, L_c1, M_c1, U_c1)
            a_c2, b_c2, c_c2, d_c2, fz_c2 = trf.transform(X_cal2, L_c2, M_c2, U_c2)
            a_c2m, b_c2m, c_c2m, d_c2m, fz_c2m = trf.transform(X_cal2_mcar, L_c2m, M_c2m, U_c2m)
            a_tec, b_tec, c_tec, d_tec, fz_tec = trf.transform(X_te_clean, L_tec, M_tec, U_tec)
            a_ted, b_ted, c_ted, d_ted, fz_ted = trf.transform(X_te_drop3, L_ted, M_ted, U_ted)
            a_tep, b_tep, c_tep, d_tep, fz_tep = trf.transform(X_te_part, L_tep, M_tep, U_tep)

        forest = FuzzyDecisionForestV2(
            n_trees=n_trees,
            max_depth=max_depth,
            min_leaf_samples=min_leaf_samples,
            subsample_ratio=cfg.subsample_ratio,
            mtry_mode=cfg.mtry_mode,
            n_quantiles=cfg.n_extra_cuts if split_mode == "extra" else cfg.n_quantiles,
            split_mode=split_mode,
            criterion=criterion,
            eta=eta,
            gamma=gamma,
            laplace_alpha=cfg.laplace_alpha,
            active_weight_eps=cfg.active_weight_eps,
            seed=cfg.seed,
        ).fit(a_t, b_t, c_t, d_t, fz_t, y_tr)
        fit_s = time.time() - tf0

        out_c1 = forest.predict_full(a_c1, b_c1, c_c1, d_c1, fz_c1)
        out_c2 = forest.predict_full(a_c2, b_c2, c_c2, d_c2, fz_c2)
        out_c2m = forest.predict_full(a_c2m, b_c2m, c_c2m, d_c2m, fz_c2m)
        out_tec = forest.predict_full(a_tec, b_tec, c_tec, d_tec, fz_tec)
        out_ted = forest.predict_full(a_ted, b_ted, c_ted, d_ted, fz_ted)
        out_tep = forest.predict_full(a_tep, b_tep, c_tep, d_tep, fz_tep)

        cal = ProbabilityCalibrator(cfg.calibrator_type).fit(out_c1["p1"], y_cal1)
        pc_c1 = cal.transform(out_c1["p1"])
        pc_c2 = cal.transform(out_c2["p1"])
        pc_c2m = cal.transform(out_c2m["p1"])
        pc_tec = cal.transform(out_tec["p1"])
        pc_ted = cal.transform(out_ted["p1"])
        pc_tep = cal.transform(out_tep["p1"])

        for suffix, do_calib, use_dw in eval_abstention_modes:
            proto = DecomposedAbstentionProtocol(lambda_route=0.0, lambda_var=0.0, use_dw_route=use_dw)
            proto.fit_standardizer(pc_c1, out_c1)
            if do_calib and not use_crisp_median:
                lr, lv = proto.calibrate_weights_on_cal2(
                    pc_c2, out_c2, y_cal2, pc_c2m, out_c2m, y_cal2, selective_brier_aurc
                )
                tag = f"{label} [{suffix}: lr={lr:.2f},lv={lv:.2f}]"
            else:
                tag = f"{label} [{suffix}]"

            u_c2 = proto.score(pc_c2, out_c2)
            theta_s, _ = proto.calibrate_operating_and_tau(pc_c2, y_cal2, u_c2)
            u_tec = proto.score(pc_tec, out_tec)
            u_ted = proto.score(pc_ted, out_ted)
            u_tep_route = out_tep["dw_route_entropy"] if use_dw else out_tep["route_entropy"]
            if not do_calib:
                # For lr=0 baseline, OOD detector is pure predictive risk
                u_tep_ood = pc_tep * (1.0 - pc_tep)
            else:
                u_tep_ood = u_tep_route

            _eval_and_record(
                tag, out_c1["p1"], out_tec["p1"], out_ted["p1"], out_tep["p1"],
                u_tec, u_ted, u_tep_ood, fit_s, theta_star=theta_s,
            )
            if do_calib and not use_crisp_median:
                u_tep_comp = proto.score(pc_tep, out_tep)
                ood_comp = float(roc_auc_score(is_panel_deprived.astype(int), u_tep_comp))
                print(f"      -> composite U_JUCO OOD_AUROC = {ood_comp:.4f} (route-only = {ood_rows[-1]['Panel_OOD_AUROC']:.4f})", flush=True)

        return fit_s

    print("\n--- JUCO-v2 Variants ---", flush=True)
    t_hel = _fit_and_eval_juco(
        "JUCO-v2 (Hellinger, DE, d=14)", de_params["eta"], de_params["gamma"],
        "hellinger", "quantile", 14, 15, 300, False,
        eval_abstention_modes=[("lr=0", False, False), ("RouteCalib", True, False), ("DW-RouteCalib", True, True)],
    )
    _fit_and_eval_juco(
        "JUCO-v2 (IG, Fixed, d=14)", cfg.eta_default, cfg.gamma_default,
        "ig", "quantile", 14, 15, 300, False,
        eval_abstention_modes=[("RouteCalib", True, False)],
    )
    _fit_and_eval_juco(
        "JUCO-v2 (Extra-Fuzzy, Hellinger, d=18)", de_params["eta"], de_params["gamma"],
        "hellinger", "extra", 18, 10, 300, False,
        eval_abstention_modes=[("RouteCalib", True, False)],
    )
    if t_hel < 45.0:
        _fit_and_eval_juco(
            "JUCO-v2 (Hellinger, DE, d=18, nmin=10)", de_params["eta"], de_params["gamma"],
            "hellinger", "quantile", 18, 10, 300, False,
            eval_abstention_modes=[("RouteCalib", True, False)],
        )
    _fit_and_eval_juco(
        "Crisp Forest V2 (Median, No Fuzzy)", cfg.eta_default, cfg.gamma_default,
        "hellinger", "quantile", 14, 15, 300, True,
        eval_abstention_modes=[("lr=0", False, False)],
    )

    print("\n--- Tuned Proper-Scoring Baselines ---", flush=True)
    tb = time.time()
    m_lgb = TunedLightGBM(seed=cfg.seed, n_jobs=cfg.n_jobs).fit(X_tr, y_tr, X_val, y_val)
    fit_s = time.time() - tb
    p_c1 = m_lgb.predict_proba(X_cal1)[:, 1]
    p_tec = m_lgb.predict_proba(X_te_clean)[:, 1]
    p_ted = m_lgb.predict_proba(X_te_drop3)[:, 1]
    p_tep = m_lgb.predict_proba(X_te_part)[:, 1]
    cal_l = ProbabilityCalibrator(cfg.calibrator_type).fit(p_c1, y_cal1)
    pc_tec, pc_ted, pc_tep = cal_l.transform(p_tec), cal_l.transform(p_ted), cal_l.transform(p_tep)
    _eval_and_record("TunedLightGBM", p_c1, p_tec, p_ted, p_tep, pc_tec * (1 - pc_tec), pc_ted * (1 - pc_ted), pc_tep * (1 - pc_tep), fit_s)

    tb = time.time()
    m_xgb = TunedXGBoost(seed=cfg.seed, n_jobs=cfg.n_jobs).fit(X_tr, y_tr, X_val, y_val)
    fit_s = time.time() - tb
    p_c1 = m_xgb.predict_proba(X_cal1)[:, 1]
    p_tec = m_xgb.predict_proba(X_te_clean)[:, 1]
    p_ted = m_xgb.predict_proba(X_te_drop3)[:, 1]
    p_tep = m_xgb.predict_proba(X_te_part)[:, 1]
    cal_x = ProbabilityCalibrator(cfg.calibrator_type).fit(p_c1, y_cal1)
    pc_tec, pc_ted, pc_tep = cal_x.transform(p_tec), cal_x.transform(p_ted), cal_x.transform(p_tep)
    _eval_and_record("TunedXGBoost", p_c1, p_tec, p_ted, p_tep, pc_tec * (1 - pc_tec), pc_ted * (1 - pc_ted), pc_tep * (1 - pc_tep), fit_s)

    tb = time.time()
    m_cat = TunedCatBoost(seed=cfg.seed, n_jobs=cfg.n_jobs).fit(X_tr, y_tr, X_val, y_val)
    fit_s = time.time() - tb
    p_c1 = m_cat.predict_proba(X_cal1)[:, 1]
    p_tec, _, unc_tec_cat = m_cat.predict_uncertainty(X_te_clean)
    p_ted, _, unc_ted_cat = m_cat.predict_uncertainty(X_te_drop3)
    p_tep, know_tep_cat, _ = m_cat.predict_uncertainty(X_te_part)
    _eval_and_record("TunedCatBoost (VE Unc)", p_c1, p_tec, p_ted, p_tep, unc_tec_cat, unc_ted_cat, know_tep_cat, fit_s)

    tb = time.time()
    m_ens = FiveSeedLGBMEnsemble(seed=cfg.seed, n_jobs=cfg.n_jobs).fit(X_tr, y_tr, X_val, y_val)
    fit_s = time.time() - tb
    p_c1 = m_ens.predict_proba(X_cal1)[:, 1]
    pr_tec, std_tec = m_ens.predict_proba_and_std(X_te_clean)
    pr_ted, std_ted = m_ens.predict_proba_and_std(X_te_drop3)
    pr_tep, std_tep = m_ens.predict_proba_and_std(X_te_part)
    cal_e = ProbabilityCalibrator(cfg.calibrator_type).fit(p_c1, y_cal1)
    pc_tec = cal_e.transform(pr_tec[:, 1])
    pc_ted = cal_e.transform(pr_ted[:, 1])
    _eval_and_record(
        "5-Seed LGBM Ensemble", p_c1, pr_tec[:, 1], pr_ted[:, 1], pr_tep[:, 1],
        pc_tec * (1 - pc_tec) + std_tec, pc_ted * (1 - pc_ted) + std_ted, std_tep, fit_s,
    )

    tb = time.time()
    m_et = TunedExtraTrees(seed=cfg.seed, n_jobs=cfg.n_jobs).fit(X_tr, y_tr, X_val, y_val)
    fit_s = time.time() - tb
    p_c1 = m_et.predict_proba(X_cal1)[:, 1]
    p_tec = m_et.predict_proba(X_te_clean)[:, 1]
    p_ted = m_et.predict_proba(X_te_drop3)[:, 1]
    p_tep = m_et.predict_proba(X_te_part)[:, 1]
    std_tec_et = m_et.predict_std(X_te_clean)
    std_ted_et = m_et.predict_std(X_te_drop3)
    std_tep_et = m_et.predict_std(X_te_part)
    cal_et = ProbabilityCalibrator(cfg.calibrator_type).fit(p_c1, y_cal1)
    pc_tec = cal_et.transform(p_tec)
    pc_ted = cal_et.transform(p_ted)
    _eval_and_record(
        "TunedExtraTrees", p_c1, p_tec, p_ted, p_tep,
        pc_tec * (1 - pc_tec) + std_tec_et, pc_ted * (1 - pc_ted) + std_ted_et, std_tep_et, fit_s,
    )

    df_clean = pd.DataFrame(clean_rows)
    df_drop = pd.DataFrame(drop_rows)
    df_ood = pd.DataFrame(ood_rows)

    df_clean.to_csv(os.path.join(cfg.output_dir, "trackB_fold1_clean.csv"), index=False)
    df_drop.to_csv(os.path.join(cfg.output_dir, "trackB_fold1_drop3.csv"), index=False)
    df_ood.to_csv(os.path.join(cfg.output_dir, "trackB_fold1_ood.csv"), index=False)

    juco_keys = [k for k in test_preds_clean if k.startswith("JUCO-v2")]
    if juco_keys:
        best_j = max(juco_keys, key=lambda k: roc_auc_score(y_test, test_preds_clean[k]))
        print(f"\n--- Fast DeLong Test on Track B Fold 1 ({best_j} vs Baselines) ---", flush=True)
        for bname in ["TunedLightGBM", "TunedXGBoost", "TunedCatBoost (VE Unc)", "5-Seed LGBM Ensemble", "TunedExtraTrees"]:
            if bname in test_preds_clean:
                a1, a2, z, p = fast_delong_test(y_test, test_preds_clean[best_j], test_preds_clean[bname])
                print(f"  vs {bname:<24s}: {a1:.4f} vs {a2:.4f} (delta={a1-a2:+.4f}, z={z:+.2f}, p={p:.2e})", flush=True)

    meta = {"p1_time_s": p1_time, "masked_picp": masked_picp, "de_params": de_params}
    return df_clean, df_drop, df_ood, meta


def run_trackA_fold1_bridge(cfg: JUCOv2Config) -> pd.DataFrame:
    """Reproduce legacy Fold 1 (~0.814 AUROC) and isolate each bug fix cumulatively."""
    repo_dir = os.environ.get("JUCO_LEGACY_DIR", BASE_DIR)
    if repo_dir not in sys.path:
        sys.path.insert(0, repo_dir)
    import juco_core

    print("\n" + "=" * 75, flush=True)
    print("  TRACK A DIAGNOSTIC BRIDGE (Legacy 82,785-stay MIMIC-IV, Fold 1)", flush=True)
    print("=" * 75, flush=True)

    df_leg = load_mimic_legacy_trackA(cfg)
    old_cfg = juco_core.JUCOConfig()
    old_cfg.n_trees = 180
    old_cfg.forest_workers = min(12, cfg.n_jobs)
    data = juco_core.preprocess_dataset(df_leg, old_cfg)

    train_idx, test_idx = data["folds"][0]
    split = juco_core.three_way_split(
        data["X_raw"], data["y"], data["groups"], train_idx,
        old_cfg.val_ratio, old_cfg.cal_ratio, old_cfg.seed,
    )
    X_tr, y_tr = split["X_tr"], split["y_tr"]
    X_cal, y_cal = split["X_cal"], split["y_cal"]
    X_test, y_test = data["X_raw"][test_idx].copy(), data["y"][test_idx].copy()

    top_idx, _ = juco_core.select_top_features(
        X_tr, y_tr, data["feature_names"], old_cfg.max_features, old_cfg.seed
    )
    X_tr = X_tr[:, top_idx]
    X_cal = X_cal[:, top_idx]
    X_test = X_test[:, top_idx]

    X_tr_m, _ = juco_core.apply_mnar_mask(
        X_tr, old_cfg.mnar_beta, old_cfg.mnar_gamma, old_cfg.mnar_rate, old_cfg.seed
    )
    sw, cw = juco_core.compute_sample_weights(y_tr, verbose=False)
    frozen = {
        "alpha_L": 0.0555, "alpha_U": 0.9384, "eta": 0.2869,
        "max_depth": 6, "min_leaf_samples": 33,
    }

    rows = []

    def _log_trackA(label: str, pc_raw: np.ndarray, pt_raw: np.ndarray, t0: float):
        pt_cal = juco_core.isotonic_calibrate(
            np.column_stack([1 - pc_raw, pc_raw]),
            y_cal,
            np.column_stack([1 - pt_raw, pt_raw]),
        )[:, 1]
        m = evaluate_all_metrics(y_test, pt_cal, pt_cal * (1.0 - pt_cal))
        rows.append({
            "Step": label,
            "AUROC": round(m["AUROC"], 4),
            "AUPRC": round(m["AUPRC"], 4),
            "Brier": round(m["Brier"], 4),
            "ECE_unif": round(m["ECE_unif"], 4),
            "Time_s": round(time.time() - t0, 1),
        })
        print(f"  {label:<45s} AUROC={m['AUROC']:.4f}  AUPRC={m['AUPRC']:.4f}  Brier={m['Brier']:.4f}  ({time.time()-t0:.1f}s)", flush=True)

    # A-0: Exact Legacy JUCOPipeline
    t0 = time.time()
    juco0 = juco_core.JUCOPipeline(old_cfg, params=frozen)
    juco0.fit(X_tr_m, y_tr, sample_weights=sw, verbose=False)
    pc0 = np.clip(juco0.predict_proba(X_cal)[:, 1], 1e-7, 1 - 1e-7)
    pt0 = np.clip(juco0.predict_proba(X_test)[:, 1], 1e-7, 1 - 1e-7)
    _log_trackA("A-0: Legacy JUCO (exact baseline)", pc0, pt0, t0)

    def _legacy_intervals(fix_scaler: bool, fix_outcome_weight: bool, use_native_nan: bool):
        if fix_scaler:
            sc = StandardScaler()
            X_tr_sc = sc.fit_transform(X_tr_m)
            X_cal_sc = sc.transform(X_cal)
            X_te_sc = sc.transform(X_test)
        else:
            sc = StandardScaler()
            X_tr_sc = sc.fit_transform(np.nan_to_num(X_tr_m, nan=0.0))
            X_tr_sc[np.isnan(X_tr_m)] = np.nan
            X_cal_sc = sc.transform(np.nan_to_num(X_cal, nan=0.0))
            X_cal_sc[np.isnan(X_cal)] = np.nan
            X_te_sc = sc.transform(np.nan_to_num(X_test, nan=0.0))
            X_te_sc[np.isnan(X_test)] = np.nan

        if not use_native_nan:
            imp = juco_core.AdaptiveQuantileImputer(
                alpha_L=0.0555, alpha_U=0.9384, n_estimators=300,
                learning_rate=0.05, max_depth=6, min_child_samples=20, seed=42,
            )
            imp.fit(
                X_tr_sc,
                y_labels=None if fix_outcome_weight else y_tr,
                class_weight_dict=None if fix_outcome_weight else cw,
                verbose=False,
            )
            L_tr, M_tr, U_tr = imp.predict_intervals(X_tr_sc)
            L_c, M_c, U_c = imp.predict_intervals(X_cal_sc)
            L_t, M_t, U_t = imp.predict_intervals(X_te_sc)
        else:
            import lightgbm as lgb
            L_tr = X_tr_sc.copy(); M_tr = X_tr_sc.copy(); U_tr = X_tr_sc.copy()
            L_c = X_cal_sc.copy(); M_c = X_cal_sc.copy(); U_c = X_cal_sc.copy()
            L_t = X_te_sc.copy(); M_t = X_te_sc.copy(); U_t = X_te_sc.copy()
            p = X_tr_sc.shape[1]
            for j in range(p):
                obs = ~np.isnan(X_tr_sc[:, j])
                if obs.sum() < 30 or (~obs).sum() == 0:
                    continue
                pred_idx = [k for k in range(p) if k != j]
                X_j, y_j = X_tr_sc[obs][:, pred_idx], X_tr_sc[obs, j]
                ms = []
                for q in (0.0555, 0.5, 0.9384):
                    m = lgb.LGBMRegressor(
                        objective="quantile", alpha=q, n_estimators=300, learning_rate=0.05,
                        max_depth=6, min_child_samples=20, random_state=42, n_jobs=cfg.n_jobs, verbosity=-1,
                    )
                    m.fit(X_j, y_j)
                    ms.append(m)
                for X_s, Ls, Ms, Us in [(X_tr_sc, L_tr, M_tr, U_tr), (X_cal_sc, L_c, M_c, U_c), (X_te_sc, L_t, M_t, U_t)]:
                    nm = np.isnan(X_s[:, j])
                    if nm.any():
                        Xp = X_s[nm][:, pred_idx]
                        st = np.sort(np.vstack([ms[0].predict(Xp), ms[1].predict(Xp), ms[2].predict(Xp)]), axis=0)
                        Ls[nm, j], Ms[nm, j], Us[nm, j] = st[0], st[1], st[2]
        return (X_tr_sc, L_tr, M_tr, U_tr), (X_cal_sc, L_c, M_c, U_c), (X_te_sc, L_t, M_t, U_t)

    # A-1: Fix BUG-04
    t0 = time.time()
    (Xtr1, Ltr1, Mtr1, Utr1), (Xc1, Lc1, Mc1, Uc1), (Xt1, Lt1, Mt1, Ut1) = _legacy_intervals(True, False, False)
    trf_leg = juco_core.ProportionalFuzzyTransformer(eta=0.2869)
    a1, b1, c1, d1 = trf_leg.transform_to_arrays(Xtr1, Ltr1, Mtr1, Utr1)
    ac1, bc1, cc1, dc1 = trf_leg.transform_to_arrays(Xc1, Lc1, Mc1, Uc1)
    at1, bt1, ct1, dt1 = trf_leg.transform_to_arrays(Xt1, Lt1, Mt1, Ut1)
    f1 = juco_core.FuzzyDecisionForest(180, 6, 33, 0.7, 2, 42, min(12, cfg.n_jobs), balanced_bootstrap=True)
    f1.fit(a1, b1, c1, d1, y_tr, sample_weights=sw)
    _log_trackA("A-1: + Fix BUG-04 (NaN-aware StandardScaler)", f1.predict_proba(ac1, bc1, cc1, dc1)[:, 1], f1.predict_proba(at1, bt1, ct1, dt1)[:, 1], t0)

    # A-2: + Fix BUG-01
    t0 = time.time()
    f2 = juco_core.FuzzyDecisionForest(180, 6, 33, 0.7, 2, 42, min(12, cfg.n_jobs), balanced_bootstrap=False)
    f2.fit(a1, b1, c1, d1, y_tr, sample_weights=None)
    _log_trackA("A-2: + Fix BUG-01 (Unweighted forest)", f2.predict_proba(ac1, bc1, cc1, dc1)[:, 1], f2.predict_proba(at1, bt1, ct1, dt1)[:, 1], t0)

    # A-3: + Fix BUG-08
    t0 = time.time()
    (Xtr3, Ltr3, Mtr3, Utr3), (Xc3, Lc3, Mc3, Uc3), (Xt3, Lt3, Mt3, Ut3) = _legacy_intervals(True, True, True)
    a3, b3, c3, d3 = trf_leg.transform_to_arrays(Xtr3, Ltr3, Mtr3, Utr3)
    ac3, bc3, cc3, dc3 = trf_leg.transform_to_arrays(Xc3, Lc3, Mc3, Uc3)
    at3, bt3, ct3, dt3 = trf_leg.transform_to_arrays(Xt3, Lt3, Mt3, Ut3)
    f3 = juco_core.FuzzyDecisionForest(180, 6, 33, 0.7, 2, 42, min(12, cfg.n_jobs), balanced_bootstrap=False)
    f3.fit(a3, b3, c3, d3, y_tr, sample_weights=None)
    _log_trackA("A-3: + Fix BUG-08 (Unweighted native-NaN P1)", f3.predict_proba(ac3, bc3, cc3, dc3)[:, 1], f3.predict_proba(at3, bt3, ct3, dt3)[:, 1], t0)

    # A-4: + Fix BUG-02/03 (V2 gate, d=6, K=180)
    t0 = time.time()
    trf2 = AsymmetricTrapezoidTransformer(eta=0.20)
    va3, vb3, vc3, vd3, vfz3 = trf2.transform(Xtr3, Ltr3, Mtr3, Utr3)
    vac3, vbc3, vcc3, vdc3, vfzc3 = trf2.transform(Xc3, Lc3, Mc3, Uc3)
    vat3, vbt3, vct3, vdt3, vfzt3 = trf2.transform(Xt3, Lt3, Mt3, Ut3)
    f4 = FuzzyDecisionForestV2(
        n_trees=180, max_depth=6, min_leaf_samples=33, n_quantiles=32,
        criterion="hellinger", eta=0.20, gamma=3.5, seed=42,
    ).fit(va3, vb3, vc3, vd3, vfz3, y_tr)
    _log_trackA("A-4: + Fix BUG-02/03 (V2 gate, d=6, K=180)", f4.predict_proba(vac3, vbc3, vcc3, vdc3, vfzc3)[:, 1], f4.predict_proba(vat3, vbt3, vct3, vdt3, vfzt3)[:, 1], t0)

    # A-5: + High Capacity (d=14, n_min=15, K=300)
    t0 = time.time()
    f5 = FuzzyDecisionForestV2(
        n_trees=300, max_depth=14, min_leaf_samples=15, n_quantiles=32,
        criterion="hellinger", eta=0.20, gamma=3.5, seed=42,
    ).fit(va3, vb3, vc3, vd3, vfz3, y_tr)
    _log_trackA("A-5: + High Capacity (d=14, n_min=15, K=300)", f5.predict_proba(vac3, vbc3, vcc3, vdc3, vfzc3)[:, 1], f5.predict_proba(vat3, vbt3, vct3, vdt3, vfzt3)[:, 1], t0)

    # Legacy BaselineXGBoost reference
    t0 = time.time()
    bxgb = juco_core.BaselineXGBoost(seed=42).fit(X_tr_m, y_tr)
    _log_trackA("Ref: Legacy BaselineXGBoost (35 feat)", bxgb.predict_proba(X_cal)[:, 1], bxgb.predict_proba(X_test)[:, 1], t0)

    df_res = pd.DataFrame(rows)
    df_res.to_csv(os.path.join(cfg.output_dir, "trackA_fold1_bridge.csv"), index=False)
    return df_res


def main() -> None:
    cfg = JUCOv2Config()
    df_m = load_mimic_trackB(cfg)
    df_e = load_eicu_trackB(cfg)
    audit_df = run_etl_parity_audit(df_m, df_e, os.path.join(cfg.output_dir, "etl_parity_audit.csv"))
    print("\n=== ETL PARITY AUDIT ===", flush=True)
    print(audit_df.to_string(index=False), flush=True)

    clean_df, drop_df, ood_df, meta = run_trackB_fold1_benchmark(cfg, df_m)
    print("\n=== TRACK B FOLD 1 CLEAN ===", flush=True)
    print(clean_df.to_string(index=False), flush=True)
    print("\n=== TRACK B FOLD 1 PANEL DROPOUT (ABG+Liver+Coag) ===", flush=True)
    print(drop_df.to_string(index=False), flush=True)
    print("\n=== TRACK B FOLD 1 PANEL-DROPOUT OOD AUROC ===", flush=True)
    print(ood_df.to_string(index=False), flush=True)

    trackA_df = run_trackA_fold1_bridge(cfg)
    print("\n=== TRACK A FOLD 1 SUMMARY ===", flush=True)
    print(trackA_df.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
