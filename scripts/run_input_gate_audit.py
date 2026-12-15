"""Input-Space Gate-2 Audit and Baseline-Risk Confounder Analysis:
Input-Space Gate-2 Baselines (Bolted onto MICE+XGBoost) vs. Path-Conditional DW-U_route (JUCO-v2).

Tests (across 5-fold MIMIC-IV 73,908 stays + Raw Zero-Shot eICU 130,853 stays):
  Test 1: Within-Shift Prediction-Damage Detection under Drop_ABG_Liver_Coag & MNAR_50
          (AUROC for |dp| > 0.10, |dz| > 0.50, Top-15% |dp| / |dz|, partial Spearman rho, risk strata).
  Test 2: Critical (Drop_ABG) vs. Low-Impact (Drop_Coag) Panel Selectivity + Retained/Deferred BSS & ECE.
  Test 3: Head-to-Head Zero-Shot Transfer (MIMIC -> eICU 130,853 Stays) + MIMIC Partial_Shift OOD AUROC.
"""

from __future__ import annotations

import gc
import json
import os
import sys
import time
import warnings
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, rankdata, spearmanr
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

warnings.filterwarnings("ignore", category=UserWarning)

SCRIPTS_DIR = os.path.abspath(os.path.dirname(__file__))
BASE_DIR = os.path.abspath(os.path.join(SCRIPTS_DIR, ".."))
for _p in (BASE_DIR, SCRIPTS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from juco_v2.baselines import MICE_XGB
from juco_v2.config import JUCOv2Config
from juco_v2.etl import load_eicu_trackB, load_mimic_trackB
from juco_v2.metrics import binary_ece_uniform, evaluate_all_metrics
from juco_v2.phase1_cqr import UnbiasedCQRImputer
from juco_v2.phase4_abstention import DualGateAbstentionProtocol, ProbabilityCalibrator
from juco_v2.splitting import FoldFeatureBuilder, four_way_inner_split, make_outer_folds
from juco_v2.stress import (
    apply_partial_hospital_panel_shift,
    apply_test_time_mnar_dropout,
    drop_clinical_panels,
)
from run_stage3b import _build_juco_bundle, _predict_bundle

OUT_DIR = os.path.join(BASE_DIR, "results", "input_gate_audit")
CKPT_DIR = os.path.join(OUT_DIR, "checkpoints")
os.makedirs(CKPT_DIR, exist_ok=True)


def _extract_xgb_gain_weights(m_mice: MICE_XGB, n_features: int, cont_mask: np.ndarray, imp_target_mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Extract normalized XGBoost total_gain weights over continuous cols (C1/C2) and target cols (C2-T)."""
    score_dict = m_mice.xgb.model.get_booster().get_score(importance_type="total_gain")
    gains = np.zeros(n_features, dtype=np.float64)
    for k, v in score_dict.items():
        if k.startswith("f"):
            idx = int(k[1:])
            if 0 <= idx < n_features:
                gains[idx] = float(v)

    w_cont = gains * cont_mask.astype(np.float64)
    w_cont = w_cont / max(w_cont.sum(), 1e-12)

    w_targ = gains * imp_target_mask.astype(np.float64)
    w_targ = w_targ / max(w_targ.sum(), 1e-12)
    return w_cont, w_targ


def _compute_input_space_gates(
    X_sc: np.ndarray,
    imp: UnbiasedCQRImputer,
    fb: FoldFeatureBuilder,
    w_cont: np.ndarray,
    w_targ: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Compute 5 input-space epistemic scores (Gate-A, Gate-B, Gate-C1, Gate-C2, Gate-C2-T) in chunks."""
    n, p = X_sc.shape
    cont_mask = ~fb.is_binary_
    targ_mask = fb.impute_target_mask_
    targ_idx = np.where(targ_mask)[0]
    cont_idx = np.where(cont_mask)[0]

    # Map each analyte -> list of target indices for analyte-level CQR width propagation to non-target sibling cols
    analyte_to_targs: Dict[str, List[int]] = {}
    for ti in targ_idx:
        an = fb.col_analyte_[ti]
        analyte_to_targs.setdefault(an, []).append(int(ti))

    # Precompute for every continuous col j which target indices supply its CQR width
    col_width_sources: Dict[int, List[int]] = {}
    for j in cont_idx:
        if targ_mask[j]:
            col_width_sources[int(j)] = [int(j)]
        else:
            ans = fb.col_analyte_set_[j] if hasattr(fb, "col_analyte_set_") else {fb.col_analyte_[j]}
            srcs = []
            for an in ans:
                srcs.extend(analyte_to_targs.get(an, []))
            col_width_sources[int(j)] = srcs

    u_A = np.zeros(n, dtype=np.float64)
    u_B = np.zeros(n, dtype=np.float64)
    u_C1 = np.zeros(n, dtype=np.float64)
    u_C2 = np.zeros(n, dtype=np.float64)
    u_C2T = np.zeros(n, dtype=np.float64)

    chunk = 25000
    n_cont = float(len(cont_idx))
    n_targ = float(max(len(targ_idx), 1))

    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        Xc = X_sc[s:e]
        M = np.isnan(Xc).astype(np.float64)

        Lc, _, Uc = imp.predict_intervals(Xc, use_cqr=True)
        W_full = np.maximum(Uc - Lc, 0.0) * M  # zero where observed

        # Gate-A: Raw continuous missingness rate
        u_A[s:e] = M[:, cont_idx].sum(axis=1) / n_cont

        # Gate-B: Mean Phase-1 CQR width across target features
        u_B[s:e] = W_full[:, targ_idx].sum(axis=1) / n_targ

        # Gate-C1: XGBoost total_gain-weighted missingness across all continuous features
        u_C1[s:e] = M @ w_cont

        # Gate-C2-T: XGBoost total_gain-weighted CQR width strictly on target features
        u_C2T[s:e] = W_full @ w_targ

        # Gate-C2 (Full Killer Comparator): XGBoost total_gain-weighted CQR width across ALL continuous features
        # (non-target continuous cols inherit mean CQR width of their parent analyte(s), fallback 1.0 if missing & no target)
        W_ext = np.zeros((e - s, p), dtype=np.float64)
        for j in cont_idx:
            if w_cont[j] <= 0.0:
                continue
            srcs = col_width_sources[int(j)]
            if len(srcs) == 1 and srcs[0] == j:
                W_ext[:, j] = W_full[:, j]
            elif len(srcs) > 0:
                W_ext[:, j] = M[:, j] * np.mean(W_full[:, srcs], axis=1)
            else:
                W_ext[:, j] = M[:, j]
        u_C2[s:e] = W_ext @ w_cont

    return {
        "MICE+XGB + Gate-A (MissRate)": u_A,
        "MICE+XGB + Gate-B (MeanCQR)": u_B,
        "MICE+XGB + Gate-C1 (Gain*Miss)": u_C1,
        "MICE+XGB + Gate-C2 (Gain*CQR)": u_C2,
        "MICE+XGB + Gate-C2T (TargCQR)": u_C2T,
    }


def _eval_subset(y: np.ndarray, p: np.ndarray, mask: np.ndarray) -> Dict[str, float]:
    n = int(mask.sum())
    if n < 20 or len(np.unique(y[mask])) < 2:
        return {"N": n, "Pct": float(mask.mean()), "Mort": float(y[mask].mean()) if n > 0 else np.nan,
                "AUROC": np.nan, "AUPRC": np.nan, "Brier": np.nan, "BSS": np.nan, "ECE_unif": np.nan}
    ym = y[mask]
    pm = np.clip(p[mask].astype(np.float64), 1e-7, 1.0 - 1e-7)
    brier = float(brier_score_loss(ym, pm))
    mort = float(ym.mean())
    bss = 1.0 - brier / max(mort * (1.0 - mort), 1e-9)
    return {
        "N": n,
        "Pct": round(float(mask.mean()), 4),
        "Mort": round(mort, 4),
        "AUROC": round(float(roc_auc_score(ym, pm)), 4),
        "AUPRC": round(float(average_precision_score(ym, pm)), 4),
        "Brier": round(brier, 4),
        "BSS": round(bss, 4),
        "ECE_unif": round(float(binary_ece_uniform(ym, pm, 15)), 4),
    }


def _logit(p: np.ndarray) -> np.ndarray:
    pc = np.clip(p.astype(np.float64), 1e-5, 1.0 - 1e-5)
    return np.log(pc / (1.0 - pc))


def _partial_spearman(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> float:
    """Partial Spearman correlation rho(x, y | z) via rank-residualization on rank(z)."""
    rx = rankdata(x).astype(np.float64)
    ry = rankdata(y).astype(np.float64)
    rz = rankdata(z).astype(np.float64)
    rz_c = rz - rz.mean()
    denom = float(np.dot(rz_c, rz_c))
    if denom < 1e-12:
        return float("nan")
    rx_res = (rx - rx.mean()) - (float(np.dot(rx - rx.mean(), rz_c)) / denom) * rz_c
    ry_res = (ry - ry.mean()) - (float(np.dot(ry - ry.mean(), rz_c)) / denom) * rz_c
    if np.std(rx_res) < 1e-12 or np.std(ry_res) < 1e-12:
        return float("nan")
    return float(pearsonr(rx_res, ry_res).statistic)


def _stratum_auroc(vals: np.ndarray, u: np.ndarray, mask: np.ndarray) -> float:
    if int(mask.sum()) < 50:
        return float("nan")
    v_s = vals[mask]
    u_s = u[mask]
    thr = float(np.quantile(v_s, 0.85))
    lbl = (v_s >= thr).astype(np.int32)
    if lbl.sum() < 10 or lbl.sum() > len(lbl) - 10:
        return float("nan")
    return float(roc_auc_score(lbl, u_s))


def _damage_metrics(y: np.ndarray, p_clean: np.ndarray, p_shift: np.ndarray, u_epi: np.ndarray) -> Dict[str, float]:
    dp = np.abs(p_shift - p_clean)
    dz = np.abs(_logit(p_shift) - _logit(p_clean))
    l_cln = (y - p_clean) ** 2
    l_sh = (y - p_shift) ** 2
    dl = l_sh - l_cln

    dmg_10 = (dp > 0.10).astype(np.int32)
    dmg_top15 = (dp >= float(np.quantile(dp, 0.85))).astype(np.int32)
    dz_05 = (dz > 0.50).astype(np.int32)
    dz_top15 = (dz >= float(np.quantile(dz, 0.85))).astype(np.int32)
    err_surge = (dl > 0.05).astype(np.int32)

    auc_10 = float(roc_auc_score(dmg_10, u_epi)) if 10 < dmg_10.sum() < len(dmg_10) - 10 else np.nan
    auc_t15 = float(roc_auc_score(dmg_top15, u_epi)) if 10 < dmg_top15.sum() < len(dmg_top15) - 10 else np.nan
    auc_dz05 = float(roc_auc_score(dz_05, u_epi)) if 10 < dz_05.sum() < len(dz_05) - 10 else np.nan
    auc_dzt15 = float(roc_auc_score(dz_top15, u_epi)) if 10 < dz_top15.sum() < len(dz_top15) - 10 else np.nan
    auc_es = float(roc_auc_score(err_surge, u_epi)) if 10 < err_surge.sum() < len(err_surge) - 10 else np.nan

    rho_dp = float(spearmanr(u_epi, dp).statistic)
    rho_dz = float(spearmanr(u_epi, dz).statistic)
    rho_dl = float(spearmanr(u_epi, dl).statistic)
    rho_lsh = float(spearmanr(u_epi, l_sh).statistic)

    # Risk-controlled partial Spearman correlations given p_clean
    prho_dp_cln = _partial_spearman(u_epi, dp, p_clean)
    prho_dz_cln = _partial_spearman(u_epi, dz, p_clean)

    # Matched-risk stratum AUROCs (Low-Risk p_clean < 0.10 vs Mod/High-Risk p_clean >= 0.10)
    low_m = p_clean < 0.10
    high_m = p_clean >= 0.10

    return {
        "Mean_dp": round(float(dp.mean()), 5),
        "Mean_dz": round(float(dz.mean()), 4),
        "Frac_dp>0.10": round(float(dmg_10.mean()), 4),
        "AUROC_dp>0.10": round(auc_10, 4) if pd.notna(auc_10) else np.nan,
        "AUROC_Top15_dp": round(auc_t15, 4) if pd.notna(auc_t15) else np.nan,
        "AUROC_dz>0.50": round(auc_dz05, 4) if pd.notna(auc_dz05) else np.nan,
        "AUROC_Top15_dz": round(auc_dzt15, 4) if pd.notna(auc_dzt15) else np.nan,
        "AUROC_ErrSurge>0.05": round(auc_es, 4) if pd.notna(auc_es) else np.nan,
        "Spearman_dp": round(rho_dp, 4),
        "Spearman_dz": round(rho_dz, 4),
        "PartialRho_dp|p_cln": round(prho_dp_cln, 4),
        "PartialRho_dz|p_cln": round(prho_dz_cln, 4),
        "LowRisk_AUROC_dp": round(_stratum_auroc(dp, u_epi, low_m), 4),
        "LowRisk_AUROC_dz": round(_stratum_auroc(dz, u_epi, low_m), 4),
        "HighRisk_AUROC_dp": round(_stratum_auroc(dp, u_epi, high_m), 4),
        "HighRisk_AUROC_dz": round(_stratum_auroc(dz, u_epi, high_m), 4),
        "Spearman_dl": round(rho_dl, 4),
        "Spearman_l_shift": round(rho_lsh, 4),
    }


def run_fold(
    k: int,
    cfg: JUCOv2Config,
    df_mimic: pd.DataFrame,
    df_eicu: pd.DataFrame,
    folds: List[Tuple[np.ndarray, np.ndarray]],
    include_plus_w: bool = False,
) -> None:
    ckpt_npz = os.path.join(CKPT_DIR, f"litmus_fold_{k}.npz")
    ckpt_zs = os.path.join(CKPT_DIR, f"litmus_fold_{k}_eicu.npz")
    if os.path.exists(ckpt_npz) and os.path.exists(ckpt_zs):
        print(f"[Stage 3D Fold {k}] Found existing checkpoint — skipping.", flush=True)
        return

    t0 = time.time()
    s3b_meta_path = os.path.join(BASE_DIR, "results", "stage3b", "checkpoints", f"mimic_fold_{k}_meta.json")
    with open(s3b_meta_path, encoding="utf-8") as f:
        meta = json.load(f)
    eta_k = float(meta["eta"])
    gamma_k = float(meta["gamma"])
    seed_k = cfg.seed + k
    cfg_k = JUCOv2Config(seed=seed_k, n_jobs=cfg.n_jobs)

    tr_full_idx, test_idx = folds[k]
    df_tr_full = df_mimic.iloc[tr_full_idx].reset_index(drop=True)
    df_test = df_mimic.iloc[test_idx].reset_index(drop=True)
    y_test = df_test["mortality"].to_numpy(dtype=np.int32)

    inner = four_way_inner_split(
        df_tr_full["mortality"].to_numpy(dtype=np.int32),
        df_tr_full["subject_id"].to_numpy(),
        ratios=cfg.inner_ratios,
        seed=seed_k,
    )
    df_tr = df_tr_full.iloc[inner["tr"]].reset_index(drop=True)
    df_val = df_tr_full.iloc[inner["val"]].reset_index(drop=True)
    df_cal1 = df_tr_full.iloc[inner["cal1"]].reset_index(drop=True)
    df_cal2 = df_tr_full.iloc[inner["cal2"]].reset_index(drop=True)
    y_tr = df_tr["mortality"].to_numpy(dtype=np.int32)
    y_val = df_val["mortality"].to_numpy(dtype=np.int32)
    y_c1 = df_cal1["mortality"].to_numpy(dtype=np.int32)
    y_c2 = df_cal2["mortality"].to_numpy(dtype=np.int32)

    fb = FoldFeatureBuilder(include_mnar_indicators=True).fit(df_tr)
    X_tr = fb.transform(df_tr)
    X_val = fb.transform(df_val)
    X_c1 = fb.transform(df_cal1)
    X_c2 = fb.transform(df_cal2)

    print(f"\n[Stage 3D Fold {k}] Fitting Phase 1 CQR + MICE+XGB + JUCO-v2 (-W){' + (+W)' if include_plus_w else ''}...", flush=True)
    tp1 = time.time()
    imp = UnbiasedCQRImputer(cfg_k).fit(
        X_tr, X_val, X_c1, fb.col_analyte_, fb.impute_target_mask_,
        col_analyte_set=fb.col_analyte_set_, verbose=False,
    )
    print(f"  Phase 1 CQR fit: {time.time() - tp1:.1f}s", flush=True)

    tm = time.time()
    m_mice = MICE_XGB(seed=seed_k, n_jobs=cfg.n_jobs).fit(X_tr, y_tr, X_val, y_val)
    cal_m = ProbabilityCalibrator(cfg.calibrator_type).fit(m_mice.predict_proba(X_c1)[:, 1], y_c1)
    pc_c2_m = cal_m.transform(m_mice.predict_proba(X_c2)[:, 1])
    w_cont, w_targ = _extract_xgb_gain_weights(m_mice, X_tr.shape[1], ~fb.is_binary_, fb.impute_target_mask_)
    gates_c2 = _compute_input_space_gates(X_c2, imp, fb, w_cont, w_targ)
    dg_gates: Dict[str, DualGateAbstentionProtocol] = {}
    for gname, u_c2 in gates_c2.items():
        dg_gates[gname] = DualGateAbstentionProtocol().fit(pc_c2_m, y_c2, {"epi_unc": u_c2})
    print(f"  MICE+XGB + 5 Input-Space Gates fit: {time.time() - tm:.1f}s", flush=True)

    ta2 = time.time()
    b_a2 = _build_juco_bundle(
        "JUCO-v2 (-W, DW-U_route)", cfg_k, fb, imp, X_tr, y_tr, X_c1, y_c1, X_c2, y_c2,
        eta=eta_k, gamma=gamma_k, criterion="ig", use_cqr=True, use_widths=False,
        use_crisp_median=False, use_dual_gate=True, use_dw_route=True, seed_offset=20,
    )
    print(f"  JUCO-v2 (-W) fit: {time.time() - ta2:.1f}s", flush=True)

    juco_bundles = [b_a2]
    if include_plus_w:
        tpw = time.time()
        b_pw = _build_juco_bundle(
            "JUCO-v2 (+W, DW-U_route)", cfg_k, fb, imp, X_tr, y_tr, X_c1, y_c1, X_c2, y_c2,
            eta=eta_k, gamma=gamma_k, criterion="ig", use_cqr=True, use_widths=True,
            use_crisp_median=False, use_dual_gate=True, use_dw_route=True, seed_offset=0,
        )
        print(f"  JUCO-v2 (+W) fit: {time.time() - tpw:.1f}s", flush=True)
        juco_bundles.append(b_pw)

    # Scenarios for Tests 1 & 2
    df_mnar50 = apply_test_time_mnar_dropout(df_test, df_tr, rate=0.50, beta=-1.0, seed=seed_k * 100 + 50)
    df_abg, _ = drop_clinical_panels(df_test, ["ABG"])
    df_coag, _ = drop_clinical_panels(df_test, ["Coagulation"])
    df_d3, _ = drop_clinical_panels(df_test, ["ABG", "Liver", "Coagulation"])
    df_part, is_deprived = apply_partial_hospital_panel_shift(df_test, ["ABG", "Liver", "Coagulation"], drop_prob=0.50, seed=seed_k)

    scenarios = [
        ("Clean", df_test),
        ("MNAR_50", df_mnar50),
        ("Drop_ABG", df_abg),
        ("Drop_Coag", df_coag),
        ("Drop3", df_d3),
        ("Partial_Shift", df_part),
    ]

    save_d: Dict[str, np.ndarray] = {
        "y_test": y_test,
        "is_deprived": is_deprived.astype(np.int32),
    }

    for sc_name, df_s in scenarios:
        X_s = fb.transform(df_s)
        pc_m = cal_m.transform(m_mice.predict_proba(X_s)[:, 1])
        gates_s = _compute_input_space_gates(X_s, imp, fb, w_cont, w_targ)
        for gname, u_s in gates_s.items():
            dg = dg_gates[gname]
            u_tail = dg.score_tail_gated(pc_m, {"epi_unc": u_s})
            save_d[f"{sc_name}__p__{gname}"] = pc_m.astype(np.float32)
            save_d[f"{sc_name}__epi__{gname}"] = u_s.astype(np.float32)
            save_d[f"{sc_name}__u__{gname}"] = u_tail.astype(np.float32)
            save_d[f"tau__{gname}"] = np.array([dg.tau_epi_], dtype=np.float32)

        for b in juco_bundles:
            pc_j, u_j, epi_j, _ = _predict_bundle(b, X_s)
            mname = b["name"]
            save_d[f"{sc_name}__p__{mname}"] = pc_j.astype(np.float32)
            save_d[f"{sc_name}__epi__{mname}"] = epi_j.astype(np.float32)
            save_d[f"{sc_name}__u__{mname}"] = u_j.astype(np.float32)
            save_d[f"tau__{mname}"] = np.array([b["dg"].tau_epi_], dtype=np.float32)

    np.savez_compressed(ckpt_npz, **save_d)

    # Test 3: Raw Zero-Shot eICU (130,853 stays)
    t_zs = time.time()
    X_e = fb.transform(df_eicu)
    pc_e_m = cal_m.transform(m_mice.predict_proba(X_e)[:, 1])
    gates_e = _compute_input_space_gates(X_e, imp, fb, w_cont, w_targ)
    zs_d: Dict[str, np.ndarray] = {}
    for gname, u_e in gates_e.items():
        dg = dg_gates[gname]
        u_tail_e = dg.score_tail_gated(pc_e_m, {"epi_unc": u_e})
        zs_d[f"p__{gname}"] = pc_e_m.astype(np.float32)
        zs_d[f"epi__{gname}"] = u_e.astype(np.float32)
        zs_d[f"u__{gname}"] = u_tail_e.astype(np.float32)
        zs_d[f"tau__{gname}"] = np.array([dg.tau_epi_], dtype=np.float32)
    for b in juco_bundles:
        pc_je, u_je, epi_je, _ = _predict_bundle(b, X_e)
        mname = b["name"]
        zs_d[f"p__{mname}"] = pc_je.astype(np.float32)
        zs_d[f"epi__{mname}"] = epi_je.astype(np.float32)
        zs_d[f"u__{mname}"] = u_je.astype(np.float32)
        zs_d[f"tau__{mname}"] = np.array([b["dg"].tau_epi_], dtype=np.float32)

    np.savez_compressed(ckpt_zs, **zs_d)
    print(f"[Stage 3D Fold {k} DONE] eICU ZS={time.time() - t_zs:.1f}s | total={time.time() - t0:.1f}s", flush=True)
    del X_tr, X_val, X_c1, X_c2, X_e, m_mice, imp, juco_bundles
    gc.collect()


def aggregate_and_report(folds_run: List[int], df_eicu: pd.DataFrame) -> None:
    fold_zs = [np.load(os.path.join(CKPT_DIR, f"litmus_fold_{k}.npz"), allow_pickle=False) for k in folds_run]
    eicu_zs = [np.load(os.path.join(CKPT_DIR, f"litmus_fold_{k}_eicu.npz"), allow_pickle=False) for k in folds_run]
    y_oof = np.concatenate([z["y_test"] for z in fold_zs])
    dep_oof = np.concatenate([z["is_deprived"] for z in fold_zs])
    y_e = df_eicu["mortality"].to_numpy(dtype=np.int32)

    methods = [
        "JUCO-v2 (-W, DW-U_route)",
        "MICE+XGB + Gate-A (MissRate)",
        "MICE+XGB + Gate-B (MeanCQR)",
        "MICE+XGB + Gate-C1 (Gain*Miss)",
        "MICE+XGB + Gate-C2 (Gain*CQR)",
        "MICE+XGB + Gate-C2T (TargCQR)",
    ]
    # Also check Fold 0 JUCO-v2 (+W) if present
    has_pw_all = all(f"Clean__p__JUCO-v2 (+W, DW-U_route)" in z for z in fold_zs)
    if has_pw_all:
        methods.insert(1, "JUCO-v2 (+W, DW-U_route)")

    # ---------------- TEST 1: Within-Shift Prediction-Damage Detection + Baseline-Risk Confounder Audit ----------------
    t1_rows = []
    mice_key = "MICE+XGB + Gate-C2 (Gain*CQR)"
    for sc in ("Drop3", "MNAR_50"):
        for m in methods:
            f_metrics = []
            for z in fold_zs:
                yk = z["y_test"]
                pc = z[f"Clean__p__{m}"].astype(np.float64)
                ps = z[f"{sc}__p__{m}"].astype(np.float64)
                ue = z[f"{sc}__epi__{m}"].astype(np.float64)
                f_metrics.append(_damage_metrics(yk, pc, ps, ue))
            df_fm = pd.DataFrame(f_metrics)
            row = {"Scenario": sc, "Method": m}
            for col in df_fm.columns:
                row[col] = round(float(df_fm[col].mean()), 4)
            t1_rows.append(row)

            # Cross-model checks: JUCO DW-U_route predicting MICE+XGB's own |dp| and |dz|!
            if m in ("JUCO-v2 (-W, DW-U_route)", "JUCO-v2 (+W, DW-U_route)"):
                tag = "-W" if "(-W" in m else "+W"
                f_cross = []
                for z in fold_zs:
                    yk = z["y_test"]
                    pc_m = z[f"Clean__p__{mice_key}"].astype(np.float64)
                    ps_m = z[f"{sc}__p__{mice_key}"].astype(np.float64)
                    ue_j = z[f"{sc}__epi__{m}"].astype(np.float64)
                    f_cross.append(_damage_metrics(yk, pc_m, ps_m, ue_j))
                df_fc = pd.DataFrame(f_cross)
                crow = {"Scenario": sc, "Method": f"DW-U_route ({tag}) -> MICE+XGB (Cross)"}
                for col in df_fc.columns:
                    crow[col] = round(float(df_fc[col].mean()), 4)
                t1_rows.append(crow)

        # Direct risk-based comparators: Shifted Predictive Unc p(1-p) for both JUCO-v2 (-W) and MICE+XGB
        for lbl, pkey in [
            ("JUCO-v2 (-W) + Shifted p(1-p)", "JUCO-v2 (-W, DW-U_route)"),
            ("MICE+XGB + Shifted p(1-p)", mice_key),
        ]:
            f_risk = []
            for z in fold_zs:
                yk = z["y_test"]
                pc = z[f"Clean__p__{pkey}"].astype(np.float64)
                ps = z[f"{sc}__p__{pkey}"].astype(np.float64)
                u_p = ps * (1.0 - ps)
                f_risk.append(_damage_metrics(yk, pc, ps, u_p))
            df_fr = pd.DataFrame(f_risk)
            rrow = {"Scenario": sc, "Method": lbl}
            for col in df_fr.columns:
                rrow[col] = round(float(df_fr[col].mean()), 4)
            t1_rows.append(rrow)

    df_t1 = pd.DataFrame(t1_rows)
    df_t1.to_csv(os.path.join(OUT_DIR, "test1_prediction_damage.csv"), index=False)
    print("\n================ TEST 1A: PREDICTION DAMAGE (PROB & LOGIT SPACE) ================")
    cols_1a = ["Scenario", "Method", "AUROC_dp>0.10", "AUROC_Top15_dp", "AUROC_dz>0.50", "AUROC_Top15_dz", "Spearman_dp", "Spearman_dz"]
    print(df_t1[cols_1a].to_string(index=False))
    print("\n================ TEST 1B: BASELINE-RISK CONFOUNDER CONTROLS (DROP3) ================")
    cols_1b = ["Method", "PartialRho_dp|p_cln", "PartialRho_dz|p_cln", "LowRisk_AUROC_dp", "LowRisk_AUROC_dz", "HighRisk_AUROC_dp", "HighRisk_AUROC_dz"]
    print(df_t1[df_t1["Scenario"] == "Drop3"][cols_1b].to_string(index=False))

    # ---------------- TEST 2: Critical (ABG) vs Low-Impact (Coag) Panel Selectivity + Ret/Def ----------------
    t2_sel_rows = []
    t2_rd_rows = []
    for m in methods:
        trig_cln = np.mean([np.mean(z[f"Clean__epi__{m}"] > z[f"tau__{m}"][0]) for z in fold_zs])
        trig_coag = np.mean([np.mean(z[f"Drop_Coag__epi__{m}"] > z[f"tau__{m}"][0]) for z in fold_zs])
        trig_abg = np.mean([np.mean(z[f"Drop_ABG__epi__{m}"] > z[f"tau__{m}"][0]) for z in fold_zs])
        trig_d3 = np.mean([np.mean(z[f"Drop3__epi__{m}"] > z[f"tau__{m}"][0]) for z in fold_zs])
        sel_ratio = (trig_abg - trig_cln) / max(trig_coag - trig_cln, 1e-4)

        ood_ps = np.mean([roc_auc_score(z["is_deprived"], z[f"Partial_Shift__epi__{m}"]) for z in fold_zs])

        t2_sel_rows.append({
            "Method": m,
            "Trig_Clean": round(float(trig_cln), 4),
            "Trig_Drop_Coag": round(float(trig_coag), 4),
            "Trig_Drop_ABG": round(float(trig_abg), 4),
            "Trig_Drop3": round(float(trig_d3), 4),
            "Selectivity_Ratio": round(float(sel_ratio), 2),
            "Partial_Shift_OOD_AUROC": round(float(ood_ps), 4),
        })

        for sc in ("Partial_Shift", "Drop3"):
            p_oof = np.concatenate([z[f"{sc}__p__{m}"] for z in fold_zs]).astype(np.float64)
            def_m = np.concatenate([z[f"{sc}__epi__{m}"] > z[f"tau__{m}"][0] for z in fold_zs])
            ret_m = ~def_m
            for lbl, mk in [("Retained", ret_m), ("Deferred", def_m)]:
                st = _eval_subset(y_oof, p_oof, mk)
                t2_rd_rows.append({"Scenario": sc, "Method": m, "Subset": lbl, **st})

    df_t2_sel = pd.DataFrame(t2_sel_rows)
    df_t2_rd = pd.DataFrame(t2_rd_rows)
    df_t2_sel.to_csv(os.path.join(OUT_DIR, "test2_panel_selectivity.csv"), index=False)
    df_t2_rd.to_csv(os.path.join(OUT_DIR, "test2_mimic_ret_def.csv"), index=False)
    print("\n================ TEST 2A: CRITICAL (ABG) VS LOW-IMPACT (COAG) SELECTIVITY ================")
    print(df_t2_sel.to_string(index=False))
    print("\n================ TEST 2B: MIMIC PARTIAL_SHIFT & DROP3 RETAINED VS DEFERRED ================")
    print(df_t2_rd.to_string(index=False))

    # ---------------- TEST 3: Head-to-Head Raw Zero-Shot Transfer (MIMIC -> eICU 130,853) ----------------
    t3_rows = []
    t3_rd_rows = []
    for m in methods:
        p_e = np.mean(np.stack([z[f"p__{m}"] for z in eicu_zs], axis=0).astype(np.float64), axis=0)
        u_e = np.mean(np.stack([z[f"u__{m}"] for z in eicu_zs], axis=0).astype(np.float64), axis=0)
        epi_e = np.mean(np.stack([z[f"epi__{m}"] for z in eicu_zs], axis=0).astype(np.float64), axis=0)
        tau_e = float(np.mean([z[f"tau__{m}"][0] for z in eicu_zs]))
        def_e = epi_e > tau_e
        ret_e = ~def_e

        ev = evaluate_all_metrics(y_e, p_e, u_e, theta_star=0.20)
        t3_rows.append({
            "Method": m,
            "Raw_AUROC": round(ev["AUROC"], 4),
            "Raw_Brier": round(ev["Brier"], 4),
            "Raw_ECE": round(ev["ECE_unif"], 4),
            "Gate2_Trig": round(float(def_e.mean()), 4),
            "Sel_AUROC@90": round(ev["Sel_AUROC@90"], 4),
            "Sel_AUROC@80": round(ev["Sel_AUROC@80"], 4),
            "Sel_AUROC@70": round(ev["Sel_AUROC@70"], 4),
        })
        for lbl, mk in [("Retained", ret_e), ("Deferred", def_e)]:
            st = _eval_subset(y_e, p_e, mk)
            t3_rd_rows.append({"Method": m, "Subset": lbl, **st})

    df_t3 = pd.DataFrame(t3_rows)
    df_t3_rd = pd.DataFrame(t3_rd_rows)
    df_t3.to_csv(os.path.join(OUT_DIR, "test3_eicu_zeroshot_summary.csv"), index=False)
    df_t3_rd.to_csv(os.path.join(OUT_DIR, "test3_eicu_zeroshot_ret_def.csv"), index=False)
    print("\n================ TEST 3A: RAW ZERO-SHOT eICU SUMMARY (130,853 STAYS) ================")
    print(df_t3.to_string(index=False))
    print("\n================ TEST 3B: RAW ZERO-SHOT eICU RETAINED VS DEFERRED (WITH BSS) ================")
    print(df_t3_rd.to_string(index=False))


def main() -> None:
    t_start = time.time()
    cfg = JUCOv2Config()
    df_mimic = load_mimic_trackB(cfg)
    df_eicu = load_eicu_trackB(cfg)
    folds = make_outer_folds(
        df_mimic["mortality"].to_numpy(dtype=np.int32),
        df_mimic["subject_id"].to_numpy(),
        n_splits=cfg.n_folds,
        seed=cfg.seed,
    )

    folds_run = [0, 1, 2, 3, 4]
    for k in folds_run:
        run_fold(k, cfg, df_mimic, df_eicu, folds, include_plus_w=True)

    aggregate_and_report(folds_run, df_eicu)
    print(f"\n[STAGE 3D COMPLETE] Total elapsed: {time.time() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
