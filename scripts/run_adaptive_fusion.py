"""Routing-Entropy-Gated Adaptive Fusion, Temperature Scaling, and Synthetic Theorem Verification:
  Exp 1: Routing-Entropy-Gated Adaptive Fusion (LGBM/MICE+XGB + JUCO-v2 -W) vs Fixed Ensemble & Gate-C2 Fusion
         across 5 MIMIC folds (Clean, MNAR_50, Drop3, Partial_Shift), MNAR_30/MNAR_70, & Zero-Shot eICU.
  Exp 2: Routing-Entropy Temperature Scaling & Proper Risk Ranking (AURC_Brier / AURC_NLL / ECE / NLL).
  Exp 3: Exact Matched-Coverage (10.64%) Raw Zero-Shot eICU Operating Table (130,853 stays).
  Exp 4: Clean Synthetic Verification of Theorems 1 (Silent Overconfidence) & 2 (Off-Path vs On-Path Selectivity).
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
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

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
    TunedLightGBM,
    TunedXGBoost,
)
from juco_v2.config import JUCOv2Config
from juco_v2.etl import load_eicu_trackB, load_mimic_trackB
from juco_v2.metrics import binary_ece_uniform, evaluate_all_metrics
from juco_v2.phase1_cqr import UnbiasedCQRImputer
from juco_v2.phase2_fuzzy import AsymmetricTrapezoidTransformer
from juco_v2.phase3_forest import FuzzyDecisionForestV2
from juco_v2.phase4_abstention import DualGateAbstentionProtocol, ProbabilityCalibrator
from juco_v2.splitting import FoldFeatureBuilder, four_way_inner_split, make_outer_folds
from juco_v2.stress import (
    apply_partial_hospital_panel_shift,
    apply_test_time_mnar_dropout,
    drop_clinical_panels,
)
from run_stage3b import _build_juco_bundle, _predict_bundle
from run_input_gate_audit import _compute_input_space_gates, _extract_xgb_gain_weights

OUT_DIR = os.path.join(BASE_DIR, "results", "adaptive_fusion")
os.makedirs(OUT_DIR, exist_ok=True)


def _logit(p: np.ndarray) -> np.ndarray:
    pc = np.clip(p.astype(np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(pc / (1.0 - pc))


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def _eval_row(y: np.ndarray, p: np.ndarray, u: np.ndarray) -> Dict[str, float]:
    ev = evaluate_all_metrics(y, p, u, theta_star=0.20)
    return {
        "AUROC": round(ev["AUROC"], 4),
        "AUPRC": round(ev["AUPRC"], 4),
        "Brier": round(ev["Brier"], 4),
        "NLL": round(ev["NLL"], 4),
        "ECE_unif": round(ev["ECE_unif"], 4),
        "AURC_Brier": round(ev["AURC_Brier"], 4),
        "AURC_NLL": round(ev["AURC_NLL"], 4),
        "Sel_AUROC@90": round(ev["Sel_AUROC@90"], 4),
        "Sel_AUROC@80": round(ev["Sel_AUROC@80"], 4),
    }


def _eval_subset(y: np.ndarray, p: np.ndarray, mask: np.ndarray) -> Dict[str, float]:
    ym = y[mask]
    pm = np.clip(p[mask].astype(np.float64), 1e-7, 1.0 - 1e-7)
    brier = float(brier_score_loss(ym, pm))
    mort = float(ym.mean())
    bss = 1.0 - brier / max(mort * (1.0 - mort), 1e-9)
    return {
        "N": int(mask.sum()),
        "Cov": round(float(mask.mean()), 4),
        "Mort": round(mort, 4),
        "AUROC": round(float(roc_auc_score(ym, pm)), 4),
        "AUPRC": round(float(average_precision_score(ym, pm)), 4),
        "Brier": round(brier, 4),
        "BSS": round(bss, 4),
        "ECE_unif": round(float(binary_ece_uniform(ym, pm, 15)), 4),
    }


def _get_lgbm_extra_scenarios(cfg: JUCOv2Config, df_mimic: pd.DataFrame, folds) -> Dict[int, Dict[str, np.ndarray]]:
    """Fast (~70s total) 5-fold TunedLightGBM predictions on MNAR_50 & Partial_Shift (plus Fold 0 MNAR_30/70)."""
    cache_path = os.path.join(OUT_DIR, "lgbm_5fold_mnar_partial.npz")
    if os.path.exists(cache_path):
        z = np.load(cache_path, allow_pickle=False)
        out: Dict[int, Dict[str, np.ndarray]] = {k: {} for k in range(5)}
        for key in z.files:
            fk = int(key.split("__")[0][1:])
            sc = key.split("__")[1]
            out[fk][sc] = z[key]
        print("[Exp 1 Prep] Loaded cached 5-fold LightGBM MNAR_50/Partial_Shift predictions.", flush=True)
        return out

    t0 = time.time()
    save_d: Dict[str, np.ndarray] = {}
    out = {k: {} for k in range(5)}
    for k in range(5):
        seed_k = cfg.seed + k
        tr_full_idx, test_idx = folds[k]
        df_tr_full = df_mimic.iloc[tr_full_idx].reset_index(drop=True)
        df_test = df_mimic.iloc[test_idx].reset_index(drop=True)
        inner = four_way_inner_split(
            df_tr_full["mortality"].to_numpy(dtype=np.int32),
            df_tr_full["subject_id"].to_numpy(),
            ratios=cfg.inner_ratios,
            seed=seed_k,
        )
        df_tr = df_tr_full.iloc[inner["tr"]].reset_index(drop=True)
        df_val = df_tr_full.iloc[inner["val"]].reset_index(drop=True)
        df_cal1 = df_tr_full.iloc[inner["cal1"]].reset_index(drop=True)
        fb = FoldFeatureBuilder(include_mnar_indicators=True).fit(df_tr)
        X_tr, y_tr = fb.transform(df_tr), df_tr["mortality"].to_numpy(dtype=np.int32)
        X_val, y_val = fb.transform(df_val), df_val["mortality"].to_numpy(dtype=np.int32)
        X_c1, y_c1 = fb.transform(df_cal1), df_cal1["mortality"].to_numpy(dtype=np.int32)

        m_lgb = TunedLightGBM(seed=seed_k, n_jobs=cfg.n_jobs).fit(X_tr, y_tr, X_val, y_val)
        cal_l = ProbabilityCalibrator(cfg.calibrator_type).fit(m_lgb.predict_proba(X_c1)[:, 1], y_c1)

        df_m50 = apply_test_time_mnar_dropout(df_test, df_tr, rate=0.50, beta=-1.0, seed=seed_k * 100 + 50)
        df_part, _ = apply_partial_hospital_panel_shift(df_test, ["ABG", "Liver", "Coagulation"], drop_prob=0.50, seed=seed_k)
        p_m50 = cal_l.transform(m_lgb.predict_proba(fb.transform(df_m50))[:, 1]).astype(np.float32)
        p_part = cal_l.transform(m_lgb.predict_proba(fb.transform(df_part))[:, 1]).astype(np.float32)
        out[k]["MNAR_50"] = p_m50
        out[k]["Partial_Shift"] = p_part
        save_d[f"f{k}__MNAR_50"] = p_m50
        save_d[f"f{k}__Partial_Shift"] = p_part
    np.savez_compressed(cache_path, **save_d)
    print(f"[Exp 1 Prep] Computed 5-fold LightGBM MNAR_50/Partial_Shift in {time.time() - t0:.1f}s", flush=True)
    return out


def _get_fold0_mnar30_70(cfg: JUCOv2Config, df_mimic: pd.DataFrame, folds) -> Dict[str, np.ndarray]:
    """Fast Fold-0 check (~3.5 min) for MNAR_30 & MNAR_70 across LGBM, MICE+XGB+Gate-C2, and JUCO-v2 (-W)."""
    cache_path = os.path.join(OUT_DIR, "fold0_mnar30_70.npz")
    if os.path.exists(cache_path):
        z = np.load(cache_path, allow_pickle=False)
        print("[Exp 1 Prep] Loaded cached Fold-0 MNAR_30/MNAR_70 arrays.", flush=True)
        return {k: z[k] for k in z.files}

    t0 = time.time()
    k = 0
    seed_k = cfg.seed + k
    cfg_k = JUCOv2Config(seed=seed_k, n_jobs=cfg.n_jobs)
    with open(os.path.join(BASE_DIR, "results", "stage3b", "checkpoints", "mimic_fold_0_meta.json")) as f:
        meta = json.load(f)
    eta_k, gamma_k = float(meta["eta"]), float(meta["gamma"])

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
    X_tr, X_val, X_c1, X_c2 = fb.transform(df_tr), fb.transform(df_val), fb.transform(df_cal1), fb.transform(df_cal2)

    imp = UnbiasedCQRImputer(cfg_k).fit(
        X_tr, X_val, X_c1, fb.col_analyte_, fb.impute_target_mask_,
        col_analyte_set=fb.col_analyte_set_, verbose=False,
    )
    m_lgb = TunedLightGBM(seed=seed_k, n_jobs=cfg.n_jobs).fit(X_tr, y_tr, X_val, y_val)
    cal_l = ProbabilityCalibrator(cfg.calibrator_type).fit(m_lgb.predict_proba(X_c1)[:, 1], y_c1)

    m_mice = MICE_XGB(seed=seed_k, n_jobs=cfg.n_jobs).fit(X_tr, y_tr, X_val, y_val)
    cal_m = ProbabilityCalibrator(cfg.calibrator_type).fit(m_mice.predict_proba(X_c1)[:, 1], y_c1)
    w_cont, w_targ = _extract_xgb_gain_weights(m_mice, X_tr.shape[1], ~fb.is_binary_, fb.impute_target_mask_)

    b_a2 = _build_juco_bundle(
        "JUCO-v2 (-W)", cfg_k, fb, imp, X_tr, y_tr, X_c1, y_c1, X_c2, y_c2,
        eta=eta_k, gamma=gamma_k, criterion="ig", use_cqr=True, use_widths=False,
        use_crisp_median=False, use_dual_gate=True, use_dw_route=True, seed_offset=20,
    )

    out_d: Dict[str, np.ndarray] = {"y_test": y_test}
    # Also save exact D_cal2 clean DW-U_route and Gate-C2 for Fold 0 verification!
    _, _, epi_c2_j, _ = _predict_bundle(b_a2, X_c2)
    gates_c2 = _compute_input_space_gates(X_c2, imp, fb, w_cont, w_targ)
    out_d["cal2__epi_juco"] = epi_c2_j.astype(np.float32)
    out_d["cal2__epi_c2"] = gates_c2["MICE+XGB + Gate-C2 (Gain*CQR)"].astype(np.float32)

    for rate in (0.30, 0.70):
        sc = f"MNAR_{int(rate*100)}"
        df_m = apply_test_time_mnar_dropout(df_test, df_tr, rate=rate, beta=-1.0, seed=seed_k * 100 + int(rate * 100))
        X_s = fb.transform(df_m)
        out_d[f"{sc}__p_lgb"] = cal_l.transform(m_lgb.predict_proba(X_s)[:, 1]).astype(np.float32)
        out_d[f"{sc}__p_mice"] = cal_m.transform(m_mice.predict_proba(X_s)[:, 1]).astype(np.float32)
        gates_s = _compute_input_space_gates(X_s, imp, fb, w_cont, w_targ)
        out_d[f"{sc}__epi_c2"] = gates_s["MICE+XGB + Gate-C2 (Gain*CQR)"].astype(np.float32)
        pc_j, u_j, epi_j, _ = _predict_bundle(b_a2, X_s)
        out_d[f"{sc}__p_juco"] = pc_j.astype(np.float32)
        out_d[f"{sc}__u_juco"] = u_j.astype(np.float32)
        out_d[f"{sc}__epi_juco"] = epi_j.astype(np.float32)

    np.savez_compressed(cache_path, **out_d)
    print(f"[Exp 1 Prep] Computed Fold-0 MNAR_30/MNAR_70 in {time.time() - t0:.1f}s", flush=True)
    del imp, m_lgb, m_mice, b_a2
    gc.collect()
    return out_d


def run_exp1_2_3(cfg: JUCOv2Config, df_mimic: pd.DataFrame, df_eicu: pd.DataFrame, folds) -> None:
    s3b_ckpt = os.path.join(BASE_DIR, "results", "stage3b", "checkpoints")
    s3d_ckpt = os.path.join(BASE_DIR, "results", "input_gate_audit", "checkpoints")

    s3b_oofs = [np.load(os.path.join(s3b_ckpt, f"mimic_fold_{k}_oof.npz"), allow_pickle=True) for k in range(5)]
    s3b_zs = [np.load(os.path.join(s3b_ckpt, f"mimic_fold_{k}_eicu_zs.npz"), allow_pickle=False) for k in range(5)]
    s3d_oofs = [np.load(os.path.join(s3d_ckpt, f"litmus_fold_{k}.npz"), allow_pickle=False) for k in range(5)]
    s3d_zs = [np.load(os.path.join(s3d_ckpt, f"litmus_fold_{k}_eicu.npz"), allow_pickle=False) for k in range(5)]

    lgbm_extra = _get_lgbm_extra_scenarios(cfg, df_mimic, folds)
    f0_m3070 = _get_fold0_mnar30_70(cfg, df_mimic, folds)

    j_key = "JUCO-v2 (-W, DW-U_route)"
    jpw_key = "JUCO-v2 (+W, DW-U_route)"
    c2_key = "MICE+XGB + Gate-C2 (Gain*CQR)"
    y_e = df_eicu["mortality"].to_numpy(dtype=np.int32)

    # Leakage-free out-of-fold clean quantile calibration (strictly folds j != k -> never touches test fold k!)
    clean_epi_j = [z[f"Clean__epi__{j_key}"].astype(np.float64) for z in s3d_oofs]
    clean_epi_c2 = [z[f"Clean__epi__{c2_key}"].astype(np.float64) for z in s3d_oofs]

    # Verify out-of-fold clean q95 closely matches exact D_cal2 tau_epi
    cal2_tau_f0 = float(np.quantile(f0_m3070["cal2__epi_juco"], 0.95))
    oof_tau_f0 = float(np.quantile(np.concatenate([clean_epi_j[j] for j in range(1, 5)]), 0.95))
    print(f"[Leakage Check] Fold-0 D_cal2 q95={cal2_tau_f0:.5f} vs OOF(j!=0) clean q95={oof_tau_f0:.5f}", flush=True)

    # Collect per-fold arrays for 5-fold MIMIC scenarios
    # Scenarios available across all 5 folds: Clean, MNAR_50, Drop3, Partial_Shift
    def _get_fold_scenario(k: int, sc: str) -> Dict[str, np.ndarray]:
        z3d = s3d_oofs[k]
        z3b = s3b_oofs[k]
        yk = z3d["y_test"].astype(np.int32)
        p_juco = z3d[f"{sc}__p__{j_key}"].astype(np.float64)
        u_juco = z3d[f"{sc}__u__{j_key}"].astype(np.float64)
        epi_juco = z3d[f"{sc}__epi__{j_key}"].astype(np.float64)
        p_juco_pw = z3d[f"{sc}__p__{jpw_key}"].astype(np.float64)
        u_juco_pw = z3d[f"{sc}__u__{jpw_key}"].astype(np.float64)
        p_mice = z3d[f"{sc}__p__{c2_key}"].astype(np.float64)
        epi_c2 = z3d[f"{sc}__epi__{c2_key}"].astype(np.float64)
        if sc == "Clean":
            p_lgb = z3b["clean_p__TunedLightGBM"].astype(np.float64)
            p_ens = z3b["clean_p__5-Seed LGBM Ensemble (DualGate)"].astype(np.float64)
            u_ens = z3b["clean_u__5-Seed LGBM Ensemble (DualGate)"].astype(np.float64)
        elif sc == "Drop3":
            p_lgb = z3b["drop3_p__TunedLightGBM"].astype(np.float64)
            p_ens = z3b["drop3_p__5-Seed LGBM Ensemble (DualGate)"].astype(np.float64)
            u_ens = z3b["drop3_u__5-Seed LGBM Ensemble (DualGate)"].astype(np.float64)
        else:
            p_lgb = lgbm_extra[k][sc].astype(np.float64)
            p_ens = None
            u_ens = None
        return {
            "y": yk, "p_juco": p_juco, "u_juco": u_juco, "epi_juco": epi_juco,
            "p_juco_pw": p_juco_pw, "u_juco_pw": u_juco_pw,
            "p_mice": p_mice, "epi_c2": epi_c2, "p_lgb": p_lgb,
            "p_ens": p_ens, "u_ens": u_ens,
        }

    # ========================== EXPERIMENT 1: ADAPTIVE FUSION ==========================
    schedules = [
        ("q80_q99", 0.80, 0.99),
        ("q70_q98", 0.70, 0.98),
        ("q85_q995", 0.85, 0.995),
    ]
    exp1_rows = []

    for sc in ("Clean", "MNAR_50", "Drop3", "Partial_Shift"):
        # Compute 5-fold mean metrics for every comparator
        fold_buckets: Dict[str, List[Dict[str, float]]] = {}
        for k in range(5):
            d = _get_fold_scenario(k, sc)
            yk = d["y"]
            ref_j = np.concatenate([clean_epi_j[j] for j in range(5) if j != k])
            ref_c2 = np.concatenate([clean_epi_c2[j] for j in range(5) if j != k])

            entries = [
                ("TunedLightGBM", d["p_lgb"], d["p_lgb"] * (1 - d["p_lgb"]), 0.0),
                ("MICE+XGBoost", d["p_mice"], d["p_mice"] * (1 - d["p_mice"]), 0.0),
                ("JUCO-v2 (-W)", d["p_juco"], d["u_juco"], 1.0),
                ("JUCO-v2 (+W)", d["p_juco_pw"], d["u_juco_pw"], 1.0),
                ("Fixed 50/50 (LGBM+JUCO)", 0.5 * d["p_lgb"] + 0.5 * d["p_juco"], None, 0.5),
                ("Fixed 70/30 (LGBM+JUCO)", 0.7 * d["p_lgb"] + 0.3 * d["p_juco"], None, 0.3),
                ("Fixed 50/50 (MICE+JUCO)", 0.5 * d["p_mice"] + 0.5 * d["p_juco"], None, 0.5),
                ("Fixed 70/30 (MICE+JUCO)", 0.7 * d["p_mice"] + 0.3 * d["p_juco"], None, 0.3),
            ]
            # Adaptive DW-U_route Fusion across schedules
            for sname, ql, qh in schedules:
                tl, th = float(np.quantile(ref_j, ql)), float(np.quantile(ref_j, qh))
                alpha_j = np.clip((d["epi_juco"] - tl) / max(th - tl, 1e-8), 0.0, 1.0)
                p_hl = (1.0 - alpha_j) * d["p_lgb"] + alpha_j * d["p_juco"]
                p_hm = (1.0 - alpha_j) * d["p_mice"] + alpha_j * d["p_juco"]
                entries.append((f"Adapt-DW[{sname}] (LGBM+JUCO)", p_hl, p_hl * (1 - p_hl), float(alpha_j.mean())))
                entries.append((f"Adapt-DW[{sname}] (MICE+JUCO)", p_hm, p_hm * (1 - p_hm), float(alpha_j.mean())))

                if sname == "q80_q99":
                    tl_c, th_c = float(np.quantile(ref_c2, ql)), float(np.quantile(ref_c2, qh))
                    alpha_c = np.clip((d["epi_c2"] - tl_c) / max(th_c - tl_c, 1e-8), 0.0, 1.0)
                    p_cl = (1.0 - alpha_c) * d["p_lgb"] + alpha_c * d["p_juco"]
                    p_cm = (1.0 - alpha_c) * d["p_mice"] + alpha_c * d["p_juco"]
                    entries.append(("Adapt-GateC2[q80_q99] (LGBM+JUCO)", p_cl, p_cl * (1 - p_cl), float(alpha_c.mean())))
                    entries.append(("Adapt-GateC2[q80_q99] (MICE+JUCO)", p_cm, p_cm * (1 - p_cm), float(alpha_c.mean())))

            for name, pv, uv, ma in entries:
                u_use = pv * (1.0 - pv) if uv is None else uv
                m_row = _eval_row(yk, pv, u_use)
                m_row["Mean_Alpha"] = round(ma, 4)
                fold_buckets.setdefault(name, []).append(m_row)

        for name, blist in fold_buckets.items():
            df_b = pd.DataFrame(blist)
            agg = {"Scenario": sc, "Scope": "MIMIC_5Fold", "Method": name}
            for c in df_b.columns:
                agg[c] = round(float(df_b[c].mean()), 4)
            exp1_rows.append(agg)

    # Fold-0 MNAR_30 & MNAR_70 check (using exact Fold-0 D_cal2 clean quantiles!)
    c2_j_f0 = f0_m3070["cal2__epi_juco"].astype(np.float64)
    c2_c2_f0 = f0_m3070["cal2__epi_c2"].astype(np.float64)
    y_f0 = f0_m3070["y_test"].astype(np.int32)
    for sc in ("MNAR_30", "MNAR_70"):
        pl = f0_m3070[f"{sc}__p_lgb"].astype(np.float64)
        pm = f0_m3070[f"{sc}__p_mice"].astype(np.float64)
        pj = f0_m3070[f"{sc}__p_juco"].astype(np.float64)
        uj = f0_m3070[f"{sc}__u_juco"].astype(np.float64)
        ej = f0_m3070[f"{sc}__epi_juco"].astype(np.float64)
        ec = f0_m3070[f"{sc}__epi_c2"].astype(np.float64)

        f0_entries = [
            ("TunedLightGBM", pl, pl * (1 - pl), 0.0),
            ("MICE+XGBoost", pm, pm * (1 - pm), 0.0),
            ("JUCO-v2 (-W)", pj, uj, 1.0),
            ("Fixed 50/50 (LGBM+JUCO)", 0.5 * pl + 0.5 * pj, None, 0.5),
            ("Fixed 70/30 (LGBM+JUCO)", 0.7 * pl + 0.3 * pj, None, 0.3),
            ("Fixed 50/50 (MICE+JUCO)", 0.5 * pm + 0.5 * pj, None, 0.5),
            ("Fixed 70/30 (MICE+JUCO)", 0.7 * pm + 0.3 * pj, None, 0.3),
        ]
        for sname, ql, qh in schedules:
            tl, th = float(np.quantile(c2_j_f0, ql)), float(np.quantile(c2_j_f0, qh))
            aj = np.clip((ej - tl) / max(th - tl, 1e-8), 0.0, 1.0)
            phl = (1.0 - aj) * pl + aj * pj
            phm = (1.0 - aj) * pm + aj * pj
            f0_entries.append((f"Adapt-DW[{sname}] (LGBM+JUCO)", phl, phl * (1 - phl), float(aj.mean())))
            f0_entries.append((f"Adapt-DW[{sname}] (MICE+JUCO)", phm, phm * (1 - phm), float(aj.mean())))
            if sname == "q80_q99":
                tl_c, th_c = float(np.quantile(c2_c2_f0, ql)), float(np.quantile(c2_c2_f0, qh))
                ac = np.clip((ec - tl_c) / max(th_c - tl_c, 1e-8), 0.0, 1.0)
                pcl = (1.0 - ac) * pl + ac * pj
                pcm = (1.0 - ac) * pm + ac * pj
                f0_entries.append(("Adapt-GateC2[q80_q99] (LGBM+JUCO)", pcl, pcl * (1 - pcl), float(ac.mean())))
                f0_entries.append(("Adapt-GateC2[q80_q99] (MICE+JUCO)", pcm, pcm * (1 - pcm), float(ac.mean())))
        for name, pv, uv, ma in f0_entries:
            u_use = pv * (1.0 - pv) if uv is None else uv
            r = _eval_row(y_f0, pv, u_use)
            r["Mean_Alpha"] = round(ma, 4)
            exp1_rows.append({"Scenario": sc, "Scope": "MIMIC_Fold0", "Method": name, **r})

    # Zero-Shot eICU (5-fold ensemble across all 130,853 stays!)
    p_lgb_e = np.mean([z["p__TunedLightGBM"].astype(np.float64) for z in s3b_zs], axis=0)
    p_mice_e = np.mean([z[f"p__{c2_key}"].astype(np.float64) for z in s3d_zs], axis=0)
    p_juco_e = np.mean([z[f"p__{j_key}"].astype(np.float64) for z in s3d_zs], axis=0)
    u_juco_e = np.mean([z[f"u__{j_key}"].astype(np.float64) for z in s3d_zs], axis=0)
    epi_juco_e = np.mean([z[f"epi__{j_key}"].astype(np.float64) for z in s3d_zs], axis=0)
    p_jucopw_e = np.mean([z[f"p__{jpw_key}"].astype(np.float64) for z in s3d_zs], axis=0)
    u_jucopw_e = np.mean([z[f"u__{jpw_key}"].astype(np.float64) for z in s3d_zs], axis=0)
    epi_c2_e = np.mean([z[f"epi__{c2_key}"].astype(np.float64) for z in s3d_zs], axis=0)

    # Per-fold fusion averaged across the 5 folds on eICU (100% consistent with fold-level deployment!)
    e_ref_j_all = np.concatenate(clean_epi_j)
    e_ref_c2_all = np.concatenate(clean_epi_c2)
    zs_entries = [
        ("TunedLightGBM", p_lgb_e, p_lgb_e * (1 - p_lgb_e), 0.0),
        ("MICE+XGBoost", p_mice_e, p_mice_e * (1 - p_mice_e), 0.0),
        ("JUCO-v2 (-W)", p_juco_e, u_juco_e, 1.0),
        ("JUCO-v2 (+W)", p_jucopw_e, u_jucopw_e, 1.0),
        ("Fixed 50/50 (LGBM+JUCO)", 0.5 * p_lgb_e + 0.5 * p_juco_e, None, 0.5),
        ("Fixed 70/30 (LGBM+JUCO)", 0.7 * p_lgb_e + 0.3 * p_juco_e, None, 0.3),
        ("Fixed 50/50 (MICE+JUCO)", 0.5 * p_mice_e + 0.5 * p_juco_e, None, 0.5),
        ("Fixed 70/30 (MICE+JUCO)", 0.7 * p_mice_e + 0.3 * p_juco_e, None, 0.3),
    ]
    zs_hyb_cache: Dict[str, np.ndarray] = {}
    for sname, ql, qh in schedules:
        p_hl_folds, p_hm_folds, a_folds = [], [], []
        for k in range(5):
            ref_jk = np.concatenate([clean_epi_j[j] for j in range(5) if j != k])
            tl, th = float(np.quantile(ref_jk, ql)), float(np.quantile(ref_jk, qh))
            ek = s3d_zs[k][f"epi__{j_key}"].astype(np.float64)
            ak = np.clip((ek - tl) / max(th - tl, 1e-8), 0.0, 1.0)
            p_hl_folds.append((1.0 - ak) * s3b_zs[k]["p__TunedLightGBM"].astype(np.float64) + ak * s3d_zs[k][f"p__{j_key}"].astype(np.float64))
            p_hm_folds.append((1.0 - ak) * s3d_zs[k][f"p__{c2_key}"].astype(np.float64) + ak * s3d_zs[k][f"p__{j_key}"].astype(np.float64))
            a_folds.append(ak)
        phl_e = np.mean(p_hl_folds, axis=0)
        phm_e = np.mean(p_hm_folds, axis=0)
        ma_e = float(np.mean(a_folds))
        zs_entries.append((f"Adapt-DW[{sname}] (LGBM+JUCO)", phl_e, phl_e * (1 - phl_e), ma_e))
        zs_entries.append((f"Adapt-DW[{sname}] (MICE+JUCO)", phm_e, phm_e * (1 - phm_e), ma_e))
        if sname == "q80_q99":
            zs_hyb_cache["lgbm_juco"] = phl_e
            zs_hyb_cache["mice_juco"] = phm_e
            p_cl_folds, p_cm_folds, ac_folds = [], [], []
            for k in range(5):
                ref_ck = np.concatenate([clean_epi_c2[j] for j in range(5) if j != k])
                tl, th = float(np.quantile(ref_ck, ql)), float(np.quantile(ref_ck, qh))
                ek = s3d_zs[k][f"epi__{c2_key}"].astype(np.float64)
                ak = np.clip((ek - tl) / max(th - tl, 1e-8), 0.0, 1.0)
                p_cl_folds.append((1.0 - ak) * s3b_zs[k]["p__TunedLightGBM"].astype(np.float64) + ak * s3d_zs[k][f"p__{j_key}"].astype(np.float64))
                p_cm_folds.append((1.0 - ak) * s3d_zs[k][f"p__{c2_key}"].astype(np.float64) + ak * s3d_zs[k][f"p__{j_key}"].astype(np.float64))
                ac_folds.append(ak)
            zs_entries.append(("Adapt-GateC2[q80_q99] (LGBM+JUCO)", np.mean(p_cl_folds, axis=0), None, float(np.mean(ac_folds))))
            zs_entries.append(("Adapt-GateC2[q80_q99] (MICE+JUCO)", np.mean(p_cm_folds, axis=0), None, float(np.mean(ac_folds))))

    for name, pv, uv, ma in zs_entries:
        u_use = pv * (1.0 - pv) if uv is None else uv
        r = _eval_row(y_e, pv, u_use)
        r["Mean_Alpha"] = round(ma, 4)
        exp1_rows.append({"Scenario": "ZeroShot_eICU", "Scope": "eICU_130k_5Fold", "Method": name, **r})

    df_e1 = pd.DataFrame(exp1_rows)
    df_e1.to_csv(os.path.join(OUT_DIR, "exp1_adaptive_fusion.csv"), index=False)
    print("\n================ EXP 1: ADAPTIVE FUSION (KEY COMPARISONS) ================")
    keep_m = [
        "TunedLightGBM", "MICE+XGBoost", "JUCO-v2 (-W)",
        "Fixed 50/50 (LGBM+JUCO)", "Fixed 70/30 (LGBM+JUCO)",
        "Adapt-DW[q80_q99] (LGBM+JUCO)", "Adapt-GateC2[q80_q99] (LGBM+JUCO)",
        "Fixed 50/50 (MICE+JUCO)", "Adapt-DW[q80_q99] (MICE+JUCO)", "Adapt-GateC2[q80_q99] (MICE+JUCO)",
    ]
    print(df_e1[df_e1["Method"].isin(keep_m)][["Scenario", "Method", "AUROC", "AUPRC", "Brier", "ECE_unif", "AURC_Brier", "Mean_Alpha"]].to_string(index=False))

    # ========================== EXPERIMENT 2: ROUTING-ENTROPY TEMPERATURE SCALING ==========================
    exp2_rows = []
    for sc in ("Clean", "MNAR_50", "Drop3"):
        buckets: Dict[str, List[Dict[str, float]]] = {}
        for k in range(5):
            d = _get_fold_scenario(k, sc)
            yk = d["y"]
            ref_j = np.concatenate([clean_epi_j[j] for j in range(5) if j != k])
            t80, t90, t99 = float(np.quantile(ref_j, 0.80)), float(np.quantile(ref_j, 0.90)), float(np.quantile(ref_j, 0.99))
            s_ref = max(float(np.std(ref_j)), 1e-6)
            aj = np.clip((d["epi_juco"] - t80) / max(t99 - t80, 1e-8), 0.0, 1.0)
            p_hl = (1.0 - aj) * d["p_lgb"] + aj * d["p_juco"]
            p_hm = (1.0 - aj) * d["p_mice"] + aj * d["p_juco"]
            exc = np.maximum(0.0, (d["epi_juco"] - t90) / s_ref)

            # Baselines
            cands = [
                ("JUCO-v2 (-W) [TailGated]", d["p_juco"], d["u_juco"]),
                ("JUCO-v2 (-W) [EntropyOnly]", d["p_juco"], d["p_juco"] * (1 - d["p_juco"])),
                ("MICE+XGBoost", d["p_mice"], d["p_mice"] * (1 - d["p_mice"])),
            ]
            if d["p_ens"] is not None:
                cands.append(("5-Seed LGBM (DualGate)", d["p_ens"], d["u_ens"]))

            for base_lbl, p_base in [
                ("JUCO-v2 (-W)", d["p_juco"]),
                ("Adapt-DW (LGBM+JUCO)", p_hl),
                ("Adapt-DW (MICE+JUCO)", p_hm),
            ]:
                for kap in (0.0, 0.10, 0.25, 0.50):
                    T_i = 1.0 + kap * exc
                    p_t = _sigmoid(_logit(p_base) / T_i)
                    cands.append((f"{base_lbl} + Temp(k={kap:.2f})", p_t, p_t * (1.0 - p_t)))

            for cname, pv, uv in cands:
                buckets.setdefault(cname, []).append(_eval_row(yk, pv, uv))

        for cname, blist in buckets.items():
            df_b = pd.DataFrame(blist)
            agg = {"Scenario": sc, "Method": cname}
            for c in df_b.columns:
                agg[c] = round(float(df_b[c].mean()), 4)
            exp2_rows.append(agg)

    # Fold-0 MNAR_70 Temperature Scaling check
    t80_0, t90_0, t99_0 = float(np.quantile(c2_j_f0, 0.80)), float(np.quantile(c2_j_f0, 0.90)), float(np.quantile(c2_j_f0, 0.99))
    s_ref_0 = max(float(np.std(c2_j_f0)), 1e-6)
    pl70 = f0_m3070["MNAR_70__p_lgb"].astype(np.float64)
    pm70 = f0_m3070["MNAR_70__p_mice"].astype(np.float64)
    pj70 = f0_m3070["MNAR_70__p_juco"].astype(np.float64)
    uj70 = f0_m3070["MNAR_70__u_juco"].astype(np.float64)
    ej70 = f0_m3070["MNAR_70__epi_juco"].astype(np.float64)
    aj70 = np.clip((ej70 - t80_0) / max(t99_0 - t80_0, 1e-8), 0.0, 1.0)
    phl70 = (1.0 - aj70) * pl70 + aj70 * pj70
    phm70 = (1.0 - aj70) * pm70 + aj70 * pj70
    exc70 = np.maximum(0.0, (ej70 - t90_0) / s_ref_0)
    for cname, pv, uv in [
        ("JUCO-v2 (-W) [TailGated]", pj70, uj70),
        ("JUCO-v2 (-W) [EntropyOnly]", pj70, pj70 * (1 - pj70)),
        ("MICE+XGBoost", pm70, pm70 * (1 - pm70)),
    ]:
        exp2_rows.append({"Scenario": "MNAR_70_F0", "Method": cname, **_eval_row(y_f0, pv, uv)})
    for base_lbl, pb in [("JUCO-v2 (-W)", pj70), ("Adapt-DW (LGBM+JUCO)", phl70), ("Adapt-DW (MICE+JUCO)", phm70)]:
        for kap in (0.0, 0.10, 0.25, 0.50):
            pt = _sigmoid(_logit(pb) / (1.0 + kap * exc70))
            exp2_rows.append({"Scenario": "MNAR_70_F0", "Method": f"{base_lbl} + Temp(k={kap:.2f})", **_eval_row(y_f0, pt, pt * (1 - pt))})

    # Zero-Shot eICU Temperature Scaling check
    t90_e = float(np.quantile(e_ref_j_all, 0.90))
    s_ref_e = max(float(np.std(e_ref_j_all)), 1e-6)
    exc_e = np.maximum(0.0, (epi_juco_e - t90_e) / s_ref_e)
    p_ens_e = np.mean([z["p__5-Seed LGBM Ensemble (DualGate)"].astype(np.float64) for z in s3b_zs], axis=0)
    u_ens_e = np.mean([z["u__5-Seed LGBM Ensemble (DualGate)"].astype(np.float64) for z in s3b_zs], axis=0)
    for cname, pv, uv in [
        ("JUCO-v2 (-W) [TailGated]", p_juco_e, u_juco_e),
        ("JUCO-v2 (-W) [EntropyOnly]", p_juco_e, p_juco_e * (1 - p_juco_e)),
        ("MICE+XGBoost", p_mice_e, p_mice_e * (1 - p_mice_e)),
        ("5-Seed LGBM (DualGate)", p_ens_e, u_ens_e),
    ]:
        exp2_rows.append({"Scenario": "ZeroShot_eICU", "Method": cname, **_eval_row(y_e, pv, uv)})
    for base_lbl, pb in [
        ("JUCO-v2 (-W)", p_juco_e),
        ("Adapt-DW (LGBM+JUCO)", zs_hyb_cache["lgbm_juco"]),
        ("Adapt-DW (MICE+JUCO)", zs_hyb_cache["mice_juco"]),
    ]:
        for kap in (0.0, 0.10, 0.25, 0.50):
            pt = _sigmoid(_logit(pb) / (1.0 + kap * exc_e))
            exp2_rows.append({"Scenario": "ZeroShot_eICU", "Method": f"{base_lbl} + Temp(k={kap:.2f})", **_eval_row(y_e, pt, pt * (1 - pt))})

    df_e2 = pd.DataFrame(exp2_rows)
    df_e2.to_csv(os.path.join(OUT_DIR, "exp2_temp_scaling.csv"), index=False)
    print("\n================ EXP 2: ROUTING-ENTROPY TEMPERATURE SCALING ================")
    print(df_e2[["Scenario", "Method", "AUROC", "Brier", "NLL", "ECE_unif", "AURC_Brier", "AURC_NLL"]].to_string(index=False))

    # ========================== EXPERIMENT 3: EXACT MATCHED-COVERAGE (10.64%) ZERO-SHOT eICU ==========================
    tau_j_e = float(np.mean([z[f"tau__{j_key}"][0] for z in s3d_zs]))
    n_target = int(np.sum(epi_juco_e <= tau_j_e))  # exact 13,917 stays = 10.64%
    print(f"\n[Exp 3] Exact matched retained coverage target: N={n_target} ({n_target/len(y_e)*100:.2f}%)", flush=True)

    p_cat_e = np.mean([z["p__TunedCatBoost (DualGate-VE)"].astype(np.float64) for z in s3b_zs], axis=0)
    epi_cat_e = np.mean([z["epi__TunedCatBoost (DualGate-VE)"].astype(np.float64) for z in s3b_zs], axis=0)
    epi_ens_e = np.mean([z["epi__5-Seed LGBM Ensemble (DualGate)"].astype(np.float64) for z in s3b_zs], axis=0)
    epi_c2t_e = np.mean([z["epi__MICE+XGB + Gate-C2T (TargCQR)"].astype(np.float64) for z in s3d_zs], axis=0)
    epi_ga_e = np.mean([z["epi__MICE+XGB + Gate-A (MissRate)"].astype(np.float64) for z in s3d_zs], axis=0)

    exp3_rows = []
    for name, pv, epi_v in [
        ("JUCO-v2 (-W, DW-U_route)", p_juco_e, epi_juco_e),
        ("Adapt-DW (LGBM+JUCO)", zs_hyb_cache["lgbm_juco"], epi_juco_e),
        ("Adapt-DW (MICE+JUCO)", zs_hyb_cache["mice_juco"], epi_juco_e),
        ("MICE+XGB + Gate-C2 (Gain*CQR)", p_mice_e, epi_c2_e),
        ("MICE+XGB + Gate-C2T (TargCQR)", p_mice_e, epi_c2t_e),
        ("MICE+XGB + Gate-A (MissRate)", p_mice_e, epi_ga_e),
        ("TunedCatBoost (VE)", p_cat_e, epi_cat_e),
        ("5-Seed LGBM Ensemble (Std)", p_ens_e, epi_ens_e),
    ]:
        # Deterministic tie-breaking via p*(1-p) for discrete gates like Gate-A
        order = np.lexsort((pv * (1.0 - pv), epi_v))
        mk = np.zeros(len(y_e), dtype=bool)
        mk[order[:n_target]] = True
        exp3_rows.append({"Method": name, **_eval_subset(y_e, pv, mk)})

    df_e3 = pd.DataFrame(exp3_rows)
    df_e3.to_csv(os.path.join(OUT_DIR, "exp3_matched_coverage_eicu.csv"), index=False)
    print("\n================ EXP 3: MATCHED-COVERAGE (10.64%) ZERO-SHOT eICU ================")
    print(df_e3.to_string(index=False))


# ========================== EXPERIMENT 4: SYNTHETIC THEOREMS 1 & 2 VERIFICATION ==========================
def run_exp4_synthetic_theorems() -> None:
    t0 = time.time()
    rng = np.random.RandomState(42)
    N = 20000
    # 5 causal MNAR features (0..4), 5 always-observed causal features (5..9), 10 irrelevant noise features (10..19)
    S = rng.randn(N)
    X_causal_mnar = S[:, None] + 0.55 * rng.randn(N, 5)
    X_causal_obs = 0.65 * S[:, None] + 0.75 * rng.randn(N, 5)
    X_noise = rng.randn(N, 10)
    X_raw = np.hstack([X_causal_mnar, X_causal_obs, X_noise])

    # Outcome depends strictly on causal features 0..9 (prevalence ~ 16%)
    logits_y = -2.1 + 1.35 * S + 0.45 * X_causal_mnar.mean(axis=1) + 0.30 * X_causal_obs.mean(axis=1)
    y = rng.binomial(1, _sigmoid(logits_y)).astype(np.int32)

    # Informative MNAR on causal features 0..4: low-severity patients are far more likely to be unmeasured!
    p_miss_causal = _sigmoid(-0.8 - 1.6 * S[:, None] + 0.2 * rng.randn(N, 5))
    M_causal = rng.rand(N, 5) < p_miss_causal
    M_noise = rng.rand(N, 10) < 0.08  # mild 8% MCAR on noise cols so Phase 1 fits CQR intervals on them too!

    X = X_raw.copy()
    X[:, :5][M_causal] = np.nan
    X[:, 10:][M_noise] = np.nan

    # Verify MNAR property P(Y=1 | M=1) < P(Y=1 | M=0) < 0.5
    p_y_m1 = float(y[M_causal[:, 0]].mean())
    p_y_m0 = float(y[~M_causal[:, 0]].mean())
    print(f"\n[Exp 4 Synthetic DGP] N={N}, prevalence={y.mean():.3f}, P(Y=1|M0=1)={p_y_m1:.3f} < P(Y=1|M0=0)={p_y_m0:.3f}", flush=True)

    # Append 15 binary missingness flags (for cols 0..4 and 10..19) -> exact parity for all models
    def _add_flags(X_in: np.ndarray) -> np.ndarray:
        flags = np.isnan(X_in[:, list(range(5)) + list(range(10, 20))]).astype(np.float64)
        return np.hstack([X_in, flags])

    # Clean 4-way split: tr 9600, val 2400, cal1 2400, cal2 1600, test 4000
    idx = rng.permutation(N)
    i_tr, i_val, i_c1, i_c2, i_te = idx[:9600], idx[9600:12000], idx[12000:14400], idx[14400:16000], idx[16000:]
    X_tr, y_tr = _add_flags(X[i_tr]), y[i_tr]
    X_val, y_val = _add_flags(X[i_val]), y[i_val]
    X_c1, y_c1 = _add_flags(X[i_c1]), y[i_c1]
    X_c2, y_c2 = _add_flags(X[i_c2]), y[i_c2]
    X_te_raw, y_te = X[i_te], y[i_te]

    p_tot = X_tr.shape[1]
    col_analyte = [f"f{j}" for j in range(20)] + [f"f{j}" for j in (list(range(5)) + list(range(10, 20)))]
    imp_mask = np.zeros(p_tot, dtype=bool)
    imp_mask[:5] = True
    imp_mask[10:20] = True
    cont_mask = np.zeros(p_tot, dtype=bool)
    cont_mask[:20] = True

    cfg_s = JUCOv2Config(seed=42, n_jobs=-1)
    imp = UnbiasedCQRImputer(cfg_s).fit(X_tr, X_val, X_c1, col_analyte, imp_mask, verbose=False)

    # Fit JUCO-v2 (-W) parallel fuzzy forest (100 trees, d_max=10)
    trf = AsymmetricTrapezoidTransformer(eta=0.20)
    Lc, Mc, Uc = imp.predict_intervals(X_tr, use_cqr=True)
    a_t, b_t, c_t, d_t, fz_t = trf.transform(X_tr, Lc, Mc, Uc)
    forest = FuzzyDecisionForestV2(
        n_trees=100, max_depth=10, min_leaf_samples=15, subsample_ratio=0.8,
        mtry_mode="ratio", mtry_ratio=0.35, n_quantiles=24, criterion="ig",
        eta=0.20, gamma=3.5, seed=42,
    ).fit(a_t, b_t, c_t, d_t, fz_t, y_tr)

    def _pred_juco(X_in):
        L, M, U = imp.predict_intervals(X_in, use_cqr=True)
        a, b, c, d, fz = trf.transform(X_in, L, M, U)
        return forest.predict_full(a, b, c, d, fz)

    out_c1, out_c2 = _pred_juco(X_c1), _pred_juco(X_c2)
    cal_j = ProbabilityCalibrator("platt").fit(out_c1["p1"], y_c1)
    dg_j = DualGateAbstentionProtocol(use_dw_route=True).fit(cal_j.transform(out_c2["p1"]), y_c2, out_c2)

    # Fit baselines
    m_lgb = TunedLightGBM(seed=42).fit(X_tr, y_tr, X_val, y_val)
    cal_l = ProbabilityCalibrator("platt").fit(m_lgb.predict_proba(X_c1)[:, 1], y_c1)

    m_xgb = TunedXGBoost(seed=42).fit(X_tr, y_tr, X_val, y_val)
    cal_x = ProbabilityCalibrator("platt").fit(m_xgb.predict_proba(X_c1)[:, 1], y_c1)

    m_cat = TunedCatBoost(seed=42).fit(X_tr, y_tr, X_val, y_val)
    cal_c = ProbabilityCalibrator("platt").fit(m_cat.predict_proba(X_c1)[:, 1], y_c1)
    pc2_c, ku_c2, _ = m_cat.predict_uncertainty(X_c2)
    dg_c = DualGateAbstentionProtocol().fit(cal_c.transform(pc2_c), y_c2, {"epi_unc": ku_c2})

    m_ens = FiveSeedLGBMEnsemble(seed=42).fit(X_tr, y_tr, X_val, y_val)
    cal_e = ProbabilityCalibrator("platt").fit(m_ens.predict_proba(X_c1)[:, 1], y_c1)
    pe2, std_c2 = m_ens.predict_proba_and_std(X_c2)
    dg_e = DualGateAbstentionProtocol().fit(cal_e.transform(pe2[:, 1]), y_c2, {"epi_unc": std_c2})

    m_mice = MICE_XGB(seed=42).fit(X_tr, y_tr, X_val, y_val)
    cal_m = ProbabilityCalibrator("platt").fit(m_mice.predict_proba(X_c1)[:, 1], y_c1)
    w_cont, _ = _extract_xgb_gain_weights(m_mice, p_tot, cont_mask, imp_mask)

    def _syn_gates(X_in):
        M = np.isnan(X_in[:, :20]).astype(np.float64)
        L, _, U = imp.predict_intervals(X_in, use_cqr=True)
        W = np.maximum(U[:, :20] - L[:, :20], 0.0) * M
        uA = M.mean(axis=1)
        uB = W[:, list(range(5)) + list(range(10, 20))].mean(axis=1)
        uC2 = W @ w_cont[:20]
        return {"MICE+XGB + Gate-A (MissRate)": uA, "MICE+XGB + Gate-B (MeanCQR)": uB, "MICE+XGB + Gate-C2 (Gain*CQR)": uC2}

    pc2_m = cal_m.transform(m_mice.predict_proba(X_c2)[:, 1])
    dg_syn = {gn: DualGateAbstentionProtocol().fit(pc2_m, y_c2, {"epi_unc": uv}) for gn, uv in _syn_gates(X_c2).items()}

    # Build Theorem 1 & Theorem 2 test scenarios
    X_clean = _add_flags(X_te_raw)
    # Theorem 1: 50% of test stays lose all 5 causal MNAR features
    dep_t1 = rng.rand(len(y_te)) < 0.50
    X_t1_raw = X_te_raw.copy()
    X_t1_raw[dep_t1, :5] = np.nan
    X_t1 = _add_flags(X_t1_raw)

    # Theorem 2: Drop all 10 off-path noise features vs Drop all 5 on-path causal features
    X_noise_raw = X_te_raw.copy()
    X_noise_raw[:, 10:20] = np.nan
    X_drop_noise = _add_flags(X_noise_raw)

    X_caus_raw = X_te_raw.copy()
    X_caus_raw[:, :5] = np.nan
    X_drop_causal = _add_flags(X_caus_raw)

    def _eval_all_syn(X_in):
        oj = _pred_juco(X_in)
        pj = cal_j.transform(oj["p1"])
        pl = cal_l.transform(m_lgb.predict_proba(X_in)[:, 1])
        px = cal_x.transform(m_xgb.predict_proba(X_in)[:, 1])
        pc, kuc, _ = m_cat.predict_uncertainty(X_in)
        pe, stde = m_ens.predict_proba_and_std(X_in)
        gs = _syn_gates(X_in)
        res = {
            "JUCO-v2 (-W, DW-U_route)": (oj["dw_route_entropy"], dg_j.gate2_trigger_rate(oj)),
            "TunedLightGBM (Entropy)": (pl * (1 - pl), np.nan),
            "TunedXGBoost (Entropy)": (px * (1 - px), np.nan),
            "TunedCatBoost (VE)": (kuc, dg_c.gate2_trigger_rate({"epi_unc": kuc})),
            "5-Seed LGBM (Std)": (stde, dg_e.gate2_trigger_rate({"epi_unc": stde})),
        }
        for gn, uv in gs.items():
            res[gn] = (uv, dg_syn[gn].gate2_trigger_rate({"epi_unc": uv}))
        return res

    r_cln = _eval_all_syn(X_clean)
    r_t1 = _eval_all_syn(X_t1)
    r_dn = _eval_all_syn(X_drop_noise)
    r_dc = _eval_all_syn(X_drop_causal)

    syn_rows = []
    for m in r_cln.keys():
        ood_t1 = float(roc_auc_score(dep_t1.astype(int), r_t1[m][0]))
        tc, tn, tca = r_cln[m][1], r_dn[m][1], r_dc[m][1]
        sel_t2 = (tca - tc) / max(tn - tc, 1e-4) if pd.notna(tc) else np.nan
        syn_rows.append({
            "Method": m,
            "Thm1_OOD_AUROC": round(ood_t1, 4),
            "Trig_Clean": round(tc, 4) if pd.notna(tc) else np.nan,
            "Thm2_Trig_Drop10Noise": round(tn, 4) if pd.notna(tn) else np.nan,
            "Thm2_Trig_Drop5Causal": round(tca, 4) if pd.notna(tca) else np.nan,
            "Thm2_OffPath_Delta": round(tn - tc, 4) if pd.notna(tc) else np.nan,
            "Thm2_OnPath_Delta": round(tca - tc, 4) if pd.notna(tc) else np.nan,
            "Thm2_Selectivity": round(sel_t2, 2) if pd.notna(sel_t2) else np.nan,
        })

    # Dose-response for JUCO-v2 (-W) dropping k = 0..5 causal features
    dose_rows = []
    for k_drop in range(6):
        Xd_raw = X_te_raw.copy()
        if k_drop > 0:
            Xd_raw[:, :k_drop] = np.nan
        od = _pred_juco(_add_flags(Xd_raw))
        dose_rows.append({
            "Causal_Features_Dropped": k_drop,
            "Mean_DW_U_route": round(float(od["dw_route_entropy"].mean()), 5),
            "Gate2_Trig": round(dg_j.gate2_trigger_rate(od), 4),
        })

    df_syn = pd.DataFrame(syn_rows)
    df_syn_dose = pd.DataFrame(dose_rows)
    df_syn.to_csv(os.path.join(OUT_DIR, "exp4_synthetic_theorems.csv"), index=False)
    df_syn_dose.to_csv(os.path.join(OUT_DIR, "exp4_synthetic_dose_response.csv"), index=False)
    print(f"\n================ EXP 4: SYNTHETIC THEOREMS 1 & 2 ({time.time() - t0:.1f}s) ================")
    print(df_syn.to_string(index=False))
    print("\n--- Synthetic Dose-Response (0..5 Causal Features Dropped, JUCO-v2 DW-U_route) ---")
    print(df_syn_dose.to_string(index=False))


def main() -> None:
    t0 = time.time()
    cfg = JUCOv2Config()
    df_mimic = load_mimic_trackB(cfg)
    df_eicu = load_eicu_trackB(cfg)
    folds = make_outer_folds(
        df_mimic["mortality"].to_numpy(dtype=np.int32),
        df_mimic["subject_id"].to_numpy(),
        n_splits=cfg.n_folds,
        seed=cfg.seed,
    )
    run_exp1_2_3(cfg, df_mimic, df_eicu, folds)
    run_exp4_synthetic_theorems()
    print(f"\n[STAGE 3E COMPLETE] Total elapsed: {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
