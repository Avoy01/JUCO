"""Complete 5-Fold Parity (MNAR_30/70 + Exact D_cal2 Quantiles) &
Holm-Bonferroni Paired Significance Suite.

Produces inside results/jbi_summary/:
  1. mnar30_70_ckpts (Folds 0..4 checkpoints).
  2. jbi_exp1_5fold_adaptive_fusion.csv (100% 5-fold across Clean, MNAR_30, MNAR_50, MNAR_70, Drop3, Partial_Shift, ZeroShot_eICU).
  3. jbi_exp1_schedule_sensitivity.csv (q70_q98, q80_q99, q85_q995 across all 5 folds).
  4. jbi_stats_adaptive_vs_baselines.csv (Sun-Xu DeLong + 1,000-resample patient-clustered bootstrap + Holm-Bonferroni).
  5. jbi_exp3_matched_coverage_eicu.csv + jbi_stats_matched_coverage_eicu.csv (Exact 10.64% coverage + bootstrap p-values).
"""

from __future__ import annotations

import gc
import json
import os
import shutil
import sys
import time
import warnings
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

warnings.filterwarnings("ignore", category=UserWarning)

SCRIPTS_DIR = os.path.abspath(os.path.dirname(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPTS_DIR, ".."))
for _p in (REPO_ROOT, SCRIPTS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from juco_v2.baselines import MICE_XGB, TunedLightGBM
from juco_v2.config import JUCOv2Config
from juco_v2.etl import load_eicu_trackB, load_mimic_trackB
from juco_v2.metrics import (
    binary_ece_uniform,
    evaluate_all_metrics,
    fast_delong_test,
    selective_brier_aurc,
)


def holm_bonferroni(p_vals: np.ndarray) -> np.ndarray:
    p = np.asarray(p_vals, dtype=np.float64)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, p[idx] * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj
from juco_v2.phase1_cqr import UnbiasedCQRImputer
from juco_v2.phase4_abstention import ProbabilityCalibrator
from juco_v2.splitting import FoldFeatureBuilder, four_way_inner_split, make_outer_folds
from juco_v2.stress import apply_test_time_mnar_dropout
from run_stage3b import _build_juco_bundle, _predict_bundle
from run_input_gate_audit import _compute_input_space_gates, _extract_xgb_gain_weights

DATA_DIR = os.path.join(REPO_ROOT, "results", "jbi_summary")
CKPT_DIR = os.path.join(DATA_DIR, "mnar30_70_ckpts")
os.makedirs(CKPT_DIR, exist_ok=True)


def _ensure_fold_mnar30_70(k: int, cfg: JUCOv2Config, df_mimic: pd.DataFrame, folds) -> Dict[str, np.ndarray]:
    """Compute (or load cached) Fold-k exact D_cal2 clean gates + MNAR_30 & MNAR_70 predictions."""
    ckpt_path = os.path.join(CKPT_DIR, f"fold_{k}_mnar30_70.npz")
    if os.path.exists(ckpt_path):
        z = np.load(ckpt_path, allow_pickle=False)
        print(f"[MNAR30/70 Fold {k}] Loaded cached checkpoint.", flush=True)
        return {key: z[key] for key in z.files}

    # Reuse Stage 3E Fold 0 cache directly if available!
    s3e_f0 = os.path.join(REPO_ROOT, "results", "adaptive_fusion", "fold0_mnar30_70.npz")
    if k == 0 and os.path.exists(s3e_f0):
        shutil.copy2(s3e_f0, ckpt_path)
        z = np.load(ckpt_path, allow_pickle=False)
        print("[MNAR30/70 Fold 0] Reused Stage 3E Fold 0 cache.", flush=True)
        return {key: z[key] for key in z.files}

    t0 = time.time()
    seed_k = cfg.seed + k
    cfg_k = JUCOv2Config(seed=seed_k, n_jobs=cfg.n_jobs)
    with open(os.path.join(REPO_ROOT, "results", "stage3b", "checkpoints", f"mimic_fold_{k}_meta.json")) as f:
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

    print(f"\n[MNAR30/70 Fold {k}] Fitting Phase 1 CQR + LGBM + MICE+XGB + JUCO-v2 (-W)...", flush=True)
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

    np.savez_compressed(ckpt_path, **out_d)
    print(f"[MNAR30/70 Fold {k} DONE] {time.time() - t0:.1f}s", flush=True)
    del imp, m_lgb, m_mice, b_a2
    gc.collect()
    return out_d


def _eval_row(y: np.ndarray, p: np.ndarray, u: np.ndarray) -> Dict[str, float]:
    ev = evaluate_all_metrics(y, p, u, theta_star=0.20)
    return {
        "AUROC": ev["AUROC"],
        "AUPRC": ev["AUPRC"],
        "Brier": ev["Brier"],
        "NLL": ev["NLL"],
        "ECE_unif": ev["ECE_unif"],
        "AURC_Brier": ev["AURC_Brier"],
        "AURC_NLL": ev["AURC_NLL"],
        "Sel_AUROC@90": ev["Sel_AUROC@90"],
        "Sel_AUROC@80": ev["Sel_AUROC@80"],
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


def _fast_cluster_bootstrap_deltas(
    y: np.ndarray,
    groups: np.ndarray,
    p_ref: np.ndarray,
    u_ref: np.ndarray,
    p_comp: np.ndarray,
    u_comp: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> Dict[str, Tuple[float, str, float]]:
    """Fast 1,000-resample patient-clustered paired bootstrap for AUPRC, Brier, ECE_unif, AURC_Brier (Ref - Comp)."""
    # Vectorize cluster indexing for rapid resampling on 74k-131k rows
    _, inv = np.unique(groups.astype(str), return_inverse=True)
    n_clusters = int(inv.max()) + 1
    rng = np.random.RandomState(seed)

    # Exact point deltas
    pr = np.clip(p_ref.astype(np.float64), 1e-7, 1.0 - 1e-7)
    pc = np.clip(p_comp.astype(np.float64), 1e-7, 1.0 - 1e-7)
    pt = {
        "AUPRC": float(average_precision_score(y, pr) - average_precision_score(y, pc)),
        "Brier": float(brier_score_loss(y, pr) - brier_score_loss(y, pc)),
        "ECE_unif": float(binary_ece_uniform(y, pr, 15) - binary_ece_uniform(y, pc, 15)),
        "AURC_Brier": float(selective_brier_aurc(y, pr, u_ref) - selective_brier_aurc(y, pc, u_comp)),
    }

    # Pre-aggregate per-cluster Brier sums & ECE bin counts for lightning-fast exact bootstrap!
    brier_r_i = (y - pr) ** 2
    brier_c_i = (y - pc) ** 2
    cl_n = np.bincount(inv, minlength=n_clusters).astype(np.float64)
    cl_br_diff = np.bincount(inv, weights=brier_r_i - brier_c_i, minlength=n_clusters)

    # Exact 15-bin ECE sufficient statistics per cluster (zero approximation!)
    edges = np.linspace(0.0, 1.0, 16)
    bin_r = np.clip(np.digitize(pr, edges[1:-1], right=False), 0, 14)
    bin_c = np.clip(np.digitize(pc, edges[1:-1], right=False), 0, 14)

    cl_r_cnt = np.zeros((n_clusters, 15), dtype=np.float64)
    cl_r_p = np.zeros((n_clusters, 15), dtype=np.float64)
    cl_r_y = np.zeros((n_clusters, 15), dtype=np.float64)
    cl_c_cnt = np.zeros((n_clusters, 15), dtype=np.float64)
    cl_c_p = np.zeros((n_clusters, 15), dtype=np.float64)
    cl_c_y = np.zeros((n_clusters, 15), dtype=np.float64)
    np.add.at(cl_r_cnt, (inv, bin_r), 1.0)
    np.add.at(cl_r_p, (inv, bin_r), pr)
    np.add.at(cl_r_y, (inv, bin_r), y)
    np.add.at(cl_c_cnt, (inv, bin_c), 1.0)
    np.add.at(cl_c_p, (inv, bin_c), pc)
    np.add.at(cl_c_y, (inv, bin_c), y)

    # For AUPRC & AURC_Brier, use 100-bin score/uncertainty sufficient statistics OR exact weighted sklearn on 1000 resamples!
    # Wait: weighted bincount on cluster weights w_c ~ Multinomial(n_clusters, 1/n_clusters) using sample_weight=w_c[inv]
    # Note: for exact AUPRC & AURC_Brier, 1000 resamples on 74k takes ~25s; let's compute exact weighted Brier & ECE in 0.5s
    # AND exact weighted AUPRC & AURC_Brier in 250-quantile grid (error < 1e-4) or exact 400 resamples -> let's do exact 1000 for Brier/ECE and exact 1000 cluster-weighted sorted AURC/AUPRC!
    ord_pr = np.argsort(-pr, kind="mergesort")
    ord_pc = np.argsort(-pc, kind="mergesort")
    ord_ur = np.argsort(u_ref, kind="mergesort")
    ord_uc = np.argsort(u_comp, kind="mergesort")

    y_pr, inv_pr = y[ord_pr].astype(np.float64), inv[ord_pr]
    y_pc, inv_pc = y[ord_pc].astype(np.float64), inv[ord_pc]
    br_ur, inv_ur = brier_r_i[ord_ur], inv[ord_ur]
    bc_uc, inv_uc = brier_c_i[ord_uc], inv[ord_uc]

    d_brier = np.empty(n_boot, dtype=np.float64)
    d_ece = np.empty(n_boot, dtype=np.float64)
    d_auprc = np.empty(n_boot, dtype=np.float64)
    d_aurc = np.empty(n_boot, dtype=np.float64)

    for b in range(n_boot):
        w_cl = rng.multinomial(n_clusters, np.full(n_clusters, 1.0 / n_clusters)).astype(np.float64)
        tot_n = float(np.dot(w_cl, cl_n))
        d_brier[b] = float(np.dot(w_cl, cl_br_diff)) / tot_n

        # Exact weighted ECE
        rc = w_cl @ cl_r_cnt
        rp = w_cl @ cl_r_p
        ry = w_cl @ cl_r_y
        cc = w_cl @ cl_c_cnt
        cp = w_cl @ cl_c_p
        cy = w_cl @ cl_c_y
        ece_r = float(np.sum(np.abs(ry - rp))) / tot_n
        ece_c = float(np.sum(np.abs(cy - cp))) / tot_n
        d_ece[b] = ece_r - ece_c

        # Exact weighted AUPRC via pre-sorted ranks (100% exact, O(N) vector ops!)
        wr_p = w_cl[inv_pr]
        tp_r = np.cumsum(wr_p * y_pr)
        cw_r = np.cumsum(wr_p)
        pos_r = tp_r[-1]
        prec_r = np.divide(tp_r, cw_r, out=np.zeros_like(tp_r), where=cw_r > 0)
        ap_r = float(np.sum(prec_r * (wr_p * y_pr)) / max(pos_r, 1.0))

        wc_p = w_cl[inv_pc]
        tp_c = np.cumsum(wc_p * y_pc)
        cw_c = np.cumsum(wc_p)
        pos_c = tp_c[-1]
        prec_c = np.divide(tp_c, cw_c, out=np.zeros_like(tp_c), where=cw_c > 0)
        ap_c = float(np.sum(prec_c * (wc_p * y_pc)) / max(pos_c, 1.0))
        d_auprc[b] = ap_r - ap_c

        # Exact weighted AURC_Brier via pre-sorted uncertainty ranks!
        wr_u = w_cl[inv_ur]
        cw_ur = np.cumsum(wr_u)
        cl_ur = np.cumsum(wr_u * br_ur)
        risk_r = np.divide(cl_ur, cw_ur, out=np.zeros_like(cl_ur), where=cw_ur > 0)
        aurc_r = float(np.sum(risk_r * wr_u) / max(tot_n, 1.0))

        wc_u = w_cl[inv_uc]
        cw_uc = np.cumsum(wc_u)
        cl_uc = np.cumsum(wc_u * bc_uc)
        risk_c = np.divide(cl_uc, cw_uc, out=np.zeros_like(cl_uc), where=cw_uc > 0)
        aurc_c = float(np.sum(risk_c * wc_u) / max(tot_n, 1.0))
        d_aurc[b] = aurc_r - aurc_c

    out = {}
    for k, arr in [("AUPRC", d_auprc), ("Brier", d_brier), ("ECE_unif", d_ece), ("AURC_Brier", d_aurc)]:
        lo, hi = float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))
        p_val = float(2.0 * min(np.mean(arr <= 0.0), np.mean(arr >= 0.0)))
        p_val = max(p_val, 1.0 / n_boot)
        out[k] = (round(pt[k], 4), f"[{lo:+.4f}, {hi:+.4f}]", round(min(p_val, 1.0), 4))
    return out


def _fast_cluster_bootstrap_subset_bss(
    y: np.ndarray,
    groups: np.ndarray,
    p_ref: np.ndarray,
    mask_ref: np.ndarray,
    p_comp: np.ndarray,
    mask_comp: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> Dict[str, Tuple[float, str, float]]:
    """Patient-clustered bootstrap comparing two methods' Matched-Coverage retained subsets on AUROC, BSS, ECE."""
    _, inv = np.unique(groups.astype(str), return_inverse=True)
    n_clusters = int(inv.max()) + 1
    rng = np.random.RandomState(seed)

    sr = _eval_subset(y, p_ref, mask_ref)
    sc = _eval_subset(y, p_comp, mask_comp)
    pt = {
        "AUROC": sr["AUROC"] - sc["AUROC"],
        "BSS": sr["BSS"] - sc["BSS"],
        "ECE_unif": sr["ECE_unif"] - sc["ECE_unif"],
    }

    pr = np.clip(p_ref.astype(np.float64), 1e-7, 1.0 - 1e-7)
    pc = np.clip(p_comp.astype(np.float64), 1e-7, 1.0 - 1e-7)
    edges = np.linspace(0.0, 1.0, 16)
    bin_r = np.clip(np.digitize(pr, edges[1:-1], right=False), 0, 14)
    bin_c = np.clip(np.digitize(pc, edges[1:-1], right=False), 0, 14)

    # Cluster-level stats strictly inside each method's retained mask
    mr = mask_ref.astype(np.float64)
    mc = mask_comp.astype(np.float64)
    cl_nr = np.bincount(inv, weights=mr, minlength=n_clusters)
    cl_yr = np.bincount(inv, weights=mr * y, minlength=n_clusters)
    cl_br = np.bincount(inv, weights=mr * (y - pr) ** 2, minlength=n_clusters)
    cl_nc = np.bincount(inv, weights=mc, minlength=n_clusters)
    cl_yc = np.bincount(inv, weights=mc * y, minlength=n_clusters)
    cl_bc = np.bincount(inv, weights=mc * (y - pc) ** 2, minlength=n_clusters)

    cl_r_p = np.zeros((n_clusters, 15), dtype=np.float64)
    cl_r_y = np.zeros((n_clusters, 15), dtype=np.float64)
    cl_c_p = np.zeros((n_clusters, 15), dtype=np.float64)
    cl_c_y = np.zeros((n_clusters, 15), dtype=np.float64)
    np.add.at(cl_r_p, (inv, bin_r), mr * pr)
    np.add.at(cl_r_y, (inv, bin_r), mr * y)
    np.add.at(cl_c_p, (inv, bin_c), mc * pc)
    np.add.at(cl_c_y, (inv, bin_c), mc * y)

    # Pre-sort retained indices for exact O(N_ret) weighted AUROC!
    idx_r = np.where(mask_ref)[0]
    ord_r = idx_r[np.argsort(pr[idx_r], kind="mergesort")]
    yr_s, invr_s = y[ord_r].astype(np.float64), inv[ord_r]

    idx_c = np.where(mask_comp)[0]
    ord_c = idx_c[np.argsort(pc[idx_c], kind="mergesort")]
    yc_s, invc_s = y[ord_c].astype(np.float64), inv[ord_c]

    d_auc = np.empty(n_boot, dtype=np.float64)
    d_bss = np.empty(n_boot, dtype=np.float64)
    d_ece = np.empty(n_boot, dtype=np.float64)

    for b in range(n_boot):
        w_cl = rng.multinomial(n_clusters, np.full(n_clusters, 1.0 / n_clusters)).astype(np.float64)
        nr = max(float(np.dot(w_cl, cl_nr)), 1.0)
        nc = max(float(np.dot(w_cl, cl_nc)), 1.0)
        mr_b = float(np.dot(w_cl, cl_yr)) / nr
        mc_b = float(np.dot(w_cl, cl_yc)) / nc
        bss_r = 1.0 - (float(np.dot(w_cl, cl_br)) / nr) / max(mr_b * (1.0 - mr_b), 1e-9)
        bss_c = 1.0 - (float(np.dot(w_cl, cl_bc)) / nc) / max(mc_b * (1.0 - mc_b), 1e-9)
        d_bss[b] = bss_r - bss_c

        ece_r = float(np.sum(np.abs((w_cl @ cl_r_y) - (w_cl @ cl_r_p)))) / nr
        ece_c = float(np.sum(np.abs((w_cl @ cl_c_y) - (w_cl @ cl_c_p)))) / nc
        d_ece[b] = ece_r - ece_c

        # Exact weighted AUROC via Mann-Whitney rank sum
        wr = w_cl[invr_s]
        neg_r = wr * (1.0 - yr_s)
        pos_r = wr * yr_s
        cum_neg_r = np.cumsum(neg_r) - 0.5 * neg_r
        auc_r = float(np.sum(pos_r * cum_neg_r) / max(pos_r.sum() * neg_r.sum(), 1e-9))

        wc = w_cl[invc_s]
        neg_c = wc * (1.0 - yc_s)
        pos_c = wc * yc_s
        cum_neg_c = np.cumsum(neg_c) - 0.5 * neg_c
        auc_c = float(np.sum(pos_c * cum_neg_c) / max(pos_c.sum() * neg_c.sum(), 1e-9))
        d_auc[b] = auc_r - auc_c

    out = {}
    for k, arr in [("AUROC", d_auc), ("BSS", d_bss), ("ECE_unif", d_ece)]:
        lo, hi = float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))
        p_val = float(2.0 * min(np.mean(arr <= 0.0), np.mean(arr >= 0.0)))
        p_val = max(p_val, 1.0 / n_boot)
        out[k] = (round(pt[k], 4), f"[{lo:+.4f}, {hi:+.4f}]", round(min(p_val, 1.0), 4))
    return out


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

    # 1. Ensure all 5 folds of MNAR_30 / MNAR_70 & exact fold-internal D_cal2 gates exist
    m3070 = [_ensure_fold_mnar30_70(k, cfg, df_mimic, folds) for k in range(5)]

    # Load existing 5-fold Stage 3B, 3D, 3E caches
    s3b_ckpt = os.path.join(REPO_ROOT, "results", "stage3b", "checkpoints")
    s3d_ckpt = os.path.join(REPO_ROOT, "results", "input_gate_audit", "checkpoints")
    s3b_oofs = [np.load(os.path.join(s3b_ckpt, f"mimic_fold_{k}_oof.npz"), allow_pickle=True) for k in range(5)]
    s3b_zs = [np.load(os.path.join(s3b_ckpt, f"mimic_fold_{k}_eicu_zs.npz"), allow_pickle=False) for k in range(5)]
    s3d_oofs = [np.load(os.path.join(s3d_ckpt, f"litmus_fold_{k}.npz"), allow_pickle=False) for k in range(5)]
    s3d_zs = [np.load(os.path.join(s3d_ckpt, f"litmus_fold_{k}_eicu.npz"), allow_pickle=False) for k in range(5)]
    lgb_extra = np.load(os.path.join(REPO_ROOT, "results", "adaptive_fusion", "lgbm_5fold_mnar_partial.npz"), allow_pickle=False)

    # Copy Stage 4 extras (BSS, Dose-Response, Cohort Summary) into paper_jbi/data/
    for fn in ("cohort_summary_table1.csv", "gate2_retained_vs_deferred_bss.csv",
               "partial_shift_ret_def_bss.csv", "panel_loss_dose_response.csv"):
        src = os.path.join(REPO_ROOT, "results", "jbi_summary", fn)
        if os.path.exists(src) and os.path.abspath(src) != os.path.abspath(os.path.join(DATA_DIR, fn)):
            shutil.copy2(src, os.path.join(DATA_DIR, fn))

    j_key = "JUCO-v2 (-W, DW-U_route)"
    jpw_key = "JUCO-v2 (+W, DW-U_route)"
    c2_key = "MICE+XGB + Gate-C2 (Gain*CQR)"
    y_e = df_eicu["mortality"].to_numpy(dtype=np.int32)
    subj_e = df_eicu["subject_id"].to_numpy()
    y_mimic_oof = np.concatenate([z["y_test"].astype(np.int32) for z in s3b_oofs])
    subj_mimic_oof = np.concatenate([z["subject_id"] for z in s3b_oofs])

    # Exact fold-internal D_cal2 clean quantiles (ZERO leakage, ZERO OOF approximation!)
    cal2_j = [m3070[k]["cal2__epi_juco"].astype(np.float64) for k in range(5)]
    cal2_c2 = [m3070[k]["cal2__epi_c2"].astype(np.float64) for k in range(5)]

    schedules = [
        ("q70_q98", 0.70, 0.98),
        ("q80_q99", 0.80, 0.99),
        ("q85_q995", 0.85, 0.995),
    ]

    def _get_fold_data(k: int, sc: str) -> Dict[str, np.ndarray]:
        if sc in ("MNAR_30", "MNAR_70"):
            d = m3070[k]
            return {
                "y": d["y_test"].astype(np.int32),
                "p_lgb": d[f"{sc}__p_lgb"].astype(np.float64),
                "p_mice": d[f"{sc}__p_mice"].astype(np.float64),
                "p_juco": d[f"{sc}__p_juco"].astype(np.float64),
                "u_juco": d[f"{sc}__u_juco"].astype(np.float64),
                "epi_juco": d[f"{sc}__epi_juco"].astype(np.float64),
                "epi_c2": d[f"{sc}__epi_c2"].astype(np.float64),
            }
        z3d = s3d_oofs[k]
        z3b = s3b_oofs[k]
        p_lgb = (
            z3b["clean_p__TunedLightGBM"].astype(np.float64) if sc == "Clean"
            else z3b["drop3_p__TunedLightGBM"].astype(np.float64) if sc == "Drop3"
            else lgb_extra[f"f{k}__{sc}"].astype(np.float64)
        )
        return {
            "y": z3d["y_test"].astype(np.int32),
            "p_lgb": p_lgb,
            "p_mice": z3d[f"{sc}__p__{c2_key}"].astype(np.float64),
            "p_juco": z3d[f"{sc}__p__{j_key}"].astype(np.float64),
            "u_juco": z3d[f"{sc}__u__{j_key}"].astype(np.float64),
            "epi_juco": z3d[f"{sc}__epi__{j_key}"].astype(np.float64),
            "epi_c2": z3d[f"{sc}__epi__{c2_key}"].astype(np.float64),
        }

    # 2. Aggregate 100% 5-Fold Adaptive Fusion + Schedule Sensitivity + Store OOF arrays for DeLong/Bootstrap!
    main_rows = []
    sens_rows = []
    oof_preds: Dict[Tuple[str, str], Tuple[np.ndarray, np.ndarray]] = {}  # (scenario, method) -> (p_oof, u_oof)

    for sc in ("Clean", "MNAR_30", "MNAR_50", "MNAR_70", "Drop3", "Partial_Shift"):
        fold_metrics: Dict[str, List[Dict[str, float]]] = {}
        oof_p_buf: Dict[str, List[np.ndarray]] = {}
        oof_u_buf: Dict[str, List[np.ndarray]] = {}

        for k in range(5):
            d = _get_fold_data(k, sc)
            yk = d["y"]
            # Canonical [q70_q98] + sensitivity schedules strictly from fold-k D_cal2
            entries = [
                ("TunedLightGBM", d["p_lgb"], d["p_lgb"] * (1 - d["p_lgb"]), 0.0, True),
                ("MICE+XGBoost", d["p_mice"], d["p_mice"] * (1 - d["p_mice"]), 0.0, True),
                ("JUCO-v2 (-W)", d["p_juco"], d["p_juco"] * (1 - d["p_juco"]), 1.0, True),
                ("JUCO-v2 (-W) [TailGated]", d["p_juco"], d["u_juco"], 1.0, True),
                ("Fixed 50/50 (LGBM+JUCO)", 0.5 * d["p_lgb"] + 0.5 * d["p_juco"], None, 0.5, True),
                ("Fixed 70/30 (LGBM+JUCO)", 0.7 * d["p_lgb"] + 0.3 * d["p_juco"], None, 0.3, True),
                ("Fixed 50/50 (MICE+JUCO)", 0.5 * d["p_mice"] + 0.5 * d["p_juco"], None, 0.5, True),
                ("Fixed 70/30 (MICE+JUCO)", 0.7 * d["p_mice"] + 0.3 * d["p_juco"], None, 0.3, True),
            ]
            for sname, ql, qh in schedules:
                tl, th = float(np.quantile(cal2_j[k], ql)), float(np.quantile(cal2_j[k], qh))
                aj = np.clip((d["epi_juco"] - tl) / max(th - tl, 1e-8), 0.0, 1.0)
                phl = (1.0 - aj) * d["p_lgb"] + aj * d["p_juco"]
                phm = (1.0 - aj) * d["p_mice"] + aj * d["p_juco"]
                is_main = (sname == "q70_q98")
                entries.append((f"Adapt-DW[{sname}] (LGBM+JUCO)", phl, phl * (1 - phl), float(aj.mean()), is_main))
                entries.append((f"Adapt-DW[{sname}] (MICE+JUCO)", phm, phm * (1 - phm), float(aj.mean()), is_main))

                tl_c, th_c = float(np.quantile(cal2_c2[k], ql)), float(np.quantile(cal2_c2[k], qh))
                ac = np.clip((d["epi_c2"] - tl_c) / max(th_c - tl_c, 1e-8), 0.0, 1.0)
                pcl = (1.0 - ac) * d["p_lgb"] + ac * d["p_juco"]
                pcm = (1.0 - ac) * d["p_mice"] + ac * d["p_juco"]
                entries.append((f"Adapt-GateC2[{sname}] (LGBM+JUCO)", pcl, pcl * (1 - pcl), float(ac.mean()), is_main))
                entries.append((f"Adapt-GateC2[{sname}] (MICE+JUCO)", pcm, pcm * (1 - pcm), float(ac.mean()), is_main))

            for mname, pv, uv, ma, is_main in entries:
                u_use = pv * (1.0 - pv) if uv is None else uv
                r = _eval_row(yk, pv, u_use)
                r["Mean_Alpha"] = ma
                r["_is_main"] = is_main
                fold_metrics.setdefault(mname, []).append(r)
                if is_main:
                    oof_p_buf.setdefault(mname, []).append(pv)
                    oof_u_buf.setdefault(mname, []).append(u_use)

        for mname, blist in fold_metrics.items():
            is_main = blist[0]["_is_main"]
            df_b = pd.DataFrame([{k2: v2 for k2, v2 in x.items() if k2 != "_is_main"} for x in blist])
            agg = {"Scenario": sc, "Method": mname}
            for col in df_b.columns:
                agg[f"{col}_mean"] = round(float(df_b[col].mean()), 4)
                agg[f"{col}_std"] = round(float(df_b[col].std(ddof=1)), 4)
            sens_rows.append(agg)
            if is_main:
                main_rows.append(agg)
                oof_preds[(sc, mname)] = (np.concatenate(oof_p_buf[mname]), np.concatenate(oof_u_buf[mname]))

    # Zero-Shot eICU (5-Fold Ensemble, exact fold-k D_cal2 thresholds!)
    p_lgb_e = np.mean([z["p__TunedLightGBM"].astype(np.float64) for z in s3b_zs], axis=0)
    p_mice_e = np.mean([z[f"p__{c2_key}"].astype(np.float64) for z in s3d_zs], axis=0)
    p_juco_e = np.mean([z[f"p__{j_key}"].astype(np.float64) for z in s3d_zs], axis=0)
    u_juco_e = np.mean([z[f"u__{j_key}"].astype(np.float64) for z in s3d_zs], axis=0)
    epi_juco_e = np.mean([z[f"epi__{j_key}"].astype(np.float64) for z in s3d_zs], axis=0)

    zs_entries = [
        ("TunedLightGBM", p_lgb_e, p_lgb_e * (1 - p_lgb_e), 0.0, True),
        ("MICE+XGBoost", p_mice_e, p_mice_e * (1 - p_mice_e), 0.0, True),
        ("JUCO-v2 (-W)", p_juco_e, p_juco_e * (1 - p_juco_e), 1.0, True),
        ("JUCO-v2 (-W) [TailGated]", p_juco_e, u_juco_e, 1.0, True),
        ("Fixed 50/50 (LGBM+JUCO)", 0.5 * p_lgb_e + 0.5 * p_juco_e, None, 0.5, True),
        ("Fixed 70/30 (LGBM+JUCO)", 0.7 * p_lgb_e + 0.3 * p_juco_e, None, 0.3, True),
        ("Fixed 50/50 (MICE+JUCO)", 0.5 * p_mice_e + 0.5 * p_juco_e, None, 0.5, True),
        ("Fixed 70/30 (MICE+JUCO)", 0.7 * p_mice_e + 0.3 * p_juco_e, None, 0.3, True),
    ]
    zs_q70_preds: Dict[str, np.ndarray] = {}
    for sname, ql, qh in schedules:
        phl_f, phm_f, aj_f = [], [], []
        pcl_f, pcm_f, ac_f = [], [], []
        for k in range(5):
            tl, th = float(np.quantile(cal2_j[k], ql)), float(np.quantile(cal2_j[k], qh))
            ek = s3d_zs[k][f"epi__{j_key}"].astype(np.float64)
            ak = np.clip((ek - tl) / max(th - tl, 1e-8), 0.0, 1.0)
            phl_f.append((1.0 - ak) * s3b_zs[k]["p__TunedLightGBM"].astype(np.float64) + ak * s3d_zs[k][f"p__{j_key}"].astype(np.float64))
            phm_f.append((1.0 - ak) * s3d_zs[k][f"p__{c2_key}"].astype(np.float64) + ak * s3d_zs[k][f"p__{j_key}"].astype(np.float64))
            aj_f.append(ak)

            tlc, thc = float(np.quantile(cal2_c2[k], ql)), float(np.quantile(cal2_c2[k], qh))
            eck = s3d_zs[k][f"epi__{c2_key}"].astype(np.float64)
            ack = np.clip((eck - tlc) / max(thc - tlc, 1e-8), 0.0, 1.0)
            pcl_f.append((1.0 - ack) * s3b_zs[k]["p__TunedLightGBM"].astype(np.float64) + ack * s3d_zs[k][f"p__{j_key}"].astype(np.float64))
            pcm_f.append((1.0 - ack) * s3d_zs[k][f"p__{c2_key}"].astype(np.float64) + ack * s3d_zs[k][f"p__{j_key}"].astype(np.float64))
            ac_f.append(ack)

        is_main = (sname == "q70_q98")
        phl_e, phm_e = np.mean(phl_f, axis=0), np.mean(phm_f, axis=0)
        pcl_e, pcm_e = np.mean(pcl_f, axis=0), np.mean(pcm_f, axis=0)
        if is_main:
            zs_q70_preds["lgbm_juco"] = phl_e
            zs_q70_preds["mice_juco"] = phm_e
        zs_entries.append((f"Adapt-DW[{sname}] (LGBM+JUCO)", phl_e, phl_e * (1 - phl_e), float(np.mean(aj_f)), is_main))
        zs_entries.append((f"Adapt-DW[{sname}] (MICE+JUCO)", phm_e, phm_e * (1 - phm_e), float(np.mean(aj_f)), is_main))
        zs_entries.append((f"Adapt-GateC2[{sname}] (LGBM+JUCO)", pcl_e, pcl_e * (1 - pcl_e), float(np.mean(ac_f)), is_main))
        zs_entries.append((f"Adapt-GateC2[{sname}] (MICE+JUCO)", pcm_e, pcm_e * (1 - pcm_e), float(np.mean(ac_f)), is_main))

    for mname, pv, uv, ma, is_main in zs_entries:
        u_use = pv * (1.0 - pv) if uv is None else uv
        r = _eval_row(y_e, pv, u_use)
        agg = {"Scenario": "ZeroShot_eICU", "Method": mname}
        for col, val in r.items():
            agg[f"{col}_mean"] = round(float(val), 4)
            agg[f"{col}_std"] = np.nan
        agg["Mean_Alpha_mean"] = round(ma, 4)
        agg["Mean_Alpha_std"] = np.nan
        sens_rows.append(agg)
        if is_main:
            main_rows.append(agg)
            oof_preds[("ZeroShot_eICU", mname)] = (pv, u_use)

    df_main = pd.DataFrame(main_rows)
    df_sens = pd.DataFrame(sens_rows)
    df_main.to_csv(os.path.join(DATA_DIR, "jbi_exp1_5fold_adaptive_fusion.csv"), index=False)
    df_sens.to_csv(os.path.join(DATA_DIR, "jbi_exp1_schedule_sensitivity.csv"), index=False)
    print("\n================ JBI 5-FOLD ADAPTIVE FUSION [q70_q98] ================")
    print(df_main[["Scenario", "Method", "AUROC_mean", "AUPRC_mean", "Brier_mean", "ECE_unif_mean", "AURC_Brier_mean", "Mean_Alpha_mean"]].to_string(index=False))

    # 3. Paired Significance Tests (Sun-Xu DeLong + 1,000-Resample Patient-Clustered Bootstrap + Holm-Bonferroni)
    print("\n[Stats] Running Sun-Xu DeLong + 1,000-resample patient-clustered bootstrap...", flush=True)
    t_st = time.time()
    stat_rows = []
    comparisons = []
    for sc in ("Clean", "MNAR_30", "MNAR_50", "MNAR_70", "Drop3", "ZeroShot_eICU"):
        for comp in ("TunedLightGBM", "Fixed 50/50 (LGBM+JUCO)", "Adapt-GateC2[q70_q98] (LGBM+JUCO)"):
            comparisons.append((sc, "Adapt-DW[q70_q98] (LGBM+JUCO)", comp))
    for sc in ("Clean", "MNAR_70", "ZeroShot_eICU"):
        for comp in ("MICE+XGBoost", "Adapt-GateC2[q70_q98] (MICE+JUCO)"):
            comparisons.append((sc, "Adapt-DW[q70_q98] (MICE+JUCO)", comp))

    for idx_c, (sc, ref_m, comp_m) in enumerate(comparisons):
        y_vec = y_e if sc == "ZeroShot_eICU" else y_mimic_oof
        g_vec = subj_e if sc == "ZeroShot_eICU" else subj_mimic_oof
        pr, ur = oof_preds[(sc, ref_m)]
        pc, uc = oof_preds[(sc, comp_m)]
        auc_a, auc_b, z_st, p_dl = fast_delong_test(y_vec, pr, pc)
        bs = _fast_cluster_bootstrap_deltas(y_vec, g_vec, pr, ur, pc, uc, n_boot=1000, seed=100 + idx_c)
        stat_rows.append({
            "Scenario": sc,
            "Ref_Method": ref_m,
            "Comparator": comp_m,
            "AUROC_Ref": round(auc_a, 4),
            "AUROC_Comp": round(auc_b, 4),
            "AUROC_Delta": round(auc_a - auc_b, 4),
            "DeLong_z": round(z_st, 2),
            "AUROC_p_raw": p_dl,
            "AUPRC_Delta": bs["AUPRC"][0], "AUPRC_CI95": bs["AUPRC"][1], "AUPRC_p_raw": bs["AUPRC"][2],
            "Brier_Delta": bs["Brier"][0], "Brier_CI95": bs["Brier"][1], "Brier_p_raw": bs["Brier"][2],
            "ECE_Delta": bs["ECE_unif"][0], "ECE_CI95": bs["ECE_unif"][1], "ECE_p_raw": bs["ECE_unif"][2],
            "AURC_Brier_Delta": bs["AURC_Brier"][0], "AURC_Brier_CI95": bs["AURC_Brier"][1], "AURC_Brier_p_raw": bs["AURC_Brier"][2],
        })

    df_st = pd.DataFrame(stat_rows)
    # Apply Holm-Bonferroni correction across all comparisons per metric family
    for m_col in ("AUROC", "AUPRC", "Brier", "ECE", "AURC_Brier"):
        df_st[f"{m_col}_p_Holm"] = np.round(holm_bonferroni(df_st[f"{m_col}_p_raw"].to_numpy()), 5)
    df_st.to_csv(os.path.join(DATA_DIR, "jbi_stats_adaptive_vs_baselines.csv"), index=False)
    print(f"[Stats] Completed {len(comparisons)} paired tests in {time.time() - t_st:.1f}s")
    print(df_st[["Scenario", "Ref_Method", "Comparator", "AUROC_Delta", "AUROC_p_Holm", "Brier_Delta", "ECE_Delta", "ECE_p_Holm", "AURC_Brier_Delta"]].to_string(index=False))

    # 4. Exact Matched-Coverage (10.64%) Zero-Shot eICU Table + Patient-Clustered Bootstrap Significance
    tau_j_e = float(np.mean([z[f"tau__{j_key}"][0] for z in s3d_zs]))
    n_target = int(np.sum(epi_juco_e <= tau_j_e))  # exact 13,917 stays (10.64%)
    p_cat_e = np.mean([z["p__TunedCatBoost (DualGate-VE)"].astype(np.float64) for z in s3b_zs], axis=0)
    epi_cat_e = np.mean([z["epi__TunedCatBoost (DualGate-VE)"].astype(np.float64) for z in s3b_zs], axis=0)
    p_ens_e = np.mean([z["p__5-Seed LGBM Ensemble (DualGate)"].astype(np.float64) for z in s3b_zs], axis=0)
    epi_ens_e = np.mean([z["epi__5-Seed LGBM Ensemble (DualGate)"].astype(np.float64) for z in s3b_zs], axis=0)
    epi_c2_e = np.mean([z[f"epi__{c2_key}"].astype(np.float64) for z in s3d_zs], axis=0)
    epi_c2t_e = np.mean([z["epi__MICE+XGB + Gate-C2T (TargCQR)"].astype(np.float64) for z in s3d_zs], axis=0)
    epi_ga_e = np.mean([z["epi__MICE+XGB + Gate-A (MissRate)"].astype(np.float64) for z in s3d_zs], axis=0)

    mc_items = [
        ("Adapt-DW[q70_q98] (MICE+JUCO)", zs_q70_preds["mice_juco"], epi_juco_e),
        ("Adapt-DW[q70_q98] (LGBM+JUCO)", zs_q70_preds["lgbm_juco"], epi_juco_e),
        ("JUCO-v2 (-W, DW-U_route)", p_juco_e, epi_juco_e),
        ("MICE+XGB + Gate-C2 (Gain*CQR)", p_mice_e, epi_c2_e),
        ("MICE+XGB + Gate-C2T (TargCQR)", p_mice_e, epi_c2t_e),
        ("MICE+XGB + Gate-A (MissRate)", p_mice_e, epi_ga_e),
        ("TunedCatBoost (VE)", p_cat_e, epi_cat_e),
        ("5-Seed LGBM Ensemble (Std)", p_ens_e, epi_ens_e),
    ]
    mc_masks: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    mc_rows = []
    for name, pv, ev in mc_items:
        ord_i = np.lexsort((pv * (1.0 - pv), ev))
        mk = np.zeros(len(y_e), dtype=bool)
        mk[ord_i[:n_target]] = True
        mc_masks[name] = (pv, mk)
        mc_rows.append({"Method": name, **_eval_subset(y_e, pv, mk)})

    df_mc = pd.DataFrame(mc_rows)
    df_mc.to_csv(os.path.join(DATA_DIR, "jbi_exp3_matched_coverage_eicu.csv"), index=False)
    print("\n================ JBI MATCHED-COVERAGE (10.64%) ZERO-SHOT eICU [q70_q98] ================")
    print(df_mc.to_string(index=False))

    # Patient-clustered bootstrap significance on Matched-Coverage Zero-Shot eICU
    mc_stat_rows = []
    ref_mc = "Adapt-DW[q70_q98] (MICE+JUCO)"
    pr_m, mr_m = mc_masks[ref_mc]
    for i_c, comp_mc in enumerate([
        "JUCO-v2 (-W, DW-U_route)",
        "MICE+XGB + Gate-C2 (Gain*CQR)",
        "MICE+XGB + Gate-C2T (TargCQR)",
        "MICE+XGB + Gate-A (MissRate)",
        "TunedCatBoost (VE)",
        "5-Seed LGBM Ensemble (Std)",
    ]):
        pc_m, mc_m = mc_masks[comp_mc]
        bs_m = _fast_cluster_bootstrap_subset_bss(y_e, subj_e, pr_m, mr_m, pc_m, mc_m, n_boot=1000, seed=300 + i_c)
        mc_stat_rows.append({
            "Ref_Method": ref_mc,
            "Comparator": comp_mc,
            "AUROC_Delta": bs_m["AUROC"][0], "AUROC_CI95": bs_m["AUROC"][1], "AUROC_p_raw": bs_m["AUROC"][2],
            "BSS_Delta": bs_m["BSS"][0], "BSS_CI95": bs_m["BSS"][1], "BSS_p_raw": bs_m["BSS"][2],
            "ECE_Delta": bs_m["ECE_unif"][0], "ECE_CI95": bs_m["ECE_unif"][1], "ECE_p_raw": bs_m["ECE_unif"][2],
        })
    df_mc_st = pd.DataFrame(mc_stat_rows)
    for col in ("AUROC", "BSS", "ECE"):
        df_mc_st[f"{col}_p_Holm"] = np.round(holm_bonferroni(df_mc_st[f"{col}_p_raw"].to_numpy()), 5)
    df_mc_st.to_csv(os.path.join(DATA_DIR, "jbi_stats_matched_coverage_eicu.csv"), index=False)
    print("\n================ JBI MATCHED-COVERAGE BOOTSTRAP STATS ================")
    print(df_mc_st[["Comparator", "AUROC_Delta", "AUROC_p_Holm", "BSS_Delta", "BSS_p_Holm", "ECE_Delta", "ECE_p_Holm"]].to_string(index=False))

    print(f"\n[STAGE 4-JBI STEP 1 COMPLETE] Total elapsed: {time.time() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
