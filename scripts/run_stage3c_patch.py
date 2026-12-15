"""Stage 3C Paper-Readiness Patch Runner:
- --part task1: Zero-compute extraction of full A0-A6 ablations, shifted selective risk,
                Gate-2 Retained-vs-Deferred operating performance (Zero-Shot eICU & MIMIC Drop3),
                and 5-fold eICU Observed-Panel-Loss OOD AUROC (Task 3.1).
- --part task2: 5-fold MIMIC -> Zero-Shot eICU patch for MICE+XGBoost, A0 (Crisp Median Forest),
                and A2 (JUCO-v2 -W) + A3 Raw Quantile vs CQR masked PICP + MIMIC Partial_Shift Ret/Def.
- --part task2_agg: Aggregate Task 2 folds into complete Zero-Shot eICU table + PICP + Ret/Def tables.
- --part task3b: eICU Fold 0 Renal + Hematology Panel Dropout & OOD diagnostic (low baseline missingness).
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
import warnings
from typing import Dict, List, Tuple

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

from juco_v2.config import CLINICAL_PANELS, JUCOv2Config
from juco_v2.etl import load_eicu_trackB, load_mimic_trackB
from juco_v2.metrics import binary_ece_uniform, evaluate_all_metrics
from juco_v2.phase1_cqr import UnbiasedCQRImputer
from juco_v2.phase4_abstention import ProbabilityCalibrator
from juco_v2.splitting import FoldFeatureBuilder, four_way_inner_split, make_outer_folds
from juco_v2.stress import apply_partial_hospital_panel_shift, drop_clinical_panels
from run_stage3b import (
    _build_juco_bundle,
    _predict_bundle,
    _train_baselines,
)


def _eval_subset(y: np.ndarray, p: np.ndarray, mask: np.ndarray) -> Dict[str, float]:
    n = int(mask.sum())
    if n < 20 or len(np.unique(y[mask])) < 2:
        return {"N": n, "Pct": float(mask.mean()), "Mort": float(y[mask].mean()) if n > 0 else np.nan,
                "AUROC": np.nan, "AUPRC": np.nan, "Brier": np.nan, "ECE_unif": np.nan}
    ym = y[mask]
    pm = np.clip(p[mask].astype(np.float64), 1e-7, 1.0 - 1e-7)
    return {
        "N": n,
        "Pct": round(float(mask.mean()), 4),
        "Mort": round(float(ym.mean()), 4),
        "AUROC": round(float(roc_auc_score(ym, pm)), 4),
        "AUPRC": round(float(average_precision_score(ym, pm)), 4),
        "Brier": round(float(brier_score_loss(ym, pm)), 4),
        "ECE_unif": round(float(binary_ece_uniform(ym, pm, 15)), 4),
    }


def run_task1_and_task3a(cfg: JUCOv2Config, out_dir: str) -> None:
    s3b_dir = os.path.join(BASE_DIR, "results", "stage3b")
    ckpt_dir = os.path.join(s3b_dir, "checkpoints")

    df_mnar = pd.read_csv(os.path.join(s3b_dir, "mimic_5fold_mnar.csv"))
    df_pan = pd.read_csv(os.path.join(s3b_dir, "mimic_5fold_panels.csv"))
    df_zs = pd.read_csv(os.path.join(s3b_dir, "eicu_zeroshot.csv"))
    df_eicu_cv = pd.read_csv(os.path.join(s3b_dir, "eicu_5fold_inhosp.csv"))

    # 1.1 Complete A0-A6 Ablation Matrix across Clean, MNAR_30, MNAR_50, MNAR_70, Drop3, Partial_Shift
    abl_models = [
        "JUCO-v2 (DualGate-DW)",
        "A0: Crisp Median Forest",
        "A1: Fixed Params (No DE)",
        "A2: No Epistemic Widths (-W)",
        "A3: No CQR Margin",
        "A4: Hellinger Criterion",
        "A5: Entropy-Only Abstention",
        "A6: No MNAR Indicators",
    ]
    df_comb = pd.concat([
        df_mnar[df_mnar["scenario"].isin(["Clean", "MNAR_30", "MNAR_50", "MNAR_70"])],
        df_pan[df_pan["scenario"].isin(["Drop_ABG_Liver_Coag", "Partial_Shift"])],
    ], ignore_index=True)
    df_abl = df_comb[df_comb["Model"].isin(abl_models)][[
        "scenario", "Model", "AUROC_mean", "AUROC_std", "AUPRC_mean", "Brier_mean",
        "ECE_unif_mean", "AURC_Brier_mean", "Delta_AUROC_mean", "Gate2_Trig_mean", "Epi_OOD_AUROC_mean"
    ]].copy()
    df_abl.to_csv(os.path.join(out_dir, "task1_full_ablations.csv"), index=False)

    print("\n=== TASK 1.1: FULL ABLATION MATRIX (A0-A6 + JUCO-v2) ===", flush=True)
    for sc in ["Clean", "MNAR_30", "MNAR_50", "MNAR_70", "Drop_ABG_Liver_Coag", "Partial_Shift"]:
        sub = df_abl[df_abl["scenario"] == sc]
        print(f"\n--- {sc} ---", flush=True)
        for _, r in sub.iterrows():
            ood_s = f"{r['Epi_OOD_AUROC_mean']:.4f}" if pd.notna(r["Epi_OOD_AUROC_mean"]) else "  N/A "
            tr_s = f"{r['Gate2_Trig_mean']:.4f}" if pd.notna(r["Gate2_Trig_mean"]) else "  N/A "
            print(
                f"  {r['Model']:<30s} AUROC={r['AUROC_mean']:.4f} AUPRC={r['AUPRC_mean']:.4f} "
                f"ECE={r['ECE_unif_mean']:.4f} AURC_B={r['AURC_Brier_mean']:.4f} Trig={tr_s} OOD={ood_s}",
                flush=True,
            )

    # 1.2 Shifted Selective Risk Table across MNAR_50, Drop_ABG_Liver_Coag, Partial_Shift, Zero-Shot eICU
    sel_models = [
        "JUCO-v2 (DualGate-DW)", "A2: No Epistemic Widths (-W)", "A5: Entropy-Only Abstention",
        "A0: Crisp Median Forest", "A6: No MNAR Indicators",
        "TunedLightGBM", "TunedXGBoost", "TunedCatBoost (DualGate-VE)",
        "5-Seed LGBM Ensemble (DualGate)", "TunedExtraTrees (DualGate)", "MICE+XGBoost",
    ]
    sel_rows = []
    for sc, src in [("MNAR_50", df_mnar), ("Drop_ABG_Liver_Coag", df_pan), ("Partial_Shift", df_pan)]:
        sub = src[(src["scenario"] == sc) & (src["Model"].isin(sel_models))]
        for _, r in sub.iterrows():
            sel_rows.append({
                "Scenario": sc, "Model": r["Model"],
                "AUROC": round(r["AUROC_mean"], 4), "ECE_unif": round(r["ECE_unif_mean"], 4),
                "AURC_Brier": round(r["AURC_Brier_mean"], 4), "AURC_NLL": round(r["AURC_NLL_mean"], 4),
                "AURC_Cost": round(r["AURC_Cost_mean"], 4),
                "Sel_AUROC@90": round(r["Sel_AUROC@90_mean"], 4), "Sel_AUROC@80": round(r["Sel_AUROC@80_mean"], 4),
            })
    sub_zs = df_zs[df_zs["Transfer_Mode"] == "Raw_ZeroShot_All_130k"]
    for _, r in sub_zs.iterrows():
        sel_rows.append({
            "Scenario": "ZeroShot_eICU_Raw", "Model": r["Model"],
            "AUROC": r["AUROC"], "ECE_unif": r["ECE_unif"],
            "AURC_Brier": r["AURC_Brier"], "AURC_NLL": r["AURC_NLL"], "AURC_Cost": r["AURC_Cost"],
            "Sel_AUROC@90": r["Sel_AUROC@90"], "Sel_AUROC@80": r["Sel_AUROC@80"],
        })
    df_sel = pd.DataFrame(sel_rows)
    df_sel.to_csv(os.path.join(out_dir, "task1_shifted_selective_risk.csv"), index=False)
    print("\n=== TASK 1.2: SHIFTED SELECTIVE RISK ===", flush=True)
    print(df_sel.to_string(index=False), flush=True)

    # 1.3 Concrete Operating-Point Gate-2 Retained vs Deferred (Zero-Shot eICU & MIMIC Drop3)
    df_eicu = load_eicu_trackB(cfg)
    y_e = df_eicu["mortality"].to_numpy(dtype=np.int32)
    zs_files = [np.load(os.path.join(ckpt_dir, f"mimic_fold_{k}_eicu_zs.npz"), allow_pickle=False) for k in range(cfg.n_folds)]
    ret_def_rows = []
    for m in ["JUCO-v2 (DualGate-DW)", "A6: No MNAR Indicators", "TunedCatBoost (DualGate-VE)", "5-Seed LGBM Ensemble (DualGate)", "TunedExtraTrees (DualGate)"]:
        p_ens = np.mean(np.stack([z[f"p__{m}"] for z in zs_files], axis=0).astype(np.float64), axis=0)
        epi_ens = np.mean(np.stack([z[f"epi__{m}"] for z in zs_files], axis=0).astype(np.float64), axis=0)
        tau_mean = float(np.mean([z[f"tau_epi__{m}"][0] for z in zs_files]))
        def_mask = epi_ens > tau_mean
        ret_mask = ~def_mask
        for split_lbl, mk in [("Retained (Gate2=0)", ret_mask), ("Deferred (Gate2=1)", def_mask)]:
            ret_def_rows.append({"Cohort_Scenario": "ZeroShot_eICU_Raw", "Model": m, "Subset": split_lbl, **_eval_subset(y_e, p_ens, mk)})

    # MIMIC 5-Fold OOF Drop_ABG_Liver_Coag Retained vs Deferred (using score_tail_gated > 1.005 = Gate-2 flagged!)
    m_oofs = [np.load(os.path.join(ckpt_dir, f"mimic_fold_{k}_oof.npz"), allow_pickle=False) for k in range(cfg.n_folds)]
    y_m_oof = np.concatenate([z["y_test"] for z in m_oofs])
    for m in ["JUCO-v2 (DualGate-DW)", "A2: No Epistemic Widths (-W)", "A6: No MNAR Indicators",
              "TunedCatBoost (DualGate-VE)", "5-Seed LGBM Ensemble (DualGate)", "TunedExtraTrees (DualGate)"]:
        p_d3 = np.concatenate([z[f"drop3_p__{m}"] for z in m_oofs]).astype(np.float64)
        u_d3 = np.concatenate([z[f"drop3_u__{m}"] for z in m_oofs]).astype(np.float64)
        def_mask = u_d3 > 1.01
        ret_mask = ~def_mask
        for split_lbl, mk in [("Retained (Gate2=0)", ret_mask), ("Deferred (Gate2=1)", def_mask)]:
            ret_def_rows.append({"Cohort_Scenario": "MIMIC_Drop3_OOF", "Model": m, "Subset": split_lbl, **_eval_subset(y_m_oof, p_d3, mk)})

    df_rd = pd.DataFrame(ret_def_rows)
    df_rd.to_csv(os.path.join(out_dir, "task1_gate2_retained_vs_deferred.csv"), index=False)
    print("\n=== TASK 1.3: GATE-2 RETAINED VS DEFERRED OPERATING PERFORMANCE ===", flush=True)
    print(df_rd.to_string(index=False), flush=True)

    # TASK 3.1 (Zero-Compute ALL 5 eICU Folds!): Observed-Panel-Loss OOD AUROC
    g_e = df_eicu["subject_id"].to_numpy()
    e_folds = make_outer_folds(y_e, g_e, n_splits=cfg.n_folds, seed=cfg.seed + 100)
    cand_panels = ["ABG", "Liver", "Coagulation"]

    # Check per-panel baseline observation rates in eICU
    panel_obs = {}
    for p_name in CLINICAL_PANELS:
        if p_name == "Vitals":
            continue
        cols = [f"{an}_last" for an in CLINICAL_PANELS[p_name]]
        panel_obs[p_name] = (~df_eicu[cols].isna()).any(axis=1).to_numpy()
        print(f"  [eICU Baseline Panel Observed Rate] {p_name:<16s}: {panel_obs[p_name].mean():.4f} (missing={1 - panel_obs[p_name].mean():.4f})", flush=True)

    n_cand_obs_all = panel_obs["ABG"].astype(int) + panel_obs["Liver"].astype(int) + panel_obs["Coagulation"].astype(int)

    e_models = ["JUCO-v2 (DualGate-DW)", "TunedLightGBM", "TunedXGBoost",
                "TunedCatBoost (DualGate-VE)", "5-Seed LGBM Ensemble (DualGate)", "TunedExtraTrees (DualGate)"]

    t3a_rows = []
    for filt_name, min_obs in [("All_Stays (Noisy Label)", 0), ("Obs_>=1_of_3_Panels", 1), ("Obs_>=2_of_3_Panels", 2), ("Obs_All_3_Panels", 3)]:
        fold_aucs: Dict[str, List[float]] = {m: [] for m in e_models}
        fold_aucs_true_loss: Dict[str, List[float]] = {m: [] for m in e_models}
        n_total = 0
        for k in range(cfg.n_folds):
            _, te_idx = e_folds[k]
            z = np.load(os.path.join(ckpt_dir, f"eicu_fold_{k}_oof.npz"), allow_pickle=True)
            is_dep = z["is_deprived"].astype(int)
            n_obs_te = n_cand_obs_all[te_idx]
            keep = n_obs_te >= min_obs
            n_total += int(keep.sum())

            # Reconstruct exact per-panel drop masks used in run_stage3b.py (seed = 42 + 100 + k)
            rng_rec = np.random.RandomState(cfg.seed + 100 + k)
            actual_lost = np.zeros(len(te_idx), dtype=bool)
            for p_name in cand_panels:
                mp = rng_rec.rand(len(te_idx)) < 0.50
                actual_lost |= (mp & panel_obs[p_name][te_idx])
            for m in e_models:
                epi = z[f"part_epi__{m}"].astype(np.float64)
                fold_aucs[m].append(float(roc_auc_score(is_dep[keep], epi[keep])))
                if min_obs == 0:
                    fold_aucs_true_loss[m].append(float(roc_auc_score(actual_lost.astype(int), epi)))

        for m in e_models:
            t3a_rows.append({
                "Filter": filt_name,
                "N_Stays_5Fold": n_total,
                "Model": m,
                "OOD_AUROC_mean": round(float(np.mean(fold_aucs[m])), 4),
                "OOD_AUROC_std": round(float(np.std(fold_aucs[m], ddof=1)), 4),
            })
        if min_obs == 0:
            for m in e_models:
                t3a_rows.append({
                    "Filter": "All_Stays_TrueObservedLossLabel",
                    "N_Stays_5Fold": n_total,
                    "Model": m,
                    "OOD_AUROC_mean": round(float(np.mean(fold_aucs_true_loss[m])), 4),
                    "OOD_AUROC_std": round(float(np.std(fold_aucs_true_loss[m], ddof=1)), 4),
                })

    df_t3a = pd.DataFrame(t3a_rows)
    df_t3a.to_csv(os.path.join(out_dir, "task3a_eicu_observed_panel_loss_5fold.csv"), index=False)
    print("\n=== TASK 3.1: eICU 5-FOLD OBSERVED-PANEL-LOSS OOD AUROC (ZERO-COMPUTE) ===", flush=True)
    print(df_t3a.to_string(index=False), flush=True)


def run_task2_fold(k: int, cfg: JUCOv2Config, df_mimic: pd.DataFrame, df_eicu: pd.DataFrame, folds: List[Tuple[np.ndarray, np.ndarray]], ckpt_dir: str) -> None:
    s3b_ckpt = os.path.join(BASE_DIR, "results", "stage3b", "checkpoints")
    zs_path = os.path.join(ckpt_dir, f"task2_fold_{k}_eicu_zs.npz")
    meta_path = os.path.join(ckpt_dir, f"task2_fold_{k}_meta.json")
    part_path = os.path.join(ckpt_dir, f"task2_fold_{k}_partial.npz")
    if os.path.exists(zs_path) and os.path.exists(meta_path) and os.path.exists(part_path):
        print(f"[Task 2 Fold {k}] Checkpoint exists — skipping.", flush=True)
        return

    t0 = time.time()
    s3b_meta = json.load(open(os.path.join(s3b_ckpt, f"mimic_fold_{k}_meta.json")))
    eta_k, gamma_k = float(s3b_meta["eta"]), float(s3b_meta["gamma"])
    seed_k = cfg.seed + k
    cfg_k = JUCOv2Config(**{**cfg.__dict__, "seed": seed_k})
    print(f"\n=== TASK 2 MIMIC FOLD {k} (eta={eta_k:.4f}, gamma={gamma_k:.4f}) ===", flush=True)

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
    y_c1 = df_cal1["mortality"].to_numpy(dtype=np.int32)
    y_c2 = df_cal2["mortality"].to_numpy(dtype=np.int32)
    y_test = df_test["mortality"].to_numpy(dtype=np.int32)

    fb = FoldFeatureBuilder(min_indicator_miss_rate=cfg.min_indicator_miss_rate, include_mnar_indicators=True).fit(df_tr)
    X_tr = fb.transform(df_tr)
    X_val = fb.transform(df_val)
    X_c1 = fb.transform(df_cal1)
    X_c2 = fb.transform(df_cal2)

    # Phase 1 CQR + Raw Quantile (A3) Masked PICP verification
    t_p1 = time.time()
    imp = UnbiasedCQRImputer(cfg_k).fit(
        X_tr, X_val, X_c1, fb.col_analyte_, fb.impute_target_mask_,
        col_analyte_set=fb.col_analyte_set_, verbose=False,
    )
    p1_s = time.time() - t_p1
    picp_cqr = imp.evaluate_masked_picp(X_c2, use_cqr=True)
    picp_raw = imp.evaluate_masked_picp(X_c2, use_cqr=False)
    print(
        f"  [Phase 1 PICP F{k}] Raw Quantile (A3)={picp_raw['masked_picp']:.4f} (w={picp_raw['mean_width_iqr']:.3f}) "
        f"vs CQR={picp_cqr['masked_picp']:.4f} (w={picp_cqr['mean_width_iqr']:.3f}) [{p1_s:.1f}s]",
        flush=True,
    )

    # Train MICE+XGBoost, A0: Crisp Median Forest, A2: JUCO-v2 (-W)
    from juco_v2.baselines import MICE_XGB
    t_m = time.time()
    m_mice = MICE_XGB(seed=seed_k, n_jobs=cfg.n_jobs).fit(X_tr, y_tr, X_val, y_val)
    cal_m = ProbabilityCalibrator(cfg.calibrator_type).fit(m_mice.predict_proba(X_c1)[:, 1], y_c1)
    b_mice = {"name": "MICE+XGBoost", "kind": "mice", "model": m_mice, "cal": cal_m, "train_s": time.time() - t_m}

    b_a0 = _build_juco_bundle(
        "A0: Crisp Median Forest", cfg_k, fb, imp, X_tr, y_tr, X_c1, y_c1, X_c2, y_c2,
        eta=eta_k, gamma=gamma_k, criterion="ig", use_cqr=False, use_widths=False,
        use_crisp_median=True, use_dual_gate=False, seed_offset=10,
    )
    b_a2 = _build_juco_bundle(
        "A2: No Epistemic Widths (-W)", cfg_k, fb, imp, X_tr, y_tr, X_c1, y_c1, X_c2, y_c2,
        eta=eta_k, gamma=gamma_k, criterion="ig", use_cqr=True, use_widths=False,
        use_crisp_median=False, use_dual_gate=True, use_dw_route=True, seed_offset=30,
    )

    bundles = [b_mice, b_a0, b_a2]
    # On Fold 0 also compute JUCO-v2 (+W) on Partial_Shift to verify Retained vs Deferred directly against A2 (-W)
    b_plusw = None
    if k == 0:
        b_plusw = _build_juco_bundle(
            "JUCO-v2 (DualGate-DW)", cfg_k, fb, imp, X_tr, y_tr, X_c1, y_c1, X_c2, y_c2,
            eta=eta_k, gamma=gamma_k, criterion="ig", use_cqr=True, use_widths=True,
            use_crisp_median=False, use_dual_gate=True, use_dw_route=True, seed_offset=0,
        )

    del X_tr, X_val, X_c1, X_c2
    gc.collect()

    # MIMIC Partial_Shift Retained vs Deferred
    df_part, is_dep = apply_partial_hospital_panel_shift(df_test, ["ABG", "Liver", "Coagulation"], drop_prob=0.50, seed=seed_k)
    X_part = fb.transform(df_part)
    part_dict = {"y_test": y_test, "is_deprived": is_dep.astype(np.int32)}
    for b in ([b_a2] + ([b_plusw] if b_plusw is not None else [])):
        pc_p, u_p, epi_p, trig_p = _predict_bundle(b, X_part)
        part_dict[f"p__{b['name']}"] = pc_p.astype(np.float32)
        part_dict[f"u__{b['name']}"] = u_p.astype(np.float32)
        part_dict[f"epi__{b['name']}"] = epi_p.astype(np.float32)
        part_dict[f"tau_epi__{b['name']}"] = np.array([b["dg"].tau_epi_], dtype=np.float32)
    np.savez_compressed(part_path, **part_dict)
    del X_part

    # Zero-Shot eICU Inference (130,853 stays)
    t_zs = time.time()
    X_e = fb.transform(df_eicu)
    zs_dict = {}
    for b in bundles:
        pc_e, u_e, epi_e, trig_e = _predict_bundle(b, X_e)
        zs_dict[f"p__{b['name']}"] = pc_e.astype(np.float32)
        zs_dict[f"u__{b['name']}"] = u_e.astype(np.float32)
        zs_dict[f"epi__{b['name']}"] = epi_e.astype(np.float32)
        zs_dict[f"trig__{b['name']}"] = np.array([trig_e], dtype=np.float32)
        if b.get("dg") is not None:
            zs_dict[f"tau_epi__{b['name']}"] = np.array([b["dg"].tau_epi_], dtype=np.float32)
    np.savez_compressed(zs_path, **zs_dict)
    print(f"  [Task 2 F{k} Zero-Shot eICU] 3 models on {len(df_eicu)} stays in {time.time()-t_zs:.1f}s | Fold total={time.time()-t0:.1f}s", flush=True)

    meta = {
        "fold": k, "eta": eta_k, "gamma": gamma_k, "p1_s": p1_s,
        "raw_masked_picp": picp_raw["masked_picp"], "raw_mean_width_iqr": picp_raw["mean_width_iqr"],
        "cqr_masked_picp": picp_cqr["masked_picp"], "cqr_mean_width_iqr": picp_cqr["mean_width_iqr"],
        "elapsed_s": time.time() - t0,
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    del bundles, b_plusw, imp, X_e
    gc.collect()


def aggregate_task2(cfg: JUCOv2Config, df_eicu: pd.DataFrame, ckpt_dir: str, out_dir: str) -> None:
    # 1. CQR vs Raw Quantile (A3) PICP table
    metas = [json.load(open(os.path.join(ckpt_dir, f"task2_fold_{k}_meta.json"))) for k in range(cfg.n_folds)]
    df_picp = pd.DataFrame(metas)
    df_picp.to_csv(os.path.join(out_dir, "task2_cqr_vs_raw_picp.csv"), index=False)
    print("\n=== TASK 2: RAW QUANTILE (A3) VS CQR HELD-OUT ANALYTE MASKED PICP (5 FOLDS) ===", flush=True)
    print(
        f"  Raw Quantile (A3): PICP = {df_picp['raw_masked_picp'].mean():.4f} +- {df_picp['raw_masked_picp'].std(ddof=1):.4f} "
        f"(width={df_picp['raw_mean_width_iqr'].mean():.3f} IQR)\n"
        f"  CQR Calibrated:    PICP = {df_picp['cqr_masked_picp'].mean():.4f} +- {df_picp['cqr_masked_picp'].std(ddof=1):.4f} "
        f"(width={df_picp['cqr_mean_width_iqr'].mean():.3f} IQR)",
        flush=True,
    )

    # 2. Complete Zero-Shot MIMIC -> eICU table (merging Stage 3B + Task 2 with IDENTICAL rec_mask/ev_mask!)
    y_e = df_eicu["mortality"].to_numpy(dtype=np.int32)
    g_e = df_eicu["subject_id"].to_numpy()
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.85, random_state=cfg.seed)
    _, inv_e = np.unique(g_e, return_inverse=True)
    pat_y = pd.DataFrame({"g": inv_e, "y": y_e}).groupby("g")["y"].max().to_numpy()
    rec_pat, _ = next(sss.split(np.arange(len(pat_y)), pat_y))
    rec_mask = np.isin(inv_e, rec_pat)
    ev_mask = ~rec_mask

    zs_loaded = [np.load(os.path.join(ckpt_dir, f"task2_fold_{k}_eicu_zs.npz"), allow_pickle=False) for k in range(cfg.n_folds)]
    new_models = ["MICE+XGBoost", "A0: Crisp Median Forest", "A2: No Epistemic Widths (-W)"]
    zs_rows = []
    rd_extra = []
    for m in new_models:
        fold_ps = np.stack([z[f"p__{m}"] for z in zs_loaded], axis=0).astype(np.float64)
        fold_us = np.stack([z[f"u__{m}"] for z in zs_loaded], axis=0).astype(np.float64)
        fold_epis = np.stack([z[f"epi__{m}"] for z in zs_loaded], axis=0).astype(np.float64)
        p_ens = np.mean(fold_ps, axis=0)
        u_ens = np.mean(fold_us, axis=0)
        epi_ens = np.mean(fold_epis, axis=0)

        tau_keys = [z[f"tau_epi__{m}"][0] for z in zs_loaded if f"tau_epi__{m}" in z.files]
        trig_rate = float(np.mean(epi_ens > np.mean(tau_keys))) if tau_keys else float("nan")
        if tau_keys:
            def_mask = epi_ens > float(np.mean(tau_keys))
            for lbl, mk in [("Retained (Gate2=0)", ~def_mask), ("Deferred (Gate2=1)", def_mask)]:
                rd_extra.append({"Cohort_Scenario": "ZeroShot_eICU_Raw", "Model": m, "Subset": lbl, **_eval_subset(y_e, p_ens, mk)})

        m_raw = evaluate_all_metrics(y_e, p_ens, u_ens, theta_star=0.20)
        zs_rows.append({"Transfer_Mode": "Raw_ZeroShot_All_130k", "Model": m, **{k: round(v, 4) for k, v in m_raw.items()}, "Gate2_Trig": round(trig_rate, 4) if pd.notna(trig_rate) else np.nan})

        cal_rec = ProbabilityCalibrator("platt").fit(p_ens[rec_mask], y_e[rec_mask])
        p_rec_ev = cal_rec.transform(p_ens[ev_mask])
        m_rec = evaluate_all_metrics(y_e[ev_mask], p_rec_ev, u_ens[ev_mask], theta_star=0.20)
        zs_rows.append({"Transfer_Mode": "Platt_15pct_Recal_85pct_Eval", "Model": m, **{k: round(v, 4) for k, v in m_rec.items()}, "Gate2_Trig": round(trig_rate, 4) if pd.notna(trig_rate) else np.nan})

        fold_aucs = [roc_auc_score(y_e, fold_ps[i]) for i in range(cfg.n_folds)]
        fold_eces = [binary_ece_uniform(y_e, fold_ps[i], 15) for i in range(cfg.n_folds)]
        zs_rows.append({
            "Transfer_Mode": "SingleFold_MeanStd_130k", "Model": m,
            "AUROC": round(float(np.mean(fold_aucs)), 4),
            "AUPRC": round(float(np.mean([average_precision_score(y_e, fold_ps[i]) for i in range(cfg.n_folds)])), 4),
            "Brier": round(float(np.mean([brier_score_loss(y_e, fold_ps[i]) for i in range(cfg.n_folds)])), 4),
            "ECE_unif": round(float(np.mean(fold_eces)), 4),
            "Gate2_Trig": round(trig_rate, 4) if pd.notna(trig_rate) else np.nan,
        })

    df_zs_old = pd.read_csv(os.path.join(BASE_DIR, "results", "stage3b", "eicu_zeroshot.csv"))
    df_zs_all = pd.concat([df_zs_old, pd.DataFrame(zs_rows)], ignore_index=True)
    df_zs_all.to_csv(os.path.join(out_dir, "eicu_zeroshot_complete.csv"), index=False)
    print("\n=== TASK 2: COMPLETE ZERO-SHOT MIMIC -> eICU (RAW 130,853 STAYS) ===", flush=True)
    print(df_zs_all[df_zs_all["Transfer_Mode"] == "Raw_ZeroShot_All_130k"][
        ["Model", "AUROC", "AUPRC", "Brier", "NLL", "ECE_unif", "Cal_Intercept", "Cal_Slope", "Gate2_Trig"]
    ].to_string(index=False), flush=True)
    print("\n=== TASK 2: COMPLETE ZERO-SHOT MIMIC -> eICU (15% PLATT RECAL, 85% EVAL) ===", flush=True)
    print(df_zs_all[df_zs_all["Transfer_Mode"] == "Platt_15pct_Recal_85pct_Eval"][
        ["Model", "AUROC", "AUPRC", "Brier", "ECE_unif", "Cal_Slope"]
    ].to_string(index=False), flush=True)

    # 3. MIMIC Partial_Shift Retained vs Deferred (5-fold A2 -W, plus Fold 0 JUCO-v2 +W)
    p_files = [np.load(os.path.join(ckpt_dir, f"task2_fold_{k}_partial.npz"), allow_pickle=False) for k in range(cfg.n_folds)]
    y_p = np.concatenate([z["y_test"] for z in p_files])
    dep_p = np.concatenate([z["is_deprived"] for z in p_files]).astype(bool)
    m_a2 = "A2: No Epistemic Widths (-W)"
    p_a2 = np.concatenate([z[f"p__{m_a2}"] for z in p_files]).astype(np.float64)
    def_a2 = np.concatenate([z[f"epi__{m_a2}"] > z[f"tau_epi__{m_a2}"][0] for z in p_files])
    ps_rows = []
    for lbl, mk in [("Retained (Gate2=0)", ~def_a2), ("Deferred (Gate2=1)", def_a2)]:
        res = _eval_subset(y_p, p_a2, mk)
        res["PanelDeprived_Frac"] = round(float(dep_p[mk].mean()), 4)
        ps_rows.append({"Cohort_Scenario": "MIMIC_PartialShift_5Fold", "Model": m_a2, "Subset": lbl, **res})

    z0 = p_files[0]
    m_pw = "JUCO-v2 (DualGate-DW)"
    if f"p__{m_pw}" in z0.files:
        def_pw = z0[f"epi__{m_pw}"] > z0[f"tau_epi__{m_pw}"][0]
        dep0 = z0["is_deprived"].astype(bool)
        for lbl, mk in [("Retained (Gate2=0)", ~def_pw), ("Deferred (Gate2=1)", def_pw)]:
            res = _eval_subset(z0["y_test"], z0[f"p__{m_pw}"].astype(np.float64), mk)
            res["PanelDeprived_Frac"] = round(float(dep0[mk].mean()), 4)
            ps_rows.append({"Cohort_Scenario": "MIMIC_PartialShift_Fold0", "Model": m_pw, "Subset": lbl, **res})

    df_ps_rd = pd.DataFrame(ps_rows + rd_extra)
    df_ps_rd.to_csv(os.path.join(out_dir, "task1_partial_shift_ret_def_5fold.csv"), index=False)
    print("\n=== TASK 1.3b: MIMIC PARTIAL_SHIFT & A2 ZERO-SHOT RETAINED VS DEFERRED ===", flush=True)
    print(df_ps_rd.to_string(index=False), flush=True)


def run_task3b_eicu_renal_heme(cfg: JUCOv2Config, df_eicu: pd.DataFrame, out_dir: str) -> None:
    """Task 3.2: eICU Fold 0 Renal_Metabolic + Hematology Panel Dropout & OOD diagnostic."""
    t0 = time.time()
    s3b_ckpt = os.path.join(BASE_DIR, "results", "stage3b", "checkpoints")
    metas = [json.load(open(os.path.join(s3b_ckpt, f"mimic_fold_{k}_meta.json"))) for k in range(cfg.n_folds)]
    eta_f = float(np.median([m["eta"] for m in metas]))
    gamma_f = float(np.median([m["gamma"] for m in metas]))

    seed_k = cfg.seed + 100
    cfg_k = JUCOv2Config(**{**cfg.__dict__, "seed": seed_k})
    y_all = df_eicu["mortality"].to_numpy(dtype=np.int32)
    g_all = df_eicu["subject_id"].to_numpy()
    e_folds = make_outer_folds(y_all, g_all, n_splits=cfg.n_folds, seed=seed_k)
    outer_tr_idx, outer_te_idx = e_folds[0]
    inner = four_way_inner_split(y_all[outer_tr_idx], g_all[outer_tr_idx], ratios=cfg.inner_ratios, seed=seed_k)

    df_tr = df_eicu.iloc[outer_tr_idx[inner["tr"]]].reset_index(drop=True)
    df_val = df_eicu.iloc[outer_tr_idx[inner["val"]]].reset_index(drop=True)
    df_cal1 = df_eicu.iloc[outer_tr_idx[inner["cal1"]]].reset_index(drop=True)
    df_cal2 = df_eicu.iloc[outer_tr_idx[inner["cal2"]]].reset_index(drop=True)
    df_test = df_eicu.iloc[outer_te_idx].reset_index(drop=True)

    y_tr = df_tr["mortality"].to_numpy(dtype=np.int32)
    y_val = df_val["mortality"].to_numpy(dtype=np.int32)
    y_c1 = df_cal1["mortality"].to_numpy(dtype=np.int32)
    y_c2 = df_cal2["mortality"].to_numpy(dtype=np.int32)
    y_test = df_test["mortality"].to_numpy(dtype=np.int32)

    fb = FoldFeatureBuilder(min_indicator_miss_rate=cfg.min_indicator_miss_rate).fit(df_tr)
    X_tr = fb.transform(df_tr)
    X_val = fb.transform(df_val)
    X_c1 = fb.transform(df_cal1)
    X_c2 = fb.transform(df_cal2)

    print(f"\n=== TASK 3.2: eICU FOLD 0 RENAL + HEMATOLOGY DROPOUT BENCHMARK ===", flush=True)
    imp = UnbiasedCQRImputer(cfg_k).fit(
        X_tr, X_val, X_c1, fb.col_analyte_, fb.impute_target_mask_,
        col_analyte_set=fb.col_analyte_set_, verbose=True,
    )
    b_juco = _build_juco_bundle(
        "JUCO-v2 (+W)", cfg_k, fb, imp, X_tr, y_tr, X_c1, y_c1, X_c2, y_c2,
        eta=eta_f, gamma=gamma_f, criterion="ig", use_cqr=True, use_widths=True,
        use_crisp_median=False, use_dual_gate=True, use_dw_route=True, seed_offset=0,
    )
    b_a2 = _build_juco_bundle(
        "A2: JUCO-v2 (-W)", cfg_k, fb, imp, X_tr, y_tr, X_c1, y_c1, X_c2, y_c2,
        eta=eta_f, gamma=gamma_f, criterion="ig", use_cqr=True, use_widths=False,
        use_crisp_median=False, use_dual_gate=True, use_dw_route=True, seed_offset=30,
    )
    base_bundles = _train_baselines(cfg_k, X_tr, y_tr, X_val, y_val, X_c1, y_c1, X_c2, y_c2, seed_k, include_mice=False)
    all_bundles = [b_juco, b_a2] + base_bundles
    del X_tr, X_val, X_c1, X_c2
    gc.collect()

    panels_rh = ["Renal_Metabolic", "Hematology"]
    df_drop_rh, _ = drop_clinical_panels(df_test, panels_rh)
    df_part_rh, is_dep_rh = apply_partial_hospital_panel_shift(df_test, panels_rh, drop_prob=0.50, seed=seed_k)

    # Identify stays that had BOTH Renal & Hematology observed prior to dropout
    obs_ren = (~df_test[[f"{a}_last" for a in CLINICAL_PANELS["Renal_Metabolic"]]].isna()).any(axis=1).to_numpy()
    obs_hem = (~df_test[[f"{a}_last" for a in CLINICAL_PANELS["Hematology"]]].isna()).any(axis=1).to_numpy()
    both_obs = obs_ren & obs_hem
    print(f"  [eICU Fold 0] Renal obs={obs_ren.mean():.4f}, Heme obs={obs_hem.mean():.4f}, Both obs={both_obs.mean():.4f}", flush=True)

    rows = []
    rd_rows = []
    clean_auc = {}
    for scen_name, df_s, ood_lbl in [
        ("Clean", df_test, None),
        ("Drop_Renal_Heme", df_drop_rh, None),
        ("Partial_Shift_Renal_Heme", df_part_rh, is_dep_rh.astype(np.int32)),
    ]:
        X_s = fb.transform(df_s)
        for b in all_bundles:
            pc, u_cont, epi, trig = _predict_bundle(b, X_s)
            theta_s = b["dg"].theta_star_ if b.get("dg") is not None else 0.20
            m = evaluate_all_metrics(y_test, pc, u_cont, theta_star=theta_s)
            if scen_name == "Clean":
                clean_auc[b["name"]] = m["AUROC"]
            ood_all = float(roc_auc_score(ood_lbl, epi)) if ood_lbl is not None else np.nan
            ood_obs = float(roc_auc_score(ood_lbl[both_obs], epi[both_obs])) if ood_lbl is not None else np.nan
            rows.append({
                "scenario": scen_name, "Model": b["name"],
                "AUROC": round(m["AUROC"], 4), "Delta_AUROC": round(m["AUROC"] - clean_auc.get(b["name"], m["AUROC"]), 4),
                "AUPRC": round(m["AUPRC"], 4), "Brier": round(m["Brier"], 4),
                "ECE_unif": round(m["ECE_unif"], 4), "AURC_Brier": round(m["AURC_Brier"], 4),
                "Gate2_Trig": round(trig, 4) if pd.notna(trig) else np.nan,
                "Epi_OOD_All": round(ood_all, 4) if pd.notna(ood_all) else np.nan,
                "Epi_OOD_BothObs": round(ood_obs, 4) if pd.notna(ood_obs) else np.nan,
            })
            if scen_name == "Partial_Shift_Renal_Heme" and b.get("dg") is not None:
                def_mk = epi > b["dg"].tau_epi_
                for lbl, mk in [("Retained (Gate2=0)", ~def_mk), ("Deferred (Gate2=1)", def_mk)]:
                    r = _eval_subset(y_test, pc, mk)
                    r["PanelDeprived_Frac"] = round(float(is_dep_rh[mk].mean()), 4)
                    rd_rows.append({"Model": b["name"], "Subset": lbl, **r})

    df_out = pd.DataFrame(rows)
    df_rd = pd.DataFrame(rd_rows)
    df_out.to_csv(os.path.join(out_dir, "task3b_eicu_renal_heme.csv"), index=False)
    df_rd.to_csv(os.path.join(out_dir, "task3b_eicu_renal_heme_ret_def.csv"), index=False)
    print("\n=== TASK 3.2: eICU FOLD 0 RENAL+HEME RESULTS ===", flush=True)
    print(df_out.to_string(index=False), flush=True)
    print("\n=== TASK 3.2: eICU RENAL+HEME PARTIAL_SHIFT RETAINED VS DEFERRED ===", flush=True)
    print(df_rd.to_string(index=False), flush=True)
    print(f"[Task 3.2 COMPLETED in {time.time() - t0:.1f}s]", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=["task1", "task2", "task2_agg", "task3b", "all"], required=True)
    parser.add_argument("--folds", type=int, nargs="*", default=None)
    args = parser.parse_args()

    cfg = JUCOv2Config()
    out_dir = os.path.join(BASE_DIR, "results", "stage3c")
    ckpt_dir = os.path.join(out_dir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    cfg.output_dir = out_dir

    if args.part in ("task1", "all"):
        run_task1_and_task3a(cfg, out_dir)

    if args.part in ("task2", "all"):
        df_mimic = load_mimic_trackB(cfg)
        df_eicu = load_eicu_trackB(cfg)
        m_folds = make_outer_folds(df_mimic["mortality"].to_numpy(dtype=np.int32), df_mimic["subject_id"].to_numpy(), n_splits=cfg.n_folds, seed=cfg.seed)
        fl = args.folds if args.folds is not None else list(range(cfg.n_folds))
        for k in fl:
            run_task2_fold(k, cfg, df_mimic, df_eicu, m_folds, ckpt_dir)

    if args.part in ("task2_agg", "all"):
        df_eicu = load_eicu_trackB(cfg)
        aggregate_task2(cfg, df_eicu, ckpt_dir, out_dir)

    if args.part in ("task3b", "all"):
        df_eicu = load_eicu_trackB(cfg)
        run_task3b_eicu_renal_heme(cfg, df_eicu, out_dir)


if __name__ == "__main__":
    main()
