"""Comprehensive unit and regression tests for JUCO v2 (Stage 3A verification)."""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from juco_v2.config import HARMONIZED_LABS, HARMONIZED_VITALS, JUCOv2Config
from juco_v2.etl import get_trackB_feature_columns
from juco_v2.metrics import fast_delong_test
from juco_v2.phase1_cqr import UnbiasedCQRImputer
from juco_v2.phase2_fuzzy import AsymmetricTrapezoidTransformer, append_crisp_features
from juco_v2.phase3_forest import (
    FuzzyDecisionForestV2,
    _extract_candidates,
    _find_best_split_node,
    _fuzzy_gate_scalar,
    _split_score,
)
from juco_v2.phase4_abstention import DecomposedAbstentionProtocol, DualGateAbstentionProtocol, ProbabilityCalibrator
from juco_v2.splitting import FoldFeatureBuilder, four_way_inner_split, make_outer_folds


def _make_synthetic_trackB_df(n_patients: int = 240, seed: int = 42) -> pd.DataFrame:
    rng = np.random.RandomState(seed)
    # 1-2 stays per patient
    subj = np.repeat(np.arange(n_patients), rng.choice([1, 2], size=n_patients))
    n = len(subj)
    stay = np.arange(1000, 1000 + n)
    latent = rng.randn(n)
    y = (rng.rand(n) < (1.0 / (1.0 + np.exp(-(-2.0 + 1.2 * latent))))).astype(np.int32)

    data = {
        "subject_id": subj,
        "stay_id": stay,
        "mortality": y,
        "age": np.clip(60 + 15 * latent + 5 * rng.randn(n), 18, 90).astype(np.float32),
        "gender": rng.binomial(1, 0.55, size=n).astype(np.float32),
    }

    for v in HARMONIZED_VITALS:
        base = 80.0 + 10.0 * latent + 4.0 * rng.randn(n)
        miss = rng.rand(n) < 0.15
        for st in ("min", "max", "mean", "last"):
            val = base + rng.randn(n)
            val[miss] = np.nan
            data[f"{v}_{st}"] = val.astype(np.float32)
        for st in ("delta", "std", "ols_slope"):
            val = rng.randn(n)
            val[miss] = np.nan
            data[f"{v}_{st}"] = val.astype(np.float32)

    for lab in HARMONIZED_LABS:
        base = 5.0 + 2.0 * latent + 0.8 * rng.randn(n)
        miss = rng.rand(n) < 0.30
        for st in ("min", "max", "last"):
            val = base + 0.3 * rng.randn(n)
            val[miss] = np.nan
            data[f"{lab}_{st}"] = val.astype(np.float32)
        d = rng.randn(n)
        d[miss] = np.nan
        data[f"{lab}_delta"] = d.astype(np.float32)
        c = rng.randint(1, 5, size=n).astype(np.float32)
        c[miss] = 0.0
        data[f"{lab}_count"] = c

    ordered = ["subject_id", "stay_id", "mortality"] + get_trackB_feature_columns()
    return pd.DataFrame(data)[ordered]


def test_zero_leakage_splits_and_transformers():
    df = _make_synthetic_trackB_df(n_patients=300, seed=7)
    y = df["mortality"].to_numpy()
    g = df["subject_id"].to_numpy()
    folds = make_outer_folds(y, g, n_splits=5, seed=7)
    tr_idx, te_idx = folds[0]
    inner = four_way_inner_split(y[tr_idx], g[tr_idx], seed=7)

    sets = [
        set(g[tr_idx][inner["tr"]]),
        set(g[tr_idx][inner["val"]]),
        set(g[tr_idx][inner["cal1"]]),
        set(g[tr_idx][inner["cal2"]]),
        set(g[te_idx]),
    ]
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            assert len(sets[i] & sets[j]) == 0, "Patient overlap detected across splits!"

    df_tr = df.iloc[tr_idx[inner["tr"]]].copy()
    df_te1 = df.iloc[te_idx].copy()
    df_te2 = df.iloc[te_idx].copy()
    # Wildly corrupt test set
    for c in get_trackB_feature_columns():
        df_te2[c] = 9999.0

    fb1 = FoldFeatureBuilder().fit(df_tr)
    fb2 = FoldFeatureBuilder().fit(df_tr)
    assert np.allclose(fb1.medians_, fb2.medians_)
    assert np.allclose(fb1.scales_, fb2.scales_)
    assert fb1.indicator_analytes_ == fb2.indicator_analytes_

    # Verify NaNs are preserved after RobustIQRScaler (BUG-04 fixed)
    X_tr_sc = fb1.transform(df_tr)
    assert np.isnan(X_tr_sc).any()
    # Binary features remain strictly {0.0, 1.0}
    bin_cols = np.where(fb1.is_binary_)[0]
    assert set(np.unique(X_tr_sc[:, bin_cols])).issubset({0.0, 1.0})


def test_phase3a_edge_cases_and_eta_non_degeneracy():
    eta, gamma = 0.25, 4.0

    # (i) Crisp a = b = c = d
    assert _fuzzy_gate_scalar(1.5, 1.5, 1.5, 1.5, 0, 1.5, eta, gamma) == 1.0
    assert _fuzzy_gate_scalar(1.5, 1.5, 1.5, 1.5, 0, 1.499, eta, gamma) == 0.0
    # Even if is_fuzzy=1 accidentally passed with zero width
    assert _fuzzy_gate_scalar(1.5, 1.5, 1.5, 1.5, 1, 1.5, eta, gamma) == 1.0

    # (ii) Left-skewed collapse: a = b < c < d (qL == qM)
    ts = np.linspace(-2.0, 5.0, 50)
    vals_left = [_fuzzy_gate_scalar(0.0, 0.0, 1.0, 2.0, 1, float(t), eta, gamma) for t in ts]
    assert np.all(np.isfinite(vals_left))
    assert np.all(np.diff(vals_left) >= -1e-12)

    # (iii) Right-skewed collapse: a < b < c = d (qM == qU)
    vals_right = [_fuzzy_gate_scalar(-2.0, -1.0, 0.0, 0.0, 1, float(t), eta, gamma) for t in ts]
    assert np.all(np.isfinite(vals_right))
    assert np.all(np.diff(vals_right) >= -1e-12)

    # (iv) Binary {0, 1} at midpoint t = 0.5
    assert _fuzzy_gate_scalar(0.0, 0.0, 0.0, 0.0, 0, 0.5, eta, gamma) == 1.0
    assert _fuzzy_gate_scalar(1.0, 1.0, 1.0, 1.0, 0, 0.5, eta, gamma) == 0.0

    # (v) Non-degeneracy of eta on non-midpoint thresholds
    trf1 = AsymmetricTrapezoidTransformer(eta=0.05)
    trf2 = AsymmetricTrapezoidTransformer(eta=0.40)
    X_nan = np.array([[np.nan]], dtype=np.float32)
    L = np.array([[-1.0]], dtype=np.float32)
    M = np.array([[0.0]], dtype=np.float32)
    U = np.array([[2.0]], dtype=np.float32)
    a1, b1, c1, d1, fz1 = trf1.transform(X_nan, L, M, U)
    a2, b2, c2, d2, fz2 = trf2.transform(X_nan, L, M, U)
    mu1 = _fuzzy_gate_scalar(float(a1[0, 0]), float(b1[0, 0]), float(c1[0, 0]), float(d1[0, 0]), int(fz1[0, 0]), 0.3, 0.05, gamma)
    mu2 = _fuzzy_gate_scalar(float(a2[0, 0]), float(b2[0, 0]), float(c2[0, 0]), float(d2[0, 0]), int(fz2[0, 0]), 0.3, 0.40, gamma)
    assert abs(mu1 - mu2) > 0.01, "eta must affect routing non-trivially!"


def test_shannon_chain_rule_identity_u_route_equals_leaf_entropy():
    rng = np.random.RandomState(123)
    n, p = 300, 10
    X = rng.randn(n, p).astype(np.float32)
    miss = rng.rand(n, p) < 0.35
    X_m = X.copy()
    X_m[miss] = np.nan
    L = np.where(miss, X - 1.2, X_m).astype(np.float32)
    M = np.where(miss, X, X_m).astype(np.float32)
    U = np.where(miss, X + 1.5, X_m).astype(np.float32)
    y = (rng.rand(n) < 0.25).astype(np.int32)

    eta, gamma = 0.20, 3.0
    trf = AsymmetricTrapezoidTransformer(eta=eta)
    a, b, c, d, fz = trf.transform(X_m, L, M, U)

    forest = FuzzyDecisionForestV2(
        n_trees=20, max_depth=6, min_leaf_samples=10,
        eta=eta, gamma=gamma, criterion="hellinger", seed=42,
    ).fit(a, b, c, d, fz, y)

    out = forest.predict_full(a[:80], b[:80], c[:80], d[:80], fz[:80], prune_eps=0.0)
    max_diff = float(np.max(np.abs(out["route_entropy"] - out["leaf_entropy"])))
    assert max_diff < 1e-5, f"Shannon chain-rule identity violated: max_diff={max_diff}"
    # Observed-only crisp sample should have zero routing entropy
    X_crisp = X[:5].copy()
    ac, bc, cc, dc, fzc = trf.transform(X_crisp, X_crisp, X_crisp, X_crisp)
    out_c = forest.predict_full(ac, bc, cc, dc, fzc, prune_eps=0.0)
    assert np.allclose(out_c["route_entropy"], 0.0, atol=1e-7)


def test_phase1_same_analyte_exclusion_and_cqr_picp():
    df = _make_synthetic_trackB_df(n_patients=500, seed=99)
    y = df["mortality"].to_numpy()
    g = df["subject_id"].to_numpy()
    folds = make_outer_folds(y, g, n_splits=5, seed=99)
    tr_idx, _ = folds[0]
    inner = four_way_inner_split(y[tr_idx], g[tr_idx], seed=99)

    fb = FoldFeatureBuilder().fit(df.iloc[tr_idx[inner["tr"]]])
    X_tr = fb.transform(df.iloc[tr_idx[inner["tr"]]])
    X_val = fb.transform(df.iloc[tr_idx[inner["val"]]])
    X_cal1 = fb.transform(df.iloc[tr_idx[inner["cal1"]]])
    X_cal2 = fb.transform(df.iloc[tr_idx[inner["cal2"]]])

    cfg = JUCOv2Config(lgbm_n_estimators=60, n_jobs=2)
    # Include an sbp/heart_rate target explicitly to verify cross-ratio exclusion (shock_index, pulse_pressure)
    sbp_idx = fb.col_names_.index("sbp_last")
    sub_mask = np.zeros_like(fb.impute_target_mask_)
    target_indices = list(np.where(fb.impute_target_mask_)[0][:5]) + [sbp_idx]
    sub_mask[target_indices] = True

    imp = UnbiasedCQRImputer(cfg).fit(
        X_tr, X_val, X_cal1, fb.col_analyte_, sub_mask,
        col_analyte_set=fb.col_analyte_set_, verbose=False,
    )
    for j, pcols in imp.pred_cols_.items():
        parent = fb.col_analyte_[j]
        for k in pcols:
            assert parent not in fb.col_analyte_set_[k], (
                f"Same-analyte leakage: {fb.col_names_[k]} predicted {fb.col_names_[j]}"
            )
    assert "shock_index" not in [fb.col_names_[k] for k in imp.pred_cols_[sbp_idx]]
    assert "pulse_pressure" not in [fb.col_names_[k] for k in imp.pred_cols_[sbp_idx]]

    picp_res = imp.evaluate_masked_picp(X_cal2)
    assert picp_res["masked_picp"] >= 0.83, f"Held-out analyte PICP too low: {picp_res}"


def test_fast_delong_matches_reference():
    rng = np.random.RandomState(55)
    y = rng.binomial(1, 0.15, size=400)
    sa = rng.randn(400) + 0.8 * y
    sb = rng.randn(400) + 0.5 * y

    # Quadratic reference DeLong
    pos = np.where(y == 1)[0]
    neg = np.where(y == 0)[0]
    m, n = len(pos), len(neg)
    v10_a = np.array([np.mean((sa[neg] < s) + 0.5 * (sa[neg] == s)) for s in sa[pos]])
    v10_b = np.array([np.mean((sb[neg] < s) + 0.5 * (sb[neg] == s)) for s in sb[pos]])
    v01_a = np.array([np.mean((sa[pos] > s) + 0.5 * (sa[pos] == s)) for s in sa[neg]])
    v01_b = np.array([np.mean((sb[pos] > s) + 0.5 * (sb[pos] == s)) for s in sb[neg]])
    S = np.cov(np.vstack([v10_a, v10_b])) / m + np.cov(np.vstack([v01_a, v01_b])) / n
    z_ref = (np.mean(v10_a) - np.mean(v10_b)) / np.sqrt(S[0, 0] + S[1, 1] - 2 * S[0, 1])

    auc_a, auc_b, z_fast, p_fast = fast_delong_test(y, sa, sb)
    assert abs(z_fast - z_ref) < 1e-10
    assert abs(auc_a - np.mean(v10_a)) < 1e-12
    assert abs(auc_b - np.mean(v10_b)) < 1e-12


def test_range_skipped_split_matches_brute_force():
    rng = np.random.RandomState(314)
    n, p = 200, 3
    a = rng.randn(n, p).astype(np.float32) * 3.0
    widths = rng.uniform(0.01, 2.0, size=(n, p)).astype(np.float32)
    miss = rng.rand(n, p) < 0.45
    b = np.where(miss, a + 0.1 * widths, a).astype(np.float32)
    c = np.where(miss, a + 0.4 * widths, a).astype(np.float32)
    d = np.where(miss, a + widths, a).astype(np.float32)
    is_fuzzy = miss.astype(np.uint8)
    y = (rng.rand(n) < 0.25).astype(np.int32)

    act_idx = np.arange(n, dtype=np.int32)
    act_w = rng.uniform(0.2, 1.0, size=n).astype(np.float32)
    feat_cands = np.arange(p, dtype=np.int32)
    eta, gamma = 0.20, 4.0
    rng_state = np.array([np.uint64(777)], dtype=np.uint64)
    cand_buf = np.empty(66, dtype=np.float64)
    cent_buf = np.empty(n, dtype=np.float64)

    bf_feat, bf_t, bf_sc = _find_best_split_node(
        np.ascontiguousarray(a.T),
        np.ascontiguousarray(b.T),
        np.ascontiguousarray(c.T),
        np.ascontiguousarray(d.T),
        np.ascontiguousarray(is_fuzzy.T),
        y, act_idx, act_w, n,
        feat_cands, p, eta, gamma, 10.0, 24, 0, 0,
        rng_state.copy(), cand_buf, cent_buf,
    )

    # Brute-force reference without range-skipping
    tot0 = float(np.sum(act_w[y == 0]))
    tot1 = float(np.sum(act_w[y == 1]))
    ref_sc, ref_f, ref_t = -1e18, -1, 0.0
    rs_ref = rng_state.copy()
    for f in range(p):
        cb = 0.5 * (b[:, f] + c[:, f]).astype(np.float64)
        nc = _extract_candidates(cb, act_w, n, 24, 0, rs_ref, cand_buf)
        for q in range(nc):
            t = float(cand_buf[q])
            wl0, wl1 = 0.0, 0.0
            for i in range(n):
                mu = _fuzzy_gate_scalar(float(a[i, f]), float(b[i, f]), float(c[i, f]), float(d[i, f]), int(is_fuzzy[i, f]), t, eta, gamma)
                if y[i] == 1:
                    wl1 += float(act_w[i]) * mu
                else:
                    wl0 += float(act_w[i]) * mu
            wr0, wr1 = tot0 - wl0, tot1 - wl1
            if wl0 + wl1 < 10.0 or wr0 + wr1 < 10.0:
                continue
            sc = _split_score(wl0, wl1, wr0, wr1, tot0, tot1, 0)
            if sc > ref_sc:
                ref_sc, ref_f, ref_t = sc, f, t

    assert bf_feat == ref_f
    assert abs(bf_t - ref_t) < 1e-6
    assert abs(bf_sc - ref_sc) < 1e-4


def test_dual_gate_abstention_ood_and_tail():
    from sklearn.metrics import roc_auc_score

    rng = np.random.RandomState(2025)
    p1_cal2 = rng.beta(1.5, 10.0, size=500)
    y_cal2 = rng.binomial(1, p1_cal2)
    out_cal2 = {"route_entropy": rng.uniform(0.05, 0.25, size=500)}

    dg = DualGateAbstentionProtocol(use_dw_route=False).fit(p1_cal2, y_cal2, out_cal2, target_coverage=0.90, alpha_epi=0.05)

    p1_clean = rng.beta(1.5, 10.0, size=300)
    out_clean = {"route_entropy": rng.uniform(0.05, 0.25, size=300)}
    _, _, s_clean = dg.score_components(p1_clean, out_clean)
    assert np.mean(s_clean <= 1.01) > 0.98
    assert float(np.median(s_clean)) < 0.80

    p1_ood = rng.beta(1.2, 11.0, size=300)
    out_ood = {"route_entropy": rng.uniform(0.35, 0.85, size=300)}
    _, _, s_ood = dg.score_components(p1_ood, out_ood)
    assert np.mean(s_ood > 1.0) > 0.95

    y_ood_lbl = np.concatenate([np.zeros(300), np.ones(300)])
    scores = np.concatenate([s_clean, s_ood])
    assert roc_auc_score(y_ood_lbl, scores) > 0.95

    # Verify score_tail_gated & gate2_trigger_rate
    tg_clean = dg.score_tail_gated(p1_clean, out_clean)
    tg_ood = dg.score_tail_gated(p1_ood, out_ood)
    assert float(np.mean(tg_clean <= 1.0)) >= 0.90
    assert float(np.mean(tg_ood > 1.0)) > 0.95
    assert 0.0 <= dg.gate2_trigger_rate(out_clean) <= 0.12
    assert dg.gate2_trigger_rate(out_ood) > 0.95
    assert roc_auc_score(y_ood_lbl, np.concatenate([tg_clean, tg_ood])) > 0.95

    # Also test append_crisp_features shape and is_fuzzy=0 invariant
    arr = np.zeros((4, 3), dtype=np.float32)
    ex = np.ones((4, 2), dtype=np.float32) * 0.5
    a2, b2, c2, d2, fz2 = append_crisp_features(arr, arr, arr, arr, arr.astype(np.uint8), ex)
    assert a2.shape == (4, 5)
    assert np.all(fz2[:, 3:] == 0)
    assert np.allclose(a2[:, 3:], 0.5)
