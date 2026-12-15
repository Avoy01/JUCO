"""Phase 3: High-Capacity Parallel Fuzzy Decision Forest (Numba-accelerated).

Architecture Properties:
- 100% parallel independent trees (bagging / row-subsampling, per-node feature subsampling).
- Scale-invariant, skewness-aware core-referenced logistic sigmoid gate for fuzzy inputs;
  exact crisp indicator routing for observed/binary inputs (zero tie discrepancy).
- Node-weighted quantile midpoints spanning [1%, 99%] (or Extra-Fuzzy-Trees random cuts).
- Empirical-Bayes Laplace-smoothed leaf posteriors.
- Single-pass inference returning calibrated inputs:
  (mean_proba, tree_std, route_entropy, depth_weighted_route_entropy, leaf_entropy).
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import numpy as np
from numba import njit, prange


@njit(inline="always", fastmath=True)
def _fuzzy_gate_scalar(
    a: float,
    b: float,
    c: float,
    d: float,
    is_fuzzy: int,
    t: float,
    eta: float,
    gamma: float,
) -> float:
    """Shared scalar routing gate used identically in tree growth and inference."""
    if is_fuzzy == 0:
        return 1.0 if a <= t else 0.0
    width = d - a
    if width <= 1e-6:
        return 1.0 if a <= t else 0.0
    eps_f = 0.05 * width
    if eps_f < 1e-6:
        eps_f = 1e-6
    s_L = b - a
    s_R = d - c
    if t < b:
        z = -gamma * eta + gamma * (1.0 - eta) * (t - b) / (s_L + eps_f)
    elif t <= c:
        core_w = c - b
        if core_w <= 1e-7:
            z = 0.0
        else:
            z = gamma * eta * (2.0 * t - (b + c)) / core_w
    else:
        z = gamma * eta + gamma * (1.0 - eta) * (t - c) / (s_R + eps_f)
    if z > 30.0:
        z = 30.0
    elif z < -30.0:
        z = -30.0
    return 1.0 / (1.0 + math.exp(-z))


@njit(inline="always", fastmath=True)
def _h_bin(p: float) -> float:
    if p <= 1e-12 or p >= 1.0 - 1e-12:
        return 0.0
    return -(p * math.log(p) + (1.0 - p) * math.log(1.0 - p))


@njit(inline="always", fastmath=True)
def _split_score(
    w_l0: float,
    w_l1: float,
    w_r0: float,
    w_r1: float,
    tot0: float,
    tot1: float,
    criterion_id: int,
) -> float:
    """Evaluate split quality: 0=IG (binary entropy), 1=Hellinger, 2=Gini."""
    w_l = w_l0 + w_l1
    w_r = w_r0 + w_r1
    tot = tot0 + tot1
    if w_l <= 1e-9 or w_r <= 1e-9 or tot <= 1e-9:
        return -1e18

    if criterion_id == 1:  # Hellinger distance (imbalance-invariant)
        if tot0 <= 1e-9 or tot1 <= 1e-9:
            return -1e18
        d1 = math.sqrt(w_l1 / tot1) - math.sqrt(w_l0 / tot0)
        d2 = math.sqrt(w_r1 / tot1) - math.sqrt(w_r0 / tot0)
        return math.sqrt(d1 * d1 + d2 * d2)

    if criterion_id == 2:  # Gini impurity reduction
        p_par = tot1 / tot
        g_par = 2.0 * p_par * (1.0 - p_par)
        p_l = w_l1 / w_l
        p_r = w_r1 / w_r
        g_l = 2.0 * p_l * (1.0 - p_l)
        g_r = 2.0 * p_r * (1.0 - p_r)
        return g_par - (w_l / tot) * g_l - (w_r / tot) * g_r

    # criterion_id == 0: Information Gain (binary cross-entropy)
    h_par = _h_bin(tot1 / tot)
    h_l = _h_bin(w_l1 / w_l)
    h_r = _h_bin(w_r1 / w_r)
    return h_par - (w_l / tot) * h_l - (w_r / tot) * h_r


@njit(fastmath=True)
def _extract_candidates(
    vals: np.ndarray,
    wts: np.ndarray,
    n_act: int,
    n_quantiles: int,
    split_mode: int,
    rng_state: np.ndarray,
    out_cands: np.ndarray,
) -> int:
    """Extract sorted candidate thresholds from active node samples (weighted quantiles or extra random cuts)."""
    # Strided deterministic subsample up to 512 for O(1) quantile estimation on large nodes
    max_q_n = 512
    if n_act <= max_q_n:
        m = n_act
        sub_v = np.empty(m, dtype=np.float64)
        sub_w = np.empty(m, dtype=np.float64)
        for i in range(m):
            sub_v[i] = vals[i]
            sub_w[i] = wts[i]
    else:
        m = max_q_n
        sub_v = np.empty(m, dtype=np.float64)
        sub_w = np.empty(m, dtype=np.float64)
        step = n_act / m
        for i in range(m):
            idx = int(i * step)
            if idx >= n_act:
                idx = n_act - 1
            sub_v[i] = vals[idx]
            sub_w[i] = wts[idx]

    order = np.argsort(sub_v)
    sv = sub_v[order]
    sw = sub_w[order]

    v_min = sv[0]
    v_max = sv[m - 1]
    if v_max - v_min <= 1e-8:
        return 0

    # Check if binary / 2-value feature in active node
    second_v = v_min
    n_distinct = 1
    for i in range(1, m):
        if sv[i] - second_v > 1e-7:
            n_distinct += 1
            second_v = sv[i]
            if n_distinct > 2:
                break
    if n_distinct == 2:
        out_cands[0] = 0.5 * (v_min + v_max)
        return 1

    # Cumulative normalized weight
    cum_w = np.empty(m, dtype=np.float64)
    acc = 0.0
    for i in range(m):
        acc += sw[i]
        cum_w[i] = acc
    if acc <= 1e-12:
        return 0
    for i in range(m):
        cum_w[i] /= acc

    # Find weighted 1st and 99th percentile bounds
    q01 = v_min
    q99 = v_max
    for i in range(m):
        if cum_w[i] >= 0.01:
            q01 = sv[i]
            break
    for i in range(m - 1, -1, -1):
        if cum_w[i] <= 0.99:
            q99 = sv[i]
            break
    if q99 - q01 <= 1e-8:
        q01 = v_min
        q99 = v_max

    if split_mode == 1:
        # Extra-Fuzzy-Trees: random cutpoints in [q01, q99]
        raw = np.empty(n_quantiles, dtype=np.float64)
        for q in range(n_quantiles):
            # LCG / xorshift64* random float in (0, 1)
            x = rng_state[0]
            x ^= (x >> np.uint64(12))
            x ^= (x << np.uint64(25))
            x ^= (x >> np.uint64(27))
            rng_state[0] = x
            u = ((x * np.uint64(2685821657736338717)) >> np.uint64(11)) * (1.0 / 9007199254740992.0)
            raw[q] = q01 + u * (q99 - q01)
        raw.sort()
        cnt = 0
        prev = -1e30
        for q in range(n_quantiles):
            if raw[q] - prev > 1e-7:
                out_cands[cnt] = raw[q]
                prev = raw[q]
                cnt += 1
        return cnt

    # Weighted quantile thresholds spanning 1% to 99%
    cnt = 0
    prev = -1e30
    ptr = 0
    for q in range(n_quantiles):
        target = 0.01 + 0.98 * (q / max(1, n_quantiles - 1))
        while ptr < m - 1 and cum_w[ptr] < target:
            ptr += 1
        val = sv[ptr]
        if ptr > 0 and sv[ptr] > sv[ptr - 1]:
            val = 0.5 * (sv[ptr] + sv[ptr - 1])
        if val - prev > 1e-7:
            out_cands[cnt] = val
            prev = val
            cnt += 1
    return cnt


@njit(fastmath=True)
def _find_best_split_node(
    a_T: np.ndarray,
    b_T: np.ndarray,
    c_T: np.ndarray,
    d_T: np.ndarray,
    is_fuzzy_T: np.ndarray,
    y: np.ndarray,
    act_idx: np.ndarray,
    act_w: np.ndarray,
    n_act: int,
    feat_cands: np.ndarray,
    m_try: int,
    eta: float,
    gamma: float,
    min_leaf_samples: float,
    n_quantiles: int,
    split_mode: int,
    criterion_id: int,
    rng_state: np.ndarray,
    cand_buf: np.ndarray,
    cent_buf: np.ndarray,
) -> Tuple[int, float, float]:
    """Find optimal (feat_idx, threshold, score) for an active node using transposed (P, N) arrays."""
    tot0 = 0.0
    tot1 = 0.0
    for i in range(n_act):
        idx = act_idx[i]
        w = act_w[i]
        if y[idx] == 1:
            tot1 += w
        else:
            tot0 += w

    best_score = -1e18
    best_feat = -1
    best_thresh = 0.0

    # Buffers for Q+1 crisp bins (max n_quantiles <= 64)
    bin_w0 = np.zeros(66, dtype=np.float64)
    bin_w1 = np.zeros(66, dtype=np.float64)
    fuz_w0 = np.zeros(66, dtype=np.float64)
    fuz_w1 = np.zeros(66, dtype=np.float64)

    for f_pos in range(m_try):
        f = feat_cands[f_pos]
        af_arr = a_T[f]
        bf_arr = b_T[f]
        cf_arr = c_T[f]
        df_arr = d_T[f]
        fz_arr = is_fuzzy_T[f]

        for i in range(n_act):
            idx = act_idx[i]
            cent_buf[i] = 0.5 * (bf_arr[idx] + cf_arr[idx])

        n_cands = _extract_candidates(
            cent_buf, act_w, n_act, n_quantiles, split_mode, rng_state, cand_buf
        )
        if n_cands == 0:
            continue

        for q in range(n_cands + 1):
            bin_w0[q] = 0.0
            bin_w1[q] = 0.0
            fuz_w0[q] = 0.0
            fuz_w1[q] = 0.0

        for i in range(n_act):
            idx = act_idx[i]
            w = act_w[i]
            yi = y[idx]
            fz = fz_arr[idx]
            af = af_arr[idx]
            df = df_arr[idx]
            if fz == 0 or (df - af) <= 1e-6:
                # Binary search in sorted cand_buf[0:n_cands] for exact crisp bin
                lo = 0
                hi = n_cands
                while lo < hi:
                    mid = (lo + hi) >> 1
                    if af <= cand_buf[mid]:
                        hi = mid
                    else:
                        lo = mid + 1
                if yi == 1:
                    bin_w1[lo] += w
                else:
                    bin_w0[lo] += w
            else:
                bf = bf_arr[idx]
                cf = cf_arr[idx]
                width_f = df - af
                eps_f = 0.05 * width_f
                if eps_f < 1e-6:
                    eps_f = 1e-6
                scale_den = gamma * (1.0 - eta)
                if scale_den < 1e-6:
                    scale_den = 1e-6
                rem_z = 12.0 - gamma * eta
                if rem_z < 0.0:
                    rem_z = 0.0
                t_lo = bf - rem_z * ((bf - af) + eps_f) / scale_den
                t_hi = cf + rem_z * ((df - cf) + eps_f) / scale_den

                # Skip candidates <= t_lo (mu_l < 6.1e-6) and candidates > t_hi (mu_l > 1 - 6.1e-6)
                lo_q = 0
                hi_b = n_cands
                while lo_q < hi_b:
                    mid = (lo_q + hi_b) >> 1
                    if cand_buf[mid] <= t_lo:
                        lo_q = mid + 1
                    else:
                        hi_b = mid

                hi_q = lo_q
                hi_b = n_cands
                while hi_q < hi_b:
                    mid = (hi_q + hi_b) >> 1
                    if cand_buf[mid] <= t_hi:
                        hi_q = mid + 1
                    else:
                        hi_b = mid

                if hi_q < n_cands:
                    if yi == 1:
                        bin_w1[hi_q] += w
                    else:
                        bin_w0[hi_q] += w

                for q in range(lo_q, hi_q):
                    mu_l = _fuzzy_gate_scalar(af, bf, cf, df, 1, cand_buf[q], eta, gamma)
                    if yi == 1:
                        fuz_w1[q] += w * mu_l
                    else:
                        fuz_w0[q] += w * mu_l

        pref0 = 0.0
        pref1 = 0.0
        for q in range(n_cands):
            pref0 += bin_w0[q]
            pref1 += bin_w1[q]
            w_l0 = pref0 + fuz_w0[q]
            w_l1 = pref1 + fuz_w1[q]
            w_r0 = tot0 - w_l0
            w_r1 = tot1 - w_l1
            if w_l0 + w_l1 < min_leaf_samples or w_r0 + w_r1 < min_leaf_samples:
                continue
            sc = _split_score(w_l0, w_l1, w_r0, w_r1, tot0, tot1, criterion_id)
            if sc > best_score:
                best_score = sc
                best_feat = f
                best_thresh = cand_buf[q]

    return best_feat, best_thresh, best_score


@njit(fastmath=True)
def _build_single_tree(
    t: int,
    a_T: np.ndarray,
    b_T: np.ndarray,
    c_T: np.ndarray,
    d_T: np.ndarray,
    is_fuzzy_T: np.ndarray,
    y: np.ndarray,
    y_bar: float,
    n_samples: int,
    n_features: int,
    subsample_ratio: float,
    m_try: int,
    max_depth: int,
    min_leaf_samples: float,
    eta: float,
    gamma: float,
    n_quantiles: int,
    split_mode: int,
    criterion_id: int,
    laplace_alpha: float,
    active_weight_eps: float,
    max_nodes: int,
    seed: int,
    out_feat: np.ndarray,
    out_thresh: np.ndarray,
    out_left: np.ndarray,
    out_right: np.ndarray,
    out_leaf_p1: np.ndarray,
    out_depth: np.ndarray,
    out_score: np.ndarray,
) -> int:
    """Build one fuzzy decision tree iteratively into flat arrays (t-th slice)."""
    rng_state = np.array([np.uint64(seed + 1 + t * 1000003) | np.uint64(1)], dtype=np.uint64)

    # Row subsampling without replacement (Fisher-Yates partial shuffle)
    n_sub = int(n_samples * subsample_ratio)
    if n_sub < 10:
        n_sub = n_samples
    perm = np.arange(n_samples, dtype=np.int32)
    if n_sub < n_samples:
        for i in range(n_sub):
            x = rng_state[0]
            x ^= (x >> np.uint64(12))
            x ^= (x << np.uint64(25))
            x ^= (x >> np.uint64(27))
            rng_state[0] = x
            j = i + int(((x * np.uint64(2685821657736338717)) >> np.uint64(32)) % np.uint64(n_samples - i))
            tmp = perm[i]
            perm[i] = perm[j]
            perm[j] = tmp
    root_idx = perm[:n_sub]
    root_w = np.ones(n_sub, dtype=np.float32)

    # Iterative DFS stack of nodes to expand
    stack_node = np.empty(max_nodes, dtype=np.int32)
    stack_depth = np.empty(max_nodes, dtype=np.int32)
    # Store variable-length active arrays in list-like chunks? Numba doesn't allow list of arrays cleanly in prange;
    # Use a single contiguous arena for active indices/weights across the DFS frontier!
    arena_cap = max(n_sub * (max_depth + 3), 65536)
    arena_idx = np.empty(arena_cap, dtype=np.int32)
    arena_w = np.empty(arena_cap, dtype=np.float32)
    stack_start = np.empty(max_nodes, dtype=np.int32)
    stack_len = np.empty(max_nodes, dtype=np.int32)

    for i in range(n_sub):
        arena_idx[i] = root_idx[i]
        arena_w[i] = root_w[i]

    node_count = 1
    sp = 0
    stack_node[0] = 0
    stack_depth[0] = 0
    stack_start[0] = 0
    stack_len[0] = n_sub
    arena_top = n_sub

    feat_perm = np.arange(n_features, dtype=np.int32)
    feat_cands = np.empty(m_try, dtype=np.int32)
    cand_buf = np.empty(66, dtype=np.float64)
    cent_buf = np.empty(n_sub, dtype=np.float64)

    while sp >= 0:
        nid = stack_node[sp]
        depth = stack_depth[sp]
        st = stack_start[sp]
        n_act = stack_len[sp]
        sp -= 1
        # Reclaim arena if this node was popped from top of stack
        if st + n_act == arena_top:
            arena_top = st

        act_idx = arena_idx[st : st + n_act]
        act_w = arena_w[st : st + n_act]

        w0 = 0.0
        w1 = 0.0
        for i in range(n_act):
            w = float(act_w[i])
            if y[act_idx[i]] == 1:
                w1 += w
            else:
                w0 += w
        w_tot = w0 + w1
        p1_leaf = (w1 + laplace_alpha * y_bar) / (w_tot + laplace_alpha)
        out_leaf_p1[t, nid] = np.float32(p1_leaf)
        out_depth[t, nid] = np.int16(depth)

        # Stopping criteria
        pure = (w0 <= 1e-7) or (w1 <= 1e-7)
        if (
            depth >= max_depth
            or w_tot < 2.0 * min_leaf_samples
            or pure
            or node_count + 2 >= max_nodes
        ):
            out_feat[t, nid] = -1
            out_left[t, nid] = -1
            out_right[t, nid] = -1
            out_score[t, nid] = 0.0
            continue

        # Per-node random feature subset m_try
        for i in range(m_try):
            x = rng_state[0]
            x ^= (x >> np.uint64(12))
            x ^= (x << np.uint64(25))
            x ^= (x >> np.uint64(27))
            rng_state[0] = x
            j = i + int(((x * np.uint64(2685821657736338717)) >> np.uint64(32)) % np.uint64(n_features - i))
            tmp = feat_perm[i]
            feat_perm[i] = feat_perm[j]
            feat_perm[j] = tmp
            feat_cands[i] = feat_perm[i]

        bf, bt, bs = _find_best_split_node(
            a_T, b_T, c_T, d_T, is_fuzzy_T, y, act_idx, act_w, n_act,
            feat_cands, m_try, eta, gamma, min_leaf_samples,
            n_quantiles, split_mode, criterion_id, rng_state, cand_buf, cent_buf,
        )

        if bf < 0 or bs <= 1e-9:
            out_feat[t, nid] = -1
            out_left[t, nid] = -1
            out_right[t, nid] = -1
            out_score[t, nid] = 0.0
            continue

        # Partition active samples into left & right with compaction (w > active_weight_eps)
        # Check arena capacity conservatively (worst case: 2 * n_act needed)
        if arena_top + 2 * n_act >= arena_cap:
            out_feat[t, nid] = -1
            out_left[t, nid] = -1
            out_right[t, nid] = -1
            out_score[t, nid] = 0.0
            continue

        left_id = node_count
        right_id = node_count + 1
        node_count += 2

        out_feat[t, nid] = bf
        out_thresh[t, nid] = np.float32(bt)
        out_left[t, nid] = left_id
        out_right[t, nid] = right_id
        out_score[t, nid] = np.float32(bs)

        l_start = arena_top
        l_cnt = 0
        a_bf = a_T[bf]
        b_bf = b_T[bf]
        c_bf = c_T[bf]
        d_bf = d_T[bf]
        fz_bf = is_fuzzy_T[bf]
        for i in range(n_act):
            idx = act_idx[i]
            w = float(act_w[i])
            mu_l = _fuzzy_gate_scalar(
                a_bf[idx], b_bf[idx], c_bf[idx], d_bf[idx],
                fz_bf[idx], bt, eta, gamma,
            )
            wl = w * mu_l
            if wl > active_weight_eps:
                arena_idx[l_start + l_cnt] = idx
                arena_w[l_start + l_cnt] = np.float32(wl)
                l_cnt += 1

        r_start = l_start + l_cnt
        r_cnt = 0
        for i in range(n_act):
            idx = act_idx[i]
            w = float(act_w[i])
            mu_l = _fuzzy_gate_scalar(
                a_bf[idx], b_bf[idx], c_bf[idx], d_bf[idx],
                fz_bf[idx], bt, eta, gamma,
            )
            wr = w * (1.0 - mu_l)
            if wr > active_weight_eps:
                arena_idx[r_start + r_cnt] = idx
                arena_w[r_start + r_cnt] = np.float32(wr)
                r_cnt += 1

        arena_top = r_start + r_cnt

        # Push right then left (DFS pops left first, keeping arena footprint tiny!)
        sp += 1
        stack_node[sp] = right_id
        stack_depth[sp] = depth + 1
        stack_start[sp] = r_start
        stack_len[sp] = r_cnt

        sp += 1
        stack_node[sp] = left_id
        stack_depth[sp] = depth + 1
        stack_start[sp] = l_start
        stack_len[sp] = l_cnt

    return node_count


@njit(parallel=True, fastmath=True)
def _fit_forest_numba(
    n_trees: int,
    a_T: np.ndarray,
    b_T: np.ndarray,
    c_T: np.ndarray,
    d_T: np.ndarray,
    is_fuzzy_T: np.ndarray,
    y: np.ndarray,
    y_bar: float,
    subsample_ratio: float,
    m_try: int,
    max_depth: int,
    min_leaf_samples: float,
    eta: float,
    gamma: float,
    n_quantiles: int,
    split_mode: int,
    criterion_id: int,
    laplace_alpha: float,
    active_weight_eps: float,
    max_nodes: int,
    seed: int,
    out_feat: np.ndarray,
    out_thresh: np.ndarray,
    out_left: np.ndarray,
    out_right: np.ndarray,
    out_leaf_p1: np.ndarray,
    out_depth: np.ndarray,
    out_score: np.ndarray,
    out_node_counts: np.ndarray,
) -> None:
    n_features, n_samples = a_T.shape
    for t in prange(n_trees):
        nc = _build_single_tree(
            t, a_T, b_T, c_T, d_T, is_fuzzy_T, y, y_bar, n_samples, n_features,
            subsample_ratio, m_try, max_depth, min_leaf_samples,
            eta, gamma, n_quantiles, split_mode, criterion_id,
            laplace_alpha, active_weight_eps, max_nodes, seed,
            out_feat, out_thresh, out_left, out_right, out_leaf_p1, out_depth, out_score,
        )
        out_node_counts[t] = nc


@njit(parallel=True, fastmath=True)
def _predict_forest_numba(
    n_trees: int,
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    d: np.ndarray,
    is_fuzzy: np.ndarray,
    eta: float,
    gamma: float,
    prune_eps: float,
    tree_feat: np.ndarray,
    tree_thresh: np.ndarray,
    tree_left: np.ndarray,
    tree_right: np.ndarray,
    tree_leaf_p1: np.ndarray,
    tree_depth: np.ndarray,
    out_p1: np.ndarray,
    out_std: np.ndarray,
    out_route_ent: np.ndarray,
    out_dw_route_ent: np.ndarray,
    out_leaf_ent: np.ndarray,
) -> None:
    """Single-pass inference computing mean probability, inter-tree std, and exact routing/leaf entropies."""
    n_samples = a.shape[0]
    for i in prange(n_samples):
        sum_p = 0.0
        sum_p2 = 0.0
        sum_rent = 0.0
        sum_dw_rent = 0.0
        sum_lent = 0.0

        st_node = np.empty(256, dtype=np.int32)
        st_w = np.empty(256, dtype=np.float64)

        for t in range(n_trees):
            sp = 0
            st_node[0] = 0
            st_w[0] = 1.0

            t_p1 = 0.0
            t_wsum = 0.0
            t_rent = 0.0
            t_dw_rent = 0.0
            t_lent = 0.0

            while sp >= 0:
                nid = st_node[sp]
                w = st_w[sp]
                sp -= 1

                f = tree_feat[t, nid]
                if f < 0:
                    t_p1 += w * float(tree_leaf_p1[t, nid])
                    t_wsum += w
                    if w > 1e-15:
                        t_lent -= w * math.log(w)
                    continue

                mu_l = _fuzzy_gate_scalar(
                    a[i, f], b[i, f], c[i, f], d[i, f],
                    is_fuzzy[i, f], float(tree_thresh[t, nid]), eta, gamma,
                )
                hb = _h_bin(mu_l)
                t_rent += w * hb
                dep = float(tree_depth[t, nid])
                t_dw_rent += (w * hb) / (1.0 + dep)

                wl = w * mu_l
                wr = w * (1.0 - mu_l)

                if wl > prune_eps and sp + 1 < 255:
                    sp += 1
                    st_node[sp] = tree_left[t, nid]
                    st_w[sp] = wl
                elif wl > 0.0:
                    lnid = tree_left[t, nid]
                    t_p1 += wl * float(tree_leaf_p1[t, lnid])
                    t_wsum += wl
                    if wl > 1e-15:
                        t_lent -= wl * math.log(wl)

                if wr > prune_eps and sp + 1 < 255:
                    sp += 1
                    st_node[sp] = tree_right[t, nid]
                    st_w[sp] = wr
                elif wr > 0.0:
                    rnid = tree_right[t, nid]
                    t_p1 += wr * float(tree_leaf_p1[t, rnid])
                    t_wsum += wr
                    if wr > 1e-15:
                        t_lent -= wr * math.log(wr)

            if t_wsum > 1e-12:
                t_p1 /= t_wsum
            else:
                t_p1 = float(tree_leaf_p1[t, 0])

            sum_p += t_p1
            sum_p2 += t_p1 * t_p1
            sum_rent += t_rent
            sum_dw_rent += t_dw_rent
            sum_lent += t_lent

        mean_p = sum_p / n_trees
        var_p = max(0.0, (sum_p2 / n_trees) - mean_p * mean_p)
        out_p1[i] = mean_p
        out_std[i] = math.sqrt(var_p)
        out_route_ent[i] = sum_rent / n_trees
        out_dw_route_ent[i] = sum_dw_rent / n_trees
        out_leaf_ent[i] = sum_lent / n_trees


class FuzzyDecisionForestV2:
    """High-capacity parallel Fuzzy Decision Forest (Numba-compiled)."""

    CRITERIA = {"ig": 0, "hellinger": 1, "gini": 2}
    SPLIT_MODES = {"quantile": 0, "extra": 1}

    def __init__(
        self,
        n_trees: int = 300,
        max_depth: int = 14,
        min_leaf_samples: int = 15,
        subsample_ratio: float = 0.85,
        mtry_mode: str = "sqrt_or_quarter",
        mtry_ratio: float = 0.35,
        n_quantiles: int = 32,
        split_mode: str = "quantile",
        criterion: str = "hellinger",
        eta: float = 0.20,
        gamma: float = 3.5,
        laplace_alpha: float = 2.0,
        active_weight_eps: float = 1e-4,
        prune_eps: float = 1e-5,
        seed: int = 42,
    ):
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.min_leaf_samples = float(min_leaf_samples)
        self.subsample_ratio = float(subsample_ratio)
        self.mtry_mode = mtry_mode
        self.mtry_ratio = float(mtry_ratio)
        self.n_quantiles = int(n_quantiles)
        self.split_mode = split_mode
        self.criterion = criterion
        self.eta = float(eta)
        self.gamma = float(gamma)
        self.laplace_alpha = float(laplace_alpha)
        self.active_weight_eps = float(active_weight_eps)
        self.prune_eps = float(prune_eps)
        self.seed = int(seed)

        self.tree_feat_: Optional[np.ndarray] = None
        self.tree_thresh_: Optional[np.ndarray] = None
        self.tree_left_: Optional[np.ndarray] = None
        self.tree_right_: Optional[np.ndarray] = None
        self.tree_leaf_p1_: Optional[np.ndarray] = None
        self.tree_depth_: Optional[np.ndarray] = None
        self.tree_score_: Optional[np.ndarray] = None
        self.node_counts_: Optional[np.ndarray] = None

    def fit(
        self,
        a: np.ndarray,
        b: np.ndarray,
        c: np.ndarray,
        d: np.ndarray,
        is_fuzzy: np.ndarray,
        y: np.ndarray,
    ) -> "FuzzyDecisionForestV2":
        n_samples, n_features = a.shape
        if self.mtry_mode == "sqrt":
            m_try = max(1, int(math.sqrt(n_features)))
        elif self.mtry_mode == "ratio":
            m_try = max(1, int(self.mtry_ratio * n_features))
        else:
            m_try = max(1, max(int(math.sqrt(n_features)), int(0.20 * n_features)))
        m_try = min(m_try, n_features)

        # Conservative max nodes bound per tree
        max_nodes = min(1 << (self.max_depth + 1), max(512, int(2.5 * n_samples / max(1.0, self.min_leaf_samples)) + 64))
        if max_nodes % 2 == 0:
            max_nodes += 1

        self.tree_feat_ = np.full((self.n_trees, max_nodes), -1, dtype=np.int32)
        self.tree_thresh_ = np.zeros((self.n_trees, max_nodes), dtype=np.float32)
        self.tree_left_ = np.full((self.n_trees, max_nodes), -1, dtype=np.int32)
        self.tree_right_ = np.full((self.n_trees, max_nodes), -1, dtype=np.int32)
        self.tree_leaf_p1_ = np.zeros((self.n_trees, max_nodes), dtype=np.float32)
        self.tree_depth_ = np.zeros((self.n_trees, max_nodes), dtype=np.int16)
        self.tree_score_ = np.zeros((self.n_trees, max_nodes), dtype=np.float32)
        self.node_counts_ = np.zeros(self.n_trees, dtype=np.int32)

        y_i32 = np.ascontiguousarray(y, dtype=np.int32)
        y_bar = float(np.mean(y_i32))

        _fit_forest_numba(
            self.n_trees,
            np.ascontiguousarray(a.T, dtype=np.float32),
            np.ascontiguousarray(b.T, dtype=np.float32),
            np.ascontiguousarray(c.T, dtype=np.float32),
            np.ascontiguousarray(d.T, dtype=np.float32),
            np.ascontiguousarray(is_fuzzy.T, dtype=np.uint8),
            y_i32,
            y_bar,
            self.subsample_ratio,
            m_try,
            self.max_depth,
            self.min_leaf_samples,
            self.eta,
            self.gamma,
            self.n_quantiles,
            self.SPLIT_MODES[self.split_mode],
            self.CRITERIA[self.criterion],
            self.laplace_alpha,
            self.active_weight_eps,
            max_nodes,
            self.seed,
            self.tree_feat_,
            self.tree_thresh_,
            self.tree_left_,
            self.tree_right_,
            self.tree_leaf_p1_,
            self.tree_depth_,
            self.tree_score_,
            self.node_counts_,
        )
        # Shrink arrays to actual max node count used across trees
        used_max = int(self.node_counts_.max())
        self.tree_feat_ = np.ascontiguousarray(self.tree_feat_[:, :used_max])
        self.tree_thresh_ = np.ascontiguousarray(self.tree_thresh_[:, :used_max])
        self.tree_left_ = np.ascontiguousarray(self.tree_left_[:, :used_max])
        self.tree_right_ = np.ascontiguousarray(self.tree_right_[:, :used_max])
        self.tree_leaf_p1_ = np.ascontiguousarray(self.tree_leaf_p1_[:, :used_max])
        self.tree_depth_ = np.ascontiguousarray(self.tree_depth_[:, :used_max])
        self.tree_score_ = np.ascontiguousarray(self.tree_score_[:, :used_max])
        return self

    def predict_full(
        self,
        a: np.ndarray,
        b: np.ndarray,
        c: np.ndarray,
        d: np.ndarray,
        is_fuzzy: np.ndarray,
        prune_eps: Optional[float] = None,
    ) -> Dict[str, np.ndarray]:
        """Return dict with p1, proba, tree_std, route_entropy, dw_route_entropy, leaf_entropy."""
        assert self.tree_feat_ is not None, "Forest must be fitted first."
        n = a.shape[0]
        peps = self.prune_eps if prune_eps is None else float(prune_eps)

        out_p1 = np.zeros(n, dtype=np.float64)
        out_std = np.zeros(n, dtype=np.float64)
        out_rent = np.zeros(n, dtype=np.float64)
        out_dw_rent = np.zeros(n, dtype=np.float64)
        out_lent = np.zeros(n, dtype=np.float64)

        _predict_forest_numba(
            self.n_trees,
            np.ascontiguousarray(a, dtype=np.float32),
            np.ascontiguousarray(b, dtype=np.float32),
            np.ascontiguousarray(c, dtype=np.float32),
            np.ascontiguousarray(d, dtype=np.float32),
            np.ascontiguousarray(is_fuzzy, dtype=np.uint8),
            self.eta,
            self.gamma,
            peps,
            self.tree_feat_,
            self.tree_thresh_,
            self.tree_left_,
            self.tree_right_,
            self.tree_leaf_p1_,
            self.tree_depth_,
            out_p1,
            out_std,
            out_rent,
            out_dw_rent,
            out_lent,
        )
        p1 = np.clip(out_p1, 1e-7, 1.0 - 1e-7)
        proba = np.column_stack([1.0 - p1, p1])
        return {
            "p1": p1,
            "proba": proba,
            "tree_std": out_std,
            "route_entropy": out_rent,
            "dw_route_entropy": out_dw_rent,
            "leaf_entropy": out_lent,
        }

    def predict_proba(
        self,
        a: np.ndarray,
        b: np.ndarray,
        c: np.ndarray,
        d: np.ndarray,
        is_fuzzy: np.ndarray,
    ) -> np.ndarray:
        return self.predict_full(a, b, c, d, is_fuzzy)["proba"]
