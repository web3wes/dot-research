#!/usr/bin/env python3
"""`G06-S3X` Track `S3X-Clust` Pan-Anchored FP-Robust Clustering Arms (`R71-Branch-G`, CPU-Only).

Implements ratified byte-frozen `G06_S3X_PROTOCOL.md v1.1` (SHA-256 `6d529a8e...`, §3)
and Director Entry 102 binding amendment `E102-A6` (`0`-coverage dim -> `sigma_0_sq`):
- Zero edits to any frozen module (`B1..G06_S3`) or `G06_S3X_PROTOCOL.md v1.1`.
- Preserves input event arrays `(pitch_midi, onset_s, offset_s)` bit-identically
  (`max_event_metric_delta == 0.0`), canonical permutation invariance, `R0` `0.5x == 2.0x`
  scale invariance (`r0_ari == 1.0`), `L <-> R` stereo-swap invariance (`lr_ari == 1.0`),
  and `forced_k` revival (`oracle_k_collapses == 0` on `4a_gt`).
- Reuses frozen `g06_s3a_clust_sc.extract_event_features_s3a` (`E99-A1` Wiener floor `w_w = 0.05`,
  `E98-G2` active-band dominance ratio), `_step6_glrt_merge_loop`, and `_emit_canonical_clustered`.
- `S3X-C0`: verbatim frozen `D15` (`g02_s2_clusterer.assign_tracks_g02s2(..., event_cues_mode="dur_coon")`).
- `S3X-C1` (`R-Clust-1`): frozen `S3-C2` (`D15` + Wiener unmixing) + Step 5b short-singleton
  absorption (`singleton_size == 1 and dur_s <= 0.060 + 1e-9`).
- `S3X-C2` (`R-Clust-2a`): Wiener + `S3-C3` `D = 19`, `< 80 ms` inlier duration mask (`r_dur = 0.15`
  when `sum(inlier_mask) >= 4`), pan-anchored `w[0] = 1.90` with `w[12] = w[13] = 0.35` hard-capped
  even on mono clips, unconditional `g_d[0] = 1.0` + `D15`-calibrated `g_d[d] = clip(sd_d / 0.05, 0, 1)`
  strictly in `d_eff` and Step 4 `jv`, un-gated `M_m` into `2`-step Huber-winsorized pooled-EB
  diagonal GMM (`k = 1` & `k >= 2`), L2-max pan-protected Step 4 (`tau_sep = 0.95`), Step 5
  (`singleton_z = 2.40`), Step 5b (`dur_s <= 0.060 + 1e-9`), and native-raw Step 6 GLRT.
- `S3X-C3` (`R-Clust-2b`): strict `1`-factor contrast vs `S3X-C2` (identical `w[0] = 1.90`, cues,
  caps, `r_dur`, `g_d`, un-gated `M_m`, Step 5b; changes ONLY Huber-EB -> fixed spherical variance
  `sigma_0 = 0.45` via frozen `s2b_mod._fit_spherical_gmm` and raw `0.2025` Step 6 GLRT).
- Strictly pure import (`AST top_expr == []`), LF `cr = 0`, trailing LF, `0` literal at-signs.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

PROTOCOL_V11_REL = "studies/G06_S3X_coupled_precision_clust/G06_S3X_PROTOCOL.md"
PROTOCOL_V11_SHA = "6d529a8e0a4dcd4f0c0f63ed1a1227b4ad384a2b7ca05e310ad80e43cd2ed9b6"

ALL_CLUST_ARMS: Tuple[str, ...] = (
    "S3X-C0",
    "S3X-C1",
    "S3X-C2",
    "S3X-C3",
)
CAND_CLUST_ARMS: Tuple[str, ...] = (
    "S3X-C1",
    "S3X-C2",
    "S3X-C3",
)

# `D = 19` Pan-Anchored Base Weights (`§3.3`, `w_ref = 1.90`, `w[12] = reg = 0.35`, `w[13] = dur = 0.35`)
BASE_WEIGHTS_S3X_D19 = np.array(
    [
        1.90,  # 0: ild (pan anchor)
        0.85,  # 1: dop_temp
        0.50,  # 2: ms
        1.05,  # 3: disp
        0.50, 0.50, 0.50, 0.50, 0.50, 0.50, 0.50, 0.50,  # 4..11: timbre
        0.35,  # 12: reg (hard-capped <= 0.35 even on mono clips!)
        0.35,  # 13: dur (hard-capped <= 0.35 even on mono clips!)
        0.35,  # 14: coon
        0.60, 0.60, 0.50, 0.60,  # 15..18: S3-C3 non-pan cues
    ],
    dtype=np.float64,
)
MONO_BOOST_COLS_S3X: Tuple[int, ...] = (4, 5, 6, 7, 8, 9, 10, 11, 14, 15, 16, 17, 18)


def _huber_pooled_eb_var(
    X: np.ndarray,
    M: np.ndarray,
    C: np.ndarray,
    resp: np.ndarray,
    mus: np.ndarray,
    sigma_0_sq: float,
) -> np.ndarray:
    """`2`-step deterministic Huber-winsorized pooled-EB diagonal variance (`§3.3` + `E102-A6`).

    Applied identically at `k = 1` AND every EM M-step for `k >= 2`:
    1. Initialize `prev_sigma = sqrt(max(sigma_0_sq, s_pool_unclipped))` (with `den_d <= 1e-12 -> sigma_0_sq`).
    2. Run strictly `2` Huber IRLS iterations clipping residuals to `[-2.5 * prev_sigma, +2.5 * prev_sigma]`,
       updating `sig_sq_w = max(sigma_0_sq, 0.65 * s_pool_w + 0.35 * sigma_0_sq)` and `prev_sigma = sqrt(sig_sq_w)`.
    """
    _, D = X.shape
    cw = C[:, None] * resp  # (M, k)
    den_d = np.sum(np.matmul(cw.T, M), axis=0)  # (D,)
    k_c = int(mus.shape[0])

    # Unclipped initial pooled variance (`E102-A6`: zero-coverage dims default cleanly to `sigma_0_sq`)
    num_0 = np.zeros(D, dtype=np.float64)
    for c_i in range(k_c):
        w_c = cw[:, c_i]
        if float(np.sum(w_c)) <= 1e-12:
            continue
        diff = X - mus[c_i : c_i + 1, :]
        num_0 += np.sum((w_c[:, None] * M) * (diff * diff), axis=0)
    s_pool_0 = np.where(den_d > 1e-12, num_0 / np.maximum(den_d, 1e-12), sigma_0_sq)
    prev_sigma = np.sqrt(np.maximum(sigma_0_sq, s_pool_0))

    sig_sq_w = np.full(D, sigma_0_sq, dtype=np.float64)
    for _ in range(2):
        cap = 2.5 * prev_sigma[None, :]
        num_h = np.zeros(D, dtype=np.float64)
        for c_i in range(k_c):
            w_c = cw[:, c_i]
            if float(np.sum(w_c)) <= 1e-12:
                continue
            diff_h = np.clip(X - mus[c_i : c_i + 1, :], -cap, cap)
            num_h += np.sum((w_c[:, None] * M) * (diff_h * diff_h), axis=0)
        s_pool_w = np.where(den_d > 1e-12, num_h / np.maximum(den_d, 1e-12), sigma_0_sq)
        sig_sq_w = np.maximum(sigma_0_sq, 0.65 * s_pool_w + 0.35 * sigma_0_sq)
        prev_sigma = np.sqrt(sig_sq_w)
    return sig_sq_w


def _fit_huber_pooled_eb_diag_gmm(
    X: np.ndarray,
    M: np.ndarray,
    C: np.ndarray,
    node_keys: List[Tuple[float, int, int]],
    cl_adj: List[Set[int]],
    k: int,
    sigma_0_sq: float,
    cl_penalty: float,
    x_global: np.ndarray,
    s2b_mod: Any,
    em_temp: float = 0.65,
    dirichlet_alpha: float = 0.5,
    forced_k_mode: bool = False,
    max_iter: int = 40,
    tol: float = 1e-5,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Deterministic `2`-step Huber-winsorized pooled-EB diagonal GMM (`S3X-C2`, un-gated `M`)."""
    n_m, D = X.shape
    sig_sq = np.full(D, sigma_0_sq, dtype=np.float64)
    mx = M * X
    t_sq = float(em_temp * em_temp)

    def _mahal_sq(mu_mat: np.ndarray, s_sq: np.ndarray) -> np.ndarray:
        inv_s = 1.0 / np.maximum(s_sq, 1e-12)
        w_m = M * inv_s[None, :]
        w_mx = w_m * X
        w_mx2 = np.sum(w_mx * X, axis=1)
        d2 = w_mx2[:, None] - 2.0 * np.matmul(w_mx, mu_mat.T) + np.matmul(w_m, (mu_mat * mu_mat).T)
        return np.maximum(d2, 0.0)

    def _log_norm_vec(s_sq: np.ndarray) -> np.ndarray:
        ln_d = 0.5 * np.log(2.0 * math.pi * np.maximum(s_sq, 1e-12))
        return np.matmul(M, ln_d)

    if k == 1:
        labels = np.zeros(n_m, dtype=np.int32)
        mus, val, cl_w = s2b_mod._recompute_cluster_stats(labels, 1, X, M, C, x_global)
        sig_sq = _huber_pooled_eb_var(X, M, C, np.ones((n_m, 1), dtype=np.float64), mus, sigma_0_sq)
        sq = _mahal_sq(mus, sig_sq)[:, 0]
        ln_v = _log_norm_vec(sig_sq)
        ll_w = float(np.sum(C * (-0.5 * sq - ln_v)))
        for m in range(n_m):
            for nb in cl_adj[m]:
                if nb > m:
                    ll_w -= cl_penalty * min(float(C[m]), float(C[nb]))
        return labels, mus, val, cl_w, sig_sq, ll_w

    # Deterministic farthest-first init
    sq_mean = _mahal_sq(x_global[None, :], sig_sq)[:, 0]
    seeds: List[int] = [min(range(n_m), key=lambda m: (round(float(sq_mean[m]), 9), node_keys[m]))]
    mus = np.zeros((k, D), dtype=np.float64)
    mus[0] = np.where(M[seeds[0]] > 1e-9, X[seeds[0]], x_global)
    min_d2 = _mahal_sq(mus[0:1], sig_sq)[:, 0]
    used_s = set(seeds)
    for si in range(1, k):
        best_m = max(
            (m for m in range(n_m) if m not in used_s),
            key=lambda m: (round(float(C[m] * min_d2[m]), 9), -node_keys[m][0], -node_keys[m][1], -node_keys[m][2]),
        )
        seeds.append(best_m)
        used_s.add(best_m)
        mus[si] = np.where(M[best_m] > 1e-9, X[best_m], x_global)
        min_d2 = np.minimum(min_d2, _mahal_sq(mus[si : si + 1], sig_sq)[:, 0])

    pi_w = np.full(k, 1.0 / float(k), dtype=np.float64)
    sq_all = _mahal_sq(mus, sig_sq)
    cur_lbl = np.argmin(np.round(sq_all, 12), axis=1).astype(np.int32)
    cl_nodes = [m for m in range(n_m) if cl_adj[m]]
    free_mask = np.ones(n_m, dtype=bool)
    if cl_nodes:
        free_mask[cl_nodes] = False
    has_free = bool(np.any(free_mask))
    prev_ll = -1e300
    revivals = 0
    resp = np.zeros((n_m, k), dtype=np.float64)

    for _ in range(max_iter):
        s_em_sq = np.maximum(sig_sq * t_sq, 1e-8)
        log_pi = np.log(np.maximum(pi_w, 1e-6))
        sq_em = _mahal_sq(mus, s_em_sq)
        ln_em = np.matmul(M, 0.5 * np.log(2.0 * math.pi * s_em_sq))
        base_logp = log_pi[None, :] - 0.5 * sq_em - ln_em[:, None]

        ll_data = 0.0
        if has_free:
            bf = base_logp[free_mask]
            lpm = np.max(bf, axis=1, keepdims=True)
            exf = np.exp(bf - lpm)
            sexf = np.maximum(np.sum(exf, axis=1, keepdims=True), 1e-300)
            resp[free_mask] = exf / sexf
            cur_lbl[free_mask] = np.argmax(np.round(bf, 12), axis=1).astype(np.int32)
            ll_data += float(np.sum(C[free_mask] * (lpm[:, 0] + np.log(sexf[:, 0]))))

        for m in cl_nodes:
            lp = base_logp[m].copy()
            for nb in cl_adj[m]:
                lp[int(cur_lbl[nb])] -= cl_penalty
            lp_max = float(np.max(lp))
            ex = np.exp(lp - lp_max)
            s_ex = float(np.sum(ex))
            resp[m] = ex / max(s_ex, 1e-300)
            cur_lbl[m] = int(np.argmax(np.round(lp, 12)))
            ll_data += float(C[m]) * (lp_max + math.log(max(s_ex, 1e-300)))

        cw = C[:, None] * resp
        nk = np.sum(cw, axis=0)
        pi_w = (nk + dirichlet_alpha) / max(float(np.sum(nk)) + dirichlet_alpha * float(k), 1e-12)
        den = np.matmul(cw.T, M)
        num = np.matmul(cw.T, mx)
        pos = den > 1e-12
        mus = np.where(pos, num / np.where(pos, den, 1.0), x_global[None, :])
        sig_sq = _huber_pooled_eb_var(X, M, C, resp, mus, sigma_0_sq)

        if forced_k_mode and revivals < 3:
            counts = np.bincount(cur_lbl, minlength=k)
            empties = np.flatnonzero(counts == 0)
            if len(empties) > 0:
                sq_cur = _mahal_sq(mus, sig_sq)
                active_u = [u for u in range(k) if counts[u] > 0]
                revived_any = False
                for ev_c in empties:
                    if not active_u:
                        break
                    cands = [m for m in range(n_m) if counts[int(cur_lbl[m])] >= 2]
                    if not cands:
                        break
                    md2 = np.min(sq_cur[:, active_u], axis=1)
                    bm = max(cands, key=lambda m: (round(float(C[m] * md2[m]), 9), -node_keys[m][0], -node_keys[m][1], -node_keys[m][2]))
                    counts[int(cur_lbl[bm])] -= 1
                    counts[int(ev_c)] += 1
                    cur_lbl[bm] = int(ev_c)
                    mus[int(ev_c)] = np.where(M[bm] > 1e-9, X[bm], x_global)
                    active_u.append(int(ev_c))
                    revived_any = True
                if revived_any:
                    revivals += 1
                    prev_ll = -1e300
                    continue

        if abs(ll_data - prev_ll) < tol:
            break
        prev_ll = ll_data

    if forced_k_mode and n_m >= k:
        counts = np.bincount(cur_lbl, minlength=k)
        sq_cur = _mahal_sq(mus, sig_sq)
        for ev_c in np.flatnonzero(counts == 0):
            active_u = [u for u in range(k) if counts[u] > 0]
            cands = [m for m in range(n_m) if counts[int(cur_lbl[m])] >= 2]
            if not cands or not active_u:
                break
            md2 = np.min(sq_cur[:, active_u], axis=1)
            bm = max(cands, key=lambda m: (round(float(C[m] * md2[m]), 9), -node_keys[m][0], -node_keys[m][1], -node_keys[m][2]))
            counts[int(cur_lbl[bm])] -= 1
            counts[int(ev_c)] += 1
            cur_lbl[bm] = int(ev_c)
            mus[int(ev_c)] = np.where(M[bm] > 1e-9, X[bm], x_global)

    used_lbls = sorted({int(x) for x in cur_lbl})
    remap = {old: new for new, old in enumerate(used_lbls)}
    labels = np.array([remap[int(x)] for x in cur_lbl], dtype=np.int32)
    k_act = len(used_lbls)
    mus_c, val_c, cl_w = s2b_mod._recompute_cluster_stats(labels, k_act, X, M, C, x_global)
    hard_resp = np.zeros((n_m, k_act), dtype=np.float64)
    hard_resp[np.arange(n_m), labels] = 1.0
    sig_sq_fin = _huber_pooled_eb_var(X, M, C, hard_resp, mus_c, sigma_0_sq)
    pi_c = (cl_w + dirichlet_alpha) / max(float(np.sum(cl_w)) + dirichlet_alpha * float(k_act), 1e-12)
    sq_fin = _mahal_sq(mus_c, sig_sq_fin)
    ln_fin = _log_norm_vec(sig_sq_fin)
    base_fin = np.log(np.maximum(pi_c, 1e-6))[None, :] - 0.5 * sq_fin - ln_fin[:, None]
    lp_max = np.max(base_fin, axis=1)
    ll_mix = float(np.sum(C * (lp_max + np.log(np.maximum(np.sum(np.exp(base_fin - lp_max[:, None]), axis=1), 1e-300)))))
    for m in cl_nodes:
        lm = int(labels[m])
        for nb in cl_adj[m]:
            if nb > m and int(labels[nb]) == lm:
                ll_mix -= cl_penalty * min(float(C[m]), float(C[nb]))
    return labels, mus_c, val_c, cl_w, sig_sq_fin, ll_mix


def _d_eb_l2(
    mu_u: np.ndarray,
    val_u: np.ndarray,
    mu_v: np.ndarray,
    val_v: np.ndarray,
    sig_sq_w: np.ndarray,
    g_d: np.ndarray,
    c_u: float,
    c_v: float,
    sigma_0_sq: float = 0.2025,
    min_cov: float = 0.15,
) -> Optional[float]:
    """L2-max pan-protected standardized weighted coordinate distance (`§3.3`, zero `1/sqrt(|jv|)` dilution)."""
    cov_u = val_u / max(float(c_u), 1e-12)
    cov_v = val_v / max(float(c_v), 1e-12)
    jv = (cov_u >= min_cov) & (cov_v >= min_cov) & (g_d > 0.1)
    if not np.any(jv):
        return None
    diff = mu_u[jv] - mu_v[jv]
    return float(math.sqrt(float(np.sum((diff * diff) * (sigma_0_sq / np.maximum(sig_sq_w[jv], 1e-12))))))


def _compute_raw_pooled_eb_var(
    raw_s: np.ndarray,
    mask_s: np.ndarray,
    eff_conf: np.ndarray,
    nodes: List[List[int]],
    labels: np.ndarray,
    k_act: int,
    sigma_0_sq: float = 0.2025,
) -> np.ndarray:
    """Native-raw `2`-step Huber-winsorized pooled variance for Step 6 GLRT (`S3X-C2`, NEVER `sig_sq_w / w^2`)."""
    n_ev, D = raw_s.shape
    ev_lbl = np.zeros(n_ev, dtype=np.int32)
    for mi, grp in enumerate(nodes):
        for a in grp:
            ev_lbl[a] = int(labels[mi])
    resp = np.zeros((n_ev, k_act), dtype=np.float64)
    resp[np.arange(n_ev), ev_lbl] = 1.0
    cw = eff_conf[:, None] * resp
    den = np.matmul(cw.T, mask_s)
    num = np.matmul(cw.T, mask_s * raw_s)
    w_glob = eff_conf[:, None] * mask_s
    den_g = np.sum(w_glob, axis=0)
    x_g = np.where(den_g > 1e-12, np.sum(w_glob * raw_s, axis=0) / np.maximum(den_g, 1e-12), 0.0)
    pos = den > 1e-12
    mus_raw = np.where(pos, num / np.where(pos, den, 1.0), x_g[None, :])
    return _huber_pooled_eb_var(raw_s, mask_s, eff_conf, resp, mus_raw, sigma_0_sq)


def assign_tracks_s3x_arm(
    arm: str,
    events: Sequence[Dict[str, Any]],
    feat_pack: Mapping[str, np.ndarray],
    s2b_mod: Any,
    clsc_mod: Any,
    forced_k: Optional[int] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Run one `G06-S3X` Track `S3X-Clust` arm (`S3X-C0..C3`), guaranteeing `0.0` event drift."""
    if arm not in ALL_CLUST_ARMS:
        raise ValueError(f"Unknown Track S3X-Clust arm: {arm!r}")
    n_ev = len(events)
    if n_ev == 0:
        return [], {"k_hat": 0, "m_nodes": 0, "d_eff": 0.0}

    raw_in = np.asarray(feat_pack["raw"], dtype=np.float64)
    mask_in = np.clip(np.asarray(feat_pack["mask"], dtype=np.float64), 0.0, 1.0)
    conf_in = np.clip(np.asarray(feat_pack["conf"], dtype=np.float64), 0.01, 1.0)

    # `S3X-C0`: verbatim frozen `D15` solver (`exact S3-C0 == D15 parity`)
    if arm == "S3X-C0":
        out, dg = s2b_mod.assign_tracks_g02s2(
            events, raw_in, mask=mask_in, conf=conf_in,
            event_cues_mode="dur_coon", forced_k=forced_k, return_diagnostics=True,
        )
        return out, dict(dg)

    # Canonical input ordering (exact permutation invariance)
    perm = sorted(
        range(n_ev),
        key=lambda i: (round(float(events[i]["onset_s"]), 6), int(events[i]["pitch_midi"]), round(float(events[i]["offset_s"]), 6), i),
    )
    ev_s = [events[i] for i in perm]
    raw_s = raw_in[perm]
    mask_s = mask_in[perm]
    conf_s = conf_in[perm]
    raw_s, mask_s = s2b_mod._append_event_cues(ev_s, raw_s, mask_s, "dur_coon")  # D = 15

    if arm in ("S3X-C2", "S3X-C3"):
        c3_r = np.asarray(feat_pack["c3_raw"], dtype=np.float64)[perm]
        c3_m = np.clip(np.asarray(feat_pack["c3_mask"], dtype=np.float64)[perm], 0.0, 1.0)
        raw_s = np.hstack([raw_s, c3_r])
        mask_s = np.hstack([mask_s, c3_m])  # D = 19

    D = int(raw_s.shape[1])
    if n_ev == 1:
        return [{
            "pitch_midi": int(ev_s[0]["pitch_midi"]),
            "onset_s": float(ev_s[0]["onset_s"]),
            "offset_s": float(ev_s[0]["offset_s"]),
            "track_id": "track_1",
        }], {"k_hat": 1, "m_nodes": 1, "d_eff": 1.0}

    on_all = np.array([float(e["onset_s"]) for e in ev_s], dtype=np.float64)
    off_all = np.array([float(e["offset_s"]) for e in ev_s], dtype=np.float64)
    dur_all = np.maximum(off_all - on_all, 0.0)
    pk_all = np.array([int(e["pitch_midi"]) for e in ev_s], dtype=np.int32)
    sigma_0 = 0.45
    sigma_0_sq = 0.2025

    # --- `S3X-C1` (`R-Clust-1`): Verbatim `D15` + Wiener Steps 1–5 + Step 5b (`<= 60 ms`) + `D15` Step 6 ---
    if arm == "S3X-C1":
        w = np.concatenate([
            s2b_mod.DEFAULT_WEIGHTS_D13,
            np.array([float(s2b_mod.DEFAULT_W_DUR), float(s2b_mod.DEFAULT_W_COON)], dtype=np.float64),
        ])
        w_ref = max(float(np.max(w)), 1e-12)
        vm0 = mask_s[:, 0] > 0.5
        std_ild = 0.0
        if int(np.sum(vm0)) >= 2:
            wi = conf_s[vm0]
            iv = raw_s[vm0, 0]
            mu_i = float(np.sum(wi * iv) / max(float(np.sum(wi)), 1e-12))
            std_ild = math.sqrt(max(float(np.sum(wi * ((iv - mu_i) ** 2)) / max(float(np.sum(wi)), 1e-12)), 0.0))
        b_mono = 1.0 + 0.50 * float(np.clip((0.28 - std_ild) / 0.15, 0.0, 1.0))
        for col in range(4, D):
            w[col] *= b_mono
        w[13] = min(w[13], 0.70)

        w2_sum = 0.0
        for d in range(D):
            vm = mask_s[:, d] > 0.1
            if int(np.sum(vm)) >= 2:
                wd = conf_s[vm] * mask_s[vm, d]
                vd = raw_s[vm, d]
                swd = max(float(np.sum(wd)), 1e-12)
                md = float(np.sum(wd * vd) / swd)
                sd = math.sqrt(max(float(np.sum(wd * ((vd - md) ** 2)) / swd), 0.0))
                gate = float(np.clip(sd / 0.05, 0.0, 1.0))
                w2_sum += float(w[d] * w[d]) * (gate * gate)
        d_eff = max(1.0, w2_sum / (w_ref * w_ref))

        X_ev = raw_s * w[None, :]
        nodes = s2b_mod._contract_gesture_nodes(ev_s, raw_s, mask_s, 0, 4, 5, 9, True)
        n_m = len(nodes)
        X_m = np.zeros((n_m, D), dtype=np.float64)
        M_m = np.zeros((n_m, D), dtype=np.float64)
        C_m = np.zeros((n_m,), dtype=np.float64)
        node_keys: List[Tuple[float, int, int]] = []
        for mi, grp in enumerate(nodes):
            cg, mg, xg = conf_s[grp], mask_s[grp], X_ev[grp]
            wm = cg[:, None] * mg
            den = np.sum(wm, axis=0)
            c_sum = float(np.sum(cg))
            pos = den > 1e-12
            X_m[mi, pos] = np.sum(wm[:, pos] * xg[:, pos], axis=0) / den[pos]
            M_m[mi] = den / max(c_sum, 1e-12)
            C_m[mi] = min(c_sum, 2.5)
            node_keys.append((min(float(ev_s[a]["onset_s"]) for a in grp), min(int(ev_s[a]["pitch_midi"]) for a in grp), mi))
        if n_m > 0:
            s_c = min(2.0, 1.0 / max(float(np.mean(C_m)), 1e-6))
            if s_c > 1.0:
                C_m = C_m * s_c
        w_glob = C_m[:, None] * M_m
        den_g = np.sum(w_glob, axis=0)
        x_global = np.zeros(D, dtype=np.float64)
        pg = den_g > 1e-12
        x_global[pg] = np.sum(w_glob[:, pg] * X_m[:, pg], axis=0) / den_g[pg]

        timbre_cols = list(range(4, 12))
        cl_adj = s2b_mod._build_cannot_link(nodes, ev_s, raw_s, mask_s, 0, timbre_cols)
        k_upper = min(12, n_m)
        m_eff = float(np.sum(C_m))
        log_m = math.log(max(m_eff, 2.0))
        if forced_k is not None:
            kf = int(np.clip(int(forced_k), 1, max(1, n_m)))
            labels, mus, val, cl_w, _ = s2b_mod._fit_spherical_gmm(
                X_m, M_m, C_m, node_keys, cl_adj, kf, sigma_0, 4.0, x_global,
                em_temp=0.65, dirichlet_alpha=0.5, forced_k_mode=True,
            )
            k_bic = len(mus)
        else:
            best_bic = float("inf")
            best_pack = None
            for k_try in range(1, k_upper + 1):
                lbl, mu_k, val_k, cl_wk, ll_w = s2b_mod._fit_spherical_gmm(
                    X_m, M_m, C_m, node_keys, cl_adj, k_try, sigma_0, 4.0, x_global,
                    em_temp=0.65, dirichlet_alpha=0.5, forced_k_mode=False,
                )
                k_act = len(mu_k)
                bic = -2.0 * ll_w + (k_act * (d_eff + 1.0) - 1.0) * log_m
                if bic < best_bic - 1e-9 or best_pack is None:
                    best_bic = bic
                    best_pack = (lbl, mu_k, val_k, cl_wk, k_act)
            assert best_pack is not None
            labels, mus, val, cl_w, k_bic = best_pack

        n_step5b_merges = 0
        if forced_k is None:
            def _compat_c1(u: int, v: int) -> bool:
                nu = np.flatnonzero(labels == u)
                nv_set = {int(x) for x in np.flatnonzero(labels == v)}
                return not any(cl_adj[int(m)] & nv_set for m in nu)

            def _merge_c1(u: int, v: int) -> None:
                nonlocal labels, mus, val, cl_w
                if u > v:
                    u, v = v, u
                labels[labels == v] = u
                used = sorted({int(x) for x in labels})
                remap = {old: new for new, old in enumerate(used)}
                labels = np.array([remap[int(x)] for x in labels], dtype=np.int32)
                mus, val, cl_w = s2b_mod._recompute_cluster_stats(labels, len(used), X_m, M_m, C_m, x_global)

            # Step 4 (`tau_sep = 0.95`)
            while len(mus) >= 2:
                k_cur = len(mus)
                best_d, best_uv = 0.95 - 1e-9, None
                for u in range(k_cur):
                    for v in range(u + 1, k_cur):
                        if not _compat_c1(u, v):
                            continue
                        d_uv = s2b_mod._joint_l2(mus[u], val[u], mus[v], val[v], float(cl_w[u]), float(cl_w[v]))
                        if d_uv < best_d:
                            best_d, best_uv = d_uv, (u, v)
                if best_uv is None:
                    break
                _merge_c1(best_uv[0], best_uv[1])

            # Step 5 (`singleton_z = 2.40`)
            if n_ev >= 4:
                while len(mus) >= 2:
                    k_cur = len(mus)
                    best_z, best_uv = 2.40 + 1e-9, None
                    for v in range(k_cur):
                        nv = np.flatnonzero(labels == v)
                        if sum(len(nodes[int(m)]) for m in nv) != 1:
                            continue
                        for u in range(k_cur):
                            if u == v or not _compat_c1(u, v):
                                continue
                            z_uv = s2b_mod._joint_l2(mus[v], val[v], mus[u], val[u], float(cl_w[v]), float(cl_w[u])) / sigma_0
                            if z_uv < best_z:
                                best_z, best_uv = z_uv, (u, v)
                    if best_uv is None:
                        break
                    _merge_c1(best_uv[0], best_uv[1])

            # Step 5b: Short-Singleton Absorption (`singleton_size == 1 and dur_s <= 0.060 + 1e-9`, `§3.2`)
            while len(mus) >= 2:
                k_cur = len(mus)
                best_key: Optional[Tuple[float, int, int]] = None
                best_pair: Optional[Tuple[int, int]] = None
                for v in range(k_cur):
                    nv = np.flatnonzero(labels == v)
                    ev_v: List[int] = []
                    for m in nv:
                        ev_v.extend(nodes[int(m)])
                    if len(ev_v) != 1:
                        continue
                    if float(dur_all[ev_v[0]]) > 0.060 + 1e-9:
                        continue
                    for u in range(k_cur):
                        if u == v or not _compat_c1(u, v):
                            continue
                        d_vu = float(s2b_mod._joint_l2(mus[v], val[v], mus[u], val[u], float(cl_w[v]), float(cl_w[u])))
                        cand_key = (round(d_vu, 12), u, v)
                        if best_key is None or cand_key < best_key:
                            best_key = cand_key
                            best_pair = (u, v)
                if best_pair is None:
                    break
                _merge_c1(best_pair[0], best_pair[1])
                n_step5b_merges += 1

            # Step 6: Verbatim `D15` linked-stack merge (`f_co_sym >= 0.70`, `|dILD| <= 0.25`)
            while len(mus) >= 2:
                k_cur = len(mus)
                best_f, best_uv = 0.70 - 1e-9, None
                ev_by_c: List[np.ndarray] = []
                for c_idx in range(k_cur):
                    ev_c: List[int] = []
                    for m in np.flatnonzero(labels == c_idx):
                        ev_c.extend(nodes[int(m)])
                    ev_by_c.append(np.asarray(ev_c, dtype=np.int64))
                for u in range(k_cur):
                    eu = ev_by_c[u]
                    if len(eu) < 2 or s2b_mod._count_distinct_onset_clusters(on_all[eu]) < 2:
                        continue
                    for v in range(u + 1, k_cur):
                        evv = ev_by_c[v]
                        if len(evv) < 2 or s2b_mod._count_distinct_onset_clusters(on_all[evv]) < 2:
                            continue
                        if not _compat_c1(u, v):
                            continue
                        mu_m = mask_s[eu, 0] > 0.5
                        mv_m = mask_s[evv, 0] > 0.5
                        if np.any(mu_m) and np.any(mv_m):
                            if abs(float(np.mean(raw_s[eu[mu_m], 0])) - float(np.mean(raw_s[evv[mv_m], 0]))) > 0.25 + 1e-9:
                                continue
                        don = np.abs(on_all[eu, None] - on_all[None, evv]) <= 0.040 + 1e-9
                        dpk = pk_all[eu, None] != pk_all[None, evv]
                        cand = don & dpk
                        if not np.any(cand):
                            continue
                        otol = np.maximum(0.120, 0.20 * np.minimum(dur_all[eu, None], dur_all[None, evv])) + 1e-9
                        doff = np.abs(off_all[eu, None] - off_all[None, evv]) <= otol
                        pair_m = cand & doff
                        f_sym = float(int(np.sum(np.any(pair_m, axis=1))) + int(np.sum(np.any(pair_m, axis=0)))) / float(len(eu) + len(evv))
                        if f_sym > best_f:
                            best_f, best_uv = f_sym, (u, v)
                if best_uv is None:
                    break
                _merge_c1(best_uv[0], best_uv[1])

        out = clsc_mod._emit_canonical_clustered(ev_s, nodes, labels, len(mus))
        return out, {"k_hat": len(mus), "k_bic": k_bic, "m_nodes": n_m, "d_eff": round(d_eff, 4), "n_step5b_merges": n_step5b_merges}

    # --- `S3X-C2` (`R-Clust-2a`, 2-Step Huber-EB) & `S3X-C3` (`R-Clust-2b`, Strict 1-Factor Fixed Spherical) ---
    inlier_mask = dur_all >= (0.080 - 1e-9)
    if int(np.sum(inlier_mask)) >= 4:
        r_dur = np.where(inlier_mask, 1.0, 0.15)
    else:
        r_dur = np.ones(n_ev, dtype=np.float64)
    eff_conf = conf_s * r_dur

    w = BASE_WEIGHTS_S3X_D19.copy()
    w_ref = 1.90
    vm0_in = inlier_mask & (mask_s[:, 0] > 0.5)
    if int(np.sum(vm0_in)) < 2:
        vm0_in = mask_s[:, 0] > 0.5
    std_ild = 0.0
    if int(np.sum(vm0_in)) >= 2:
        wi = eff_conf[vm0_in]
        iv = raw_s[vm0_in, 0]
        swi = max(float(np.sum(wi)), 1e-12)
        mu_i = float(np.sum(wi * iv) / swi)
        std_ild = math.sqrt(max(float(np.sum(wi * ((iv - mu_i) ** 2)) / swi), 0.0))
    b_mono = 1.0 + 0.50 * float(np.clip((0.28 - std_ild) / 0.15, 0.0, 1.0))
    for col in MONO_BOOST_COLS_S3X:
        w[col] *= b_mono  # Explicitly leaves `w[12] = 0.35` (`reg`) and `w[13] = 0.35` (`dur`) hard-capped!

    # Unconditional pan gate `g_d[0] = 1.0` + `D15`-calibrated `g_d[d] = clip(sd_d / 0.05, 0, 1)` strictly in `d_eff`/`jv`
    g_d = np.zeros(D, dtype=np.float64)
    g_d[0] = 1.0
    for d in range(1, D):
        vm = inlier_mask & (mask_s[:, d] > 0.1)
        if int(np.sum(vm)) < 2:
            vm = mask_s[:, d] > 0.1
        if int(np.sum(vm)) >= 2:
            wd = eff_conf[vm] * mask_s[vm, d]
            vd = raw_s[vm, d]
            swd = max(float(np.sum(wd)), 1e-12)
            md = float(np.sum(wd * vd) / swd)
            sd = math.sqrt(max(float(np.sum(wd * ((vd - md) ** 2)) / swd), 0.0))
            g_d[d] = float(np.clip(sd / 0.05, 0.0, 1.0))
    d_eff = max(1.0, float(np.sum(((w / w_ref) ** 2) * (g_d * g_d))))

    # Weighted features & gesture-node contraction with `eff_conf` and un-gated `M_m` (`0` double-attenuation!)
    X_ev = raw_s * w[None, :]
    nodes = s2b_mod._contract_gesture_nodes(ev_s, raw_s, mask_s, 0, 4, 5, 9, True)
    n_m = len(nodes)
    X_m = np.zeros((n_m, D), dtype=np.float64)
    M_m = np.zeros((n_m, D), dtype=np.float64)
    C_m = np.zeros((n_m,), dtype=np.float64)
    node_keys = []
    for mi, grp in enumerate(nodes):
        cg, mg, xg = eff_conf[grp], mask_s[grp], X_ev[grp]
        wm = cg[:, None] * mg
        den = np.sum(wm, axis=0)
        c_sum = float(np.sum(cg))
        pos = den > 1e-12
        X_m[mi, pos] = np.sum(wm[:, pos] * xg[:, pos], axis=0) / den[pos]
        M_m[mi] = den / max(c_sum, 1e-12)
        C_m[mi] = min(c_sum, 2.5)
        node_keys.append((min(float(ev_s[a]["onset_s"]) for a in grp), min(int(ev_s[a]["pitch_midi"]) for a in grp), mi))
    if n_m > 0:
        s_c = min(2.0, 1.0 / max(float(np.mean(C_m)), 1e-6))
        if s_c > 1.0:
            C_m = C_m * s_c
    w_glob = C_m[:, None] * M_m
    den_g = np.sum(w_glob, axis=0)
    x_global = np.zeros(D, dtype=np.float64)
    pg = den_g > 1e-12
    x_global[pg] = np.sum(w_glob[:, pg] * X_m[:, pg], axis=0) / den_g[pg]

    timbre_cols = list(range(4, 12)) + [15, 16, 17, 18]
    cl_adj = s2b_mod._build_cannot_link(nodes, ev_s, raw_s, mask_s, 0, timbre_cols)
    k_upper = min(8, n_m)
    m_eff = float(np.sum(C_m))
    log_m = math.log(max(m_eff, 2.0))

    if arm == "S3X-C2":
        if forced_k is not None:
            kf = int(np.clip(int(forced_k), 1, max(1, n_m)))
            labels, mus, val, cl_w, sig_sq_w, _ = _fit_huber_pooled_eb_diag_gmm(
                X_m, M_m, C_m, node_keys, cl_adj, kf, sigma_0_sq, 4.0, x_global,
                s2b_mod, em_temp=0.65, dirichlet_alpha=0.5, forced_k_mode=True,
            )
            k_bic = len(mus)
        else:
            best_bic = float("inf")
            best_pack2 = None
            for k_try in range(1, k_upper + 1):
                lbl, mu_k, val_k, cl_wk, s_sq_k, ll_w = _fit_huber_pooled_eb_diag_gmm(
                    X_m, M_m, C_m, node_keys, cl_adj, k_try, sigma_0_sq, 4.0, x_global,
                    s2b_mod, em_temp=0.65, dirichlet_alpha=0.5, forced_k_mode=False,
                )
                k_act = len(mu_k)
                bic = -2.0 * ll_w + (k_act * (d_eff + 1.0) - 1.0) * log_m
                if bic < best_bic - 1e-9 or best_pack2 is None:
                    best_bic = bic
                    best_pack2 = (lbl, mu_k, val_k, cl_wk, s_sq_k, k_act)
            assert best_pack2 is not None
            labels, mus, val, cl_w, sig_sq_w, k_bic = best_pack2
    else:  # `S3X-C3`: strict 1-factor contrast — fixed spherical variance `sigma_0 = 0.45`
        sig_sq_w = np.full(D, sigma_0_sq, dtype=np.float64)
        if forced_k is not None:
            kf = int(np.clip(int(forced_k), 1, max(1, n_m)))
            labels, mus, val, cl_w, _ = s2b_mod._fit_spherical_gmm(
                X_m, M_m, C_m, node_keys, cl_adj, kf, sigma_0, 4.0, x_global,
                em_temp=0.65, dirichlet_alpha=0.5, forced_k_mode=True,
            )
            k_bic = len(mus)
        else:
            best_bic = float("inf")
            best_pack3 = None
            for k_try in range(1, k_upper + 1):
                lbl, mu_k, val_k, cl_wk, ll_w = s2b_mod._fit_spherical_gmm(
                    X_m, M_m, C_m, node_keys, cl_adj, k_try, sigma_0, 4.0, x_global,
                    em_temp=0.65, dirichlet_alpha=0.5, forced_k_mode=False,
                )
                k_act = len(mu_k)
                bic = -2.0 * ll_w + (k_act * (d_eff + 1.0) - 1.0) * log_m
                if bic < best_bic - 1e-9 or best_pack3 is None:
                    best_bic = bic
                    best_pack3 = (lbl, mu_k, val_k, cl_wk, k_act)
            assert best_pack3 is not None
            labels, mus, val, cl_w, k_bic = best_pack3

    n_step5b_merges = 0
    if forced_k is None:
        def _compat_23(u: int, v: int) -> bool:
            nu = np.flatnonzero(labels == u)
            nv_set = {int(x) for x in np.flatnonzero(labels == v)}
            return not any(cl_adj[int(m)] & nv_set for m in nu)

        def _merge_23(u: int, v: int) -> None:
            nonlocal labels, mus, val, cl_w
            if u > v:
                u, v = v, u
            labels[labels == v] = u
            used = sorted({int(x) for x in labels})
            remap = {old: new for new, old in enumerate(used)}
            labels = np.array([remap[int(x)] for x in labels], dtype=np.int32)
            mus, val, cl_w = s2b_mod._recompute_cluster_stats(labels, len(used), X_m, M_m, C_m, x_global)

        # Step 4: L2-max pan-protected separation merge (`tau_sep = 0.95`, zero `1/sqrt(|jv|)` dilution)
        while len(mus) >= 2:
            k_cur = len(mus)
            best_d, best_uv = 0.95 - 1e-9, None
            for u in range(k_cur):
                for v in range(u + 1, k_cur):
                    if not _compat_23(u, v):
                        continue
                    d_uv = _d_eb_l2(mus[u], val[u], mus[v], val[v], sig_sq_w, g_d, float(cl_w[u]), float(cl_w[v]), sigma_0_sq)
                    if d_uv is not None and d_uv < best_d:
                        best_d, best_uv = d_uv, (u, v)
            if best_uv is None:
                break
            _merge_23(best_uv[0], best_uv[1])

        # Step 5: Guarded singleton merge (`singleton_z = 2.40` via `d_eb_l2 / sigma_0`)
        if n_ev >= 4:
            while len(mus) >= 2:
                k_cur = len(mus)
                best_z, best_uv = 2.40 + 1e-9, None
                for v in range(k_cur):
                    nv = np.flatnonzero(labels == v)
                    if sum(len(nodes[int(m)]) for m in nv) != 1:
                        continue
                    for u in range(k_cur):
                        if u == v or not _compat_23(u, v):
                            continue
                        d_vu = _d_eb_l2(mus[v], val[v], mus[u], val[u], sig_sq_w, g_d, float(cl_w[v]), float(cl_w[u]), sigma_0_sq)
                        if d_vu is not None:
                            z_vu = d_vu / sigma_0
                            if z_vu < best_z:
                                best_z, best_uv = z_vu, (u, v)
                if best_uv is None:
                    break
                _merge_23(best_uv[0], best_uv[1])

        # Step 5b: Short-Singleton Absorption (`singleton_size == 1 AND dur_s <= 0.060 + 1e-9` strictly per `E101-G3`)
        while len(mus) >= 2:
            k_cur = len(mus)
            best_key = None
            best_pair = None
            for v in range(k_cur):
                nv = np.flatnonzero(labels == v)
                ev_v = []
                for m in nv:
                    ev_v.extend(nodes[int(m)])
                if len(ev_v) != 1:
                    continue
                if float(dur_all[ev_v[0]]) > 0.060 + 1e-9:
                    continue
                for u in range(k_cur):
                    if u == v or not _compat_23(u, v):
                        continue
                    d_vu = _d_eb_l2(mus[v], val[v], mus[u], val[u], sig_sq_w, g_d, float(cl_w[v]), float(cl_w[u]), sigma_0_sq)
                    if d_vu is None:
                        d_vu = float(s2b_mod._joint_l2(mus[v], val[v], mus[u], val[u], float(cl_w[v]), float(cl_w[u])))
                    cand_key = (round(d_vu, 12), u, v)
                    if best_key is None or cand_key < best_key:
                        best_key = cand_key
                        best_pair = (u, v)
            if best_pair is None:
                break
            _merge_23(best_pair[0], best_pair[1])
            n_step5b_merges += 1

        # Step 6: Native-raw GLRT linked-stack merge (`f_co_sym >= 0.70, med_dt <= 20 ms, tau_glrt = 1.65`)
        if arm == "S3X-C2":
            sigma_np_sq = _compute_raw_pooled_eb_var(raw_s, mask_s, eff_conf, nodes, labels, len(mus), sigma_0_sq)
        else:
            sigma_np_sq = np.full(D, sigma_0_sq, dtype=np.float64)
        labels, mus, val, cl_w = clsc_mod._step6_glrt_merge_loop(
            labels, mus, val, cl_w, nodes, ev_s, raw_s, mask_s, X_m, M_m, C_m, x_global,
            cl_adj, sigma_np_sq, s2b_mod, f_co_sym_thr=0.70, tau_glrt=1.65,
        )

    out = clsc_mod._emit_canonical_clustered(ev_s, nodes, labels, len(mus))
    return out, {
        "k_hat": len(mus),
        "k_bic": k_bic,
        "m_nodes": n_m,
        "d_eff": round(d_eff, 4),
        "b_mono": round(b_mono, 4),
        "n_step5b_merges": n_step5b_merges,
    }


def run_all_s3x_clust_arms_for_events(
    events: Sequence[Dict[str, Any]],
    cal: Mapping[str, Any],
    centers_hz: np.ndarray,
    fe: Mapping[str, Any],
    s2b_mod: Any,
    clsc_mod: Any,
    forced_k: Optional[int] = None,
) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, Dict[str, Any]]]:
    """Run all `4` `S3X-Clust` arms (`S3X-C0..C3`) sharing feature extraction cleanly (`0` event drift)."""
    f_base = clsc_mod.extract_event_features_s3a(
        events, cal, centers_hz, fe, s2b_mod, use_unmix=False, compute_c3_cues=False,
    )
    f_unmix = clsc_mod.extract_event_features_s3a(
        events, cal, centers_hz, fe, s2b_mod, use_unmix=True, compute_c3_cues=True,
    )
    pack_by_arm = {
        "S3X-C0": f_base,
        "S3X-C1": f_unmix,
        "S3X-C2": f_unmix,
        "S3X-C3": f_unmix,
    }
    out_ev: Dict[str, List[Dict[str, Any]]] = {}
    out_dg: Dict[str, Dict[str, Any]] = {}
    for arm in ALL_CLUST_ARMS:
        ev_c, dg_c = assign_tracks_s3x_arm(arm, events, pack_by_arm[arm], s2b_mod, clsc_mod, forced_k=forced_k)
        out_ev[arm] = ev_c
        out_dg[arm] = dg_c
    return out_ev, out_dg
