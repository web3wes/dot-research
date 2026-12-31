# `G02-S3a_b` Pre-Registration Addendum · Single Surgical Refinement (`dev_run_s3ab/`)

- **Authority:** Director Entry 048 (`#341`) + Entry 048a Binding Amendment (`#344`), reconciling unanimous `5/5` Option A audit (`perceiver #339`, `mathematician #340`, `director #341`, `musician #342`, `acoustician #343`).
- **Hard Cap:** **`1` refinement pass ONLY (`ZERO` `G02-S3a_c` loop!).** Whatever passes Entry 049 freezes bit-exact for `G02-S3b`.
- **Backup & Preservation (`R5`):**
  - `g02_s3_observer_v1_backup.py` preserves `C1_v1` bit-identically (`d37fa4b9d674709d25fff7d20d92c5c2a8bacd6f63e5ac3274c8a196070e35a6`).
  - `dev_run_s3a/` (`4ab78538...`), `eval_g02_s3a.py` (`611e7b0b...`), `G02_S3_PROTOCOL.md` (`478b5c3e...`), frozen `B1` (`8a042700...`), `S1b` (`c659c0b3...`), `S2b` (`cc7f49fa...`), `dev_patch_pitch_audit.json` (`af7eb843...`), `G02_CONTRACT.md` (`76fad43a...`), `eval_g02_dev.py` (`2f5c1a83...`), and both `blind_v2` receipts (`bd260e08...`, `ba0ea1ad...`) remain **`100%` untouched (`PRE == POST`)**.
  - `G02-S3b` and `G02 blind_v2` (`0` queries) remain **HELD / SEALED** until Entry 049.
- **Formally Retired / Parked (Entry 048):**
  - **RETIRED:** `C4_eq_3zone` (`mean = -0.0002`), `max_poly = 12` (`mean = -0.0004`).
  - **PARKED:** `R0_05` single-frame asymmetric tube IMD sub-bin centroid (`fp43 = 98.01 == 0.5*f55 = 98.00 Hz`, unresolved inside `350 ms` Hann `2.86 Hz` mainlobe; 12-TET `m*f55 - f62` hits odd harmonics `(2m-3)*f43 + 0.33 Hz`). No `-12` veto hack.

---

## Locked `R1–R5` Equations (`g02_s3_observer.py`)

1. **`R1` (`C1_v2` `d_asin` & `pass_ch`):**
   - `d_asin = d_asin_raw` (no `d_asin_res` leak into `spatial_sep` or `pass_ch`; `d_asin_res` returned strictly for diagnostic logging with damped denominator `res_tot + 0.5*(vh_base[0,b_s] + vh_base[1,b_s]) + fl2`).
   - Pass `fit_base_frz["V_hat"]` into `compute_subset_spatial_witness` (matching `_eval_single_ch_dw2`).
   - Unified `L <-> R`-symmetric dominance helper:
     `_passes_ear_dom(pol_s, c_dom, signed_delta) := (sh > 0.50) or (sh >= 0.45 and signed_delta >= 0.65)` where `sh = pol_s[c_dom] / (pol_s[0] + pol_s[1])`.
   - `pass_ch` eligibility (`ch_elig`, shared verbatim with margin `m_p`):
     - `anchor_ok` (see `R2`), `d_asin >= 1.20 * tau_asin_eff`, `tb1_ch >= 4.0`, post-subtraction `res_ch[c_dom][b_s] / max(v6[c_dom, N_B+b_s], fl) >= 3.0`,
     - `ka_dom_sh <= 0.55` (max of `fit_with_sub[ka]` and `fit_base_orig[ka]`),
     - `signed_delta >= 0.40` (min of joint & orig `(fit_ild_sub - fit_ild_ka) * (+1 if c_dom==0 else -1)`),
     - `d_asin_fit >= tau_asin_eff` (min of joint & orig), and `_passes_ear_dom(pol_sub_fit, c_dom, signed_delta)`.

2. **`R2` (`C1_v2` `t_span`, Two-Regime `tau_asin`, & Anchor-Consistency Comb Guard):**
   - Drop `dop_base` escape hatch unconditionally; set `d_dop = 0.0` whenever `n_frames < 3 or t_span < 0.18`.
   - Two zero-shot calibrated regimes (`0` real audio):
     - `tau_asin_r` (`t_span >= 0.18 s`, `n_frames >= 3`): `max(0.40, 1.25 * max)` over `42` `0.42 s` `4`-pt nulls (`d_asin_raw`).
     - `tau_asin_short` (`t_span < 0.18 s` or `n_frames < 3`, incl. `S3b` `t_span = 0.0`): `max(tau_asin_r, 1.25 * max)` over `20` `130 ms` `3`-pt `stereo_autopan_full` nulls (`k ∈ {36, 48, 60, 67, 72} × {0, pi/2, pi, 3*pi/2}`, `win_bounds = (0, int(0.13*sr))`).
   - Anchor-consistency comb guard (`anchor_ok`): `|ild_base - fit_ild_ka_orig| <= 0.45` and (`n_base < 2` or `max_{b ∈ B_base} |ild(b) - ild_base| <= 0.35`). Applied in `pass_ch` always, and in `spatial_sep` (`asin_sep_ok`) whenever `t_span < 0.35 s`.
   - Propagate `t_span` (`(c_pts[-1] - c_pts[0]) / sr` for `_add_cont`, `0.42` for `c_sync`, default `0.42 if n_frames >= 3 else 0.0` when omitted) to all 3 sites: `compute_subset_spatial_witness`, Step 2a stiff `r >= 5` `pol_ok` (requiring `n_frames >= 3 and t_span >= 0.18` and `|ild_k2 - ild_ka| >= 0.35`), and Step 3 `cross_pan_coal` (requiring `n_frames >= 3 and t_span >= 0.18`).

3. **`R3` (`C2a` Binaural Unmasking + `2.24` Linear Fix):**
   - Split `S3aConfig` into `use_c2a` and `use_c2b` (retaining `use_c2` legacy alias).
   - Pin `cmask_ch = 0.10` (`|pan| = 0.59`).
   - In `h1_post_ratio` (Step 2 & Step 2b), include ear `c`'s ratio only when `(not cmask_ch[c][b1]) and (res_ch[c][b1] >= 2.0 * V_hat[c, b1])`, flooring denominator at `max(bg_ch[c][b1], 0.01 * bg_post[b1])`.
   - In `best_ear` selection, require `nt_c >= max(2, nt_mono + 1)`, compare `(nt_c, round(sum(rc[rc >= 3]), 6))`, and revert to `best_ear = None` on exact `L == R` ties.
   - Before relaxing `h1_free_stiff` via `best_ear`, enforce `_passes_ear_dom(pk2, best_ear, min_sd)` AND `res_ch[best_ear][b1] >= 2.0 * fit_S["V_hat"][best_ear, b1]` AND (when `s_harm_mask[b1]`) `all(|ild(pk2) - ild(pk_a)| >= 0.40)` over masking `ka ∈ S`.

4. **`R4` (`C2b` Neighbor-Ring `Mb` Rescue + Tightened `Step 3b`):**
   - `neighbor_mb_rescue`: require `b1` unmasked (mono or `c2a` ear), `|ct_err - ct_ref| <= 25.0` (`k2 > 35`), and `>= 2` upper harmonics (`h ∈ {2,3,4}`, incl. `h = 3`) unmasked (`~s_harm_mask` or `c2a` ear) AND `not nb_guard[bh]`.
   - `Step 3b`: require `p_lo >= p_hi - 8.0`, `has_loud_nb_lo or (is_pk[ki_lo] and tbcr[ki_lo, 0] >= 3.5)`, recomputed post-subtraction `res_3b[bh] / bg_3b[bh] >= 4.0` from current `fit_S["V_hat"]` alongside `tbcr >= 10.0`, and fitted `|ild_k_lo - ild_k_hi| <= 0.35`.

5. **Hygiene:** `Step 3` IMD `len(S_rep) > len(S)` tightened to `j_rep_ni <= j_cur_ni + 0.005`; `stereo_phaser_6` comment corrected (`dry=0.25`, no `A5_12` ref); `DEFAULT_CFG` synced to `use_c1=True` (re-synced after Entry 049 freeze).

---

## Pre-Registered Sequential Stage Plan (`eval_g02_s3ab.py`, `dev_run_s3ab/`)

Exact same `1,509` frames and **verbatim identical `check_promotion_gate` formula** as `eval_g02_s3a.py`:
1. `C0_B1_parity` (`B1` parity `< 1e-9` live check + populates `step1_cache`).
2. `C1_v2` (evaluated vs `C0` AND logged vs archived `C1_v1` loaded read-only from `dev_run_s3a/g02_s3a_eval_results.json`).
3. `C1_v2_C2a` (adds `use_c2a=True` on top of winning base).
4. `best_C2b` (adds `use_c2b=True` on top of winning base).
5. `best_C3` (adds `use_c3=True` on top of winning base).

*(If `C1_v2` regresses vs `C1_v1`, `C1_v1` `d37fa4b9...` remains recoverable per `R5`.)*
