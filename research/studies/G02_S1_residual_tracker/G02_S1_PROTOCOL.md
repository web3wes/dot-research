# `G02-S1` Study Protocol (Entry 041 Amended) · 6-Channel Bloch Active-Bed Residual Innovation & Joint Multi-Frame `H_k(t)` Offset Decoding (`F2 + F4`, `S3a` Frozen Bit-Identical)

- **Date:** `2026-12-16 23:05 UTC` (Amended with all Entry 041 pre-code audit catches `#277–#281`)
- **Authority:** Director Entry 039 (`#260`), `G02_CONTRACT.md` (`76fad43a...`), Entry 040/040a (`#263, #271`), `G02_PHASE0B_REPORT.md` (`dd86b018...`, baseline `f853dcbc...`), **Director Entry 041 Conditional `GO` (`#279`)**, and specialist pre-code audits (`@musician #277`, `@perceiver #278`, `@mathematician #280`, `@acoustician #281`).
- **Strict 1-Factor Boundary (`S3a` & `assign_tracks_s3b` Frozen Bit-Identical!):**
  - `studies/G02_S1_residual_tracker/g02_s1_observer.py` imports `MultiResParsevalBankS3`, `calibrate_s3_zero_shot`, `infer_frame_s3a`, `assign_tracks_s3b`, `track_notes_s3b`, and scoring helpers directly from untouched `B1` (`studies/G01_S3_unified_tracker/g01_s3_observer.py`, `8a042700062e63e61b81de1c33f5fee3c8f14609796986022ca2a3090b27ca7f`) — **asserting its SHA-256 at import time!**
  - **ZERO edits to `S3a` (`max_abs_diff == 0.000e+00` by construction!).**
  - **ZERO edits to `assign_tracks_s3b` (`F1` persistent polyphonic clustering is strictly parked for `G02-S2`!).**
  - **ZERO real audio enrolled (`0` reads of `AB-Lab` or `general_separator_bank`); `0` `blind_v2` queries.**
  - **Custody Audit Hook (`#279` #7):** `sys.addaudithook` blocks `custodian_private`, `external_eval`, `build_external_eval`, `general_separator_bank`, `pairing.json`, `composition.json`, and `waves.npz`.
  - **Single Active Factor Changed:** Replaces ONLY `track_notes_s3b`'s global-flux onset gate + raw-band scalar offset decay with **`track_notes_g02s1`** (matched-resolution 6-channel Bloch active-bed-subtracted residual innovation + joint multi-frame nonnegative `H_k(t)` causal ON/OFF decoding).

---

## 1. Exact Mathematical Formulation (`track_notes_g02s1`, Exact Degree-0 Homogeneity for `0.5× / 2.0×`!)

### A. Exact Power-Convention & Matched-Resolution Bloch-6 Temporal Front-End (`#281` #1, #4; `#280` #2, #3)
At `hop_s = 0.020 s` (zero extra FFTs beyond `bank._frame_stft_batch`), compute using exact `_bloch6_from_z` (`g01_s3_observer.py#L157`):
- `V6_tot(T, 6, N_B)`: matched-resolution `sub` (`<75 Hz`), `low` (`75–260 Hz`), `mid` (`260–950 Hz`), `short` (`>=950 Hz`, `46 ms`) projected via `Mh[rname]`. **Identical resolution and scaling to `bank.extract()["V_mr"][:, :, :N_B]`!** (`V6_tot[:,0] + V6_tot[:,1] = (PL + PR) @ Mh.T = 2 * P_tot`.)
- `V6_bg(T, 6, N_B)`: matched-resolution background ring projected via `Mb[rname]` (identical scaling to `V_mr[:, :, N_B:]`).
- `V6_ema(T, 6, N_B)`: causal EMA-smoothed Bloch-6 tensor (`lam = 0.72`, `τ ≈ 61 ms`, matching `DoP` EMA) — eliminates single-frame Jensen's-inequality `M/S` random-phase leak (`+32%..+64%`, `#280` #2, `#279` #3) on diffuse frames!
- **Why `V6_fast` (`Mh_fast`) is NOT subtracted below `950 Hz` (`#281` #1):** `Mh_fast` has `hw = max(df_s*1.15, 0.022*fc) = 13.48 Hz` up to `612.6 Hz`, causing up to `+59 dB` unsubtracted skirt bleed against `A_k` below `950 Hz`. Subtraction and KL-MM run strictly on **matched-resolution `V6_tot`** (which is already `46 ms` `"short"` for `f_b >= 950 Hz` and `140 ms` `"mid"` for `260–950 Hz`!).
- Retain `P_tot = 0.5 * (V6_tot[:,0] + V6_tot[:,1])`, `P_bg = 0.5 * (V6_bg[:,0] + V6_bg[:,1])`, crisp `46 ms` `P_fast = 0.5 * (PL_s + PR_s) @ Mh_fast.T` (for `CDOD`, `sf_tot`, onset snapping, and damper-clack reference), `cd_norm`, `cd_glob`, `dop`, `env_hist_300ms`, `env_hist_500ms`, `sf_tot`, `frame_db`, and homogeneous degree-`+2` floor `floor_hom = 1e-6 * max_t mean_b P_fast[t, b]`.
- **Cross-Harmonic Bloch-Vector Dispersion `disp_k(t)` (`#281` #3, LTI Hall cure):** Because a deterministic Hall IR is LTI, temporal `DoP` can stay `0.71–0.90` on discrete harmonics while `H_L(h f_0)/H_R(h f_0)` scrambles phase across harmonic order `h`. Compute exact degree-`0` dispersion from `V6_ema`:
  $$\mathrm{disp}_k(t) = 1 - \frac{\big\|\sum_{b \in \mathcal{B}_k} (s_x, s_y, s_z)_b\big\|}{\max\!\big(\sum_{b \in \mathcal{B}_k} I_b,\; \epsilon_{\mathrm{hom}}\big)}, \quad I_b = V_0 + V_1,\; s_z = V_0 - V_1,\; s_x = V_2 - V_3,\; s_y = V_4 - V_5.$$

### B. State-Conditioned Active-Bed Model, Corrected `V_rev` & Slew-Rate-Limited Prediction (`#277–#281`)
- **Corrected Diffuse Reverb Pool `V_rev(t, b)` (`#277` #1, `#279` #2, `#281` #2):**
  - `alpha_rev = 0.89` (`RT60 ≈ 2.37 s` in power at `20 ms` hop, fixing `6.00 s` `0.955` overshoot!), `beta_rev = 0.08` (DC gain `0.08 / 0.11 = 0.727 <= 1.0`, fixing `3.556×` overshoot!).
  - Driven by `diff_in = max(1.0 - dop[t], 0.0) * P_tot[t]` (`P_tot = 0.5*(PL+PR)`, matching `u_diff = (1, 1, 1, 1, 1, 1)` so `E[V6_tot[c]] = V_rev`!).
  - **Clamped on EVERY frame (including decaying rests! `#281` #2):** `V_rev = np.minimum(alpha_rev * V_rev + beta_rev * diff_in, 0.85 * P_tot[t])`.
- **EQ-Included Matched-Res Spectral Template (`#277` #1, `#278`, `#279` #1, `#281` #1):**
  - At admission from `fit_loc` (exact key **`fit_loc["g_2b"]`**!), compute `raw_2b = fit_loc["g_2b"] * (A_k[k] @ fit_loc["a_by_k"][k])`.
  - Normalize over `B_k = key_h6[k]` (`s_w = sum(raw_2b[B_k])`, matching KL-MM domain `#281` #1): `w_k_h = raw_2b[:N_B] / s_w` (retains full `h=1..12` + stiff peaks for subtraction), `w_k_bg = raw_2b[N_B:] / s_w` (for faithful `(6, 2*N_B)` background-ring subtraction!).
  - Unit Bloch-6 polarization `p_k` normalized to `p_k[0] + p_k[1] = 1.0` (matching `P_POL_42` directly!).
  - Activity `H_k(t) >= 0` in `PL + PR` power units, plus onset/peak `H_k_max`.
- **Power-Unit Slew-Rate-Limited Prediction (`#277` #2, `#278`, `#279` #4, `#280` #1, `#281` #6):**
  - Estimate deconvolved `H_k^inst(t)` via a quick 3-iteration KL-MM preview on `V6_tot[t]` over active notes.
  - Let `cd_k(t) = mean_{b in B_k} cd_norm[t, b]`.
  - If `cd_k(t) < 0.22` (smooth swell / chorus / `5 Hz` tremolo recovery — no phase reset): allow `H_k^pred(t) = min(H_k^inst(t), cap_peak, 4.0 * max(H_k(t-1), 0.01 * H_k_max))` (`+6.0 dB / 20 ms` in power, handling both unipolar `72%` tremolo `+3.62 dB/20 ms` AND bipolar `+5.40 dB/20 ms`!), where `cap_peak = 1.60 * H_k_max` during early slow-attack swell (`t - onset_f <= 8`) and `1.05 * H_k_max` once established (`t - onset_f > 8`, `#278`, `#280` #1).
  - If `cd_k(t) >= 0.22` (phase-reset attack): freeze `H_k^pred(t) = min(H_k(t-1), H_k^inst(t))`.
- **Fast Chorus-Safe `p_k` Prediction (`#281` #5):**
  - When `cd_k(t) < 0.22` AND `k`'s `L+R` band power is steady (`0.75 <= P_k / P_k_prev <= 1.35`) AND `k` dominates `>= 50%` of `B_k`, track `p_k_pred = 0.35 * p_k(t-1) + 0.65 * p_obs_k` (eliminates `90 ms` chorus EMA lag `rho = 1.5–2.3`!). Otherwise freeze `p_k_pred = p_k(t-1)`.

### C. Per-Channel `max_c` Band-Local Normalized Bloch-6 Residual Innovation (`F2` Cure, `#278` #1, `#279–#281`)
- For each band `b`, select `V_obs[:, b] = V6_ema[t, :, b]` when `dop[t, b] < 0.85` (diffuse regime `#281` #3, `#280` #2) else `V6_tot[t, :, b]`.
- $\hat{V}_{\mathrm{act}, h}(c, b) = \sum_{k \in \mathcal{A}(t)} H_k^{\mathrm{pred}}\, p_{k, \mathrm{pred}, c}\, w_{k, h, b}$, $\hat{V}_{\mathrm{pool}}(c, b) = \hat{V}_{\mathrm{act}, h}(c, b) + V_{\mathrm{rev}}(t, b)$.
- $\Delta V^+(c, b) = \max(V_{\mathrm{obs}}(c, b) - \hat{V}_{\mathrm{pool}}(c, b), 0)$, $\Delta P_{\mathrm{tot}}^+(b) = \max((V_{\mathrm{obs},0}+V_{\mathrm{obs},1}) - (\hat{V}_{\mathrm{pool},0}+\hat{V}_{\mathrm{pool},1}), 0)$.
- **Per-Channel `max_c` Ratio (`#278` #1 — `50×` stronger binaural unmasking! + `#281` #5 chorus floor):**
  Evaluate on BOTH `B = B_k` and exclusive unoccupied `B = B_k \ B_act` (when non-empty):
  $$\rho_{k, c}^{(B)}(t) = \frac{\sum_{b \in B} \Delta V^+(c, b)}{\sum_{b \in B} \hat{V}_{\mathrm{pool}}(c, b) + \gamma_c P_{\mathrm{act}, B} + 2 |B| \epsilon_{\mathrm{hom}}}, \quad \gamma_c = \begin{cases} 0.02 & c \in \{L, R\} \\ 0.10 & c \in \{M, S, Q_+, Q_-\} \end{cases}$$
  $$\rho_k(t) = \max\!\big(\max_c \rho_{k, c}^{(B_k)},\; \max_c \rho_{k, c}^{(B_k \setminus B_{\mathrm{act}})}\big).$$
- **Gates on Candidate Inactive `k`:**
  - Homogeneous residual level: `sum_{b in B_k} (dV^+[0,b] + dV^+[1,b]) >= 0.004 * p_mix_peak` (`-24 dB`) and `h=1` residual `TBCR >= 6.0 dB` (over floored `0.20 * V6_bg`).
  - Diffuse bands (`dop_k < 0.85`): require `sum_{b in B_k} dP_tot^+[b] > 0`, `2` consecutive frames of `rho_k >= tau_rho`, and `dop_k(t) >= dop_k(t-1) - 0.02` (or `disp_k` non-increasing).
  - If `h1_band[k]` lies inside any active note's `bmask_guard[ka]`, require elevated `rho_k >= tau_rho_guard` AND (`cd_h1 >= 0.22` OR `cos_dist(p_res_k, p_ka) >= 0.25`).
  - Per-key refractory `>= 3` hops (`60 ms`, `#279` #7).
- **Faithful `(6, 2*N_B)` Residual-Conditioned `S3a` Pass & Post-Filter (`#277` #3, `#279` #5, `#280` #5, `#281` #4):**
  - Subtract `v_act_2b` + `V_rev` from BOTH `:N_B` and `N_B:` with soft background floor `v6_res_bg >= 0.20 * v6_mix[:, N_B:]`.
  - Skip unless `max(v6_res[:, :N_B]) >= 1e-3 * max(v6_mix[:, :N_B])` (`-30 dB` full-mix gate!).
  - Recompute `p_raw_res_db` & `tbcr_res_db` directly from `v6_res` (`tot_h = v6_res[0,:N_B]+v6_res[1,:N_B]`, `tot_b = v6_res[0,N_B:]+v6_res[1,N_B:]`).
  - Post-filter `S_res` strictly against **`A(t) ∪ S_solved`**: admit ONLY `k_r in res_cand` with `k_r not in A(t)`, anchored `max_{h=0..3} p_raw_res_db[k_r, h] >= p_mix_frame_max - 28.0`, rejecting `r=2,3,4` multiples & stiff-guard ghosts of `A(t) ∪ S_solved` (unless `cd >= 0.22` or `cos_dist(p_res, p_par) >= 0.25`) AND rejecting fifth-IMD ghosts of `A(t)` (`R0_05`!).
- **Band-Local Restrike & Wallach Precedence-Effect Slapback Echo Veto (Active AND Inactive! `#278` #2, `#280` #4, `#281` #6):**
  - Remove global `sf_tot[t] < 0.22` blocker (`S3b#L2171`); trigger restrike strictly from band-local `cd_hi_now >= 0.35` (`>= 3×` baseline) + `j16_db >= 0.40` (with `dt >= 120 ms`).
  - Maintain `last_tap[k] = (t_tap_s, peak_tot, hi_ratio, pol6, orig_lr)` updated on every accepted onset, restrike, AND vetoed ping-pong echo tap. For `dt <= 0.60 s`:
    - **Same-pan (`cos_dist < 0.45`):** veto when `post_tot <= 0.80 * peak_tot` AND `cd_k < 0.25` AND `hi_ratio_post <= 0.95 * hi_ratio_prev` (vetoes `M5_01`, passes `M5_03/04`!).
    - **Opposite-pan (`cos_dist >= 0.45`):** veto when `post_tot <= 0.70 * peak_tot` AND `hi_ratio_post <= 1.15 * hi_ratio_prev` AND prior direct channel dropped (`c_orig_post <= 0.50 * c_orig_peak`) AND spectral similarity `cos_dist(w_inc, w_prev) <= 0.22` (vetoes `M5_02` 1st & 2nd ping-pong taps while passing brighter/equal-level/distinct-timbre opposite-pan crossings!).

### D. Joint Multi-Frame Nonnegative `H_k(t)` KL-MM Deconvolution & Slope-Aware Offset Decoding (`F4` Cure, `#277` #4, `#279` #6–#7, `#280` #4, `#281` #1, #3)
- On every `20 ms` frame `t` (`|A(t)| >= 1`), over $\mathcal{U} = \bigcup_{k \in \mathcal{A}(t)} \mathcal{B}_k$ on matched-res `V6_tot[t, :, U]`:
  - Initialize **`H_k^{(0)} = max(H_k(t-1), 0.015 * H_k_max, floor_hom)`** (positive, degree-`+2` homogeneous, zero absorbing-zero lockup!).
  - Run up to **`12` vectorized KL-MM iterations** (early-stop `< 1e-3`).
  - Update `p_k(t)` (EMA `0.80`, or `0.35` when steady `cd_k < 0.22`) only when `k`'s explained share over `B_k` is `>= 0.50`.
  - Update `H_k_max = max(H_k_max, H_k(t))` only during attack/smooth swell (`t - onset_f <= 8` or `cd_k < 0.18`).
  - Also track crisp `>= 950 Hz` `"short"` `H_k_fast(t)` over unmasked `key_h10[k]` bands (`f_b >= 950 Hz`, zero `< 950 Hz` bleed!).
- **Slope-Aware Offset Decision (`t >= onset_f + 2`):**
  - `h_rel_db = 10 * log10((H_k(t) + floor_hom) / (H_k_max + floor_hom))`; detect active periodic `3–9 Hz` AM (`is_am_periodic`: `>= 1` dip `<= -5 dB` followed by rebound `>= +3 dB` within `400 ms`).
  - **(a) Damper-clack / crisp step collapse:** `h_rel_db(t) - h_rel_db(t-2) <= -8.0 dB` AND `h_rel_db(t) <= -10.0 dB` (and not `is_am_periodic` unless `h_rel_db <= -16.0`), OR (for bright notes with unmasked `>= 950 Hz` share `>= 5%`) `h_fast_drop_40ms <= -10.0 dB` AND `h_rel_db(t) - h_rel_db(t-2) <= -2.5 dB` AND `h_rel_db <= -6.0 dB`.
  - **(b) Steep-slope early close:** `(not is_am_periodic)` AND `h_rel_db <= -15.0 dB` AND `h_rel_db(t) - h_rel_db(t-3) <= -6.0 dB` for `2` consecutive frames.
  - **(c) Standard slow-decay close:** `h_rel_db <= -19.0 dB` for `2` consecutive frames (`3` if `is_am_periodic`!), OR `frame_db[t] < -42.0 dB` for `2` frames.
  - **(d) Reverb-tail collapse (incl. LTI Hall `#281` #3):** (`h_rel_db <= -9.5` AND `dop_on >= 0.72` AND `dop_now <= 0.65 * dop_on` AND `r_coh_db <= -9.5`) OR (`h_rel_db <= -11.0` AND monotonic `200 ms` slope `<= -3.0 dB` [`-15 dB/s`] AND `disp_now >= disp_on + 0.18` for `2` frames).
  - **(e) Free-band TBCR collapse:** `tb_now < 2.0 dB` for `4` frames on `B_k \ B_act` (only when `B_k \ B_act` is non-empty).

---

## 2. Pre-Registered `G02-S1` Verification & Stopping Plan

1. **Mandatory `24/24` `--selftest` (`0` real audio touched):** `20/20` `B1` invariants (delegated) + `#21` 3-track binaural `-12 dB` residual unmasking, `#22` 2-track modulating chorused bed `0` FP + `72%` `5 Hz` tremolo `1/1` (both unipolar & bipolar!), `#23` short note releasing under louder pad + chord re-voicing `Off50 = 1.0` + non-octave quiet hold survival, `#24` ping-pong `L->R` slapback veto (`1/1`) vs fresh restrike (`3/3`) + exact `0.5×/2.0×` scale invariance.
2. **Single Audited `dev` Run (`studies/G02_S1_residual_tracker/dev_run_s1/`) via `@custodian` (`<= 25 min` CPU wall budget):**
   - `G02 dev` (`tier_a_dev [36]` + `tier_b_dev [6]`) via `eval_g02_dev.py` (`0` `blind_v2` queries!).
   - `G01 dev` non-regression shield (`A3, A4, A5, Tier B gt_01/02/06/11`, verifying `S3a` bit-exact `0.000e+00` against `dev_run_s3b/g01_s3_scores.npz`!).
3. **Gates vs `B1` Baseline (`G02_PHASE0B_REPORT.md`):**
   - `M1` `M50`: `0.476 -> >= 0.68` (`+0.20+`), `M1_08_ctrl` `0` FP.
   - `M2` `Off50`: `0.401 -> >= 0.65` (`+0.25+`), `M2_01 Off50` `0.000 -> >= 0.60`.
   - `Tier B-G02 dev`: `M50` `0.2691 -> >= 0.37` (`+0.10+`), `g2d_02 cap` `0.40 -> >= 0.70`, `Off50` `0.1397 -> >= 0.29` (`+0.15+`).
   - `R0_06` tremolo `4 -> 1`, `R0_03/04` Plate/Hall rest `0` FP, `R0_05 >= 0.80` (non-regression under frozen `S3a`, `#280` #4), `R0_01==R0_02` exact identical events, `M5_01/02 = 1.0`, `G01 dev` non-regression (`Tier B >= 0.413`, `A5 >= 0.95`, `A4 >= 0.72`).
   - Hard cap: max `1` surgical refinement (`G02-S1b`) before `G02-S1` closure & advancing to `G02-S2` (`F1` persistent polyphonic track clustering)!
