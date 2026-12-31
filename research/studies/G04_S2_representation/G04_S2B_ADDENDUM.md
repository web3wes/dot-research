# `G04_S2B_ADDENDUM.md` · Single Capped Adjustment (`G04-S2b`, `dev` ONLY)

- **Status:** **FROZEN PRE-RUN ADDENDUM** *(Immutable once written; `1`-adjustment anti-loop cap — **ZERO `S2c` loop**; follows Entry 066 `#504` + Addendum B `#506`.)*
- **Parent Protocol (Frozen, Untouched):** `studies/G04_S2_representation/G04_S2_PROTOCOL.md` (`v1.1`, `35,351 B`, `216` lines, SHA-256 `75b7e99340d70023a79ada8e123ac5f2946a6841c8faca389b6b86c8e51fb17c`).
- **Parent `G04-S2a` Report (Immutable, Untouched):** `studies/G04_S2_representation/G04_S2A_REPORT.md` (`45,021 B`, `277` lines, SHA-256 `2b4dbebca192fafb98833831fd315cddc7c280bcb0f68a8a94005394ee937143`).
- **Authorization:** Director Entry 066 (`DIRECTOR_LOG.md`, board `#504`, `2026-12-17 21:53:59Z`, unanimous `6/6` consensus: `AUTO-GO G04-S2b`, **no separate pre-run ratification gate**), plus Entry 066 Addendum B (`#506`, `2026-12-17 21:59:31Z`, authorizing `T1.1` and `T1.5` strictly `dev`-only).
- **Outputs:** Strictly inside `studies/G04_S2_representation/dev_run_s2b/` (never overwriting `dev_run_s2a/`). Strictly **`dev` ONLY** (`0` `blind_v4` queries opened, `0` retired blind splits touched, `0` real-audio enrollment, `0` `general_separator_bank` reads). Sole official branch champion remains frozen **`B2`** (`g02_s3b_observer.py` `552908cc...`, explicit `WINNER_S3B_CFG`).
- **Fixed Thresholds & Scope Boundaries (Entry 066 `#504 §5`):**
  - `g02_tb_nonreg = 0.4475` **FIXED** (`eval_g04_s1.py:L563`).
  - `G03 all_12 > 0.4686` (binding Phase B entry) / `> 0.4752` (non-blocking `+D` song-level parity milestone) **FIXED**.
  - `R4_async` post-`use_a` **strictly deferred to `G04-S3`** (never mixed into `G04-S2b`).
  - **Retired:** `s2a_3_corrob` (structural `maj7` harmonic-lattice collision on `M7_08` `D4`: `h2=74` masked by `G3 h3`, `h4=86` masked by `G3 h6` & `Bb3 h5`, `n_unm_h=1 < 2`) and `s2a_2_free` (`G02 TB -0.0075 > 0.002`).
  - **Parked:** Native-`sr` mono parabolic inharmonicity probe (`0.6049 < 0.75` on real-patch mixes).

---

## 1. Entry 066 Official `G04-S2a` Certification & Consolidated Non-Blocking Errata

- **Official Verdict:** **`PARTIAL / MEASURED` on `dev`** (`CUSTODY CLEAR`, `#498`: `82/82` `blind_v4` `OK`, `0/272` leak hits, `39/39 PRE == POST`, `8/8` parity `0.0`, `F1_INV = 0.0`, recursive `NF = 0/0/0`). Cryptographic proof verified `eval_g04_s2.py` `L1515` `s['ari'] -> s['ari_snd']` (`+4 B`, print-only) reproduces exact Phase A SHA-256 `68dcda3cbd6ad8d126dee063fdd6ca7a576667f694622d2bf76dc125287b9f09`.
- **Official `17/17` `G04-S2a` Prediction Tally (`0` pending, strict-falsifier rubric):** **`6 HIT`** (`C-S2-P1, C-S2-P2, P-S2a-P1*, M-S2a-P1, D-S2a-P1, D-S2a-P3*`) / **`6 PARTIAL`** (`A-S2a-P1, A-S2a-P3, P-S2a-P3, M-S2a-P3*, Math-S2a-P1*, Math-S2a-P3`) / **`5 FALSIFIED`** (`A-S2a-P2, P-S2a-P2, M-S2a-P2, Math-S2a-P2, D-S2a-P2`). *(Sensitivity: `7H/5P/5F` if `M-S2a-P3 = HIT*`; `5H/5P/7F` under literal programmatic `all(gates)` flipping `Math-S2a-P1` & `D-S2a-P3` to `FALSIFIED`; `6H/4P/7F` if also `M-S2a-P3 = HIT*`.)*
- **Consolidated Non-Blocking Errata for Immutable `G04_S2A_REPORT.md` (`2b4dbebc...` — `0` material numerical errors):**
  1. `DRIVE_MANIFEST.json` advanced during the active Tier 3 backup to `30` completed `tier3_ab_lab/` shards (`45` total archives, `0` sensitive keys; `research_iterations.tar` `1,972 == 1,972`, `87` sensitive files excluded).
  2. `§5.1` (`L181`): collapse is **joint atom `0 + 1`** (`1/zeta(6)=0.98295` atom `0`, `1/sum h^-3 = 0.83199` atom `1`), with `alpha_m` placing `75.0–99.4%` on atoms `0+1` (`#500/#501`), plus **atom-`3` odd/even fission** on sawtooths (`#502`, `0.473` on atom `3`). Furthermore, on `M7_08`, `M6_07`, and `M6_08`, true fundamentals `k` themselves were dropped below `tau_h * h_pk` (`0/10, 0/2, 0/5` `snd` TPs vs `9/10, 2/2, 4/5` `oct` TPs), so top-down `delta_oct` could not fire (`#499`). Dropping atom `0` alone is insufficient.
  3. `§1.1 L17 / §9 L274`: `s2a_1_skirt` drops `G02_TB` additively on **both** chassis (`p0: 0.4525 -> 0.4478 [-0.0047]`, `c12: 0.4515 -> 0.4464 [-0.0051]`, interaction `-0.0004`), proving a representation effect rather than an `R2a` chassis interaction (`#499/#500/#501/#502`). Note `s2a_1_skirt` expanded `off in (0, 12, 19)` at **both** `L889` (Step 2) and `L1070` (Step 2b subset loop).
  4. `§4.2 L130`: *"Only `g4d_07` changed"* under `s2c_2_se_ild` holds for per-item `snd_f1/raw_f1/snd_dbl_f1`; aggregate `G03_TB` `oct_f1` shifted `0.7205 -> 0.7204` (`3trk 0.7075 -> 0.7073`, `oct_r 0.6793 -> 0.6790`, `oct_p 0.7509 -> 0.7508`, `raw_auroc/snd_prauc/snd_dbl_prauc -1e-4`) and `G02_TB raw_prauc` shifted `0.4043 -> 0.4042` (`#502 E1`).
  5. `§5.1 L181`: `98.3%` is exact for analytic `h^-6`; actual `B_base` `h1+-2`-band mass drops with pitch (`k=36: 0.976, 48: 0.914, 60: 0.719, 72: 0.716, 84: 0.606`) from Hann-kernel/band-spacing spread (`#502 E2`).
  6. `§3 L85 / §5.2 L182`: `tau=0.35` uniquely minimized `fp` at `11` (above `0.18/0.25`); lexicographic tie-break then picked `(lam=0.5, delta_oct=2.0)` among tied `(lam, 0.35, delta_oct)` grid points (`#502 E3`).
  7. `§6.1 L196–197`: `s2_0__p0/c12` read `41/41` only because `eval_g04_s2.py:L1428, 1430, 1439` relax `m7_08_oct_ok <= 1` for `is_ref` and `sweep_ok <= 6` / `m7_06 >= 3` for `not is_core` (`#500`).
  8. `§4.1 L102–104`: `s2b_3_m6` / `s2b_3_oct_gate` topped `AUROC` across **all `4`** Tier B suites (`G04 0.8622, G03 0.8328, G02 0.9042, G01 0.9057`) at `n_pruned_tot == 0` strictly because Pass-2 weak-`h1` rescue stopped clamping `tb1 < 3.5` keys to a flat `-2.0` tie (`L1486`, `#500/#501`).
  9. `§4.4 L174`: real-patch inharmonicity probe (`0.6049`) evaluated mono mixes (`0.5*(L+R)`) excluding only `kp % 12` overlaps (`neg_rmse_med = 6.107 ct > 3.75 ct`, `auroc_rmse_ct = 0.2806` inverted); properly parked with that polyphonic-mono caveat (`#502 E5`).
  10. `§8 L247`: `tight_pan` was omitted from Phase A `g04_tb_slices` (`+0.00035` derived from `g4d_07 +0.0007 / 2`); Phase B `short_lt_40ms_detail` omitted `short_lt_40ms_tuples` (`L202`); `R0` `"12/12"` = `3` suites × `4` arms (`n=2` pairs each).

---

## 2. Mandatory Pre-Coding `G02_TB` `6`-Mix Trace (`s2_0` vs `s2a_1_skirt` on `s1b_core_12`)

Read-only `12`-worker trace (`python -I -B`, CPU-only, `1`-thread BLAS, explicit `WINNER_S3B_CFG` + `s1b_core_12`, `139.2 s` total wall):

| Mix (`G02_TB`) | `none` `n_ev` (`s`) | `skirt` `n_ev` (`s`) | `only_none` | `only_skirt` | Sample added/dropped events (`pitch, on_s, off_s`) |
|---|---:|---:|---:|---:|---|
| `g2d_01` | `124` (`34.36`) | `126` (`35.55`) | `2` | `4` | Adds `(39, 13.27, 13.35)`, `(41, 1.981, 2.11)`; sub-ms shifts on `37, 68` |
| `g2d_02` | `92` (`68.43`) | `92` (`68.65`) | `0` | `0` | Bit-identical |
| `g2d_03` | `156` (`78.65`) | `159` (`81.98`) | `8` | `11` | Adds `(41, 12.83, 12.91)`, `(42, 5.2967, 5.39)`, `(56, 12.83, 12.95)`; shifts `55, 68` |
| `g2d_04` | `139` (`90.28`) | `139` (`91.23`) | `8` | `8` | Shifts `29` (`2.03 -> 1.8786`), drops `53, 62`, adds `31, 35, 37` |
| `g2d_05` | `125` (`96.14`) | `124` (`98.37`) | `3` | `2` | Drops `(82, 13.11, 13.43)`; tiny shifts on `34, 58` |
| `g2d_06` | `127` (`93.58`) | `125` (`94.74`) | `3` | `1` | Drops `(86, 0.87, 1.01)`, `(99, 4.5636, 4.65)`; tiny shift on `21` |

*Interpretation:* The `-0.0047/-0.0051` `G02_TB` drop is concentrated in `g2d_01`, `g2d_03`, and `g2d_04` (short extra low/mid admissions at `fl_fac=0.10` around `ka + {0, 12, 19}`), motivating the `3` tighter `S2-A` arms in `D-S2b-5` (`skirt_step2only`, `skirt12`, `skirt_fl15`).

---

## 3. Pinned `G04-S2b` Technical Equations & Implementation Pins (`D-S2b-1..D-S2b-6`)

### 3.1 `D-S2b-1` — EQ-Invariant Concave Group Log-Sum MM (`g04_s2_observer.py`)
When `cfg.use_logsum == True` (linear `L1` preserved when `False` for `s2b_ctrl_leg_hp` & legacy selftest parity):
- **Active-frame objective:**
  $$J_{\text{ls}} = \sum_{t,c,b}\!\left(\tilde V_{t,c,b}\log\frac{\tilde V_{t,c,b}}{\hat V_{t,c,b}} - \tilde V_{t,c,b} + \hat V_{t,c,b}\right) + \lambda_{\text{ls}}\sum_{t=1}^{T_{\text{act}}}\sum_{k=1}^{88}\log\!\left(1 + \frac{E_{t,k}}{\varepsilon_{\text{ls}}}\right) + \tfrac{1}{2}\mu_{\text{eq}} T_{\text{act}}\,\theta^\top \Omega_1 \theta$$
  where $E_{t,k} = \sum_{m=1}^{M} H_{t,m,k} \sum_{b=1}^{N_B} g_b W_{r_t,m,k,b} \ge 0$, $\varepsilon_{\text{ls}} = 5.0$, and $B_{\text{base}}$ keeps **ALL `7` atoms active**.
- **Initialization:** Strictly symmetric multi-harmonic $\alpha_{r,m}^{(0)} = [0.05, 0.05, 0.25, 0.15, 0.25, 0.15, 0.10]$ (sum $= 1.00$) for every $r, m$; `alpha_m` updates start at `it >= 0` (`warm=0`), `n_iter = 60` (`p_m` init stays swap-symmetric, `p_m` starts at `it >= 1`).
- **Exact MM tangent weights** $w_{t,k} = \lambda_{\text{ls}} / (\varepsilon_{\text{ls}} + E_{t,k})$, **refreshed immediately before `H`, `alpha_m`, and `theta`**:
  - **`H` update:** $\text{den}_H[t, m, k] = (3 + w_{t,k})\sum_b g_b W_{r_t,m,k,b}$; multiplicative update `H *= num / den_H`.
  - **`a_bg` & `p_m` updates:** Unchanged ($E_{t,k}$ is independent of `a_bg` and `p_m`; zero penalty on center-panned `L/R` splits).
  - **`alpha_{r,m}` update:** $d_{m,a} = \sum_{t \in r}\sum_k (3 + w_{t,k}) H_{t,m,k} \sum_b g_b B_{k,b,a}$; exact KKT simplex bisection `solve_kkt_simplex_alpha`.
  - **`theta` update:** $S_b = \sum_{t,c} A_{t,c,b} + \sum_{t,k} w_{t,k} \sum_m H_{t,m,k} W_{r_t,m,k,b}$; damped SPD Newton with radial `ETA_CAP=3.2` and exact $J_{\text{ls}}$ backtracking (`J_try <= J_cur`).
  - **`T=1` frozen-model query (`_solve_h_abg_t1`):** Same refreshed $w_k = \lambda_{\text{ls}} / (\varepsilon_{\text{ls}} + E_k)$ each iteration.
- **Guaranteed properties:** Exact per-sub-step monotone $J_{\text{ls}}$, exact degree-`0` gain invariance (`< 1e-12`), exact `L <-> R` swap invariance (`< 1e-12`), exact EQ invariance (no $g_b$-vs-sparsity cheat), unpooled `(T, M, 88)` `H` retained.

### 3.2 `D-S2b-2` — `S2-B3` `tb1_post` Residual-Leakage Floor (`L1542–1584`)
When `cfg.use_s2b_tb1_post_fix == True`:
- `bg_p1_base = max(a_bg_t * Wb_t, 2 * EPS_FL)` (includes `a_bg_t`).
- For key `k` with `h1` band `b1_i`: `fl_leak = 0.10` if `k in flanked_set`, else `0.35` if `mask_p1[b1_i]`, else `0.0`; `bg_eff = max(bg_p1_base[b1_i], fl_leak * (Vt[0, b1_i] + Vt[1, b1_i]))`; `tb1_post = 10 * log10(res_p1[b1_i] / bg_eff)`.

### 3.3 `D-S2b-3` — `mu_eq`, Relative `delta_oct`, `1`-Step Sub-Octave Swap & Zero-Shot Calibration
- `mu_eq_override = 40.0` per active frame (`40.0 * T_act`, down from `531.6 * T_act`) on `s2b_ls_*` arms; flat-spectrum `--selftest` enforces `max(|Psi_1 theta|) < 0.5`.
- When `cfg.delta_oct_rel == True`: prune criterion is `dKL / max(kl_before, 1.0) < delta_oct`; LOO `5`-iter refit is restricted to `S_cur \ {k_sub}` (all non-`S_cur` keys zeroed) using `use_logsum` weights when `cfg.use_logsum == True`.
- When `cfg.use_suboct_swap == True` (`#499`): prior to descending `k_sub` prune, scan `k_lo` ascending with `k_lo not in S_cur`, `k_lo + 12 in S_cur`, `p_raw[k_lo-21, 0] >= p_fmax - 34`, and (`tb1[k_lo-21] >= 3.5` or `k_lo in flanked_set`). Attempt swapping `drop = {k_lo + 12}` (plus `k_lo + 19` if in `S_cur`) `-> {k_lo}` with `5`-iter MM refit; accept if `dKL / max(kl_before, 1.0) < delta_oct` (strictly swap-symmetric & degree-`0`).
- **Zero-shot log-sum calibration (`0` real audio):** `eps_ls = 5.0`, `lam_ls in {30, 80, 150, 300}`, `tau_h in {0.05, 0.10, 0.18, 0.25}`, `delta_rel in {0.02, 0.05, 0.10, 0.20}` on the `8` frozen synthetic single-note nulls **plus** `3` bright `h2 > h1` single-note nulls (`k=49, 51, 60`, `[0.3, 1.0, 0.7, 0.45, 0.3, 0.2]`) + `2` `h^-1.5` saw nulls (`k=48, 55`) + `2` `-12 dB` multi-note recall controls (`48 @ 0 dB + 64 @ -12 dB`; `51,55,58 @ 0 dB + 62 @ -12 dB`). Minimize `(fp_t1 + fp_stk, fp_t1, fn_ctrl, fn_null, lam_ls, tau_h, delta_rel)`; log full recall curve in `cal_meta` if `ls_zero_fp_found == False`.

### 3.4 `D-S2b-4` — Predictive-Scale `S2-C2` (`s2c_2_pred_ild`)
- When `cfg.se_ild_predictive == True` and `ns >= 4`: `se_ild = max(std(ilds, ddof=1) * sqrt(1 + 1/ns), se_ild_floor)` with `se_ild_floor = 0.08`.
- Calibrate `g04s2_z_ild_pred` on the frozen synthetic null bank using predictive scale; log `max_z_ild_null_pred`, `z_ild_pred_cal`, `z_ild_pred_exceeds_ceil`, and `se_ild_triggers` count. Run on best safety-passing `S2-A` arm.

### 3.5 `D-S2b-5` — Compact `G04-S2b` Matrix (`12` Phase A Arms, `<= 8` Phase B Arms)
- **Phase A (`12` arms, all `148/148` items):**
  - *Pass 1 (`10` arms):* `s2_0_f3kron_ref`, `s2a_1_skirt`, `s2a_1_step2only` (`L889` `(0,12,19)`, `L1070` `(0,)`), `s2a_1_skirt12` (`(0,12)` both), `s2a_1_fl15` (`fl_fac=0.15` both), `s2b_0_nmf_legacy`, `s2b_ctrl_leg_hp` (`s2b_1` at legacy `lam_l1=1.5, tau_h=0.22`), `s2b_ls_base` (`use_logsum, use_eq, mu_eq=40, M=4, n_iter=60, use_oct_gate=False`), `s2b_ls_oct` (`+ use_oct_gate, use_s2b_tb1_post_fix, delta_oct_rel, use_suboct_swap`), `s2b_ls_m6` (`M=6`).
  - *Pass 2 (`2` arms, same alive `15` workers):* `s2c_2_pred_ild` (on best `S2-A`), `s2b_hybrid_prop` (`F3-NMF-ls` top-`12` `raw_val > -0.5` proposals union `F3-Kron` Step 1 `cand_s1` & Step 2 `cands` -> `F3-Kron + best S2-A` validation/backward-prune, retaining unpooled `H[t,m,k]`).
- **Phase B (`<= 8` arms, `288` items):** `s2_0_f3kron_ref`, `s2a_1_skirt`, best tighter `S2-A` (if distinct & `17/17`), plus best advancing `S2-B` / `s2b_hybrid_prop` (if any), each paired across explicit `{s1b_0_parity, s1b_core_12}` (mandatory dual caller guard, fresh `s3a_cache={}`). Annotate `s2_0` `41/41` as `(is_ref/p0-relaxed)`.

### 3.6 `D-S2b-6` & Entry 066 Addendum B (`#506`) Harness & `dev`-Only Speedup Rules
- `rest_true_silent_0`: song-level `r_t <= 1e-6 * s_ref_it` silence gate on **all** families (incl. `f3kron`/`hybrid`); active `frames` untouched (`s2_0` active parity `0.0`).
- `silent_2_zero`: `[ref_tone (0 dB A440), zeros, 1e-4 white noise]` (counting FPs on `zeros` & `1e-4` white noise) + separate non-gating `white_noise_no_ref` diagnostic.
- Logging: Phase A `tight_pan` slice, `alpha_m` mean/min/max + `a01_share` + `g_b_db_span` + `se_ild_triggers`; Phase B per-item `G02_TB` (`shield["g02_tb"]["per_item"]`), `short_lt_40ms_tuples`.
- **`44`-file `PRE == POST` set:** `39` prior + `G04_S2A_REPORT.md` (`2b4dbebc...`) + `g04_s2a_phase_a_results.json` (`c2588147...`) + `g04_s2a_phase_b_results.json` (`81273f29...`) + `g04_s2a_phase_b_events.json` (`66107ef7...`) + `G04_S2B_ADDENDUM.md` = `44`.
- **Entry 066 Addendum B (`#506`) bit-identical `dev`-only optimizations (`blind_v4` strictly live & uncached):**
  - Dynamic shared work queue ordered longest-first (`15` workers, deterministic sorted aggregation).
  - Single `build_calibrations` in `main()`, broadcast read-only to workers (`bank48/441` constructed in workers).
  - Persistent `15` Phase A workers across Pass 1 -> Pass 2 (reusing extracted `frames`, `step1_cache`, and `s2b_ls_oct` proposal scores in RAM; active audit hooks retained; parked inharmonicity probe skipped).
  - **`T1.1` (Phase B `s2_0` reuse + `11`-item live sentinel [`22` runs]):** Verify exact SHA-256 of `g04_s2a_phase_b_results.json` (`81273f29...`) & `g04_s2a_phase_b_events.json` (`66107ef7...`); live-run `s2_0_f3kron_ref__{p0,c12}` on `{g4d_01, g4d_05, M7_08, R0_01, R0_02}` + all `6` `G02_TB` mixes; assert exact `0.0` event-list/score diff (hard stop otherwise). Log `s2_0_reused_from_s2a=True`, `s2_0_sentinel_ids`, `s2_0_sentinel_max_diff==0.0`.
  - **`T1.5` (Per-song, per-rep content-addressed `S3aProxyG04S2` cache across `p0`/`c12`):** Fresh empty `s3a_cache={}` still passed into `g04_s1.track_notes_g04s1`; internal proxy cache strictly scoped to `(1 song, 1 S2 rep, 1 worker)`, keyed by `(rep_cfg_hash, f3_cfg_hash, cal_hash, v6_p, p_raw_db, tbcr_db, f_peak_h1, h1_is_peak, mod_band_db, async_novelty, async_sub_witness, shape/dtype + None sentinels, contiguous bytes, struct.pack("<d", ts), max_poly, n_frames, nmf_model_hash)`; deep copies returned; `diag` replayed on hits + `n_proxy_cache_hits` logged.
- **`--selftest`:** `34/34` (`>= 30/30` required) verified before Phase A, including `T1.5` `0.0` bit-identity on `f3kron` & `nmf_ls` plus collision test varying only `h1_is_peak` / `mod_band_db`.

---

## 4. `11` Locked `G04-S2b` Predictions (Strict-Falsifier Rubric, Entry 066 `#504`)

1. **`C-S2b-P1` (`custodian`, `#498`):** `82/82` `blind_v4` (`mtime`s unchanged), `4/4` `G04` seals (`opened=0`), `6/6` prior receipts, `8/8` frozen observers, `dev_run_s1{a,b}/` + `dev_run_s2a/` remain byte-identical post-`S2b`. *(Falsifier: any mismatch/`mtime` shift/`opened != 0`/forbidden read.)*
2. **`C-S2b-P2` (`custodian`, `#498`):** `s2_0` parity `0.0`, `R0 < 1e-12` (A) / exact `max_dt=0.0` (B), `L <-> R < 1e-12` on `F3-NMF-v2`/`S2-C1`, `F1_INV=0.0`, recursive `NF=0`. *(Falsifier: any violation.)*
3. **`M-S2b-P1` (`musician`, `#499`):** `s2_0` `0/8` on fixed `rest_true_silent_0`; tighter `S2-A` (`ka+{0,12}` or `fl_fac=0.15`) keeps `M7_08 oct_fr==0 (F1>=0.7800)` & lifts Phase B `c12 G02_TB >= 0.4475 (41/41)`; `s2c_2` on winning `S2-A` shifts `G4 all_8 in [-0.0020, +0.0060]`. *(Falsifier: `0` `S2-A` clear `M7_08 oct==0 + M6==0/0 + G01<=1/18`, OR winning `S2-A c12 G02_TB < 0.4475`.)*
4. **`M-S2b-P2` (`musician`, `#499`):** Fixed `F3-NMF-v2` reaches `G4 all_8 >= 0.4350`, `G3 all_12 >= 0.3800`, `M7_08 F1 >= 0.5000`, `G01 sc <= 4/18`; hybrid beats `F3-Kron` on `G4 4trk > 0.3500` with `G01 sc <= 1/18` & `M6_07/08 == 0/0`. *(Falsifier: `F3-NMF-v2 G01 sc >= 8/18` or `M7_08 F1 == 0.0000` or `G4 all_8 < 0.4000`, OR hybrid `M6 > 0` or `G4 4trk <= 0.3344`.)*
5. **`M-S2b-P3` (`musician`, `#499`):** `>= 1` non-baseline `s1b_core_12` arm passes `41/41` (`M7_08 oct_ev==0, oth<=1, M6==0/0, sweep<=1/468, M7_06==6/6, G02_TB>=0.4475, R0=0.0`) with `G4 M50_snd in [0.2500, 0.2750]`. *(Falsifier: `0` pass `41/41`, OR winner `M7_08 oct_ev >= 1`, `sweep >= 2/468`, or `G4 M50_snd < 0.2480`.)*
6. **`A-S2b-P1` (`acoustician`, `#502`):** `F3-NMF-ls`: `R0<1e-12, L<->R<1e-12, 0` monotone-`J` violations; `G01 sc <= 6/18`, `M7_08 F1 >= 0.4000`, `G04 all_8 >= 0.4200`, `g_b` span `>= 1.5 dB` on `G04`. *(Falsifier: `R0` or `L<->R >= 1e-12`, OR best `F3-NMF-ls` `G01 sc >= 10/18`, `M7_08 F1 == 0.0000`, or `g_b` span `< 0.8 dB`.)*
7. **`A-S2b-P2` (`acoustician`, `#502`):** `>= 1` tighter `S2-A` clears `M7_08 oct_fr==0 (F1>=0.8000)`, `M6=(0,0)`, `G01 sc<=1/18`, `0/8` fixed `rest_true_silent_0`, and lifts Phase B `c12 G02_TB >= 0.4475 (41/41)`; predictive-scale `S2-C2` gives `max_z_null < 15.0` with `M6=(0,0)`. *(Falsifier: `0` tighter `S2-A` clear `M7_08 oct_fr==0 + M6==(0,0) + G01<=1/18`, OR winning `S2-A+c12 G02_TB < 0.4464`.)*
8. **`A-S2b-P3` (`acoustician`, `#502`):** Hybrid clears `M6=(0,0)` & `G01 sc<=1/18` and beats `s2a_1_skirt` on `G04 4trk` (`> 0.3450`); Phase B `c12` keeps `d4 <= 0.42` unless Phase A `4trk >= 0.38`; `>= 1` non-baseline `c12` arm passes `41/41`. *(Falsifier: hybrid `M6 > 0` or `G01 sc >= 2/18`, OR `0` non-baseline `c12` arms pass `41/41` with `M7_08 oct_ev==0` and `sweep<=1/468`.)*
9. **`D-S2b-P1` (`director`, `DIRECTOR_LOG.md` Entry 066 §3.5, `#504`):** `s2_0` & `s2a_1_skirt` pass fixed `rest_true_silent_0` (`0/5+0/3`), `s2a_1_skirt` `17/17` programmatically, and `>= 1` Phase B `S2-A + s1b_core_12` hits `M7_08 oct_ev == 0` & `G02_TB >= 0.4475` (`41/41`). *Canonical falsifier:* `(a)` `s2a_1_skirt` still fails `rest_true_silent_0` in Phase A; OR `(b)` zero `S2-A` arms clear `M7_08 oct_fr == 0` + `17/17` Phase A gates; OR `(c)` zero Phase B `S2-A + s1b_core_12` arms achieve both `M7_08 oct_ev == 0` (`other <= 1`) AND `G02_TB >= 0.4475`.
10. **`D-S2b-P2` (`director`, `DIRECTOR_LOG.md` Entry 066 §3.5, `#504`):** `s2b_ctrl_leg_hp` `G04 all_8 >= 0.4127`, and `>= 1` standalone `F3-NMF-v2`/`F3-NMF-ls` arm hits `G04 >= 0.4425, G03 >= 0.3781, G01 sc <= 8/18`, yet `0` standalone pure-NMF arms clear `17/17` + all `3` targets. *Canonical falsifier:* `(a)` `s2b_ctrl_leg_hp` fails to reach `G04 all_8 >= 0.4127`; OR `(b)` zero standalone `F3-NMF-v2` arms reach `G04 all_8 >= 0.4425`, `G03 all_12 >= 0.3781`, AND `G01 sc <= 8/18`; OR `(c)` any standalone pure-`F3-NMF-v2` arm clears all `17/17` Phase A safety gates AND beats `G04 all_8 > 0.4655`, `G04 4trk > 0.3344`, AND `G03 all_12 > 0.4686` in `G04-S2b`.
11. **`D-S2b-P3` (`director`, `DIRECTOR_LOG.md` Entry 066 §3.5, `#504`):** `s2c_2` on `S2-A` `<= +0.005` `G04 all_8`; `s2b_hybrid_prop` `G04 4trk > 0.3384` at `G01 sc <= 2/18`; `>= 1` Phase B `c12` arm hits `M7_08 oct_ev == 0, sweep <= 1/468, M7_06 == 6/6, G04 M50s >= 0.2500`. *Canonical falsifier:* `(a)` `s2c_2_se_ild` (on `S2-A` base) lifts `G04 all_8` by `> +0.005` over its `S2-A` base; OR `(b)` `s2b_hybrid_prop` (if included) fails to exceed `G04 4trk > 0.3384` OR hits `G01 sc >= 4/18`; OR `(c)` zero Phase B `s1b_core_12` arms achieve `M7_08 oct_ev == 0`, `sweep <= 1/468`, `M7_06 == 6/6`, and `G04 M50s >= 0.2500`.
