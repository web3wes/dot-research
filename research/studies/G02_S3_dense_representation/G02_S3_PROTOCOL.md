# `G02-S3` Pre-Registration Protocol · Dense-Mix Acoustic Representation (`F3`) & Crisp `46 ms` Dual-Clock Onset Anchoring (`G02-S3a -> G02-S3b`)

- **Study ID:** `G02-S3` (`R71-Branch-G/branch/studies/G02_S3_dense_representation/`)
- **Date:** `2026-12-17 UTC`
- **Authority:** `G02_CONTRACT.md` (`76fad43a...`), Director Entry 046 (`#319`, `G02-S2` `PASS / PARTIAL` closure & `G02-S3` kickoff guardrails), Director `#327` (written-MIDI vs sounding-pitch guardrails + standing `LEARNINGS.md` closure-gate rule), `@custodian` `dev_patch_pitch_audit.json` (`af7eb843...`).
- **Status:** **v2 LOCKED FOR `G02-S3a` EXECUTION (`CONDITIONAL GO`, Unanimous `5/5` Entry 047 `#331–#335`)** — `G02-S3b` and `G02 blind_v2` remain **HELD** until Entry 048 freezes `G02-S3a` bit-exact!

### Entry 047 v2 Binding Amendments (Folding All `#331–#335` Catches)
1. **§2.1 Exact Speedup (`#333 Q1`, `#335 #2`):** Because `A_k[k]` is `75–87%` dense (`med = 664/886`) and `w_noise` is `886/886` nonzero, drop row-masking (zero `A_k` truncation!). Achieve `< 1e-10` exact speedup via: (a) caching `extract()` + `fit0` + Step-1 `best_fit1` across `C0..C3`, (b) pre-contiguous `A_k_T` + hoisted `inv3` in full-band `_fit_kronecker_inner` (verified `< 1e-10` vs `B1` with `has_noise == True`), and (c) deterministic worker-pool multiprocessing (`BLAS=1`, sorted merge).
2. **§2.2 `C1` (`#331 #1–#2`, `#332 #1–#2`, `#333 Q2`, `#334 #1–#3`, `#335 #4`):**
   - Replace linear `d_ild` with variance-stabilizing **`d_asin = |asin(clip(ILD(b_s), -1, 1)) - asin(clip(ild_base(ka), -1, 1))|`** paired with **gated post-subtraction residual `d_asin_res`** (`res_s[c_dom] >= 2.0 * V_hat[c_dom, b_s]` and `res_s[c_dom] / max(v6[c_dom, N_B+b_s], fl) >= 4.0`, calibrated identically on the null bank!).
   - **`dop_base` & bracketing:** Divide per-band Stokes by `max(v6[0,b] + v6[1,b], fl2)`, use **power-weighted mean of per-band `DoP(b)`** (never `||sum S_b|| / sum I_b`), and measure `d_dop` as excess **outside `[min_{B_base} DoP(h), max_{B_base} DoP(h)]`**.
   - **Single-frame / chorus-comb guard (`#335 #4a`):** Disable **both** `d_dop` AND `d_asin`/`d_asin_res` when `n_frames < 3` (unless `dop_base >= 0.85` for `d_asin` — on `< 3`-frame single snapshots, `stiff_chorus` comb notches hit `d_ild = 1.88`!).
   - **Anchor (`#331 #2`, `#335 #4c`):** Prefer `gcd(h, 6) == 1` (`h ∈ {1, 5, 7}`) whenever `>= 2` bands survive (`tot >= 0.03 * e_max`, outside `⋃_{ko != ka} bmask_guard[ko]`), falling back to adding `h = 3` only if `|{1,5,7}| < 2` and `dk_sub != 19` (final fallback `[h1_band[ka]]`). Drop `h2(k_sub)` pooling.
   - **Multi-parent, `dw2_ch`, `r >= 5`, & `async` (`#331 #1–#2`, `#333 Q2`, `#335 #4d`):** Evaluate **ALL** `ka ∈ parents` in both Step 2 and Step 5 (fixing `B1 L1599` `parents[0]`!), taking the **strictest** parent. Calibrate `tau_r2_w2_ch` / `tau_r34_w2_ch` directly on `c_dom` in the null bank (floor `0.02 * z_glob_ch / sqrt_card`, divide `dw2_ch` by `damp_o`). Require `tb1 >= 3.5` AND `tot(b_s) >= 0.03 * e_max` during null calibration (`#335 #4b`). Replace `B1 L1459–1468` raw 6-ch `pol_contrast >= 0.12` on stiff `r >= 5` with `d_asin(p_k2, p_ka) >= tau_asin_r`. Preserve `B1 L1525/1529` (`async_sub_set` / `async_set`) unchanged for `S3b`.
   - **Expanded zero-shot null bank (`#333 Q3`, `#334 #1–#2`):** `26` frozen `B1` nulls + **`stereo_chorus_wide`** across `k ∈ {36, 48, 60, 72}` + **full-depth `stereo_tremolo_autopan`** (`5.5 Hz` full pan, `2` pan phases `{0.0, pi/2}`) across `k ∈ {36, 48, 60, 67, 72}` + **`6`-stage LTI `stereo_phaser`** across `k ∈ {42, 60}` = **`42` synthetic nulls** (`0` real audio!).
3. **§2.2 `C2` (`#331 #3`, `#332 #3/#6`, `#333 Q4`, `#334 #4`, `#335 #3`):** Apply per-ear `max` at **`B1 L1508`** too; evaluate binaural `df_s/dt_s` strictly on `v6[c:c+1]`/`V_hat[c:c+1]` with single-ear `z_glob_c = sum_b sqrt(v6_fl[c,b])` (tie-break ears by higher `res_c / bg_post_c`). Compute `n_tonal` **above `B1 L1377`** so lowering `4.0 -> 2.24` (`h1_free_stiff and n_tonal >= 3`) is live, not dead code. Route `neighbor_mb_rescue` past `B1 L1371 & L1378` (requiring tonal/active neighbor `k2 ± {1,2}` with `p_raw >= p_nb - 12.0` for `k2 >= 60`, tightened to `>= p_nb - 6.0` for `k2 < 60`). On Step 3b `k_hi -> k_hi - 12`, require `not _is_fifth_imd_ghost(k_lo, S_minus_khi)`, `(k_lo + 19 not in S) or (p_raw[k_lo,0] >= p_up - 10.0)`, `|ILD(k_lo) - ILD(k_hi)| <= 0.35`, and `p_raw[k_lo,0] >= p_frame_max - 34.0`.
4. **§2.2 `C3` (`#331 #4`, `#333 Q5`, `#335 #6`):** Apply hard acoustic-truth guard `(p_raw[k_p,0] >= p_up - 10.0 and tbcr[k_p,0] >= 6.0) or (tbcr[k_p,0] >= 12.0 and not is_imd_peak)` uniformly across all `C3` drops/replacements. For `-19` ghost: handle `k_3 in S` (pure drop) and require `tbcr[k_p,0] < 8.0` (`odd_reed` protection). For cross-pan `1-for-2`: require `not _has_own_u_coal and (tbcr[k_p,0] < 10.0 or is_imd_peak or p_raw[k_p,0] < p_up - 18.0)`.
5. **§2.2 `C4` (`#331 #5`, `#332 #4`, `#333 Q6`, `#335 #5`):** `P = 1` zero-DC tilt (`cos(pi*u)`) only; fix `theta_C ≡ 0`; symmetric smooth weights `w_L = clip((+ild - 0.15)/0.25, 0, 1)`, `w_R = clip((-ild - 0.15)/0.25, 0, 1)`, `w_C = 1 - w_L - w_R` (`+1 = Left, -1 = Right`); gate zone tilt strictly on `len(S) >= 2 and (max_i ild_i - min_i ild_i) > 0.20` (else `theta_L = theta_R = 0.0` bit-exact for ALL single-note & co-located inputs!). Hold `w_{i,z}` fixed per Newton block (updated once/outer iter), apply scalar `g_i(b) > 0` across all 6 Bloch channels of source `i` (preserving PSD), freeze `(theta_0, theta_L, theta_R)` jointly in `fixed_theta`, and preserve `fit_S["g_2b"]`.
6. **§2.3 Promotion Gate (`#333 Q7`, `#334 #4`, `#335 #7`):** Sync ctrl FP gate locked to `<= C0_v1_fp + 1` (`<= 2/18` `v1`) **AND** `V11 == 0/2`, `A5 == 0/4`, `A6a == 0/5`, `A2.1a == 0/3` (`<= 2/20` total); `R0_05` FP `<= C0` (`B1` is `3/2`) on `C0..C2`. Keep `G02_TIER_B raw` as **primary headline reported** (with `Δ_raw = Δ_faithful + Δ_tr4 + Δ_dbl3`); vote over `{G02_SND, G02_FAITHFUL_2, G01_FAITHFUL_2, G02 M1}` (`>= 2` gains, `>= 1` outside `G02_FAITHFUL_2`, mean `>= +0.005`, no `> 0.015` drop on any incl. `G02_TR4`); audit-flag (do not silently veto) any `raw` drop `> 0.015` strictly caused by `±12` on the `7` audited tracks. Frame-level `G02_SND` `dbl3` matching is strictly 1-to-1 (`k` first, else `k - 12`, never stealing another active track's `k - 12`). Log `C4_eq` and `C4_eq_poly12` unconditionally; revert any rejected sequential step before testing the next cell.
7. **§2.4 `--selftest` (`#333 Q8`, `#335 #1`):** Expand to **`>= 22/22`** assertions (adding `Q8` tests + splitting Selftest #13 `L <-> R` symmetry: `< 1e-12` on all new `C1–C4` operators, `<= 2e-3` on full `infer_frame_g02s3a` scores because frozen `P_POL_42` breaks `L <-> R` by `4.11e-5`).
- **Active Single Question:** Holding frozen `B1` (`8a042700...`), `S1b` (`c659c0b3...`), and `S2b` (`cc7f49fa...`) **100% untouched** (`0` real audio enrolled, degree-`0` gain-invariant, `0` `blind_v2` queries), can a **strictly 2-substage internal factorial (`G02-S3a` acoustic frame solver -> `G02-S3b` crisp `46 ms` dual-clock onset anchoring + tracker & frozen-`S2b` `F1` integration)** lift **true acoustic sounding-pitch** `S3a Oracle`, blind `M50/Off50/Fr100`, and `Track-F1` on `G02 dev` (`36 + 6`) while protecting the **full `G01 dev` sync + continuous non-regression shield** and **never suppressing genuine `-12` sounding fundamentals**?

---

## 0. Mandatory Governance, Custody & Non-Negotiable Guardrails

1. **Zero Blind Access & Zero Edits to Sealed / Frozen Artifacts:**
   - `G02 blind_v2` (`bd260e08...`, `ba0ea1ad...`) remains **`100%` SEALED (`blind_v2_queries_touched == 0`)** — NEVER opened, edited, or filtered during `G02-S3`.
   - Retired `G01` blind partitions (`custodian_private/G01/tier_a_blind/`, `external_eval/arrangements/ext_01..06`) remain **permanently retired**.
   - **100% Untouched (`PRE == POST` SHAs):** `B1` (`g01_s3_observer.py 8a042700...`), `S1b` (`g02_s1_observer.py c659c0b3...`), `S2b` (`g02_s2_clusterer.py cc7f49fa...`), `eval_g02_dev.py` (`2f5c1a83...`), `G02_CONTRACT.md` (`76fad43a...`), `benchmarks/G02/tier_{a,b}_dev/`, `benchmarks/G01/dev/`, `dev_cache/`, `dev_run_s1/`, `dev_run_s1b/`, `dev_run_s2/`, `dev_run_s2b/`.
2. **100% Zero-Shot (`0` Real Audio Enrolled) & Strict Sandbox:**
   - Every threshold is calibrated strictly on deterministic synthetic physics (`0` real audio touched).
   - Every new `.py` script installs `sys.addaudithook` strictly inside `main()` / `run_selftest()` (**`AST top_calls == []`**, never at module import time!), with `FORBIDDEN = ("custodian_private", "external_eval", "build_external_eval", "general_separator_bank", "pairing.json", "composition.json", "waves.npz")`, `allow_pickle=False`, CPU-only (`CUDA_VISIBLE_DEVICES=""`), all 6 BLAS/OMP/MKL/NUMEXPR/VECLIB/BLIS vars `"1"`, `PYTHONHASHSEED="0"`, `python -I -B`, native `44.1 / 48 kHz` zero resampling.
   - Disk free must stay `>= 4.0 GB` (currently `91.050 GB` dec per `#329`).
3. **Dual Primary + Secondary Reporting (Director `#327` Written-MIDI vs Sounding-Pitch Rule):**
   - **Canonical Raw-MIDI `F1`** (exact `eval_g02_dev.py` scoring) remains the **primary headline metric** (never hidden!).
   - **Clearly Labeled Secondary Acoustic-Truth Diagnostics** (computed on `dev` strictly from `@custodian`'s isolated dry Bucket-0 `dev_patch_pitch_audit.json`, `af7eb843...`, `n_bucket1_files_opened = 0`, `all_17_tracks_bucket_0_verified = True`):
     - **`G02_FAITHFUL_2`:** `g2d_01` (`2/2`) + `g2d_02` (`2/2`) — `100%` `faithful_0` `Tier B dev` mixes (`221` GT notes).
     - **`G02_TR4`:** Shifting ONLY the `4` pure-transposed tracks (`g2d_03 T0 -12`, `g2d_03 T1 +12`, `g2d_04 T2 -12`, `g2d_05 T2 +12`).
     - **`G02_SND` (`tr4 + dbl3`):** Also accepting `k` or `k - 12` (1-to-1 bipartite match, exact same note count `N_GT = 924`, no double-credit!) on the `3` `octave_doubled_0_m12` tracks (`g2d_04 T0`, `g2d_06 T0`, `g2d_06 T3`).
     - **`G01_FAITHFUL_2`:** `gt_01` + `gt_02` (both `0`-offset verified on isolated `*_dry.wav`), reported beside all `4` (`gt_01/02/06/11`).
     - **Absolute Prohibition:** `G02-S3a` MUST **NEVER** suppress genuine `-12` sounding fundamentals (`Rough and Rogue 2`, `Quirky Steps`, `ClaviPluck`, `Hype Bass 2`, `Serious Distortion`) to inflate raw-MIDI scores.
4. **Hard Anti-Loop Cap:** Maximum **`1`** surgical refinement per substage (`S3a -> S3a_b`, `S3b -> S3b_b`), zero `dev`-label grid sweeps.
5. **Standing Closure-Gate Rule (`#327`):** Update `LEARNINGS.md` (and `RESEARCH_SNAPSHOT.md` header) + verify SHA accuracy before closing `G02-S3` (and before requesting `F-006` pre-blind SHA-lock!).

---

## 1. Completed Pre-Code Failure Anatomy (`dev` ONLY — Entry 046 Guardrail #1)

Four read-only probes ran BEFORE drafting this protocol:

### 1.1 `s3a_failure_anatomy.json` (`probe_s3a_anatomy.py`, `328.2 s`, `13` items: `g2d_01..06`, `gt_01/06/11`, `M1_01..03`, `M2_04`)
| Error Category (FN, total = `1,222`) | Count | Share | Error Category (FP, total = `1,342`) | Count | Share |
|---|---:|---:|---|---:|---:|
| **`subset_r234_rejected` (`+12: 231, +19: 138, +24: 131`)** | **`500`** | **`40.9%`** | **`subharm (-12/-19/-24)`** | **`515`** | **`38.4%`** |
| `tb1_low_both_ears` | `186` | `15.2%` | `other_nonharm` (`gt_06` = `149`!) | `363` | `27.0%` |
| `n_tonal_lt2` | `123` | `10.1%` | `overtone (+12/+19/+24)` (`gt_01=50, g2d_02=45`) | `262` | `19.5%` |
| `u_excl_empty` | `71` | `5.8%` | `fifth_fourth (±5/±7)` | `148` | `11.0%` |
| `buried_h1_gt34dB` | `70` | `5.7%` | `adj_whole (±2)` | `29` | `2.2%` |
| `flat_h1_or_post_fail` | `46` | `3.8%` | `adj_semitone (±1)` | `25` | `1.9%` |
| `kronecker_gate_dj_df_dt` | `41` | `3.4%` | | | |
| `kronecker_gate_h1_stiff` | `37` | `3.0%` | | | |
| `n_tonal_lt2_BINAURAL_RESCUABLE` | `34` | `2.8%` | | | |
| `tb1_low_MONAURAL_MASKED` | `29` | `2.4%` | | | |
| `max_poly_cap` (`8`) | `23` | `1.9%` | | | |
| `not_interior_peak` | `23` | `1.9%` | | | |
| `empty_S_step1` | `21` | `1.7%` | | | |
| `ct_err_gt25ct` | `16` | `1.3%` | | | |
| `ultra_hi_k97_guard` | `2` | `0.2%` | | | |

- `L_data` percentiles `[p10, p50, p90] = [0.42, 0.85, 2.27]` — proving `damp = max(1.0, L_data / 2.0)` only fires on the top `~13%` of frames (not the primary bottleneck).
- `max_poly_cap = 8` (`1.9%`) and `ct_err_gt25ct` (`1.3%`) are minor (do NOT bump `max_poly` blindly without ablation; `ct_err` is left untouched).
- On `M1_01..03 + M2_04` (synthetic/controlled `0`-offset): **`42 / 48 (87.5%)` of ALL FNs are `subset_r234_rejected`!**

### 1.2 Isolated-Stem Sounding-Pitch Audit (`dev_patch_pitch_audit.json`, `af7eb843...`, `2.65 s`, `@custodian #329`)
- Because `build_g02_tier_b.py#L223` checks `max_{h=1..4} SNR(h * f0) >= +8 dB`, octave-transposed patches pass when `h = 2` (or `h = 1` for `+12`) lands on a harmonic:
  - **`10 / 17` `faithful_0`:** `g2d_01 T0/T1`, `g2d_02 T0/T1`, `g2d_03 T2`, `g2d_04 T1 (CP70 - Octaves)`, `g2d_05 T0/T1`, `g2d_06 T1/T2 (Liquid Wah)`.
  - **`2 / 17` `transposed_m12`:** `g2d_03 T0 Rough and Rogue 2` (`dP(-12) = +9.11 dB`, `31/31 >= 0`), `g2d_04 T2 ClaviPluck` (`dP(-12) = +6.33 dB`, `SNR(-12) = 60.97 dB`).
  - **`2 / 17` `transposed_p12`:** `g2d_03 T1 Keys/The Softest` (`dP(+12) = +75.61 dB`, `SNR(0) = 3.03` vs `SNR(+12) = 63.10 dB`), `g2d_05 T2 Flute wx 2` (`dP(+12) = +50.03 dB`, `SNR(0) = 2.94` vs `SNR(+12) = 51.62 dB`).
  - **`3 / 17` `octave_doubled_0_m12`:** `g2d_04 T0 Quirky Steps` (`-0.69 dB`), `g2d_06 T0 Hype Bass 2` (`-5.89 dB`), `g2d_06 T3 Serious Distortion` (`-2.32 dB`). All `5` `-12` tracks carry full `-12` integer harmonic series (`h3` at `+7`: `23.5–65.9 dB`).
  - **`0 / 17` `multi_pitch_chord`** (`nonH = []` on `17/17`). *(In `G01` isolated `*_dry.wav`: `gt_06` `LD 3D Game Boy TAL` has `-5` `+44.7 dB` & `+19` `+54.8 dB`, `Golden Mallets` has `+3` `+24.8 dB`, and `gt_11` `BS 007 FN` has `-12` `+7.7 dB` / `-19` `22.9 dB`.)*
- **Exact `dev_cache` Baseline Shift (`G02 Tier B`, zero edits, 1-to-1 MIREX):**
  - `B1` `M50`: `0.2691 (raw)` -> `0.3415 (tr4)` -> **`0.3697 (+dbl3)`** (`M100 = 0.4060`); `g2d_03: 0.168 -> 0.409`, `g2d_05: 0.267 -> 0.413`, `g2d_04: 0.218 -> 0.328`, `g2d_06: 0.154 -> 0.263`.
  - `S1b` `M50`: `0.2798 (raw)` -> `0.3450 (tr4)` -> **`0.3797 (+dbl3)`** (**`M100 = 0.4398` — `+0.0601` `M50 -> M100` lag!**; `g2d_04 +0.077`, `g2d_06 +0.075`, `g2d_01 +0.058`, `g2d_02 +0.090`).

### 1.3 Faithful-Track Gap Probe (`probe_s3a_faithful_gaps.py`, `37.7 s`)
1. **Why `gt_01` had `50` overtone FPs (`+12` = `10/11` sampled) & `g2d_02` had `45`:** `B1`'s `_compute_eo_witnesses` (`L1015–1043`) uses full 3D Bloch Stokes `(s_x, s_y, s_z)`, which wraps under `true-stereo` tremolo/chorus (`Wing Tack Piano`: `dpol = 0.89–1.76` on `+12` FP ghosts `48->60`, `58->70`, `44->56` vs `tau_pol_eo = 0.478`!). On the `26` synthetic single-note nulls (`n = 71`), `stiff_chorus` reaches `d_st = 0.662` while **`max d_ild = 0.326` (`p95 = 0.132`)**!
2. **Why `gt_01` `t = 4.13` missed `k = 63` (`rel_max = -7.8 dB`) AND hallucinated `75 = 63 + 12`:** `tb1(63) = -6.6 < 3.5` (neighboring chord tone in flanking `Mb` ring), while `tb2 = 10.5` and `tb3 = 16.4` — dropping `63` forced `S3a` to emit `75` (`63 + 12`) instead!
3. **Why `M1_01..03` missed `+12/+19/+24` (`tb1 = 14.3–35.0 dB`!):**
   - `B1` (`L1523–1540`) applies `d_pol_eo` ONLY to `dk == 12`, NEVER to `dk ∈ {19, 24}`, yet `M1_01 c5 48+19->67` has `d_ild = 1.411`, `M1_02 c5 50+19->69` has `d_ild = 1.282`, `M1_03 c3 34+24->58` has `d_ild = 0.652`, `M1_03 c3 34+19->53` has `d_ild = 0.642`!
   - Non-shared harmonic anchor must exclude **all** multiples of `2, 3, 4` (`h ∈ {1, 5, 7}`, `gcd(h, 6) == 1`) AND any harmonic inside another active note `ko != ka`'s `bmask_guard`, because in `M1_02 c0` (`38+50+57+62`), `h=3` of `38` is `57` (`+19`)!
   - At bass step `t = 1.35 s` (`36 -> 41`), `600 ms` `sub` Hann bleed keeps `36` in `S`, blocking `48 (+12)` and `60 (+24)` when cross-pan `r ∈ {2,3,4}` is gated too tightly.
4. **Why `probe_s3a_subharm_detail.py` took `52.6 s`:** `cal = 2.67 s` each, `t_ext = 1.21 s`, **`t_inf = 35.59 s` (`93%`!)** — purely because `_fit_kronecker_inner` iterates over all `2 * N_B = 886` dense bands even when only `~60–180` bands are nonzero across `A_list`!

---

## 2. Substage `G02-S3a` Design · Acoustic Frame Solver (`S3a` ONLY, Zero Tracker Edits)

Create **`studies/G02_S3_dense_representation/g02_s3_observer.py`** (importing frozen `B1` strictly read-only for untouched constants/basis/utilities, with **exact** runtime SHA check, or cleanly implementing `infer_frame_g02s3a` + `calibrate_g02s3_zero_shot` + `MultiResParsevalBankS3` reuse).

### 2.1 Zero-Math-Change Speedup: Sparse Active-Band `_fit_kronecker_inner`
- Restrict the inner `MM` updates in `fit_kronecker_m1_cos6` to `act = (sum_i sum_c A_list[i]) > 0` (plus pre-summing the exact constant loss on inactive `~act` bands where only `U_noise + fl` or `fl` lives — wait: include `act` + exact `w_noise > 0` summary scalar, or keep all bands where `U_tonal` is nonzero while tracking exact background scalar/vector!).
- **Mandatory Selftest Invariant:** Max absolute difference of `J`, `L_data`, `theta`, `pol6_by_k`, and `V_hat` vs frozen `B1.fit_kronecker_m1_cos6` across random `|S| = 1..6` stereo frames **MUST be `< 1e-10`** (and `C0` `G02` `dev` scores must match `B1` with `max_abs_diff < 1e-9`!).

### 2.2 Pre-Registered 1-Factor `S3a` Interventions (Zero `dev`-Label Grid Sweep!)
All four cells use **ONE locked, physics-derived formulation** (every threshold calibrated strictly on the expanded deterministic synthetic single-note null bank containing `B1`'s `26` nulls + `2` new nulls: `stereo_tremolo_autopan` [`k=48`, `5.5 Hz` `±3 dB` stereo pan/tremolo] and `stereo_chorus_wide` [`k=48`, `±12 ct` `2.5 ms` stereo delay], `0` real audio!):

- **`C0` (Control — Frozen `B1` Parity):** Exact `B1` `infer_frame_s3a` with sparse-accelerated `_fit_kronecker_inner`.
- **`C1` (`S3a-1` — Phase-Wrap-Invariant `ILD` + `d_dop` & Channel-Local `r ∈ {2, 3, 4}` Subset Witness, symmetric in Step 2 & Step 5):**
  1. For candidate `k_sub` and each active parent `ka ∈ S` with `dk_sub = k_sub - ka ∈ {12, 19, 24}` (`r ∈ {2, 3, 4}`), compute pure-parent anchor `B_base(ka) = {b = key_h_band[ka, h-1] : h ∈ {1, 5, 7}, b >= 0, tot(b) >= 0.03 * e_max(ka), b ∉ ⋃_{ko != ka} bmask_guard[ko]}` (fallback `[h1_band[ka]]`).
  2. Compute power-weighted `ild_base(ka)` and Bloch purity `dop_base(ka) = ||(S_x, S_y, S_z)||` (both strictly invariant to constant/slow LTI inter-channel phase wrap and exact degree-`0` gain-invariant!).
  3. On `k_sub`'s harmonic band `b_s = h1_band[k_sub]` (and `h2` if available and not in `⋃_{ko != ka} bmask_guard[ko]`), compute `d_ild = |ILD(b_s) - ild_base(ka)|` and `d_dop = |DoP(b_s) - dop_base(ka)|`. When multiple parents exist (`len(parents) >= 2`), take the **minimum** `d_ild` (strictest same-pan parent) so an opposite-pan decoy cannot hide a same-pan parent's overtone.
  4. Calibrate `tau_ild_r = max(0.38, 1.25 * max_null d_ild)` and `tau_dop_r = max(0.28, 1.25 * max_null d_dop)` on the `28`-null synthetic bank (`0` real audio!). Replace `B1`'s phase-wrap-fragile 3D `d_pol_eo >= tau_pol_eo` (`dk == 12` only) with `spatial_sep = (d_ild >= tau_ild_r) or (dk_sub == 12 and d_dop >= tau_dop_r)` across **ALL** `dk_sub ∈ {12, 19, 24}` (keeping `mod_eo >= tau_mod_eo` on `dk_sub == 12`).
  5. **Channel-local `dw2_ch` when `d_ild >= tau_ild_r`:** Let `c_dom ∈ {0, 1}` be the ear where `k_sub` has higher share than `ka` (`0` if `ILD(b_s) > ild_base(ka)` else `1`). Require dominant-ear tonality `tb1_ch = (v6[c_dom, b_s] / max(v6[c_dom, N_B + b_s], fl)) >= 4.0` (`+6 dB`), evaluate `dw2_ch = sum_{b ∈ m_pair}(b1_ch[b] - b2_ch[b]) / zf_w2_ch` strictly on channel `c_dom`, and accept cross-pan `k_sub` if `(dj_o >= 0.35 * tau_s1 / sqrt_card and dw2 >= 0.35 * tau_w2)` OR `(d_ild >= 1.20 * tau_ild_r and dj_o >= 0.18 * tau_s1 / sqrt_card and dw2_ch >= 0.55 * tau_w2)` (applied identically in Step 5 backward prune!). Also keep `tau_r34_s1` separated from `tau_r2_s1` and fix `seen_sub` to evaluate the strictest parent.
  - *Expected effect:* Cuts `gt_01` `+12` stereo-tremolo overtone FPs (eliminating 3D `d_pol_eo` blowup `0.89–1.76`), rescues cross-pan `+12/+19/+24` on `M1_01..03` & `g2d_01..06` (including `M1` `c3/c4` behind lingering `36`!), and preserves `0%` sync ctrl FP on `A1/A2.1a/A5/A6a/V11`.
- **`C2` (`S3a-2` — Per-Ear `L/R` Binaural Unmasking + Neighbor-Ring `Mb` `h1` & `k_hi -> k_hi - 12` Rescue):**
  1. In Step 2 shortlisting (`B1 L1341–1416`), compute per-ear (`c ∈ {0, 1}`) residual SNR `res_c / bg_post_c` and ear-specific active mask `cmask_c = ⋃_{ka: pol_ka[c] > 0.25*(pol_ka[0]+pol_ka[1])} bmask_guard[ka]`. Use `max(mono_post, res_0/bg_0, res_1/bg_1)` for `h1_post_ratio` and allow `u_excl_c` (`c ∈ {0, 1}`) when `u_excl_mono` is empty or `n_tonal_mono < 2` (and pass the best ear's `(c, u_excl_c)` into `df_s / dt_s` when binaural-unmasked, keeping the exact `dj >= eff_tau_card` Kronecker gate!).
  2. **Fix `dB`-vs-linear `tb1` / `h1_post` unit consistency (`B1 L1363`):** `tb_h1 >= 3.5 dB` (`2.24×`) vs `h1_post_ratio >= 3.5` (`+5.44 dB`); allow `h1_post_ratio >= 2.24` when `h1_free_stiff`? Keep `3.5` linear for non-free/default so sync nulls stay tight, and use `2.24` ONLY on `h1_free_stiff` with `n_tonal >= 3`.
  3. **Neighbor-ring `Mb` rescue (`gt_01 t=4.13 k=63 -> FP 75`):** When `p_raw_db[ki2, 0] >= p_frame_max - 20.0`, `tb_h1[ki2] < 3.5`, AND an adjacent semitone/whole-tone `k2 ± {1, 2}` has energy `>= p_raw_db[ki2, 0] - 3.0` (polluting `Mb[b1]`), allow `k2` into Step 2 if at least `2` upper harmonics in `h ∈ {2, 3, 4}` (incl. `h = 3` odd!) satisfy `tbcr_db >= 9.0` and `res_pos / bg_post >= 4.0`. Pair with a strict Step 3b `1-for-1` repair `k_hi -> k_hi - 12` ONLY when `k_lo = k_hi - 12` is not in `S`, `p_raw_db[k_lo, 0] >= p_raw_db[k_hi, 0] - 14.0`, `k_lo` has an unexplained odd harmonic `h ∈ {3, 5}` (`∉ ⋃_{ko != k_hi} bmask_guard[ko]`, `tbcr >= 10.0 dB`), AND `fit_rep["J"] < fit_S["J"] - 0.015`.
- **`C3` (`S3a-3` — Missing-`h2` `-19` Ghost & Widened IMD / Cross-Pan `1-for-2` Coalition — Strictly Preserving Real `-12` Fundamentals!):**
  1. **Hard acoustic-truth guard:** NEVER drop or replace any `k_p ∈ S` whose `p_raw_db[k_p, 0] >= p_up - 10.0` AND `tbcr_db[k_p, 0] >= 6.0` (protects `100%` of genuine `-12` sounding fundamentals: `Rough and Rogue 2`, `Quirky Steps`, `ClaviPluck`, `Hype Bass 2`, `Serious Distortion`!).
  2. **Missing-`h2` `-19` (`f0/3`) ghost cure:** For `k_p ∈ S` with `k_3 = k_p + 19 <= MIDI_HI`, if `not _has_own_u_coal`, `p_raw_db[k_p, 0] < p_raw_db[k_3, 0] - 16.0`, `p_raw_db[k_p, 1] < p_raw_db[k_3, 0] - 14.0`, `tbcr_db[k_p, 1] < 2.0`, and `tbcr_db[k_3, 0] >= 12.0`, test replacing `k_p -> k_3` (accept if `fit_rep["J"] <= fit_S["J"] + 0.005` — kills `gt_06` `k=51 -> 70` `tb2=-18.1 dB` ghosts while never touching real notes!).
  3. **Widened IMD + cross-pan `1-for-2` coalition (`B1 L1296, L1568`):** Widen `_matches_imd_peak` cap from `-18` to `-12 dB` (still requiring exact sub-bin `f_peak_h1` match to `f_5th - f_oct` or `2*f_oct - f_5th` within `0.45 * err_true` AND `not _has_own_u_coal`), AND extend Step 3 `1-for-2` `k_p -> (k_p+12, k_p+19)` to cross-pan pairs where `|ILD(k_p+12) - ILD(k_p+19)| >= tau_ild_r` and `p_raw_db[k_p, 0] < p_up - 10.0` (with `fit_rep["J"] < fit_S["J"] - 0.005`).
- **`C4` (`S3a-4` — `3`-Zone `L/C/R` Smooth EQ `g_z(b)` Shrinkage + `max_poly = 8 -> 12`):**
  - Inside `fit_kronecker_m1_cos6`, keep global `theta_0` and add only a **single** smooth spectral-tilt offset (`P = 2`: `cos(0), cos(pi*u)`) per stereo zone `z ∈ {L, C, R}` (`theta_z`, assigned softly via `pol6` ILD `<-0.25 / [-0.25,0.25] / >0.25`, strongly regularized `MU_ZONE = 2.0` so a single-zone/mono chord collapses identically to `theta_z = 0` — exact parity on all mono `G01` sync controls!). Also test `max_poly = 12` cleanly (reported separately from `C4_eq` if it changes `>= 0.005`).

### 2.3 Selection Rule for `G02-S3a` (Pre-Registered — No Post-Hoc Cherry-Picking!)
Run **`eval_g02_s3a.py`** across:
1. **ALL `G02 Tier A dev` (`36` excerpts)** (incl. `R0_01 == R0_02` scale invariance, `M1`, `M2_04`, `M4`, `M5`, `R0_05` IMD).
2. **ALL `G02 Tier B dev` (`6` mixes, ALL clusters — `~720` frames!)** reporting **raw-MIDI**, **`G02_FAITHFUL_2`**, **`G02_TR4`**, and **`G02_SND`**.
3. **FULL `G01 dev` sync shield (`A1, A2.0, A2.1a, A2.1b, A5 sync, A6a, V11_UNSEEN`)** + **`G01 Tier B dev` (`gt_01/02/06/11`, `G01_FAITHFUL_2`)**.

**Cumulative Promotion Gate:** Start from `C0`; add `C1`, `C2`, `C3`, `C4` sequentially (`C0 -> C0+1 -> C0+1+2 -> C0+1+2+3 -> C0+1+2+3+4`). Accept a step **iff**:
- Total `G01 dev` sync ctrl FP does **NOT** increase by `> 1` excerpt (`<= 2/18` total, preserving `A2.1b = 1.000`, `A5 sync = 1.000`, `A6a >= 0.950`, `V11 >= 0.940`, `R0_05 = 0` IMD, `R0_01 == R0_02` `< 1e-12`).
- Improves **at least two** of `{G02_TIER_B raw Ora, G02_SND Ora, G02_FAITHFUL_2 Ora, G01_FAITHFUL_2 Ora, G02 M1 Ora}` (mean gain `>= +0.005`) with no `> 0.015` drop on any of them.
- **Note:** This is strictly `4` cumulative sequential 1-factor tests on locked equations (zero grid search!). `eval_g02_s3a.py` will run via `@custodian` into `dev_run_s3a/`, submitted for **Entry 048** (at most `1` surgical refinement `S3a_b` if a concrete bug is exposed).

### 2.4 Mandatory `G02-S3a` `--selftest` Invariants (`>= 20/20`, `0` Real Audio)
1. `0` real audio touched + `AST top_calls == []` + `"composition.json"` in `FORBIDDEN`.
2. Sparse `_fit_kronecker_inner` vs frozen `B1` (`max_abs_diff < 1e-10` across `|S| = 0, 1, 2, 4, 6`).
3. Exact `0.5× / 2.0×` degree-`0` gain invariance of `infer_frame_g02s3a` (`max_abs_diff < 1e-12`, identical `S`).
4. Cross-pan `L/R` `+12`, `+19`, `+24` rescue (`36` Left + `48/55/60` Right at `-12 dB` -> all 4 detected!).
5. Single-note `stereo_tremolo_autopan` & `stereo_chorus_wide` & `b3_4gt8` & `stiff_stereo` -> **`0` overtone FPs (`|S| == 1`)**!
6. `gcd(h, 6) == 1` anchor immunity (`38` Left + `50` Right + `57` Right -> `ild_base(38)` stays Left, does NOT get polluted by `57`!).
7. Per-ear `L/R` binaural unmasking (quiet Right note `k=67` masked in `L+R` by loud Left broadband/chord `->` detected!).
8. Neighbor-ring `Mb` rescue (`k=63` with `k=62` loud neighbor and `h2/h3` strong `->` detects `63`, NOT ghost `75`!).
9. Real `-12` sounding fundamental preservation (`k=36` with `+10 dB` `h1` + `k=48` at `0 dB` `->` keeps `36`!).
10. Missing-`h2` `-19` ghost rejection (`k=70` + `-22 dB` `k=51` leak with NO `h2` `->` returns `[70]`, NOT `[51]`!).
11. Saturated fifth IMD `E3 + B3` (`52 + 59`) + exact `f_59 - f_52` at `-14 dB` `->` returns `[52, 59]`, NOT `[40]`!
12. `3`-zone L/C/R EQ mono collapse (`theta_z == 0` on exact mono input) + mismatched dark-Left / bright-Right 2-note separation.
13. Symmetry (`L <-> R` channel swap yields bit-identical `S` and `max_abs_diff < 1e-12` on scores!).

---

## 3. Substage `G02-S3b` Design · Crisp `46 ms` Dual-Clock Onset Anchor + Tracker & Frozen-`S2b` `F1` Integration

*(Implemented ONLY after `G02-S3a` is frozen at Entry 048 — holding winning `S3a` bit-exact `0.000e+00`!)*

1. **Decoupled `10 ms`-Hop `46 ms` `f_b >= 950 Hz` Dual-Clock Onset Backtrack (`#316 H3`, `#317 #3`, `#320 #3`):**
   - Keep `S1b`'s matched-res Bloch-6 residual tracker for **pitch and duration** (`Fr100` won `10/10` real mixes!).
   - For each admitted crisp-attack event (`k`, detected at `t_det`), collect its exclusive upper harmonic bands `B_excl_hi(k) = {b ∈ bmask_harm[k] : S3_CENTERS[b] >= 950 Hz, b ∉ ⋃_{ka != k active} bmask_guard[ka]}` (fallback to `140 ms "mid"` `260–950 Hz` when empty — strictly honoring `#281` #1's `f >= 950 Hz` floor!).
   - Anchor `onset_s` backward across `[t_det - 120 ms, t_det + 20 ms]` at `10 ms` hop onto the first rising edge where `CDOD(tau, B_excl_hi)` & `Δ sqrt(P_fast(tau, B_excl_hi))` crosses its degree-`0` half-max threshold (NOT firing on slow-attack `110 ms` swells like `g2d_02` `Organs/Air` where peak flux rise ratio is shallow!).
   - *Target:* Reclaim `S1b`'s `+0.060` sounding-pitch (`+0.048` raw) `M50 -> M100` Hann-clock lag on crisp-attack mixes (`g2d_01 +0.058`, `g2d_04 +0.077`, `g2d_06 +0.075`, `G01 Tier B +0.048`, `M1_06/07`, `M2_02`).
2. **Rolled-Chord Lockout Release (`g02_s1_observer.py#L912`, `#318 H2`):**
   - Release the `120 ms` (`lock_hops = 6`, `ka < 60`) multi-res lockout when a staggered note `20–100 ms` later shows an independent `h1` `CDOD` spike + `>= +4 dB` jump (preserving `0%` multi-res Hann rise-time overtone cascades!).
3. **Parked `S1b` Surgical Fixes (Entry 043 & 046):**
   - `R0_04` Hall rest (`2/14 -> 0/14`), `A5_18_trap_delay_s` (`2/1 -> 1/1` active-note `180 ms` first tap), `A4_07/08` restrike timing, `R0_06` (`40 ms` `+12` `66` -> `1/1`), `g2d_01 Off50` regression (`0.329` vs `B1 0.434`).
4. **Single Pre-Registered 1-Factor `F1` Integration Check (Entry 046 `#319`):**
   - Using **untouched frozen `g02_s2_clusterer.py` (`cc7f49fa...`)**, compare `{D15, d14, ild_blend, d14+ild_blend, adm}` **once** on the new `G02-S3b` `dev` events (`G02_TIER_A`, `G02_TIER_B`, `G01_TIER_B`, `G01_A6B`) and lock the single winner for `F-006` Pre-Blind SHA-Lock Certification.
5. **Pre-Registered `G02-S3b` End-to-End `dev` Targets (vs `B1` / `S1b`):**
   - `G02 Tier B` raw `M50 >= 0.31` (up from `B1 0.2691 / S1b 0.2798`), **`G02_SND` `M50 >= 0.42`** (up from `S1b 0.3797`), `Fr100 >= 0.41`, `Track-F1 >= 0.27` (up from `B1 0.1302 / S2b+S1b 0.2594`).
   - `G01 Tier B` `M50 >= 0.41` (recovering `S1b 0.3657 -> B1 0.4131+`), `A4 >= 0.72`, `A5 cont >= 0.97` (`0/36` rest), `R0_01 == R0_02` identical events & `S3a` bit-exact `< 1e-12`, `0` `blind_v2` queries.

---

## 4. Expected Timeline & Runtime Budget (CPU-Only)
- `G02-S3a` (`eval_g02_s3a.py`, cached `extract()`, sparse `_fit_kronecker_inner`): **`~3–5 min`** for all `5` sequential cells (`C0..C4`) across `G02 dev (36+6)` + full `G01 dev` sync shield + `gt_01/02/06/11`!
- `G02-S3b` (`eval_g02_dev.py` + `eval_g01_shield.py` + `F1` 5-way check): **`~10–14 min`** (via `@custodian`).
- Zero `blind_v2` queries until Entry 049 closure + formal `F-006` SHA-lock certification -> ONE-SHOT `G02 blind_v2` -> Entry 050 Final `G02` Closure!
