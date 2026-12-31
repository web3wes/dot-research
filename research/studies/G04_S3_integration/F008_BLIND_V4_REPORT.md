# `F-008` / `G04 blind_v4` Immutable Evaluation Report — **`PASS (promote B3)`**

> **IMMUTABLE RECORD · `2026-12-18 04:28 UTC` · `G04 blind_v4` PERMANENTLY RETIRED (`0 -> 1`, `retries = 0`)**
> - **Authority:** `F008_PRE_BLIND_LOCK.md` (`v1.1`, `52,919 B`, `233 L`, SHA-256 `83be966fe00819e9df85816e1865b815d73381b10ce59b306c626e3466dfefd2`), `eval_g04_blind_v4.py` (`v1.1`, `143,600 B`, `2,700 L`, SHA-256 `47b38f7c4ac675018c688837a74c41652a4bb7eb2e3a5d25f8624f4089ae5f77`), Entry 070 (`DIRECTOR_LOG.md:L4480–4488`), Entry 071 (`DIRECTOR_LOG.md:L4493–4589`, unanimous `6/6` `GO`, `v10` independence `CLEAN`, committed at `r71-branch-g @ 25f2df7` / `dot-workspace @ d278d5c` prior to opening `blind_v4`).
> - **Execution & Custody:** Strictly single, CPU-only, live & uncached (`T1.1` & `T1.5` structurally absent) run executed exclusively by `@custodian` (`#559`, **`CUSTODY CLEAR`**, `EXIT_CODE = 0`, `2026-12-18T03:41:03Z -> 04:28:20Z`, `total_wall_s = 2,835.84 s`).
> - **Headline Verdict (`4`-Branch Pre-Registered Rule):** **`PASS (promote B3)`** — **`5/5` Safety (`S1..S5`) · `6/6` Generalization (`G1..G6`) · `6/6` Continuity Floor (`C1..C6`)**.
> - **Governance Notice (Champion Status):** Official champion promotion from frozen **`B2`** (`g02_s3b_observer.py`, `552908cc...`) to **`B3`** (`arm5_g04_s3b_b2_b1_d15` = `s3b_b2_b1__c12`, `g04_s3_observer.py`, `18acc5df...`) takes effect **only upon formal Research Director closure in Entry 072** following independent `5/5` post-blind review (`D-E071-5`).
> - **Prediction Grades (Provisional, Entry 063 Rubric):** **`12 HIT · 4 PARTIAL · 1 FALSIFIED · 0 PENDING`** across `17/17` locked predictions (`14` in `F008_PRE_BLIND_LOCK.md §6` + `3` in `DIRECTOR_LOG.md` Entry 071 `§2`). Official grades are finalized in Entry 072.
> - **Privacy / Zero-Leak Notice:** This report contains zero raw private directory paths, zero numeric seeds, zero patch/engine identifiers, and zero blind-only identities. All numbers below are copied verbatim from `studies/G04_S3_integration/blind_eval_g04_v4/` JSON outputs cleared by `@custodian` (`#559`).

---

## 1. Artifact Registry, Custody & Execution Summary

### 1.1 Emitted `blind_eval_g04_v4/` Artifacts (Strictly `5` Files, `0` Extra, `NF = 0/0/0/0/0`, Leaks `= 0`)

| File (`studies/G04_S3_integration/blind_eval_g04_v4/`) | Bytes | Full SHA-256 |
|---|---:|---|
| `blind_v4_predictions.json` | `1,482,074` | `013c9f4fe6ad582256f61388c9727b9c7f03e99c889d1c48583b758c55df416a` |
| `pre_grade_seal.json` | `6,021` | `04b71a7858417b57a10bbcbbde202dfc6e80ac767dd38b668049e189f3a31571` |
| `g04_blind_v4_results.json` | `1,697,133` | `9ef059d0b029b958375b9b4934a4ce4e372458207cc1c350ba43794b68654282` |
| `recount_receipt.json` | `1,553` | `46bdf899185cf0cfd161f6605303d82a428371dedab71809afae94db40647b79` |
| `blind_v4_retirement_receipt.json` | `2,066` | `81b2389cc41faf44512fde4145a998ee67ff7d969370aa530aae1488a17b44ac` |

### 1.2 Runtime, Environment & Isolation

- **Environment:** `python -I -B`, `__debug__ == True` (`PYTHONOPTIMIZE` unset), `CUDA_VISIBLE_DEVICES=""`, `DISABLE_GPU_DSP="1"`, all `6/6` BLAS/OMP thread vars `"1"`, `--workers 15`, `--worker-timeout-s 7200`, both `--expected-lock-sha` and `--expected-eval-sha` passed and verified pre-launch.
- **Wall Time (`evaluator`):** `cal_wall_s = 35.65 s` | `init_wall_s = 8.49 s` | `phase_a_wall_s = 583.29 s` (per-worker `355.36–590.17 s` across `15` workers) | `phase_b_oracle_wall_s = 2,198.97 s` (`4` oracles + `min_run >= 2` across all `12` `TB` mixes) | **`total_wall_s = 2,835.84 s`** (`launcher = 2,837.36 s`).
- **Disk (`C:` free):** `67.863 GB` dec pre-run, `71.960 GB` dec post-run (`68.666 GB` dec / `63.950 GiB` bin post-audit).
- **Seal & Retirement Chain:**
  - `pre_grade_seal.json` (`2026-12-18T03:51:33Z`, `targets_opened = false`): `predictions_sha256` exact match to `blind_v4_predictions.json` (`013c9f4f...`).
  - `blind_v4_retirement_receipt.json` (`2026-12-18T04:28:20Z`): `status = PERMANENTLY_RETIRED`, `blind_v4_queries_opened = 1`, `permanently_retired = true`, `retries = 0`.
  - `recount_receipt.json` (`2026-12-18T04:28:20Z`): `status = VERIFIED`, `verified = true`, `all_checks_pass = true`, `items_ok = true`, `controls_present_18 = true`, `splits_ok = true`, `sha_pre_eq_post = true` (`41` tracked files), `pre_grade_seal_match = true`, `recount_mismatches = 0`, `zero_leak_hits = 0`, `nonfinite_count = 0`.
- **Integrity & Cache Verification (`#559`):**
  - `41/41` tracked `PRE == POST == DISK` (including `10/10` frozen observer modules, `g04_s3_observer.py` `18acc5df...`, `F008_PRE_BLIND_LOCK.md` `83be966f...`, `eval_g04_blind_v4.py` `47b38f7c...`, `4/4` original `G04` seals still at `opened = 0, permanently_retired = False`, `8/8` prior `G01–G03` receipts untouched).
  - `82/82` `G04 blind_v4` (`56` TA + `26` TB) `PRE == POST` exact `sha256 + mtime_ns` digest `814370d35e6c098bf267c33b1915acb925af78db5007b354039ec6d7705c31b1`.
  - `0` `__pycache__` / `*.pyc` in `studies/G04_S3_integration/`.
  - `retired_blind_queries = 0`, `enrollment_files_touched = 0`, `bank_files_touched = 0`, `t11_reuse_disabled = true`, `t15_proxy_cache_disabled = true`.
  - `manifest_splits_checked = {"manifest_a": "blind_v4", "manifest_b": "blind_v4"}`.
  - `counts_observed` (`11/11` exact): `n_ta = 56`, `n_tb = 12`, `total_tb_gt = 2,001`, `n_tb_faithful = 5`, `n_tb_native = 6`, `n_tb_varispeed = 6`, `n_tb_short_med_rel = 6`, `n_tb_tight_pan = 2`, `n_tb_crisp_atk = 10`, `n_tb_crisp_rel80 = 0`, `n_controls = 18`.
  - **Independent Custodian clean-room recount (`D-E071-3` / `O7`):** `0` mismatches across `arm1_b1`, `arm2_b2_c1v2_d15`, `arm3_g3s2_f3_frame_d15`, `arm5_g04_s3b_b2_b1_d15` (plus `arm4_s3_0_ref_d15` `all_12` cross-check) and every `S1..S5`, `G1..G6`, `C1..C6` clause and `4`-branch verdict under canonical `round(float(np.mean(vs)), 4)`.
    - *Exact IEEE-754 midpoint note (`arm3_g3s2_f3_frame_d15.all_12.off50_snd = 0.0565`):* The `12` stored 4-dp per-item values sum exactly to `0.6786` (`0.6786 / 12 = 0.05655`). `np.mean` pairwise float64 yields `0.056549999999999996 -> 0.0565` (matches stored JSON), whereas naive left-to-right Python `sum/12` yields `0.05655000000000001 -> 0.0566`. `G3_off50_snd` is unaffected (`arm5 = 0.0567`).
  - **Zero-leak scan:** `0` hits across all `5` emitted JSONs via both in-script `eval._zero_leak_scan` (incl. `priv_tokens`, `dynamic_secrets`, `patch_name_secrets`, `engine_secrets`, both real numeric `private_seed`s) and independent Custodian `286`-token scan.

---

## 2. Pre-Registered Gate Scorecard (`5/5 S · 6/6 G · 6/6 C_floor`)

Sole promotion-eligible contender: **`a5 = arm5_g04_s3b_b2_b1_d15`** (`s3b_b2_b1__c12`). Baselines: `a1 = arm1_b1` (continuity floor), `a2 = arm2_b2_c1v2_d15` (`B2` incumbent), `a3 = arm3_g3s2_f3_frame_d15` (`G03-S2` companion).

### 2.1 Hard Safety & Custody Invariants (`S1..S5`)

| Gate | Status | Verified Observed Values |
|---|---:|---|
| `S1_custody_and_integrity` | **`PASS`** | `41/41 PRE==POST`, seal match `True`, `items_ok=True`, `controls_present_18=True`, `splits_ok=True`, `seals_unopened_pre=True`, `NF=0`, `leaks=0`, `recount_mm=0`, `retired/enroll/bank=0/0/0`, `t11/t15 disabled=True/True` |
| `S2_scale_inv_r0_and_oracle` | **`PASS`** | `a5 R0_01 == R0_02`: `events_identical=True`, `tracks_exact=True`, `ARI=1.0`, `max_dt_on=0.0`, `max_dt_off=0.0`, `n=3`, `bit_exact=True`; oracles `F3_FRAME=0.0 (bit_exact=True)`, `F3_SKIRT=0.0 (bit_exact=True)`, `same_sign=True` |
| `S3_inv_overlap_dur` | **`PASS`** | `f1_max_inv_delta = 0.0`; `a5 same_pitch_overlaps = 0`, `nonpos_dur_events = 0`, `short_lt_40ms_non_eof = 0`, `short_lt_40ms_events = 0` (cap `<= max(2, 0+1) = 2`) |
| `S4_zero_oracle_k_collapse` | **`PASS`** | `oracle_k_arm5`: **`0` collapses / `17` checked** (`5` `TA M3` [`M3_01, 02, 03, 04, 06`; `M3_05` has `k_gt = 1`] + `12` `TB` `g4b_01..12`) |
| `S5_rest_oct_traps_density` | **`PASS`** | All `11/11` sub-clauses `True` (see `§2.2` below) |

### 2.2 `s5_detail` (Complete `32`-Field Sub-Clause Audit)

| Sub-Clause | Observed (`a5`) | Comparator (`a2` / Cap) | Status / Notes |
|---|---:|---:|---|
| `dedicated_trap` (`R0_03, R0_04, M7_09`) | **`0 / 35`** | `a2 = 0 / 35`, cap `0` | `dedicated_trap_ok = True` (`a1 = 1 / 35` on `R0_04`) |
| `mixed_reverb` dedup (`r0_scale` max-dedup, `7` groups) | **`0 / 51`** (`0 / 58` raw) | `a2 = 0 / 51`, cap `0` | `mixed_reverb_ok = True`, `incumbent_defect = False`, **`absolute_zero_mixed_reverb_readiness = True`**, `rest_per_item_regressions = []` |
| Octave controls (`M6_07 / M6_08 / M7_08`) | **`0 / 0 / 0`** | cap `0 / 0 / 0` | `oct_controls_ok = True` (`other_wrong_pitch_ev = 0`, `oct_halluc_dur_s = 0.0` on all `3`) |
| `M7_06_ctrl_staccato_restrike_no_merge` | **`same_pitch_ev = 6, m50_tp = 6`** | `>= 5` and `>= 5` (`a2 = 3 / 3`) | `m7_06_ok = True` (`m50 = 1.0000` vs `a2 = 0.6667`, `a3 = 0.6667`) |
| `M7_10_ctrl_perc_bleed_sparse` | **`fp_ev = 1`** | `<= a2 = 3` | `m7_10_ok = True`, `m7_10_abs_zero = False` (`1` `wrong_pitch_fp`; `a3 = a4 = 0`) |
| `R0_06_trap_clack_and_tremolo` (`clack_ev`) | **`1`** | `a2 = 1`, cap `2` | `r0_06_clack_ok = True` |
| `R0_06_trap_clack_and_tremolo` (`trem_ev`) | **`2`** | `a2 = 2`, cap `3` | `r0_06_trem_ok = True`, **`r0_06_trem_le_b2 = True`** *(improved vs `3/3` `dev` boundary)* |
| `M3_05_ctrl_linked_stack_1trk` (`k_hat`) | **`1`** | `a2 = 1`, cap `1` | `m3_05_ok = True` (`a1 = 2`) |
| Dynamic `TB all_12` density | `macro = 0.7912`, `micro = 0.6947`, `[0.354, 1.538]` | `macro [0.45, 1.40]`, `micro [0.40, 1.40]`, `min >= 0.275`, `max <= 1.85` | `density_ok = True` (`a2 = [0.325, 1.425]`; `a5` max on `g4b_08`) |

### 2.3 Decoupled Generalization Checks (`G1..G6`, `TA8` Excludes `M4_DIAG`)

| Gate | `a5` | `a2` (`B2`) | `Δ(a5 − a2)` (stored 4-dp) | Threshold vs `a2` | `a3` (`G03-S2`) | `Δ(a5 − a3)` (stored 4-dp) | Threshold vs `a3` | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `G1_all12_m50_snd` | **`0.2488`** | `0.2316` | **`+0.0172`** | `>= +0.0100` | `0.2346` | **`+0.0142`** | `>= 0.0000` | **`PASS`** |
| `G2_faithful5_m50_snd` | **`0.2521`** | `0.2273` | **`+0.0248`** | `>= +0.0150` | `0.2400` | **`+0.0121`** | *(logged)* | **`PASS`** |
| `G3_off50_snd` | **`0.0567`** | `0.0462` | **`+0.0105`** | `>= -0.0050` | `0.0565` | **`+0.0002`** | `>= -0.0100` | **`PASS`** |
| `G4_fr100_snd` | **`0.3810`** | `0.3568` | **`+0.0242`** | `>= 0.0000` | `0.3679` | **`+0.0131`** | `>= -0.0050` | **`PASS`** |
| `G5_track_f1_snd` | **`0.2131`** | `0.1918` | **`+0.0213`** | `>= 0.0000` | `0.2059` | **`+0.0072`** | `>= -0.0050` | **`PASS`** |
| `G6_ta8_m5_m6_m7` (`TA8`) | **`0.8319`** | `0.8067` | **`+0.0252`** | `>= -0.0100` | `0.8118` | **`+0.0201`** | `>= -0.0100` | **`PASS`** |
| └ `G6` `M5` / `M6` / `M7` | `1.0000 / 0.9114 / 0.8372` | `1.0000 / 0.9173 / 0.8025` | `0.0000 / -0.0059 / +0.0347` | `M5 >= 0.85, M6 >= -0.015, M7 >= 0.0` | `1.0000 / 0.8927 / 0.8195` | `0.0000 / +0.0187 / +0.0177` | — | **`PASS`** |

### 2.4 Separate Continuity Floor (`C1..C6` vs `a1 = arm1_b1`)

| Gate | Metric | `a5` | `a1` (`B1`) | `Δ(a5 − a1)` (stored 4-dp) | Status |
|---|---|---:|---:|---:|---:|
| `C1_m50_ge_b1` | `all_12 M50_snd` | `0.2488` | `0.2225` | **`+0.0263`** | **`PASS`** |
| `C2_faithful_ge_b1` | `faithful_5 M50_snd` | `0.2521` | `0.2111` | **`+0.0410`** | **`PASS`** |
| `C3_off50_ge_b1` | `all_12 Off50_snd` | `0.0567` | `0.0325` | **`+0.0242`** | **`PASS`** |
| `C4_fr100_ge_b1` | `all_12 Fr100_snd` | `0.3810` | `0.2865` | **`+0.0945`** | **`PASS`** |
| `C5_track_f1_ge_b1` | `all_12 TrackF1_snd` | `0.2131` | `0.0917` | **`+0.1214`** | **`PASS`** |
| `C6_ta8_ge_b1` | `TA8` | `0.8319` | `0.7510` | **`+0.0809`** | **`PASS`** |

---

## 3. All `16` Scored Arms (`all_12`, `faithful_5`, Density, Tracking & `TA8`)

| Arm ID | Elig? | `M50_snd` | `M50_raw` | `M50_dbl` | `M50_oct` | `Faith_5` | `Off50` | `Fr100` | `TF1_snd` | `ARI_snd` | `idsw` | `sw/TP` | `sw/TP (k≥2, n)` | `exact_k` (`k̄`) | `d_mac / d_mic` `[min, max]` | `d2/d4` (`mic / mac`) | `TA8` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---|---|---:|
| `arm1_b1` | No | `0.2225` | `0.1763` | `0.2324` | `0.3059` | `0.2111` | `0.0325` | `0.2865` | `0.0917` | `0.2951` | `212` | `0.6092` | `0.6092 (12)` | `0/12 (21.33)` | `0.4695 / 0.4118 [0.114, 1.381]` | `1.9880 / 1.8533` | `0.7510` |
| `arm1_b1_k1` | No | `0.2225` | `0.1763` | `0.2324` | `0.3059` | `0.2111` | `0.0325` | `0.2865` | `0.1364` | `0.0833` | `0` | `0.0000` | `None (0)` | `0/12 (1.00)` | `0.4695 / 0.4118 [0.114, 1.381]` | `1.9880 / 1.8533` | `0.7510` |
| **`arm2_b2_c1v2_d15`** | No | `0.2316` | `0.1895` | `0.2510` | `0.3423` | `0.2273` | `0.0462` | `0.3568` | `0.1918` | `0.3235` | `79` | `0.1985` | `0.2153 (10)` | `4/12 (2.25)` | `0.7233 / 0.6362 [0.325, 1.425]` | `1.8147 / 1.8328` | `0.8067` |
| `arm2_s3b` | No | `0.2316` | `0.1895` | `0.2510` | `0.3423` | `0.2273` | `0.0462` | `0.3568` | `0.0964` | `0.1451` | `259` | `0.6508` | `0.6508 (12)` | `0/12 (23.83)` | `0.7233 / 0.6362 [0.325, 1.425]` | `1.8147 / 1.8328` | `0.8067` |
| `arm2_k1` | No | `0.2316` | `0.1895` | `0.2510` | `0.3423` | `0.2273` | `0.0462` | `0.3568` | `0.1383` | `0.0833` | `0` | `0.0000` | `None (0)` | `0/12 (1.00)` | `0.7233 / 0.6362 [0.325, 1.425]` | `1.8147 / 1.8328` | `0.8067` |
| `arm2_b2_no_async_d15` | No | `0.2291` | `0.1898` | `0.2493` | `0.3372` | `0.2246` | `0.0484` | `0.3500` | `0.1959` | `0.4422` | `63` | `0.1658` | `0.1795 (10)` | `4/12 (2.25)` | `0.6641 / 0.5822 [0.293, 1.312]` | `1.8141 / 1.8379` | `0.8112` |
| **`arm3_g3s2_f3_frame_d15`** | No | `0.2346` | `0.1917` | `0.2537` | `0.3496` | `0.2400` | `0.0565` | `0.3679` | `0.2059` | `0.3922` | `60` | `0.1542` | `0.1613 (11)` | `6/12 (2.42)` | `0.6867 / 0.6022 [0.301, 1.350]` | `1.8716 / 1.8854` | `0.8118` |
| `arm3_s3b` | No | `0.2346` | `0.1917` | `0.2537` | `0.3496` | `0.2400` | `0.0565` | `0.3679` | `0.0977` | `0.1362` | `256` | `0.6581` | `0.6581 (12)` | `0/12 (22.75)` | `0.6867 / 0.6022 [0.301, 1.350]` | `1.8716 / 1.8854` | `0.8118` |
| `arm3_k1` | No | `0.2346` | `0.1917` | `0.2537` | `0.3496` | `0.2400` | `0.0565` | `0.3679` | `0.1439` | `0.0833` | `0` | `0.0000` | `None (0)` | `0/12 (1.00)` | `0.6867 / 0.6022 [0.301, 1.350]` | `1.8716 / 1.8854` | `0.8118` |
| `arm4_s3_0_ref_d15` | **NO** | `0.2355` | `0.1931` | `0.2544` | `0.3506` | `0.2398` | `0.0578` | `0.3676` | `0.2054` | `0.3837` | `67` | `0.1701` | `0.1701 (12)` | `6/12 (2.50)` | `0.6982 / 0.6127 [0.305, 1.350]` | `1.8754 / 1.8884` | `0.8153` |
| `arm4_s3b` | No | `0.2355` | `0.1931` | `0.2544` | `0.3506` | `0.2398` | `0.0578` | `0.3676` | `0.1006` | `0.1315` | `260` | `0.6599` | `0.6599 (12)` | `0/12 (23.00)` | `0.6982 / 0.6127 [0.305, 1.350]` | `1.8754 / 1.8884` | `0.8153` |
| `arm4_k1` | No | `0.2355` | `0.1931` | `0.2544` | `0.3506` | `0.2398` | `0.0578` | `0.3676` | `0.1450` | `0.0833` | `0` | `0.0000` | `None (0)` | `0/12 (1.00)` | `0.6982 / 0.6127 [0.305, 1.350]` | `1.8754 / 1.8884` | `0.8153` |
| **`arm5_g04_s3b_b2_b1_d15`** | **YES** | **`0.2488`** | **`0.2021`** | **`0.2700`** | **`0.3670`** | **`0.2521`** | `0.0567` | **`0.3810`** | **`0.2131`** | `0.3992` | `85` | `0.1919` | `0.1919 (12)` | `6/12 (2.58)` | `0.7912 / 0.6947 [0.354, 1.538]` | `1.8576 / 1.8600` | **`0.8319`** |
| `arm5_ild_blend` `[BARRED]` | No | `0.2488` | `0.2021` | `0.2700` | `0.3670` | `0.2521` | `0.0567` | `0.3810` | `0.2149` | `0.3590` | `78` | `0.1761` | `0.1789 (11)` | `6/12 (2.50)` | `0.7912 / 0.6947 [0.354, 1.538]` | `1.8576 / 1.8600` | `0.8319` |
| `arm5_s3b` | No | `0.2488` | `0.2021` | `0.2700` | `0.3670` | `0.2521` | `0.0567` | `0.3810` | `0.1114` | `0.1417` | `293` | `0.6614` | `0.6614 (12)` | `0/12 (24.67)` | `0.7912 / 0.6947 [0.354, 1.538]` | `1.8576 / 1.8600` | `0.8319` |
| `arm5_k1` | No | `0.2488` | `0.2021` | `0.2700` | `0.3670` | `0.2521` | `0.0567` | `0.3810` | `0.1566` | `0.0833` | `0` | `0.0000` | `None (0)` | `0/12 (1.00)` | `0.7912 / 0.6947 [0.354, 1.538]` | `1.8576 / 1.8600` | `0.8319` |

### 3.1 Extended `all_12` Companions (`6` Core Arms; `total_gt = 2,001`)

| Arm | `pred / TP` | `micro P / R` | `macro P / R` | `R50_ftrk` | `med` | `LOO [min, med, max]` | `M100` (`ΔM50`) | `oct_gap` (`snd / raw`) | `lag50` (`abs / sgn ms`) | `cap_ora` (`rom / mor`) | `cap_dbl` (`rom / mor`) | `ARI (k≥2)` | `TA7` |
|---|---:|---|---|---|---|---|---:|---|---|---|---|---:|---:|
| `arm1_b1` | `824 / 348` | `.4223 / .1739` | `.3916 / .1856` | `0.2170` | `0.2082` | `[.1846, .2239, .2428]` | `0.2456 (+0.0231)` | `.0834 / .1296` | `15.3 / +12.8` | `.5304 / .4814` | `.5130 / .4851` | `0.2951` | `0.7445` |
| `arm2_b2` | `1273 / 398` | `.3126 / .1989` | `.2959 / .2090` | `0.2397` | `0.2255` | `[.1942, .2322, .2517]` | `0.2732 (+0.0416)` | `.1107 / .1528` | `11.1 / +5.675` | `.5574 / .5130` | `.5580 / .5271` | `0.3881` | `0.8073` |
| `arm2_no_async` | `1165 / 380` | `.3262 / .1899` | `.3071 / .2006` | `0.2354` | `0.2139` | `[.1890, .2304, .2489]` | `0.2682 (+0.0391)` | `.1081 / .1474` | `11.15 / +5.6` | `.5513 / .4994` | `.5542 / .5194` | `0.5307` | `0.8117` |
| `arm3_g3s2` | `1205 / 389` | `.3228 / .1944` | `.3040 / .2082` | `0.2354` | `0.2240` | `[.1938, .2356, .2550]` | `0.2760 (+0.0414)` | `.1150 / .1579` | `11.1 / +7.95` | `.5345 / .4982` | `.5407 / .5110` | `0.4278` | `0.8107` |
| `arm4_s3_0_ref` | `1226 / 394` | `.3214 / .1969` | `.3026 / .2105` | `0.2367` | `0.2232` | `[.1956, .2366, .2560]` | `0.2782 (+0.0427)` | `.1151 / .1575` | `11.35 / +7.975` | `.5366 / .5004` | `.5422 / .5128` | `0.3837` | `0.8107` |
| **`arm5_s3b_b2_b1`** | **`1390 / 443`** | **`.3187 / .2214`** | **`.3001 / .2350`** | **`0.2667`** | **`0.2489`** | **`[.2108, .2488, .2705]`** | **`0.2920 (+0.0432)`** | `.1182 / .1649` | `11.9 / +7.1` | **`.5693 / .5308`** | **`.5753 / .5498`** | `0.3992` | **`0.8311`** |

*(On all `6` core arms: `m50_snd_mean_of_4dp == m50_snd`, `same_pitch_overlaps = 0`, `nonpos_dur_events = 0`, `short_lt_40ms_events = 0 / 0`, `R0_01 == R0_02` `bit_exact = True` with `max_dt_on = max_dt_off = 0.0`.)*

---

## 4. Open-Loop Oracles (`4` Solvers + `min_run >= 2`)

| Oracle | `all_12 snd_f1` (`snd_dbl`) | `minrun2 all_12` (`dbl`) | `raw_f1` | `P / R` | `AUROC / PRAUC` | `oct_f1` | `ftrk_rec` | `faithful_5` | `native` | `varispeed` | `2trk / 3trk / 4trk` | `R0 max_abs_diff` |
|---|---:|---:|---:|---|---|---:|---:|---:|---:|---:|---|---:|
| `C0_B1` | `0.4195 (0.4530)` | `0.4046 (0.4378)` | `0.3673` | `.5081 / .3875` | `.8324 / .4092` | `0.7064` | `0.4294` | `0.4734` | `0.4181` | `0.4209` | `.3661 / .4715 / .4209` | `5.5511e-17` |
| `C1_v2` | `0.4155 (0.4498)` | `0.3981 (0.4325)` | `0.3623` | `.5096 / .3813` | `.8302 / .4072` | `0.7061` | `0.4256` | `0.4720` | `0.4126` | `0.4185` | `.3638 / .4643 / .4185` | `2.7756e-17` |
| `F3_FRAME` | **`0.4389`** `(0.4692)` | `0.4197 (0.4494)` | `0.3755` | `.5299 / .4046` | `.8278 / .4134` | `0.7119` | `0.4380` | `0.4873` | **`0.4340`** | `0.4438` | **`.3944`** `/ .4892 / .4331` | `0.0` (exact) |
| **`F3_SKIRT`** | `0.4371` **`(0.4694)`** | **`0.4198 (0.4511)`** | **`0.3762`** | `.5244 / .4046` | **`.8327 / .4165`** | **`0.7137`** | **`0.4424`** | **`0.4886`** | `0.4297` | **`0.4444`** | `.3851 /` **`.4911 / .4350`** | `0.0` (exact) |

*(All `4/4` oracles recorded **`0` octave hallucination frames** on all `3` of `M6_07`, `M6_08`, `M7_08`, and `same_sign = True` on `R0` scale invariance.)*

**Key representation-vs-observer finding:** Both `F3` oracles beat `C1_v2` cleanly (`F3_SKIRT - C1_v2 = +0.0216`, `F3_FRAME - C1_v2 = +0.0234`). Between the two `F3` variants, `F3_SKIRT` edges `F3_FRAME` on `AUROC`, `PRAUC`, `raw_f1`, `snd_dbl_f1`, `oct_f1`, `faithful_trk_rec`, `min_run >= 2` (`0.4198` vs `0.4197`), `faithful_5`, `varispeed`, `3trk`, and `4trk`, while trailing by `-0.0018` on `all_12 snd_f1` because `F3_FRAME` leads `2trk` (`0.3944` vs `0.3851`, notably `g4b_02` `0.1931` vs `0.1671` and `g4b_07` `0.3888` vs `0.3786`). Yet closed-loop `arm5` beats `arm4` by **`+0.0133`** `M50_snd` while capture jumps `0.5366 -> 0.5693` (`+0.0327`). Thus **`G04-S3`'s closed-loop `B2 + B1` asynchronous-onset recovery and `S7b` admission — not a higher raw frame ceiling — drove nearly the entire unseen lift over `G03-S2` / `arm4`.**

---

## 5. All `28` `Tier B` Slices & `12` Per-Item Mixes (`6` Core Arms)

### 5.1 All `28` Slices (`M50_snd`)

| Slice | `n` | `a1_b1` | `a2_b2` | `a2_na` | `a3_g3` | `a4_s30` | **`a5_s3b`** | `Δ(a5−a2)` | `Δ(a5−a3)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `all_12` | `12` | `0.2225` | `0.2316` | `0.2291` | `0.2346` | `0.2355` | **`0.2488`** | **`+0.0172`** | **`+0.0142`** |
| `native_s0` | `6` | `0.2570` | `0.2670` | `0.2663` | `0.2692` | `0.2683` | **`0.2781`** | `+0.0111` | `+0.0089` |
| `varispeed_s_ne0` | `6` | `0.1881` | `0.1962` | `0.1918` | `0.2001` | `0.2028` | **`0.2195`** | **`+0.0233`** | **`+0.0194`** |
| `vs_neg` | `3` | `0.1861` | `0.1936` | `0.1993` | `0.2001` | `0.2032` | **`0.2072`** | `+0.0136` | `+0.0071` |
| `vs_pos` | `3` | `0.1900` | `0.1988` | `0.1843` | `0.2002` | `0.2023` | **`0.2317`** | **`+0.0329`** | **`+0.0315`** |
| `faithful_mixes` | `5` | `0.2111` | `0.2273` | `0.2246` | `0.2400` | `0.2398` | **`0.2521`** | **`+0.0248`** | **`+0.0121`** |
| `tight_pan` | `2` | `0.1309` | `0.1745` | `0.1643` | `0.1512` | `0.1551` | **`0.1768`** | `+0.0023` | **`+0.0256`** |
| `tight_pan_nat` | `1` | `0.1277` | `0.1656` | `0.1509` | `0.1500` | `0.1495` | `0.1562` | `-0.0094` | `+0.0062` |
| `tight_pan_vs` | `1` | `0.1340` | `0.1834` | `0.1778` | `0.1525` | `0.1607` | **`0.1974`** | `+0.0140` | **`+0.0449`** |
| `short_med_rel_T` (`≤250 ms`) | `6` | `0.3413` | `0.3385` | `0.3424` | `0.3542` | `0.3551` | **`0.3742`** | **`+0.0357`** | **`+0.0200`** |
| `short_med_rel_F` (`>250 ms`) | `6` | `0.1038` | `0.1247` | `0.1158` | `0.1151` | `0.1160` | `0.1234` | `-0.0013` | `+0.0083` |
| `crisp_rel80_T` | `0` | — | — | — | — | — | `{"n": 0}` | — | — |
| `crisp_rel80_F` | `12` | `0.2225` | `0.2316` | `0.2291` | `0.2346` | `0.2355` | **`0.2488`** | `+0.0172` | `+0.0142` |
| `crisp_atk_T` (`≤40 ms`) | `10` | `0.2658` | `0.2726` | `0.2705` | `0.2721` | `0.2732` | **`0.2913`** | **`+0.0187`** | **`+0.0192`** |
| `crisp_atk_F` (`>40 ms`) | `2` | `0.0065` | `0.0265` | `0.0218` | `0.0474` | `0.0469` | `0.0360` | `+0.0095` | `-0.0114` |
| `nat_x_short_T` | `3` | `0.4453` | `0.4421` | `0.4511` | `0.4440` | `0.4426` | **`0.4678`** | **`+0.0257`** | **`+0.0238`** |
| `nat_x_short_F` | `3` | `0.0687` | `0.0919` | `0.0816` | `0.0943` | `0.0939` | `0.0885` | `-0.0034` | `-0.0058` |
| `vs_x_short_T` | `3` | `0.2374` | `0.2350` | `0.2337` | `0.2644` | `0.2675` | **`0.2806`** | **`+0.0456`** | **`+0.0162`** |
| `vs_x_short_F` | `3` | `0.1388` | `0.1574` | `0.1499` | `0.1359` | `0.1381` | **`0.1583`** | `+0.0009` | **`+0.0224`** |
| `2trk` (`gt=429`) | `4` | `0.2017` | `0.2075` | `0.2068` | `0.2454` | `0.2431` | `0.2422` | `+0.0347` | `-0.0032` |
| `3trk` (`gt=790`) | `4` | `0.2009` | `0.2258` | `0.2175` | `0.2160` | `0.2203` | **`0.2437`** | `+0.0179` | **`+0.0277`** |
| `4trk` (`gt=782`) | `4` | `0.2650` | `0.2615` | `0.2629` | `0.2425` | `0.2431` | `0.2604` | `-0.0011` | **`+0.0179`** |
| `arch_1` (dry `2trk`) | `2` | `0.3969` | `0.3885` | `0.3917` | `0.4435` | `0.4392` | **`0.4484`** | **`+0.0599`** | `+0.0049` |
| `arch_2` (wet slow-atk `2trk`) | `2` | `0.0065` | `0.0265` | `0.0218` | `0.0474` | `0.0469` | `0.0360` | `+0.0095` | `-0.0114` |
| `arch_3` (`3trk`) | `2` | `0.2711` | `0.2771` | `0.2707` | `0.2808` | `0.2856` | **`0.3106`** | **`+0.0335`** | **`+0.0298`** |
| `arch_4` (tight-pan `3trk`) | `2` | `0.1309` | `0.1745` | `0.1643` | `0.1512` | `0.1551` | **`0.1768`** | `+0.0023` | **`+0.0256`** |
| `arch_5` (`4trk`) | `2` | `0.3561` | `0.3500` | `0.3646` | `0.3382` | `0.3403` | **`0.3635`** | `+0.0135` | **`+0.0253`** |
| `arch_6` (slow-rel `4trk`) | `2` | `0.1739` | `0.1729` | `0.1611` | `0.1467` | `0.1459` | `0.1573` | `-0.0156` | `+0.0106` |

### 5.2 Per-Track-Count Density Balance (`2trk / 3trk / 4trk`, Micro / Macro)

| Arm | `2trk` (`d_mac / d_mic`) | `3trk` (`d_mac / d_mic`) | `4trk` (`d_mac / d_mic`) | `d2 / d4` (`mic`) | `d2 / d4` (`mac`) |
|---|---:|---:|---:|---:|---:|
| `arm1_b1` | `0.7250 / 0.7296` | `0.2922 / 0.2835` | `0.3912 / 0.3670` | `1.9880` | `1.8533` |
| `arm2_b2` | `1.0735 / 1.0233` | `0.5105 / 0.4975` | `0.5857 / 0.5639` | `1.8147` | `1.8328` |
| `arm2_no_async` | `0.9943 / 0.9464` | `0.4570 / 0.4443` | `0.5410 / 0.5217` | `1.8141` | `1.8379` |
| `arm3_g3s2` | `1.0300 / 0.9837` | `0.4840 / 0.4709` | `0.5463 / 0.5256` | `1.8716` | `1.8854` |
| `arm4_s3_0_ref` | `1.0420 / 0.9953` | `0.5008 / 0.4861` | `0.5518 / 0.5307` | `1.8754` | `1.8884` |
| **`arm5_s3b_b2_b1`** | `1.1770 / 1.1259` | `0.5637 / 0.5481` | `0.6328 / 0.6061` | `1.8576` | `1.8600` |

### 5.3 All `12` Per-Item `Tier B` Mixes (`g4b_01..g4b_12`)

| ID | Arch | `k` | Shift | `GT` | Flags (`f/ca/sm/tp`) | `rel ms` | `a1` | `a2` | `a2_na` | `a3` | `a4` | **`a5`** | `Δ(5−2)` | `Δ(5−3)` | `a5 M100` | `a5 Fr100` | `a5 Off50` | `a5 TF1` | `a5 pred (d)` | `k̂` | `sw/TP` | `Ora (C1 / F3F / F3S)` |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---|
| `g4b_01` | `1` | `2` | `0` | `105` | `1/1/1/0` | `90.0` | `0.6400` | `0.6426` | `0.6695` | `0.6835` | `0.6750` | `0.6667` | `+0.0241` | `-0.0168` | `0.6742` | `0.4762` | `0.1742` | `0.6667` | `159 (1.514)` | `2` | `2/88` | `.6364 / .6349 / .6321` |
| `g4b_02` | `2` | `2` | `0` | `104` | `0/0/0/0` | `287.5` | `0.0129` | `0.0428` | `0.0328` | `0.0842` | `0.0833` | `0.0622` | `+0.0194` | `-0.0220` | `0.1036` | `0.1350` | `0.0104` | `0.0518` | `89 (0.856)` | `2` | `1/6` | `.1439 / .1931 / .1671` |
| `g4b_03` | `3` | `3` | `0` | `197` | `0/1/1/0` | `155.0` | `0.2796` | `0.2675` | `0.2500` | `0.2549` | `0.2606` | **`0.3168`** | **`+0.0493`** | **`+0.0619`** | `0.3665` | `0.3596` | `0.0994` | `0.2795` | `125 (0.635)` | `3` | `16/51` | `.3587 / .4116 / .4035` |
| `g4b_04` | `4` | `3` | `0` | `246` | `1/1/0/1` | `400.0` | `0.1277` | `0.1656` | `0.1509` | `0.1500` | `0.1495` | `0.1562` | `-0.0094` | `+0.0062` | `0.1742` | `0.4995` | `0.0300` | `0.0901` | `87 (0.354)` | `2` | `6/26` | `.5622 / .5672 / .5752` |
| `g4b_05` | `5` | `4` | `0` | `164` | `0/1/1/0` | `92.5` | `0.4164` | `0.4161` | `0.4337` | `0.3935` | `0.3923` | `0.4198` | `+0.0037` | **`+0.0263`** | `0.4956` | `0.4592` | `0.0641` | `0.3557` | `179 (1.091)` | `3` | `19/72` | `.4982 / .5043 / .5064` |
| `g4b_06` | `6` | `4` | `0` | `219` | `0/1/0/0` | `400.0` | `0.0656` | `0.0673` | `0.0610` | `0.0488` | `0.0488` | `0.0471` | `-0.0202` | `-0.0017` | `0.0539` | `0.2458` | `0.0135` | `0.0404` | `78 (0.356)` | `2` | `0/7` | `.2760 / .2928 / .2939` |
| `g4b_07` | `1` | `2` | `+4` | `140` | `1/1/1/0` | `107.1` | `0.1538` | `0.1345` | `0.1140` | `0.2034` | `0.2034` | **`0.2302`** | **`+0.0957`** | **`+0.0268`** | `0.2778` | `0.2432` | `0.0714` | `0.2460` | `112 (0.800)` | `2` | `2/29` | `.3115 / .3888 / .3786` |
| `g4b_08` | `2` | `2` | `-4` | `80` | `1/0/0/0` | `398.5` | `0.0000` | `0.0103` | `0.0108` | `0.0106` | `0.0106` | `0.0099` | `-0.0004` | `-0.0007` | `0.0493` | `0.3677` | `0.0000` | `0.0197` | `123 (1.538)` | `3` | `0/1` | `.3633 / .3606 / .3625` |
| `g4b_09` | `3` | `3` | `-2` | `176` | `0/1/1/0` | `168.4` | `0.2625` | `0.2866` | `0.2914` | `0.3067` | `0.3106` | `0.3045` | `+0.0179` | `-0.0022` | `0.3940` | `0.4690` | `0.0657` | `0.2030` | `159 (0.903)` | `3` | `15/51` | `.4500 / .4928 / .4910` |
| `g4b_10` | `4` | `3` | `+2` | `171` | `1/1/0/1` | `356.4` | `0.1340` | `0.1834` | `0.1778` | `0.1525` | `0.1607` | **`0.1974`** | `+0.0140` | **`+0.0449`** | `0.2318` | `0.4620` | `0.0515` | `0.1116` | `62 (0.363)` | `3` | `5/23` | `.4864 / .4851 / .4948` |
| `g4b_11` | `5` | `4` | `-1` | `206` | `0/1/1/0` | `215.9` | `0.2958` | `0.2840` | `0.2956` | `0.2830` | `0.2884` | **`0.3072`** | `+0.0232` | **`+0.0242`** | `0.3735` | `0.4205` | `0.0723` | `0.2530` | `126 (0.612)` | `3` | `17/51` | `.4223 / .4245 / .4264` |
| `g4b_12` | `6` | `4` | `+1` | `193` | `0/1/0/0` | `377.6` | `0.2823` | `0.2786` | `0.2612` | `0.2446` | `0.2429` | `0.2676` | `-0.0110` | **`+0.0230`** | `0.3099` | `0.4338` | `0.0282` | `0.2394` | `91 (0.472)` | `3` | `2/38` | `.4775 / .5108 / .5132` |

*(Flags: `f = is_faithful_mix`, `ca = is_crisp_attack <= 40 ms`, `sm = is_short_med_release <= 250 ms`, `tp = is_tight_pan`. Note `g4b_01..06` are `112.0 BPM, 16.00 s`; `g4b_07` `141.11 BPM, 12.70 s`; `g4b_08` `88.89 BPM, 20.16 s`; `g4b_09` `99.78 BPM, 17.96 s`; `g4b_10` `125.71 BPM, 14.25 s`; `g4b_11` `105.71 BPM, 16.95 s`; `g4b_12` `118.66 BPM, 15.10 s`.)*

### 5.4 Aggregate `sounding_class` Recall (Zero Patch/Engine IDs; All `6` Core Arms)

| Arm | `faithful_0` (`1,321` notes, `23` trk) | `octave_doubled_0_m12` (`150` notes, `4` trk) | `transposed_m12` (`261` notes, `5` trk) | `transposed_p12` (`269` notes, `4` trk) |
|---|---:|---:|---:|---:|
| `arm1_b1` | `249` (`0.1885`) | `17` (`0.1133`) | `58` (`0.2222`) | `24` (`0.0892`) |
| `arm2_b2` | `282` (`0.2135`) | `26` (`0.1733`) | `62` (`0.2375`) | `28` (`0.1041`) |
| `arm2_no_async` | `275` (`0.2082`) | `25` (`0.1667`) | `54` (`0.2069`) | `26` (`0.0967`) |
| `arm3_g3s2` | `274` (`0.2074`) | `25` (`0.1667`) | `56` (`0.2146`) | `34` (`0.1264`) |
| `arm4_s3_0_ref` | `276` (`0.2089`) | `26` (`0.1733`) | `57` (`0.2184`) | `35` (`0.1301`) |
| **`arm5_s3b_b2_b1`** | **`313` (`0.2369`)** | **`28` (`0.1867`)** | **`63` (`0.2414`)** | **`39` (`0.1450`)** |

### 5.5 Paired Comparisons (`14/14` Pre-Registered Pairs; `n = 12`, Exact Two-Tail/One-Tail Binomial `p` Dropping Ties)

| Comparison | `W / T / L` | `p1_notie` | `p2_notie` | `mean_diff` (raw mean) |
|---|---:|---:|---:|---:|
| `arm5_vs_arm2_m50_snd` | `8 / 0 / 4` | `0.193848` | `0.387695` | `+0.0172` |
| `arm5_vs_arm3_g3s2_m50_snd` | `7 / 0 / 5` | `0.387207` | `0.774414` | `+0.0142` |
| `arm5_vs_arm1_m50_snd` | `10 / 0 / 2` | **`0.019287`** | **`0.038574`** | `+0.0262` |
| `arm5_vs_arm4_s3_0_ref_m50_snd` | `7 / 0 / 5` | `0.387207` | `0.774414` | `+0.0133` |
| `arm5_vs_no_async_m50_snd` | `8 / 0 / 4` | `0.193848` | `0.387695` | `+0.0197` |
| `arm4_vs_arm3_g3s2_m50_snd` | `4 / 3 / 5` | `0.746094` | `1.000000` | `+0.0009` |
| `no_async_vs_arm2_m50_snd` | `5 / 0 / 7` | `0.806152` | `0.774414` | `-0.0026` |
| `arm5_vs_arm2_tf1_snd` | `9 / 0 / 3` | `0.072998` | `0.145996` | `+0.0212` |
| `arm5_vs_arm3_g3s2_tf1_snd` | `7 / 0 / 5` | `0.387207` | `0.774414` | `+0.0072` |
| `arm5_vs_arm1_tf1_snd` | `11 / 0 / 1` | **`0.003174`** | **`0.006348`** | `+0.1214` |
| `arm5_vs_arm2_off50_snd` | `9 / 1 / 2` | **`0.032715`** | `0.065430` | `+0.0105` |
| `arm5_vs_arm3_g3s2_off50_snd` | `3 / 1 / 8` | `0.967285` | `0.226562` | `+0.0002` |
| `arm5_vs_arm2_fr100_snd` | `10 / 0 / 2` | **`0.019287`** | **`0.038574`** | `+0.0241` |
| `arm5_vs_arm3_g3s2_fr100_snd` | `9 / 0 / 3` | `0.072998` | `0.145996` | `+0.0131` |

---

## 6. `Tier A` (`56` Excerpts), `18` Controls, `M7_07` & Internal Counters

### 6.1 `Tier A` by Tier (`M50`, `6` Core Arms)

| Tier | `n` | `a1_b1` | `a2_b2` | `a2_na` | `a3_g3` | `a4_s30` | **`a5_s3b`** | `Δ(a5−a2)` | `Δ(a5−a3)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `M1` | `8` | `0.4436` | `0.4833` | `0.5432` | `0.5793` | `0.5793` | **`0.6248`** | **`+0.1415`** | **`+0.0455`** |
| `M2` | `6` | `0.7881` | `0.8873` | `0.8873` | `0.8873` | `0.8873` | `0.8873` | `0.0000` | `0.0000` |
| `M3` | `6` | `0.8569` | `0.8829` | `0.8807` | `0.8751` | `0.8751` | **`0.9036`** | **`+0.0207`** | **`+0.0285`** |
| `M4` | `4` | `0.4468` | `0.5972` | `0.6375` | `0.5572` | `0.5572` | **`0.6074`** | `+0.0102` | **`+0.0502`** |
| `M4_DIAG` *(non-gating)* | `2` | `0.6945` | `0.7084` | `0.7084` | `0.7084` | `0.7084` | `0.6250` | `-0.0834` | `-0.0834` |
| `M5` | `4` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `0.0000` | `0.0000` |
| `M6` | `8` | `0.8748` | `0.9173` | `0.8496` | `0.8927` | `0.8927` | `0.9114` | `-0.0059` | **`+0.0187`** |
| `M7` | `12` | `0.7964` | `0.8025` | `0.8083` | `0.8195` | `0.8473` | `0.8372` | **`+0.0347`** | **`+0.0177`** |
| `R0` | `6` | `0.8016` | `0.8833` | `0.8833` | `0.8833` | `0.8833` | `0.8833` | `0.0000` | `0.0000` |
| **`TA8` (excl. `M4_DIAG`)** | `8 tiers` | `0.7510` | `0.8067` | `0.8112` | `0.8118` | `0.8153` | **`0.8319`** | **`+0.0252`** | **`+0.0201`** |

### 6.2 All `18` Controls + `M7_07` (`a5` vs `a2` / `a3` / `a4` / `a1`)

| Excerpt ID | `GT` | `a1` | `a2` (`B2`) | `a3` (`G03-S2`) | `a4` | **`a5`** | Key `a5` Control Field |
|---|---:|---:|---:|---:|---:|---:|---|
| `M1_08_ctrl_2trk_mod_bed_only` | `5` | `0.4000` | `0.3636` | `0.3636` | `0.3636` | `0.3636` | `tp=2, fp=4 (0 wrong_pitch, 4 frag)` |
| `M2_04_ctrl_hold_under_release` | `2` | `0.6667` | `0.6667` | `0.6667` | `0.6667` | `0.6667` | `quiet_note_max_end_s = 0.0` (all arms) |
| `M3_02_ctrl_center_pan_timbre` | `8` | `0.7778` | `0.8235` | `0.8235` | `0.8235` | `0.8235` | `k_hat = 1/2` (`a1 = 5/2`) |
| `M3_05_ctrl_linked_stack_1trk` | `6` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | **`1.0000`** | `k_hat = 1/1` (`a1 = 2/1`) |
| `M5_01_trap_slapback_mono_180ms` | `1` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `pred = 1` |
| `M5_02_trap_slapback_pingpong_375ms` | `1` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `pred = 1` |
| `M6_07_ctrl_bright_single_no_oct` | `2` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | **`1.0000`** | `oct_halluc_ev = 0`, `dur = 0.0` |
| `M6_08_ctrl_solo_then_chord_no_oct` | `5` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | **`1.0000`** | `oct_halluc_ev = 0`, `dur = 0.0` |
| `M7_06_ctrl_staccato_restrike_no_merge` | `6` | `0.8000` | `0.6667` | `0.6667` | `1.0000` | **`1.0000`** | `same_pitch_ev = 6, m50_tp = 6` (`a2/a3 = 3/3`) |
| `M7_07_strum_colocated_octaves` *(non-ctrl)* | `6` | `0.6000` | `0.4000` | `0.4444` | `0.4444` | `0.4000` | `exact_frac = "2/5"` (`a2 = "2/5"`, `a3/a4 = "4/9"`) |
| `M7_08_ctrl_single_pluck_no_oct_async` | `4` | `0.8571` | `0.7500` | `0.7500` | `0.7500` | `0.7500` | `oct_halluc_ev = 0`, `dur = 0.0` |
| `M7_09_ctrl_dry_rest_post_rt60` | `2` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `rest_fp = 0 / 7` |
| `M7_10_ctrl_perc_bleed_sparse` | `4` | `0.6667` | `0.7273` | `1.0000` | `1.0000` | `0.8889` | `fp_ev = 1 (wrong_pitch=1)` vs `a2=3, a3/a4=0` |
| `R0_01_scale_05x_3trk_plate` | `5` | `0.5714` | `0.7500` | `0.7500` | `0.7500` | `0.7500` | `rest_fp = 0 / 7`, `pred = 3`, `k_hat = 2/3` |
| `R0_02_scale_20x_3trk_plate` | `5` | `0.5714` | `0.7500` | `0.7500` | `0.7500` | `0.7500` | `rest_fp = 0 / 7`, bit-exact to `R0_01` |
| `R0_03_trap_plate_rest` | `2` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `rest_fp = 0 / 14` |
| `R0_04_trap_hall_rest` | `2` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `rest_fp = 0 / 14` (`a1 = 1 / 14`) |
| `R0_05_trap_fifth_tube_imd` | `2` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `pred = 2`, `k_hat = 1/1` |
| `R0_06_trap_clack_and_tremolo` | `2` | `0.6667` | `0.8000` | `0.8000` | `0.8000` | `0.8000` | `clack_ev = 1, trem_ev = 2` (`a2 = 1 / 2`) |

### 6.3 Notable `Tier A` Excerpt Movers (`a5` vs `a2` / `a3`)

- **Largest gains:** `M7_06` (`+0.3333` vs `a2/a3`, `0.6667 -> 1.0000`), `M1_02_3trk_binaural_m12dB` (`+0.2667` vs `a2`, `+0.2471` vs `a3`, `0.3333/0.3529 -> 0.6000`), `M1_05_3trk_electromech_clav_m6dB` (`+0.3059` vs `a2`, `-0.0441` vs `a3`, `0.7059`), `M4_01_dense_10nps_buscomp` (`+0.1879` vs `a2`, `+0.0982` vs `a3`, `0.7879`), `M1_06` (`+0.1810` vs `a2`, `0.7143`), `M1_04_3trk_center_m12dB` (`+0.1636` vs `a2`, `+0.1000` vs `a3`, `0.8000`), `M1_07_4trk_dense_overlap` (`+0.1547` vs `a2`, `+0.0616` vs `a3`, `0.5833`), `M6_01` (`+0.1429` vs `a2`, `1.0000`), `M3_03` (`+0.1231` vs `a2/a3`, `0.9231`), `M7_12_dense_4trk_6poly` (`+0.0924` vs `a2`, `+0.0336` vs `a3`, `0.8571`).
- **Notable declines (preserved for `G05`):**
  - `M6_02_oct_double_m12dB`: `0.6667` (`a3/a4/a5`) vs `0.8571` (`a1/a2`, `-0.1904`, `pred = 2` vs `3` of `4` GT — inherited from `F3_FRAME`).
  - `M7_05_swell_vib_chorale`: `0.4000` (`a3/a4/a5`, `pred = 6` of `4` GT, `Fr100 = 0.8527`) vs `0.5714` (`a1/a2`, `pred = 3`, `Fr100 = 0.6909`, `-0.1714` — inherited from `F3_FRAME` over-splitting slow vibrato swells).
  - `M4_06_diag_glide_vibrato` *(non-gating)*: `0.5000` (`a5`, `pred = 2` of `2` GT, `Fr100 = 0.6400`) vs `0.6667` (`a2/a3/a4`, `pred = 1`, `Fr100 = 0.6667`, `-0.1667` — `1` extra misaligned event from `B1/B2`).
  - `M4_03_param_orch_brass_strings`: `0.3529` (`a5`, `pred = 13` of `4` GT, `Fr100 = 0.9091`) — recovers `+0.1029` over `a3/a4 = 0.2500` (`pred = 12`, `Fr100 = 0.8214`), but still `-0.1471` below `a2 = 0.5000` (`pred = 4`, `Fr100 = 0.7358`) due to sustained-brass onset fragmentation.
  - `M7_10_ctrl_perc_bleed_sparse`: `0.8889` (`1` `wrong_pitch_fp`, `+0.1616` vs `a2 = 0.7273` [`3` FP], `-0.1111` vs `a3/a4 = 1.0000` [`0` FP]).

### 6.4 `arm5` Internal Proxy & Tracker Counters

- `tracker_s3_counters_arm5`: `n_r4_s7b_admit = 133`, `n_r4_s7b_am_cd_rej = 0`, `n_d1_res_fm = 0`, `n_d2_s8_rescue = 0`.
- `proxy_diagnostics_arm5["all"]` (`68` items): `n_calls = 1,808`, `n_async_nov_forwarded = 1,125`, `n_max_poly_overrides = 577`, `min_max_poly_seen = 1`, `n_shortlist_gt10 = 596`, `n_v6_proj_calls = 577`, `n_v6_proj_bands = 258,781`, `n_proxy_cache_hits = 0`, `n_proxy_cache_misses = 0`, `n_silent_queries = 0`, `n_causal_refits = 0`, `n_extra_* = 0`.
- `proxy_diagnostics_arm5["tb"]` (`12` mixes): `n_calls = 1,377`, `n_async_nov_forwarded = 837`, `n_max_poly_overrides = 520`, `min_max_poly_seen = 1`, `n_shortlist_gt10 = 506`, `n_v6_proj_calls = 520`, `n_v6_proj_bands = 230,044`, `n_proxy_cache_hits = 0`, `n_proxy_cache_misses = 0`.

---

## 7. `dev -> blind_v4` Shrinkage, Counterexamples & `G05` Implications

### 7.1 `dev -> blind_v4` Shrinkage Comparison (`M50_snd` / `TA8`)

| Metric | `G04 dev` (`all_8`) | `G04 dev` naive `(4,4,4)/12` | `G04 blind_v4` (`all_12`) | Shift vs `all_8` |
|---|---:|---:|---:|---:|
| `arm2_b2` (`B2`) `M50_snd` | `0.2233` | `0.2424` | `0.2316` | `+0.0083` |
| `arm3_g3s2` (`G03-S2`) `M50_snd` | `0.2517` | `0.2854` | `0.2346` | `-0.0171` |
| `arm5_s3b_b2_b1` `M50_snd` | `0.2754` | `0.3043` | `0.2488` | `-0.0266` |
| `Δ(a5 − B2)` `M50_snd` | `+0.0521` | `+0.0619` | **`+0.0172`** | `33%` retention (`28%` vs naive) |
| `Δ(a3 − B2)` `M50_snd` | `+0.0284` | `+0.0430` | **`+0.0030`** | `11%` retention |
| `Δ(a5 − G03-S2)` `M50_snd` | `+0.0237` | `+0.0189` | **`+0.0142`** | `60%` retention (`75%` vs naive) |
| `Δ(a5 − B2)` `faithful` `M50_snd` | `+0.0818` | — | **`+0.0248`** | `30%` retention |
| `Δ(a5 − B2)` `TA8` | `+0.0218` | — | **`+0.0252`** | **`+0.0034` (expanded)** |

### 7.2 Primary Scientific Takeaways & Honest Limits

1. **Unseen generalization verified, with modest `n = 12` statistical power:** `arm5` clears all `17/17` pre-registered gate clauses (`5/5 S, 6/6 G, 6/6 C_floor`), leads `B2` on every headline metric (`all_12`, `faithful_5`, `Off50`, `Fr100`, `TF1`, `ARI`, `TA8`, `idsw/TP`, `exact_k`), leads `B2` by `+0.0234` on median `M50_snd` (`0.2489` vs `0.2255`) and `+0.0166` on `LOO_min` (`0.2108` vs `0.1942`), and gains **more** on `varispeed` (`+0.0233` vs `B2`) than `native` (`+0.0111`). However, at `n = 12`, paired sign-test `p1` on `M50_snd` is `0.1938` vs `B2` (`8/0/4`) and `0.3872` vs `G03-S2` (`7/0/5`), while `Fr100_snd` (`10/0/2, p1 = 0.0193`) and `Off50_snd` (`9/1/2, p1 = 0.0327`) vs `B2` reach nominal `p1 < 0.05`.
2. **Envelope sharpness dominates track count (`3×` gap):** `short_med_rel_T` (`<= 250 ms`, `6` mixes) reaches `0.3742` (`+0.0357` vs `B2`, capture `0.7911`), whereas `short_med_rel_F` (`> 250 ms`, `6` mixes) collapses to `0.1234` (`-0.0013` vs `B2`, capture `0.3076`). **All `4/4` of `arm5`'s `M50_snd` losses to `B2` (`g4b_04, g4b_06, g4b_08, g4b_12`) sit in `short_med_rel_F` (`rel_ms >= 377.6 ms`).**
3. **Strongest counterexample (`Arch 2` slow-attack wet mixes, esp. `g4b_08`):** `g4b_08` (`2trk`, `shift = -4`, `80` GT, `rel = 398.5 ms`, `crisp_attack = False`) achieves `Fr100_snd = 0.3677` (matching its `0.3625` `F3_SKIRT` oracle!), yet `M50_snd = 0.0099` (`1` TP / `80` GT, `123` pred, `d = 1.538 = dens_max`) and `M100_snd = 0.0493`. The frame solver recovers the pitches, but the event-onset localizer cannot place slow-attack smeared onsets within `±50–100 ms` and over-fragments into `123` short detections. This exact same mechanism drags `2trk M50_snd` (`0.2422`) below `3trk` (`0.2437`) and `4trk` (`0.2604`), falsifying `Mu-F008-P3`.
4. **Long-release `4trk` / tight-pan `3trk` under-density wall:** `d2_over_d4_micro = 1.8576` persists; `g4b_06` (`Arch 6`, `4trk`, `400 ms`, `0.0471`, `-0.0202` vs `B2`, `d = 0.356`) and `g4b_04` (`Arch 4`, tight-pan `3trk`, `400 ms`, `0.1562`, `-0.0094` vs `B2`, `d = 0.354`, `ARI = -0.0332`) show severe onset suppression (`cap = 0.1603` and `0.2716`). Notice `g4b_04` has `Fr100_snd = 0.4995` vs oracle `0.5752` — again, pitch frames are present while event onset triggers are suppressed!
5. **`Off50_snd` vs `G03-S2` parity is mean-dominated, not median-dominated:** `arm5` edges `G03-S2` `0.0567` vs `0.0565` (`+0.0002`), yet loses `3W / 1T / 8L` on `Off50_snd` (carried by `g4b_03 +0.0275`, `g4b_07 +0.0206`, `g4b_10 +0.0246`).
6. **`idsw/TP` improved over `B2` (unexpected bonus):** Raw switches rose `79 -> 85` (`+6`), but `TP` rose `398 -> 443` (`+45`), lowering `idsw/TP` from `0.1985` (`B2`) to **`0.1919`** (`k_hat >= 2`: `0.2153 -> 0.1919`), with `0` `k_hat = 1` collapses (`12/12` mixes `k_hat >= 2`). Still `0.0377` above `G03-S2 = 0.1542`. Barred diagnostic `arm5_ild_blend` logs `TF1 = 0.2149` and `idsw/TP = 0.1761` at `-0.0402` `ARI` (strictly barred from promotion; `G05` clue only).

---

## 8. Provisional `17/17` Prediction Grading Table (Entry 063 Strict-Falsifier Rubric)

*(Sources: `F008_PRE_BLIND_LOCK.md §6 L219–232` for `14` specialist/custodian predictions; `DIRECTOR_LOG.md` Entry 071 `§2 L4545–4547` for `D-F008-P1..P3`. Stored 4-dp scalars unless marked integer. Rule: any triggered explicit/canonical falsifier -> **`FALSIFIED`**; all clauses hit with no falsifier -> **`HIT`**; otherwise -> **`PARTIAL`**. Tally: **`12 HIT · 4 PARTIAL · 1 FALSIFIED · 0 PENDING`**; official grades confirmed in Entry 072.)*

| ID | Author | Provisional Grade | Triggered Falsifiers | Exact Clause Audit (Misses / Key Observed Values) |
|---|---|---:|---|---|
| `C-F008-P1` | Custodian | **`HIT`** | None | All clauses verified in `#559`: `41/41 PRE==POST`, `82/82` digest match, `4/4` seals & `8/8` prior receipts untouched, seal match `True`, retirement `opened=1/retired=True/retries=0`, `0` bank/enroll/retired, `0` cache hits, `0` leaks. |
| `C-F008-P2` | Custodian | **`HIT`** | None | All clauses verified in `#559`: `items_ok=True` (`11/11`), `controls_present_18=True`, splits `blind_v4`, `recount_mm=0` (in-proc + independent `arm1/2/3/5`), `S2=True`, `f1_inv=0.0`, `NF=0`, `verified=True`, `crisp_rel80_T={"n":0}`. |
| `P-F008-P1` | Perceiver | **`PARTIAL`** | None | `S1..S4=True`, `a5−a3=+0.0142 >= +0.0050`, `a5 >= a1, a4`, `F3_SKIRT > C1_v2`. **Missed `3`:** `a5−a2 = +0.0172` (not in `[0.0250, 0.0850]`), `w52 = 8/12` (not `>= 9/12`), `faith a5−a2 = +0.0248` (not `>= +0.0250`). |
| `P-F008-P2` | Perceiver | **`HIT`** | None | `ded=0`, `mix=0 <= 1`, `mix_ok=True`, `oct=0/0/0`, `M7_06=6/6`, `M7_10=1 <= 3`, `trem=2 ∈ {2,3}`, `M3_05=1`, `G6=True`, `TA8 0.8319 >= 0.8067`. |
| `P-F008-P3` | Perceiver | **`HIT`** | None | `TF1−a2=+0.0213 >= +0.0200`, `Fr100−a2=+0.0242 >= +0.0150`, `ARI−a2=+0.0757 >= +0.0300`, `d2/d4=1.8576 ∈ [1.6,3.2]`, dense gain `+0.0456 > 2×(−0.0032)=−0.0064`, `sw/TP=0.1919 <= 0.2800`. |
| `A-F008-P1` | Acoustician | **`HIT`** | None | `S1..S4=True`, `ded=0`, `oct=0/0/0`, `M7_06=6/6` & `1.0000 >= 0.6667`, `M7_10=1 <= 3`, `clack=1 <= 2`, `trem=2 <= 3`, `F3_SKIRT−C1_v2=+0.0216 >= +0.0100`. |
| `A-F008-P2` | Acoustician | **`HIT`** | None | `a5=0.2488 ∈ [0.22,0.34]`, `a5−a2=+0.0172 >= +0.0150`, `faith−a2=+0.0248 >= +0.0200`, `a5 >= a3`, `w52=8 >= 8`, `C1=True`, `G4=True`, `G5=True`. |
| `A-F008-P3` | Acoustician | **`HIT`** | None | `G3=True`, `G6=True`, `arch_1=0.4484 > arch_2=0.0360`, `3t_gain=+0.0277 > 2t_gain=−0.0032`, `d2/d4=1.8576 ∈ [1.2,3.0]` & `< a1 (1.9880)`, `d_mac=0.7912 ∈ [0.45,1.40]`, `sw/TP=0.1919 <= 0.3000`. |
| `Mu-F008-P1` | Musician | **`HIT`** | None | `a5=0.2488 ∈ [0.24,0.38]`, `a5−a2=+0.0172 ∈ [0.015,0.095]`, `a5 >= a3`, `a5−a4=+0.0133 >= +0.005`, `a5 >= a1`, `faith−a2=+0.0248 >= +0.020`, `TF1−a2=+0.0213 >= +0.015`, `Fr100 >= a2`, `Off50 >= a2−0.005` & `a3−0.010`, `w52=8 >= 8`. |
| `Mu-F008-P2` | Musician | **`HIT`** | None | `ded=0`, `mix=0`, `oct=0/0/0`, `M7_06=6/6` & `6 > 3`, `M7_10=1 <= 3`, `M3_05=1`, `clack=1`, `trem=2 ∈ {2,3}`, `TA8 >= a2`, `M7−a2=+0.0347 >= +0.015`, `M7_07 0.4000 >= 0.4000`, `am_cd/d1/d2=0/0/0`, `admit=133 >= 40`. |
| `Mu-F008-P3` | Musician | **`FALSIFIED`** | **`a5 2trk m50_snd <= a5 4trk m50_snd` (`0.2422 <= 0.2604`)** | Slow-attack `Arch 2` (`0.0360`) pulled `2trk` below `3trk` (`0.2437`) and `4trk` (`0.2604`). Also missed `2t > 3t`, `d_mic` monotonicity (`1.1259 > 0.5481 < 0.6061`), and `sw/TP > a2` (`0.1919 < 0.1985`). |
| `Math-F008-P1` | Mathematician | **`HIT`** | None | `verified=True`, `S1..S5=5/5`, `R0` bit-exact, `ora_r0 < 1e-12`, `f1_inv=0.0`, `ora_k=0`, all `S5` control clauses hit. |
| `Math-F008-P2` | Mathematician | **`HIT`** | None | All `12/12` clauses hit (`a5=0.2488`, `a5−a2=+0.0172`, `w52=8`, `a5−a3=+0.0142`, `a5−a4=+0.0133`, `faith−a2=+0.0248`, `Off50−a2=+0.0105`, `Fr100−a2=+0.0242`, `TF1−a2=+0.0213`, `TA8=0.8319`, `C1 & C5=True`). |
| `Math-F008-P3` | Mathematician | **`PARTIAL`** | None | `11/12` clauses hit (`F3_SKIRT−C1_v2=+0.0216`, `F3_SKIRT−F3_FRAME=−0.0018`, `cap_rom=0.5693`, `\|a2_na−a2\|=0.0025`, `idsw 85 > 79`, `sw/TP=0.1919`, `ARI >= a2`, `d_mac/d_mic`, `am_cd/d1/d2=0`, verdict `PASS`). **Missed `1`:** `n_r4_s7b_admit = 133` (not `>= 200`; above `< 50` falsifier). |
| `D-F008-P1` | Director | **`HIT`** | None | `5/5 S`, `M7_10 = 1 <= 1`, `trem = 2 <= 3`, `R0` bit-exact, `f1_inv = 0.0`, `ora_k = 0`, `41/41`, `0` leaks/recount_mm/cache_hits. |
| `D-F008-P2` | Director | **`PARTIAL`** | None | `a5=0.2488`, `w52=8`, `a5−a3=+0.0142`, `TA8−a2=+0.0252`, `6/6 C_floor`, verdict `PASS (promote B3)`. **Missed `2`:** `a5−a2 = +0.0172` (not `>= +0.0250`), `faith−a2 = +0.0248` (not `>= +0.0300`). |
| `D-F008-P3` | Director | **`PARTIAL`** | None | `F3_SKIRT−C1_v2=+0.0216`, `F3_SKIRT=0.4371`, `F3_FRAME > C1_v2`, `d2/d4=1.8576`, `TF1−a2=+0.0213`, `Fr100−a2=+0.0242`. **Missed `3`:** `sw/TP−a2 = −0.0066` (not `>= +0.0100`; better than predicted), `faithful_0 − oct_dbl = +0.0502` (not `>= +0.1000`), `faithful_0 − p12 = +0.0919` (not `>= +0.1000`). |
