# `G03 blind_v3` Final Evaluation Report (`F-007` · ONE-SHOT · PERMANENTLY RETIRED)

- **Date:** `2026-12-17 UTC` (completed `2026-12-17T14:48:29Z`; pre-grade seal `2026-12-17T14:37:36Z`)
- **Status:** **`VERIFIED · CLEARED FOR RELEASE · PERMANENTLY RETIRED (`0 -> 1`, `0` retries)`**
- **Official Pre-Registered Headline Verdict:** **`FAIL (keep B2)`** *(strictly enforced — zero post-hoc goalpost moving, zero retries, zero switching off `D15`; frozen `B2` [`g02_s3b_observer.py` + `g02_s3_observer.py` + `g02_s2_clusterer.py`] remains the official branch champion)*
- **Sole Headline Candidate Arm:** `arm3_g3s2_f3_frame_d15` (`F3_FRAME_CFG` + `S3b-3b WINNER_CFG` + `S2b D15`, zero-shot, zero-bank, CPU-only, degree-`0` gain-invariant)
- **Authority:** `F007_PRE_BLIND_LOCK.md` (`17,652 B`, `48ee9dcf5899714ba2183abf315a2c491cf09caf5d85f77bbb534edb39f18aae`), `eval_g03_blind_v3.py` (`73,762 B`, `b4beb613f07b228aa6c113ef1089c9367410c4a493a90673586364e4b1072d2d`), Director Entry 058 (`#426`), Director Entry 059 (`#433`, unanimous `5/5` certification), Custodian Clearance (`#435`).
- **Execution:** `EXIT=0`, `1,418.09 s` script wall (`1,419.42 s` wrapper; init `41.24 s`, Phase A `722.43 s`, Phase B `649.46 s`), `15` spawned CPU workers, `python -I -B` (`__debug__=True`, `PYTHONOPTIMIZE` absent, `CUDA_VISIBLE_DEVICES=""`, `DISABLE_GPU_DSP="1"`, `OMP/OPENBLAS/MKL/NUMEXPR/VECLIB/BLIS="1"`, `PYTHONHASHSEED="0"`, `PYTHONUTF8="1"`), `C:` free `85.461 -> 85.457 GB` dec (`85.455 GB` custodian post-check, `>= 10.0 GB`).
- **Scope:** `60` sealed unseen items — `44` Tier A (`M1:8, M2:6, M3:6, M4:4, M4_DIAG:2, M5:4, R0:6, M6:8`, `48 kHz <f8`, `scale=1.0`) + `16` Tier B (`g3b_01..16`, `44.1 kHz`, `scale=8388608.0`, `2,373` GT notes, `8` native `s=0` + `8` varispeed `s≠0`, `6/16` `100%`-faithful [`837` GT], `8/16` crisp release, `48` tracks: `faithful_0: 34 [1,613]`, `octave_doubled_0_m12: 7 [303]`, `octave_doubled_0_p12: 1 [27]`, `transposed_m12: 3 [113]`, `transposed_p12: 3 [317]`). **Permanently retired** (`blind_v3_queries_opened: 1`, `permanently_retired: true`, `retries: 0`).

---

## 1. Executive Summary — Strict Verdict vs. Scientific Mechanism

**Governance verdict:** **`FAIL (keep B2)`** (`4/5` safety `S1..S5`, `4/6` generalization `G1..G6`). Under `F-007 §5.3`, any failure of `S1..S5` mandates `FAIL (keep B2)`. Even if `S5` had passed, `G1` and `G6` missed their `arm1_b1`-relative thresholds, which would have yielded `PARTIAL (keep B2)` — **not** `promote B3`. We do not move goalposts. `B2` stays the official champion, and `G03 blind_v3` is permanently sealed/retired (`0 -> 1`).

**Why the scientific signal is nevertheless decisive — the two distinct effects:**

1. **`F3_FRAME` genuinely beat `B2` (`C1_v2`) everywhere on unseen data — including the first blind oracle win over `C0_B1`:**
   - **Phase B Oracle (`all_16 snd`):** `C0_B1 = 0.4334`, `C1_v2 = 0.4330`, **`F3_FRAME = 0.4507` (`+0.0173` vs `max(C0_B1, C1_v2)`, `10/0/6` vs `C0_B1`, `9/0/7` vs per-mix `max`)**. *(First frame representation in the branch to beat `C0_B1` on a blind split; `C1_v2` had lost `0/8` on `G02 blind_v2` and tied `8/16` `−0.0004` here.)*
   - **Closed-loop `arm3` vs `arm2` (`B2`):** `arm3` cleared **all `6/6` `arm2`-relative `G`-sub-clauses** and improved every headline axis: `all_16 M50_snd` `0.3150 -> 0.3314` (**`+0.0164`**, `WTL = 12/1/3`, `p₁ = 0.0176`, `p₂ = 0.0352`), `faithful_6` `0.3735 -> 0.3896` (**`+0.0161`**, `WTL = 5/1/0`), `M50_raw` `0.2878 -> 0.2993` (`+0.0115`), `M50_oct_sec` `0.4247 -> 0.4385` (`+0.0138`), `Off50_snd` `0.1056 -> 0.1115` (`+0.0059`), `Fr100_snd` `0.3547 -> 0.3613` (`+0.0066`), `TrackF1_snd` `0.2696 -> 0.2801` (`+0.0105`, switches `131 -> 103`, `ARI 0.5547 -> 0.6009`, `exact_k 5/16 -> 6/16`), `TA7` `0.7957 -> 0.8002` (`+0.0045`; `M1` **`0.5675 -> 0.6475`, `+0.0800`, `6/1/0`**), and **`10/11` TB slices** (only dip: `4trk −0.0017`).
   - **`async_*` non-confound confirmed unseen:** `arm2_b2_no_async_d15 = 0.3133` vs `arm2 = 0.3150` (`−0.0017`, `6/0/10`), and `arm3` beat `no_async` **`+0.0181` (`13/0/3`, `p₁ = 0.0106`)**.
   - **Locked `D15` beat diagnostic `ild_blend`:** `0.2801` vs `0.2769` (`exact_k 6/16` vs `5/16`).

2. **All three gate failures stem from (a) a pre-existing `S3b`/`B2` plate-reverb tail defect, (b) `B2` itself falling behind `B1` on unseen `native_s0` / `2trk` mixes, and (c) a genuine `F3` slow-swell/strum regression on `M4_02`–`M4_03`:**
   - **`S5` (`FAIL` — `rest_fp = 8/54` vs hard `0/54`):** Occurred across `M2_06_overlap_rel_plate_m8dB` (`4/6`: spurious retrigger pitch `50 @ 1.91–2.29 s` in the plate tail), `R0_01_scale_05x_3trk_plate` (`2/7`: pitch `54` held to `1.89 s` vs `arm1` `1.57 s`, `+320 ms` overhang), and `R0_02_scale_20x_3trk_plate` (`2/7`, identical). **`arm2 == arm3` event lists are 100% bit-identical (`True`) on all `3` excerpts** (`arm2_no_async` also `8/54`; `arm1_b1` had `2/54` on `R0_04_trap_hall_rest`, where `arm2`/`arm3` had `0`). `F3` introduced **zero** rest FPs. All other `S5` sub-clauses passed (`M6_07/08 = 0/0`, `R0_06 clack_ev = 1`, `M3_05 k_hat = 1`, density inside bounds).
   - **`G1` (`FAIL` — `arm3 − arm1 = +0.0160 < +0.0200`, missed by `−0.0040`; unrounded `+0.016081`):** `arm3 − arm2 = +0.0164 >= +0.0100` **PASSED**, but on `blind_v3` **`B2` (`0.3150`) actually trailed `B1` (`0.3154`, `−0.0004`)** — losing `5/8` (winning only `3/8`) on `native_s0` (`0.3039` vs `0.3182`, `−0.0143`), `faithful_6` (`0.3735` vs `0.3862`, `−0.0127`), and `2trk` (`0.2517` vs `0.2780`, `−0.0263`), unlike `dev` where `B2` led `B1` by `+0.0544`.
   - **`G6` (`FAIL` — `TA7 − arm1 = +0.0199 < +0.0200`, missed by `−0.0001`; unrounded `+0.019882`, genuine miss, not IEEE-754 dust):** `arm3 − arm2 = +0.0045` (`PASS`), `M5 = 1.0000` (`PASS`), `M6 − arm2 = +0.0096` (`PASS`). The `−0.0001` miss came from **`M4` dipping `0.6772 -> 0.6269` (`−0.0503`)** on two genuine `F3` regressions: `M4_02_param_acoustic_guitar_strum` (`−0.1011`, dropped upper strum notes `65` and `53` above `41`) and `M4_03_param_orch_brass_strings` (`−0.1000`, fragmented slow-swelling pitch `63` into **8** `40–100 ms` stutter slices `0.35–1.91 s` while boosting `Fr100` `0.7184 -> 0.8246`, `+0.1062`!).
   - **Real `F3` trade-offs to preserve for `G04`:** `4trk` `−0.0017` (`g3b_06 −0.0060`, `g3b_14 −0.0145`, lowest capture ratios `0.513–0.619`), `M4_02` `−0.1011`, `M4_03` `−0.1000`, `M3_04` `−0.0467`, `M6_06` `−0.0662`, and `octave_doubled_0_m12` recall `−0.0396` (`82 -> 70 / 303`) traded against `faithful_0` `+0.0080` (`574 -> 587`) and `transposed_p12` `+0.0378` (`47 -> 59 / 317`).

---

## 2. Custody, Cryptographic Receipts & Emitted Artifacts

| Check / Artifact | Verified Value |
|---|---|
| `recount_receipt.json` status | **`VERIFIED`** (`all_checks_pass=true`, `sha_pre_eq_post=true [19/19]`, `pre_grade_seal_match=true`) |
| `nonfinite_count` / `zero_leak_hits` | **`0`** / **`0`** (independent custodian scan: `0` exact/static/engine/`wb8`, `0` `wb5`, `0` unsanitized `g3b_`) |
| Independent clean-room recount | **`recount_mismatches = 0`** (from-scratch `scipy.optimize.linear_sum_assignment` `arm3 M50_snd = 0.3314`, exact counts `44 / 16 / 2,373 / 6`, `R0_01 == R0_02` `n=3`) |
| `enrollment_files_touched` / `bank_files_touched` | **`0`** / **`0`**; retired `G01` & `G02` blind splits untouched |
| `f1_max_inv_delta` / `oracle_k_arm3` | **`0.0`** / **`0/21` collapses** (`16 TB + 5 TA M3` with `k_gt >= 2`) |
| Retirement state (`blind_v3_retirement_receipt.json`) | `PERMANENTLY_RETIRED`, `blind_v3_queries_opened=1`, `permanently_retired=true`, `retries=0` |
| Original seal receipts (`PRE == POST`, untouched) | `g03_seal_a`: `01a19524a99e461173547b5ee6febef08ce41a2e3644b6549e4b1daa60b09adb`; `g03_seal_b`: `242b17c407f7f5a76d424d1093357b892502ba4417276ac864195d2cf09a20c5`; `g02_seal_a`: `bd260e0814ee4dce4793196c2b07682575705e5256f0389babfa3331fc2dcfd4`; `g02_seal_b`: `ba0ea1ade7da6ddc60e3d9fa1cc825d1ff221d221542a3ba7c664a982a024299` |
| `blind_v3_predictions.json` | `1,264,025 B` · `9f9b9e3196f49eabf2905e446120cb3e5b0f5c9c0dd2192ac6c0ad9d7b339199` |
| `pre_grade_seal.json` (`targets_opened=false`) | `2,684 B` · `fbc6cfe45eb725061513b8a432cd8faab7715264b576a12601a5409805975104` |
| `g03_blind_v3_results.json` | `600,884 B` · `e7e42e63bd938b9b7c27a3a1cad6e5bf9cd48f78f841ef3a67ea343d80677f71` |
| `recount_receipt.json` | `1,202 B` · `ab82184c37061d0cd062768439f882aa4c68d17ce9a721fab6514cbbdf4b4d1e` |
| `blind_v3_retirement_receipt.json` | `1,354 B` · `2436ed36700067a3a9f2140c58a5bb9da5f5a3d05038df7af218240464a02251` |

**Verified `F-007 §5.1` Counts & Control IDs (`44` Tier A rows):** `n_ta = 44`, `n_tb = 16`, `total_tb_gt_notes = 2,373`, `n_tb_faithful = 6`. All `8` key control/trap IDs present and exact: `M1_08_ctrl_2trk_mod_bed_only`, `M2_04_ctrl_hold_under_release`, `M3_02_ctrl_center_pan_timbre`, `M3_05_ctrl_linked_stack_1trk`, `M6_07_ctrl_bright_single_no_oct`, `M6_08_ctrl_solo_then_chord_no_oct`, `R0_01_scale_05x_3trk_plate` / `R0_02_scale_20x_3trk_plate`, `R0_06_trap_clack_and_tremolo` (plus `R0_03_trap_plate_rest`, `R0_04_trap_hall_rest`, `R0_05_trap_fifth_tube_imd`, `M5_01_trap_slapback_mono_180ms`, `M5_02_trap_slapback_pingpong_375ms`).

---

## 3. Complete `10`-Arm Headline Table (`Tier B all_16`, `2,373` GT & `Tier A`, `44`)

| Arm | Role | `M50_snd` | `faith_6` | `R50_fTrk` | `M50_raw` | `M50_dbl` | `M50_oct` | `oct_gap` | `M100_snd` | `lag` | `Off50_snd` | `Fr100_snd` | `TF1_snd` | `TF1_raw` | `sw` | `ARI` | `exact_k` | `k̂/k` | `cap (r/m)` | `pred` | `dens [min, max]` | `TA7` | `rest_fp` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---|---:|---:|
| **`arm1_b1`** | Cont. base | `0.3154` | `0.3862` | `0.3794` | `0.2939` | `0.3315` | `0.4161` | `0.1007` | `0.3405` | `0.0251` | `0.0937` | `0.3127` | `0.1307` | `0.1241` | `423` | `0.1748` | `0/16` | `25.50/3` | `0.7277/0.7291` | `1,721` | `0.818 [0.262, 2.168]` | `0.7803` | `2/54` |
| `arm1_b1_k1` | `[DIAG]` | `0.3154` | `0.3862` | `0.3794` | `0.2939` | `0.3315` | `0.4161` | `0.1007` | `0.3405` | `0.0251` | `0.0937` | `0.3127` | `0.1751` | `0.1726` | `0` | `0.1250` | `0/16` | `1.00/3` | `0.7277/0.7291` | `1,721` | `0.818 [0.262, 2.168]` | `0.7803` | `2/54` |
| **`arm2_b2_c1v2_d15`** | **Prim. base** | `0.3150` | `0.3735` | `0.4062` | `0.2878` | `0.3392` | `0.4247` | `0.1097` | `0.3506` | `0.0356` | `0.1056` | `0.3547` | `0.2696` | `0.2448` | `131` | `0.5547` | `5/16` | `3.12/3` | `0.7275/0.7289` | `2,058` | `0.996 [0.331, 2.277]` | `0.7957` | `8/54` |
| `arm2_s3b` | `[DIAG]` | `0.3150` | `0.3735` | `0.4062` | `0.2878` | `0.3392` | `0.4247` | `0.1097` | `0.3506` | `0.0356` | `0.1056` | `0.3547` | `0.1264` | `0.1167` | `467` | `0.1824` | `0/16` | `26.69/3` | `0.7275/0.7289` | `2,058` | `0.996 [0.331, 2.277]` | `0.7957` | `8/54` |
| `arm2_k1` | `[DIAG]` | `0.3150` | `0.3735` | `0.4062` | `0.2878` | `0.3392` | `0.4247` | `0.1097` | `0.3506` | `0.0356` | `0.1056` | `0.3547` | `0.1779` | `0.1724` | `0` | `0.0625` | `0/16` | `1.00/3` | `0.7275/0.7289` | `2,058` | `0.996 [0.331, 2.277]` | `0.7957` | `8/54` |
| `arm2_b2_no_async_d15` | `[DIAG]` | `0.3133` | `0.3814` | `0.3991` | `0.2875` | `0.3386` | `0.4179` | `0.1047` | `0.3480` | `0.0348` | `0.1043` | `0.3502` | `0.2610` | `0.2455` | `110` | `0.5055` | `5/16` | `2.88/3` | `0.7235/0.7167` | `1,898` | `0.916 [0.314, 2.030]` | `0.7842` | `8/54` |
| **`arm3_g3s2_f3_frame_d15`** | **SOLE CAND.** | **`0.3314`** | **`0.3896`** | **`0.4187`** | **`0.2993`** | **`0.3579`** | **`0.4385`** | `0.1070` | **`0.3637`** | `0.0322` | **`0.1115`** | **`0.3613`** | **`0.2801`** | **`0.2542`** | **`103`** | **`0.6009`** | **`6/16`** | `3.06/3` | **`0.7353/0.7323`** | `1,937` | `0.945 [0.326, 2.089]` | **`0.8002`** | `8/54` |
| `arm3_ild_blend` | `[DIAG]` | `0.3314` | `0.3896` | `0.4187` | `0.2993` | `0.3579` | `0.4385` | `0.1070` | `0.3637` | `0.0322` | `0.1115` | `0.3613` | `0.2769` | `0.2518` | `97` | `0.5866` | `5/16` | `3.00/3` | `0.7353/0.7323` | `1,937` | `0.945 [0.326, 2.089]` | `0.8002` | `8/54` |
| `arm3_s3b` | `[DIAG]` | `0.3314` | `0.3896` | `0.4187` | `0.2993` | `0.3579` | `0.4385` | `0.1070` | `0.3637` | `0.0322` | `0.1115` | `0.3613` | `0.1393` | `0.1317` | `458` | `0.2149` | `0/16` | `25.12/3` | `0.7353/0.7323` | `1,937` | `0.945 [0.326, 2.089]` | `0.8002` | `8/54` |
| `arm3_k1` | `[DIAG]` | `0.3314` | `0.3896` | `0.4187` | `0.2993` | `0.3579` | `0.4385` | `0.1070` | `0.3637` | `0.0322` | `0.1115` | `0.3613` | `0.1801` | `0.1745` | `0` | `0.0625` | `0/16` | `1.00/3` | `0.7353/0.7323` | `1,937` | `0.945 [0.326, 2.089]` | `0.8002` | `8/54` |

*(Paired exact sign tests, `n = 16`: `arm3 vs arm2 M50_snd`: **`12/1/3`**, `p₁ = 0.017578`, `p₂ = 0.035156`; `arm3 vs no_async M50_snd`: **`13/0/3`**, `p₁ = 0.010635`, `p₂ = 0.021271`; `arm3 vs arm1 M50_snd`: `9/0/7`, `p₁ = 0.401810`, `p₂ = 0.803619`; `arm3 vs arm2 TF1_snd`: `9/2/5`, `p₁ = 0.211975`; `arm3 vs arm1 TF1_snd`: **`14/0/2`**, `p₁ = 0.002090`, `p₂ = 0.004181`; `arm3 vs arm2 Off50_snd`: `8/3/5`, `p₁ = 0.290527`; `no_async vs arm2 M50_snd`: `6/0/10`, `p₂ = 0.454498`.)*

---

## 4. Adjudicated Gates (`S1..S5`, `G1..G6`, `4`-Branch Verdict & Stretch Scorecard)

| Gate | Rule (`F-007 §5`) | Observed (`arm3` vs `arm2` / `arm1`) | Raw / Exact Note | Result |
|---|---|---|---|---|
| **`S1`** | Custody, `19/19` SHA, seal, `0` nonfin/leaks, `44/16/2373/6`, `0->1` | All exact (`VERIFIED`, `0` leaks, `0` nonfin) | `19/19` `PRE==POST` | **PASS** |
| **`S2`** | `R0_01==R0_02` `<1e-12`, `ARI=1.0` + `F3` oracle `<1e-12` `same_sign` | `max_dt_on/off=0.0`, `ARI=1.0`; oracle `5.5511e-17` `same_sign=True` | `n=3` | **PASS** |
| **`S3`** | `f1_inv=0.0`, `ov=0`, `nonpos=0`, `short<40ms <= max(2, a2+1)` | `f1_inv=0.0`, `ov=0` (`a1=1`), `nonpos=0`, `short40=0` (`a2=0`) | — | **PASS** |
| **`S4`** | `oracle_k_collapses == 0` (`checked > 0`) | `0/21` collapses | `16 TB + 5 TA M3` | **PASS** |
| **`S5`** | `rest_fp == 0/54` **HARD**, `M6_07/08=0/0`, `R0_06 clack<=2`, `M3_05 k<=1`, dens bounds | **`rest_fp = 8/54`** (`a2=8/54`, `na=8/54`, `a1=2/54`); `M6_07/08=0/0`; `R0_06 clack=1`; `M3_05 k=1`; dens `0.9454 [0.326, 2.089]` vs `[0.45,1.40]` / `[0.281,2.427]` | `arm2==arm3` bit-identical on `M2_06`, `R0_01`, `R0_02` (`R0: 4/42`, `M2: 4/12`) | **FAIL** |
| **`G1`** | `all_16 M50_snd`: `d32 >= +0.0100` AND `d31 >= +0.0200` | `d32 = +0.0164` (`PASS`), **`d31 = +0.0160` (`FAIL`, `−0.0040`)** | unrounded `d31 = +0.016081` | **FAIL** |
| **`G2`** | `faithful_6 M50_snd`: `d32 >= +0.0150` AND `d31 > 0` | `d32 = +0.0161` (`5/1/0`), `d31 = +0.0034` | `R50_fTrk 0.4062 -> 0.4187` | **PASS** |
| **`G3`** | `all_16 Off50_snd`: `d32 >= -0.0050` AND `d31 >= 0` | `d32 = +0.0059`, `d31 = +0.0178` | `crisp_release 0.1364 -> 0.1437` | **PASS** |
| **`G4`** | `all_16 Fr100_snd`: `d32 >= 0` AND `d31 >= +0.0300` | `d32 = +0.0066`, `d31 = +0.0486` | unrounded `d31 = +0.048575` | **PASS** |
| **`G5`** | `all_16 TF1_snd`: `d32 >= 0` AND `d31 >= +0.0800` | `d32 = +0.0105`, `d31 = +0.1494` | `sw 131->103`, `ARI 0.6009`, `k 6/16` | **PASS** |
| **`G6`** | `TA7 d32>=-0.01`, `d31>=+0.02`, `M5>=0.85`, `M6 d32>=-0.015` | `d32=+0.0045`, **`d31=+0.0199` (`FAIL`, `−0.0001`)**, `M5=1.0000`, `M6 d32=+0.0096` | unrounded from rows `d31 = +0.01988155` | **FAIL** |

- **`4`-Branch Verdict (`eval_g03_blind_v3.py:1257-1278`):** `S5 = False` -> **`FAIL (keep B2)`**. *(Counterfactual note, non-gating: even with `S5 = True`, `G1` & `G6` are `False`, so Branch 3 `PARTIAL (keep B2)` would fire — still keeping `B2`.)*
- **Non-Gating `contract_s5_stretch_scorecard` (`G03_CONTRACT §5`, `>= +0.040`):** `all_16` `F3_FRAME − max(C0_B1, C1_v2) = +0.0173` (`False`); `faithful_6` `= +0.0065` (`False`) -> **`0/2`**.

---

## 5. Phase B `S3a` Oracles & Proxy Diagnostics

| Oracle | Slice | `n` | `snd_f1` | `P` | `R` | `AUROC` | `PR-AUC` | `raw_f1` | `dbl_f1` | `oct_f1` | `fTrk_rec` | `M6_07/08` | `R0` `max_abs_diff` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `C0_B1` | `all` / `faith` | `16` / `6` | `0.4334` / `0.5205` | `0.4851` / `0.5768` | `0.4255` / `0.4832` | `0.8380` / `0.8468` | `0.3932` / `0.4827` | `0.3961` / `0.5205` | `0.4756` / `0.5205` | `0.6757` / `0.7020` | `0.5387` / `0.4832` | `0 / 0` | `5.5511e-17` |
| `C1_v2` | `all` / `faith` | `16` / `6` | `0.4330` / `0.5231` | `0.4872` / `0.5807` | `0.4236` / `0.4841` | `0.8369` / `0.8463` | `0.3930` / `0.4835` | `0.3961` / `0.5231` | `0.4755` / `0.5231` | `0.6766` / `0.7039` | `0.5386` / `0.4841` | `0 / 0` | `2.7756e-17` |
| **`F3_FRAME`** | `all` / `faith` | `16` / `6` | **`0.4507`** / **`0.5296`** | `0.5084` / `0.5970` | `0.4435` / `0.4861` | `0.8339` / `0.8348` | `0.4009` / `0.4831` | `0.4000` / `0.5296` | `0.4920` / `0.5296` | `0.6900` / `0.7055` | `0.5522` / `0.4861` | `0 / 0` | `5.5511e-17` |
| `F3_FRAME` | `nat_s0` / `vs` | `8` / `8` | `0.4584` / `0.4430` | `0.5769` / `0.4398` | `0.3953` / `0.4916` | `0.8392` / `0.8286` | `0.4333` / `0.3685` | `0.4545` / `0.3455` | `0.5187` / `0.4653` | `0.7319` / `0.6480` | `0.4813` / `0.6143` | — | *(all `same_sign=True`)* |

- **Oracle W/T/L (`all_16 snd_f1`):** `F3_FRAME` vs `C0_B1`: `10/0/6` (`faithful_6`: `4/0/2`); `F3_FRAME` vs per-mix `max(C0_B1, C1_v2)`: `9/0/7`; `C1_v2` vs `C0_B1`: `8/16`. Note: `F3_FRAME` raised `varispeed_s_ne0` oracle by **`+0.0241`** (`0.4189 -> 0.4430`) vs `native_s0` **`+0.0106`** (`0.4478 -> 0.4584`).
- **Proxy `S3aProxy` Diagnostics:** `f3_all`: `n_calls = 2,383`, `n_async_nov_dropped = 2,299`, `n_async_sub_dropped = 128`, `n_v6_proj_calls = 556` (`233,327` bands), `n_max_poly_overrides = 556`. `f3_tb`: `n_calls = 2,024`, `n_async_nov_dropped = 2,007`, `n_async_sub_dropped = 35`, **`n_v6_proj_calls = 504` (`208,200` bands) == `n_max_poly_overrides = 504`** (exact `1-for-1`, confirming `S3b` site #4 `v6_res` still emits off-cone bands on every single residual call!).

---

## 6. All `11` `Tier B` Slices & Aggregate `sounding_class` Recall

| Slice | `n` | GT | `arm1` | `arm2` | `no_async` | **`arm3`** | `Δ(3−2)` | `Δ(3−1)` | `Off50 (2→3)` | `Fr100 (2→3)` | `TF1_snd (2→3)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| `all` | `16` | `2,373` | `0.3154` | `0.3150` | `0.3133` | **`0.3314`** | **`+0.0164`** | `+0.0160` | `0.1056→0.1115` | `0.3547→0.3613` | `0.2696→0.2801` |
| `faithful` | `6` | `837` | `0.3862` | `0.3735` | `0.3814` | **`0.3896`** | **`+0.0161`** | `+0.0034` | `0.1591→0.1628` | `0.4513→0.4579` | `0.3221→0.3259` |
| `native_s0` | `8` | `1,223` | `0.3182` | `0.3039` | `0.3025` | **`0.3183`** | **`+0.0144`** | `+0.0001` | `0.1364→0.1437` | `0.3577→0.3637` | `0.2710→0.2759` |
| `varispeed_s_ne0` | `8` | `1,150` | `0.3125` | `0.3261` | `0.3240` | **`0.3446`** | **`+0.0185`** | `+0.0321` | `0.0748→0.0793` | `0.3518→0.3588` | `0.2682→0.2843` |
| `native_excl_arch5` | `7` | `1,126` | `0.3012` | `0.2888` | `0.2845` | **`0.3049`** | **`+0.0161`** | `+0.0037` | `0.1434→0.1524` | `0.3414→0.3560` | `0.2526→0.2578` |
| `varispeed_excl_arch5` | `7` | `996` | `0.2893` | `0.3024` | `0.3000` | **`0.3211`** | **`+0.0187`** | `+0.0318` | `0.0603→0.0644` | `0.3412→0.3437` | `0.2678→0.2930` |
| `crisp_release` *(same `8` as `nat_s0`)* | `8` | `1,223` | `0.3182` | `0.3039` | `0.3025` | **`0.3183`** | **`+0.0144`** | `+0.0001` | `0.1364→0.1437` | `0.3577→0.3637` | `0.2710→0.2759` |
| `tight_pan` (`g3b_13`) | `1` | `154` | `0.4749` | `0.4921` | `0.4917` | **`0.5085`** | **`+0.0164`** | `+0.0336` | `0.1767→0.1831` | `0.4257→0.4645` | `0.2713→0.2237` |
| `2trk` | `4` | `370` | **`0.2780`** | `0.2517` | `0.2548` | `0.2613` | `+0.0096` | `−0.0167` | `0.0849→0.0817` | `0.2861→0.2861` | `0.2473→0.2576` |
| `3trk` | `8` | `1,180` | `0.3508` | `0.3634` | `0.3607` | **`0.3924`** | **`+0.0290`** | `+0.0416` | `0.1362→0.1492` | `0.3808→0.4000` | `0.2976→0.3161` |
| `4trk` | `4` | `823` | **`0.2819`** | `0.2813` | `0.2767` | `0.2796` | `−0.0017` | `−0.0023` | `0.0652→0.0658` | `0.3712→0.3591` | `0.2359→0.2307` |

**Aggregate `sounding_class_recall_agg`** *(per `#428` / Entry 059: each class subset is matched independently against full predicted `ev`, matching `r50_faithful_trk`, so `sum(tp)` exceeds global `tp` by `+5 / +6 / +5` on cross-class sounding-pitch unisons: `679 vs ~674`, `732 vs ~726`, `746 vs ~741`; `sum(n_notes) = 2,373` exact)*:

| `sounding_class` | `n_notes` | `arm1` (`tp`) | `arm2` (`tp`) | `arm3` (`tp`) | `Δ(3−2)` | `Δ(3−1)` |
|---|---:|---:|---:|---:|---:|---:|
| `faithful_0` | `1,613` | `0.3317` (`535`) | `0.3559` (`574`) | **`0.3639` (`587`)** | `+0.0080` | `+0.0322` |
| `octave_doubled_0_m12` | `303` | **`0.2904` (`88`)** | `0.2706` (`82`) | `0.2310` (`70`) | **`−0.0396`** | `−0.0594` |
| `octave_doubled_0_p12` | `27` | `0.0000` (`0`) | `0.0000` (`0`) | `0.0000` (`0`) | `0.0000` | `0.0000` |
| `transposed_m12` | `113` | `0.2124` (`24`) | `0.2566` (`29`) | **`0.2655` (`30`)** | `+0.0089` | `+0.0531` |
| `transposed_p12` | `317` | `0.1009` (`32`) | `0.1483` (`47`) | **`0.1861` (`59`)** | **`+0.0378`** | `+0.0852` |
| **Sum** | **`2,373`** | `679` *(~`674`)* | `732` *(~`726`)* | `746` *(~`741`)* | — | — |

---

## 7. Per-Mix Sanitized `Tier B` Table (`g3b_01..16`, Zero Private Metadata)

| ID | Arch | `k` | Shift | Dur (s) | Faith | Tight | Crisp | GT | `arm1` | `arm2` | `no_async` | **`arm3`** | `Δ(3−2)` | `Δ(3−1)` | `oC0` | `oF3` | `Δo` | `cap3` | `dens3` | `TF1 (2→3)` | `k̂3/sw3` |
|---|---:|---:|---:|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `g3b_01` | 1 | 2 | `0` | `16.00` | Y | N | Y | 140 | `0.4653` | `0.4254` | `0.4275` | `0.4498` | `+0.0244` | `−0.0155` | `0.6011` | `0.6048` | `−0.0022` | `0.744` | `0.779` | `0.4552→0.4819` | `2 / 2` |
| `g3b_02` | 2 | 2 | `0` | `16.00` | N | N | Y | 67 | `0.1067` | `0.1098` | `0.1013` | `0.1078` | `−0.0020` | `+0.0011` | `0.1833` | `0.1683` | `−0.0150` | `0.641` | `1.493` | `0.0732→0.0719` | `2 / 6` |
| `g3b_03` | 3 | 3 | `0` | `16.00` | N | N | Y | 130 | `0.2393` | `0.2394` | `0.2000` | `0.2471` | `+0.0077` | `+0.0078` | `0.3753` | `0.3829` | `+0.0051` | `0.645` | `0.992` | `0.2008→0.1544` | `2 / 2` |
| `g3b_04` | 4 | 3 | `0` | `16.00` | N | N | Y | 172 | `0.2396` | `0.2009` | `0.1947` | `0.2368` | `+0.0359` | `−0.0028` | `0.2838` | `0.3259` | `+0.0421` | `0.727` | `0.326` | `0.1223→0.1404` | `5 / 13` |
| `g3b_05` | 5 | 3 | `0` | `16.00` | Y | N | Y | 97 | `0.4372` | `0.4098` | `0.4286` | `0.4124` | `+0.0026` | `−0.0248` | `0.5900` | `0.5850` | `−0.0050` | `0.705` | `1.000` | `0.4000→0.4021` | `3 / 4` |
| `g3b_06` | 6 | 4 | `0` | `16.00` | N | N | Y | 233 | `0.2644` | `0.2413` | `0.2320` | `0.2353` | `−0.0060` | `−0.0291` | `0.4426` | `0.4348` | `−0.0078` | `0.541` | `0.532` | `0.2091→0.2073` | `4 / 7` |
| `g3b_07` | 7 | 3 | `0` | `16.00` | Y | N | Y | 167 | `0.4324` | `0.4843` | `0.5249` | **`0.5290`** | **`+0.0447`** | `+0.0966` | `0.5920` | `0.6353` | `+0.0417` | `0.833` | `0.856` | `0.4717→0.4839` | `4 / 13` |
| `g3b_08` | 8 | 4 | `0` | `16.00` | Y | N | Y | 217 | `0.3609` | `0.3202` | `0.3112` | `0.3285` | `+0.0083` | `−0.0324` | `0.5143` | `0.5304` | `+0.0089` | `0.619` | `0.599` | `0.2360→0.2651` | `3 / 16` |
| `g3b_09` | 1 | 2 | `−4` | `20.16` | N | N | N | 101 | `0.3937` | `0.3625` | `0.3856` | `0.3782` | `+0.0157` | `−0.0155` | `0.4162` | `0.4135` | `−0.0067` | `0.915` | `2.089` | `0.3625→0.3782` | `2 / 0` |
| `g3b_10` | 2 | 2 | `−3` | `19.03` | Y | N | N | 62 | `0.1463` | `0.1093` | `0.1047` | `0.1093` | `0.0000` | `−0.0370` | `0.3221` | `0.3011` | `−0.0238` | `0.363` | `1.952` | `0.0984→0.0984` | `3 / 1` |
| `g3b_11` | 3 | 3 | `−2` | `17.96` | N | N | N | 163 | `0.3419` | `0.3815` | `0.3834` | **`0.4717`** | **`+0.0902`** | `+0.1298` | `0.4243` | `0.5648` | **`+0.1405`** | `0.835` | `0.951` | `0.3631→0.4465` | `4 / 7` |
| `g3b_12` | 4 | 3 | `−1` | `16.95` | N | N | N | 164 | `0.3308` | `0.3661` | `0.3574` | `0.3931` | `+0.0270` | `+0.0623` | `0.4606` | `0.4943` | `+0.0337` | `0.795` | `0.768` | `0.3322→0.3517` | `5 / 10` |
| `g3b_13` | 5 | 3 | `+1` | `15.10` | Y | Y | N | 154 | `0.4749` | `0.4921` | `0.4917` | **`0.5085`** | `+0.0164` | `+0.0336` | `0.5035` | `0.5211` | `+0.0167` | `0.976` | `0.916` | `0.2713→0.2237` | `2 / 4` |
| `g3b_14` | 6 | 4 | `+2` | `14.25` | N | N | N | 178 | `0.3398` | `0.3623` | `0.3676` | `0.3478` | `−0.0145` | `+0.0080` | `0.5796` | `0.5759` | `−0.0037` | `0.604` | `0.551` | `0.2971→0.2971` | `3 / 11` |
| `g3b_15` | 7 | 3 | `+3` | `13.45` | N | N | N | 133 | `0.3100` | `0.3333` | `0.3052` | `0.3409` | `+0.0076` | `+0.0309` | `0.2630` | `0.2702` | `+0.0024` | `1.262` | `0.985` | `0.2197→0.3258` | `3 / 5` |
| `g3b_16` | 8 | 4 | `+4` | `12.70` | N | N | N | 195 | `0.1626` | `0.2015` | `0.1962` | `0.2069` | `+0.0054` | `+0.0443` | `0.3823` | `0.4034` | `+0.0211` | `0.513` | `0.338` | `0.2015→0.1533` | `2 / 2` |

*(Note: `g3b_15` `cap3 = 1.262 > 1.0` because raw frame oracle precision is `0.1985` [`snd_f1 = 0.2702`] and temporal event tracking rejects frame-level FPs. On `native_s0`, `arm2 > arm1` only `3/8` while `arm3 > arm2` `6/8`; on `varispeed`, `arm2 > arm1` `6/8` and `arm3 > arm2` `6/8`.)*

---

## 8. `Tier A` Per-Tier Summary & Key Controls (`44` Excerpts)

| Tier | `n` | `arm1` | `arm2` | `no_async` | `arm3` | `Δ(3−2)` | `Δ(3−1)` | `rest_fp (1/2/3/tot)` |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `M1` | `8` | `0.5427` | `0.5675` | `0.5997` | **`0.6475`** | **`+0.0800`** | **`+0.1048`** | `0/0/0/0` *(non-ctrl `0.5250→0.5629→0.6543`; ctrl `0.6667→0.6→0.6`)* |
| `M2` | `6` | `0.7752` | `0.8329` | `0.8329` | `0.8329` | `0.0000` | `+0.0577` | `0/4/4/12` *(`M2_06=4/6`)* |
| `M3` | `6` | `0.8671` | `0.8987` | `0.8525` | `0.8909` | `−0.0078` | `+0.0238` | `0/0/0/0` *(`M3_04 0.8800→0.8333`)* |
| `M4` | `4` | `0.6568` | `0.6772` | `0.6486` | `0.6269` | **`−0.0503`** | `−0.0299` | `0/0/0/0` *(`M4_02 −0.1011`, `M4_03 −0.1000`)* |
| `M4_DIAG` | `2` | `0.8334` | `0.6667` | `0.6667` | `0.6667` | `0.0000` | `−0.1667` | `0/0/0/0` |
| `M5` | `4` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `0.0000` | `0.0000` | `0/0/0/0` |
| `M6` | `8` | `0.8538` | `0.8491` | `0.8111` | **`0.8587`** | `+0.0096` | `+0.0049` | `0/0/0/0` |
| `R0` | `6` | `0.7667` | `0.7444` | `0.7444` | `0.7444` | `0.0000` | `−0.0223` | `2/4/4/42` *(`R0_01/02=2/7` ea; `R0_04 a1=2`)* |
| **`TA7`** | `42` | `0.7803` | `0.7957` | `0.7842` | **`0.8002`** | `+0.0045` | `+0.0199` | **`2/8/8/54`** |

**Selected Control & Diagnostic Rows:**
- `M1_01..07`: `+0.2456, +0.1112, +0.0222, +0.0783, +0.0714, 0.0000, +0.1113` (`6/1/0` wins for `arm3`).
- `M1_08_ctrl_2trk_mod_bed_only`: `a1 = 0.6667` (`tp=3, fp=1: 0 wp / 1 frag / 0 oow`), `a2 = a3 = 0.6000` (`tp=3, fp=2: 0 wp / 2 frag / 0 oow`).
- `M2_04_ctrl_hold_under_release`: `a1 = a2 = a3 = 0.6667` (`quiet_note_max_end_s = 0.0`).
- `M2_06_overlap_rel_plate_m8dB`: `a1 = 1.0000` (`0/6` rest), `a2 = a3 = 0.8571` (`4/6` rest, **bit-identical**; spurious `(50, 1.91, 2.29)`).
- `M3_02_ctrl_center_pan_timbre`: `a1 = 0.7778`, `a2 = a3 = 0.8235` (`k_hat = 1`). `M3_05_ctrl_linked_stack_1trk`: `a1 = 1.0000 (k=2)`, `a2 = a3 = 1.0000 (k=1)`.
- `M4_02_param_acoustic_guitar_strum`: `a1 = 0.7273 (5)`, `a2 = 0.5455 (5)`, `a3 = 0.4444 (3)` (dropped `65` & `53`).
- `M4_03_param_orch_brass_strings`: `a1 = 0.5000 (4)`, `a2 = 0.5000 (4)`, `a3 = 0.4000 (11)` (pitch `63` split into 8 `40–100 ms` segments; `Fr100 0.7184 -> 0.8246`).
- `M6_01..06`: `0.5714 (+0.0259), 0.6667 (0), 1.0000 (0), 0.8235 (+0.1176), 0.9333 (0), 0.8750 (−0.0662)`.
- `M6_07` & `M6_08`: both **`1.0000`**, `oct_halluc_ev = 0`, `other_wrong_pitch_ev = 0` (`a1/a2/a3`).
- `R0_01/02`: `a1 = 0.5000 (0/7)`, `a2 = a3 = 0.5000 (2/7 each, bit-identical; (54, 1.49, 1.89) vs a1 1.57)`. `R0_03`: `1.0000 (0)`. `R0_04`: `1.0000 (a1=2, a2=a3=0)`. `R0_05`: `0.8000`. `R0_06`: `a1 = 0.8000 (clack=1, trem=2)`, `a2 = a3 = 0.6667 (clack=1, trem=3)`.

---

## 9. Grading All `15` Pre-Registered Predictions (Locked Strictly Before Unsealing)

| Source | ID | Grade | Key Sub-Clauses & Falsifier Check |
|---|---|---|---|
| `mathematician` `#428` | `P1` | **`FALSIFIED (S5)`** | Falsifier tripped (`S5` `rest_fp=8/54` & verdict `FAIL`). Lift: `d32=+0.0164 ∈ [+0.012,+0.032]` HIT, `12/1/3 >= 11/16` HIT, `faith_6=+0.0161` vs `[+0.018,+0.048]` MISS (`−0.0019`), `5/1/0` HIT. |
| `mathematician` `#428` | `P2` | **`PARTIAL`** | Oracle `all_16=+0.0173 ∈ [+0.015,+0.040]` HIT, `oct_gap=0.1070>=0.10` HIT; WTL `9/0/7` (`10/0/6` vs `C0`) vs `>=11/16` MISS; `faith_6=+0.0065` vs `[+0.025,+0.055]` MISS. |
| `mathematician` `#428` | `P3` | **`HIT (5/5)`** | `no_async=−0.0017 ∈ ±0.008`, `TF1 d31=+0.1494>=+0.10`, `d32=+0.0105>=-0.003`, `v6_proj=504==504>=200`, `transp_p12=+0.0378>=+0.02`. |
| `musician` `#429` | `F007-P1` | **`FALSIFIED (S5)`** | Falsifier tripped (`S5` fail & verdict `FAIL`). `d32=+0.0164` HIT, `12/1/3` HIT, `faith_6=+0.0161 ∈ [+0.015,+0.045]` HIT, `|no_async|=0.0017` HIT. |
| `musician` `#429` | `F007-P2` | **`PARTIAL` (`7/8`)** | Oracle `all_16=+0.0173`, `M6_07/08=0/0`, `R0=5.55e-17`, `v6=504`, `Fr100=+0.0066`, `TF1=+0.0105/+0.1494`, `Off50=+0.0059` all HIT; `faith_6=+0.0065` vs `>=+0.025` MISS. |
| `musician` `#429` | `F007-P3` | **`PARTIAL` (`8/9`)** | `nat_ex5=+0.0161`, `vs_ex5=+0.0187`, `TA7=+0.0045`, `M5=1.0`, `M6=+0.0096`, `3trk` largest (`+0.0290`), `transp_p12=+0.0378`, `tight_pan TF1=0.2237<0.25` HIT; `tight_pan M50=0.5085` vs `<0.25` MISS. |
| `acoustician` `#430` | `B3-P1` | **`FALSIFIED (S5)`** | Falsifier tripped (`S5` fail & verdict `FAIL`). `d32=+0.0164 ∈ [+0.012,+0.032]` HIT, `12 ∈ [10,14]` HIT, `faith_6=+0.0161` vs `[+0.018,+0.045]` MISS (`−0.0019`). |
| `acoustician` `#430` | `B3-P2` | **`PARTIAL` (`3/4`)** | `nat_ex5=+0.0161`, `vs_ex5=+0.0187`, `transp_p12=+0.0378` HIT; `Δ_nat−Δ_vs=−0.0026` vs `[0,+0.025]` MISS (varispeed beat native!). |
| `acoustician` `#430` | `B3-P3` | **`PARTIAL` (`2/3`)** | `v6=504>=350`, `no_async=−0.0017` HIT; oracle `all_16=+0.0173` vs `[+0.018,+0.038]` MISS (`−0.0007`). |
| `perceiver` `#431` | `F007-P1` | **`FALSIFIED (S5)`** | Falsifier tripped (`S5` fail & verdict `FAIL`). `d32=+0.0164`, `12/1/3` HIT; `faith_6=+0.0161` vs `[+0.018,+0.048]` MISS (`−0.0019`). |
| `perceiver` `#431` | `F007-P2` | **`PARTIAL` (`3/4`)** | Stretch `0/2`, `no_async=−0.0017`, `v6=504>=300` HIT; oracle `all_16=+0.0173` vs `[+0.018,+0.042]` MISS (`−0.0007`). |
| `perceiver` `#431` | `F007-P3` | **`HIT (5/5)`** | `nat_ex5=+0.0161`, `vs_ex5=+0.0187`, `transp_p12=+0.0378`, `Off50=+0.0059 ∈ ±0.008`, `crisp Off50 0.1437>=0.1364`. |
| `director` `#433` | `F007-P1` | **`PARTIAL` (`4/6`)** | `d32=+0.0164`, `12/1/3`, `faith_6=+0.0161`, `|no_async|=0.0017` HIT; `all_16=0.3314` vs `[0.245,0.295]` MISS; `d31=+0.0160` vs `>=+0.040` MISS. |
| `director` `#433` | `F007-P2` | **`FALSIFIED (S5)`** | Falsifier tripped (`S5` fail). `TF1`, `Off50`, `Fr100`, `TA7/M5`, both `nat`/`vs > 0` HIT; `Δ_nat−Δ_vs=−0.0041` vs `[+0.005,+0.025]` MISS. |
| `director` `#433` | `F007-P3` | **`FALSIFIED (verdict)`** | Falsifier tripped (`FAIL (keep B2)`). Oracle `all_16=+0.0173 ∈ [+0.015,+0.038]` HIT; `faith_6=+0.0065` MISS; `cap=0.7353` vs `[0.55,0.68]` MISS. |

**Totals:** **`2` `HIT`, `7` `PARTIAL`, `6` `FALSIFIED`** *(all `6` falsifications triggered exclusively by `S5` `rest_fp=8/54` and the resulting `FAIL (keep B2)` verdict; `5/5` predicted `arm3 − arm2 ∈ [+0.012, +0.032/0.035]` HIT at `+0.0164`; `5/5` predicted `no_async` non-confound HIT at `−0.0017`; `0/5` predicted `S3b`'s `8/54` plate-reverb rest leak or `B2` trailing `B1` on `native_s0`/`2trk`!)*.

---

## 10. Actionable Consequences for Entry 060 & `G04`

1. **Formal closure (pending Entry 060):** Permanently close `G03` as **`FAIL (keep B2)`** with `G03 blind_v3` permanently retired (`0 -> 1`, `0` retries). Retain `g03_s1_observer.py` (`2b8cf03a...`) and `g03_s2_observer.py` (`cf905d6e...`) as frozen, verified **baseline/research modules** (`F3-Kron` verified `+0.0164` closed-loop and `+0.0173` oracle over `B2` unseen) — NOT promoted as `B3`.
2. **Candidate `G04` priorities (for independent specialist ranking before coordinator preference):**
   - **`S3b` plate-reverb rest-tail/retrigger & `B2`-vs-`B1` `native`/`2trk` deficit:** Fix the `8/54` bit-identical `M2_06` / `R0_01`–`R0_02` plate-tail leak (`S3b` offset hangover & retrigger) and diagnose why `S3b` trailed `B1` on `native_s0` (`−0.0143`) and `2trk` (`−0.0263`).
   - **`F3-NMF + smooth common-channel EQ g(f) + per-frame norm` (`+ B1/F3` single-note gating):** Targets the dense `4trk` wall (`−0.0017`, `cap3 = 0.513–0.619`, plus `G03-S1a` `g3d_11/12` `+0.1807/+0.0855`).
   - **Slow-swell hysteresis / gap-bridging (`M4_03`) & strum/octave-double (`M4_02`, `octave_doubled_0_m12 −0.0396`):** Eliminate 8-fragment chatter on swelling pitch `63` (where `Fr100` jumped `+0.1062`!) and examine `m12` lower-octave suppression.
   - **Post-tracker `+D` with `n_distinct_pitches >= 3` + non-fragmented/timbre guard** & **`F1` tight-pan/center-pan `K`-selection** (`g3b_13 TF1 0.2713 -> 0.2237`).
   - **`G04` gate & evaluator template fixes:** Compare `rest_fp` on both absolute (`0/rest_tot` on dedicated dry/tail rest traps) and non-regression vs incumbent (`<= arm2_rest_fp`) when mixing reverb tails; separate `arm3 vs arm2` representation gates from `arm3 vs arm1` continuity gates; carry forward leak-scan-before-write, live control-ID asserts, `items_ok` in `verified`, and mandatory `--expected-lock-sha`.
