# `G04-S3b` Phase B Integration Report (`R71-Branch-G`, `dev` ONLY, `0` `blind_v4` Queries)

- **Status:** **IMMUTABLE** upon write (any future non-blocking errata go to `LEARNINGS.md` / Entry 070 — never edit this file).
- **Timestamp:** `2026-12-18 02:19 UTC`
- **Authorization:** Director Entry 069 (`DIRECTOR_LOG.md:L4168–4313`, `#532`, unanimous `6/6` `Option 2 — AUTO-GO G04-S3b`) + `5/5` pre-run sign-off (`#534–#538`) + locked `G04_S3B_ADDENDUM.md` `v1.1` (`228bce18...`). **Hard cap = `1` honored — ZERO `G04-S3c` loop.**
- **Pre-run GitHub lock (recorded prior to execution):** `r71-branch-g @ 6333744`, `dot-workspace @ 24f9f3f` (`0` violations, `5/5` repos `dirty = 0`).
- **Sole Official Branch Champion (UNCHANGED):** Frozen **`B2`** (`studies/G02_S3_dense_representation/g02_s3b_observer.py`, `552908cc91104a32f114c5589dd20e6e2c4f1d2fe6a16c9c34e023c054ef8d16`, explicit `WINNER_S3B_CFG`). No `dev` arm replaces `B2` until it beats `B2` on strictly one-shot, live, uncached `G04 blind_v4` (`F-008`, Entry 070).
- **Active Question:** Holding the `9/9` frozen observer stack, `g02_tb_nonreg >= 0.4475`, and `s3_b2_r4_s7b_admit__c12` (`43/43`, `0.2734`) fixed, does combining the `G04-S3a`-proven orthogonal mechanisms (`skirt12`, `B1`, `D1`, `D2`) and/or adding `b2_am_cd` (`D-S3b-1`, `0` new constants) lift strict `43/43` `G04_TB M50_snd` by `>= +0.0015` (stored 4-dp) or eliminate `s3_b2`'s `R0_06` `trem_ev = 3 -> <= 2` cliff under `D-S3b-4`?

### Executive Summary
- **All `8/8` live `G04-S3b` arms cleared strict `43/43` gates** (`9/9` `B2`-bearing arms strict `43/43`; `0` rest FPs across `G04/G03/G02/G01`, `0` `M6_07/08` oct/other FPs, `0` `M7_08` oct FPs, `0/4` `G01 A5` FPs, `0` `M7_10` FPs, `M7_06 = 6(6)`, `M7_03 = 3`, `sweep = 1/468`, `short_lt_40ms = 0`, `33/33` `R0` exact `0.0`).
- **Pre-registered `§6.3` Winner (`is_fallback = false`, `frame-local-f3kron`):** **`s3b_b2_b1__c12`** (`s2a_mode="skirt"`, `use_b2_s7b_admit=True`, `forward_async_nov=True`, `use_b2_am_cd=False`, `use_d1_res_fullmix=False`, `use_d2_s8_flank_rescue=False`):
  - **`G04_TB all_8 M50_snd = 0.2754`** (`+0.0020 >= +0.0015` vs `s3_b2_r4_s7b_admit__c12` `0.2734`; `+0.0017` vs `s3b_b2_am_cd__c12` `0.2737`; `+0.0251` vs `s3_a1_skirt__c12` `0.2503`; `+0.0249` vs `s3_0_ref__c12` `0.2505`; **`+0.0521` vs frozen champion `B2` `0.2233` [`7W/1T/0L`]**; `4W/1T/3L` vs `s3_b2`, `6W/0T/2L` [`p_1sided = 0.1445`] vs `skirt`, `7W/0T/1L` [`p_1sided = 0.0352`] vs `ref`; **`22/22` `G04_TB` slices vs `skirt`**, **`16W/0T/6L` vs `s3_b2`**; LOO `[0.2353, 0.3065]`, median `0.2266`).
  - **`#1/11`** on `G04_TB M50_snd` (`0.2754`), `TF1` (`0.2447`), `ARI` (`0.4505`, `+0.0238` vs `s3_b2`), `G04_TA8` (`0.8125`), `M7_07` (`0.7273` `8/11` — recovered both `49 @ 0.25 s` and `61 @ 0.31 s`!), `G02_TB M50_snd` (`0.4682`, `TF1 = 0.3232`), `G01_TB M50` (`0.4335`, `TF1 = 0.2906`), `macro4` (`0.3714`), and `w30` (`0.3483`); **`#2/11`** on `G03_TB` (`0.3085`, behind `s3b_b2_d1__c12` `0.3095`).
- **`D-S3b-1` (`b2_am_cd`) surgical validation:** On `s3b_b2_am_cd__c12`, `b2_am_cd` fired `7` eligible-stage rejections (`n_r4_s7b_admit 391 -> 384`), changing strictly **`3/68`** saved keys vs `s3_b2`: `R0_06` (`trem_ev 3 -> 2`, `m50 0.6667 -> 0.8000`, removing `(71, 1.31, 1.45)`), `M1_05` (`m50 0.6667 -> 0.7143`, removing `(64, 1.3668, 1.61)`), and `g4d_01` (`m50 0.5632 -> 0.5652`, `P 136 -> 135`). Zero regressions on any suite (`1W/7T/0L` vs `s3_b2`, `M50_snd = 0.2737`, `TA8 = 0.8102`, `G04_TA R0 = 0.7905`, `M1 = 0.6168`, `G03 = 0.3058`, `G02 = 0.4673`, `G01 = 0.4285`). `D-S3b-4` fired cleanly to replace `s3_b2_r4_s7b_admit__c12` with `s3b_b2_am_cd__c12`, while `s3b_b2_b1__c12` (`0.2754`) remained intact (protected by the `[B1]`/`M-B1` fix) and won Step 3.
- **Honest `D1` interaction finding:** `s3b_b2_d1__c12` was strongly sub-additive on `G04_TB` (`0.2739`, `+0.0005` vs naive `0.2795`, `4W/0T/4L` vs `s3_b2`) because `D1` refreshes `prev_S_solved` on non-`is_disc` frames (`n_r4_s7b_admit 391 -> 349`), though it reached `#1/11` on `G03_TB` (`0.3095`), `Off50` (`0.0990`), and `Fr100` (`0.4061` `#2`). Combining `D1 + D2` cut `n_d2_s8_rescue` from `75 -> 24` and dropped `M7_08` back from `0.8889 -> 0.7500` (losing `k = 62`).
- **Provisional `17/17` Prediction Tally (Entry 063 strict-falsifier rubric):** **`11 HIT · 5 PARTIAL · 0 FALSIFIED · 1 PENDING CUSTODIAN`** (`5/5 HIT` on `b2_am_cd` predictions across all DSP authors; zero falsifications!).

---

## 1. Execution Provenance, Integrity & Runtime (`12` Files in `studies/G04_S3_integration/`)

- **Environment:** Strictly CPU-only (`CUDA_VISIBLE_DEVICES=""`, `DISABLE_GPU_DSP="1"`, all `6` BLAS/OMP thread vars `= 1`, `PYTHONHASHSEED="0"`, `PYTHONUTF8="1"`, `PYTHONDONTWRITEBYTECODE="1"`, `PYTHONOPTIMIZE` unset [`__debug__ == True`], `python -I -B`, `15` spawned CPU workers).
- **Pre-run selftests:** `g04_s3_observer.py --selftest`: **`47/47 PASS`** (`57.09 s`, `0` real audio, `0` blind access). `eval_g04_s3.py --selftest-eval`: **`ALL PASS`** (`58/58` `s3b` & `53/53` `s3a`, `AST top_expr = []`, `allow_pickle = False`, `C5/C7/C8/D-S3b-4([B1]) OK`).
- **Runtime:** `T1.3` `C7` calibration `33.38 s` (`drel = 0.20 / 0.20`); Phase B dispatch `1,082.94 s` (`init max = 5.4 s`, worker min/max `1,047.48 / 1,078.16 s`, **`1.029×` skew**); `run_phase_b` `wall_s = 1,086.58 s` (`+3.64 s` scoring/serialization overhead; `1,119.96 s` / `18.67 min` incl. `T1.3` cal).
- **Integrity & custody:** `58/58 PRE == POST` SHA-256 locks verified (`PRE`, `S3B_PASS`, `PASS_B2` post-check); `blind_v4_queries_opened = 0`, `retired_blind_queries = 0`, `enrollment_files_touched = 0`, `bank_files_touched = 0`; `0` `__pycache__` dirs; `f1_max_inv_delta = 0.0`; recursive non-finite count **`NF = 0 / 0`** (`results / events`, `reported = 0`); **`33/33` `T1.1` live sentinels `max_diff = 0.0`** (`s3_0_ref__c12` `0.4515`, `s3_a1_skirt__c12` `0.4464`, `s3_b2_r4_s7b_admit__c12` `0.4673`); **`5/5` anchor parity diffs exact `0.0`**; **`33/33` Phase B `R0` exact `0.0`** (`events_identical = True, tracks_exact = True, max_dt_on = 0.0, max_dt_off = 0.0`); `C6` legacy `m50_snd_unrounded` occurrences `= 0`; `g04_s3b_phase_b_events.json` holds strictly **`68`** public `dev` keys (`G01_TA: 4`, `G04_TA: 56`, `G04_TB: 8`), with actual event lists on all `4` `A5_*` keys for `s3_b2` and all `8` live arms (`"inherited_not_saved"` strictly for `s3_0_ref__c12` and `s3_a1_skirt__c12`, inherited from `S2a`/`S2b`).
- **`C8` scope note:** `manifest_splits_checked = ['dev', 'dev', 'no_split_field']` covers the `3` `G04` manifests returned by frozen `eval_g04_dev._build_catalog` (`tier_b_dev`, `tier_a_dev`, `tier_a_dev_reverb_sweep` which has no `split` key); the `5` shield `G01–G03` manifests remain verified `"dev"` on disk and all `288` item `audio_abs` paths passed `assert_not_blind_cached`.
- **Disk & Drive:** `C:` free `68.887 GB` pre -> `68.663 GB` post -> `69.173 GB` dec (`64.422 GiB`) at report check (`>= 10.0 GB` floor). `DRIVE_MANIFEST.json` at `2026-12-18T02:00:05Z`: `53` total archives (`38` `tier3_ab_lab/` shards).

| File (under `studies/G04_S3_integration/`) | Bytes | Lines | Full SHA-256 |
|---|---:|---:|---|
| `G04_S3_PROTOCOL.md` *(frozen `v1.1`)* | `55,104` | `293` | `9404765389191264372bff92fe39949f3ecc8cab4400979b73947dac68797483` |
| `G04_S3A_REPORT.md` *(immutable)* | `35,660` | `217` | `22734e83bca49006c2f8c5859ae2f734b53e0f90f12c9f6c3c9f8414e3d75fc7` |
| `G04_S3B_ADDENDUM.md` *(locked `v1.1`)* | `30,409` | `143` | `228bce18095cf52a59142b4d5ea5aba7194c152954b4d434f86b8d3e7ea3cb6e` |
| `g04_s3_observer.py` *(S3b; pre-S3b `5ced276b...`)* | `90,470` | `1,704` | `18acc5dff05902c0078efe1f26f4da688c7478ae2b7024c557bde4119afd7683` |
| `eval_g04_s3.py` *(S3b; pre-S3b `c7c6bcf3...`)* | `95,299` | `1,658` | `5c5d14a81396e1bf5c845ed04704082b822319ea2610eab666ba1a8785a87e27` |
| `step0_funnel_diag.py` *(frozen)* | `41,374` | `769` | `571f765806d409c7f129ef8fe0b797e947c1e2ea91d9ccc536bcfc5aec04cb4e` |
| `step0_funnel_results.json` *(frozen)* | `84,221` | `2,945` | `56958d345cc1e4742c2dbb43203d2251519cab04e613b3589b6a4d797f9014cf` |
| `dev_run_s3a/g04_s3a_phase_a_results.json` | `186,793` | `7,338` | `a3276b74321deae40b5f34f2cd783e797eed43390a2277aad489283e685b20ff` |
| `dev_run_s3a/g04_s3a_phase_b_results.json` | `1,168,338` | `40,615` | `9e116241c9b1ea63d936862d6e7023c19e704d2f7ae54783dc69fa78a865eb9f` |
| `dev_run_s3a/g04_s3a_phase_b_events.json` | `995,347` | `1` | `29ea07b3cb3995acc5e50f60fbacf559d869fc9e1686e7ae553c28588a11ea25` |
| `dev_run_s3b/g04_s3b_phase_b_results.json` | `1,170,843` | `40,664` | `42dc4729ee2cacd821dce0c369dcfe45c6ca16cc084029b229c693d5d9b6beb3` |
| `dev_run_s3b/g04_s3b_phase_b_events.json` | `1,058,444` | `1` | `647ea6c84a990d101f0e7d7745e5cc8399fc73d55dc1d6ce0b3e26e79262a602` |

*(Plus this file `G04_S3B_REPORT.md` = `13` total files. `provenance_s3a_shas` inside `g04_s3b_phase_b_results.json` records `g04_s3_observer_s3a = 5ced276b...`, `eval_g04_s3_s3a = c7c6bcf3...`, `G04_S3B_ADDENDUM_v1_0 = 03f3bd39...`, `G04_S3B_ADDENDUM_v1_1 = 228bce18...`.)*

---

## 2. Full `11`-Arm Phase B Results (`288` Items, All `frame-local-f3kron`)

### 2.1 Headline `G04_TB`, Density, Cross-Suite Shield & Key Controls

*(All arms: `sw = 1/468`, `A5 = 0/4`, `M7_06 = 6(6)`, `M7_03 = 3`, `M7_10 = 0`, `M7_08 oct = 0` except `s3_0_ref__c12` `oct = 1` [`is_ref`], `M7_08 other = 1`, `short_lt_40ms = 0` on all `9` `B2`-bearing arms [`1` on `s3_0_ref`/`s3_a1_skirt` pre-existing `G02_TA::M1_03` EOF stub], `same_pitch_overlaps = 0`, `nonpos_dur = 0`, `0` rest FPs.)*

| Arm ID | `G04 M50` | `M100` | `Off50` | `Fr100` | `TF1` | `ARI` | `uP` / `uR` | `P` / `TP` | `idsw` (`idsw/TP`) | `k` | `d2` / `d4` / `dall` (`d2/d4`) | `G03 M50` | `TA7` | `G02 M50` (`m6`) | `G02 TF1/sw` | `G01 M50` | `m4` / `w30` | `TA8` (`R0`) | `R0_06` | `M7_07` | `M7_08` | Gates |
|---|---:|---:|---:|---:|---:|---:|---|---:|---|---|---|---:|---:|---|---|---:|---|---:|---|---|---|---|
| `s3_0_ref__c12` *(T1.1 `is_ref`)* | `0.2505` | `0.2850` | `0.0933` | `0.3831` | `0.2252` | `0.4243` | `.3305/.1805` | `811/268` | `34 (.1269)` | `4/8` | `.9617/.3747/.5461 (2.5666)` | `0.2873` | `0.7833` | `0.4515 (.451483)` | `.3045/31` | `0.4171` | `.3516/.3276` | `0.8048 (.7905)` | `2 (.8000)` | `.4444 [4/9]` | `.6667 (1)` | `43/43*` |
| `s3_a1_skirt__c12` *(T1.1)* | `0.2503` | `0.2843` | `0.0947` | `0.3802` | `0.2243` | `0.4284` | `.3337/.1798` | `800/267` | `34 (.1273)` | `5/8` | `.9532/.3769/.5387 (2.5291)` | `0.2890` | `0.7833` | `0.4464 (.446350)` | `.3006/31` | `0.4199` | `.3514/.3276` | `0.8057 (.7905)` | `2 (.8000)` | `.4444 [4/9]` | `.7500 (0)` | `42/43` |
| `s3_b2_r4_s7b_admit__c12` *(T1.1)* | `0.2734` | `0.3115` | `0.0954` | `0.4006` | `0.2440` | `0.4267` | `.3466/.2047` | `877/304` | `49 (.1612)` | `3/8` | `1.0340/.4080/.5906 (2.5343)` | `0.3057` | `0.7978` | `0.4673 (.467283)` | `.3156/41` | `0.4283` | `.3687/.3458` | `0.8066 (.7682)` | `3 (.6667)` | `.6000 [3/5]` | `.7500 (0)` | `43/43` |
| `s3b_sk12_b2__c12` | `0.2717` | `0.3105` | `0.0952` | `0.3994` | `0.2438` | `0.4278` | `.3444/.2034` | `877/302` | `49 (.1623)` | `3/8` | `1.0383/.4080/.5906 (2.5449)` | `0.3041` | `0.7978` | `0.4676 (.467617)` | `.3157/41` | `0.4276` | `.3678/.3446` | `0.8066 (.7682)` | `3 (.6667)` | `.6000 [3/5]` | `.7500 (0)` | `43/43` |
| `s3b_b2_am_cd__c12` | `0.2737` | `0.3118` | `0.0955` | `0.4005` | `0.2442` | `0.4267` | `.3470/.2047` | `876/304` | `49 (.1612)` | `3/8` | `1.0298/.4080/.5899 (2.5240)` | `0.3058` | `0.7978` | `0.4673 (.467283)` | `.3156/41` | `0.4285` | `.3688/.3459` | `0.8102 (.7905)` | `2 (.8000)` | `.6000 [3/5]` | `.7500 (0)` | `43/43` |
| `s3b_b2_d1__c12` | `0.2739` | `0.3184` | **`0.0990`** | `0.4061` | `0.2410` | `0.4075` | `.3404/.2047` | `893/304` | `49 (.1612)` | `3/8` | `1.0128/.4191/.6013 (2.4166)` | **`0.3095`** | `0.7900` | `0.4664 (.466400)` | `.3136/39` | `0.4194` | `.3673/.3460` | `0.8062 (.7682)` | `3 (.6667)` | `.6000 [3/5]` | `.7500 (0)` | `43/43` |
| **`s3b_b2_b1__c12` *(WINNER)*** | **`0.2754`** | `0.3156` | `0.0937` | `0.4033` | **`0.2447`** | **`0.4505`** | `.3428/.2108` | `913/313` | `60 (.1917)` | `3/8` | `1.0681/.4213/.6148 (2.5352)` | `0.3085` | `0.7917` | **`0.4682 (.468167)`** | **`.3232/43`** | **`0.4335`** | **`.3714/.3483`** | **`0.8125`** `(.7682)` | `3 (.6667)` | **`.7273 [8/11]`** | `.7500 (0)` | `43/43` |
| `s3b_b2_d2__c12` | `0.2739` | `0.3117` | `0.0961` | `0.4038` | `0.2445` | `0.4451` | `.3442/.2067` | `892/307` | `41 (.1336)` | `3/8` | `1.0468/.4213/.6007 (2.4847)` | `0.3048` | `0.7978` | `0.4677 (.467733)` | `.3150/47` | `0.4272` | `.3684/.3455` | `0.8081 (.7682)` | `3 (.6667)` | `.6000 [3/5]` | **`.8889 (0)`** | `43/43` |
| `s3b_b2_d1_d2__c12` | `0.2734` | `0.3178` | `0.0987` | `0.4058` | `0.2412` | `0.4057` | `.3393/.2047` | `896/304` | `45 (.1480)` | `3/8` | `1.0170/.4213/.6034 (2.4140)` | `0.3087` | `0.7900` | `0.4670 (.466983)` | `.3134/39` | `0.4194` | `.3671/.3457` | `0.8062 (.7682)` | `3 (.6667)` | `.6000 [3/5]` | `.7500 (0)` | `43/43` |
| `s3b_b2_b1_d1__c12` | `0.2742` | **`0.3186`** | `0.0951` | **`0.4063`** | `0.2444` | `0.4374` | `.3366/.2088` | `921/310` | `50 (.1613)` | `3/8` | `1.0468/.4257/.6202 (2.4590)` | `0.3074` | `0.7884` | `0.4676 (.467600)` | `.3228/39` | `0.4218` | `.3677/.3458` | `0.8120 (.7682)` | `3 (.6667)` | **`.7273 [8/11]`** | `.7500 (0)` | `43/43` |
| `s3b_b2_am_cd_d1_d2__c12` | `0.2734` | `0.3178` | `0.0987` | `0.4058` | `0.2412` | `0.4057` | `.3393/.2047` | `896/304` | `45 (.1480)` | `3/8` | `1.0170/.4213/.6034 (2.4140)` | `0.3087` | `0.7900` | `0.4670 (.466983)` | `.3134/39` | `0.4196` | `.3672/.3457` | `0.8097 (.7905)` | `2 (.8000)` | `.6000 [3/5]` | `.7500 (0)` | `43/43` |

*Notes:* `s3_0_ref__c12` clears `43/43*` only via `is_ref` relaxation (`m7_08_oct <= 1`, fallback-only). `s3_a1_skirt__c12` fails solely `g02_tb_nonreg` (`0.4464 < 0.4475`, `gap = 0.0011 <= 0.002`). Mean of `8` stored 4-dp `G04_TB` scores: `s3_b2 = 0.273413`, `b2_am_cd = 0.273662`, `b2_b1 = 0.275425`, `b2_d1 = 0.273887`, `b2_d2 = 0.273900`, `b2_b1_d1 = 0.274250` (stored `0.2742`).

### 2.2 `G03_TB` / `G01_TB` Companion Details, Tracker Counters & `T1.5` Proxy Cache

| Arm ID | `G03 TF1` / `ARI` / `P` / `TP` / `idsw` / `k` / `dmax` | `G01 TF1` | `n_r4_s7b_admit` | `n_r4_s7b_am_cd_rej` | `n_d1_res_fm` | `n_d2_s8_rescue` | `T1.5` `hits/calls` | `smr_F` dens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `s3_0_ref__c12` *(T1.1)* | `.2452 / .5447 / 1460 / 460 / 57 / 3/12 / 1.522` | `0.2713` | `0` | `0` | `0` | `0` | `0/5280` | `0.3927` |
| `s3_a1_skirt__c12` *(T1.1)* | `.2447 / .5379 / 1469 / 464 / 64 / 2/12 / 1.522` | `0.2729` | `0` | `0` | `0` | `0` | `5078/5279` | `0.3805` |
| `s3_b2_r4_s7b_admit__c12` *(T1.1)* | `.2614 / .5513 / 1613 / 512 / 61 / 4/12 / 1.701` | `0.2639` | `391` | `0` | `0` | `0` | `0/5258` | `0.4148` |
| `s3b_sk12_b2__c12` | `.2599 / .5523 / 1615 / 510 / 61 / 4/12 / 1.701` | `0.2631` | `388` | `0` | `0` | `0` | `0/5255` | `0.4137` |
| `s3b_b2_am_cd__c12` | `.2615 / .5513 / 1612 / 512 / 61 / 4/12 / 1.701` | `0.2641` | `384` | **`7`** | `0` | `0` | `998/5258` | `0.4148` |
| `s3b_b2_d1__c12` | `.2634 / .5555 / 1599 / 519 / 63 / 3/12 / 1.522` | `0.2887` | `349` | `0` | `945` | `0` | `4213/5483` | `0.4336` |
| **`s3b_b2_b1__c12`** | `.2613 / .5491 / 1680 / 528 / 61 / 3/12 / 1.806` | **`0.2906`** | `385` | `0` | `0` | `0` | `0/5242` | `0.4369` |
| `s3b_b2_d2__c12` | `.2591 / .5469 / 1629 / 513 / 63 / 4/12 / 1.687` | `0.2616` | `396` | `0` | `0` | **`75`** | `5053/5249` | `0.4237` |
| `s3b_b2_d1_d2__c12` | `.2627 / .5545 / 1608 / 519 / 63 / 3/12 / 1.522` | `0.2875` | `350` | `0` | `948` | `24` | `5463/5483` | `0.4347` |
| `s3b_b2_b1_d1__c12` | **`.2653 / .5741`** `/ 1663 / 527 / 60 / 4/12 / 1.537` | `0.2869` | `343` | `0` | `940` | `0` | `3900/5459` | `0.4447` |
| `s3b_b2_am_cd_d1_d2__c12` | `.2627 / .5545 / 1608 / 519 / 63 / 3/12 / 1.522` | `0.2877` | `345` | **`5`** | `949` | `24` | `5483/5484` | `0.4347` |

### 2.3 `G04_TB` Per-Item `M50_snd` & `W/T/L`

| Arm ID | `g4d_01` | `g4d_02` | `g4d_03` | `g4d_04` | `g4d_05` | `g4d_06` | `g4d_07` | `g4d_08` | vs `s3_b2` | vs `skirt` | vs `ref` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| `s3_0_ref__c12` | `0.5247` | `0.2768` | `0.1354` | `0.2529` | `0.5556` | `0.0976` | `0.1019` | `0.0588` | `0/0/8` | `3/0/5` | `0/8/0` |
| `s3_a1_skirt__c12` | `0.5019` | `0.2749` | `0.1388` | `0.2594` | `0.5612` | `0.1045` | `0.1032` | `0.0584` | `0/0/8` | `0/8/0` | `5/0/3` |
| `s3_b2_r4_s7b_admit__c12` | `0.5632` | `0.2800` | `0.1641` | `0.2697` | `0.5672` | `0.1508` | `0.1206` | `0.0717` | `0/8/0` | `8/0/0` | `8/0/0` |
| `s3b_sk12_b2__c12` | `0.5704` | `0.2800` | `0.1585` | `0.2640` | `0.5644` | `0.1443` | `0.1206` | `0.0717` | `1/3/4` | `8/0/0` | `8/0/0` |
| `s3b_b2_am_cd__c12` | `0.5652` | `0.2800` | `0.1641` | `0.2697` | `0.5672` | `0.1508` | `0.1206` | `0.0717` | `1/7/0` | `8/0/0` | `8/0/0` |
| `s3b_b2_d1__c12` | `0.5683` | `0.2990` | `0.1543` | `0.2611` | `0.5743` | `0.1364` | `0.1191` | `0.0786` | `4/0/4` | `8/0/0` | `8/0/0` |
| **`s3b_b2_b1__c12`** | `0.5480` | `0.2800` | `0.1731` | **`0.2865`** | `0.5561` | **`0.1597`** | **`0.1424`** | `0.0576` | `4/1/3` | `6/0/2` | `7/0/1` |
| `s3b_b2_d2__c12` | `0.5632` | `0.2772` | **`0.1752`** | `0.2682` | `0.5588` | `0.1503` | `0.1206` | `0.0777` | `2/2/4` | `7/0/1` | `8/0/0` |
| `s3b_b2_d1_d2__c12` | `0.5683` | `0.2980` | `0.1543` | `0.2611` | `0.5714` | `0.1364` | `0.1191` | `0.0783` | `4/0/4` | `8/0/0` | `8/0/0` |
| `s3b_b2_b1_d1__c12` | `0.5527` | `0.2990` | `0.1534` | `0.2810` | `0.5631` | `0.1509` | `0.1296` | `0.0643` | `4/0/4` | `8/0/0` | `8/0/0` |
| `s3b_b2_am_cd_d1_d2__c12` | `0.5683` | `0.2980` | `0.1543` | `0.2611` | `0.5714` | `0.1364` | `0.1191` | `0.0783` | `4/0/4` | `8/0/0` | `8/0/0` |

### 2.4 `G02_TB` Per-Item `M50_snd`

| Arm ID | `g2d_01` | `g2d_02` | `g2d_03` | `g2d_04` | `g2d_05` | `g2d_06` | Mean (`m6`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `s3_0_ref__c12` | `0.6000` | `0.3350` | `0.4920` | `0.4539` | `0.4688` | `0.3592` | `0.4515 (.451483)` |
| `s3_a1_skirt__c12` | `0.5950` | `0.3350` | `0.4747` | `0.4474` | `0.4643` | `0.3617` | `0.4464 (.446350)` |
| `s3_b2_r4_s7b_admit__c12` | `0.5882` | `0.3434` | `0.4922` | `0.5060` | `0.4929` | `0.3810` | `0.4673 (.467283)` |
| `s3b_sk12_b2__c12` | `0.5882` | `0.3434` | `0.4984` | `0.5060` | `0.4943` | `0.3754` | `0.4676 (.467617)` |
| `s3b_b2_am_cd__c12` | `0.5882` | `0.3434` | `0.4922` | `0.5060` | `0.4929` | `0.3810` | `0.4673 (.467283)` |
| `s3b_b2_d1__c12` | `0.5937` | `0.3400` | `0.4969` | `0.5015` | `0.5014` | `0.3649` | `0.4664 (.466400)` |
| **`s3b_b2_b1__c12`** | `0.5914` | `0.3663` | `0.4865` | `0.5030` | `0.5000` | `0.3618` | `0.4682 (.468167)` |
| `s3b_b2_d2__c12` | `0.5882` | `0.3518` | `0.4907` | `0.5120` | `0.4958` | `0.3679` | `0.4677 (.467733)` |
| `s3b_b2_d1_d2__c12` | `0.5937` | `0.3400` | `0.4969` | `0.5091` | `0.4986` | `0.3636` | `0.4670 (.466983)` |
| `s3b_b2_b1_d1__c12` | `0.5969` | `0.3627` | `0.4910` | `0.4956` | `0.5084` | `0.3510` | `0.4676 (.467600)` |
| `s3b_b2_am_cd_d1_d2__c12` | `0.5937` | `0.3400` | `0.4969` | `0.5091` | `0.4986` | `0.3636` | `0.4670 (.466983)` |

*(On `G02_TB`, `s3b_b2_b1__c12` is `3W/0T/3L` vs `s3_b2`, `5W/0T/1L` vs `skirt`, `4W/0T/2L` vs `ref`.)*

### 2.5 Key `G04_TA` Excerpts & Saved-Event Diff Counts vs `s3_b2`

| Arm ID | `M1_02` | `M1_05` | `M1_07` | `M3_01` | `M4_01` | `M7_07` | `M7_08` | `M7_12` | `R0_06` | Saved diffs vs `s3_b2` (`/68`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `s3_0_ref__c12` | `0.5556` | `0.7143` | `0.6667` | `0.9524` | `0.7333` | `0.4444` | `0.6667` | `0.6667` | `0.8000` | `23/68` (`19` event + `4` `A5` string) |
| `s3_a1_skirt__c12` | `0.5556` | `0.7143` | `0.6667` | `0.9524` | `0.7333` | `0.4444` | `0.7500` | `0.6667` | `0.8000` | `22/68` (`18` event + `4` `A5` string) |
| `s3_b2_r4_s7b_admit__c12` | `0.6316` | `0.6667` | `0.7143` | `1.0000` | `0.7742` | `0.6000` | `0.7500` | `0.7097` | `0.6667` | `0/68` |
| `s3b_sk12_b2__c12` | `0.6316` | `0.6667` | `0.7143` | `1.0000` | `0.7742` | `0.6000` | `0.7500` | `0.7097` | `0.6667` | `5/68` (`TB=5, TA=0, A5=0`) |
| **`s3b_b2_am_cd__c12`** | `0.6316` | **`0.7143`** | `0.7143` | `1.0000` | `0.7742` | `0.6000` | `0.7500` | `0.7097` | **`0.8000`** | **`3/68`** (`g4d_01, M1_05, R0_06`) |
| `s3b_b2_d1__c12` | `0.6316` | `0.5714` | `0.7143` | `1.0000` | `0.8125` | `0.6000` | `0.7500` | `0.7097` | `0.6667` | `20/68` (`TB=8, TA=12, A5=0`) |
| **`s3b_b2_b1__c12`** | `0.6316` | `0.6667` | `0.7143` | `1.0000` | `0.7742` | **`0.7273`** | `0.7500` | `0.7097` | `0.6667` | `10/68` (`TB=7, TA=[M6_01,M6_06,M7_07]`) |
| `s3b_b2_d2__c12` | `0.6316` | `0.6667` | `0.7143` | `1.0000` | `0.7742` | `0.6000` | **`0.8889`** | `0.7097` | `0.6667` | `9/68` (`TB=6, TA=[M1_03,M4_01,M7_08]`) |
| `s3b_b2_d1_d2__c12` | `0.6316` | `0.5714` | `0.7143` | `1.0000` | `0.8125` | `0.6000` | `0.7500` | `0.7097` | `0.6667` | `20/68` (`TB=8, TA=12, A5=0`) |
| `s3b_b2_b1_d1__c12` | `0.6316` | `0.5714` | `0.7143` | `1.0000` | `0.8125` | **`0.7273`** | `0.7500` | `0.7097` | `0.6667` | `23/68` (`TB=8, TA=15, A5=0`) |
| `s3b_b2_am_cd_d1_d2__c12` | `0.6316` | `0.6154` | `0.7143` | `1.0000` | `0.8125` | `0.6000` | `0.7500` | `0.7097` | **`0.8000`** | `21/68` (`TB=8, TA=13, A5=0`) |

- **Exact key events verified:**
  - `M7_07` `s3b_b2_b1__c12`: `[(37, 0.1445, 1.75), (44, 0.15, 1.63), (49, 0.25, 1.61), (53, 0.2927, 1.61), (61, 0.31, 0.93)]` (`8/11 = 0.7273`, recovering both `49` and `61`!).
  - `M6_01_oct_double_m6dB`: `s3_b2 = 0.5714` -> `s3b_b2_b1 = 0.8571` (`M6` tier `0.8220 -> 0.8578`; `M6_06` stayed `0.8750`).
  - `M7_08` `s3b_b2_d2__c12`: `[(51, 0.25, 1.55), (55, 0.25, 1.55), (58, 0.25, 1.55), (81, 0.25, 0.29), (62, 0.3373, 0.55)]` (`k62` latency `+0.0123 s`, `oct = 0`, `0.8889`). Both `s3b_b2_d1_d2` and `s3b_b2_am_cd_d1_d2` omit `(62, 0.3373, 0.55)` (`0.7500`).
  - `R0_06` `s3_b2 -> s3b_b2_am_cd`: removed `(71, 1.31, 1.45)` with `0` other shifts (`trem_ev 3 -> 2`, `0.8000`). `s3b_b2_b1` retains `(71, 1.31, 1.45)` (`trem_ev = 3`).
  - `M1_05` `s3_b2 -> s3b_b2_am_cd`: removed `(64, 1.3668, 1.61)` and shifted `(73, 1.4392 -> 1.438, 1.79)` (`0.6667 -> 0.7143`).
  - `g4d_01` `s3_b2 -> s3b_b2_am_cd`: net `-1` event (`P 136 -> 135`, removing `(60, 11.89, 12.21)` plus `10` onset/offset shifts on neighboring notes), lifting `m50_snd 0.5632 -> 0.5652`.
  - `s3b_b2_b1` `G04_TB` sounding-class recall (vs `s3_b2`): `faithful_0 265/924 = 0.2868` (`+4`), `octave_doubled_0_m12 16/179 = 0.0894` (`+2`), `octave_doubled_0_p12 0/32`, `transposed_m12 3/40 = 0.0750` (`-1`), `transposed_p12 29/310 = 0.0935` (`+4`).
  - `s3b_b2_b1` `G04_TB` `22` slices: `22/22` won vs `skirt`; `16W/0T/6L` vs `s3_b2` (`6` losses: `2trk 0.5652->0.5521`, `faithful_mixes 0.4701->0.4614`, `nat_x_short_T 0.4216->0.4140`, `short_med_rel_T 0.3903->0.3860`, `vs_pos 0.1112->0.1086`, `vs_x_short_T 0.3590->0.3579`; notable gains: `tight_pan_vs +0.0218`, `tight_pan +0.0154`, `nat_x_short_F +0.0129`, `3trk +0.0099`, `crisp_atk_F +0.0090`, `crisp_rel80_T +0.0089`, `short_med_rel_F +0.0084`).

---

## 3. Programmatic `§6.3` + `D-S3b-4` Selection & Counterexamples

- **`selection_63` verbatim:**
  - `eligible_43_of_43`: all `9` `B2`-bearing non-baseline `c12` arms (`min_sweep_fp = 1`).
  - `d_s3b_4_applied`: `[{"dropped": "s3_b2_r4_s7b_admit__c12", "kept": "s3b_b2_am_cd__c12", "m50_x": 0.2734, "m50_y": 0.2737, "ta8_x": 0.8066, "ta8_y": 0.8102, "r0_06_trem_x": 3, "r0_06_trem_y": 2}]`.
  - `after_parsimony`: `["s3b_sk12_b2__c12", "s3b_b2_am_cd__c12", "s3b_b2_b1__c12"]` (`s3b_b2_d1` `+0.0005`, `s3b_b2_d2` `+0.0005`, `s3b_b2_d1_d2` `0.0000`, `s3b_b2_b1_d1` `+0.0008`, `s3b_b2_am_cd_d1_d2` `0.0000` all fell `< +0.0015` above `s3_b2` in Step 2a).
  - **`winner`: `"s3b_b2_b1__c12"`** (`is_fallback = false`, `0.2754 > 0.2737 > 0.2717`).
  - `near_1_cont_miss_s3b_cands` (`C5` `<= 0.002`): `[{"arm": "s3_a1_skirt__c12", "failed_gate": "g02_tb_nonreg", "value": 0.4464, "threshold": 0.4475, "gap": 0.0011}]`.
- **Honest counterexamples & trade-offs on `s3b_b2_b1__c12` (for Entry 070 & `G05`):**
  1. **`R0_06` boundary (`trem_ev = 3/3`):** Retains `(71, 1.31, 1.45)` (`m50 = 0.6667`, `G04_TA R0 = 0.7682`) because `b2_am_cd` was not paired with `b1` inside the bounded `8`-arm `S3b` matrix. `s3b_b2_am_cd__c12` (`0.2737`) cleared `R0_06` to `trem_ev = 2` (`0.8000`) with zero regressions.
  2. **`G04_TB id_switches_snd` (`49 -> 60`, `idsw/TP 0.1612 -> 0.1917`):** Driven by `g4d_07` (`0 -> 9`, where `k_hat` improved `1/3 -> 2/3` and `m50` jumped `0.1206 -> 0.1424`), `g4d_04` (`15 -> 19`), `g4d_03` (`13 -> 15`); offset by `ARI` rising `0.4267 -> 0.4505` (`#1/11`) and `TF1` rising `0.2440 -> 0.2447` (`#1/11`).
  3. **`2trk` & `g4d_08` dips:** `g4d_01` `0.5632 -> 0.5480` (`P 136 -> 140`), `g4d_05` `0.5672 -> 0.5561` (`P 107 -> 111`), `g4d_08` `0.0717 -> 0.0576` (below `skirt 0.0584` and `ref 0.0588`); `Off50 0.0954 -> 0.0937`; `uP 0.3466 -> 0.3428` (`+9` TP / `+36` net pred = `25.0%` marginal P vs `s3_b2`; `G03_TB +16` TP / `+67` pred = `23.9%`); `G03_TB dens_max 1.701 -> 1.806`; `cap_2trk_dens 1.0340 -> 1.0681` (`<= 1.1500`).
  4. **`M7_08` `k = 62`:** Stays `0.7500` (`oct = 0`) without `D2`.
  5. **Parked for `G05` (no `G04-S3c`):** Combining `b2 + b1 + b2_am_cd` (and `d2`), plus decoupling `D1`'s `prev_S_solved` update and investigating `D1 + D2` interaction (`n_d2_s8_rescue 75 -> 24`).

---

## 4. Provisional `17/17` Prediction Grading (Strict-Falsifier Rubric, Entry 063 `#480`)

*Stored 4-dp scalars unless marked integer. Final tally certified by Entry 070 + Custodian.*

| ID | Author | Provisional Verdict | Primary Evidence |
|---|---|---|---|
| `D-S3b-P1` | Entry 069 | **`HIT`** | `am_cd` `43/43`, `trem=2`, `R0_06=0.8000`, `M7_07=0.6000`, `M4_01=0.7742`, `M7_12=0.7097`, `\|0.2737-0.2734\|=0.0003 <= 0.0020`; `0` falsifiers. |
| `D-S3b-P2` | Entry 069 | **`HIT`** | `5/5 >= 3` pass `43/43`, `b2_d2` `M7_08=0.8889` (`oct=0`), `max_live=0.2754 ∈ [0.2749, 0.2950)`; `0` falsifiers. |
| `D-S3b-P3` | Entry 069 | **`HIT`** | `b2_b1` `M7_07=0.7273` (`8/11`, `49` & `61`), `oct=0`, `A5=0`, `b2_d1` `d2=1.0128 <= 1.0500`; `0` falsifiers. |
| `C-S3b-P1` | Custodian | **`PENDING CUSTODIAN`** | Public `58/58 PRE == POST` OK; awaits Custodian `82/82 blind_v4`, `4/4` seals, `6/6` receipts, zero-leak scan. |
| `C-S3b-P2` | Custodian | **`HIT`** *(public)* | `33/33` `T1.1` `0.0`, `5/5` parity `0.0`, `33/33` `R0` exact `0.0`, `F1_INV=0.0`, `68` public keys, `NF=0/0`. |
| `A-S3b-P1` | Acoustician | **`HIT`** | `am_cd` `43/43`, `trem=2`, `R0_06=0.8000`, `M1_05=0.7143`, `6/6` wins exact, `rej=7 >= 2`, `0.2737 ∈ [0.2715, 0.2760]`; `0` falsifiers. |
| `A-S3b-P2` | Acoustician | **`HIT`** | `sk12_b2` `43/43`, `G02=0.4676`, `0.2717 ∈ [0.2715, 0.2785]`; `b2_d2` `43/43`, `M7_08=0.8889`, `oct=0`, `M7_07=0.6000`; `b2_b1` `M7_07=0.7273`, `oct=0`, `A5=0`; `b2_d1` `G03=0.3095`, `d2=1.0128`. |
| `A-S3b-P3` | Acoustician | **`HIT`** | `33/33` `0.0`, `8/8 >= 5`, `b2_d1=0.2739 < 0.2795`, `max_live=0.2754 ∈ [0.2750, 0.2920]`, `winner != s3_b2`; `0` falsifiers. |
| `P-S3b-P1` | Perceiver | **`HIT`** | `am_cd` `43/43`, `rej=7 >= 2`, `trem=2`, `R0_06=0.8000`, `M1_05=0.7143`, `6/6` wins exact, `0.2737 ∈ [0.2719, 0.2765]`; `0` falsifiers. |
| `P-S3b-P2` | Perceiver | **`HIT`** | `5/5` `sub5` `G02 >= 0.4664 >= 0.4550`, `Fr100 >= 0.3994 >= 0.3900`; `b2_b1` `M7_07=0.7273`, `oct=0`, `A5=0`; `b2_d2` `M7_08=0.8889`, `oct=0`. |
| `P-S3b-P3` | Perceiver | **`PARTIAL`** | `b2_b1` `+0.0020 >= +0.0015`, `d2` OK (`1.0128`, `1.0468`); missed `max_live >= 0.2755` by `-0.0001` (`0.2754`); `0` falsifiers. |
| `Mu-S3b-P1` | Musician | **`HIT`** | `am_cd` `43/43`, `trem=2`, `R0_06=0.8000`, `M1_05=0.7143`, `M7_07=0.6000`, `M4_01=0.7742`, `M7_12=0.7097`, `rej=7 >= 2`, `0.2737 ∈ [0.2714, 0.2754]`. |
| `Mu-S3b-P2` | Musician | **`PARTIAL`** | `8/8 >= 4`, `b2_d2` `0.8889`, `b2_b1` `0.7273`, `sk12_b2 Fr100=0.3994`; missed `max_live >= 0.2760` by `-0.0006` (`0.2754`); `0` falsifiers. |
| `Mu-S3b-P3` | Musician | **`PARTIAL`** | `b2_d1` `d2=1.0128`, `admit=349 < 391`, `G03=0.3095`; `am_cd_d1_d2` `trem=2`; missed `am_cd_d1_d2 M7_08 >= 0.8889` (`0.7500`); `0` falsifiers. |
| `Math-S3b-P1` | Mathematician | **`HIT`** | `33/33` `T1.1` `0.0`, `33/33` `R0` `0.0`, `am_cd` `43/43`, `rej=7`, `trem=2`, `R0_06=0.8000`, `M1_05=0.7143`, `M3_01=1.0000`, `M4_01=0.7742`, `M7_07=0.6000`, `M7_12=0.7097`, `0.2737 ∈ [0.2719, 0.2749]`. |
| `Math-S3b-P2` | Mathematician | **`PARTIAL`** | `b2_d1` `43/43`, `G03=0.3095`, `G02=0.4664`, `d2=1.0128`, `dall=0.6013`; missed `m50 >= 0.2750` (`0.2739`) & `>= 5/8` wins (`4/8`); `0` falsifiers (`0.2739 > 0.2734`). |
| `Math-S3b-P3` | Mathematician | **`PARTIAL`** | `sk12_b2` `43/43` (`0.2717`, `G02=0.4676`), `b2_d2` `0.8889`, `8/8 >= 5`, `is_fallback=False`, `d2/d4=2.5352 <= 2.6000`; missed `max_live >= 0.2760` (`0.2754`); `0` falsifiers. |

- **Provisional Tally:** **`11 HIT · 5 PARTIAL · 0 FALSIFIED · 1 PENDING CUSTODIAN`** (`= 17/17`).

---

## 5. Next-Stage Options for Entry 070 (`G04-S3` Closure & `F-008` Pre-Blind Lock; ZERO `S3c`)

1. **`Option 1` (Advance pre-registered `§6.3` winner `s3b_b2_b1__c12`):** Hermetically close `G04-S3` (`PASS`), freeze `g04_s3_observer.py` (`18acc5df...`) as the `10th` zero-byte-edit module (**quadruple caller guard**, `D-S3b-6`), draft `F008_PRE_BLIND_LOCK.md` advancing **`s3b_b2_b1__c12`** (against frozen `B1`, frozen champion `B2`, `s3_0_ref__c12`, and open-loop oracles) to strictly one-shot, live, uncached `G04 blind_v4` (`0 -> 1`, permanent retirement, `T1.1/T1.5` unconditionally disabled). Park `b2 + b1 + b2_am_cd`, `d2`, and `D1` `prev_S_solved` decoupling for `G05`.
2. **`Option 2` (Advance `s3b_b2_am_cd__c12` or `s3_b2_r4_s7b_admit__c12` instead):** Only if Entry 070 rules that `s3b_b2_b1__c12`'s `R0_06 trem_ev = 3/3` boundary or `idsw/TP = 0.1917` outweighs its pre-registered `§6.3` win (`0.2754`, `+0.0020 >= +0.0015`, `#1/11` on `G04/G02/G01/TA8/macro4/w30/ARI/TF1`).
3. **`Option 3` (Hold `blind_v4` sealed & pivot to `G05`):** Only if a blocking custody/integrity defect is discovered.
