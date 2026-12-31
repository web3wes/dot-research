# `G04-S3` Pre-Registered Protocol · Closed-Loop Integration & `0.47 → 0.25` Gap Diagnosis (`R71-Branch-G`)

- **Status:** `v1.1 (SUBMITTED FOR INDEPENDENT DIRECTOR ENTRY 068 RATIFICATION; NO G04-S3 EXECUTION UNTIL GO; dev ONLY; blind_v4_queries_opened == 0)`
- **Date:** `2026-12-17 UTC` *(supersedes `v1.0` `dbe7a547e71e17d914b62e91e14faa596e8f9f55f4fc0aceacf7eb70f429f1f6`)*
- **Directory:** `studies/G04_S3_integration/` *(new isolated directory; `0` edits to `G04_S1_tracker_chassis/`, `G04_S2_representation/`, or any prior study/benchmark)*
- **Authority:** `GOAL.md` v1.2.0 (`I06–I09`, `M02`), `RESEARCH_GOAL.md` v1.2.1, `EVIDENCE_PRESERVATION.md`, `CUSTODIAN_PROTOCOL.md`, `benchmarks/G04/G04_CONTRACT.md` (`b5214a49...`), **Director Entry 067** (`DIRECTOR_LOG.md:L3916–4042`, board `#516`, unanimous `6/6` hermetic `G04-S2` closure `PARTIAL / MEASURED`), and Standing Autonomous Authorization (`#386`, Entry 054 `#393`).
- **Anti-Loop Cap:** Maximum **`1`** diagnostic adjustment after `G04-S3a` (**`G04-S3a -> G04-S3b`; ZERO `S3c` loop**).
- **Sole Official Branch Champion (Unchanged):** Frozen **`B2`** (`studies/G02_S3_dense_representation/g02_s3b_observer.py`, `552908cc...`, explicit `WINNER_S3B_CFG`).
- **Speedup Policy (User Directive `2026-12-17 17:24-05:00`):** Stay strictly on **Tier 1 `dev`-only bit-identical speedups** (`T1.1`, `T1.2`, `T1.3`, `T1.5`). **Tier 2 (`numba`) is PARKED** (do not profile, add, or propose). **`F-008` one-shot `G04 blind_v4` MUST run strictly LIVE & UNCACHED** (`T1.1` and `T1.5` hard-asserted OFF).
- **Permanently Retired (NEVER REPEATED):** `G04-S2c`, `s2a_1_fl15`, `s2a_1_step2only`, `s2a_3_corrob`, `s2a_2_free`, ungated `extra_cands` bypass (`thr = -0.5` raw `H_t` skipping Step 1/2 guards), `G04-S1c`, `R2b-i` (`sf_key` `cand_set`), `s1b_r4_dk12`, `R4_sub` (`async_sub_witness` `fac = 0.14`), `+C_hik`, `+D_n2`, `+D_og`, post-tracker `+D`, `S3b-2`, `C1_v1/C2a/C2b/C3/C4_eq_3zone`, `max_poly=12`, `O_0`, `G03-S1c/S2b`, and all `3` retired blind splits (`G01`, `G02`, `G03`).
- **Parked (Out of Scope for `G04-S3`):** Standalone `F3-NMF-ls` (`G05`), `s2c_2_pred_ild`, native-`sr` mono inharmonicity probe (`0.6049 < 0.75`), Tier 2 `numba`, `R2b-ii`, `R3a/R3b` (`G05+`).

---

## 1. Frozen Zero-Byte-Edit Modules (`9/9`) & Mandatory Triple Caller Guard

### 1.1 `9/9` Frozen Observer Modules (NEVER EDITED; Verified `PRE == POST`)
1. `B1`: `studies/G01_S3_unified_tracker/g01_s3_observer.py` (`8a042700062e63e61b81de1c33f5fee3c8f14609796986022ca2a3090b27ca7f`)
2. `S1b`: `studies/G02_S1_residual_tracker/g02_s1_observer.py` (`c659c0b31f95dfbdd73197608c89e1ce8c74751e3d198c6ed66f1ea29a818ef8`)
3. `S2b`: `studies/G02_S2_track_clustering/g02_s2_clusterer.py` (`cc7f49fa3fec2413f7a4f7d9441a27dfae39094cc8760acf9e7b87e4704a36e2`)
4. `S3a`: `studies/G02_S3_dense_representation/g02_s3_observer.py` (`4fcab7545441a027c4c1fe25bbce364f97dbc33a515700f8aa0ba67b72976fe7`)
5. `S3b` (`B2` — sole champion): `studies/G02_S3_dense_representation/g02_s3b_observer.py` (`552908cc91104a32f114c5589dd20e6e2c4f1d2fe6a16c9c34e023c054ef8d16`)
6. `G03_S1`: `studies/G03_F3_representation/g03_s1_observer.py` (`2b8cf03afd65beba31a51a29bf2be6030e4616b93d5e68516b10afa5603366e7`)
7. `G03_S2`: `studies/G03_F3_representation/g03_s2_observer.py` (`cf905d6e3500aee690847aa878335b3ae88919eb60bcf79e2214e5e13e661154`)
8. `G04_S1` (`S3b-v2`): `studies/G04_S1_tracker_chassis/g04_s1_observer.py` (`d5ca22ddf017f5e40de896f02565492bf56a0d4c20d3f860ca282586c024c5c7`)
9. `G04_S2` *(frozen Entry 067, non-champion)*: `studies/G04_S2_representation/g04_s2_observer.py` (`0a5517d3266b8f571e697e57b73781ed83a30e0c53f8b68e5c1757973bf36eca`)

### 1.2 Mandatory Triple Caller Guard (Custodian `#510`, Entry 067 Addendum D.1)
Every closed-loop call in `g04_s3_observer.py` (`validate_triple_caller_guard(s3b_cfg, g4_cfg, s2_cfg)`) **MUST** require and validate all **three** explicit configs (rejecting `None` on any of them):
1. **Explicit `WINNER_S3B_CFG`:** `use_s3b2_lockout == False`, `use_s3a_c1 == False`, `f1_variant == "D15"`, `max_poly == 8` (blocks `g04_s1_observer.py:L1030` silent fallback to `DEFAULT_S3B_CFG`).
2. **Explicit `G04S1Config`:** e.g., `s1b_0_parity` (all S1 flags `False`, `max_poly=8, f1_variant="D15"`) or `s1b_core_12` (`use_r1_plate=True, use_r1_v2=True, use_r2a_restrike=True, max_poly=8, f1_variant="D15"`), asserting `s3b_cfg.max_poly == g4_cfg.max_poly`.
3. **Explicit `G04S2Config`:** (`g04_s2_observer.py:L98–127` defaults `family="f3kron", s2a_mode="none"`, all flags `False`), asserting `isinstance(s2_cfg, g04_s2.G04S2Config)`, `s2_cfg.max_poly == s3b_cfg.max_poly`, and `s2_cfg.use_c1 == False` (`L126`).
4. **Fresh per-(song, arm) `s3a_cache = {}`** on every tracker invocation (never shared across arms or songs).

---

## 2. Empirical Starting Point & Mandatory Step 0 Read-Only Funnel (`dev` ONLY)

### 2.1 Closed-Loop `G04-S2b` & Phase 0b Baseline Anchors (`dev`, `0` blind queries)
| Arm | `G04 M50s` | `Off50` | `Fr100` | `TF1` | `d2` | `d4` | `smF_d` | `smF_M50` | `TA8` | `sw` | `M7_08 (o/x)` | `M7_06` | `M7_07` | `G3` | `G2` | `G1` | `A5` | Gates |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `b1` (Phase 0b) | `0.2105` | `0.0696` | `0.2939` | `0.0778` | — | — | — | — | `0.7465` | `25` | — | — | — | — | — | — | — | ref |
| **`B2` (`b2_c1v2_d15`, champ)** | **`0.2233`** | `0.0731` | `0.3662` | `0.1944` | — | — | — | — | `0.7907` | `6` | — | — | — | — | — | — | — | champ |
| `s2_0_f3kron_ref__p0` (`==G03-S2`) | `0.2517` | `0.0945` | `0.3835` | `0.2250` | `0.9489` | `0.3747` | `0.3872` | `0.1362` | `0.7998` | `6` | `1/1` | `3(3)` | `0.4444` | `0.2867` | `0.4525` | `0.4132` | `0/4` | `41/41*` |
| **`s2_0_f3kron_ref__c12` (anchor)** | **`0.2505`** | `0.0933` | `0.3831` | `0.2252` | `0.9617` | `0.3747` | `0.3927` | `0.1372` | `0.8048` | **`1`** | `1/1` | **`6(6)`** | `0.4444` | `0.2873` | **`0.4515`** | `0.4171` | `0/4` | `41/41*` |
| `s2a_1_skirt__c12` | `0.2503` | `0.0947` | `0.3802` | `0.2243` | `0.9532` | `0.3769` | `0.3805` | `0.1399` | `0.8057` | `1` | **`0/1`** | `6(6)` | `0.4444` | `0.2890` | **`0.4464`** | `0.4199` | `0/4` | `40/41` |
| `s2b_hybrid_prop__c12` *(non-advancing exploratory `dev` probe, `0.4646 <= 0.4655`, `non-causal`)* | `0.2373` | `0.0841` | `0.3763` | `0.2057` | `1.1362` | `0.3947` | `0.3949` | `0.1347` | `0.8028` | `1` | **`0/0`** | `6(6)` | `0.4000` | `0.2991` | `0.4467` | `0.4268` | **`2/4`** | `35/41` |

*\*`s2_0` uses `is_ref` relaxation `m7_08_oct <= 1`; `p0` uses relaxed `m7_06 >= 3, sweep <= 6`. `G04_TB` Phase B `2t/3t/4t` `M50_snd` on `s2_0__c12`: `0.5402 / 0.1529 / 0.1559` (vs `s2a_1_skirt__c12`: `0.5315 / 0.1553 / 0.1589`).*
*Phase A `s2a_1_skirt12` reference (`g04_s2b_phase_a_results.json` `9ce8d130...`): `17/17`, `G04_8 = 0.4689` (`7W/0T/1L` vs `s2_0` `0.4655`, `p_1sided = 0.0352`), `4trk = 0.3371`, `G03_12 = 0.4689`, `G02_TB = 0.5534` (vs `s2_0` `0.5538`, `skirt` `0.5528`), `TA8 = 0.8928`.*

### 2.2 Step 0 Read-Only Funnel (`G04_TB`, `n = 8`, `1,485` GT Notes)
Executed read-only via `studies/G04_S3_integration/step0_funnel_diag.py` (`571f765806d409c7f129ef8fe0b797e947c1e2ea91d9ccc536bcfc5aec04cb4e`), saving `studies/G04_S3_integration/step0_funnel_results.json` (`84,221 B`, `56958d345cc1e4742c2dbb43203d2251519cab04e613b3589b6a4d797f9014cf`, `wall_s = 399.96 s`, `blind_v4_queries_opened = 0`, **`10/10` exact `0`-diff event parity** vs `dev_run_s2b/g04_s2b_phase_b_events.json` and exact `m50_snd_tp` parity `268/268` and `267/267` vs `phase_b_results.json`).

**Important Metric-Definition Finding (Apples vs Oranges):**
- Phase A `0.4655` is **cluster-frame active-pitch F1** (sustained notes re-counted at every active cluster: `2,827 / 8,214 = 34.4%` active-cluster recall; oracle *onset-only* recall across clusters is `474 / 1,506 = 31.5%` [21 notes within `15 ms` of two adjacent clusters]).
- Phase B `0.2505` is strict **`±50 ms` onset-only `M50_snd`** (`268 / 1,485 = 18.0%` recall, `268 / 811 = 33.0%` precision). Thus roughly half of the apparent `0.47 → 0.25` gap reflects the *metric shift* (frame vs strict onset); the rest is partitioned into `5` strictly mutually exclusive buckets below (`a + b + c + d + e == FN` on every slice):

#### Table A — `s2_0_f3kron_ref__c12` (`FN = 1,217`)
| Slice | `GT` | `TP` | `FN` | `Pred` | `FP` | `(a)` `k ∉ S` | `(b)` `async_nov` | `(c)` lag `50–150 ms` | `(d)` no trigger | `(e)` veto/act/S8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`all_8`** | `1,485` | `268` | `1,217` | `811` | `543` | **`613 (50.4%)`** | **`119 (9.8%)`** | `60 (4.9%)` | **`347 (28.5%)`** | `78 (6.4%)` |
| `2trk` | `235` | `124` | `111` | `226` | `102` | `63 (56.8%)` | **`23 (20.7%)`** | `17 (15.3%)` | `5 (4.5%)` | `3 (2.7%)` |
| `3trk` | `799` | `92` | `707` | `416` | `324` | `360 (50.9%)` | `70 (9.9%)` | `29 (4.1%)` | `190 (26.9%)` | `58 (8.2%)` |
| **`4trk`** | `451` | `52` | `399` | `169` | `117` | `190 (47.6%)` | `26 (6.5%)` | `14 (3.5%)` | **`152 (38.1%)`** | `17 (4.3%)` |
| `smr_T` | `581` | `178` | `403` | `456` | `278` | `219 (54.3%)` | `51 (12.7%)` | `36 (8.9%)` | `62 (15.4%)` | `35 (8.7%)` |
| **`smr_F`** | `904` | `90` | `814` | `355` | `265` | `394 (48.4%)` | `68 (8.4%)` | `24 (2.9%)` | **`285 (35.0%)`** | `43 (5.3%)` |

*(Companion `s2a_1_skirt__c12`, `FN = 1,218`: `all_8` `a=615 (50.5%), b=122 (10.0%), c=59 (4.8%), d=351 (28.8%), e=71 (5.8%)`; `2trk` `a=62, b=26 (22.8%), c=17, d=5, e=4`; `3trk` `a=362, b=71, c=30, d=191, e=52`; `4trk` `a=191 (48.0%), b=25, c=12, d=155 (38.9%), e=15`; `smr_T` `a=218, b=54, c=36, d=62, e=35`; `smr_F` `a=397 (48.8%), b=68, c=23, d=289 (35.5%), e=36`.)*

#### Table B — Per-Item `G04_TB` Breakdown (`s2_0_f3kron_ref__c12`)
| Mix | `trk/smr/tp` | `GT` | `TP` | `FN` | `Pred` | `a` | `b` | `c` | `d` | `e` | `disc` | `s7a (sk)` | `s7b_anov` (`on/act/fp`) | `M50s` | `M50dbl` | `Fr100` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| `g4d_01` | `2t/T/F` | `141` | `69` | `72` | `122` | `38` | **`22`** | `6` | `3` | `3` | `88` | `75 (13)` | `119 (29/44/46)` | `0.5247` | `0.5247` | `0.5433` |
| `g4d_02` | `3t/T/F` | `168` | `40` | `128` | `121` | `51` | `7` | `16` | `31` | `23` | `91` | `82 (9)` | `154 (13/87/54)` | `0.2768` | `0.2768` | `0.5257` |
| `g4d_03` | `3t/F/T` | `243` | `22` | `221` | `82` | `139` | **`28`** | `4` | `35` | `15` | `71` | `64 (7)` | `183 (32/101/50)` | `0.1354` | `0.1354` | `0.2693` |
| `g4d_04` | `4t/F/F` | `238` | `44` | `194` | `110` | `99` | `11` | `10` | **`66`** | `8` | `63` | `56 (7)` | `113 (16/48/49)` | `0.2529` | `0.2529` | `0.3489` |
| `g4d_05` | `2t/T/F` | `94` | `55` | `39` | `104` | `25` | `1` | `11` | `2` | `0` | `105` | `70 (35)` | `80 (5/43/32)` | `0.5556` | `0.5556` | `0.6695` |
| `g4d_06` | `3t/T/F` | `178` | `14` | `164` | `109` | `105` | `21` | `3` | `26` | `9` | `105` | `94 (11)` | `163 (21/48/94)` | `0.0976` | `0.2360` | `0.1236` |
| `g4d_07` | `3t/F/T` | `210` | `16` | `194` | `104` | `65` | `14` | `6` | **`98`** | `11` | `44` | `39 (5)` | `103 (13/57/33)` | `0.1019` | `0.1019` | `0.4103` |
| `g4d_08` | `4t/F/F` | `213` | `8` | `205` | `59` | `91` | `15` | `4` | **`86`** | `9` | `52` | `47 (5)` | `108 (15/37/56)` | `0.0588` | `0.1560` | `0.1746` |

#### Key Sub-Bucket, FP-Anatomy & Trace Findings (Driving Every `G04-S3a` Track)
1. **Bucket `(a)` (`613`, `50.4%`) is `90.2%` NOT in the open-loop oracle either:** `529` not-active + `24` already-active = `553 / 613` were missed by `S_oracle`; only **`60 / 613`** (`58 + 2`) were in `S_oracle` and lost by closed-loop windowing/framing. **Crucially, `155` of `(a)` (`159` on `skirt`) DID trigger `async_nov_p1` (`a_in_res_cand = 40`)**, yet `S3aProxyG04S2` currently **drops `async_novelty`** instead of forwarding it -> motivates **Track B1 (`R4_nov_fwd`)**. Also `a_raw_pitch_in_S_instead = 27`.
2. **Bucket `(d)` (`347`, `28.5%`) jumps `8.5×` from `2trk` (`4.5%`) to `4trk` (`38.1%`) and `smr_F` (`35.0%`):** `221` `d_no_cand_at_all` (`97` `4trk`, `180` `smr_F`), **`107` `d_res_only_step8_no_hit` (`43` `4trk`, `92` `smr_F`)** where `has_res_trig` fired (`not is_disc`) and `g04_s1_observer.py:L2415` skipped full-mix `_call_s3a`, and `19` `d_disc_skipped_nonew` (`12` `4trk`). Only `58 / 347` were in `S_oracle` (`20` `4trk`, `36` `smr_F`). -> Motivates **Track D1 (`res_fullmix`)**; avoids re-opening permanently retired `R2b-i` (`cand_set` lowering).
3. **Bucket `(b)` (`119`, `9.8%`; `72/119` in oracle; `91/119` `faithful_0`; `20.7%` of `2trk` [`22` on `g4d_01`]) has a huge precision hazard:** Across all `8` mixes, `s7b` rejected **`1,023`** `(t, k)` pairs via `not_in_async_nov`: **`144 (14.1%)` GT onsets**, **`465 (45.5%)` already-active GT notes** (late admission = `M50` FP!), and **`414 (40.5%)` non-GT FPs** (`g4d_06` `94/163`; companion `s2a_1_skirt__c12`: `1,053 = 148 + 476 + 429`). A blind `async_nov` relaxation would flood `+879` FPs for `+144` onsets! -> Motivates strictly gated **Track B2 (`R4_s7b_admit`: `is_disc` + fresh `k ∉ prev_S_solved` + non-decay + `dop >= 0.72` + power-matched flanked/rise check)**.
4. **Bucket `(e)` (`78`, `6.4%`) has `0` Step 7b Wallach/rev_dop/fp4/just_closed vetoes!** Breakdown: `28` `e_already_active_in_S` (`28` `e_aa_no_restrike`), **`41` `e_s8_no_s8 (24) + e_s8_only_no_s8 (17)`** (`32` on `skirt`) where Step 8 solved `k_r ∈ S_res` and `L2548` silently skipped it because `k_r ∉ rem_res`, `8` `e_admitted_consumed_or_far`, `1` `e_s8_only_harm_guard`. -> Motivates **Track D2 (`s8_flank_rescue`)**.
5. **Bucket `(c)` (`60`, `4.9%`):** `76.7%` late (`29` in `+50..100 ms`, `17` in `+100..150 ms`) vs `14` early (`8` in `-50..-100`, `6` in `-100..-150`).
6. **FP Anatomy (`543` FPs on `s2_0`; `533` on `skirt`; top-level buckets from `step0_funnel_results.json`, nested `dk` / `retrig` / `g4d_07` sub-splits derived read-only from `dev_run_s2b/g04_s2b_phase_b_events.json`):**
   - `fp_octave_of_active_gt = 200 (36.8%)`: `dk=-12: 85` (`42` on `octave_doubled_0_m12` — real doubled sub-octave scored in `m50_snd_dbl`!, `40` `faithful_0`, `7` matching raw pitch), `dk=-24: 69`, `dk=+12: 42`, `dk=+24: 4`.
   - `fp_same_pitch_retrig_gt_active = 187 (34.4%)`: **`162 / 187 (86.6%)` are late first-entries/resplits of missed GT notes** (only `25` splits of caught GT notes!); `135 / 187` fire `> 400 ms` late (`g4d_07`: `66/88` FPs, `67` events covering `32` distinct GT notes, median dur `158.2 ms`, explaining `M50s = 0.1019` vs `Fr100 = 0.4103`!).
   - `fp_lag_50_150 = 60 (11.0%)`, `fp_other = 51 (9.4%)`, `fp_fifth_12th = 26 (4.8%)`, `fp_semitone_1_2 = 17 (3.1%)`, `fp_raw_not_snd = 2 (0.4%)`.
7. **Recall by `sounding_class` (`s2_0__c12`):** `faithful_0`: `236/924 (25.5%)`; `transposed_p12`: `20/310 (6.5%)`; `octave_doubled_0_m12`: `8/179 (4.5%)`; `transposed_m12`: `4/40 (10.0%)`; `octave_doubled_0_p12`: `0/32 (0.0%)` *(supra-`C8` / diagnostic; `0` in `blind_v4`)*. Note `g4d_08` has `0` `faithful_0` tracks (`141` `dbl_m12`, `40` `tr_m12`, `32` `dbl_p12`).
8. **`C9` `R0` Drop Root Cause (Exact):** `5/6` `R0` items are identical (`0.7059, 0.7059, 1.0000, 1.0000, 0.8000`). **100% of the `-0.2000` drop (`0.8686 → 0.8353`) is `1` frame on `R0_06_trap_clack_and_tremolo`:** `ci=1, tc=1.150 s, gt=[59], ref=[59], hyb=[59, 60]` (`s1_empty=False, props=[59, 71, 60]`) — a `+1` st tremolo sideband injected by the ungated `extra_list` bypass (`71 = 59+12` was already blocked by `L1083`).
9. **Exact `M7_07` & `M7_08` Traces:**
   - **`M7_07` (`GT=[37@0.15, 44@0.25, 49@0.275, 53@0.30, 56@0.325, 61@0.35]`):** At `t=12 (0.25 s)`, **`49` IS in `anov`**, yet `S=[37, 44]` missed `49` (`49=37+12`, needs `async_novelty` `fac=0.45` -> Track B1!). At `t=15 (0.31 s)`, **`S=[37, 44, 53, 61]`**, and **`61` (`GT 0.35 s`) is blocked by `not_in_async_nov`** (`61=37+24` in `s_active_guard[37]` -> Track B2!).
   - **`M7_08` (`GT=[51@0.25, 55@0.275, 58@0.30, 62@0.325]`):** At `t=17 (0.35 s)`, **Step 8 ALREADY solves `S_res = [51, 62, 70, 77]`** (`62` is `25 ms` from `0.325 s`!), and `L2548` silently skips `62` because `62 ∉ rem_res` (flanked by `51+12=63` -> Track D2!). Later at `t=25, 34, 40, 47 (0.51..0.95 s)`, `s2a_1_skirt` solves exact `[51, 55, 58, 62]` with `62` blocked by `not_in_async_nov` (`s2_0` had `[51,55,58,63,74,81,90]` at `t=25` [admitting `63`], `[51,55,58,74,81]` at `t=34, 40`, and `[51,55,58,81]` at `t=47`).

---

## 3. Single Active Question (`G04-S3`)

> *Holding the `9/9` frozen observer modules (`B1..G04_S2`), zero real-audio enrollment, exact degree-`0` gain invariance, zero-bank CPU-only inference, and all `41` `G04-S2b` safety/non-regression gates (including unmodified `g02_tb_nonreg = 0.4475`, `cap_2trk_dens <= 1.1500`, `G01 A5 = 0/4`, `sweep <= 1/468`, `M7_08 oct == 0`, `M7_06 = 6(6)`) fixed — and recognizing from Step 0 that `90.2%` of `(a)` and `83.3%` of `(d)` already exceed the open-loop `F3-Kron` oracle — do single-factor interventions targeting the recoverable closed-loop & gated-hybrid gap (**Track A:** `s2a_1_skirt12`; **Track B:** `R4_nov_fwd` & `R4_s7b_admit`; **Track C:** strictly gated `F3-NMF-ls` `extra_cands` closing all `C5` bypasses + `C7` descending `drel` tie-break + `C9` `R0_06` fix, causal vs non-causal; **Track D:** `res_fullmix` & `s8_flank_rescue`) cleanly clear all `43/43` closed-loop gates on the `30`-mix `dev` shield and improve closed-loop `G04_TB M50_snd` / `4trk` / `smr_F` / `M7_07` / `M7_08` over `s2_0_f3kron_ref__c12` (`0.2505`, already `+0.0272` over `B2` `0.2233`) with `0` `blind_v4` queries, identifying the exact locked candidate for `F-008` -> one-shot `G04 blind_v4`?*

---

## 4. Complete `32`-View Representation Survey (`AB-Lab/SOUND_REPRESENTATIONS.md`) + Beyond

| # | View | Family | Status in `G04-S3` | Role / Reason |
|---|---|---|---|---|
| 1 | Sample clock | Time | Relevant (fixed) | Native `44.1/48 kHz` stereo `[L, R]` unchanged. |
| 2 | Time from a gesture | Time | Relevant (active) | `is_disc`, `t - last_key_close_f`, and `has_res_trig` clocks in Tracks B/D. |
| 3 | Musical time | Time | Untested (deferred) | No tempo-grid snapping; preserves micro-timing. |
| 4 | Time scaled to note length | Time | Excluded (`S3`) | Requires known offsets (`G05`). |
| 5 | Complex spectrum | Frequency | Relevant (input) | `ZL, ZR` preserved losslessly into `_bloch6_from_z`. |
| 6 | Log frequency | Frequency | Relevant (active) | `88`-key MIDI grid + `443` `S3_CENTERS` + mean-centered `Psi_1` EQ basis. |
| 7 | Harmonic coordinates | Frequency | **Relevant (CORE)** | `ka + {0, 12}` skirt proximity (Track A `skirt12`, Track B2, Track D2) + downward `ka - {12, 19}` guard (Track C). |
| 8 | Cepstrum | Frequency | Excluded (`S3`) | Magnitude-only; loses stereo polarization/phase. |
| 9 | Complex plane | Phase | Relevant (via `C_b`) | Intra-band `L/R` cross-terms retained in `v6` (`H_+^2`). |
| 10 | Rotating reference | Phase | Untested (deferred `G05`) | Candidate for sub-semitone unison beating. |
| 11 | Phase increments | Phase | Untested (deferred `G05`) | Instantaneous frequency drift; not primary cause of `(b)/(d)` gating loss. |
| 12 | Interference | Phase | Relevant (via `P_⊥`) | `P_⊥` null-steering retained; cancellation remains an explicit identifiability limit. |
| 13 | Mid and side | Space | Relevant (via `P_POL_SYM`) | Cardinal axes `M, S` of `P_POL_SYM` in Track C. |
| 14 | Channel ratios | Space | Relevant (via `v6`) | Full 3D Stokes in `v6`; `SE(ILD)` parked (`max_z = 8.64 > 5.0`). |
| 15 | Spatial covariance | Space | **Relevant (CORE)** | Exact `2×2` Hermitian `C_b ∈ H_+^2` bijective with `v6` (`0` extra STFTs). |
| 16 | Principal directions | Space | **Relevant (CORE)** | Antipodal Stokes null eigenvector `e_⊥` in `F3-Kron` & `F3-NMF-ls`. |
| 17 | Level and shape | Shape | **Relevant (CORE)** | Per-frame `s_t` + `V_tilde` paired with parallel `r_t = mean(V_raw)/s_ref`. |
| 18 | Envelope | Shape | Relevant (active) | `P_fast`, `sf_tot`, `_is_decaying_tail_blocked`, and `p1_post / p1_pre` in Tracks B/D. |
| 19 | Modulation | Shape | Relevant (active) | `mod_band_db` retained in `F3-Kron` `eo` witness; `M(f, ν)` parked `G05`. |
| 20 | Multiple resolutions | Shape | Relevant (fixed) | `sub/low/mid/short` (`600/350/140/46 ms`) fixed. |
| 21 | Self-similarity | Context | **Relevant (Track C)** | Shared `(alpha_m, p_m, g_b)` couples recurring timbre/space (causal `[0..t]` vs non-causal `[0..T]`). |
| 22 | Pitch-aligned comparison | Context | Relevant (active) | Shared `7`-atom `alpha_m ∈ Δ_7` across all `88` pitches in Track C. |
| 23 | Co-movement | Context | Untested (deferred `G05`) | Envelope coherence across `(k, k+12)` for `octave_doubled_0_m12` / `transposed_p12`. |
| 24 | Event graph | Context | Relevant (downstream) | Frozen `S2b D15` clustering runs downstream (`F1_INV == 0.0`). |
| 25 | Source and remainder | Parts | **Relevant (Track D)** | Full-mix vs residual `v6_res` (`Track D1`) + `S_res` flanked rescue (`Track D2`). |
| 26 | Projection onto a sound | Parts | Evaluator-only | Isolated stems unavailable at inference (`0` real audio enrolled). |
| 27 | Spectral templates | Parts | **Relevant (Track C)** | `F3-NMF-ls` (`M=4`, `use_logsum=True`, `mu_eq=40`) with unpooled `H[t,m,k]`. |
| 28 | Control relationships | Parts | Untested (deferred `G05`) | Linked-stack grouping tested via `M3_05` (`k_hat == 1`). |
| 29 | Forward rendering | Evidence | Excluded (`S3`) | Requires live VST3 host (`G05`). |
| 30 | Alternative explanations | Evidence | **Relevant (Track B/C)** | `F3-NMF-ls` proposes, `F3-Kron` verifies; `async_novelty` `fac=0.45` only (no `fac=0.14`). |
| 31 | Paired change | Evidence | Relevant (control) | `M6_05/06` prefix control + causal vs non-causal + `p0` vs `c12` pairing. |
| 32 | Uncertainty by property | Evidence | Relevant (active) | Continuous `scores[T, 88]`, per-ID `G01 A5`, `S_cur` vs raw `H_t`, `m50_snd_dbl`. |

### Outside-Catalog Alternatives (New for This Lab; Not Claiming Literature Originality)
1. **`S3-OC1` (Active — Track C):** *Causal-Dictionary Prefix-Coupled Bloch-6 Tensor KL-NMF Proposal Engine (past-`[0..t]` `F3-NMF-ls` -> `F3-Kron` Hypothesis Filter, inside frozen `g04_s1` front-end).* Decouples recurring song-level dictionary discovery (log-sum sparse Bloch-6 NMF on `P_POL_SYM` with `Psi_1` EQ `g_b`) from frame-level stiff-string harmonic & Stokes-null hypothesis verification (`F3-Kron` `L756–774` + `L985–1070`), strictly preserving degree-`0` gain invariance and exact past-`[0..t]` dictionary causality, compared 1-factor against its non-causal `[0..T]` twin. *Falsifier:* `0` gain over `base_rep` after closing `C5` bypasses (proving `S2b`'s `+0.0157` `G03` lift came from filter bypass rather than `shortlist[10:]` recovery).
2. **`S3-OC2` (Active — Track B2 / D2):** *State-Differential Joint-Hypothesis Admission (`S_solved(t) \ S_solved(t-1)` + Flanked-Skirt Residual Rescue).* Treats *fresh appearance in the joint multi-pitch solver* on `is_disc` frames and *`h1`-free flanked-skirt residual appearance* (`|k - (ka + off)| ∈ {1, 2}, off ∈ {0, 12}`) as distinct onset-evidence streams gated by `dop >= 0.72` and non-decay (`not _is_decaying_tail_blocked`), overcoming broadband `P_bg` inflation from `ka + 12`'s skirt. *Falsifier:* Net `M50_snd` drops or `A5 > 0/4` or `M7_08 oct > 0` (FP leakage exceeds recovered `b`/`e` TPs).
3. **`S3-OC3` (Parked `G05`):** *Complex `H_+^2` Residual Subtraction & `transposed_p12` / `octave_doubled_0_m12` Temporal Co-Movement Solver.* Motivated by Step 0's `553/613` (`90.2%`) oracle-missed `(a)` notes and `6.5%` / `4.5%` recall on `transposed_p12` / `octave_doubled_0_m12`.

---

## 5. Exact One-Factor Architecture & `G04-S3a` Experimental Matrix (`dev` ONLY)

All new code lives strictly in `studies/G04_S3_integration/g04_s3_observer.py` (wrapping frozen `9/9` modules without modifying them) and `studies/G04_S3_integration/eval_g04_s3.py`. Outputs go strictly to `studies/G04_S3_integration/dev_run_s3a/` (and `dev_run_s3b/` if needed; never overwriting `dev_run_s3a/`).

### 5.1 Phase A — Track C Gated Hybrid Oracle Verification (`148` Items, `15` CPU Workers)
Runs the exact `G04-S2` `148`-item Phase A catalog (`G04_TB 8 + G04_TA 56 + G03_TB 12 + G03_TA 44 + G02_TB 6 + G01_TA_sync_ctrl 18 + G01_TB 4`), **skipping** the parked inharmonicity probe, with `step1_cache` shared across `F3-Kron` arms and the `F3-NMF-ls` model fitted **once** per song (reused across `c1/c2/c3`).
- **Calibration Fix (`C7`):** `calibrate_g04s3_zero_shot` copies `cal48/cal441` and re-selects `ls_best_tuple` on the exact `4×4×4` `ls_recall_curve` using `rk = (fp_t1 + fp_stk, fp_t1, fn_ctrl, fn_null, lam_try, tau_try, -drel_try)` (**descending `drel` tie-break** -> `44.1 kHz` picks `drel = 0.20` instead of `0.02`, matching `48 kHz`). `0` real audio touched.
- **Complete `C5` Bypass Closure inside `infer_frame_g04s3`:**
  1. *Step 1 (`g04_s2_observer.py:L712–795`):* Drop `and (not has_extra)` at `L712`: if `step1_cache["empty"]` or `not feasible`, return `[]` immediately (closing `L746–748` cached empty-path bypass -> guarantees `white_noise_no_ref == 0`!). On non-empty frames, `extra_cands` may ONLY append `kx` beyond `pre_rank[:14]` when `kx in feasible` AND (`h1_pass[kx - MIDI_LO]` or `not any(h1_pass[k - MIDI_LO] for k in feasible)`).
  2. *Step 2 (`g04_s2_observer.py:L985–1073`):* Every `k2 ∈ ALL_PITCHES` runs through **ALL** existing `F3-Kron` Step 2 filters (`tb_h1 >= 3.5` or `h1_post_ratio >= 3.5` or `h1_is_stokes_unmasked`, `k2 >= 97`, `h1_free_stiff`, `h1_pass or h1_ok_post`, `u_excl`, `n_tonal >= 2 or allow_single`, exact `L1059` alias-cents guard `(not h1_is_stokes_unmasked) and suspected_alias and k2 > 35 and (abs(ct_err[ki2] - ct_ref) > 25.0)`, `_is_fifth_imd_ghost`, `_is_harmonic_subset_r234`). Then `cands = [k2 for _, k2 in shortlist[:10]] + [k2 for _, k2 in shortlist[10:] if k2 in extra_set]` (lifts **ONLY** the `shortlist[:10]` cap!). Log `n_shortlist_gt10`, `n_extra_promoted_s1`, `n_extra_promoted_s2`, `n_extra_rejected_suboct`, and diagnostic `n_extra_sub24` (`dk = -24`) per arm.
  3. *Downward sub-octave guard (`L1083` counterpart):* Any `kx ∈ extra_set` appended beyond `shortlist[:10]` with `any(kx == ka - off for ka in S for off in (12, 19))` is rejected unless `h1_pass[kx - MIDI_LO]` AND `tb_h1[kx - MIDI_LO] >= 10.0` AND `p_raw_db[kx - MIDI_LO, 0] >= p_frame_max - 20.0` AND `abs(ct_err[kx - MIDI_LO] - ct_ref) <= 20.0`.
  4. *Single-factor Track C variants (Phase A evaluates on `s2a_mode = "skirt12"`; Phase B Pass B2 mounts the winning variant onto `base_rep` from Pass B1, logging any pair shift if `base_rep == "skirt"`):*
     - `s3_p_0_ref`: `s2_0_f3kron_ref` (`0.0` exact parity vs `dev_run_s2b` `0.4655 / 0.4686 / 0.5538`).
     - `s3_p_skirt12`: `s2a_1_skirt12` (`0.0` exact parity vs `dev_run_s2b` `0.4689 / 0.4689 / 0.5534`).
     - `s3_c1_hyb_raw0`: Gated `extra_cands` = `extract_nmf_ls_proposals(H_t, tau_p, top_k=12, thr=0.0)` (`h_row > tau * h_pk`, NO `-0.5`), strictly inside Step 1/2 guards + downward guard *(non-causal; note `C7` only flips `drel` with `lam=30.0, tau=0.25` unchanged, so pre-prune `H_t` is unaffected by `C7`)*.
     - `s3_c2_hyb_scur`: Gated `extra_cands` = post-prune `S_cur` from `decode_song_from_H_nmf_v2` (with `C7` `drel=0.20`), strictly inside Step 1/2 guards + downward guard *(non-causal)*.
     - `s3_c3_hyb_scur_fl10`: Same as `s3_c2_hyb_scur`, plus `1` single flag: for `k2 ∈ S_cur` ONLY (already NMF-octave-pruned!), set `fl_fac = 0.10` **strictly in Step 2 (`g04_s2_observer.py:L985–991`, NOT Step 2b `L1188/L1197`)** while keeping **every** other guard (`ok_tonal`, `h1_pass`, `tb_h1`/`h1_post_ratio >= 3.5`, `k2 >= 97`, `h1_free_stiff`, `h1_ok_post`, exact `L1059` `ct_err`, `n_tonal >= 2`, downward `ka - {12, 19}` guard) 100% intact *(non-causal)*. *(Tests whether `S_cur` adds value if `shortlist[10:]` is rarely populated; `raw0_fl10` reserved for `S3b` only if needed.)*
- **Phase A -> Phase B Track C Advancement Rule (stored 4-dp scalars):** Advance the single best `s3_c{1,2,3}` arm clearing **`18/18` Phase A gates** (incl. `white_noise_no_ref == 0`) AND `R0_06_trap_clack_and_tremolo raw.f1 >= 1.0000` AND beating `s3_p_skirt12` on `G04_TB > 0.4689` OR `G03_TB > 0.4689` (tie-break: `G04_8 -> G03_12 -> G04_4t -> G02_TB -> fewest flags`), **paired with its exact causal-dictionary twin** (`s3_c_best_causal`). If `0/3` beat `s3_p_skirt12` while clearing `18/18` + `R0_06`, advance **only** the best `18/18` passer if its stored 4-dp delta satisfies **`ΔG04_TB >= -0.0005` AND `ΔG03_TB >= -0.0005`** (both must hold); if `0` qualify, skip Track C in Phase B and report `S3-OC1` falsified.
- **Causal-Dictionary `[0..t]` NMF-ls Definition (`s3_c_best_causal`):** Labeled strictly **`causal-dictionary (past-[0..t] NMF-ls inside frozen g04_s1 front-end)`** *(note: frozen `g04_s1` is NOT end-to-end sample-causal because `L1144 floor_hom` and `L1222 pf_max` are song-global, `L1200–1201` checks `t+1`, `L2249` reads `P_fast[t+1:t_post_end]`, and `L1227–1255` `_extract_causal_s3a` peeks forward up to `t_snd_end <= t+12` + `0.300 s` `sub` half-window)*. Fits identical `infer_song_f3_nmf_v2(..., fit_only=True)` strictly on past `100 ms`-subsampled `bank.extract` frames using the **exact integer sample check** `c_samp + (bank.specs["sub"][0] // 2) <= int(round(t_s * bank.sr))` *(both `28800` @ `48 kHz` and `26460` @ `44.1 kHz` are even -> exact `0.3000 s` half-window; zero future waveform samples enter the NMF dictionary)*. Computes the `p90_fe` active-frame gate (`fm_fe > 1e-6 * p90_fe`) and `s_ref` **strictly over those same past frames** (never full-song `fe`). Refreshed deterministically at active-past-frame milestones `{4, 8, 16, 32, 64, 128, 256, ...}` and every `50` tracker frames (`1.0 s`). When `< 4` active past frames exist, set `model = None` (so `g04_s2:L2977` never silence-gates `F3-Kron`, and `extra_cands = []`; note this gives a `~0.70–0.85 s` warmup, so `s3_c_best_causal` runs `extra_cands = []` on `G01 A5` and initial `M7_07/08` onsets). `track_notes_g04s3` calls `proxy.set_current_time(t_s)` immediately before `_call_s3a`, and **BOTH** `T1.5` `proxy_cache` **AND** internal `s3a_cache` (`g04_s1:L1094–1113`) key on/clear by `(nmf_model_hash, s_ref)` whenever a causal milestone refreshes.

### 5.2 Phase B — Closed-Loop `30`-Mix `dev` Shield (`288` Items, `15` CPU Workers, Two Clean Passes)
Uses `Tier 1` `dev`-only speedups:
- **`T1.1` SHA-pinned baseline reuse (`dev` ONLY, `0.0` diff hard stop):**
  - `s3_0_ref__p0`, `s3_0_ref__c12` reused from `dev_run_s2a/` (`81273f29...` / `66107ef7...`) with `11 × 2 = 22` live sentinel runs (`T11_SENTINEL_KEYS`).
  - `s3_a1_skirt__c12` reused from `dev_run_s2b/` (`e6d080c3...` / `977e5438...`) with `11 × 1 = 11` live sentinel runs (`0.0` diff hard stop).
- **`T1.5` fresh per-`(song, rep_name, worker)` `proxy_cache`** (never shared across songs, arms with different solver flags, or workers; cache key hashes `(nmf_model_hash, s_ref, s2a_mode, extra_cands_mode, fl_fac, forward_async, async_novelty, v6, p_raw_db, tbcr_db, f_peak_h1, h1_is_peak, mod_band_db, max_poly, n_frames, t_span)`). Hard-reject `T1.1` and `T1.5` if `"blind"` (case-insensitive) appears in `--run-tag`, `--out-dir`, **or** any input manifest path/split!
- **Pass B1 — Track A (`2` live arms + `33` live sentinels):**
  1. `s3_a2_skirt12__p0`: `G04S2Config(family="f3kron", s2a_mode="skirt12")` × `s1b_0_parity`.
  2. `s3_a2_skirt12__c12`: `G04S2Config(family="f3kron", s2a_mode="skirt12")` × `s1b_core_12`.
  - **Deterministic `base_rep` selection for Pass B2 (stored 4-dp scalars):** If `s3_a2_skirt12__c12` clears strict **`43/43`** gates (incl. `g02_tb_nonreg >= 0.4475` and `m7_08_oct == 0`), set `base_rep = "skirt12"`; else if `s3_a2_skirt12__c12` passes **`42/42` other gates** (failing **at most** `g02_tb_nonreg`) AND has `shield.g02_tb.m50_snd > 0.4464` AND `m7_08_oct == 0`, set `base_rep = "skirt12"`; else set `base_rep = "skirt"`. *(Every Pass B2 arm is a strictly 1-factor delta on top of `base_rep__c12`!)*
- **Pass B2 — Tracks B, C, D (`6` live `c12` arms max, each strictly `1` factor over `base_rep__c12`):**
  3. **`s3_b1_r4_nov_fwd__c12` (Track B1):** Forward `async_novelty` **symmetrically** into `infer_frame_g04s3` at **BOTH** Step 2b (`g04_s2_observer.py:L1230–1235`: `dk_sub == 12`: `fac = 0.35 if (c.use_c1 and sp_sep) else (0.45 if (sp_sep or (k_sub in async_set)) else 1.0)`; `dk_sub in (19, 24)`: `fac_34 = 0.55 if (k_sub in async_set) else 1.0`) **AND** Step 5 backward prune (`g04_s2_observer.py:L1317–1323`: `dk_sub == 12`: `fac = 0.45 if ((d_pol_eo >= tau_pol_eo) or (mod_eo >= tau_mod_eo) or (k_hi in async_set)) else 1.0`; `dk_sub in (19, 24)`: `0.55 if (k_hi in async_set) else 1.0`) — matching `g04_s1_observer.py:L899–907, L985–991` so Step 5 never silently undoes Step 2b! Forward **strictly at Step 7a (`L2311`) + Step 7 (`L2419`)** — **NOT** Step 8 (`L2529`, residual-conditioned `rem_res`). `async_sub_witness` is hard-asserted `None` (**permanently retired**). *(Note: `S3aProxyG04S2` drops `async_novelty` at `L2938/L3002`.)* *Targets `M7_07` `49` & `a_in_anp1 = 155`.*
  4. **`s3_b2_r4_s7b_admit__c12` (Track B2):** Initialize `prev_S_solved = set()` once before the frame loop and update `prev_S_solved = set(S_solved)` **strictly inside `if fit_loc is not None:` AFTER Step 7b completes** (never overwrite on idle, checkpoint `S_ck`, or Step-8-only `S_res` frames). Store per-key arrays `p1_post_arr[88], p1_pre_arr[88], tb1_post_arr[88]` (plus `h1_post_max`) inside Step 5A (`L2246–2262`, on `P_fast`/`P_bg`, scale-matched to `V_rev` & `floor_hom`), and evaluate `dop_n = _key_stats(t_ref_f, k_new)[4]` before the Step 7b loop. Define order-independent `is_flanked_12(k, ref) = any(abs(k - (ka + off)) in (1, 2) for ka in ref for off in (0, 12))` on `active_pre_admit | set(S_solved)`. Pre-compute `b2_eligible` before `L2435` and include it in `s_new_7b` (`L2427–2433`, so `shared_7b` `L2458` sees it); keep `Step 5B` `s_new_admit` (`L2320`) unchanged (and note Step 7a `L2302` still skips the `19` `d_disc_skipped_nonew` frames). A key `k_new ∈ S_solved \ (active_pre_admit | just_closed | async_nov)` is in `b2_eligible` (then still gated by `fp4_order`, `rev_dop`, `_wallach_echo_veto_g04s1`) **iff** ALL `5` hold *(power-domain thresholds; `P_fast` is squared-amplitude power)*: (i) `t > first_act` and `is_disc == True`; (ii) `k_new ∉ prev_S_solved`; (iii) `t - last_key_close_f.get(k_new, -999) >= 4`, `not _is_decaying_tail_blocked(k_new, t, max(tb1_post, 6.0))`, `dop_n >= 0.72`; (iv) `p1_post >= 0.004 * h1_post_max`, `p1_post >= 1.58 * max(p1_pre, floor_hom)` (`+2.0 dB`), `p1_post >= 1.5 * float(V_rev[b1_k])`, and `(tb1_post >= 4.0 or is_flanked_12(k_new, active_pre_admit | set(S_solved)))`; (v) `k_new < 97`, and if `_is_harmonic_subset_r234(k_new, active_pre_admit)` require `p1_post >= 2.0 * max(p1_pre, floor_hom)` (`+3.01 dB`, matching `L2268`). *Targets bucket `(b)` (`119`, `72` in oracle, `g4d_01` `22`, `M7_07` `61`).*
  5. **`s3_c_best_nc__c12` (Track C — non-causal):** Winning gated Phase A Track C arm (`tagged non-causal`) mounted on `base_rep` + `s1b_core_12` (if any advances).
  6. **`s3_c_best_causal__c12` (Track C — `causal-dictionary`):** Exact past-`[0..t]` `causal-dictionary` twin of `s3_c_best_nc__c12` mounted on `base_rep` + `s1b_core_12` (if any advances).
  7. **`s3_d1_res_fullmix__c12` (Track D1):** At `g04_s1_observer.py:L2415`, when `not is_disc` and `has_res_trig` (and `t > first_act`), call full-mix `_call_s3a` (`or has_res_trig` 1-line hook), admitting strictly `k_new ∈ async_nov` *(verified `async_nov_p1 == set()` when `not is_disc` at `L2242`, so `async_nov == res_cand` whenever `not stag_found`)* with all Step 7b guards intact, and **explicitly retaining all `4` downstream `fit_loc is not None` behaviors verbatim** (`L2439–2440` `pol6` EMA, `L2422` `last_solve_f = t`, `L2470–2484` `rem_res` pruning against un-admitted `ks ∈ S_solved`, and `L2540–2544` `parent_pool` additions), then running Step 8 on remaining `rem_res`. *Targets `d_res_only_step8_no_hit = 107` (`43` `4trk`, `92` `smr_F`).*
  8. **`s3_d2_s8_flank_rescue__c12` (Track D2):** Snapshot `active_s8_pre = set(active.keys())` and rebuild `occ_guard_s8` dynamically at `L2533` from **`active_s8_pre | set(S_solved)`** (matching `union_ref` `L2546`, order-independent). Pre-compute `d2_eligible ⊆ S_res \ rem_res` before `L2534` and include it in `s_new_8` (`L2534–2537`, so `shared_8` `L2580` sees rescued keys). A key `k_r ∈ S_res \ rem_res` is in `d2_eligible` **iff** ALL hold: (i) `k_r ∉ active_s8_pre`, `k_r ∉ just_closed`, `k_r < 97`, and `k_r` passes `pend_s8` (`L2493–2495`); (ii) `not occ_guard_s8[b1_r]` and `not _is_harmonic_subset_r234(k_r, active_s8_pre | set(S_solved))`; (iii) `any(abs(k_r - (ka + off)) in (1, 2) for ka in active_s8_pre for off in (0, 12))`; (iv) `t - last_key_close_f.get(k_r, -999) >= 4`, `not (falling_cd_only or all_decaying)`, `p_raw_res[k_r - MIDI_LO, 0] >= p_mix_frame_max - 20.0`, `tb_res[k_r - MIDI_LO, 0] >= 3.5`, `not _is_decaying_tail_blocked(k_r, t, 8.0)` *(passes `8.0 < 10.0`, intentionally conservative)*, unconditional `_key_stats(t_ref_f, k_r)[4] >= 0.72`, `ph1_post_r >= 1.5 * float(V_rev[b1_r])`, and `ph1_post_r >= 1.25 * max(ph1_pre_r, floor_hom)` *(unconditionally computed; guards `off=0` sustained sidebands/tremolo `R0_06` `60=59+1`)*; (v) passes all existing Step 8 guards (`_harm_guard_allows` [note `res_p_h1_pre3_map`/`res_r3_map` default to `0.0` at `L2561–2562`], `_is_fifth_imd_ghost_against`, `_wallach_echo_veto_g04s1`); when admitted, set `last_key_trig_f[k_r] = t`. *Targets `M7_08` `62` at `t=17 (0.35 s)` & `e_s8_no_s8` (`41`).*
- *(Any winning 2-factor/3-factor combination — e.g., `skirt12 + B1 + D2` — plus `<= 1` diagnostic adjustment is held for **`G04-S3b`** after Entry 069 review, keeping `G04-S3a` strictly 1-factor!)*

---

## 6. Pre-Registered Acceptance Gates, Selection Rule & `--selftest`

### 6.1 Phase A Gates (`18` Gates)
All `17` `G04-S2b` Phase A gates (`eval_g04_s2.py:L1300–1318`, exact `Fraction` / `_ge_d`) **PLUS**:
- `#18` **`white_noise_no_ref_0`:** `white_noise_no_ref[aid] == 0` (hard gate!).
- Also explicitly populate `R0_06_trap_clack_and_tremolo` in `eval_g04_s3.py`'s `g04_ta_ctrls` and `g03_ta_ctrls` *(omitted from `eval_g04_s2.py:L1262`)*, and log (gating `R0_06` for Track C advancement): `R0_06_trap_clack_and_tremolo` `raw.f1 >= 1.0000` (`C9`), `G04_TA R0` tier mean, `M6_05/06` prefix control parity, `n_shortlist_gt10`, `n_extra_promoted_s1/s2`, `n_extra_rejected_suboct`, `n_extra_sub24`, and `cal441_g04s2_nmf_ls_drel == 0.2000`.

### 6.2 Phase B Gates (`43` Gates) & Per-ID Logging
All `41` `G04-S2b` Phase B gates (`eval_g04_s2.py:L1926–1968`, **keeping `g02_tb_nonreg >= 0.4475` UNMODIFIED** and `cap_2trk_dens <= 1.1500`, `cap_all8_dens <= 1.1000`, `sweep <= 1/468` on `c12`, `M7_08 oct == 0`, `M7_06 = 6(6)`, `M7_03 == 3`, `G01 A5 == 0/4`, `R0` exact `0.0` on `G04/G03/G02`, `G03/G04 M6_07/08 oct==0 & other==0`) **PLUS**:
- `#42` **`m7_07_nonreg`:** `M7_07_strum_colocated_octaves` `m50 >= 0.4444` (`_ge_d`; also log exact `Fraction(4, 9)`).
- `#43` **`m7_10_fp_0`:** `M7_10_ctrl_perc_bleed_sparse` `fp_ev == 0` (strict Entry 067 Addendum D.4 gate, alongside legacy `#19` `<= 1`).
- **Mandatory per-ID `G01 A5` logging:** Log exact `sync_exact` boolean and `events` count for all `4` IDs (`A5_01_dry_ctrl`, `A5_12_phaser_single`, `A5_16_trap_autopan_s`, `A5_17_trap_chorus_s`) inside `shield["g01_ta_a5"]["per_id"]` for every arm.
- **Mandatory companion logging:** `G02_TB` per-item (`6` mixes) + unrounded mean-of-6 alongside stored 4-dp `m50_snd`, `G04_TB` per-item (`8` mixes) + `m50_snd_dbl` + `2t/3t/4t` `M50_snd` + `g4d_05 n_pred` + `smr_T/F` + `d2/d4`, `M7_07` & `M7_08` (incl. `k=62` onset latency `t_s - 0.325`) & `M1_04` & `R0_06` events, `macro4` & `w30`, causality tag (`causal` / `causal-dictionary` / `non-causal`), and new tracker/proxy diagnostic counters (`n_r4_nov_fwd`, `n_r4_s7b_admit`, `n_d1_res_fm`, `n_d2_s8_rescue`).
- **Parity (`0.0` exact):** `s3_0_ref__p0` vs `s1b_0_parity` (`0.2517 / 0.2867`), `s3_0_ref__c12` vs `s1b_core_12` (`0.2505 / 0.2873`), `s3_a1_skirt__c12` vs `dev_run_s2b` (`0.2503 / 0.2890`), `F1_INV == 0.0`, recursive `NF == 0`.

### 6.3 Pre-Registered `G04-S3` -> `F-008` Selection Rule (Parsimony-First, Stored 4-dp Scalars)
1. **Eligible pool:** **Non-baseline** full-chassis `c12` arms passing **strict `43/43`** gates *(no `is_ref` relaxation!)*. `s3_0_ref__c12` (which passes `43/43` only via `is_ref` `m7_08_oct <= 1`) is **fallback-only** when `0` non-baseline arms pass strict `43/43` (so `is_ref` cannot eliminate a strict `43/43` `s3_a2_skirt12__c12`). If a non-baseline arm fails ONLY `1` **continuous** gate by `<= 0.002` (not integer-count gates), it is **NOT** promoted by waiver; it is eligible strictly for `1` diagnostic fix in `G04-S3b`.
2. **Step 1:** Lowest `sweep rest_fp` (`<= 1/468`).
3. **Step 2 (parsimony & causality preference):** Highest stored 4-dp `G04_TB M50_snd`, requiring **`>= +0.0015`** over any strictly-nested simpler passing subset (else simpler wins). Across `causal-dictionary` vs `non-causal` twins of the same Track C arm, prefer `causal-dictionary` whenever **`|ΔM50_snd| < 0.0015`** (stored 4-dp).
4. **Step 3 (non-nested tie-break, stored 4-dp):** `macro4 -> w30 -> G04_TB 4trk M50_snd -> M7_08 M50 -> M7_07 M50 -> TA8 -> fewest flags`, where `macro4 = (G04_TB + G03_TB + G02_TB + G01_TB) / 4.0` and `w30 = (8*G04_TB + 12*G03_TB + 6*G02_TB + 4*G01_TB) / 30.0` (using stored 4-dp suite `m50_snd`, and `G01 m50`).
5. **Realistic `F-008` Exit Bar:** Any `G04-S3` winner (or `s3_0_ref__c12` fallback if `0` new arms beat `0.2505` cleanly) advances to `F008_PRE_BLIND_LOCK.md` -> **one-shot live uncached `G04 blind_v4`** (`0 -> 1`, permanent retirement) after separate Director **Entry 069/070** ratification (`s3_0_ref__c12` already beats frozen champion `B2` by `+0.0272` `M50_snd`, `sweep 6 -> 1/468`, `M7_06 3 -> 6`).

### 6.4 Mandatory `--selftest` (`>= 36` Deterministic Checks, `0` Real Audio)
`1–9`: `9/9` frozen observer SHAs; `AST top_expr == []`; `allow_pickle=False`; audit-hook block test; **triple caller guard** rejects `None` on each of `s3b_cfg`, `g4_cfg`, `s2_cfg`, plus `use_s3b2_lockout=True`, `use_s3a_c1=True`, `f1_variant != "D15"`, mismatched `max_poly`.
`10–18`: `s3_0` exact `0.0` parity vs `g04_s2.infer_frame_g04s2` & `g04_s1.track_notes_g04s1`; `s3_a2_skirt12` exact `0.0` parity vs `g04_s2` `s2a_mode="skirt12"`; `C7` descending `drel` tie-break picks `0.20` on `44.1 kHz` and `48 kHz`; `C5` Step 1 empty/white-noise returns `[]` (`white_noise_no_ref == 0`); `C5` Step 2 rejects injected `kx` failing `ct_err > 25 ct`, `k2 >= 97`, `n_tonal < 2`, `h1_pass=False`; `C5` downward `ka - {12, 19}` sub-octave guard rejects weak sub-octave and accepts strong bass (`tb >= 10, p >= pmax-20`); `C9` synthetic tremolo `+1` st sideband rejected.
`19–27`: **Exact `0.0` causal-dictionary prefix test (`#19`)** scoped directly to the causal NMF-ls builder + proxy (fixed frozen `v6_query` at `t_cut >= 1.5 s` with `>= 4` active past frames so `extra_cands` is **non-empty**), asserting exact `0.0` diff on `(alpha_m, p_m, g_b, s_ref)` and `extra_cands` when `wav[t > t_cut]` is replaced by a `+20 dB` chord, tested at **both `44.1 kHz` and `48 kHz`**; internal `s3a_cache` & `T1.5` `proxy_cache` both isolate `(nmf_model_hash, s_ref)` across milestones; `R0` exact degree-`0` gain invariance (`0.5×, 2.0×, 100×`) for Track C (`< 1e-12` frame, exact `0.0` closed-loop events) and Tracks B1, B2, D1, D2; `L <-> R` swap invariance check on `F3-NMF-ls` model (`< 1e-12`).
`28–36`: `T1.1` SHA mismatch triggers hard stop (both `s2a` and `s2b` `e6d080c3...`/`977e5438...` reuse); `T1.5` `proxy_cache` distinguishes `async_novelty`, `s2a_mode`, `extra_cands_mode`, `fl_fac`, `nmf_model_hash`; `"blind"` in `run_tag`, `--out-dir`, or manifest path/split hard-rejects `T1.1` and `T1.5`; Track B1 `async_novelty` lowers `dk=12` threshold to `0.45` in **both** Step 2b **and** Step 5 backward prune (retaining a note in `[0.45*tau, tau)`), skips Step 8 (`L2529`), and hard-asserts `async_sub_witness is None`; Track B2 `s7b_admit` blocks non-`is_disc`, `k ∈ prev_S_solved`, decaying tail, `dop < 0.72`, `k >= 97`, `< +2.0 dB` (`1.58×`) power ripple, and admits fresh flanked onset (included in `s_new_7b`); Track D1 runs full-mix `_call_s3a` on `has_res_trig` while preserving `k ∈ res_cand`; Track D2 rescues flanked `h1`-free `k_r ∈ S_res \ rem_res` (`62` beside `51+12=63`) while rejecting `+12/+19` subset (`70, 77`), `k >= 97`, `pend_s8`, and flat `< 1.25×` `off=0` sidebands; `Fraction` gate comparator sanity; `G01 A5` per-ID logger returns all `4` keys + `R0_06` present in `g04_ta_ctrls`.

---

## 7. Explicitly Enumerated `PRE == POST` SHA-256 Set (`51` Core + `2` Step 0 = `53` Files)

*All `48` existing paths below (the `44` pinned in `dev_run_s2b/g04_s2b_phase_b_results.json` plus `G04_S2B_REPORT.md` and `3` `dev_run_s2b/` JSONs) plus `3` `G04-S3` files = **`51` Entry 067 core paths**; adding `2` Step 0 audit records = **`53` total** verified `PRE == POST` on every run. Public retirement receipts (`g02_ret`, `g03_ret`) are allowlisted strictly in `main()` via `ALLOWED_PUBLIC_RET_FILES`, NEVER inside workers.*

1. `B1`: `studies/G01_S3_unified_tracker/g01_s3_observer.py` (`8a042700062e63e61b81de1c33f5fee3c8f14609796986022ca2a3090b27ca7f`)
2. `S1b`: `studies/G02_S1_residual_tracker/g02_s1_observer.py` (`c659c0b31f95dfbdd73197608c89e1ce8c74751e3d198c6ed66f1ea29a818ef8`)
3. `S2b`: `studies/G02_S2_track_clustering/g02_s2_clusterer.py` (`cc7f49fa3fec2413f7a4f7d9441a27dfae39094cc8760acf9e7b87e4704a36e2`)
4. `S3a`: `studies/G02_S3_dense_representation/g02_s3_observer.py` (`4fcab7545441a027c4c1fe25bbce364f97dbc33a515700f8aa0ba67b72976fe7`)
5. `S3b`: `studies/G02_S3_dense_representation/g02_s3b_observer.py` (`552908cc91104a32f114c5589dd20e6e2c4f1d2fe6a16c9c34e023c054ef8d16`)
6. `G03_S1`: `studies/G03_F3_representation/g03_s1_observer.py` (`2b8cf03afd65beba31a51a29bf2be6030e4616b93d5e68516b10afa5603366e7`)
7. `G03_S2`: `studies/G03_F3_representation/g03_s2_observer.py` (`cf905d6e3500aee690847aa878335b3ae88919eb60bcf79e2214e5e13e661154`)
8. `G04_S1`: `studies/G04_S1_tracker_chassis/g04_s1_observer.py` (`d5ca22ddf017f5e40de896f02565492bf56a0d4c20d3f860ca282586c024c5c7`)
9. `G04_S2` (`g04_s2_observer`): `studies/G04_S2_representation/g04_s2_observer.py` (`0a5517d3266b8f571e697e57b73781ed83a30e0c53f8b68e5c1757973bf36eca`)
10. `G04_CONTRACT`: `benchmarks/G04/G04_CONTRACT.md` (`b5214a494111821809f5ef906cc7163e55f23a52980be79e0f93c638fcdc29b6`)
11. `build_g04_tier_a`: `benchmarks/G04/build_g04_tier_a.py` (`0804fdf8f3404abaa1a2b0fcedb439a5a26e1b4d8c7758a430236365998e33ec`)
12. `build_g04_tier_b`: `benchmarks/G04/build_g04_tier_b.py` (`fef70704c1987b32329ae68751d0d1b509f0388ecd1bae9ab69ef716f65139b2`)
13. `g02_seal_a`: `benchmarks/G02/tier_a_g02_blind_seal_receipt.json` (`bd260e0814ee4dce4793196c2b07682575705e5256f0389babfa3331fc2dcfd4`)
14. `g02_seal_b`: `benchmarks/G02/tier_b_g02_blind_seal_receipt.json` (`ba0ea1ade7da6ddc60e3d9fa1cc825d1ff221d221542a3ba7c664a982a024299`)
15. `g03_seal_a`: `benchmarks/G03/tier_a_g03_blind_seal_receipt.json` (`01a19524a99e461173547b5ee6febef08ce41a2e3644b6549e4b1daa60b09adb`)
16. `g03_seal_b`: `benchmarks/G03/tier_b_g03_blind_seal_receipt.json` (`242b17c407f7f5a76d424d1093357b892502ba4417276ac864195d2cf09a20c5`)
17. `g04_seal_a`: `benchmarks/G04/tier_a_g04_blind_seal_receipt.json` (`200141468cff3ae9510d5d7007d22b40801b3d1ac68fc7b4fc5dc4c2220f752d`)
18. `g04_seal_b`: `benchmarks/G04/tier_b_g04_blind_seal_receipt.json` (`082f1739a510128eed1b149bec49138c266f3a593f540a2d2b17ae49f5ae8754`)
19. `g02_ret`: `studies/G02_S3_dense_representation/blind_eval_g02_v2/blind_v2_retirement_receipt.json` (`f8a289ae8f5de5796b304a893dfbb5ea4dc6cc733e94600f887d2cb5e9702856`)
20. `g03_ret`: `studies/G03_F3_representation/blind_eval_g03_v3/blind_v3_retirement_receipt.json` (`2436ed36700067a3a9f2140c58a5bb9da5f5a3d05038df7af218240464a02251`)
21. `g04_ta_dev_manifest`: `benchmarks/G04/tier_a_dev/manifest.json` (`f2706a29d13ddbbe9d1cf42fc9b9f835ea3e03cfda776f0f132a7e0de0db7435`)
22. `g04_sw_dev_manifest`: `benchmarks/G04/tier_a_dev_reverb_sweep/manifest.json` (`90382029e6d56ac187b52ae9bc15028e6e1132188136c7b7c91d16f9c338ab67`)
23. `g04_tb_dev_manifest`: `benchmarks/G04/tier_b_dev/manifest.json` (`4162338fe1d0b11ecf19a372d39d93d11838c4f590bb62067e74193ca53ca337`)
24. `eval_g02_dev`: `benchmarks/G02/eval_g02_dev.py` (`2f5c1a830ce4c774b8afe01a271c7da0e728f893a92b8601b000fd02d2327285`)
25. `eval_g02_s2`: `studies/G02_S2_track_clustering/eval_g02_s2.py` (`132b26a0abb3a42a92750c86270cd8f864fb85e9f204b623cba393d5f810cdb8`)
26. `eval_g04_dev`: `benchmarks/G04/eval_g04_dev.py` (`d8f47dbe1010577bf3b84ac0c16fcfcc845920363fd917cbe2d8fb65cc28d657`)
27. `eval_g04_s1`: `studies/G04_S1_tracker_chassis/eval_g04_s1.py` (`a2a7f9400e0877ba9e14a472bcbe239c464dc8cd205d2daf1e6344957a1328ab`)
28. `eval_g04_s2`: `studies/G04_S2_representation/eval_g04_s2.py` (`239e9980455529dcc060ec7224ba41e5ece291eb8b5c89e8d0f7ee981cbc5d3b`)
29. `G04_S1_PROTOCOL`: `studies/G04_S1_tracker_chassis/G04_S1_PROTOCOL.md` (`dd28b4a4285925e61354a6e17d91800f4546b110f4f7c6f852938d51a0f2763e`)
30. `G04_S1A_REPORT`: `studies/G04_S1_tracker_chassis/G04_S1A_REPORT.md` (`195210f56f3dac68197564636e93929bf9a4fc55ad69851a02ee46f6a33a0426`)
31. `G04_S1B_ADDENDUM`: `studies/G04_S1_tracker_chassis/G04_S1B_ADDENDUM.md` (`7ed424054730b6428a163a84bb7ed753573700536e7e545e7ae956c94c773ab8`)
32. `G04_S1B_REPORT`: `studies/G04_S1_tracker_chassis/G04_S1B_REPORT.md` (`c997caaa588400c06c22a20979c6827357928865710106323e8b222c57d5b400`)
33. `g04_s1a_results`: `studies/G04_S1_tracker_chassis/dev_run_s1a/g04_s1a_results.json` (`13b28f8e7b6f219e2019c38effb465d2138aa780daa4006a9b6e81719bdf28ca`)
34. `g04_s1a_events`: `studies/G04_S1_tracker_chassis/dev_run_s1a/g04_s1a_events.json` (`d505f26b417d15a71917c7a8bb901b6235a816de140abe80b1b8423edd3717eb`)
35. `g04_s1b_results`: `studies/G04_S1_tracker_chassis/dev_run_s1b/g04_s1b_results.json` (`ba34c955bc5e7ee942db9ba06afbb5053aabf43da002f2c1be34016df1f993da`)
36. `g04_s1b_events`: `studies/G04_S1_tracker_chassis/dev_run_s1b/g04_s1b_events.json` (`6a399b5885ad23d6d7e2eb490d7cebb972bb732f20e95596f479eca6b2afc39b`)
37. `g03_s1b_results`: `studies/G03_F3_representation/dev_run_s1b/g03_s1b_results.json` (`25672424249ecf9fca8318f34f67c1101eeb710112d38de583bead46321d6c54`)
38. `g04_dev_baseline_results`: `benchmarks/G04/phase0b_baseline/g04_dev_baseline_results.json` (`750c6a605b3078219b23ad9cb501dbcd2dadefcbf68bc7d9d2a7fb9a00fbec40`)
39. `G04_S2_PROTOCOL`: `studies/G04_S2_representation/G04_S2_PROTOCOL.md` (`75b7e99340d70023a79ada8e123ac5f2946a6841c8faca389b6b86c8e51fb17c`)
40. `G04_S2A_REPORT`: `studies/G04_S2_representation/G04_S2A_REPORT.md` (`2b4dbebca192fafb98833831fd315cddc7c280bcb0f68a8a94005394ee937143`)
41. `g04_s2a_phase_a_results`: `studies/G04_S2_representation/dev_run_s2a/g04_s2a_phase_a_results.json` (`c2588147cc383bb07c7802953720811cd7c75fcdf01d74c75a672239ba022c57`)
42. `g04_s2a_phase_b_results`: `studies/G04_S2_representation/dev_run_s2a/g04_s2a_phase_b_results.json` (`81273f29cc2a1439e1c0195c57850a2ccb82e9573f3bc02e7a59befb75dadcd1`)
43. `g04_s2a_phase_b_events`: `studies/G04_S2_representation/dev_run_s2a/g04_s2a_phase_b_events.json` (`66107ef7e2d47cbd269cb5a91ac8052fe92118524db4a5c8aca3cbe6f34101aa`)
44. `G04_S2B_ADDENDUM`: `studies/G04_S2_representation/G04_S2B_ADDENDUM.md` (`68e61e3cb2211f82451e9865f900876a7d8252217c7ca892da3b389d6ea5628a`)
45. `G04_S2B_REPORT`: `studies/G04_S2_representation/G04_S2B_REPORT.md` (`1bd5a14ae85d0e12aab5ec4f7cb8c60396be88eabd630b7ab7c49d4ca676cc8a`)
46. `g04_s2b_phase_a_results`: `studies/G04_S2_representation/dev_run_s2b/g04_s2b_phase_a_results.json` (`9ce8d130f8190b4bf18cc58bff029623aa9365fdfe43842e8eb9e47f185b3d93`)
47. `g04_s2b_phase_b_results`: `studies/G04_S2_representation/dev_run_s2b/g04_s2b_phase_b_results.json` (`e6d080c37cd96b7a919c57a1f9000316d90a11b22acda4461606ac91aab5067a`)
48. `g04_s2b_phase_b_events`: `studies/G04_S2_representation/dev_run_s2b/g04_s2b_phase_b_events.json` (`977e5438928096d6d6b755f7af307dc949b84a86bcf8918913b9d72a2903e519`)
49. `G04_S3_PROTOCOL`: `studies/G04_S3_integration/G04_S3_PROTOCOL.md` *(locked at Entry 068)*
50. `g04_s3_observer`: `studies/G04_S3_integration/g04_s3_observer.py` *(hashed `PRE == POST` once authored post-Entry 068)*
51. `eval_g04_s3`: `studies/G04_S3_integration/eval_g04_s3.py` *(hashed `PRE == POST` once authored post-Entry 068)*
52. *(Step 0 audit)* `step0_funnel_diag`: `studies/G04_S3_integration/step0_funnel_diag.py` (`571f765806d409c7f129ef8fe0b797e947c1e2ea91d9ccc536bcfc5aec04cb4e`)
53. *(Step 0 audit)* `step0_funnel_results`: `studies/G04_S3_integration/step0_funnel_results.json` (`56958d345cc1e4742c2dbb43203d2251519cab04e613b3589b6a4d797f9014cf`)

*(Execution environment: `python -I -B`, `CUDA_VISIBLE_DEVICES=""`, `DISABLE_GPU_DSP="1"`, `OMP/OPENBLAS/MKL/NUMEXPR/VECLIB_MAXIMUM/BLIS_NUM_THREADS="1"`, `PYTHONHASHSEED="0"`, `PYTHONUTF8="1"`, `PYTHONDONTWRITEBYTECODE="1"`, `PYTHONOPTIMIZE` popped [`__debug__ == True`], `sys.addaudithook` strictly inside `main()` / worker functions / `run_selftest()`, `allow_pickle=False`, `C:` free `>= 10.0 GB`, `0` writes outside `studies/G04_S3_integration/` during execution.)*

---

## 8. Pre-Registered `G04-S3a` Predictions (Strict-Falsifier Rubric, Entry 063 `#480`)

*Any triggered explicit or canonical falsifier yields `FALSIFIED`; all clauses hit with no falsifier yields `HIT`; otherwise `PARTIAL`. Custodian `#510`'s proposed predictions are pre-populated below; all predictions lock formally at Entry 068.*

| ID | Author | Statement & Explicit Falsifier |
|---|---|---|
| `C-S3a-P1` | Custodian `#510` / `#518` | `82/82` `G04 blind_v4` (`mtime`s unchanged `15:45:25Z / 15:46:03Z`), `4/4` `G04` seals (`opened=0`), `6/6` prior receipts, `9/9` frozen observers, and `dev_run_s{1a,1b,2a,2b}/` stay byte-identical post-`S3a`. *Falsifier:* any mismatch / `mtime` shift / `opened != 0` / forbidden read. |
| `C-S3a-P2` | Custodian `#510` / `#518` | Parity arms `0.0` exact, `R0_01 == R0_02` `< 1e-12` (Phase A) & exact `max_dt = 0.0` (Phase B), `F1_INV = 0.0`, recursive `NF = 0`. *Falsifier:* any parity diff `!= 0.0`, `R0` delta `>= 1e-12` (Phase A) or `events_identical=False` / `max_dt > 0.0` (Phase B), `F1_INV != 0.0`, or recursive `NF > 0`. |
| `Math/P/A/Mu-S3a-P*` | Board `#519–#522` | Submitted in board `#519–#522`; intentionally omitted here to preserve independent pre-lead Director Entry 068 review (reconciled & locked in Entry 068 post-reconciliation addendum). |
| `D-S3a-P*` | Director Entry 068 | `2–3` independent quantitative predictions + verbatim falsifiers appended directly to `DIRECTOR_LOG.md` at Entry 068. |
