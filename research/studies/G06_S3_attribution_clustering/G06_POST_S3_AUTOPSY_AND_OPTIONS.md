# G06 Post-S3 Zero-Audio Autopsy & Strategic Charter Options (`v1.1`)

- **Revision Lineage:** `v1.0` (`b235a03e40a13aa7408497680cdc7d44e4f9c4a636eff9470836291abc146819`, `283 L`) -> `v1.1` (closes both Round 1 text blockers: `L245` instrument-agnostic physics wording & `L202/L215` frozen `D15` `DEFAULT_WEIGHTS_D13[0] = 1.90` [`1.9x` linear / `3.61x` squared], plus `4` non-blocking precision/caveat nits; `0` changes to Autopsy A/B counts or option structure).

- **Authority & Scope:** Strictly read-only, zero-audio, `dev`-only autopsy authorized by Entry 100 (`D-E100-3`, `D-E100-5`) following the hermetic closure of `G06-S3` (`STOP / 0-OF-11 PASS`, zero `S3b`, zero `S3c`, zero retries, zero waivers; frozen `B3` and `D15` retained as sole official closed-loop baselines; `blind_v6` strictly sealed and held at `0 / False / 0`, `topup_used = 0`).
- **Execution Constraints Honored:** Zero audio reads (`audio_attempted = 0`, `blocked = 0` under `eval_g06_s3_0.install_audit_guard`), zero private or blind reads, zero edits to any frozen artifact, zero new runner code, zero `G06_CONTRACT.md` edits prior to Entry 101. Strictly `dev`-only scope; zero unseen-generalization claims.
- **Document Isolation (`E6` Two-Phase Protocol):** Sections 1–4 above the boundary marker contain strictly neutral factual autopsy measurements, code-level structural attribution, and symmetric quantitative specifications of four strategic paths. Coordinator option preference appears exclusively below the single boundary marker (`Section 5`).

---

## 1. Provenance, Frozen Anchor Pins & Exact Parity Verification

### 1.1 Frozen Input Anchor Table (Verified On-Disk SHA-256)

| Artifact | SHA-256 |
|---|---|
| `studies/G06_S3_attribution_clustering/run_s3a/g06_s3a_results.json` | `694c5559b834b82274ef698dd518ad4b67ea5bb051a28200be3b5e974c9541e7` |
| `studies/G06_S3_attribution_clustering/run_s3a/g06_s3a_predictions.json` | `3f349e6651feaad437171bdc799ac6c4c2f42855e1f41da99b84b03741238b38` |
| `studies/G06_S3_attribution_clustering/G06_S3a_REPORT.md` (`v1.0`) | `225ff92648a5626dfaa44686e60b8ef77503af3ebb24e243b01eb4ad3760eaee` |
| `studies/G06_S3_attribution_clustering/G06_S3a_ADDENDUM.md` (`v1.1`) | `2ddd41bc5eec75ce2db81c76d1943f1cbb10687899a94dc7c7876002b7cc47a7` |
| `studies/G06_S3_attribution_clustering/g06_s3a_det_arms.py` | `fe08e49900928fef5d62d7b56a386a03f65f318eecd9ddcde56347b4349ecfc1` |
| `studies/G06_S3_attribution_clustering/g06_s3a_clust_sc.py` | `91da0f67d95937e244cf7124e82db9ba0dd8960561fa3b813919ca73cd9edcc7` |
| `studies/G06_S3_attribution_clustering/eval_g06_s3a.py` | `d0ccc1926b96e5c107c1d975fdb674ceaf37f68801f70d5c80cea40007ebe157` |
| `studies/G06_S3_attribution_clustering/run_s3_0/g06_s3_0_results.json` | `c89264bbf1d1c5e02e2644fbf82ce6a8657015b6b759d2a5791d9475d796199d` |
| `studies/G06_S2_dual_clock/run_s2/g06_s2_predictions.json` | `dddc3e09605f51b3cd6bda127dadb4d69586f3f3abe7cfb8114eeb6015169139` |
| `benchmarks/G06/G06_CONTRACT.md` (`v1.2`) | `cd8b638b01876ddd578122c2fed7420403b7b27cfca2ac6aa470d1d51b06198d` |
| `METHODOLOGY_PERCEPTUAL_SYNTHESIS.md` (`v1.0`) | `be51cd4fe2d80a501b387e8d812a1bbb3ab72d9bd0d82ff70e3b60f13675aab0` |
| `METHODOLOGY_PERCEPTUAL_SYNTHESIS_P8.md` (`v1.1`) | `b4cbf865d65c074cca589d518df64ccba294a5b1e71f51090cae4f1c7554254c` |

### 1.2 Zero-Audio Re-Scoring Parity Against Frozen `g06_s3a_results.json`

All counterfactual `M50_snd` scores below use the verbatim frozen suite matchers (`eval_g06_s3a.py:L1498-L1533`) over `all_60` (`60` `dev` Tier B mixes, `9,703` in-range `[21, 108]` GT notes; `12` sub-`A0` GT notes in `G02_TB::g2d_03` handled verbatim via `eval_g02_s3b._match_snd_event_f1`). Parity against frozen `g06_s3a_results.json` is exact across all five `S3a-Det` arms (`|diff| <= 3.33e-7` from 6dp JSON rounding; `5.55e-17` on `S3a-0`):

| Arm | Autopsy `all_60` | Frozen `all_60` | `g06_18` | `TP50` | `FP50` | `Pred` | Audit Hook |
|---|---:|---:|---:|---:|---:|---:|---|
| `S3a-0` (`B3`) | `0.290435` | `0.290435` | `0.244772` | `2,524` | `4,935` | `7,459` | `audio=0, blk=0` |
| `S3a-R1` | `0.263398` | `0.263398` | `0.221822` | `2,776` | `8,435` | `11,211` | `audio=0, blk=0` |
| `S3a-R2` (`Delta_+ C`) | `0.288157` | `0.288157` | `0.246667` | `3,196` | `8,684` | `11,880` | `audio=0, blk=0` |
| `S3a-R3` | `0.266818` | `0.266818` | `0.231867` | `2,608` | `6,969` | `9,577` | `audio=0, blk=0` |
| `S3a-R4` | `0.272862` | `0.272862` | `0.227717` | `2,961` | `8,580` | `11,541` | `audio=0, blk=0` |

---

## 2. Autopsy A — `S3a-R2` (`Delta_+ C`) FP/TP Decomposition, `S3-0` Class Recovery & Counterfactual Headroom

### 2.1 Event-Set Diff (`S3a-R2` vs `S3a-0`) & Tracker Interference

Matching `S3a-R2` events (`11,880`) against `S3a-0` events (`7,459`) by same pitch within `<= 50 ms` reveals that `S3a-R2` is **not purely additive**:

- **Retained baseline events (`S3a-0 ∩ S3a-R2`):** `6,528` (`2,383 TP50` + `4,145 FP50`).
- **Displaced/dropped baseline events (`S3a-0 \ S3a-R2`):** `931` (`138 TP50` + `793 FP50`).
- **Newly emitted events (`S3a-R2 \ S3a-0`):** `5,352` (`813 TP50` + `4,539 FP50`, added event precision = `15.19%`).
- **Net delta (`S3a-R2 - S3a-0`):** `+672 TP50` (`+26.62%` recall), `+3,749 FP50`, `+4,421 Pred`.
- **Root cause of the `143` lost baseline `TP50` GT notes (`ug0 \ ug2`):** `79` (`55.2%`) were **`shifted_50_250ms`** (pushed outside `50 ms` by tracker-state interference), `29` (`20.3%`) were **`merged_already_open`** (an earlier `R2` trigger glued the pitch open across the true onset), `27` (`18.9%`) were **`absent_poly_lt8`**, and only `8` (`5.6%`) occurred at **`absent_poly_ge8`** (`max_poly` ceiling).

### 2.2 Cross-Tabulation Against `S3-0` Per-Note Attribution & Multi-Arm Union Ceiling

Cross-referencing all `9,703` in-range `all_60` GT notes against `S3-0`'s frozen four-class partition (`g06_s3_0_results.json`):

| `S3-0` Class | Total GT | `S3a-R2` Hit | `S3a-R2` Rate | `S3a-R2` Lost | `S3a-R2` Gained in `RC2` / `RC2&G1&G2` | 5-Arm Union (`0..R4`) | Still Missed by All 5 |
|---|---:|---:|---:|---:|---|---:|---:|
| `matched` (`S3a-0`) | `2,524` | `2,381` | `94.33%` | `143` | n/a | `2,524` (`100.00%`) | `0` (`0.00%`) |
| `timing` (`(50,250] ms`) | `753` | `78` | `10.36%` | `0` | `54` in `RC2` (`54` `RC2&G1&G2`); `24` `R2`-only | `138` (`18.33%`) | `615` (`81.67%`) |
| `admission` | `2,318` | `411` | `17.73%` | `0` | `411` in `RC2` (`406` `RC2&G1&G2`); `0` `R2`-only | `697` (`30.07%`) | `1,621` (`69.93%`) |
| `representation` | `4,108` | `326` | `7.94%` | `0` | `0` in `RC2` (`0` `RC2&G1&G2`); `326` `R2`-only | `576` (`14.02%`) | `3,532` (`85.98%`) |
| **Total `all_60`** | **`9,703`** | **`3,196`** | **`32.94%`** | **`143`** | **`465` in `RC2` (`460` `RC2&G1&G2`) / `350` `R2`-only** | **`3,935` (`40.55%`)** | **`5,768` (`59.45%`)** |

Key structural facts from this table:
1. Of `S3a-R2`'s `815` gained `TP50` GT notes (`ug2 \ ug0`), **`411` (`50.4%`)** are `S3-0` `admission` recoveries (`406/411 = 98.8%` survive `S2-RC2 & S3-G1 & S3-G2`), **`326` (`40.0%`)** are genuine `S3-0` `representation` recoveries invisible to `S2-RC2` (`0/326` proposed by `S2-RC2`), and **`78` (`9.6%`)** are `timing` recoveries (`54` in `RC2&G1&G2`, `24` `R2`-only).
2. Even the union of **all five causal arms** (`S3a-0 U R1 U R2 U R3 U R4`; individual `TP50` gains/losses: `R1 +358/-106`, `R2 +815/-143`, `R3 +137/-53`, `R4 +614/-177`; `0 U R2 U R4 = 3,739` [`38.53%`]) reaches only **`3,935 / 9,703` (`40.55%`)**, leaving **`5,768 / 9,703` (`59.45%`)** GT notes — including **`3,532 / 4,108` (`85.98%`)** of `S3-0`'s `representation` misses — completely unrecovered by every single local `B3`-bolted causal view.

### 2.3 Mutually-Exclusive Taxonomy, Register, Duration & Exact Harmonic-Offset Profile of NEW `S3a-R2` Events (`5,352` Total = `813 TP50` + `4,539 FP50`)

Priority order for mutually exclusive FP assignment: `timing_50_250ms` -> `same_pitch_retrig` -> `harm_h2_h4_12_19_24` (co-active lower predicted note in `S3a-R2` at `+12/+19/+24`) -> `harm_h5_h16_28_48` (`+28..+48`) -> `suboct_m12_m19` (`-12/-19` of co-active higher note) -> `skirt_pm1_2st` (`+-1..2 st` of co-active pred/GT) -> `other_nonharm`.

| NEW `S3a-R2` FP Category (Mutually Exclusive) | Total NEW `FP50` | Share of `4,539` | `near_cl` (`<= 50 ms` GT onset) `RC2&G1&G2` Accepted | `near_cl` `RC2&G1&G2` Rejected | `far_cl` (`> 50 ms` any GT onset) |
|---|---:|---:|---:|---:|---:|
| `harm_h2_h4_12_19_24` (`h = 2..4`) | `1,961` | `43.20%` | `240` | `1,309` | `412` |
| `harm_h5_h16_28_48` (`h = 5..16`) | `974` | `21.46%` | `120` | `696` | `158` |
| **Subtotal: Exact Harmonic Offsets (`h = 2..16`)** | **`2,935`** | **`64.66%`** | **`360`** | **`2,005`** | **`570`** |
| `same_pitch_retrig` | `597` | `13.15%` | `156` | `277` | `164` |
| `timing_50_250ms` | `434` | `9.56%` | `113` | `228` | `93` |
| `suboct_m12_m19` | `156` | `3.44%` | *(in `other_sub_skirt`)* | *(in `other_sub_skirt`)* | *(in `other_sub_skirt`)* |
| `skirt_pm1_2st` | `146` | `3.22%` | *(in `other_sub_skirt`)* | *(in `other_sub_skirt`)* | *(in `other_sub_skirt`)* |
| `other_nonharm` | `271` | `5.97%` | `174` *(3-bucket sum)* | `175` *(3-bucket sum)* | `224` *(3-bucket sum)* |
| **Total NEW `FP50`** | **`4,539`** | **`100.00%`** | **`803`** | **`2,685`** | **`1,051`** |

- **By Register (`NEW +TP / +FP`, Added Precision):** `sub_low` `27 / 169` (`13.78%`); `mid_36_71` `515 / 2,025` (`20.28%`); `mid_72_83` `202 / 1,001` (`16.79%`); **`high_84_108` `69 / 1,344` (`4.88%`)**.
- **By Duration (`NEW +TP / +FP`, Added Precision):** **`<= 80 ms` (`float64` `< 80.0 ms`, incl. IEEE-754 boundary `80 ms` events; strict `< 80 ms` = `50 / 998`): `56 / 1,050` (`5.06%`)**; `d80_250ms` `308 / 2,176` (`12.40%`); `gt_250ms` `449 / 1,313` (`25.48%`).
- **`far_cl` (`> 50 ms` from any GT onset cluster):** **`1,051` NEW FPs vs only `1` NEW TP** (`0.10%` precision; by register: `mid_36_71 = 638`, `mid_72_83 = 196`, `high_84_108 = 129`, `sub_low = 88`; by duration: `lt_80ms = 232`, `d80_250ms = 443`, `gt_250ms = 376`; `570/1,051 = 54.2%` are harmonic offsets firing during sustained chords/tails).
- **Code-level root cause in `g06_s3a_det_arms.py:L644-L660`:** `S3a-R2`'s harmonic guard checks **only** `off in (12, 19, 24)` against `lo_k in S_base` (zero guard on `h = 5..16` `+28..+48`, zero guard against tracker-active or co-admitted `R2` lower notes, and `d_ild_in >= 0.14` / `lo_roe_innov > 0.65` / `lo_r19_innov > 0.65` bypasses on `+12/+19/+24`).
- **Exact Non-Exclusive Harmonic-Offset Profile (`NEW +TP` vs `NEW +FP` and `ALL_R2`):**

| Offset | `h` | NEW `+TP` | NEW `+FP` | `FP / TP` | `ALL_R2` `TP / FP` | Offset | `h` | NEW `+TP` | NEW `+FP` | `FP / TP` | `ALL_R2` `TP / FP` |
|---|---|---:|---:|---:|---|--- |---|---:|---:|---:|---|
| `+12` | `h2` | `236` | `1,242` | `5.26x` | `544 / 1,688` | `+40` | `h10` | `38` | `270` | `7.11x` | `95 / 295` |
| `+19` | `h3` | `199` | `1,192` | `5.99x` | `368 / 1,412` | `+42` | `h11` | `21` | `127` | `6.05x` | `45 / 149` |
| `+24` | `h4` | `146` | `787` | `5.39x` | `330 / 919` | `+43` | `h12` | `59` | `367` | `6.22x` | `116 / 415` |
| `+28` | `h5` | `80` | `610` | `7.62x` | `157 / 672` | `+44` | `h13` | `14` | `130` | `9.29x` | `33 / 160` |
| `+31` | `h6` | `151` | `690` | `4.57x` | `274 / 772` | `+45` | `h13b` | `28` | `212` | `7.57x` | `80 / 247` |
| `+34` | `h7` | `80` | `299` | `3.74x` | `150 / 355` | `+46` | `h14` | `18` | `145` | `8.06x` | `53 / 184` |
| `+36` | `h8` | `80` | `431` | `5.39x` | `163 / 506` | `+47` | `h15` | `13` | `192` | `14.77x` | `45 / 216` |
| `+38` | `h9` | `77` | `449` | `5.83x` | `165 / 515` | `+48` | `h16` | `21` | `202` | `9.62x` | `68 / 238` |

- **TA Controls (`oct_ctrl_3` & `R0_06`):** `S3a-R2` emitted **`12` unique added events** across `oct_ctrl_3` (`M6_07`: `4` events at `+28/+31` [`p=74, 77, 79, 82`]; `M6_08`: `6` events at `+12/+19/+28/+31` [`p=64, 73, 76x2, 79, 80`]; `M7_08`: `2` events at `+12/+19` [`p=62, 66`]), producing `oct_ctrl_3_fp_ev = 13` under `eval_g06_s3a.py:L1817` (`oct_halluc_ev + fifth_twelfth_fp + other_fp`, where a note simultaneously `+12` and `+19` from two chord tones increments both counters). On `R0_06`, `S3a-R2` added **`15` events** (`p=63x3, 70, 72, 75x4, 79x2, 82, 85, 87`: `100%` harmonic offsets `+12/+19/+24/+28/+31/+34/+36/+38` and tremolo re-triggers `r0_06_clack = 4, r0_06_trem = 17`). On open-loop `track_sc_frames`, `S2-RC2 / S3-G1 / S3-G2` emitted **zero** of those FPs on `M6_07` (`[46, 51]`), `M6_08` (`[45, 48, 52]`), and `R0_06` (`[44, 51]`), while `M7_08` still emitted `[43, 47, 50, 54, 73]` (not `62/66`).

### 2.4 Exact Counterfactual `all_60` & `g06_18` `M50_snd` Ceilings and Physics-Veto Sensitivity Grid

Four distinct regimes separate what is **theoretically possible** from what **naive geometric rules**, **open-loop set intersection**, and **causal acoustic overtone vetoes** can achieve:

| Regime / Policy | `all_60` `M50_snd` | `d_all_60` vs `S3a-0` | `W/T/L` | `p1` | `g06_18` (`d_g06`) | `TP50` | `FP50` | `mid_36_71` | `high_84_108` |
|---|---:|---:|---|---:|---|---:|---:|---:|---:|
| `S3a-0` (`B3` frozen baseline) | `0.290435` | `0.000000` | — | — | `0.244772` (`0.0000`) | `2,524` | `4,935` | `0.2910` | `0.3084` |
| `S3a-R2` raw (unfiltered) | `0.288157` | `-0.002278` | `32/0/28` | `0.6339` | `0.246667` (`+0.0019`) | `3,196` | `8,684` | `0.3136` | `0.1730` |
| **`ORACLE_C0`:** `0` new FPs (all `R2` TPs kept) | `0.364623` | **`+0.074188`** | `60/0/0` | `0.0000` | `0.310361` (`+0.0656`) | `3,196` | `4,145` | `0.3699` | `0.4252` |
| **`ORACLE_C1`:** drop NEW `harm(h2..h16)` FPs only (`1,604` non-harm FPs kept) | `0.347155` | **`+0.056720`** | `57/0/3` | `0.0000` | `0.294567` (`+0.0498`) | `3,196` | `5,061` | `0.3530` | `0.3691` |
| **`ORACLE_C2`:** drop NEW `harm(h5..h16)` FPs only | `0.325705` | **`+0.035270`** | `47/0/13` | `0.0000` | `0.277556` (`+0.0328`) | `3,196` | `6,182` | `0.3306` | `0.3216` |
| **`ORACLE_C3`:** drop NEW `harm(all) + hi>=84` FPs only | `0.350402` | **`+0.059967`** | `58/0/2` | `0.0000` | `0.295672` (`+0.0509`) | `3,196` | `4,921` | `0.3530` | `0.4252` |
| **`ORACLE_C4`:** `C3` + drop NEW `retrig` FPs only | `0.354853` | **`+0.064418`** | `58/0/2` | `0.0000` | `0.298728` (`+0.0540`) | `3,196` | `4,684` | `0.3580` | `0.4252` |
| **`ORACLE_C5`:** drop ALL NEW FPs except `timing_250` | `0.356573` | **`+0.066138`** | `59/1/0` | `0.0000` | `0.301222` (`+0.0565`) | `3,196` | `4,579` | `0.3603` | `0.4126` |
| **`BLIND_B1`:** drop NEW `p >= 84` | `0.303015` | `+0.012580` | `39/0/21` | `0.0107` | `0.256922` (`+0.0122`) | `3,127` | `7,340` | `0.3136` | `0.2978` |
| **`BLIND_B2`:** drop NEW `p >= 72` | `0.303905` | `+0.013470` | `38/1/21` | `0.0021` | `0.263739` (`+0.0190`) | `2,927` | `6,337` | `0.3136` | `0.2978` |
| **`BLIND_B3`:** drop ALL NEW at `h5..h16` (`+28..+48`) | `0.289037` | `-0.001398` | `33/0/27` | `0.6391` | `0.249694` (`+0.0049`) | `2,744` | `6,182` | `0.2969` | `0.2438` |
| **`BLIND_B4`:** drop ALL NEW at `h2..h16` (`+12..+48`) | `0.287767` | `-0.002668` | `24/0/36` | `0.8844` | `0.241994` (`-0.0028`) | `2,520` | `5,057` | `0.2916` | `0.2680` |
| **`BLIND_B9`:** drop NEW `(p>=84|h5..h16|retrig|<80ms)` | `0.294992` | `+0.004557` | `37/0/23` | `0.0555` | `0.249456` (`+0.0047`) | `2,641` | `5,307` | `0.2968` | `0.2978` |
| **`SC_LB1`:** set-intersect `near_cl` w/ `RC2&G1&G2`, `far_cl` kept | `0.300868` | `+0.010433` | `36/0/24` | `0.0022` | `0.248400` (`+0.0036`) | `2,818` | `5,995` | `0.3023` | `0.2909` |
| **`SC_LB2`:** `SC_LB1` + drop NEW `(p>=84|<80ms|retrig)` | `0.301547` | `+0.011112` | `41/0/19` | `0.0001` | `0.250372` (`+0.0056`) | `2,673` | `5,170` | `0.3007` | `0.2978` |
| **`SC_UB1`:** NEW requires `near_cl & RC2&G1&G2` *(oracle `far_cl` drop, discards `326` rep TPs)* | `0.315693` | `+0.025258` | `52/0/8` | `0.0000` | `0.265211` (`+0.0204`) | `2,817` | `4,944` | `0.3192` | `0.3256` |
| **`SC_UB2`:** NEW requires `near_cl & RC2&RC3&G1&G2` | `0.315340` | `+0.024905` | `52/0/8` | `0.0000` | `0.265239` (`+0.0205`) | `2,808` | `4,916` | `0.3190` | `0.3249` |
| **`ADD_UB1`:** untouched `S3a-0` + NEW `(near_cl & RC2&G1&G2)` | `0.313997` | `+0.023562` | `49/0/11` | `0.0000` | `0.262728` (`+0.0180`) | `2,940` | `5,752` | `0.3155` | `0.3333` |

*Note on `mid_36_71` / `high_84_108` register columns:* All rows report consistent pooled micro-F1 over `gt_in` (`S3a-0` macro-mix means in `g06_s3a_results.json` are `0.2800 / 0.2821`; pooled micro-F1 is `0.2910 / 0.3084`).

**Why `SC_UB1` (`+0.0253`) and `ORACLE_C1` (`+0.0567`) Diverge — Analytic Causal Veto Sensitivity Grid:**
- Blind geometric pitch-offset bans (`BLIND_B3..B12`) fail because real polyphonic chords place **`676 / 813` (`83.1%`)** of `S3a-R2`'s new TPs at harmonic offsets of a lower note.
- Set-intersection with frozen `S2-RC2 & S3-G1 & S3-G2` proposals (`SC_LB1..SC_UB2`) discards **all `326` `Delta_+ C`-unique `representation` TPs** (which `S2-RC2` never proposed), capping realistic causal set-intersection at `+0.0104..+0.0111` (and only `+0.0253` even with an oracle `near_cl` mask).
- Conversely, applying the **acoustic overtone veto physics** of `S2-RC2 | S3-G1 | S3-G2` (`P/e4 < 0.10`, `h5..h16` spectral-support / stereo-coherence vetoes, zero `S3-G3`) **directly to `S3a-R2`'s own `Delta_+ C` proposals** keeps non-overtone `representation` TPs while rejecting acoustic harmonic ghosts. Empirically on `near_cl`, `RC2&G1&G2` already rejected **`2,005 / 2,365` (`84.8%`)** of `S3a-R2`'s harmonic FPs while keeping **`98.8%` (`406/411`)** of `admission` TPs. *(Statistical survivorship/extrapolation caveat: `406/411` is conditioned strictly on `S3-0` `admission` TPs already accepted by `S2-RC2` and does not measure retention on `S3a-R2`'s `326` `representation` TPs, while `2,005/2,365` combines `S1R-C` non-proposal with active overtone vetoes and extrapolates `near_cl` onto `570` `far_cl` harmonic FPs; achieving `>= 75%` causal rejection on all `2,935` harmonic FPs therefore requires pairing overtone vetoes with a causal `far_cl`/onset-flux gate.)* Holding **100% of all `1,604` non-harmonic new FPs untouched**, the exact per-mix analytic sensitivity grid (`all_60` / `g06_18` delta vs `S3a-0`) is:

| Harmonic-FP Rejection Rate (`rej_harm_FP`) | `ret_harm_TP = 70%` | `ret_harm_TP = 90%` | `ret_harm_TP = 95%` | `ret_harm_TP = 100%` |
|---|---:|---:|---:|---:|
| **`60%`** (`1,761` harm FPs cut) | `+0.013738` (`g06 +0.0138`) | `+0.024691` (`g06 +0.0235`) | `+0.027399` (`g06 +0.0259`) | `+0.030094` (`g06 +0.0283`) |
| **`75%`** (`2,201` harm FPs cut) | `+0.022813` (`g06 +0.0211`) | **`+0.034002` (`g06 +0.0310`)** | **`+0.036767` (`g06 +0.0335`)** | **`+0.039519` (`g06 +0.0359`)** |
| **`85%`** *(matches observed `84.8%` `near_cl` rate)* | **`+0.029213` (`g06 +0.0262`)** | **`+0.040566` (`g06 +0.0363`)** | **`+0.043370` (`g06 +0.0388`)** | **`+0.046161` (`g06 +0.0413`)** |
| **`90%`** (`2,642` harm FPs cut) | **`+0.032527` (`g06 +0.0289`)** | **`+0.043962` (`g06 +0.0390`)** | **`+0.046787` (`g06 +0.0415`)** | **`+0.049598` (`g06 +0.0440`)** |
| **`100%`** (`ORACLE_C1`, `2,935` harm FPs cut) | **`+0.039395` (`g06 +0.0344`)** | **`+0.051001` (`g06 +0.0447`)** | **`+0.053867` (`g06 +0.0473`)** | **`+0.056720` (`g06 +0.0498`)** |

**Exact Decision Interpretation:** Realistic causal overtone-veto physics operating directly on `Delta_+ C` proposals clears the Entry 100 `+0.0250` threshold **if and only if** it achieves `>= 75%` harmonic-FP rejection at `>= 80-90%` harmonic-chord-TP retention (yielding `+0.030..+0.043` on `all_60` and `+0.028..+0.039` on `g06_18` even with all `1,604` non-harmonic FPs untouched). Simultaneously, even the absolute zero-new-FP oracle `ORACLE_C0` (`0.3646`) remains `0.135` below open-loop `S3-G1` (`0.4997`) because `59.45%` of notes are unrecovered by all five causal `B3` bolt-ons combined.

---

## 3. Autopsy B — `S3-C4` `4a_gt` (`+0.1004`) vs `4c_b3` (`-0.1386`) Inversion & `M9_05 = 2/2`

### 3.1 Frozen `4a_gt` vs `4c_b3` Regime Inversion Summary (`g06_s3a_results.json`)

| Arm | `4a_gt` `all_60` ARI (`TF1`) | `4a_gt` `g06_18` / `tight_pan` / `4trk` | `4c_b3` `all_60` ARI (`TF1`) | `4c_b3` `g06_18` / `tight_pan` / `4trk` / `2trk` | `4c_b3` `k=1` | `M9_05` (`4a/4c`) | `M8_09` (`4a/4c`) |
|---|---|---|---|---|---:|---|---|
| `S3-C0` (`D15`) | `0.412308` (`0.7030`) | `0.3042 / 0.1376 / 0.0866` (`exK 0/6`) | `0.391550` (`0.2362`) | `0.3081 / 0.0397 / 0.2237 / 0.5001` | `1` | `1 / 1` | `1 / 1` |
| `S3-C1` (Unit EB) | `0.411035` (`0.7045`) | `0.2218 / 0.1739 / 0.1557` (`exK 0/6`) | `0.277533` (`0.2116`) | `0.1334 / 0.0449 / 0.0859 / 0.2565` | `7` | `2 / 1` | `1 / 1` |
| `S3-C2` (`D15`+Unmix) | `0.452702` (`0.7252`) | `0.3768 / 0.3081 / 0.1631` (`exK 0/6`) | **`0.406108`** (`0.2341`) | **`0.3713` / `-0.0027` / `0.3191` / `0.6006`** | `3` | `1 / 2` | `1 / 2` |
| `S3-C3` (`D15`+Cues) | `0.426993` (`0.7116`) | `0.3158 / 0.1536 / 0.1091` (`exK 1/6`) | `0.387500` (`0.2359`) | `0.2867 / -0.0037 / 0.1813 / 0.4793` | `4` | `1 / 1` | `1 / 1` |
| `S3-C4` (`C1+C2+C3`) | **`0.512668` (`0.7542`)** | **`0.3966 / 0.3456 / 0.2293` (`exK 3/6`)** | `0.252905` (`0.2145`) | `0.1266 / 0.0263 / 0.0327 / 0.2897` | `14` | `2 / 2` | `1 / 1` |

### 3.2 Refutation of Pure `k=1` / High-FP Variance Inflation: **77.3% of `S3-C4`'s Loss Is TP-vs-FP Short-Duration Cluster Hijack on `k >= 2` Mixes**

Per-mix decomposition of `S3-C4`'s `-0.1386` `all_60` `4c_b3` ARI drop (`60` mixes) directly refutes the hypothesis that high-FP `k = 1` collapse is the primary driver:

1. **Loss Decomposition by `k_hat` Regime (`all_60` total `d_ARI = -0.1386`):**
   - `14` `k_hat == 1` collapses (`g5d_03, g4d_02, g5d_09, g4d_04, g4d_08, g5d_04, g5d_06, g6d_09, gt_02, g6d_05, g4d_03, g4d_07, g6d_18, g5d_02`): mean `C0 = 0.2062 -> C4 = 0.0714` (`g5d_02` has `tp = 1`), contributing **`-0.0314` (`22.7%` of total loss)**.
   - **`46` NON-collapsed `k_hat > 1` mixes:** mean `C0 = 0.4480 -> C4 = 0.3081`, contributing **`-0.1072` (`77.3%` of total loss!)** — split uniformly across under-split (`1 < k4 < k_gt`, `n = 17`, `-0.0376`), exact-`k` (`k4 == k_gt`, `n = 15`, `-0.0304`), and over-split (`k4 > k_gt`, `n = 14`, `-0.0392`, where `mean C0 = 0.6911 -> C4 = 0.5229` at the LOWEST `fp_frac = 0.587`!).
2. **Inverted FP-Fraction Correlation (Cleanest Mixes Suffer Worst):**
   - `Pearson r(fp_frac, d_ari_c4) = +0.2783` (`r(fp_frac, d_ari_c1) = +0.3237`) — positive, not negative! `r(fp_frac, k1_c4) = +0.1224`; `r(n_pred, k1_c4) = -0.2711`.
   - Stratified by per-mix `fp_frac = FP50 / n_pred`:

| `fp_frac` Bucket | `n` | `S3-C0` | `S3-C1` | `S3-C2` | `S3-C3` | `S3-C4` | `S3-C4` `k=1` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `[0.00, 0.50)` *(cleanest `B3` mixes!)* | `9` | `0.6300` | `0.2671` | **`0.6539`** | `0.6290` | **`0.3135`** | `1` |
| `[0.50, 0.65)` | `20` | `0.4384` | `0.3269` | `0.4294` | `0.4270` | `0.2913` | `5` |
| `[0.65, 0.80)` | `19` | `0.2719` | `0.1780` | `0.2655` | `0.2716` | `0.1446` | `5` |
| `[0.80, 1.01)` | `12` | `0.3241` | `0.3607` | **`0.4041`** | `0.3240` | `0.3150` | `3` |

3. **Smoking-Gun Cluster-Assignment Forensics (`4c_b3` Exact GT-Track Confusion Matrices):**
   On the cleanly separated `2`- to `4`-track mixes where `S3-C0` and `S3-C2` achieve `0.76..1.00 ARI`, `S3-C1` and `S3-C4` **do not separate the musical tracks** — they merge **`91%..98%` of all true notes across every track into one long-duration mega-cluster (`c1`, `med_dur = 381..577 ms`)** and spend the remaining cluster slot(s) on **`81%..100%`-FP short-duration (`80..140 ms`) bins**:

| Mix (`k_gt`, `fp_frac`) | `S3-C2` (`D15`+Unmix) Assignment (`ARI`) | `S3-C4` (`C1+C2+C3`) Assignment (`ARI`) |
|---|---|---|
| `G04_TB::g4d_01` (`2`, `0.450`) | `c1(53, 280ms): {T0:31, FP:22}` \| `c2(87, 467ms): {T1:47, FP:40}` (**`+1.000`**) | `c1(105, 479ms): {T0:30, T1:45, FP:30}` \| `c2(19, 122ms): {T0:1, T1:1, FP:17}` \| `c3(16, 109ms): {T1:1, FP:15}` (**`-0.006`**) |
| `G06_TB::g6d_11` (`2`, `0.431`) | `c1(42, 421ms): {T0:34, FP:8}` \| `c2(23, 380ms): {T1:5, FP:18}` (**`+1.000`**) | `c1(48, 478ms): {T0:32, T1:4, FP:12}` \| `c2(17, 100ms): {T0:2, T1:1, FP:14}` (**`+0.133`**) |
| `G04_TB::g4d_05` (`2`, `0.486`) | `c1(62, 377ms): {T1:41, FP:21}` \| `c2(49, 210ms): {T0:17, FP:32}` (**`+1.000`**) | `c1(80, 387ms): {T0:13, T1:40, FP:27}` \| `c2(26, 99ms): {T0:4, T1:1, FP:21}` \| `c3(5, 80ms): {FP:5}` (**`+0.166`**) |
| `G03_TB::g3d_04` (`3`, `0.435`) | `c1(64): {T0:34, T1:6}` \| `c2(73): {T1:39}` \| `c3(17): {T2:11}` (**`+0.772`**) | `c1(108, 381ms): {T0:33, T1:41, FP:34}` \| `c2(17, 197ms): {T2:11, FP:6}` \| `c3(29, 140ms): {T0:1, T1:4, FP:24}` (**`+0.278`**) |
| `G06_TB::g6d_16` (`4`, `0.552`) | `c1(42): {T0:19, T2:5, T3:1}` \| `c2(14, 97ms): {FP:12}` \| `c3(31): {T2:14}` (**`+0.488`**; `C0 +0.762`) | `c1(67, 577ms): {T0:18, T1:1, T2:20, T3:1, FP:27}` \| `c2(20, 80ms): {T0:1, FP:19}` (**`-0.002`**) |
| `G05_TB::g5d_03` (`3`, `0.628`) | `c1(54): {T0:26, T1:1, T2:1}` \| `c2(22): {T1:1, T2:6}` \| `c3(10): {FP:10}` (**`+0.787`**; `C0 +0.821`) | `c1(86, 490ms): {T0:26, T1:2, T2:7, FP:51}` (**`0.000`**, `k=1` collapse) |

4. **All-60 Aggregate TP-vs-FP Cluster Hijack Rate:**

| Arm | `k_hat >= 2` Mixes | `>= 90%` TPs Dumped in `1` Cluster (`k >= 2`) | Total Mixes w/ `>= 90%` TPs in `1` Cluster (incl. `k=1`) | Clusters w/ `>= 80%` FPs (in `k >= 2` mixes) |
|---|---:|---:|---:|---:|
| `S3-C0` (`D15`) | `59` | `7 / 59` (`11.9%`) | `8 / 60` (`13.3%`) | `52 / 148` (`35.1%`) |
| `S3-C2` (`D15`+Unmix) | `57` | `9 / 57` (`15.8%`) | `12 / 60` (`20.0%`) | `55 / 147` (`37.4%`) |
| `S3-C3` (`D15`+Cues) | `56` | `7 / 56` (`12.5%`) | `11 / 60` (`18.3%`) | `47 / 137` (`34.3%`) |
| `S3-C1` (Unit EB) | `53` | **`15 / 53` (`28.3%`)** | **`22 / 60` (`36.7%`)** | **`65 / 145` (`44.8%`)** |
| `S3-C4` (`C1+C2+C3`) | `46` | **`20 / 46` (`43.5%`)** | **`34 / 60` (`56.7%`)** | **`57 / 121` (`47.1%`)** |

5. **Exact Code-Level Structural Cause (`g06_s3a_clust_sc.py` & `g02_s2_clusterer.py:L74-L79`):**
   - *Directly proven from frozen code + zero-audio event JSON:* Unlike `D15` (`S3-C0/C2/C3`, which weights `ILD` at `DEFAULT_WEIGHTS_D13[0] = 1.90`, caps `w_dur <= 0.70` [`DEFAULT_W_DUR = 0.50`], and sums squared separation in `_joint_l2`), `S3-C1` and `S3-C4` (`L1311-L1378`) set **unit weights (`w_d = 1.0`, dropping `w_ild` `1.9x` [`3.61x` in squared weight, `14.44x` relative to `w_timbre = 0.50`] while raising `w_dur` `2.0x`)**, gate dimensions by `g_d = clip(sd / 0.45, 0, 1)` (`E99-A2`, which zeroes out positive unifying `sd(ILD) = 0` evidence on single-pan tracks like `M9_05`!), estimate pooled diagonal variance `_pooled_eb_var` (`L812-L825`) with a large isotropic floor `sigma_0^2 = 0.2025` (`sigma_0 = 0.45`, nearly half the full `[-1, +1]` ILD domain!), and average standardized separation over all `15..19` active dimensions via `_joint_mahalanobis_rms` (`L755-L774`, diluting wide-pan separation by `1 / sqrt(D_act) ~ 3.5x–4.4x` in Step 4). On clean `4a_gt` notes (`0` short-FP glitches), unit-weight EB lets non-pan cues split `tight_pan` (`+0.2080`) and `4trk` (`+0.1427`). On `4c_b3`, however, `B3`'s `80..120 ms` FPs create a bimodal `log_dur` + noisy-timbre outlier cluster whose Mahalanobis separation exceeds diluted `ILD` — causing GMM/BIC to spend its clusters separating **short FPs from long TPs** (or diluting `d_uv < 0.85` in Step 4 into `k = 1`). *(Explicit zero-audio provenance caveat: raw event feature matrices `raw_s` are not saved in `g06_s3a_predictions.json`, so exact per-dimension `s_pool_d^2` / `d_eff` magnitudes per mix are inferred from code + event durations/assignments and would require a read-only feature-cache pass to measure numerically if later authorized.)*

### 3.3 Exact `M9_05 = 2/2` Root Cause (`M9_05_ctrl_2hand_piano_1trk`)

Inspecting public `benchmarks/G06/tier_a_dev/manifest.json` + `track_clust_4c_b3_events["G06_TA::M9_05"]`:
- **Ground Truth (`k_gt = 1`):** `10` single-instrument `stiff_piano` notes at `pan = 0.0` (`4` sustained LH notes `39, 46` `[0.10..1.50 s]`, `42, 49` `[1.70..3.10 s]`; `6` RH notes `75, 78, 82, 77, 80, 84` `[0.45..3.20 s]`, `dur = 0.30..0.35 s` — a `36`-semitone, `4.7x`-duration two-hand single-instrument control).
- **On `4a_gt` (`10` clean GT notes):** `S3-C0`, `S3-C2`, and `S3-C3` (`D15` solver) all pass (`k_hat_4a = 1`). `S3-C1` and `S3-C4` fail (`k_hat_4a = 2`) because `pan = 0.0` gives `sd(ILD) = 0 -> g_0 = 0` (removing pan as a unifying anchor) while unit-weighted `pitch_rel` (`36` st gap) + `log_dur` (`1.40 s` vs `0.30 s`) split LH from RH.
- **On `4c_b3` (`10` `B3` events):** `B3` detects `9/10` GT notes (missing `77`) plus **one `40 ms` tail FP `(pitch=54, onset=3.11 s, offset=3.15 s)`** (`+12` octave ghost of `42 [1.692..3.15 s]`). Both **`S3-C2` AND `S3-C4`** keep all `9/9` real piano notes united in `track_1(9)` and isolate **only that single `40 ms` tail FP `(54, 3.11..3.15 s)` in singleton `track_2(1)`**! `S3-C0`, `S3-C1`, and `S3-C3` keep `k_hat_4c = 1`. Cause: Wiener unmixing (`S3-C2/C4`) subtracts sustained `42`/`49` energy (or hits `E99-A1` `w_w = 0.05` on collided bands) on that `40 ms` tail ghost, pushing its Step 5 singleton distance above `singleton_z = 2.40`.

### 3.4 Quantitative Comparison of Candidate Clustering Remedies

| Candidate Remedy | Preserves `S3-C2` `4c_b3` Wins (`g06 +0.063`, `4trk +0.095`, `M8_09 = 2`)? | Prevents `43.5%` TP-vs-FP Duration Hijack? | Fixes `M9_05` (`4a/4c`)? | Recovers `S3-C4` `4a_gt` `tight_pan` (`+0.208`)? |
|---|---|---|---|---|
| **R-Clust-1:** Frozen `S3-C2` (`D15` + Wiener) + short-singleton merge guard (`dur <= 60 ms` / low-`conf` singleton absorbs into nearest compatible cluster) | Yes (exact `D15` `w_ild=1.90, w_dur=0.50`) | Yes (`9/57` hijack vs `20/46`) | **Yes (`1/1`)** — absorbs `(54, 3.11..3.15)` | Partial (`4a_gt +0.0404`, `tight_pan +0.1705`) |
| **R-Clust-2:** Pan-anchored + `dur`-capped (`w_ild >= 1.90` retaining pan anchor at `sd(ILD)=0`, `w_dur <= 0.35`, `w_pitch_rel <= 0.35`) Wiener + `S3-C3` non-pan cues/GLRT + **Trimmed/Huber or `conf`/duration-weighted `_pooled_eb_var`** + short-singleton absorption (`dur <= 60 ms`) + L2-max pan protection in Step 4 | Yes (retains `D15` pan dominance on wide-pan mixes) | **Yes** — stops `80..120 ms` FPs from forming own clusters or inflating `s_pool` | **Yes (`1/1`)** — pan anchor + `<= 60 ms` singleton absorption | **High** — preserves `S3-C2 + S3-C3` `tight_pan` / `4trk` gains on clean & denoised inputs |
| **R-Clust-3:** Unmodified `S3-C4` + upstream FP-pruned detection (`Option 1` or `Option 2`) | Only if upstream `fp_frac` falls well below `0.25` | No — still fails at `fp_frac = 0.43..0.49` (`g4d_01/g6d_11/g4d_05`)! | No — still fails `M9_05` on `4a_gt` (`0%` FP!) | Only on `4a_gt` |

---

## 4. Autopsy C — Open-Space Strategic Options for Entry 101 Charter Decision

Four genuinely distinct strategic paths (the three Entry 100 charter options, with Option 2 explicitly decomposed into its two non-conflated architectural branches `2A` and `2B`) are specified symmetrically below with falsifiable success and stop criteria. **All four paths keep `blind_v6` (`0 / False / 0`, `topup_used = 0`) strictly sealed and untouched.**

### Option 1 — Single-Shot `G06-S3X` (Coupled Causal Precision-Gated `Delta_+ C` + Multi-Mechanism Overtone Vetoes + EOF `>= 40 ms` Guard + FP-Robust Pan-Anchored `S3-C2/C4`)

- **Core Hypothesis:** Stage `S3a` decoupled its three tracks by design, leaving `S3a-R2` (`+672 TP50`) unprotected by `S2-RC2 | S3-G1 | S3-G2` overtone veto physics (`84.8%` empirical harmonic-FP rejection on `near_cl`; `0` FPs on `M6_07/M6_08/R0_06`), and left `S3-C2/C4` exposed to `w_ild = 1.0` / unconstrained `log_dur` FP-hijack and `M9_05`'s `40 ms` singleton. Coupling those already-discovered physics components in **strictly ONE single-shot `dev` study** (`<= 4` detection arms + `<= 3` clustering arms, zero retries, zero `S3Xb`, retiring `S3-G3`, adding the mandatory EOF `dur >= 40 ms` guard and `E100-G1` custody split) tests whether the `B3`-anchored causal family can clear `>= +0.0250` `all_60 M50_snd` and `>= +0.0300` `4c_b3 ARI` cleanly before embarking on a multi-study architectural rebuild.
- **Evidence Supporting Viability:** Autopsy A's sensitivity grid (`§2.4`) shows `+0.0340..+0.0406` `all_60` (`+0.0310..+0.0363` `g06_18`) at `75..85%` harmonic-FP rejection and `90%` harmonic-TP retention even keeping `100%` of `1,604` non-harmonic FPs; Autopsy B (`§3.2–3.4`) isolates exact `R-Clust-1/2` fixes on top of `S3-C2`'s already-positive `+0.0146 all_60 / +0.0632 g06_18 / +0.0954 4trk / M8_09 = 2`.
- **Strongest Counterexample / Failure Risk:** (1) `S2-RC2 | S3-G1 | S3-G2` were measured on GT onset frames (`near_cl`); on `1,051` non-onset `far_cl` frames and `326` `Delta_+ C`-unique `representation` notes, causal overtone vetoes may reject fewer than `75%` of harmonic FPs or drop `> 30%` of real chord TPs, collapsing lift below `+0.0250`; (2) `M7_08` open-loop still emits `[54, 73]`, so `oct_ctrl_3 == 0` requires clean causal harmonic suppression; (3) even if Option 1 passes at `all_60 ~ 0.320–0.335`, **`59.45%` of GT notes remain unrecovered** (hard structural ceiling of local `B3` bolt-ons).
- **Charter Action / Budget:** Additive single-shot `G06-S3X` charter addendum (no `G06_CONTRACT.md` metric relaxation); `1` CPU-only `dev` run (`~35–45 min`, `0` retries, `0` `S3Xb`).
- **Falsifiable Pass / Stop Rule:** **PASS:** `>= 1` causal detection arm clears `all_60 M50_snd >= +0.0250` (`p1 < 0.05`), `g06_18 >= +0.0200`, and `12/12` safety gates (`oct_ctrl_3 == 0`, `R0_06 <= 1/5`, `short_lt_40ms == 0`, `high_84_108` non-regressive) AND/OR `>= 1` clustering arm clears `4c_b3 all_60 ARI >= +0.0300` with `M3_05 = M9_05 = M9_06 = 1` and `0` `oracle_k` collapses -> unlocks clean `G06-S4` / `F-010` candidate evaluation (still gated on `D-E086-5` vault sync!). **STOP:** `0` arms pass -> **permanently close the entire `B3` local-bolt-on line** and pivot immediately to Option 2A or 2B.

### Option 2A — Architectural Paradigm Shift: Joint Continuous-Time Multi-Frame Stereo-SCM Scene Inference

- **Core Hypothesis:** Independent per-frame `F3-Kron` estimation followed by `B3`'s greedy onset/offset tracker is the true structural ceiling behind **both** the `59.45%` unrecovered-note wall (`3,532/4,108 = 85.98%` of `representation` misses missed by ALL five `S3a` arms) **and** the `143` tracker-shift/glue losses + `1,051` `far_cl` ghosts + `597` re-triggers. Replacing `F3-Kron + local tracker` with a joint multi-frame non-negative stereo-SCM tensor factorization (shared per-source spatial-spectral atoms `W_{k,m}` + continuous piecewise-smooth note activation envelopes `H_k(t)` + group-sparse note onset/offset decoding across `1–2 s` causal or bounded-lookahead blocks) pools temporal continuity across entire notes instead of fighting frame-by-frame noise.
- **Evidence Supporting Viability:** `G06-S0` proved `94.36%` (`6,329/6,707`) of notes survive acoustically at `SNR_sp >= 0 dB`; `S1R` proved `76.16%` (`34,956/45,899`) frame recall is already recoverable across `4` matched-resolution views; `S3a-R2` showed temporal innovation (`Delta_+ C`) is the single highest-yield signal (`+672 TP50`), suggesting joint temporal modeling across multi-frame blocks rather than 1-frame differencing is the natural generalization.
- **Strongest Counterexample / Failure Risk:** High architectural & engineering scope (new multi-frame solver, strict scale/L-R symmetry proofs, careful protection against over-smoothing fast staccato `M7_06` / tremolo `R0_06` / plate reverb rests `sweep` / bright-attack overtones); multi-stage dev cost (`2–3` gated studies: prototype -> full `dev` eval) before any `blind_v6` candidate exists; risk of `F3-NMF`-style global precision collapse if background/EQ nuisance `g(f)` and harmonic-overtone constraints are not built directly into the joint objective.
- **Charter Action / Budget:** New `G06-S4_joint_scene` (or `G07-S1`) charter amendment defining a bounded `dev`-only pilot first (small diagnostic subset / full `60`-mix CPU budget `<= 60 min`, `0` `blind_v6` opens).
- **Falsifiable Pass / Stop Rule:** **PASS (Pilot):** Beat frozen `B3` by **`>= +0.0500` `all_60 M50_snd`** (`>= 0.3404`) and `>= +0.0400` `g06_18` while clearing `12/12` safety gates (`0` rest FPs, `M7_06 = 6/6`, `oct_ctrl_3 == 0`, `R0_06 <= 1/5`, `0` scale/L-R drift) on a single locked `dev` run -> promote to full integration + clustering (`R-Clust-2`). **STOP:** `< +0.0300` or safety failure after `1` capped pilot -> pivot to Option 2B or Option 3.

### Option 2B — Architectural Paradigm Shift: Principle-8 Forward-Model Analysis-by-Synthesis Residual Pilot (`METHODOLOGY_PERCEPTUAL_SYNTHESIS_P8.md` + `E89-G10`)

- **Core Hypothesis:** Both `S3a-R2`'s `2,935` harmonic FPs (`64.66%`) and the `59.45%` unrecovered-note wall arise from the same root defect: current observers never predict and subtract the **full harmonic + inharmonic + stereo waveform/STFT spectrum** of detected notes (`x_hat_measured`) before searching for masked notes. A zero-bank parametric forward model (per-note pitch, inharmonicity `B_k`, time-varying spectral envelope, stereo `2x2` steering vector fitted causally on `x_hat_measured`) subtracts explained energy in the complex/covariance STFT domain: (a) genuine upper overtones vanish in the residual (eliminating `h = 2..16` ghosts without heuristic ratios), (b) masked notes behind bright attacks or sustained chords become directly exposed in the unexplained residual, and (c) ambiguous/masked additions sit on a strictly separable additive layer (`x_hat_measured + x_hat_inferred`) with calibrated `M = 10` tie-preserving confidence (`E89-G10`) and mandatory cut-out safety (`METHODOLOGY_PERCEPTUAL_SYNTHESIS_P8.md Rules 8.1–8.6`).
- **Evidence Supporting Viability:** `G06-S1R` already proved Principle 8's separable layer + calibrated cut-out works safely (`S1R-P8-G` `+0.0065` `all_60` with `0` safety FPs, `0` diffs on `measured_only`, `G_rec_p12` AUROC `0.7342–0.7593`); forward-model subtraction directly solves the exact `h = 2..16` overtone-vs-chord ambiguity that defeated every blind geometric veto in `§2.4` (`BLIND_B3..B12`) and defeated `S3a-R1/R3`'s rank-1 spatial-only peeling.
- **Strongest Counterexample / Failure Risk:** Forward synthesis mismatch (phase drift, vibrato, FM/electromagnetic pickup comb, chorus/reverb tails) can leave structured residual artifacts (`R_res = C_obs - C_hat`) that trigger false-positive "residual ghosts" — the exact failure mode that crippled `S3a-R1` (`-0.0270`) and `S3a-R3` (`-0.0236`) under imperfect spatial peeling. Requires careful non-negative covariance-envelope subtraction (or phase-invariant magnitude/SCM residual with uncertainty floor) rather than naive raw waveform cancellation, plus strict `0`-bank / zero-overfitting verification.
- **Charter Action / Budget:** New `G06-S4_abs_pilot` (or `G07-S1`) charter amendment honoring `METHODOLOGY_PERCEPTUAL_SYNTHESIS_P8.md` (`Rules 8.1–8.6`) and `E89-G10`; `1` CPU-only `dev` pilot (`<= 60 min`, `0` `blind_v6` opens).
- **Falsifiable Pass / Stop Rule:** **PASS (Pilot):** Measured-only forward-subtraction residual beats `B3` by **`>= +0.0400` `all_60 M50_snd`** (`>= 0.3304`) with `oct_ctrl_3 == 0` and `12/12` safety gates, AND separable `x_hat_inferred` adds positive calibrated gain (`ece_tie <= 0.08`, strict cut-out `0.0` diff when disabled). **STOP:** Residual mismatch causes net negative `M50_snd` or `oct_ctrl_3 > 0` after `1` capped pilot -> retire forward-subtraction on raw `B3` features and pivot to Option 2A or Option 3.

### Option 3 — Close `G06` `dev` Search Cleanly & Escalate to User Before Any `blind_v6` / `G07` Move

- **Core Hypothesis:** `G06` (`S0`, `Phase 0b/0c`, `S1`, `S1R`, `S2`, `S3-0`, `S3a`; `102/102` graded predictions) has already exhaustively mapped the limits of the `B3`/`F3_SKIRT` causal architecture (`0/12` `S1`, `0/10` `S1R`, `0/11` `S2`, `0/11` `S3a` promotion passes; `59.45%` unrecovered GT notes across all 5 causal arms). Rather than extending `G06` with further charter amendments under autonomous execution, hermetically close `G06` `dev` search now with `B3` + `D15` retained and `blind_v6` permanently preserved (`0 / False / 0`) as a pristine future benchmark, and deliver an architectural decision memo to the user to authorize `G07` (Option 2A/2B, or neural/hybrid front-end exploration if desired).
- **Evidence Supporting Viability:** Zero further compute risk on `G06`; preserves `blind_v6` (`36` TB + `77` TA) completely unspent; respects `G06_CONTRACT.md`'s original three-stage (`S1 -> S2 -> S3`) boundary without charter creep.
- **Strongest Counterexample / Failure Risk:** Leaves an empirically identified, high-leverage `~35 min` harvest (Option 1: `+0.034..+0.041` detection sensitivity window + `S3-C2/R-Clust-2` clustering fix) untested, and pauses autonomous research momentum even though standing autonomous authorization (Entry 054) explicitly asks the team to continue solving the research goal without awaiting routine user approval unless genuinely blocked or changing high-level direction.
- **Charter Action / Budget:** Hermetic closure of `G06` (`DONE / NO PROMOTION — blind_v6 PRESERVED UNSPENT`); `0` compute; user escalation memo.

### 4.1 Symmetric Quantitative Decision Matrix (Options 1, 2A, 2B, 3)

| Dimension | Option 1 (`G06-S3X` Coupled Single-Shot) | Option 2A (Joint Multi-Frame Stereo-SCM) | Option 2B (P8 Analysis-by-Synthesis Pilot) | Option 3 (Close `G06` & Escalate) |
|---|---|---|---|---|
| **Primary Failure Mass Targeted** | `S3a-R2`'s `2,935` (`64.7%`) harm FPs + `S3-C2/C4` FP-hijack (`77.3%`) & `M9_05` singleton | Full `59.45%` (`5,768`) unrecovered GT wall + tracker interference (`143` lost, `1,051` `far_cl`) | `2,935` harm FPs + `59.45%` masked-note wall + P8 calibrated recovery | None (clean governance pause) |
| **Proven `dev` Headroom (`all_60 M50_snd`)** | `+0.011..+0.025` (set-intersect) / **`+0.030..+0.043`** (causal veto physics at `75-85%` rej, `90%` ret); `ORACLE_C0 = +0.0742` | Up to `G06-S0` (`94.4%` acoustic) & `S1R` (`76.2%` 4-arm frame) ceiling; unproven closed-loop | Up to `G06-S0`/`S1R` ceiling + P8 `+0.0065` validated safety; unproven full forward model | `0.0000` (retains `B3 = 0.290435`) |
| **Clustering Headroom (`4c_b3 ARI`)** | **`+0.030..+0.060`** (`S3-C2` already `+0.0632 g06_18` + `R-Clust-1/2` fixes) | High (upstream FP drop unlocks `S3-C4`'s `+0.1004` `4a_gt` regime!) | High (cleaner residual & fewer FPs unlock `S3-C4`) | `0.0000` (retains `D15 = 0.391550`) |
| **Primary Empirical Risk** | Causal vetoes on `far_cl` / `rep` notes fall `< 75%` FP rej or lose `> 30%` TPs; structural `59.45%` ceiling remains | High engineering complexity; over-smoothing fast attacks/tremolo; `2–3` study latency | Synthesis-mismatch residual ghosts (cf. `S3a-R1/R3`); high physics modeling effort | Premature pause leaving tested `S3a` synthesis unharvested |
| **Charter / Compute Scope** | `1` additive single-shot `dev` run (`~35-45 min`, `0` retries, `0` `S3Xb`) | New `G06-S4`/`G07-S1` charter; `1` `dev` pilot (`<= 60 min`) + follow-up | New `G06-S4`/`G07-S1` P8 charter; `1` `dev` pilot (`<= 60 min`) + follow-up | `0` compute; close `G06` & escalate to user |
| **`blind_v6` Impact** | `0` opens (`0 / False / 0` held; `D-E086-5` vault gate unchanged) | `0` opens (`0 / False / 0` held) | `0` opens (`0 / False / 0` held) | `0` opens (`blind_v6` preserved for `G07`) |
| **Falsifiable Gate** | Det `>= +0.0250` & `12/12` safety OR Clust `>= +0.0300` & `M9_05=1`; else hard-stop `B3` bolt-ons -> Opt 2 | Pilot `>= +0.0500` `all_60` & `12/12` safety; else stop/pivot | Pilot `>= +0.0400` `all_60` & `12/12` safety & P8 `ece<=0.08`; else stop/pivot | User authorizes `G07` architecture |

<!-- E6_PHASE2_BOUNDARY -->

## 5. Coordinator Preference & Recommended Entry 101 Decision (Phase 2 — Isolated From Director Phase 1)

1. **Recommended Path — Conditional Single-Shot Option 1 (`G06-S3X`), Strictly Capped at `1` Run (`0` Retries, `0` `S3Xb`), With Pre-Committed Automatic Hard-Stop Transition to Option 2 (`2A` or `2B`) Upon Miss:**
   - **Why Option 1 earns one strict single-shot run before jumping to Option 2:**
     - **Autopsy A** revealed a crucial asymmetry that was invisible before decomposing `S3a-R2`: pure set-intersection with `S2-RC2` caps low (`+0.011..+0.025`) only because it throws away `326` `Delta_+ C`-unique `representation` TPs, whereas **running `S2-RC2 | S3-G1 | S3-G2` acoustic overtone-veto physics directly on `S3a-R2` candidates** yields a verified **`+0.034..+0.041` `all_60` (`+0.031..+0.036` `g06_18`)** window at `75–85%` harmonic-FP rejection and `90%` harmonic-TP retention — directly clearing the Entry 100 `+0.0250` gate even with all `1,604` non-harmonic FPs untouched.
     - **Autopsy B** uncovered an unexpected, immediately actionable root cause: **`77.3%` of `S3-C4`'s `4c_b3` failure was NOT high-FP `k = 1` variance inflation — it was `w_ild = 1.0` + unconstrained `log_dur` letting `80..120 ms` FPs hijack clusters `2..3` (`43.5%` of `k >= 2` mixes)**, while `S3-C2`'s sole `M9_05` failure on `4c_b3` was a single `40 ms` tail FP `(54, 3.11..3.15 s)`! Fixing those two exact bugs (`R-Clust-1/2`) on top of `S3-C2` (`+0.0632 g06_18`, `+0.0954 4trk`, `M8_09 = 2`) has high expected decision value in the **same single `~35-45 min` CPU run**.
     - **Cleanest scientific closure of the `B3` line:** If `G06-S3X` succeeds, we harvest a genuine `+0.03..+0.04` closed-loop detection + `+0.03..+0.06` clustering champion for `blind_v6` (`F-010`, after `D-E086-5` vault sync) before launching `G07`'s architectural paradigm shift. If `G06-S3X` fails (`0` arms pass), it **conclusively closes every remaining coupled hypothesis inside the `B3` local-bolt-on family** with zero loose ends, giving unanimous empirical justification to launch **Option 2A** (Joint Multi-Frame Stereo-SCM Scene Inference) or **Option 2B** (Principle-8 Forward-Model Analysis-by-Synthesis) as the next major architectural phase.
2. **Explicit Open Question for Specialist & Director Challenge:**
   - Should we take the `~35–45 min` single-shot **Option 1 (`G06-S3X`)** harvest first (with hard-stop into Option 2 upon miss), OR does the **`59.45%` unrecovered-note wall** (`3,532/4,108` `representation` misses missed by all 5 causal arms) + `1,051` `far_cl` FPs + `143` tracker-interference losses already outweigh Option 1's expected `+0.03..+0.04` gain, making an immediate jump to **Option 2A** or **Option 2B** (or **Option 3** user escalation) higher scientific value?
   - If Option 2 is chosen (immediately at Entry 101 or after Option 1), which architectural branch — **Option 2A (Joint Multi-Frame Stereo-SCM)** vs **Option 2B (Principle-8 Forward-Model Analysis-by-Synthesis)** vs a **hybrid (joint multi-frame SCM with forward-model harmonic residual)** — best addresses the `59.45%` ceiling without recreating `S3a-R1/R3`'s peeling-mismatch ghosts?
3. **Mandatory Governance Guardrails Preserved Under Every Path:**
   - `blind_v6` (`0 / False / 0`, `topup_used = 0`) remains strictly sealed (`D-E086-5` vault sync remains a hard gate before any `F-010`).
   - `E100-G1` applies to all future protocols (binary `C-*` custody invariants strictly test custody/hygiene/immutability/coverage/baseline-parity, never experimental-arm quality controls).
   - `S3-G3` stays retired for polyphonic closed-loop use; EOF `dur >= 0.040 s` guard is mandatory in any future closed-loop tracker.
