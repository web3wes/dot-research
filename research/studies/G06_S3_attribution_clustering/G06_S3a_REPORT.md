# `G06-S3a` Empirical Results Report (`v1.0` — `dev` ONLY, Zero `blind_v6` Access)

- **Status:** `v1.0` · Single authorized CPU-only `dev` execution (`Entry 099`, `D-E099-2`; `0` code edits, `0` retries, `0` waivers)
- **Scope:** Strictly `dev` ONLY (`227` scheduled `dev` items across `G01..G06` + `4` in-memory digital-silence probes; `0` `blind_v6` queries, `0` retired blind splits touched, `0` unseen-generalization claims)
- **Sole Official Champion (Unchanged):** Frozen `B3` = `arm5_g04_s3b_b2_b1_d15` (`studies/G04_S3_integration/g04_s3_observer.py`, SHA-256 `18acc5dff05902c0078efe1f26f4da688c7478ae2b7024c557bde4119afd7683`)

---

## 1. Execution Receipt, Frozen Artifact Pins & Custody / Parity Verification

| Artifact | Exact Path | Bytes | SHA-256 |
|---|---|---:|---|
| Byte-Frozen Protocol Addendum `v1.1` | `studies/G06_S3_attribution_clustering/G06_S3a_ADDENDUM.md` | `98,766` | `2ddd41bc5eec75ce2db81c76d1943f1cbb10687899a94dc7c7876002b7cc47a7` |
| SHA-Locked Detection Arms Module | `studies/G06_S3_attribution_clustering/g06_s3a_det_arms.py` | `77,644` | `fe08e49900928fef5d62d7b56a386a03f65f318eecd9ddcde56347b4349ecfc1` |
| SHA-Locked Clustering & SC Module | `studies/G06_S3_attribution_clustering/g06_s3a_clust_sc.py` | `80,444` | `91da0f67d95937e244cf7124e82db9ba0dd8960561fa3b813919ca73cd9edcc7` |
| SHA-Locked Stage `S3a` Runner | `studies/G06_S3_attribution_clustering/eval_g06_s3a.py` | `199,752` | `d0ccc1926b96e5c107c1d975fdb674ceaf37f68801f70d5c80cea40007ebe157` |
| Primary Results JSON (`tracked`) | `studies/G06_S3_attribution_clustering/run_s3a/g06_s3a_results.json` | `290,000` | `694c5559b834b82274ef698dd518ad4b67ea5bb051a28200be3b5e974c9541e7` |
| Primary Predictions JSON (`.gitignore`d, `> 10 MiB`, Drive-queued) | `studies/G06_S3_attribution_clustering/run_s3a/g06_s3a_predictions.json` | `19,328,329` | `3f349e6651feaad437171bdc799ac6c4c2f42855e1f41da99b84b03741238b38` |
| `DIRECTOR_LOG.md` (Entry 099) | `DIRECTOR_LOG.md` | `1,976,224` | `7f48af5e714bdd836b33ed533d40ad4fb0c70257f4cc1ed3423acc0a4fb7def5` |
| `coordination/board.json` (`active = {}`) | `../../coordination/board.json` | `41,900` | `a05f88a21c9b7a3139a215a16d213e6ceb234b707e1f44425fa9fb869455312f` |

- **Run Metadata:** `schema = g06_s3a_results_v1.0`, `utc_timestamp = 2026-12-19T10:44:01Z`, `workers = 14`, `wall_s = 2076.51 s` (`Phase A det = 1447.93 s` [`209/209`], `Phase B sc = 543.81 s` [`227/227`], `Phase C clust = 27.18 s` [`71/71`]; worker wall min/max `2017.4 / 2027.9 s`, ratio `1.005x`), exit code `0`.
- **Coverage & Runtime Custody:** `n_items_scheduled = 227`, `n_items_completed = 227`, `skip_counts = {'empty_wav': 0, 'wav_too_short': 0, 'zero_energy': 0}`, `n_shas_verified = 96` (`hardcoded_anchors=69, self_and_modules=3, manifests=8, seals=16`), `sha_pre_eq_post = True`, `main_blocked = 0`, `worker_blocked = 0`, `blind_v6_queries_opened = 0`, `retired_blind_queries = 0`, `nonfinite_count = 0`, `n_principle8_arms = 0`, `causality_crosscheck.exact = True`, `c_free_gb_pre = 73.358 GB`, `c_free_gb_post = 73.809 GB`.
- **Output Directory & Repo Hygiene:** `run_s3a/` contains strictly `['g06_s3a_predictions.json', 'g06_s3a_results.json']` (`progress.json` / `.tmp` unlinked, both `cr = 0` LF UTF-8 with trailing newline); `coordination/board.json` restored byte-for-byte (`a05f88a2...`, `active = {}`); `5`-tree recursive `__pycache__ = []`.

### 1.1 Exact Cross-Study Parity Checks (`4/4 exact = True, diffs = {}`)

| Parity Check | `exact` | `diffs` | Key Anchor Values Reproduced Exactly |
|---|:---:|:---:|---|
| `s3a_0_vs_s2_0` | `True` | `{}` | `all_60 M50_snd = 0.290435` (`TP50=2524`, `Pred=7459`, `GT=9703`, `M250=0.3809`, `Fr100=0.4088`, `Off50=0.0913`); `g06_18 M50_snd = 0.2448` (`TP50=614`, `Pred=1999`); `TA10 = 0.7931`; `sweep_rest_fp = 1` |
| `s3_c0_vs_p0c_s0` | `True` | `{}` | `all_60 ARI = 0.3916` (`exact_k=22/60`, `k1_collapse=1`); `prior_42 ARI = 0.4273` (`exact_k=16/42`); `g06_18 ARI = 0.3081` (`exact_k=6/18`, `TF1=0.1960`, `tight_pan=0.0397`, `4trk=0.2237`) |
| `s2_ol0_vs_s2` | `True` | `{}` | `all_60 macro_f1 = 0.458665` (`TP=17508`, `FP=14299`, `FN=28391`); `g06_18 = 0.450879`; `G01_SC = 1/18` |
| `s2_rc2_vs_s2` | `True` | `{}` | `all_60 macro_f1 = 0.498257` (`TP=22629`, `FP=21996`, `FN=23270`); `g06_18 = 0.481376` (`TP=6449`, `FP=5774`, `FN=8208`); `G01_SC = 6/18` |

---

## 2. Track `S3a-Det` (`AXIS_REPRESENTATION` Causal Closed-Loop Front-End Arms, `209` Items)

### 2.1 Primary Cohort Summary (`all_60`, `g06_18`, `prior_42`) & Paired Statistics vs. `S3a-0`

| Arm | `all_60 M50_snd` | `dM50` vs `S3a-0` (`p1_t` / `Holm m=4`, `W/T/L`) | `all_60 TP50` (`dTP`) | `all_60 Pred` (`dPred`) | `all_60 M250_snd` | `all_60 Fr100_snd` (`p1_t`) | `all_60 Off50_snd` | `all_60 TF1_snd` | `g06_18 M50_snd` (`dM50`, `W/T/L`, `dTP`) | `prior_42 M50_snd` |
|---|---:|---|---:|---:|---:|---|---:|---:|---|---:|
| `S3a-0` | `0.2904` (`0.290435`) | `—` | `2524` | `7459` | `0.3809` | `0.4088` | `0.0913` | `0.2362` | `0.2448` (`TP=614`) | `0.3100` |
| `S3a-R1` | `0.2634` | `-0.027037` (`1.000e+00` / `1.000e+00`, `10/0/50`) | `2776` (`+252`) | `11211` (`+3752`) | `0.3673` | `0.4159` (`9.705e-02`) | `0.0826` | `0.2122` | `0.2218` (`-0.022950`, `3/0/15`, `+57`) | `0.2812` |
| `S3a-R2` | `0.2882` | `-0.002278` (`6.339e-01` / `1.000e+00`, `32/0/28`) | `3196` (`+672`) | `11880` (`+4421`) | `0.3874` | `0.4234` (`2.423e-02`) | `0.0904` | `0.2287` | `0.2467` (`+0.001894`, `11/0/7`, `+163`) | `0.3059` |
| `S3a-R3` | `0.2668` | `-0.023617` (`1.000e+00` / `1.000e+00`, `6/3/51`) | `2608` (`+84`) | `9577` (`+2118`) | `0.3548` | `0.3946` (`1.000e+00`) | `0.0832` | `0.2164` | `0.2319` (`-0.012906`, `3/1/14`, `+10`) | `0.2818` |
| `S3a-R4` | `0.2729` | `-0.017573` (`9.996e-01` / `1.000e+00`, `20/0/40`) | `2961` (`+437`) | `11541` (`+4082`) | `0.3919` | `0.4108` (`3.752e-01`) | `0.0839` | `0.2192` | `0.2277` (`-0.017056`, `4/0/14`, `+97`) | `0.2922` |

### 2.2 Breakdown by Suite (`G01..G06`), Register, Duration & `g06_18` Slices

| Slice | `S3a-0` (`M50 / M250 / TP50`) | `S3a-R1` (`M50 / M250 / TP50`) | `S3a-R2` (`M50 / M250 / TP50`) | `S3a-R3` (`M50 / M250 / TP50`) | `S3a-R4` (`M50 / M250 / TP50`) |
|---|---|---|---|---|---|
| Suite: `G01` | `0.4335 / 0.4730 / 300` | `0.3548 / 0.4114 / 306` | `0.3824 / 0.4301 / 346` | `0.4011 / 0.4373 / 301` | `0.3876 / 0.4607 / 319` |
| Suite: `G02` | `0.4682 / 0.5213 / 423` | `0.3863 / 0.4497 / 458` | `0.4378 / 0.4921 / 523` | `0.4000 / 0.4535 / 439` | `0.4403 / 0.5139 / 507` |
| Suite: `G03` | `0.3085 / 0.4002 / 528` | `0.2877 / 0.3859 / 589` | `0.2964 / 0.3795 / 663` | `0.2779 / 0.3630 / 560` | `0.2969 / 0.4133 / 637` |
| Suite: `G04` | `0.2754 / 0.3536 / 313` | `0.2704 / 0.3751 / 350` | `0.2877 / 0.3955 / 411` | `0.2527 / 0.3315 / 320` | `0.2524 / 0.3665 / 366` |
| Suite: `G05` | `0.2143 / 0.3123 / 346` | `0.2049 / 0.3288 / 402` | `0.2362 / 0.3589 / 476` | `0.2063 / 0.3059 / 364` | `0.2082 / 0.3497 / 421` |
| Suite: `G06` | `0.2448 / 0.3587 / 614` | `0.2218 / 0.3396 / 671` | `0.2467 / 0.3637 / 777` | `0.2319 / 0.3412 / 624` | `0.2277 / 0.3610 / 711` |
| Register: `high_84_108` | `0.2821 / 0.3004 / 136` | `0.1657 / 0.2087 / 150` | `0.1823 / 0.2181 / 196` | `0.1883 / 0.2150 / 166` | `0.2194 / 0.2681 / 187` |
| Register: `mid_36_71` | `0.2800 / 0.3826 / 1631` | `0.2742 / 0.3901 / 1805` | `0.3002 / 0.4138 / 2059` | `0.2744 / 0.3778 / 1656` | `0.2695 / 0.4035 / 1903` |
| Register: `mid_72_83` | `0.2884 / 0.3360 / 400` | `0.2227 / 0.3041 / 465` | `0.2679 / 0.3450 / 575` | `0.2423 / 0.2935 / 431` | `0.2836 / 0.3805 / 524` |
| Register: `sub_low` | `0.2970 / 0.3950 / 323` | `0.2993 / 0.3993 / 322` | `0.3121 / 0.4156 / 336` | `0.2960 / 0.3959 / 321` | `0.2809 / 0.3901 / 311` |
| Duration: `d100_250` | `0.3187 / 0.3784 / 574` | `0.2602 / 0.3229 / 599` | `0.2743 / 0.3277 / 695` | `0.2841 / 0.3380 / 609` | `0.2777 / 0.3604 / 672` |
| Duration: `d250_600` | `0.3189 / 0.4137 / 994` | `0.3198 / 0.4415 / 1110` | `0.3527 / 0.4650 / 1279` | `0.3132 / 0.4116 / 1014` | `0.3197 / 0.4482 / 1174` |
| Duration: `gt_600` | `0.2830 / 0.4122 / 616` | `0.3022 / 0.4540 / 706` | `0.3372 / 0.4905 / 820` | `0.2861 / 0.4185 / 632` | `0.2964 / 0.4649 / 714` |
| Duration: `le_100` | `0.1506 / 0.1695 / 306` | `0.1117 / 0.1370 / 327` | `0.1344 / 0.1557 / 372` | `0.1194 / 0.1327 / 319` | `0.1327 / 0.1574 / 365` |
| `g06_18`: `2trk` | `0.2428 / 0.3841 / 156` | `0.2309 / 0.3506 / 171` | `0.2445 / 0.3699 / 193` | `0.2376 / 0.3735 / 157` | `0.2275 / 0.3627 / 172` |
| `g06_18`: `3trk` | `0.2889 / 0.4013 / 250` | `0.2432 / 0.3631 / 253` | `0.2681 / 0.3781 / 291` | `0.2696 / 0.3759 / 250` | `0.2586 / 0.3954 / 283` |
| `g06_18`: `4trk` | `0.2026 / 0.2908 / 208` | `0.1913 / 0.3052 / 247` | `0.2274 / 0.3432 / 293` | `0.1885 / 0.2741 / 217` | `0.1971 / 0.3248 / 256` |
| `g06_18`: `crisp_rel80_F` | `0.2087 / 0.3315 / 322` | `0.1867 / 0.3155 / 341` | `0.2056 / 0.3301 / 395` | `0.1988 / 0.3199 / 325` | `0.1878 / 0.3270 / 359` |
| `g06_18`: `crisp_rel80_T` | `0.3169 / 0.4133 / 292` | `0.2921 / 0.3879 / 330` | `0.3288 / 0.4310 / 382` | `0.2981 / 0.3837 / 299` | `0.3075 / 0.4290 / 352` |
| `g06_18`: `env_C_L` | `0.2653 / 0.3465 / 211` | `0.2406 / 0.3345 / 216` | `0.2706 / 0.3620 / 262` | `0.2508 / 0.3345 / 212` | `0.2422 / 0.3505 / 235` |
| `g06_18`: `env_C_S` | `0.3169 / 0.4133 / 292` | `0.2921 / 0.3879 / 330` | `0.3288 / 0.4310 / 382` | `0.2981 / 0.3837 / 299` | `0.3075 / 0.4290 / 352` |
| `g06_18`: `env_Sl_L` | `0.1521 / 0.3164 / 111` | `0.1328 / 0.2964 / 125` | `0.1407 / 0.2981 / 133` | `0.1467 / 0.3053 / 113` | `0.1333 / 0.3034 / 124` |
| `g06_18`: `tight_pan` | `0.2669 / 0.3611 / 275` | `0.2266 / 0.3362 / 300` | `0.2620 / 0.3740 / 347` | `0.2437 / 0.3350 / 283` | `0.2619 / 0.3928 / 334` |
| `g06_18`: `wide_pan` | `0.2337 / 0.3576 / 339` | `0.2194 / 0.3414 / 371` | `0.2390 / 0.3586 / 430` | `0.2259 / 0.3442 / 341` | `0.2106 / 0.3451 / 377` |

### 2.3 Controls, Invariance, `det_diag` & Structural Checks (`16`-Clause Gate Matrix)

| Arm | `TA10` | `oct_ctrl_3` | `rest_ded / mix` | `sweep_rest` | `m7_06_tp` | `r0_06 clack / trem` | `bloom_max` | `dig_sil` | `r0_scale / lr_swap` | `nonpos / ovl / lt40` | `n_cands -> n_admit` (`calls`) | `safety_pass` | `all_pass` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|:---:|:---:|
| `S3a-0` | `0.7931` | `0` | `0 / 0` | `1` | `6` | `1 / 5` | `6` | `0` | `0.0 (True) / 0` | `0 / 0 / 0` | `0 -> 0` (`0`) | `REF` | `REF` |
| `S3a-R1` | `0.6667` | `1` | `1 / 0` | `19` | `6` | `1 / 17` | `6` | `0` | `0.0 (True) / 0` | `0 / 0 / 2` | `6995 -> 4454` (`3334`) | `False` | `False` |
| `S3a-R2` | `0.5038` | `13` | `0 / 0` | `4` | `6` | `4 / 17` | `6` | `0` | `0.0 (True) / 0` | `0 / 0 / 0` | `8963 -> 5789` (`3889`) | `False` | `False` |
| `S3a-R3` | `0.6260` | `2` | `0 / 0` | `2` | `6` | `1 / 6` | `6` | `0` | `0.0 (True) / 0` | `0 / 0 / 0` | `4787 -> 2983` (`1862`) | `False` | `False` |
| `S3a-R4` | `0.6055` | `14` | `0 / 0` | `3` | `6` | `1 / 5` | `6` | `0` | `0.0 (True) / 0` | `0 / 0 / 0` | `9226 -> 5598` (`4837`) | `False` | `False` |

- **Exact `short_lt_40ms = 2` Events on `S3a-R1` (`g06_s3a_predictions.json`):**
  1. `G04_TB::g4d_03`: `pitch_midi = 65`, `onset_s = 15.97`, `offset_s = 16.0` (`duration = 0.030 s`, end-of-clip EOF truncation at `16.00 s`).
  2. `G06_TA::M8_02`: `pitch_midi = 59`, `onset_s = 3.57`, `offset_s = 3.6` (`duration = 0.030 s`, end-of-clip EOF truncation at `3.60 s`).
  All other arms (`S3a-0`, `S3a-R2`, `S3a-R3`, `S3a-R4`) recorded `nonpos_dur = 0`, `same_pitch_overlaps = 0`, `short_lt_40ms = 0`.
- **Exact `oct_ctrl_3` Extra Events (`M6_07`, `M6_08`, `M7_08`) & `R0_03` Rest Event:**
  - `G06_TA::M6_07` (`S3a-0` `[46, 51]`): `S3a-R1` `0` extra; `S3a-R3` `0` extra; `S3a-R2` `+4` (`[74, 77]` at `0.15 s` = `+28/+31` on `46`; `[79, 82]` at `1.25 s` = `+28/+31` on `51`); `S3a-R4` `+5` (`[56, 60, 49, 61, 56]`).
  - `G06_TA::M6_08` (`S3a-0` `[45, 48, 45, 52, 48]`): `S3a-R1` `0` extra; `S3a-R3` `0` extra; `S3a-R2` `+6` (`[73, 76]` on `45`, `[76, 79]` on `48`, `[64, 80]` on `52`); `S3a-R4` `+4` (`[54, 59, 51, 43]`).
  - `G06_TA::M7_08` (`S3a-0` `[43, 47, 50]`): `S3a-R1` `+1` (`73`); `S3a-R2` `+2` (`62, 66` = `+19` on `43, 47`); `S3a-R3` `+2` (`61, 73`); `S3a-R4` `+6` (`52, 57, 45, 73, 54, 82`).
  - `G06_TA::R0_03` (`S3a-0` `[52, 59]` at `0.148 s`): `S3a-R1` added `2` events at `0.85 s` (`[64, 78]`, producing `rest_dedicated_fp = 1`).

#### Track `S3a-Det` `16`-Clause Gate Matrix (`0/4` `all_pass`)

| Clause | `S3a-R1` | `S3a-R2` | `S3a-R3` | `S3a-R4` |
|---|:---:|:---:|:---:|:---:|
| `c01_all60_m50_ge_0250` | `False` | `False` | `False` | `False` |
| `c02_all60_p1_lt_005` | `False` | `False` | `False` | `False` |
| `c03_g06_18_m50_gt_0` | `False` | `True` | `False` | `False` |
| `c04_all60_tp50_gt_0` | `True` | `True` | `True` | `True` |
| `c05_digital_silence_0` | `True` | `True` | `True` | `True` |
| `c06_rest_dedicated_0` | `False` | `True` | `True` | `True` |
| `c07_rest_mixed_dedup_0` | `True` | `True` | `True` | `True` |
| `c08_sweep_rest_le_2` | `False` | `False` | `True` | `False` |
| `c09_m7_06_tp_eq_6` | `True` | `True` | `True` | `True` |
| `c10_oct_ctrl_3_eq_0` | `False` | `False` | `False` | `False` |
| `c11_r0_06_clack_le_1` | `True` | `False` | `True` | `True` |
| `c12_r0_06_trem_le_5` | `False` | `False` | `False` | `True` |
| `c13_bloom_le_6` | `True` | `True` | `True` | `True` |
| `c14_scale_swap_inv_0` | `True` | `True` | `True` | `True` |
| `c15_struct_finite_0` | `False` | `True` | `True` | `True` |
| `c16_causality_exact` | `True` | `True` | `True` | `True` |

---

## 3. Track `S3a-Clust` (Charter `G06-Clust`, `71` Items — Dual-Regime `4c_b3` & `4a_gt`)

### 3.1 Primary `4c_b3` (Frozen `B3` Events) vs. Diagnostic `4a_gt` (Oracle GT Events)

| Arm | Regime | `all_60 ARI` (`dARI` vs `C0`, `p1_t` / `Holm`, `W/T/L`) | `all_60 TF1` | `all_60 exK` | `all_60 sw` | `k=1` col | `g06_18 ARI` (`dARI`) | `g06_18 TF1` | `g06_18 exK` | `g06_18 tight_pan` | `g06_18 4trk` | `g06_18 3trk` | `g06_18 2trk` | `prior_42 ARI` |
|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `S3-C0` | `4c_b3` | `0.3916` | `0.2362` | `22/60` | `490` | `1` | `0.3081` | `0.1960` | `6/18` | `0.0397` | `0.2237` | `0.2007` | `0.5001` | `0.4273` |
| `S3-C0` | `4a_gt` | `0.4123` | `0.7030` | `31/60` | `2608` | `0` (ora=`0`) | `0.3042` | `0.6318` | `5/18` | `0.1376` | `0.0866` | `0.2711` | `0.5548` | `0.4587` |
| `S3-C1` | `4c_b3` | `0.2775` (`-0.1140`, `9.822e-01` / `1.000e+00`, `21/6/33`) | `0.2116` | `22/60` | `490` | `7` | `0.1334` (`-0.1747`) | `0.1771` | `6/18` | `0.0449` | `0.0859` | `0.0578` | `0.2565` | `0.3393` |
| `S3-C1` | `4a_gt` | `0.4110` (`-0.0013`) | `0.7045` | `29/60` | `1785` | `5` (ora=`0`) | `0.2218` (`-0.0823`) | `0.5950` | `7/18` | `0.1739` | `0.1557` | `0.1989` | `0.3109` | `0.4921` |
| `S3-C2` | `4c_b3` | `0.4061` (`+0.0146`, `2.699e-01` / `1.000e+00`, `24/12/24`) | `0.2341` | `20/60` | `477` | `3` | `0.3713` (`+0.0632`) | `0.1956` | `6/18` | `-0.0027` | `0.3191` | `0.1941` | `0.6006` | `0.4210` |
| `S3-C2` | `4a_gt` | `0.4527` (`+0.0404`) | `0.7252` | `31/60` | `2641` | `0` (ora=`0`) | `0.3768` (`+0.0726`) | `0.6493` | `5/18` | `0.3081` | `0.1631` | `0.3577` | `0.6096` | `0.4852` |
| `S3-C3` | `4c_b3` | `0.3875` (`-0.0040`, `7.839e-01` / `1.000e+00`, `8/45/7`) | `0.2359` | `22/60` | `444` | `4` | `0.2867` (`-0.0214`) | `0.1928` | `6/18` | `-0.0037` | `0.1813` | `0.1996` | `0.4793` | `0.4307` |
| `S3-C3` | `4a_gt` | `0.4270` (`+0.0147`) | `0.7116` | `36/60` | `2634` | `0` (ora=`0`) | `0.3158` (`+0.0116`) | `0.6368` | `6/18` | `0.1536` | `0.1091` | `0.2855` | `0.5528` | `0.4746` |
| `S3-C4` | `4c_b3` | `0.2529` (`-0.1386`, `9.943e-01` / `1.000e+00`, `18/4/38`) | `0.2145` | `15/60` | `319` | `14` | `0.1266` (`-0.1816`) | `0.1798` | `8/18` | `0.0263` | `0.0327` | `0.0573` | `0.2897` | `0.3071` |
| `S3-C4` | `4a_gt` | `0.5127` (`+0.1004`) | `0.7542` | `30/60` | `2239` | `2` (ora=`0`) | `0.3966` (`+0.0925`) | `0.6730` | `7/18` | `0.3456` | `0.2293` | `0.3929` | `0.5677` | `0.5624` |

### 3.2 Clustering TA Controls (`k_hat_4c / k_hat_4a`), Invariance & `7`-Clause Gate Matrix (`0/4`)

| Arm | `M3_05` (gt=1) | `M8_09` (gt=2) | `M9_01` (gt=4) | `M9_02` (gt=4) | `M9_03` (gt=2) | `M9_04` (gt=2) | `M9_05` (gt=1) | `M9_06` (gt=1) | `M9_07` (gt=2) | `M9_08` (gt=2) | `M9_09` (gt=2) | `r0_ari / lr_ari / drift` | `all_pass` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|:---:|
| `S3-C0` | `1/1` | `1/1` | `3/3` | `1/1` | `1/1` | `1/1` | `1/1` | `1/1` | `1/1` | `1/2` | `1/1` | `1.0 / 1.0 / 0.0` | `REF` |
| `S3-C1` | `1/1` | `1/1` | `2/2` | `1/1` | `1/1` | `1/1` | `1/2` | `1/1` | `1/1` | `1/2` | `1/1` | `1.0 / 1.0 / 0.0` | `False` |
| `S3-C2` | `1/1` | `2/1` | `2/3` | `1/1` | `1/1` | `1/1` | `2/1` | `1/1` | `1/1` | `1/2` | `1/1` | `1.0 / 1.0 / 0.0` | `False` |
| `S3-C3` | `1/1` | `1/1` | `2/3` | `1/1` | `1/1` | `1/1` | `1/1` | `1/1` | `1/1` | `1/2` | `1/1` | `1.0 / 1.0 / 0.0` | `False` |
| `S3-C4` | `1/1` | `1/1` | `2/2` | `1/1` | `1/1` | `1/1` | `2/2` | `1/1` | `1/1` | `1/2` | `1/1` | `1.0 / 1.0 / 0.0` | `False` |

| Clause | `S3-C1` | `S3-C2` | `S3-C3` | `S3-C4` |
|---|:---:|:---:|:---:|:---:|
| `c1_zero_event_drift` | `True` | `True` | `True` | `True` |
| `c2_all60_ari_ge_050_p1` | `False` | `False` | `False` | `False` |
| `c3_all60_track_f1_gt_0` | `False` | `False` | `False` | `False` |
| `c4_g18_ari_and_exact_k` | `False` | `False` | `False` | `False` |
| `c5_protected_1trk_both` | `False` | `False` | `True` | `False` |
| `c6_oracle_k_collapses_0` | `True` | `True` | `True` | `True` |
| `c7_invariance_finite` | `True` | `True` | `True` | `True` |

- **Exact `4c_b3` `k_hat == 1` Collapses (`all_60`):**
  - `S3-C0` (`1`): `['G03_TB::g3d_11']`
  - `S3-C1` (`7`): `['G03_TB::g3d_06', 'G03_TB::g3d_11', 'G04_TB::g4d_03', 'G05_TB::g5d_02', 'G05_TB::g5d_09', 'G06_TB::g6d_06', 'G06_TB::g6d_18']`
  - `S3-C2` (`3`): `['G03_TB::g3d_11', 'G05_TB::g5d_10', 'G06_TB::g6d_17']`
  - `S3-C3` (`4`): `['G03_TB::g3d_11', 'G04_TB::g4d_07', 'G05_TB::g5d_10', 'G06_TB::g6d_07']`
  - `S3-C4` (`14`): `['G01_TB::gt_02', 'G04_TB::g4d_02', 'G04_TB::g4d_03', 'G04_TB::g4d_04', 'G04_TB::g4d_07', 'G04_TB::g4d_08', 'G05_TB::g5d_02', 'G05_TB::g5d_03', 'G05_TB::g5d_04', 'G05_TB::g5d_06', 'G05_TB::g5d_09', 'G06_TB::g6d_05', 'G06_TB::g6d_09', 'G06_TB::g6d_18']`

---

## 4. Track `S3a-SC` (Bounded `G01_SC` Open-Loop Frontier, `227` Items)

### 4.1 Primary Metrics, Paired Comparisons (`vs S2-OL0` & `vs S2-RC2`), Controls & `7`-Clause Gate Matrix (`0/3`)

| Arm | `all_60 F1` (`6dp`) | `dF1` vs `OL0` (`p1_t` / `Holm`, `W/T/L`) | `dF1` vs `RC2` (`p1_t` / `Holm`, `W/T/L`) | `all_60 TP / FP` | `g06_18 F1` (`6dp`) | `prior_42 F1` | `G01_SC` (`bad_prefixes`) | `oct3 / bl / sil` | `r0 / lr` | `all_pass` |
|---|---:|---|---|---:|---:|---:|---|---:|---|:---:|
| `S2-OL0` | `0.458665` | `—` | `—` | `17508 / 14299` | `0.450879` | `0.462002` | `1/18` (`A1_05`) | `0 / 6 / 0` | `2.50e-16 / 0` | `REF` |
| `S2-RC2` | `0.498257` | `+0.039592` (`8.779e-09`, `47/0/13`) | `REF` | `22629 / 21996` | `0.481376` | `0.505492` | `6/18` (`A1_05,A21a_03,A5_16,A5_17,A6a_11,A6a_12`) | `0 / 6 / 0` | `2.50e-16 / 0` | `REF` |
| `S3-G1` | `0.499660` | `+0.040995` (`1.231e-09` / `3.693e-09`, `49/0/11`) | `+0.001403` (`8.533e-03` / `2.560e-02`, `36/10/14`) | `22502 / 21473` | `0.483226` | `0.506703` | `5/18` (`A1_05,A5_16,A5_17,A6a_11,A6a_12`) | `0 / 6 / 0` | `2.50e-16 / 0` | `False` |
| `S3-G2` | `0.497967` | `+0.039302` (`9.559e-09` / `1.489e-08`, `49/0/11`) | `-0.000290` (`8.114e-01` / `1.000e+00`, `20/14/26`) | `22568 / 21858` | `0.481849` | `0.504875` | `5/18` (`A1_05,A21a_03,A5_17,A6a_11,A6a_12`) | `0 / 6 / 0` | `2.50e-16 / 0` | `False` |
| `S3-G3` | `0.497639` | `+0.038974` (`7.446e-09` / `1.489e-08`, `48/0/12`) | `-0.000619` (`9.907e-01` / `1.000e+00`, `16/23/21`) | `22542 / 21909` | `0.481033` | `0.504755` | `5/18` (`A1_05,A21a_03,A5_16,A5_17,A6a_11`) | `0 / 6 / 0` | `2.50e-16 / 0` | `False` |

### 4.2 Register Breakdown, Per-Offset `S3-G1`, `S3-G3 mid_36_71` & Logical-`OR` Counterfactuals

| Register (`all_60`) | `S2-OL0` (`F1 / TP / FP`) | `S2-RC2` (`F1 / TP / FP`) | `S3-G1` (`F1 / TP / FP`) | `S3-G2` (`F1 / TP / FP`) | `S3-G3` (`F1 / TP / FP`) |
|---|---|---|---|---|---|
| `sub_low` | `0.4488 / 2127 / 3726` | `0.4524 / 2173 / 3860` | `0.4524 / 2173 / 3860` | `0.4524 / 2172 / 3860` | `0.4524 / 2173 / 3860` |
| `mid_36_71` | `0.4681 / 13672 / 8536` | `0.5287 / 17325 / 10796` | `0.5277 / 17229 / 10706` | `0.5279 / 17269 / 10729` | `0.5279 / 17260 / 10772` |
| `mid_72_83` | `0.3046 / 1384 / 1315` | `0.3430 / 2516 / 4229` | `0.3482 / 2489 / 4009` | `0.3445 / 2514 / 4177` | `0.3418 / 2495 / 4186` |
| `high_84_108` | `0.1710 / 325 / 722` | `0.1562 / 615 / 2944` | `0.1606 / 611 / 2731` | `0.1566 / 613 / 2925` | `0.1563 / 614 / 2924` |

- **`S3-G1` Per-Offset Impact (`S3-G1 - S2-RC2`):**
  - `off = 34`: `all_60` `tp_delta = -62`, `fp_delta = -202`; `mid_72_83` `tp_delta = -7`, `fp_delta = -72`; `high_84_108` `tp_delta = -2`, `fp_delta = -85`.
  - `off = 36`: `all_60` `tp_delta = -21`, `fp_delta = -145`; `mid_72_83` `tp_delta = -7`, `fp_delta = -64`; `high_84_108` `tp_delta = +0`, `fp_delta = -60`.
  - `off = 38`: `all_60` `tp_delta = -44`, `fp_delta = -209`; `mid_72_83` `tp_delta = -13`, `fp_delta = -102`; `high_84_108` `tp_delta = -2`, `fp_delta = -83`.
- **`S3-G3` `mid_36_71` Impact (`S3-G3 - S2-RC2`):** `tp_delta = -65` (`tp_loss = 65`), `fp_delta = -24` (`fp_red = 24`), net `fp_red - tp_loss = -41`.
- **Non-Promoted Logical-`OR` Counterfactuals (`track_sc_diagnostics.sc_combo_counterfactuals`):**
  - `rc2_or_g1_g2_g3`: `all_60_macro_f1 = 0.498640` (`4dp = 0.4986`), `g06_18_macro_f1 = 0.4832`, `TP = 22358`, `FP = 21270`, **`G01_SC = 3/18`**, `bad_prefixes = ['A1_05', 'A5_17', 'A6a_11']`.
  - `rc2_or_rc3_or_g1_g2_g3`: `all_60_macro_f1 = 0.498200` (`4dp = 0.4982`), `g06_18_macro_f1 = 0.4836`, `TP = 22245`, `FP = 20993`, **`G01_SC = 1/18`**, `bad_prefixes = ['A1_05']`.
- **`G01_SC` Per-Item Escape Trace (`track_sc_diagnostics.g01_sc_escape_trace`):**
  - `A21a_03` (`k=79, lo_k=45, off=34`): vetoed strictly by `S3-G1` (`s3_g1_offs=[34]`).
  - `A5_16` (`k=60, lo_k=48, off=12, roe=-0.2474, d_ild_matched=0.0695, ds_matched=0.8902`): vetoed strictly by `S3-G2`.
  - `A6a_12` (`k=71, lo_k=59/52, n_qual=2, r_multi=0.3017`): vetoed strictly by `S3-G3`.
  - `A5_17` (`k=92, lo_k=52, off=40`) & `A6a_11` (`k=94, lo_k=52, off=42`): unvetoed by `S3-G1..G3`, both vetoed by `S2-RC3` -> leaving strictly inherited `A1_05` (`1/18`) under `rc2_or_rc3_or_g1_g2_g3`.
- **`e91_g7_sub_a0_diag`:** Identical across `S2-RC2`, `S3-G1`, `S3-G2`, `S3-G3` (`bypass_off`: `m9_11_sub_a0_tp = 2, rec = 1.0`, `all_60_sub_a0_shadow_hits = 130, unmatched_fp = 166`; `bypass_on`: `130 / 167`).

| Clause | `S3-G1` | `S3-G2` | `S3-G3` |
|---|:---:|:---:|:---:|
| `c1_all60_lift_and_floor` | `True` | `True` | `True` |
| `c2_all60_p1_lt_005` | `True` | `True` | `True` |
| `c3_g06_18_gt_ol0` | `True` | `True` | `True` |
| `c4_g01_sc_le_1` | `False` | `False` | `False` |
| `c5_oct_ctrl_3_eq_0` | `True` | `True` | `True` |
| `c6_bloom_le_6` | `True` | `True` | `True` |
| `c7_safety_invariance` | `True` | `True` | `True` |

---

<!-- E6_PHASE2_BOUNDARY -->

## 5. Phase 2 — Coordinator Synthesis, Stopping Rule & Mechanistic Findings (Strictly Post-Boundary)

### 5.1 Pre-Registered `§6.3` Stopping Rule Evaluation (`0/11` `all_pass` -> `STOP G06-S3`)

- **Track `S3a-Det` (`0/4` `all_pass`, `0/4` `safety_pass`, max `all_60 M50_snd` = `S3a-R2` `-0.002278 < +0.0120`):** `§6.3` triggers **STOP `S3a-Det`** — retain frozen `B3` (`18acc5df...`); do NOT run `S3b` on detection.
- **Track `S3a-Clust` (`0/4` `all_pass`, max `4c_b3 all_60 ARI_snd` lift = `S3-C2` `+0.014558 < +0.0300`, and `S3-C2` split `M9_05` to `k_hat = 2` on `4c_b3`):** `§6.3` triggers **STOP `S3a-Clust`** — retain frozen `D15` (`cc7f49fa...`); do NOT run `S3b` on clustering.
- **Track `S3a-SC` (`0/3` `all_pass`, each arm cleared `6/7` clauses failing solely `G01_SC = 5/18 > 1`):** Single-shot open-loop frontier check per `§6.3`; no `S3b` tuning loop on `G01_SC`.
- **Combined Stage Recommendation:** **HERMETICALLY CLOSE `G06-S3` (`STOP / 0-OF-11 PASS [keep B3 & D15]`, ZERO `S3b`, ZERO `S3c`, ZERO waivers, ZERO retries).**

### 5.2 Three Cross-Track Scientific Discoveries (Connecting Tracks A, B & C)

1. **Discovery 1 (`S3a-Det` — Positive Innovation Covariance `S3a-R2` Recovers the Exact `S3-0` Target Regime, Blocked Strictly by Ungated Upper-Overtone FPs):**
   - `S3a-R2` (`Delta_+ C` positive innovation covariance) recovered **`+672` brand-new `TP50` notes (`2,524 -> 3,196`, `+26.6%`)**, lifted `all_60 Fr100_snd` by `+0.0145` (`p1_t = 0.0242`, `38/0/22`), lifted `all_60 M250_snd` (`0.3809 -> 0.3874`), and **beat `S3a-0` across the entire `S3-0` representation-failure target regime**: `mid_36_71` (`0.2800 -> 0.3002`, `+0.0202`, `+428 TP50`), `sub_low` (`0.2970 -> 0.3121`, `+0.0151`), `d250_600` (`0.3189 -> 0.3527`, `+0.0338`, `+285 TP50`), `gt_600` (`0.2830 -> 0.3372`, `+0.0542`, `+204 TP50`), `4trk` (`0.2026 -> 0.2274`, `+0.0248`, `+40.9% TP50`), and all three harder multi-VST suites (`G04 +0.0123`, `G05 +0.0219`, `G06 +0.0019`).
   - Why pooled `all_60 M50_snd` still netted `-0.0023` (`W/T/L = 32/0/28`): `S3a-R2` admitted `+4,421` extra predictions (`3,749` FPs), concentrated heavily in `high_84_108` (`0.2821 -> 0.1823`, `-0.0998`) and `oct_ctrl_3` (`13` FPs — specifically `h = 3, 5, 6` upper overtones `+19, +28, +31` on bright attacks in `M6_07`, `M6_08`, `M7_08`) because `S3a-R2` carried zero upper-overtone veto.
   - Similarly, `S3a-R4` (causal `120 ms` multi-harmonic swell) recovered `+437 TP50` (`+17.3%`) and achieved the highest `all_60 M250_snd` (`0.3919`, `+0.0110`; `gt_600` `M250` `+0.0527` vs `M50` `+0.0134`, `r4_lag_gap = +0.0393`) while keeping `r0_06 clack = 1` and `trem = 5`, but also lacked overtone/false-alarm filtering (`+4,082` pred, `oct_ctrl_3 = 14`).
   - `S3a-R1` (`-0.0270`, `sweep = 19`, `short_lt_40ms = 2` EOF truncations) and `S3a-R3` (`-0.0236`, `Fr100 -0.0142`) underperformed `S3a-R2` across both `all_60` and `g06_18`.
2. **Discovery 2 (`S3a-Clust` — Sharp `4a_gt` Breakthrough vs. `4c_b3` Upstream-FP Pollution Inversion):**
   - On clean `4a_gt` notes, **`S3-C4` (`C1 + C2 + C3`) delivered a massive `+0.1004` `all_60 ARI_snd` breakthrough (`0.4123 -> 0.5127`, `TF1 0.7030 -> 0.7542`, `0` `oracle_k_collapses`)** — lifting `g06_18` by `+0.0924` (`0.3042 -> 0.3966`), **`tight_pan` by `+0.2080` (`0.1376 -> 0.3456`)**, **`4trk` by `+0.1427` (`0.0866 -> 0.2293`, `exact_k 0 -> 3/6`)**, and `env_Sl_L` by `+0.1045` (`0.1803 -> 0.2848`).
   - Yet on noisy `4c_b3` detections (where `~66%` of emitted events are FPs), `S3-C1` and `S3-C4` collapsed (`-0.1140` / `-0.1386` `all_60 ARI`, `7` and `14` `k=1` collapses) because unit-weighted pooled empirical-Bayes variance across `B3`'s noisy FP cloud inflates variance and causes BIC to collapse clusters to `k = 1`, while `S3-C4` also split `M9_05` (`k_hat = 2`).
   - In sharp contrast, **`S3-C2` (Wiener-unmixed stereo features inside frozen `D15`)** was the ONLY arm positive on BOTH `4a_gt` (`all_60 +0.0404`, `g06_18 +0.0726`, `tight_pan +0.1705`) and `4c_b3` (`all_60 +0.0146`, `g06_18 +0.0632`, `4trk +0.0954`, `2trk +0.1005`, `g06_18 idsw 110 -> 79`, plus the ONLY arm splitting `M8_09` `k_hat = 2` on `4c_b3`), failing promotion mainly on `M9_05` (`k_hat = 2` on `4c_b3`, `k_hat = 1` on `4a_gt`) and `all_60` magnitude (`+0.0146`).
3. **Discovery 3 (`S3a-SC` — Exact Physical Decomposition of `G01_SC` Down to `1/18` at `0.4982` Open-Loop F1):**
   - Each single-factor physics gate eliminated its exact predicted mechanism (`S3-G1` -> `A21a_03`, `S3-G2` -> `A5_16`, `S3-G3` -> `A6a_12`), each reducing `G01_SC` `6 -> 5/18`.
   - **`S3-G1` (`off in {34, 36, 38}`)** set a **new all-time open-loop `all_60 macro_f1` record of `0.499660`** (`+0.040995` vs `S2-OL0`, `+0.001403` vs `S2-RC2`, Holm-significant `p1_holm_m3 = 0.0256`, `g06_18 +0.001851` `p1_holm_m3 = 0.0333`, cutting `523` FPs at `127` TP cost, with only `4` `high_84_108` TP losses across all `3` offsets).
   - **`S3-G3` (`mid_36_71` tradeoff):** Confirmed the musician's power-fifth/octave chord-tone concern (`fp_red = 24 < tp_loss = 65`, net `-41` in `mid_36_71`).
   - **First-ever `G01_SC <= 1/18` at `~0.498` open-loop F1:** The diagnostic logical-`OR` union `rc2_or_rc3_or_g1_g2_g3` reached **`G01_SC = 1/18`** (`bad_prefixes = ['A1_05']` only — matching `S2-OL0`!) at **`all_60_macro_f1 = 0.498200`** (`+0.039535` vs `S2-OL0`) and **`g06_18_macro_f1 = 0.4836`** (`+0.0327` vs `S2-OL0`, beating `S2-RC2`'s `0.4814`) — demonstrating that coupling open-loop multi-mechanism overtone vetoes (`S2-RC2 | S3-G1 | S3-G2`) onto `S3a-R2`'s `Delta_+ C` closed-loop innovation admission is the clearest next-stage hypothesis (strictly parked for Entry 100 Director ruling).

### 5.3 Coordinator Provisional `17/17` Prediction Grades (Subsets Strictly Separate; Official Grades Reserved for Entry 100 Director & Custodian)

- **Scientific Subset (`15/15`, Provisional Coordinator Tally):** **`2 HIT · 2 PARTIAL · 11 FALSIFIED`** (`13.3% / 13.3% / 73.3%`)
- **Binary Custody Subset (`2/2`, Provisional Coordinator Tally — Strictly Separate, Official Live Grading Reserved for Custodian):** **`1 PROVISIONAL HIT · 0 PARTIAL · 1 PROVISIONAL FALSIFIED`** (`C-G06S3a-P1 = PROVISIONAL HIT`; `C-G06S3a-P2 = PROVISIONAL FALSIFIED` strictly zero-waiver on `track_det_controls['S3a-R1'].short_lt_40ms == 2 != 0`, while all leaks, non-finite, parity, coverage, `__pycache__`, and disk checks are `100%` clean).

| Prediction ID | Subset | Author | Observed Exact Values (`run_s3a/g06_s3a_results.json`) | Provisional Grade |
|---|---|---|---|---|
| `A-G06S3a-P1` | `scientific` | `acoustician` | `n_pass=0`, `clean_arms=[]`, `max_clean_lift=-999.0 <= 0`, `r4_lag_gap=+0.039300` | `FALSIFIED` |
| `A-G06S3a-P2` | `scientific` | `acoustician` | `n_clust_pass=0`, `best_d_ari=+0.014558 < 0.0300`, `c4_d_ari=-0.138645`, `c4_exact_k=15` | `FALSIFIED` |
| `A-G06S3a-P3` | `scientific` | `acoustician` | `n_sc_pass=0`, `u_g01_sc=3 <= 3`, `u_f1=0.4986 >= 0.4930`, `g3_net_mid=-41`, `g1_hi_delta=+0.0044` | `PARTIAL` |
| `P-G06S3a-P1` | `scientific` | `perceiver` | `best_safe_m50=-1.0 < 0` (`0/4` `safety_pass`); `c1=False`, `c2=True (-0.002278 > -0.017573)`, `c3=True (+0.0110 > -0.017573)` | `FALSIFIED` |
| `P-G06S3a-P2` | `scientific` | `perceiver` | `ari_c4=0.2529 <= ari_c0=0.3916`, `prot_ok=False` (`M9_05=2`), `ok_col=0`, `ek_c4=15`, `ari_4a_c4=0.5127` | `FALSIFIED` |
| `P-G06S3a-P3` | `scientific` | `perceiver` | `fp=5/5/5 <= 5` (`c1=True`), `u_fp=1 <= 2 & u_f1=0.4982 >= 0.4950` (`c2=True`), `f1_g2=0.4980 > f1_g3=0.4976` (`c3=True`) | `HIT` |
| `M-G06S3a-P1` | `scientific` | `mathematician` | `best_clean_r123=-1.0 < 0.0020` (`0/3` `safety_invariance_all_pass`); `best_r123=-0.0022 > d50_r4=-0.0175`, `d250_r4=+0.0110` | `FALSIFIED` |
| `M-G06S3a-P2` | `scientific` | `mathematician` | `ari4c(C4)=0.2529 <= ari4c(C0)=0.3916` (`c4-c0_4c=-0.1386`, `c4-c0_4a=+0.1004`, `best_ari_lift=+0.0146`, `ok_1trk(C4)=False`) | `FALSIFIED` |
| `M-G06S3a-P3` | `scientific` | `mathematician` | `max(sc)=5 <= 5`, `u_fp=1 <= 2`, `u_f1=0.4982 >= 0.4950`, `f1_g1=0.4997 > f1_g3=0.4976`, `min(G1,G2)=0.4980 >= 0.4953` | `HIT` |
| `Mu-G06S3a-P1` | `scientific` | `musician` | `best_on=S3a-R2`, `d_m50_on=-0.0022 <= 0` (`d_tp_on=+672`, `d_g18_on=+0.0019`, `d_m50_r4=-0.0175`, `d_m250_r4=+0.0110`) | `FALSIFIED` |
| `Mu-G06S3a-P2` | `scientific` | `musician` | `d_ari_c4=-0.1386 <= 0`, `d_ari_c1=-0.1140 <= -0.01`, `ek_c4=15 < 22`, `prot_ok=False` (`d_ari_4a_c4=+0.1004`) | `FALSIFIED` |
| `Mu-G06S3a-P3` | `scientific` | `musician` | `sc=5/5/5`, `u_sc=1`, `u_f1=0.4982`, `f6_g1=0.499660`, BUT `g3_mid` `tp_loss=65 > fp_red+20=44` (trips falsifier #4) | `FALSIFIED` |
| `D-G06S3a-P1` | `scientific` | `director` | `safe_arms=[]` (`len(safe_arms) == 0`) | `FALSIFIED` |
| `D-G06S3a-P2` | `scientific` | `director` | `ok_c=['S3-C3']`, `best_ok_d=-0.004050 < 0.0150`, `d_ari(C4)=-0.1386 <= 0`, `tp_ari(C4)=0.0263` | `FALSIFIED` |
| `D-G06S3a-P3` | `scientific` | `director` | `min_single_sc=5 >= 2`, `or_sc=3` (neither `<= 2` nor `>= 4`), `or_f1=0.4986 >= 0.4943`, `g1_hi_tploss=4 <= 15` | `PARTIAL` |
| `C-G06S3a-P1` | `custody` | `custodian` | `blocked=0/0`, `blind_v6=0`, `retired=0`, `sha_pre_eq_post=True`, `96/96` SHAs (`69+3+8+16=96`), `board.json` `a05f88a2...`, `run_s3a/` `2` JSONs | `PROVISIONAL HIT` |
| `C-G06S3a-P2` | `custody` | `custodian` | All leak/schema/coverage/parity/nonfinite/pycache/disk checks clean; **`track_det_controls['S3a-R1'].short_lt_40ms == 2 != 0`** (`g4d_03`, `M8_02` EOF truncations) | `PROVISIONAL FALSIFIED` |

- **Non-Generalization Boundary (`D-E099-5`):** All findings above are strictly `dev`-only; zero unseen-instrument, full-song, or `blind_v6` claims follow. Frozen `B3` (`18acc5df...`) remains sole official champion; `blind_v6` remains sealed at `0 / False / 0` (`topup_used = 0`); `D-E086-5` encrypted vault backup remains `DEFERRED` (hard gate strictly prior to any future `blind_v6` `F-010`).
