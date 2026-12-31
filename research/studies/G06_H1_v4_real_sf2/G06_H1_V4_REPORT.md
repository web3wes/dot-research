# G06-H1-v4.0 Path B Disjoint Real-Instrument Single-Factor Evaluation Report

## 1. Executive Verdict & Protocol Section 6 Classification

- **Official `Protocol §6` Branch Outcome:** **Branch 4 — `NULL / REGRESSION vs v2` (Material Regression Override Triggered on Reverb-Tail Rest Controls).**
- **Exact Reason:** `H1_V4_MERGED` statistically tied `H1_V2_MONLY_REF` on headline `all_60 M50` (`0.5112` vs `0.5105`, `mean_diff = +0.000653`, `29W-0T-31L`, `p1_t = 0.4678`), significantly beat `H1_V31_MERGED_REF` (`0.5112` vs `0.4901`, `+0.0211`, `p1_t = 0.0362`), recovered `+0.0808` `ARI` (`0.5713 -> 0.6521`, `p1_t = 0.0014`) and `+3.59 pts` pooled precision (`52.25% -> 55.84%`, `-892` FPs vs `v2`, `-1,654` FPs vs `v3.1`), lifted `ExactK` from `0/60 -> 22/60` (`oversplit 2.01x -> 1.24x`), and lifted `pure_acoustic_sampled` mixes (`n = 9`) by `+0.0205 M50` (`0.6979 -> 0.7184`, `6W-3L`). However, it triggered the hard `Protocol §6` Material Regression Override on **reverb-tail rest controls** (`sweep_rest_fp = 141` vs `<= 1`; `rest_dedicated_fp = 14`, `rest_mixed_dedup_fp = 21`, `rest_total_raw_fp = 39` vs `0`) and dropped `all_60 Off50` by `-0.0340` (`0.2889 -> 0.2549`, `p1_t = 0.9953`) and recall by `-3.72 pts` (`52.50% -> 48.78%`, `TP 5,094 -> 4,733 / 9,703`).
- **Standing Custody & Champion Holds (`D-E110-3`):**
  - `B3` (`18acc5df...`) / `D15` (`cc7f49fa...`) remain the **sole official champion/baseline**.
  - `H1 v2` measured-only (`51.05% M50`, `28.89% Off50`, `65.74% ARI`, `0` `swFP`, `0` `rest` FP) remains the **`G06 dev`-leading candidate**.
  - `blind_v6` remains **strictly sealed (`0 / False / 0`, `topup_used = 0`)**.
  - `D-E086-5` encrypted Drive vault remains `DEFERRED` (hard gate before any future `blind_v6` opening).
  - `h1_v4_best.pt` (`19,243,388 B`, SHA-256 `050de05fb0e7f3b083be912f96d0546b3dc0ae532be9c5eac5bd842fcc269fc0`, gitignored) is recorded for the `D-E087-1` Drive backup queue.

## 2. Execution & Custody Receipts (Single-Shot CPU-Only `--workers 4`, Entry 110 Authorized)

- **Authorized Run Command:** `CUDA_VISIBLE_DEVICES=-1 PYTHONDONTWRITEBYTECODE=1 python -u -I -B studies/G06_H1_v4_real_sf2/eval_g06_h1_v4.py --run-dev --workers 4 --out-dir studies/G06_H1_v4_real_sf2/run_h1_v4`
- **Frozen Pre-Run Commit (`D-E110-1`, `0` post-ratification edits):** `r71-branch-g commit e5a8d8e6152831bbc984648b4c8d54aa7b0f4cc3`
- **Wall Time & Integrity:** `wall_s = 463.10 s`, `wall_inference_s = 445.52 s`, `workers = 4`, `n_shas_verified = 120`, `sha_pre_eq_post = True`, `max_clust_note_drift = 0.0`, `p8_total_inferred_tb_notes = 0`.
- **Custody & Guard Receipts:** `blind_v6_queries_opened = 0`, `retired_blind_queries = 0`, `audit_blocked_main = 0`, `audit_blocked_workers = 0`, `2/2` public `blind_v6` seals intact (`63acf27f...`, `b2075a28...`), `10`-tree `__pycache__ = []`, `coordination/board.json` verified verbatim SHA-256 `a05f88a21c9b7a3139a215a16d213e6ceb234b707e1f44425fa9fb869455312f` (matching all `25` prior `DIRECTOR_LOG.md` receipts; Entry 110 L9440 had a one-time prose slip on the tail after `a05f88a2`).
- **Output Receipts:**
  - `run_h1_v4/g06_h1_v4_results.json`: `277,452 B`, SHA-256 `d9ee36ffc1fab2e54b08a0e75aa9e28c684a872a4c0856b81d01dfb6627b2450`
  - `run_h1_v4/g06_h1_v4_predictions.json`: `5,255,400 B`, SHA-256 `a66d97bba38f612bdb06a91bba49de1d3f2026ee6c1a644c7f70c80982884d90`
  - `h1_v4_best.pt` (`step 2200`, gitignored): `19,243,388 B`, SHA-256 `050de05fb0e7f3b083be912f96d0546b3dc0ae532be9c5eac5bd842fcc269fc0`

## 3. Detection & Clustering Results vs All 3 Frozen References (`all_60` & `g06_18`)

### 3.1 Headline Detection Overview (`all_60` = `9,703` Sounding GT Notes; `g06_18` = `18` Hardest Mixes)

| Arm | `all_60 M50` | `all_60 M250` | `all_60 Off50` | `all_60 Fr100` | `TP50 / 9,703` | `Pred` | `Prec` | `Rec` | `g06_18 M50` | `g06_18 Off50` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `B3_REF` (Champion) | `0.2904` | `0.3809` | `0.0913` | `0.4088` | `2,524` | `7,459` | `33.84%` | `26.01%` | `0.2448` | `0.0560` |
| `H1_V2_MONLY_REF` (Dev Lead) | `0.5105` | `0.6072` | `0.2889` | `0.6309` | `5,094` | `9,749` | `52.25%` | `52.50%` | `0.4310` | `0.2139` |
| `H1_V31_MERGED_REF` | `0.4901` | `0.5721` | `0.2366` | `0.5719` | `5,036` | `10,458` | `48.15%` | `51.90%` | `0.4140` | `0.1738` |
| **`H1_V4_MERGED` (Path B)** | **`0.5112`** | **`0.5910`** | **`0.2549`** | **`0.6189`** | **`4,733`** | **`8,476`** | **`55.84%`** | **`48.78%`** | **`0.4098`** | **`0.1815`** |

### 3.2 Paired Detection Contrasts (`H1_V4_MERGED` vs All 3 Frozen References)

| Contrast | Slice | `d_M50` (`W-T-L`, `p1_t`) | `d_Off50` (`W-T-L`, `p1_t`) | `d_Fr100` (`W-T-L`, `p1_t`) |
|---|---|---|---|---|
| `H1_V4_MERGED vs B3_REF` | `all_60` | `+0.2207` (`58-0-2`, `p=0.000000`) | `+0.1635` (`57-0-3`, `p=0.000000`) | `+0.2100` (`59-0-1`, `p=0.000000`) |
| `H1_V4_MERGED vs B3_REF` | `g06_18` | `+0.1650` (`16-0-2`, `p=0.000004`) | `+0.1255` (`16-0-2`, `p=0.000217`) | `+0.1764` (`17-0-1`, `p=0.000002`) |
| `H1_V4_MERGED vs H1_V2_MONLY_REF` | `all_60` | `+0.0007` (`29-0-31`, `p=0.467819`) | `-0.0340` (`25-0-35`, `p=0.995320`) | `-0.0121` (`27-0-33`, `p=0.928708`) |
| `H1_V4_MERGED vs H1_V2_MONLY_REF` | `g06_18` | `-0.0212` (`6-0-12`, `p=0.971701`) | `-0.0324` (`8-0-10`, `p=0.984107`) | `-0.0263` (`6-0-12`, `p=0.984919`) |
| `H1_V4_MERGED vs H1_V31_MERGED_REF` | `all_60` | `+0.0211` (`36-0-24`, `p=0.036224`) | `+0.0183` (`36-0-24`, `p=0.055813`) | `+0.0470` (`40-0-20`, `p=0.000267`) |
| `H1_V4_MERGED vs H1_V31_MERGED_REF` | `g06_18` | `-0.0042` (`9-0-9`, `p=0.596117`) | `+0.0077` (`9-0-9`, `p=0.309790`) | `+0.0302` (`12-0-6`, `p=0.116273`) |

### 3.3 Track Clustering, `E105-R2` `K`-Estimation & Paired Clustering (`all_60`)

| Arm | `ARI` | `TrkF1` | `ExactK` | `Under / Over` | `mean k_hat / k_gt` | `oversplit` | `abs_k_err` | `tight_pan ARI` | `4trk ARI` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `B3_REF` | `0.3916` | `0.2362` | `22/60` | `28 / 10` | `2.48 / 2.90` | `0.8563x` | `0.7833` | `0.0397` | `0.2237` |
| `H1_V2_MONLY_REF` | `0.6574` | `0.4513` | `0/60` | `0 / 60` | `5.93 / 2.90` | `2.0460x` | `3.0333` | `0.5746` | `0.5655` |
| `H1_V31_MERGED_REF` | `0.5713` | `0.4117` | `24/60` | `4 / 32` | `3.68 / 2.90` | `1.2701x` | `0.9167` | `0.3291` | `0.5167` |
| **`H1_V4_MERGED`** | **`0.6521`** | **`0.4495`** | **`22/60`** | **`5 / 33`** | **`3.60 / 2.90`** | **`1.2414x`** | **`0.9000`** | **`0.4998`** | **`0.5668`** |
| `H1_V4_RAW` (`0.0` note drift) | `0.6364` | `0.4430` | `0/60` | `0 / 60` | `5.82 / 2.90` | `2.0057x` | `2.9167` | `0.4928` | `0.5484` |
| `H1_V4_S3XC2` (`0.0` note drift) | `0.4162` | `0.3975` | `31/60` | `22 / 7` | `2.53 / 2.90` | `0.8736x` | `0.6333` | `0.1038` | `0.2158` |
| `H1_V4_D15` (`0.0` note drift) | `0.4328` | `0.4007` | `27/60` | `23 / 10` | `2.60 / 2.90` | `0.8966x` | `0.6667` | `0.1833` | `0.2599` |

- **Paired `E105-R2` Clustering (`all_60`):**
  - `H1_V4_MERGED vs H1_V4_RAW`: `d_ARI = +0.0157` (`28W-25T-7L`, `p1_t = 0.000531`), `d_TrkF1 = +0.0065` (`28-32-0`, `p=0.0`), `d_ExK = +22` (`0/60 -> 22/60`, `22-38-0`, `p=0.0`), `d_absK = -2.0167` (`0-2-58`).
  - `H1_V4_MERGED vs H1_V31_MERGED_REF`: `d_ARI = +0.0808` (`39W-3T-18L`, `p1_t = 0.001414`), `d_TrkF1 = +0.0377` (`37-0-23`, `p=0.00183`).
  - `H1_V4_MERGED vs H1_V2_MONLY_REF`: `d_ARI = -0.0052` (`35W-3T-22L`, `p1_t = 0.5775`), `d_TrkF1 = -0.0018`, `d_ExK = +22` (`0/60 -> 22/60`).
  - `H1_V4_MERGED vs B3_REF`: `d_ARI = +0.2606` (`51-1-8`, `p=0.0`), `d_TrkF1 = +0.2133` (`58-0-2`, `p=0.0`).
  - `H1_V4_MERGED vs H1_V4_S3XC2`: `d_ARI = +0.2360` (`50-4-6`, `p=0.0`), confirming learned `18`-D neural embeddings remain decisive over post-hoc `S3X-C2` (`+0.236` `ARI`).

## 4. Full Safety Vector, Invariants & Exact Root Cause of `swFP = 141` / `rest = (14, 21, 39)`

| Arm | `TA10` | `swFP` | `rest (ded, mix_dedup, raw)` | `m7_06` | `oct3` | `bloom (m8_06, m9_12, max, m9_10)` | `clack / trem` | `E105-R1 (ov, <40ms, <=0)` | `dig_sil` | `r0_diff / r0_ari` | `swap_diff / swap_ari` |
|---|---:|---:|---|---:|---:|---|---|---|---|---|---|
| `B3_REF` | `0.7931` | `1` | `(0, 0, 0)` | `6` | `0` | `(6, 6, 6, 6)` | `1 / 5` | `(0, 0, 0)` | `0` | `0.0 / 1.0` | `0.0 / 1.0` |
| `H1_V2_MONLY_REF` | `0.8955` | `0` | `(0, 0, 0)` | `6` | `0` | `(1, 0, 1, 0)` | `1 / 1` | `(665, 1, 0)` | `0` | `0.0 / 1.0` | `0.0 / 1.0` |
| `H1_V31_MERGED_REF` | `0.7888` | `3` | `(0, 0, 0)` | `6` | `0` | `(0, 0, 0, 0)` | `2 / 7` | `(0, 0, 0)` | `0` | `0.0 / 1.0` | `0.0 / 1.0` |
| **`H1_V4_MERGED`** | **`0.8957`** | **`141` [FAIL]** | **`(14, 21, 39)` [FAIL]** | **`6`** | **`0`** | **`(0, 0, 0, 2)`** | **`1 / 1`** | **`(0, 0, 0)`** | **`0`** | **`0.0 / 1.0`** | **`0.0 / 1.0`** |

### Exact Mechanistic Diagnosis of `sweep_rest_fp = 141` & `rest = (14, 21, 39)` (Zero Audio Reads)
- **`100%` of `sweep_rest_fp = 141`** (`58/72` `G06_SW` clips) occurs inside the post-chord `RT60 = 1.4 s` reverb-tail rest windows (`rest_windows_s = [[1.85, 2.55]]` / `[[1.65, 2.45]]`), scaling monotonically with reverb wetness:
  - `m206` template: `-12 dB = 5`, `-8 dB = 26`, `-5 dB = 24` (`55` frames)
  - `r001` template: `-12 dB = 22`, `-8 dB = 28`, `-5 dB = 36` (`86` frames; sum `= 141`)
- **`100%` of `rest_total_raw_fp = 39`** (`14` dedicated + `25` raw mixed / `21` dedup) comes from `8` `G06_TA` reverb/tail control clips where `H1_V4_MERGED` holds or re-triggers the exact prior chord pitches into the ringing tail:
  - Dedicated (`14` frames): `G06_TA::R0_03` (`4` frames; `(59, 0.15->1.31)`, `(52, 0.15->1.11)` into `[0.95, 2.45]`), `G06_TA::R0_04` (`10` frames; `(53, 0.15->1.95)`, `(46, 0.15->1.88)` into `[0.95, 2.45]`).
  - Mixed reverb (`25` raw / `21` dedup): `M2_06` (`5`), `R0_01` (`4`), `R0_02` (`4`), `M7_01` (`4`), `M7_03` (`3`), `M7_04` (`5`).
- **Root Cause:** Replacing `80%` of `synth_lab_v2` (which paired crisp dry `offset_s` stops with heavy synthetic `RT60` tails) with `GeneralUser-GS.sf2` (long natural sample release tails + milder `pedalboard.Reverb` `wet = 0.05..0.32`, zero dedicated `RT60 = 1.4 s / wet -5 dB` zero-target rest windows) caused the frame head (`fr >= 0.38`) to stay active inside strong `RT60 = 1.4 s` reverb tails, simultaneously causing `swFP = 141`, `rest = (14, 21, 39)`, and `Off50 = 0.2889 -> 0.2549`. By contrast, `digital_silence_ev = 0`, `TA10 = 0.8957` (best ever), `oct3 = 0`, `m7_06 = 6`, `E105-R1 = [0, 0, 0]`, and `R0`/`L<->R` symmetries are `0.0 / 1.0` exact.

## 5. Mandatory `D-E110-2` Acoustic/Sampled vs Electronic/Synth Stratification & Top-5 Worst Mixes (`[D-V4-F2]`)

All engine identifiers below are grouped by sanitized source class (zero forbidden substrings).

### 5.1 Per-Suite `M50` / `Off50` / `Fr100` Breakdown (`B3` -> `v2` -> `v3.1` -> `v4.0`)

| Suite | `n` | `B3 M50` | `v2 M50` (`Off50`) | `v3.1 M50` | **`v4.0 M50`** (`d_v2`) | `v4.0 Off50` | `v4.0 Fr100` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `G01` (Electro-Mech 2-trk) | `6` | `0.4335` | `0.6216` (`0.2630`) | `0.6074` | **`0.6291`** (`+0.0075`) | `0.1111` | `0.5537` |
| `G02` (2-trk multi-family) | `6` | `0.4682` | `0.7052` (`0.5012`) | `0.7116` | **`0.7212`** (`+0.0160`) | `0.3662` | `0.6800` |
| `G03` (2-3 trk arrangements) | `12` | `0.3085` | `0.5851` (`0.4285`) | `0.5040` | **`0.5885`** (`+0.0034`) | `0.4252` | `0.6338` |
| `G04` (2-4 trk multi-engine) | `6` | `0.2754` | `0.5388` (`0.2744`) | `0.5403` | **`0.5719`** (`+0.0331`) | `0.2740` | `0.6881` |
| `G05` (Heavy FX / synth-heavy) | `12` | `0.2143` | `0.4021` (`0.1740`) | `0.4072` | **`0.4011`** (`-0.0010`) | `0.1741` | `0.6072` |
| `G06` (Hardest `18` mixes, `70.4%` synth tracks) | `18` | `0.2448` | `0.4310` (`0.2139`) | `0.4140` | **`0.4098`** (`-0.0212`) | `0.1815` | `0.5800` |

### 5.2 Mix-Level Source-Type Stratification (`all_60` Mixes)

| Mix Source Class | `n` | `v2 M50` | `v3.1 M50` | **`v4.0 M50`** (`d_v2`, `W-L`) | `Off50` (`v2 -> v4`) | `Prec` (`v2 -> v4`) | `Rec` (`v2 -> v4`) | `ARI` (`v2 / v3.1 -> v4`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`pure_acoustic_sampled`** | **`9`** | `0.6979` | `0.6801` | **`0.7184`** (**`+0.0205`**, `6-3`) | `0.4520 -> 0.3988` | `64.5% -> 68.8%` | `75.4% -> 74.0%` | `0.7408 / 0.6026 -> 0.7015` |
| `hybrid_acoustic_plus_synth` | `39` | `0.4981` | `0.4736` | `0.4914` (`-0.0067`, `16-23`) | `0.2701 -> 0.2418` | `51.7% -> 55.3%` | `50.4% -> 45.6%` | `0.6830 / 0.6229 ->` **`0.7043`** |
| `pure_electronic_synth` | `12` | `0.3947` | `0.3888` | `0.3915` (`-0.0031`, `7-5`) | `0.2133 -> 0.1779` | `41.2% -> 42.4%` | `41.1% -> 38.4%` | `0.5115 / 0.3805 -> 0.4456` |

### 5.3 Track-Level Note Recall by Sanitized Engine Family (`9,703` Sounding GT Notes)

| Source Class / Sanitized Family | GT Notes (`%` of `9,703`) | `v2 Rec` | `v3.1 Rec` | `v4.0 Rec` | `d_v2` |
|---|---:|---:|---:|---:|---:|
| **All `acoustic_sampled` tracks** | **`4,471` (`46.1%`)** | `65.0%` | `63.9%` | `60.5%` | `-4.5 pts` |
| - Sampled Bass VST Family | `1,038` (`10.7%`) | `80.6%` | `78.0%` | `79.2%` | `-1.4 pts` |
| - Electro-Mechanical `G01` Family | `654` (`6.7%`) | `70.0%` | `72.6%` | `65.1%` | `-4.9 pts` |
| - Sampled Keyboard VST Family | `2,741` (`28.2%`) | `58.7%` | `57.1%` | `53.0%` | `-5.7 pts` |
| - SFZ Orchestral Family | `38` (`0.4%`) | `10.5%` | `18.4%` | `13.2%` | `+2.6 pts` |
| **All `electronic_synth` tracks** | **`5,232` (`53.9%`)** | `41.2%` | `41.1%` | `37.7%` | `-3.4 pts` |
| - FM Synth VST Family | `786` (`8.1%`) | `70.9%` | `70.2%` | `65.5%` | `-5.3 pts` |
| - Wavetable/Hybrid Synth VST Family | `3,908` (`40.3%`) | `36.4%` | `36.5%` | `34.1%` | `-2.3 pts` |
| - Analog Subtractive Synth VST Family | `538` (`5.5%`) | `32.2%` | `32.0%` | `23.8%` | `-8.4 pts` |

### 5.4 Top-5 (Extended to Top-10) Worst-Performing `H1_V4_MERGED` Mixes by ID (`[D-V4-F2]`)

Every single one of the `10` worst mixes contains at least one Wavetable/Hybrid Electronic Synth track (and `4/10` are `pure_electronic_synth` with slow-swell/long-release envelopes):

| Rank | Public Mix ID | Suite | Source Class | Env | `v4.0 M50` | `v2 M50` (`d_v2`) | `v3.1 M50` | `v4 Off50` | `TP / GT` (`Pred`) | `v4 ARI` (`k_hat/k_gt`) |
|---:|---|---|---|---|---:|---:|---:|---:|---:|---:|
| 1 | `G06_TB::g6d_18` | `G06_TB` | `pure_electronic_synth` | `Sl_L` | `0.0756` | `0.0690` (`+0.0066`) | `0.1292` | `0.0058` | `13/232` (`112`) | `0.026` (`5/4`) |
| 2 | `G05_TB::g5d_02` | `G05_TB` | `pure_electronic_synth` | `-` | `0.0915` | `0.0727` (`+0.0188`) | `0.1806` | `0.0784` | `7/80` (`73`) | `0.493` (`4/2`) |
| 3 | `G06_TB::g6d_12` | `G06_TB` | `pure_electronic_synth` | `Sl_L` | `0.1125` | `0.0727` (`+0.0398`) | `0.0678` | `0.0375` | `9/80` (`80`) | `-0.129` (`4/2`) |
| 4 | `G05_TB::g5d_07` | `G05_TB` | `hybrid_acoustic_plus_synth` | `-` | `0.1143` | `0.1202` (`-0.0059`) | `0.2135` | `0.0457` | `10/78` (`97`) | `0.672` (`2/2`) |
| 5 | `G03_TB::g3d_08` | `G03_TB` | `hybrid_acoustic_plus_synth` | `-` | `0.1233` | `0.0780` (`+0.0452`) | `0.1437` | `0.0548` | `9/67` (`79`) | `0.097` (`4/2`) |
| 6 | `G04_TB::g4d_08` | `G04_TB` | `hybrid_acoustic_plus_synth` | `-` | `0.1970` | `0.2450` (`-0.0480`) | `0.3315` | `0.0478` | `33/213` (`122`) | `0.466` (`5/4`) |
| 7 | `G06_TB::g6d_02` | `G06_TB` | `pure_electronic_synth` | `C_L` | `0.2016` | `0.2822` (`-0.0807`) | `0.3024` | `0.0465` | `26/142` (`116`) | `0.481` (`4/2`) |
| 8 | `G06_TB::g6d_06` | `G06_TB` | `hybrid_acoustic_plus_synth` | `Sl_L` | `0.2500` | `0.2908` (`-0.0408`) | `0.3704` | `0.0703` | `32/126` (`130`) | `0.989` (`4/3`) |
| 9 | `G05_TB::g5d_11` | `G05_TB` | `hybrid_acoustic_plus_synth` | `-` | `0.2592` | `0.3084` (`-0.0493`) | `0.3198` | `0.1352` | `46/198` (`157`) | `0.731` (`4/4`) |
| 10 | `G06_TB::g6d_03` | `G06_TB` | `hybrid_acoustic_plus_synth` | `Sl_L` | `0.2873` | `0.3222` (`-0.0349`) | `0.3721` | `0.0994` | `26/98` (`83`) | `0.861` (`3/2`) |

- **Top-5 Biggest Gains vs `v2`:** `G04_TB::g4d_05` (`0.7248 -> 0.9430`, `+0.2182`, `91/94 TP`, `ARI 1.000`), `G02_TB::g2d_03` (`0.5552 -> 0.7290`, `+0.1738`, `ARI 0.940`), `G04_TB::g4d_02` (`0.5930 -> 0.7460`, `+0.1530`, `ARI 0.893`), `G03_TB::g3d_02` (`0.5806 -> 0.6869`, `+0.1062`), `G03_TB::g3d_07` (`0.7789 -> 0.8670`, `+0.0880`, `pure_acoustic_sampled`, `ARI 1.000`).
- **Top-5 Biggest Drops vs `v2`:** `G06_TB::g6d_01` (`0.5075 -> 0.3987`, `-0.1088`, `pure_electronic_synth`), `G02_TB::g2d_04` (`0.7457 -> 0.6369`, `-0.1087`, `ARI 0.918 -> 1.000`), `G03_TB::g3d_01` (`0.6753 -> 0.5670`, `-0.1083`), `G02_TB::g2d_06` (`0.5552 -> 0.4531`, `-0.1022`), `G05_TB::g5d_04` (`0.7170 -> 0.6268`, `-0.0902`, `pure_electronic_synth`).

## 6. `E106-A3` Error-Bucket Decomposition & Targeted vs Untargeted Strata (`v2` -> `v3.1` -> `v4.0`)

### 6.1 False-Negative & False-Positive Decomposition (`all_60`)

| FN Bucket | `v2` | `v3.1` | `v4.0` (`d_v2`) | FP Bucket | `v2` | `v3.1` | `v4.0` (`d_v2`) |
|---|---:|---:|---:|---|---:|---:|---:|
| `fn_truly_absent` | `1,322` | `1,388` | `1,788` (`+466`) | `fp_harmonic_ghost` (total) | `1,369` | `1,842` | `1,064` (`-305`) |
| `fn_sustain_glue` | `1,045` | `928` | `1,085` (`+40`) | - `fp_ghost_oct_p12` | `415` | `979` | `280` (`-135`) |
| `fn_octave_pm12` | `778` | `893` | `807` (`+29`) | - `fp_ghost_sub_m12` | `704` | `409` | `662` (`-42`) |
| `fn_timing_late_50_250` | `665` | `366` | `445` (`-220`) | - `fp_ghost_upper_h3plus` | `250` | `454` | `122` (`-128`) |
| `fn_timing_late_250_750` | `299` | `274` | `292` (`-7`) | `fp_reverb_tail_echo` | `763` | `945` | `574` (`-189`) |
| `fn_timing_early_50_250` | `209` | `488` | `251` (`+42`) | `fp_same_pitch_retrigger` | `513` | `811` | `477` (`-36`) |
| `fn_timing_early_250_750` | `205` | `234` | `194` (`-11`) | `fp_unexplained_other` | `529` | `344` | `386` (`-143`) |
| `fn_semitone_pm1` | `119` | `124` | `161` (`+42`) | `fp_semitone_pm1` | `136` | `146` | `113` (`-23`) |
| **TOTAL FN** | **`4,642`** | **`4,695`** | **`5,023` (`+381`)** | **TOTAL FP (excl. sub-ghosts)** | **`4,688`** | **`5,450`** | **`3,796` (`-892`)** |

- **Median Onset Lag:** `v2 = +5.10 ms` (`abs 6.30 ms`) -> `v3.1 = +0.40 ms` (`abs 4.20 ms`) -> **`v4.0 = +3.60 ms` (`abs 5.57 ms`)**.

### 6.2 `E105-R6` Targeted vs Untargeted Strata (`all_60` Recall, `by_register`, `g06_18_slices`)

- **By Register (`M50`, `v2 -> v3.1 -> v4.0`):** `sub_low` `0.5030 -> 0.4997 -> 0.4673`, `low_21_47` `0.4763 -> 0.4861 -> 0.4673`, `mid_36_71` `0.4906 -> 0.4835 -> 0.4984` (`+0.0078`), `mid_48_83` `0.5036 -> 0.4735 -> 0.5052` (`+0.0016`), `mid_72_83` `0.5212 -> 0.4541 -> 0.5026`, **`high_84_108` `0.4926 -> 0.4793 -> 0.5602` (`+0.0676`!!)**.
- **By Polyphony (`Rec`, `v2 -> v3.1 -> v4.0`):** `poly_1_2` (`n=935`) `70.3% -> 69.2% -> 70.5%` (`+0.2 pts`), `poly_3_4` (`n=1,357`) `55.9% -> 56.8% -> 53.6%` (`-2.4 pts`), `poly_5_6` (`n=2,279`) `60.4% -> 58.2% -> 54.8%` (`-5.6 pts`), `poly_7plus` (`n=5,132`) `44.2% -> 44.1% -> 39.8%` (`-4.3 pts`).
- **By Musical Role (`Rec`, `v2 -> v4.0`):** `brass_stabs` (`54.7% -> 55.2%`, `+0.4 pts`), `pad_chords` (`21.2% -> 21.1%`, `-0.1 pts`), `pluck_riff` (`78.3% -> 74.8%`, `-3.5 pts`), `high_chime` (`67.4% -> 62.6%`, `-4.7 pts`), `keys_comp` (`48.2% -> 43.2%`, `-5.0 pts`), `bass_groove` (`69.3% -> 63.0%`, `-6.3 pts`), `melodic_lead` (`50.5% -> 43.3%`, `-7.2 pts`).
- **`g06_18` Slices (`M50`, `v2 -> v3.1 -> v4.0`):** `2trk` `0.3963 -> 0.3858 -> 0.3466`, `3trk` `0.4669 -> 0.4519 -> 0.4617`, `4trk` `0.4296 -> 0.4043 -> 0.4210`, `env_C_S` `0.6039 -> 0.5162 -> 0.5716`, `env_C_L` `0.4597 -> 0.4490 -> 0.4204`, `env_Sl_L` `0.2293 -> 0.2767 -> 0.2374` (`+0.0081`), `tight_pan` `0.5083 -> 0.4734 -> 0.5034`, `wide_pan` `0.3923 -> 0.3843 -> 0.3630`.

## 7. Exact Evaluation of Locked Director Pre-Run Predictions (`D-G06H1V4-P1..P3`)

1. **`D-G06H1V4-P1`:** `pv2_m50 = +0.000653 > 0` (`p1_t = 0.467819`), `pv31_m50 = +0.021058 > 0` (`p1_t = 0.036224`), `Off50 = 0.2549 < 0.3100`, Material Regression Override TRIGGERED (`swFP = 141 > 1`, `rest = (14, 21, 39) > 0`) -> **`PARTIAL`** (fails `HIT` on `pv2 <= 0.0495`, `Off50 < 0.3100`, and rest overrides; satisfies `pv2 > 0` and `pv31 > 0`).
2. **`D-G06H1V4-P2`:** `d_ari_v31 = +0.080783 >= 0.0500` (`p1_t = 0.001414`) AND `prec4 = 0.558400 >= 0.5500` -> **`HIT`**.
3. **`D-G06H1V4-P3`:** `dK = 22 - 0 = +22 >= +15`, `ARI_MERGED = 0.652132 >= 0.6400`, `oversplit = 1.2414 <= 1.3500` -> **`HIT`**.

## 8. Scientific Synthesis & Concrete Next-Step Recommendations (Entry 111 Review)

`G06-H1-v4.0` cleanly isolated three high-value physical findings that point directly at the real ceiling keeping single-pass `H1` at `~51%`:
1. **Real acoustic SoundFont data DOES transfer to real acoustic/sampled instruments (`+2.05 pts` on `pure_acoustic_sampled`, `+3.31 pts` on `G04`, `+6.76 pts` on `high_84_108`, `+3.59 pts` precision, `-892` FPs, `+8.08 pts` `ARI` recovery over `v3.1`, `22/60 ExactK`),** proving `synth_lab_v3` was solely responsible for `v3.1`'s collapse — AND confirming that a `32 MB` 1990s GM SoundFont alone cannot cover modern electronic/wavetable/analog synthesizers (`53.9%` of `G06 dev` notes, `70.4%` of `G06_TB` tracks, all `10/10` worst mixes).
2. **Reverb-tail rest FPs (`141` / `39`) and `Off50` drop (`-0.034`) have a single trivial training-data cause:** `sf2_real_lab_v4.py` omitted heavy `RT60 = 1.4 s, wet = -5..-12 dB` zero-target post-release rest tails while cutting `synth_lab_v2` from `100% -> 20%`. Restoring explicit heavy-reverb-tail rest slices (with `frame_target = 0` strictly after dry `offset_s`) directly targets `swFP -> 0`, `rest -> (0,0,0)`, and `Off50` recovery.
3. **The dominant remaining accuracy bottleneck is polyphonic masking (`76.4%` of notes at `poly >= 5`, `fn_truly_absent = 1,788`, `poly_7plus` recall `39.8%`) PLUS slow-swell electronic synth timbres (`env:Sl_L = 21.7%`, `pad_chords = 21.1%`).** Advancing from `~51%` toward `75–95%+` requires combining:
   - **Data diversity:** Real multi-sampled acoustic/performance audio + rich electronic/analog/FM/wavetable synth patches + explicit `RT60 = 1.4 s` post-release rest-tail supervision (fixing `swFP = 141` and electronic-synth gap);
   - **Architecture / Observer leap:** Scaling beyond single-pass `2.38M` `4`-block Axial (which compresses `4`-instrument `7+`-voice polyphony in one shot) to **2-pass iterative residual transcription** (detect dominant notes -> synthesize/subtract residual -> detect masked inner voices) and/or higher-capacity multi-resolution time-frequency + slow-onset context (`>= 200 ms` attack receptive field for `Sl_L` swells).
