# G06-H1-v7.2 (`V72_D256_REAL_UNIV`) Exposure #7 Evaluation Report

## 1. Executive Verdict & Custody Summary

Under `G06_H1_V7_PROTOCOL.md v1.0` (`89c78be8...`) and Director Entry 118 (`9e969565...`, `r71-branch-g` `a03e53cd05f7955aff5bfdc9764120353a394299`), single-shot CPU-only `--workers 4` `G06 dev` Exposure `#7` (`209` temporal items) completed with `EXIT=0` (`wall_s = 1,186.89 s`, `wall_inference_s = 1,157.06 s`, `149/149` frozen SHAs `PRE==POST`, `blind_v6 = 0 / False / 0`, `topup_used = 0`, `audit_blocked_main = 0`, `audit_blocked_workers = 0`, `C:` free `61.378 -> 62.398 GB`, `board.json` verbatim `a05f88a21c9b7a3139a215a16d213e6ceb234b707e1f44425fa9fb869455312f`, `13/13` `G06` trees `__pycache__ = 0`):

- **Pre-Registered Protocol Verdict (`Protocol §5` Branch 4 — `NULL / REGRESSION vs H1_V6_MERGED_REF`):**
  - Triggered independently by TWO binding clauses:
    1. **Detection M50 drop:** `H1_V72_MERGED` scored `all_60 M50_snd = 0.5668` vs `H1_V6_MERGED_REF 0.5814` (`-0.0146`, `24W-0T-36L`, `p1_t = 0.9652`; `TP = 5,130 / 9,703 [-394]`, `Off50 = 0.3270 [-0.0377]`, `Fr100 = 0.5902 [-0.0730]`, `g06_18 M50 = 0.4552 [-0.0254]`).
    2. **Material Regression Override (`oct_ctrl_3_fp_ev = 1 > 0`):** `1` extra event on octave control `3` (`TA10 = 0.9125 >= 0.9061 PASS`, `swFP = 0 PASS`, `rest = (0,0,0) PASS`, `m7_06_tp = 6 PASS`, `R1 = [0,0,0] PASS`, `dig = 0 PASS`, `r0 = 0.0 / ARI 1.0 PASS`, `swap = 0.0 / ARI 1.0 PASS`, `ARI = 0.7061 >> 0.6347 PASS`, and `bloom` improved `(1,0,1,0) -> (0,0,0,0)`).
  - **Consequence:** **`H1_V6_MERGED` (`c0558bc5...`) is RETAINED as `G06 dev`-lead.** **`B3` (`18acc5df...`) / `D15` (`cc7f49fa...`) remain sole official blind-confirmed champion/baseline (`blind_v6` strictly sealed `0 / False / 0`, `D-E086-5` vault `DEFERRED`).**
- **Major Positive Scientific Discovery Inside the Negative Detection Outcome:**
  - **All-time branch records in instrument/track separation (`ARI`, `ExactK`, `tightARI`, `4trkARI`, `id_switches`) and precision (`+4.8 pts`):**
    - **`all_60 ARI = 0.7061`** (`+4.64 FULL PTS` over `v6.0` `0.6597`, `33W-8T-19L`, `p1_t = 0.0427`; `+24.07` vs `H1_V72_D15`; `+28.54` vs `H1_V72_S3XC2`; `+31.46` vs `B3`).
    - **`ExactK = 41 / 60` (`68.3%`)** (`+10` mixes over `v6.0` `31/60`, `14W-42T-4L`, `p1_t = 0.0086`; `+32` over `H1_V72_RAW` `9/60`, `p1_t = 0.0`).
    - **`ovspl = 1.1207x`** (`k_hat = 3.25 / 2.90` vs `v6.0` `1.1897x`), **`tightARI = 0.6466`** (`+7.83 pts` vs `v6.0` `0.5683`), **`4trkARI = 0.6105`** (`+5.51 pts` vs `v6.0` `0.5554`; `V72_V31DEC` reached `0.6486`), **`pure_electronic ARI = 0.6165`** (`+10.20 pts` vs `v6.0` `0.5145`), and **`id_switches_snd = 661`** (`-240`, `-26.6%` vs `v6.0` `901`).
    - **Pooled Precision jumped `62.0% -> 66.8%` (`+4.8 pts`)**, eliminating `-835` false positives (`-284` harmonic ghosts, `-183` reverb tail echoes, `-130` oct+12 ghosts, `-118` sub-oct ghosts, `-116` early timing FPs), and lifting clean/crisp suites to new all-time highs (`G01 0.7351 [+1.96]`, `G02 0.8171 [+2.67]`, `G03 0.6655 [+1.10]`, `g06_18 env_C_S 0.6510 [+2.13]`, `pure_acoustic_sampled 0.7299 [+0.44, 8W-5L]`, `bloom = 0`).
  - **Exact Mechanistic Cause of the Recall Drop (`TP -394`, `fn_truly_absent +1,004`, `density_micro 0.9185 -> 0.7918`, `LAG +1.70 -> +7.10 ms`):** `v7.2` became hyper-conservative specifically on heavy-reverb, slow-attack, and `7+`-voice dense wet mixes (`env:Sl_L -9.9`, `role:brass_stabs -9.9`, `role:pad_chords -8.4`, `env:C_L -7.4`, `poly_7plus -5.5`, `G04 -5.60`, `G05 -2.85`, `G06 -2.55`) due to (1) halving `v6`'s wet/buried `7+`-voice curriculum when inserting `24%` mostly dry/moderate-polyphony real stems + `16%` clean `v7` synths, (2) `+5.4 ms` natural acoustic strike-latency shift from real corpora, and (3) uncalibrated `v6` decoder thresholds applied to a much sparser, higher-precision probability surface.

## 2. Frozen Artifact & Output Receipts

| Artifact | Size (Bytes) | SHA-256 | Hygiene |
|---|---|---|---|
| `studies/G06_H1_v7_real_stems_universal/G06_H1_V7_PROTOCOL.md` | `12,163` | `89c78be83eda2558bab958876ae563c25c5462d736605880e9f204d818cc1f30` | `cr=0, at=0, forb=0/34` |
| `studies/G06_H1_v7_real_stems_universal/eval_g06_h1_v7.py` | `48,351` | `1b8dec81021efae3d72777e07784606465c1cfc9a0589ecb5604bbbda6dddf9c` | `cr=0, at=0, forb=0/34` |
| `studies/G06_H1_v7_real_stems_universal/analyze_g06_h1_v7_results.py` | `14,068` | `49911ba1b8f0c8a9f347cc6a6cd7a2566cd6dd20a12af23efb45a96b96517a79` | `cr=0, at=0, forb=0/34` |
| `studies/G06_H1_v7_real_stems_universal/h1_v72_d256_best.pt` (gitignored) | `41,519,715` | `4a8583b6bc87a15e03e7ddc5541c7d10299025cde540d4c1c931f748adc57b4b` | step 5250, `7,642,719` params |
| `studies/G06_H1_v7_real_stems_universal/run_h1_v7/g06_h1_v7_results.json` | `467,778` | `81ec27421f5bc8ae86d06da97be475e56aebec4b53d11a27b91f8cd30bcda3d9` | `cr=0, lf=1` |
| `studies/G06_H1_v7_real_stems_universal/run_h1_v7/g06_h1_v7_predictions.json` | `7,084,361` | `77160ad0655e20f22ba9fde7132a586caef289d9c02b2209ad2376176cb2e8bb` | `cr=0, lf=1` |
| `coordination/board.json` (unchanged verbatim) | verbatim | `a05f88a21c9b7a3139a215a16d213e6ceb234b707e1f44425fa9fb869455312f` | atomic lock/restore |

## 3. Complete 12-Arm Detection, Clustering, K-Estimation & Hijack Results (`all_60` & `g06_18`)

| Arm | `all_60 M50` | `M250` | `Off50` | `Fr100` | `TP / 9,703` | `Pred` | `Prec / Rec` | `g06_18 M50` | `ARI` | `TrkF1` | `ExK` (`u/o`) | `ovspl` | `tightARI` | `4trkARI` | `hj` | `fpdom` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `B3_REF` (official champ) | `0.2904` | `0.3809` | `0.0913` | `0.4088` | `2,524` | `7,459` | `33.8% / 26.0%` | `0.2448` | `0.3916` | `0.2362` | `22/60 (28/10)` | `0.856x` | `0.0397` | `0.2237` | `7/59` | `0.3514` |
| `H1_V2_MONLY_REF` | `0.5105` | `0.6072` | `0.2889` | `0.6309` | `5,094` | `9,749` | `52.3% / 52.5%` | `0.4310` | `0.6574` | `0.4513` | `0/60` | `2.046x` | `0.5746` | `0.5655` | - | - |
| `H1_V31_MERGED_REF` | `0.4901` | `0.5721` | `0.2366` | `0.5719` | `5,036` | `10,458` | `48.2% / 51.9%` | `0.4140` | `0.5713` | `0.4117` | `24/60` | `1.270x` | `0.3291` | `0.5167` | - | - |
| `H1_V4_MERGED_REF` | `0.5112` | `0.5910` | `0.2549` | `0.6189` | `4,733` | `8,476` | `55.8% / 48.8%` | `0.4098` | `0.6521` | `0.4495` | `22/60` | `1.241x` | `0.4998` | `0.5668` | - | - |
| `H1_V51_MERGED_REF` | `0.5598` | `0.6453` | `0.3481` | `0.6447` | `5,213` | `8,400` | `62.1% / 53.7%` | `0.4630` | `0.6563` | `0.4952` | `25/60 (0/35)` | `1.299x` | `0.4949` | `0.5857` | `6/60` | `0.3009` |
| `H1_V6_MERGED_REF` (`dev`-lead) | `0.5814` | `0.6682` | `0.3647` | `0.6633` | `5,524` | `8,912` | `62.0% / 56.9%` | `0.4807` | `0.6597` | `0.5108` | `31/60 (4/25)` | `1.190x` | `0.5683` | `0.5554` | `2/60` | `0.2222` |
| `H1_V72_PASS1_MERGED` | `0.5590` | `0.6260` | `0.3176` | `0.5681` | `4,966` | `7,283` | `68.2% / 51.2%` | `0.4556` | `0.6650` | `0.4952` | `31/60 (7/22)` | `1.109x` | `0.6220` | `0.4717` | `4/59` | `0.2344` |
| `H1_V72_V31DEC_MERGED` | `0.5627` | `0.6363` | `0.3252` | `0.5889` | `5,065` | `7,560` | `67.0% / 52.2%` | `0.4508` | `0.6762` | `0.5055` | `35/60 (7/18)` | `1.098x` | `0.6272` | `0.6486` | `3/58` | `0.2540` |
| **`H1_V72_MERGED` (Primary)** | **`0.5668`** | **`0.6421`** | **`0.3270`** | **`0.5902`** | **`5,130`** | **`7,683`** | **`66.8% / 52.9%`** | **`0.4552`** | **`0.7061`** | **`0.5084`** | **`41/60 (3/16)`** | **`1.121x`** | **`0.6466`** | **`0.6105`** | **`5/60`** | **`0.2462`** |
| `H1_V72_RAW` (`0.0` drift) | `0.5668` | `0.6421` | `0.3270` | `0.5902` | `5,130` | `7,683` | `66.8% / 52.9%` | `0.4552` | `0.6942` | `0.4988` | `9/60 (0/51)` | `1.632x` | `0.6110` | `0.6012` | `4/60` | `0.3204` |
| `H1_V72_S3XC2` (`0.0` drift) | `0.5668` | `0.6421` | `0.3270` | `0.5902` | `5,130` | `7,683` | `66.8% / 52.9%` | `0.4552` | `0.4208` | `0.4535` | `21/60 (30/9)` | `0.822x` | `0.1704` | `0.1684` | `4/55` | `0.1522` |
| `H1_V72_D15` (`0.0` drift) | `0.5668` | `0.6421` | `0.3270` | `0.5902` | `5,130` | `7,683` | `66.8% / 52.9%` | `0.4552` | `0.4654` | `0.4560` | `34/60 (22/4)` | `0.868x` | `0.2118` | `0.2663` | `6/59` | `0.1533` |

- **Additional `all_60` diagnostics (`v6.0 -> v7.2`):** `m100_snd = 0.6304 -> 0.6026`, `density_micro = 0.9185 -> 0.7918`, `id_switches_snd = 901 -> 661 (-26.6%)`, `p8_total_inferred_tb_notes = 0`, `max_clust_note_drift = 0.0` across all `4` clustering arms. `prior_42`: `M50 0.6246 -> 0.6146`, `M250 0.6934 -> 0.6749`, `Off50 0.4084 -> 0.3608`, `Fr100 0.6774 -> 0.6151`.

## 4. Paired Comparisons & Dual Zero-Extra-Pass Causal Ablations (`all_60`)

### Detection (`paired_det`)
| Comparison | `M50_snd` (`W-T-L`, `p1_t`) | `Off50_snd` (`W-T-L`, `p1_t`) | `Fr100_snd` (`W-T-L`, `p1_t`) |
|---|---:|---:|---:|
| `H1_V72_MERGED` vs `H1_V6_MERGED_REF` | `-0.0146` (`24-0-36`, `p=0.9652`) | `-0.0377` (`22-1-37`, `p=0.9984`) | `-0.0730` (`19-0-41`, `p=0.99998`) |
| `H1_V72_MERGED` vs `H1_V51_MERGED_REF` | `+0.0070` (`36-0-24`, `p=0.2220`) | `-0.0212` (`26-0-34`, `p=0.9654`) | `-0.0544` (`22-0-38`, `p=0.9995`) |
| `H1_V72_MERGED` vs `H1_V4_MERGED_REF` | `+0.0556` (`45-0-15`, `p=1e-6`) | `+0.0721` (`46-0-14`, `p=0.0`) | `-0.0286` (`34-0-26`, `p=0.9477`) |
| `H1_V72_MERGED` vs `H1_V31_MERGED_REF` | `+0.0767` (`47-0-13`, `p=3e-6`) | `+0.0904` (`47-0-13`, `p=0.0`) | `+0.0184` (`38-0-22`, `p=0.1913`) |
| `H1_V72_MERGED` vs `H1_V2_MONLY_REF` | `+0.0563` (`47-0-13`, `p=1e-6`) | `+0.0381` (`43-0-17`, `p=0.0012`) | `-0.0407` (`30-0-30`, `p=0.9796`) |
| `H1_V72_MERGED` vs `B3_REF` | `+0.2764` (`59-0-1`, `p=0.0`) | `+0.2356` (`58-0-2`, `p=0.0`) | `+0.1814` (`52-0-8`, `p=0.0`) |
| **Causal Ablation 1 (`Pass 2 - Pass 1`)** | **`+0.0078` (`37-1-22`, `p=0.0076`)** | **`+0.0093` (`37-1-22`, `p=0.0023`)** | **`+0.0222` (`52-1-7`, `p=0.0`)** |
| **Causal Ablation 2 (`v6 Dec - v3.1 Dec`)** | **`+0.0041` (`36-5-19`, `p=0.00016`)** | **`+0.0018` (`30-4-26`, `p=0.0188`)** | `+0.0013` (`31-4-25`, `p=0.2437`) |
| `H1_V72_V31DEC_MERGED` vs `H1_V6_MERGED_REF` | `-0.0187` (`23-0-37`, `p=0.9887`) | `-0.0394` (`24-0-36`, `p=0.9988`) | `-0.0744` (`21-0-39`, `p=0.99998`) |

### Track Clustering (`clust_paired`)
| Comparison | `ARI` (`W-T-L`, `p1_t`) | `TrkF1` (`W-T-L`, `p1_t`) | `ExK` (`W-T-L`, `p1_t`) |
|---|---:|---:|---:|
| **`H1_V72_MERGED` vs `H1_V6_MERGED_REF`** | **`+0.0464` (`33-8-19`, `p=0.0427`)** | `-0.0024` (`27-0-33`, `p=0.5968`) | **`+0.1667` (`+10`, `14-42-4`, `p=0.0086`)** |
| `H1_V72_MERGED` vs `H1_V51_MERGED_REF` | `+0.0499` (`33-8-19`, `p=0.0440`) | `+0.0132` (`36-0-24`, `p=0.1128`) | `+0.2667` (`+16`, `20-36-4`, `p=0.00036`) |
| `H1_V72_MERGED` vs `H1_V72_RAW` | `+0.0120` (`26-23-11`, `p=0.0148`) | `+0.0096` (`27-33-0`, `p=0.0053`) | `+0.5333` (`+32`, `32-28-0`, `p=0.0`) |
| `H1_V72_MERGED` vs `H1_V72_PASS1_MERGED` | **`+0.0412` (`29-13-18`, `p=0.0170`)** | **`+0.0132` (`38-1-21`, `p=0.0049`)** | **`+0.1667` (`+10`, `11-48-1`, `p=0.0015`)** |
| `H1_V72_MERGED` vs `H1_V72_V31DEC_MERGED` | `+0.0299` (`24-20-16`, `p=0.0712`) | `+0.0029` (`29-4-27`, `p=0.1577`) | `+0.1000` (`+6`, `7-52-1`, `p=0.0164`) |
| `H1_V72_MERGED` vs `H1_V72_S3XC2` | `+0.2854` (`49-6-5`, `p=0.0`) | `+0.0549` (`46-5-9`, `p=2e-6`) | `+0.3333` (`+20`, `26-28-6`, `p=0.00011`) |
| `H1_V72_MERGED` vs `H1_V72_D15` | `+0.2407` (`47-8-5`, `p=0.0`) | `+0.0524` (`44-9-7`, `p=0.0`) | `+0.1167` (`+7`, `16-35-9`, `p=0.0817`) |
| `H1_V72_MERGED` vs `B3_REF` | `+0.3146` (`50-6-4`, `p=0.0`) | `+0.2723` (`60-0-0`, `p=0.0`) | `+0.3167` (`+19`, `24-31-5`, `p=0.00011`) |

## 5. Full Safety Controls & Invariance Verification

| Arm | `TA10` | `swFP` | `rest (ded,mix,raw)` | `m7_06` | `oct3` | `bloom (m8_06,m9_12,max,m9_10)` | `clack` | `trem` | `E105-R1` | `dig` | `r0_scale` (`diff / ARI`) | `L<->R swap` (`diff / ARI`) |
|---|---:|---:|---|---:|---:|---|---:|---:|---|---:|---|---|
| `B3_REF` | `0.7931` | `1` | `(0,0,0)` | `6` | `0` | `(6,6,6,6)` | `1` | `5` | `(0,0,0)` | `0` | `0.0 / 1.0` | `0.0 / 1.0` |
| `H1_V51_MERGED_REF` | `0.9206` | `0` | `(0,0,0)` | `6` | `0` | `(0,0,0,0)` | `1` | `6` | `(0,0,0)` | `0` | `0.0 / 1.0` | `0.0 / 1.0` |
| `H1_V6_MERGED_REF` | `0.9261` | `0` | `(0,0,0)` | `6` | `0` | `(1,0,1,0)` | `1` | `4` | `(0,0,0)` | `0` | `0.0 / 1.0` | `0.0 / 1.0` |
| `H1_V72_PASS1_MERGED` | `0.8977` | `0` | `(0,0,0)` | `6` | **`1`** | `(0,0,0,0)` | `1` | `4` | `(0,0,0)` | `0` | `0.0 / 1.0` | `0.0 / 1.0` |
| `H1_V72_V31DEC_MERGED` | `0.9047` | `0` | `(0,0,0)` | `6` | **`1`** | `(0,0,0,0)` | `1` | `4` | `(0,0,0)` | `0` | `0.0 / 1.0` | `0.0 / 1.0` |
| **`H1_V72_MERGED`** | `0.9125` | `0` | `(0,0,0)` | `6` | **`1`** | **`(0,0,0,0)`** | `1` | `4` | `(0,0,0)` | `0` | `0.0 / 1.0` | `0.0 / 1.0` |

- `oct_ctrl_3_fp_ev = 1` triggered identically on `PASS1`, `V31DEC`, and `MERGED` (originating in Pass-1 onset/frame prediction rather than decoder or Pass-2 refinement), triggering the pre-registered `Protocol §5` Material Regression Override independently of the `-0.0146` `M50` gap. Conversely, `bloom_m8_06` was completely fixed (`1 -> 0`, predicting solely the `3` true events `[40, 43, 45]` on `G06_TA::M8_06`).

## 6. Suite Breakdown, Canonical `13 / 36 / 11` Stratification (`D-E114-3`), Register & `g06_18` Slices

### By Suite (`v5.1 -> v6.0 -> v7.2`)
| Suite | `v5.1 M50` | `v6.0 M50` (`Off50`) | `v7.2 M50` (`Off50`, `Fr100`) | `v7.2 - v6.0` |
|---|---:|---:|---:|---:|
| `G01` | `0.7037` | `0.7155 (0.3187)` | **`0.7351`** `(0.2068, 0.6106)` | **`+0.0196`** |
| `G02` | `0.7943` | `0.7904 (0.5769)` | **`0.8171`** `(0.5875, 0.7490)` | **`+0.0267`** |
| `G03` | `0.6072` | `0.6545 (0.5114)` | **`0.6655`** `(0.5142, 0.6799)` | **`+0.0110`** |
| `G04` | `0.6094` | `0.6486 (0.4023)` | `0.5926 (0.3076, 0.5906)` | `-0.0560` |
| `G05` | `0.4593` | `0.4655 (0.2552)` | `0.4370 (0.1808, 0.5011)` | `-0.0285` |
| `G06` | `0.4630` | `0.4807 (0.2625)` | `0.4552 (0.2481, 0.5323)` | `-0.0255` |

### Canonical Source-Type Stratification (`D-E114-3`, `13 / 36 / 11`)
| Stratum (`n`) | `v6.0 -> v7.2 M50` (`W-L`) | `Off50` | `ARI` |
|---|---:|---:|---:|
| `pure_acoustic_sampled (13)` | **`0.7255 -> 0.7299 (+0.0044, 8-5)`** | `0.4943 -> 0.4610` | `0.7118 -> 0.7233 (+1.15)` |
| `hybrid_acoustic_plus_synth (36)` | `0.5641 -> 0.5412 (-0.0229, 13-23)` | `0.3463 -> 0.3043` | **`0.6853 -> 0.7273 (+4.20)`** |
| `pure_electronic_synth (11)` | `0.4392 -> 0.4249 (-0.0143, 3-8)` | `0.2588 -> 0.2341` | **`0.5145 -> 0.6165 (+10.20)`** |

- **Register (`v6.0 -> v7.2 M50`):** `sub_low 0.5139 -> 0.5180 (+0.41)`, `mid_36_71 0.5782 -> 0.5481 (-3.01)`, `mid_72_83 0.5709 -> 0.5704 (-0.05)`, `high_84_108 0.5730 -> 0.5669 (-0.61)`, `low_21_47 0.4995 -> 0.4956`, `mid_48_83 0.5852 -> 0.5576`.
- **`g06_18` Slices (`v6.0 -> v7.2 M50 / Off50`):** **`env_C_S 0.6297 -> 0.6510 (+2.13)`** (`Off50 0.4164 -> 0.3689`), `env_C_L 0.4998 -> 0.4822` (`Off50 0.2069 -> 0.2170 [+1.01]`), `env_Sl_L 0.3125 -> 0.2325 (-8.00)`, `2trk 0.4759 -> 0.4490`, `3trk 0.5077 -> 0.5019` (`Off50 0.2770 -> 0.3034 [+2.64]`), `4trk 0.4584 -> 0.4149`, `tight_pan 0.5286 -> 0.5162` (`Off50 0.2670 -> 0.2684`), `wide_pan 0.4567 -> 0.4247`.

## 7. Entry 117 Counterexample Audit, Top-10 Worst Mixes & Biggest Gains/Drops

### Entry 117 Named Counterexamples (`D-E117-2` & `D-E118-3`)
| Counterexample | `v6.0` | `v7.2` | Delta & Status |
|---|---:|---:|---|
| `fn_sustain_glue` | `819` | **`492`** | **`-327 (-40.0%)` RESOLVED** |
| `fn_octave_pm12` | `924` | **`873`** | **`-51 (-5.5%)` IMPROVED** |
| `4trkARI` | `0.5554` | **`0.6105`** | **`+5.51 pts` RESOLVED** (`V31DEC` `0.6486`) |
| `bloom_m8_06` | `1` | **`0`** | **`-1` RESOLVED (`0,0,0,0`)** |
| `role:pluck_riff` | `76.4%` | **`77.9%`** | **`+1.5 pts` RESOLVED** |
| `role:high_chime` | `65.0%` | **`66.8%`** | **`+1.8 pts` IMPROVED** |
| `high_84_108` | `0.5730` | `0.5669` | `-0.61 pts` (still below `v5.1` `0.6117`) |
| `G02_TB::g2d_02` | `ARI 1.000, k=2/2, TrkF1 0.7368` | `ARI 1.000, k=2/2, TrkF1 0.7150` | `ARI/ExK` held exact `1.000`; `TrkF1 -2.18` |
| `role:pad_chords` | `28.1%` | `19.7%` | **`-8.4 pts` REGRESSED (primary failure axis)** |
| `trk_class:electronic_synth` | `46.5%` | `40.8%` | **`-5.7 pts` REGRESSED (wet/slow synths)** |

### Top-10 Worst Mixes (`H1_V72_MERGED`)
1. `G05_TB::g5d_02` (`pure_electronic_synth`): `v72 = 0.0146` vs `v6 = 0.1127` (`-0.0981`, `TP=1/80`, `Pred=57`, `ARI=0.000`, `k=3/2`)
2. `G06_TB::g6d_18` (`pure_electronic_synth`, `Sl_L`): `v72 = 0.0344` vs `v6 = 0.0833` (`-0.0490`, `TP=5/232`, `Pred=59`, `ARI=0.375`, `k=5/4`)
3. `G03_TB::g3d_08` (`hybrid`): `v72 = 0.0820` vs `v6 = 0.2031` (`-0.1212`, `TP=5/67`, `Pred=55`, `ARI=1.000`, `k=2/2`)
4. `G06_TB::g6d_12` (`pure_electronic_synth`, `Sl_L`): `v72 = 0.0875` vs `v6 = 0.2249` (`-0.1374`, `TP=7/80`, `Pred=80`, `ARI=0.333`, `k=4/2`)
5. `G05_TB::g5d_07` (`hybrid`): `v72 = 0.1345` vs `v6 = 0.1615` (`-0.0270`, `TP=8/78`, `Pred=41`, `ARI=1.000`, `k=2/2`)
6. `G06_TB::g6d_02` (`pure_electronic_synth`, `C_L`): `v72 = 0.1645` vs `v6 = 0.2439` (`-0.0794`, `TP=25/142`, `Pred=162`, `ARI=0.575`, `k=2/2`)
7. `G05_TB::g5d_12` (`hybrid`): `v72 = 0.1843` vs `v6 = 0.2514` (`-0.0671`, `TP=27/213`, `Pred=80`, `ARI=0.478`, `k=4/4`)
8. `G04_TB::g4d_08` (`hybrid`): `v72 = 0.1849` vs `v6 = 0.2725` (`-0.0875`, `TP=27/213`, `Pred=79`, `ARI=0.328`, `k=3/4`)
9. `G06_TB::g6d_06` (`hybrid`, `Sl_L`): `v72 = 0.2353` vs `v6 = 0.3498` (`-0.1145`, `TP=24/126`, `Pred=78`, `ARI=0.938`, `k=3/3`)
10. `G06_TB::g6d_09` (`hybrid`, `Sl_L`): `v72 = 0.2841` vs `v6 = 0.3447` (`-0.0606`, `TP=50/276`, `Pred=76`, `ARI=0.873`, `k=3/4`)

- **Top Gains (`v7.2 - v6.0`):** `G06_TB::g6d_01 +0.1481` (`0.5299 -> 0.6780`, `ARI 0.9928 -> 1.000`, `k 4/2 -> 2/2`), `G03_TB::g3d_02 +0.0992` (`0.6484 -> 0.7476`), `G01_TB::gt_02 +0.0933` (`0.7121 -> 0.8054`), `G06_TB::g6d_05 +0.0813` (`0.5254 -> 0.6067`), `G02_TB::g2d_04 +0.0601` (`0.7301 -> 0.7901`), `G03_TB::g3d_12 +0.0594` (`0.6056 -> 0.6650`), `G06_TB::g6d_11 +0.0504` (`0.5896 -> 0.6400`), `G02_TB::g2d_01 +0.0471` (`0.7727 -> 0.8198`).
- **Top Drops (`v7.2 - v6.0`):** `G04_TB::g4d_03 -0.1700` (`0.5000 -> 0.3300`, `TP 97 -> 49/243`, yet `ARI 0.4394 -> 0.4814`, `k 4/3 -> 3/3 ExactK`, `id_sw 40 -> 4`), `G06_TB::g6d_12 -0.1374`, `G03_TB::g3d_08 -0.1212`, `G06_TB::g6d_06 -0.1145`, `G06_TB::g6d_03 -0.1073`, `G05_TB::g5d_02 -0.0981`, `G04_TB::g4d_08 -0.0875`, `G06_TB::g6d_02 -0.0794`.

## 8. Error Taxonomy (`FN / FP`), `E105-R6` Strata & Mechanistic Root-Cause Autopsy

| Bucket | `v6.0` | `v7.2 P1` | `v7.2 V31D` | `v7.2 P2` | `v7.2 - v6.0` |
|---|---:|---:|---:|---:|---:|
| **FN** `fn_truly_absent` | `1,249` | `2,543` | `2,342` | **`2,253`** | **`+1,004` (100% of net FN rise)** |
| **FN** `fn_sustain_glue` | `819` | `470` | `484` | **`492`** | **`-327`** |
| **FN** `fn_timing_early_50_250` | `230` | `117` | `114` | `114` | `-116` |
| **FN** `fn_octave_pm12` | `924` | `817` | `850` | `873` | `-51` |
| **FN** `fn_timing_late_50_250` | `537` | `414` | `469` | `486` | `-51` |
| **FN** `fn_timing_early_250_750` | `145` | `106` | `112` | `109` | `-36` |
| **FN** `fn_semitone_pm1` | `151` | `165` | `122` | `124` | `-27` |
| **FN** `fn_timing_late_250_750` | `175` | `159` | `200` | `178` | `+3` |
| **TOTAL FN / Median Lag** | `4,230 / +1.70 ms` | `4,791` | `4,693` | `4,629 / +7.10 ms` | `+399 / +5.40 ms` |
| **FP** `fp_harmonic_ghost` (`oct+12 / sub-12 / h3+`) | `1,031 (376/491/164)` | `729` | `717` | **`747 (246/373/128)`** | **`-284 (-130/-118/-36)`** |
| **FP** `fp_reverb_tail_echo` | `527` | `333` | `331` | **`344`** | **`-183`** |
| **FP** `fp_timing_early_50_250` | `230` | `117` | `114` | `114` | `-116` |
| **FP** `fp_unexplained_other` | `291` | `140` | `174` | `186` | `-105` |
| **FP** `fp_timing_late_50_250` | `537` | `414` | `469` | `486` | `-51` |
| **FP** `fp_same_pitch_retrigger` | `411` | `325` | `367` | `370` | `-41` |
| **FP** `fp_semitone_pm1` | `92` | `48` | `66` | `75` | `-17` |

- **Selected `E105-R6` Recall Strata (`v6.0 -> v7.2`, `P2-P1`):**
  - **Improved:** `role:high_chime 65.0% -> 66.8% (+1.8)`, `role:pluck_riff 76.4% -> 77.9% (+1.5)`, `suite:G02_TB 73.8% -> 75.4% (+1.6)`, `suite:G03_TB 64.9% -> 65.2% (+0.3)`.
  - **Held near parity:** `env:C_S 62.9% -> 62.6% (-0.3)`, `role:bass_groove 64.9% -> 64.1% (-0.7)`, `poly:poly_1_2 73.3% -> 72.1% (-1.2)`.
  - **Concentrated Wet/Slow/Dense Drop:** `env:Sl_L 27.8% -> 18.0% (-9.9)`, `role:brass_stabs 63.8% -> 53.9% (-9.9)`, `role:pad_chords 28.1% -> 19.7% (-8.4)`, `suite:G04_TB 56.5% -> 48.5% (-8.0)`, `env:C_L 48.3% -> 40.9% (-7.4)`, `suite:G05_TB 47.1% -> 40.8% (-6.3)`, `trk_class:electronic_synth 46.5% -> 40.8% (-5.7)`, `suite:G06_TB 47.1% -> 41.5% (-5.6)`, `poly:poly_7plus 49.0% -> 43.6% (-5.5)`, `role:keys_comp 54.9% -> 50.2% (-4.7)`.

### Three-Part Causal Diagnosis & Next Authorized Direction
1. **Why every non-`fn_truly_absent` error dropped while `fn_truly_absent` jumped `+1,004`:** `H1 v7.2` did NOT lose pitch/timbre discrimination — it *gained* large separation (`ARI 0.7061`, `ExK 41/60`, `4trkARI 0.6105`, `pure_electronic ARI +10.20`) and cut false positives across EVERY category (`Prec 62.0% -> 66.8%`). Instead, halving `v6`'s extreme wet/buried/slow-attack `7+`-voice polyphony curriculum (`100% -> 50%`) to accommodate `24%` dry/moderate-polyphony real stems + `16%` cleaner `v7` synths shifted the model's learned prior toward sparse, dry, high-SNR detections (`density_micro 0.9185 -> 0.7918`, `Fr100 0.6633 -> 0.5902`).
2. **Real-corpus acoustic strike latency (`LAG +1.70 -> +7.10 ms`):** Optical MIDI (`MAESTRO`), JAMS (`GuitarSet`), and human-performed orchestral stems (`URMP`) carry `5-15 ms` physical onset latency relative to instantaneous synth triggers, pulling learned onset peaks `+5.4 ms` late.
3. **Zero-`G06-dev`-read offline hypothesis for `H1 v7.3` (or Step 3 separation reuse):** Keep `v7.2`'s winning `d_model=256` + `28`-D (`16+12`) embeddings + clean real corpora, while (a) wrapping real human stems inside heavy DAW reverb, `7+`-voice dense layering, and buried slow-pad/brass-stab mixes (`C_L` / `Sl_L` / `poly_7plus`) so real stems *reinforce* rather than dilute wet-dense recall, (b) aligning real-corpus onset annotations to acoustic energy onset to eliminate the `+5.4 ms` lag drift, (c) calibrating frame/onset loss recall balance (`pos_weight` / focal recall + dense wet `VS7` selection gate tracking `density_micro` and `Fr100` alongside `M50` + `oct_ctrl_3`-style octave null drill), and (d) verifying offline on `Dense4Trk`, `SlowSwell`, `RealHuman`, `UnivPhys`, and a new offline `WetDense7Plus` suite before any next `G06 dev` exposure.

## 9. Non-Binding Pre-Run Prediction Self-Audit (`D-G06H1V7-P1..P4`, Pending Director Entry 119)

| ID | Pre-Registered Criterion | Observed (`H1_V72_MERGED`) | Apparent Grade |
|---|---|---|---|
| `D-G06H1V7-P1` | `0` overrides & `all_60 M50 >= 0.6050 (p<0.01)` & `Off50 >= 0.3800` | `oct3=1` override; `M50=0.5668 < 0.5814`; `Off50=0.3270` | **`FALSIFIED`** |
| `D-G06H1V7-P2` | `rest_ok` & `g06_18 >= 0.5050` & `Off50 >= 0.3900` & `Prec >= 0.6200` | `rest_ok=True`, `Prec=0.6677`, but `g18=0.4552 <= 0.4807` & `Off50=0.3270 <= 0.3647` | **`FALSIFIED`** |
| `D-G06H1V7-P3` | `pp1 >= +0.006 (p<0.05)` & `pv31d >= +0.015 (p<0.05)` & `pdec >= 0` & `rest_ok` | `pp1=+0.0078 (p=0.0076)`, `pdec=+0.0041 (p=0.00016)`, `rest_ok=True`, but `pv31d=-0.0187 < 0` | **`FALSIFIED`** |
| `D-G06H1V7-P4` | `ARI >= 0.6700` & `TrkF1 >= 0.5250` & `dK >= +25` & `ovspl <= 1.25` | `ARI=0.7061`, `dK=+32`, `ovspl=1.1207`, `TrkF1=0.5084 < 0.5250` (`ARI >= 0.6347`, `dK > 0`) | **`PARTIAL`** |
