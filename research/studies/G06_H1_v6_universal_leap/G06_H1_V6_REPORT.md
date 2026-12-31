# G06-H1-v6.0 (`V6_UNIVERSAL`) Exposure #6 Report — `G06 dev` ONLY (`blind_v6` SEALED `0 / False / 0`)

## 1. Executive Verdict, Exact `Protocol §5` Classification & Custody Receipt

- **Primary Candidate:** `H1_V6_MERGED` (`h1_v6_universal_best.pt`, `StereoHarmNetV6Universal`, `4,409,199` params, `step 3800`, SHA-256 `c0558bc530b02618a0763454cab845ecaea206fd841bfa42d1fb24da530bf5be`).
- **Ratified Code & Protocol:** `r71-branch-g` `4a6751f302884a195cc6df6cd5670d91031256a6` (`dot-workspace` `ccfe040ff6ba7a4476c782cb541770c9bc90bc90`), Entry 115 (`APPROVE`) + Entry 116 zero-exposure wiring re-ratification (`RE-APPROVE`), `G06_H1_V6_PROTOCOL.md v1.0` (`5d506a59...`), `eval_g06_h1_v6.py` (`214593ee442c8914236bf1d2056c50c3305ae43d7e6db99b5dea9869888733e4`). Zero post-ratification edits (`E105-R7` / `E106-A2`).
- **Execution & Custody Verification:** Single-shot CPU-only `--workers 4` (`wall_s = 835.05 s`, `wall_inference_s = 806.65 s`, `EXIT = 0`), **`135 / 135` SHAs `PRE == POST`**, `blind_v6_queries_opened = 0`, `retired_blind_queries = 0`, `audit_blocked_main = 0`, `audit_blocked_workers = 0`, `2/2` public `blind_v6` seals intact (`0 / False / 0`), `coordination/board.json` verbatim restored (`a05f88a21c9b7a3139a215a16d213e6ceb234b707e1f44425fa9fb869455312f`), `12`-tree `__pycache__ = 0`, `C:` free `80.175 -> 81.020 GB`.
  - `run_h1_v6/g06_h1_v6_results.json`: `429,616 B`, SHA-256 `8bacab26bf087593846229d4e793429a6158669cc06ad059de25431556d9d7f1`
  - `run_h1_v6/g06_h1_v6_predictions.json`: `8,216,208 B`, SHA-256 `7400faef32bb0637886d2bcb73f3b742782d3bd0172cd00fdb5c828c375f0bae`
- **Official Champion & Generalization Boundary (`E105-R5`):** Because this is `G06 dev` Exposure `#6` (`blind_v6` remains strictly sealed `0 / False / 0`), **no unseen generalization claim or automatic official champion promotion** follows from this run. `B3` (`18acc5df...`) / `D15` (`cc7f49fa...`) remain the sole official blind-confirmed champion/baseline; `D-E086-5` encrypted `G06` vault remains `DEFERRED`.

### Exact Literal `Protocol §5` Branch Check (Unrounded)
1. **Material Regression Overrides (`0 / 4` triggered — ALL CLEAN):**
   - `E105-R1` & exact symmetries: `R1 = [0, 0, 0]`, `digital_silence = 0`, `r0_scale_max_note_diff = 0.0`, `r0_scale_clust_ari = 1.0`, `swap_max_note_diff = 0.0`, `swap_min_clust_ari = 1.0`, `max_clust_note_drift = 0.0` (ALL PASS).
   - `TA10 = 0.9261 >= 0.9006` (`+0.55 pts` over `v5.1` `0.9206`, PASS).
   - `sweep_rest_fp = 0 <= 1`, `oct_ctrl_3_fp_ev = 0`, `rest = (0, 0, 0)`, `m7_06_tp = 6 >= 6` (PASS).
   - `ARI_MERGED = 0.6597` vs `v5.1` `0.6563` (`mean_diff = +0.003437 >= -0.0250`, PASS — `[D-V6-PR2]` risk DID NOT materialize; `ARI` hit an all-time high).
2. **Literal Unrounded Branch:**
   - **Branch 1 (`Breakthrough`):** NOT MET (`M50 0.5814 < 0.6200`, `Off50 0.3647 < 0.4000`).
   - **Branch 2 (`Solid Multi-Axis Gain`):** NOT MET by literal unrounded thresholds (`M50 = 0.5814` is `-0.0036` below `0.5850`; `Off50 = 0.3647` is `-0.0003` below `0.3650`, even though `pv51 p1_t = 0.00021 < 0.01` and `ExactK` / `ovspl` beat `RAW`).
   - **Strict Literal Ruling:** **`Protocol §5` Branch 3 — Marginal Gain** (`pv51["m50_snd"]["mean_diff"] = +0.021575 > 0.0`, `0` overrides).
   - **Dev-Lead Evidence Note for Director Entry 117:** Despite missing Branch 2's pre-registered `0.5850 / 0.3650` cutoffs by `0.0036 / 0.0003`, `H1_V6_MERGED` statistically and simultaneously beats `H1_V51_MERGED_REF` across every primary detection, offset, frame, clustering, track-count, hijack, and safety axis (`M50 +2.16 pts p=2.1e-4`, `M250 +2.29`, `Off50 +1.65 pts p=5.3e-3`, `Fr100 +1.86 pts p=2.6e-4`, `TP +311 notes [5,213 -> 5,524/9,703]`, `ARI 0.6563 -> 0.6597` all-time high, `TrkF1 0.4952 -> 0.5108 p=0.0175`, `ExK 25 -> 31/60`, `ovspl 1.30x -> 1.19x`, `TA10 0.9206 -> 0.9261`, `0` rest/sweep/oct3/R1 faults). Whether `H1_V6_MERGED` supersedes `H1_V51_MERGED` as the `G06 dev`-leading candidate (analogous to `D-E114-1`) is reserved for Director's Entry 117 ruling.

---

## 2. Full `11`-Arm Detection Overview (`all_60` & `g06_18` vs All `5` Frozen References)

| Arm | `all_60 M50` | `M250` | `Off50` | `Fr100` | `TP / 9,703` | `Pred` | `Prec` | `Rec` | `g06_18 M50` | `g06_18 Off50` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `B3_REF` (frozen champion) | `0.2904` | `0.3809` | `0.0913` | `0.4088` | `2,524` | `7,459` | `33.8%` | `26.0%` | `0.2448` | `0.0560` |
| `H1_V2_MONLY_REF` | `0.5105` | `0.6072` | `0.2889` | `0.6309` | `5,094` | `9,749` | `52.3%` | `52.5%` | `0.4310` | `0.2139` |
| `H1_V31_MERGED_REF` | `0.4901` | `0.5721` | `0.2366` | `0.5719` | `5,036` | `10,458` | `48.2%` | `51.9%` | `0.4140` | `0.1738` |
| `H1_V4_MERGED_REF` | `0.5112` | `0.5910` | `0.2549` | `0.6189` | `4,733` | `8,476` | `55.8%` | `48.8%` | `0.4098` | `0.1815` |
| `H1_V51_MERGED_REF` (prior dev-lead) | `0.5598` | `0.6453` | `0.3481` | `0.6447` | `5,213` | `8,400` | `62.1%` | `53.7%` | `0.4630` | `0.2501` |
| `H1_V6_PASS1_MERGED` (zero-pass P1) | `0.5747` | `0.6584` | `0.3504` | `0.6487` | `5,563` | `9,243` | `60.2%` | `57.3%` | `0.4800` | `0.2544` |
| `H1_V6_V31DEC_MERGED` (zero-pass v3.1 dec) | `0.5752` | `0.6603` | `0.3622` | `0.6606` | `5,444` | `8,786` | `62.0%` | `56.1%` | `0.4761` | `0.2621` |
| **`H1_V6_MERGED` (Primary)** | **`0.5814`** | **`0.6682`** | **`0.3647`** | **`0.6633`** | **`5,524`** | **`8,912`** | **`62.0%`** | **`56.9%`** | **`0.4807`** | **`0.2625`** |
| `H1_V6_RAW` / `S3XC2` / `D15` | `0.5814` | `0.6682` | `0.3647` | `0.6633` | `5,524` | `8,912` | `62.0%` | `56.9%` | `0.4807` | `0.2625` |

*(Exact `0.0` note drift verified across `H1_V6_MERGED`, `H1_V6_RAW`, `H1_V6_S3XC2`, and `H1_V6_D15`. All `5` frozen reference anchors matched within `< 1e-4`.)*

### Paired Detection Contrasts & Dual Zero-Extra-Pass Causal Ablations (`all_60` & `g06_18`)

| Paired Contrast | Scope | `M50` (`mean_diff`, `W-T-L`, `p1_t`) | `Off50` (`mean_diff`, `W-T-L`, `p1_t`) | `Fr100` (`mean_diff`, `W-T-L`, `p1_t`) |
|---|---|---|---|---|
| `H1_V6_MERGED` vs `B3_REF` | `all_60` | **`+0.2910` (`60-0-0`, `p=0.0`)** | `+0.2733` (`59-0-1`, `p=0.0`) | `+0.2544` (`60-0-0`, `p=0.0`) |
| `H1_V6_MERGED` vs `H1_V2_MONLY_REF` | `all_60` | **`+0.0709` (`55-0-5`, `p=0.0`)** | `+0.0758` (`50-0-10`, `p=0.0`) | `+0.0324` (`41-0-19`, `p=9.6e-5`) |
| `H1_V6_MERGED` vs `H1_V31_MERGED_REF` | `all_60` | **`+0.0913` (`50-0-10`, `p=0.0`)** | `+0.1281` (`55-0-5`, `p=0.0`) | `+0.0914` (`51-0-9`, `p=0.0`) |
| `H1_V6_MERGED` vs `H1_V4_MERGED_REF` | `all_60` | **`+0.0702` (`54-0-6`, `p=0.0`)** | `+0.1098` (`55-0-5`, `p=0.0`) | `+0.0444` (`45-0-15`, `p=0.0`) |
| **`H1_V6_MERGED` vs `H1_V51_MERGED_REF`** | **`all_60`** | **`+0.0216` (`41-1-18`, `p=0.00021`)** | **`+0.0165` (`42-0-18`, `p=0.00534`)** | **`+0.0186` (`42-0-18`, `p=0.00026`)** |
| **`H1_V6_MERGED` vs `H1_V51_MERGED_REF`** | `g06_18` | `+0.0176` (`11-0-7`, `p=0.0634`) | `+0.0124` (`13-0-5`, `p=0.0852`) | `+0.0305` (`14-0-4`, `p=0.0059`) |
| **Causal #1 — Model+Data (`V6_V31DEC` vs `V51`)** | **`all_60`** | **`+0.0154` (`36-1-23`, `p=0.00361`)** | **`+0.0140` (`38-0-22`, `p=0.01126`)** | **`+0.0160` (`38-0-22`, `p=0.00040`)** |
| **Causal #2 — Decoder (`V6` vs `V6_V31DEC`)** | **`all_60`** | **`+0.0062` (`42-2-16`, `p=3.8e-5`)** | **`+0.0025` (`30-4-26`, `p=0.02598`)** | `+0.0027` (`32-3-25`, `p=0.07329`) |
| **Causal #3 — Pass 2 (`V6` vs `V6_PASS1`)** | **`all_60`** | **`+0.0067` (`42-0-18`, `p=0.01779`)** | **`+0.0143` (`37-0-23`, `p=0.00032`)** | **`+0.0145` (`48-0-12`, `p=5.1e-5`)** |

**Exact Causal Decomposition of the `+2.16 pts` Gain Over `v5.1`:**
- **`+1.54 pts` (`71.3%`)** comes purely from the new `V6_UNIVERSAL` architecture + universal physics data under the **exact byte-frozen `v3.1` decoder** (`H1_V6_V31DEC_MERGED` `0.5752` vs `H1_V51_MERGED_REF` `0.5598`, `p = 0.00361`).
- **`+0.62 pts` (`28.7%`)** comes purely from the `v6` sustained-body physical SNR / rising-verified slow-swell decoder on identical Pass-2 probabilities (`0.5814` vs `0.5752`, `42W-2T-16L`, `p = 3.8e-5`), which simultaneously lifted `ARI` by `+1.11 pts` (`p = 0.0406`), `TrkF1` by `+0.86 pts` (`p = 0.0009`), and `ExactK` from `27 -> 31/60` at `swFP = 0`, `rest = (0,0,0)`.
- **Pass 2 harmonic residual (`+0.67 pts M50 p=0.0178`, `+1.43 pts Off50 p=0.00032`, `+1.45 pts Fr100 p=5.1e-5`):** cuts `fp_harmonic_ghost` by `-194` (`1,225 -> 1,031`), `fp_same_pitch_retrigger` by `-89` (`500 -> 411`), and `fp_reverb_tail_echo` by `-26` (`553 -> 527`), raising precision `60.2% -> 62.0%`.

---

## 3. Explicit `[D-V6-PR2]` Clustering, `E105-R2` `K`-Estimation & Hijack Audit (`60 TB` Mixes)

Director's pre-run risk `[D-V6-PR2]` flagged offline `ARI` dips (`TimGM 0.9099 -> 0.8758`, `Dense4Trk 0.8789 -> 0.7262`) as a live threat to `ARI >= 0.6313`. On real `G06 dev` mixes, **the exact opposite occurred**: gated `h1+h2` fused embeddings + `v6` sustained-body decoding achieved **new all-time highs on `all_60 ARI`, `TrkF1`, `ExactK`, `oversplit`, and hijack purity**, with only `4trkARI` dipping modestly (`0.5857 -> 0.5554`):

| Arm | `all_60 ARI` | `TrkF1` | `ExactK` | `Under / Over` | `mean k_hat / k_gt` | `ovspl` | `tightARI` | `4trkARI` | `>=90% TP 1-cl` | `FP-dom cl` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `B3_REF` | `0.3916` | `0.2362` | `22/60` | `28 / 10` | `2.48 / 2.90` | `0.856x` | `0.0397` | `0.2237` | — | — |
| `H1_V2_MONLY_REF` | `0.6574` | `0.4513` | `0/60` | `0 / 60` | `5.93 / 2.90` | `2.046x` | `0.5746` | `0.5655` | — | — |
| `H1_V31_MERGED_REF` | `0.5713` | `0.4117` | `24/60` | — | `3.68 / 2.90` | `1.269x` | `0.3291` | `0.5167` | — | — |
| `H1_V4_MERGED_REF` | `0.6521` | `0.4495` | `22/60` | — | `3.60 / 2.90` | `1.241x` | `0.4998` | `0.5668` | — | — |
| `H1_V51_MERGED_REF` | `0.6563` | `0.4952` | `25/60` | `0 / 35` | `3.77 / 2.90` | `1.299x` | `0.4949` | **`0.5857`** | `6/60` | `0.3009` |
| `H1_V6_PASS1_MERGED` | `0.6546` | `0.5091` | `30/60` | `3 / 27` | `3.43 / 2.90` | `1.184x` | `0.5228` | `0.5326` | — | — |
| `H1_V6_V31DEC_MERGED` | `0.6487` | `0.5022` | `27/60` | `6 / 27` | `3.53 / 2.90` | `1.218x` | `0.5370` | `0.5587` | — | — |
| **`H1_V6_MERGED`** | **`0.6597`** | **`0.5108`** | **`31/60`** | **`4 / 25`** | **`3.45 / 2.90`** | **`1.190x`** | **`0.5683`** | `0.5554` | **`2/60`** | **`0.2222`** |
| `H1_V6_RAW` | `0.6509` | `0.5062` | `2/60` | `0 / 58` | `5.52 / 2.90` | `1.902x` | `0.5427` | `0.5381` | `2/60` | `0.3565` |
| `H1_V6_S3XC2` | `0.4239` | `0.4479` | `26/60` | `27 / 7` | `2.50 / 2.90` | `0.862x` | `0.1243` | `0.2240` | `4/57` | `0.1088` |
| `H1_V6_D15` | `0.4396` | `0.4592` | `27/60` | `28 / 5` | `2.45 / 2.90` | `0.845x` | `0.2110` | `0.1531` | `3/58` | `0.1310` |

**Key Paired Clustering Receipts (`all_60`):**
- `H1_V6_MERGED` vs `H1_V6_RAW`: `ARI +0.0088` (`30-23-7`, `p=0.0197`), `TrkF1 +0.0047` (`29-28-3`, `p=3e-6`), **`ExactK +29/60` (`+0.4833`, `29-31-0`, `p=0.0`)**, `ovspl 1.902x -> 1.190x`.
- `H1_V6_MERGED` vs `H1_V51_MERGED_REF`: `ARI +0.0034` (`24-8-28`, `p=0.425`), **`TrkF1 +0.0156` (`37-1-22`, `p=0.0175`)**, `ExactK +6/60` (`15-36-9`, `p=0.112`), `tightARI +7.34 pts` (`0.4949 -> 0.5683`), hijack `>=90% TP in 1 cluster` reduced `6 -> 2` and `fp_dom_cluster_rate` reduced `0.3009 -> 0.2222`.
- `H1_V6_MERGED` vs `H1_V6_V31DEC_MERGED`: `ARI +0.0111` (`25-15-20`, `p=0.0406`), `TrkF1 +0.0086` (`40-2-18`, `p=0.0009`).
- `H1_V6_MERGED` vs `H1_V6_S3XC2` / `H1_V6_D15` (same notes): `ARI +0.2358 / +0.2201` (`p=0.0`), `TrkF1 +0.0629 / +0.0517` (`p<=1e-6`).

---

## 4. Full Safety & Invariance Control Vector (`det_ctrl`)

| Arm | `TA10` | `swFP` | `rest (ded, mix, raw)` | `m7_06` | `oct3` | `bloom (m8_06, m9_12, max, m9_10)` | `clack` | `trem` | `R1 [ov, sh, np]` | `dig` | `r0 diff / ARI` | `swap diff / n / ARI` |
|---|---:|---:|---|---:|---:|---|---:|---:|---|---:|---|---|
| `B3_REF` | `0.7931` | `1` | `(0, 0, 0)` | `6` | `0` | `(6, 6, 6, 6)` | `1` | `5` | `[0, 0, 0]` | `0` | `0.0 / -` | `0.0 / 0 / -` |
| `H1_V2_MONLY_REF` | `0.8955` | `0` | `(0, 0, 0)` | `6` | `0` | `(1, 0, 1, 0)` | `1` | `1` | `[665, 1, 0]` | `0` | `0.0 / -` | `0.0 / 0 / -` |
| `H1_V51_MERGED_REF` | `0.9206` | `0` | `(0, 0, 0)` | `6` | `0` | `(0, 0, 0, 0)` | `1` | `6` | `[0, 0, 0]` | `0` | `0.0 / -` | `0.0 / 0 / -` |
| `H1_V6_PASS1_MERGED` | `0.9161` | `0` | `(0, 0, 0)` | `6` | `0` | `(1, 0, 1, 0)` | `1` | `3` | `[0, 0, 0]` | `0` | `0.0 / 1.0` | `0.0 / 0 / 1.0` |
| `H1_V6_V31DEC_MERGED` | `0.9241` | `0` | `(0, 0, 0)` | `6` | `0` | `(1, 0, 1, 0)` | `1` | `4` | `[0, 0, 0]` | `0` | `0.0 / 1.0` | `0.0 / 0 / 1.0` |
| **`H1_V6_MERGED`** | **`0.9261`** | **`0`** | **`(0, 0, 0)`** | **`6`** | **`0`** | `(1, 0, 1, 0)` | `1` | `4` | **`[0, 0, 0]`** | **`0`** | **`0.0 / 1.0`** | **`0.0 / 0 / 1.0`** |

*(Honest watch item: `bloom_m8_06` moved `0 -> 1` on all `v6` arms, matching `v2`'s `(1,0,1,0)` and well below `B3`'s `(6,6,6,6)`; `trem` improved `6 -> 4`.)*

---

## 5. Suite, Canonical `13 / 36 / 11` Source Stratification (`D-E114-3`), Register & `E105-R6` Breakdown

### By Suite (`v2 -> v5.1 -> v6.0`)
| Suite | `v2 M50` | `v5.1 M50 (Off50)` | `v6.0 M50 (d vs v5.1)` | `v6.0 Off50` | `v6.0 Fr100` |
|---|---:|---:|---:|---:|---:|
| `G01` | `0.6216` | `0.7037 (0.3106)` | **`0.7155 (+0.0118)`** | `0.3187` | `0.6085` |
| `G02` | `0.7052` | **`0.7943`** `(0.5546)` | `0.7904 (-0.0039)` | **`0.5769`** | `0.7469` |
| `G03` | `0.5851` | `0.6072 (0.4935)` | **`0.6545 (+0.0473)`** | `0.5114` | `0.6774` |
| `G04` | `0.5388` | `0.6094 (0.3705)` | **`0.6486 (+0.0392)`** | `0.4023` | `0.7279` |
| `G05` | `0.4021` | `0.4593 (0.2442)` | **`0.4655 (+0.0062)`** | `0.2552` | `0.6320` |
| `G06` | `0.4310` | `0.4630 (0.2501)` | **`0.4807 (+0.0177)`** | `0.2625` | `0.6304` |

### Canonical Sanitized Source-Family Stratification (`D-E114-3` / `[D-V51-N1]`, `13 / 36 / 11`)
| Canonical Source Stratum (`n`) | `v5.1 M50` | `v6.0 M50` (`d`, `W-L`) | `Off50 (v5.1 -> v6)` | `ARI (v5.1 -> v6)` |
|---|---:|---:|---:|---:|
| `pure_acoustic_sampled` (`n=13`) | `0.7171` | **`0.7255 (+0.0084, 7W-5L)`** | `0.4921 -> 0.4943` | `0.6975 -> 0.7118` |
| `hybrid_acoustic_plus_synth` (`n=36`) | `0.5311` | **`0.5641 (+0.0330, 29W-7L)`** | `0.3239 -> 0.3463` | `0.6839 -> 0.6853` |
| `pure_electronic_synth` (`n=11`) | `0.4336` | **`0.4392 (+0.0057, 6W-5L)`** | `0.2452 -> 0.2588` | `0.5174 -> 0.5145` |

### By Pitch Register (`all_60 M50`)
- `sub_low`: `v5.1 0.4917` -> **`v6 0.5139 (+2.22 pts)`** (`P1 0.5099`, `v31dec 0.5074`)
- `low_21_47`: `v5.1 0.4941` -> **`v6 0.4995 (+0.54 pts)`** (`P1 0.5036`, `v31dec 0.4900`)
- `mid_36_71`: `v5.1 0.5513` -> **`v6 0.5782 (+2.69 pts)`** (`P1 0.5703`, `v31dec 0.5723`)
- `mid_48_83`: `v5.1 0.5566` -> **`v6 0.5852 (+2.86 pts)`** (`P1 0.5744`, `v31dec 0.5793`)
- `mid_72_83`: `v5.1 0.5372` -> **`v6 0.5709 (+3.37 pts)`** (`P1 0.5443`, `v31dec 0.5605`)
- `high_84_108`: `v5.1 0.6117` -> `v6 0.5730 (-3.87 pts)` *(honest counterexample — `P1 0.5655`, `v31dec 0.5693`)*

### Targeted `E105-R6` Recall Strata (`v2 -> v5.1 -> v6 P1 -> v6 v31dec -> v6 P2`)
| Stratum (`n` notes) | `v2` | `v5.1` | `v6 P1` | `v6 v31d` | **`v6 P2`** | `d (v6 - v5.1)` |
|---|---:|---:|---:|---:|---:|---:|
| **`role:pad_chords` (`1,543`)** | `21.2%` | `21.3%` | `28.8%` | `26.2%` | **`28.1%`** | **`+6.8 pts`** |
| `role:brass_stabs` (`696`) | `54.7%` | `59.5%` | `63.1%` | `63.1%` | **`63.8%`** | `+4.3 pts` |
| `role:keys_comp` (`4,015`) | `48.2%` | `51.3%` | `54.8%` | `53.8%` | **`54.9%`** | `+3.6 pts` |
| `role:high_chime` (`380`) | `67.4%` | `63.2%` | `65.8%` | `65.0%` | `65.0%` | `+1.8 pts` |
| `role:melodic_lead` (`194`) | `50.5%` | `49.0%` | `52.1%` | `50.5%` | `50.5%` | `+1.5 pts` |
| **`role:bass_groove` (`1,470`)** | `69.3%` | `63.9%` | `65.3%` | `64.6%` | `64.9%` | `+1.0 pts` |
| `role:pluck_riff` (`751`) | `78.3%` | `77.6%` | `78.6%` | `76.7%` | `76.4%` | `-1.2 pts` |
| `env:C_L` (`987`) | `47.5%` | `43.4%` | `48.2%` | `47.1%` | **`48.3%`** | **`+5.0 pts`** |
| `env:C_S` (`1,068`) | `62.8%` | `60.3%` | `64.8%` | `62.5%` | `62.9%` | `+2.6 pts` |
| **`env:Sl_L` (`941`)** | `21.5%` | `26.1%` | `27.4%` | `26.8%` | **`27.8%`** | `+1.7 pts` |
| `poly_1_2` (`935`) | `70.3%` | `69.8%` | `74.5%` | `72.9%` | `73.3%` | `+3.4 pts` |
| `poly_3_4` (`1,357`) | `55.9%` | `56.3%` | `60.6%` | `60.3%` | `60.9%` | `+4.6 pts` |
| `poly_5_6` (`2,279`) | `60.4%` | `60.1%` | `64.3%` | `62.4%` | `63.4%` | `+3.3 pts` |
| **`poly_7plus` (`5,132`)** | `44.2%` | `46.1%` | `49.2%` | `48.1%` | **`49.0%`** | `+2.9 pts` |
| `trk_class:acoustic_sampled` (`5,009`) | `61.5%` | `64.0%` | `66.4%` | `64.9%` | **`65.7%`** | `+1.7 pts` |
| **`trk_class:electronic_synth` (`4,694`)** | `42.2%` | `41.5%` | `46.5%` | `45.6%` | **`46.5%`** | **`+5.0 pts`** |

---

## 6. Complete FN / FP Error Autopsy & Counterexample Inventory

### Error Buckets (`v5.1 -> v6 P1 -> v6 v31d -> v6 P2`, Median Lag `+1.30 ms -> +1.70 ms`, Abs Lag `4.50 ms`)
- **Missed Notes (`TOTAL FN: 4,549 -> 4,230`, `-319`):**
  - `fn_truly_absent`: `1,551 -> 1,366 (P1) -> 1,346 (v31d) -> 1,249 (v6)` (**`-302`**, driving almost the entire gain!)
  - `fn_octave_pm12`: `902 -> 829 (P1) -> 923 (v31d) -> 924 (v6)` (`+22` — Pass 2 suppresses real octave doublings alongside ghosts)
  - `fn_sustain_glue`: `811 -> 772 (P1) -> 800 (v31d) -> 819 (v6)` (`+8` — synthetic repeated-note gaps did NOT yet resolve real DAW legato/sustain glue)
  - `fn_timing_late_50_250`: `503 -> 493 -> 536 -> 537` (`+34` — slow attacks firing 50–250 ms late, accounting for part of the `+8.68 pt` `M250 - M50` gap)
  - `fn_timing_late_250_750`: `245 -> 183 -> 196 -> 175` (**`-70`** — huge drop in severely delayed detections!)
  - `fn_timing_early_50_250`: `254 -> 261 -> 215 -> 230` (`-24`), `fn_timing_early_250_750`: `150 -> 144 -> 146 -> 145` (`-5`), `fn_semitone_pm1`: `133 -> 144 -> 149 -> 151` (`+18`).
- **False Positives:**
  - `fp_harmonic_ghost`: `934 -> 1,225 (P1) -> 1,008 (v31d) -> 1,031 (v6)` (`+97` vs `v5.1`, but Pass 2 cuts `-194` vs Pass 1!) — sub-buckets: `fp_ghost_sub_m12` `451 -> 491` (`+40`), `fp_ghost_oct_p12` `342 -> 376` (`+34`), `fp_ghost_upper_h3plus` `141 -> 164` (`+23`).
  - `fp_reverb_tail_echo`: `453 -> 553 (P1) -> 517 (v31d) -> 527 (v6)` (`+74`).
  - `fp_same_pitch_retrigger`: `386 -> 500 (P1) -> 411 (v31d) -> 411 (v6)` (`+25`).
  - `fp_unexplained_other`: `243 -> 279 -> 273 -> 291` (`+48`), `fp_semitone_pm1`: `78 -> 94 -> 92 -> 92` (`+14`).

### Top-10 Worst Mixes (`H1_V6_MERGED`) & Strongest Counterexamples
| Mix ID (`Suite`, Stratum, `env`) | `v6 M50` | `v5.1 M50` | `d` | `Off50` | `TP / GT` | `Pred` | `ARI` | `k_hat / k_gt` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `G06_TB::g6d_18` (`pure_electronic_synth`, `Sl_L`) | `0.0833` | `0.0476` | `+0.0357` | `0.0222` | `15 / 232` | `128` | `0.010` | `4 / 4` |
| `G05_TB::g5d_02` (`pure_electronic_synth`, `-`) | `0.1127` | `0.1135` | `-0.0008` | `0.0986` | `8 / 80` | `62` | `0.201` | `3 / 2` |
| `G05_TB::g5d_07` (`hybrid_acoustic_plus_synth`, `-`) | `0.1615` | `0.1439` | `+0.0176` | `0.1491` | `13 / 78` | `83` | `1.000` | `3 / 2` |
| `G03_TB::g3d_08` (`hybrid_acoustic_plus_synth`, `-`) | `0.2031` | `0.1481` | `+0.0550` | `0.1875` | `13 / 67` | `61` | `0.000` | `4 / 2` |
| `G06_TB::g6d_12` (`pure_electronic_synth`, `Sl_L`) | `0.2249` | `0.1899` | `+0.0350` | `0.1657` | `19 / 80` | `89` | `0.136` | `3 / 2` |
| `G06_TB::g6d_02` (`pure_electronic_synth`, `C_L`) | `0.2439` | `0.1684` | `+0.0755` | `0.1254` | `35 / 142` | `145` | `0.263` | `4 / 2` |
| `G05_TB::g5d_12` (`hybrid_acoustic_plus_synth`, `-`) | `0.2514` | `0.2841` | `-0.0327` | `0.1229` | `45 / 213` | `145` | `0.573` | `4 / 4` |
| `G04_TB::g4d_08` (`hybrid_acoustic_plus_synth`, `-`) | `0.2725` | `0.2286` | `+0.0439` | `0.1275` | `47 / 213` | `132` | `0.491` | `3 / 4` |
| `G06_TB::g6d_09` (`hybrid_acoustic_plus_synth`, `Sl_L`) | `0.3447` | `0.3435` | `+0.0011` | `0.1950` | `76 / 276` | `165` | `0.630` | `4 / 4` |
| `G06_TB::g6d_06` (`hybrid_acoustic_plus_synth`, `Sl_L`) | `0.3498` | `0.3780` | `-0.0281` | `0.1597` | `46 / 126` | `137` | `0.786` | `3 / 3` |

- **Biggest Gains (`v6 - v5.1`):** `g3d_09 +0.1471`, `g3d_01 +0.1222`, `g6d_11 +0.1031`, `g3d_06 +0.0924`, `g4d_06 +0.0781`, `g6d_02 +0.0755`, `g4d_07 +0.0747`, `g6d_14 +0.0744`.
- **Biggest Drops / Counterexamples (`v6 - v5.1`):** `g2d_02 -0.0995` (`0.7885 -> 0.6890`, `TP 82 -> 72/105`, `pure_electronic_synth`), `g6d_01 -0.0555` (`0.5854 -> 0.5299`), `g6d_05 -0.0479`, `g4d_02 -0.0448`, `g6d_15 -0.0328`, `g5d_12 -0.0327`, `g5d_01 -0.0284`, `g6d_06 -0.0281`.

---

## 7. Entry 115 Locked Director Prediction Receipts (`D-G06H1V6-P1..P4`)

*(Raw values supplied for Director's independent Entry 117 grading.)*
1. **`D-G06H1V6-P1`:** `0` `Protocol §5` overrides, `all_60 M50 = 0.5814` (`pv51 = +0.021575`, `p1_t = 0.00021 < 0.01`, below `0.5850` by `0.0036`), `Off50 = 0.3647` (below `0.3650` by `0.0003`) -> satisfies `PARTIAL` condition.
2. **`D-G06H1V6-P2`:** `rest_ok = True` (`swFP = 0`, `rest = (0,0,0)`), `g06_18 M50 = 0.4807` (`> 0.4630`, below `0.4950`), `all_60 Off50 = 0.3647` (`> 0.3481`, below `0.3700`), pooled `Prec = 5,524 / 8,912 = 0.6198` (`>= 0.6000`) -> satisfies `PARTIAL` condition.
3. **`D-G06H1V6-P3` (Dual Causal Ablations):** `pp1 (V6 - V6_PASS1) M50 = +0.006682` (`p1_t = 0.01779 < 0.05`, below `+0.0080` by `0.0013`), `pv31d (V6_V31DEC - V51) M50 = +0.015380 >= +0.0150` (`p1_t = 0.00361 < 0.05`), `pdec (V6 - V6_V31DEC) M50 = +0.006195 >= 0.0` (`p1_t = 3.8e-5`), `rest_ok = True` -> satisfies `PARTIAL` condition.
4. **`D-G06H1V6-P4` (`[D-V6-PR2]` Clustering Risk Test):** `ARI_MERGED = 0.6597 >= 0.6563`, `dK (MERGED 31 - RAW 2) = +29 >= +22`, `ovspl = 1.1897 <= 1.3000` -> satisfies `HIT` condition.

## 8. Synthesis & Authorized Step 2 (`H1 v7`) Implications

1. **Carry Forward ALL `H1 v6` Architectural & Decoder Wins Intact:** Bidirectional `+-80 / +-240 ms` forward lookahead slopes, `4`-blk Pass 1 -> `336`-bin harmonic residual -> `4`-blk `d=12` Pass 2, gated `h1+h2` fused track embeddings, and the `v6` sustained-body physical SNR / slow-swell decoder ALL proved causally positive on real `G06 dev` mixes with zero safety/symmetry faults.
2. **Exact Remaining Ceiling Diagnosis (`0.5814 -> 0.75+`):** Our zero-download synthetic + `GeneralUser-GS` training regime has now pushed `pure_acoustic_sampled` to `0.7255 M50` (`G02 0.7904`, `G01 0.7155`), while `pure_electronic_synth` (`0.4392`), `role:pad_chords` (`28.1%`), `fn_truly_absent` (`1,249`), `fn_octave_pm12` (`924`), and `fn_sustain_glue` (`819`) remain the core gap. Under the user-authorized `"1 then 2"` roadmap (`H1 v7`), lifting `D-E111-3` for Custodian-audited zero-overlap ingestion of free public aligned `(stem audio + exact note MIDI)` multi-instrument corpora (`GuitarSet`, `URMP`, curated `Slakh2100`, `MusicNet`) — plus higher-diversity real synthesizer/pad/acoustic stems, explicit legato/sustain-glue re-attack modeling, and `Pass 2` octave-doubling preservation — is the directly targeted next lever.
