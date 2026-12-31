# G06-H1-v5.1 (`V51_RES2PASS`) Exposure #5 Evaluation Report (`G06 dev` ONLY)

## 1. Executive Verdict, Custody Receipts, and Pre-Registered Decision Boundary

Under Director Entry 113 (`DIRECTOR_LOG.md`, SHA `5ab7d196fd5ae3fb50a3bc03a9f3323aa4dda561213a5edddb13cc26ee0df1a8`) and frozen commit `r71-branch-g` `4b0846c149702094a924e8d35082870350408ff2`, the single-shot CPU-only `--workers 4` `G06 dev` Exposure `#5` run of **`G06-H1-v5.1` (`V51_RES2PASS`)** completed cleanly (`wall_s = 667.89 s`, `wall_inference_s = 645.33 s`, `EXIT = 0`, `n_shas_verified = 125`, `sha_pre_eq_post = True`, `0` post-ratification edits, `11/11` trees zero `__pycache__`, `coordination/board.json` verbatim `a05f88a21c9b7a3139a215a16d213e6ceb234b707e1f44425fa9fb869455312f`, `blind_v6 = 0 / False / 0`, `retired_blind = 0`, `audit_blocked_main = 0`, `audit_blocked_workers = 0`).

- **Primary Receipts:**
  - `studies/G06_H1_v5_offline_leap/run_h1_v51/g06_h1_v51_results.json` (`352,656 B`, SHA-256 `0a797cdbdf229d68df6d41446d356c7f8daa42b486be241ede11e4e58a2aead8`)
  - `studies/G06_H1_v5_offline_leap/run_h1_v51/g06_h1_v51_predictions.json` (`6,424,668 B`, SHA-256 `b45e5d172ebd0d7f79f25378f9f478d54a555b279b4ac49950f076876ee39034`)
- **Headline Real-World Result (`G06 dev`, `60` TB mixes, `9,703` GT notes):**
  - **`H1_V51_MERGED` decisively broke the `~51%` single-pass ceiling (`+4.93 pts` over `H1_V2_MONLY_REF`, `48W-0T-12L`, `p1_t = 1e-6`; `+4.87 pts` over `H1_V4_MERGED_REF`, `48W-0T-12L`, `p1_t = 0.0`) with ZERO Material Regression Overrides:**
    - `all_60 M50_snd = 0.5598` (`M250 = 0.6453`, `Off50 = 0.3481` [`+5.93 pts` vs `v2`, `p = 0.0`; `+9.33 pts` vs `v4`, `p = 0.0`], `Fr100 = 0.6447`).
    - `TP = 5,213 / 9,703` (`+119` more true notes than `v2`, `+480` more than `v4`), `Pred = 8,400` (`-1,349` fewer predictions than `v2`!), pooled `Prec = 62.06%` (`+9.81 pts` vs `v2` `52.25%`!), pooled `Rec = 53.73%` (`+1.23 pts` vs `v2`, `+4.95 pts` vs `v4`), median onset lag tightened to **`+1.30 ms`** (`abs = 4.60 ms`, vs `v2 +5.10 ms`).
    - `g06_18 M50_snd = 0.4630` (`+3.21 pts` vs `v2`, `12W-6L`, `p1_t = 0.0275`; `+5.33 pts` vs `v4`, `15W-3L`, `p1_t = 0.0017`), `g06_18 Off50 = 0.2501` (`+3.62 pts` vs `v2`, `p = 0.0074`).
    - **Perfect Safety & Symmetry Vector:** `TA10 = 0.9206` (new `H1` high, `+0.0251` vs `v2`), **`swFP = 0`**, **`rest = (0, 0, 0)`**, `m7_06 = 6`, `oct3 = 0`, `bloom = (0, 0, 0, 0)`, `clack = 1`, `R1 = [0, 0, 0]` (vs `v2` `[665, 1, 0]`), `dig_sil = 0`, `r0_scale = 0.0`, `L <-> R swap = (0.0, 0)`, `0.0` clustering note drift.
    - **Track Clustering & `E105-R2`:** `H1_V51_MERGED` hit `ARI = 0.6563` (stat. tie vs `v2` `0.6574`, `-0.0011`, `29W-2T-29L`, `p = 0.515`), **`TrkF1 = 0.4952`** (`+4.39 pts` vs `v2`, `44W-0T-16L`, `p = 3.5e-5`), **`ExK = 25/60`** (`+24` vs `H1_V51_RAW` `1/60`, `0` under-splits, `ovspl = 1.2989x` vs `RAW` `1.9655x`), beating both `S3X-C2` (`0.4508`, `+0.2055`) and `D15` (`0.4290`, `+0.2273`) on identical notes. Strikingly, internal **`H1_V51_PASS1_MERGED` achieved `ARI = 0.6823`** (new overall high; `tightARI = 0.5982`, `4trkARI = 0.6570`), exposing an immediately actionable Pass-1 embedding vs Pass-2 detection synergy!
- **Strict Pre-Registered `Protocol §5` Boundary Assessment (Exact Arithmetic, No Rounding):**
  - Material Regression Overrides triggered: **`0 / 4`** (`TA10 = 0.9206 >= 0.8755`, `swFP = 0 <= 1`, `rest = (0,0,0)`, `oct3 = 0`, `m7_06 = 6`, `R1 = [0,0,0]`, `ARI - v2 = -0.0011 >= -0.0200`).
  - **Strict `Protocol §5` Branch:** `H1_V51_MERGED` reached `all_60 M50_snd = 0.5598` (`pv2 mean_diff = +0.049303`), which sits **`0.0002` (two ten-thousandths)** below the `0.5600` (`+0.0495`) cutoff for Branch 2 (*Solid Multi-Layer Breakthrough*). Under literal unrounded pre-registered arithmetic, this falls at the top edge of **Branch 3 (*Marginal Gain*, `0.5598 < 0.5600`)**, while simultaneously clearing every other Branch 2 bar by wide margins (`p1_t = 1e-6`, `Off50 = 0.3481 >= 0.32`, `ExK = 25/60` vs `RAW 1/60`, `ovspl 1.30x` vs `1.97x`, `0` overrides). Final branch & `dev`-lead disposition rests with Director Entry 114.
  - Because `H1` lineage has prior `G06 dev` exposures (`E105-R5`), **no unseen generalization claim or automatic official champion promotion** follows from `G06 dev`; `B3` (`18acc5df...`) and `D15` (`cc7f49fa...`) remain sole official champion/baseline, `blind_v6` stays sealed (`0 / False / 0`), and `D-E086-5` vault remains `DEFERRED`.

## 2. Detection & Safety Comparison Across All 4 Frozen References + Pass-1 Causal Ablation

| Arm | `all_60 M50` | `all_60 M250` | `all_60 Off50` | `all_60 Fr100` | `TP / 9,703` (`Pred`) | `Prec` / `Rec` | `g06_18 M50` | `g06_18 Off50` | `TA10` | `swFP` | `rest (d,m,r)` | `R1 [ov,sh,np]` |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---|---|
| `B3_REF` (Champion) | `0.2904` | `0.3809` | `0.0913` | `0.4088` | `2,524` (`7,459`) | `33.8% / 26.0%` | `0.2448` | `0.0560` | `0.7931` | `1` | `(0, 0, 0)` | `[0, 0, 0]` |
| `H1_V2_MONLY_REF` | `0.5105` | `0.6072` | `0.2889` | `0.6309` | `5,094` (`9,749`) | `52.3% / 52.5%` | `0.4310` | `0.2139` | `0.8955` | `0` | `(0, 0, 0)` | `[665, 1, 0]` |
| `H1_V31_MERGED_REF` | `0.4901` | `0.5721` | `0.2366` | `0.5719` | `5,036` (`10,458`) | `48.2% / 51.9%` | `0.4140` | `0.1738` | `0.7888` | `3` | `(0, 0, 0)` | `[0, 0, 0]` |
| `H1_V4_MERGED_REF` | `0.5112` | `0.5910` | `0.2549` | `0.6189` | `4,733` (`8,476`) | `55.8% / 48.8%` | `0.4098` | `0.1815` | `0.8957` | `141` | `(14, 21, 39)` | `[0, 0, 0]` |
| `H1_V51_PASS1_MERGED` | `0.5559` | `0.6397` | `0.3468` | `0.6330` | `5,108` (`8,105`) | `63.0% / 52.6%` | `0.4606` | `0.2450` | `0.9184` | `0` | `(0, 0, 0)` | `[0, 0, 0]` |
| **`H1_V51_MERGED`** | **`0.5598`** | **`0.6453`** | **`0.3481`** | **`0.6447`** | **`5,213` (`8,400`)** | **`62.1% / 53.7%`** | **`0.4630`** | **`0.2501`** | **`0.9206`** | **`0`** | **`(0, 0, 0)`** | **`[0, 0, 0]`** |

### Full Control & Symmetry Vector (`det_ctrl`)
- `H1_V51_MERGED`: `TA10 = 0.9206`, `swFP = 0`, `rest = (0, 0, 0)`, `m7_06_tp = 6`, `oct_ctrl_3_fp_ev = 0`, `bloom = (0, 0, 0, 0)`, `clack = 1`, `trem = 6`, `E105-R1 = (0, 0, 0)`, `digital_silence = 0`, `r0_scale_max_diff = 0.0`, `lr_swap = (0.0, 0)`, `swap_min_clust_ari = 1.0`, `max_clust_note_drift = 0.0`.
- `H1_V51_PASS1_MERGED`: `TA10 = 0.9184`, `swFP = 0`, `rest = (0, 0, 0)`, `m7_06_tp = 6`, `oct_ctrl_3_fp_ev = 0`, `bloom = (0, 0, 0, 0)`, `clack = 1`, `trem = 5`, `E105-R1 = (0, 0, 0)`, `digital_silence = 0`, `r0_scale_max_diff = 0.0`, `lr_swap = (0.0, 0)`.

### Paired Detection Tests (`H1_V51_MERGED` vs References & Internal Pass-1)

| Comparison | Split | `M50` Mean Diff (`W-T-L`, `p1_t`) | `Off50` Mean Diff (`W-T-L`, `p1_t`) | `Fr100` Mean Diff (`W-T-L`, `p1_t`) |
|---|---|---|---|---|
| `H1_V51_MERGED` vs `B3_REF` | `all_60` | `+0.2694` (`60-0-0`, `p=0.0`) | `+0.2568` (`59-0-1`, `p=0.0`) | `+0.2358` (`59-0-1`, `p=0.0`) |
| `H1_V51_MERGED` vs `B3_REF` | `g06_18` | `+0.2183` (`18-0-0`, `p=0.0`) | `+0.1941` (`18-0-0`, `p=2e-6`) | `+0.1963` (`17-0-1`, `p=0.0`) |
| `H1_V51_MERGED` vs `H1_V2_MONLY_REF` | `all_60` | **`+0.0493` (`48-0-12`, `p=1e-6`)** | **`+0.0593` (`48-0-12`, `p=0.0`)** | `+0.0138` (`36-0-24`, `p=0.0915`) |
| `H1_V51_MERGED` vs `H1_V2_MONLY_REF` | `g06_18` | `+0.0321` (`12-0-6`, `p=0.0275`) | `+0.0362` (`13-0-5`, `p=0.0074`) | `-0.0065` (`9-0-9`, `p=0.6564`) |
| `H1_V51_MERGED` vs `H1_V31_MERGED_REF` | `all_60` | `+0.0697` (`47-0-13`, `p=0.0`) | `+0.1115` (`54-0-6`, `p=0.0`) | `+0.0728` (`48-0-12`, `p=0.0`) |
| `H1_V51_MERGED` vs `H1_V4_MERGED_REF` | `all_60` | **`+0.0487` (`48-0-12`, `p=0.0`)** | **`+0.0933` (`54-0-6`, `p=0.0`)** | `+0.0258` (`40-0-20`, `p=0.0010`) |
| `H1_V51_MERGED` vs `H1_V4_MERGED_REF` | `g06_18` | `+0.0533` (`15-0-3`, `p=0.0017`) | `+0.0686` (`17-0-1`, `p=5e-6`) | `+0.0198` (`11-0-7`, `p=0.0685`) |
| **`H1_V51_MERGED` vs `H1_V51_PASS1_MERGED`** | `all_60` | `+0.0039` (`31-0-29`, `p=0.1347`) | `+0.0013` (`33-1-26`, `p=0.3608`) | **`+0.0117` (`41-0-19`, `p=0.0018`)** |
| **`H1_V51_MERGED` vs `H1_V51_PASS1_MERGED`** | `g06_18` | `+0.0025` (`7-0-11`, `p=0.3735`) | `+0.0051` (`12-0-6`, `p=0.1850`) | `+0.0059` (`11-0-7`, `p=0.2523`) |

### Causal `Pass 2 - Pass 1` Breakdown (`D-E112-2` / `D-E113-3`)
- **Detection & Recall:** Pass 2 recovered **`+105` additional true notes** (`5,108 -> 5,213`, pooled `Rec: 52.64% -> 53.73%`), reduced **`fn_truly_absent` by `-148` notes (`1,699 -> 1,551`)**, lifted `Fr100` by **`+1.17 pts` (`41W-19L`, `p = 0.0018`)**, lifted **`poly >= 5` recall by `+1.2 pts` (`49.2% -> 50.4%`)**, `poly_7plus` by **`+1.3 pts` (`44.9% -> 46.1%`)**, `env:Sl_L` by **`+2.0 pts` (`24.1% -> 26.1%`)**, `keys_comp` by **`+2.6 pts` (`48.6% -> 51.3%`)**, and `brass_stabs` by **`+2.6 pts` (`56.9% -> 59.5%`)**, while slightly lowering pooled `Prec` (`63.02% -> 62.06%`, `+295` predictions, `+105` TP / `+190` FP) and leaving `all_60 M50` (`+0.0039`, `p = 0.135`) and `Off50` (`+0.0013`, `p = 0.361`) positive but under-powered.
- **Clustering Surprise (Actionable Discovery):** While Pass 2 significantly improved `ExactK` (`14/60 -> 25/60`, `+11`, `p = 0.0018`) and `TrkF1` (`0.4922 -> 0.4952`), **Pass 1's clean unsubtracted embeddings achieved `ARI = 0.6823` (`tightARI = 0.5982`, `4trkARI = 0.6570`) vs Pass 2's `ARI = 0.6563` (`-0.0260`, `tightARI = 0.4949`, `4trkARI = 0.5857`)** — demonstrating that the Pass-1 feature map preserves cleaner stereo/timbre separation than the Pass-2 residual-conditioned feature map!

## 3. Track Clustering & `E105-R2` K-Estimation (`all_60` & `g06_18` Slices)

| Arm | `all_60 ARI` | `TrkF1` | `ExactK` | `Under / Over` | `mean k_hat / k_gt` | `ovspl` | `absK` | `tightARI` | `4trkARI` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `B3_REF` | `0.3916` | `0.2362` | `22/60` | `28 / 10` | `2.48 / 2.90` | `0.86x` | `0.78` | `0.0397` | `0.2237` |
| `H1_V2_MONLY_REF` | `0.6574` | `0.4513` | `0/60` | `0 / 60` | `5.93 / 2.90` | `2.05x` | `3.03` | `0.5746` | `0.5655` |
| `H1_V31_MERGED_REF` | `0.5713` | `0.4117` | `24/60` | `-` | `3.68 / 2.90` | `1.27x` | `-` | `0.3291` | `0.5167` |
| `H1_V4_MERGED_REF` | `0.6521` | `0.4495` | `22/60` | `5 / 33` | `3.60 / 2.90` | `1.24x` | `0.90` | `0.4998` | `0.5668` |
| **`H1_V51_PASS1_MERGED`** | **`0.6823`** | `0.4922` | `14/60` | `4 / 42` | `3.80 / 2.90` | `1.31x` | `1.03` | **`0.5982`** | **`0.6570`** |
| **`H1_V51_MERGED`** | `0.6563` | **`0.4952`** | **`25/60`** | **`0 / 35`** | `3.77 / 2.90` | `1.30x` | `0.87` | `0.4949` | `0.5857` |
| `H1_V51_RAW` | `0.6462` | `0.4881` | `1/60` | `0 / 59` | `5.70 / 2.90` | `1.97x` | `2.80` | `0.4915` | `0.5844` |
| `H1_V51_S3XC2` | `0.4508` | `0.4407` | `20/60` | `33 / 7` | `2.35 / 2.90` | `0.81x` | `0.82` | `0.1622` | `0.2112` |
| `H1_V51_D15` | `0.4290` | `0.4455` | `25/60` | `27 / 8` | `2.50 / 2.90` | `0.86x` | `0.67` | `0.2423` | `0.1856` |

- Paired `H1_V51_MERGED vs H1_V51_RAW`: `ARI +0.0101` (`26W-26T-8L`, `p=0.0085`), `TrkF1 +0.0071` (`28W-31T-1L`, `p=1e-6`), `ExactK +24/60` (`24W-36T-0L`, `p=0.0`), `ovspl 1.97x -> 1.30x` (`E105-R2` cleared cleanly).
- Paired `H1_V51_MERGED vs H1_V2_MONLY_REF`: `ARI -0.0011` (`29W-2T-29L`, `p=0.515`), **`TrkF1 +0.0439` (`44W-0T-16L`, `p=3.5e-5`)**, `ExactK +25/60` (`25W-35T-0L`, `p=0.0`).

## 4. Suite-Level, Sanitized Source-Type Stratification, Worst Mixes, and Error Buckets (`D-E110-2`, `D-E113-3`)

### By Suite (`v2` -> `v4.0` -> `v5.1`)
- `G01`: `0.6216 -> 0.6291 -> 0.7037` (`+0.0821` vs `v2`, `Off50 = 0.3106`, `Fr100 = 0.6069`)
- `G02`: `0.7052 -> 0.7212 -> 0.7943` (`+0.0891` vs `v2`, `Off50 = 0.5546`, `Fr100 = 0.7202`)
- `G03`: `0.5851 -> 0.5885 -> 0.6072` (`+0.0221` vs `v2`, `Off50 = 0.4935`, `Fr100 = 0.6461`)
- `G04`: `0.5388 -> 0.5719 -> 0.6094` (`+0.0706` vs `v2`, `Off50 = 0.3705`, `Fr100 = 0.7253`)
- `G05`: `0.4021 -> 0.4011 -> 0.4593` (`+0.0572` vs `v2`, `Off50 = 0.2442`, `Fr100 = 0.6316`)
- `G06`: `0.4310 -> 0.4098 -> 0.4630` (`+0.0320` vs `v2`, `Off50 = 0.2501`, `Fr100 = 0.5998`)
- **`H1_V51_MERGED` beat BOTH `v2` AND `v4.0` on ALL `6 / 6` suites!**

### Sanitized Source-Type Stratification (`60` TB Mixes)

| Source Category | `n` | `v2 M50` | `v4 M50` | `v5.1 M50` (`d_v2`, `W-L`) | `Off50 (v2 -> v5.1)` | `ARI (v2 / v4 -> v5.1)` |
|---|---:|---:|---:|---:|---:|---:|
| `pure_acoustic_sampled` | `13` | `0.6479` | `0.6560` | **`0.7171` (`+0.0691`, `13W-0L`)** | `0.3923 -> 0.4921` | `0.6813 / 0.6601 -> 0.6975` |
| `hybrid_acoustic_plus_synth` | `36` | `0.4902` | `0.4857` | **`0.5311` (`+0.0409`, `26W-10L`)** | `0.2674 -> 0.3239` | `0.6905 / 0.7122 -> 0.6839` |
| `pure_electronic_synth` | `11` | `0.3976` | `0.3925` | **`0.4336` (`+0.0359`, `7W-4L`)** | `0.2214 -> 0.2452` | `0.5205 / 0.4460 -> 0.5174` |

### Top-10 Worst Mixes (`H1_V51_MERGED`) — All `10/10` Contain Electronic Synths

| Mix ID | Suite | Category | `env` | `v5.1 M50` | `v2 M50` (`d_v2`) | `v4 M50` | `Off50` | `TP / GT` (`Pred`) | `ARI` | `k_hat / k_gt` |
|---|---|---|---|---:|---:|---:|---:|---|---:|---|
| `G06_TB::g6d_18` | `G06_TB` | `pure_electronic_synth` | `Sl_L` | `0.0476` | `0.0690` (`-0.0213`) | `0.0756` | `0.0179` | `8/232` (`104`) | `0.182` | `5/4` |
| `G05_TB::g5d_02` | `G05_TB` | `pure_electronic_synth` | `-` | `0.1135` | `0.0727` (`+0.0407`) | `0.0915` | `0.0851` | `8/80` (`61`) | `-0.059` | `3/2` |
| `G05_TB::g5d_07` | `G05_TB` | `hybrid_acoustic_plus_synth` | `-` | `0.1439` | `0.1202` (`+0.0237`) | `0.1143` | `0.1151` | `10/78` (`61`) | `1.000` | `2/2` |
| `G03_TB::g3d_08` | `G03_TB` | `hybrid_acoustic_plus_synth` | `-` | `0.1481` | `0.0780` (`+0.0701`) | `0.1233` | `0.1185` | `10/67` (`68`) | `0.000` | `5/2` |
| `G06_TB::g6d_02` | `G06_TB` | `pure_electronic_synth` | `C_L` | `0.1684` | `0.2822` (`-0.1138`) | `0.2016` | `0.0982` | `24/142` (`143`) | `0.428` | `5/2` |
| `G06_TB::g6d_12` | `G06_TB` | `pure_electronic_synth` | `Sl_L` | `0.1899` | `0.0727` (`+0.1171`) | `0.1125` | `0.1266` | `15/80` (`78`) | `0.255` | `4/2` |
| `G04_TB::g4d_08` | `G04_TB` | `hybrid_acoustic_plus_synth` | `-` | `0.2286` | `0.2450` (`-0.0164`) | `0.1970` | `0.1016` | `36/213` (`102`) | `0.367` | `4/4` |
| `G05_TB::g5d_12` | `G05_TB` | `hybrid_acoustic_plus_synth` | `-` | `0.2841` | `0.2833` (`+0.0008`) | `0.3324` | `0.1761` | `50/213` (`139`) | `0.915` | `4/4` |
| `G06_TB::g6d_08` | `G06_TB` | `hybrid_acoustic_plus_synth` | `C_L` | `0.3284` | `0.3432` (`-0.0148`) | `0.3224` | `0.1134` | `55/219` (`116`) | `0.826` | `6/4` |
| `G06_TB::g6d_09` | `G06_TB` | `hybrid_acoustic_plus_synth` | `Sl_L` | `0.3435` | `0.3091` (`+0.0344`) | `0.3153` | `0.2165` | `73/276` (`149`) | `0.618` | `5/4` |

- **Biggest Gains (`v5.1 - v2`):** `g4d_02` (`+0.2362`, `0.593 -> 0.829`), `g2d_03` (`+0.2045`, `0.555 -> 0.760`), `g5d_05` (`+0.1949`, `0.323 -> 0.518`), `g2d_02` (`+0.1818`, `0.607 -> 0.789`, `ARI=1.000`), `g6d_03` (`+0.1750`, `0.322 -> 0.497`, `ARI=1.000`), `g4d_05` (`+0.1294`, `0.725 -> 0.854`), `g5d_01` (`+0.1240`, `0.671 -> 0.795`, `ARI=1.000`), `g6d_12` (`+0.1171`, `0.073 -> 0.190`).
- **Biggest Drops (`v5.1 - v2`):** `g3d_01` (`-0.1412`, `0.675 -> 0.534`), `g6d_02` (`-0.1138`, `0.282 -> 0.168`), `g2d_06` (`-0.0932`, `0.555 -> 0.462`), `g3d_09` (`-0.0879`, `0.491 -> 0.403`), `g2d_04` (`-0.0420`, `0.746 -> 0.704`), `g6d_07` (`-0.0363`, `0.667 -> 0.630`), `g4d_06` (`-0.0277`), `g6d_18` (`-0.0213`).

### FN & FP Error Buckets (`v2` -> `v4.0` -> `Pass 1` -> `v5.1 Pass 2`)

| Error Bucket | `v2` | `v4.0` | `v5.1 Pass 1` | `v5.1 Pass 2` | `v5.1 P2 - v2` | `P2 - P1` |
|---|---:|---:|---:|---:|---:|---:|
| `FN fn_truly_absent` | `1,322` | `1,788` | `1,699` | **`1,551`** | `+229` | **`-148`** |
| `FN fn_octave_pm12` | `778` | `807` | `830` | `902` | `+124` | `+72` |
| `FN fn_sustain_glue` | `1,045` | `1,085` | `907` | **`811`** | **`-234`** | **`-96`** |
| `FN fn_timing_late_50_250` | `665` | `445` | `469` | `503` | **`-162`** | `+34` |
| `FN fn_timing_early_50_250` | `209` | `251` | `249` | `254` | `+45` | `+5` |
| `FN fn_timing_late_250_750` | `299` | `292` | `212` | `245` | `-54` | `+33` |
| `FN fn_timing_early_250_750` | `205` | `194` | `136` | `150` | `-55` | `+14` |
| `FN fn_semitone_pm1` | `119` | `161` | `149` | `133` | `+14` | `-16` |
| **TOTAL FN** | `4,642` | `5,023` | `4,651` | **`4,549`** | **`-93`** | **`-102`** |
| `FP fp_harmonic_ghost` (sub/oct/h3+) | `1,369` (`704/415/250`) | `1,064` (`662/280/122`) | `957` (`422/396/139`) | **`934` (`451/342/141`)** | **`-435`** | `-23` |
| `FP fp_reverb_tail_echo` | `763` | `574` | `437` | **`453`** | **`-310`** | `+16` |
| `FP fp_same_pitch_retrigger` | `513` | `477` | `312` | **`386`** | **`-127`** | `+74` |
| `FP fp_unexplained_other` | `529` | `386` | `217` | **`243`** | **`-286`** | `+26` |
| `FP fp_semitone_pm1` | `136` | `113` | `64` | **`78`** | **`-58`** | `+14` |

### `E105-R6` Note-Level Recall Strata (`v2` -> `v4.0` -> `Pass 1` -> `v5.1 Pass 2`)

| Stratum | `n` GT | `v2` | `v4.0` | `Pass 1` | `v5.1 P2` | `v5.1 - v2` | `P2 - P1` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `trk_class:acoustic_sampled` | `5,009` | `61.5%` | `56.6%` | `62.3%` | **`64.0%`** | `+2.5` | `+1.7` |
| `trk_class:electronic_synth` | `4,694` | `42.2%` | `39.3%` | `41.1%` | `41.5%` | `-0.7` | `+0.4` |
| `poly5p:ge5` | `7,411` | `49.2%` | `44.4%` | `49.2%` | **`50.4%`** | `+1.2` | **`+1.2`** |
| `poly:poly_7plus` | `5,132` | `44.2%` | `39.8%` | `44.9%` | **`46.1%`** | `+1.9` | **`+1.3`** |
| `poly5p:lt5` (`poly_1_2` / `poly_3_4`) | `2,292` | `61.8%` (`70.3/55.9`) | `60.5%` | `61.2%` | `61.8%` (`69.8/56.3`) | `+0.0` | `+0.6` |
| `env:Sl_L` | `941` | `21.5%` | `21.7%` | `24.1%` | **`26.1%`** | **`+4.7`** | **`+2.0`** |
| `env:C_S` / `env:C_L` | `1,068 / 987` | `62.8% / 47.5%` | `56.4% / 41.8%` | `58.7% / 43.2%` | `60.3% / 43.4%` | `-2.5 / -4.2` | `+1.6 / +0.2` |
| `role:pad_chords` | `1,543` | `21.2%` | `21.1%` | `22.4%` | `21.3%` | `+0.1` | `-1.1` |
| `role:keys_comp` / `role:brass_stabs` | `4,015 / 696` | `48.2% / 54.7%` | `43.2% / 55.2%` | `48.6% / 56.9%` | **`51.3% / 59.5%`** | **`+3.1 / +4.7`** | **`+2.6 / +2.6`** |
| `role:bass_groove` / `role:high_chime` | `1,470 / 380` | `69.3% / 67.4%` | `63.0% / 62.6%` | `63.1% / 62.9%` | `63.9% / 63.2%` | `-5.4 / -4.2` | `+0.7 / +0.3` |
| `role:pluck_riff` / `role:melodic_lead` | `751 / 194` | `78.3% / 50.5%` | `74.8% / 43.3%` | `79.1% / 51.0%` | `77.6% / 49.0%` | `-0.7 / -1.5` | `-1.5 / -2.1` |

## 5. Entry 113 Director Pre-Run Prediction Receipt Values (For Director Entry 114 Grading)

- **`D-G06H1V51-P1`:** `0` Material Regression Overrides; `all_60 M50 = 0.5598` (`pv2 = +0.049303`, `p1_t = 1e-6`, `pv4 = +0.048650`); `Off50 = 0.3481`; `swFP = 0`; `rest = (0, 0, 0)`. (Missed `0.5600` `HIT` bar by `0.0002`.)
- **`D-G06H1V51-P2`:** `swFP = 0 <= 1`; all `rest_* == 0`; `pv4 Off50 = +0.093277` (`54W-0T-6L`, `p1_t = 0.0 < 0.005`); pooled `Prec = 0.6206 >= 0.5500`. (Meets all `HIT` criteria.)
- **`D-G06H1V51-P3` (Causal `Pass 2 - Pass 1`):** `pp1 M50 = +0.003882` (`31W-0T-29L`, `p1_t = 0.1347`), `pp1 Off50 = +0.001323` (`33W-1T-26L`, `p1_t = 0.3608`), `pp1 Fr100 = +0.011715` (`p1_t = 0.0018`), `fn_truly_absent: 1,699 -> 1,551` (`-148`). (Positive on all three; below `HIT` thresholds `+0.0050 / +0.0100`.)
- **`D-G06H1V51-P4`:** `ARI_MERGED = 0.6563` (`>= 0.6374`, `< 0.6800`; note `H1_V51_PASS1_MERGED` reached `0.6823`), `dK = 25 - 1 = +24 >= +20`, `oversplit = 1.2989x > 1.2500`.

## 6. Diagnosis of Remaining Gap Toward `80–95%+` (Why We Reached `55.98%` and Not `75%+` Yet)

1. **Acoustic-Sampled Mixes Already Crossed `71.7%` (`13/13` Wins vs `v2`, `G02 = 79.4%`, `G01 = 70.4%`), While Electronic Synths & Slow-Attack Pads Remain the Dominant Bottleneck:** `role:pad_chords` (`n=1,543`, `16%` of all notes) is still stuck at **`21.3%` recall**, and `trk_class:electronic_synth` (`n=4,694`, `48%` of all notes) sits at **`41.5%` recall** (vs `64.0%` on acoustic). Even with `80/240 ms` slow-swell slopes, `v5.1`'s onset-gated (`on_thr = 0.55`) decoder + synthetic DSP training profiles did NOT close the `21%` slow-pad onset-less note barrier (many pad chords sustain continuously with smooth `300–1200 ms` filter/amp envelopes and have NO sharp `on_prob >= 0.55` onset peak, so frame recall is much higher than onset-matched `M50`!).
2. **`fn_octave_pm12` (`902` notes) & `role:bass_groove` (`-5.4 pts` vs `v2`):** `v5.1` traded `-5.4 pts` on `bass_groove` and `+124` octave-shifted FNs (`778 -> 902`) while cutting `-253` sub-octave FPs (`704 -> 451`) — indicating overly aggressive low-register / sub-harmonic suppression from the `v5.1` training mix & fixed `on_thr = 0.55`.
3. **Pass-1 Clean Embeddings (`ARI = 0.6823`) vs Pass-2 Residual Embeddings (`ARI = 0.6563`):** Pass 2 boosted note recovery (`+105 TP`, `-148 fn_truly_absent`, `Fr100 +1.17 pts`) and `ExactK` (`14 -> 25/60`), whereas Pass 1 preserved cleaner stereo/timbre separation (`tightARI 0.5982` vs `0.4949`, `4trkARI 0.6570` vs `0.5857`). Decoupling embedding extraction to read fused Pass-1 clean + Pass-2 refined features (zero extra pass) is an immediate architectural lesson for `v6`.
