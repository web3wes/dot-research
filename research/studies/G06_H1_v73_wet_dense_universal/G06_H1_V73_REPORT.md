# G06-H1-v7.3d (`V73D_D256_WET_DENSE_UNIV`) Exposure #8 Evaluation Report

## 1. Executive Verdict & Custody Summary

Under `G06_H1_V73_PROTOCOL.md v1.0` (`565d070b...`) and Director Entry 120 (`4d8067c7...`, `r71-branch-g` `04e536a40640a297e670c66db50fe8d6b201a3d5`), single-shot CPU-only `--workers 4` `G06 dev` Exposure `#8` (`209` temporal items) completed with `EXIT=0` (`wall_s = 1,638.12 s`, `wall_inference_s = 1,602.85 s`, `166/166` frozen SHAs `PRE==POST`, `blind_v6 = 0 / False / 0`, `topup_used = 0`, `audit_blocked_main = 0`, `audit_blocked_workers = 0`, `C:` free `45.801 -> 45.810 GB`, `board.json` verbatim `a05f88a21c9b7a3139a215a16d213e6ceb234b707e1f44425fa9fb869455312f`, `14/14` `G06` trees `__pycache__ = 0`):

- **Pre-Registered Protocol Verdict (`Protocol S5` Branch 3 — `MARGINAL GAIN` vs `H1_V6_MERGED_REF`, ZERO Material Regression Overrides):**
  - **All 5 Material Regression Override Checks CLEAR:** `E105-R1 = [0, 0, 0]`, `dig = 0`, `r0_scale_max_note_diff = 0.0` (`ARI = 1.0`), `swap_max_note_diff = 0.0` (`ARI = 1.0`), `max_clust_note_drift = 0.0`, `TA10 = 0.9165 >= 0.9061`, `swFP = 0 <= 1`, **`oct_ctrl_3_fp_ev = 0` (`v7.2`'s `1` CURED!)**, `rest = (0, 0, 0)`, `m7_06_tp = 6`, `bloom = (0, 0, 0, 0)` (cured `v6`'s `(1, 0, 1, 0)`), `trem = 2` (down from `v6`'s `4`), and `ARI = 0.6530 >= 0.6347` (`mean_diff vs v6 = -0.0067 >= -0.0250`).
  - **New All-Time `G06 dev` Detection & Track-F1 Records (`all_60`):**
    - **`all_60 M50_snd = 0.5965`** — **ALL-TIME HIGH** (`+0.0151` vs `H1_V6_MERGED_REF 0.5814`, `46W-0T-14L`, **`p1_t = 0.002134`**; **`+0.0297`** vs `H1_V72_MERGED_REF 0.5668`, `47W-0T-13L`, **`p1_t = 7e-06`**; `+0.3061` vs `B3_REF`, `60W-0T-0L`, `p = 0.0`).
    - **`all_60 M100 = 0.6383`**, **`M250 = 0.6821` (+1.39 vs `v6`, +4.00 vs `v7.2`)**, **`Fr100 = 0.6686` (+0.53 vs `v6`, +7.84 vs `v7.2`, `49W-0T-11L`, `p = 1e-05`)**, and **`TrkF1 = 0.5147`** (all-time high, beating both `v6` `0.5108` and `v7.2` `0.5084`).
    - **`prior_42 M50 = 0.6461`** (`+2.15` vs `v6` `0.6246`), **`M250 = 0.7135` (+2.01)**, **`Fr100 = 0.6830` (+0.56)**.
    - **Sweeps ALL `6/6` suites on `M50` (`G01 0.7474 [+3.19]`, `G02 0.8257 [+3.53]`, `G03 0.6789 [+2.44]`, `G04 0.6708 [+2.22, +7.82 vs v7.2]`, `G05 0.4731 [+0.76, +3.61 vs v7.2]`, `G06 0.4808 [+0.01, +2.56 vs v7.2]`) AND ALL `3/3` canonical source strata (`pure_acoustic 0.7570 [+3.15, 13-0 UNANIMOUS]`, `hybrid 0.5740 [+0.99, 26-10]`, `pure_electronic 0.4495 [+1.03, 7-4]`)!**
    - **Simultaneous Pooled Precision AND Recall Gain over `H1_V6_MERGED`:** `Prec 62.0% -> 63.5% (+1.5 pts)` AND `Rec 56.9% -> 59.5% (+2.6 pts, TP 5,524 -> 5,770 [+246 vs v6, +640 vs v7.2])`.
  - **Why Branch 3 (`MARGINAL GAIN`) Rather Than Branch 2 (`SOLID >= 0.6050`):** Missed Solid strictly by `-0.0085 M50` (`0.5965` vs `0.6050`), `Off50 = 0.3253` (`-0.0394` vs `v6` `0.3647`), and `ARI = 0.6530` (`-0.0532` vs `v7.2` `0.7061`).
  - **Standing Holds:** Under `Protocol S5` Branch 3 (subject to Director Entry 121 ruling on `dev`-lead disposition), **`B3` (`18acc5df...`) / `D15` (`cc7f49fa...`) remain sole official blind-confirmed champion/baseline**, **`blind_v6` remains strictly sealed (`0 / False / 0`, `topup_used = 0`)**, and **`D-E086-5` Drive vault remains `DEFERRED`**.

## 2. Frozen Artifact & Output Receipts

| Artifact | Size (Bytes) | SHA-256 | Hygiene |
|---|---|---|---|
| `studies/G06_H1_v73_wet_dense_universal/G06_H1_V73_PROTOCOL.md` | `15,474` | `565d070b34cfb2fd8687850654c585a36f87195176de6c643599e1b71d887b6b` | `cr=0, at=0, forb=0/34` |
| `studies/G06_H1_v73_wet_dense_universal/eval_g06_h1_v73.py` | `50,419` | `13fcb14c543a5b58b79ced29141bc263ee426b16f55864b938c49d36489f86b4` | `cr=0, at=0, forb=0/34` |
| `studies/G06_H1_v73_wet_dense_universal/analyze_g06_h1_v73_results.py` | `15,598` | `b2cca7f540e58884c0312022b7ed7467356312a5243abad072199931cbba18db` | `cr=0, at=0, forb=0/34` |
| `studies/G06_H1_v7_real_stems_universal/h1_v7_model.py` (byte-frozen) | `17,768` | `41ab21a387f713b8d1b0e8af0efbb0378692ee8887dcc31054ecee480fba2c41` | unchanged `7,642,719` params |
| `studies/G06_H1_v73_wet_dense_universal/h1_v73d_d256_best.pt` (gitignored) | `41,520,587` | `310ea2047468df43ee4422639a1760eb4798f952f13833522e0b2ec85fa24484` | `step 300`, `27/27` `D-E119-G1` |
| `studies/G06_H1_v73_wet_dense_universal/run_h1_v73/g06_h1_v73_results.json` | `507,355` | `3fa6b5848d86d38fa340dcad9e9f307c1d540cc1e80d8cfdbecfc89d4a2b431e` | `cr=0, lf=1` |
| `studies/G06_H1_v73_wet_dense_universal/run_h1_v73/g06_h1_v73_predictions.json` | `8,369,007` | `3fa09e809addf107bed15ae7d923e3ddb92a665193523ab032d38534034bf076` | `cr=0, lf=1` |
| `coordination/board.json` (unchanged verbatim) | verbatim | `a05f88a21c9b7a3139a215a16d213e6ceb234b707e1f44425fa9fb869455312f` | atomic lock/restore |

## 3. Complete 13-Arm Detection, Clustering, K-Estimation & Hijack Results (`all_60` & `g06_18`)

| Arm | `all_60 M50` | `M250` | `Off50` | `Fr100` | `TP / 9,703` | `Pred` | `Prec / Rec` | `g06_18 M50` | `ARI` | `TrkF1` | `ExK` (`u/o`) | `ovspl` | `tightARI` | `4trkARI` | `hj` | `fpdom` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `B3_REF` (official champ) | `0.2904` | `0.3809` | `0.0913` | `0.4088` | `2,524` | `7,459` | `33.8% / 26.0%` | `0.2448` | `0.3916` | `0.2362` | `22/60 (28/10)` | `0.856x` | `0.0397` | `0.2237` | `7/59` | `0.3514` |
| `H1_V2_MONLY_REF` | `0.5105` | `0.6072` | `0.2889` | `0.6309` | `5,094` | `9,749` | `52.3% / 52.5%` | `0.4310` | `0.6574` | `0.4513` | `0/60` | `2.046x` | `0.5746` | `0.5655` | - | - |
| `H1_V31_MERGED_REF` | `0.4901` | `0.5721` | `0.2366` | `0.5719` | `5,036` | `10,458` | `48.2% / 51.9%` | `0.4140` | `0.5713` | `0.4117` | `24/60` | `1.270x` | `0.3291` | `0.5167` | - | - |
| `H1_V4_MERGED_REF` | `0.5112` | `0.5910` | `0.2549` | `0.6189` | `4,733` | `8,476` | `55.8% / 48.8%` | `0.4098` | `0.6521` | `0.4495` | `22/60` | `1.241x` | `0.4998` | `0.5668` | - | - |
| `H1_V51_MERGED_REF` | `0.5598` | `0.6453` | `0.3481` | `0.6447` | `5,213` | `8,400` | `62.1% / 53.7%` | `0.4630` | `0.6563` | `0.4952` | `25/60 (0/35)` | `1.299x` | `0.4949` | `0.5857` | `6/60` | `0.3009` |
| `H1_V6_MERGED_REF` (`dev`-lead) | `0.5814` | `0.6682` | `0.3647` | `0.6633` | `5,524` | `8,912` | `62.0% / 56.9%` | `0.4807` | `0.6597` | `0.5108` | `31/60 (4/25)` | `1.190x` | `0.5683` | `0.5554` | `2/60` | `0.2222` |
| `H1_V72_MERGED_REF` | `0.5668` | `0.6421` | `0.3270` | `0.5902` | `5,130` | `7,683` | `66.8% / 52.9%` | `0.4552` | `0.7061` | `0.5084` | `41/60 (3/16)` | `1.121x` | `0.6466` | `0.6105` | `5/60` | `0.2462` |
| `H1_V73_PASS1_MERGED` | `0.5946` | `0.6727` | `0.3247` | `0.6616` | `5,880` | `9,567` | `61.5% / 60.6%` | `0.4883` | `0.6421` | `0.5079` | `27/60 (2/31)` | `1.247x` | `0.4563` | `0.5268` | `2/60` | `0.2166` |
| `H1_V73_V31DEC_MERGED` | `0.5935` | `0.6775` | `0.3246` | `0.6675` | `5,723` | `8,996` | `63.6% / 59.0%` | `0.4774` | `0.6413` | `0.5092` | `28/60 (4/28)` | `1.213x` | `0.4811` | `0.5485` | `2/60` | `0.2085` |
| **`H1_V73_MERGED` (Primary)** | **`0.5965`** | **`0.6821`** | **`0.3253`** | **`0.6686`** | **`5,770`** | **`9,081`** | **`63.5% / 59.5%`** | **`0.4808`** | **`0.6530`** | **`0.5147`** | **`28/60 (5/27)`** | **`1.178x`** | **`0.4864`** | **`0.5558`** | **`2/60`** | **`0.2244`** |
| `H1_V73_RAW` (`0.0` drift) | `0.5965` | `0.6821` | `0.3253` | `0.6686` | `5,770` | `9,081` | `63.5% / 59.5%` | `0.4808` | `0.6435` | `0.5076` | `3/60 (0/57)` | `1.868x` | `0.4817` | `0.5420` | `2/60` | `0.3231` |
| `H1_V73_S3XC2` (`0.0` drift) | `0.5965` | `0.6821` | `0.3253` | `0.6686` | `5,770` | `9,081` | `63.5% / 59.5%` | `0.4808` | `0.4156` | `0.4565` | `27/60 (27/6)` | `0.839x` | `0.0770` | `0.1351` | `4/58` | `0.1389` |
| `H1_V73_D15` (`0.0` drift) | `0.5965` | `0.6821` | `0.3253` | `0.6686` | `5,770` | `9,081` | `63.5% / 59.5%` | `0.4808` | `0.4467` | `0.4635` | `31/60 (23/6)` | `0.879x` | `0.2239` | `0.2416` | `4/59` | `0.1447` |

- **Additional `all_60` diagnostics (`v6.0 -> v7.2 -> v7.3d`):** `m100_snd = 0.6304 -> 0.6026 -> 0.6383`, `density_micro = 0.9185 -> 0.7918 -> 0.9359`, `id_switches_snd = 901 -> 661 -> 1,055`, `p8_total_inferred_tb_notes = 0`, `max_clust_note_drift = 0.0` across all `4` clustering arms. `g06_18` env slices (`v6 -> v7.3d`): **`env_C_S = 0.6297 -> 0.6559 (+2.62)`**, **`env_C_L = 0.4998 -> 0.5129 (+1.31)`**, `env_Sl_L = 0.3125 -> 0.2736 (-3.89)`.

## 4. Paired Comparisons & Dual Zero-Extra-Pass Causal Ablations (`all_60`)

### Detection (`paired_det`)
| Comparison | `M50_snd` (`W-T-L`, `p1_t`) | `Off50_snd` (`W-T-L`, `p1_t`) | `Fr100_snd` (`W-T-L`, `p1_t`) |
|---|---:|---:|---:|
| **`H1_V73_MERGED` vs `H1_V6_MERGED_REF`** | **`+0.0151`** (`46-0-14`, **`p=0.0021`**) | `-0.0394` (`20-0-40`, `p=0.9994`) | **`+0.0053`** (`35-0-25`, `p=0.1299`) |
| **`H1_V73_MERGED` vs `H1_V72_MERGED_REF`** | **`+0.0297`** (`47-0-13`, **`p=7e-6`**) | `-0.0017` (`29-0-31`, `p=0.5606`) | **`+0.0784`** (`49-0-11`, **`p=1e-5`**) |
| `H1_V73_MERGED` vs `H1_V51_MERGED_REF` | `+0.0367` (`47-0-13`, `p=3e-6`) | `-0.0229` (`25-0-35`, `p=0.9588`) | `+0.0240` (`44-0-16`, `p=0.00015`) |
| `H1_V73_MERGED` vs `H1_V4_MERGED_REF` | `+0.0853` (`55-0-5`, `p=0.0`) | `+0.0704` (`43-0-17`, `p=2e-6`) | `+0.0498` (`47-0-13`, `p=1e-6`) |
| `H1_V73_MERGED` vs `H1_V31_MERGED_REF` | `+0.1064` (`50-0-10`, `p=0.0`) | `+0.0887` (`46-0-14`, `p=0.0`) | `+0.0968` (`54-0-6`, `p=0.0`) |
| `H1_V73_MERGED` vs `H1_V2_MONLY_REF` | `+0.0860` (`54-0-6`, `p=0.0`) | `+0.0364` (`40-0-20`, `p=0.0110`) | `+0.0377` (`45-0-15`, `p=9.1e-5`) |
| `H1_V73_MERGED` vs `B3_REF` | `+0.3061` (`60-0-0`, `p=0.0`) | `+0.2340` (`59-0-1`, `p=0.0`) | `+0.2598` (`59-0-1`, `p=0.0`) |
| **Decoder Ablation (`V73_MERGED` vs `V73_V31DEC`)** | **`+0.0030`** (`34-5-21`, **`p=0.0084`**) | `+0.0007` (`21-9-30`, `p=0.2028`) | `+0.0012` (`29-6-25`, `p=0.2156`) |
| **Pure Model Ablation (`V73_V31DEC` vs `V6_MERGED`)** | **`+0.0121`** (`42-1-17`, **`p=0.0147`**) | `-0.0401` (`21-0-39`, `p=0.9995`) | `+0.0042` (`34-0-26`, `p=0.2050`) |
| **Pass-2 Causal Ablation (`V73_MERGED` vs `V73_PASS1`)** | **`+0.0019`** (`40-0-20`, `p=0.2942`) | `+0.0005` (`32-0-28`, `p=0.4416`) | **`+0.0070`** (`43-1-16`, **`p=0.0107`**) |

### Clustering (`clust_paired`, `all_60`)
| Comparison | `ARI_snd` (`W-T-L`, `p1_t`) | `TrkF1_snd` (`W-T-L`, `p1_t`) | `ExactK` (`W-T-L`, `p1_t`) |
|---|---:|---:|---:|
| `H1_V73_MERGED` vs `H1_V73_RAW` | **`+0.0095`** (`27-20-13`, `p=0.0132`) | **`+0.0070`** (`31-28-1`, `p=2e-6`) | **`+25` (`+0.417`, `25-35-0`, `p=0.0`)** |
| `H1_V73_MERGED` vs `H1_V73_V31DEC` | **`+0.0117`** (`26-18-16`, `p=0.0278`) | **`+0.0055`** (`34-4-22`, `p=0.0222`) | `0` (`6-48-6`) |
| `H1_V73_MERGED` vs `H1_V73_PASS1` | `+0.0109` (`28-13-19`, `p=0.1391`) | `+0.0068` (`37-1-22`, `p=0.0796`) | `+1` (`8-45-7`) |
| `H1_V73_MERGED` vs `H1_V73_S3XC2` | `+0.2374` (`46-7-7`, `p=0.0`) | `+0.0582` (`43-7-10`, `p=0.0`) | `+1` (`11-39-10`) |
| `H1_V73_MERGED` vs `H1_V73_D15` | `+0.2063` (`48-6-6`, `p=0.0`) | `+0.0512` (`44-7-9`, `p=0.0`) | `-3` (`7-43-10`) |
| `H1_V73_MERGED` vs `H1_V6_MERGED_REF` | `-0.0067` (`27-9-24`, `p=0.6537`) | `+0.0038` (`39-0-21`, `p=0.3205`) | `-3` (`7-43-10`) |
| `H1_V73_MERGED` vs `H1_V72_MERGED_REF` | `-0.0532` (`17-11-32`, `p=0.9652`) | `+0.0063` (`36-0-24`, `p=0.2441`) | `-13` (`4-39-17`, `p=0.9982`) |

## 5. Full Safety Vector & Register Profile

| Arm | `TA10` | `swFP` | `rest (d,m,r)` | `m7_06` | `oct3` | `bloom` | `clack` | `trem` | `R1` | `dig` | `r0` | `swap` |
|---|---:|---:|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `H1_V6_MERGED_REF` | `0.9261` | `0` | `(0,0,0)` | `6` | `0` | `(1,0,1,0)` | `1` | `4` | `(0,0,0)` | `0` | `0.0` | `(0.0,0)` |
| `H1_V72_MERGED_REF` | `0.9125` | `0` | `(0,0,0)` | `6` | `1` | `(0,0,0,0)` | `1` | `4` | `(0,0,0)` | `0` | `0.0` | `(0.0,0)` |
| `H1_V73_PASS1_MERGED` | `0.9296` | `0` | `(0,0,0)` | `6` | `0` | `(0,0,0,0)` | `1` | `2` | `(0,0,0)` | `0` | `0.0` | `(0.0,0)` |
| `H1_V73_V31DEC_MERGED` | `0.9154` | `0` | `(0,0,0)` | `6` | `0` | `(0,0,0,0)` | `1` | `2` | `(0,0,0)` | `0` | `0.0` | `(0.0,0)` |
| **`H1_V73_MERGED`** | **`0.9165`** | **`0`** | **`(0,0,0)`** | **`6`** | **`0`** | **`(0,0,0,0)`** | **`1`** | **`2`** | **`(0,0,0)`** | **`0`** | **`0.0`** | **`(0.0,0)`** |

- **Register `M50` (`v6.0 -> v7.2 -> v7.3d`):** `sub_low 0.5139 -> 0.5180 -> 0.5215`, `low_21_47 0.4995 -> 0.4956 -> 0.5168 (+1.73)`, `mid_36_71 0.5782 -> 0.5481 -> 0.5902 (+1.20)`, `mid_48_83 0.5852 -> 0.5576 -> 0.5977 (+1.25)`, `mid_72_83 0.5709 -> 0.5704 -> 0.5950 (+2.41)`, `high_84_108 0.5730 -> 0.5669 -> 0.5652 (-0.78)`.

## 6. Canonical `13 / 36 / 11` Source Stratification (`D-E114-3`), Suites, & Entry 119 Defect Audit

| Stratum / Suite | `n` | `v6.0` | `v7.2` | **`v7.3d`** | `d vs v6` | `d vs v7.2` | `W-L vs v6` | `Off50 (v6->v7.3d)` | `ARI (v6/v7.2->v7.3d)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`pure_acoustic_sampled`** | `13` | `0.7255` | `0.7299` | **`0.7570`** | **`+0.0315`** | **`+0.0271`** | **`13-0`** | `0.4943 -> 0.4550` | `0.7118 / 0.7233 -> 0.6983` |
| **`hybrid_acoustic_plus_synth`** | `36` | `0.5641` | `0.5412` | **`0.5740`** | **`+0.0099`** | **`+0.0328`** | **`26-10`** | `0.3463 -> 0.3102` | `0.6853 / 0.7273 -> 0.6861` |
| **`pure_electronic_synth`** | `11` | `0.4392` | `0.4249` | **`0.4495`** | **`+0.0103`** | **`+0.0246`** | **`7-4`** | `0.2588 -> 0.2103` | `0.5145 / 0.6165 -> 0.4910` |
| `G01_TB` | `6` | `0.7155` | `0.7351` | **`0.7474`** | `+0.0319` | `+0.0123` | - | `0.3187 -> 0.1886` | - |
| `G02_TB` | `6` | `0.7904` | `0.8171` | **`0.8257`** | `+0.0353` | `+0.0086` | - | `0.5769 -> 0.5209` | - |
| `G03_TB` | `12` | `0.6545` | `0.6655` | **`0.6789`** | `+0.0244` | `+0.0134` | - | `0.5114 -> 0.5019` | - |
| `G04_TB` | `6` | `0.6486` | `0.5926` | **`0.6708`** | `+0.0222` | **`+0.0782`** | - | `0.4023 -> 0.3852` | - |
| `G05_TB` | `12` | `0.4655` | `0.4370` | **`0.4731`** | `+0.0076` | `+0.0361` | - | `0.2552 -> 0.2089` | - |
| `G06_TB` | `18` | `0.4807` | `0.4552` | **`0.4808`** | `+0.0001` | `+0.0256` | - | `0.2625 -> 0.2236` | - |

### Entry 119 Defect & `E105-R6` Audit (`v6.0 -> v7.2 -> v7.3d P1 -> v7.3d P2`)
- **Cured Entry 119 Recall & Lag Defects:**
  - `fn_truly_absent`: `1,249 (v6) -> 2,253 (v7.2) -> 1,067 (v7.3d)` (**`-1,186` vs `v7.2`, `-182` vs `v6`**).
  - `fn_octave_pm12`: `924 -> 873 -> 778` (**`-146` vs `v6`**); `fn_semitone_pm1`: `151 -> 124 -> 100` (**`-51` vs `v6`**).
  - `fp_harmonic_ghost`: `1,031 -> 747 -> 956` (`-75` vs `v6`); `fp_unexplained_other`: `291 -> 186 -> 229` (`-62` vs `v6`).
  - `LAG (ms)`: `+1.70 (v6) -> +7.10 (v7.2) -> +2.90 ms (v7.3d)` (`-4.20 ms` cured, `abs = 4.40 ms`, zero negative overshoot).
  - `oct_ctrl_3_fp_ev`: `1 (v7.2) -> 0 (v7.3d)` across all 3 inferred arms (`P1`, `V31DEC`, `MERGED`).
  - Dense/wet recall jumps vs `v7.2` (and vs `v6`): `env:C_L 40.9% -> 50.9% (+9.9 vs v7.2, +2.5 vs v6)`, `env:C_S 62.6% -> 66.4% (+3.7 / +3.5)`, `brass_stabs 53.9% -> 64.2% (+10.3 / +0.4)`, `keys_comp 50.2% -> 59.7% (+9.4 / +4.8)`, `poly_7plus 43.6% -> 51.2% (+7.7 / +2.2)`, `pad_chords 19.7% -> 26.2% (+6.5 / -1.8)`, `env:Sl_L 18.0% -> 23.9% (+6.0 / -3.9)`, `electronic_synth 40.8% -> 47.8% (+7.1 / +1.3)`, `acoustic_sampled 63.1% -> 69.3% (+6.2 / +3.6)`.
- **Three Newly Exposed Zero-Audio Causal Root Causes (Explaining `Off50`, `ARI`, & `Sl_L`):**
  1. **Stretched Acoustic-Tail Offsets (`MAESTRO CC 64` + `GuitarSet w_fr_neg=2.2`) Drive `Off50` Loss AND `fn_sustain_glue` AND `ARI` Tail Pollution:** On `g06_18 4trk`, `mean_pred_poly` rose from `7.71` (`v6`) to **`9.61`** (`frac_pred_ge8 = 54.6% -> 81.2%`); `G01 Off50` dropped `0.3187 -> 0.1886 (-13.0 pts)`; `fn_sustain_glue` jumped `819 (v6) / 492 (v7.2) -> 969 (v7.3d)`. Holding frames open across natural piano/guitar release tails simultaneously ruins strict MIDI `Off50`, glues same-pitch re-attacks into held notes (`+150` `fn_sustain_glue`), AND pollutes `h1_v7_model.py` inference track embeddings!
  2. **Train-vs-Inference Embedding Pooling Mismatch Caused `ARI` Drop (`0.7061 -> 0.6530`, `ExK 41 -> 28/60`, `id_switches 661 -> 1,055`):** `train_h1_v73_offline.py:L308` capped training `emb` pooling to `<= 1.2 s` (`f0 + 120`), leaving embedding vectors beyond `1.2 s` unsupervised, whereas byte-frozen `h1_v7_model.py` pools embeddings over the **entire predicted note `[f0:f1]`** at inference time — directly colliding with stretched tails on long pad/pedal notes!
  3. **Pass-2 Over-Suppression on `Sl_L` / `g06_18` (`P1 g06_18 M50 = 0.4883` vs `P2 0.4808`):** `H1_V73_PASS1_MERGED` achieved `TP = 5,880` (`Rec 60.6%`), `TA10 = 0.9296`, `g06_18 = 0.4883 (+0.76 over v6!)`, `Sl_L = 27.2%`, `pad_chords = 27.4%`, `poly_7plus = 52.5%`, and `electronic_synth = 49.6%`. Pass 2 cut `-486` FPs (lifting `Prec 61.5% -> 63.5%`, `all_60 M50 +0.19`, `Fr100 +0.70 p=0.0107`, `ARI +1.09`, `TrkF1 +0.68`) but suppressed `-110` real TPs concentrated in `Sl_L (-3.3%)`, `brass_stabs (-2.4%)`, `G06_TB (-2.0%)`, and `fn_sustain_glue (+98)`.

## 7. Non-Binding Self-Audit of Entry 120 Locked Predictions (`D-G06H1V73-P1..P4`)

1. **`D-G06H1V73-P1` -> `PARTIAL`:** `0` overrides and `pv6 M50 = +0.0151 > 0` (`p = 0.0021 < 0.01`), but `M50 = 0.5965 < 0.6050`, `Off50 = 0.3253 < 0.3800`, `ARI = 0.6530 < 0.6700`.
2. **`D-G06H1V73-P2` -> `PARTIAL`:** `safety_ok = True`, `pv72 M50 = +0.0297` (`p = 7e-6`, `0.0003` shy of `+0.0300`), `pv72 Fr100 = +0.0784 >= +0.0650` (`p = 1e-5`), `Prec = 0.6354 >= 0.6200`, `g06_18 M50 = 0.4808 < 0.4950`.
3. **`D-G06H1V73-P3` -> `PARTIAL`:** `pv31d = +0.0121 > 0` (`p = 0.0147`, shy of `+0.0150`), `pp1 = +0.0019 > 0` (`p = 0.294`), `pdec = +0.0030 >= 0` (`p = 0.0084`), `safety_ok = True`.
4. **`D-G06H1V73-P4` -> `PARTIAL`:** `ARI = 0.6530 >= 0.6347`, `dK = 28 - 3 = +25 > 0`, `ovspl = 1.1782 <= 1.2000`, `TrkF1 = 0.5147` (all-time high, `< 0.5300`), `ARI < 0.6900`, `dK < +28`.
- **Self-Audit Summary:** **`0` HIT · `4` PARTIAL · `0` FALSIFIED** (pending official Entry 121 Director grading).
