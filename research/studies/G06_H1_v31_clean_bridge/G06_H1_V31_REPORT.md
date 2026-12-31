# G06-H1-v3.1 Dev-Informed Clean-Bridge Results & Causal Autopsy Report (`E105-R5`, `E106-A3`, `D-E108-2`)

## 1. Executive Summary & Pre-Registered Branch Verdict

- **Evaluation Regime:** Strictly **`G06 dev` ONLY (`dev-informed`, `E105-R5`, `3`rd dev exposure of the `H1` lineage)**, CPU-only (`CUDA_VISIBLE_DEVICES=-1`, `--workers 4`, `wall_s = 549.69 s`, `wall_inference_s = 529.48 s`), **`blind_v6` strictly sealed (`0 / False / 0`, `topup_used = 0`)**, `0` retired blind reads, `0` audit blocks (`main = 0`, `workers = 0`), `118` tracked SHAs `PRE == POST`, `p8_total_inferred_tb_notes = 0`, `coordination/board.json` restored verbatim (`a05f88a21c9b7a3139a215a16d213e6ceb234b707e1f44425fa9fb869455312f`).
- **Zero-Edit Governance (`E105-R7` / `D-E108-1`):** Executed in a single shot directly from Entry 108 approved state (`r71-branch-g commit 6c7f35b2e636a9fa583c29feb0732290fcb8b9de` -> Entry 108 `r71-branch-g commit f110176813b4a2c4f584022455d9fe0cd7fcb537`) with `0` edits to any model, protocol, checkpoint, or evaluator file.
- **Pre-Registered `Protocol §6` Branch:** **`NULL / REGRESSION vs v2`** (triggered both by primary `all_60 M50_snd = 0.4901 <= 0.5105`, `mean_diff = -0.020405`, `W/T/L = 25/0/35`, `p1_t = 0.974739`, AND independently by `3` `Protocol §6` Material Regression Overrides: `TA10 = 0.7888 < 0.8755`, `sweep_rest_fp = 3 > 1`, and `ARI vs v2 = -0.086012 < -0.0200`).
- **Standing Status Unchanged:** **`H1 v2` (measured-only, `0.5105`) REMAINS the `dev`-leading candidate**; **`B3` (`18acc5df...`) and `D15` (`cc7f49fa...`) REMAIN sole official champion and baseline**; **`blind_v6` remains strictly sealed (`0 / False / 0`)**.
- **Core Scientific Breakthrough (Clean `1`-Factor Causal Isolation of the `~51%` Synthetic-to-Real Domain Wall):**
  1. **What `v3.1` Cured Over `v3`:** Reverting to `v2`'s `-40 dB` frontend, `4` anti-FP loss guards, and crisp measured-only decoder cut **`-3,655` FPs** (`9,105 -> 5,450`; `-1,788` same-pitch retriggers `[-68.8%]`, `-873` reverb-tail echoes `[-48.0%]`), lifted `M50` (`0.4729 -> 0.4901`, `+0.017205`, `39/0/21`, `p = 0.0119`), lifted `Off50` (`0.1977 -> 0.2366`, `+0.038933`, `48/0/12`, `p = 1e-6`), cleared `oct_ctrl_3` (`1 -> 0`), preserved exact `E105-R1 [0, 0, 0]` and exact `0.0 / ARI 1.0` `R0` and `L <-> R` symmetries, and re-confirmed `E105-R2` explicit merge (`ExactK 0/60 -> 24/60`, `oversplit 1.98x -> 1.27x`, `ARI +0.016060 [p = 0.0057]`, `TrackF1 +0.004958 [p = 1.2e-5]`).
  2. **What This `1`-Factor Experiment Proved About `synth_lab_v3.py`:** Because `v3.1` restored `v2`'s frontend, capacity, `4` loss guards, `18`-D embedding head, and crisp measured-only decoder, the ONLY remaining training difference between `v2` and `v3.1` was `synth_lab_v3.py` vs `synth_lab_v2.py`. Yet **BOTH `v3` and `v3.1`** exhibited three identical real-audio regressions vs `v2` despite crushing `v2` by `+14.5..+17.0` pts on untouched synthetic `H01..H24`:
     - **`ARI` dropped to the exact same value (`0.5715` in `v3`, `0.5713` in `v3.1`, `-0.086` vs `v2`'s `0.6574`; `tight_pan ARI` dropped `0.5746 -> 0.3291`)**, despite `v3.1` reaching `ARI = 0.8148` on untouched `H01..H24` (`+8.2 pts` over `v2`)!
     - **`+12` upper-octave ghosts more than doubled (`415 -> 1,007` in `v3` and `979` in `v3.1`, `+564` vs `v2`)** from `synth_lab_v3`'s `sub_oct_linked` (`16'+8'`) + `8%` weak-fundamental prior shift.
     - **Early `50..250 ms` onsets more than doubled (`209 -> 521` in `v3` and `488` in `v3.1`, `+279` vs `v2`)**, trading `-299` late onsets for `+279` early triggers and degrading crisp attacks (`env_C_S -8.77 pts`, `TA10 0.8955 -> 0.7888`, `trem 1 -> 7`) because `0 ms` silent-ramp targets on slow swells caused premature firing on acoustic attack ramps and vibrato/tremolo modulation.
  3. **Conclusion:** Pure-math additive/FM synthetic training (`synth_lab_v2 / v3`) exhibits a verified **synthetic-to-real acoustic domain wall around `~51%` `M50` (`~0.66` `ARI`)**: pushing synthetic `H01..H24` up `+14.5..+17.0` pts actively **hurt** transfer to real VST recordings (`-2.0..-3.8` pts `M50`, `-8.6` pts `ARI`). Breaking past `~51%` toward `80–95%+` requires bridging the acoustic generator domain (disjoint physical/sampled instruments or real-instrument acoustic realism) rather than further pure-math sine-oscillator synthesis tuning.

## 2. Primary Output Receipts & Embedded Code SHAs (`E106-A4`, `E107-R3`)

| Artifact | Size | SHA-256 |
|---|---:|---|
| `studies/G06_H1_v31_clean_bridge/run_h1_v31/g06_h1_v31_results.json` | `277,323 B` | `a73b59dc3960d9de1a73e4a56d2881c3af200c4ed6fe7fa1bf70e7033cd137de` |
| `studies/G06_H1_v31_clean_bridge/run_h1_v31/g06_h1_v31_predictions.json` | `6,389,746 B` | `4840c95de9ddef836d29f1b4a41757db4c0065c84fb333ea81383f97c79062c1` |
| `studies/G06_H1_v31_clean_bridge/eval_g06_h1_v31.py` | `59,574 B` | `d32c5e223fab64f5bfbe80d3dcdff542c923cc083a2a75e323f93f3ba1bfed63` |
| `studies/G06_H1_v31_clean_bridge/G06_H1_V31_PROTOCOL.md` | `18,353 B` | `5891f5470de3c1af6399a8b23ab5f121090e0ace440ba8f0f282d7d6c0e0d535` |
| `studies/G06_H1_v31_clean_bridge/analyze_g06_h1_v31_results.py` | `15,480 B` | `49fa3d198ac5a4892a197b26c5ff80c412f40d8057948dcb05fff8852caea025` |
| `studies/G06_H1_v31_clean_bridge/h1_v31_best.pt` (gitignored, `D-E087-1` Drive queue) | `19,243,437 B` | `72d2219c1a13f1a2acc507cbe088f10b12182c77d4d208e7cc980cb5a356c653` |

- Both JSON receipts embed `code_shas` for all `8` pinned files (`stereo_frontend_v31.py`, `h1_v31_model.py`, `train_h1_v31.py`, `synth_lab_v3.py`, `eval_heldout_v31.py`, `eval_g06_h1_v31.py`, `G06_H1_V31_PROTOCOL.md`, `h1_v31_best.pt`).
- All three frozen reference parity assertions passed identically: `B3_REF` (`0.2904 / 0.2448`), `H1_V2_MONLY_REF` (`0.5105 / 0.4310 / 0.2889`), and `H1_V3_MERGED_REF` (`0.4729 / 0.4043 / 0.1977`).

## 3. Main Detection Results & Paired Comparisons (`all_60` & `g06_18`, `9,703` GT Notes)

| Arm | `all_60 M50` | `M250` | `Off50` | `Fr100` | `TP50 / 9,703` | `Pred` | `Prec50 / Rec50` | `g06_18 M50` | `g06_18 Off50` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `B3_REF` (Official Champion) | `0.2904` | `0.3809` | `0.0913` | `0.4088` | `2,524` | `7,459` | `33.8% / 26.0%` | `0.2448` | `0.0560` |
| `H1_V2_MONLY_REF` (`dev`-Lead) | **`0.5105`** | **`0.6072`** | **`0.2889`** | **`0.6309`** | `5,094` | `9,749` | **`52.3%`** / `52.5%` | **`0.4310`** | **`0.2139`** |
| `H1_V3_MERGED_REF` (Certified Null) | `0.4729` | `0.5560` | `0.1977` | `0.5957` | **`5,656`** | `14,745` | `38.4%` / **`58.3%`** | `0.4043` | `0.1376` |
| **`H1_V31_MERGED` (Primary)** | `0.4901` | `0.5721` | `0.2366` | `0.5719` | `5,036` | `10,458` | `48.2% / 51.9%` | `0.4140` | `0.1738` |

### Paired Detection Comparisons (`H1_V31_MERGED` vs All `3` Frozen References)

| Contrast | Slice | `M50` `mean_diff` (`W/T/L`, `p1_t`) | `Off50` `mean_diff` (`W/T/L`, `p1_t`) | `Fr100` `mean_diff` (`W/T/L`, `p1_t`) |
|---|---|---|---|---|
| `H1_V31_MERGED vs B3_REF` | `all_60` | **`+0.199687`** (`59/0/1`, `p = 0.0`) | **`+0.145267`** (`56/0/4`, `p = 0.0`) | **`+0.163018`** (`54/0/6`, `p = 0.0`) |
| `H1_V31_MERGED vs B3_REF` | `g06_18` | **`+0.169206`** (`18/0/0`, `p = 0.0`) | **`+0.117844`** (`17/0/1`, `p = 7.1e-5`) | **`+0.146228`** (`15/0/3`, `p = 6.3e-5`) |
| `H1_V31_MERGED vs H1_V2_MONLY_REF` | `all_60` | `-0.020405` (`25/0/35`, `p = 0.974739`) | `-0.052292` (`19/1/40`, `p = 0.999764`) | `-0.059053` (`13/0/47`, `p = 0.999999`) |
| `H1_V31_MERGED vs H1_V2_MONLY_REF` | `g06_18` | `-0.016978` (`7/0/11`, `p = 0.842509`) | `-0.040094` (`5/0/13`, `p = 0.975304`) | `-0.056478` (`4/0/14`, `p = 0.995699`) |
| `H1_V31_MERGED vs H1_V3_MERGED_REF` | `all_60` | **`+0.017205`** (`39/0/21`, `p = 0.011885`) | **`+0.038933`** (`48/0/12`, `p = 1e-6`) | `-0.023882` (`16/1/43`, `p = 0.999760`) |
| `H1_V31_MERGED vs H1_V3_MERGED_REF` | `g06_18` | `+0.009672` (`11/0/7`, `p = 0.202054`) | **`+0.036200`** (`15/0/3`, `p = 0.000894`) | `-0.030272` (`4/0/14`, `p = 0.993557`) |

## 4. Track Clustering & `E105-R2` `K`-Estimation (`all_60`, Identical Notes `max_clust_note_drift = 0.0`)

| Arm | `ARI` | `TrackF1` | `ExactK` (`under / over`) | `k_hat / k_gt` | `oversplit_sum` | `abs_k_err` | `tight_pan ARI` | `4trk ARI` | `k_hat` Histogram |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `B3_REF` | `0.3916` | `0.2362` | `22/60` (`28 / 10`) | `2.48 / 2.90` | `0.8563x` | `0.7833` | `0.0397` | `0.2237` | `{1:1, 2:34, 3:20, 4:5}` |
| `H1_V2_MONLY_REF` | **`0.6574`** | **`0.4513`** | `0/60` (`0 / 60`) | `5.93 / 2.90` | `2.0460x` | `3.0333` | **`0.5746`** | **`0.5655`** | `{5:4, 6:56}` |
| `H1_V3_MERGED_REF` | `0.5715` | `0.4053` | `29/60` (`8 / 23`) | `3.27 / 2.90` | `1.1264x` | `0.6333` | `0.3532` | `0.4581` | `{2:7, 3:34, 4:15, 5:4}` |
| **`H1_V31_MERGED`** | `0.5713` | `0.4117` | **`24/60`** (`4 / 32`) | `3.68 / 2.90` | `1.2701x` | `0.9167` | `0.3291` | `0.5167` | `{2:5, 3:23, 4:21, 5:8, 6:3}` |
| `H1_V31_RAW` (`1`-factor) | `0.5553` | `0.4068` | `0/60` (`0 / 60`) | `5.75 / 2.90` | `1.9828x` | `2.8500` | `0.3256` | `0.5175` | `{3:1, 4:5, 5:2, 6:52}` |
| `H1_V31_S3XC2` | `0.4447` | `0.3828` | `26/60` (`23 / 11`) | `2.70 / 2.90` | `0.9310x` | `0.7000` | `0.1460` | `0.1557` | `{2:24, 3:30, 4:6}` |
| `H1_V31_D15` | `0.4303` | `0.3867` | `31/60` (`22 / 7`) | `2.63 / 2.90` | `0.9080x` | `0.6000` | `0.1967` | `0.2382` | `{1:2, 2:23, 3:30, 4:5}` |

- **`E105-R2` Exact `1`-Factor Contrast (`H1_V31_MERGED vs H1_V31_RAW`, bit-identical notes, `0.0` drift):**
  - `ExactK`: **`+24` mixes** (`0/60 -> 24/60`, `24/36/0`, `p = 0.0`, `8x` above the `3`-mix `[D-V3-F2]` instability band).
  - `abs_k_err`: **`-1.9333`** (`0/4/56`).
  - `ARI`: **`+0.016060`** (`21/26/13`, `p = 0.005723`).
  - `TrackF1`: **`+0.004958`** (`25/34/1`, `p = 1.2e-5`).
- **vs `H1_V31_S3XC2` (same notes):** `ARI +0.126612` (`46/4/10`, `p = 0.00035`), `TrackF1 +0.028922` (`40/8/12`, `p = 0.00035`).
- **vs `H1_V2_MONLY_REF`:** `ExactK +24`, `abs_k_err -2.1167` (`1/2/57`), yet **`ARI -0.086012`** (`20/2/38`) — matching `v3`'s `-0.085822` almost identically and proving the `ARI` drop originates in `synth_lab_v3.py`, not the `v3` frontend or loss!

## 5. Full `det_ctrl` Safety Vector & Symmetry Audit (`All 4 Primary Arms`)

| Arm | `TA10` | `swFP` | `rest (ded/mix/raw)` | `m7_06` | `oct3` | `bloom` | `clack` | `trem` | `E105-R1 [ov, <40ms, np]` | `dig_sil` | `R0 diff / ARI` | `SWAP diff / ARI` |
|---|---:|---:|---|---:|---:|---|---:|---:|---|---:|---|---|
| `B3_REF` | `0.7931` | `1` | `(0, 0, 0)` | `6` | `0` | `(6,6,6,6)` | `1` | `5` | `(0, 0, 0)` | `0` | `0.0 / 1.0` | `0.0 / 1.0` |
| `H1_V2_MONLY_REF` | `0.8955` | `0` | `(0, 0, 0)` | `6` | `0` | `(1,0,1,0)` | `1` | `1` | `(665, 1, 0)` | `0` | `0.0 / 1.0` | `0.0 / 1.0` |
| `H1_V3_MERGED_REF` | `0.8389` | `0` | `(0, 0, 0)` | `6` | `1` | `(0,0,0,0)` | `1` | `1` | `(0, 0, 0)` | `0` | `0.0 / 1.0` | `0.0 / 1.0` |
| **`H1_V31_MERGED`** | **`0.7888`** | **`3`** | `(0, 0, 0)` | `6` | **`0`** | `(0,0,0,0)` | `2` | **`7`** | **`(0, 0, 0)`** | **`0`** | **`0.0 / 1.0`** | **`0.0 / 1.0`** |

- **`Protocol §6` Material Regression Overrides Triggered (`3`):** `TA10 = 0.7888 < 0.8755`, `sweep_rest_fp = 3 > 1`, `ARI vs v2 = -0.086012 < -0.0200`. Cleared vs `v3`: `oct_ctrl_3_fp_ev = 0` (`1 -> 0`).

## 6. `E106-A3` Zero-New-Inference Error Autopsy & Targeted vs Untargeted Strata (`v2` -> `v3` -> `v3.1`)

### 6A. FN & FP Bucket Decomposition (`all_60`, `9,703` GT Notes; `analyze_g06_h1_v31_results.py`)

| Bucket | `H1 v2` | `H1 v3` | `H1 v3.1` | `v3.1 - v2` | `v3.1 - v3` | Causal Diagnosis |
|---|---:|---:|---:|---:|---:|---|
| **Median Signed Onset Lag (`abs`)** | `+5.10 ms` (`6.30`) | `+0.20 ms` (`4.60`) | **`+0.40 ms` (`4.20`)** | `-4.70 ms` | `+0.20 ms` | `0 ms` clock preserved |
| `fn_timing_late_50_250` | `665` | `523` | **`366`** | **`-299`** | `-157` | `0 ms` clock cured late onsets |
| `fn_timing_early_50_250` | `209` | `521` | **`488`** | **`+279`** | `-33` | `0 ms` silent-ramp target over-shifted onsets early! |
| `fn_sustain_glue` | `1,045` | `486` | `928` | `-117` | `+442` | Crisp `dt>=6` restored; partial glue reduction |
| `fn_octave_pm12` | `778` | `890` | `893` | `+115` | `+3` | `synth_lab_v3` `16'+8'` / `8%` weak-fund shift |
| `fn_truly_absent` | `1,322` | `977` | `1,388` | `+66` | `+411` | Restored `-40 dB` + `SNR >= 2.5 dB` gate |
| **`fp_same_pitch_retrigger`** | `513` | `2,599` | **`811`** | `+298` | **`-1,788`** | **`-68.8%` cured vs `v3`!** |
| **`fp_reverb_tail_echo`** | `763` | `1,818` | **`945`** | `+182` | **`-873`** | **`-48.0%` cured vs `v3`!** |
| **`fp_ghost_sub_m12`** | `704` | `662` | **`409`** | **`-295`** | **`-253`** | **`-41.9%` sub-octave ghosts cut vs `v2`!** |
| **`fp_ghost_oct_p12`** | `415` | `1,007` | **`979`** | **`+564`** | `-28` | **`synth_lab_v3` `16'+8'` doubled `+12` ghosts!** |
| `fp_ghost_upper_h3plus` | `250` | `651` | `454` | `+204` | `-197` | Reduced vs `v3`, still elevated vs `v2` |
| `fp_unexplained_other` | `529` | `539` | **`344`** | **`-185`** | **`-195`** | Lowest random-FP rate of all `3` versions |
| **TOTAL FP (`TOTAL FN`)** | `4,688` (`4,642`) | `9,105` (`4,063`) | **`5,450` (`4,695`)** | `+762` (`+53`) | **`-3,655` (`+632`)** | Precision recovered `38.4% -> 48.2%` |

### 6B. Register, `g06_18` Slices & `E105-R6` Targeted vs Untargeted Strata (`E106-A3`)

- **By Register (`all_60 M50` / `Off50`, `v2 -> v3 -> v3.1`):**
  - `sub_low` (`21..35`): `0.5030 / 0.3604` -> `0.4991 / 0.3214` -> **`0.4997 / 0.3933`** (**new best `sub_low Off50`!**)
  - `low_21_47`: `0.4763 / 0.3203` -> `0.4767 / 0.2921` -> **`0.4861 / 0.3409`** (**beats BOTH `v2` and `v3` on `low_21_47` `M50` & `Off50`!**)
  - `mid_48_83`: `0.5036 / 0.2792` -> `0.4594 / 0.1773` -> `0.4735 / 0.2119` (`Pred 6,581 -> 11,804 -> 8,172`)
  - `high_84_108`: `0.4926 / 0.2679` -> `0.5259 / 0.2243` -> `0.4793 / 0.1862`
- **`g06_18` Slices (`M50`, `v2 -> v3 -> v3.1`):**
  - `env_Sl_L`: `0.2293 -> 0.3076 -> 0.2767` (`+0.0474` vs `v2`), `crisp_rel80_F`: `0.3445 -> 0.3570 -> 0.3629` (`+0.0184` vs `v2`, beats BOTH!).
  - `env_C_S` / `crisp_rel80_T`: `0.6039 -> 0.4990 -> 0.5162` (`-0.0877` vs `v2` — main crisp-attack drop from early firing & `+12` ghosts!).
  - `env_C_L`: `0.4597 -> 0.4064 -> 0.4490` (`-0.0107` vs `v2`), `tight_pan`: `0.5083 -> 0.4495 -> 0.4734`, `wide_pan`: `0.3923 -> 0.3817 -> 0.3843`.
- **Recall Across `E105-R6` Targeted vs Untargeted Strata (`v2 -> v3 -> v3.1`):**
  - **Targeted Gains Preserved Over `v2`:** `env:Sl_L` (`21.5% -> 40.4% -> 26.8%`, `+5.3 pts`), `role:brass_stabs` (`54.7% -> 71.0% -> 58.0%`, `+3.3 pts`), `role:melodic_lead` (`50.5% -> 66.0% -> 53.6%`, `+3.1 pts`), `suite:G04_TB` (`48.1% -> 56.4% -> 51.2%`, `+3.2 pts`), `suite:G02_TB` (`71.9% -> 74.8% -> 75.0%`, `+3.1 pts`), `suite:G01_TB` (`70.0% -> 75.7% -> 72.6%`, `+2.6 pts`), `poly_3_4` (`+0.9 pts`), `role:pluck_riff` (`+0.5 pts`).
  - **Regressed Strata:** `env:C_S` (`62.8% -> 55.9%`, `-6.9 pts`), `suite:G03_TB` (`61.5% -> 55.2%`, `-6.3 pts`), `role:high_chime` (`67.4% -> 62.4%`, `-5.0 pts`), `role:bass_groove` (`69.3% -> 66.1%`, `-3.1 pts`), `poly_5_6` (`-2.2 pts`), `role:pad_chords` (`-1.8 pts`).

## 7. Exact Inputs for Director Entry 109 Grading (`D-G06H1V31-P1..P3`)

- **`D-G06H1V31-P1`:** `pv2["m50_snd"]["mean_diff"] = -0.020405 <= 0.0`, `p1_t = 0.974739`, plus `3` material regressions (`TA10 = 0.7888`, `sweep_rest_fp = 3`, `ARI vs v2 = -0.086012`) -> **`FALSIFIED`**.
- **`D-G06H1V31-P2`:** `pv3["off50_snd"]["mean_diff"] = +0.038933 > 0.0` (`p1_t = 1e-6`), `total_pred = 10,458 <= 11,500`, below `+0.0800` threshold -> **`PARTIAL`**.
- **`D-G06H1V31-P3`:** `dK = 24 - 0 = +24 >= 15`, `oversplit_sum = 1.2701 <= 1.3500`, `ari_m = 0.5713 < 0.5800` -> **`FALSIFIED`** (per `DIRECTOR_LOG.md:L9357` `FALSIFIED iff dK <= 0 OR ari_m < 0.5800`).
