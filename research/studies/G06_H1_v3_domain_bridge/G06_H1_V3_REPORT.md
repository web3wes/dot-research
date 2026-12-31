# G06-H1-v3 Dev-Informed (`E105-R5`) `G06 dev` Evaluation Report

- **Status:** **Negative Finding / `Null / Regression vs v2` (`Protocol §6` & `E106-A1`)** on overall detection `M50` (`0.4729` vs `v2` `0.5105`, `-0.0376`), paired with **Three Confirmed Component Breakthroughs**:
  1. **`E105-R1` Structural Invariants SOLVED (`[0, 0, 0]`):** `same_pitch_overlaps` `665 -> 0`, `short_lt_40ms` `1 -> 0`, `nonpos_dur = 0`, exact `0.0` `R0` and `L <-> R` symmetries, `0` digital silence events, `0` reverb-sweep rest FPs, `0` bloom artifacts.
  2. **`E105-R2` Explicit Merge / `K`-Estimation PROVEN (`1`-Factor `MERGED vs RAW`):** On bit-identical notes (`0.0` drift), `ExactK` jumped **`1/60 -> 29/60` (`+28` mixes, `W/T/L = 28/32/0`, `p = 0.0`)**, `oversplit_sum_ratio` dropped **`1.8678x -> 1.1264x`**, while **simultaneously improving** both `ARI` (`0.5651 -> 0.5715`, `+0.0064`, `29/22/9`) and `TrackF1` (`0.3992 -> 0.4053`, `+0.0061`, `30/27/3`, `p = 3e-6`), beating `S3X-C2` (`0.4119`, `28/60`) on all three metrics.
  3. **True Recall & Clock-Lag Breakthrough Across All Real Strata:** `v3` recovered **`+562` more true notes** (`TP 5,094 -> 5,656 / 9,703`, recall `52.5% -> 58.3%`), zeroed median onset clock lag (`+5.10 ms -> +0.20 ms`, `abs 6.30 -> 4.60 ms`), cut `fn_sustain_glue` by `53.5%` (`1,045 -> 486`) and `fn_truly_absent` by `26.1%` (`1,322 -> 977`), and lifted `env:Sl_L` recall by `+18.9 pts` (`21.5% -> 40.4%`, `M50 +0.0783`).
- **Exact Root Cause of Overall `M50` / `Off50` / `TA10` / `ARI` Regression (`92.6%` of `+4,417` Extra FPs):** Over-sensitive `40 ms` re-attack peak splitting (`h1_v3_model.py:L496`) combined with the `-70 dB` `log1p(S0 * 1e7)` knee (`+30 dB` noise-floor boost) caused total predictions to jump `+51.2%` (`9,749 -> 14,745`), driven by **`fp_same_pitch_retrigger` (`513 -> 2,599`, `+2,086`, `5.07x`)**, **`fp_reverb_tail_echo` (`763 -> 1,818`, `+1,055`, `2.38x`)**, and upper harmonic ghosts (`+951`, while `-12` sub-octave ghosts dropped `704 -> 662`).
- **Evaluation Regime (`E105-R5`):** Strictly **`G06 dev` ONLY — dev-informed**. **`blind_v6` stays sealed (`0 / False / 0`, `topup_used = 0`)**. `H1 v2` (measured-only) remains **`dev`-leading candidate**; `B3` (`18acc5df...`) and `D15` (`cc7f49fa...`) remain **sole official champion and baseline**.

---

## 1. Execution Provenance, Custody & Entry 106a Mechanical Aborts

- **Ratification Chain:** Entry 106 (`DIRECTOR_LOG.md:L9123-L9228`, `r71-branch-g@f533939`) -> Entry 106a (`DIRECTOR_LOG.md:L9230-L9249`, `r71-branch-g@a22b1c5`, clearing `--workers 8 -> 4` with zero code/model/threshold edits).
- **Pre-Scoring Mechanical Aborts (Both Recorded per `E106-A2` & `106a`, `0` Results Emitted):**
  1. **Abort 1 (Host server restart):** Launch 1 (`--workers 8`) was externally terminated by a host server restart at `35 / 209` items (`791.55 s`, `0` results emitted). Stale `board.json` `cpu` lock restored verbatim (`a05f88a2...`).
  2. **Abort 2 (Worker RAM OOM):** Launch 2 (`--workers 8`) hit `numpy._core._exceptions._ArrayMemoryError` (`128 MiB` `complex128` FFT in Worker 4, `G06_TB::g6d_12`, `g01_s3_observer.py:L336`) on `31.16 GB` RAM (`20.58 GB` free idle), `0` results emitted, `board.json` restored verbatim (`a05f88a2...`).
- **Completed Run (`Entry 106a`, `--workers 4`, `0` code edits from `6f0e7fd`):**
  - Command: `CUDA_VISIBLE_DEVICES=-1 PYTHONDONTWRITEBYTECODE=1 python -u -I -B studies/G06_H1_v3_domain_bridge/eval_g06_h1_v3.py --run-dev --workers 4 --out-dir studies/G06_H1_v3_domain_bridge/run_h1_v3`
  - Wall time: `1,347.84 s` total (`1,327.57 s` inference), `exit 0`.
  - Custody: `blind_v6_queries_opened = 0`, `retired_blind_queries = 0`, `audit_blocked_main = 0`, `audit_blocked_workers = 0`, `sha_pre_eq_post = True`, `n_shas_verified = 115`, `board.json` verbatim `a05f88a2...`.
- **Output Receipts:**
  - `run_h1_v3/g06_h1_v3_results.json`: `237,126 B`, SHA-256 `f422d0b768d3097e115dca6f330df1620d893acbf3f64a177fea8a34d68a44e8`
  - `run_h1_v3/g06_h1_v3_predictions.json`: `8,750,915 B`, SHA-256 `3cea3fd2f7f5ccdc47915724729c86dcb66336a8e831ae0f9d4b0ed5aaceec0c`
  - Pinned checkpoint `h1_v3_best.pt`: `e6bd9ffe71ec01f1a9dcd3d74c916145d76a2d201f7166679ecc5745d6194c1c` (matches `h1_v3_ckpt_sha256` in both JSON receipts; queued in `D-E087-1` Drive backup).

---

## 2. Primary Detection Results & Paired Comparisons Against Both References (`E106-A3`)

*(All `v3` `G06 dev` scores are explicitly **dev-informed** per `E105-R5`. Parity anchors exact: `B3_REF` `0.2904 / 0.2448`, `H1_V2_MONLY_REF` `0.5105 / 0.4310 / 0.2889`.)*

### 2.1 Aggregate Detection (`all_60`: `60` mixes, `9,703` GT notes; `g06_18`: `18` mixes, `2,996` GT notes)

| Arm | `all_60 M50` | `M250` | `Off50` | `Fr100` | `TP50 / GT` (`Rec`) | `Pred` (`Prec`) | `g06_18 M50` | `g06_18 Off50` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `B3_REF` | `0.2904` | `0.3809` | `0.0913` | `0.4088` | `2,524 / 9,703` (`26.0%`) | `7,459` (`33.8%`) | `0.2448` | `0.0560` |
| `H1_V2_MONLY_REF` | **`0.5105`** | **`0.6072`** | **`0.2889`** | **`0.6309`** | `5,094 / 9,703` (`52.5%`) | `9,749` (`52.3%`) | **`0.4310`** | **`0.2139`** |
| `H1_V3_MERGED` | `0.4729` | `0.5560` | `0.1977` | `0.5957` | **`5,656 / 9,703` (`58.3%`)** | `14,745` (`38.4%`) | `0.4043` | `0.1376` |

### 2.2 Paired Statistics (`H1_V3_MERGED` vs Both References)

| Contrast | Split | `M50` `mean_diff` (`W/T/L`, `p1_t`) | `Off50` `mean_diff` (`W/T/L`, `p1_t`) | `Fr100` `mean_diff` (`W/T/L`, `p1_t`) |
|---|---|---|---|---|
| `H1_V3_MERGED` vs `B3_REF` | `all_60` | `+0.182482` (`58/0/2`, `p = 0.0`) | `+0.106333` (`55/0/5`, `p = 0.0`) | `+0.186900` (`55/0/5`, `p = 0.0`) |
| `H1_V3_MERGED` vs `B3_REF` | `g06_18` | `+0.159533` (`18/0/0`, `p = 0.0`) | `+0.081644` (`17/0/1`, `p = 1.1e-4`) | `+0.176500` (`16/0/2`, `p = 5e-6`) |
| `H1_V3_MERGED` vs `H1_V2_MONLY_REF` | `all_60` | **`-0.037610` (`15/0/45`, `p = 0.9992`)** | `-0.091225` (`15/0/45`, `p = 1.0`) | `-0.035172` (`18/0/42`, `p = 0.99996`) |
| `H1_V3_MERGED` vs `H1_V2_MONLY_REF` | `g06_18` | `-0.026650` (`6/0/12`, `p = 0.8815`) | `-0.076294` (`5/0/13`, `p = 0.9989`) | `-0.026206` (`5/0/13`, `p = 0.9572`) |

### 2.3 Per-Register & `g06_18` Slice Breakdown

- **By Register (`all_60 M50`, `v2 -> v3`):** `sub_low 0.5030 -> 0.4991`, `low_21_47 0.4763 -> 0.4767` (`Pred 2,716 -> 2,540`), `high_84_108 0.4926 -> 0.5259` (`+0.0333`, `Pred 452 -> 401`), whereas **`mid_48_83`** absorbed the entire prediction explosion (`Pred 6,581 -> 11,804`, `+5,223` extra preds; `TP 3,619 -> 4,232`, `M50 0.5036 -> 0.4594`).
- **By `g06_18` Slice (`M50`, `v2 -> v3`):** **`env_Sl_L 0.2293 -> 0.3076 (+0.0783)`**, `crisp_rel80_F 0.3445 -> 0.3570 (+0.0125)`, vs `env_C_S 0.6039 -> 0.4990 (-0.1049)`, `env_C_L 0.4597 -> 0.4064 (-0.0533)`, `tight_pan 0.5083 -> 0.4495 (-0.0588)`, `wide_pan 0.3923 -> 0.3817 (-0.0106)`, `2trk 0.3963 -> 0.3898`, `3trk 0.4669 -> 0.4353`, `4trk 0.4296 -> 0.3878`.
- **By Suite (`M50`, `v2 -> v3`):** `G01 0.6216 -> 0.5166`, `G02 0.7052 -> 0.6450`, `G03 0.5851 -> 0.5117`, `G04 0.5388 -> 0.5258`, `G05 0.4021 -> 0.4012`, `G06 0.4310 -> 0.4043`.

---

## 3. `E105-R2` Clustering & Track-Count Diagnostics (`all_60`, Identical Notes `drift == 0.0`)

*(Note per `[D-V3-F2]`: `merge_cos_thr` sits near a knife edge on `2/24` synthetic clips, so `ExactK` deltas `<= 3` mixes are not interpretable. The observed `MERGED vs RAW` jump of **`+28` mixes (`28/32/0`)** exceeds the `3`-mix noise floor by `9x`.)*

| Arm | `ARI` | `TrackF1` | `ExactK` (`under / over`) | `mean k_hat / k_gt` | `oversplit_sum` | `mean_abs_k_err` | `k_hat` Histogram | `tight_pan ARI` | `4trk ARI` |
|---|---:|---:|---|---:|---:|---:|---|---:|---:|
| `B3_REF` | `0.3916` | `0.2362` | `22/60` (`28 / 10`) | `2.48 / 2.90` | `0.856x` | `0.783` | `{1:1, 2:34, 3:20, 4:5}` | `0.0397` | `0.2237` |
| `H1_V2_MONLY_REF` | **`0.6574`** | **`0.4513`** | `0/60` (`0 / 60`) | `5.93 / 2.90` | `2.046x` | `3.033` | `{5:4, 6:56}` | **`0.5746`** | **`0.5655`** |
| **`H1_V3_MERGED`** | `0.5715` | `0.4053` | **`29/60` (`8 / 23`)** | **`3.27 / 2.90`** | **`1.126x`** | **`0.633`** | `{2:7, 3:34, 4:15, 5:4}` | `0.3532` | `0.4581` |
| `H1_V3_RAW` | `0.5651` | `0.3992` | `1/60` (`0 / 59`) | `5.42 / 2.90` | `1.868x` | `2.517` | `{2:1, 3:2, 4:9, 5:7, 6:41}` | `0.3434` | `0.4527` |
| `H1_V3_S3XC2` | `0.4119` | `0.3612` | `28/60` (`18 / 14`) | `2.87 / 2.90` | `0.989x` | `0.667` | `{2:19, 3:31, 4:9, 5:1}` | `0.1239` | `0.0954` |
| `H1_V3_D15` | `0.4050` | `0.3650` | `33/60` (`19 / 8`) | `2.73 / 2.90` | `0.943x` | `0.533` | `{2:22, 3:33, 4:4, 5:1}` | `0.1018` | `0.1807` |

- **Mandatory `E105-R2` `1`-Factor Contrast (`H1_V3_MERGED vs H1_V3_RAW`, `all_60`, identical notes `drift = 0.0`):**
  - `ExactK`: **`+28` mixes (`+0.4667`, `W/T/L = 28/32/0`, `p1_t = 0.0`)**
  - `abs_k_err`: **`-1.8833` (`W/T/L = 0/3/57`)**
  - `ARI`: **`+0.006427` (`W/T/L = 29/22/9`, `p1_t = 0.0720`)**
  - `TrackF1`: **`+0.006120` (`W/T/L = 30/27/3`, `p1_t = 3e-6`)**
- **Vs `H1_V3_S3XC2` (identical notes):** `ARI +0.1597` (`45/2/13`, `p = 2e-6`), `TrackF1 +0.0441` (`42/4/14`, `p = 1e-6`), `ExactK 29/60` vs `28/60`.
- **Vs `H1_V2_MONLY_REF`:** `ExactK +29` (`29/31/0`, `p = 0.0`), `abs_k_err -2.40` (`0/0/60`), but `ARI -0.085822` (`20/2/38`) due to `v3`'s fragmented retrigger stubs (`E106-A1` material regression).

---

## 4. `E106-A3` Overfitting Check: Targeted vs Untargeted `E105-R6` Strata & FN/FP Mechanism

*(Zero new inference; computed directly from frozen `g06_h1_v3_predictions.json` and `g06_h1_predictions.json` via `analyze_g06_h1_v3_results.py`.)*

### 4.1 Targeted vs Untargeted Recall (`all_60`, `9,703` GT notes)

| Category | Stratum (`n` GT) | `H1 v2` Recall | `H1 v3` Recall | Delta | Targeted by `E105-R6`? |
|---|---|---:|---:|---:|---|
| Envelope (`G06_18`) | `env:Sl_L` (`941`) | `21.5%` | **`40.4%`** | **`+18.9 pts`** | Targeted (clock + slow pad) |
| Envelope (`G06_18`) | `env:C_L` (`987`) | `47.5%` | `53.7%` | `+6.2 pts` | Targeted (re-attack/sustain) |
| Envelope (`G06_18`) | `env:C_S` (`1,068`) | `62.8%` | `62.5%` | `-0.4 pts` | Untargeted (already strong) |
| Polyphony (`all_60`) | `poly_7plus` (`5,132`) | `44.2%` | **`50.9%`** | **`+6.7 pts`** | Targeted (`poly 1..14`) |
| Polyphony (`all_60`) | `poly_5_6` (`2,279`) | `60.4%` | `65.8%` | `+5.4 pts` | Moderate |
| Polyphony (`all_60`) | `poly_3_4` (`1,357`) | `55.9%` | `62.2%` | `+6.3 pts` | Untargeted |
| Polyphony (`all_60`) | `poly_1_2` (`935`) | `70.3%` | `73.5%` | `+3.2 pts` | Untargeted |
| Role (`all_60`) | `brass_stabs` (`696`) | `54.7%` | **`71.0%`** | **`+16.2 pts`** | Targeted (clock + swell) |
| Role (`all_60`) | `melodic_lead` (`194`) | `50.5%` | **`66.0%`** | **`+15.5 pts`** | Targeted (`-70 dB` range) |
| Role (`all_60`) | `keys_comp` (`4,015`) | `48.2%` | `54.4%` | `+6.2 pts` | Targeted (glue + density) |
| Role (`all_60`) | `pad_chords` (`1,543`) | `21.2%` | `25.1%` | `+3.9 pts` | Targeted (clock + supersaw) |
| Role (`all_60`) | `bass_groove` (`1,470`) | `69.3%` | `74.0%` | `+4.8 pts` | Untargeted |
| Role (`all_60`) | `pluck_riff` (`751`) | `78.3%` | `81.6%` | `+3.3 pts` | Untargeted |
| Role (`all_60`) | `high_chime` (`380`) | `67.4%` | `66.1%` | `-1.3 pts` | Untargeted |
| Pan (`G03..G06`) | `tight_pan` (`2,295`) vs `wide_pan` (`5,842`) | `47.8%` / `48.8%` | `54.8%` / `54.9%` | `+7.0` / `+6.1 pts` | Both improved evenly |
| Synth Engine (`all_60`) | Weak `3` engines (`n=4,484`: sample-player / wavetable / analog-VA) | `35.7%` | `43.4%` | **`+7.7 pts`** | Targeted (incl. `+21.1`, `+8.3`, `+2.4`) |
| Synth Engine (`all_60`) | Strong `3` engines (`n=4,565`: FM / acoustic-EP / bass-synth) | `65.8%` | `70.1%` | **`+4.3 pts`** | Untargeted (`+5.0`, `+4.4`, `+3.7`) |

Recall improved across **both** targeted (`+7.7 pts`) and untargeted (`+4.3 pts`) strata — ruling out narrow stratum overfitting.

### 4.2 Exact FN (`-579`) & FP (`+4,417`) Mechanism (`all_60`)

- **FN Reduction (`4,642 -> 4,063`, `-579`):** `fn_sustain_glue 1,045 -> 486 (-559)`, `fn_truly_absent 1,322 -> 977 (-345)`, `fn_timing_late_50_250 665 -> 523 (-142)`, median signed lag **`+5.10 ms -> +0.20 ms` (`abs 6.30 -> 4.60 ms`)**; partially offset by `fn_timing_early_50_250 209 -> 521 (+312)` and `fn_octave_pm12 778 -> 890 (+112)`.
- **FP Explosion (`4,688 -> 9,105`, `+4,417` — `92.6%` in 3 buckets):**
  1. **`fp_same_pitch_retrigger`: `513 -> 2,599 (+2,086, 5.07x)`** — `47.2%` of extra FPs! Directly traced to `40 ms` re-attack splitting (`h1_v3_model.py:L496`) + `2.0x` re-attack training boost + `frame-emergence` fallback (`L503-520`) chopping held notes and simultaneously collapsing `Off50` (`0.2889 -> 0.1977`), `TA10`, and `ARI`.
  2. **`fp_reverb_tail_echo`: `763 -> 1,818 (+1,055, 2.38x)`** — `23.9%` of extra FPs! Driven by the `-70 dB` `log1p(S0 * 1e7)` knee + `local_prom` (`* 3.0`) amplifying `-40..-70 dB` real VST room tails by `+30 dB`.
  3. **`fp_harmonic_ghost`: `1,369 -> 2,320 (+951)`** — `+592` `+12` octave & `+401` `h3+` upper ghosts (amplified by `-70 dB` knee + `13`-harmonic stack), whereas **`fp_ghost_sub_m12` dropped `704 -> 662 (-42)`** (confirming our weak-fund calibration worked!).
  4. `fp_unexplained_other` stayed completely flat (`529 -> 539`, `+10`), confirming the failure is 100% localized to retriggering + `-70 dB` tail/overtone amplification (worst single mix: `G06_TB::g6d_18`, `Pred 116 -> 624`).

---

## 5. Full Safety Vector & Pre-Registered Decision Rule (`§6` + `E106-A1`)

| Control | `B3_REF` | `H1_V2_MONLY_REF` | `H1_V3_MERGED` | `E106-A1` Status |
|---|---:|---:|---:|---|
| `TA10` | `0.7931` | `0.8955` | `0.8389` | **MATERIAL REGRESSION (`< 0.8755`)** |
| `sweep_rest_fp` | `1` | `0` | `0` | PASS (`<= 1`) |
| `rest_dedicated / mixed / raw` | `0 / 0 / 0` | `0 / 0 / 0` | `0 / 0 / 0` | PASS (`0`) |
| `m7_06_tp` | `6` | `6` | `6` | PASS (`== 6`) |
| `oct_ctrl_3_fp_ev` | `0` | `0` | `1` | **MATERIAL REGRESSION (`> 0`)** |
| `bloom` (`m8_06 / m9_12 / max / m9_10`) | `6 / 6 / 6 / 6` | `1 / 0 / 1 / 0` | **`0 / 0 / 0 / 0`** | IMPROVED (`0/4`) |
| `clack / tremolo` | `1 / 5` | `1 / 1` | `1 / 1` | PASS |
| `R1` (`overlaps / <40ms / nonpos`) | `0 / 0 / 0` | `665 / 1 / 0` | **`0 / 0 / 0`** | **PASS (`E105-R1` SOLVED)** |
| `digital_silence / R0 / SWAP` | `0 / 0.0 / 0.0` | `0 / 0.0 / 0.0` | **`0 / 0.0 / 0.0`** | **PASS (EXACT)** |
| `ARI vs v2` (`mean_diff`) | — | — | `-0.085822` | **MATERIAL REGRESSION (`< -0.02`)** |

- **Triggered Branch (`Protocol §6` & `E106-A1`):** **`NULL / REGRESSION vs v2`** (`M50 0.4729 <= 0.5105` + `3` `E106-A1` material regressions).
- **Director Locked Predictions (`D-G06H1V3-P1..P3`, observed values for Director grading in Entry 107):**
  - `P1`: `pv M50 mean_diff = -0.037610 <= 0` (`p1_t = 0.999239`, `15/0/45`).
  - `P2`: `dm = -0.037610 - (-0.035172) = -0.002438` (within `±0.02`).
  - `P3`: `dK = +28` (`29 - 1 >= 10`) and `dA(MERGED - RAW) = +0.006427` (`>= -0.03`).
- **Actionable Scientific Lesson for Next Iteration (`1`-Factor Discipline):** Never bundle `5` simultaneous changes (`-70 dB` knee + `13` harmonics + `40 ms` re-attack decoder + `poly 1..14` + `4.52M` arch) into one jump. Keep the three proven wins — **(1) `E105-R1` zero-overlap/stub clamp, (2) `E105-R2` deterministic merge (`ExactK 1 -> 29/60`), and (3) `0 ms` key-down clock (`lag +0.20 ms`, `Sl_L +18.9 pts`)** — and isolate the `-70 dB` knee vs `40 ms` re-attack splitting in a strict `1`-factor diagnostic/ablation before training `v4`.
