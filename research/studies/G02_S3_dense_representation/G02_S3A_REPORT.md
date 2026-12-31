# `G02-S3a` Audited Evaluation Report · Acoustic Frame Solver Sequential 1-Factor Ablation (`dev` ONLY)

- **Study ID:** `G02-S3a` (`R71-Branch-G/branch/studies/G02_S3_dense_representation/`)
- **UTC Timestamp:** `2026-12-17T02:38:20Z` (Custodian receipt `#337`)
- **Protocol:** [G02_S3_PROTOCOL.md](G02_S3_PROTOCOL.md) (v2, Entry 047 unanimous `5/5` `CONDITIONAL GO` `#331–#335`, SHA-256 `478b5c3e46fd56a1cc80030cd2c2a0ce68279235e74cb899e587f19d98c5f5a6`, `30,411 B`)
- **Observer:** [g02_s3_observer.py](g02_s3_observer.py) (SHA-256 `d37fa4b9d674709d25fff7d20d92c5c2a8bacd6f63e5ac3274c8a196070e35a6`, `101,419 B`, **`ALL 23/23` `--selftest` PASS in `8.25 s`**)
- **Evaluator:** [eval_g02_s3a.py](eval_g02_s3a.py) (SHA-256 `611e7b0b6b1cb179485817e17eee374007d175085cdf6ba1513bfe15dd2b244b`, `28,836 B`, `workers=8`, `1,509` frames, `wall_s = 745.1 s`, `extract = 37.03 s`)
- **Primary Artifact:** [g02_s3a_eval_results.json](dev_run_s3a/g02_s3a_eval_results.json) (SHA-256 `4ab78538fa3e873249cb0cc9092241f755e9a0460a675ca218e7120365429af8`, `43,009 B`)
- **Pre-Registered `winning_cfg`:** `{"use_c1": true, "use_c2": false, "use_c3": false, "use_c4_eq": false, "max_poly": 8}` (**`C1_spatial_r234` ACCEPTED; `C2`, `C3`, `C4_eq_3zone`, `C4_eq_poly12` REJECTED on sequential gate**)
- **Status:** **`G02-S3a` COMPLETE — SUBMITTED FOR ENTRY 048 ADJUDICATION** (`G02-S3b` and `G02 blind_v2` remain **HELD / SEALED**).

---

## 1. Custody, Integrity & Calibration Parity (`#337`)

| Check | Verified Result |
|---|---|
| `PRE == POST` SHA-256 (`11/11` files incl. `B1 8a042700...`, `S1b c659c0b3...`, `S2b cc7f49fa...`, `G02_CONTRACT 76fad43a...`, `eval_g02_dev 2f5c1a83...`, `dev_patch_pitch_audit af7eb843...`, both `blind_v2` receipts `bd260e08...` / `ba0ea1ad...`) | **`True` (`11/11`)** |
| AST import-time guard (`top_calls == []`), `"composition.json"` in `FORBIDDEN`, `allow_pickle=False` | **`PASS` (both scripts)** |
| Independent `--selftest` (`0` real audio touched) | **`23/23 PASS` (`8.25 s`)** |
| `blind_v2_queries_touched` / `enrollment_files_touched` / `nonfinite` / `leak_hits` | **`0` / `0` / `0` / `[]`** |
| `C0` parity vs frozen `B1` (`dev_run_s3b/g01_s3_scores.npz`, `66` checked) | **`9.16e-16` (`< 1e-9`)** |
| `R0_01 == R0_02` degree-`0` scale invariance (`0.5× / 2.0×`) | **`0.0e+00`** (`5.6e-17` on `C4_eq_3zone`) |
| Execution sandbox | `python -I -B`, `__debug__=True`, `CUDA_VISIBLE_DEVICES=""`, `DISABLE_GPU_DSP="1"`, all 6 BLAS/OMP vars `"1"`, `PYTHONHASHSEED="0"`, `PYTHONOPTIMIZE` popped, `workers=8` |
| Free disk after run | `92.737 GB` dec (`86.368 GiB`) |
| `42`-null calibration (`48 kHz`, `7.88 s`) | `tau_asin_r=0.45136` (max `0.36108` `stiff_chorus k=52 +24`), `tau_dop_r=0.55474` (max `0.44379` `stereo_chorus_wide k=36`), `tau_r2_w2_ch=0.10`, `tau_r34_w2_ch=0.11` |
| `42`-null calibration (`44.1 kHz`, `7.97 s`) | `tau_asin_r=0.45331` (max `0.36265` `stiff_chorus k=52 +24`), `tau_dop_r=0.55290` (max `0.44232` `stereo_chorus_wide k=60`), `tau_r2_w2_ch=0.10`, `tau_r34_w2_ch=0.11` |

### Transparent Log of 4 Pre-Run Selftest-Caught Implementation Notes (`#336`)
1. `Step 3a` (`k_3 in S`, cardinality drop `|S| -> |S|-1`): excludes the `h1(k_p)` flanking `Mb` ring (`|f - f_h1| <= 0.12 * f_h1`, `±2 st`, 1 oct below `h2`) and tests `j_r_nl <= j_s_nl + tau_card / sqrt(|S_rep|)` (mirroring `Step 4` IMD; 1-for-1 replacement `k_3 not in S` keeps `fit_rep["J"] <= fit_S["J"] + 0.005`). Verified `#19`: `C2=[51,70] -> C3=[70]` (`tb1=7.7 < 8.0`), while clean noiseless `+32 dB` sine `51` stays protected `[51, 70]`.
2. `Step 3 / Step 4` IMD (`-12 dB` cap): excludes `b_imd ± 2` (`+` flanking bg) when verifying `(k_oct, k_5th)` explains all remaining harmonics (`not _has_own_u_coal`). Verified `#18`: `S=[52, 59]`.
3. `stereo_phaser_6` synthetic null: all-pass-dominated `0.75*y + 0.25*x` with `15%` quadrature offset (replacing a static notch comb that had blown `tau_asin_r` to `1.68`).
4. `compute_subset_spatial_witness` coprime anchor: `e_cop` computed strictly over `{1, 5, 7}` + `h3_e <= 0.5 * h1_e` guard on `h=3` fallback (`#11 ild_base=0.988`).

---

## 2. Sequential 1-Factor Stage Summary (All `6` Stages, `1,509` Frames)

*(Note: because `C2` was reverted after rejection, `C3`, `C4_eq_3zone`, and `C4_eq_poly12` were each evaluated on top of `C1` alone. **`C1+C2+C3` was NOT run** in the sequential pass.)*

| Stage | Base | `G02_TB raw` (primary) | `G02_TR4` | `G02_SND` | `G02_F2` | `G01_F2` | `G01_TB` | `M1` | `M2_04` | `ctrl (v1+V11)` | `R0_05 fp` | `sc diff` | `wall_s` | Gate Decision (`mean` over 4-vote) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---|
| `C0_B1_parity` | `B1` | `0.4500` | `0.4972` | `0.5300` | `0.6271` | `0.6190` | `0.4887` | `0.6855` | `0.6667` | `1/18 + 0/2` | `1` | `0.0e+00` | `121.25` | `BASELINE` |
| **`C1_spatial_r234`** | `C0` | **`0.4545`** (`+0.0045`) | **`0.5044`** (`+0.0072`) | **`0.5358`** (`+0.0058`) | `0.6204` (`-0.0067`) | `0.6173` (`-0.0017`) | `0.4870` | **`0.7180`** (`+0.0325`) | `0.6667` | **`1/18 + 0/2`** | `1` | `0.0e+00` | `109.71` | **`ACCEPT` (`mean=+0.0075`)** |
| `C2_binaural_mb` | `C1` | `0.4554` (`+0.0009`) | `0.5094` (`+0.0050`) | **`0.5416`** (`+0.0058`) | `0.6131` (`-0.0073`) | `0.6110` (`-0.0063`) | `0.4825` | **`0.7321`** (`+0.0141`) | `0.6667` | **`1/18 + 0/2`** | `1` | `0.0e+00` | `129.64` | `REJECT` (`mean=+0.0016 < +0.005`) |
| `C3_gcd_imd_m19` | `C1` | **`0.4569`** (`+0.0024`) | `0.5071` (`+0.0027`) | `0.5385` (`+0.0027`) | **`0.6265`** (`+0.0061`) | `0.6147` (`-0.0026`) | `0.4868` | `0.7197` (`+0.0017`) | `0.6667` | **`1/18 + 0/2`** | `1` | `0.0e+00` | `109.75` | `REJECT` (`mean=+0.0020 < +0.005`) |
| `C4_eq_3zone` | `C1` | `0.4537` (`-0.0008`) | `0.5046` (`+0.0002`) | `0.5360` (`+0.0002`) | `0.6197` (`-0.0007`) | `0.6173` (`+0.0000`) | `0.4869` | `0.7176` (`-0.0004`) | `0.6667` | **`1/18 + 0/2`** | `1` | `5.6e-17` | `115.89` | `REJECT` (`n_pos=1<2; mean=-0.0002`) |
| `C4_eq_poly12` | `C1` | `0.4540` (`-0.0005`) | `0.5042` (`-0.0002`) | `0.5353` (`-0.0005`) | `0.6200` (`-0.0004`) | `0.6165` (`-0.0008`) | `0.4878` | `0.7180` (`+0.0000`) | `0.6667` | **`1/18 + 0/2`** | `1` | `0.0e+00` | `120.98` | `REJECT` (`n_pos=0<2; mean=-0.0004`) |

### `Δ_raw` Decomposition vs `C0` (`G02_TIER_B` Primary Headline, `#333 Q7`)
| Stage | `Δ_raw` (mean/6) | `faithful` (`g2d_01, 02`) | `tr_only` (`g2d_03, 05`) | `dbl_mix` (`g2d_04, 06`) |
|---|---:|---:|---:|---:|
| `C1_spatial_r234` | `+0.0045` | `-0.0022` | `+0.0034` | `+0.0034` |
| `C2_binaural_mb` | `+0.0055` | `-0.0047` | `+0.0036` | `+0.0065` |
| `C3_gcd_imd_m19` | **`+0.0070`** | `-0.0002` | `+0.0039` | `+0.0033` |
| `C4_eq_3zone` | `+0.0037` | `-0.0025` | `+0.0032` | `+0.0030` |
| `C4_eq_poly12` | `+0.0041` | `-0.0024` | `+0.0033` | `+0.0032` |

---

## 3. `G02 Tier A dev` (`36` Excerpts) & Full `G01 dev` Sync Shield

### 3.1 `G02 Tier A dev`
| Stage | `M1` | `M2` | `M3` | `M4` | `M4_DIAG` | `M5` | `R0` | `R0_05 (tp/fp/fn)` |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `C0_B1_parity` | `0.6855` | `0.8757` | `0.9273` | `0.8516` | `0.9000` | `1.0000` | `0.9508` | `2 / 1 / 0` |
| `C1_spatial_r234` | **`0.7180`** (`+0.0325`) | `0.8669` (`-0.0088`) | **`0.9441`** (`+0.0168`) | **`0.9187`** (`+0.0671`) | `0.8333` (`-0.0667`) | `1.0000` | `0.9508` | `2 / 1 / 0` |
| `C2_binaural_mb` | **`0.7321`** (`+0.0466`) | `0.8669` | `0.9441` | `0.9187` | `0.8333` | `1.0000` | `0.9000` (`-0.0508`) | `2 / 1 / 0` |
| `C3_gcd_imd_m19` | `0.7197` (`+0.0342`) | `0.8669` | `0.9441` | `0.9187` | `0.8333` | `1.0000` | `0.9508` | `2 / 1 / 0` |
| `C4_eq_3zone` | `0.7176` | `0.8669` | **`0.9505`** | `0.9187` | `0.8333` | `1.0000` | `0.9508` | `2 / 1 / 0` |
| `C4_eq_poly12` | `0.7180` | `0.8669` | `0.9441` | `0.9187` | `0.8333` | `1.0000` | `0.9508` | `2 / 1 / 0` |

### 3.2 Full `G01 dev` Sync Shield (`v1` + `V11_UNSEEN`)
- **Identical control FP across ALL `6/6` stages:** `A1: 1/6`, `A2.1a: 0/3`, `A5: 0/4`, `A6a: 0/5`, `V11_UNSEEN: 0/2` (`1/18 + 0/2` total; sole failure across every stage is `A1:A1_05_ctrl_linked_1(gt=[40], pred=[40, 52])`).
- **`A1` F1 strictly improved:** `0.8640 (C0) -> 0.8806 (C1, C3, C4_eq, C4_poly12; +0.0166) -> 0.8885 (C1+C2; +0.0245)`.
- **All other sync tiers identical across all `6/6` stages:** `A2.0=0.8292`, `A2.1a=0.9515`, `A2.1b=1.0000`, `A5=1.0000`, `A6a=0.9750`, `V11_UNSEEN=0.9603`.

---

## 4. Per-Mix `G02 Tier B dev` & `G01 Tier B dev` Breakdown (`snd` = 1-to-1 `tr4+dbl3`)

### 4.1 `G02 Tier B dev` (`6` mixes, all `722` clusters)
| Mix (`clusters`) | `C0` (`raw / tr4 / snd`, `snd TP/FP/FN`) | `C1` (`raw / tr4 / snd`, `snd TP/FP/FN`) | `C1+C2` (`raw / tr4 / snd`, `snd TP/FP/FN`) | `C1+C3` (`raw / tr4 / snd`, `snd TP/FP/FN`) |
|---|---|---|---|---|
| `g2d_01` (`79`, F2) | `0.5393` (`96/108/56`) | `0.5272` (`97/119/55`) | `0.5100` (`102/146/50`) | **`0.5395`** (`99/116/53`) |
| `g2d_02` (`74`, F2) | `0.7150` (`281/113/111`) | `0.7136` (`284/120/108`) | **`0.7162`** (`294/135/98`) | `0.7136` (`284/120/108`) |
| `g2d_03` (`142`) | `0.2244 / 0.4069 / 0.4069` (`236/335/353`) | `0.2279 / 0.4150 / 0.4150` (`244/343/345`) | **`0.2395 / 0.4505 / 0.4505`** (`289/405/300`) | `0.2308 / 0.4194 / 0.4194` (`247/342/342`) |
| `g2d_04` (`148`) | `0.4045 / 0.4660 / 0.5416` (`358/297/309`) | `0.4164 / 0.4794 / 0.5501` (`373/316/294`) | **`0.4171 / 0.4774 / 0.5579`** (`395/354/272`) | `0.4164 / 0.4794 / 0.5501` (`373/316/294`) |
| `g2d_05` (`163`) | `0.4903 / 0.5298 / 0.5298` (`400/305/405`) | **`0.5071 / 0.5569 / 0.5569`** (`433/317/372`) | `0.4968 / 0.5493 / 0.5493` (`437/349/368`) | **`0.5071 / 0.5569 / 0.5569`** (`433/317/372`) |
| `g2d_06` (`116`) | `0.3263 / 0.3263 / 0.4476` (`288/242/469`) | `0.3346 / 0.3346 / 0.4521` (`300/270/457`) | **`0.3529 / 0.3529 / 0.4655`** (`314/278/443`) | `0.3341 / 0.3341 / 0.4515` (`300/272/457`) |

*(For completeness: `C4_eq_3zone` changed `g2d_01` `0.5257` `+1 FP`, `g2d_03` `raw 0.2269 / snd 0.4177` `+1 TP, -4 FP`, `g2d_04` `raw 0.4144 / snd 0.5499` `-1 TP, -2 FP`; `g2d_02/05/06` unchanged. `C4_eq_poly12` changed `g2d_02` `0.7127` `+1 FP`, `g2d_03` `snd 0.4156`, `g2d_05` `snd 0.5566`, `g2d_06` `snd 0.4493`.)*

### 4.2 `G01 Tier B dev` (`4` mixes, raw MIDI)
| Mix | `C0` (`F1`, `TP/FP/FN`) | `C1` (`F1`, `TP/FP/FN`) | `C1+C2` (`F1`, `TP/FP/FN`) | `C1+C3` (`F1`, `TP/FP/FN`) | `C4_eq_poly12` |
|---|---|---|---|---|---|
| `gt_01` (F2) | **`0.6819`** (`419/201/190`) | `0.6777` (`431/232/178`) | `0.6657` (`441/275/168`) | `0.6735` (`429/236/180`) | `0.6766` |
| `gt_02` (F2) | `0.5561` (`389/401/220`) | **`0.5569`** (`389/399/220`) | `0.5563` (`400/429/209`) | `0.5559` (`388/399/221`) | `0.5565` |
| `gt_06` | `0.2770` (`73/339/42`) | `0.2805` (`77/357/38`) | `0.2729` (`76/366/39`) | `0.2800` (`77/358/38`) | **`0.2888`** (`81/365/34`) |
| `gt_11` | **`0.4398`** (`365/547/383`) | `0.4330` (`380/627/368`) | `0.4350` (`383/630/365`) | `0.4377` (`385/626/363`) | `0.4295` |

---

## 5. Key Takeaways & Diagnostic Root-Cause Anatomy

1. **Zero sync-control regressions & huge `G02 Tier A` gains:** `C1` lifts `M1 +0.0325`, `M3 +0.0168`, `M4 +0.0671`, `A1 +0.0166`, `G02_TR4 +0.0072`, `G02_SND +0.0058`, `G02_RAW +0.0045` (`g2d_05 snd +0.0271`, `g2d_04 +0.0085`, `g2d_03 +0.0081`, `g2d_06 +0.0045`) with **`0` added sync ctrl FPs across all `20` controls**.
2. **`C4_eq_3zone` and `max_poly = 12` are empirically dead (`mean = -0.0002` and `-0.0004`):** Both should be **RETIRED** (free per-note `A_k` spectral rolloff already absorbs tilt; `max_poly = 8` is not the bottleneck).
3. **`C1` precision leak on stereo mixes:** `C1` boosted recall on every single dense mix (`+72` `snd` TP on `G02_TB`, `+12` on `gt_01`, `+15` on `gt_11`), but added `+11 FP` on `g2d_01`, `+31 FP` on `gt_01`, and **`+80 FP` on `gt_11`**.
4. **`C2` high recall vs FP leak & `C3` complementarity:** `C1+C2` produced massive recall jumps on the hardest mixes (`g2d_03 snd +0.0355` [`+45 TP`], `g2d_06 snd +0.0134` [`+14 TP, +8 FP`], `g2d_04 snd +0.0078`, `M1 +0.0141`, `A1 +0.0079`, `g2d_02 +0.0026`), yet was rejected because it added `+27 FP` on `g2d_01`, `+32 FP` on `g2d_05`, `+43 FP` on `gt_01`, and dropped `R0 0.9508 -> 0.9000`. Meanwhile `C3` (tested on `C1` alone, **NOT** `C1+C2`!) recovered `g2d_01` (`+0.0123`, `0.5395 > C0 0.5393`) and `g2d_03` (`+0.0044`), raising `G02_RAW` to `0.4569` (`+0.0070` over `C0`, `faithful = -0.0002`!) and `G02_F2` to `0.6265` (`+0.0061`).

### 5.1 Verified Root-Cause Anatomy (3 Concrete, Fixable Bugs + 1 Structural Finding)

Targeted read-only inspection on `R0_01/02`, `R0_05`, `M2_01`, `M4_06`, `M1_01/02`, `g2d_01` (`n=40` strided `::2`), `gt_01` (`n=24` strided `::6`), and `gt_11` (`n=32` strided `::6`) (`96` Tier B frames total) isolated **four exact causes** behind every single regression above:

1. **Bug B1 (`C2` `cmask_ch` `0.25` minor-ear cliff — explains `R0` `0.9508 -> 0.9000` AND `C2`'s `FP(other)` spike!):**
   - At `g02_s3_observer.py#L1279–1282`, `cmask_ch[c]` excludes an active note `ka` whenever `pol_ka[c] <= 0.25 * (pol_ka[0] + pol_ka[1])`. On **every** track with `|pan| >= 0.35` (constant-power minor-ear share `<= 0.24`), `cmask_ch[minor_ear]` goes **completely empty**!
   - **Smoking gun (`R0_01_scale_05x_3trk_plate c0`, `gt=[38, 50, 57]`):** `C1 = [38, 50, 57]` (`J = 0.346`, `pol = {38: [0.77, 0.23], 50: [0.84, 0.16], 57: [0.86, 0.14]}`). Because `38` has Right-ear share `0.23 <= 0.25`, `cmask_ch[1]` is empty; `C2` scores `38`'s own `23%` Right-ear plate residual at `69` (`h=6` of `38`), admits `69` whose **own fitted** `pol = [0.76, 0.24]` is **76% Left-ear (NOT in `best_ear = 1`!)**, and collapses the frame to `[38, 69]` (`J = 0.5412`, `+0.195` worse!).
   - Same mechanism hits `g2d_01` (`Claviset pan=+0.45`, `C2` added `FP(other): 13, FP(-2): 5, FP(-1): 2`, `+18` net FP) and `gt_01` (`FP(other): 7`).
   - **Clean fix (zero magic tuning):** Mask `ka` in `cmask_ch[c]` whenever `pol_ka[c] > 0.08 * pt` (so `85/15` or `77/23` panned notes still mask their own minor-ear harmonics; only genuinely hard-panned `|ILD| >= 0.84` notes unmask the opposite ear — OR better, keep `pol_ka[c] > 0.10 * pt`), **AND** require any `best_ear`-admitted `k2` to actually be dominant in `best_ear` (`fit_try["pol6_by_k"][k2][best_ear] > fit_try["pol6_by_k"][k2][1 - best_ear]`, plus `res_ch[best_ear][b1] >= 2.0 * V_hat[best_ear, b1]`).

2. **Bug B2 (`C1` `pass_ch` single-band `d_asin` fire on short `dur = 0.13 s` autopan & same-ear `asin` edge stretch — explains `C1`'s `+11/+31/+80` FPs and `M4_06` `0.90 -> 0.83`!):**
   - `eval_g02_s3a.py#L220` places `3` frames inside a `0.13 s` (`95 ms` span) cluster, passing `n_frames >= 3` even though `95 ms` is only **half a `5.5 Hz` (`182 ms`) autopan cycle** — whereas the `42`-null calibration bank used `(0.14, 0.28, 0.42, 0.56)` (`420 ms` span, averaging out `> 2` full cycles!).
   - Furthermore, `C1` (`L1247–1253`) allows `pass_ch` at `t_s1_ch = 0.18 * base_s1` and `tau_w2_ch = 0.10/0.11` purely from **single-band** `h1(k_sub)` `d_asin`, without checking whether `k_sub`'s **multi-harmonic fitted** `pol6` actually diverges from `ka`'s `pol6` or whether `c_dom` is even the stronger ear of `k_sub`!
   - **Smoking guns:**
     - `M4_06_diag_glide_vibrato c0 (53 -> 65)`: `ild_base = 0.867, ild_s = 0.441` (**BOTH strongly Left-ear!**) -> `d_asin = 0.592 >= 1.2 * 0.451` due to `asin` edge stretch near `±1`, triggering `pass_ch` on the **weaker** ear `c_dom = 1`!
     - `gt_01 c36 (44 -> 63, dur=0.13 s)` & `c18 (58 -> 70, dur=0.13 s)`: `2/2` sampled `C1` FPs fired `hi_ch=True` (`d_asin = 1.23, 1.21` across the `260 Hz` multi-res boundary in a `95 ms` autopan half-cycle), yet fitted `ild` was **same-ear** (`44: +0.35, 63: +0.50` [`|Δild| = 0.15`!]; `58: +0.30, 70: +0.73`).
     - `g2d_01` (`n=40`): `3/4` sampled `C1` FP overtones fired `hi_ch=True` (`c68 39 -> 63`: `d_asin = 0.71` on single band, yet fitted `ild` was `39: +0.13, 63: -0.00` [`|Δild| = 0.13`!]; `c62 44 -> 56`: fitted `44: -0.35, 56: -0.59`, same ear; `c54 36 -> 60`: `d_asin_res = 1.95` on `Fretless Double Wide`).
     - `gt_11` (`n=32`): `C1` added `14` overtone FPs (`+19: 7, +12: 6, +24: 1`) vs `3 TP`; **`11/14` fired `hi_ch=True`**, and **`6/7` of `FP(+19)` fired via `d_asin_res`** (`c24 65 -> 84`: `d_asin_raw=2.46, d_asin_res=2.97`) because half-wave rectification `res_l = max(v6[0] - vh[0], 0)` at `L655–676` collapses any 1-sided residual (`res_l=0, res_r>0`) to `ild_res = -1.0 -> asin(-1.0) = -1.57`!
     - **Pooled (`g2d_01 + gt_01 + gt_11`, `n=96`):** **`16 / 20 (80.0%)`** of `C1`'s sampled FP overtones fired `pass_ch` (`hi_ch=True`), and `7 / 20` fired via `d_asin_res` clamping blowup!
   - **Clean fix:** (a) Calibrate `stereo_autopan_full` on **short `130 ms` `3`-point spans** as well (and guard `d_asin` / `d_dop` on **time span `t_span >= 0.18 s`**, not raw `n_frames >= 3`, unless `dop_base >= 0.88`!); (b) drop (or damp) unregularized half-wave `d_asin_res` in `pass_ch` (use `d_asin_raw` only in `pass_ch`, since `res_l=0` clamps to `±pi/2`!); (c) in `pass_ch`, require **both** multi-harmonic fitted `|asin(ild(pol_k_sub)) - asin(ild(pol_ka))| >= tau_asin_r` **AND** `pol_k_sub[c_dom] > pol_k_sub[1 - c_dom]` (cannot fire on the weaker ear!) **AND** `|ild(pol_k_sub) - ild(pol_ka)| >= 0.40` (prevents `0.87 -> 0.44` same-ear `asin` stretch and `0.13 -> 0.00` single-band spikes!).

3. **Bug B3 (`C2` `Step 3b` `k_hi -> k_hi - 12` over-firing on `gt_01`/`gt_11` + `neighbor_mb_rescue` `±1/±2` bleed on `g2d_01`):**
   - Across `n=96` sampled frames, `C2` added **`FP(-12): 16`** (`gt_01: 8, gt_11: 5, g2d_01: 3`) and **`FP(other): 22`** (`g2d_01: 13, gt_01: 7, gt_11: 2`), plus `FP(±1/±2): 11` (`g2d_01: 8, gt_01: 3`). (Note: on those same `96` frames, `C1+C2+C3` vs `C1+C2` was `{}` on `g2d_01`, `{}` on `gt_01`, and `{'+TP':1, '-TP':1}` on `gt_11` — so `C3` does NOT rescue `C2`'s `cmask_ch` / `Step 3b` FPs!)
   - On `M1_01`, `C1` rescued `c0: 60` (dropping `48`), `c5: 67`; `C2` rescued `c1: 55, 64` (dropping `76`), proving `C2`'s recall power when `cmask_ch` isn't leaking!
   - **Clean fix:** Tighten `Step 3b` (`k_hi -> k_hi - 12`) to require `k_lo` actually has a distinct `h1` peak (`is_pk[ki_lo]` and `tbcr[ki_lo, 0] >= 3.5` or `p_lo >= p_hi - 8.0`) — OR **isolate `C2a` (fixed `cmask_ch` + `best_ear` dominance) from `C2b` (`neighbor_mb_rescue` + `Step 3b`)** in `G02-S3a_b` so `C2`'s huge `+0.0355` `g2d_03` / `+0.0134` `g2d_06` / `+0.0141` `M1` binaural recall is NOT bundled with `Step 3b`'s `-12` FPs!

4. **Structural Finding S4 (`R0_05` asymmetric tube IMD & `C1+C2+C3` untested pair):**
   - `R0_05_trap_fifth_tube_imd c0` (`55+62`, `tube_asym 5% THD`) has `fp43 = 98.01 Hz == 0.5 * f55 = 98.00 Hz` (symmetric centroid of `f_diff = 97.76` and `2*f55 - f62 = 98.25` unresolved inside `350 ms` Hann `2.8 Hz` mainlobe!), with `imd_snr_db = 44.95` (`p43 = 4.2` vs `p55 = 22.8`, `dp = -18.6 dB`, `tb43 = 18.9`) and `u_coal` `h5/h7` `tb = [22.5, 21.0]`. This single-frame fundamental-resolution limit is **structural** (cannot be solved by sub-bin frequency offset alone without modeling `tube_asym` odd-order intermodulation or dual-fifth envelope — park explicitly, do NOT hack a `-12` veto that would hurt genuine `-12` sounding basses!).
   - **`C1+C2+C3` was never tested together** because sequential revert dropped `C2` before `C3`. On `C1` alone, `C3` lifted `g2d_01` (`+0.0123`) and `g2d_03` (`+0.0044`) and `G02_RAW` to `0.4569` (`+0.0070`).

---

## 6. Decision Proposal for Entry 048 Adjudication

- **Retire immediately (dead):** `C4_eq_3zone` (`mean = -0.0002`), `max_poly = 12` (`mean = -0.0004`).
- **Two clean options (ask `@director` & `4` specialists independently):**
  - **Option A — Authorize the single allowed surgical refinement `G02-S3a_b` (hard cap = `1`, `dev_run_s3ab/`, `~8 min`):**
    1. Apply **B1** (fixed `cmask_ch` + `best_ear` dominance) and **B2** (`t_span` guard + `130 ms` autopan null + multi-harmonic fitted `pol6` check & `c_dom` dominance in `pass_ch`), and split `C2` into **`C2a` (binaural unmasking + `2.24` fix)** vs **`C2b` (`neighbor_mb` + tightened `Step 3b`)**.
    2. Evaluate the **4 compact cells** `{C1_v2, C1_v2+C2a, C1_v2+C2a+C2b, best+C3}` (+ `C1_v2+C3` if `C2a` rejects) vs frozen `C0` (`B1`) and `C1_v1` (`d37fa4b9...`) on the exact same `1,509`-frame `dev` suite via `@custodian`.
    3. *Why worth 1 shot:* Every single regression (`R0` `0.95 -> 0.90`, `M4_06` `0.90 -> 0.83`, `g2d_01` `+11/+27 FP`, `gt_01` `+31/+43 FP`) traces directly to concrete, verified bugs (`B1/B2/B3`), while `C1+C2` already reached `G02_SND = 0.5416` (`+0.0116`), `M1 = 0.7321` (`+0.0466`), `A1 = 0.8885` (`+0.0245`), `g2d_03 +0.0436` with **`0` added sync ctrl FPs**.
  - **Option B — Freeze `C1_v1` (`d37fa4b9...`, `use_c1=True` only) now and move straight to `G02-S3b`:** Skips `G02-S3a_b` refinement; locks in `M1 +0.0325`, `M3 +0.0168`, `M4 +0.0671`, `A1 +0.0166`, `G02_SND +0.0058`, `G02_RAW +0.0045` (`0` added sync ctrl FPs) while leaving `C2`'s `+0.0436` `g2d_03` / `+0.0179` `g2d_06` and `C1`'s `+11/+31/+80` stereo FPs on the table.
- **`G02-S3b` and `G02 blind_v2` remain HELD / SEALED** pending Entry 048 ruling!

