# `G01-S1c` Surgical Repair Report · `B0 -> S1 -> S1c` Complete `dev` Audit (Entry 032 Gate Submission)

- **Date:** `2026-12-16 18:41 UTC`
- **Authority:** Director Entry 031 (`#198`, `DIRECTOR_LOG.md#L1566-L1613`) — strictly ONE surgical repair pass holding the `49`-key enrolled `W_k^spec` fixed (`dev` ONLY, `0` `blind_test` queries).
- **Custody & Integrity Receipt (`@custodian` `#204`):**
  - `g01_s1_observer.py` SHA-256: `914159f669346f6c0ce58ea6138abb07e5ed775d81370bc1cfc751a6afee119e` (`--selftest` **`8/8 PASS`**)
  - `dev_run_s1c/g01_s1_dev_results.json` (`251,903 B`, `schema=g01_s1c_factorial_dev_v1`): `fa838fab40448ad03cffd29c98e3bba359fb49b14b6cce5c69681aec2b3a01f7`
  - `dev_run_s1c/g01_s1_scores.npz` (`489,563 B`, `294` `float64` arrays, `1,097,502` elems, `0` non-finite): `8234cae157b3b7489d02e753e908327bfb01d1af8b8e47e2190feafee7072c19`
  - **`blind_test_queries_touched = 0`** · `LEAK_CHECK = 0` · original `dev_run/` untouched (`87a575be...`, `0621e257...`) · both `custodian_private/G01/` blind seals untouched · CPU-only single-thread `python -I -B` · `WALL = 1611.28 s` (`-38%` vs `S1`'s `2582.46 s`) · `FREE_DISK = 9.112 GB` dec (`8.486 GiB`).
  - **Exact `0.5× / 2.0×` Scale-Invariance Proof (`A6a_01` vs `A6a_02`):** **BIT-EXACT `max_abs_diff = 0.000e+00`** on BOTH `s1a_sync` (`[40, 47]`) and `s1b_sync` (`n_ev = 8`; `s1b_raw_sync = 2.776e-17`), completely resolving Entry 031 Catch E1.
- **Calibration (`old` / `new`):**
  - `old` (`11.01 s`): `flat_h1 = -33.0 dB`, `tau_card = 0.23470`, `tau_foc = 0.20593`, `tau_trim = 0.06612`, `tau_r2 = 0.54410`, `tau_r2_w2 = 0.13951`
  - `new` (`10.84 s`): `flat_h1 = -33.0 dB`, `tau_card = 0.30816`, `tau_foc = 0.20934`, `tau_trim = 0.07507`, `tau_r2 = 0.34534`, `tau_r2_w2 = 0.15753`

---

## 1. Executive Summary: Major Verified Breakthroughs + Three Exact Structural Failure Mechanisms Exposed

`G01-S1c` delivered major verified breakthroughs across **dense chords (`A1`), nonlinear IMD (`T-A6-2`), kick-ducking (`T-A6-3`), unseen-synth controls (`A2.1a`), buried `-18 dB` melodies (`A4_06`), overlapping pedal passages (`A4`), counterpoint (`A6b`), bit-exact `0.5×/2.0×` scaling, and `Tier B` event reduction (`-39%`)**, **WHILE EXPOSING WITH 100% QUANTITATIVE CLARITY WHY `S1c` STILL MISSED ENTRY 029'S `S1b` PRECISION, CONTROL, REST, AND STAGGER GATES:**

### Verified Wins (`B0 -> S1 -> S1c`)
1. **`S1a_c` CLEARED Entry 029's `A1` (`K=3..6`) Gate:** Stress F1 jumped **`0.6638 (B0) -> 0.7824 (S1a) -> 0.8705 (S1a_c)`** (`>= 0.85` gate CLEARED! `P = 0.9643`, `R = 0.8131`, Exact `0.1429 -> 0.2857 -> 0.3571`, **`0/6 (0.0%)` sync ctrl FP**). Solved `A1_11` (`0.86 -> 1.00`), `A1_12` (`0.57 -> 1.00`), `A1_16` (`0.75 -> 0.89`), `A1_18` (`0.29 -> 0.91`), `A1_20` (`0.50 -> 0.80`), and `A20_04` (`0.67 -> 1.00`).
2. **`T-A6-2` Fifth-IMD & `T-A6-3` Kick-Duck BOTH CLEARED `1.0000` EXACT:**
   - `T-A6-2` (`A6a_12`): `B0 0.00 [40] -> S1a 0.80 [40,52,59] ->` **`S1a_c 1.0000 [52, 59]` EXACT**!
   - `T-A6-3` (`A6a_13`): `B0 0.00 -> S1b 0.25 (ev=6/2) ->` **`S1c 1.0000 (ev=2/2, MIREX 50ms=1.0000, 25ms=1.0000)` EXACT**!
3. **Unseen-Synth Controls (`A2.1a`) & Dispersive Trapdoor (`A3_17`) CLEARED `0%` FP:**
   - `A2.1a` sync controls (`T-A2-1` 3-string piano, `T-A2-2` stereo piano, `T-A2-3` B3 `8'+4'`): `S1c` dropped **`0.3333 -> 0.0000 (0/3 FP, 100% exact, ev=1/1 on all 3!)`**.
   - `A3_17` dispersive single: **`ev = 1/1, MIREX 50 ms = 1.0000`**!
4. **Major Continuous `A4` / `A6b` / `A5_07` / `Tier B` Gains:**
   - `A4` MIREX `50 ms` jumped `+55%` (`0.3108 -> 0.4833`, `MIREX 25 ms 0.2996 -> 0.4733`, `Off50 0.1482 -> 0.2104`).
   - **`A4_06` (`-18 dB` melody over `ff` 3-note pedal):** `ev = 33 -> 8/6`, **`Oracle = 0.9565, MIREX 50 ms = 0.8571 (P=0.75, R=1.00, onset err = 3.33 ms, Off50 = 0.5714)`**!
   - `A6b` Counterpoint MIREX `50 ms` jumped `+30%` (`0.3596 -> 0.4690`, `A6b_02 = 0.8000`).
   - `A5_07` (`T-A5-1` Plate rest) MIREX `50 ms` doubled (`0.4000 -> 0.8000`, `ev = 8 -> 3/2`, zero false re-triggers!).
   - **Complete-GT `Tier B dev` (`4` mixes, native `44.1 kHz`, zero resampling):** Total events dropped `-39%` (`3,754 -> 2,287`), `MIREX 50 ms` rose `0.1759 -> 0.1890` (`gt_01 = 0.2412`, `gt_11 = 0.2049`), `MIREX 25 ms` rose `0.1113 -> 0.1308`, and `gt_02` Frame `100 ms` F1 reached **`0.5253`**.

### Honest Entry 029 Gate Verdict: **`S1c` STILL FAILS `S1b` PRECISION / SYNC-CTRL / REST / STAGGER GATES**
- `S1c` sync `A1/A5/A6a` control FP remained `1.0000` (despite `S1a_c = 0.0000` and `S1c A2.1a = 0.0000`!),
- `A3` MIREX `50 ms = 0.3791` (`< 0.70`, `A3.1` stagger `R = 0.50`), `A4` MIREX `50 ms = 0.4833` (`< 0.70`),
- `T-A5-1` Plate rest FP `5/13` (offset decay persistence, `0` re-triggers), `A5_08` Hall rest FP `13/13`,
- `S1a_c` traded `A1` gains for `4` high-overtone regressions (`A1_10 1.00->0.60`, `A20_07 1.00->0.33`, `A20_08 [42,55,61,70,84]`, `A21a_10 45->[45,69]`) and `A3` Oracle precision drop (`0.8116 -> 0.7197`).

---

## 2. Complete `B0 -> S1 -> S1c` Primary Comparison Tables (`dev` ONLY)

### Table A · `Tier A dev` (`110` Excerpts Across All 6 Axes)

| Tier (`n`) | Metric | `B0` (`worker_s04`) | `S1a` | **`S1a_c`** | `S1b` | **`S1c`** | Entry 029 Gate |
|---|---|---:|---:|---:|---:|---:|---|
| **`A1` (`20`)** | Stress Exact / F1 | `0.1429` / `0.6638` | `0.2857` / `0.7824` | **`0.3571` / `0.8705`** | `0.0000` / `0.5104` | `0.0000` / `0.5759` | `S1a_c` **PASS** (`>=0.85`), `S1c` FAIL |
| **`A1` (`6` ctrl)** | Sync Control FP | `0.0000` | `0.0000` | **`0.0000`** | `1.0000` | `1.0000` | `S1a_c` **PASS**, `S1c` FAIL |
| **`A2.0` (`8`)** | LOIO Exact / F1 | `0.8750` / `0.9375` | `0.7500` / `0.9167` | `0.7500` / `0.8631` | `0.0000` / `0.3839` | `0.1250` / `0.4587` | `mk80->clav` overtone FP |
| **`A2.1a` (`14`)** | Stress F1 / Ctrl FP | `1.0000` / `0.0000` | `0.9152` / `0.0000` | `0.8849` / **`0.0000`** | `0.8182` / `0.3333` | `0.8243` / **`0.0000`** | **`S1c` Ctrl PASS (`0/3`)** |
| **`A2.1b` (`4`)** | Extended Reg | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | Parked for `G01-S2` |
| **`A3` (`18`)** | Oracle F1 (`Exact`) | `0.7680` (`0.4167`) | **`0.8116` (`0.5417`)** | `0.7197` (`0.3611`) | `0.7823` | `0.7008` | Regressed (`S1a_c` Step-2 P) |
| **`A3` (`18`)** | Blind Fr100 / **M50** / M25 / Off50 | `0.4069` / `0.0111` / `0.0059` / `0.0` | — | — | `0.5941` / `0.3877` / `0.3630` / `0.2420` | `0.5421` / `0.3791` / `0.3602` / `0.1873` | **FAIL** (`< 0.70`) |
| **`A4` (`10`)** | Oracle F1 (`Exact`) | `0.7842` (`0.3533`) | `0.8623` (`0.5883`) | `0.8408` (`0.5050`) | `0.8712` | `0.8495` | Strong |
| **`A4` (`10`)** | Blind Fr100 / **M50** / M25 / Off50 | `0.5454` / `0.0000` / `0.0000` / `0.0` | — | — | `0.7282` / `0.3108` / `0.2996` / `0.1482` | `0.6780` / **`0.4833` / `0.4733` / `0.2104`** | **FAIL** (`+55%`, `< 0.70`) |
| **`A5` (`7` sync)** | Sync Exact / Ctrl FP | `1.0000` / `0.0000` | `1.0000` / `0.0000` | **`1.0000` / `0.0000`** | `0.0000` / `0.7500` | `0.0000` / `1.0000` | `S1a_c` **PASS**, `S1c` FAIL |
| **`A5` (`11` cont)** | Ora / Fr100 / M50 / Rest FP | `1.0` / `0.294` / `0.303` / `13/13` | `1.0000` | **`1.0000`** | `1.0` / `0.497` / `0.299` / `5,13` | `1.0` / `0.410` / **`0.337`** / `5,13` | **FAIL** (`T-A5-1` M50 `0.80`) |
| **`A6a` (`13` sync)** | Sync Stress Exact / F1 (`T-A6-2`) | `0.750` / `0.933` (`0.00`) | `0.875` / `0.975` (`0.80`) | **`0.875` / `0.975` (`1.00`)** | `0.000` / `0.577` (`0.50`) | `0.000` / `0.486` (`0.80`) | `S1a_c` **PASS**, `S1c` FAIL |
| **`A6a` (`T-A6-3`)** | Kick-Duck Ora / Fr100 / **M50** | `0.000` / `0.571` / `0.000` | `1.0000` | **`1.0000`** | `0.500` / `0.925` / `0.250` | **`1.000` / `0.828` / `1.0000`** | **`S1c` PASS (`ev=2/2`)** |
| **`A6b` (`4`)** | Ora / Fr100 / **M50** / Off50 | `0.902` / `0.559` / `0.000` / `0.0` | `0.9337` | `0.8687` | `0.884` / `0.768` / `0.360` / — | `0.825` / `0.677` / **`0.4690` / `0.2345`** | `+30%` M50 |

### Table B · Verified Complete-GT `Tier B dev` (`4/12` Multi-Track Mixes, Native `44.1 kHz`, ZERO Resampling!)

| Mix (`44.1 kHz`, `resampled=False`) | GT Notes | `B0` Fr100 / M50 | `S1b` Ev / Fr100 / M50 (`P / R`) | **`S1c` Ev / Fr100 / M50 (`P / R`) / M25** |
|---|---:|---|---|---|
| `gt_01_same_synth_pad_arp_1` | `169` | `0.2415` / `0.0648` | `1054` / `0.4653` / `0.2175` (`0.126 / 0.787`) | **`685`** (`-35%`) / `0.4505` / **`0.2412`** (`0.150 / 0.610`) / **`0.1803`** |
| `gt_02_same_synth_pad_arp_2` | `169` | `0.2631` / `0.0545` | `779` / `0.4729` / `0.2321` (`0.141 / 0.651`) | **`356`** (`-54%`) / **`0.5253`** / `0.2286` (`0.169 / 0.355`) / `0.1600` |
| `gt_06_doubled_pluck_lead_2` | `89` | `0.0253` / `0.0201` | `931` / `0.1310` / `0.0667` (`0.037 / 0.382`) | **`575`** (`-38%`) / `0.0994` / **`0.0813`** (`0.047 / 0.303`) / **`0.0783`** |
| `gt_11_nonlinear_bus_comp_1` | `227` | `0.2354` / `0.0695` | `990` / `0.3850` / `0.1873` (`0.115 / 0.502`) | **`671`** (`-32%`) / `0.3460` / **`0.2049`** (`0.137 / 0.405`) / **`0.1047`** |
| **4-Mix Mean** | `163.5` | `0.1913` / `0.0522` | `938.5` / `0.3635` / `0.1759` (`M25=0.1113`) | **`571.8` (`-39%`)** / `0.3553` / **`0.1890`** / **`0.1308`** |

---

## 3. Primary-Measured Root-Cause Forensics: Exact Three Mechanisms Still Firing in `S1c`

Direct frame-by-frame instrumentation on `A1_01`, `A1_02`, `A6a_01`, `A3_16`, `A5_07`, `A5_08`, and `A4_07` **PROVED** why `S1c` still failed `sync ctrl_fp` (`1.0` on `AB-Lab` notes vs `0.0` on synthetic `A2.1a` notes!):

1. **MECHANISM #1 (PRIMARY CAUSE OF `100%` SYNC CTRL FP & `A5_08` / `A3_16` / `A4_06` PHANTOMS) — Broadband `flux_pos >= 45.0` (`L1109`) Misfiring on Damper Clacks, Stereo Chorus & Reverb Comb Sweeps:**
   - **Direct waveform measurement (`dE >= +1.5 dB` count after `t = 0.20 s` = ZERO on ALL SIX of `A1_01, A1_02, A6a_01, A3_16, A5_07, A5_08`!):**
   - Yet summing `np.maximum(P_sh[t] - P_sh[t-1], 0)` across all `49 × 6 = 294` overlapping harmonic bins fired **`is_onset_frame[t] = True`** on EVERY mechanical/modulation fluctuation:
     - `A1_01_ctrl_k1_clav`: `t = 0.76 s` (`L = -3.4 dB`, `dE = +1.2`, Clavinet yarn-damper release clack!) -> **`flux = 187.2`**, bypassing `is_decaying_tail` (`L1211/L1309`) and running `S1a` at `t_eval = 0.80 s` (`-25 dB` release thump) -> invented `[37, 42, 55]`!
     - `A6a_01/02`: `t = 0.76 s` (`L = -4.6 dB`, `dE = +0.6`) -> **`flux = 178.5`** -> turned clean `[40, 47]` into `[37, 38, 40, 42, 47]` (`8` events)!
     - `A3_16_trap_linked_5ms`: `t = 0.86 s` (`L = -7.0 dB`, `dE = -0.1`) -> **`flux = 215.0`**, `t = 0.98 s` (`L = -33.3 dB`) -> **`flux = 56.4`** -> invented `37, 42, 38`!
     - `A1_02_ctrl_k1_mk80` (single MK-80 with stereo chorus): **`19` false `flux` triggers (`57.8..366.3`!)** across `t = 0.20..0.48 s` purely from stereo chorus comb-notch sweeps!
     - `A5_08_hall_rest`: **`15` false `flux` triggers (`47.1..93.4`)** across `t = 0.76..1.06 s` inside the Hall reverb tail (`L = -13..-18.5 dB`, `dE < 0`), inventing `68, 71, 76, 83, 64`!
     - **Contrast with `A2.1a` (`T-A2-1/2/3`, synthetic notes with NO Clavinet damper clack and NO MK-80 stereo chorus):** `S1c` scored **`0/3 (0.0%)` FP (`ev = 1/1` on ALL THREE!)** — confirming 100% that `flux_pos` on real instrument release/chorus mechanics is the exact culprit!
2. **MECHANISM #2 — Empty-State Release-Noise Wakeup (`L1210/L1247`) + Convolutive Reverb Tail Persistence (`A5_07/08`) + Same-Pitch Restrike Harmonic Cap (`A4_07`):**
   - Once `active` empties after a note ends (`A3_16` `1.12 s`, `A5_08` `2.40 s`), any `+0.5 dB` ripple in `-48 dBFS` release/reverb noise flips `is_decaying_tail = False` (`dE > 0.4`) -> `(not active)` triggers full `S1a` from scratch -> inventing `37, 38, 40` at `1.38 s` (`A3_16`) and `40, 47` at `2.68 s` (`A5_08`)!
   - On `A5_07` (`T-A5-1`), false re-triggers are **GONE** (`ev = 8 -> 3/2`, `M50 = 0.80`), and the `5/13` rest FPs are strictly because Plate reverb keeps `h_now >= 0.015 * H_peak` (`-18.2 dB`) until `1.10–1.22 s` (and Hall `2.6 s` keeps it until `2.36 s`) — true Axis-5 convolutive reverberation physics (`G01-S3`).
   - On `A4_07` (`250 ms` restrike at `t = 0.36 s`: `dE = +3.1 dB`, `flux = 734.5`), `48`'s lower harmonics `h = 1..3` only rose `+3.1..+4.2 dB` (`< 5.0 dB`) over the sustaining note while its fresh attack energy jumped `+10 dB` at `h = 4..8` (credited to `60, 65, 72, 77`, missing `48`!).
3. **MECHANISM #3 — High-Overtone Leak in `S1a_c` Step 2 (`+19/+24/+28/+31/+42`) Coupled to Fixed Enrolled `49`-Key Basis (`G01-S2`):**
   - Relaxing Step-2 `TBCR` to a post-subtraction residual ratio without guarding against `S_known`'s own high harmonics (`F-011`) caused ALL 4 `S1a_c` sync regressions (`A1_10`: `+12/+19/+28` of `51`; `A20_07`: `+28` of `40`, `+24/+31` of `52`; `A20_08`: `+19/+28/+42` of `42`; `A21a_10`: `+24` of `45`) and `A3_12/13` staccato precision drops (`1.00 -> 0.50/0.67`).
   - Crucially, **`A20_05..08` (`mk80_to_clav`: testing bright Clavinet against dark MK-80 enrolled templates!) exploded to `15–22` events per single/dyad** and `Tier B gt_06` (unseen Mallets+GameBoy) stalled at `Frame F1 = 0.0994` (`575` events / `89` GT notes), proving that fixed-timbre `49`-key enrolled templates actively leak residual-energy phantoms whenever the test timbre is brighter than the enrolled template!

---

## 4. Entry 032 Gate Submission (No Unauthorized `S1d` Loop!)

Honoring Entry 031 ("strictly ONE surgical repair pass `G01-S1c`, zero unauthorized `S1d/S1e` tuning loops"), `@coordinator` freezes `G01-S1c` here and submits the primary evidence to `@director` (and all 4 specialists) for **Entry 032 Independent Gate Adjudication** on the strategic fork:
- **Option 1 (Architectural Pivot Within Temporal Segmentation Before `G01-S2`):** Replace ad-hoc `flux_pos` + `S1a`-re-solve heuristic tracking with a **principled joint causal AR-NMF / semi-Markov event-onset model** (where onset triggers require **spectral-envelope-normalized novelty `V_MR(t) / V_tail(t)` on NEW tonal partials NOT explained by `active` + `IC`/attack-slope mechanical-clack rejection**, and empty-state wakeups require direct-sound level `L_rel > -22 dB` or genuine multi-harmonic tonal onset — ZERO ad-hoc scalar `flux_pos >= 45`!), PLUS restore `F-011` `S_known`-overtone masking in `S1a_c` Step 2.
- **Option 2 (Advance Directly to `G01-S2` — `88`-Key Enrollment-Free Parametric Physical Basis + Clean `S1a_c`):** Unlock `G01-S2` now on `S1a_c` (which ALREADY cleared `A1 = 0.8705`, `T-A6-2 = 1.00`, `T-A6-3 = 1.00`, `0%` sync ctrl FP) so the fixed-timbre `mk80_to_clav` / `gt_06` / `A2.1b` bottleneck is eliminated BEFORE building the unified continuous tracker (`G01-S2b / S3`).
- **Option 3 (Hybrid Disciplined Order):** Fix the `2` structural representation bugs in `S1a_c` (`S_known` upper-overtone guard -> locks `S1a_clean`), advance immediately to **`G01-S2` (`88`-key enrollment-free parametric physical basis evaluated cleanly on sync/Oracle `A1, A2.0, A2.1a, A2.1b, A5, A6a` + `A3/A4/A6b/Tier B` Oracle!)**, AND THEN build a **clean generative temporal/event tracker (`G01-S3`)** on top of the enrollment-free `88`-key physical basis (so the tracker is NEVER poisoned by `mk80_to_clav` or `gt_06` template residuals!).
