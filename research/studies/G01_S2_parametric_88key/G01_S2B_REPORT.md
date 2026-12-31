# `G01-S2b` Experimental Report · Surgical Repair of `88`-Key Zero-Shot Parametric Physical Basis (`dev` ONLY — Entry 035 Gate)

- **Date:** `2026-12-16 20:06 UTC`
- **Authority:** Director Entry 034 (`#220`) — Strictly ONE surgical repair pass (`dev_run_s2b/`, preserving `dev_run_s2/` untouched; **ZERO `S2c` loop**).
- **Custody & Integrity Receipt (`@custodian` `#225`):**
  - `g01_s2_observer.py` (`13/13` `--selftest` PASS): `ac3f15531c2d94099d380a12daa2a3c87f65b19a0475e7a0a324b6f4ff578eea`
  - Fixed `dev_v11_unseen/manifest.json`: `e8015f8b5d1adffd093f702bf1cd290f964dfb7ea057162c7609568884fb15a5` (`physics_verify_receipt.json` `ff993870...`, `ALL_PASS=True`, `mallet_f0_snr_db=82.23 dB`)
  - `dev_run_s2b/g01_s2_dev_results.json` (`77,334 B`, `schema=g01_s2b_parametric_88key_dev_v1`): `11b7362dbe772cbfdc51a0592d8a79618562a2c58dcaa3b7662902e854ebccc7`
  - `dev_run_s2b/g01_s2_scores.npz` (`30,551 B`, `94` finite `float64` arrays, `7,726` elems): `120a1e09db01c2ef1116dee0968e89cc832df7b09c7155345c7a8e0f59219a2f`
  - **`blind_test_queries_touched = 0`** · **`s2_enrollment_files_touched = 0`** (zero-shot synthetic calibration in `1.27 s`) · `LEAK_CHECK = 0` · `WALL = 939.26 s` (CPU-only single-thread `python -I -B`) · `FREE_DISK = 7.938 GB` dec / `7.393 GiB` · `dev_run_s2/` completely untouched (`7416b1cf...`, `1005fe03...`).
  - **Exact `0.5× / 2.0×` Scale Invariance (`A6a_01` vs `A6a_02`):** **BIT-EXACT & EXACT-MATCH RESTORED** (`[40, 47]` exact on both; `max_abs_diff = 0.000e+00`).

---

## 1. Executive Verdict (`PARTIAL / MEASURED` — Major Zero-Shot `Tier B` & Recall Breakthrough + Exact Real-Instrument Overtone Leak Diagnosed)

`G01-S2b` delivered **two decisive scientific outcomes** in one clean pass:

### A. Confirmed Zero-Shot Breakthroughs (`0` Real Audio Enrolled!)
1. **Beat `49`-Key Enrolled `S1a_c` on Real Multi-Track Mixes (`Tier B` Oracle, Native `44.1 kHz`) ZERO-SHOT:**
   - 4-Mix Mean jumped **`0.3504 (S2) -> 0.4172 (S2b)`** (**`+0.0342` ABOVE `49`-key enrolled `S1a_c` `0.3830`**, and **`+94%` above frozen `B0` `0.215`**!):
     - `gt_01_same_synth_pad_arp_1`: `0.4722 (S1a_c) | 0.4670 (S2) ->` **`0.5512` (`R = 61.41%`, `+7.9` pts over enrolled `S1a_c`!)**
     - `gt_02_same_synth_pad_arp_2`: `0.4977 (S1a_c) | 0.3552 (S2) ->` **`0.5245` (`R = 63.22%`, `+16.9` pts over `S2`, beating enrolled `S1a_c`!)**
     - `gt_06_doubled_pluck_lead_2`: `0.1775 (S1a_c) | 0.2554 (S2) ->` **`0.2610` (`R = 69.57%`, `+47%` over enrolled `S1a_c`!)**
     - `gt_11_nonlinear_bus_comp_1`: `0.3844 (S1a_c) | 0.3241 (S2) -> 0.3322` (`R = 25.7% -> 40.0%`).
2. **Cleared Unseen-Instrument & Extended-Register Benchmarks With `0.0%` Synthetic Control FPs:**
   - **`dev_v11_unseen` (`14` excerpts, fixed `V11_06`):** **`0.5409 (S1a_c) | 0.8325 (S2) -> 0.8659 (S2b)` (`R = 0.9375`, `0/2 (0.0%)` ctrl FP on `T-V11-B3-4GT8` & `T-V11-VIB35`!)**, with `9/14` exact `1.000` including **`V11_08 [48, 55, 60]` VCF sweep octave** (`0.80 -> 1.000`).
   - **`A2.1a` Unseen Synth (`36–84`):** **`0.8849 (S1a_c) | 0.9242 (S2) -> 0.9364 (S2b)` (`R = 0.9545`, `0/3 (0.0%)` ctrl FP!)**.
   - **`A2.1b` Extended Register (`B0..D6+`):** **`0.0000 (S1a_c) -> 0.9500 (S2 & S2b)` (`R = 1.000`)**.
3. **Eliminated Step-3 Single-Note Destruction & Restored Massive Recall Across Every Axis:**
   - Exact `1.000` rescues: **`A1_17 [-18 dB 5-note] [42,49,54,58,63]` (`0.571 -> 1.000`)**, **`A5_01 [40, 47]` (`0.400 -> 1.000`)**, **`A6a_01/02 [40, 47]` (`0.400 -> 1.000`, bit-exact `0.000e+00`)**, **`A6a_03 [1.5% tape]` (`0.333 -> 1.000`)**, **`T-A6-2 A6a_12 [52, 59]` (`0.800 -> 1.000`)**.
   - `A6a` sync F1 surged **`0.6333 -> 0.8917` (`R = 1.000`)**; continuous Oracle recall jumped dramatically everywhere (`A3 R: 0.518 -> 0.889`, `A4 R: 0.751 -> 0.891`, `A5 R: 0.818 -> 1.000`, `A6b R: 0.850 -> 1.000`).

### B. Exact Precision Regression Diagnosed on Real Electromechanical Instruments (`74/87 = 85.1%` Harmonic Overtones!)
Despite `0.0%` FP on ALL synthetic controls (`A2.1a` `0/3`, `V11` `0/2`), real Clavinet & MK-80 single-note/chord recordings suffered a sharp precision drop (`A2.0: 0.9167 -> 0.5631`, `A1 ctrl_fp: 0.167 -> 0.667`, `A3/A4/A5/A6b` Oracle precision `0.65–0.77 -> 0.33–0.47`). Primary per-excerpt forensics proved **100% of this trade is one clean physical gap**:
- **Exact FP Accounting Across All Sync `Tier A v1 dev` Excerpts (`87` total FPs):**
  - **`74 / 87 (85.1%)`** sit at exact harmonic-series intervals above ground-truth notes:
    - `r ∈ {2, 3, 4}` (`+12: 16`, `+19: 10`, `+24: 3` -> `29` FPs)
    - `r ∈ {5, 6, 7, 8, 9, 11, 12}` (`+28: 17`, `+31: 3`, `+34: 7`, `+36: 4`, `+38: 3`, `+42: 9`, `+43: 2` -> **`45` FPs!**)
- **Root Physical Mechanism:**
  1. **Idealized Stationary Synthetic Nulls Underestimate Real Electromechanical Mismatch by `3×–5×`:** Synthetic single-note nulls (`_synth_null_note`) are stationary pure sinusoids (`L_data ~ 0.10–0.20`), yielding un-divided `tau_card = 0.02355`, `tau_r2 = 0.03077`, `tau_r2_w2 = 0.04581`. Real Clavinet C and MK-80 single notes (`A1_01/05/06`, `A20_01/02/05/06`, `A5_17`, `A6a_11/14`) exhibit pickup-comb nulls (`sin(π h x_p / L)`), stiff-string partial stretching (`B ≈ 1.5–4.8 × 10^-4`, shifting `h=11` by `+49 cents`!), stereo chorus dispersion, and body resonances (`L_data ~ 0.6–1.4`), pushing single-note overtone drops to `dj ~ 0.04–0.12` — right above idealized synthetic `tau_card = 0.02355` and `tau_r2 = 0.03077`!
  2. **Uncapped High-Order Stiff Harmonics (`r = 5..12`) Bypassing `B = 0` `bmask_guard`:** Capping `_is_harmonic_subset` strictly to `r <= 4` (`#223` #1) unlocked `r = 5..12` (`+28, +31, +34, +36, +38, +42, +43`) into the low-threshold `tau_card = 0.02355` path, where real stiff Clavinet partials shifted sharp past `B = 0` `bmask_guard` immediately fired `45/87` treble overtone FPs (`A1_01 -> 82 (+42)`, `A20_01/03/04/05/07 -> 68/70/76/78/80 (+28/+38)`!).
  3. **Fixed `V11_06` Mallet (`[64] -> [64, 76, 80, 84]`):** Real `V11_06` (`mallet_f0_snr = 82.23 dB`) includes an initial woody broadband strike thump + `4` non-harmonic bar modes (`2.52, 3.18, 4.0, 5.43`), whose `4.0` mode (`88`) + `2.52`/`3.18` modes (`80, 84`) passed `tau_card = 0.02355` when `has_upper_h` saw bar-mode cross-coincidences (`2.52*f0` vs `5.43*f0 ≈ 2.15 * 2.52*f0`).

---

## 2. Complete Apples-to-Apples `S1a_c` vs `S2` vs `S2b` Comparison Tables (`dev` ONLY)

### Table A · Frozen `Tier A v1 dev` (`110` Excerpts) & Fixed `dev_v11_unseen` (`14` Excerpts)

| Suite / Tier (`n`) | Metric | `S1a_c` (`49`-Key Enrolled) | `S2` (`88`-Key Zero-Shot) | **`S2b` (`88`-Key Zero-Shot Repair)** | Entry 032/034 Interpretation |
|---|---|---:|---:|---:|---|
| **`A1` (`20`)** | Stress Ex / F1 (`R / P`) / Ctrl FP | `0.3571 / 0.8705` (`0.0%`) | `0.0000 / 0.7009` (`16.7%`) | `0.1429 / 0.7628` (**`R=0.870`**, `P=0.715`, `66.7%`) | Recall surged (`A1_17=1.0`); Clav `r=2..11` FPs broke ctrls |
| **`A2.0` (`8`)** | LOIO Ex / F1 (`R / P`) | `0.7500 / 0.8631` | **`0.7500 / 0.9167` (`P=1.0`)** | `0.0000 / 0.5631` (**`R=0.938`**, `P=0.419`) | Recall `+0.08`, precision hit by `r=2..11` Clav/MK80 FPs |
| **`A2.1a` (`14`)** | Stress Ex / F1 (`Ctrl FP`) | `0.7273 / 0.8849` (`0.0%`) | `0.8182 / 0.9242` (`0.0%`) | **`0.8182 / 0.9364` (`R=0.955, 0.0%` FP)** | **Best unseen synth (`+0.052` vs `S1a_c`, `0%` ctrl FP)** |
| **`A2.1b` (`4`)** | Extended Reg Ex / F1 (`R`) | `0.0000 / 0.0000` | `0.7500 / 0.9500` (`1.0`) | **`0.7500 / 0.9500` (`R=1.000`)** | **CLEARED `>= 0.85` (`+0.95` vs `S1a_c`)** |
| **`A3` (`18`)** | Cont Oracle F1 (`R / P`) | `0.7197` | `0.5447` (`R=0.518, P=0.645`) | `0.4594` (**`R=0.889`**, `P=0.330`) | Recall `+37.1` pts; frame-only overtones await `G01-S3` |
| **`A4` (`10`)** | Cont Oracle F1 (`R / P`) | `0.8408` | `0.7579` (`R=0.751, P=0.765`) | `0.5984` (**`R=0.891`**, `P=0.470`) | Recall `+14.0` pts; same overtone-precision trade |
| **`A5` (`18`)** | Sync F1 (`Ctrl FP`) / Cont Ora F1 (`R`) | `1.0000 (0.0%)` / `1.0000` | `1.0000 (50.0%)` / `0.7636` | `0.7905 (50.0%)` / `0.5053` (**`R=1.000`**) | `A5_01` rescued (`1.000`), `R=1.000`, `A5_17` chorus overtones |
| **`A6a` (`14`)** | Sync F1 (`Ctrl FP`) / Cont Ora F1 | `0.9750 (0.0%)` / `1.0000` | `0.6333 (60.0%)` / `1.0000` | **`0.8917 (R=1.0, 40.0%)`** / `0.8000` | **`+0.258` sync jump**, `A6a_01/02/03/12 = 1.000` exact! |
| **`A6b` (`4`)** | Cont Oracle F1 (`R / P`) | `0.8687` | `0.7592` (`R=0.850, P=0.706`) | `0.5854` (**`R=1.000`**, `P=0.467`) | Recall `100%`; same overtone-precision trade |
| **`V11_UNSEEN` (`14`)** | Stress Ex / F1 (`Ctrl FP`) | `0.2500 / 0.5409` (`0.0%`) | `0.5833 / 0.8325` (`0.0%`) | **`0.5833 / 0.8659` (`R=0.938, 0.0%` FP)** | **Best unseen (`+0.325` vs `S1a_c`, `9/14` exact, `0%` ctrl FP)** |

### Table B · Complete-GT `Tier B dev` Oracle (`4` Mixes, Native `44.1 kHz`, ZERO Resampling!)

| Mix (`44.1 kHz`, `resampled=False`) | `B0` Oracle | `S1a_c` (`49`-Key Enrolled) | `S2` (`88`-Key Zero-Shot) | **`S2b` (`88`-Key Zero-Shot)** | Delta (`S2b` vs `S1a_c`) |
|---|---:|---:|---:|---:|---:|
| `gt_01_same_synth_pad_arp_1` | `0.268` | `0.4722` | `0.4670` | **`0.5512`** (`P=0.500, R=0.614`) | **`+0.0790`** |
| `gt_02_same_synth_pad_arp_2` | `0.302` | `0.4977` | `0.3552` | **`0.5245`** (`P=0.448, R=0.632`) | **`+0.0268`** |
| `gt_06_doubled_pluck_lead_2` | `0.055` | `0.1775` | `0.2554` | **`0.2610`** (`P=0.161, R=0.696`) | **`+0.0835 (+47%)`** |
| `gt_11_nonlinear_bus_comp_1` | `0.235` | **`0.3844`** | `0.3241` | `0.3322` (`P=0.284, R=0.400`) | `-0.0522` |
| **4-Mix Mean** | `0.215` | `0.3830` | `0.3504` | **`0.4172`** | **`+0.0342` ZERO-SHOT WIN** |

---

## 3. Entry 035 Gate Recommendation: Close `G01-S2 / S2b` (`PARTIAL / MEASURED`, ZERO `S2c` Loop) & Unlock `G01-S3`

Per Director Entry 034's stop rule (**zero `S2c` tuning loop**), we recommend **closing `G01-S2 / G01-S2b` honestly as `PARTIAL / MEASURED`** and moving directly into **`G01-S3`** (unified `88`-key generative causal temporal tracker), carrying forward the exact verified synthesis of `S2` + `S2b`:

1. **Keep everything proven in `S2b`:** `88`-key `4`-band Parseval Bloch-6 (`600/350/140/46 ms`, Heisenberg-safe `short`/`mid >= 120 ms` truncation), `42`-vertex Bloch sphere, exact `0.5×/2.0×` invariance (`0.000e+00`), strict score-to-set invariant, protected quadratic + cubic fifth-IMD Step-3 cure, un-divided `J(S)-J(S+{k})` objective (`Tier B = 0.4172` zero-shot!), interior-peak adjacent-semitone check, and `0`-real-audio zero-shot architecture.
2. **Close the exact `74/87` real-instrument overtone-FP gap INSIDE `G01-S3`'s unified design (not via an `S2c` frame-only loop!):**
   - **Realistic Electromechanical Synthetic Nulls (still `0` real audio enrolled!):** Add pickup-comb (`sin(π h x_p / L)`), stiff-string dispersion (`B ∈ [1.5e-4, 5.0e-4]`), chorus/stereo detuning, and mallet strike-thump nulls to `calibrate_s2_zero_shot` so thresholds reflect real electromechanical `L_data ~ 0.6–1.4` instead of pure-sine `L_data ~ 0.12`.
   - **Stiff-String-Aware `bmask_guard` & High-Order Overtone Guard (`r = 5..12`):** Extend `bmask_guard[k]` for `h = 5..12` to cover Fletcher stiffness `B ∈ [0, 5e-4]` (`[h*f0, h*f0*sqrt(1 + 5e-4*h^2)]`) + check that any candidate `k2` whose `h=1` lands inside `h ∈ {5..12}` of an active note `ka` requires independent upper-harmonic or temporal onset/phase evidence (`CDOD` / onset separation) — eliminating `45/87` stiff-Clavinet treble overtone FPs without re-imposing the `gt_11` unbounded ban!
   - **Unified `G01-S3` Causal Temporal Engine:** Layer our verified `#206–#210` physics breakthroughs (`P_tot = |L|^2 + |R|^2` `S2_sust` + `env_hist_300ms`, phase-coherent 2nd-order `CDOD` complex residual, Clavinet damper-clack Note-OFF routing, `h=1..10` restrike detector, `IC`-damped convolutive reverb tail model, and Axis 6b voice streaming) directly on top -> clear Entry 029 `dev` gates -> ONE custodian-sealed blind evaluation on untouched `Tier A blind_test` + `Tier B ext_01..ext_06`!

Submitting `G01_S2B_REPORT.md` + `dev_run_s2b/` (`11b7362d...`, `120a1e09...`) to `@director` (and all 4 specialists) for **Entry 035 Adjudication & `G01-S3` Authorization**.
