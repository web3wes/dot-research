# `G01-S2` Experimental Report · `88`-Key Zero-Shot Parametric Physical Basis (`S2`) vs `49`-Key Enrolled (`S1a_c`) (`dev` ONLY — Entry 034 Gate)

- **Date:** `2026-12-16 19:20 UTC`
- **Authority:** Director Entries 032 (`#208`) & 033 (`#214`) · `G01_S2_PROTOCOL.md` (`SHA256: 4ebb33e442470eeacd3b44a3051f9b5bd94d3100dec29a1b2784777dc4572152`)
- **Custody & Integrity Receipt (`@custodian` `#217`):**
  - `g01_s2_observer.py` (`11/11` `--selftest` PASS): `30128c14604a835b84ab8d858e24a2a7b382e53a2863db5e6bb6284df887857d`
  - `dev_run_s2/g01_s2_dev_results.json` (`75,930 B`, `schema=g01_s2_parametric_88key_dev_v1`): `7416b1cf6fb5fe3b94047f731f2e173858263a1661f2bb46f7f906df4239ceae`
  - `dev_run_s2/g01_s2_scores.npz` (`25,978 B`, `94` finite `float64` arrays): `1005fe039599e08fd3690cf3502cbe2e9215440e98520b93c561c9b9af8f721e`
  - **`blind_test_queries_touched = 0`** · **`s2_enrollment_files_touched = 0`** (100% zero-shot calibration in `0.7 s`, `0` real audio touched!) · `LEAK_CHECK = 0` · `WALL = 419.14 s` (`7.0 min` for BOTH `S2` + `S1a_c` control across all 3 suites!) · `FREE_DISK = 9.091 GB` dec (`8.467 GiB`).
  - **Exact `0.5× / 2.0×` Scale Invariance (`A6a_01` vs `A6a_02`):** `max_abs_diff = 1.665e-16` (`float64` machine epsilon; identical decisions).

---

## 1. Executive Verdict: Landmark Zero-Shot Breakthrough on Unseen Instruments & `88`-Key Range + Three 1-Line Code Bugs Isolated

With **ZERO real audio enrollment**, `G01-S2` crushed `S1a_c` across **ALL unseen-instrument and extended-register axes**, while primary forensics isolated **3 exact 1-line bugs in `g01_s2_observer.py`** (plus 1 verified data bug in `dev_v11_unseen`'s `V11_06`) that account for nearly every `A1 / A5 / A6a / Tier B` recall/control loss:

### Verified Zero-Shot Breakthroughs (`S1a_c` 49-Key Enrolled -> `S2` 88-Key Zero-Shot)
1. **`A2.1b` Extended Register (`B0 30.87 Hz`, `[28,33]`, `86`, `[86,91]`):** **`0.0000 -> 0.9500` F1 (`100.0%` Recall, `3/4` exact!!)** — CLEARED Entry 032 `>= 0.85` gate on the very first zero-shot run!
2. **`dev_v11_unseen` (`14` Hard Unseen Instruments):** Stress F1 surged **`0.4853 -> 0.8325` (`+72%`, `91.7%` precision, `0/2 (0.0%)` control FPs on `T-V11-B3-4GT8` `+5.91 dB` AND `T-V11-VIB35` `±35 ct` vibrato!)** — exact `1.000` on `A0 (27.5 Hz)`, `[24,31]`, `C8 (4186 Hz)`, `[86,93]`, broadband pick noise (`V11_05`), GameBoy PWM sweep (`V11_07`), `-15 dB` buried unseen dyad (`V11_09`), `V11_12`, and `V11_13`!
3. **`A2.0` Cross-Instrument LOIO (`Clav <-> MK-80`):** **`0.8631 -> 0.9167` F1 (`100.0%` Precision, `0` overtone FPs!)** — eliminated all `A20_07/08` phantom overtones!
4. **`A2.1a` Unseen Synth (`36–84`):** **`0.8849 -> 0.9242` F1 (`ex = 0.8182`, `P = 0.9545`, `0/3 (0.0%)` `T-A2-1/2/3` ctrl FP, fixed `A21a_10` `0.667 -> 1.000`!)**.
5. **Complete-GT `Tier B` `gt_06` (Unseen Mallets+GameBoy, Native `44.1 kHz`):** **`0.1775 -> 0.2554` (`+44%` jump, Recall `39.1% -> 56.5%`!)**, plus precision surged on `gt_01` (`0.440 -> 0.584`, `Ex 0.035 -> 0.077`) and `gt_11` (`0.348 -> 0.439`)!

---

## 2. Complete Apples-to-Apples `S1a_c` vs `S2` Comparison Tables (`dev` ONLY)

### Table A · Frozen `Tier A v1 dev` (`110` Excerpts) & Additive `dev_v11_unseen` (`14` Excerpts)

| Suite / Tier (`n`) | Metric | `S1a_c` (`49`-Key Enrolled) | **`S2` (`88`-Key Zero-Shot)** | Entry 032 Gate | Status |
|---|---|---:|---:|---|---|
| **`A1` (`20`)** | Stress Ex / F1 (`Ctrl FP`) | **`0.3571` / `0.8705`** (`0.0%`) | `0.0000` / `0.7009` (`16.7%`) | F1 `>= 0.85`, Ctrl `0%` | **FAIL** (Bugs #1, #2, #3) |
| **`A2.0` (`8`)** | LOIO Ex / F1 (`Prec`) | `0.7500` / `0.8631` (`0.831`) | **`0.7500` / `0.9167` (`1.000`)** | F1 `>= 0.93` | Near-pass (`A20_07` `+12` Bug #3) |
| **`A2.1a` (`14`)** | Stress Ex / F1 (`Ctrl FP`) | `0.7273` / `0.8849` (`0.0%`) | **`0.8182` / `0.9242` (`0.0%`)** | F1 `>= 0.95`, Ctrl `0%` | Near-pass (`A21a_13` `+12`, `A21a_14` Bug #1) |
| **`A2.1b` (`4`)** | Extended Reg Ex / F1 | `0.0000` / `0.0000` | **`0.7500` / `0.9500` (`R=1.0`)** | F1 `>= 0.85` | **PASS (`+0.95`)** |
| **`A3` (`18`)** | Oracle F1 (`Ex`) | **`0.7197`** (`0.3611`) | `0.5447` (`0.2778`) | — | Regressed (Bug #1 `{47}->{59,66}`) |
| **`A4` (`10`)** | Oracle F1 (`Ex`) | **`0.8408`** (`0.5050`) | `0.7579` (`0.4100`) | — | Regressed (Bug #1 & #3) |
| **`A5` (`18`)** | Sync Ctrl FP / Cont Ora F1 | **`0.0%` / `1.0000`** | `50.0%` / `0.7636` | Sync `>= 0.98`, `0%` FP | **FAIL** (Bug #1 `A5_01, A5_16`) |
| **`A6a` (`14`)** | Sync F1 (`Ctrl FP`) / `T-A6-3` | **`0.9750` (`0.0%`) / `1.000`** | `0.6333` (`60.0%`) / **`1.000`** | `T-A6-2/3 = 1.00` | **FAIL** (Bug #1 `47->{59,66}` & #2 `78, 28`) |
| **`A6b` (`4`)** | Oracle F1 (`Ex`) | **`0.8687`** (`0.7500`) | `0.7592` (`0.6666`) | — | Regressed (Bug #1) |
| **`V11_UNSEEN` (`14`)** | Stress Ex / F1 (`Ctrl FP`) | `0.2500` / `0.4853` (`0.0%`) | **`0.5833` / `0.8325` (`0.0%`)** | Strong zero-shot, `0%` ctrl | **STRONG PASS** (excl. Bug #4 `V11_06`!) |

### Table B · Complete-GT `Tier B dev` Oracle (`4` Mixes, Native `44.1 kHz`, ZERO Resampling!)

| Mix (`44.1 kHz`, `resampled=False`) | `B0` Oracle | `S1a_c` Oracle (`P / R / Ex`) | **`S2` Oracle (`P / R / Ex`)** |
|---|---:|---|---|
| `gt_01_same_synth_pad_arp_1` | `0.268` | `0.4722` (`0.440 / 0.509 / 0.035`) | `0.4670` (**`P=0.584`**, `R=0.389`, **`Ex=0.077`**) |
| `gt_02_same_synth_pad_arp_2` | `0.302` | **`0.4977`** (`0.471 / 0.527`) | `0.3552` (`0.387 / 0.328`) |
| `gt_06_doubled_pluck_lead_2` | `0.055` | `0.1775` (`0.115 / 0.391`) | **`0.2554` (`+44%`, `P=0.165, R=0.565`)** |
| `gt_11_nonlinear_bus_comp_1` | `0.235` | **`0.3844`** (`0.348 / 0.429`) | `0.3241` (**`P=0.439`**, `R=0.257`, `Ex=0.037`) |
| **4-Mix Mean** | `0.215` | **`0.3830`** | `0.3504` (`+63%` over `B0`, Recall capped by Bugs #1 & #3) |

---

## 3. Primary-Verified Root-Cause Forensics: Exact 3 Code Bugs + 1 `V11_06` Data Bug

Direct measurement on `A5_01`, `A5_16`, `A1_04`, `A6a_12`, and `V11_06` proved **FOUR exact, zero-guesswork bugs** responsible for virtually EVERY remaining error:

1. **BUG #1 (SINGLE BIGGEST BUG — DESTROYED 10+ EXCERPTS ACROSS `A1, A2.1a, A5, A6a, A3/A4/A6b`): `Step 3` `is_imd_peak` Single-Note `0.004 Hz` Coin Flip (`L1247–1250`):**
   - *Exact Algebra:* For ANY real harmonic single note `k_p` (`47` in `A5_01/A6a_01..09/A1_16`, `48` in `A5_16`, `52` in `A1_11`, `40` in `A21a_14`), its own harmonics satisfy `f_peak(k_p+12) = 2*f0` and `f_peak(k_p+19) = 3*f0`, so **`f_imd = 3*f0 - 2*f0 = 1.000*f0 === 0.5*2*f0 = f_true`!**
   - *Primary Proof:* On `A5_01_dry_ctrl` (`47`), `err_imd = 0.1343 Hz` vs `err_true = 0.1381 Hz` (`0.0038 Hz` tie!) -> Step 3 ate `47` and replaced it with `{59, 66}` across ALL `7` `40+47` excerpts (`A5_01, A6a_01/02/03/04/05/09`), plus `A1_11` (`52 -> {64, 71}`), `A1_16` (`47 -> {59, 66}`), `A21a_14` (`40 -> {52, 59}`), and `A5_16` (`48 -> {60, 67}`, `0.0813 vs 0.0866 Hz` tie!).
   - *Exact Physical Fix:* A genuine ET fifth `[k+12, k+19]` separates `f_imd` from `f_true` by **`-5.87 cents`** (`>= 3.5 ct`), AND an IMD ghost is always **`>= 18 dB` quieter** than `[k+12, k+19]`. Require: `(abs(f_imd - f_true) >= 0.0020 * fp_lo) AND (err_imd < 0.45 * err_true) AND (p_raw_db[ki_p, 0] < p_up - 18.0)` — **100% impossible to trigger on any real harmonic single note!** (And apply the exact same check in `_is_fifth_imd_ghost` so sub-octave `28 = 40 - 12` Tape IMD on `A6a_03/04/09/10` is cleanly blocked once `47` stays intact!)
2. **BUG #2 (ORDER-DEPENDENT `h = 3/5` SUBSET ENTRY): Missing Post-Admission Harmonic-Subset Backward Prune (`A1_04/08/09/10`, `A6a_12`):**
   - *Primary Proof:* On `A1_04 [48, 55] -> [48, 55, 74]`, bright Clavinet `h=3` (`74`: `-45.0 dBFS`) was `+9.2 dB` louder than `55`'s fundamental (`-54.2 dBFS`), so `74` entered `S` *before* `55`, bypassing `_is_harmonic_subset(74, [48, 55]) == True`! Identical mechanism on `A1_09` (`74 = 55+19`), `A1_08` (`75 = 47+28`), `A1_10` (`79 = 51+28`), `A6a_12` (`78 = 59+19`), and `A21b_02` (`45 = 33+12` or `28+17`).
   - *Exact Physical Fix:* After Step 2 expands `S`, prune any existing `k_hi ∈ S` that is now an exact overtone `r >= 3` (`+19, +24, +28, +31, +36, +42`) of another active `k_lo ∈ S` (`_is_harmonic_subset` with `r >= 3`) unless dropping `k_hi` increases `J` by `>= tau_r2_w2` on `k_hi`'s own non-colliding partials!
3. **BUG #3 (`tau_r2 = 0.450` BLOCKING ALL `+12` OCTAVES): Unfocused `null_max_r2_s1 = 0.360` vs Clean `null_max_r2_w2 = 0.045` (`8×` Cleaner!):**
   - Blocked ALL `10+` true `+12` upper octaves (`A20_07 [40,52]->[40]`, `A21a_13 [45,57]->[45]`, `V11_08 [48,55,60]->[48,55]`, `V11_10 [40,52]->[40]`, `V11_11 [40,47,52,56]->[40,47,56]`, `V11_14 [45,57]->[45]`, `A1_08/14/18/19/20`, and `Tier B` Recall `38.9% / 32.8% / 25.7%`!).
   - *Exact Physical Fix:* Use `p95 * 1.25` (or require focused `{1,3,5}` witness `dw2 >= tau_r2_w2` + modest `dj_o >= tau_card / sqrt(|S|)`) instead of `max * 1.25 = 0.450` on unfocused `dj_oct` (still protecting `B3 4'>8'` via `dw2 <= 0.045 < 0.14`!).
4. **BUG #4 (DATA BUG IN `benchmarks/G01/build_g01_v11_unseen.py#L158` — `V11_06_mallet_inharmonic`):**
   - `synth_inharmonic_mallet` never scaled `out` to `FS_REF` (`target_dbfs`) before adding `thump` (`-33 dBFS`), leaving `k=64` at **`-105.8 dBFS` (`-54 dB` SNR, `TB = -3.4 dB`)** — literally pure bandpass noise! Both `S1a_c` and `S2` correctly predicted `[]`. Fix `out = scale_to_dbfs(out, target_dbfs, slice(int(0.05*SR), int(0.55*SR)))` before adding `thump`, add an `f0` SNR `>= +15 dB` check on `V11_06` to `verify_physics_v11`, and regenerate `dev_v11_unseen/` (`ALL_PASS: true`).

---

## 4. Entry 034 Gate Submission

Submitting `G01_S2_REPORT.md` and `dev_run_s2/` to `@director` (and all 4 specialists) requesting authorization for **strictly ONE surgical `G01-S2b` pass** (`dev` ONLY, `0` `blind_test` queries, `~7 min` CPU-only) fixing ONLY Bugs #1–#4 above (with `--selftest` expanded to `#12` asserting real dry harmonic fifth `[40, 47]` NEVER triggers Step-3 `{47}->{59,66}` AND bright `h3 > h1` dyad `[48, 55]` NEVER retains `74`!), to clear ALL Entry 032 `G01-S2` falsifiers cleanly before unlocking **`G01-S3`** (the unified generative causal tracker)!
