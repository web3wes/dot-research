# `G01-S2` Experimental Protocol · `88`-Key Enrollment-Free Parametric Physical Basis (`dev` ONLY)

- **Date:** `2026-12-16 18:52 UTC`
- **Authority:** Director Entry 032 (`#208`, unanimous 6/6 Option 3 approval: `#206–#210`), `RESEARCH_GOAL.md` v1.2.1, `EVIDENCE_PRESERVATION.md`.
- **Single Active Research Question (`G01-S2`):**
  > *Holding the frame/Oracle active-set `M1_cos6` observer architecture fixed (comparing 1-to-1 against `S1a_c`'s `49`-key enrolled `W_k^spec` on `dev`), does replacing enrolled `AB-Lab` templates with an **enrollment-free `88`-key (`MIDI 21–108`) 4-band Parseval Rank-1 Separable Kronecker Conic physical basis** (plus `F-011` `<= 12.8 kHz` `S_known` overtone guard, protected Step-3 coalition, `ET -5.87 ct` fifth-IMD witness, and zero-shot synthetic null calibration) solve extended-register (`A2.1b`), cross-instrument (`A2.0` `mk80->clav`), unseen-synth (`A2.1a` + additive `dev_v11_unseen`), and Complete-GT `Tier B dev` Oracle (esp. `gt_06`, `gt_11`) WITHOUT regressing `A1`, `A5`, `A6a` (`T-A6-2/3`), or `0.5×/2.0×` invariance?*
- **Strict One-Factor Scope & Blind Custody:**
  - **ZERO temporal tracker changes in `G01-S2`:** Evaluated strictly on Sync + Oracle-Onset `dev` (`~3–6 min` CPU-only) so instrument-basis lift is 100% unconfounded from causal temporal tracking (parked cleanly for **`G01-S3`**!).
  - **ZERO `AB-Lab` enrollment templates used by `S2`:** `S2` is **100% zero-shot / enrollment-free** (calibrating its thresholds strictly on a deterministic synthetic physical null bank — `0` real `AB-Lab` audio or `Tier B` audio touched during calibration!).
  - **ZERO `blind_test` access:** `sys.addaudithook` blocks `external_eval/`, `build_external_eval.py`, and `custodian_private/` (`blind_test_queries_touched == 0`).

---

## 1. Exact Mathematical & Physical Specification (`g01_s2_observer.py`)

### 1.1 Exact 4-Band Native-`sr` (`44.1 / 48 kHz`) Parseval Multi-Resolution Front-End (`27.5 Hz .. 12,800 Hz`, Entry 033 Amended)
To resolve `A0 = 27.5 Hz` / `A#0 = 29.14 Hz` (`1.64 Hz` spacing, `A2.1b` `B0 = 30.87 Hz`, `gt_11` `MIDI 27 = 38.9 Hz`) AND retain `h = 1..3` up to `C8 = 4186 Hz` (`MIDI 86..108`, `gt_06` `MIDI 86`) without resampling:

| Band | Frequency Span | Window `L_r` (Hann) | `N_fft` (`48 / 44.1 kHz`) | `-6 dB` Main-Lobe Half-Width | Purpose |
|---|---|---|---|---|---|
| **`sub`** | `< 75 Hz` (`MIDI 21..37`) | `600 ms` | `65,536` | `1.67 Hz` | Resolves `A0 (27.5)` to `D#2 (77.8 Hz)` semitones cleanly |
| **`low`** | `75 – 260 Hz` | `350 ms` | `32,768` | `2.86 Hz` | Keeps `E2..C4` Clavinet/bass on fast `350 ms` resolution |
| **`mid`** | `260 – 950 Hz` | `140 ms` | `16,384` | `7.14 Hz` | Resolves mid chords & octave harmonics cleanly |
| **`short`** | `950 – 12,800 Hz` | `46 ms` | `4,096` | `21.7 Hz` | Covers `h = 1..12` up to `MIDI 108` (`< 22,050 Hz` Nyquist @ `44.1 kHz`) |

- **Exact Parseval Scaling + Short-IOI Causal Truncation (`#214` #2):** `P6_r(f) = (2.0 / (N_r * sum(w_r^2))) * B6(Z_L, Z_R)`. On rapid Oracle segments (`t_nxt - tc < L_r` in `A3_12` or `Tier B`), causally truncate `sub`/`low` Hann windows strictly inside `[tc, t_nxt]` and recompute `2.0 / (N_r * sum(w_trunc^2))` for exact `0.500000` Parseval with zero inter-onset smearing!
- **Compact Vibrato-Safe Band Grid (`N_B = 443`, `#213` #3, `#215` #3):** Merge `MIDI 21..108`, `h = 1..12` + stiff `h >= 5` (`<= 12,800 Hz`) with `max(0.30 Hz, 0.005 * f)`, using vibrato-safe capture `hw = min(max(df * 1.15, fc * (2^(38/1200) - 1)), 0.42 * semi_gap)` and flanking `bg_in = max(lobe_clear_hz, fc * (2^(45/1200) - 1))`.
- **Clean `F-011` `bmask_guard[k]` (`#207, #210`):** Covers strictly `B = 0` harmonics `h = 1..20` (`±1.4%`, `<= 12,800 Hz`), paired with `_is_harmonic_subset(k2, S)` blocking ALL exact multiples `r >= 2` up to `12.8 kHz`.

### 1.2 Exact Rank-1 Separable Kronecker Conic Model (`ZERO` Enrolled Templates, Exact Hann-Kernel Power Units, `42`-Vertex Bloch Sphere, Monotone `beta = 0.5` MM)
For active set `S ⊂ {21..108}` (`|S| <= 8`), smooth common-channel EQ `g(b) = exp(sum_{m=0}^5 c_m cos_m(b))` (`mu = 0.20`), and exact pure-state Bloch-6 polarization cone:

$$\hat{V}_S(c, b) = g(b)\!\left(\sum_{k \in S} (P_{\mathrm{pol}}\, p_k)_c \, (A_k\, a_k)_b\right) + (P_{\mathrm{pol}}\, p_{\mathrm{bg}})_c \, a_{\mathrm{bg}}\, w_{\mathrm{noise}}(b) + \varepsilon, \quad p_k \in \mathbb{R}_+^{42}, \; a_k \in \mathbb{R}_+^{M_k}, \; 0 \le a_{\mathrm{bg}} \le 1$$

1. **`42`-Vertex Pure Unit-Bloch-Sphere Polarization Vertices `P_pol` (`#214` #1):**
   - `6` exact cardinal axes (`±X, ±Y, ±Z`) + `36` golden-angle Fibonacci unit sphere vertices, slashing worst-case pure-state stereo error from `29.3%` down to **`3.86%` (`< 5%` verified in `--selftest #2`)** while preserving rank-1 coherent per-note polarization.
2. **Analytic Harmonic / Parity / Formant / Stiffness Spectral Cone `A_k` IN POWER UNITS (`|Z|^2`, `h = 1..20`, Projected Through Exact Closed-Form Hann STFT Kernel `|W_Hann(f - f_h)|^2 @ [Mh.T, Mb.T]`!):**
   - **(i) Dark roll-off:** `h^{-6.0}` (matches `p_exp = 2.2..3.0`, `V11_09`, `mk80_pp`),
   - **(ii) Warm acoustic:** `h^{-3.0}`,
   - **(iii) Bright saw/pluck:** `h^{-1.5}` (Clavinet / brass / bright saw),
   - **(iv) Odd/hollow parity:** `h^{-2.0} · 1_{h odd} + 0.01 · h^{-2.0} · 1_{h even}`,
   - **(v) Even / `8'+4'` coupled drawbar:** `0.04 · 1_{h=1} + h^{-2.0} · 1_{h even}` (`P(h2)/P(h1) = +7.96 dB` power headroom — clears `V11_12` `B3 4' > 8'` `+5.91 dB`!),
   - **(vi) Upper brightness/formant peak:** `h^4 exp(-h / 2.25)`,
   - **(vii) Fixed Fletcher stiff-string anchor** (`k <= 60` ONLY, `h = 1..16`, **`B_stiff = 3.5e-4`** per `#212` #1): `h^{-2.3}` at `f_{k,h} = h f_0(k) sqrt(1 + 3.5e-4 * h^2)`,
   - **Exact `1:1` TBCR wide-octave `p20` `w_noise(b)` outside `g(b)` (`#213` #2, `#214` #3):** `31`-band `20th`-percentile of `min(tot_h, tot_b)` (`a_bg <= 1.0`, never multiplied by `g(b)`!), absorbing broadband pick/mallet noise (`V11_05/06`, `gt_06`) without swallowing packed chord tones or `-15..-18 dB` buried voices!
3. **2-Block Alternating Monotone `beta = 0.5` MM Solver:**
   - Exact scale-invariant `D_{0.5}(V || V_hat)` (`worker_s04` formula), alternating closed-form multiplicative updates on `(p_k, a_k)` and Newton-damped `c_0..c_5` (`g(b)`), strictly preserving exact `0.5× / 2.0×` scale invariance (`max_diff == 0.0`).

### 1.3 Hard Structural Fixes Carried From Entry 032/033 (`#207–#215`)
1. **Strict Harmonic-Subset / `F-011` Step-2 Exclusivity + Mallet Inharmonic Mode Guard (`#207, #209, #210, #215` #1):**
   - Any candidate `k2` that is an exact harmonic multiple of an active note (`min_{ka in S, r >= 2} |f0(k2)/f0(ka) - r| < 0.025`) has `0` exclusive partials and NEVER enters non-octave `tau_foc/tau_trim` (only `+12` enters the dedicated frozen-`g` focused `{1, 3, 5}` octave witness!).
   - Reject non-subset candidates when `not np.any(u_excl)` (`py#L869`); restrict single-partial `is_pure_h1` strictly to `h1_band(k2) not in s_harm_mask` AND `(k2 >= 97 OR k2 <= max(S) + 12)` (`#215` #1: prevents inharmonic bar modes `2.52*f0 = 80`, `3.18*f0 = 84` on `V11_06` `[64]` from hallucinating phantom upper notes!).
2. **Protected Step-3 `1-for-2` Coalition (`#208` `A1_10` Catch) + Tuning-Invariant Relative-Peak Fifth-IMD (`#212` #2, `#214` #4, `#215` #4):**
   - `U_coal(k)` uses **`h ∈ {5, 7, 11}`** (NOT `h = 3`, which equals `h = 1` of `k+19`!), checking relative power `>= max(P(k+12), P(k+19)) - 25 dB`.
   - Protect genuine `h=1` chord tones (`A1_10` `51`) from coalition over-replacement; reject `k` as fifth-IMD when `(k+12)` and `(k+19)` are active, `|f_peak(k) - (f_peak(k+19) - f_peak(k+12))| < |f_peak(k) - 0.5 * f_peak(k+12)|` (100% tuning-drift invariant!), AND `h ∈ {5, 7, 11}` fall `< max(P(k+12), P(k+19)) - 25 dB`.
3. **Zero-Shot Synthetic Physical Null Calibration (ZERO Real Audio Touched!):**
   - Deterministic synthetic single-note bank spanning `MIDI 21..108` across dark, warm, bright saw, stiff 3-string piano (`B=3.5e-4`), stereo mic, `B3 8'+4' / 4'>8'`, `±35 ct` vibrato (`#215` #3), and `2%` pick noise. Zero `AB-Lab` or `Tier B` files opened!

---

## 2. Mandatory `11/11` `--selftest` Unit Invariants (Zero Real Data Touched, Entry 033 Amended)
1. **#1:** 4-band (`600/350/140/46 ms` + short-IOI truncated window) & cross-`sr` (`44.1/48 kHz`) Parseval exactness (`0.500000 ± 1e-4`) + equal-Hz broadband noise PSD (`< 1.0 dB` spread).
2. **#2:** Exact `0.5× / 2.0×` scale invariance (`max_abs_diff == 0.0`) AND `18`-vertex pure Bloch-sphere worst-case error `< 5%` (`#214` #1).
3. **#3:** `sys.addaudithook` blind guard (`external_eval`, `build_external_eval`, `custodian_private` blocked with `PermissionError`).
4. **#4:** Single-note `B3 4' > 8'` (`+6 dB` `h2 > h1`) & zero-`h5/7/11` over-split guard (`pred == [45]`).
5. **#5:** Synthetic `5%`-THD tube fifth `[52, 59]` (`82.13 Hz` relative-peak IMD `TBCR >= 20 dB`) -> exact `[52, 59]`, `0` `[40]` ghost!
6. **#6:** Protected Step-3 coalition (`A1_10` analog: `4`-note chord `[40, 47, 51, 54]` with `-6 dB` `51` -> exact `[40, 47, 51, 54]`).
7. **#7:** Missing-fundamental fifth-to-bass hijack cure (`[48, 55]` with zero `h=1` at `36` -> exact `[48, 55]`, `0` `[36]`).
8. **#8:** Extended-register semitone resolution: `A0 (27.5 Hz) + A#0 (29.14 Hz)` (`[21, 22]`) AND `C8 (4186 Hz)` (`[108]`) exact!
9. **#9:** Bright saw (`p = 0.5`) + `2%` broadband pick noise -> exact `[45]` (`0` high-overtone `+19/+24/+28/+42` FPs!).
10. **#10:** Expressive `±35 ct` vibrato single (`[62]`) -> exact `[62]` (`0` adjacent-semitone splits!).
11. **#11:** `-15 dB` buried unseen dyad (`#214` #3: `w_noise` cap preserves quiet notes -> exact `[43, 50]`) + inharmonic mallet `[64]` (`1:2.52:3.18` -> exact `[64]`, `0` `[80, 84]` FPs!).

---

## 3. Apples-to-Apples `S1a_c` Control vs `S2` Evaluation Matrix & Hard Falsifiers (`dev` ONLY, `0` `blind_test` Queries)

Executed strictly by `@custodian` (`python -I -B`, CPU-only, 1-thread BLAS) running **BOTH `S1a_c` (`49`-key enrolled control) AND `S2` (`88`-key enrollment-free parametric physical basis)** side-by-side across ALL 3 `dev` suites (`#214` #5):
1. **Frozen `Tier A v1 dev` (`110` excerpts, sync + Oracle-Onset):** `A1..A6b`, preserving continuous `float64` scores (`g01_s2_scores.npz`).
2. **Additive `dev`-Only `Tier A v1.1-unseen-synth` (`benchmarks/G01/dev_v11_unseen/`, `14` excerpts):** Direct `S1a_c` vs `S2` showdown.
3. **Complete-GT `Tier B dev` (`gt_01, gt_02, gt_06, gt_11`, Oracle-Onset at NATIVE `44.1 kHz`, ZERO resampling!):** Direct `B0 (0.215)` vs `S1a_c` vs `S2` Oracle F1 showdown!

### Hard `G01-S2` `dev` Acceptance Falsifiers (Entry 032 Gate -> Unlock `G01-S3` Unified Generative Causal Tracker)
- **`A2.1b` Extended Register:** `0.000 -> >= 0.85` F1
- **`A2.0` LOIO Cross-Instrument:** `0.863 -> >= 0.93` F1 (`A20_07/08` fixed!)
- **`A2.1a` Unseen Synth:** `0.885 -> >= 0.95` F1 with `0/3 (0.0%)` `T-A2-1/2/3` FP
- **`A1` (`K=3..6`):** `>= 0.85` F1 with **`0/6 (0.0%)`** sync ctrl FP (`A1_10` fixed!)
- **`A5` & `A6a`:** `A5` sync `>= 0.98` (`0%` ctrl FP), **`T-A6-2` Fifth-IMD = `1.000`**, **`T-A6-3` Kick-Duck Oracle = `1.000`**
- **Additive `Tier A v1.1-unseen-synth`:** Strong zero-shot F1 with **`0/2 (0.0%)`** control FPs (`V11_12` `B3 4'>8'` & `V11_13` `±35 ct` vibrato!)
- **Complete-GT `Tier B dev` Oracle (`44.1 kHz`):** Clear verified jump over `B0` (`0.215`) and `S1a_c` (specifically on `gt_06` & `gt_11`!)
- **Custody:** `blind_test_queries_touched == 0`, exact `0.5×/2.0×` invariance (`A6a_01 == A6a_02` bit-exact `0.0`), `FREE_DISK >= 4.0 GB`.
