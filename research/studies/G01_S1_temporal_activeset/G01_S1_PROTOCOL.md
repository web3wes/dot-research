# `G01-S1` Protocol · Time-Resolved Multi-Resolution Active-Set & Causal Decay State (`S1a -> S1b`, `dev` ONLY)

- **Status:** `AMENDED WITH ENTRY 030 GUARDRAILS (#191) & SPECIALIST FIXES (#190, #192, #193, #194) -> READY FOR dev EXECUTION (0 blind_test queries!)`
- **Date:** `2026-12-16 16:45 UTC`
- **Authority:** Director Entry 029 (`#185`) + unanimous specialist synthesis (`@musician` `#184`, `@perceiver` `#186`, `@acoustician` `#187`, `@mathematician` `#188`, `@custodian` `#183`).
- **Workspace & Custody Boundary:** All code and results strictly inside `R71-Branch-G/branch/studies/G01_S1_temporal_activeset/`. Enforces `sys.addaudithook` blocking `external_eval`, `build_external_eval.py`, `custodian_private`, `pairing.json`, `composition.json`, and `waves.npz`. Evaluates strictly on **`Tier A dev` (`110` excerpts)** + **Verified Complete-GT `Tier B dev` (`4/12`: `gt_01, gt_02, gt_06, gt_11`)** (`0` `blind_test` queries!).

---

## 1. Single Active Research Question & Strict 1-Factor Decoupling

> **Active Question (`G01-S1`):** *Holding our `49`-key (`MIDI 36–84`) public cross-bank enrollment spectral dictionary `W_k^spec` and `beta = 0.5` Bloch-6 + smooth EQ `g(f)` factorization core FIXED, how much of frozen `worker_s04`'s (`B0`) real-song generalization collapse across `A1` (`K=3..6`), `A3` (async onsets), `A4` (sustain/restrikes), `A5` (Plate/Hall rests), `A6a` (fifth-to-bass hijacks), and Complete-GT `Tier B dev` is resolved by:*
> 1. **`S1a` (Factor 1 — Memoryless Multi-Res Active-Set `|S| <= 8` + Two-Layer Sub-Harmonic Coalition Cure)**, and
> 2. **`S1b` (Factor 1 + Factor 2 — Causal AR-NMF Decay State `H_k(t)` + Common-Mode Gain `g_0(t)` + Scale-Invariant Pre-Echo/Rest/Tail Gate & Multi-Harmonic Onset Innovation `u_k^+(t)`)**?

**What Remains Strictly Parked for `G01-S2` (Zero Confounding!):**
- Swapping the `49`-key enrolled spectral dictionary for an `88`-key (`MIDI 21–108`) enrollment-free parametric physical/CASA cone (targeting `A2.1b = 0/4`, `gt_06`, and additive `dev`-only `Tier A v1.1-unseen-synth`).
- `>10%` THD ET `-5.87 ct` fifth-IMD fine frequency-offset veto (though `S1a`'s pre-EQ `h1` floor + `1-for-2` coalition already directly targets `T-A6-2` at `7%` THD!).
- `G01-S3`: Convolutive diffuse stereo reverb + Axis 6b voice-track streaming (`Track-F1`) -> ONE custodian-sealed blind evaluation on untouched `Tier A blind_test` + `Tier B ext_01..ext_06` (`6/6` complete-GT confirmed in `#183`).

---

## 2. Native-`sr` Exact 3-Band Multi-Resolution Parseval Front-End (Zero Resampling!)

Consumes native `48,000 Hz` (`Tier A`) and native `44,100 Hz` (`Tier B`) stereo `float64` directly with **ZERO FIR resampling** and **ZERO clipping of `> 0 dBFS` float32 headroom** (`#186` catch!).

1. **Exact 3-Band Physical-ms Symmetric Hann STFT (`hop = 20.0 ms` -> `960 @ 48 kHz` / `882 @ 44.1 kHz`):**
   - **Low band (`f < 220 Hz`):** `L_low = 350 ms` (`16,800 @ 48k` / `15,435 @ 44.1k`), `N_fft = 32,768` (`df = 1.465 / 1.346 Hz`, `1-semi @ C2 = -17..-19 dB`, fixing `#188`'s Rayleigh catch!).
   - **Mid band (`220 <= f < 900 Hz`):** `L_mid = 140 ms` (`6,720 @ 48k` / `6,174 @ 44.1k`), `N_fft = 16,384` (`1-semi @ 220 Hz = -19.7 dB`).
   - **High band (`f >= 900 Hz`) & Short-Window Energy / Onset Clock:** `L_short = 46 ms` (`2,208 @ 48k` / `2,029 @ 44.1k`), `N_fft = 4,096` (`1-semi @ 900 Hz = -36.2 dB`, max pre-echo `<= 23 ms`!).
2. **Exact Cross-Resolution & Cross-`sr` Parseval Bloch-6 Scaling + Equal-Hz Broadband Normalization (Entry 030 #1 & `#188`):**
   - For every resolution `r ∈ {low, mid, short}` with window `w_r` and FFT length `N_r`:
     `P6_r(f) = (2.0 / (N_r * sum(w_r^2))) * B6(Z_L(f), Z_R(f))`
   - Harmonic bands `Mh` and flanking background bands `Mb` integrate strictly over matched equal-Hz widths (`w_bg = (h_hi - h_lo + 1) / n_bg`), so both tonal sinusoids AND equal-Hz broadband noise PSD (`P6_r / df_r`) have zero `8×` crossover step across `32768/16384/4096` FFTs and zero `44.1 / 48 kHz` bias!
   - *Mandatory `--selftest` Invariant #1:* Verify BOTH unit sinusoids (`0.500000 ± 1e-4` over `±2/L_r`) AND equal-Hz `50 Hz` white-noise bands have zero crossover step across all `3` resolutions AND BOTH `48,000 Hz` and `44,100 Hz`.
3. **Parallel Unaltered Absolute Level & Short-Frame Observables (`EVIDENCE_PRESERVATION.md`):**
   - Alongside gain-invariant `M1_cos6` Bloch-6 bands `V_MR(t, 6, 2B)` (`B = 286` harmonic + bg bands mapped onto native `sr` bins), preserve at every `20 ms` frame `t`:
     - `E_short(t)` (exact short-window `46 ms` stereo power in `dBFS` relative to `FS_REF`),
     - `E_MR(t)` (multi-res total band power),
     - `IC_short(t)` (short-window broadband interaural coherence `|E[L R*]| / sqrt(E[|L|^2] E[|R|^2])`),
     - Pre-EQ raw Mid harmonic peak powers `P_raw(k, h)` (`h = 1, 2, 3, 5`) and local tonal contrast `TBCR(k, h)` on `L_low / L_mid / L_short`.
4. **Fixed `49`-Key Spectral Basis `W_k^spec` (Zero Same-Take Leakage!):**
   - Extracted strictly from public `AB-Lab` `old` / `new` `enrollment` (`E_sus = [50, 700 ms)` averaged across multi-res Parseval Bloch-6 frames per enrollment take -> `W_k^spec ∈ R_+^{(6*2B) x 10}`), with exact cross-bank evaluation (`enroll_bank != source_bank`) and LOIO `keep_override` (`clav_only` / `mk80_only`) preserved identically to Step 0b!

---

## 3. Exact Two-Rung Internal Factorial Design (`B0 -> S1a -> S1b`, Single-Panel Calibrated)

### Control `B0` (Frozen Reference)
- Exact Step 0b primary numbers from `step0b_baseline/step0b_results.json` (`worker_s04.py`, SHA `b9c60e43...`).

### Rung `S1a` (Factor 1 ONLY — Memoryless Multi-Res Active-Set `|S| <= 8` + Sub-Harmonic Coalition Cure)
Evaluated per frame (or on synchronous `1.75 s` sustained centroid / oracle onset windows `[t_on + 0.04 s, min(t_on + 0.30 s, t_next)]`, memoryless):
1. **Smooth-EQ `M1_cos6` Active-Set Forward Addition up to `|S| <= 8` (`#193` Bug #1 Fix):**
   - Replace hard binary `~bmask_S` masking with **continuous unexplained-residual weighting** `rho_S(b) = clip(1 - V_hat_S^mid(b) / (V_t^mid(b) + fl), 0, 1)` inside frozen-`g` focused gain `db_foc_soft` and drop-max `db_trim_soft`!
   - Replace `z_glob`-diluted stopping with **active-cardinality scaling `dJ_card(k2 | S) = sqrt(|S|) * dJ_glob(k2 | S)`** (`sqrt(1) = 1.0` preserves exact `S04` `0`-FP single calibration; `sqrt(4) = 2.0` cancels `sqrt(5)` dilution at `K=5` with exact `0.5×` invariance!).
2. **Two-Layer Sub-Harmonic Coalition Cure (Amended per Entry 030 #3, `#190`, `#194`):**
   - **Layer A — Flat Single-Panel Pre-EQ Relative Fundamental Floor (`#194` & `#190`):** Calibrate ONE flat floor strictly from single-panel enrollment (`floor_h1 = min_enroll_h1_ratio - 4.5 dB` ≈ `-33.8 dB old / -28.2 dB new`, NO `-22 dB` `k>=48` ramp so `980/980` real Clavinet pickup-null singles pass `100%`!) and apply strictly when `(k+12) ∉ S` and `(k+19) ∉ S` (protecting `-18..-24 dB` `pp` lower octaves once `ff k+12` is active!).
   - **Layer B — Complexity-Guarded `1-for-1` (`{k_p} -> {k_p+12}`) & `1-for-2` (`{k_p} -> {k_p+12, k_p+19}`) Coalition Replacement:** Accept replacement iff `J_M1(S') < J_M1(S) - tau_coal` (`tau_coal = 0.02`) AND `k_p` fails **untrimmed** frozen-`g` exclusive support on `U_coal(k_p) = H_{k_p} \ mask(S')` (`h ∈ {1, 5, 7, 11}`, keeping `h=1` untrimmed to protect `T-A2-3` B3 organ `h5 = -79.6 dB`!).
3. **Joint Leave-One-Out Backward Prune (`|S| <= 8`):** Re-evaluate every member `k ∈ S` under frozen joint `g_all^*`, pruning weak/redundant aliases while keeping `K=1,2` + linked stacks `0%` FP.

### Rung `S1b` (Factor 1 + Factor 2 — Causal AR-NMF State `H_k(t)` + Slew-Limited `g_0(t)` + Scale-Invariant Pre-Echo/Rest/Tail Gate)
Runs causally across the `20 ms`-hop native-`sr` multi-resolution frame sequence `t = 0, 1, ..., T-1`:
1. **Strict `0.5× / 2.0×`-Invariant Unit-Matched Pre-Echo & Global-vs-Per-Note Rest Gate (Entry 030 #2, `#190` #1/#3, `#192` #2/#4, `#193` #3/#4):**
   - **Pre-onset look-ahead block:** Force `S(t) = []` when `E_short_td(t) <= -85 dBFS` (numerical floor ONLY) OR unit-matched **`E_short_td(t) / E_long_td(t) < 1e-2` (`-20 dB`)** (full-band `46 ms` vs `350 ms` time-domain stereo power -> exact `<= 1` ratio, `0` pre-echo, `0%` dark-bass `65.4 Hz` dropout!). Mid-phrase bass onsets are stamped strictly at the `L_short` (`46 ms`) causal harmonic-flux rise frame!
   - **Scale-invariant causal rest suppression (NEW pitches ONLY!):** When `dE_short <= 0.4 dB` AND `L_rel <= -18.0 dB` (or `L_rel <= -14 dB` & `ΔIC <= -0.20`) **AND zero localized multi-harmonic innovation `u_k^+(t) == 0`**, suppress ALL new phantom pitches (`k ∉ active`) — killing `13/13` `T-A5-1/A5_08` rest FPs without ever killing a newly entered `-18 dB` active melody note (`A4_06`)! Every active note `k ∈ active` closes strictly against **its OWN onset peak `H_k(t) < 0.01 * H_k(t_on)`** (or `>= 2` frames without `S1a` support).
2. **Causal AR-NMF State `H_k(t)` + Slew-Limited Broadband `g_0(t)` (`#192` #1, `#193` #2):**
   - Rate-limit `g_0(t) ∈ [10^{-3.0/10}, 10^{+2.5/10}]` (`-3.0..+2.5 dB / 20 ms`), cleanly absorbing `5 Hz ±3.5 dB` tremolo (`T-A4-2`) and `110 ms` kick-ducking (`T-A6-3`) while allowing sharp impulsive restrikes (`A4_07/08`) to break through!
   - Trigger same-pitch restrikes (`k ∈ active`, `IOI >= 100 ms`) strictly on **`>= 2` tonal harmonics (`TBCR >= 12 dB`) jumping `>= +5.0 dB` over `20–40 ms` above rate-limited `g_0(t) V_tail(t)`** (no broadband `+4.5 dB` blocker so `ff->pp` `A4_08` passes while broadband damper clack `T-A3-3` stays `0%` FP!). Report `T-A5-3b` delay-echo behavior transparently alongside `A4_07/08` (no bespoke delay hack per Entry 030 #4).
   - Run causal pre-onset differential for Bucket #2 `A3.1` (`30–60 ms`) strictly on **`L_short` (`46 ms`, `f >= 900 Hz`)** + right-truncated post-onset windows (`#192` #3).

---

## 4. Mandatory 5 `--selftest` Unit Invariants & Hard `G01-S1` `dev` Falsifiers (Entry 030)

### Mandatory `--selftest` Invariants (Before Touching Any `dev` Audio!)
1. **Cross-Resolution & Cross-`sr` Parseval + Equal-Hz Noise PSD Exactness:** Unit sines (`110/440/1760 Hz`) integrate to `0.500000 ± 1e-4` over `±2/L_r`, AND equal-Hz `50 Hz` broadband white-noise bands show `< 1 dB` variance (zero `8×` step!) across all `3` resolutions & BOTH `48,000 / 44,100 Hz`.
2. **Exact `0.5× / 2.0×` Scale Invariance:** Identical `S1a` & `S1b` discrete event outputs on `x`, `0.5 * x`, and `2.0 * x`.
3. **Zero Pre-Echo & `65.4 Hz` (`C2`) Dark-Bass Safety:** Clean tones (both `C3=48` harmonic & pure `65.4 Hz` `C2` sine!) starting at `t = 0.500 s` produce `0` active frames for `t <= 0.460 s` and `1` clean event (`0%` dark-bass dropout).
4. **`sys.addaudithook` Blind Custody Guard:** Hard `PermissionError` on `external_eval`, `build_external_eval.py`, `custodian_private`, `pairing.json`, `composition.json`, `waves.npz`.
5. **Single-Note B3 Drawbar Over-Split Guard (`#191` #3 & `#194` #2):** Bright zero-`h5/7/11` B3 drawbar single `k = 40` (`h1=1.0, h2=0.95, h3=0.60, h4=0.30`) MUST predict `[40]` (`0` `{52, 59}` coalition split!).
6. **Outputs Preserved:** `studies/G01_S1_temporal_activeset/dev_run/g01_s1_dev_results.json` + `g01_s1_scores.npz` (full `float64` continuous scores preserved!).

### Hard `G01-S1` `dev` Acceptance / Falsification Gates (Entry 029 — Zero `blind_test` Queries!)
| Benchmark Slice (`G01 dev`) | Frozen `B0` (`worker_s04`) | Required `G01-S1` (`S1b`) `dev` Pass Gate |
|---|---:|---|
| **`A1` (`K=3..6` Sync Polyphony)** | Exact `0.143` · F1 `0.664` | **F1 `>= 0.85`**, Exact `>= 0.50`, `T-A1` controls `6/6` (`0%` FP), `(k,k+7)->k-12` fixed on `A1_09, A20_04, T-A6-3` |
| **`A3` (Async Onsets/Offsets)** | Blind MIREX `50 ms` `0.011` · Frame `0.407` | **MIREX `50 ms >= 0.70`**, `T-A3-1/2/3` `0%` split/clack FP, `A3.1` Bucket #2 stagger rescue at `<= 60 ms` |
| **`A4` (Sustained/Overlapping Phrasing)** | Blind MIREX `50 ms` `0.000` · Frame `0.545` | **MIREX `50 ms >= 0.70`**, `T-A4-1/2` `0%` phantom re-onset FP |
| **`A5` (`T-A5-1` Plate & `A5_08` Hall Rests)** | **`13/13` (`100%`) rest FPs** | **`0/13` (`0%`) rest FPs**, exact `0.5×/2.0×` scale invariance preserved, `A5` sync/onset F1 `>= 0.95` |
| **`A2.0` LOIO & `A2.1a` Unseen Synthetic** | `A2.0` `0.938` · `A2.1a` `1.000` | No regression (`A2.0 >= 0.93`, `A2.1a >= 0.95`, `T-A2-1/2/3` `0%` FP) |
| **`A6a` (`T-A6-1/2/3/4`)** | `T-A6-2` `0.000`, `T-A6-3` `0.000` | `T-A6-1/4` `0%` FP, `T-A6-3` fixed (`>= 0.90` F1, `0` false splits), `T-A6-2` measured & logged transparently |
| **Complete-GT `Tier B dev` (`gt_01, 02, 06, 11`)** | Oracle `0.215` · Blind `0.191` · MIREX `50 ms` **`0.052`** | Clear measurable jump on `gt_01, gt_02, gt_11` (native `44.1 kHz`, zero resampling!) |
