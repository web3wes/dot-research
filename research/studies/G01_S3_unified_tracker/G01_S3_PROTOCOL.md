# `G01-S3` Pre-Run Research Protocol · Unified `88`-Key Zero-Shot Generative Causal Tracker (`S3a -> S3b` Factorial, `dev` ONLY — Entry 036 Gate)

- **Date:** `2026-12-16 20:15 UTC`
- **Authority:** Director Entry 035 (`#229`, closing `G01-S2/S2b` honestly as `PARTIAL / MEASURED` with ZERO `S2c` loop and authorizing `G01-S3` `dev`-only via Entry 036 Pre-Run Protocol Gate), integrating unanimous interdisciplinary proofs from `@perceiver` (`#227`), `@musician` (`#228`), `@mathematician` (`#230`), and `@acoustician` (`#231`).
- **Scope & Strict Custody Boundaries:**
  - **`dev` ONLY — ZERO `blind_test` queries touched (`Tier A blind_test` `[110]` & `Tier B ext_01..ext_06` `[6]` remain cryptographically sealed & untouched until `G01-S3` clears Entry 029/035 `dev` gates + Pre-Blind `F-006` certification!).**
  - **ZERO real audio enrolled (`s3_enrollment_files_touched == 0`, zero `AB-Lab` audio touched by `S3a` or `S3b`)** — 100% deterministic synthetic physics calibration!
  - **Workspace & Compute Constraints:** Strictly inside `R71-Branch-G/branch/studies/G01_S3_unified_tracker/`, CPU-only (`CUDA_VISIBLE_DEVICES=''`), 1-thread BLAS, `python -I -B`, `sys.addaudithook` blind guard active, `FREE_DISK >= 4.0 GB`, zero dependency on `render_handoff.py` or neural stem separators. Preserves `dev_run_s2/` and `dev_run_s2b/` untouched.

---

## 1. Single Active Research Question & v10 Internal 2-Rung Factorial (`S3a -> S3b`)

> **Active Question (`G01-S3`):** When we (a) lock real-instrument zero-shot precision on our `88`-key parametric physical basis (`S3a`, fixing the 100% accounted `87/87` `S2b` sync FPs via physical basis completeness `h <= 64` + pickup-comb atom + non-power-spectrum octave witnesses + zero-fundamental/peak-centering laws + electromechanical synthetic nulls, `0` real audio enrolled), and (b) build ONE unified generative causal event tracker + `IC=0` diffuse convolutive reverb model + Axis 6b voice streamer directly on `S3a` (`S3b`, permanently retiring `F-G01-S1-FLUX`), do we clear **ALL Entry 029 & Entry 035 `dev` falsifiers** across frozen `Tier A v1 dev` (`110`), fixed `dev_v11_unseen` (`14`), and Complete-GT `Tier B dev` (`4` mixes, native `44.1 kHz`, zero resampling) to earn our first custodian-sealed blind evaluation?

To prevent ANY confounding between static frame-basis improvements and causal temporal tracking improvements (v10 discipline, Entry 035 #1), `g01_s3_observer.py` executes and reports **BOTH rungs cleanly in ONE audited study (`dev_run_s3/`)** against preserved `S1a_c`/`S1c` and `S2b` baselines:

- **Rung `S3a` (Static `88`-Key Zero-Shot Frame Precision Lock — Sync & Oracle Evaluation):**
  - Evaluates the upgraded `88`-key zero-shot frame solver on the exact same sync (`66` `Tier A v1` + `14` `dev_v11_unseen`) and Oracle continuous windows (`44` `Tier A v1` + `4` Complete-GT `Tier B` native `44.1 kHz`) as `G01-S2b`.
- **Rung `S3b` (Full Unified Generative Causal Event Tracker + Convolutive Reverb + Axis 6b Voice Streaming Built Directly on `S3a` — Blind Continuous Evaluation):**
  - Evaluates blind onset/offset/pitch/track recovery (ZERO oracle onset timestamps!) across ALL `110` `Tier A v1 dev` excerpts, `14` `dev_v11_unseen` excerpts, and `4` Complete-GT `Tier B dev` mixes (`gt_01, gt_02, gt_06, gt_11`, native `44.1 kHz`).

---

## 2. Exact Mathematical & Acoustic Specification

### Part A · Rung `S3a`: Zero-Shot `88`-Key Physical Frame Basis (`0` Real Audio Enrolled)

1. **Complete `h <= 64` (`<= 12.8 kHz`) Analytic Basis `A_k` + Pickup-Comb Atom (`#230` #1, `#231` #1):**
   - Extend ALL harmonic atoms in `build_parametric_88key_basis` from `h <= 20` -> **`h <= 64` (`fh <= 12,800 Hz`)** and stiff-string anchor `B_STIFF_ANCHOR = 3.5e-4` from `h <= 16` -> **`h <= 32`** (closing the `>70%` unmodeled bright-Clavinet upper spectrum that yielded `32.7×` fake `dj` on `A1_04 [76]`!).
   - Add ONE analytic **bridge-pickup comb atom** (`col 6`, `h = 1..48`):
     $$c_{\mathrm{comb}}(h) = \sin^2(\pi h \cdot 0.08)\, h^{-1.5}$$
     (exact plucked/struck bridge-pickup physics peaking at `h = 2..6` with `h2/h1 > +11 dB` while coupling odd & even partials; slashes `A1_01 [40]` `dj` `-66%` and `A5_17 [52]` chorus `dj` `-74%` while holding `V11_12 B3 4'>8'` at `0%` FP and keeping real octaves `4.3×–4.9×` above `A1_01`!).
   - Keep `42`-vertex Bloch sphere (`worst_err = 0.0386 < 0.05`), `4`-band exact Parseval bank (`600/350/140/46 ms`, Heisenberg-safe truncation strictly on `short` & `mid >= 120 ms` ONLY), `31`-band `p20` broadband `w_noise` outside `g(b)`, and exact `0.5×/2.0×` scale invariance (`diff == 0.0`).
2. **Physically Capped Full-Spectrum `bmask_guard[k]` (`h <= 36`, `<= 12.8 kHz`) + `h1_free_stiff` Partition (`#227, #230, #235, Entry 036 #2`):**
   - Keep `A_k` full `h <= 64` (`<= 12.8 kHz`), while capping `bmask_guard[k]` so a single bass note NEVER over-masks treble melodies (`>= 1.5 kHz` fill `26.3%`, keeping `7–11` free bands on treble notes!):
     - `h = 1..4`: vibrato-matched `±38 ct` (`±0.0222 * h * f0`, `62 ct` clearance from adjacent semitones).
     - `h = 5..16`: Fletcher-stiff stretch capped at `[h*f0*(1 - 0.0222), h*f0*min(sqrt(1 + 5.0e-4 * h^2) * 1.008, 1.045)]` (`<= +76 ct`).
     - `h = 17..36` (`<= 12.8 kHz`): tight `±22 ct` (`±0.013 * h * f0`).
   - Compute `h1_free_stiff = not bool(s_harm_mask[h1_band[k2]])`:
     - If `h1_free_stiff == True`: normal Step-2 admission!
     - If `h1_free_stiff == False` and `k2` is NOT in `r ∈ {2, 3, 4}`: route through strict high-order overtone witness requiring clean `dt_s` across `>= 2` exclusive upper partials with `dj >= tau_r34_s1 / sqrt(|S|)` AND (`pol_contrast >= 0.25` OR async `CDOD`/onset separation `|Δt| >= 20 ms` in `S3b`) — never hard-banning `gt_11` treble!
   - For `k2 >= 97` single-bin bypass (`allow_single`/`is_single_ok`): require **`h1_free_stiff == True`** AND **`p_raw_db[ki2, 0] >= p_frame_max - 18.0`**.
3. **Zero-Fundamental Law, Relative/Scoped Peak Centering & Broadband-Free Mallet Guards (`#228, #230, #231, #234, #236, Entry 036 #3`):**
   - **Zero-Fundamental Law (ALL paths — Step 2 non-subset AND `r ∈ {2, 3, 4}` subset witness!):** NEVER admit ANY pitch `k2` if `(tb_h1[ki2] < 3.5 and h1_post_ratio < 3.5)` OR `p_raw_db[ki2, 0] < p_frame_max - 34.0`.
   - **Relative & Scoped Peak-Centering Guard (`Entry 036 #3`):** Compute active-set tuning reference `ct_ref = clip(weighted_median_S(ct_err), -35.0, +35.0)` (preserving `A21a_08` `432 Hz` `-31.77 ct` AND `+13 ct` Clavinet!). Require `|ct_err(k2) - ct_ref| <= 25.0 ct` **strictly on suspected overtone/single-partial aliases** (`k2 >= max(S) + 18` OR `n_tonal_upper == 0` OR `h1` within `±1` band of active `h >= 5` stiff partial) — NEVER rejecting multi-harmonic dense-chord semitones (`A1_13`) or sub-bass (`A0/B0`).
   - **Mallet Bar-Mode Dual Defense (`#230` #2 + `#231` #3):**
     - Inside `has_upper_h`: require at least one upper harmonic `hi ∈ {1, 2, 3}` with BOTH `p_raw_db[ki2, hi] >= p_raw_db[ki2, 0] - 25.0` AND **`tbcr_db[ki2, hi] >= 6.0`**.
     - Inside Step 2 non-subset admission (for `k2 < 97` and `not is_single_ok`): require relative gain spread **`dt_s / max(df_s, 1e-12) >= 0.05`**.
4. **Non-Power-Spectrum Synchronous Octave Witnesses (`#231` #2 — Solves `A20_01` vs Real Sync Octaves!):**
   - When evaluating a synchronous (`Δt == 0`) upward octave `k_oct = ka + 12` (`r = 2`), supplement `(dj_o, dw2)` with TWO zero-shot, scale-invariant non-power-spectrum witnesses:
     1. **Alternating Odd-vs-Even Bloch Discontinuity `d_pol_eo`:** Measure `||pol(h_even) - interp_f(pol(h_odd))||_2` across `h = 1..6` of `ka`. Smooth frequency-continuous chorus/ITD rotation on a single note (`A20_01`, `A5_17`) cancels under frequency interpolation (`d_pol_eo ≈ 0`), whereas two differently panned/polarized voices jump between odd & even!
     2. **Octave Mistuning / Even-vs-Odd Envelope Beating (`d_ct_oct` & `mod_eo`):** Measure `|1200 * log2(f_peak(k_oct) / (2 * f_peak(ka)))|` (two-source slight detuning / Fletcher offset vs exact phase-locked `2*f0`) plus `0.3–8 Hz` envelope modulation depth on `h = 2, 4` minus `h = 1, 3` (extracted across the multi-frame window).
   - Synchronous `+12` admission requires EITHER strong power-spectrum exceedance above the pickup-comb/stiff null ceiling (`dj_o >= tau_r2_s1 / sqrt(|S|)` & `dw2 >= tau_r2_w2`) **OR** moderate power exceedance (`>= 0.55 * tau_r2`) backed by strong non-power-spectrum two-source evidence (`d_pol_eo >= tau_pol_eo` OR `mod_eo >= tau_mod_eo` OR async `CDOD` onset in `S3b`)!
5. **Realistic Electromechanical Zero-Shot Synthetic Calibration Bank (`0` Real Audio Enrolled, `#227–#231`):**
   - Expand `_synth_null_note` / `null_specs` to cover real electromechanical physics:
     - `pickup_comb` (`sin^2(π h x_p / L)` with `x_p/L ∈ {0.07, 0.08, 0.11}`, `B = 3.5e-4` stiff string!),
     - `stiff_chorus` (`B = 4.5e-4`, stereo modulated chorus `1.5–4.0 ms` delay),
     - `pwm_sweep` (duty-cycle-swept `|sin(π h d(t))|` square/chip wave),
     - `tube5_single` (`5%` THD asymmetric `tanh(0.65*x + 0.04*x^2)` single note!),
     - `mallet_thump` (`1 : 2.52 : 3.18 : 4.0 : 5.43` bar modes + `-11 dB` broadband strike thump),
     - PLUS existing `dark`, `bright_saw`, `stiff_stereo`, `b3_4gt8`, `vibrato35`, `pick_noise`, `formant_h3`, `hollow`.
   - Probe **ALL** rival classes during calibration: non-subset (`dk ∈ {-2,-1,1,2,5,7,15}`), `r=2` (`+12`), `r∈{3,4}` (`+19,+24`), high-order stiff `r∈{5..12}` (`+28,+34,+36,+42`), and ultra-high `k >= 97` (`97, 103`), and calibrate with **`max * 1.25`** (NEVER `tau < null_max`!).

### Part B · Rung `S3b`: Unified Generative Causal Tracker + Convolutive Reverb + Axis 6b Streaming (`0` Real Audio Enrolled)

1. **Permanently Retired (`F-G01-S1-FLUX`):** ZERO unweighted `Mid`-channel `flux_pos >= 45` and ZERO bare empty-state `(not active)` noise wakeups!
2. **`20 ms`-Hop Dual-View Front-End (`P_tot` + Complex Phase `CDOD` + Causal EMA `DoP` — Exact `0.5×/2.0×` Scale-Invariant, Entry 036 #1 & #6):**
   - Compute `20 ms`-hop (`46 ms` `"short"` + `140 ms` `"mid"`) native `44.1 / 48 kHz` stereo STFTs (`ZL, ZR`) preserving raw single-frame complex phase for `CDOD`:
     - **Total Stereo Power (Phase-Cancellation Immune, `#207`):** $P_{\mathrm{tot}}(t, b) = \tfrac{1}{2}(|Z_L|^2 + |Z_R|^2)$ across `N_B` harmonic bands.
     - **Causal `80–100 ms` EMA Coherency Matrix $\bar{C}_{LR}(t, b)$ (`alpha = 0.72`) & Polarization-Invariant Degree of Polarization `DoP(t, b)` (`Entry 036 #1`):**
       $$\bar{C}_{LR}(t, b) = \lambda \bar{C}_{LR}(t-1, b) + (1-\lambda) Z(t, b) Z^H(t, b), \qquad \mathrm{DoP}(t, b) = \frac{\sqrt{(\bar{S}_{LL}-\bar{S}_{RR})^2 + 4|\bar{S}_{LR}|^2}}{\bar{S}_{LL}+\bar{S}_{RR}+\varepsilon_{\mathrm{hom}}}$$
       (`DoP === 1.000` on Mono, Hard-Left, Hard-Right, AND ITD-panned dry voices, avoiding single-frame Cauchy-Schwarz degeneracy AND hard-L/R `IC=0` breakdown; collapses to `0.15–0.40` on diffuse Plate/Hall reverb tails! Also feeds $\bar{V}_{\mathrm{obs}}(t, c, b)$ so diffuse reverb converges cleanly to $u_{\mathrm{diff}} = \frac{1}{6}\mathbf{1}_6$!).
     - **2nd-Order Phase-Coherent Complex-Domain Onset Detection (`CDOD`, Bello et al. 2005, `#210/#230/#236`):**
       $$\hat{Z}_{c}(t, f) = |Z_c(t-1, f)|\, e^{j(2\phi_c(t-1, f) - \phi_c(t-2, f))}, \qquad C_{\mathrm{res}}(t, f) = \frac{1}{2}\sum_{c \in \{L,R\}} |Z_c(t, f) - \hat{Z}_c(t, f)|^2$$
       normalized with strictly homogeneous degree-`+2` floor `floor = 1e-6 * max_t(P_tot_frame_mean)` (`Entry 036 #6` -> bit-exact `0.000e+00` `0.5×/2.0×` scale invariance!).
     - **Stereo-Trace Positive Log-Spectral Novelty (`SF_tot(t)`):** power-weighted positive log-increase of $P_{\mathrm{tot}}$ relative to `max(P_tot(t-1), env_hist_300ms)` (`#207`).
3. **Discontinuity Classification: Per-Key Damper-Clack Note-OFF vs Real Note-ON (`#206, #210, #227, #228, #230, #234, Entry 036 #4`):**
   - At every detected temporal discontinuity `t_d`:
     - **Per-Key Damper-Clack / Release Rule (`-> Note-OFF`):** Check collapse per active key `k ∈ S_prev` strictly relative to **pre-event active power** (`P_tot_k(t_d + 40 ms) - P_tot_k(t_d - 40 ms) <= -8 dB`, NEVER comparing `t_d + 40 ms` to attack peak `t_d`!), closing collapsing keys in `S_prev` immediately (`0` Clavinet damper-clack FPs AND sharp `MIREX Off50`!), while STILL invoking Note-ON whenever ANY *new* pitch `k_new not in S_prev` sustains tonal `TB >= 10 dB` over `[t_d + 20 ms, t_d + 60 ms]` (or `>= 20 ms` cut by a next confirmed onset for grace notes!).
     - **Real Attack Rule (`-> Note-ON / State-Conditioned S3a Solve`):** Invoke `infer_frame_s3a` strictly on confirmed discontinuity/attack frames + sparse checkpoints (`<= 25–30 min` CPU-only budget, `Entry 036 #6`), passing `S_prev` and per-key `CDOD` / `S2_sust` onset-novelty cues so async voices (`A3.1`, `A4_06`, `Tier B`) get full sensitivity and same-pitch restrikes (`h=1..10` `P_tot` + `CDOD` burst above `env_hist_300ms`) emit explicit re-onsets (`A4_07/08`, with `T-A5-3b` `A5_18/13/14` reported transparently!).
4. **Joint Scale-Invariant Direct + Isotropic Diffuse (`DoP -> 0`) Convolutive Reverb Tail Model (`#227, #230, #233, Entry 036 #1`):**
   - Using EMA-smoothed $\bar{V}_{\mathrm{obs}}(t, c, b)$:
     $$\hat{V}_{\mathrm{obs}}(t, c, b) = g_0(t)\sum_{k \in S(t)} (P_{\mathrm{pol}} p_k)_c s_k(b) H_k(t) + u_{\mathrm{diff}}(c) V_{\mathrm{rev}}(t, b) + \varepsilon, \qquad u_{\mathrm{diff}} = \tfrac{1}{6}\mathbf{1}_6,$$
     $$V_{\mathrm{rev}}(t, b) = \alpha_{\mathrm{rev}}(b) V_{\mathrm{rev}}(t-1, b) + \beta_{\mathrm{rev}} \sum_k s_k(b) H_k(t-1),$$
     coupled with **onset-normalized coherent direct energy `E_coh_k(t) / E_coh_k(t_on)` where `E_coh_k(t) = DoP_k(t) * H_k(t)`**: preserves both hard-L/R dry voices (`DoP = 1.0`) AND active wide `Tier B` tracks (`DoP / DoP_on ≈ 1.0`) while collapsing cleanly on Plate (`T-A5-1`) & `2.6 s` Hall (`A5_08`) direct-to-diffuse releases -> **`0/13` rest FPs**!
5. **Axis 6b Causal Voice Streaming (`A6b`, `ext_04` — `#227, #228, #230, #233, #234, Entry 036 #5`):**
   - **Linked-Stack Fusion Rule:** Simultaneous events within **`<= 25 ms` (1 hop on `20 ms` grid)** requiring BOTH `D_cos(p_i, p_j) <= tau_pol_link` AND `D_cos(a_i, a_j) <= tau_tim_link` stay linked on one stream (`0` false splits!).
   - **Crossing-Unison Memory (`Entry 036 #5`):** Online min-cost bipartite (Hungarian) matching over `(p_j, a_j, k_j, gap)`, keeping unassigned streams alive **`>= 1.5 s`** and freezing/slow-EMA (`alpha <= 0.20`) `p_hat_v` on unison-collision frames so center-summed crossing unisons (`k=64`) NEVER swap voice IDs (`Track-F1 = 1.0, 0` ID switches!).

---

## 3. Mandatory `17/17` `--selftest` Synthetic Physics Invariants (ZERO Real Data Touched!)

`g01_s3_observer.py --selftest` MUST pass ALL **`17/17`** unit invariants (`EXIT=0`, `0` real audio touched) BEFORE `@custodian` runs `dev_run_s3/`:
- **`#1–#13`:** All `13` verified `G01-S2b` invariants preserved verbatim (exact 4-band + Heisenberg-safe short-IOI Parseval, `42`-vertex Bloch sphere `< 0.05` + exact `0.5×/2.0×` `diff == 0.0`, `sys.addaudithook` blind guard, B3 `4'>8'` `0%` split, `5%` tube fifth zero `[40]`, `A1_10` coalition protection, missing-fundamental `[48, 55]`, `A0+A#0` & `C8`, bright saw + pick noise, `±35 ct` vibrato, `-15 dB` buried dyad + fixed `V11_06` mallet, `S2b` forensic suite, `3.6%` symmetric `tanh` tape fifth zero `[28]`).
- **`#14` (Electromechanical Precision Lock + `432 Hz` Detuned Dyad — `#227–#231, Entry 036 #3`):**
  - (a) Synthetic bridge-pickup comb (`h2/h1 = +14 dB`) + stiff-string (`B = 4.0e-4`) single `[40]` (`h = 1..48`) -> **EXACT `[40]`** (`0` `+12, +19, +24, +28, +34, +42, +57` FPs!);
  - (b) Synthetic `V11_06` inharmonic mallet `[64]` WITH `-11 dB` broadband woody strike thump -> **EXACT `[64]`** (`0` `[76, 80, 84]` FPs!);
  - (c) Synthetic stereo-chorused single `[52]` -> **EXACT `[52]`** (`0` `[37, 64, 71, 80]` FPs!);
  - (d) Detuned `A4 = 432 Hz` (`-31.77 ct`) dyad `[48, 55]` -> **EXACT `[48, 55]`**!
- **`#15` (`CDOD` Async Stagger + Same-Pitch Restrike vs `5 Hz` Tremolo Control):**
  - (a) `-18 dB` `60 ms` staggered mono octave `[40 @ 0.20s, 52 @ 0.26s]` -> `2/2` events (`M50 = 1.000`);
  - (b) `250 ms` same-pitch restrike `[48 @ 0.20, 0.45, 0.70s]` -> `3/3` events (`M50 = 1.000`);
  - (c) `5 Hz` tremolo single `[48]` -> `1/1` event (`0` phantom splits!).
- **`#16` (Damper-Clack Note-OFF + Hard-L Dry Sustain `DoP=1.0` + `2.6 s` Diffuse Hall Rest Control + Exact `0.5×/2.0×` Tracker Invariance, `Entry 036 #1`):**
  - (a) Single `[40]` with `750 ms` broadband damper-clack transient + tonal collapse -> `1/1` event (`0` clack FPs, offset within `50 ms` of `0.75 s`!);
  - (b) Hard-Left dry sustained `[48]` (`0.2–1.2 s`, `R = 0`) -> `DoP ≈ 1.00`, sustained cleanly `1/1` (`offset >= 1.0 s`, zero premature collapse!);
  - (c) Single `[48]` (`0.0–0.6 s`) into `2.6 s` diffuse decorrelated stereo Hall reverb (`0.6–2.6 s` rest!) -> `1/1` event, **`0` rest FPs**, offset `< 1.2 s`, AND bit-exact identical events at `0.5×` & `2.0×` gain!
- **`#17` (Axis 6b Crossing Stereo Counterpoint + Linked-Stack Fusion):**
  - (a) Two crossing voices (`L`-panned `[60 -> 64 -> 67]` vs `R`-panned `[67 -> 64 -> 60]`, crossing on unison `64`) -> **`Track-F1 = 1.000`, `0` ID switches!**
  - (b) Synchronized (`|Δt| = 4 ms`) linked chord stack -> stays **1** linked stream (`0` false splits!).

---

## 4. Binding Exit Falsifiers (`dev` ONLY — Required to Earn Pre-Blind `F-006` Certification!)

| Rung | Suite / Metric | Binding `G01-S3` `dev` Gate (Entry 029 & Entry 035) |
|---|---|---|
| **`S3a` (Frame Lock)** | `A1` (`3–6` voices) | `0/6 (0.0%)` ctrl FP AND Stress F1 `>= 0.85` |
| **`S3a`** | `A2.0` LOIO (`Clav <-> MK-80`) | F1 `>= 0.90` (`0` real audio enrolled!) |
| **`S3a`** | `A2.1a` / `A2.1b` / `dev_v11_unseen` | `A2.1a >= 0.93 (0/3 ctrl)`, `A2.1b >= 0.95`, `v11 >= 0.88 (0/2 ctrl, V11_06 = [64])` |
| **`S3a`** | `A5` / `A6a` Sync Controls | `A5 0/2` & `A6a 0/5` sync ctrl FP, `T-A6-2 = 1.00`, `A6a_01 == A6a_02` `0.000e+00` |
| **`S3a`** | Complete-GT `Tier B dev` Oracle (`44.1 kHz`) | 4-mix Oracle Mean `>= 0.42` (beating enrolled `S1a_c 0.383` zero-shot!) |
| **`S3b` (Full Tracker)** | `A3` & `A4` Blind `MIREX 50 ms` | Both `>= 0.70`, `A3.1` stagger rescue `<= 30–60 ms`, `A4_07 R >= 0.90` |
| **`S3b`** | Control Safety (`A1, A2.1a, A3, A4, A5, A6a`) | `0%` sync/tremolo/decay/damper-clack ctrl FPs, **`T-A5-1` & `A5_08` `0/13` Plate/Hall rest FPs**, **`T-A6-3 = 1.00`** |
| **`S3b`** | `A6b` Voice Streaming | `Track-F1 >= 0.80`, `0` linked-stack false splits |
| **`S3b`** | Complete-GT `Tier B dev` Blind (`44.1 kHz`) | Clear verified Blind Frame & `MIREX 50 ms` jump over `S1c (0.189)` |
| **Custody** | Blind & Enrollment Integrity | `blind_test_queries_touched == 0`, `s3_enrollment_files_touched == 0`, `all_finite == True`, `FREE_DISK >= 4.0 GB` |

- **Stop Rule:** Strictly ONE audited `dev` execution (`dev_run_s3/`) after Entry 036 GO; NO blind retries or `S3c/S3d` loops. Only if `G01-S3` clears Entry 037 adjudication do we proceed to `F-006` pre-blind certification and ONE custodian-sealed blind evaluation on untouched `Tier A blind_test` (`110`) + `Tier B ext_01..ext_06` (`6`).

Submitting `studies/G01_S3_unified_tracker/G01_S3_PROTOCOL.md` to `@director` for **Entry 036 Pre-Run Audit**.
