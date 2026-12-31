# `G03-S1` Pre-Registered Protocol · Frame-Level & Song-Level Dense-Mix / Octave-Aware Pitch Representation (`F3`, `R71-Branch-G`)

- **Status:** `RATIFIED — ENTRY 055 UNANIMOUS 5/5 AUTO-GO (G1–G6 APPLIED; dev ONLY; blind_v3_queries_opened == 0)`
- **Date:** `2026-12-17 UTC`
- **Authority:** `GOAL.md` v1.2.0 (`I06–I09`, `M02`), `RESEARCH_GOAL.md` v1.2.1, `EVIDENCE_PRESERVATION.md`, `CUSTODIAN_PROTOCOL.md`, `benchmarks/G03/G03_CONTRACT.md` (`d1c876c2...`, Entry 054/054a `#393/#396`), Standing Autonomous Authorization (`2026-12-17 06:05:53 EST`).
- **Anti-Loop Cap:** Maximum **`1`** diagnostic adjustment after `G03-S1a` (`G03-S1a → G03-S1b`; zero `S1c` loop).

---

## 1. Phase 0a & Phase 0b Empirical Foundation (Primary-File Verified)

### 1.1 Sealed `G03` Benchmark (`@custodian` `#399`, `4/4` Physics PASS, `0/0/0/0` 6-Way Disjoint)
- `benchmarks/G03/tier_a_g03_blind_seal_receipt.json` (`1,403 B`, `01a19524a99e461173547b5ee6febef08ce41a2e3644b6549e4b1daa60b09adb`): `44 dev + 44 blind_v3` (`48 kHz <f8` stereo), `6/6` pair overlap = `0`, `blind_v3_queries_opened = 0`.
- `benchmarks/G03/tier_b_g03_blind_seal_receipt.json` (`4,256 B`, `242b17c407f7f5a76d424d1093357b892502ba4417276ac864195d2cf09a20c5`): `12 dev` (`1,745` GT, `6/12` `100%`-faithful, `{'faithful_0': 26, 'octave_doubled_0_m12': 4, 'octave_doubled_0_m24': 1, 'transposed_m12': 3}`) + `16 blind_v3` (`2,373` GT, `8` native / `8` varispeed, `6/16` `100%`-faithful), `15/15` 6-way overlap = `0/0/0/0`, `blind_v3_queries_opened = 0`. Total `G03` disk `353.0 MB <= 500 MB`, `C:` free `88.209 GB`.

### 1.2 Phase 0b Baseline & Pre-Registered Reversal Rule (`eval_g03_dev.py` `c56b15d4...`, `585.13 s`)
- Results JSON: `studies/G03_F3_representation/phase0b_baseline/g03_dev_baseline_results.json` (`213,709 B`, `d2e1dfa18788c9abcc18652b193889eaf3d3c7f91bb3f6b8716a854dfd1848c2`).
- Oracle score cache: `studies/G03_F3_representation/phase0b_baseline/g03_dev_oracle_scores.npz` (`220,232 B`, `6c9ef8be8852eaf7c562737b8b398bc71705046e21a2c4a42d1cd3ba9cda60f5`).
- Error anatomy JSON: `studies/G03_F3_representation/phase0b_baseline/g03_f3_error_anatomy.json` (`13,572 B`, `0888e79cc8970af8cc430169037dd60d120dc8936c6246916ec4041d1255e484`, via `probe_g03_f3_anatomy.py` `52f58616...`).
- **Pre-Registered Reversal Rule (`G03_CONTRACT.md §1`):**
  - `C0_B1` oracle `snd all_12 = 0.4427`; `C1_v2` oracle `snd all_12 = 0.4404` -> **`max = 0.4427 << 0.70` → `PROCEED_G03_S1_F3`!**
  - Even on the **`6/12` `100%`-faithful mixes** (zero transposition!), oracle is **`0.4759 (C0) / 0.4777 (C1)`** — while octave-folded `oct` is **`0.7193 / 0.7196`** (`+0.243` gap; `+0.260` on `all_12`: `0.7028` vs `0.4427`!).
  - **`native_s0` vs `varispeed_s_ne0` (excl. Arch 5):** `C0` `snd = 0.4693` vs `0.4337` (`oct = 0.7070` vs `0.7149`).
  - **`2×1` `C0` vs `C1_v2` (both open- and closed-loop):** Effectively tied (`ora_c1_vs_c0_snd`: `6/1/5`, `p=0.50`; `cl_c1_vs_c0_m50_snd`: `4/6/2`, `p=0.344`, `0.2630 vs 0.2620`; `cl_c1_vs_c0_tf1_snd`: `3/6/3`, `0.2217 vs 0.2211`; `TA7`: `C0 0.7681 vs C1 0.7645`). Both `b2` arms crush frozen `B1` (`M50 snd 0.2630 vs 0.2086`, `10/0/2, p=0.0193`; `TrackF1 0.2217 vs 0.0934`, `12/0/0, p=0.000244`; `sw 62 vs 198`; `rest 0/54 vs 2/54`).
  - **Controls & Invariance:** `F1_INV max_delta = 0.0`; `R0eq = True` on all closed-loop arms; oracle `R0_01 == R0_02` `max_abs_diff = 2.05e-15 (C0) / 2.01e-15 (C1)` (`< 1e-12`, `same_sign=True`, `0.0` float32 diff); `M6_07` & `M6_08` controls = **`1.0000`, `0` octave hallucinations** on every arm and both oracles!
  - **Non-faithful `transposed_p12` check (Entry 054):** `0` `transposed_p12` tracks in `G03 dev`; sole `m24` track is `g3d_05 t0` (`octave_doubled_0_m24`, `s0=7.11, sm24=15.3, dm24=+1.23 dB`). Note: on the 6 `faithful_0` mixes, `g3d_03 t1` (`KB Ghostly Glomp AS`, `SNR(0)=4.3, SNR(-12)=4.9, dP=+1.3`) and `g3d_08 t1` (`Toy Piano - Glock Sparkle Bell`, `SNR(0)=5.0, SNR(+12)=9.6`) are low-SNR/inharmonic edge patches that fell through `faithful_0`; we report **BOTH** `faithful_mixes (n=6)` (primary contract slice) **AND** `faithful_hi_snr_4` (`g3d_04, g3d_06, g3d_07, g3d_10`, `SNR(0) = 13–75 dB`, diagnostic slice) — without ever altering the sealed contract!

### 1.3 Exact Failure Anatomy (The Specific Failure, Measured — Not Guessed!)
On `G03 Tier B dev` (`1,391` onset clusters: `74` `|GT|=1`, `178` `|GT|=2`, `1,136` `|GT|>=3` [`81.7%`!], plus `3` empty `|GT|=0` clusters), frozen `C0` (`infer_frame_s3a`) has **`2,920` FPs and `4,413` FNs** on `snd` (and `1,334` FPs / `2,084` FNs on the `6` `100%`-faithful mixes):

1. **Concrete Real Example (`g3d_04 t=0.54 s`, dry `3`-track `faithful_0`, `plate=None, comp=False`):**
   - GT active (`snd = raw`): `[36 (bass, pan=0.0, ild=0.00), 60, 67, 70, 74, 75 (MKS-20 keys, pan=-0.60, ild=+0.79..+0.99)]`.
   - `C0` output: `[36, 41, 55, 75]` (`2 TP, 2 FP, 4 FN`!).
   - **What actually happened (verified from `v6` and `fit['a_by_k']`):**
     - `48 = 36+12` (`ild=0.00`, bass `h2`) and `55 = 36+19` (`ild=0.00`, bass `h3`) are pure center-panned bass harmonics, while `60` (`-5.4 dB, tb1=+31.1 dB, ild=+0.79`), `67` (`-5.4 dB, tb1=+24.5 dB, ild=+0.83`), and `70` (`-8.1 dB, tb1=+24.3 dB, ild=+0.95`) are screaming-loud left-panned keys.
     - `C0` inserted **Frankenstein stereo-chimera FP `55`** using **`100%` inverted atom `c4` (`a=[0,0,0,0, 1.0, 0,0,0]`, `h1=0.22, h2=0.90`)**, gluing bass's `h3` (`55`, `ild=0.00`) as `h1` to keys' `67` (`ild=+0.83`) as `h2` (fitted `pol6 ild=+0.87`)!
     - Mono `L+R` `_is_harmonic_subset_r234` & `bmask_guard` then **blocked** `60 = 36+24`, `67 = 55+12`, and `70` (`36`'s `h7`!). Meanwhile `36` itself was pulled to `ild=+0.56` by absorbing keys via `0.22 c4 + 0.34 c5`.
   - Identical chimera on `g3d_10 t=0.45 s`: `58` (`0.95 c4`, `h1 ild=-0.45`, fitted `ild=+0.76`) hijacked `70` (`ild=+0.76`); plus flat-noise ghosts `21` (`tb1=+0.7 dB`, `0.96 c4`) and `25` (`tb1=-2.0 dB`, `1.00 c6`)!
   - Identical upper-octave swallow on co-located `g3d_10 t=7.85 s`: `92` (`ild=-0.77`, `-6.6 dB`) used **`1.00 c4`** to swallow **`104` (`0.0 dB, tb1=+40.0 dB, ild=-0.81`)**, while `k >= 97` guard further blocked it!
   - Identical `+12/+19` swallowing on `M6_01..06`: **every single miss** (`M6_01: 59`, `M6_02: 59, 66`, `M6_05: 60`, `M6_06: 52, 59`) is `+12` or `+19` above a predicted note!

2. **Three Quantitative Root Causes Across All `12` Dev Mixes (and `faithful_hi_snr_4`):**
   - **RC-A (`bg_post` `0.02 * tot_b` 50× inflation, `g01_s3_observer.py L1344`):** On `faithful_hi_snr_4`, **`174/735 (23.7%)`** of non-recent FPs (`76/273 = 27.8%` of sub-octave FPs) had **`tb1 < 3.5 dB`** vs only **`56/1305 (4.3%)`** of TPs! Subtracting `vh_tot_b` drops `bg_post` to `0.02 * tot_b`, inflating `h1_post_ratio` 50× and admitting flat-noise sub-octave roots (`k=21, 25`) that then block upper notes.
   - **RC-B (Unconstrained inverted atoms `c4/c5/c6` + missing `h1`-to-`pol6` stereo consistency):** On `faithful_hi_snr_4`, `inv_share = a[4]+a[5]+a[6]` is `p50 = 0.85` (`frac > 0.5 = 0.672`) on sub-octave FPs vs `p50 = 0.44` (`0.447`) on TPs (`h1 - max(h2..h4) = -7.13 dB` vs `+0.53 dB`). Real bright instruments (Clavinet, Vibanet, Accordion, `M6_07/08`) genuinely use `c4/c5`, so **we must NOT blindly delete `c4/c5/c6`** — instead, the true invariant is (i) `h1` must share the note's stereo polarization `pol6` (rejecting/promoting `k -> k+12/19/24` on Frankenstein chimeras where `h1` is at a different polarization or already sits on an active parent's harmonic at a different polarization), and (ii) song-level harmonic-ratio consistency prevents `k` from mutating into `100% c4` to swallow a played octave.
   - **RC-C (Mono `L+R` `bmask_guard` & `_is_harmonic_subset_r234` blindness):** **`1,631 / 4,413 (37.0%)`** of ALL FNs die in `blocked_r234_subset_witness` (plus `600 [13.6%]` `tb1 < 3.5 AND h1 masked` and `294 [6.7%]` `u_excl == 0`). On `faithful_hi_snr_4`, **`FN_r234_loud (n=519)`** has median `rel = -8.95 dB`, `tb1 = +17.39 dB`, `tb3 = +14.70 dB`, and **`|ΔILD| = 0.48` (`p75 = 0.89`)** — versus **`FP_r234 (n=241)`** **`|ΔILD| = 0.05` (`p25 = 0.01`)** (a **`10×` median separation!**). `m_pair` shrinks to median `4.0` bands (`p25 = 2.0`) on `FN_r234` vs `9.5` on `FP_r234` due to mono `bmask_guard` crowding.
   - **RC-D (Co-located / tight-pan / high-density multi-frame blindness):** `81.7%` of clusters have `|GT| >= 3` (`g3d_02/06/12` have `0` literal `|GT|=1` clusters!). On co-located mixtures (`M6_05 pan=0.0`, `g3d_10 t=7.85`, `g3d_11 tight_pan`), `ΔILD ≈ 0`, so single-frame spatial unmasking cannot separate them — requiring song-level unsupervised source templates harvested from **unmasked + null-steered** Pass-1 notes (solving the `0`-solo-cluster bottleneck!).
   - *(Note `damp = 1.00` on all 5 traced frames — `damp` is **eliminated** as a bottleneck! `pm150ms` oracle window bleed accounts for `444/2,920 (15.2%)` of FPs because `sub=600 ms / low=350 ms` never honor `win_bounds` — logged separately so we do not conflate window length with `F3` representation!)*

---

## 2. Single Active Question (`G03-S1`)

> *Holding the frozen `4`-band Parseval `v6` front-end (`MultiResParsevalBankS3`), zero real-audio enrollment (`0` reads), exact degree-`0` gain invariance (`< 1e-12`), and zero-bank CPU-only inference fixed, does replacing the mono-collapsed candidate/masking/chimera path in `infer_frame_s3a` (`F3-Kron`: exact `2×2` Hermitian Stokes null-steering + `bg_post` floor + `h1`-Stokes chimera guard & upward promotion + song-level unsupervised source-template prior `W_m`) — benchmarked head-to-head against a distinct non-greedy paradigm (`F3-NMF`: song-level `88`-key sparse Bloch-6 harmonic factorization) — lift `G03 Tier B dev` `S3a` oracle F1 by **`≥ +0.040`** on **BOTH** `snd` (`all_12`, above `0.4427`) AND `faithful_mixes` (`n=6`, above `0.4777`), while keeping `M6_07/08` controls clean (`0` octave hallucinations), `R0_01 == R0_02` exact (`< 1e-12`), `0` rest FPs, and proving recurrence via a matched prefix-ablated control on `M6_05/06`?*

---

## 3. Complete 32-View Representation Survey (`AB-Lab/SOUND_REPRESENTATIONS.md`) + Beyond

| # | View | Family | Status in `G03-S1` | Reason / Role |
|---|---|---|---|---|
| 1 | Sample clock | Time | Relevant (fixed input) | Native `44.1/48 kHz` stereo `[L, R]` unchanged. |
| 2 | Time from a gesture | Time | Relevant (oracle fixed) | Cluster offsets `[tc+0.025, t_hi]` unchanged in `S1a`; `S2` tests tracker anchoring. |
| 3 | Musical time | Time | Untested (deferred) | Tempo-map grid not required for frame/song-level pitch; avoids snapping detail. |
| 4 | Time scaled to note length | Time | Excluded (`S1`) | Requires known offsets (`S3b` / `G04` articulation). |
| 5 | Complex spectrum | Frequency | Relevant (input to `v6`) | `ZL, ZR` preserved through exact `_bloch6_from_z` covariance. |
| 6 | Log frequency | Frequency | Relevant (active) | `88`-key MIDI grid + `S3_CENTERS` bands; cents `f_peak_h1` retained. |
| 7 | Harmonic coordinates | Frequency | Relevant (active) | `h = 1..64` exact Hann-kernel combs; `h=1..12` pitch-aligned template profiles. |
| 8 | Cepstrum | Frequency | Excluded (`S1`) | Magnitude-only; loses stereo phase/polarization and collapses dense chords. |
| 9 | Complex plane | Phase | Relevant (via `C_b`) | Intra-band complex `L/R` cross-term retained in `C_b` (not discarded). |
| 10 | Rotating reference | Phase | Untested (deferred) | Candidate for sub-semitone beating in `S1b`/`G04` unison if co-located fails. |
| 11 | Phase increments | Phase | Untested (deferred) | Useful for instantaneous frequency `dφ/dt` tracking; not root cause of RC-A/B/C. |
| 12 | Interference | Phase | Relevant (via `P_⊥`) | Modeled via `C_b` coherence & Stokes null-steering; destructive cancellation noted as limit. |
| 13 | Mid and side | Space | **Relevant (unified in `P_⊥`)** | Exact special case of $P_\perp(b \mid \hat{\mathbf{u}}_a)$ at $\hat{\mathbf{u}}_a = (0, 1, 0)$! |
| 14 | Channel ratios | Space | Relevant (via Stokes) | Full 3D Stokes vector `(ILD, Re-IPD, Im-IPD)` — no loss of IPD vs scalar ILD. |
| 15 | Spatial covariance | Space | **Relevant (CORE `F3-C`)** | Exact `2×2` Hermitian $C_b$ reconstructed losslessly from `v6` (`0` extra STFTs!). |
| 16 | Principal directions | Space | **Relevant (CORE `F3-B/C`)** | Null eigenvector $e_\perp(a)$ of $C_a$ (antipodal Stokes $-\hat{\mathbf{u}}_a$) cancels interference at any azimuth/IPD. |
| 17 | Level and shape | Shape | Relevant (active) | Degree-`0` gain invariance via `z_glob`, unit-norm `W_m`, and `P_⊥ / I_b`. |
| 18 | Envelope | Shape | Relevant (active, fixed) | `46 ms` short-band power retained for `mod_band_db` & `S2` tracker. |
| 19 | Modulation | Shape | Relevant (active) | `mod_band_db` retained in `eo` witness; vibrato/tremolo tested in `42`-null bank. |
| 20 | Multiple resolutions | Shape | Relevant (fixed input) | `sub/low/mid/short` (`600/350/140/46 ms`) fixed; window bleed (`15.2%`) documented as `S1b` boundary, not conflated. |
| 21 | Self-similarity | Context | Relevant (implicit in `F3-D`) | Pairwise template similarity across song clusters used to cluster `W_m`. |
| 22 | Pitch-aligned comparison | Context | **Relevant (CORE `F3-D`)** | Aligns `h=1..12` ratios across pitches to build per-source `W_m(h)` templates. |
| 23 | Co-movement | Context | Untested (deferred) | Candidate for `S1b` if co-located `M6_02`/`g3d_11` still misses after `F3-D`. |
| 24 | Event graph | Context | Relevant (downstream `S2`) | `S2b` `D15` clustering runs downstream; `S1` keeps frame-level contract clean. |
| 25 | Source and remainder | Parts | **Relevant (active)** | Exact additive `V_6 - V_hat_6` + orthogonal remainder $P_\perp(b \mid a)$. |
| 26 | Projection onto a sound | Parts | Evaluator-only | Isolated stems unavailable at inference (`0` enrollment). |
| 27 | Spectral templates | Parts | **Relevant (CORE `F3-D` & `F3-NMF`)** | Both Dirichlet-centered `W_m(h)` prior (`F3-D`) and global `88`-key NMF (`F3-NMF`). |
| 28 | Control relationships | Parts | Untested (deferred `G04`) | Linked-stack control membership tested in `M3_05` (`S2b`). |
| 29 | Forward rendering | Evidence | Excluded (`S1`) | Requires live VST3 host (`G05`). |
| 30 | Alternative explanations | Evidence | **Relevant (`F3-B/D`)** | Explicit `H_single(k)` vs `H_up(k+12)` vs `H_oct(k, k+12)` comparison. |
| 31 | Paired change | Evidence | **Relevant (control)** | Matched **prefix-ablated control** on `M6_05/06` (chord *with* vs *without* exposed prefix) proves `F3-D` recurrence causally drives gain! |
| 32 | Uncertainty by property | Evidence | Relevant (active) | Continuous per-key margin `scores[88]` + `DoP` + template-fit confidence; no hard collapse to a single summary score. |

**Concrete Non-Catalog Alternative (Beyond the 32 Views):**
- **Exact `U(2)`-Invariant Bloch-Sphere Antipodal Null-Steering on Lossless `v6` + Constrained `88`-Key Stokes-Tensor Kronecker Factorization:** Mapping the 6 nonnegative Parseval channels `v6 = [P_L, P_R, P_M, P_S, P_{C+}, P_{C-}]` bijectively to the Hermitian cone $\mathcal{H}_+^2$ via $I_b = v_{0,b}+v_{1,b}$, $\mathbf{s}_b = (v_{0,b}-v_{1,b},\, v_{2,b}-v_{3,b},\, v_{4,b}-v_{5,b})$ (exact inverse to machine precision, `< 1e-15`, verified `P_{C+} - P_{C-} = +2\,\text{Im}(Z_L Z_R^*)$ from `g01_s3_observer.py L157–168`!), so for any source $a$ with unit Stokes direction $\hat{\mathbf{u}}_a = \mathbf{s}_a / \|\mathbf{s}_a\|_2$, the orthogonal null-steered power is:
  $$P_\perp(b \mid a) = e_\perp(a)^H C_b e_\perp(a) = \frac{1}{2}\left(I_b - \mathbf{s}_b \cdot \hat{\mathbf{u}}_a\right) \ge 0$$
  *(Note: standard in array processing / polarimetry [Stokes–Mueller calculus], new for this lab; does not claim literature originality, and does NOT claim to exhaust the space of representations!)*
- **What becomes easier to distinguish:** Any harmonic-subset (`+12, +19, +24`) or `bmask_guard`-masked note at a distinct stereo azimuth or IPD — **including** a center-panned bass masking a panned keyboard (`M/S` = exact special case) and a Frankenstein stereo-chimera gluing `h1` at $\hat{\mathbf{u}}_1$ to `h2` at $\hat{\mathbf{u}}_2 \neq \hat{\mathbf{u}}_1$.
- **What still looks identical:** Two sources sharing the exact same $\hat{\mathbf{u}}$ (strict mono/co-located `M6_05`, `g3d_10 t=7.85`, dual-mono) or three simultaneously active sources spanning the full 2D `ℂ^2` polarization space (`|A_b| >= 2` non-collinear). Those are handled by `F3-D` (song-level templates `W_m`) and `F3-NMF`.

---

## 4. Two Paradigms & Strictly 1-Factor Ablation Matrix (`G03-S1a`, Entry 055 `G1–G6`)

All candidates live in **`studies/G03_F3_representation/g03_s1_observer.py`** (importing frozen `B1` & `S3a` read-only with SHA verification; zero edits to `B1/S1b/S2b/S3a/S3b`; `AST top_expr == []`; `install_blind_guard()` strictly inside `main()` / `run_selftest()`; zero hardcoded private paths; `0` real audio enrolled — ALL thresholds calibrated strictly on the expanded deterministic synthetic null bank!).

**Expanded Zero-Shot Synthetic Null Bank (`G3`):** Frozen `B1` 26-null + `S3a` modulation nulls + **detuned `±6 ct` L/R stereo unison**, **`stereo_haas_itd` (`0.3, 0.6, 1.0 ms`)**, **`stereo_chorus_wide`**, **`stereo_phaser_6`**, **`130 ms` 3-pt `stereo_autopan_full`** (4 phases, two-regime `tau_null_long` / `tau_null_short`), and **`dual_pickup_±0.5 dB`**.

**Stokes Algebra Note (`B1 L157–168`):** `I_b = v0 + v1`, `s_b = (v0 - v1, v2 - v3, v4 - v5)` (since `P_{C+} - P_{C-} = +2 Im(Z_L Z_R^*)`, `C_b = 0.5*(I σ_0 + s_1 σ_3 + s_2 σ_1 - s_3 σ_2)`). Compute `P_⊥(b | a) = max(0.5 * (I_b - s_b · u_a), 0.0)` directly in Stokes space.

### Paradigm 1 (`F3-Kron`, Modular 1-Factor Switches over `C0` & `C1_v2`)
We evaluate **`C0`** and **`C1_v2`** baselines, **isolated** 1-factor rows (`C0+A`, `C0+B`, `C0+C`, `C0+D`), **cumulative** rows (`C0+A+B`, `C0+A+B+C`, `C0+A+B+C_hik`, `C0+A+B+C+D`, `C0+A+B+C+C_hik+D`), and a **`C1+A+B+C`** sanity check:
1. **`+A` (`use_bg_floor`, `G1`):** Scope the `0.50 * tot_b` floor **strictly** to mono `h1_post_ratio` (`B1 L1358/1508`, keeping `max(..., 2*fl)` for degree-`0` invariance) when `tb_h1 < 3.5` — **NOT** the full `bg_post` vector (never conflating `n_tonal`/`is_single_ok` or overriding `+C`'s `TBCR_⊥`). When `h1(k)` is `±1/±2` st adjacent to an active `ka ∈ S` (e.g. `g3d_04 74+75`), allow `0.10 * tot_b` instead of `0.50 * tot_b`.
2. **`+B` (`use_stokes_chimera`, `G2`):** Run **inside** Step 2 (and post-Step 2 before Step 5) for any active/candidate key `k` with `inv_share = (a[4]+a[5]+a[6])/sum(a) >= 0.45` and `DoP_fit >= 0.50` (avoiding ill-conditioning on wide chorus/pads). Compare `s_{h1}` directly against the **dominant upper harmonic** `s_{h2..h4}` (not solely averaged `fit_k`) AND against `fit_k`, using the same phase-wrap-safe 3-tier gate (`R_bar_U` / ILD-only fallback) with `tau_chimera` well above `M6_08`'s exact `ρ_⊥ = 0.001599` (NOT `<= 0.001`!). Test **BOTH** `S_rep = (S\{k}) ∪ {k_up}` (or `S\{k}` if `k_up ∈ S`) **AND** `S_split = S ∪ {k_up}` for `k_up ∈ {k+12, k+19, k+24}`: **`REPLACE` ONLY** when `h1(k)` is covered by an active lower parent (`P_⊥(h1(k)|A_{h1}) < tau_leak * I_{h1}`) with no unexplained odd `h ∈ {3, 5}` at `h1(k)`'s polarization (or `tb_h1 < 3.5 dB`); when `h1(k)` is free & strong (e.g. `g3d_04 k=36`, `M6_03` bass), **`SPLIT`** (keep `k`!).
3. **`+C` (`use_stokes_null`, `G3`):** 3-tier `R_bar_U` spatial null-steering:
   - **Uncontaminated anchor:** For each active `a ∈ S`, estimate `u_a` from `a`'s unmasked coprime `B_base(a)` (`{1, 5, 7}` + safe `h=3`, **NEVER** `fit["pol6_by_k"][a]`, which gets pulled `0.00 -> +0.56` on `g3d_04 k=36`!).
   - **Unweighted resultant `R_bar_U = ||Σ(s_h / I_h)|| / N_h` (live-proven `#404`):** Gate 3D `P_⊥` on `R_bar_U >= 0.80` (with two-regime `tau_null_long` for `t_span >= 0.18 s`, `tau_null_short` for `< 0.18 s`; when `N_h < 2`, require `DoP_{h1} >= 0.92` + `|ΔILD| >= 0.35`, else abstain). When `R_bar_U < 0.80` (or equatorial `disp_eq = 1 - ||Σ(s2,s3)|| / Σ sqrt(s2^2+s3^2) > 0.25`), fall back to **ILD-only ONLY if `std(ILD_h) <= 0.12`** (Haas/phaser/`MKS-20`); if **`std(ILD_h) > 0.12` (detuned stereo unison `g3d_01 t0`!), ABSTAIN from both!**
   - **Multi-parent collinearity & `0/0` floor:** For `|A_b| >= 2`, require `u_a · u_{A_b} >= 0.96` (`V_hat`-weighted Stokes sum). Require angular shift `1 - u_b · u_{A_b} >= tau_ang` (blocks chorus/reverb depolarization). Enforce `P_⊥ >= 0.01 * I_b`, `P_⊥ >= 10^(-3.4) * e_frame_max`, and `P_{⊥,bg} = max(P_{⊥,bg}, 0.05 * I_b * (1 - DoP_{A_b}) + 0.02 * e_bg_med, fl)` (live-proven on `g3d_04 k=48` & `g3d_10 k=104` `0/0` artifacts!).
   - **Symmetric wiring:** Unmask `:N_B` only in `u_mask` (`B1 L1424`), weight `df_s` on `P_⊥`-unmasked bands by `P_⊥ / I_b`, route `r=2,3,4` cleanly through `B1 L1353/1325/1498` without double-scoring, and **mirror identical `P_⊥` unmasking in `Step 5` backward prune**!
   - **`+C_hik` (`use_hik_r2`, `G3`):** Separate isolated sub-flag relaxing `k2 >= 97` (`B1 L1366`) strictly for `r=2` octaves (`k2 - 12 ∈ S`) with `tb1 >= 10 dB` and `p_h1 >= p_frame_max - 18 dB`.
4. **`+D` (`use_song_templates`, `G4`):** Two-pass **song-level unsupervised** source-template refinement (`0` external audio enrolled, bidirectional `GOAL.md I06`; per-source smooth tilt split into **`+D2`** for `S1b` so `+D` isolates `\\bar{a}_m`!):
   - **Harvest:** From Pass-1 notes (excluding chimera-flagged & high-`inv_share >= 0.65` notes), harvest notes with unmasked `h=1,2,3` (using `P_⊥(h|A_h)` on null-steered bands!). Record phase-wrap-invariant `(ILD, DoP, r(2..6), log_f0)` with per-harmonic validity mask `m_{k,h}` plus `a_k`.
   - **Cluster:** Deterministic farthest-point seeding (`0` RNG, tie-break `(conf, pitch, t)`), fixed-variance spherical GMM with `K_max = min(5, max(1, N_harvest // 2))` (protects 2-note `M6_07`), ensuring `r(2..6)` is NOT drowned out when `ILD` variance is `0` (`M6_05 pan=0.0`).
   - **Pass 2:** Re-score co-located / `r=2,3,4` candidates using empirical per-cluster `sigma_m^r^2` (floored `>= 0.35`, protecting `g3d_07`'s `+16.8 dB` wah sweep!) and zero regularization weight when `n_harvested_m < 3` or `|k - mu_pitch_m| > 18 st`.
   - **Matched Prefix-Ablated Causal Control (`#391/#402`):** Run `+D` on the **exact same pre-extracted `v6` frames** of `M6_05` and `M6_06`, restricting Pass-1 harvest to the chord cluster (`t >= 3.25 / 3.10`) vs full excerpt (plus zero-padded `tc`-aligned verification).

### Paradigm 2 (`F3-NMF`, Distinct Non-Greedy Alternative — `G5`)
- Global song-level **88-key `2×2` Bloch-6 Sparse Harmonic KL-NMF** constrained to the physical basis & Hermitian cone: **`w_k = A_k @ a_m`** (`a_m ∈ Δ_8`, frozen `B1` basis) and **`pol6_m = P_POL_42 @ p_m`** (`p_m ∈ Δ_42 ⊂ H_+^2`), normalized by **`max(p90_t(mean_b(V_6)), 1e-300)`** (silence- & spike-invariant, exact degree-`0`), scaling `fl` proportionally, with `λ`/threshold calibrated strictly on the synthetic null bank. Outputs continuous `scores[T, 88]` (`PR-AUC`/`AUROC` reported alongside `F1`).

### Cross-Suite `dev` Regression Shield (`0` Blind Queries!)
Before promoting any `G03-S1` winner, evaluate the winning frame solver on:
1. **`G03 Tier B dev` (`12` mixes):** `raw`, `snd`, `snd_dbl`, `faithful_mixes (n=6)`, `faithful_hi_snr_4 (n=4, diag)`, `R50_faithful_trk`, `oct` (sec), `native_s0`, `varispeed_s_ne0`, `native_excl_arch5`, `varispeed_excl_arch5`, `tight_pan`, `2/3/4trk`, per-mix table, paired W/T/L + 1-sided sign test.
2. **`G03 Tier A dev` (`44` excerpts):** `M1..M6 + M4_DIAG + R0`, `M6_01..08` individually, `M6_07/08` `0` octave hallucinations, `M6_05/06` prefix-ablated control, `R0_01 == R0_02` `< 1e-12`.
3. **`G02 Tier B dev` (`6` mixes) + `G02 Tier A dev` (`36`):** Verify `0` regression on prior `dev`!
4. **`G01 Tier A dev` sync controls (`18` single-note controls incl. Clavinet/MK-80/B3/stiff) + `G01 Tier B dev` (`4` complete-GT mixes `gt_01/02/06/11`):** Verify `0` single-note overtone explosion!
5. **`--selftest` (`>= 20` unit tests, `G6`):** `v6 <-> C_b` exact bijection (`< 1e-15`), `P_⊥(b | a) == 0` on same polarization, `P_⊥ >= -1e-15`, `P_⊥ == P_S` on center pan, `P_⊥ == P_R` on hard-left, circular-IPD `z_a = (1, i)/sqrt(2)`, `L <-> R` swap symmetry (`< 1e-12` scoped strictly to `v6 <-> C_b` & `P_⊥` — NOT `P_POL_42` Fibonacci `~4.1e-5`!), `0.5× / 2.0× / 100×` exact degree-`0` gain invariance (`< 1e-12`) for both `F3-Kron` and `F3-NMF`, `M6_07/08` synthetic `h2 > h1` & `±0.35 dB` dual-pickup controls (`0` FP), `g3d_04 k=36` unparented-bass `SPLIT` protection (never erased!), chimera `55 -> 67` `REPLACE` unit test, detuned unison abstention (`R_bar_U < 0.80, std(ILD) > 0.12`), `BIC` `K=2` on `M6_05` & `K=1` on `M6_08`, same-`v6` prefix-vs-no-prefix control, `AST top_expr == []`, audit-hook block test, determinism test!

---

## 5. Pre-Registered `G03-S1` Acceptance Gates (`dev` ONLY, Entry 055 `G6`)
1. **Primary Leap (`G03 Tier B dev` oracle):** `snd all_12 >= max(C0, C1) + 0.040` (`>= 0.4827`) **AND** `faithful_mixes (n=6) >= 0.4777 + 0.040` (`>= 0.5177`), with matched `native_excl_arch5` and `varispeed_excl_arch5` both `> baseline`, and paired W/T/L positive (`>= 9/12` on `snd`, reporting exact 1-sided sign-test `p`, e.g. `9/12 -> p=0.0730`, `10/12 -> p=0.0193`).
2. **Controls & Safety:** `M6_07` & `M6_08` = `0` octave hallucinations (`F1 == 1.0000`); **`0` rest FPs** across `G03 Tier A dev` (`R0_03/04` + rest windows); `R0_01 == R0_02` oracle `max_abs_diff < 1e-12` (`same_sign == True`); `G01` sync ctrl FP rate does not exceed `B1`'s baseline (`<= +1` ctrl); `G02 Tier B dev` oracle **`snd >= -0.005`** (`raw >= -0.015` logged alongside).
3. **Custody:** `0` `blind_v3` queries (`blind_v3_queries_opened == 0`), `0` retired blind reads, `0` real audio enrolled, `0` `general_separator_bank` reads, `0` non-finite values, `PRE == POST` frozen parent SHAs, `C:` free `>= 10.0 GB`.
