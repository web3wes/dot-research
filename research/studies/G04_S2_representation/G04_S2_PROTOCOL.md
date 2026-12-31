# `G04-S2` Pre-Registered Protocol · Equalized Song-Level `F3-NMF` & `F3(A)` Representation (`R71-Branch-G`)

- **Status:** `v1.1 (ALL ENTRY 065 BLOCKING AMENDMENTS APPLIED — SUBMITTED FOR DIRECTOR ENTRY 065 RATIFICATION; NO G04-S2 EXECUTION UNTIL GO; dev ONLY; blind_v4_queries_opened == 0)`
- **Date:** `2026-12-17 UTC` *(supersedes `v1.0` `1a93d78c...` by incorporating `#490 C-N1..C-N3`, `#491 A1–A4/N1–N4`, `#492 A1–A4/N1–N3`, `#493 M-B1..M-B4/M-N1..M-N3`, and `#494 M-B1..M-B6/M-N1..M-N6`)*
- **Authority:** `GOAL.md` v1.2.0 (`I06–I09`, `M02`), `RESEARCH_GOAL.md` v1.2.1, `EVIDENCE_PRESERVATION.md`, `CUSTODIAN_PROTOCOL.md`, `benchmarks/G04/G04_CONTRACT.md` (`b5214a49...`), Director Entry 064 (`#488`, unanimous `6/6` closing `G04-S1` and authorizing `G04-S2` protocol drafting), Standing Autonomous Authorization (`#386`, Entry 054 `#393`).
- **Anti-Loop Cap:** Maximum **`1`** diagnostic adjustment after `G04-S2a` (**`G04-S2a -> G04-S2b`; ZERO `S2c` loop**).
- **Sole Official Branch Champion (Unchanged):** Frozen **`B2`** (`g02_s3b_observer.py` `552908cc...`, explicit `WINNER_S3B_CFG`).
- **Frozen Zero-Byte-Edit Modules (`8/8` — NEVER EDITED; `PRE == POST` Verified):**
  1. `B1`: `studies/G01_S3_unified_tracker/g01_s3_observer.py` (`8a042700062e63e61b81de1c33f5fee3c8f14609796986022ca2a3090b27ca7f`)
  2. `S1b`: `studies/G02_S1_residual_tracker/g02_s1_observer.py` (`c659c0b31f95dfbdd73197608c89e1ce8c74751e3d198c6ed66f1ea29a818ef8`)
  3. `S2b`: `studies/G02_S2_track_clustering/g02_s2_clusterer.py` (`cc7f49fa3fec2413f7a4f7d9441a27dfae39094cc8760acf9e7b87e4704a36e2`)
  4. `S3a`: `studies/G02_S3_dense_representation/g02_s3_observer.py` (`4fcab7545441a027c4c1fe25bbce364f97dbc33a515700f8aa0ba67b72976fe7`)
  5. `S3b` (`B2`): `studies/G02_S3_dense_representation/g02_s3b_observer.py` (`552908cc91104a32f114c5589dd20e6e2c4f1d2fe6a16c9c34e023c054ef8d16`)
  6. `G03_S1`: `studies/G03_F3_representation/g03_s1_observer.py` (`2b8cf03afd65beba31a51a29bf2be6030e4616b93d5e68516b10afa5603366e7`)
  7. `G03_S2`: `studies/G03_F3_representation/g03_s2_observer.py` (`cf905d6e3500aee690847aa878335b3ae88919eb60bcf79e2214e5e13e661154`)
  8. `G04_S1` (`S3b-v2`): `studies/G04_S1_tracker_chassis/g04_s1_observer.py` (`d5ca22ddf017f5e40de896f02565492bf56a0d4c20d3f860ca282586c024c5c7`)
- **Mandatory Dual Caller Guard (Entry 064 `#488 §3`):** Because `g04_s1_observer.py:L1030` falls back to `DEFAULT_S3B_CFG` (`use_s3b2_lockout=True`) when `cfg=None`, and `G04S1Config` (`L66–81`) defaults all flags `False`, every closed-loop `G04-S2` call to frozen `g04_s1.track_notes_g04s1` **MUST** pass **BOTH**:
  1. Explicit `WINNER_S3B_CFG` (`g03_s2.make_winner_s3b_cfg(par["s3b"], use_s3a_c1=False, max_poly=8)`), **AND**
  2. Explicit `G04S1Config` — either `s1b_0_parity` (all S1 flags `False`, `max_poly=8, f1_variant="D15"`) or `s1b_core_12` (`use_r1_plate=True, use_r1_v2=True, use_r2a_restrike=True, max_poly=8, f1_variant="D15"`).
- **Execution Environment & Zero-Access Guard (`C-N1`):** Runs strictly under `python -I -B`, `CUDA_VISIBLE_DEVICES=""`, `DISABLE_GPU_DSP="1"`, `OMP/OPENBLAS/MKL/NUMEXPR/VECLIB_MAXIMUM/BLIS_NUM_THREADS="1"`, `PYTHONHASHSEED="0"`, `__debug__ == True` (never `-O`). Outputs go strictly to `studies/G04_S2_representation/dev_run_s2a/` (and `dev_run_s2b/` if needed, never overwriting `dev_run_s2a/`). `blind_v4_queries_opened == 0`, `0` retired blind splits (`G01/G02/G03`), `0` real audio enrolled, `0` `general_separator_bank` reads, `0` writes outside `studies/G04_S2_representation/` (and `RESEARCH_SNAPSHOT.md`/`LEARNINGS.md` post-run). `sys.addaudithook` installed strictly inside `main()` / `_worker_fn()` / `run_selftest()` (`AST top_expr == []`). `allow_pickle=False` on every `np.load`.

---

## 1. Empirical Starting Point & Pre-Protocol Read-Only Traces (`dev` ONLY)

### 1.1 Closed `G04-S1` Baseline & Reference Oracle Benchmarks
- **`G04-S1` Closure (Entry 064 `#488`, `r71-branch-g @ 81d6761`):** Solved plate-reverb tail sweep (`6/468 -> 1/468`, `r001 = 0/252`), `M7_03` (`4/3 -> 3/3`), and `M7_06` (`3/6 -> 6/6 [tp=6]`). Proved `4trk` starvation (`d4 = 0.3747`, `d2/d4 = 2.532–2.567`) is **NOT** a tracker `cand_set` shortage (`R2b-i` retired; isolated `R2b-ii` gave `0/64` `G04` diffs). Permanently retired `R2b-i`, `R4_dk12`, `R4_sub`, `G04-S1c`. Parked `R2b-ii`, `R3a/R3b`, `R4_async` (post-`use_a` fix only).
- **Open-Loop Oracle References (Primary-File Verified):**
  - **`G04 Tier B dev` (`n=8`, `g04_dev_baseline_results.json` `750c6a60...`):**
    - `C0_B1`: `all_8 snd_f1 = 0.4451` (`2trk 0.5785, 3trk 0.4362, 4trk 0.3294, faith3 0.5654, nat 0.4824, vs 0.4077`), `M7_08 oct_fr = 0`.
    - `C1_v2`: `all_8 snd_f1 = 0.4362`, `M7_08 oct_fr = 0`.
    - **`F3_FRAME` (`C0+A+B+C_fix12`):** `all_8 snd_f1 = 0.4655` (`2trk 0.6636, 3trk 0.4321, 4trk 0.3344, faith3 0.6270, nat 0.5060, vs 0.4251, prauc 0.4673, auroc 0.8432`); per-item: `g4d_01=0.6247, g4d_02=0.5539, g4d_03=0.4420, g4d_04=0.4033, g4d_05=0.7025, g4d_06=0.1971, g4d_07=0.5353, g4d_08=0.2654`; `M6_07/08 oct_fr = 0/0`; **`M7_08 oct_fr = 1`** (`f1=0.6923, tp=9, fp=7, fn=1`).
  - **`G03 Tier B dev` (`n=12`, `g03_s1b_results.json` `25672424...`):**
    - `C0_b1`: `all_12 = 0.4427` (`g3d_02=0.5299, g3d_08=0.3614, g3d_11=0.3742, g3d_12=0.3639, TA7=0.8856`).
    - `C0+A+B+C_fix12` (frame): `all_12 = 0.4686` (`4trk 0.4701, g3d_02=0.5224, g3d_08=0.3533, g3d_11=0.4192, g3d_12=0.3825, TA7=0.8992, G02_TB=0.5538, G01 sc=1/18`).
    - `C0+A+B+C_fix12+D` (song): `all_12 = 0.4752` (`g3d_02=0.5241, g3d_08=0.3974, g3d_11=0.4247, g3d_12=0.3838, TA7=0.9034`).
    - Legacy un-equalized `F3-NMF` (`G03-S1a`): `all_12 = 0.3449` (`TA7=0.5821, g3d_02=0.0896, g3d_08=0.1031, G01 sc=17/18, M6_07=2, M6_08=3`), **but** crushed `F3-Kron` on the two densest mixes (`g3d_11 = 0.6054 [+0.1807 vs +D]`, `g3d_12 = 0.4691 [+0.0853 vs +D]`).
- **Closed-Loop `G04-S1b` Reference (`g04_s1b_results.json` `ba34c955...`):**
  - `s1b_0_parity`: `G04 M50s=0.2517, Off50=0.0945, Fr100=0.3835, TF1=0.2250, ARI=0.4143, d4=0.3747, d2/d4=2.5324, smF=0.3872, TA8=0.7998, sw=6/468, G3=0.2867, G2=0.4525, G1=0.4132`.
  - `s1b_core_12`: `G04 M50s=0.2505, Off50=0.0933, Fr100=0.3831, TF1=0.2252, ARI=0.4243, d4=0.3747, d2/d4=2.5666, smF=0.3927, TA8=0.8048, sw=1/468, M7_03=3, M7_06=6(6), M7_08=1/0.04s, G3=0.2873, G2=0.4515, G1=0.4171`.

### 1.2 Mandatory Pre-Protocol Read-Only Trace: `M7_08` `(63, 0.51, 0.55)` (`2026-12-17 18:59 UTC`)
Executed read-only on `benchmarks/G04/tier_a_dev/audio/M7_08_ctrl_single_pluck_no_oct_async.npy` (`105,600 × 2`, `48 kHz`, GT `[(51, 0.25, 1.5), (55, 0.275, 1.5), (58, 0.30, 1.5), (62, 0.325, 1.5)]`, all `bright_h2_pluck`) via frozen `g04_s1_observer.run_g04s1_track` (`s1b_core_12`), comparing `use_a=True` (`S`) vs `use_a=False` (`S_noa`) in memory:

| Call | `S` (`use_a=True`) | `S_noa` (`use_a=False`) | `tb(51, 55, 58, 62, 63, 81)` dB | `p(51, 55, 58, 62, 63, 81)` dB | `pmax` |
|---|---|---|---|---|---:|
| `0` | `[51, 55, 58, 81]` | `[51, 55, 58, 81]` | `(15.21, 12.80, 10.72, -6.30, 11.75, 9.63)` | `(18.5, 17.8, 16.7, 12.5, 21.7, 12.9)` | `25.7` |
| `1` | `[51, 62, 70, 77]` | `[51, 62, 70, 77]` | `(22.57, 2.37, -392.19, 6.64, -410.61, 38.75)` | `(13.6, -2.2, -393.3, 18.8, -393.3, 18.2)` | `22.0` |
| **`2`** | **`[51, 55, 58, 63, 74, 81, 90]`** | **`[51, 55, 58, 62]`** | `(32.25, 31.87, 34.27, -1.73, 4.16, 29.53)` | `(17.7, 17.8, 17.9, 17.7, 20.7, 17.0)` | `25.3` |
| **`3`** | **`[51, 55, 58, 74, 81]`** | **`[51, 55, 58, 62]`** | `(32.22, 31.82, 34.27, -1.17, 4.25, 28.15)` | `(16.6, 16.7, 16.8, 17.0, 19.6, 15.6)` | `23.4` |
| **`4`** | **`[51, 55, 58, 74, 81]`** | **`[51, 55, 58, 62]`** | `(32.24, 31.88, 34.28, -0.82, 4.30, 27.56)` | `(15.9, 16.0, 16.0, 16.4, 18.8, 14.7)` | `21.3` |
| **`5`** | **`[51, 55, 58, 81]`** | **`[51, 55, 58, 62]`** | `(32.24, 31.91, 34.30, -1.20, 3.85, 27.45)` | `(15.0, 15.1, 15.2, 15.2, 17.7, 13.5)` | `18.1` |

- **Exact root cause confirmed:** Across `calls 2–5`, true note `62` (`b1_62 = 79`, `292.62 Hz`, `bmask_guard[51/55/58][79]` all `False` -> `h1_free_stiff=True`) has **equal raw power** (`17.7 dB`) to `51/55/58` (`17.7/17.8/17.9 dB`) and median `tbcr_db[62-21, 0:6] = [-1.03, 19.67, 29.35, 11.14, 4.97, 11.66]` (`#494`), yet raw `tb62 = -1.73 dB (< 3.5)` strictly because `51`'s loudest partial `h2 = 63` (`20.7 dB`) sits `1` st above it. `g03_s1_observer.py:L1113` (`is_adj_12`) checks only `|k2 - ka| in (1, 2)` for fundamentals `ka`, missing `ka + 12 = 63`. Applying `fl_fac = 0.50` blocks `62`, spilling its energy into `63` (`call 2`, emitting `(63, 0.51, 0.55)`) plus `74 (h2), 81 (h3), 90 (h5)`. Setting `use_a = False` yields **exact `[51, 55, 58, 62]` on `4/4` calls (`2–5`)**, while `M6_07`, `M6_08`, and `M7_07` stay identical (`M7_07` already solves `[37, 44, 53, 61]` in `call 2` and `[37, 44, 49, 53]` in `call 3`).
- **Honest `call 0` boundary:** `(81, 0.25, 0.29)` (`other_wrong_pitch_ev = 1`) enters in `call 0` (`t_span = 0.105 s`, overlapping `62`'s `0.325 s` onset inside the `140/350 ms` Hann window where `tb62 = -6.30, p62 = 12.5` vs `tb81 = 9.63, p81 = 12.9`) for **both** `S` and `S_noa`. Thus `S2-A` eliminates `oct_halluc_ev` (`1 -> 0`) on `M7_08`, while `(81, 0.25, 0.29)` stays tracked as `other_wrong_pitch_ev <= 1`.

### 1.3 Pre-Protocol `P_POL_42` Symmetry, Isotropy & `PSI_COS6` Check
- `g01_s3_observer.P_POL_42` (`L92–116`, `(6, 42)`): all column sums `== 3.0`; cardinals `0=M, 1=S, 2=C+, 3=C-, 4=L, 5=R`; `q_bg = [0.5]^6` sums to `3.0` and is **strictly isotropic** (`S1 = S2 = S3 = 0`).
- Under `L <-> R` swap (`ZL <-> ZR`), `_bloch6_from_z` (`L157–168`) permutes channels by **`[1, 0, 2, 3, 5, 4]`** (`(vx, vy, vz) -> (vx, -vy, -vz)`). Only **`6/42`** columns of `P_POL_42` are invariant (`max_col_err = 0.166667`).
- **`P_POL_SYM` exact formula (`M-B6a`):** `6` cardinal axes (`0=M, 1=S, 2=C+, 3=C-, 4=L, 5=R`), plus `18` strictly positive-`vz` Fibonacci vertices `i = 0..17`: `z_i = (i + 0.5) / 18`, `r_i = sqrt(1 - z_i^2)`, `th_i = pi * (3 - sqrt(5)) * i`, `v_{6+i} = (r_i cos th_i, r_i sin th_i, z_i)`, plus `18` exact mirrors `v_{24+i} = (vx, -vy, -vz)` (involution `6+i <-> 24+i`, `42/42` exact `0.0` swap error, frozen `b1.P_POL_42` untouched).
- **`PSI_COS6` centering (`M-B1`):** `b1.PSI_COS6[:, 1:]` has nonzero column means `[-0.2085, -0.2965, +0.0154, +0.1063, +0.0317]` over `S3_CENTERS` (`443` bands). Use **mean-centered** `Psi_1 = PSI_COS6[:, 1:] - mean(PSI_COS6[:, 1:], axis=0, keepdims=True)`, `Omega_1 = OMEGA_COS6[1:, 1:] = diag([1, 16, 81, 256, 625])`, `ETA_CAP = 3.2`.

---

## 2. Single Active Question (`G04-S2`)

> *Holding the frozen `4`-band Parseval `v6` front-end (`MultiResParsevalBankS3`), zero real-audio enrollment (`0` reads), exact degree-`0` gain invariance (`< 1e-12`), and zero-bank CPU-only inference fixed, does (a) fixing `F3(A)` `use_a` flanking-harmonic suppression (`S2-A`), and/or (b) replacing legacy song-level `F3-NMF` with EQ-invariant-L1, gauge-fixed equalized, per-frame-normalized, `L <-> R`-symmetric, monotonically descending `F3-NMF-v2` preserving unpooled `(T, M, 88)` `H[t,m,k]` (`S2-B`) — compared against two outside-catalog alternatives (`S2-C1` 2-regime attack/sustain `a_m`, `S2-C2` heteroscedastic `SE(ILD)` Stokes unmasking) — beat frozen `F3-Kron` on the `G04` & `G03` open-loop oracles (`G04 all_8 > 0.4655`, `4trk > 0.3344`, `G03 all_12 > 0.4686` frame / `0.4752` `+D`) and lift closed-loop `G04_TB` / `d4` in a paired `2×2` `{F3-Kron, S2} × {s1b_0_parity, s1b_core_12}` `30`-mix `dev` shield, while keeping `G04/G03 M6_07/08` (`oct` & `other`) `== 0/0`, `M7_08 oct == 0`, `G01` sync ctrl `<= 1/18`, exact `R0` & `L <-> R < 1e-12`, and `0` `blind_v4` queries?*

---

## 3. Complete `32`-View Representation Survey (`AB-Lab/SOUND_REPRESENTATIONS.md`) + Beyond

| # | View | Family | Status in `G04-S2` | Role / Reason |
|---|---|---|---|---|
| 1 | Sample clock | Time | Relevant (fixed) | Native `44.1/48 kHz` stereo `[L, R]` unchanged. |
| 2 | Time from a gesture | Time | Relevant (fixed) | Oracle cluster anchors & tracker onset clocks unchanged; `S2-C1` uses `PL+PR` flux tag. |
| 3 | Musical time | Time | Untested (deferred) | No tempo-grid snapping; avoids losing micro-timing. |
| 4 | Time scaled to note length | Time | Excluded (`S2`) | Requires known offsets (`S3b` / `G05`). |
| 5 | Complex spectrum | Frequency | Relevant (input) | `ZL, ZR` preserved losslessly into `_bloch6_from_z` + native `48 kHz` inharmonicity probe. |
| 6 | Log frequency | Frequency | Relevant (active) | `88`-key MIDI grid + `S3_CENTERS` (`443` bands) + mean-centered `Psi_1` log-frequency EQ basis. |
| 7 | Harmonic coordinates | Frequency | Relevant (active) | `B_base` `(88, 443, 7)` stiff-string combs; `ka + {0, 12, 19}` harmonic-skirt proximity in `S2-A`. |
| 8 | Cepstrum | Frequency | Excluded (`S2`) | Magnitude-only; drops stereo phase/polarization and collapses dense chords. |
| 9 | Complex plane | Phase | Relevant (via `C_b`) | Intra-band `L/R` complex cross-terms retained in `v6` (`H_+^2`). |
| 10 | Rotating reference | Phase | Untested (deferred) | Candidate for `G05` sub-semitone unison beating. |
| 11 | Phase increments | Phase | Untested (deferred) | Instantaneous frequency drift; not primary cause of `4trk` / `M7_08` defects. |
| 12 | Interference | Phase | Relevant (via `P_⊥` & probe) | `P_⊥` null-steering; destructive cancellation remains an explicit identifiability limit. |
| 13 | Mid and side | Space | Relevant (via `P_POL_SYM`) | Exact cardinal vertices `col 0 (M)`, `col 1 (S)` of `P_POL_SYM`. |
| 14 | Channel ratios | Space | Relevant (`S2-C2`) | Per-harmonic `ILD` + empirical `SE(ILD)` in `S2-C2`, full 3D Stokes in `v6`. |
| 15 | Spatial covariance | Space | **Relevant (CORE)** | Exact `2×2` Hermitian `C_b ∈ H_+^2` bijective with `v6` (`0` extra STFTs). |
| 16 | Principal directions | Space | **Relevant (CORE)** | Antipodal Stokes null eigenvector `e_⊥` in `F3-Kron` & `S2-B3` rescue (strictly on `P_POL_SYM`). |
| 17 | Level and shape | Shape | **Relevant (CORE `S2-B1`)** | Reversible split: per-frame `s_t` + `V_tilde` **paired with** parallel raw-level `r_t = mean(V_raw)/s_ref`. |
| 18 | Envelope | Shape | Relevant (`S2-C1`) | `PL+PR` flux regime splits attack vs sustain frames in `S2-C1`. |
| 19 | Modulation | Shape | Relevant (active) | Retained in `F3-Kron` `eo` witness; `mod_band_db` unchanged. |
| 20 | Multiple resolutions | Shape | Relevant (fixed) | `sub/low/mid/short` (`600/350/140/46 ms`) fixed; `M7_08 call 0` window bleed noted separately. |
| 21 | Self-similarity | Context | Relevant (implicit) | Song-level shared `(alpha_m, p_m, g_b)` couples recurring timbre/space across non-rest `frames`. |
| 22 | Pitch-aligned comparison | Context | Relevant (CORE) | Shared `7`-atom harmonic profile `alpha_m ∈ Δ_7` across all `88` pitches (`w_{m,k} = A_k alpha_m`). |
| 23 | Co-movement | Context | Untested (deferred) | Candidate for `G05` envelope coherence across `(k, k+12)`. |
| 24 | Event graph | Context | Relevant (downstream) | Frozen `S2b D15` clustering runs downstream in Phase B. |
| 25 | Source and remainder | Parts | Relevant (active) | Additive `V_tilde - V_hat` + `P_⊥` + explicit trainable isotropic `a_bg[t] q_bg W_bg` remainder. |
| 26 | Projection onto a sound | Parts | Evaluator-only | Isolated stems unavailable at inference (`0` real audio enrolled). |
| 27 | Spectral templates | Parts | **Relevant (CORE `S2-B/C1`)** | Constrained `88`-key Bloch-6 KL-NMF with unpooled `(T, M, 88)` `H[t,m,k]` retained. |
| 28 | Control relationships | Parts | Untested (deferred `G05`) | Linked-stack grouping tested via `M3_05` control (`k_hat == 1`). |
| 29 | Forward rendering | Evidence | Excluded (`S2`) | Requires live VST3 host (`G05`). |
| 30 | Alternative explanations | Evidence | Relevant (`S2-B3`) | Continuous swap-symmetric `(u_k, q_bar_k)` overlap + single-frame KL backward octave prune. |
| 31 | Paired change | Evidence | Relevant (control) | `M6_05/06` prefix-ablated control + `2×2` chassis pairing. |
| 32 | Uncertainty by property | Evidence | Relevant (active) | Continuous `scores[T, 88]` (`PR-AUC`/`AUROC`) + unpooled `H[t,m,k]` + `g_b` + `a_bg[t]` exported. |

### Outside-Catalog Alternatives (New for This Lab; Not Claiming Literature Originality)
1. **`S2-B` / `S2-C1` — EQ-Invariant-L1, Gauge-Fixed Bloch-6 Tensor KL-NMF on `P_POL_SYM` + 2-Regime Attack/Sustain `alpha_{m,r}` (`#486`):** Exact equations in `§4.1–4.2`.
2. **`S2-C2` — Heteroscedastic Per-Frame `SE(ILD)` Stokes Unmasking (`#485`):** Exact equations in `§4.3`.
3. **Optional Read-Only Native `48 kHz` Inharmonicity `AUROC` Probe (`#484`, `#493 M-N2`, diagnostic only):** Refines partial peaks `f_n` via parabolic interpolation on the **native `48 kHz` complex spectrum** (not coarse `443`-band `v6` centers) and fits `f_n = n f_0 sqrt(1 + B n^2)` on **both** synthetic (`M7_07, M6_01` vs `M6_07, M6_08, M7_08`) **and** real-patch `G04_TB/G03_TB` `octave_doubled_0_m12` vs `faithful_0` notes (so synthetic `B=0` cannot falsely kill it). Logged to `g04_s2a_results.json`; enters `S2b`/`G05` only if real-patch `AUROC >= 0.75`.

---

## 4. Exact Mathematical Specification (`studies/G04_S2_representation/g04_s2_observer.py`)

### 4.1 `S2-B` Penalized Objective & Exact Monotone KL-MM Updates
Given non-rest fitting frames `V_raw` `(T, 6, N_B)` (`float64 >= 0`): *(Per `M-B2`, wet `rest_frames` are **never** included in fitting `(alpha_m, p_m, θ)`; they are scored frozen using `s_ref` from `frames`!)*
- `frame_means[t] = mean_{c,b}(V_raw[t, c, b])`, `s_ref = max(percentile_90(frame_means), 1e-300)`.
- `s_t = max(frame_means[t], 1e-6 * s_ref, 1e-300)` (exact degree-`0`).
- Parallel raw-level silence path: `r_t = frame_means[t] / s_ref`, `w_t = 1` iff `r_t > 1e-6` else `0`, `T_act = max(1, sum_t w_t)`.
- `V_tilde[t, c, b] = max(V_raw[t, c, b] / s_t, 0.0) + eps_fl` (`eps_fl = 1e-4`), `W_bg_tilde[t, b] = W_bg_raw[t, b] / s_t`.
- Let `W_{m,k,b} = sum_{a=1}^7 B_{k,b,a} alpha_{m,a}` (`alpha_m ∈ Δ_7`), `Q_{m,c} = (P_POL_SYM @ p_m)_c` (`p_m ∈ Δ_42`, `sum_c Q_{m,c} == 3.0`), `S_{t,m,b} = sum_k H_{t,m,k} W_{m,k,b}`, `A_{t,c,b} = sum_m Q_{m,c} S_{t,m,b}`, `eta = Psi_1 @ theta` (`theta ∈ R^5`, `theta_0 === 0` fixed), `g_b = exp(eta_b)` (identical across all `6` Bloch channels), `C_{t,c,b} = a_bg[t] q_bg[c] W_bg_tilde[t, b] + eps_fl` (`q_bg = [0.5]^6`):
  $$\hat{V}_{t,c,b} = g_b A_{t,c,b} + C_{t,c,b}$$
- **Full penalized objective (`M-B1` — matched `6*N_B` ridge scale + EQ-invariant L1 penalty!):**
  - `mu_eq = 0.20 * 6 * N_B = 531.6` (matches `B1`'s `MU_COS6 = 0.20` on `O(1)` normalized loss; eliminates `>1,000:1` `g_b`-inflation cheat!).
  - EQ-invariant L1: `lam * sum_{t:w_t=1} sum_{m,k} H_{t,m,k} (sum_b g_b W_{m,k,b}) = (lam / 3) * sum_{t:w_t=1} sum_{c,b} g_b A_{t,c,b}` (identical to `lam * sum(H)` when `g_b === 1`; let `gamma = 1.0 + lam / 3.0`):
  $$J(H, \alpha, p, a^{\text{bg}}, \theta) = \sum_{t:w_t=1}\sum_{c,b}\left(\tilde{V}_{t,c,b}\log\frac{\tilde{V}_{t,c,b}}{\hat{V}_{t,c,b}} - \tilde{V}_{t,c,b} + \hat{V}_{t,c,b}\right) + \frac{\lambda}{3}\sum_{t:w_t=1}\sum_{c,b} g_b A_{t,c,b} + \frac{\mu_{\text{eq}}}{2} T_{\text{act}} \, \theta^\top \Omega_1 \theta$$
- **Exact monotone sub-steps (`H` is NEVER rescaled by `sa` or `sp_v`! `g_b` multiplies every tonal `num`/`den`!):**
  Let `ratio = V_tilde / max(V_hat, 1e-300)` (zeroed on `w_t == 0`):
  1. **`H` (pure KL-MM, no forced upward clamp; silent frames `H[w_t==0] = 0`):**
     `rq_{t,m,b} = g_b * sum_c ratio_{t,c,b} Q_{m,c}`, `num_H_{t,m,k} = sum_b rq_{t,m,b} W_{m,k,b}`, `den_H_{m,k} = 3.0 * gamma * sum_b g_b W_{m,k,b}`. Update `H <- H * num_H / max(den_H, 1e-300)` (zero where `den_H <= 1e-300`).
  2. **`a_bg[t]` (pure KL-MM, guarded `M-B3b`):**
     For `w_t == 1`: `den_bg[t] = 3.0 * sum_b W_bg_tilde[t, b]`; if `den_bg[t] <= 1e-30`, set `a_bg[t] = 0.0`, else `a_bg[t] <- a_bg[t] * sum_{c,b} (ratio_{t,c,b} * 0.5 * W_bg_tilde[t, b]) / den_bg[t]`. (Recompute `V_hat, ratio` after `H, a_bg`.)
  3. **`p_m ∈ Δ_42` (exact closed-form KKT, `H` unchanged):**
     `num_q_{m,c} = sum_{t,b} ratio_{t,c,b} * g_b * S_{t,m,b}`, `num_p = num_q @ P_POL_SYM`, `u_m = p_m * num_p[m]`. If `sum(u_m) > 1e-30`, set `p_m <- u_m / sum(u_m)`; else keep `p_m` unchanged. (Recompute `Q, V_hat, ratio`.)
  4. **`alpha_m ∈ Δ_7` (exact safeguarded log-shifted KKT bisection, `H` unchanged — `M-B3`):**
     `num_a_{m,a} = sum_{t,k,b} H_{t,m,k} * rq_{t,m,b} * B_{k,b,a}`, `u_{m,a} = alpha_{m,a} * num_a_{m,a}`, `d_{m,a} = 3.0 * gamma * sum_{t,k,b} H_{t,m,k} * g_b * B_{k,b,a}`.
     - If `sum(u_m) <= 1e-30`: set `alpha_m` uniform on `I_min = {a : d_{m,a} == d_min}` (`d_min = min_a d_{m,a}`).
     - Else let `u_min = sum_{a in I_min} u_{m,a}` and `delta_a = d_{m,a} - d_min >= 0`. If `u_min == 0`: compute `s_0 = sum_{a not in I_min, u_a > 0} u_a / delta_a`; if `s_0 <= 1.0`, set `alpha_a = u_a / delta_a` (`a not in I_min`) and place slack `(1.0 - s_0) / |I_min|` on `I_min`.
     - Otherwise solve `f(s) = sum_{u_a > 0} u_a / (delta_a + s) = 1` for `s = nu + d_min > 0` via **`64` bisection iterations in `log(s)`** on `[s_lo, s_hi]`, where `s_lo = max(u_min, max_{u_a > 0}(u_a - delta_a), 1e-300)` (halving `s_lo` while `f(s_lo) < 1.0` and `s_lo > 1e-320`) and `s_hi = max(sum(u_m), s_lo * 2.0)` (doubling if `f(s_hi) > 1.0`), yielding `alpha_a = u_a / (delta_a + s*)` (0 where `u_a == 0`). Guard surrogate `Q(alpha_new) <= Q(alpha_old) + 1e-12 * max(1, |Q|)`; if violated, keep `alpha_old`. (Recompute `W, V_hat, ratio`.)
  5. **`theta ∈ R^5` (strictly convex KL-MM surrogate — `M-B2`, active iff `use_eq=True`):**
     Wait for `it >= 3` warmup (every 2 iters). Compute `R_b = sum_{t:w_t=1, c} V_tilde_{t,c,b} * (g_b A_{t,c,b} / V_hat_{t,c,b})`, `S_b = gamma * sum_{t:w_t=1, c} A_{t,c,b}`. Surrogate `Q_theta = sum_b (-R_b eta_b + S_b e^{eta_b}) + 0.5 mu_eq T_act theta^T Omega_1 theta` is **strictly convex** with SPD Hessian `H_th = Psi_1^T diag(S_b e^{eta_b}) Psi_1 + mu_eq T_act Omega_1 + 1e-6 I_5` and gradient `grad_th = Psi_1^T (S_b e^{eta_b} - R_b) + mu_eq T_act Omega_1 theta`. Solve `step = H_th^{-1} grad_th`; backtrack `step_sz = 1, 0.5, ..., 2^-8`, radially scaling `th_try <- th_try * (ETA_CAP / max_eta)` whenever `max_eta = max(|Psi_1 @ th_try|) > ETA_CAP`, and accept **iff** `J(th_try) <= J(theta_cur)`.
- **Deterministic strictly `L <-> R` swap-symmetric init (`0` RNG, `#491 N1`):**
  - `M = 4`: `m=0` nudged toward `L (col 4)` & `m=1` nudged toward `R (col 5)` with **identical** `init_a_lr`; `m=2` nudged toward `M (col 0)` with `init_a_dark`; `m=3` **uniform isotropic `1/42`** (no anti-phase `S` bias!) with `init_a_bright`.
  - `M = 6`: add `m=4 (L col 4)` & `m=5 (R col 5)` with a second **identical** `init_a_lr2`.
  - Initialize `H` uniformly (`0.05` on `w_t == 1`, `0.0` on `w_t == 0`), `a_bg = 0.5` on `w_t == 1` (`0.0` on `w_t == 0`), `theta = 0`.
- **Unpooled `(T, M, 88)` `H`, Weak-`h1` Rescue (`A1`/`M-B5`), & Swap-Symmetric Octave Gating (`#492 A2` / `#493 M-B1`):**
  - Return `(S_list, scores, H, aux)` with unpooled `H[t, m, k]` (`H_tk = H.sum(axis=1)`) and `aux = {g_b, theta, a_bg, alpha_m, p_m, r_t, s_ref, J_hist, mean_a_bg, max_a_bg, min_active_r_t, pre_prune_S_list}`.
  - Threshold: `thr_row = tau * h_pk` (no hardcoded `tau * 0.25` clamp!).
  - **`S2-B3` admission gate (`A1`/`M-B5`):** For `r_t > 1e-6`, require `p_raw_db[ki, 0] >= p_fmax - 34.0` AND at least one of:
    1. `tb1 >= 3.5`, OR
    2. `p_raw_db[ki, 0] >= p_fmax - 18.0` AND `>= 2` unmasked `h2..h4` partials with `tbcr >= 6.0` AND (`tb1 >= 1.5` for non-flanked keys, **OR** `tb1 >= -3.0` when `k` is within `±1..2` st of an active harmonic `ka + {0, 12, 19}`), OR
    3. Stokes `P_⊥` unmasking (computed strictly on `P_POL_SYM`) or post-subtraction equalized `tb1_post >= 3.5`.
  - **Continuous swap-symmetric octave-ghost gate (`#492 A2` / `#493 M-B1` — NO `argmax_m`!):**
    For each surviving candidate `k`, compute `u_k[m] = H[t, m, k] / max(H_tk[t, k], 1e-30)` and effective polarization centroid `q_bar_k = sum_m u_k[m] Q_m`. Iterate candidate `k_sub` in **descending pitch order**; for each active lower `k` with `k_sub - k ∈ {12, 19}`, compute Bhattacharyya overlap `bc = sum_m sqrt(u_k[m] * u_{k_sub}[m])` and cosine distance `cd = 1 - (q_bar_k · q_bar_{k_sub}) / (||q_bar_k|| ||q_bar_{k_sub}|| + 1e-30)`. If `bc >= 0.70` **OR** `cd < tau_pol_oct` (`0.12`, swap-symmetric), compute single-frame equalized KL increase `dKL = KL(V_tilde_t || V_hat_t(H with H[:, :, k_sub]=0, refit H_t on remaining 5 iters)) - KL(V_tilde_t || V_hat_t)`; prune `k_sub` if `dKL < delta_oct`. *(Log both `pre_prune_S_list` and final `S_list` in `aux`!)*
- **Phase B Closed-Loop Interface (`#491 A2`, `#492 A3`, `#493 M-B3`, `#494 M-B4` — non-causal, zero edits to frozen `g04_s1_observer.py`):**
  - Fit `(g_b, alpha_m, p_m, s_ref)` **once per song** on `bank.extract` multi-res `V_mr` frames (`(6, 2*N_B)`) sampled at deterministic onset/stride centers (every `100 ms` across active frames where `mean(V6_tot) > 1e-6 * p90`), matching `_call_s3a`'s multi-resolution domain (note `fe` exposes `V6_tot` & `V6_bg`, NOT `fe["v6"]`; stack `[V6_tot[t], V6_bg[t]]` along axis `1` where `2*N_B` is needed).
  - On **every** `_call_s3a(v6_query, ...)` call (no `ti` lookup — handles multi-frame windows, `s3a_cache`, `16×` short-window gain, and `Step 8` `v6_res` residuals!), project `v6_query` onto the Stokes cone, compute `s_q = max(mean(v6_query[:, :N_B]), 1e-6 * s_ref)`, solve the **strictly convex `T=1` `(H_query, a_bg_query)` KL-MM** (`15` iters) directly on `v6_query[:, :N_B]` with `(g_b, alpha_m, p_m)` frozen, decode `S` (`<= max_poly`), and call frozen `b1.fit_kronecker_m1_cos6` on `(v6_query, S)` to return `(S, scores, fit)`. Reset `s3a_cache = {}` per song and arm!

### 4.2 `S2-C1` 2-Regime Attack/Sustain `alpha_{m,r}` (`#491 A4`, `#492 A4`, `#493 M-B4`, `#494 M-B6b`)
- Strictly `L <-> R`-symmetric (`PL + PR`) and degree-`0` regime tag `r_t ∈ {0 (atk), 1 (sus)}`: if `fe["sf_tot"]` is supplied for frame `t`, `r_t = 0` iff `sf_tot >= 0.28`; else (frames-only) `r_t = 0` iff `t == 0 or frame_means[t] / max(frame_means[t-1], 1e-6 * s_ref) >= 1.5`.
- Sparse-regime guard preserving exact monotone `J`: if `count(r=0) < 3` or `count(r=1) < 3` (incl. `T = 1`), tie `alpha_{m,0} === alpha_{m,1} = alpha_m` (single regime); otherwise update `alpha_{m,r}` via the exact Step 4 KKT bisection over `{t : w_t == 1 and r_t == r}` (guaranteeing `J_{it+1} <= J_{it}`!). In Phase B, decode `v6_query` using `r = 0` if `t_span <= 0.12 s` else `r = 1`.

### 4.3 `S2-C2` Heteroscedastic `SE(ILD)` Stokes Unmasking (`#491 A4`, `#492 A4`, `#494 M-B6c`)
- At `g03_s1_observer.py:L245/261/273/275/322/504` & `L342/382/409/766–767`: preserve `std_ild <= 0.12` (detuned unison abstention) and `t_span >= 0.18` short/long split. When `n_h >= 4` unmasked coprime harmonics exist, compute `SE_ILD(a) = max(std(ilds, ddof=1) / sqrt(n_h), 0.02)` and require `|ΔILD_b| / SE_ILD(a) >= z_ild` (else when `n_h < 4`, fall back to calibrated `tau_ild` [`cal48 = 0.86425`] / `tau_ild_short`). Calibrate `z_ild` over `[2.0, 2.5, 3.0, 3.5, 4.0, 5.0]` strictly on the synthetic null bank. Base arm is the best Phase A safety-passing `S2-A` arm (falling back to `s2_0_f3kron_ref` if `0/3` pass).

### 4.4 Zero-Shot `T=1` + Stacked Synthetic Null Calibration (`#494 M-B6d`, `C-N3`)
- Calibrate `(lam_l1, tau_h, delta_oct)` over a compact deterministic grid (`lam_l1 ∈ {0.5, 1.0, 1.5, 2.5}`, `tau_h ∈ {0.18, 0.25, 0.35}`, `delta_oct ∈ {2.0, 5.0, 10.0, 20.0}`) strictly on the frozen synthetic null bank, evaluating **BOTH individually at `T=1` AND stacked** (preventing `G03-S1a`'s `17/18` `G01` sync-ctrl FP collapse!). Log all selected scalars into `g04_s2a_results.json`. `0` real audio enrolled; `0` `G04/G03` `dev` tuning!

---

## 5. `G04-S2a` Two-Phase Matrix (`dev` ONLY, `0` `blind_v4` Queries)

### Phase A — Open-Loop Oracle Ablation (`148` Items, `15` CPU Workers)
Items: `G04_TB (8) + G04_TA (56) + G03_TB (12) + G03_TA (44) + G02_TB (6) + G01_TA_sync_ctrl (18) + G01_TB (4) = 148` (+ `M6_05/06` prefix-ablated pairs + native `48 kHz` inharmonicity `AUROC` probe):
1. `s2_0_f3kron_ref`: Frozen `F3-Kron` (`0.0` parity vs Phase 0b `0.4655`, `G03-S1b` `0.4686`, `G02_TB` `0.5538`).
2. `s2a_1_skirt`: `F3-Kron` + extend `is_adj_12` (`L1113`, and `L1281` when `use_c_fix1`) to `ka + {0, 12, 19}` (`fl_fac = 0.10`).
3. `s2a_2_free`: `F3-Kron` + scope `fl_fac = 0.50` strictly to occupied `eff_mask_h[b1_idx]` (`0.10` when `h1_free_stiff`).
4. `s2a_3_corrob`: `F3-Kron` + corroborate `tb1 < 3.5` (NO `tb1 >= 1.5` floor!) with `>= 2` unmasked (`not eff_mask_h[key_h_band[k, h]]`) `h2..h4` partials having `tbcr >= 6.0` (`fl_fac = 0.15`).
5. `s2b_0_nmf_legacy`: Verbatim `g03_s1.infer_song_f3_nmf` (`0.0` parity check vs `G03-S1a` `0.3449`).
6. `s2b_1_pf_norm_abg`: `F3-NMF-v2` per-frame `s_t` + parallel `r_t` + drop `tau*0.25` + trainable `a_bg[t]` + exact KKT-simplex `alpha_m`/`p_m` + `P_POL_SYM` + swap-symmetric init (`m=3` uniform) + `-34 dB` (NO EQ, NO octave gate).
7. `s2b_2_eq`: `s2b_1` + mean-centered `Psi_1` gauge-fixed smooth EQ `g_b = exp(Psi_1 @ theta)` (`mu_eq = 531.6`, EQ-invariant L1, strictly convex KL-MM `theta` update).
8. `s2b_3_oct_gate`: `s2b_2` + unpooled `(T, M, 88)` `A1/M-B5` weak-`h1` rescue + continuous swap-symmetric `(bc, cd)` descending-`k_sub` octave prune (`M = 4`; logs pre- vs post-prune metrics).
9. `s2b_3_m6`: `s2b_3_oct_gate` with `M = 6` (`2×(L/R) + M + uniform`).
10. `s2c_1_two_regime`: `s2b_3_oct_gate` + 2-regime attack/sustain `alpha_{m,r}` (`§4.2`).
11. `s2c_2_se_ild`: Best safety-passing `S2-A` (fallback `s2_0`) + heteroscedastic `SE(ILD)` unmasking (`§4.3`).

### Phase B — Paired `2×2` Closed-Loop `30`-Mix `dev` Shield (`288` Items, `15` CPU Workers)
Runs via `--phase b` (or end-to-end after Phase A), pairing (i) `s2_0_f3kron_ref`, (ii) best safety-passing `S2-A` / `S2-C2`, and (iii) best safety-passing `S2-B` / `S2-C1` (if any clears Phase A advancement) across **BOTH** explicit `s1b_0_parity` and explicit `s1b_core_12` (`4` to `6` closed-loop arms; deterministic tie-break: `G04 all_8 -> G04 4trk -> G03 all_12 -> G02 TB -> TA8 -> fewest flags/sources`).

---

## 6. Pre-Registered Acceptance Gates, Exact `39`-File `PRE == POST` Set & `--selftest`

- **Exact `PRE == POST` SHA Set (`39` files, `C-N1`):** `8` frozen observers (`B1, S1b, S2b, S3a, S3b, G03_S1, G03_S2, G04_S1`) + `3` `G04` Phase 0 files (`G04_CONTRACT.md, build_g04_tier_a.py, build_g04_tier_b.py`) + `6` public seal receipts (`G02/G03/G04` A & B) + `2` public retirement receipts (`G02/G03`, allowlisted via `ALLOWED_PUBLIC_RET_FILES` in `main()` only, NEVER `_worker_fn()`) + `3` `G04 dev` manifests + `4` prior eval scripts (`eval_g02_dev.py, eval_g02_s2.py, eval_g04_dev.py, eval_g04_s1.py`) + `4` `G04-S1` docs (`G04_S1_PROTOCOL.md, G04_S1A_REPORT.md, G04_S1B_ADDENDUM.md, G04_S1B_REPORT.md`) + `4` `dev_run_s1{a,b}/` JSONs + `2` baseline parity JSONs (`g03_s1b_results.json 25672424...`, `g04_dev_baseline_results.json 750c6a60...`) + `3` `G04-S2` files (`G04_S2_PROTOCOL.md, g04_s2_observer.py, eval_g04_s2.py`) = **`39` files**.
- **Exact Rational Arithmetic:** Use `fractions.Fraction` for integer-count / exact-rational comparisons (and `_ge_d`/`_le_d` `round(x - y, 6)` for rounded float thresholds).
- **Hard Custody & Symmetry:** `39/39 PRE == POST`; `s2_0_f3kron_ref` exact `0.0` parity (`G04 0.4655, G03 0.4686, G02 0.5538`; Phase B vs `s1b_0_parity 0.2517` & `s1b_core_12 0.2505`); `R0_01 == R0_02` `< 1e-12` (Phase A) & exact `max_dt=0.0` (Phase B); `L <-> R` swap `< 1e-12` (`S2-B1/B2/B3, S2-C1`); `F1_INV == 0.0`; `nonfinite_count == 0`; `0` `blind_v4`/retired/enrollment/bank reads; `C:` free `>= 10.0 GB`.
- **Phase A Safety Gates (Oracle):**
  - `G04` & `G03` `M6_07/08`: **`oct_halluc_frames == 0` AND `other_wrong_pitch == 0`** (both gated!).
  - `M7_08`: **`oct_halluc_frames == 0`**.
  - `G01` sync controls (`18`): **`<= 1/18` FP**; `R0_05` IMD F1 **`>= 0.800`**.
  - **Rest split (`M-B2`):** true silent (`r_t <= 1e-6`) == **`0` FP**; wet reverb-tail `rest_frames` **`<= s2_0_f3kron_ref`** parity (log `min(r_t)`).
  - Non-collapse: `g3d_02 >= 0.49`, `g3d_08 >= 0.32`, `M1_02 >= s2_0 - 0.10`, `M1_04 >= s2_0 - 0.10`.
- **Phase A Advancement Rule (`M-B4a`):**
  - `F3-NMF-v2` / `S2-C1` advances to Phase B iff it clears all Phase A safety gates **AND** beats `F3-Kron` on `G04 all_8 > 0.4655` (target `>= 0.485`), `G04 4trk > 0.3344` (target `>= 0.38`), **AND** `G03 all_12 > 0.4686` (frame `F3-Kron`; **`> 0.4752`** `+D` song-level parity explicitly flagged for Director Entry 065 ratification — otherwise clean fallback to `F3-Kron + winning S2-A [or S2-C2]`).
  - `S2-A` / `S2-C2` advances iff it clears all Phase A safety gates with `G04/G03/G02` oracle drop `<= 0.002`.
- **Phase B Closed-Loop Gates:** All `38/38` `G04-S1b` chassis safety/custody gates + `other_wrong_pitch_ev == 0` on `G03 M6_07/08` + `M7_08 oct_halluc_ev == 0` (`other_wrong_pitch_ev <= 1` for traced `call 0` `81`), `G04 M50s >= 0.2500` (target `>= 0.2597`); track `d4`, `d2/d4 < 2.30`, `smF >= 0.44`, `M7_07`, `M3_05 (k_hat==1)`, `G03 exact_k`.
- **Non-Gating Diagnostic:** `octave_doubled_0_p12` (`0` in `blind_v4`, `25%` supra-`C8`).
- **Counterexample Rule (`#485`):** If `4trk` oracle rises `>= +0.04` in Phase A while closed-loop `d4 <= 0.40` in Phase B, that falsifies a frame-solver-only bottleneck and isolates `S3b` admission (`in_S_NOT_in_anov`) for `G04-S2b` / `G04-S3`.
- **Mandatory `--selftest` (`>= 28` deterministic checks, `0` real audio):**
  1–8: `8/8` frozen SHAs; `AST top_expr == []`; `allow_pickle=False`; audit-hook block test; dual caller guard rejects `cfg=None` / missing `WINNER_S3B_CFG`; `P_POL_SYM` `(6,42)` col-sum `3.0` & `42/42` exact `0.0` swap under `[1,0,2,3,5,4]`; `q_bg=[0.5]^6` isotropic; `Psi_1` mean-centered (`< 1e-14`) & `theta_0==0`.
  9–14: **KKT pole** (`u=[1e-12, 2658], d=[1, 5000]`, `|sum-1| < 1e-13`); **KKT `u=0` slack** (`u=[0, 0.5], d=[1, 100]`, `sum==1`); **dead source** (`sum(u)==0` keeps `p_m` / sets `argmin d_a`); **non-convex `theta`** (`V=10, A=0.01, C=0.5`, SPD surrogate decreases `J`); **flat-spectrum `g_b`** (`max(|Psi_1 theta|) < 0.5`); **zero `W_bg`** (`a_bg[t] == 0.0`).
  15–18: Exact monotone `J_{it+1} <= J_{it} + 1e-10 * max(1, |J|)` across **every** sub-step (`H, a_bg, p_m, alpha_m, theta`) for `T=1`, `T=12`, and `S2-C1` 2-regime; EQ-invariant L1 sanity (equals `lam*sum(H)` at `theta=0`).
  19–22: Exact `0.5×/2.0×/100×` degree-`0` gain invariance (`< 1e-12`) for `S2-B1/B2/B3, S2-C1, S2-A, S2-C2` (incl. `T=1` & `1e-8` quiet frame); exact `L <-> R` swap invariance (`< 1e-12`) of `H_tk, scores, g_b, a_bg` for `M=4` & `M=6`; `strict_l_eq_r` bright-single symmetry test (`0` `+12` FP, `L <-> R < 1e-12`, `(bc, cd)` gate); unpooled `(T, M, 88)` `H` sums to `H_tk` (`< 1e-15`).
  23–28: `s2_0_f3kron_ref` exact `0.0` parity vs `g03_s1.infer_frame_g03s1`; `s2b_0_nmf_legacy` exact `0.0` parity vs `g03_s1.infer_song_f3_nmf`; silent-frame guard (`r_t <= 1e-6 -> []`, does not perturb `alpha_m, p_m, theta`); `S2-B3` `tb1 = -1.7 dB` flanked-harmonic `k2 = ka+12-1` rescue test; `S2-A` flanked-harmonic accepts `62` beside `51+12=63` & rejects isolated flat-noise `k=21`; `Step 8` `v6_res` `T=1` frozen-`(g_b, alpha_m, p_m)` proxy test.
