# Stage 3.1 Verification Report & Pre-Registered Stage 3.2A (`H1 v8` Core) Spec

- **Study / Directory:** `R71-Branch-G/branch/studies/G07_stage3_1_infra/` (`v1.1`, `2026-12-21`)
- **Charter Authority:** Entry 126 (`D-E126-1..D-E126-8`, Charter Path 3 — Factorized Two-Stage Co-Design) + Standing User Autonomous Authorization (`2026-12-21 13:14 EST`: Choice A — Path 3 recommended path).
- **Single Active Research Question (`Stage 3.1`):** Before spending any GPU training compute on `H1 v8` (`Stage 3.2A`) or allocating a fresh `G07` blind corpus (`Stage 3.3`), can we build and verify `100%` weight-agnostic infrastructure on byte-frozen champion `B4` — hardened module-top `D-E126-7` custody guard, exact Parseval-calibrated acoustic descriptors & `f0(t)` bend extractor, all `4` missing `D-E126-5` offline evaluation suites + `60.0 s` cross-chunk `TrackSceneBundle v1` stitcher, un-normalized active-range user-first `byo_vst_indexer`, and the `D-E126-4` physics-guarded Two-Arm Closed-Loop External-Sensor Go/No-Go gate (plus untouched out-of-sample `12`-clip generalization controls) — with ZERO GPU training, ZERO `G01..G06` dev/blind reads, ZERO edits to frozen `B4`, and ZERO edits to `agent-sound-search/` or `stem-desk-host/`?
- **Pre-Registered Decision Rule (`D-E126-3`, `D-E126-4`, `D-E126-5`, `D-E126-7`):**
  - **PASS -> Advance to `Stage 3.2A` (`H1 v8` Core Transcription & Separation Backbone Ladder):** ALL `4` verification blocks pass (`Block 1` bit-exact `rms_ref=None` parity `0.0` + full-range `MIDI 21..96` Parseval `s0_db` calibration `< 0.25 dB` + `+-65 ct` vibrato `f0(t)` recovery; `Block 2` all `4` `D-E126-5` suites reproducing target failure modes + `60 s` stitcher with boundary-straddling note extension + exact `bloom_null = 0` + `dual_pan_v126` swap `0.0 / 1.0`; `Block 3` `>= 95%` `TimGM6mb` cataloging + `5/5` real-bank physics checks + `5/5` synthetic controls + default-threshold `0.85/0.06` Tier-1/Tier-2 OOD priority + sanitized OS `.vst3` discovery; `Block 4` `7/7` `D-E126-4` Arm A + Arm B sub-gates PASS with `ctrl8 >= 0.0` + `0/22` safety null FPs + untouched `12`-clip OOS non-regression).
  - **FAIL / BLOCK -> Pivot to Charter Path 2 (`D-E126-3`):** Retire closed-loop subtraction or decouple host indexing and proceed directly to `Stage 3.2A` (`H1 v8` core transcription + fresh `G07`).
- **Headline Verdict (`STAGE 3.1 v1.1`):** **`ALL 4/4 VERIFICATION BLOCKS PASS` (`Block 1` `0.001 dB` full-range `MIDI 21..96` + `59.6 ct` vibrato `PASS`; `Block 2` all `4` suites + `LS60 M50 0.8517` + `4/4` re-entry `PASS`; `Block 3` `100/100` `vel_id = 100/100, poly = 99/100, transp_nz = 1/100, timgm_phys = 5/5, controls = 5/5, default OOD 0.85/0.06 PASS`; `Block 4` `D-E126-4 TWO-ARM PASS = True` [`7/7` sub-gates, `Arm A +5/+0`, `Arm B +2/+0`, `Ctrl8 +0.0019 / 0 losses`, `R10 0 FP`, `0/22` nulls], `OOS_NON_REG = True` both arms [`Arm A +3/+3, +0.0020`, `Arm B +2/+4, +0.0008`]; `frozen_b4_pre_eq_post = True`; `wall = 163.72 s` CUDA)**. Recommend **CERTIFY & BYTE-FREEZE `studies/G07_stage3_1_infra/`** and immediately execute pre-registered **`Stage 3.2A` (`H1 v8` Core Transcription & Separation Backbone Ablation Ladder, §6)** while preserving the `4`-track closed-loop OOS boundary finding (§5.4) for `Stage 3.3`.

---

## 1. Custody, Scope Isolation & Artifact Inventory (`D-E126-1`, `D-E126-7`)

### 1.1 Zero-Touch Scope & Self-Certifying Frozen `B4` Pins
- **Zero GPU training:** `0` optimizer steps, `0` new checkpoints.
- **Zero `G01..G06` exposure & Stage 3.2A training-leakage guard readiness:** `offline_guard_v126.install_guard_v126(allow_subprocess=False, extra_forbidden_tokens=())` (`offline_guard_v126.py:L75`) is installed at module top strictly BEFORE any study imports in every Stage 3.1 runner/library module (`F8`), normalizing paths via `os.path.realpath()`, blocking all `G01..G06` dev/blind/study/private/external-bank/peer-lab paths AND proactively blocking future `G07` blind tokens (`blind_eval_g07`, `g07_blind`, `tier_a_blind`, `tier_b_blind`) across read (`open`, `os.listdir`, `os.scandir`), mutating (`os.remove`, `os.unlink`, `os.rename`, `os.replace`), and exec (`subprocess.Popen`, `os.system` at `L94`) events, while forcing `sys.dont_write_bytecode = True`. Stage 3.2A training scripts pass `extra_forbidden_tokens=("timgm6mb", "musicnet", ".vst3", "vst3")`.
- **Byte-Frozen Champion `B4` Pins (`frozen_b4_pre_eq_post = True`, verified both pre- and post-execution inside `eval_stage3_1_gate.py` via `offline_guard_v126.verify_frozen_b4()` at `L119`):**
  - `h1_v7_model.py`: `41ab21a387f713b8d1b0e8af0efbb0378692ee8887dcc31054ecee480fba2c41`
  - `h1_v74_decoder.py`: `a7dfc73d0fbdfa6356b0c090c105f37d99f2ece0a6c6d7fba142220bfd4c2cfa`
  - `h1_v74_d256_best.pt`: `eb40b75efcb56b5a6c53607136915a3584009090ba766412e9ab1bb37147a141`
- **Shared GPU Lock & Workspace Hygiene:** Executed via `coordination/board.py run gemini gpu` on CUDA (`NVIDIA GeForce RTX 5070 Ti`), restoring `coordination/board.json` verbatim (`SHA-256 = a05f88a21c9b7a3139a215a16d213e6ceb234b707e1f44425fa9fb869455312f`). Zero `__pycache__` directories created inside `studies/`; zero edits to `agent-sound-search/` or `stem-desk-host/`; **`0/34` `LEAK_STATIC_TOKENS` AND `0/34` `_FORB_SUBSTRS` across ALL `8/8` text artifacts**.

### 1.2 Verified Stage 3.1 `v1.1` Deliverable Manifest (`studies/G07_stage3_1_infra/`)

| Artifact | Size (B) | SHA-256 | Hygiene (`cr / tlf / AST / scanners`) | Role |
|---|---:|---|---|---|
| `offline_guard_v126.py` | 4,414 | `b5fda9f3927b059afe81fcb89cf20d6be5084e913a81bfbb7e8d40d062d03906` | `cr=0, tlf=True, AST=True, 0/34 & 0/34` | Module-top `D-E126-7` guard (`extra_forbidden_tokens`, `os.system`, `G07` blind lockout) & `B4` verifier |
| `track_scene_bundle.py` | 48,737 | `45b51b599597e68f52c753f725581c9d5817654d6c2dc3e34e9c297e7d7c59d0` | `cr=0, tlf=True, AST=True, 0/34 & 0/34` | Read-only `rms_ref`, Parseval power STFT `s0_db`, `+-200 ct` `f0(t)`, boundary-extending `60 s` stitcher, `dual_pan_v126` |
| `offline_suites_v8.py` | 23,716 | `7a63f3723166c4bb04564eea3510ef0a87661602d051cbaf65dde40e03440143` | `cr=0, tlf=True, AST=True, 0/34 & 0/34` | All `4` `D-E126-5` missing offline suites (un-normalized `UCL`, `0.015` `key_pan_slope`) + `bloom_null` + paired stats |
| `byo_vst_indexer.py` | 33,883 | `01784b5d7cc8d9f4c5fe778b2f2b7e8195d2c38aa89cfed52650c8fb548937bc` | `cr=0, tlf=True, AST=True, 0/34 & 0/34` | Un-normalized SF2 & control probing, `H1(0)`/`H3(0)` pitch guard, standardized `vec_acoustic_36`, Tier-1/2, OS `.vst3` |
| `eval_stage3_1_gate.py` | 49,875 | `fa64f36fa8f94f381fe4c2bced5b60c64b63adb9d1c3f19b79ac00de3ae8f5a2` | `cr=0, tlf=True, AST=True, 0/34 & 0/34` | End-to-end Stage 3.1 Blocks 1–4 + joint-stereo `2`-scale wet-tail `D-E126-4` Two-Arm + untouched `12`-clip OOS runner |
| `stage3_1_gate_results.json` | 50,393 | `1dc17314c323002b4a25effe83fc44f71b4da43ea7065af3bb77923cb551ca8e` | `cr=0, tlf=True, at=0, NaN=False, 0/34` | Machine-readable canonical CUDA receipt (`schema = v1.1`, `wall_s = 163.72 s`, `2026-12-21T19:08:14Z`) |
| `byo_patch_index_v3_timgm.npz` | 27,338 | `c42eda5c4b29de5218d2fe77bca80a38df34e3583be43b028a478b49564cf1ee` | binary (`float32` `(100, 36)` + `mean/std`) | Deterministic `100/100` `TimGM6mb` dual-view standardized + raw catalog tensors |
| `byo_patch_index_v3_timgm_meta.json` | 142,967 | `f777e19215fe59b538f69a997b347d753d485e1fc558b5f265d6432d32b74948` | `cr=0, tlf=True, at=0, NaN=False, 0/34` | Per-patch active range, ADSR, native velocity curves, `cc_probe_supported`, stereo repeat phase & tuning metadata |

*(Note: `byo_vst_indexer.py` contains strictly `4` benign Python `staticmethod`/`classmethod` decorator lines; all other `7/8` text artifacts have `at = 0`.)*

---

## 2. Block 1 — Read-Only `rms_ref` Frontend Parity, Exact Parseval `s0_db` & `f0(t)` Bend Recovery

1. **IEEE-754 Bit-Exact External-Reference Frontend Bypass (`track_scene_bundle.py:L65-175`):**
   - `extract_frontend_with_rms_ref(m74.frontend, wav_t, rms_ref=None)` matches frozen `StereoSCMFrontendV31.extract(wav_t)` with **`max_abs_diff = {xs: 0.0, xa: 0.0, s0: 0.0}` (`bit_exact_parity_pass = True`)**.
   - When `rms_ref = rms(x_mix)` is passed on a residual signal `x_res`, `StereoSCMFrontendV31`'s internal `c^0` self-renormalization (`stereo_frontend_v31.py:L87-91`) is bypassed read-only without modifying a single byte of frozen `B4`.
2. **Exact Parseval Power-Domain Hann STFT Calibration Across `MIDI 21..96` (`track_scene_bundle.py:L533-580`, `D-E126-6`):**
   - Computing `s0_db` directly from `StereoSCMFrontendV31`'s complex `W * stft` output suffered causal-Hann phase-cancellation nulls across adjacent FFT bins (collapsing `MIDI 84..96` by `-11..-28 dB`).
   - `_get_cached_power_stft` computes and caches once per chunk the `2x` zero-padded power-domain Hann STFT (`|Z_L|^2 + |Z_R|^2`) on the unaltered `wav_chunk` and integrates `+-2.5` FFT bins divided by the exact Parseval divisor `0.5 * n_z * sum(win^2)`.
   - Verified on equal-amplitude (`0.20`, true `-13.98 dB`) center-panned sinusoids across `11` pitches spanning `MIDI 21..96`:
     - `MIDI 21, 28, 36, 46, 47, 48, 49, 60, 72, 84, 96` ALL measure **`-13.98 dB`** (`midi48_step_abs_db = 0.0 dB`, **`full_range_max_err_db = 0.001 dB < 0.25 dB`**, `midi48_step_pass = True`).
3. **Wide-Range `+-200 ct` Stereo-Guided `f0(t)` Pitch-Bend / Vibrato Recovery (`track_scene_bundle.py:L583-778`):**
   - Upgraded `f0(t)` extraction from static `+-1`-bin parabolic fitting (which was trapped inside `+-16.67 ct < 18.0 ct` threshold) to power-domain `+-200 ct` stereo-guided & temporally-continuous ridge tracking (`n_fft = 2048` for `p >= 60` preventing `6–8 Hz` vibrato smearing, denser `<= 30 ms` curve step).
   - Verified on a synthetic `6 Hz`, `+-65 ct` vibrato sinusoid at `MIDI 69`: **`n_points = 40`, `peak_abs_cents = 59.6 ct >= 45.0 ct` (`f0_vibrato_65ct_unit_test.pass = True`)**.
4. **Additional `TrackSceneBundle v1` Integrity Fixes Verified in Code (`track_scene_bundle.py`):**
   - `spectral_tilt_db` corrected to `20 * log10` on linear `amp1` amplitudes (consistent with `acoustic_level_db`).
   - Track summary exports `e_anti_norm` alongside unit-normalized `e_anti_12` so center-panned track pan magnitude is preserved (`EVIDENCE_PRESERVATION.md`).
   - Cross-chunk stitching (`emit_track_scene_bundle:L804`) fixes overlap-dedup loop termination (`continue` on earlier-ending notes instead of premature `break`), extends boundary-straddling sustained notes (`old["offset_s"] = max(old["offset_s"], off_g)` when `old.offset_s >= t1_prev - 0.12`), and lockstep-sorts `(stitched_notes, stitched_embs)`.

---

## 3. Block 2 — `D-E126-5` Missing Offline Suites, Fixed `dual_pan_v126` & `60.0 s` Stitcher

All `4` suites use `TimGM6mb.sf2` strictly offline (`0` `G01..G06` reads) and were evaluated on frozen `B4`:

| Suite / Control | Clips | `M50` | `Off50` | `OffAbs` | `OffSgn` | `ARI` | `mean_k_hat` | `ExactK` | Key `D-E126-5` Verification Outcome |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `Offline_Undamped_CL_01_12` | 12 | `0.9509` | `0.3114` | `120.4 ms` | **`+96.95 ms`** | `0.9665` | `2.000` | `12/12` | **PASS:** Native un-normalized `_render_zones_note` rendering; reproduces `blind_v6 env_C_L` (`+99.82 ms`) late bias dead-on inside `+60..+120 ms` (`D-E126-5(a)`). |
| `Offline_M909_QuietBass_01_08` | 8 | `0.6896` | `0.6115` | `45.2 ms` | `+8.7 ms` | `0.2110` | `1.375` | `1/8` | **PASS:** Genuine Pass-0 quiet-bass misses **`QB_Rec = 0.14 (7/50)`** under `-17..-21 dB` masking (`D-E126-5(b)`, `F3`). |
| `Offline_CoPan_2Trk` (`B4_default`) | 6 | `0.8582` | `0.6444` | `23.9 ms` | `-0.9 ms` | `0.5985` | `1.833` | `3/6` | Co-panned `[-0.65, -0.65]` distinct timbres (`D-E126-5(c)`). |
| `Offline_CoPan_2Trk` (`A1_m60`) | 6 | `0.8582` | `0.6444` | `23.9 ms` | `-0.9 ms` | `0.5985` | `1.667` | `4/6` | `+1` exact-K at identical `ARI = 0.5985`. |
| `Offline_CoPan_2Trk` (`dual_pan_v126_m65`) | 6 | `0.8582` | `0.6444` | `23.9 ms` | `-0.9 ms` | `0.5985` | `1.833` | `3/6` | **PASS:** `use_merge=False` fix eliminates collapse; **`L<->R` swap `max_note_diff = 0.0`, `min_swap_ari = 1.0`**. |
| `Offline_SingleTrk_2Hand` (`B4_default` / `A1_m60` / `dual_pan_v126`) | 6 | `0.8507` | `0.5547` | `37.7 ms` | `-0.4 ms` | `N/A (k_gt=1)` | `2.167` / `1.833` / `2.000` | `0/6` / `1/6` / `1/6` | **PASS:** Realistic `key_pan_slope = 0.015 / 0.010` cleanly exposes `B4`'s `M9_05` cross-register single-track oversplitting offline (`D-E126-5(c)`). |
| `Offline_LongSong60s_01_04` (`TrackSceneBundle v1` stitcher) | 4 (`60 s`) | **`0.8517`** | `0.6519` | `27.0 ms` | `+4.6 ms` | **`0.8473`** | `4.500` | `2/4` | **PASS:** Boundary-straddling note extension lifts `M50 0.8487 -> 0.8517`, `Off50 0.6464 -> 0.6519`; **`bass_reentry_preserved = 4/4 (100.0%)`** (`F4`). |
| `count_bloom_null_exact` (`bloom_null` suite) | 4 | — | — | — | — | — | — | — | **PASS:** **`0` non-GT pitch-matched bloom FPs** on frozen `B4` (`D-E126-5(d)`). |

- **Long-Song `60.0 s` Per-Song Breakdown (`LS60_01..04`, `4` dynamic tracks with `S2` `30..45 s` bass dropout & `S3` `45..60 s` bass re-entry):**
  - `LS60_01_4trk_dynamic`: `6` chunks, `k_hat=5 / k_gt=4`, `513` notes, `bass_reentry_same_tid = True`
  - `LS60_02_4trk_dynamic`: `6` chunks, `k_hat=4 / k_gt=4`, `551` notes, `bass_reentry_same_tid = True`
  - `LS60_03_4trk_dynamic`: `6` chunks, `k_hat=5 / k_gt=4`, `568` notes, `bass_reentry_same_tid = True`
  - `LS60_04_4trk_dynamic`: `6` chunks, `k_hat=4 / k_gt=4`, `545` notes, `bass_reentry_same_tid = True`
  - *(Note: `2/4` songs still exhibit `+1` extra track split under frozen `B4`'s cross-register `e_sym` drift, confirming `Stage 3.2A` `e_sym` contrastive training is needed to push `ExactK` from `2/4` toward `4/4`.)*

---

## 4. Block 3 — Un-Normalized Active-Range User-First `byo_vst_indexer` Verification (`D-E126-3`)

1. **Full Deterministic `TimGM6mb` Catalog & `5/5` Real-Bank Physics Verification (`100/100 = 100.0%`, `timgm_physics_all_pass = True`):**
   - `SF2InstrumentBackend.render_probe` (`byo_vst_indexer.py:L281-326`) renders native un-normalized audio via `self.bank._render_zones_note` at constant `NATIVE_PREAMP = 10.0 (+20 dB)` (eliminating `render_track`'s `-17.08 dB` RMS normalization that had erased velocity & triad energy), explicitly emits `cc_probe_supported = False`, and upgrades `is_monophonic` to spectral 3rd (`p_center+4`) & 5th (`p_center+7`) fundamental presence (`>= -18 dB` vs root) using dual-channel stereo power `|Z_L|^2 + |Z_R|^2` and `max(spec_err_L, spec_err_R)`.
   - `_estimate_f0_midi_and_cents` (`byo_vst_indexer.py:L78-154`) aligns its steady-state window after `attack_10_90_ms` and implements the `H1(0)` + odd-harmonic `(H1(0), H3(0))` fundamental presence guard before permitting `transpose_st = +12`.
   - Catalog-level `(mean_36, std_36)` standardization (`_standardize_and_unit_norm`, `L251`) is persisted in `byo_patch_index_v3_timgm.npz` + `byo_patch_index_v3_timgm_meta.json` (`roundtrip_ok = True`, `0` raw audio stored) and applied inside `retrieve_tier1_first` (`L708`).
   - **Verified Real-Bank `TimGM6mb` Outcomes (`5/5` Assertions PASS):**
     - `n_cataloged = 100/100` (`n_failed = 0`), **`n_vel_identifiable = 100/100`** (`prog 0` Grand Piano `vel_range_db = 14.01 dB >= 8.0 dB`, `is_monophonic = False`), **`n_polyphonic = 99/100`**, **`n_transpose_nonzero = 1/100`** (sole non-zero patch `prog 55` Orchestra Hit `-12`; ALL concert-pitch anchors `prog 0, 7, 27, 56, 60, 66, 68` measure exact `transpose_st == 0`), and standardized pairwise cosine quantiles `[0, 25, 50, 75, 95, 100] = [-0.8442, -0.2506, -0.0257, +0.2275, +0.5564, +0.9940]` (eliminating cone collapse).
2. **`5/5` Synthetic Physical Control Backends (`physical_controls_all_pass = True`):**
   - `Ctrl_FlatVel`: `vel_range_db = 0.0 dB`, `vel_identifiable = False`, `phase_locked = True` (`repeat_null = -120.0 dB`) -> **`PASS`**
   - `Ctrl_CC1_Orchestral`: `vel_range_db = 0.0 dB` (`vel_identifiable = False`), **`cc1.range_db = 14.09 dB`, `cc1.centroid_shift_hz = 77.8 Hz` (`cc1_responsive = True`)** -> **`PASS`**
   - `Ctrl_FreeRunPhase`: **`repeat_null_db = +3.9 dB`, `phase_locked = False`**, `repeat_spec_err = 0.0218 < 0.05` -> **`PASS`**
   - `Ctrl_BassOnly_Transpose`: **`active_pitch_range = [17, 48]`, `p_center = 28`, `transpose_st = -12`**, `tuning_err_ct = -3.4 ct` -> **`PASS`**
   - `Ctrl_LongRelease_Undamped`: **`release_rt30_ms = 2260.0 ms >= 400.0 ms`** (matching analytic `0.65 * ln(31.62) = 2,245 ms`) -> **`PASS`**
3. **Strict Tier-1 User Local Priority 1 + Tier-2 Optional OOD Advisory at Default Thresholds (`2/2 PASS`):**
   - In-domain query (`TimGM6mb` patch): `selected_tier == "user_local"`, `tier2_advisory is None` (`in_domain_uses_tier1_no_advisory = True`).
   - OOD query (synthetic control outside Tier-1) evaluated at **`retrieve_tier1_first`'s documented default thresholds (`ood_cos_thr = 0.85, advisory_margin = 0.06`, ZERO test-time overrides!)**: `selected_tier == "user_local"` STILL returned as primary selection (`ood_primary_cos = 0.7163`), with non-blocking `tier2_advisory` attached (`ood_advisory_cos = 1.0`, `delta = +0.2837 >= 0.06`, `never_supersedes_tier1 = True`; `ood_keeps_tier1_primary_adds_advisory_default_thr = True`).
4. **Sanitized Top-Level OS `.vst3` Discovery (`GenericVST3Discovery`, `byo_vst_indexer.py:L427`):**
   - Excludes nested `.vst3` binaries inside Windows `.vst3` bundle directories, exposing strictly `n_search_dirs_present = 1`, `n_vst3_bundles_discovered = 63`, `pedalboard_available = True`, and `8`-hex anonymous SHA prefixes (`0` local paths or vendor/plugin names persisted).

---

## 5. Block 4 — `D-E126-4` Two-Arm Closed-Loop External-Sensor Go/No-Go + Untouched OOS Controls

### 5.1 Root-Cause Physics Design: Joint-Stereo Multi-Band Tilt + 2-Scale Wet Tail + Joint Unaltered-Mix Guard
Initial unguarded subtraction (`Exp B3`) suffered `R10 +44 FP` and `8/8` control regressions. `run_closed_loop_d126_on_clip` (`eval_stage3_1_gate.py:L184`) resolves all underlying physical failure modes from first principles without clip-ID tuning:
1. **Joint-Stereo `[PmL; PmR]` 4-Band Spectral-Tilt + 2-Scale Wet-Tail NNLS (`L124-139, L240-296`):** Fits shared non-negative gains `g_j >= 0` simultaneously on separate Left and Right mix power `[PmL; PmR]` across `4` smooth log-cosine dry tilt bands (`<300, 300–900, 900–2800, >2800 Hz`) plus `2` wet-tail decay scales (`tau = 0.28 s` directional room + `tau = 1.10 s` diffuse symmetric stereo hall `0.5*(PkL+PkR)` covering `1–2 s` halls), with per-note Parseval `s0_db`-calibrated velocities (`F2`). Fitting on separate L and R power prevents a Left-panned stem from stealing Right-channel energy (`EVIDENCE_PRESERVATION.md`), while applying common-gain `gain_common = sqrt(P_res / Pm)` to both `ZmL` and `ZmR` strictly preserves `D-E126-4` Mid-Side / ILD invariance (`floor_pow = 0.0025 < 0.15^2`).
2. **Joint Unaltered-Mix (`raw0` Pass-2) + Residual Orphaned-Overtone Consistency Guard (`L374-396`):** Requires calibrated Pass-2 unaltered-mix support (`p0_on2 >= 0.15` and `p0_fr2 >= 0.05`) whenever `p_cand` sits on an upper harmonic (`+12, +19, +24, +28, +31`) of an active subtracted `ev0` note (and `p0_on2 >= 0.12` on non-upper-harmonic `p >= 48`, leaving quiet bass `p < 48` unblocked), paired with `min_res_conf = 0.78`, active-note body-overlap dedup (`[onset - 65 ms, offset + 50 ms]`), and local `Pres / Pm >= 0.42` (`F1`).
3. **True Two-Sided Principle-8 Energy-Reduction Cut-Out (`L141-182`):** Exact L2 residual energy reduction `cos^2(r_loc, c_loc) = (e_r - ||r_loc - alpha * c_loc||_2^2) / e_r >= 0.34`, penalizing candidate templates that over-predict absent harmonics (`H2..H4`), paired with read-only `rms_ref = rms(x_mix)` and per-clip deterministic `clip_rng` seeding across all clips and all `22` safety nulls.

### 5.2 Complete Quantitative Summary Across All `5` Closed-Loop Arms & `22` Safety Nulls

| Evaluation Arm (Frozen `B4` -> Guarded Closed-Loop `v1.1`) | Clips | `B4 M50` | `CL M50` | `dM50` | `t / p2` | `95% CI` | `W / T / L` | `B4 TP/FP` -> `CL TP/FP` | Net `dTP / dFP` | Gate / Role |
|---|---:|---:|---:|---:|---|---|---|---:|---:|---|
| **Arm A (`Exp B3` `12` clips, neighbor patch)** | 12 | `0.8937` | **`0.8996`** | **`+0.0059`** | `2.2211 / 0.0483` | `[+0.0001, +0.0116]` | **`4 / 8 / 0`** | `435/33 -> 440/33` | **`+5 / +0`** (`100%` P) | **`D-E126-4` PASS (`5/5`)** |
| **Arm B (`Exp B3` `12` clips, wrong family + `+-28` vel + `+0.25` pan)** | 12 | `0.8937` | **`0.8960`** | **`+0.0022`** | `1.4827 / 0.1662` | `[-0.0011, +0.0056]` | **`2 / 10 / 0`** | `435/33 -> 437/33` | **`+2 / +0`** (`100%` P) | **`D-E126-4` PASS (`2/2`)** |
| **Arm A (`M909 QuietBass`, `8` new clips)** | 8 | `0.6896` | **`0.6975`** | **`+0.0079`** | `2.0680 / 0.0775` | `[-0.0011, +0.0169]` | **`4 / 4 / 0`** | `211/24 -> 216/26` | **`+5 / +2`** (`71.4%` P) | `QB 7/50 -> 8/50` |
| **OOS Untouched `12` Clips — Arm A (`R01..07, R12, R14..17`)** | 12 | `0.8971` | **`0.8991`** | **`+0.0020`** | `0.5632 / 0.5846` | `[-0.0059, +0.0100]` | `1 / 8 / 3` | `442/53 -> 445/56` | `+3 / +3` | **`OOS_NON_REG = True`** |
| **OOS Untouched `12` Clips — Arm B (`R01..07, R12, R14..17`, adv)** | 12 | `0.8971` | **`0.8979`** | **`+0.0008`** | `0.3516 / 0.7318` | `[-0.0041, +0.0057]` | `2 / 7 / 3` | `442/53 -> 444/57` | `+2 / +4` | **`OOS_NON_REG = True`** |
| **Safety Nulls (`rest` 4 + `noise` 10 + `bloom` 4 + `oct` 4)** | 22 | — | — | — | — | — | — | — | **`0 / 22` FP** | **`null_fp_zero = True`** |

### 5.3 Exact `D-E126-4` Sub-Gate Scorecard (`7/7 PASS`) & Guard Attribution Diagnostics
- **Arm A (`5/5 PASS`):**
  1. `ooq58_ge_3_of_4 = True` (`3/4`: `OOQ_06 +2 TP / 0 FP [+0.0259]`, `OOQ_07 +1 TP / 0 FP [+0.0154]`, `OOQ_08 +1 TP / 0 FP [+0.0138]`; `OOQ_05 0/0`).
  2. `ctrl8_zero_net_regression = True` (tightened threshold `>= 0.0`: `ctrl8_mean_d_m50 = +0.0019`, **`0/8` losses**; `OOQ_03 +1 TP / 0 FP [+0.0151]`, all other `7/8` exact `0/0`).
  3. `global_m50_ge_pass0 = True` (`0.8996 >= 0.8937`).
  4. `r10_fp_le_2 = True` (**`R10_dFP = 0`**, slashed from `+44 FP` in `Exp B3`!).
  5. `null_fp_zero = True` (`reverb_rest = 0`, `noise = 0`, `bloom = 0`, `oct = 0`, `total = 0/22`).
- **Arm B Adversarial (`2/2 PASS`):**
  6. `no_fp_blowup_max_clip_fp_le_3 = True` (**`max_clip_dFP = 0`**, `OOQ_06 +1 TP / 0 FP [+0.0131]`, `OOQ_08 +1 TP / 0 FP [+0.0138]`, `0` losses).
  7. `global_m50_protected = True` (`d_mean_m50 = +0.0022 >= -0.0050`).
- **Exact Guard Rejection Attribution Across All `5` Arms (`n_raw_res_ev` -> `added`):**
  - `arm_a_12`: `484` raw -> `rej_body_dedup=352`, `rej_conf=109`, `rej_orphan_overtone=17`, `rej_pres_pm=1`, `rej_harm_energy=0`, `rej_p8_cutout=0`, **`added=5` (`+5 TP / 0 FP`)**.
  - `arm_b_12_adv`: `437` raw -> `rej_body_dedup=355`, `rej_conf=73`, `rej_orphan_overtone=7`, `rej_pres_pm=0`, `rej_harm_energy=0`, `rej_p8_cutout=0`, **`added=2` (`+2 TP / 0 FP`)**.
  - `arm_a_m909`: `291` raw -> `rej_body_dedup=162`, `rej_conf=111`, `rej_orphan_overtone=8`, `rej_pres_pm=2`, `rej_harm_energy=0`, **`rej_p8_cutout=1`**, **`added=7` (`+5 TP / +2 FP`)**.
  - `arm_a_untouched_r12_oos`: `524` raw -> `rej_body_dedup=332`, `rej_conf=174`, `rej_orphan_overtone=11`, `rej_pres_pm=0`, `rej_harm_energy=0`, **`rej_p8_cutout=1`**, **`added=6` (`+3 TP / +3 FP`)**.
  - `arm_b_untouched_r12_oos_adv`: `491` raw -> `rej_body_dedup=362`, `rej_conf=115`, `rej_orphan_overtone=4`, `rej_pres_pm=0`, `rej_harm_energy=0`, **`rej_p8_cutout=4`**, **`added=6` (`+2 TP / +4 FP`)**.

### 5.4 Mandatory Honest `v10` Disclosures & Scientific Boundaries Tracked for `Stage 3.3`
1. **Dense `4`-Track OOS Boundary (`R14..R17` vs `1–3` Tracks):** On untouched OOS `1–3` track clips (`R01..R07, R12`, `n = 8`), closed-loop achieves **`0` FPs in BOTH arms** (`Arm A`: `R02 +3 TP / 0 FP [+0.0411]`, `7/8` exact `0/0`; `Arm B`: `R02 +1 TP / 0 FP [+0.0141]`, `R12 +1 TP / 0 FP [+0.0167]`, `6/8` exact `0/0`). Across ALL `1–3` track clips tested (`Exp B3` `12` + `M909` `8` + OOS `8`), Arm A records **`+13 TP / +2 FP` (`86.7%` marginal precision)** and Arm B (`Exp B3` `12` + OOS `8`) records **`+4 TP / 0 FP` (`100.0%` marginal precision)**. On the **`4` untouched `4`-track clips (`R14..R17`)**, frozen `B4`'s imperfect Pass-0 transcription/clustering leaks subtraction mismatch into `R14 (+1 FP, -0.0047)`, `R15 (+1 FP, -0.0063)`, `R17 (+1 FP, -0.0057)` in Arm A (`max_clip_dFP = 1`), and `R14 (+1), R16 (+2), R17 (+1)` in Arm B (`max_clip_dFP = 2 <= 3`). Enabling closed-loop on `4+`-track full songs therefore waits until `Stage 3.2A` (`H1 v8`) improves core `4trk` Pass-0 transcription and `Stage 3.2B` provides real `e_timbre_dry_64` + `e_fx` matching.
2. **Arm A Oracle Role/Pan Mapping & Unaligned Residual `track_id` / Onset-Only Scoring:** Arm A uses oracle GT track-to-role/pan mapping to choose a same-role neighbor patch (isolating closed-loop subtraction mechanics before `Stage 3.2B` trains `e_timbre_dry_64`), while Arm B removes that oracle via wrong-family patches, `+0.25` pan error, and `+-28` alternating velocity corruption. Post-merge `ev_add` currently preserves residual-pass `track_id`s without Pass-0 centroid re-assignment, and `_eval_cl_arm` scores onset `M50` only (`Off50`, `ARI`, `ExactK` unscored post-merge); `Stage 3.3` must align recovered notes to Pass-0 tracks and score all axes post-merge.
3. **Non-Selective Global Gates (`rms_ratio`, `tonality`, `rej_harm_energy`):** Across all `56` active arm evaluations, `rms_ratio` spans `[0.5830, 0.9431]` (`>= 0.15`) and `tonality` spans `[0.9538, 1.0000]` (`>= 0.42`), so `100%` of active clips enter residual inference and `rej_harm_energy == 0`; FP suppression is carried by `rej_body_dedup`, `rej_conf`, `rej_orphan_overtone`, `rej_pres_pm`, and two-sided `rej_p8_cutout` (`6` rejections across Arms M909/OOS).
4. **Guard B & Guard D Structural Limits + Arm-A-Only Null Testing:** Guard B (`p0_on2 >= 0.15 / 0.12` on `p >= 48`) blocks hallucinated orphaned harmonics cleanly, but structurally restricts `p >= 48` closed-loop rescue to near-threshold Pass-2 notes (cannot rescue fully occluded `p0_on2 ~ 0` notes or `non_faithful` Pass-2-suppressed octaves until `Stage 3.2A` repairs Pass-2). Guard D (`_principle8_local_energy_drop`) evaluates scale-invariant `cos^2(M_res, M_c)` over `+-6%` harmonic windows against a fixed mono `piano_keys[0]` / `bass[0]` template at `vel = 84` rather than the retrieved patch / attack class / pan; `Stage 3.3` will narrow to `+-35 ct` and condition on retrieved patch + pan + attack class, and will also test safety nulls under Arm B adversarial subtraction.
5. **Quiet-Bass Structural Limit on Frozen `B4` (`M909` `7/50 -> 8/50`):** Even with clean subtraction (`+5 TP / +2 FP`, `4/4/0`, `0.6896 -> 0.6975`), `4` of the `5` recovered notes were mid-register masked notes and only `+1` was a `-17..-21 dB` quiet bass note (`7/50 -> 8/50`). Fixing `M9_09` quiet-bass recall structurally requires `Stage 3.2A` (`H1 v8`) gain-imbalance training (`-15..-22 dB` bass drills).

---

## 6. Pre-Registered `Stage 3.2A` Spec (`H1 v8` Core Transcription & Separation Backbone Ladder)

Per `D-E126-3` and `F7` (strict factorization preventing monolithic multi-task interference), `Stage 3.2A` executes inside isolated `R71-Branch-G/branch/studies/G07_H1_v8_core/` with **`0` Step 3 heads** (`e_timbre_dry_64` / `e_fx` / velocity strictly deferred to `Stage 3.2B`), **`0` `G01..G06` reads**, **`0` `TimGM6mb` / `MusicNet` / `.vst3` training leakage** (enforced at module top of every Stage 3.2A training script via `offline_guard_v126.install_guard_v126(extra_forbidden_tokens=("timgm6mb", "musicnet", ".vst3", "vst3"))`, plus `coordination/board.py run gemini gpu` restoring verbatim `a05f88a2...` and pre/post `verify_frozen_b4()`), and **`0` edits to frozen `B4`, `studies/G07_stage3_1_infra/`, `agent-sound-search/`, or `stem-desk-host/`**.

### 6.1 `Stage 3.2A` Active Question & Strictly Factorized Ablation Ladder (`Rung 0 -> Rung 1 -> Rung 1b -> Rung 2`)
- **Active Question:** Holding `Stage 3.2B` Step 3 heads completely absent, how much of `B4`'s `D-E125-2` ceiling (`62.96%` blind miss, `0.00%` `4trk` exact chord, `env_C_L +99.82 ms` tail bias, `M9_09` quiet bass, `M9_11` sub-`A0`, `M9_04` co-pan AM/FM, `M9_05` cross-register oversplit, `non_faithful` Pass-2 octave doubling, `vs_neg` signed varispeed tail stretching, `M5` `180/375 ms` slapback, `M7_10` perc bleed, `R0_05` fifth IMD, `5–6` track scenes) is closed strictly offline by a causally factorized `3`-step ladder warm-starting `100%` of `B4`'s weights?
- **Rung 0 (`B4_FROZEN_REF`):** Evaluate byte-frozen `B4` across the unified offline benchmark:
  - All `7` `D-E121-G1` core suites + `2` `v7.4` diag suites (`StaccatoWet`, `TightEl`) + `4` safety nulls (`ReverbRest`, `Noise`, `BloomExact`, `OctNull`),
  - All `4` `D-E126-5` Stage 3.1 suites (`Offline_Undamped_CL`, `Offline_M909_QuietBass`, `Offline_CoPan_SingleTrk`, `Offline_LongSong60s`),
  - All **newly locked `D-E125-2` offline stress + paired positive-control probes** (strictly disjoint `TimGM6mb` patches & strictly disjoint synthesis parameters from `v8_data_lab.py` training):
    1. `Offline_Undamped_LPF` (smooth-LPF-damped release tails with `10–60 ms` smooth knees — preventing `exp(-t/tau)` slope-kink shortcutting) paired with `Offline_M204_HoldUnderRelease` & `Offline_M805_VibratoNoChatter` non-regression controls,
    2. `Offline_M5_Slapback` (`160..420 ms` mono + `L<->R` ping-pong damped echoes covering `180 ms` & `375 ms`) paired with positive `Offline_M706_FastRestrike` (`80..450 ms` `ffff`/`ffmf` fresh-attack restrike non-merge control),
    3. `Offline_M710_PercBleed` (unpitched kick/snare/clack/rumble bleed null including explicit sub-`A0` `MIDI 17..20` FP audit),
    4. `Offline_R005_FifthIMD` (tube-saturated `[p, p+7]` ghost `p-12` rejection) paired with positive `Offline_BassPlusFifth` (real `[p-12, p, p+7]` bass-root-under-power-chord non-regression control),
    5. `Offline_M911_SubA0_5to6Trk` (BOTH clean-`H1` and harmonic-rich `MIDI 17..20` sub-`A0` probes with onset-lag audit `lag50_abs_med_ms <= 20 ms`, plus `5–6` track dense scenes),
    6. `Offline_OctDoubled` (co-panned octave-doubled + single-instrument `8'+4'`/`12`-string registrations verifying `Pass-2 >= Pass-1`) + `Offline_M908_UnisonCrossing` (`0` ID switches),
    7. `Offline_M904_CoPanAMFM` (independent `4.0` vs `6.7 Hz` AM/FM at matched pan -> `k_hat == 2`) paired with `Offline_M305_LinkedStack` (`k_hat == 1`) & `Offline_M906_RolledChord` (`k_hat == 1`),
    8. `Offline_Varispeed_Signed` (signed tape-speed varispeed `-4..+4` semitones, specifically reporting `vs_neg` long-tail stretching vs `vs_pos`).
- **Rung 1 (`H1_v8a_92key_data` — `1`-Factor `92`-Key Architecture Extension + Targeted Data Curriculum):**
  - **`StereoSCMFrontendV8` (`92` keys, `MIDI 17 / F0 .. MIDI 108 / C8`, `348` log-bins):** Keeps `B4`'s exact `2048/4096/8192` layout on `MIDI 33..108`, restricts `16384`-pt strictly to the **long scale (`idx = 2`, `< MIDI 33`, keeping short/med onset flux crisp)** with explicit **`0.5x` amplitude scaling (`0.25x` power)** prior to blending, built-in optional `rms_ref`, and IEEE-754 `0.0` `c^0` / `L<->R` symmetries. Mandatory pre-training unit gates: (i) Dirichlet/Parseval calibrated `|s0_db(33) - s0_db(32)| < 0.25 dB` AND `|s0_db(48) - s0_db(47)| < 0.25 dB`; (ii) audited `+4` pitch-index shift across `DifferentiableHarmonicSynthesizerV8` (`H_cast_other`) & `gather_harmonic_stack_v8`; (iii) **Epoch-0 warm-start equivalence verification** confirming `StereoHarmNetV8Core(step=0)` matches frozen `B4` on `MIDI 21..108` (`xs/xa` exact `0.0` on `MIDI 33..108`, masked-`88` logit parity `< 1e-4`, and unmasked `92`-key Epoch-0 `TimGM6mb_R24` baseline logged before step 1).
  - **`StereoHarmNetV8Core`:** Warm-starts `100%` of frozen `B4`'s `7,642,719` parameters (`pitch_pos[:, :, 4:, :] = B4.pitch_pos`, `pitch_pos[:, :, :4, :] = B4.pitch_pos[:, :, 0:1, :]`).
  - **`v8_data_lab.py` (train-only `GeneralUser-GS` + Custodian-cleared `GuitarSet/URMP/MAESTRO` + disjoint procedural synths; `TimGM6mb`/`MusicNet`/`.vst3` blocked by module-top guard; per-drill loss logged every `50` steps):**
    - (a) Natural `env_C_L` release drills via **real SF2 `rel_s` overrides (`0.30..1.10 s`) + randomized sweeping `1-/2-pole` post-release HF damper LPF + smooth `10–60 ms` knees** (ZERO broadband `exp(-t/tau)` kink shortcut!), keeping `offset_head` locked to key-off / slope-inflection without premature mid-note `frame_head` drops;
    - (b) `-15..-22 dB` `M9_09` quiet bass + `MIDI 17..28` `M9_11` sub-`A0` (both clean-`H1` and harmonic-rich);
    - (c) Co-panned octave-doubled `non_faithful` Pass-2 drills (preventing `H_cast_other` from deleting real doubled octaves, paired with `oct_null` & `bloom_null` retention);
    - (d) **`55..450 ms` mono + `L<->R` ping-pong damped echo drills** (covering `180 ms` & `375 ms`) paired with positive `80..450 ms` fresh-attack fast-restrike examples;
    - (e) `M7_10` sparse unpitched percussive/kick/rumble bleed nulls (`y = 0` across all `92` keys incl. `MIDI 17..20`);
    - (f) `R0_05` fifth tube-IMD `p-12` negative supervision strictly paired with real `[p-12, p, p+7]` bass-under-fifth positive examples;
    - (g) Signed tape-speed varispeed (`-4..+4` semis, incl. `vs_neg` tail stretching) + `5–6` track dense mixes.
- **Rung 1b (`H1_v8a_decode_ablation` — Strict `1`-Factor Decode-Only Separation on Frozen Rung 1 Weights, `~60 s` Inference):**
  - Before any Rung 2 gradient update, evaluate slope/energy-drop guarded `off_vf_cap` + `max_k = 8` strictly on **frozen Rung 1 weights** so decoder gains are causally separated from Rung 2 neural metric-loss retraining.
- **Rung 2 (`H1_v8b_emb_offset` — `1`-Factor `e_sym` Cross-Register / Co-Pan / AM-FM Metric Loss):**
  - Warm-starts from `Rung 1`, adding strictly `e_sym` contrastive supervision (keeping `e_anti` strictly stereo-invariant): (1) cross-register `2`-hand same-instrument (`M9_05`) & linked-stack (`M3_05`) / rolled-chord (`M9_06`) positive pairs, vs (2) co-panned distinct-timbre (`CP`) & independent `4.0 / 6.7 Hz` AM/FM modulation (`M9_04`) negative pairs, evaluated with both Rung 1 default decoder and Rung 1b (`max_k = 8` + guarded `off_vf_cap`) decoder.

### 6.2 Pre-Registered `Stage 3.2A` Offline Go/No-Go Promotion Gate (Prior to `Stage 3.2B`)
A `Stage 3.2A` rung advances to `Stage 3.2B` ONLY if ALL of the following pass strictly offline (`0` `G01..G06` reads, paired `W/T/L` & `t / p2` logged on every suite):
1. **`D-E121-G1` (`31/31`) + Clean-Faithful Non-Regression Floor:** All `31/31` `D-E121-G1` gates hold, `dM50 >= -0.005` vs frozen `B4` on EVERY clean/core suite (`TimGM6mb_R24`, `Dense4Trk_E09_16`, `RealHuman_01_16`, `SlowSwell_01_08`, `WetDense7Plus_01_12`), AND `0` safety-null FPs (`rest = 0`, `noise = 0`, `bloom_exact = 0`, `oct = 0`, `dig_silence = 0`, `R1 = [0,0,0]`, `L<->R` swap `0.0 / 1.0`, `c^0` gain `0.0 / 1.0`).
2. **Mandatory `D-E126-5` & `D-E125-2` Ceiling Reductions + Paired Counter-Controls vs Frozen `B4` (Rung 0):**
   - **Undamped Release (`env_C_L`):** `Offline_Undamped_CL` `Off50 >= 0.48` (vs `B4 0.3114`) & `|OffSgn| <= 45 ms` (vs `B4 +96.95 ms`), AND smooth-LPF `Offline_Undamped_LPF` `Off50 >= B4 + 0.12` & `|OffSgn| <= 50 ms`, WITHOUT regressing `Offline_M204_HoldUnderRelease` (`dOff50 >= -0.020`) or `Offline_M805_VibratoNoChatter` (`chatter_fp == 0`).
   - **Quiet Bass (`M9_09`):** `Offline_M909_QuietBass` `QB_Rec >= 0.50` (`>= 25/50`, vs `B4 0.14 [7/50]`) AND `M50 >= 0.80` (vs `B4 0.6896`).
   - **Sub-`A0` (`M9_11`) + Perc Bleed (`M7_10`):** `Offline_M911_SubA0` sub-`A0` recall `>= 0.70` across BOTH clean-`H1` and harmonic-rich probes (vs `B4 0.00`) with `lag50_abs_med_ms <= 20 ms`, paired with `Offline_M710_PercBleed` total FP `<= 1` and sub-`A0` perc FP `== 0`.
   - **Octave Doubling & Unison Crossing:** `Offline_OctDoubled` `Pass-2 >= Pass-1` on BOTH `M50` & `upper_oct_rec` (`>= B4 + 0.04`), AND `Offline_M908_UnisonCrossing` `0` ID switches (`oct_null == 0`, `bloom_exact == 0`).
   - **Slapback vs Fast Restrike (`M5` / `M7_06`):** `Offline_M5_Slapback` (`160..420 ms` mono + ping-pong) `M50 >= B4 + 0.10` (`echo_fp <= 0.5 * B4`), paired with positive `Offline_M706_FastRestrike` `M50 >= B4 - 0.015` (zero restrike merging).
   - **Fifth IMD vs Bass+Fifth (`R0_05`):** `Offline_R005_FifthIMD` ghost `p-12` FP `<= 0.3 * B4`, paired with positive `Offline_BassPlusFifth` bass recall `>= 0.90` (`>= B4 - 0.02`).
   - **Signed Varispeed & `5–6` Track Scenes:** `Offline_Varispeed_Signed` `vs_neg` `dARI >= B4 + 0.06` & `M50 >= B4`; `Offline_5to6Trk` `M50 >= B4 + 0.03` & `ARI >= B4 + 0.05`.
   - **Co-Pan, AM/FM & Cross-Register Clustering (`Rung 2` + Anti-Oversplit Guard):** `Offline_SingleTrk_2Hand` `exact_k >= 4/6` (vs `B4 0/6`), `Offline_CoPan_2Trk` `ARI >= 0.70` (vs `B4 0.5985`), `Offline_M904_CoPanAMFM` `exact_k >= 3/4` (`k_hat == 2`), `Offline_M305_LinkedStack` & `Offline_M906_RolledChord` `k_hat == 1` preserved, AND anti-oversplit guard `Offline_2TrkWide mean_k_hat <= 2.30` & `TimGM6mb_R24 ExactK >= B4 (19/23)` under `max_k = 8`.
   - **Full-Song `60 s` Stitcher:** `Offline_LongSong60s` `M50 >= 0.86` (vs `B4 0.8517`), `ARI >= 0.86` (vs `B4 0.8473`), `bass_reentry_preserved = 4/4`.
3. **Stopping / Reversal Rule:** Maximum `2` trained rungs (`Rung 1`, `Rung 2`) + `1` decode-only `Rung 1b` + at most `1` bounded diagnostic adjustment per trained rung if an offline gate fails cleanly with an identifiable root cause; if `Rung 2` fails to beat `Rung 1 / 1b` on `CoPan / SingleTrk / M904` or regresses `31/31` / clean-faithful / `2trk` anti-oversplit gates, **retain `Rung 1` (or `Rung 1b`) cleanly** and advance it to `Stage 3.2B`.

---

<!-- E6_PHASE2_BOUNDARY -->

## 7. Phase 2 Peer Audit & Reconciliation Log

### 7.1 Round-1 Independent `5/5` Peer + Custodian Audit (`#1129–#1133`) -> `v1.1` Complete Reconciliation
Round-1 audit (`#1128` on `v1.0`) returned `2` `APPROVE WITH NITS` (`perceiver #1129`, `custodian #1131` `CUSTODY CLEAR`, `51/51` live subprocess guard matrix `BLOCKED`, `0` dynamic private leaks across `158` vault JSONs) and `3` `BLOCK` (`musician #1130`, `mathematician #1132`, `acoustician #1133`) identifying `6` distinct concrete code/physics blockers + `14` Stage 3.2A lock-ins. **Every single blocker, Custodian nit, and Stage 3.2A lock-in has been resolved and re-verified on CUDA (`wall = 163.72 s`):**

| Audit ID | Source | Severity | Root Cause Found in `v1.0` | Exact `v1.1` Fix & Verified Receipt |
|---|---|---|---|---|
| `[Mu/M/A-S31-B1]` | `#1130/#1132/#1133` | **BLOCKER** | `SF2InstrumentBackend.render_probe` called `render_track()` (hidden `-17.08 dB` RMS norm), yielding `0/100` `vel_identifiable` and `100/100` false `is_monophonic`. | Switched to un-normalized `_render_zones_note * 10.0`, emitted `cc_probe_supported=False`, upgraded `is_monophonic` to spectral `+4/+7` presence (`[P-S31-N3]`). Verified `TimGM6mb`: **`vel_id = 100/100`, `poly = 99/100`, `p0_vr = 14.01 dB`, `timgm_phys = 5/5 PASS`**. |
| `[Mu/A-S31-B2]` | `#1130/#1133` | **BLOCKER** | `_estimate_f0_midi_and_cents` omitted its `H1(0)` + odd-harmonic guard and used fixed `0.06..0.43 s` window, tagging `19/100` concert-pitch patches `+-12`. | Implemented attack-aligned steady-state window, dual-channel stereo power (`[A-S31-N1]`), and `H1(0)` / `(H1(0), H3(0))` guard. Verified `TimGM6mb`: **`transp_nz = 1/100`** (`prog 0, 7, 27, 56, 60, 66, 68` all `0`, `Ctrl_BassOnly = -12`). |
| `[M-S31-B3]` | `#1132` | **BLOCKER** | Uncentered `vec_acoustic_36` collapsed `TimGM6mb` cosines into `[0.64..1.00]`; Block 3 overrode `ood_cos_thr = 0.995`. | Added catalog `(mean_36, std_36)` standardization in `.npz`/`_meta.json` & `retrieve_tier1_first`. Verified quantiles **`[-0.8442..-0.0257..+0.9940]`** & default `0.85/0.06` OOD **`PASS` (`0.7163` vs `1.0`)**. |
| `[M-S31-B2]` | `#1132` | **BLOCKER** | Complex `W * stft` causal-Hann phase cancellation collapsed `s0_db` by `-2.4..-27.72 dB` across `MIDI 21..96`. | Replaced with cached Parseval power-domain `2x`-padded Hann STFT (`_get_cached_power_stft`). Verified **`11/11` `MIDI 21..96` = exact `-13.98 dB`, `midi48_step = 0.0 dB`, `max_err = 0.001 dB`**. |
| `[Mu-S31-B4]` | `#1130` | **BLOCKER** | `f0(t)` searched static `+-1` bin (`+-16.67 ct < 18 ct` gate), silencing all bends & vibrato. | Replaced with `+-200 ct` stereo-guided continuous ridge tracker (`n_fft=2048` `>= MIDI 60`, `<= 30 ms` step `[A-S31-N3]`). Verified `+-65 ct 6 Hz` vibrato **`n_points = 40, peak = 59.6 ct PASS`**. |
| `[Mu-S31-B3]` | `#1130` | **BLOCKER** | `Offline_SingleTrk_2Hand` `key_pan_slope = 0.18` (`10x` unit bug) slammed hands to `-0.92/+0.92`. | Fixed to realistic `0.015 / 0.010` (`sf2_real_lab_v4.py` range); re-baselined `single_2hand` (`exact_k = 0/6 / 1/6 / 1/6`, `ari = None`, `mean_k_hat = 2.167 / 1.833 / 2.0`). |
| `[C-S31-N1..N3]` | `#1131/#1129` | Nit (Custody) | Missing `extra_forbidden_tokens` (`timgm6mb/musicnet/.vst3`), `os.system` hook, `G07` blind tokens, and `LEAK_STATIC_TOKENS[18]` docstring literal at `byo_vst_indexer.py:L233`. | All `3` fixed in `offline_guard_v126.py` & `byo_vst_indexer.py`; **`0/34` `LEAK_STATIC_TOKENS` AND `0/34` `_FORB_SUBSTRS` across ALL `8/8` Stage 3.1 text files**. |
| `[P/Mu/M/A-S31-N*]` | `#1129/#1130/#1132/#1133` | Nits (Code/Doc) | Boundary-straddling long-note truncation, overlap-dedup `break`, missing `e_anti_norm`, `spectral_tilt_db` `10*log10`, `UCL` per-note RMS norm, `len(organ_progs)` modulo, `RT30` comment, `ctrl8 >= -0.001`, per-clip RNG, joint stereo NNLS + `2`-scale hall tail (`[A-S31-N4]`), `§5.4` disclosures & `§4.4` typo. | All code nits fixed and re-verified (`LS60 M50 0.8487 -> 0.8517`, `UCL +96.95 ms`, `Arm A +5/+0`, `Arm B +2/+0`, `OOS Arm A +3/+3 [+0.0020]`, `OOS Arm B +2/+4 [+0.0008]`, `0/22` nulls); all remaining `Stage 3.3` boundaries transparently disclosed in `§5.4`. |
| `[P/M/A-S32A-*]` + `[Mu-S31-N1,N4]` | `#1129/#1130/#1132/#1133` | **Stage 3.2A Lock-Ins** | `14` pre-training spec additions (`M9_04`+`M3_05`/`M9_06`, `vs_neg` varispeed, `OctDoubled` `P2>=P1`+`M9_08`, `16384`-pt `0.5x` long-only + Epoch-0 equivalence + clean/harm sub-`A0` + perc sub-`A0` FP guard, smooth-LPF `env_C_L` + `M2_04`/`M8_05`, `55..450 ms` mono+ping-pong `M5` + `M7_06` restrike ctrl, `Bass+Fifth` ctrl, `Rung 1b` decode-only factorization + `2trk` anti-oversplit, disjoint eval params, clean-faithful floor). | **All `14/14` locked verbatim into `§6.1–§6.2` above prior to launching `Stage 3.2A` CUDA training.** |

### 7.2 Round-2 `5/5` Peer + Custodian Re-Audit Clearances (`#1135–#1139`, Unanimous `5/5 APPROVE · CUSTODY CLEAR`, `0` Open Blockers, `0` Nits)
- `musician` (`#1135`): **`APPROVE`** — all `4/4` Round-1 blockers (`[Mu-S31-B1..B4]`), all `5/5` nits (`[Mu-S31-N1..N5]`), and all `§6` musicianship counter-controls verified closed on disk (`9/9` exact SHAs, `0` numeric discrepancies).
- `mathematician` (`#1136`): **`APPROVE`** (`BLOCK -> APPROVE`) — all `3/3` blockers (`[M-S31-B1..B3]`), all `4/4` nits (`[M-S31-N1..N4]`), and all `4/4` `Stage 3.2A` lock-ins (`[M-S32A-1..4]`) verified closed on disk (`9/9` exact SHAs, `0` numeric discrepancies).
- `custodian` (`#1137`): **`APPROVE · CUSTODY CLEAR`** — all `9/9` `v1.1` pins & hygiene verified (`cr=0, tlf=True`, `0/34 LEAK_STATIC_TOKENS`, `0/34 _FORB_SUBSTRS`, `0` dynamic private hits across `158` vault JSONs, `0` `__pycache__`), all `3/3` Custodian nits (`[C-S31-N1..N3]`) verified closed (`14/14` live isolated subprocess training-guard tests `BLOCKED`), and `PRE == POST` immutability verified across `B4` (`3/3`), `G06_B4_staged_hybrid/` (`4/4`), `F010_REPORT.md v1.1` + `5/5` `blind_eval_g06_v6/*.json`, `90/90` `sha_pre` pins, `1,585/1,585` private `G06` files, `immutable_export/`, `coordination/board.json` (`a05f88a2...`), and clean `dot`/`AB-Lab`/`agent-sound-search`/`stem-desk-host`.
- `acoustician` (`#1138`): **`APPROVE`** — all `2/2` acoustic blockers (`[A-S31-B1..B2]`), all `6/6` acoustic nits (`[A-S31-N1..N6]`), and all `5/5` `Stage 3.2A` acoustic lock-ins (`[A-S32A-1..5]`) verified closed on disk (`9/9` exact SHAs, `0` numeric discrepancies).
- `perceiver` (`#1139`): **`APPROVE`** — all `3/3` CASA nits (`[P-S31-N1..N3]`) and all `5/5` `Stage 3.2A` CASA lock-ins (`[P-S32A-1..5]`) verified closed on disk (`9/9` exact SHAs, `0` numeric discrepancies).
