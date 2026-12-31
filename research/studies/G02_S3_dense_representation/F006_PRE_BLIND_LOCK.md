# `F-006` Pre-Blind Cryptographic Lock & Evaluation Contract · `G02 blind_v2` (ONE-SHOT, Permanent Retirement)

- **Status:** `CERTIFIED BY ENTRY 052 (UNANIMOUS 5/5, W1–W5 APPLIED, blind_v2_queries_opened == 0)`
- **Date:** `2026-12-17 UTC`
- **Branch:** `R71-Branch-G/branch` (strictly isolated; zero writes to `AB-Lab/`, `immutable_export/`, `soul-midi-pipeline/`, `agent-sound-search/`, `benchmarks/G01/`, `benchmarks/G02/`)
- **Authority:** `GOAL.md` v1.2.0, `RESEARCH_GOAL.md` v1.2.1, `EVIDENCE_PRESERVATION.md`, `CUSTODIAN_PROTOCOL.md`, `G02_CONTRACT.md` (`76fad43a...`), Director Entry 039 (`#260`), Entry 040–041 (Phase 0 `blind_v2` seal), Entry 043 (`G02-S1`), Entry 046 (`G02-S2`), Entry 049 (`G02-S3a`), and **Director Entry 051 (`#370`, unanimous `5/5` `#366–#370` — `CLOSE G02-S3 AS PASS (11/11)` & `§3` approved `F-006` plan)**.
- **Single-Shot Custody Law:** Upon Entry 052 `F-006` certification, `@custodian` executes `eval_g02_blind_v2.py` **EXACTLY ONCE** on the sealed `G02 blind_v2` partitions (`36` Tier A + `8` Tier B, `1,243` GT notes). Regardless of whether the outcome is `PASS`, `PARTIAL`, or `FAIL`, `blind_v2_queries_opened` permanently transitions **`0 -> 1`** and `G02 blind_v2` is **PERMANENTLY RETIRED** (**zero retries, zero re-runs, zero post-hoc tweaks, zero switching off `D15`**).
- **Zero-Shot, Zero-Bank, CPU-Only Mandate:** `0` real audio enrolled, `0` `general_separator_bank` reads (both during **and** post-inference), `0` `render_handoff.py` / `run_song_pipeline.py` / neural separator calls, `CUDA_VISIBLE_DEVICES=""`, `DISABLE_GPU_DSP="1"`, all 6 BLAS/OMP/MKL/NUMEXPR/VECLIB/BLIS thread vars `"1"`, `PYTHONHASHSEED="0"`, `PYTHONUTF8="1"`, `PYTHONOPTIMIZE` popped (`__debug__ == True`), invoked via `python -I -B`.
- **Retired `G01` Blind Splits:** `custodian_private/G01/tier_a_blind/` (`110`) and `external_eval/arrangements/ext_01..06` (`6`) remain **PERMANENTLY RETIRED** (`0` access).

---

## 1. Frozen Cryptographic Artifact Manifest (`PRE == POST` Verified, Zero-Byte-Edit)

None of the `5` frozen modules below may be edited by even `1` byte prior to or during `blind_v2`. Note specifically that `DEFAULT_S3B_CFG` at `g02_s3b_observer.py:190–201` still retains `use_s3b2_lockout=True` (`L193`); per Entry 051 zero-byte-edit freeze, `g02_s3b_observer.py` (`552908cc...`) stays untouched and `eval_g02_blind_v2.py` passes explicit `WINNER_CFG` with runtime assertions.

| Artifact | Path (relative to `R71-Branch-G/branch/`) | Bytes | SHA-256 | Role |
|---|---|---:|---|---|
| **Frozen `B1`** | `studies/G01_S3_unified_tracker/g01_s3_observer.py` | 164,289 | `8a042700062e63e61b81de1c33f5fee3c8f14609796986022ca2a3090b27ca7f` | Arm 1 baseline (`G01` Champion) |
| **Frozen `S1b`** | `studies/G02_S1_residual_tracker/g02_s1_observer.py` | 98,512 | `c659c0b31f95dfbdd73197608c89e1ce8c74751e3d198c6ed66f1ea29a818ef8` | Arm 2 tracker (`G02-S1` archived) |
| **Frozen `S2b`** | `studies/G02_S2_track_clustering/g02_s2_clusterer.py` | 85,727 | `cc7f49fa3fec2413f7a4f7d9441a27dfae39094cc8760acf9e7b87e4704a36e2` | Track clusterer (`D15` + diag `ild_blend`) |
| **Frozen `S3a` (`C1_v2`)** | `studies/G02_S3_dense_representation/g02_s3_observer.py` | 117,932 | `4fcab7545441a027c4c1fe25bbce364f97dbc33a515700f8aa0ba67b72976fe7` | Arm 3 frame solver (`DEFAULT_CFG`: `use_c1=True, use_c3=False`) |
| **Frozen `S3b`** | `studies/G02_S3_dense_representation/g02_s3b_observer.py` | 132,479 | `552908cc91104a32f114c5589dd20e6e2c4f1d2fe6a16c9c34e023c054ef8d16` | Arm 3 unified tracker (`26/26` selftest PASS) |
| **Shared matcher** | `benchmarks/G02/eval_g02_dev.py` | 20,594 | `2f5c1a830ce4c774b8afe01a271c7da0e728f893a92b8601b000fd02d2327285` | `match_mirex_events` & oracle cluster convention |
| **Shared track scorer** | `studies/G02_S2_track_clustering/eval_g02_s2.py` | 27,590 | `132b26a0abb3a42a92750c86270cd8f864fb85e9f204b623cba393d5f810cdb8` | `score_track_detailed(..., tol_s=0.060)` |
| **G02 Contract** | `benchmarks/G02/G02_CONTRACT.md` | 20,061 | `76fad43ad196d0bf6064972b6459c3643054239f813f10e21bebc5d0cf7922aa` | Phase 0 contract & stretch targets |
| **Tier A seal receipt** | `benchmarks/G02/tier_a_g02_blind_seal_receipt.json` | 880 | `bd260e0814ee4dce4793196c2b07682575705e5256f0389babfa3331fc2dcfd4` | Public receipt (`blind_v2_queries_opened: 0`, untouched) |
| **Tier B seal receipt** | `benchmarks/G02/tier_b_g02_blind_seal_receipt.json` | 3,271 | `ba0ea1ade7da6ddc60e3d9fa1cc825d1ff221d221542a3ba7c664a982a024299` | Public receipt (`blind_v2_queries_opened: 0`, untouched) |
| **Sealed Tier A manifest** | `@custodian` CLI `--tier-a-dir/manifest.json` | — | `de77c44608cd1b117b0a55f9363d3c59663fc56f262bcb80dcab10ffa273d37d` | `36` excerpts (`M1:8, M2:6, M3:6, M4:4, M4_DIAG:2, M5:4, R0:6`) |
| **Sealed Tier B manifest** | `@custodian` CLI `--tier-b-dir/manifest.json` | — | `75d34620d25b30f153565fcda09f2be0f6595cef3ba45c476dc33d8bf34ae468` | `8` mixes (`g2b_01..08`, `1,243` GT, `18` hashed files) |

*(Prior standing `#327` `dev` closure references: `G02_S3B_REPORT.md` `0dd2d6269189a170280063a6b7310bf63f520a13161acd837a0583cc71cedbab` [`19,674 B`], `dev_run_s3b_chained/g02_s3b_eval_results.json` `021d63e8c659f75da3d495a528b25883d2338f0b80a5c7749b39b3567f9dc943` [`311,499 B`], `LEARNINGS.md` `9916a5dba7b159f79377b1a5fdb654ecadfafd86dbfff1e097dba6696b348d36` [`72,945 B`], `RESEARCH_SNAPSHOT.md` `a3f509bafdb8fd6ee2b70b1407c95a2dbb7a90db32931de9c71166835490c36b` [`23,829 B`]. `eval_g02_blind_v2.py` and this document's own SHA-256 are recorded and certified by Entry 052 and verified `PRE == POST` at runtime.)*

### Exact `WINNER_CFG` (Explicitly Passed, Never `DEFAULT_S3B_CFG`)

```python
WINNER_CFG = S3bConfig(
    use_s3a_c1=True,       # Frozen Entry 049 C1_v2 (4fcab754...)
    use_s3b1_anchor=True,  # 10 ms stereo short+mid s50 onset anchor + immutable admit_f
    use_s3b2_lockout=False,# RETIRED (Entry 051, exact +0.0000 on dev)
    use_fp1_trem_oct=True, # Skip is_am parent in _check_octave_stagger
    use_fp2_am_hall=True,  # All-bnds peak init, am_b expansion skip, dir_ratio in L1236
    use_fp3_wallach=True,  # Triangle-inequality amplitude Wallach, cd_k < 0.20, no overwrite
    use_fp4_order=True,    # Step 7a -> Step 5B -> Step 7b solved entering_all + cd_hi >= 0.28
    use_fp5_bass_rel=True, # k <= 42 P_fast release assist when not free_sh
    max_poly=8,
    f1_variant="D15",      # Frozen S2b (cc7f49fa...) event_cues_mode="dur_coon"
)
```

Mandatory runtime assertion (executed in both `main()` and every worker before inference):
```python
assert cfg is not None and (not cfg.use_s3b2_lockout) and cfg.f1_variant == "D15"
```

---

## 2. Locked Evaluation Arms & Calibration

### 2.1 Three Primary Arms + Zero-Cost Non-Selectable Diagnostics

| Arm ID | Description | Status | Headline? | Selectable? | Calibration (`48 kHz` / `44.1 kHz`) |
|---|---|---|---|---|---|
| **`arm1_b1`** | Frozen `B1` (`8a042700...`, `track_notes_s3b`, legacy `s3b` tracks) | **Primary Baseline 1** | Yes (comparator) | No | `b1.MultiResParsevalBankS3` + `b1.calibrate_s3_zero_shot` |
| `arm1_b1_k1` | Cached `arm1_b1` events with `track_id="track_1"` | `[DIAGNOSTIC-ONLY]` | No | **NO** | Same as `arm1_b1` |
| **`arm2_s1b_d15`** | Frozen `S1b` (`c659c0b3...`, `track_notes_g02s1`) + Frozen `S2b D15` (`cc7f49fa...`) | **Primary Baseline 2** | Yes (comparator) | No | `b1.MultiResParsevalBankS3` + `b1.calibrate_s3_zero_shot` (`S1b` FE) |
| `arm2_s1b_s3b` | Cached `arm2` `S1b` events with legacy `s3b` tracks | `[DIAGNOSTIC-ONLY]` | No | **NO** | Same as `arm2_s1b_d15` |
| `arm2_s1b_k1` | Cached `arm2` `S1b` events with `track_id="track_1"` | `[DIAGNOSTIC-ONLY]` | No | **NO** | Same as `arm2_s1b_d15` |
| **`arm3_s3b_d15`** | Frozen `S3b-3b` (`552908cc...`, `WINNER_CFG`) + `S3a C1_v2` (`4fcab754...`) + Frozen `S2b D15` (`cc7f49fa...`) | **SOLE HEADLINE CHAMPION** | **YES (SOLE)** | **YES (LOCKED)** | `s3a.MultiResParsevalBankS3` + `s3a.calibrate_g02s3_zero_shot` |
| `arm3_s3b_ild_blend` | Cached `arm3` `S3b-3b` events + `S2b ild_blend` | **`[DIAGNOSTIC-ONLY — NOT HEADLINE, NOT SELECTABLE]`** | **NO** | **BARRED** | Same as `arm3_s3b_d15` |
| `arm3_s3b_s3b` | Cached `arm3` `S3b-3b` events with legacy `s3b` tracks | **`[DIAGNOSTIC-ONLY — NOT HEADLINE, NOT SELECTABLE]`** | **NO** | **BARRED** | Same as `arm3_s3b_d15` |
| `arm3_s3b_k1` | Cached `arm3` `S3b-3b` events with `track_id="track_1"` | **`[DIAGNOSTIC-ONLY — NOT HEADLINE, NOT SELECTABLE]`** | **NO** | **BARRED** | Same as `arm3_s3b_d15` |

- **Hard Anti-Cherry-Picking Bar:** `arm3_s3b_ild_blend`, `arm3_s3b_s3b`, and `arm3_s3b_k1` exist strictly to preserve comparative evidence on the exact same cached `S3b-3b` events (`0` extra observer inference). They **cannot** substitute for `arm3_s3b_d15` in the headline verdict or be promoted post-hoc regardless of how they score on `blind_v2`.
- **Audio Scaling & Sample Rates:**
  - `Tier A blind_v2` (`36` excerpts): native `48,000 Hz` `<f8` stereo `.npy`, `scale = 1.0`, `cal48`.
  - `Tier B blind_v2` (`8` mixes): native `44,100 Hz` 32-bit float stereo `.wav` loaded as `float64`, `scale = FS_G02 = 8388608.0`, `cal441`.
- **`G01` Sync Shield (`A1..V11`):** Already certified (`dev_run_s3ab` `fa9dd891...`, `ctrl=1/18 + 0/2` on untouched `4fcab754...`, plus `S3b-3b` `A5 sync=0.9429 [0/4 ctrl FP], A5c=1.0000 [0/36 rest FP]` in `021d63e8...`). **Not** re-run here.

---

## 3. Scoring, Zero-Bank Secondary Policy & Sanitization

### 3.1 Primary Scoring (Sole Gating Headline — Canonical Written Raw-MIDI)
- **Event & Frame Metrics:** `M50_raw` (`±50 ms` onset), `M100_raw` (`±100 ms` onset), `Off50_raw` (`±50 ms` onset AND `max(50 ms, 0.20 * dur)` offset) via `eval_g02_dev.match_mirex_events`, `Fr100` (`100 ms` frame grid) via `b1._score_frame_grid_100ms`, and `density = n_pred / n_gt`.
- **Track Identity Metrics (Identical Scorer Across ALL Arms):** `eval_g02_s2.score_track_detailed(gt, ev, tol_s=0.060)` (`60 ms` matching `S2b` & Entry 051): `TrackF1`, `m_tol (M60)`, `ratio (TrackF1/M60)`, `id_switches`, `ARI`, `NMI`, `v_measure`, `purity`, `exact_k`, `mean_k_hat`, `mean_k_gt`, plus Phase B `oracle_k_collapses` (`forced_k = k_gt` on all `k_gt >= 2` and `len(ev) >= k_gt` items in `Tier B (8)` + `Tier A M3 (6)`).
- **`S3a` Oracle & Tracker Capture Ratio (Phase B):** Exact `eval_g02_dev.py` onset-cluster convention (`cluster_gap_s = 0.008` Tier A, `0.015` Tier B, `n_frames = len(c_pts)`, `t_span = (c_pts[-1] - c_pts[0]) / sr` if `len(c_pts) >= 2` else `0.0`) run for both frozen `B1` (`infer_frame_s3a`) and frozen `S3a C1_v2` (`infer_frame_g02s3a(..., cfg=DEFAULT_CFG)`). Reports `F1`, `AUROC`, `PR-AUC`, and `tracker_capture_ratio = M50_raw / F1_S3a_Oracle` (Arm 1 & Arm 2 vs `B1` oracle; Arm 3 vs `C1_v2` oracle, plus `B1` oracle for reference).

### 3.2 Locked Secondary Policy: Strict Zero-`general_separator_bank` (Choice (a))
- Per `tier_b_g02_blind_seal_receipt.json` (`ba0ea1ad...`), `Tier B blind_v2` hashes `18` files (`8` mixes + `8` meta + `manifest.json` + physics receipt — **no isolated patch stems**).
- Per Entry 051 `#369` / `#370 §3.2`, this lock explicitly selects **strict zero-bank post-inference**: `general_separator_bank` remains blocked in `sys.addaudithook` across **both Phase A and Phase B** (`0` reads ever; `audit_g02_dev_patch_octaves.py` is **NOT** run on Bucket-1 stems).
- **Optional Non-Gating Interpretive Secondary Metric (`Tier B`):** Octave-folded `M50_oct` and `M100_oct` (strict 1-to-1 greedy pitch-class `pitch_midi % 12` matching within `50 ms` / `100 ms`), plus `oct_gap_50 = M50_oct - M50_raw`. Labeled `[SECONDARY — NON-GATING]`; exists strictly to help diagnose octave-transposed/octave-doubled commercial VST patches without ever opening Bucket-1 stems.

### 3.3 Tier A (`36`) & Tier B (`8`) Slice Breakdowns & Sanitization
- **`Tier B blind_v2` (`8` mixes, `1,243` GT):**
  - `all_8` (`g2b_01..g2b_08`, `1,243` GT) — **sole gating headline slice**.
  - `crisp_7` (`is_crisp_release == True`; excludes sole `false/false` `g2b_02`, `1,183` GT).
  - `core_6` (`g2b_01..g2b_06`, matching the 6 `dev` archetype slots).
  - `extra_2` (`g2b_07..g2b_08`, the 2 extra unseen archetypes).
  - Paired mix-level `W/T/L` counts (out of `8`) and exact one-sided binomial `p`-values (`Arm 3` vs `Arm 1`, `Arm 3` vs `Arm 2`).
- **`Tier A blind_v2` (`36` excerpts):**
  - Separate non-gating `M4_DIAG` (`M4_05/06`) from gating `M4` (`M4_01..04`); `gating_mean_m50` averages the `6` gating tiers `{M1, M2, M3, M4, M5, R0}`.
  - Separate `M1_non_ctrl` (`M1_01..07`) from `M1_08_ctrl_2trk_mod_bed_only`.
  - **`M1` control FP decomposition:** For every unmatched `M50` FP event in `is_control` `M1` excerpts, classify into `wrong_pitch_fp` (pitch absent from GT), `fragmentation_fp` (pitch in GT and overlapping `[g.onset_s - 0.050, g.offset_s + 0.250]`), or `same_pitch_out_of_window_fp`.
  - Log `M2_04_ctrl` (`quiet_note_max_end_s`, `premature_chop`), `M2` & `R0_03/04` rest FPs, `R0_05` IMD trap, `R0_06` clack/tremolo counts & `M50/Off50`, `M5_01..04` individually, `M3_01..06` individually (including `M3_05` linked-stack `k_hat` and `M3_02` center-pan timbre), and exact `R0_01 == R0_02` scale invariance.
- **Zero-Leak Public JSON Sanitization:** Every `Tier B` row is keyed **exclusively** by sanitized `arrangement_id` (`g2b_01..g2b_08`, matching `^g2b_\d{2}$`). **Zero** `slug`, `patch_id`, `patch_name`, `engine`, `role`, `audio_relpath`, `audio_sha256`, `midi_sha256`, `phrase_a/b_sha256`, or local filesystem paths inside private directories may appear in any public output JSON (`blind_v2_predictions.json`, `pre_grade_seal.json`, `g02_blind_v2_results.json`, `recount_receipt.json`). Enforced by an automated `zero_leak_scan` (checking both forbidden strings and every literal `patch_id`, `patch_name`, full `slug`, and audio/MIDI hash from `Tier B manifest.json`).

---

## 4. Two-Phase Hermetic Custody Protocol (`pre_grade_seal.json`)

1. **No Hardcoded Private Paths:** `eval_g02_blind_v2.py` accepts `--tier-a-dir` and `--tier-b-dir` strictly as required CLI arguments (never embedding private directory names in code).
2. **Phase A (Inference ONLY — `targets_opened: false`):**
   - `main()` verifies `sha_pre` (all locked scripts, receipts, and both sealed `manifest.json` SHAs), reads ONLY sanitized audio paths (`excerpt_id` / `arrangement_id`, `sr`, `scale`, `audio_abs`) — stripping all `notes`, `tracks`, `rest_windows_s`, `patch_*`, and never opening `arrangement_meta.json`.
   - Each of the `8` spawned worker processes installs a `sys.addaudithook` blocking `general_separator_bank`, `external_eval`, `build_external_eval`, `pairing.json`, `composition.json`, `waves.npz`, `ab-lab`, `immutable_export`, `render_handoff`, `run_song_pipeline`, `arrangement_meta.json`, `manifest.json`, `physics_receipt`, and `seal_receipt`.
   - Workers execute `Arm 1 (B1)`, `Arm 2 (S1b + S2b D15 + cached s3b)`, and `Arm 3 (S3b-3b + S2b D15 + cached ild_blend/s3b)` with `0` `k_gt` and `0` GT notes.
   - `main()` writes `blind_v2_predictions.json` (sanitized) and immediately writes `pre_grade_seal.json` (`targets_opened: false`, `predictions_sha256`, `predictions_bytes`, `sha_pre`, `winner_cfg`, `utc_timestamp`).
3. **Phase B (Grading, Oracle & Clean-Room Recount):**
   - `main()` re-hashes `blind_v2_predictions.json` and asserts exact equality with `pre_grade_seal.json["predictions_sha256"]`.
   - Loads GT notes (`Tier A manifest.json`, `Tier B arrangement_meta.json`), runs `S3a Oracle` (`B1` & `C1_v2`) and `oracle_k` (`forced_k = k_gt`) via workers, computes all primary and secondary metrics, verifies `sha_post == sha_pre`, runs `zero_leak_scan` and `_check_nonfinite`, and writes `g02_blind_v2_results.json` and `recount_receipt.json` (`status: "VERIFIED"`, `blind_v2_queries_opened: 1`).
   - Both original public seal receipts (`bd260e08...`, `ba0ea1ad...`) remain **100% untouched** (`PRE == POST`); permanent retirement is recorded in `recount_receipt.json` and `blind_v2_retirement_receipt.json` (matching Entry 039 `G01` convention).

---

## 5. Pre-Registered `dev` Reference & `blind_v2` `PASS / PARTIAL / FAIL` Decision Rules

### 5.1 Exposed `G02 dev` Reference Anchor (`6` Tier B, `924` GT; `36` Tier A)

| Metric (Canonical Raw-MIDI) | Arm 1 (`B1`) | Arm 2 (`S1b + S2b D15`) | Arm 3 (`S3b-3b + S2b D15`) | `Δ(Arm3 − Arm1)` | `Δ(Arm3 − Arm2)` |
|---|---:|---:|---:|---:|---:|
| `Tier B M50_raw` | 0.2691 | 0.2798 | **0.2963** | +0.0272 | +0.0165 |
| `Tier B M100_raw` | 0.2996 | 0.3280 | **0.3319** | +0.0323 | +0.0039 |
| `Tier B Off50_raw` | 0.1397 | 0.1389 | **0.1555** | +0.0158 | +0.0166 |
| `Tier B Off50_crisp` | 0.1416 | 0.1308 | **0.1548** | +0.0132 | +0.0240 |
| `Tier B Fr100` | 0.3294 | **0.4043** | 0.3976 | +0.0682 | -0.0067 |
| `Tier B TrackF1 @ 0.060` | 0.1302 | 0.2594 | **0.2839** | +0.1537 | +0.0245 |
| `Tier B ID switches` | 126 | 51 | **29** | -97 | -22 |
| `Tier B S3a Oracle F1` | 0.4503 | 0.4503 | 0.4510 (`C1_v2`) | +0.0007 | +0.0007 |
| `Tier A gating_mean_m50` (`6` tiers) | 0.7302 | 0.7435 | **0.8009** | +0.0707 | +0.0574 |
| `Tier A M5` | 0.9500 | 0.9000 | **1.0000** | +0.0500 | +0.1000 |
| `Tier A R0 rest_fp` | 2/42 | 2/42 | **0/42** | -2 | -2 |
| `Tier B density [min, max]` | — | — | `[0.599, 1.129]` | — | — |

### 5.2 Hard Safety & Custody Invariants (`S1..S5` — ANY Failure -> `FAIL`)

- **`S1` (Custody & Integrity):** `sha_pre_eq_post == True` on all tracked files, `manifest_sha256` match on both sealed splits, `pre_grade_seal` SHA match, `nonfinite_count == 0`, `zero_leak_hits == 0`.
- **`S2` (Scale Invariance `R0_01 == R0_02`):** Exact event identity for Arm 3 (`n_05x == n_20x`, identical pitches, `max_dt_on < 1e-12`, `max_dt_off < 1e-12`), `S3a C1_v2` oracle `max_abs_diff < 1e-12` (with exact `bit_exact: bool(diff == 0.0)` and frozen `B1` oracle `max_abs_diff` also logged for reference — `C1_v2 = 0.0`, `B1 = 5.55e-17` 1-ULP on `dev` smoke), and `Arm 3 D15` `R0_01/02` track-partition `ARI == 1.0`.
- **`S3` (Clustering Event Invariance):** `f1_max_inv_delta == 0.0` across all items and all `S2b` runs (Arms 2 & 3).
- **`S4` (Zero Oracle-`K` Collapse):** `oracle_k_collapses == 0` (with `checked > 0`, counting collapses only when `m_nodes >= k_gt and k_hat < k_gt` per Entry 046) for `Arm 3 D15` across all `k_gt >= 2` and `len(ev) >= k_gt` items in `Tier B (8)` + `Tier A M3 (6)`.
- **`S5` (Rest Safety & Density):** `Tier A R0 rest_fp <= 2`, `Tier A M2 rest_fp <= 2`, and `Tier B` per-mix `density ∈ [0.45, 1.45]` for all `8` mixes on Arm 3.

### 5.3 Generalization Checks (`G1..G6` — Sole Headline Arm: `arm3_s3b_d15`)

- **`G1` (`Tier B all_8 M50_raw` vs `B1`):** `Arm3 - Arm1 >= +0.0150`
- **`G2` (`Tier B all_8 M50_raw` vs `S1b`):** `Arm3 - Arm2 >= +0.0050`
- **`G3` (`Tier B all_8 Off50_raw`):** `Arm3 - Arm1 >= 0.0000` **AND** `Arm3 - Arm2 >= -0.0050`
- **`G4` (`Tier B all_8 Fr100`):** `Arm3 - Arm1 >= +0.0300` **AND** `Arm3 - Arm2 >= -0.0150`
- **`G5` (`Tier B all_8 TrackF1 @ 0.060`):** `Arm3 - Arm1 >= +0.1000` **AND** `Arm3 - Arm2 >= 0.0000`
- **`G6` (`Tier A` gating & `M5`):** `Arm3 gating_mean_m50 >= Arm1 + 0.0200` **AND** `Arm3 M5 >= 0.8500`

### 5.4 Verdict Decision Function & Scope Distinction

- **`PASS`:** All `S1..S5` hold **AND** all `6/6` `G1..G6` hold.
- **`PARTIAL`:** All `S1..S5` hold, fewer than `6/6` `G1..G6` hold, **AND** `Arm3` strictly beats `B1` on core end-to-end generalization: `Arm3 - Arm1 M50_raw > 0.0`, `Arm3 - Arm1 Fr100 >= +0.0150`, and `Arm3 - Arm1 TrackF1 >= +0.0800`.
- **`FAIL`:** Any `S1..S5` fails, **OR** `Arm3` fails the `PARTIAL` criteria above.
- **Explicit Stretch-Target Separation:** `PASS` strictly certifies **staged `G02` unseen-generalization victory over `B1` and `S1b + S2b D15`** under zero-shot, zero-bank conditions. It does **NOT** claim satisfaction of Phase 0 `G02_CONTRACT.md §5` absolute stretch targets (`M1 >= 0.75`, `M2 Off50 >= 0.55`, `Tier B M50 >= B1 + 0.10`, `Tier B Off50 >= B1 + 0.15`), which are computed and printed in a separate `contract_s5_stretch_scorecard` block inside `g02_blind_v2_results.json`.
