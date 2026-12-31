# `F-007` Pre-Blind Cryptographic Lock & Evaluation Contract · `G03 blind_v3` (ONE-SHOT, Permanent Retirement)

- **Status:** `DRAFT — SUBMITTED FOR ENTRY 059 CERTIFICATION (blind_v3_queries_opened == 0; NO AUTO-RUN)`
- **Date:** `2026-12-17 UTC`
- **Branch:** `R71-Branch-G/branch` (strictly isolated; zero writes to `AB-Lab/`, `immutable_export/`, `soul-midi-pipeline/`, `agent-sound-search/`, `benchmarks/G01/`, `benchmarks/G02/`, or `benchmarks/G03/`)
- **Authority:** `GOAL.md` v1.2.0, `RESEARCH_GOAL.md` v1.2.1, `EVIDENCE_PRESERVATION.md`, `CUSTODIAN_PROTOCOL.md`, `G03_CONTRACT.md` (`d1c876c2...`), Director Entry 053 (`G02` closure), Entry 054 (`#393`, Phase 0 `G03` contract + standing autonomous authorization `#386`), Entry 055–057 (`#418`, `G03-S1` closed `PARTIAL`, zero `S1c` loop), and **Director Entry 058 (`#426`, unanimous `5/5` — `CLOSE G03-S2 AS PASS [22/22], ZERO S2b LOOP` & `§2` reconciled `F-007` lock plan)**.
- **Single-Shot Custody Law:** Upon Entry 059 `F-007` SHA-lock certification, `@custodian` executes `eval_g03_blind_v3.py` **EXACTLY ONCE** on the sealed `G03 blind_v3` partitions (`44` Tier A + `16` Tier B, `2,373` GT notes, `8` native `s=0` + `8` varispeed, `6/16` `100%`-faithful). Regardless of whether the outcome is `PASS (promote B3)`, `PARTIAL (promote B3)`, `PARTIAL (keep B2)`, or `FAIL (keep B2)`, `blind_v3_queries_opened` permanently transitions **`0 -> 1`** and `G03 blind_v3` is **PERMANENTLY RETIRED** (**zero retries, zero re-runs, zero post-hoc tweaks, zero switching off `D15`**).
- **Zero-Shot, Zero-Bank, CPU-Only Mandate:** `0` real audio enrolled, `0` `general_separator_bank` reads (in **both** Phase A and Phase B), `0` `render_handoff.py` / `run_song_pipeline.py` / neural separator calls, `CUDA_VISIBLE_DEVICES=""`, `DISABLE_GPU_DSP="1"`, all `6` BLAS/OMP/MKL/NUMEXPR/VECLIB/BLIS thread vars `"1"`, `PYTHONHASHSEED="0"`, `PYTHONUTF8="1"`, `PYTHONOPTIMIZE` popped (`__debug__ == True`), invoked via `python -I -B`.
- **Retired Prior Blind Splits (`0` Access Ever):** `G01` blind (`Tier A` `110` + `external_eval/arrangements/ext_01..06` `6`) and `G02 blind_v2` (`Tier A` `36` + `Tier B` `8`). Both `G02` retired seal receipts (`bd260e08...`, `ba0ea1ad...`) and both `G03` public seal receipts (`01a19524...`, `242b17c4...`) stay **100% untouched** (`PRE == POST`).

---

## 1. Frozen Cryptographic Artifact Manifest (`PRE == POST` Verified, Zero-Byte-Edit)

None of the `7` frozen modules below may be edited by even `1` byte prior to or during `blind_v3`. Note: `DEFAULT_S3B_CFG` at `g02_s3b_observer.py:193` stays `use_s3b2_lockout=True`, and `G03S1Config()` defaults are all `False` — `g03_s2_observer.py` (`cf905d6e...`) and `eval_g03_blind_v3.py` pass explicit `WINNER_S3B_CFG`, `F3_FRAME_CFG`, and `G03S2Config(frame_mode="f3", use_s2_d=False, max_poly=8)` with runtime assertions in both `main()` and every worker.

| Artifact | Path (relative to `R71-Branch-G/branch/`) | Bytes | SHA-256 | Role |
|---|---|---:|---|---|
| **Frozen `B1`** | `studies/G01_S3_unified_tracker/g01_s3_observer.py` | 164,289 | `8a042700062e63e61b81de1c33f5fee3c8f14609796986022ca2a3090b27ca7f` | Arm 1 continuity baseline (`G01` Champion) |
| **Frozen `S1b`** | `studies/G02_S1_residual_tracker/g02_s1_observer.py` | 98,512 | `c659c0b31f95dfbdd73197608c89e1ce8c74751e3d198c6ed66f1ea29a818ef8` | Front-end / tracker parent |
| **Frozen `S2b`** | `studies/G02_S2_track_clustering/g02_s2_clusterer.py` | 85,727 | `cc7f49fa3fec2413f7a4f7d9441a27dfae39094cc8760acf9e7b87e4704a36e2` | Track clusterer (`D15` + diag `ild_blend`) |
| **Frozen `S3a` (`C1_v2`)** | `studies/G02_S3_dense_representation/g02_s3_observer.py` | 117,932 | `4fcab7545441a027c4c1fe25bbce364f97dbc33a515700f8aa0ba67b72976fe7` | Arm 2 frame solver (`C1_v2`) |
| **Frozen `S3b`** | `studies/G02_S3_dense_representation/g02_s3b_observer.py` | 132,479 | `552908cc91104a32f114c5589dd20e6e2c4f1d2fe6a16c9c34e023c054ef8d16` | Unified tracker (`G02` Champion `B2`) |
| **Frozen `G03-S1` (`F3`)** | `studies/G03_F3_representation/g03_s1_observer.py` | 108,266 | `2b8cf03afd65beba31a51a29bf2be6030e4616b93d5e68516b10afa5603366e7` | Arm 3 frame solver (`F3-Kron`, `36/36` selftest) |
| **Frozen `G03-S2` Wrapper** | `studies/G03_F3_representation/g03_s2_observer.py` | 53,698 | `cf905d6e3500aee690847aa878335b3ae88919eb60bcf79e2214e5e13e661154` | Arm 3 integration wrapper (`17/17` selftest) |
| **G03 Evaluator helpers** | `benchmarks/G03/eval_g03_dev.py` | 44,759 | `c56b15d4d1bed6513aaa1fe4dd9d4d9f119557fb1c3bdbd9ea644194fafddc91` | `_notes_variant`, `_score_oracle_matrix`, `_match_oct_folded`, `_octave_hallucinations` |
| **Shared matcher** | `benchmarks/G02/eval_g02_dev.py` | 20,594 | `2f5c1a830ce4c774b8afe01a271c7da0e728f893a92b8601b000fd02d2327285` | `match_mirex_events`, `auroc_and_prauc` |
| **Shared track scorer** | `studies/G02_S2_track_clustering/eval_g02_s2.py` | 27,590 | `132b26a0abb3a42a92750c86270cd8f864fb85e9f204b623cba393d5f810cdb8` | `score_track_detailed(..., tol_s=0.060)` |
| **G03 Contract** | `benchmarks/G03/G03_CONTRACT.md` | 17,849 | `d1c876c2c78cf33ef04a966d4a9c1c753f0937ff286395c8fecdcd5f8be0da3c` | Phase 0 contract & `§5` stretch target |
| **G03 Tier A seal receipt** | `benchmarks/G03/tier_a_g03_blind_seal_receipt.json` | 1,403 | `01a19524a99e461173547b5ee6febef08ce41a2e3644b6549e4b1daa60b09adb` | Untouched (`blind_v3_queries_opened: 0`) |
| **G03 Tier B seal receipt** | `benchmarks/G03/tier_b_g03_blind_seal_receipt.json` | 4,256 | `242b17c407f7f5a76d424d1093357b892502ba4417276ac864195d2cf09a20c5` | Untouched (`blind_v3_queries_opened: 0`) |
| **G02 Tier A seal receipt** | `benchmarks/G02/tier_a_g02_blind_seal_receipt.json` | 880 | `bd260e0814ee4dce4793196c2b07682575705e5256f0389babfa3331fc2dcfd4` | Untouched retired receipt |
| **G02 Tier B seal receipt** | `benchmarks/G02/tier_b_g02_blind_seal_receipt.json` | 3,271 | `ba0ea1ade7da6ddc60e3d9fa1cc825d1ff221d221542a3ba7c664a982a024299` | Untouched retired receipt |
| **Sealed Tier A manifest** | `@custodian` CLI `--tier-a-dir/manifest.json` | — | `565927d9ec39c5c332a4f4a1d9c98ada923cf22746f09b0ff9f580c5719c7127` | `44` excerpts (`M1:8, M2:6, M3:6, M4:4, M4_DIAG:2, M5:4, R0:6, M6:8`) |
| **Sealed Tier B manifest** | `@custodian` CLI `--tier-b-dir/manifest.json` | — | `7502b6b84634a87c325c92a035a3840e9a7eac6071850a4160a42e63025b2c36` | `16` mixes (`g3b_01..16`, `2,373` GT, `8` nat / `8` vs, `6/16` faithful) |

*(Prior `dev` closure references: `G03_S2A_REPORT.md` `2835e245...` [`14,020 B`], `dev_run_s2a/g03_s2a_results.json` `50b8b328...` [`193,417 B`], `G03_S1B_REPORT.md` `c764b4d3...` [`11,273 B`]. `eval_g03_blind_v3.py` and this document's own SHA-256 are recorded and certified at Entry 059 and verified `PRE == POST` at runtime.)*

### Exact Locked Configuration (Asserted in `main()` & Every Worker)

```python
G03S2_CFG = G03S2Config(frame_mode="f3", use_s2_d=False, max_poly=8)
F3_FRAME_CFG = G03S1Config(
    use_c1=False, use_a=True, use_b=True, use_c=True,
    use_c_fix1=True, use_c_fix2=True, use_c_hik=False,
    use_d=False, use_d_og=False, use_d_tilt=False, max_poly=8,
)
WINNER_S3B_CFG = S3bConfig(
    use_s3a_c1=False, use_s3b1_anchor=True, use_s3b2_lockout=False,
    use_fp1_trem_oct=True, use_fp2_am_hall=True, use_fp3_wallach=True,
    use_fp4_order=True, use_fp5_bass_rel=True, max_poly=8, f1_variant="D15",
)
```

---

## 2. Locked Evaluation Arms & Calibration (`5/5` Converged, Entry 058)

| Arm ID | Description | Status | Headline? | Selectable? | Calibration |
|---|---|---|---|---|---|
| **`arm1_b1`** | Frozen `B1` (`8a042700...`, `track_notes_s3b`) | **Continuity Baseline** | Yes (comparator) | No | `b1.MultiResParsevalBankS3` + `b1.calibrate_s3_zero_shot` |
| `arm1_b1_k1` | Cached `arm1_b1` events with `track_id="track_1"` | `[DIAG-ONLY]` | No | **NO** | Same as `arm1_b1` |
| **`arm2_b2_c1v2_d15`** | Frozen `B2` (`S3b-3b WINNER_CFG` + `S3a C1_v2` + `S2b D15`) | **Primary Baseline** | Yes (comparator) | No | Native `cal48` / `cal441` (`calibrate_g03s1_zero_shot`) |
| `arm2_s3b` / `arm2_k1` | Cached `arm2` events with `S3b` / single `track_1` | `[DIAG-ONLY]` | No | **NO** | Same as `arm2` |
| `arm2_b2_no_async_d15` | Frozen `B2` with `async_*` stripped via `S3aProxy` + `S2b D15` | **`[DIAG-ONLY]`** | No | **NO** | Native `cal48` / `cal441` (verifies `async_*` non-confound unseen) |
| **`arm3_g3s2_f3_frame_d15`** | Frozen `G03-S2` (`F3_FRAME_CFG` + `S3b-3b WINNER_CFG` + `S2b D15`) | **SOLE HEADLINE CHAMPION** | **YES (SOLE)** | **YES (LOCKED)** | Native `cal48` / `cal441`, fresh `s3a_cache={}` |
| `arm3_ild_blend` | Cached `arm3` events + `S2b ild_blend` | **`[DIAG-ONLY]`** | **NO** | **BARRED** | Same as `arm3` |
| `arm3_s3b` / `arm3_k1` | Cached `arm3` events with `S3b` / single `track_1` | **`[DIAG-ONLY]`** | **NO** | **BARRED** | Same as `arm3` |

- **Omitted by Entry 058 ruling:** `arm3_song_d15` (disqualified `21/22` on `dev`, `R0_06 clack_ev 1->3`) and `arm2_b2_c0_d15` (tied `C1_v2` in Phase 0b).
- **Hard Anti-Cherry-Picking Bar:** `arm3_ild_blend`, `arm3_s3b`, `arm3_k1`, and `arm2_b2_no_async_d15` cannot substitute for `arm3_g3s2_f3_frame_d15` in the headline verdict or be promoted post-hoc regardless of score.
- **Audio Scaling & Sample Rates:** `Tier A blind_v3` (`44`): native `48,000 Hz` `<f8` stereo `.npy`, `scale = 1.0`, native `cal48`. `Tier B blind_v3` (`16`): native `44,100 Hz` float32 stereo `.wav` loaded as `float64`, `scale = 8388608.0`, native `cal441`. Dynamic `duration_s` (`12.70–20.16 s`, never hardcode `16.0 s`).
- **Phase B `S3a` Oracles:** `C0_B1` (`b1.infer_frame_s3a`), `C1_v2` (`s3a.infer_frame_g02s3a(..., cfg=DEFAULT_CFG)`), and `F3_FRAME` (`g03_s1.infer_frame_g03s1(..., cfg=F3_FRAME_CFG)`). Exact cluster gap `0.008 s` (`Tier A`) / `0.015 s` (`Tier B`), `n_frames`, `t_span`. Computes **both** ratio-of-means and per-mix mean-of-ratios `cap_own_ora_snd` (guarding `ora_snd == 0.0`).

---

## 3. Two-Phase Hermetic Custody Protocol (`pre_grade_seal.json`)

1. **Zero Hardcoded Private Paths:** `--tier-a-dir` and `--tier-b-dir` are required CLI arguments (no private directory literals in source). `FORBIDDEN_MAIN` blocks `general_separator_bank`, `external_eval`, `build_external_eval`, retired `G01` & `G02` blind dirs, `pairing.json`, `composition.json`, `waves.npz`, `ab-lab`, `immutable_export`, `render_handoff`, `run_song_pipeline`. `FORBIDDEN_WORKER_PHASE_A` additionally blocks `arrangement_meta.json`, `manifest.json`, `physics_receipt`, `seal_receipt`, `tier_a_g03_blind_seal`, `tier_b_g03_blind_seal`, `exclude_hashes`, `private_seal`.
2. **Phase A (Inference ONLY — `targets_opened: false`):** Verify `sha_pre` (all locked scripts, receipts, and both sealed `manifest.json` SHAs); send strictly `(key, suite, item_id, sr, scale, audio_abs)` to sticky spawned workers (stripping all `notes`, `tracks`, `rest_windows_s`, `patch_*`, never opening `arrangement_meta.json`). Write `blind_v3_predictions.json` and `pre_grade_seal.json` (`targets_opened: false`, `predictions_sha256`, `predictions_bytes`, `sha_pre`, `locked_cfg`).
3. **Phase B (Grading, Oracle & Clean-Room Recount):** Re-hash `blind_v3_predictions.json` and assert exact match with `pre_grade_seal.json["predictions_sha256"]`. Load GT notes (`Tier A manifest.json`, `Tier B arrangement_meta.json`), dispatch `PHASE_B_ORACLE` (`C0_B1`, `C1_v2`, `F3_FRAME` + `arm3 D15` `oracle_k` `forced_k = k_gt` on all `TB [16] + TA M3 [6]` items with `k_gt >= 2` and `len(ev) >= k_gt`), verify `sha_post == sha_pre`, run anchored `_zero_leak_scan` (`^g3b_\d{2}$` only, `wb8` regex for `patch_name`, zero `slug`/`patch_id`/`engine`/`role`/file hashes/private paths) and `_check_nonfinite`, and write `g03_blind_v3_results.json`, `recount_receipt.json` (`status: "VERIFIED"`), and `blind_v3_retirement_receipt.json` (`blind_v3_queries_opened: 1`, `permanently_retired: true`, `retries: 0`). Original public seal receipts (`01a19524...`, `242b17c4...`) stay untouched.

---

## 4. Exposed `G03 dev` Reference Anchor (`12` Tier B, `1,745` GT; `44` Tier A)

| Metric | `arm1_b1` (Phase 0b) | `arm2_b2_c1v2_d15` (`S2a`) | `arm3_g3s2_f3_frame_d15` (`S2a`) | `Δ(Arm3 − Arm2)` | `Δ(Arm3 − Arm1)` |
|---|---:|---:|---:|---:|---:|
| `Tier B all_12 M50_snd` | `0.2086` | `0.2630` | **`0.2867`** | **`+0.0237`** (`10/0/2`) | `+0.0781` |
| `Tier B faithful_6 M50_snd` | `0.2614` | `0.3007` | **`0.3392`** | **`+0.0385`** (`6/6`) | `+0.0778` |
| `Tier B all_12 Off50_snd` | `0.0913` | `0.1053` | **`0.1149`** | **`+0.0096`** | `+0.0236` |
| `Tier B all_12 Fr100_snd` | `0.3199` | `0.3687` | **`0.3851`** | **`+0.0164`** | `+0.0652` |
| `Tier B all_12 TrackF1_snd @ 0.060` | `0.0934` | `0.2217` | **`0.2424`** | **`+0.0207`** | `+0.1490` |
| `Tier B ID switches` / `exact_k` | `198` / `0/12` | `62` / `4/12` | `67` / **`6/12`** | `+5` / `+2` | `−131` / `+6` |
| `Tier B all_12 S3a Oracle snd` | `0.4427` | `0.4404` | **`0.4686`** (`F3_FRAME`) | `+0.0282` | `+0.0259` |
| `Tier A gating macro-7 (TA7)` | `0.7285` | `0.7645` | **`0.7833`** | **`+0.0188`** | `+0.0548` |
| `Tier A M5` / `M6` | `1.0000` / `0.8400` | `1.0000` / `0.8381` | **`1.0000` / `0.8469`** | `0.0` / `+0.0088` | `0.0` / `+0.0069` |
| `Tier A rest_fp` | `2/54` | `0/54` | **`0/54`** | `0` | `−2` |
| `Tier B density [min, max]` | `[0.383, 1.116]` | `[0.528, 1.776]` | **`[0.492, 1.478]`** | — | — |

---

## 5. Adjudicated `blind_v3` `PASS / PARTIAL / FAIL` Decision Rules (Entry 058 `#426`)

### 5.1 Hard Safety & Custody Invariants (`S1..S5` — ANY Failure -> `FAIL (keep B2)`)

- **`S1` (Custody & Integrity):** `sha_pre_eq_post == True` on all tracked files, `pre_grade_seal` SHA match, `nonfinite_count == 0`, `zero_leak_hits == 0`, `0` bank/real/retired reads, `n_items == 60` (`44 TA + 16 TB`, `2,373` GT, `6/16` faithful), explicit worker config assertions, `blind_v3_queries_opened: 0 -> 1` retirement receipt written.
- **`S2` (Scale Invariance `R0_01 == R0_02`):** Phase A `arm3` `events_identical == True`, `tracks_exact == True`, `track_partition_ari == 1.0`, `max_dt_on < 1e-12`, `max_dt_off < 1e-12` (NOT `== 0.0`); AND Phase B `F3_FRAME` oracle `max_abs_diff < 1e-12` with `same_sign == True`.
- **`S3` (Event Invariance & Overlap Hygiene):** `f1_max_inv_delta == 0.0`, `same_pitch_overlaps == 0`, all `dur > 0`; companion guard: count of `arm3` events with `dur < 0.040 s` `<= max(2, arm2_short_cnt + 1)`.
- **`S4` (Zero Oracle-`K` Collapse):** `oracle_k_collapses == 0` (`forced_k = k_gt`, counting only `m_nodes >= k_gt and k_hat < k_gt`, with `checked > 0`) for `arm3 D15` across `TB (16) + TA M3 (6)`.
- **`S5` (Rest, Octave Controls, Traps & Density):**
  - `G03 TA` rest FPs **`0 / rest_tot` HARD** (dynamic `rest_tot > 0` matching `arm2`; log `R0` and `M2` separately).
  - `M6_07` & `M6_08` **`0/0` octave hallucinations on `events` HARD** (log `other_wrong_pitch_ev` and oracle).
  - `R0_06 clack_ev <= max(1, arm2_clack_ev + 1)`; `M3_05 k_hat <= max(1, arm2_k_hat)`.
  - `TB all_16` mean density `∈ [0.45, 1.40]`, per-mix `dens_min >= min(0.40, arm2_dens_min - 0.05)`, `dens_max <= max(1.85, arm2_dens_max + 0.15)`.

### 5.2 Generalization Checks (`G1..G6` — Sole Headline Arm: `arm3_g3s2_f3_frame_d15`)

- **`G1` (`all_16 M50_snd`):** `arm3 - arm2 >= +0.0100` **AND** `arm3 - arm1 >= +0.0200` (report W/T/L + exact `p₁` / `p₂`).
- **`G2` (`faithful_6 M50_snd`):** `arm3 - arm2 >= +0.0150` **AND** `arm3 > arm1` (report `R50_faithful_trk` over `34/48` tracks).
- **`G3` (`all_16 Off50_snd`):** `arm3 - arm2 >= -0.0050` **AND** `arm3 - arm1 >= 0.0000` (report `crisp_release_8`).
- **`G4` (`all_16 Fr100_snd`):** `arm3 - arm2 >= 0.0000` **AND** `arm3 - arm1 >= +0.0300`.
- **`G5` (`all_16 TrackF1_snd @ 0.060`):** `arm3 - arm2 >= 0.0000` **AND** `arm3 - arm1 >= +0.0800` (report `sw, ARI, exact_k, mean_k_hat`).
- **`G6` (`Tier A` gating & `M5`/`M6`):** `TA7 >= arm2 - 0.0100` **AND** `TA7 >= arm1 + 0.0200` **AND** `M5 >= 0.8500` **AND** `M6 >= arm2 - 0.0150`.

### 5.3 Verdict & `B3` Promotion (`blind_v3` Retires `0 -> 1` in ALL Branches; `0` Retries)

- **`PASS (promote B3)`:** `5/5 S` **AND** `6/6 G`.
- **`PARTIAL (promote B3)`:** `5/5 S` **AND** `G1 & G2 & G3 & G6` (`>= 4/6 G`) **AND** `arm3 - arm2 TrackF1_snd >= -0.0050` **AND** `arm3 - arm1 TrackF1_snd >= +0.0600` **AND** `arm3 - arm2 Fr100_snd >= -0.0050`.
- **`PARTIAL (keep B2)`:** `5/5 S` **AND** misses above **AND** `arm3 - arm2 M50_snd > 0.0` **AND** `arm3 - arm1 M50_snd >= +0.0100` **AND** `arm3 - arm1 TrackF1_snd >= +0.0600`.
- **`FAIL (keep B2)`:** Any `S1..S5` fails, **OR** below `PARTIAL (keep B2)` floor.

### 5.4 Mandatory Non-Gating Companion Columns (Never Merged Into Headline)
- Distinct **`contract_s5_stretch_scorecard`**: Phase B `F3_FRAME` oracle vs `max(C0_B1, C1_v2)` `>= +0.040` on `all_16 snd` AND `faithful_6 snd`.
- Slices: `native_s0 [8]`, `varispeed_s_ne0 [8]`, `native_excl_arch5 [7]`, `varispeed_excl_arch5 [7]`, `crisp_release_8 [8]`, `tight_pan [1]`, `2trk`, `3trk`, `4trk`.
- Pitch/tracking columns: `M50_raw`, `M50_snd`, `M50_snd_dbl` (sub-`A0` `< 21` filtered; `53` notes across `4` tracks), `M50_faithful`, `R50_faithful_trk`, `M50_oct_sec`, `oct_gap_50_sec`, `M100_snd`, `M100 - M50` lag, `cap_own_ora_snd` (ratio-of-means & mean-of-ratios).
- Aggregate-only recall by `sounding_class` (incl. `transposed_p12 [3]` & `octave_doubled_0_p12 [1]`, zero patch/engine leaks).
- Controls & proxy diagnostics: `M1_08` FP decomposition (`wrong_pitch_fp`, `fragmentation_fp`, `same_pitch_out_of_window_fp`), `R0_06`, `M3_05`, `M3_02`, `M2_04`, `M6_01..06`, `v6_proj` counts, `n_async_*_dropped`, `n_max_poly_overrides`, and `arm2_b2_no_async_d15` contrast.
