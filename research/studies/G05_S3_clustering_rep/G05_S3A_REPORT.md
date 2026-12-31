# G05-S3a Report — Post-Event Clustering (`S3-A`) & Cross-Harmonic / Spatial Representation (`S3-B`, `dev` ONLY)

- **Branch / Study:** `R71-Branch-G` · `studies/G05_S3_clustering_rep/` · `G05-S3a` (`Phase A` open-loop + `Phase B` `11` closed-loop arms, `365` `dev` items, **`0` `blind_v5` queries**)
- **Governing Protocol & Gate:** `G05_S3_PROTOCOL.md v1.1` (byte-frozen, `4a8e374219e36a940a846914b94bffe29c92edcc234b9a484f7a62b803463083`) · Entry 080 `CONDITIONAL GO` (`DIRECTOR_LOG.md:L5722–L5872`, `#704`, binding `D-E080-1..D-E080-6`) · Unanimous `5/5` pre-`S3a` code & custody audit (`#712–#716`, `0` blockers, `CUSTODY CLEAR`)
- **Official Branch Champion (UNCHANGED):** Frozen **`B3`** = `arm5_g04_s3b_b2_b1_d15` (`s3b_b2_b1__c12`, `studies/G04_S3_integration/g04_s3_observer.py`, `18acc5dff05902c0078efe1f26f4da688c7478ae2b7024c557bde4119afd7683`). Promotion remains strictly contingent on one-shot live uncached `F-009` `G05 blind_v5`.
- **Active `G05-S2` `dev` Anchor (NOT branch champion):** `s2b_a1a_a2b_postd15` (`studies/G05_S2_bloom_offset/g05_s2_observer.py`, `85d149b14e5cc1abbbf20cd69a3ae001f9c3fd7db26ff665e41b3ab658cf06d5`).
- **`E6` Isolation Notice (`D-E080-6`):** Provisional grades and tallies for all `17` locked `G05-S3a` predictions (`S3-P1..S3-P14` + `D-G05S3-P1..P3`) appear **strictly inside `§8` below** (none in this header or `§1–§7`). All `✓/✗` glyphs below are evaluated at canonical rounded precision.

---

## 1. Executive Summary, Provenance & Custody

### 1.1 Headline Outcomes (`dev` ONLY)
1. **Exact Parity, Decoupling & Custody (`Rule 1` / `Rule 3`):** `s3_0_s2_parity` matched `dev_run_s2b/g05_s2b_{results,events}.json` (`s2b_a1a_a2b_postd15`) bit-for-bit across **`8/8` sub-dicts**, **`0/77` `G05 TB+TA` event diffs** (`max_abs_dt = 0.0`), and exact hinge-fire counts **`797` `G05` / `2,547` `ALL`**. All **`7/7`** `S3-A` arms achieved exact `0.0000` decoupling (`metric_diffs = []`, `event_triple_diffs_77 = 0`). All **`11/11`** arms passed `R0` scale invariance (`_g05` & `_g04` `events_identical == True`), `f1_max_inv_delta = 0.0`, `nonfinite_count = 0`, `64/64` `PRE == POST` SHA-256 verification, and **`0`** `blind_v5` / retired blind / enrollment / bank reads.
2. **Track Clustering (`S3-A`, `7` arms vs `D15`):** **`0/7` arms cleared `Rule 3`'s `A*` promotion bar** (`G05 TB TF1_snd >= 0.1779` or `[>= 0.1729, w42_TF1 >= 0.252786, exact_k >= 6/12]`).
   - Only `s3a_a3_deff_base` (`34/34`, `TF1_snd = 0.1729`, `w42_TF1 = 0.249786`, `TA exact_k = 36/65` [`+1`: `M6_05 1->2`], `0` `G05 TB` event/metric diffs [`d_eff` shifted `2.4324 -> 2.3158` on `g5d_04` and `2.7382 -> 2.3158` on `g5d_10`]) and `s3a_a5_snap_mask` (`34/34`, `TF1_snd = 0.1729`, `w42_TF1 = 0.250100` [`+0.000314` from `G01 TB 0.3095 -> 0.3128`], `TA exact_k = 34/65` [pulls isolated `M3_02` `(32, 0.4447)` singleton from `track_2` back into `track_1`, `2->1`, `TF1` flat `0.5882`]) met `Rule 3` eligibility floors; neither cleared promotion.
   - All `5` other `S3-A` arms regressed `G05 TB TF1_snd` (`a0_adm 0.1711` [fails `w42_TF1` floor `0.247471 < 0.247786`], `a1_ild_adm 0.1706`, `a2_conf_sp 0.1661`, `a0_ib 0.1660` [`DIAG-ONLY`], `a4_aniso_ild 0.1616` [`32/34`, fails `g05_ta_k1_oversplit_le_1` via `R0_03 1->2` and `g05_tb_2trk_ek_ge_3` at `2/4`]).
   - **Critical `ARI` vs `TF1` & `forced_k` finding:** On `s3_0_s2_parity`, providing oracle `forced_k = K_gt` moves `G05 TB ARI_snd` only from `0.3112` to `0.3341` (`0.3395` to `0.3645` excl. `g5d_07`, `+0.0250`), and **no `S3-A` arm beats `s3_0`'s `forced_k ARI excl_g5d_07 = 0.3645`**. Furthermore, `s3a_a2_conf_sp`'s apparent `ARI_snd all_12` jump (`0.3112 -> 0.3751`, `+0.0639`) is a **degenerate single-note artifact on `g5d_07`** (moving `1` `60 ms` `T0` match from `track_1` to `track_2` flips a `1×1` contingency table from `0.0000` to `1.0000`, adding `+0.0833`), while `ARI_snd excl_g5d_07` actually **dropped** `0.3395 -> 0.3183` (`-0.0212`) and `TF1_snd` **dropped** `0.1729 -> 0.1661` (`-0.0068`). On `g5d_09`, splitting `2 -> 3` in `a2` and `a4` fragmented `T2` across `track_2` and `track_3` (`TF1 0.3058 -> 0.2149 / 0.2231`).
3. **Cross-Harmonic FM Bloom Re-Rooting (`s3a_b1_flux_eo`, `s3a_b2_bcet_bloom`):** **Both cleared `Rule 3` `S3-B` promotion** (`34/34`, `M7_06 = 6/6`, `M8_06 m50 = 0.3636 -> 0.7500` [`+0.3864 >= 0.7000`], `tp 2 -> 3/3`, `oct + twelfth 6 -> 2`, `TA9 M50 0.8468 -> 0.8516`, `TA9 Off50 0.6963 -> 0.7011`, `G05 TB M50_snd = 0.2196`, `G05 TB` `0/12` changes).
   - `s3a_b1_flux_eo` (2nd-order) fired **`4/4` `ALL`** (`2/2` `G05`, `0/0` `G05 TB`, `2` extra shield pullbacks: `G03 TB` `M50_snd 0.3156 -> 0.3158` [`total_pred 1635 -> 1634`, `TP 532 -> 532`], `Off50 0.1700 -> 0.1702`, `TF1 0.2698 -> 0.2700`; `G02 TB` `M50_snd 0.4772 -> 0.4775`, `m50_raw 0.3495 -> 0.3487`, `TF1 0.3261 -> 0.3252`), yielding **`w42_M50 = 0.316633` (`+0.000100`)**, `macro5_M50 = 0.346880` (`+0.000100`), `w42_TF1 = 0.249714` (`-0.000072`).
   - `s3a_b2_bcet_bloom` (3rd-order `BC-ET-S`) fired **`2/2` `ALL`** (`2/2` `G05`, strictly surgical — `0` collateral fires outside `M8_06` across all `365` items; `n_raw_triggers 2 < 4`), yielding **`w42_M50 = 0.316533` (`0.000000`)**, `macro5_M50 = 0.346780` (`0.000000`), `w42_TF1 = 0.249786` (`0.000000`).
   - Under `Protocol §5 Rule 3`'s pre-registered deterministic tie-breaker `(max G05 TB M50_snd, max w42_M50, max M8_06 m50)`, **`s3a_b1_flux_eo` wins `B*`** (`0.2196, 0.316633, 0.7500` > `0.2196, 0.316533, 0.7500`), while `s3a_b2_bcet_bloom` is the strictly zero-collateral runner-up. Note that `b1`'s `+0.000100` `w42_M50` edge rests on `n = 2` non-`G05` shield pullbacks (`1` `G03 TB` + `1` `G02 TB`, well below the `n = 42` MDE `d_z = 0.390`). A follow-up strictly read-only `18`-mix public-`dev` replay (`§6.4`) verified **both** extra fires (`4/4` total) were **true sounding-pitch `+12` harmonic-bloom FPs** (`g3d_07` `T1` `Keyscape Clavinet C - Classic Wah` `faithful_0`, and `g2d_04` `T2` `Dexed ClaviPluck` DX7 FM `transposed_m12`), and the `-0.0008` `G02 TB m50_raw` / `-0.0009` `G02 TB track_f1` / `-0.000072` `w42_TF1` dip is a **raw-written-MIDI scoring artifact** (`eval_g04_dev.py:L1138` scores `G02_TB` `track_f1` on raw written `gt`, not `gt_snd`).
   - Note 3 of `M8_06` (`57 -> 45`) was faithfully skipped by `E80-G2` `i1_early / pbg_early = 3.93 < 4.0` (from the `#707 [A-N1]` pre-run diagnostic probe), leaving `oct = 1, twelfth = 1` (`m50 = 0.7500`, `off50 = 0.7500`). Under `-14 dB` plate reverb in `Phase A`, `0/3` `M8_06` notes passed `b1` or `b2` (honest diffuse boundary).
4. **Even/Odd Stokes Octave Unmasking (`s3a_b3_h2plus_oct`):** **Failed promotion.** Cleared `34/34` hard gates (`0/0/0` on `M6_07/08/M7_08`, `sweep = 5/468`, `G05 TB = 0.2196`), firing `1,239` persist / `176` unmask / `12` admit on `G05` (`4,318 / 715 / 39` `ALL`; `4` unmask / `0` admit on `G05 TB`), but held `M6_02` flat at `0.6667` (because `eval_band_null_unmask` returned `tb_perp = -99.0` at physical `rho_perp < 0.01`, `[P-N3]`) and **regressed `M8_03_long_rel_onset_in_tail_400ms` (`1.0000 -> 0.8571`, `TF1 0.9000 -> 0.7619`)**, dropping `TA9 M50` `0.8468 -> 0.8450` (`-0.0018`).

### 1.2 Run Metadata & Exact Artifact SHAs (`cr=0`, `0` `__pycache__`)
- **Commits (pre-`S3a`):** `r71-branch-g @ 785b2a1` (`dirty=0`, `[GUARD] violations=0`) · `dot-workspace @ 1f7775d` (`dirty=0`, `[WS_GUARD] violations=0`).
- **Execution:** `python -I -B eval_g05_s3.py --phase all --out-dir dev_run_s3a --run-tag s3a --workers 14 --worker-timeout-s 14400` · CPU-only (`CUDA_VISIBLE_DEVICES=""`, `DISABLE_GPU_DSP=1`, `1`-thread BLAS/OMP) · `UTC 2026-12-18T13:33:00Z` · `rc = 0` · calibrations `30.26 s` (`0` real audio) · `Phase A` `25.53 s` · `Phase B` `14` workers `1,326.3–1,356.1 s` (init max `0.9 s`, collected at `1,414.81 s`) · total `wall_s = 1,420.92 s` · `T1.1` `fe/fe10` read-only (`True`) · `T1.5` `proxy_cache` enabled (`True`, `dev`-only per-song in-memory) · `addendum_path = None` · `C:` free `84.661 -> 85.223 GB` (base-10).
- **Custody & Integrity Counters:** `n_items = 365`, `n_shas_verified = 64` (`57` pinned + `7` `PRE==POST`-only), `sha_pre_eq_post = True`, `blind_v5_queries_opened = 0`, `retired_blind_queries = 0`, `enrollment_files_touched = 0`, `bank_files_touched = 0`, `nonfinite_count = 0`, `f1_max_inv_delta = 0.0`.

| Artifact | Bytes | Lines | `cr` | SHA-256 |
|---|---:|---:|---:|---|
| `G05_S3_PROTOCOL.md` (`v1.1`, frozen) | `73,688` | `266` | `0` | `4a8e374219e36a940a846914b94bffe29c92edcc234b9a484f7a62b803463083` |
| `g05_s3_observer.py` (`45/45` selftest) | `138,405` | `2,798` | `0` | `3b60ef23e4597f04a9a6457247acfd13cd532837224ed48bd911d6d88bf1cb27` |
| `eval_g05_s3.py` (`22/22` selftest) | `103,007` | `1,850` | `0` | `9e44095d62f819c42e9685310edf1572307a4f9aa3e3b3edcd7343607333ce70` |
| `dev_run_s3a/g05_s3a_phase_a.json` | `70,749` | `3,126` | `0` | `560f47af78af57a0a07f1825a812976e4eddbb8b06b2e9b7ca4d6e5f897b13f9` |
| `dev_run_s3a/g05_s3a_results.json` | `3,252,274` | `103,520` | `0` | `8c2b15478d508fc88b11cc1a8732ee17a499a97b62b25fcc3aaebf7ad22ee432` |
| `dev_run_s3a/g05_s3a_events.json` | `2,228,760` | `107,090` | `0` | `c9766b59ffaa313ec60a0dead02d131ac7c9fe4f939f30f6d376ead7f57c7de1` |

*(Note: all `3` JSON outputs are written via `ev_g05.write_json_lf` with `cr=0`; `DIRECTOR_LOG.md` remains `1,318,572 B, 5,872 L, 48bbd695...`; `12/12` frozen observers, `9/9` `G05-S2` artifacts, and `blind_v5` public seals `ed1ddc58...` / `a792e522...` are untouched.)*

---

## 2. `Rule 1` Parity, `Rule 3` Decoupling & `Rule 2` `34/34` Hard Safety Gates

- **`Rule 1` Parity (`s3_0_s2_parity` vs `s2b_a1a_a2b_postd15`):** `ok = True` ✓ · `n_keys_checked = 77` · `n_event_diffs = 0` · `max_abs_dt = 0.0` · `n_subdicts_equal = 8/8` (`g05_tb_slices`, `g05_ta_macro_9`, `g05_ta_rest`, `g05_tb_per_item` [after stripping strictly the `3` added `S3` annotation keys `k_bic, d_eff, forced_k_ari_snd`], `g05_ta_by_tier`, `reverb_sweep`, `shield_rest_by_suite`, `shield`) · `n_a2_hinge_fire = 797` `G05` (`ref 797`) / `2,547` `ALL` (`ref 2,547`).
- **`Rule 3` `S3-A` Exact Decoupling (`7/7` arms):** `s3a_a0_adm`, `s3a_a0_ib`, `s3a_a1_ild_adm`, `s3a_a2_conf_sp`, `s3a_a3_deff_base`, `s3a_a4_aniso_ild`, `s3a_a5_snap_mask` all returned `ok = True`, `metric_diffs = []` (incl. full `reverb_sweep` dict), `event_triple_diffs_77 = 0` ✓.
- **Universal Shared Pass Across `11/11` Arms:** `g05_ded_rest_0 = 0`, `g05_mix_rest_0 = 0`, `reverb_sweep = 5/468` (identical full dict across all `11` arms), `m7_06_tp_eq_6_target = 6/6`, `r0_06_max_trem_le_3 = 3`, `M6_07/M6_08/M7_08 oct_halluc_ev = 0/0/0`, `M8_09 upper_oct_rec = 1.0`, `M3_05 k_hat = 1`, `M2_03 k_hat = 2`, `R0_06 k_hat = 1`, `same_pitch_overlaps_all_items = 0`, `nonpos_dur_all_items = 0`, `short_lt_40ms_all_items = 0`, `nonfinite_count = 0`, `r0_scale_inv_g05 = True`, `r0_scale_inv_g04 = True`, `f1_inv_delta = 0.0`, `shield_rest_by_suite` dedicated trap FPs `= 0` (`g04_ta 0/35`, `g03_ta 0/28`, `g02_ta 0/28`, `g01_ta 0/36`; mixed reverb raw FPs `g04_ta 0/58, g03_ta 0/26, g02_ta 0/26` [`g01_ta` has `0/36` ded only], identical across all `11` arms), `shield_tb_deltas_vs_b3 >= +0.0053` (`g01 +0.0073, g02 +0.0090 [+0.0093 b1], g03 +0.0071 [+0.0073 b1], g04 +0.0053`), `shield_tb_deltas_vs_s3_0 >= 0.0000` (all `4` suites, all `11` arms).

| Arm | Hard Gates | `M7_06` `6/6` | `k1_over` (`<= 1`) | `tb_2trk_ek` (`>= 3`) | `sweep` (`<= 5`) | Failed Hard Gates |
|---|---:|:---:|---:|---:|---:|---|
| `s3_0_s2_parity` | `34/34` ✓ | ✓ | `1` (`M2_03`) | `4/4` | `5/468` | `—` |
| `s3a_a0_adm` | `34/34` ✓ | ✓ | `1` (`M2_03`) | `4/4` | `5/468` | `—` |
| `s3a_a0_ib` `[DIAG]` | `34/34` ✓ | ✓ | `1` (`M2_03`) | `3/4` | `5/468` | `—` |
| `s3a_a1_ild_adm` | `34/34` ✓ | ✓ | `1` (`M2_03`) | `3/4` | `5/468` | `—` |
| `s3a_a2_conf_sp` | `34/34` ✓ | ✓ | `1` (`M2_03`) | `4/4` | `5/468` | `—` |
| `s3a_a3_deff_base` | `34/34` ✓ | ✓ | `1` (`M2_03`) | `4/4` | `5/468` | `—` |
| `s3a_a4_aniso_ild` | `32/34` ✗ | ✓ | `2` (`M2_03, R0_03`) | `2/4` | `5/468` | `g05_ta_k1_oversplit_le_1`, `g05_tb_2trk_ek_ge_3` |
| `s3a_a5_snap_mask` | `34/34` ✓ | ✓ | `1` (`M2_03`) | `4/4` | `5/468` | `—` |
| `s3a_b1_flux_eo` | `34/34` ✓ | ✓ | `1` (`M2_03`) | `4/4` | `5/468` | `—` |
| `s3a_b2_bcet_bloom` | `34/34` ✓ | ✓ | `1` (`M2_03`) | `4/4` | `5/468` | `—` |
| `s3a_b3_h2plus_oct` | `34/34` ✓ | ✓ | `1` (`M2_03`) | `4/4` | `5/468` | `—` |

### 2.1 Tracker-Group Diagnostic Counters (`G05 [149]` vs `ALL [365]` vs `G05 TB [12]`)
*(Proxy cache hits are `0/7,151` per unique tracker group because each of the `4` tracker groups has a distinct `proxy_cache_sig`; `S3-A` followers share the `s3_0_s2_parity` tracker pass with `copy.deepcopy(dg)` and `0` extra tracker runs. `G05` = `149` items = `12 TB + 65 TA + 72 sweep`; `ALL` = `365` items.)*

| Arm (Tracker Lead) | Causality Tag | `bloom raw/app` (`G05`) | `bloom raw/app` (`ALL`) | `bloom raw/app` (`G05 TB`) | `bloom` `emit/pull/sup_p/sup_19` (`ALL`) | `h2p` `pers/um/adm` (`G05`) | `h2p` `pers/um/adm` (`ALL`) | `h2p` `um/adm` (`G05 TB`) | `hinge_fire` (`G05 / ALL`) |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|
| `s3_0_s2_parity` *(+7 `S3-A`)* | `frame-local-f3kron+env-bt+hinge-off-post-d15` | `0 / 0` | `0 / 0` | `0 / 0` | `0 / 0 / 0 / 0` | `0 / 0 / 0` | `0 / 0 / 0` | `0 / 0` | `797 / 2,547` |
| `s3a_b1_flux_eo` | `+bloom-la187ms` | `2 / 2` | `4 / 4` | `0 / 0` | `1 / 3 / 4 / 2` | `0 / 0 / 0` | `0 / 0 / 0` | `0 / 0` | `795 / 2,545` |
| `s3a_b2_bcet_bloom` | `+bloom-la187ms` | `2 / 2` | `2 / 2` | `0 / 0` | `1 / 1 / 2 / 2` | `0 / 0 / 0` | `0 / 0 / 0` | `0 / 0` | `795 / 2,545` |
| `s3a_b3_h2plus_oct` | `frame-local-f3kron+env-bt+hinge-off-post-d15` | `0 / 0` | `0 / 0` | `0 / 0` | `0 / 0 / 0 / 0` | `1,239 / 176 / 12` | `4,318 / 715 / 39` | `4 / 0` | `797 / 2,547` |

*(Bloom evaluation funnel across `ALL` (`365`): `n_bloom_eval = 5,781` [`1,545` `G05`], `n_bloom_skip_bof_eof = 89` [`16` `G05`], `n_bloom_skip_snr = 4,510` [`1,191` `G05`]. For `s3a_b3_h2plus_oct`, `n_h2plus_admit` counts any admitted note matching `_h2p_pitches_cur` including notes `F3-Kron` already admits, and `n_h2plus_unmask` counts `(call, greedy_iter, band)` flips incl. cache replays [`[P-N4]`]; on `G05` it shifted `n_a1b_tail_veto_post 16 -> 15`, `n_r1b_ii_vetoes 3 -> 4`, `n_r4_s7b_admit 119 -> 120`, `n_a2_hinge_eval 1,833 -> 1,834`, `n_a2_hinge_segs_matched 1,822 -> 1,823`, and `n_a2_hinge_skip_drop 153 -> 154` [identical `+1/-1` diffs across `ALL (365)`, so all `27 = 39 - 12` shield `n_h2plus_admit` calls were already-admitted `F3-Kron` notes].)*

---

## 3. `Phase A` Open-Loop Representation Probe (`25.53 s`)

### 3.1 `M8_06` Dry vs `-14 dB` Plate Reverb (`12` Rows: `GT` & `PR`)
*(Plate reverb via SHA-verified `build_g01_tier_a.apply_stereo_reverb(dry, 1.3, -14.0, len, seed=20260599)`: `rt60_meas_s = 1.3004 s`, `drr_db = 14.0 dB`.)*

| Cond | `k` | `t_0` | `t_pk` | `ΔH_1` (dB) | `ΔH_2` (dB) | `ρ_12` | `ρ_23` | `st_12` | `st_13` | `B^{L1}_11` | `ψ̇_11` (Hz) | `b^2_11,KP` | `b1` | `b2` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|
| Dry GT | `40` | `0.1200` | `0.1400` | `-7.2199` | `+12.7187` | `-0.8650` | `+0.9964` | `0.0000` | `0.0000` | `0.9999` | `+0.0098` | `0.3985` | `True` | `True` |
| Dry GT | `43` | `0.9500` | `0.9700` | `-7.2175` | `+12.8135` | `-0.8868` | `+0.9994` | `0.0000` | `0.0000` | `0.9998` | `+0.0079` | `0.3947` | `True` | `True` |
| Dry GT | `45` | `1.7800` | `1.8000` | `-7.2321` | `+12.8294` | `-0.8987` | `+0.9998` | `0.0000` | `0.0000` | `0.9999` | `-0.0007` | `0.3976` | `True` | `True` |
| Dry PR | `40` | `0.1079` | `0.1429` | `-7.3783` | `+11.7550` | `-0.8851` | `+0.9993` | `0.0000` | `0.0000` | `1.0000` | `-0.0121` | `0.4262` | `True` | `True` |
| Dry PR | `43` | `0.9378` | `0.9678` | `-6.9221` | `+13.8986` | `-0.8864` | `+0.9998` | `0.0000` | `0.0000` | `0.9996` | `+0.0068` | `0.3773` | `True` | `True` |
| Dry PR | `45` | `1.7678` | `1.7978` | `-6.9311` | `+14.3004` | `-0.8840` | `+0.9999` | `0.0000` | `0.0000` | `0.9998` | `-0.0026` | `0.3813` | `True` | `True` |
| Plate GT | `40` | `0.1200` | `0.1400` | `-7.2840` | `+12.8073` | `-0.8921` | `+0.9958` | `0.0955` | `0.2283` | `0.9939` | `-0.4749` | `0.3504` | `False` | `False` |
| Plate GT | `43` | `0.9500` | `0.9750` | `-7.4639` | `+9.7931` | `-0.8857` | `+0.9706` | `0.2395` | `0.1506` | `0.9873` | `-0.4760` | `0.4413` | `False` | `False` |
| Plate GT | `45` | `1.7800` | `1.8000` | `-6.7880` | `+12.9699` | `-0.8896` | `+0.9982` | `0.2556` | `0.2510` | `0.9438` | `+0.3949` | `0.3806` | `False` | `False` |
| Plate PR | `40` | `0.1079` | `0.1429` | `-7.5646` | `+11.8052` | `-0.9172` | `+0.9981` | `0.1033` | `0.2383` | `0.9936` | `-0.4101` | `0.3704` | `False` | `False` |
| Plate PR | `43` | `0.9378` | `0.9728` | `-7.4344` | `+10.9134` | `-0.8772` | `+0.9762` | `0.2316` | `0.1403` | `0.9873` | `-0.2704` | `0.4202` | `False` | `False` |
| Plate PR | `45` | `1.7678` | `1.8028` | `-6.9218` | `+11.7622` | `-0.8626` | `+0.9978` | `0.2638` | `0.2651` | `0.9445` | `+0.3570` | `0.4056` | `False` | `False` |

- **Counts:** Dry `3/3` GT & `3/3` PR pass both `b1` and `b2` (`6/6`). Under `-14 dB` plate reverb, `0/3` GT & `0/3` PR pass (`0/6`): plate leaves the 2nd-order energy-transfer signature intact (`ΔH_1 ≈ -6.8..-7.6`, `ΔH_2 ≈ +9.8..+13.0`, `ρ_12 ≈ -0.86..-0.92`, `ρ_23 >= +0.97`), while scrambling `st_12` (`0 -> 0.0955..0.2638`), `st_13` (`0 -> 0.1403..0.2651`), and `|ψ̇_11|` (`0.00..0.01 -> 0.27..0.48 Hz`). **Important caveat:** `BC-ET-S` and `flux_eo` are therefore strictly **dry/low-reverb FM-bloom detectors** (fail-closed toward keeping real octaves under diffuse reverb).
- **Exact Invariance Deltas (`M8_06 PR40`, `10` features):** `gain_2x = 0.0`, `lr_swap = 0.0`, `antiphase (L = -R) = 0.0`, `hard_l (R = 0) = 2.2204e-16` (all `<= 1e-12`).
- **Kim-Powers `b^2_{11}` Medians:** `M8_06` = **`0.396139`** (median of `6` dry GT+PR) vs `M8_09` = **`0.999334`** (`M8_06 < M8_09` observed; amplitude-weighted Kim-Powers is inverted against L1-normalized `B^{L1}_{11}`).
- **`39`-Note Control Check (`D-E080-2(5)`):**
  - *Direct-`k` (`39/39` valid):* `b1 = 1/39` (`M7_07`, `k = 68`, `t_0 = 0.35`, `ΔH_1 = -9.8263`, `ΔH_2 = +5.4872`, `B^{L1}_{11} = 0.969449`, `ψ̇_11 = -1.064976 Hz`); **`b2 = 0/39`** (3rd-order `|ψ̇_11| <= 0.15 Hz` cleanly rejects `M7_07 k=68`).
  - *`k = p - 12` (`39/39` valid):* `b1 = 0/39`, `b2 = 0/39`.
- **Full `G05 TA` (`65` items, `391/391` valid direct-`k` notes):** `b1 = 4/391` (`M8_06: 3/3`, `M7_07: 1/6`), `b2 = 3/391` (`M8_06: 3/3` only; `0` false positives across `388` non-FM notes).
- **Full `G05 TB` (`12` mixes, `1,881/1,911` valid GT notes):** `b1 = 0/1,881`, `b2 = 0/1,881`.

### 3.2 `C4 cand_s1` (`pre_rank[:14]` vs `[:24]`) *(Loose-Feasibility Upper-Bound Proxy, `[A-N2]`)*
*(Uses `tbh1 >= 6.0 and h1p >= p_max - 34.0`, looser than `g03_s1:L905–921` `ok_tonal` which also checks `odd_med`, `n_real_h`, and `h1_rel >= flat_h1`.)*

| Item | `n_notes` | `n_feas` | `in_top14` | `in_top24` | `miss_14_of_feas` | `miss_24_of_feas` | `gain_14_to_24` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `M8_06` | `3` | `3` | `3` | `3` | `0` | `0` | `0` |
| `M6_02` | `4` | `4` | `4` | `4` | `0` | `0` | `0` |
| `g5d_11` | `198` | `92` | `92` | `92` | `0` | `0` | `0` |
| `g5d_06` | `218` | `157` | `153` | `157` | `4` | `0` | `+4` |

*(Key insight: `pre_rank[:14]` is **not** a bottleneck on `M8_06`, `M6_02`, or `g5d_11` [`0` missed of `99` feasible], and drops only `4/157` on `g5d_06`; the dominant loss on `g5d_11` [`106/198` not feasible] and `g5d_06` [`61/218` not feasible] sits upstream of `pre_rank[:14]` at the `H1` `TBCR` / dynamic-range feasibility floor!)*

### 3.3 `H_+^2` Loewner vs `P_perp` vs `d_s_eo` & `0/-12` Co-Movement
- **`G05 TA` (`9` watched items, `42` rows, anchored at `t_anc = max(t_n, min(oct_ons))` per `[P-N1]`):**
  - `has_oct = True` (`n = 13`): median `I_loew_frac = 0.9967`, `P_perp_frac = 0.0078`, `d_s_eo = 0.0897`; `9/13` have `d_s_eo >= 0.05` and `9/13` have `d_s_eo >= 0.05 & st13 < 0.08` (incl. `M6_02` `k=46` anchored `0.25`: `I_loew=0.8094, P_perp=0.0013, d_s_eo=0.0632, st13=0.0004`; `M6_02` `k=53` `1.30`: `I_loew=0.9996, P_perp=0.0013, d_s_eo=0.0709, st13=0.0001`).
  - `has_oct = False` (`n = 29`): median `I_loew_frac = 0.9943`, `P_perp_frac = 0.0026`, `d_s_eo = 0.0122`; `12/29` have `d_s_eo >= 0.05` and `7/29` have `d_s_eo >= 0.05 & st13 < 0.08` — notably **`M6_08` `4/5` notes** (`49@0.15`, `52@1.00`, `52@2.00`, `56@2.00` at `d_s_eo = 0.0793..0.1109, st13 <= 0.0010`), plus `M3_05 k=58@1.6`, `M6_03 k=50@1.3`, `M8_09 k=49@2.25`. Crucially, `M6_08`'s `49@0.15` and `52@1.00` are **strictly solo notes** (`solo_window: [0.15, 1.65]`): per `benchmarks/G05/tier_a_dev/manifest.json`, `M6_08` is a single `bright_h2_dom` track with intrinsic **odd/even harmonic stereo skew** (`odd_even_ild_db = 0.35`, `odd_even_spread = 0.02`), showing that a `0.35 dB` single-source odd/even `ILD` tilt completely mimics a `-12 dB` panned upper octave on `d_s_eo` (`0.0798 > 0.0632–0.0709`). The 5th `M6_08` note (`C#3 = 49@2.00` in the `C#3–E3–G#3` minor triad) drops out (`d_s_eo = -0.0313, st13 = 0.1117`) because `2 * G#3 = G#4` collides with `3 * C#3 = G#4` on `b_3`, spiking `st13`.
- **`M8_09` note 4 negative control (`±0.05` pan, `k = 37`, `t_0 = 2.25 s`):** `BC-ET-S` `ρ_12 = 0.991101`, `st_12 = 0.094657`, `st_13 = 0.000957`, `d_s_eo = 0.0937`, `B^{L1}_{11} = 0.999944`, `ψ̇_11 = -0.023706`, `b^2_11,KP = 0.999557`, `pass_b1 = False`, `pass_b2 = False`; apples-to-apples `20 ms` `fe["P_tot"]` `r12` (`[2.25, 2.41]`): **`fe_ptot_r12_20ms = 0.953379`**.
- **`G05 TB` (`12` mixes; `459` `loewner_oct` [`298` `simul` + `152` `stagger` + `9` short `offset_s < tn+0.08` per `[M-D1]`] + `1,449` `no_oct` = `1,908` of `1,911` GT notes [`3` excluded by range/band guard `eval_g05_s3.py:L659/663`]; `0/-12` `n = 96` of `132` total [`36` have `pitch_midi < 33`, `k_lo < 21` skipped], `p12` `n = 91`):**

| Mix | `0/-12` `n` / med `r_12` | `p12` `n` / med `r_12` | `oct_sim` `n` / `I_lw` / `P_⊥` / `d_s_eo` | `oct_stg` `n` / `I_lw` / `P_⊥` / `d_s_eo` | `no_oct` `n` / `I_lw` / `P_⊥` / `d_s_eo` |
|---|---:|---:|---|---|---|
| `g5d_01` | `0 / —` | `0 / —` | `3` / `0.9012` / `0.3983` / `+0.3462` | `6` / `0.9386` / `0.1372` / `-0.4110` | `126` / `0.7787` / `0.1724` / `-0.0341` |
| `g5d_02` | `0 / —` | `0 / —` | `24` / `0.8449` / `0.5100` / `+0.1550` | `9` / `0.6601` / `0.4561` / `+0.0053` | `47` / `0.6260` / `0.3338` / `+0.0645` |
| `g5d_03` | `0 / —` | `0 / —` | `20` / `0.8166` / `0.2016` / `+0.0922` | `3` / `0.1485` / `0.0177` / `-0.4540` | `90` / `0.7018` / `0.1292` / `-0.0744` |
| `g5d_04` | `0 / —` | `0 / —` | `23` / `0.8558` / `0.1094` / `+0.0134` | `24` / `0.6890` / `0.3602` / `-0.1531` | `155` / `0.7230` / `0.3401` / `+0.1313` |
| `g5d_05` | `0 / —` | `91 / -0.0089` | `41` / `0.8072` / `0.2968` / `+0.0837` | `44` / `0.7978` / `0.1518` / `+0.1074` | `173` / `0.5840` / `0.1447` / `-0.1030` |
| `g5d_06` | `0 / —` | `0 / —` | `30` / `0.8590` / `0.2691` / `+0.1652` | `20` / `0.9093` / `0.4298` / `+0.3753` | `166` / `0.8082` / `0.2187` / `+0.0057` |
| `g5d_07` | `16 / 0.9973` | `0 / —` | `5` / `0.8376` / `0.3179` / `-0.1590` | `2` / `0.7668` / `0.2481` / `-0.0046` | `71` / `0.6769` / `0.1938` / `-0.1145` |
| `g5d_08` | `0 / —` | `0 / —` | `28` / `0.9472` / `0.2005` / `+0.1341` | `3` / `0.8886` / `0.1942` / `-0.7669` | `48` / `0.8059` / `0.3185` / `+0.1139` |
| `g5d_09` | `0 / —` | `0 / —` | `12` / `0.7903` / `0.2811` / `-0.0066` | `6` / `0.9180` / `0.1262` / `+0.1522` | `136` / `0.8171` / `0.3198` / `+0.0041` |
| `g5d_10` | `0 / —` | `0 / —` | `47` / `0.8728` / `0.2905` / `-0.0826` | `8` / `0.5717` / `0.2983` / `-0.3022` | `122` / `0.7617` / `0.3991` / `+0.0008` |
| `g5d_11` | `46 / 0.6797` | `0 / —` | `13` / `0.8971` / `0.2945` / `+0.0617` | `16` / `0.8364` / `0.1199` / `-0.0728` | `166` / `0.7202` / `0.1606` / `+0.0016` |
| `g5d_12` | `34 / 0.9940` | `0 / —` | `52` / `0.9013` / `0.3163` / `-0.3701` | `11` / `0.9380` / `0.4174` / `-0.0202` | `149` / `0.8160` / `0.4327` / `-0.0213` |

*(Notice: `octave_doubled_0_m12` co-movement `r_12` is `0.9973` on `g5d_07` and `0.9940` on `g5d_12` vs `0.9534` on `M8_09` note 4 — showing `20 ms` envelope co-movement barely separates linked `0/-12` patches from an independent simultaneous octave on dry dense/aligned notes, while `g5d_11` drops to `0.6797` due to masking and `g5d_05` `transposed_p12` sits at `-0.0089`. For `I_loew_frac`, `oct_sim > no_oct` on `11/12` mixes [all except `g5d_09` `0.7903 < 0.8171`], whereas both `P_perp_frac` and `d_s_eo` are noisy across dense mixes [`oct_sim > no_oct` on `7/12` each; `d_s_eo` strongly negative on `g5d_12` `-0.3701` and `g5d_10` `-0.0826`].)*

---

## 4. `Phase B` Primary `11`-Arm Closed-Loop Results

### 4.1 `G05 TB` (`n = 12`, `1,911` GT) & `G05 TA9` (`M1..M8, R0`; excl. `M4_DIAG`)

| Arm | `M50_snd` | `Off50_snd` | `Off100_snd` | `Fr100_snd` | `TP / Pred` | `TF1_snd` | `ARI` (`all / no07`) | `fkARI` (`all / no07`) | `ek` (`2/3/4trk`) | `μk̂` | `idsw` | `TA9 M50` | `TA9 Off50` | `TA9 TF1` (raw) | `TA ek` (`ge2`) |
|---|---:|---:|---:|---:|---:|---:|---|---|---|---:|---:|---:|---:|---:|---|
| `s3_0_s2_parity` | `0.2196` | `0.0722` | `0.0940` | `0.3605` | `348 / 1224` | `0.1729` | `0.3112 / 0.3395` | `0.3341 / 0.3645` | `5/12` (`4/1/0`) | `2.17` | `69` | `0.8468` | `0.6963` | `0.747344` | `35/65` (`17/46`) |
| `s3a_a0_adm` | `0.2196` | `0.0722` | `0.0940` | `0.3605` | `348 / 1224` | `0.1711` | `0.2142 / 0.2337` | `0.2432 / 0.2653` | `4/12` (`4/0/0`) | `2.08` | `85` | `0.8468` | `0.6963` | `0.745700` | `40/65` (`22/46`) |
| `s3a_a0_ib` `[D]` | `0.2196` | `0.0722` | `0.0940` | `0.3605` | `348 / 1224` | `0.1660` | `0.2120 / 0.2312` | `0.2552 / 0.2784` | `5/12` (`3/2/0`) | `2.17` | `69` | `0.8468` | `0.6963` | `0.756211` | `37/65` (`19/46`) |
| `s3a_a1_ild_adm` | `0.2196` | `0.0722` | `0.0940` | `0.3605` | `348 / 1224` | `0.1706` | `0.2188 / 0.2386` | `0.2574 / 0.2808` | `4/12` (`3/1/0`) | `2.17` | `75` | `0.8468` | `0.6963` | `0.745644` | `36/65` (`18/46`) |
| `s3a_a2_conf_sp` | `0.2196` | `0.0722` | `0.0940` | `0.3605` | `348 / 1224` | `0.1661` | `0.3751 / 0.3183` | `0.4142 / 0.3609` | `6/12` (`4/2/0`) | `2.17` | `80` | `0.8468` | `0.6963` | `0.754156` | `37/65` (`19/46`) |
| `s3a_a3_deff_base` | `0.2196` | `0.0722` | `0.0940` | `0.3605` | `348 / 1224` | `0.1729` | `0.3112 / 0.3395` | `0.3341 / 0.3645` | `5/12` (`4/1/0`) | `2.17` | `69` | `0.8468` | `0.6963` | `0.749189` | `36/65` (`18/46`) |
| `s3a_a4_aniso_ild` | `0.2196` | `0.0722` | `0.0940` | `0.3605` | `348 / 1224` | `0.1616` | `0.2953 / 0.3221` | `0.2990 / 0.3261` | `6/12` (`2/3/1`) | `2.83` | `114` | `0.8468` | `0.6963` | `0.758333` | `39/65` (`22/46`) |
| `s3a_a5_snap_mask` | `0.2196` | `0.0722` | `0.0940` | `0.3605` | `348 / 1224` | `0.1729` | `0.3112 / 0.3395` | `0.3151 / 0.3438` | `5/12` (`4/1/0`) | `2.17` | `69` | `0.8468` | `0.6963` | `0.747344` | `34/65` (`16/46`) |
| `s3a_b1_flux_eo` | `0.2196` | `0.0722` | `0.0940` | `0.3605` | `348 / 1224` | `0.1729` | `0.3112 / 0.3395` | `0.3341 / 0.3645` | `5/12` (`4/1/0`) | `2.17` | `69` | `0.8516` | `0.7011` | `0.752111` | `35/65` (`17/46`) |
| `s3a_b2_bcet_bloom` | `0.2196` | `0.0722` | `0.0940` | `0.3605` | `348 / 1224` | `0.1729` | `0.3112 / 0.3395` | `0.3341 / 0.3645` | `5/12` (`4/1/0`) | `2.17` | `69` | `0.8516` | `0.7011` | `0.752111` | `35/65` (`17/46`) |
| `s3a_b3_h2plus_oct` | `0.2196` | `0.0722` | `0.0940` | `0.3605` | `348 / 1224` | `0.1729` | `0.3112 / 0.3395` | `0.3341 / 0.3645` | `5/12` (`4/1/0`) | `2.17` | `69` | `0.8450` | `0.6963` | `0.745633` | `35/65` (`17/46`) |

*(Unrounded `TA9 Off50 (excl. M4_DIAG)`: `0.696311` for `s3_0` & all `S3-A`, `0.701089` for `b1`/`b2`, `0.696256` for `b3`.)*

### 4.2 Cross-Suite `42`-Mix Aggregates & Shield `TB` (`G01–G04`)

| Arm | `macro5_M50` | `w42_M50` | `macro5_TF1` | `w42_TF1` | `G04` `M50/Off/TF1` | `G03` `M50/Off/TF1` | `G02` `M50/TF1` | `G01` `M50/TF1` |
|---|---:|---:|---:|---:|---|---|---|---|
| `s3_0_s2_parity` | `0.346780` | `0.316533` | `0.265260` | `0.249786` | `0.2807 / 0.1270 / 0.2480` | `0.3156 / 0.1700 / 0.2698` | `0.4772 / 0.3261` | `0.4408 / 0.3095` |
| `s3a_a0_adm` | `0.346780` | `0.316533` | `0.260480` | `0.247471` | `0.2807 / 0.1270 / 0.2509` | `0.3156 / 0.1700 / 0.2662` | `0.4772 / 0.3411` | `0.4408 / 0.2731` |
| `s3a_a0_ib` `[D]` | `0.346780` | `0.316533` | `0.260660` | `0.246795` | `0.2807 / 0.1270 / 0.2528` | `0.3156 / 0.1700 / 0.2685` | `0.4772 / 0.3325` | `0.4408 / 0.2835` |
| `s3a_a1_ild_adm` | `0.346780` | `0.316533` | `0.263820` | `0.248895` | `0.2807 / 0.1270 / 0.2453` | `0.3156 / 0.1700 / 0.2746` | `0.4772 / 0.3172` | `0.4408 / 0.3114` |
| `s3a_a2_conf_sp` | `0.346780` | `0.316533` | `0.261160` | `0.246267` | `0.2807 / 0.1270 / 0.2472` | `0.3156 / 0.1700 / 0.2682` | `0.4772 / 0.3284` | `0.4408 / 0.2959` |
| `s3a_a3_deff_base` | `0.346780` | `0.316533` | `0.265260` | `0.249786` | `0.2807 / 0.1270 / 0.2480` | `0.3156 / 0.1700 / 0.2698` | `0.4772 / 0.3261` | `0.4408 / 0.3095` |
| `s3a_a4_aniso_ild` | `0.346780` | `0.316533` | `0.246980` | `0.236676` | `0.2807 / 0.1270 / 0.2361` | `0.3156 / 0.1700 / 0.2652` | `0.4772 / 0.3210` | `0.4408 / 0.2510` |
| `s3a_a5_snap_mask` | `0.346780` | `0.316533` | `0.265920` | `0.250100` | `0.2807 / 0.1270 / 0.2480` | `0.3156 / 0.1700 / 0.2698` | `0.4772 / 0.3261` | `0.4408 / 0.3128` |
| `s3a_b1_flux_eo` | `0.346880` | `0.316633` | `0.265120` | `0.249714` | `0.2807 / 0.1270 / 0.2480` | `0.3158 / 0.1702 / 0.2700` | `0.4775 / 0.3252` | `0.4408 / 0.3095` |
| `s3a_b2_bcet_bloom` | `0.346780` | `0.316533` | `0.265260` | `0.249786` | `0.2807 / 0.1270 / 0.2480` | `0.3156 / 0.1700 / 0.2698` | `0.4772 / 0.3261` | `0.4408 / 0.3095` |
| `s3a_b3_h2plus_oct` | `0.346780` | `0.316533` | `0.265260` | `0.249786` | `0.2807 / 0.1270 / 0.2480` | `0.3156 / 0.1700 / 0.2698` | `0.4772 / 0.3261` | `0.4408 / 0.3095` |

### 4.3 Descriptive Paired Stats (`G05 TB`, `n = 12`) & Holm-Bonferroni
*(All `10` arms are `0/12/0` `W/T/L` on `G05 TB M50_snd` [`md = 0.0`, `p = None`]. For `S3-A` `track_f1_snd`, every non-tied arm has `p1_gt > 0.67` -> Holm-adjusted `1.0` across all `5` non-tied arms, `None` on `a3`/`a5`.)*

| Arm vs `s3_0` | `TF1_snd` `md` | `W/T/L` | `t` `p1_gt` | `d_z` | `Wilc` `p1_gt` | `Holm` (`t / W`) | `ARI_snd` `md` (`W/T/L`) |
|---|---:|---:|---:|---:|---:|---:|---|
| `s3a_a0_adm` | `-0.0018` | `2/4/6` | `0.672986` | `-0.1330` | `0.808594` | `1.0 / 1.0` | `-0.0970` (`3/1/8`) |
| `s3a_a0_ib` | `-0.0069` | `4/5/3` | `0.748709` | `-0.2001` | `0.656250` | `1.0 / 1.0` | `-0.0993` (`3/3/6`) |
| `s3a_a1_ild_adm` | `-0.0023` | `3/4/5` | `0.712361` | `-0.1667` | `0.679688` | `1.0 / 1.0` | `-0.0925` (`3/2/7`) |
| `s3a_a2_conf_sp` | `-0.0068` | `1/10/1` | `0.804064` | `-0.2573` | `0.750000` | `1.0 / 1.0` | `+0.0639` (`1/10/1`)* |
| `s3a_a3_deff_base` | `0.0000` | `0/12/0` | `None` | `None` | `None` | `None / None` | `0.0000` (`0/12/0`) |
| `s3a_a4_aniso_ild` | `-0.0113` | `2/6/4` | `0.894393` | `-0.3832` | `0.843750` | `1.0 / 1.0` | `-0.0159` (`2/5/5`) |
| `s3a_a5_snap_mask` | `0.0000` | `0/12/0` | `None` | `None` | `None` | `None / None` | `0.0000` (`0/12/0`) |

*(\*`s3a_a2_conf_sp` `ARI` `+0.0639` is `g5d_07` `0 -> 1` plus `g5d_09` `0.4949 -> 0.2618` `-0.2331`; all other `10` mixes tied.)*

---

## 5. Per-Item `G05 TB`, `k_bic` vs `k_hat` & `M50` Contingency Tables

### 5.1 Baseline `s3_0_s2_parity` (`12` Mixes; `k_bic == k_hat` on `12/12`)
*(Across all `11` arms × `12` mixes = `132` rows, `k_bic != k_hat` occurred strictly twice — both in `s3a_a4_aniso_ild`: `g5d_07` [`k_bic = 3 -> k_hat = 2`] and `g5d_12` [`k_bic = 3 -> k_hat = 2`], plus `M7_02` on `TA` [`k_bic = 2 -> k_hat = 1`]. On `s3_0`/`a0_adm`/`a0_ib`/`b1`/`b2`/`b3`, `3` `n_ev == 1` `TA` items [`M2_04`, `M5_01`, `M5_02`] report `k_bic = 0, k_hat = 1` because frozen `g02_s2:L1180` omits `"k_bic"` when `n_ev == 1` and `eval_g05_s3.py:L878` defaults missing `k_bic` to `0`.)*

| Mix | `k_gt` | `k̂` (`k_bic`) | `d_eff` | `M50_snd` | `TF1_snd` | `ARI` | `fkARI` | `idsw` | `s3_0` `M50` `pred_x_gt` (`unm` / `tot`) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|
| `g5d_01` | `2` | `2 (2)` | `2.32` | `0.3835` | `0.3383` | `0.4776` | `0.4776` | `14` | `t1:{T0:16,T1:6} (70/92)`, `t2:{T0:2,T1:27} (10/39)` |
| `g5d_02` | `2` | `2 (2)` | `2.32` | `0.0429` | `0.0571` | `1.0000` | `1.0000` | `0` | `t1:{T1:3} (33/36)`, `t2:{} (24/24)` |
| `g5d_03` | `3` | `3 (3)` | `2.32` | `0.3299` | `0.3196` | `0.8208` | `0.8208` | `1` | `t1:{T0:1,T1:2,T2:5} (24/32)`, `t2:{T0:24} (16/40)`, `t3:{} (9/9)` |
| `g5d_04` | `3` | `2 (2)` | `2.43` | `0.2947` | `0.1567` | `0.0171` | `0.2328` | `15` | `t1:{T0:8,T1:5} (45/58)`, `t2:{T0:18,T1:5,T2:11} (21/55)` |
| `g5d_05` | `4` | `2 (2)` | `2.32` | `0.1693` | `0.1323` | `0.4595` | `0.4282` | `4` | `t1:{T0:6,T1:1,T2:1} (62/70)`, `t2:{T0:1,T2:8,T3:15} (26/50)` |
| `g5d_06` | `4` | `2 (2)` | `2.32` | `0.3090` | `0.1516` | `0.1380` | `0.1706` | `14` | `t1:{T0:12,T1:8,T2:1,T3:3} (32/56)`, `t2:{T0:13,T1:2,T2:14} (40/69)` |
| `g5d_07` | `2` | `2 (2)` | `2.32` | `0.0529` | `0.0705` | `0.0000` | `0.0000` | `1` | `t1:{} (86/86)`, `t2:{T0:6} (57/63)` |
| `g5d_08` | `2` | `2 (2)` | `2.32` | `0.2759` | `0.2207` | `-0.0967` | `-0.0967` | `4` | `t1:{T0:2,T1:16} (21/39)`, `t2:{T1:2} (24/26)` |
| `g5d_09` | `3` | `2 (2)` | `2.32` | `0.3554` | `0.3058` | `0.4949` | `0.2491` | `9` | `t1:{T0:14,T1:3,T2:1} (29/47)`, `t2:{T0:3,T1:2,T2:20} (15/40)` |
| `g5d_10` | `3` | `2 (2)` | `2.74` | `0.1444` | `0.0866` | `0.0000` | `0.0000` | `0` | `t1:{T0:7,T1:3,T2:10} (63/83)`, `t2:{} (17/17)` |
| `g5d_11` | `4` | `3 (3)` | `2.32` | `0.0994` | `0.0870` | `0.5101` | `0.5101` | `3` | `t1:{} (39/39)`, `t2:{T2:11,T3:2} (29/42)`, `t3:{T0:1,T1:2} (40/43)` |
| `g5d_12` | `4` | `2 (2)` | `2.32` | `0.1773` | `0.1489` | `-0.0867` | `0.2171` | `4` | `t1:{T0:21,T3:3} (39/63)`, `t2:{T0:1} (5/6)` |

### 5.2 All `19` Changed-`k_hat` `M50` Contingency Tables Across `S3-A` Arms
*(`a3`, `a5`, `b1`, `b2`, `b3` had `0` `k_hat` changes on `G05 TB`; `a5` differed only on `g5d_04` `fkARI 0.2328 -> 0.0047`.)*

- **`s3a_a0_adm` (`3` changed `k̂`):**
  - `g5d_03` (`3 -> 2`, `TF1 0.3196 -> 0.3196`, `ARI 0.8208 -> 0.8386`): `t1:{T0:25,T2:1} (33/59)`, `t2:{T1:2,T2:4} (16/22)` *(merged empty `t3`)*.
  - `g5d_06` (`2 -> 3`, `TF1 0.1516 -> 0.1516`, `ARI 0.1380 -> 0.0969`): `t1:{T0:9,T1:7,T3:3} (28/47)`, `t2:{T0:9,T1:1,T2:10} (27/47)`, `t3:{T0:7,T1:2,T2:5} (17/31)` *(splits `T0` 3-way)*.
  - `g5d_11` (`3 -> 2`, `TF1 0.0870 -> 0.0870`, `ARI 0.5101 -> 0.4275`): `t1:{T2:11,T3:2} (50/63)`, `t2:{T0:1,T1:2} (58/61)` *(merged empty `t1`)*.
- **`s3a_a0_ib` (`4` changed `k̂`):**
  - `g5d_04` (`2 -> 1`, `TF1 0.1567 -> 0.1755`, `ARI 0.0171 -> 0.0000`): `t1:{T0:26,T1:10,T2:11} (66/113)`.
  - `g5d_08` (`2 -> 3`, `TF1 0.2207 -> 0.2345`, `ARI -0.0967 -> -0.0669`): `t1:{T0:2,T1:17} (19/38)`, `t2:{T1:1} (14/15)`, `t3:{} (12/12)` *(empty-TP `t3`)*.
  - `g5d_09` (`2 -> 3`, `TF1 0.3058 -> 0.1983`, `ARI 0.4949 -> 0.2171`): `t1:{T0:12,T1:3,T2:1} (30/46)`, `t2:{T0:5,T1:1,T2:10} (11/27)`, `t3:{T1:1,T2:10} (3/14)` *(splits `T2` `10/10`)*.
  - `g5d_11` (`3 -> 2`, `TF1 0.0870 -> 0.0870`, `ARI 0.5101 -> 0.4275`): `t1:{T2:11,T3:2} (47/60)`, `t2:{T0:1,T1:2} (61/64)`.
- **`s3a_a1_ild_adm` (`4` changed `k̂`):**
  - `g5d_04` (`2 -> 1`, `TF1 0.1567 -> 0.1755`, `ARI 0.0171 -> 0.0000`): `t1:{T0:26,T1:10,T2:11} (66/113)`.
  - `g5d_06` (`2 -> 3`, `TF1 0.1516 -> 0.1516`, `ARI 0.1380 -> 0.0969`): `t1:{T0:9,T1:7,T3:3} (28/47)`, `t2:{T0:9,T1:1,T2:10} (29/49)`, `t3:{T0:7,T1:2,T2:5} (15/29)`.
  - `g5d_08` (`2 -> 3`, `TF1 0.2207 -> 0.2345`, `ARI -0.0967 -> -0.0669`): `t1:{T0:2,T1:17} (20/39)`, `t2:{T1:1} (13/14)`, `t3:{} (12/12)` *(empty-TP `t3`)*.
  - `g5d_11` (`3 -> 2`, `TF1 0.0870 -> 0.0870`, `ARI 0.5101 -> 0.4275`): `t1:{T2:11,T3:2} (50/63)`, `t2:{T0:1,T1:2} (58/61)`.
- **`s3a_a2_conf_sp` (`2` changed `k̂`):**
  - `g5d_09` (`2 -> 3`, `TF1 0.3058 -> 0.2149`, `ARI 0.4949 -> 0.2618`): `t1:{T0:13,T1:3,T2:1} (29/46)`, `t2:{T0:4,T1:1,T2:9} (12/26)`, `t3:{T1:1,T2:11} (3/15)` *(splits `T2` `9/11`!)*.
  - `g5d_10` (`2 -> 1`, `TF1 0.0866 -> 0.0866`, `ARI 0.0000 -> 0.0000`): `t1:{T0:7,T1:3,T2:10} (80/100)` *(merged empty `t2`)*.
  - *(Note `g5d_07` `k̂ = 2 -> 2` `TF1 0.0705 -> 0.0793` [`16/227 -> 18/227`], `ARI 0.0000 -> 1.0000`: at `50 ms` both `s3_0` & `a2` are `t1:{}, t2:{T0:6}`; derived from the sole `events.json` diff [`p=28 E1, 1.07..1.63, track_1 -> track_2`, matching `T0`'s `octave_doubled_0_m12` GT `(28, 1.0125..1.6199)` at `+57.5 ms` lag] + `tp60_snd = 9`, at `60 ms` [`ARI` tolerance] `s3_0` is `t1:{T0:1}, t2:{T0:8}` while `a2` moves that single `T0` note to `t1:{}, t2:{T0:9}` -> degenerate `1×1` `ARI = 1.0000`!)*
- **`s3a_a4_aniso_ild` (`6` changed `k̂`):**
  - `g5d_01` (`2 -> 3`, `TF1 0.3383 -> 0.2782`, `ARI 0.4776 -> 0.3866`): `t1:{T0:11,T1:3} (62/76)`, `t2:{T0:1,T1:24} (7/32)`, `t3:{T0:6,T1:6} (11/23)` *(over-split `2trk`)*.
  - `g5d_04` (`2 -> 3`, `TF1 0.1567 -> 0.1567`, `ARI 0.0171 -> 0.0148`): `t1:{T0:6,T1:4} (31/41)`, `t2:{T0:18,T1:5,T2:10} (22/55)`, `t3:{T0:2,T1:1,T2:1} (13/17)`.
  - `g5d_05` (`2 -> 4`, `TF1 0.1323 -> 0.1429`, `ARI 0.4595 -> 0.5418`): `t1:{T0:6,T2:1} (44/51)`, `t2:{T0:1,T2:3,T3:2} (18/24)`, `t3:{T2:5,T3:13} (12/30)`, `t4:{T1:1} (14/15)` *(only `4/4` mix in `S3a`, genuine `+0.0106 TF1` / `+0.0823 ARI`, though `t4` has `14/15` unmatched)*.
  - `g5d_06` (`2 -> 3`, `TF1 0.1516 -> 0.1691`, `ARI 0.1380 -> 0.1395`): `t1:{T0:6,T1:7,T3:3} (20/36)`, `t2:{T0:11,T1:1,T2:13} (34/59)`, `t3:{T0:8,T1:2,T2:2} (18/30)`.
  - `g5d_08` (`2 -> 4`, `TF1 0.2207 -> 0.2069`, `ARI -0.0967 -> -0.1173`): `t1:{T0:2,T1:15} (17/34)`, `t2:{T1:2} (13/15)`, `t3:{T1:1} (4/5)`, `t4:{} (11/11)` *(severe over-split `2 -> 4` + empty-TP `t4`)*.
  - `g5d_09` (`2 -> 3`, `TF1 0.3058 -> 0.2231`, `ARI 0.4949 -> 0.3556`): `t1:{T0:13,T1:2} (29/44)`, `t2:{T0:4,T1:2,T2:9} (10/25)`, `t3:{T1:1,T2:12} (5/18)` *(splits `T2` `9/12`)*.

*(Exhaustive unchanged-`k̂` `G05 TB` `TF1_snd` & `ARI`-only shifts vs `s3_0`: `a0_adm` [`g5d_02` `TF1 0.0571->0.0429, ARI 1.0->0.0`, `g5d_04` `0.1567->0.1881`, `g5d_05` `0.1323->0.1270`, `g5d_07` `0.0705->0.0529`, `g5d_08` `0.2207->0.2345`, `g5d_09` `0.3058->0.2975`, `g5d_10` `0.0866->0.0794`, `g5d_12` `0.1489->0.1348`; `ARI`-only `g5d_01` `0.4776->0.4755`]; `a0_ib` [`g5d_01` `0.3383->0.3609`, `g5d_02` `0.0571->0.0429`, `g5d_06` `0.1516->0.1633`, `g5d_12` `0.1489->0.1206`; `ARI`-only `g5d_05` `0.4595->0.4757`]; `a1_ild_adm` [`g5d_01` `0.3383->0.3534`, `g5d_02` `0.0571->0.0429`, `g5d_07` `0.0705->0.0529`, `g5d_09` `0.3058->0.2975`, `g5d_10` `0.0866->0.0794`, `g5d_12` `0.1489->0.1206`; `ARI`-only `g5d_03` `0.8208->0.8386`]; `a4_aniso_ild` [`g5d_10` `0.0866->0.0794, ARI 0.0000->-0.0218`].)*

---

## 6. Watched `G05 TA` Counterexamples & Failure Mechanisms

### 6.1 Key Watched Controls Across All `11` Arms
*(`M3_05 k=1`, `M2_03 k=2`, `R0_06 k=1`, `M7_06 tp=6`, `M6_07/08/M7_08 m50=1.0000 (0 oct FP)`, `M5_02 m50=1.0000 k=1`, `M8_07/08 m50=1.0000 (1 clack, 1 trem)`, `M8_09 m50=1.0000 k=1 (k_bic=1, uor=1.0)`, `M6_01 m50=0.8889`, `M6_02 m50=0.6667` were identical across all `11/11` arms.)*

| Arm | `M8_06` `m50` (`tp/oct/12th`) | `M8_03` `m50` | `M6_03` `k̂` | `M6_04` `k̂` | `M6_05` `k̂` | `M6_06` `k̂` | `M3_02` `k̂` (`TF1`) | `M3_03` `k̂` | `R0_03` `k̂` |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|
| `s3_0_s2_parity` | `0.3636` (`2/3/3`) | `1.0000` | `1` | `1` | `1` | `2` | `2` (`0.5882`) | `2` | `1` |
| `s3a_a0_adm` | `0.3636` (`2/3/3`) | `1.0000` | `1` | `2` | `1` | `2` | `2` (`0.5882`) | `3` | `1` |
| `s3a_a0_ib` | `0.3636` (`2/3/3`) | `1.0000` | `1` | `2` | `1` | `2` | `2` (`0.5882`) | `3` | `1` |
| `s3a_a1_ild_adm` | `0.3636` (`2/3/3`) | `1.0000` | `1` | `2` | `1` | `2` | `2` (`0.5882`) | `3` | `1` |
| `s3a_a2_conf_sp` | `0.3636` (`2/3/3`) | `1.0000` | `1` | `2` | `1` | `2` | `2` (`0.5882`) | `3` | `1` |
| `s3a_a3_deff_base` | `0.3636` (`2/3/3`) | `1.0000` | `1` | `1` | `2` | `2` | `2` (`0.5882`) | `2` | `1` |
| `s3a_a4_aniso_ild` | `0.3636` (`2/3/3`) | `1.0000` | `2` | `3` | `1` | `3` | `2` (`0.5882`) | `3` | `2` |
| `s3a_a5_snap_mask` | `0.3636` (`2/3/3`) | `1.0000` | `1` | `1` | `1` | `2` | `1` (`0.5882`) | `2` | `1` |
| `s3a_b1_flux_eo` | `0.7500` (`3/1/1`) | `1.0000` | `1` | `1` | `1` | `2` | `2` (`0.5882`) | `2` | `1` |
| `s3a_b2_bcet_bloom` | `0.7500` (`3/1/1`) | `1.0000` | `1` | `1` | `1` | `2` | `2` (`0.5882`) | `2` | `1` |
| `s3a_b3_h2plus_oct` | `0.3636` (`2/3/3`) | `0.8571` | `1` | `1` | `1` | `2` | `2` (`0.5882`) | `2` | `1` |

### 6.2 `M8_06` Exact Event Trace & `[A-N1]` Note 3 Physics
- **GT:** `(40, 0.12..0.64)`, `(43, 0.95..1.47)`, `(45, 1.78..2.30)`.
- **`s3_0_s2_parity` (`8` evs, `m50 = 0.3636`):** `(52, 0.1079..0.63)`, `(59, 0.1079..0.71)`, `(55, 0.9378..1.09)`, `(62, 0.9378..1.09)`, `(43, 0.9893..1.45)`, `(45, 1.7678..2.27)`, `(57, 1.7678..1.93)`, `(64, 1.7678..1.91)`.
- **`s3a_b1_flux_eo` & `s3a_b2_bcet_bloom` (`5` evs, identical on `M8_06`, `m50 = 0.7500`, `off50 = 0.7500` [`3/3` TP; emitted `0.73` is `+90 ms <= 20% * 520 ms = 104 ms` offset tolerance]):** `(40, 0.1079..0.73)` *[case `(iii)` emit; suppressed `52/59`]*, `(43, 0.9378..1.45)` *[case `(ii)` pullback `0.9893 -> 0.9378`; suppressed `55/62`]*, `(45, 1.7678..2.27)`, `(57, 1.7678..1.93)`, `(64, 1.7678..1.91)` *[unmodified]*.
- **Why Note 3 (`57 -> 45`) was skipped (`#707 [A-N1]` diagnostic probe, not stored in `g05_s3a_{phase_a,results}.json`):** Under byte-frozen `v1.1:L141` + `E80-G2`, `t_pk = 1.7978` hits single frame `ix = [89]` (`t = 1.79`), where `i1_early / pbg_early = 3.93 < 4.0` (vs `5.55` for `k=40`, `4.46` for `k=43`; rises to `5.06` at `t = 1.81`) because the `sub/low` Parseval band's `350–600 ms` window smears transient onset energy into `P_bg`. Code is `100%` faithful to `v1.1`; no threshold was edited.
- *(Note on `R0_03` `k_hat = 2` under `s3a_a4_aniso_ild` in `§6.1`: `R0_03` is a `1`-track perfect-5th dyad `(41, 0.1396..0.65)` + `(48, 0.1512..0.67)` split into `track_1/track_2` by stereo plate decorrelation.)*

### 6.3 `M8_03` `s3a_b3_h2plus_oct` Regression (`1.0000 -> 0.8571`)
- **GT (`10` notes):** `(34, 0.12..0.47, T0)`, `(58, 0.32..0.50, T1)`, `(61, 0.62..0.80, T1)`, `(39, 0.88..1.23, T0)`, `(63, 1.12..1.30, T1)`, `(65, 1.42..1.60, T1)`, `(41, 1.64..1.99, T0)`, `(60, 1.92..2.10, T1)`, `(58, 2.22..2.40, T1)`, `(34, 2.40..2.75, T0)`.
- **`s3_0` (`10` evs, `m50 = 1.0000`, `TF1 = 0.9000`):** Exact `10/10` TP.
- **`s3a_b3_h2plus_oct` (`11` evs, `m50 = 0.8571`, `off50 = 0.0952` [from `0.1000`], `TF1 = 0.7619`, `9/10` TP — sole changed `G05` item out of `77`):** Unmasking `H_+^2` in the long release tail split `34` into `(34, 0.1149..0.3484)` + re-triggered `(34, 0.3484..0.53)`, **dropped true `(58, 0.3243..0.93)`** (`34 + 24`, double octave entering inside `34`'s `400 ms` release tail), shifted two subsequent notes sub-ms (`61: 0.6266 -> 0.6271`, `39: 0.8759 -> 0.8762`, both still TP), and added **false octave `(46, 2.3916..2.51)`** (`34 + 12`) right before `(34, 2.3969..2.89)`. Meanwhile `M6_02` stayed `0.6667` because `eval_band_null_unmask` returned `tb_perp = -99.0` at physical `rho_perp < 0.01` (`[P-N3]`).

### 6.4 `s3a_b1_flux_eo` vs `s3a_b2_bcet_bloom` — Exact `2` Extra Shield Fires (Verified via Read-Only `18`-Mix Replay)
- `s3a_b2_bcet_bloom` fired strictly `2/2` on `M8_06` and was **bit-identical** to `s3_0` on all `4` shield suites (`G01–G04`, `216` items) and all `12` `G05 TB` mixes.
- `s3a_b1_flux_eo` fired `4/4` (`2` on `M8_06` + `2` extra case-`(ii)` pullbacks in the `dev` shield, `n_bloom_pullback 1 -> 3`, `n_bloom_sup_p 2 -> 4`, `n_bloom_sup_19 2 -> 2`; in `counts_all_items`, `n_a2_hinge_eval 6,799 -> 6,797`, `n_a2_hinge_skip_len 1,972 -> 1,970`, `n_a2_hinge_segs_matched 6,692 -> 6,691`):
  1. **`G03 TB` aggregate (`faithful` slice):** `total_pred 1,635 -> 1,634` (`faithful 809 -> 808`), `total_tp_snd 532 -> 532` (`faithful 299 -> 299`, net `-1` FP), `m50_snd 0.3156 -> 0.3158` (`+0.0002`), `off50_snd 0.1700 -> 0.1702` (`+0.0002`), `track_f1_snd 0.2698 -> 0.2700` (`+0.0002`), `fr100_snd 0.4102 -> 0.4103`.
  2. **`G02 TB` aggregate:** `m50_snd 0.4772 -> 0.4775` (`+0.0003`), `m50_raw 0.3495 -> 0.3487` (`-0.0008`), `track_f1 0.3261 -> 0.3252` (`-0.0009`), `id_switches 42 -> 42`.
- **Exact `2`-note replay (strictly read-only, `0` repo writes, `0` blind reads; all `18/18` `G02_TB` [`6`] + `G03_TB` [`12`] public-`dev` mixes, `155.6 s`, `14` CPU workers, calling frozen `apply_bloom_reroot_g05s3` on `s3_0` pre-hinge events; `b1 = 2/2`, `b2 = 0/0`):**
  1. **`G03_TB::g3d_07` — `T1` `Keyscape` `Clavinet C - Classic Wah` (`pan = +0.45`, `faithful_0`, `SNR(0) = 31.0, SNR(+12) = 46.8, dP = +7.5 dB`):**
     - *Action:* Suppressed `(82, 13.47..13.51)` (`40 ms`) and pulled back `(70, 13.49..13.69) -> (70, 13.47..13.69)`.
     - *GT:* `(70, 13.4543..13.6356, T1, faithful_0)` — **no `82` in GT**. True `+12` harmonic FP removed; carrier `70` onset error tightened **`+35.7 ms -> +15.7 ms`**.
     - *`BC-ET-S` (`p=82, k=70, t_0=13.47, t_pk=13.50`):* `ΔH_1 = -6.2630`, `ΔH_2 = +5.1103`, `ρ_12 = -0.9850`, `ρ_23 = +0.9358`, `C_cons = 0.3387`, `st_12 = 0.0004`, `st_13 = 0.0002` (`pass_b1 = True`); **`B^{L1}_11 = 0.7984 < 0.85`**, **`ψ̇_11 = -0.4938 Hz`** (`|ψ̇| > 0.15`, `pass_b2 = False`).
  2. **`G02_TB::g2d_04_3trk_acoustic_keys_bass_fm` — `T2` `Dexed` `ClaviPluck (DX7/SynprezFM_10#4)` (`pan = +0.60`, `is_true_stereo = False`, `dev_patch_pitch_audit.json` class `transposed_m12`, `SNR(-12) = 61.0, SNR(0) = 66.9, P(-12) - P(0) = +6.3 dB`):**
     - *Action:* Suppressed `(79, 10.6793..10.83)` (`150.7 ms`) and pulled back `(67, 10.69..10.97) -> (67, 10.6793..10.97)`.
     - *GT:* Written MIDI `(79, 10.6786..10.8973, T2)` — **true sounding pitch = `67` (`79 - 12`, `transposed_m12`)**, and `T2` is a real **DX7 FM synth**! True sounding-pitch `+12` harmonic FP (`79`) removed; carrier `67` onset error tightened **`+11.4 ms -> +0.7 ms`**. Because frozen `eval_g04_dev.py:L1138` passes **raw written `gt`** (not `gt_snd`) to `score_track_detailed` for `G02_TB`, suppressing the `+12` harmonic `79` causes a **raw-MIDI scoring artifact** (`m50_raw -0.0008`, `track_f1 -0.0009`, `w42_TF1 -0.000072`) while **sounding-pitch `m50_snd` rises `+0.0003`**.
     - *`BC-ET-S` (`p=79, k=67, t_0=10.6793, t_pk=10.7093`):* `ΔH_1 = -3.5003`, `ΔH_2 = +7.8906`, `ρ_12 = -0.8404`, `ρ_23 = +0.5928`, `C_cons = 0.2475`, `st_12 = 0.0605`, `st_13 = 0.0521` (`pass_b1 = True`); **`B^{L1}_11 = 0.3059 < 0.85`**, **`ψ̇_11 = -8.1761 Hz`** (`|ψ̇| > 0.15`, `pass_b2 = False`).
- *Synthesis (`b1` vs `b2`):* `s3a_b1_flux_eo` (2nd-order) achieved **`4/4` (`100%`) true sounding-pitch `+12` harmonic-bloom re-roots across all `365` items** (generalizing from dry synthetic `M8_06` to both a real `Keyscape` Clavinet Wah and a real `Dexed` DX7 FM `ClaviPluck` inside `3`-track mixes) and wins the pre-registered `Rule 3` tie-breaker (`w42_M50 0.316633 > 0.316533`). Its honest tradeoff is `1/388` direct-`k` exposure in `Phase A` (`M7_07 k=68`, `0/39` at `k = p - 12`, `0` closed-loop `M7_07` fires) plus `+bloom-la187ms` causality lookahead. `s3a_b2_bcet_bloom` (3rd-order `BC-ET-S`) eliminated the `M7_07 k=68` direct-`k` exposure (`0/388`), but its tight `B^{L1}_11 >= 0.85` / `|ψ̇_11| <= 0.15 Hz` gate rejected **both** real-VST dense-mix harmonic blooms (`0.7984 / -0.49 Hz` and `0.3059 / -8.18 Hz`).

---

## 7. Full `A3` Wide-Merge Audit, `Rule 3 / 4` Table, Nits & `S3b` Decision Options

### 7.1 Full `A3` `ild_diff >= 0.50` Merge List (`9/9` Across `365` Items; Identical Across All `4` Tracker Groups)
*(Sorted by descending `ild_diff`; follower `S3-A` arms report `a3_wide_shared_from = "s3_0_s2_parity"`, `a3_wide_n_all = 0` to avoid duplicating the shared lead list.)*

| `#` | Suite | Key | Pitch | `t_off_prev` | `t_on_next` | `gap_ms` | `ild_prev` | `ild_next` | `ild_diff` | `pol_cd` |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `1` | `G03_TB` | `G03_TB::g3d_02` | `44` | `13.15` | `13.16` | `10.0` | `-0.687482` | `+0.405226` | `1.092708` | `0.252145` |
| `2` | `G01_TB` | `G01_TB::gt_06_doubled_pluck_lead_2` | `61` | `21.97` | `22.05` | `80.0` | `-0.078189` | `+0.726219` | `0.804408` | `0.141243` |
| `3` | `G04_TA` | `G04_TA::M6_04_tilt_contrast_4note` | `45` | `0.23` | `0.24` | `10.0` | `+0.627317` | `-0.173136` | `0.800453` | `0.147933` |
| `4` | `G04_TB` | `G04_TB::g4d_07` | `60` | `9.93` | `10.01` | `80.0` | `-0.390341` | `+0.303727` | `0.694068` | `0.149635` |
| `5` | `G01_TA` | `G01_TA::A6b_04_indep_octave_cross` | `40` | `1.17` | `1.23` | `60.0` | `-0.446244` | `+0.202037` | `0.648281` | `0.203273` |
| `6` | `G01_TB` | `G01_TB::gt_11_nonlinear_bus_comp_1` | `65` | `3.11` | `3.19` | `80.0` | `+0.011517` | `+0.655778` | `0.644261` | `0.089094` |
| `7` | `G04_TB` | `G04_TB::g4d_03` | `36` | `12.49` | `12.50675` | `16.75` | `-0.034077` | `+0.487770` | `0.521847` | `0.052393` |
| `8` | `G05_TB` | `G05_TB::g5d_02` | `48` | `13.57` | `13.71` | `140.0` | `+0.428954` | `-0.077921` | `0.506875` | `0.088500` |
| `9` | `G03_TB` | `G03_TB::g3d_05` | `27` | `5.43` | `5.55` | `120.0` | `-0.396904` | `+0.105979` | `0.502883` | `0.082872` |

*(Only `1` wide `A3` merge in all `149` `G05` items [`g5d_02` `p=48`, `ild_diff = 0.5069`]; per `#723 [Mu-N2]` against `g5d_02/arrangement_meta.json`, it falls mid-hold of a **single** sustained `T1` `Synths/String Quartet` `C3` `(48, 12.3036..14.3426)` while `T0` `Combulabug` holds `C4`, so merging was musically correct and prevented a false mid-sustain restrike — showing that deferring `S3-C` `A3` `ild_diff` gating to `G06` saved an arm and avoided breaking true-stereo sustained pads.)*

### 7.2 `Rule 3` Eligibility & Promotion Summary (`D-E080-4` Checked; `0` `A×B` Combos in `S3a`)

| Family | Arm | Eligible? | Reason if Ineligible | Promotes? | Tie-Break / Key Values |
|---|---|---:|---|---:|---|
| `S3-A` | `s3a_a0_adm` | ✗ | `w42_TF1 0.247471 < 0.247786` | ✗ | `TF1 0.1711`, `ek 4/12` |
| `S3-A` | `s3a_a0_ib` | ✗ | `DIAG-ONLY` (+ `TF1 0.1660`, `w42_TF1 0.246795`) | ✗ | barred |
| `S3-A` | `s3a_a1_ild_adm` | ✗ | `TF1_snd 0.1706 < 0.1710` | ✗ | `w42_TF1 0.248895`, `ek 4/12` |
| `S3-A` | `s3a_a2_conf_sp` | ✗ | `TF1_snd 0.1661 < 0.1710` (+ `w42_TF1 0.246267`) | ✗ | `ek 6/12` |
| `S3-A` | `s3a_a3_deff_base` | ✓ | `—` | ✗ | `TF1 0.1729 < 0.1779`, `w42_TF1 0.249786`, `ek 5/12` |
| `S3-A` | `s3a_a4_aniso_ild` | ✗ | `32/34` hard gates + `TF1 0.1616` + `w42_TF1 0.236676` | ✗ | `ek 6/12` |
| `S3-A` | `s3a_a5_snap_mask` | ✓ | `—` | ✗ | `TF1 0.1729 < 0.1779`, `w42_TF1 0.250100`, `ek 5/12` |
| `S3-B` | **`s3a_b1_flux_eo`** | **✓** | `—` | **✓ (`B*`)** | `M50 0.2196`, **`w42_M50 0.316633`**, `M8_06 0.7500` *(wins tie-break; `4/4` true sounding-pitch `+12` bloom re-roots, `§6.4`)* |
| `S3-B` | `s3a_b2_bcet_bloom` | **✓** | `—` | **✓ (2nd)** | `M50 0.2196`, `w42_M50 0.316533`, `M8_06 0.7500` *(`0` collateral fires)* |
| `S3-B` | `s3a_b3_h2plus_oct` | ✓ | `—` | ✗ | `M50 0.2196 < 0.2226`, `M8_06 0.3636 < 0.7000` |

### 7.3 Deferred Non-Blocking Pre-`S3a` Audit Nits & Caveats (Documented per `#706–#716`)
- **`[A-N1]`** `M8_06` Note 3 `i1_early / pbg_early = 3.93 < 4.0` (`§6.2`, exact `E80-G2` fidelity).
- **`[A-N2]`** `_c4_probe` loose feasibility filter (`§3.2`, upper-bound proxy vs `g03_s1` `ok_tonal`).
- **`[P-N2]`** `I_2 = P_L + P_R = 2 * P_tot`, so literal `i2 / max(pbg2, fl) >= 10.0` is effectively `P_tot / max(P_bg, fl) >= 5.0` (`+6.99 dB`); literal to frozen `v1.1:L147`.
- **`[P-N3]`** `eval_band_null_unmask` returns `tb_perp = -99.0` on `M6_02` (`rho_perp < 0.01`), fail-closed (`§6.3`).
- **`[P-N4]`** `n_h2plus_admit` counts all admitted notes in `_h2p_pitches_cur` (incl. already-admitted `F3-Kron` notes); `n_h2plus_unmask` counts `(call, greedy_iter, band)` flips incl. cache replays (`§2.1`).
- **`[P-N7]`** Per-event `raw[:, 0] / c_sp / conf` arrays omitted from `results.json` to keep file size compact (deterministically reproducible).
- **`[M-N1..M-N3, M-N5..M-N6]`** `_stokes_from_cov2` underflow at extreme `g = 1e-100` (real audio unaffected); subnormal `g = 1e-310` warning; `> 0.0` disable guards absent on `f_co_sym_thr/tau_sep/singleton_z` (defaults `0.95/2.40/0.70` active); `_holm_bonferroni` includes `DIAG-ONLY` `s3a_a0_ib` (`m = 7`) and drops `None` ties (descriptive only; all `5` non-tied `p1_gt > 0.67` -> `1.0` regardless); delayed emit `(iii)` literal to `§3.3 L144`; `n_ev == 1` `k_bic = 0` on `M2_04/M5_01/M5_02` in frozen `g02_s2` (`§5.1`).
- **`[M-D1..M-D3]`** `TB` Loewner `n_simul (298) + n_stagger (152) = 450 < 459 = n_oct` (`9` short overlaps `offset_s < tn + 0.08`, `§3.3`); `interactions` `pareto_5m_noninferior_a_b` compares `AB` vs `A*, B*` (check `Rule 3` floors separately if `S3b` runs); `TB` `Phase A` uses `bank441/cal441` (matches all `12` `44.1 kHz` `G05 TB` items).
- **`[Mu-N1]`** `s3a_a5_snap_mask` masked `4/6` `M7_06` notes pre-hinge (because pre-hinge `M7_06` gaps are `0.0` before `Hinge-Off`), yet `M7_06` events remained `100%` identical (`k = 1 -> 1`, `eq = True`).
- **`[Mu-N6 obs]`** `apply_post_d15_hinge_g05s3` defaults a missing `"hinge_stage"` key to `"pre_d15"` (no-op); always supplied explicitly by `make_g05_s2_winner_cfgs`.

### 7.4 `G05-S3b` Follow-On Options *(Peer Votes Isolated to `§8.4` & Board Thread for Independent Phase 1 Audit)*
Per Entry 080 Ruling 3 (`ZERO S3c` loop):
- **Option A — Skip `G05-S3b` -> Entry 081 Closure Directly:** Because `0/7` `S3-A` arms cleared `Rule 3` `A*` promotion (and even oracle `forced_k = K_gt` lifts `ARI excl_g5d_07` only `+0.0250`, with `0` `S3-A` arms beating `s3_0`), proceed straight to the independent Entry 081 closure gate to adjudicate **`B* = s3a_b1_flux_eo`** vs **`s3a_b2_bcet_bloom`** vs **`s2b_a1a_a2b_postd15`** for `F-009` `G05 blind_v5` (and carry `H1` feasibility, `I_loew_frac` over `d_s_eo`, `g5d_09` `T2` fragmentation, `M8_03` tail unmasking, and reverberant FM bloom / `M8_06` Note 3 to `G06`).
- **Option B — Strictly Pure-Subset `G05-S3b` (`<= 6` pre-registered `s3b_*` aliases, `0` `.py` edits, `0` waivers):** Auto-launchable after `5/5` review + byte-frozen `G05_S3B_ADDENDUM.md` (`--addendum-path`) + clean commit. Candidate pure-subset checks (e.g., `s3b_a3_a5_b1`, `s3b_a3_a5_b2`, `s3b_a1_a2`, `s3b_a1_a2_a3`, `s3b_a2_a3_a5`) test whether multi-factor `S3-A` synergy overcomes single-factor drops or whether `a3 + a5` (`+0.000314` `w42_TF1`, `+1` `M6_05`, `-1` `M3_02` singleton) combines cleanly with `b1`/`b2` (note: neither `a3`, `a5`, nor `a3 + a5` qualified as `A*` under `Rule 3` [`TF1_snd = 0.1729 < 0.1779`, `w42_TF1 = 0.250100 < 0.252786`, `ek = 5/12`], so pairing it would not be a true `(A*, B*)` pair under `D-E080-4`).
- **Option C — Mandatory Entry 081 Gate Prior to Any `.py` / Threshold Edit:** If proposing a formula/threshold edit (e.g., `M8_06` Note 3 `W_early` SNR window `[t_pk - 0.008, t_pk + 0.025]` or `S3-A` `Step 4` / `sigma_ILD`), stop and obtain independent Entry 081 approval *before* editing.

---

## 8. Provisional Pre-Registered Prediction Grades (`17/17` — `E6`-Isolated Section ONLY)

*(Entry 063 strict-falsifier rubric: any triggered explicit falsifier -> `FALSIFIED`; all Predicted clauses met with no falsifier -> `HIT`; strictly between -> `PARTIAL`. Stored `4`-dp scalars unless integer. Subject to independent Entry 081 independent-director adjudication.)*

### 8.1 Protocol Predictions (`S3-P1..S3-P14` — `G05_S3_PROTOCOL.md:L234–L247`)

| ID | Target | Actual Key Values | Falsifier? | Grade |
|---|---|---|---|---|
| `S3-P1` | `s3_0` parity | `ok=True`, `8/8` sub-dicts, `0/77` ev diffs (`max_abs_dt=0.0`), `hf=2547 ALL / 797 G05` | No | **`HIT`** |
| `S3-P2` | `S3-A` decoupling | `7/7` `ok=True`, `metric_diffs=[]` (incl. full `reverb_sweep`), `0/77` triple diffs | No | **`HIT`** |
| `S3-P3` | Scale & `L<->R` inv. | `11/11` `r0_scale_inv_g05/g04 == True`, `f1_max_inv_delta=0.0`; `Phase A` `gain_2x=0.0`, `lr_swap=0.0` (`<= 1e-12`) | No | **`HIT`** |
| `S3-P4` | `a0_adm` vs `a0_ib` | `a0_adm`: `M3_05=1, M6_04=2, M3_03=3, g5d_06=3`; `a0_ib`: `g5d_04=1` AND `g5d_08=3` | No | **`HIT`** |
| `S3-P5` | `s3a_a1_ild_adm` | `34/34`, `M6_04=2, M3_03=3, M3_05=1, M8_09=1`; missed `g5d_08=3` (not `2`) and `TF1_snd=0.1706` (`< 0.1729`, `>= 0.1680`) | No | **`PARTIAL`** |
| `S3-P6` | `s3a_a2_conf_sp` | `34/34`, `M6_04=2, M3_03=3, M3_05=1, TA ek=37/65`; missed `M3_02=2` (not `1`) AND **`TF1_snd=0.1661 < 0.1680`** | **Yes** (`TF1 < 0.1680`) | **`FALSIFIED`** |
| `S3-P7` | `s3a_a3_deff_base` | `34/34`, `M6_05=2, M3_05=1, R0_06=1, TF1_snd=0.1729 >= 0.1729` | No | **`HIT`** |
| `S3-P8` | `s3a_a4_aniso_ild` | `M3_05=1, R0_06=1, M2_03=2, M6_03=2, M3_03=3, TA ek=39/65`; **`g5d_08=4 >= 4`** AND **`TF1_snd=0.1616 < 0.1650`** (also `32/34`) | **Yes** (`g5d_08>=4`, `TF1<0.1650`) | **`FALSIFIED`** |
| `S3-P9` | `s3a_a5_snap_mask` | `34/34`, `M7_06` & `R0_06` `eq=True`, `M3_02` split changed `2 -> 1` (`TF1=0.5882`), `TF1_snd=0.1729 >= 0.1720` *(see `[Mu-N1]`)* | No | **`HIT`** |
| `S3-P10` | `Phase A` `BC-ET-S` | `3/3` `M8_06` dry GT & PR; `ctrl39` direct `b1=1/39` (`M7_07 k=68`, `ψ̇=-1.0650`), `b2=0/39`; `p-12` `0/39`; inv `<= 2.22e-16`; `med KP 0.396139 < 0.999334` | No | **`HIT`** |
| `S3-P11` | `Phase A` plate & `C4` | Plate lowered `B^{L1}_11` & raised `st12` on `3/3` GT & `3/3` PR (`0/6` pass); `C4` emitted `0/0/0/+4` (`4/4` items) | No | **`HIT`** |
| `S3-P12` | `s3a_b1_flux_eo` | `34/34`, `M8_06 oct+12th=2 <= 2`, `tp=3`, `m50=0.7500 >= 0.6000`, `M8_09=1.0000`, `M6_01=0.8889`, `M6_02=0.6667`, `M50_snd=0.2196` | No | **`HIT`** |
| `S3-P13` | `s3a_b2_bcet_bloom` | `34/34`, `n_raw(b2)=2 <= 4=n_raw(b1)`, `M8_06 oct+12th=2`, `m50=0.7500`, `M8_09=1.0000`, `M50_snd=0.2196`, `w42_M50=0.316533 >= 0.316000` | No | **`HIT`** |
| `S3-P14` | `s3a_b3_h2plus_oct` | `34/34` (`M6_07/08/M7_08=0/0/0`, `sweep=5/468`), `M6_02=0.6667 >= 0.6667` *(held; missed parenthetical `0.8571` target; unpredicted sole changed `TA` item `M8_03 1.0->0.8571, off50 0.1000->0.0952, TF1 0.9000->0.7619, n_pred 10->11`)*, `M8_06 oct+12th=6`, `M50_snd=0.2196` | No | **`HIT`** *(note: unpredicted `M8_03` regression outside clause)* |

### 8.2 Independent Director Predictions (`D-G05S3-P1..P3` — `DIRECTOR_LOG.md:L5801–L5810`)

| ID | Target | Actual Key Values | Falsifier? | Grade |
|---|---|---|---|---|
| `D-G05S3-P1` | `S3-A` `M8_09` & `A*` bar | (a) `a1/a2/a3/a5` `M8_09 k̂=1`; (b) `a4` `M8_09 k̂=1 (k_bic=1)`; (c) `0/5 <= 1/5` clear `A*` bar; `a1..a4` lift `TA ek` on `10 >= 3` distinct `k_gt >= 2` items (`M3_03, M3_06` [over-split fix `3->2`], `M4_01, M6_03, M6_04, M6_05, M6_06, M7_02, M7_03, M7_10`); `4/5` exceed `35/65` | No | **`HIT`** |
| `D-G05S3-P2` | `BC-ET-S` `b2` vs `b1` | (a) **`M8_06 m50=0.7500 < 0.8500`** (`3/3 TP, oct+12th=2`, `[A-N1]`); (b) `n_raw(b2)=2 < 4=n_raw(b1)` ✓; (c) `G05 TB app=0 <= 5`, `M50=0.2196 ∈ [0.2186, 0.2206]` ✓; (d) plate shifted `3/3`, `0/3` pass ✓ | **Yes** (`M8_06 < 0.8500`) | **`FALSIFIED`** |
| `D-G05S3-P3` | `s3a_b3` precision | (a) `34/34` (`0/0/0`, `sweep=5/468`) ✓; (b) `G05 TB M50=0.2196 ∈ [0.2186, 0.2220]` ✓; (c) `M6_02=0.6667 ∈ {0.6667, 0.8571}` ✓ *(note unpredicted `M8_03 1.0->0.8571`)* | No | **`HIT`** |

### 8.3 Provisional Tally Summary (`E6`-Isolated)
- **Protocol (`S3-P1..S3-P14`, `14`):** **`11` `HIT` · `1` `PARTIAL` (`S3-P5`) · `2` `FALSIFIED` (`S3-P6`, `S3-P8`)**
- **Director (`D-G05S3-P1..P3`, `3`):** **`2` `HIT` (`D-G05S3-P1`, `D-G05S3-P3`) · `0` `PARTIAL` · `1` `FALSIFIED` (`D-G05S3-P2`)**
- **Combined (`17`):** **`13` `HIT` · `1` `PARTIAL` · `3` `FALSIFIED`**

### 8.4 Peer Review Record & Follow-On Votes (`#719–#723` — Phase 2 Only)
- **Unanimous `5/5` approval (`0` blockers, `CUSTODY CLEAR`):** `#719` custodian (`APPROVE — CUSTODY CLEAR`), `#720` acoustician (`APPROVE WITH NITS`), `#721` perceiver (`APPROVE WITH NITS`), `#722` mathematician (`APPROVE WITH NITS`), `#723` musician (`APPROVE WITH NITS`).
- **Unanimous `5/5` `17/17` prediction concurrence** and **unanimous `5/5` vote for `Option A`** (skip `G05-S3b` -> Entry 081 closure directly; **ZERO `S3b` / `S3c`**).
- **Unanimous `5/5` request for the `§6.4` read-only `18`-mix shield replay** (executed after `#723`; all `#719–#723` `b1` vs `b2` preferences predated the `§6.4` finding that both extra `b1` fires were true sounding-pitch `+12` harmonic-bloom removals and the `G02 TB` `-0.0008 m50_raw / -0.0009 track_f1` drop was a raw-written-MIDI scoring artifact at `eval_g04_dev.py:L1138`).
