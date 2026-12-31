# G06-H1-v7.3d (`V73D_D256_WET_DENSE_UNIV`) Exposure #8 Evaluation Protocol (v1.0)

## 1. Mandate, Offline Progression (`v7.3 -> v7.3b -> v7.3c -> v7.3d`), & `D-E119-G1` Gate (`27/27`)

Following Director Entry 119 (`G06-H1-v7.2` certified & byte-frozen as `Protocol S5` Branch 4 `NULL / REGRESSION vs H1_V6_MERGED_REF`, retaining `H1_V6_MERGED` `c0558bc5...` at `0.5814 M50 / 0.3647 Off50 / 0.6597 ARI / 31/60 ExK` as `G06 dev`-lead while preserving `v7.2`'s all-time clustering `0.7061 ARI / 41/60 ExK` and `66.8%` precision architecture; `blind_v6` strictly sealed `0 / False / 0`; `B3`/`D15` retained as sole official blind-confirmed champion) and Custodian `#1077` per-corpus disjointness clearance (`GuitarSet`, `URMP`, curated `MAESTRO v3.0.0`; `MusicNet` excluded from training, diagnostic-only; `Slakh2100` permanently rejected with `0` bytes):

- **Root-Cause Code & Data Repairs Executed Offline (`0` `G06 dev` Reads, `h1_v7_model.py` 100% Byte-Frozen `41ab21a3...`):**
  1. **Fixed `v7_data_lab.py:L418/421/502` silent role fallthrough:** `"slow_pad"` & `"comp"` previously fell into monophonic `"lead"`; `v73_data_lab.py` now renders true `"ultra_slow_pad"`, `"swell_pad"`, and `"chords"` with `dense_poly=True` + `bass_ref_notes` inside heavy DAW reverb (`RT60` up to `2.4 s`, `wet_db` up to `-3.5 dB`) & stereo chorus across both electronic and real-hybrid mixes.
  2. **Fixed `v7_real_corpus_loader.py:L175` preexisting-note silence poisoning:** keeps `is_preexisting=True` sustained spans so `y_fr[0:f_off, k] = 1.0` & `y_off` are properly supervised while masking boundary onset loss cleanly.
  3. **Fixed `MAESTRO CC 64` sustain pedal & real-stem offset/lag physics:** extends `MAESTRO` sounding offsets via `CC 64` (capped at `1.8 s`), aligns `GuitarSet` hexaphonic JAMS onset labels by measured `-10 ms` acoustic-energy offset (`med = -12.0 ms`, curing `v7.2`'s `+5.4 ms` VST lag), keeps crisp `w_fr_neg` (`4.0` synth/SF2, `3.4` URMP/MAESTRO, gentle `2.2` only on ringing plucked `GuitarSet`), and pools track embeddings strictly over active note body (`<= 1.2 s`) while skipping single-track `l_emb` clips.
  4. **Fixed pure-fundamental bright-formant octave-null supervision:** added `oct_ctrl_null` drills combining measured bright-overtone train `GeneralUser-GS` programs (`33` pure-f0 programs with `max(h2,h3,h4)-f0 >= +8 dB` plus vocal/choir/reed family) and universal physical asynchronous formant-bloom synthesis (`h2/h4` `+14..+22 dB > f0`, `15-85 ms` formant bloom, ensemble detuning), paired with boosted `oct_high` (`2.8%`) so true octave doubles stay intact.
- **Preserved Offline Negative Findings (`0` `G06 dev` Reads Spent on `v7.3`, `v7.3b`, or `v7.3c`!):**
  - `H1 v7.3` (`v73_offline_benchmark.json`, SHA `dc9d065b...`): `21/27` — exposed pipe-organ `16'` sub-octave bug in `OctNull_04`, `4.5 s` `CC 64` offset stretch, and `VS73` early `step 1500` freeze -> **HALTED AT OFFLINE GATE (`0` dev reads)**.
  - `H1 v7.3b` (`v73b_offline_benchmark.json`, SHA `52798c79...`, `3,500` steps): **`26/27`** — swept ALL `7/7` unseen suites on `M50`/`Off50`/`Fr100`/`ARI`/`lag`, failing ONLY `octFP = 2/6` (`OctNull_03` vocal-formant `+24` overtones) -> **HALTED AT OFFLINE GATE (`0` dev reads)**.
  - `H1 v7.3c` (`v73c_offline_benchmark.json` `1ecc6576...` & `v73c_last_offline_benchmark.json` `5fff8c00...`, `750`-step polish): **`26/27`** — halved `octFP 2 -> 1` (`OctNull_03` single note `conf 0.7736 -> 0.6623`) while pushing `WetDense7Plus`/`SlowSwell`/`RealHuman` to new highs -> **HALTED AT OFFLINE GATE (`0` dev reads)**.
- **Strict Non-Averaging `D-E119-G1` Offline Gate CLEARED (`27/27`, `ALL_PASS == True`) by `H1 v7.3d` (`h1_v73d_d256_best.pt`, `step 300`, within-train-domain `VS73` argmax `comp=0.7892`, SHA `310ea204...`, `v73d_offline_benchmark.json`, SHA `62e76f7d...`, `0` `G06 dev` reads, `0` `blind_v6` reads):**
  1. **`TimGM6mb_R24` (`n=24`, Unseen SF2):** `V6 0.8345 (Off 0.6343, Fr 0.8505, ARI 0.8758)` -> **`V7.3d 0.8507 (+1.62) | Off 0.6612 (+2.69) | Fr 0.8637 (+1.32) | ARI 0.8918 (+1.60) | ExK 17/23 | lag +0.65 ms`**.
  2. **`Dense4Trk_E09_16` (`n=8`, Unseen 4-Trk Hybrid):** `V6 0.7489 (Off 0.5438, Fr 0.8589, ARI 0.7262, ExK 4/8)` -> **`V7.3d 0.8120 (+6.31) | Off 0.5651 (+2.13) | Fr 0.8895 (+3.06) | ARI 0.8250 (+9.88) | ExK 7/8 | lag +0.20 ms`** (vs `V7.2 0.7472 / Off 0.5099 / Fr 0.8507`).
  3. **`E_pitched_01_12` (`n=12`, Unseen Dense Electronic):** `V6 0.9238 (Off 0.8412, Fr 0.9714, ExK 10/12)` -> **`V7.3d 0.9561 (+3.23) | Off 0.8692 (+2.80) | Fr 0.9860 (+1.46) | ARI 0.8696 | ExK 12/12 | lag +1.25 ms`**.
  4. **`SlowSwell_01_08` (`n=8`, Unseen `380-920 ms` Slow Pads):** `V6 0.8220 (Off 0.6478, Fr 0.9422, ARI 0.6776)` -> **`V7.3d 0.8596 (+3.76) | Off 0.6858 (+3.80) | Fr 0.9603 (+1.81) | ARI 0.6880 (+1.04) | ExK 7/8 | lag +0.20 ms`**.
  5. **`UnivPhys_01_12` (`n=12`, Unseen Bends/Rolls/IMD/Pumping):** `V6 0.8263 (Off 0.6386, Fr 0.9131, ExK 9/12)` -> **`V7.3d 0.8628 (+3.65) | Off 0.7058 (+6.72) | Fr 0.9411 (+2.80) | ARI 0.8856 | ExK 11/12 | lag +1.00 ms`**.
  6. **`RealHuman_01_16` (`n=16`, Unseen `GuitarSet 05`/`URMP 38..44`/`MusicNet test`/`MAESTRO val`):** `V6 0.7877 (Off 0.4434, Fr 0.8347, ARI 0.9044, ExK 7/16)` -> **`V7.3d 0.8781 (+9.04) | Off 0.7558 (+31.24) | Fr 0.9045 (+6.98) | ARI 0.9703 (+6.59) | ExK 12/16`**.
  7. **`WetDense7Plus_01_12` (`n=12`, Unseen Heavy-Wet `7+`-Voice Stress Suite):** `V6 0.6648 (Off 0.4309, Fr 0.8779, ARI 0.6575)` / `V7.2 0.6379 (Off 0.3790, Fr 0.8637)` -> **`V7.3d 0.6792 (+1.44 vs V6, +4.13 vs V7.2) | Off 0.4609 (+3.00 vs V6, +8.19 vs V7.2) | Fr 0.8988 (+2.09 vs V6, +3.51 vs V7.2) | ARI 0.7149 (+5.74 vs V6) | ExK 9/12 | lag +1.05 ms`**.
  8. **All 4 Unseen Safety Nulls (`V73_MERGED`, `V73_V31DEC`, & `V73_PASS1`):** **`swFP = 0/8`, `nzFP = 0/4`, `blmFP = 0/4`, `octFP = 0/6`** (vs `V7.2 octFP = 5/6`; unseen `OctNull_01..06` kept bit-exact immutable from `v7.3b` through `v7.3d`). Note: `h1_v73d_d256_last.pt` (`step 500`, `v73d_last_offline_benchmark.json`, SHA `84e0ee07...`) independently also clears **`27/27`** with `0/6` `octFP`, confirming stability across checkpoints without cherry-picking.
  - **7-Suite Unseen Macro Mean (`V6` -> `V7.2` -> `V7.3d best`):** `M50 0.8011 -> 0.8172 -> 0.8426 (+4.15 vs V6)`, `Off50 0.5971 -> 0.6242 -> 0.6720 (+7.49)`, `Fr100 0.8927 -> 0.9049 -> 0.9206 (+2.79)`, `ARI 0.7999 -> 0.8078 -> 0.8493 (+4.94)`.
  - **Causal `Pass 2 - Pass 1` Positive on ALL `7/7` Unseen Suites:** `TimGM +1.03`, `Dense4Trk +2.15`, `E_pitched +1.42`, `SlowSwell +1.84`, `UnivPhys +1.67`, `RealHuman +1.06`, `WetDense7Plus +1.53`.

**Core Scientific Hypothesis (`G06 dev` Exposure `#8`):** Keeping `StereoHarmNetV7Universal(d=256, h=8)` (`7.64M` params, `h1_v7_model.py` byte-frozen) strictly fixed while fixing the four primary-code data/supervision defects isolated in Entry 119 (`L418/421/502` wet-dense polyphony/slow-pad fallthrough, `L175` preexisting-note silence poisoning, `MAESTRO CC 64` + `GuitarSet -10 ms` lag + crisp post-offset weighting + active-body `<= 1.2 s` embedding pooling, and train-only bright-formant `oct_ctrl_null`) cures `v7.2`'s wet-dense recall collapse (`fn_truly_absent`, `pad_chords`, `poly_7plus`, `Sl_L`, `C_L`, `+5.4 ms` lag) AND `oct_ctrl_3_fp_ev = 1` while preserving or extending `v7.2`'s all-time clustering (`0.7061 ARI`, `41/60 ExactK`) to push `G06 dev` decisively above `H1_V6_MERGED` (`0.5814 M50`, `0.3647 Off50`, `0.6597 ARI`, `0.5108 TrkF1`, `31/60 ExactK`) at zero safety overrides.

## 2. Explicit Factor Comparison (`H1 v6.0` vs `H1 v7.2` vs `H1 v7.3d`)

| Factor | `H1 v6.0` (`h1_v6_universal_best.pt`) | `H1 v7.2` (`h1_v72_d256_best.pt`) | `H1 v7.3d` (`h1_v73d_d256_best.pt`) |
|---|---|---|---|
| Architecture & Params | `d=192, h=6` (`4.41M`), `18`-D emb | `d=256, h=8` (`7.64M`), `28`-D emb (`h1_v7_model.py`) | **IDENTICAL byte-frozen `h1_v7_model.py` (`41ab21a3...`)** |
| Wet-Dense / Slow-Pad Role Wiring | `v6` `ultra_slow_pad` + `chords` | Buggy `"slow_pad"`/`"comp"` -> mono `"lead"` | **Fixed `ultra_slow_pad`/`swell_pad`/`chords` + heavy DAW wet bus + stereo chorus** |
| Real Corpora Supervision & Lag | Zero external corpora | Raw JAMS (`+5.4 ms` VST lag), `L175` drop, no `CC 64` | **`GuitarSet -10 ms` aligned, `L175` `is_preexisting` kept, `MAESTRO CC 64 1.8 s`, crisp `w_fr_neg`, active-body `<= 1.2 s` emb pooling** |
| Bright-Formant Octave-Null Control | None | None (`oct_ctrl_3_fp_ev = 1`, `octFP = 5/6`) | **Train-only bright-SF2 + async formant-bloom `oct_ctrl_null` (`octFP = 0/6`, `27/27` `D-E119-G1`)** |
| Selection & Lineage | `4,000` steps (`VS6_01..30`) | `5,500` steps (`VS7_01..44`) | `v7.2` -> `v7.3b` (`3,500`) -> `v7.3c` (`750`) -> `v7.3d` (`500`, `best=300` on non-averaging `VS73_01..59`) |

## 3. Pinned Artifact Digests (Byte-Frozen Prior to Entry 120 Ratification)

| Artifact | SHA-256 |
|---|---|
| `studies/G06_H1_v7_real_stems_universal/h1_v7_model.py` (byte-frozen unchanged) | `41ab21a387f713b8d1b0e8af0efbb0378692ee8887dcc31054ecee480fba2c41` |
| `studies/G06_H1_v7_real_stems_universal/eval_g06_h1_v7.py` (reused frozen ref) | `1b8dec81021efae3d72777e07784606465c1cfc9a0589ecb5604bbbda6dddf9c` |
| `studies/G06_H1_v7_real_stems_universal/run_h1_v7/g06_h1_v7_results.json` (frozen `v7.2` ref) | `81ec27421f5bc8ae86d06da97be475e56aebec4b53d11a27b91f8cd30bcda3d9` |
| `studies/G06_H1_v7_real_stems_universal/run_h1_v7/g06_h1_v7_predictions.json` (frozen `v7.2` ref) | `77160ad0655e20f22ba9fde7132a586caef289d9c02b2209ad2376176cb2e8bb` |
| `studies/G06_H1_v73_wet_dense_universal/v73_data_lab.py` | `c25f98f12d24130060ca7d15c48782fdcf477c37b67c1d0a80a7129035220073` |
| `studies/G06_H1_v73_wet_dense_universal/train_h1_v73_offline.py` | `aa431d1a6e1aa8e57a989286c1dce12e9d6c34ff529586e402a34729546b70e8` |
| `studies/G06_H1_v73_wet_dense_universal/eval_v73_offline_suite.py` | `5c6c6cda5fabd3e9d14c1ab46a4566ddf883e23145d6cd6e8329b8d5212fa9c9` |
| `studies/G06_H1_v73_wet_dense_universal/train_v73_d256_log.json` | `e37565e0e9fa9ef60403e402e3b13f0d981ed38cad4f35448371be8a20e6db73` |
| `studies/G06_H1_v73_wet_dense_universal/v73_offline_benchmark.json` (`21/27`, halted offline) | `dc9d065bc37139482373a5bc7a7a996d470f320335faf123ce7f12f7e13920e3` |
| `studies/G06_H1_v73_wet_dense_universal/train_v73b_d256_log.json` | `cfbe963c80f15125f3e60d245bab3cd33ef9a26e8f165b4cf29215b5c3561626` |
| `studies/G06_H1_v73_wet_dense_universal/v73b_offline_benchmark.json` (`26/27`, halted offline) | `52798c79eb1aab9499460b44612c77017bf2c0a7919388a2842d7cad2d9db208` |
| `studies/G06_H1_v73_wet_dense_universal/train_v73c_d256_log.json` | `3f670cdec4f169e786bdd17c804e2fefdd5aac5268b59ccd5e3c1e321aea4e17` |
| `studies/G06_H1_v73_wet_dense_universal/v73c_offline_benchmark.json` (`26/27`, halted offline) | `1ecc65760051eed3ad1854f617dbc6a29be449d8a39723bf9822739dfd344191` |
| `studies/G06_H1_v73_wet_dense_universal/v73c_last_offline_benchmark.json` (`26/27`, halted offline) | `5fff8c00b6c5d2286a05c2006fd9c256b5083f04270f41d2718ee0fed0ea6719` |
| `studies/G06_H1_v73_wet_dense_universal/train_v73d_d256_log.json` (`step 300` best) | `0d06d8b9c00839cfdd136a6c11c797ab0cc971e2dc121b83030d33399c2de614` |
| `studies/G06_H1_v73_wet_dense_universal/v73d_offline_benchmark.json` (`27/27 ALL_PASS`) | `62e76f7d7cfe5505579dae7617b77870ce6debd656a3e5869704214eaa28837f` |
| `studies/G06_H1_v73_wet_dense_universal/v73d_last_offline_benchmark.json` (`27/27 ALL_PASS`) | `84e0ee071ceda1be2f16c61fdfc8bba5cf759f8d67194cd30bd169d4089faab5` |
| `studies/G06_H1_v73_wet_dense_universal/h1_v73d_d256_best.pt` (gitignored, `41,520,587 B`, `step 300`) | `310ea2047468df43ee4422639a1760eb4798f952f13833522e0b2ec85fa24484` |

## 4. Pre-Registered Experimental Arms (Single `G06 dev` Pass, `--workers 4`, `13` Arms)

All `13` arms are evaluated identically on all `209` `G06 dev` temporal items (`60` TB mixes, `77` `TA10`, `72` reverb-sweep) with zero reads of external corpora or `blind_v6`:
1. **`B3_REF`** (`0.2904 / 0.2448`), 2. **`H1_V2_MONLY_REF`** (`0.5105`), 3. **`H1_V31_MERGED_REF`** (`0.4901`), 4. **`H1_V4_MERGED_REF`** (`0.5112`), 5. **`H1_V51_MERGED_REF`** (`0.5598`), 6. **`H1_V6_MERGED_REF`** (current `G06 dev`-lead: `0.5814 / 0.4807 / 0.3647 / 0.6597`), 7. **`H1_V72_MERGED_REF`** (previous `d=256` Exposure `#7`: `0.5668 / 0.4552 / 0.3270 / 0.7061 / 41/60 ExK`).
8. **`H1_V73_MERGED`** (Primary: `V73D_D256_WET_DENSE_UNIV` Pass-2 + `v6` sustained-body slow-swell decoder + `E105-R1/R2`).
9. **`H1_V73_V31DEC_MERGED`** (Zero-extra-pass `1`-factor decoder ablation: exact same Pass-2 probs + byte-frozen `v3.1` decoder).
10. **`H1_V73_PASS1_MERGED`** (Zero-extra-pass internal Pass-1 causal ablation + `v6` decoder).
11. **`H1_V73_RAW`** (`E105-R2` `use_merge=False`, `0.0` note drift vs `H1_V73_MERGED`).
12. **`H1_V73_S3XC2`** (Stripped `H1_V73_MERGED` notes + byte-frozen `S3X-C2`, `0.0` drift).
13. **`H1_V73_D15`** (Stripped `H1_V73_MERGED` notes + byte-frozen `D15`, `0.0` drift).

## 5. Exhaustive Pre-Registered Decision Rules (Gap-Free Against `H1_V6_MERGED_REF`, Exposure `#8`)

Because `H1` lineage has prior dev exposures (`E105-R5`), **no unseen generalization claim or automatic official champion promotion** follows from `G06 dev` alone. `B3` (`18acc5df...`) / `D15` (`cc7f49fa...`) remain sole official champion/baseline until blind-confirmed promotion (`blind_v6 = 0 / False / 0`, `D-E086-5` vault `DEFERRED`). Let `pv6 = paired_det["H1_V73_MERGED_vs_H1_V6_MERGED_REF"]["all_60"]`.

### Material Regression Override (Forces `NULL / REGRESSION` Regardless of `M50`)
Any of the following forces `NULL / REGRESSION` (retaining `H1_V6_MERGED` as `dev`-lead):
- `E105-R1` or symmetry failure (`same_pitch_overlaps > 0`, `short_lt_40ms > 0`, `nonpos_dur > 0`, `digital_silence > 0`, `r0_scale_max_note_diff > 0.0`, `swap_max_note_diff > 0.0`, or `swap_min_clust_ari < 1.0`);
- `det_ctrl["H1_V73_MERGED"]["ta10"] < 0.9061` (`v6` `0.9261 - 0.02`);
- `sweep_rest_fp > 1`, `oct_ctrl_3_fp_ev > 0`, any `rest_*` FP `> 0`, or `m7_06_tp < 6`;
- `clust_paired["H1_V73_MERGED_vs_H1_V6_MERGED_REF"]["all_60"]["ari_snd"]["mean_diff"] < -0.0250` (i.e. `ARI < 0.6347`).

### Mutually Exclusive Outcome Branches (Given Zero Material Regressions)
1. **Breakthrough Leap (`>= 0.6300`):** `H1_V73_MERGED` achieves `all_60 M50_snd >= 0.6300` (`pv6["m50_snd"]["p1_t"] < 0.005`), `all_60 Off50_snd >= 0.4000`, `ARI >= 0.6800`, AND improves `ExactK` & `oversplit_sum_ratio` over `H1_V73_RAW` -> certify Entry 121, supersede `H1_V6_MERGED` as `G06 dev`-lead, and present user with `D-E086-5` vault + `blind_v6` confirmation gate or Step 3 bridge.
2. **Solid Multi-Axis Gain (`>= 0.6050`):** `H1_V73_MERGED` beats `H1_V6_MERGED_REF` with `all_60 M50_snd >= 0.6050` (`pv6["m50_snd"]["mean_diff"] >= +0.0236`, `pv6["m50_snd"]["p1_t"] < 0.01`), `all_60 Off50_snd >= 0.3800`, `ARI >= 0.6700`, AND improves `ExactK` & `oversplit_sum_ratio` over `H1_V73_RAW` -> certify Entry 121, supersede `H1_V6_MERGED` as `G06 dev`-lead, and execute zero-audio autopsy for next step.
3. **Marginal Gain:** `pv6["m50_snd"]["mean_diff"] > 0.0` (beats `v6`'s `0.5814`), zero material regressions, but does NOT meet **Solid** -> certify Entry 121 and run zero-audio causal autopsy before deciding next step.
4. **Null / Regression vs `v6.0`:** `pv6["m50_snd"]["mean_diff"] <= 0.0` OR any Material Regression Override triggers -> certify Entry 121 negative finding cleanly and retain `H1_V6_MERGED` as `dev`-lead.
- **No `blind_v6` opening is authorized by this protocol.**
