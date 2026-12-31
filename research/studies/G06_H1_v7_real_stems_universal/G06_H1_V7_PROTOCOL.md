# G06-H1-v7.2 (`V72_D256_REAL_UNIV`) Exposure #7 Evaluation Protocol (v1.0)

## 1. Mandate, Custodian Custody Clearance, Offline Progression (`v7.0 -> v7.1 -> v7.2`), & `D-E117-G1` Gate

Following Director Entry 117 (`G06-H1-v6.0` certified & byte-frozen as the new `G06 dev`-leading candidate under `D-E117-1` at `0.5814 M50`, `0.3647 Off50`, `0.6597 ARI`, `0.5108 TrkF1`, `31/60 ExactK`, `0.9261 TA10`, `0` rest/sweep/oct3/R1 faults; `blind_v6` strictly sealed `0 / False / 0`; `B3`/`D15` retained as sole official blind-confirmed champion) and Custodian `#1077` per-corpus disjointness clearance under `D-E117-3`:

- **Custodian `#1077` Per-Corpus Disjointness Enforcement (`D-E117-3`, ZERO Leakage):**
  - **`DISJOINT CLEAR` & Staged Strictly Outside OneDrive & Git at `<USER_HOME>\r71_external_corpora_h1v7\` (`C:` free `>= 58 GB >> 30 GB` floor):** `GuitarSet` (`360` mic + `360` pickup real acoustic guitar stems, `600` train / `120` unseen player `05` val), `URMP` (`149` dry orchestral stems across `13` instruments, `37` train / `7` unseen `4-5`-inst val ensembles; `.mp4` videos excluded), `MAESTRO v3.0.0` curated (`16` Disklavier concert pianos via HTTP-Range, `0.431 GB`), and `MusicNet` curated (`103` WAVs incl. `10/10` test + `330` CSV labels; excluded from training in `v7.2` after proving its DTW score-alignment jitter degraded performance, kept strictly as read-only diagnostic test readout).
  - **`REJECT` (ZERO bytes ever downloaded):** `Slakh2100`.
- **Preserved Offline Negative Findings (`0` `G06 dev` Reads Spent on `v7.0` or `v7.1`!):**
  - `H1 v7.0` (`d=192`, `14%` `v6` share, `v70_offline_benchmark.json` `c39d4d7f...`): jumped `+7.08 pts` on `RealHuman_01..16` (`0.7877 -> 0.8585`, `ExK 16/16`), but `7x` `v6` dilution dropped `TimGM6mb -4.90`, `Dense4Trk -7.55`, `SlowSwell -8.88`, `UnivPhys -7.72` -> **HALTED AT OFFLINE GATE (`0` dev reads)**.
  - `H1 v7.1` (`d=192`, balanced `50%` `v6` share, `v71_offline_benchmark.json` `81bc36a4...`): recovered `+4.41..+7.90 pts` across `v6` suites while holding `RealHuman = 0.8585`, yet per-corpus audit proved noisy DTW `MusicNet` training labels degraded `MusicNet` itself (`0.655 -> 0.644`) while clean `GuitarSet (+5.8)`, `URMP (+8.2)`, and `RealDuo (+8.4)` climbed -> **HALTED AT OFFLINE GATE (`0` dev reads)**.
- **Zero-Leakage Offline 7-Suite Gate CLEARED by `H1 v7.2` (`d_model=256, n_heads=8`, `7,642,719` params, clean-label real corpora ONLY, `v7_offline_benchmark.json`, SHA `6cf6e226...`, `0` `G06 dev` reads, `0` `blind_v6` reads):**
  1. **`RealHuman_01..16` (Unseen `GuitarSet 05`, `URMP 38..44`, `MusicNet test`, `MAESTRO val`):** `V6 0.7877` (`Off 0.4434`, `ARI 0.9044`, `ExK 7/16`) -> **`V7.2 0.8837` (`+9.60 FULL PTS`, `Off 0.7626 [+31.92]`, `Fr100 0.9140 [+7.93]`, `ARI 0.9648 [+6.04]`, `ExK 13/16`)**.
  2. **`UnivPhys_01..12` (Unseen Bends, Rolls, Overdrive/IMD, Pumping, Repeats, Distractors, `+-30 ct`):** `V6 0.8263` (`Off 0.6386`, `ExK 9/12`) -> **`V7.2 0.8495` (`+2.32 PTS`, `Off 0.6600 [+2.14]`, `Fr100 0.9182`, `ExK 10/12`)**.
  3. **`E_pitched_01..12` (Unseen Dense Electronic):** `V6 0.9238` (`Off 0.8412`, `ARI 0.8532`) -> **`V7.2 0.9344` (`+1.06 PTS`, `Off 0.8487`, `Fr100 0.9784`, `ARI 0.8549`)**.
  4. **`TimGM6mb R01..R24` (Unseen Multi-Sampled SoundFont 2):** `V6 0.8345` (`Off 0.6343`, `Fr100 0.8505`, `ARI 0.8758`) -> **`V7.2 0.8440` (`+0.95 PTS`, `Off 0.6427`, `Fr100 0.8592`, `ARI 0.8755`)**.
  5. **`SlowSwell_01..08` (Unseen `380-920 ms` Buried Slow Pads):** `V6 0.8220` (`Fr100 0.9422`) -> **`V7.2 0.8284` (`+0.64 PTS`, `Fr100 0.9499`)** *(honest watchpoint: `SlowSwell ARI` `0.6776 -> 0.6525`)*.
  6. **`Dense4Trk E09..E16` (Unseen Dense 4-Track Hybrid):** `V6 0.7489` (`R 72.2%`, `ARI 0.7262`, `ExK 4/8`) -> **`V7.2 0.7472`** *(honest micro-tie `-0.0017`, while `Rec 72.2% -> 73.2%`, **`ARI 0.7262 -> 0.7648 [+3.86 PTS]`**, `ExK 4 -> 5/8`)*.
  7. **Safety Nulls (`ReverbRest E17..E24` & `NoiseNull_01..04`):** **`swFP = 0 / 8`** AND **`nzFP = 0 / 4`** across `V7.2`, `V7.2_V31DEC`, and `V7.2_PASS1`.
  - **6-Suite Unseen Macro Mean:** `M50 0.8239 -> 0.8479 (+2.40 pts)`, `Off50 0.6249 -> 0.6751 (+5.02 pts)`, `Fr100 0.8951 -> 0.9117 (+1.66 pts)`, `ARI 0.8237 -> 0.8344 (+1.07 pts)`.
  - **Causal `Pass 2 - Pass 1` Positive on ALL `6/6` Suites:** `TimGM +0.99`, `Dense4Trk +1.02`, `E_pitched +0.70`, `SlowSwell +2.64`, `UnivPhys +2.77`, `RealHuman +0.62`.

**Core Scientific Hypothesis (`G06 dev` Exposure `#7`):** Combining (1) clean millisecond-exact real human performances (`GuitarSet` + `URMP` 13 orchestral instruments + `MAESTRO` Disklavier, excluding noisy DTW `MusicNet`), (2) `8` new FFT-audited modern electronic DAW synth archetypes + Entry 117 drills (`sustain_glue`, `oct_high`, `bloom_null`), (3) multi-scale `+-40 / +-80 / +-240 / +480 ms` slopes + exact `L <-> R` EVEN stereo-octave pan-disagreement Pass-2 fusion (`pan_disagree_oct`), and (4) `1.73x` model capacity (`d_model=256, n_heads=8`, `7.64M` params, `28`-D equivariant track embeddings) lifts `G06 dev` decisively above `H1_V6_MERGED` (`0.5814 M50`, `0.3647 Off50`, `0.6597 ARI`, `0.5108 TrkF1`, `31/60 ExactK`) while resolving Entry 117 counterexamples (`fn_octave_pm12 924`, `fn_sustain_glue 819`, `high_84_108 0.5730`, `4trkARI 0.5554`, `bloom_m8_06 1`, `electronic_synth 46.5%`, `pad_chords 28.1%`) at zero safety overrides.

## 2. Explicit Factor Comparison (`H1 v6.0` vs `H1 v7.2`)

| Factor | `H1 v6.0` (`h1_v6_universal_best.pt`) | `H1 v7.2` (`h1_v72_d256_best.pt`) |
|---|---|---|
| Slopes (`c^0` & `L <-> R` exact) | `24`-ch (`+-80`, `+-240 ms`) | **`42`-ch (`+-40`, `+-80`, `+-240`, `+480 ms`)** |
| Pass-2 Fusion | `64` res + `4` scalar state (`H_cast_other`) | **`64` res + `10` physics state (incl. exact `L <-> R` EVEN stereo-octave `pan_dis_m12/m19`, `p_fr1[k+-12]`, `fast_flux_k`)** |
| Backbone Capacity & Track Emb | `d=192, h=6` (`4.41M`), `18`-D (`10+8`) | **`d=256, h=8` (`7.64M`), `28`-D (`16+12`)** |
| Training Corpora | Zero external (`GeneralUser-GS` + `12` synths) | **`50%` `v6`+SF2 + `24%` clean real (`GuitarSet`+`URMP`+`MAESTRO`, `0` `MusicNet` train, `0` `Slakh2100`) + `16%` `20` synths + `10%` Entry 117 drills** |
| Budget & Selection | `4,000` steps (`best=3800` on `VS6_01..30`) | `5,500` steps (`best=5250` on balanced `VS7_01..44`, `ExK=34/34`, `rest/nz/blm=0/0/0`) |

## 3. Pinned Artifact Digests (Byte-Frozen Prior to Entry 118 Ratification)

| Artifact | SHA-256 |
|---|---|
| `studies/G06_H1_v7_real_stems_universal/ingest_cleared_corpora_v7.py` | `574d687ac030b346d81459e9efcd957223541d77f14472087c8ec52ddc88b758` |
| `studies/G06_H1_v7_real_stems_universal/v7_real_corpus_loader.py` | `0d6e88e35c72238e852fec78e1e3497884b46804016670e12a4d79333d0d9ef3` |
| `studies/G06_H1_v7_real_stems_universal/v7_data_lab.py` | `5675cf5afee79cac3e536c9d8af49ec0562b1de770f062ce655e80c073408d1c` |
| `studies/G06_H1_v7_real_stems_universal/h1_v7_model.py` | `41ab21a387f713b8d1b0e8af0efbb0378692ee8887dcc31054ecee480fba2c41` |
| `studies/G06_H1_v7_real_stems_universal/train_h1_v7_offline.py` | `dbf125dd979099d78d90f19c106a4b93c86227ea1a7bf4aa73f3e4e98895e9de` |
| `studies/G06_H1_v7_real_stems_universal/eval_v7_offline_suite.py` | `f3dd8f3fb1e9c3ccb6bf42bc874d180ccce2985791337bb548db0191b4a6a9c3` |
| `studies/G06_H1_v7_real_stems_universal/train_v72_d256_log.json` | `86f4c94bfa971bb4174110511de75a653bdb49e12b8219949a78db827fcab604` |
| `studies/G06_H1_v7_real_stems_universal/v7_offline_benchmark.json` | `6cf6e2260cc15042891193fc30cf7646ce44b9e89983873cfad8080a43bd4d08` |
| `studies/G06_H1_v7_real_stems_universal/v70_offline_benchmark.json` | `c39d4d7f75d3b3041471b6706f4af901958b8eedcea2c44af4c2e59eb6c6e965` |
| `studies/G06_H1_v7_real_stems_universal/v71_offline_benchmark.json` | `81bc36a4101c453e79ae84e697b4b9ff79dbb360bc5aa1e828457d6169ffcd88` |
| `studies/G06_H1_v7_real_stems_universal/h1_v72_d256_best.pt` (gitignored, `41,519,715 B`, `step 5250`) | `4a8583b6bc87a15e03e7ddc5541c7d10299025cde540d4c1c931f748adc57b4b` |
| `studies/G06_H1_v6_universal_leap/eval_g06_h1_v6.py` (reused frozen ref) | `214593ee442c8914236bf1d2056c50c3305ae43d7e6db99b5dea9869888733e4` |
| `studies/G06_H1_v6_universal_leap/run_h1_v6/g06_h1_v6_results.json` (frozen `v6.0` ref) | `8bacab26bf087593846229d4e793429a6158669cc06ad059de25431556d9d7f1` |
| `studies/G06_H1_v6_universal_leap/run_h1_v6/g06_h1_v6_predictions.json` (frozen `v6.0` ref) | `7400faef32bb0637886d2bcb73f3b742782d3bd0172cd00fdb5c828c375f0bae` |

## 4. Pre-Registered Experimental Arms (Single `G06 dev` Pass, `--workers 4`, `12` Arms)

All `12` arms are evaluated identically on all `209` `G06 dev` temporal items (`60` TB mixes, `77` `TA10`, `72` reverb-sweep) with zero reads of external corpora or `blind_v6`:
1. **`B3_REF`** (`0.2904 / 0.2448`), 2. **`H1_V2_MONLY_REF`** (`0.5105`), 3. **`H1_V31_MERGED_REF`** (`0.4901`), 4. **`H1_V4_MERGED_REF`** (`0.5112`), 5. **`H1_V51_MERGED_REF`** (`0.5598`), 6. **`H1_V6_MERGED_REF`** (current `G06 dev`-lead: `0.5814 / 0.4807 / 0.3647 / 0.6597`).
7. **`H1_V72_MERGED`** (Primary: `V72_D256_REAL_UNIV` Pass-2 + `v6` sustained-body slow-swell decoder + `E105-R1/R2`).
8. **`H1_V72_V31DEC_MERGED`** (Zero-extra-pass `1`-factor decoder ablation: exact same Pass-2 probs + byte-frozen `v3.1` decoder).
9. **`H1_V72_PASS1_MERGED`** (Zero-extra-pass internal Pass-1 causal ablation + `v6` decoder).
10. **`H1_V72_RAW`** (`E105-R2` `use_merge=False`, `0.0` note drift vs `H1_V72_MERGED`).
11. **`H1_V72_S3XC2`** (Stripped `H1_V72_MERGED` notes + byte-frozen `S3X-C2`, `0.0` drift).
12. **`H1_V72_D15`** (Stripped `H1_V72_MERGED` notes + byte-frozen `D15`, `0.0` drift).

## 5. Exhaustive Pre-Registered Decision Rules (Gap-Free Against `H1_V6_MERGED_REF`, Exposure `#7`)

Because `H1` lineage has prior dev exposures (`E105-R5`), **no unseen generalization claim or automatic official champion promotion** follows from `G06 dev` alone. `B3` (`18acc5df...`) / `D15` (`cc7f49fa...`) remain sole official champion/baseline until blind-confirmed promotion (`blind_v6 = 0 / False / 0`, `D-E086-5` vault `DEFERRED`). Let `pv6 = paired_det["H1_V72_MERGED_vs_H1_V6_MERGED_REF"]["all_60"]`.

### Material Regression Override (Forces `NULL / REGRESSION` Regardless of `M50`)
Any of the following forces `NULL / REGRESSION` (retaining `H1_V6_MERGED` as `dev`-lead):
- `E105-R1` or symmetry failure (`same_pitch_overlaps > 0`, `short_lt_40ms > 0`, `nonpos_dur > 0`, `digital_silence > 0`, `r0_scale_max_note_diff > 0.0`, `swap_max_note_diff > 0.0`, or `swap_min_clust_ari < 1.0`);
- `det_ctrl["H1_V72_MERGED"]["ta10"] < 0.9061` (`v6` `0.9261 - 0.02`);
- `sweep_rest_fp > 1`, `oct_ctrl_3_fp_ev > 0`, any `rest_*` FP `> 0`, or `m7_06_tp < 6`;
- `clust_paired["H1_V72_MERGED_vs_H1_V6_MERGED_REF"]["all_60"]["ari_snd"]["mean_diff"] < -0.0250` (i.e. `ARI < 0.6347`).

### Mutually Exclusive Outcome Branches (Given Zero Material Regressions)
1. **Breakthrough Leap (`>= 0.6300`):** `H1_V72_MERGED` achieves `all_60 M50_snd >= 0.6300` (`pv6["m50_snd"]["p1_t"] < 0.005`), `all_60 Off50_snd >= 0.4000`, `ARI >= 0.6650`, AND improves `ExactK` & `oversplit_sum_ratio` over `H1_V72_RAW` -> certify Entry 119, supersede `H1_V6_MERGED` as `dev`-lead, and advance directly to Step 3 (patch-indexing / synth bridge) or user-authorized `D-E086-5` vault + `blind_v6` gate.
2. **Solid Multi-Axis Gain (`>= 0.6050`):** `H1_V72_MERGED` beats `H1_V6_MERGED_REF` with `all_60 M50_snd >= 0.6050` (`pv6["m50_snd"]["mean_diff"] >= +0.0236`, `pv6["m50_snd"]["p1_t"] < 0.01`), `all_60 Off50_snd >= 0.3800`, AND improves `ExactK` & `oversplit_sum_ratio` over `H1_V72_RAW` -> certify Entry 119, supersede `H1_V6_MERGED` as `dev`-lead, and execute zero-audio autopsy for next step.
3. **Marginal Gain:** `pv6["m50_snd"]["mean_diff"] > 0.0` (beats `v6`'s `0.5814`), zero material regressions, but does NOT meet **Solid** -> certify Entry 119 and run zero-audio causal autopsy before deciding next step.
4. **Null / Regression vs `v6.0`:** `pv6["m50_snd"]["mean_diff"] <= 0.0` OR any Material Regression Override triggers -> certify Entry 119 negative finding cleanly and retain `H1_V6_MERGED` as `dev`-lead.
- **No `blind_v6` opening is authorized by this protocol.**
