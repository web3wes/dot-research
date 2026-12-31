# G06-H1-v3 Dev-Informed Multi-Physics Domain-Bridge Evaluation Protocol (v1.0)

## 1. Mandate, Scope, and Entry 105 Compliance (`E105-R1..R7`)

Following Director Entry 105 (`G06-H1` certified `STRONG TRANSFER`, `H1 v2` measured-only `all_60 M50 = 0.5105`, `g06_18 M50 = 0.4310`, `Off50 = 0.2889`, `ARI = 0.6570`, `60/0/0` vs `B3`), the user's explicit Ruling 5 choice (**Option (b)**: keep `blind_v6` sealed at `0 / False / 0`, execute `E105-R6` zero-new-inference diagnosis first, and train `H1-StereoHarmNet v3` toward `80-95%+` before spending `blind_v6`), and committed diagnosis `E105_R6_DIAGNOSIS.md` (`a8e226b7...`), this protocol pre-registers a **single dev-informed (`E105-R5`) `G06 dev`-ONLY CPU evaluation** of **`H1-StereoHarmNet v3`**.

### Explicit Binding Requirement Compliance (`E105-R1..R7`)
1. **`E105-R1` (Deterministic Structural Invariants):** Post-rounding deterministic clamping enforces `same_pitch_overlaps == 0`, `short_lt_40ms == 0`, and `nonpos_dur == 0`, verified both by `ST-1` against frozen `eval_g04_dev._same_pitch_overlaps_and_dur` on synthetic audio and by hard assertions in `run_dev_eval`.
2. **`E105-R2` (Track Count & `1`-Factor Contrast):** Adds an explicit deterministic merge and `K`-estimation stage (small outlier-cluster absorption plus normalized centroid-cosine merging) in `cluster_embeddings_v3`, paired with an exact `1`-factor contrast `H1_V3_MERGED` vs `H1_V3_RAW` on bit-identical notes (`max_event_metric_delta == 0.0`). Emits `ExactK`, `k_hat` histogram, `mean_k_hat / mean_k_gt`, `oversplit_sum_ratio`, `oversplit_mean_ratio`, `mean_abs_k_err`, `TrackF1`, and `ARI` side by side.
3. **`E105-R3` (Principle-8 Cut-Out):** Uncalibrated inferred layer permanently cut; `H1 v3` ships strictly **measured-only** (`0` inferred notes).
4. **`E105-R4` (Untouched Held-Out Synthetic Test Suite):** Training selection uses `Selection Dev Suite S01..S24` (seeds `19001..19024`, `1,429` notes) ONLY. Final synthetic generalization is measured strictly ONCE on untouched `Held-Out Test Suite H01..H24` (seeds `99001..99024`, never imported by `train_h1_v3.py`) and reported separately in Section 4.
5. **`E105-R5` (Dev-Informed Discipline):** Every `v3` `G06 dev` metric is explicitly tagged **`dev-informed`**. Every physics and architecture upgrade traces directly to a measured stratum in `E105_R6_DIAGNOSIS.md` (Section 2 below), with zero song-specific tuning and `0` real recordings used in training.
6. **`E105-R6` (Zero-New-Inference Diagnosis):** Completed and committed prior to `v3` design (`E105_R6_DIAGNOSIS.md`, `e105_r6_autopsy.json`, `e105_r6_uncollided_f5.json`, separating `~80-85%` synthesis/clock mismatch from two verified `[D-H1-F5]` frontend limits).
7. **`E105-R7` (`E105-G1` Governance):** Every `v3` source file, protocol, evaluator, and checkpoint is byte-frozen and committed/pushed BEFORE Entry 106 ratification. Zero edits to model or evaluator after ratification without an explicit Director delta check. Worker count fixed at `--workers 8`.

### Hard Custody & Execution Invariants
- **Strictly `G06 dev` ONLY:** `blind_v6` stays sealed (`opened = 0`, `permanently_retired = False`, `retries = 0`, `topup_used = 0`). Zero reads of `G01..G05` retired blinds, private custody partitions, separator/expansion banks, `AB-Lab`, or `immutable_export`.
- **100% Zero-Leak Procedural Training (`0` File Reads):** `synth_lab_v3.py` imports exclusively pure Python/math/NumPy/SciPy (`0` audio file I/O, `0` real recordings, `0` external synth renders, `0` `G01..G06` dev or blind audio).
- **Exact Physical Symmetries:** Exact `c^0` gain invariance (`0.5x == 2.0x`, digital silence -> `[]`), exact `L <-> R` Siamese equivariance for notes (`0.0` drift) and track partitions (`ARI == 1.0`), native `44.1 / 48.0 kHz` analytical front-end.
- **CPU-Only Deterministic Eval:** `CUDA_VISIBLE_DEVICES=-1`, `PYTHONDONTWRITEBYTECODE=1`, `python -u -I -B`, `torch.set_num_threads(1)`, `--workers 8`, `21`-event OS audit hook, `PRE == POST` SHA-256 verification across all frozen anchors plus `H1 v2` and `H1 v3` receipts, atomic `coordination/board.json` `cpu` lock/verbatim restore, and `0` `__pycache__` across all `8` watched trees.

## 2. Physics-Principled Upgrades Mapped 1-to-1 to `E105-R6` Strata (`E105-R5`)

| Upgrade Module | Physics / Architecture Change | Motivating `E105-R6` Stratum (Zero Song Tuning) |
|---|---|---|
| `stereo_frontend_v3.py` | Widen log-power compression from `log1p(S0 * 1e4)` (`-40 dB` knee) to **`log1p(S0 * 1e7)` (`-70 dB` knee)** + add exact `c^0`/`L <-> R`-invariant **local spectral prominence** (`log_s0 - local_avg_25`) | `[D-H1-F5]` dynamic-range limit: `25%+` of `fn_absent` sit at `-52.5..-68.0 dB` relative to loudest concurrent note |
| `stereo_frontend_v3.py` | Extend harmonic gatherer from `h = 0.5, 1..8` (`336` bins) to **`h = 0.5, 1..12` (`354` bins)** with IEEE-754 commutative RMS & identical-shape L/R STFT | `[D-H1-F5]` upper-harmonic limit: `6.8-8.0%` (`215` missed notes) weak in uncollided `h = 1..8` yet strong (`>= 6 dB`) in `h = 9..16` |
| `synth_lab_v3.py` | **Fix onset clock bug:** train targets at true MIDI key-down (`onset_s = on_s`, `0 ms` lag) instead of `-6 dB` half-peak lag (`+75..+210 ms` late) | Smoking Gun #1: `1,378` lag FNs + `1,378` lag FPs (`29.7%` of all FNs, `pad_chords 38.2%` lag, `Sl_L 21.5%` recall) |
| `synth_lab_v3.py` | Calibrate weak-fundamental prior (`35%` down to `-18 dB` -> **`8%` mild `-5..-11 dB`**) + add `sub_oct_linked` (`16'+8'`) family | Smoking Gun #2: `1,403` harmonic ghost FPs (`642` `-12` sub FPs, `813` on `faithful_0`), `428` `-12` octave FNs, `octave_doubled_0_m12 29.8%` |
| `synth_lab_v3.py` | Add `supersaw_pad`, `pwm_strings`, `resonant_body_ir` (`16` total pure-math families), `4` attack shapes up to `600 ms`, `poly = 1..14` (`75.8%` `poly >= 6`), dense same-pitch re-strikes, `-20..+4 dB` track spread, `2`-band `RT60 0.4-3.8 s` reverb, deep vibrato/rotary/chorus/LFO wobble, `6.0 s` windows | `poly_7plus` (`53.6%` of GT, `44.3%` recall), `fn_sustain_glue` (`1,038` FNs = `22.4%`), slow pad/string synthesis gap (`21.2%`), reverb/vibrato FPs (`1,177` FPs) |
| `h1_v3_model.py` + `train_h1_v3.py` | Scale to `4.52M` params (`d_model=224, n_heads=8`, `6` Axial blocks `[d=1/4/12 + 3 BiGRUs]`), `2.5x/2.0x` hard-negative harmonic-ghost loss (`-12, +12, +19, +24`), `2.0x` re-attack boost, `1.8x` slow-attack boost, compact `[0.15, 0.90]` embedding margin, `E105-R1` post-rounding clamps, `E105-R2` explicit merge/`K`-estimator | Eliminates `694` `v2` overlaps, fixes `0/60` `ExactK` (`2.06x` over-split), suppresses harmonic ghosts and vibrato retriggers while sharpening re-attacks |

## 3. Pinned Artifact Digests (Byte-Frozen Prior to Entry 106 Ratification)

| Artifact | SHA-256 |
|---|---|
| `studies/G06_H1_v3_domain_bridge/stereo_frontend_v3.py` | `8a411dc4f74cb989b90c5c973852c597a90226ffa0c27e5c98c14d60a3b103c3` |
| `studies/G06_H1_v3_domain_bridge/synth_lab_v3.py` | `2ce75b28cfebb6c3f6cc4f7d78831759054fa6241594f04dec2423139e00387c` |
| `studies/G06_H1_v3_domain_bridge/h1_v3_model.py` | `431bc56624a8f90f379bf66b4690705c4abd65169d3a0047b879a48f9cd17c6a` |
| `studies/G06_H1_v3_domain_bridge/train_h1_v3.py` | `e8056a13c79720693fecc888b138b66b6d2128422d30268e08c2160548d55abb` |
| `studies/G06_H1_v3_domain_bridge/eval_heldout_v3.py` | `e2041334b3583e5000910ae1b30e03bfa7618d6ce6d87e6622c11a96b88b8118` |
| `studies/G06_H1_v3_domain_bridge/h1_v3_best.pt` | `e6bd9ffe71ec01f1a9dcd3d74c916145d76a2d201f7166679ecc5745d6194c1c` |
| `studies/G06_H1_v3_domain_bridge/h1_v3_synthetic_eval.json` | `2df6419d656f8a33abc7c84e55194d7b16d9598fd1ade3f173965eb6ebcafe4c` |
| `studies/G06_H1_v3_domain_bridge/eval_g06_h1_v3.py` | `b96e472a5f9f204e03ee26984e8772b84e5c9b2d184ddce1d59d6483b1aeebaf` |
| `studies/G06_H1_joint_scene/run_h1_v2/g06_h1_predictions.json` | `4faf5cdd73f6bdbcd5bbf2f990df6ec98f2822e0f179d44ca8d8e1bd33eaf86d` |
| `studies/G06_H1_joint_scene/run_h1_v2/g06_h1_results.json` | `0cb66c43cb4be6b081d29d22d38e6f324646c85989305ffe1f0103d3413db6bf` |
| `studies/G06_H1_joint_scene/e105_r6_diagnosis/E105_R6_DIAGNOSIS.md` | `a8e226b73eecdb05184b1b27b601fccae01cc4b50dadf41e9588c61fb0909e76` |
| `studies/G06_S3X_coupled_precision_clust/g06_s3x_clust.py` | `e5e4fc8d6339629851e7d89f26845521630e037565108be7220026bf52f65a8d` |

## 4. Synthetic Pre-Qualification (`E105-R4`: Untouched `H01..H24` Separate from `S01..S24`)

Evaluated strictly ONCE on `h1_v3_best.pt` (`step 2000`, `4,522,467` params, `18,143,131 B`, default decode params `on_thr=0.50`, `fr_thr=0.36`, `off_thr=0.50`, `min_dur_s=0.040`, `dist_thr=0.45`, `merge_cos_thr=0.78`, `0` post-hoc threshold tuning) via `eval_heldout_v3.py` (`h1_v3_synthetic_eval.json`, `2df6419d...`):

| Suite (`E105-R4` Partition) | `M50` | `Off50` | `Fr100` | Median Onset Lag (`abs`) | `ARI` (`MERGED` vs `RAW`) | `ExactK` (`MERGED` vs `RAW`) | Over-Split Ratio (`MERGED` vs `RAW`) | `E105-R1` `[ov, <40ms, np]` |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Untouched Held-Out `H01..H24`** (`99001..99024`) | `0.6907` | `0.3892` | `0.8978` | `+0.58 ms` (`3.97 ms`) | `0.7259` vs `0.7473` | **`15/23`** vs `5/23` | **`1.016x`** vs `1.556x` | **`[0, 0, 0]`** |
| **Selection Dev `S01..S24`** (`19001..19024`) | `0.7103` | `0.4086` | `0.9024` | `+0.32 ms` (`4.01 ms`) | `0.8409` vs `0.8274` | **`13/23`** vs `7/23` | **`1.049x`** vs `1.443x` | **`[0, 0, 0]`** |

- **Bit-Exact Physical Symmetries:** Verified IEEE-754 `0.00e+00` (`scale 2x = 0.0`, `L <-> R sym = 0.0`, `anti sum = 0.0`, `silence = 0.0`) after parenthesizing `(L_term) + (R_term)` in `stereo_frontend_v3.py:L202-209` and `h1_v3_model.py:L420`; CPU `exact_2x = True`, `exact_swap_notes = True`, `exact_swap_ids = True` verified across `H01`, `H03`, `H11`, and native `48.0 kHz` `H18` (zero weight change; `<= 2.38e-7` ULP associativity fix).

## 5. Pre-Registered Experimental Arms (Single Dev-Informed `G06 dev` Pass)

All `6` arms are evaluated identically on all `209` `G06 dev` temporal items (`60` Tier B real multi-instrument mixes: `42` prior + `18` `G06_TB`; `77` `TA10` excerpts; `72` reverb-sweep excerpts) with `--workers 8`:

1. **`B3_REF` (Official Frozen Champion Baseline):** Loaded from SHA-pinned `g06_s3a_predictions.json` (`S3a-0` / `S3-C0`); exact parity asserted (`all_60 M50 = 0.2904`, `g06_18 M50 = 0.2448`).
2. **`H1_V2_MONLY_REF` (Frozen `v2` Dev-Leading Reference):** Loaded from SHA-pinned `run_h1_v2/g06_h1_predictions.json` (`4faf5cdd...`); exact parity asserted (`all_60 M50 = 0.5105`, `g06_18 M50 = 0.4310`, `Off50 = 0.2889`).
3. **`H1_V3_MERGED` (Primary Candidate — `E105-R1..R3`):** Measured-only `H1-StereoHarmNet v3` notes (`0` overlaps, `0` `<40 ms`, `0` inferred) plus explicit deterministic outlier absorption and normalized centroid-cosine merge/`K`-estimator (`use_merge=True`).
4. **`H1_V3_RAW` (`E105-R2` Exact `1`-Factor Contrast):** Bit-identical `H1 v3` notes (`max_event_metric_delta == 0.0`) clustered without merge (`use_merge=False`).
5. **`H1_V3_S3XC2` (Exact `1`-Factor Clustering Contrast):** Bit-identical stripped `H1 v3` notes (`0.0` drift) clustered by byte-frozen `g06_s3x_clust.py` `S3X-C2`.
6. **`H1_V3_D15` (Control — Exact `1`-Factor Clustering Contrast):** Bit-identical stripped `H1 v3` notes (`0.0` drift) clustered by byte-frozen `D15` (`S3X-C0`).

## 6. Pre-Registered Dev-Informed Decision Rules (Diagnostic-to-Next-Action)

Because `v3` design was informed by `E105-R6` dev error strata (`E105-R5`), **no unseen generalization claim or automatic champion promotion** follows from `G06 dev` alone. `B3` and `D15` remain sole official champion/baseline until blind-confirmed promotion.

- **Major Leap (`blind_v6` Ready for User Decision):** `H1_V3_MERGED` achieves `all_60 M50_snd >= 0.72` (paired `p1_t < 0.01` over `H1_V2_MONLY_REF`'s `0.5105`), `g06_18 M50_snd >= 0.65`, `all_60 Off50_snd >= 0.45`, `same_pitch_overlaps == 0`, `short_lt_40ms == 0`, `nonpos_dur == 0`, `digital_silence == 0`, `R0` & `SWAP` exact (`0.0` / `ARI 1.0`), AND `H1_V3_MERGED` improves `ExactK` and `oversplit_sum_ratio` over `H1_V3_RAW` (`E105-R2`) with `ARI >= 0.65` -> certify Entry 107, update `D-E086-5` Drive vault, and present `v3` vs `v4` / `blind_v6` decision to user.
- **Solid Progress / Clear Remaining Gap:** `H1_V3_MERGED` significantly beats `H1_V2_MONLY_REF` (`all_60 M50_snd > 0.56`, `p1_t < 0.01`) and satisfies `E105-R1..R3`, but stays `< 0.72` -> run zero-new-inference `v3` error autopsy to isolate the next physical gap (e.g. non-stationary spectral dynamics, articulation/slide, or iterative residual subtraction) before `v4`.
- **Null / Regression vs `v2`:** `H1_V3_MERGED` `all_60 M50_snd <= 0.5105` or regresses `TA10` / `sweep_rest_fp` / `ARI` materially -> record negative finding cleanly and isolate which `v3` physics change misfired against real recordings before further compute.
- **No `blind_v6` opening is authorized by this protocol.** Any future `blind_v6` test requires explicit user confirmation, completion of `D-E086-5` encrypted vault backup, and a separate Director ratification entry.
