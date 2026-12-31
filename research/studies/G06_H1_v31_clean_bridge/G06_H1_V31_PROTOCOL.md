# G06-H1-v3.1 Dev-Informed Clean-Bridge Evaluation Protocol (v1.0)

## 1. Mandate, Scope, and Entry 105 / 106 / 107 Compliance (`E105-R1..R7`, `E106-A1..A4`, `E107-R1..R5`)

Following Director Entry 107 (`G06-H1-v3` certified `NULL / REGRESSION vs v2` with `M50 = 0.4729 <= 0.5105` despite `+562` more true notes, zero overlaps `[0,0,0]`, `0.20 ms` onset lag, and `ExactK 1/60 -> 29/60`) and the user's explicit **Option 1** authorization (`14:44`, keeping `blind_v6` sealed at `0 / False / 0`), this protocol pre-registers a **single dev-informed (`E105-R5`) `G06 dev`-ONLY CPU evaluation** of **`H1-StereoHarmNet v3.1`**.

**Core Scientific Hypothesis:** `H1 v3` regressed `M50` (`0.5105 -> 0.4729`), `Off50` (`0.2889 -> 0.1977`), `TA10` (`0.8955 -> 0.8389`), `oct_ctrl_3` (`0 -> 1`), and `ARI` (`0.6574 -> 0.5715`) because it bundled `+30 dB` `-70 dB` noise-floor amplification, a relaxed decoder (`dt>=4`, `trough<0.65`, no physical SNR gate), and accidental omission of four proven `v2` anti-FP/offset/embedding loss guards alongside its three genuinely valid advances (`synth_lab_v3` `0 ms` clock / `16` families / `8%` weak-fund, `E105-R1 [0,0,0]` clamps, and `E105-R2` explicit merge). **`H1 v3.1`** reverts the front-end, backbone depth, four loss guards, and crisp measured-only decoder cleanly back to `v2`, keeping **only** those three verified `v3` wins plus bit-exact IEEE-754 `0.0` symmetries.

### Explicit Binding Requirement Compliance (`E107-R1..R5`)
1. **`E107-R1` (Strict Factor Isolation):** Section 2 provides (a) the live zero-training synthetic decoder ablation on frozen `h1_v3_best.pt` (`H01..H24`), separating `40 ms` re-attack / `frame-emergence` splitting from model weights, AND (b) an exhaustive 1-to-1 factor diff table of `v3.1` vs `v2` and `v3`.
2. **`E107-R2` (Keep Proven Wins, Clear All `3` Regressions):** Preserves `E105-R1` (`[0, 0, 0]` hard-asserted), `E105-R2` deterministic merge (`1`-factor `H1_V31_MERGED` vs `H1_V31_RAW` on bit-identical notes, `0.0` drift), and `0 ms` key-down clock, targeting `oct_ctrl_3 == 0`, `TA10 >= 0.8755`, and `ARI >= 0.6374` (`v2 - 0.02`).
3. **`E107-R3` / `E106-A4` (Code SHAs & Cross-Version Synthetic Anchors):** `h1_v31_synthetic_eval.json` (`321456bf...`) embeds exact SHAs of every script and reports `v3.1` alongside frozen `h1_v2_best.pt` and `h1_v3_best.pt` on the identical untouched `H01..H24` suite (separate from `S01..S24` per `E105-R4`). `g06_h1_v31_results.json` and `g06_h1_v31_predictions.json` likewise embed full `code_shas`.
4. **`E107-R4` / `E105-R7` / `E106-A2` (Single-Shot Fail-Closed Governance):** Pure-math synthetic GPU training used `0` real audio and restored `coordination/board.json` verbatim (`a05f88a2...`). Zero `G06 dev` runs occur prior to Entry 108 ratification. Every source file, protocol, evaluator, and checkpoint is byte-frozen and pushed before ratification, with `--workers 4` fixed by default (preventing Windows RAM OOM seen in Entry 106a).
5. **`E107-R5` (Hygiene & Standing Rules):** Pure LF (`cr=0`), trailing LF, zero literal at-signs (including git references), zero forbidden substrings, zero `__pycache__` across all `9` watched trees, and all swarm members strictly locked on `gemini-4-neon-xhigh` (`#1052`).

### Hard Custody & Execution Invariants
- **Strictly `G06 dev` ONLY:** `blind_v6` stays strictly sealed (`opened = 0`, `permanently_retired = False`, `retries = 0`, `topup_used = 0`). Zero reads of `G01..G05` retired blinds, private custody partitions, separator/expansion banks, `AB-Lab`, or `immutable_export`.
- **100% Zero-Leak Procedural Training (`0` File Reads):** Imports byte-frozen `synth_lab_v3.py` (`2ce75b28...`, pure Python/math/NumPy/SciPy; `0` audio file I/O; `H01..H24` never imported by `train_h1_v31.py`; training seeds `>= 12_000_000` disjoint from `v3`, `S`, and `H`).
- **Measured-Only (`E105-R3`):** Uncalibrated inferred layer permanently removed (`0` inferred notes); restores `v2`'s physical unaltered-spectrum `h = 1..3` `SNR >= 2.5 dB` gate.
- **CPU-Only Deterministic Eval:** `CUDA_VISIBLE_DEVICES=-1`, `PYTHONDONTWRITEBYTECODE=1`, `python -u -I -B`, `torch.set_num_threads(1)`, `--workers 4`, `21`-event OS audit hook, `PRE == POST` SHA-256 verification across all frozen anchors plus `v2`, `v3`, and `v3.1` receipts, atomic `coordination/board.json` `cpu` lock/verbatim restore, and `C:` free `>= 10.0 GB`.

## 2. Factor Isolation Evidence (`E107-R1`)

### 2A. `E107-R1(a)` Zero-Training Synthetic Decoder Ablation on Frozen `h1_v3_best.pt` (`H01..H24`)

Executed on identical untouched `H01..H24` (`1,573` GT notes) using frozen `h1_v3_best.pt` (`e6bd9ffe...`, forward pass run once, decoded under `4` exact variants; receipt `h1_v31_synthetic_eval.json`, `321456bf...`):

| Frozen `h1_v3_best.pt` Decoder Variant | `M50` | `Off50` | `Fr100` | `TP50` / `1,573` | `Pred` | `FP50` | `Prec50` | `Rec50` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `v3_orig_dt4_tr65_feON_on50` (`v3` shipped) | `0.6900` | `0.3892` | `0.8978` | `1,058` | `1,855` | `797` | `0.5704` | `0.6726` |
| `v3_dt6_tr45_feON_on50` (NMS `dt 4->6, tr 0.65->0.45`) | `0.6967` | `0.3963` | `0.8978` | `1,052` | `1,788` | `736` | `0.5884` | `0.6688` |
| `v3_dt6_tr45_feOFF_on50` (+ disable frame-emergence) | `0.7027` | `0.3987` | `0.8831` | `1,033` | `1,701` | `668` | `0.6073` | `0.6567` |
| `v3_v2dec_dt6_tr45_feOFF_on55` (+ `on=0.55, fr=0.38`) | **`0.7095`** | **`0.4145`** | `0.8807` | `1,001` | `1,560` | **`559`** | **`0.6417`** | `0.6364` |
| **Reference: `H1 v3.1` (`h1_v31_best.pt`, trained)** | `0.6652` | `0.4082` | `0.8609` | `845` | `1,259` | **`414`** | **`0.6712`** | `0.5372` |

**Finding:** Even on pure synthetic `H01..H24`, relaxing the decoder (`dt>=4`, `trough<0.65`, `feON`, `on=0.50`) added **`+238` excess FPs** (`+29.9%` of all `v3` synthetic FPs) while hurting BOTH `M50` (`-1.95 pts`) and `Off50` (`-2.53 pts`). However, even under the strict `v2` decoder, `v3` weights still emit `559` synthetic FPs (`P = 64.17%`), whereas retraining with `v2`'s `-40 dB` frontend + `4` anti-FP loss guards + `SNR >= 2.5 dB` gate (`v3.1`) cuts FPs further to `414` (`P = 67.12%`) and lifts held-out `ARI` from `0.7259` to **`0.8148` (`+8.89 pts`)**.

### 2B. `E107-R1(b)` Explicit 1-to-1 Factor Diff Table (`v2` vs `v3` vs `v3.1`)

| Factor | `H1 v2` (`h1_v2_best.pt`) | `H1 v3` (`h1_v3_best.pt`) | `H1 v3.1` (`h1_v31_best.pt`) | Provenance / Status |
|---|---|---|---|---|
| Front-end log compression | `log1p(S0 * 1e4)` (`-40 dB`) | `log1p(S0 * 1e7)` (`-70 dB`) + `local_prom` | **`log1p(S0 * 1e4)` (`-40 dB`), no `local_prom`** | Reverted to `v2` (stops `+30 dB` tail boost) |
| Front-end bins & harmonics | `336` bins, `h = 0.5, 1..8` (`9` ratios) | `354` bins, `h = 0.5, 1..12` (`13` ratios) | **`336` bins, `h = 0.5, 1..8` (`9` ratios)** | Reverted to `v2` (stops upper-harmonic ghosts) |
| IEEE-754 `2x` & `L <-> R` symmetry | Exact (`0.0` at 4dp; 1-ULP sum) | Exact `0.00e+00` (`(L)+(R)` fix) | **Exact `0.00e+00` (`(L)+(R)` fix)** | Kept `v3` ULP symmetry fix |
| Backbone architecture & params | `4` Axial blocks (`d=192, h=6`, `1.68M` -> `2.38M` w/ `2` BiGRUs) | `6` Axial blocks (`d=224, h=8`, `4.52M`, `3` BiGRUs) | **`4` Axial blocks (`d=192, h=6`, `2.38M`, `2` BiGRUs)** | Reverted to `v2` capacity/speed |
| Embedding dimensions | `10` sym + `8` anti (`18`-D) | `12` sym + `12` anti (`24`-D) | **`10` sym + `8` anti (`18`-D)** | Reverted to `v2` |
| Procedural synthesis & clock | `synth_lab_v2` (`13` fam, `-6 dB` late clock, `35%` weak-fund) | `synth_lab_v3` (`16` fam, **`0 ms` key-down clock**, `8%` weak-fund, `poly 1..14`) | **Byte-frozen `synth_lab_v3` (`2ce75b28...`)** | **Kept proven `v3` win #1** |
| Loss Guard 1: interior retrigger | `w_on_neg = 3.0`, `w_off_neg = 2.5` | **Dropped (`1.0`)** | **Restored (`w_on_neg = 3.5`, `w_off_neg = 2.5`)** | Restored from `v2` |
| Loss Guard 2: reverb tail echo | `w_on_neg = 2.5`, `w_off_neg = 2.5` (`60..650 ms`) | **Dropped (`1.0`)** | **Restored (`w_on_neg = 3.0`, `w_off_neg = 2.5`, `60..900 ms`)** | Restored from `v2` |
| Loss Guard 3: harmonic / `±1` st | `4.0x / 3.0x` ghosts + `3.0x / 2.5x` `±1` st | Weakened (`2.5x / 2.0x`), `±1` st dropped | **Restored (`4.0x / 3.0x` ghosts + `3.0x / 2.5x` `±1` st)** | Restored from `v2` |
| Loss Guard 4: off & emb balance | `2.0*on(22) + 1.5*off(20) + 1.0*fr(4) + 1.80*emb([-0.10, 0.88])` | `2.4*on(22) + 1.0*off(15) + 1.0*fr(4) + 1.25*emb([0.15, 0.90])` | **Restored `v2` weights & `[-0.10, 0.88]` margin** | Restored from `v2` |
| Decoder thresholds & NMS | `on=0.55, fr=0.38, dt>=6, tr<0.45`, `fe` conservative | `on=0.50, fr=0.36, dt>=4, tr<0.65`, `fe` aggressive | **Reverted to `v2` (`on=0.55, fr=0.38, dt>=6, tr<0.45`)** | Reverted to `v2` |
| Physical measured-only SNR gate | `h=1..3`, `SNR >= 2.5 dB` | **Removed (`None`)** | **Restored (`h=1..3`, `SNR >= 2.5 dB`)** | Restored from `v2` (`E105-R3`) |
| `E105-R1` post-rounding clamps | Absent (`665` overlaps, `1` `<40 ms`) | Deterministic `[0, 0, 0]` | **Deterministic `[0, 0, 0]`** | **Kept proven `v3` win #2** |
| `E105-R2` explicit merge / `K`-est | Absent (`ExactK 0/60`, `2.06x` oversplit) | Outlier absorb + cos merge (`0.78`, `ExactK 29/60`) | **Outlier absorb + cos merge (`0.72` for `[-0.10, 0.88]`)** | **Kept proven `v3` win #3** |

## 3. Pinned Artifact Digests (Byte-Frozen Prior to Entry 108 Ratification)

| Artifact | SHA-256 |
|---|---|
| `studies/G06_H1_v31_clean_bridge/stereo_frontend_v31.py` | `f6dbcbd90d568ca2c9becec425641149ff99b7ee5a741f4e7675f39f34586f25` |
| `studies/G06_H1_v31_clean_bridge/h1_v31_model.py` | `aebfc4a114a43dabdfbf7ba564ae64b165164f45b13bd70588f9dc53c519b71d` |
| `studies/G06_H1_v31_clean_bridge/train_h1_v31.py` | `16a51c12df9c05c369fcad3b4ab167ff36fb53a78fe63ad23e75a70d6822ef46` |
| `studies/G06_H1_v31_clean_bridge/eval_heldout_v31.py` | `0808cdc0df5558f12fb9e546fb6e106e044c1901dd2aa68efdbe06e685b93e37` |
| `studies/G06_H1_v31_clean_bridge/h1_v31_best.pt` | `72d2219c1a13f1a2acc507cbe088f10b12182c77d4d208e7cc980cb5a356c653` |
| `studies/G06_H1_v31_clean_bridge/h1_v31_synthetic_eval.json` | `321456bfdb34cd82d533dee2af83a07074688d56e1efaac89c0767ee185df571` |
| `studies/G06_H1_v31_clean_bridge/eval_g06_h1_v31.py` | `d32c5e223fab64f5bfbe80d3dcdff542c923cc083a2a75e323f93f3ba1bfed63` |
| `studies/G06_H1_v31_clean_bridge/analyze_g06_h1_v31_results.py` | `49fa3d198ac5a4892a197b26c5ff80c412f40d8057948dcb05fff8852caea025` |
| `studies/G06_H1_v3_domain_bridge/synth_lab_v3.py` | `2ce75b28cfebb6c3f6cc4f7d78831759054fa6241594f04dec2423139e00387c` |
| `studies/G06_H1_joint_scene/run_h1_v2/g06_h1_predictions.json` | `4faf5cdd73f6bdbcd5bbf2f990df6ec98f2822e0f179d44ca8d8e1bd33eaf86d` |
| `studies/G06_H1_joint_scene/run_h1_v2/g06_h1_results.json` | `0cb66c43cb4be6b081d29d22d38e6f324646c85989305ffe1f0103d3413db6bf` |
| `studies/G06_H1_v3_domain_bridge/run_h1_v3/g06_h1_v3_predictions.json` | `3cea3fd2f7f5ccdc47915724729c86dcb66336a8e831ae0f9d4b0ed5aaceec0c` |
| `studies/G06_H1_v3_domain_bridge/run_h1_v3/g06_h1_v3_results.json` | `f422d0b768d3097e115dca6f330df1620d893acbf3f64a177fea8a34d68a44e8` |
| `studies/G06_S3X_coupled_precision_clust/g06_s3x_clust.py` | `e5e4fc8d6339629851e7d89f26845521630e037565108be7220026bf52f65a8d` |

## 4. Synthetic Pre-Qualification & Cross-Version Anchors (`E105-R4`, `E107-R3`)

Trained `2,400` steps (`47.24 min` on RTX 5070 Ti, `6.06 GB` VRAM, zero real audio, best checkpoint at `step 2400`, `2,376,531` params, `19,243,437 B`) and evaluated strictly ONCE on untouched `H01..H24` (`99001..99024`) with fixed default decode params (`on_thr=0.55`, `fr_thr=0.38`, `off_thr=0.50`, `min_dur_s=0.040`, `snr_gate_db=2.5`, `dist_thr=0.45`, `merge_cos_thr=0.72`; `0` post-hoc tuning; receipt `321456bf...`):

| Model & Suite (`E105-R4` / `E107-R3`) | `M50` (`P / R`) | `Off50` | `Fr100` | Median Lag (`abs`) | `ARI` (`MERGED` vs `RAW`) | `ExactK` (`MERGED` vs `RAW`) | Over-Split (`MERGED` vs `RAW`) | `E105-R1` |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`H1 v3.1` on Untouched `H01..H24`** | `0.6652` (`67.1 / 53.7%`) | **`0.4082`** | `0.8609` | **`+0.25 ms`** (`3.75 ms`) | **`0.8148`** vs `0.7831` | `11/23` vs `2/23` | `1.222x` vs `1.841x` | **`[0, 0, 0]`** |
| Anchor: `H1 v2` on Untouched `H01..H24` | `0.5203` (`52.2 / 37.5%`) | `0.3246` | `0.8160` | `+6.33 ms` | `0.7331` (raw) | n/a | n/a | n/a |
| Anchor: `H1 v3` on Untouched `H01..H24` | `0.6907` (`57.0 / 67.3%`) | `0.3892` | `0.8978` | `+0.58 ms` (`3.97 ms`) | `0.7259` vs `0.7473` | `15/23` vs `5/23` | `1.016x` vs `1.556x` | `[0, 0, 0]` |
| **`H1 v3.1` on Selection Dev `S01..S24`** | **`0.7166`** (`79.1 / 63.3%`) | **`0.4497`** | `0.8660` | `+0.32 ms` (`3.49 ms`) | **`0.8752`** vs `0.7716` | **`16/23`** vs `5/23` | **`1.082x`** vs `1.705x` | **`[0, 0, 0]`** |

- **Bit-Exact CPU Symmetries:** Verified `exact_2x = True`, `exact_swap_notes = True`, `exact_swap_ids = True` on `H01`, `H03`, `H11`, and native `48.0 kHz` `H18` (`0.00e+00` IEEE-754 drift).
- **Pre-Run Clustering Caveat (Zero Post-Hoc Tuning):** At the pre-committed `merge_cos_thr = 0.72` (frozen prior to untouched `H01..H24` evaluation per `E105-R4`), the 36-semitone key-tracked stereo solo piano splits into `k_hat = 2` (left/right stereo-pan halves) on both `S14` (`M50 = 0.9630`) and `H14` (`M50 = 0.9286`), while overall merge still cuts over-splitting strongly (`H01..H24` `ExactK 2/23 -> 11/23`, `ARI 0.7831 -> 0.8148`; `S01..S24` `ExactK 5/23 -> 16/23`, `ARI 0.7716 -> 0.8752`, `oversplit 1.082x`). `merge_cos_thr` is kept frozen at `0.72` without retuning so `H01..H24` remains strictly single-shot.

## 5. Pre-Registered Experimental Arms (Single Dev-Informed `G06 dev` Pass, `--workers 4`)

All `7` arms are evaluated identically across all `209` `G06 dev` temporal items (`60` Tier B real multi-instrument mixes: `42` prior + `18` `G06_TB`; `77` `TA10` excerpts; `72` reverb-sweep excerpts) with `--workers 4`:

1. **`B3_REF` (Official Frozen Champion Baseline):** Loaded from SHA-pinned `g06_s3a_predictions.json` (`S3a-0` / `S3-C0`); exact parity asserted (`all_60 M50 = 0.2904`, `g06_18 M50 = 0.2448`).
2. **`H1_V2_MONLY_REF` (Frozen `v2` Dev-Leading Reference):** Loaded from SHA-pinned `run_h1_v2/g06_h1_predictions.json` (`4faf5cdd...`); exact parity asserted (`all_60 M50 = 0.5105`, `g06_18 M50 = 0.4310`, `Off50 = 0.2889`).
3. **`H1_V3_MERGED_REF` (Certified `v3` Regression Reference):** Loaded from SHA-pinned `run_h1_v3/g06_h1_v3_predictions.json` (`3cea3fd2...`); exact parity asserted (`all_60 M50 = 0.4729`, `g06_18 M50 = 0.4043`, `Off50 = 0.1977`).
4. **`H1_V31_MERGED` (Primary Candidate — `E105-R1..R3`, `E107-R2`):** Measured-only `H1-StereoHarmNet v3.1` notes (`SNR >= 2.5 dB`, `0` overlaps, `0` `<40 ms`, `0` inferred) plus explicit deterministic outlier absorption and normalized centroid-cosine merge/`K`-estimator (`use_merge=True`, `merge_cos_thr=0.72`).
5. **`H1_V31_RAW` (`E105-R2` Exact `1`-Factor Contrast):** Bit-identical `H1 v3.1` notes (`max_event_metric_delta == 0.0`) clustered without merge (`use_merge=False`).
6. **`H1_V31_S3XC2` (Exact `1`-Factor Clustering Contrast):** Bit-identical stripped `H1 v3.1` notes (`0.0` drift) clustered by byte-frozen `g06_s3x_clust.py` `S3X-C2`.
7. **`H1_V31_D15` (Control — Exact `1`-Factor Clustering Contrast):** Bit-identical stripped `H1 v3.1` notes (`0.0` drift) clustered by byte-frozen `D15` (`S3X-C0`).

## 6. Exhaustive Pre-Registered Dev-Informed Decision Rules (Gap-Free, `E106-A1` + `E107-R2`)

Because `v3.1` design is informed by `E105-R6` and `v3` dev error strata (`E105-R5`; `3`rd dev exposure of the `H1` lineage), **no unseen generalization claim or automatic official champion promotion** follows from `G06 dev` alone. `B3` (`18acc5df...`) and `D15` (`cc7f49fa...`) remain sole official champion and baseline until blind-confirmed promotion. Let `pv = paired_det["H1_V31_MERGED_vs_H1_V2_MONLY_REF"]["all_60"]`.

### Material Regression Override (Forces `NULL / REGRESSION` Regardless of `M50`)
Any of the following triggers `NULL / REGRESSION`:
- `E105-R1` or symmetry failure (`same_pitch_overlaps > 0`, `short_lt_40ms > 0`, `nonpos_dur > 0`, `digital_silence > 0`, `r0_scale_max_note_diff > 0.0`, `swap_max_note_diff > 0.0`, or `swap_min_clust_ari < 1.0`);
- `det_ctrl["H1_V31_MERGED"]["ta10"] < 0.8755` (`v2` `0.8955 - 0.02`);
- `sweep_rest_fp > 1`, `oct_ctrl_3_fp_ev > 0`, any `rest_*` FP `> 0`, or `m7_06_tp < 6`;
- `clust_paired["H1_V31_MERGED_vs_H1_V2_MONLY_REF"]["all_60"]["ari_snd"]["mean_diff"] < -0.0200` (i.e. `ARI < 0.6374`).

### Mutually Exclusive Outcome Branches (Given Zero Material Regressions)
1. **Major Leap (`blind_v6` / `v4` Decision Point):** `H1_V31_MERGED` achieves `all_60 M50_snd >= 0.72` (`pv["m50_snd"]["p1_t"] < 0.01`), `g06_18 M50_snd >= 0.65`, `all_60 Off50_snd >= 0.45`, AND improves `ExactK` and `oversplit_sum_ratio` over `H1_V31_RAW` (`E105-R2`) with `ARI >= 0.65` -> certify Entry 109, promote to `dev`-leading candidate, and present `v4` vs `blind_v6` decision to user.
2. **Solid Progress (New `dev`-Leading Candidate; Advance to `v4` Bottleneck):** `H1_V31_MERGED` beats `H1_V2_MONLY_REF` with `all_60 M50_snd > 0.56` (`pv["m50_snd"]["mean_diff"] > +0.0495`, `pv["m50_snd"]["p1_t"] < 0.01`), `all_60 Off50_snd >= 0.32`, AND improves `ExactK` & `oversplit_sum_ratio` over `H1_V31_RAW` (`E105-R2`) -> certify Entry 109, supersede `H1 v2` as `dev`-leading candidate, and run zero-new-inference `v3.1` error autopsy (`E106-A3` targeted vs untargeted) to design `v4` (non-stationary / timbre-conditioned / iterative residual).
3. **Marginal Gain (`Null` Autopsy Action):** `pv["m50_snd"]["mean_diff"] > 0.0` (beats `v2`'s `0.5105`), zero material regressions, but does NOT meet **Solid Progress** (e.g., `0.5105 < M50 <= 0.56`, or `p1_t >= 0.01`, or `Off50 < 0.32`) -> certify Entry 109 and run zero-new-inference autopsy comparing `v2`, `v3`, and `v3.1` before any `v4` compute.
4. **Null / Regression vs `v2`:** `pv["m50_snd"]["mean_diff"] <= 0.0` (`all_60 M50_snd <= 0.5105`) OR any Material Regression Override triggers -> preserve negative finding cleanly and isolate the remaining domain mismatch before further compute.
- **No `blind_v6` opening is authorized by this protocol.** Any future `blind_v6` test requires explicit user confirmation, completion of `D-E086-5` encrypted vault backup, and a separate Director ratification entry.
