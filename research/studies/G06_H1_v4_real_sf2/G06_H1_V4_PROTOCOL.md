# G06-H1-v4.0 Path B Disjoint Real-Instrument Clean-Factor Evaluation Protocol (v1.0)

## 1. Mandate, Path B Charter Authorization & Custodian Zero-Overlap Clearance (`#1059`)

Following Director Entry 109 (`G06-H1-v3.1` certified `NULL / REGRESSION vs v2`, retiring `synth_lab_v3.py` after `1`-factor isolation of the `~51%` pure-math-synth-to-real-VST domain wall, and escalating Path A / B / C under `E109-G1`), the user explicitly authorized **Path B** (`16:32`, keeping `blind_v6` strictly sealed at `0 / False / 0`), and Custodian `#1059` issued **`DISJOINT CLEAR`** across all `270` JSON files, all benchmark builders, and all `3/3` private banks (`0` `.sf2` references anywhere in `G01..G06` or `general_separator_bank` / `expansion_bank*`).

**Core Scientific Hypothesis (Strict `1`-Factor Acoustic-Realism Test):** Holding **`H1 v2`/`v3.1`'s exact `-40 dB` front-end (`stereo_frontend_v31.py`), exact `2.38M` `4`-block Axial backbone & crisp measured-only decoder (`h1_v31_model.py`), exact `4` anti-FP/offset/embedding loss guards, and exact `E105-R1/R2` invariants FIXED**, replacing ONLY the retired pure-math training generator (`synth_lab_v3`) with a **disjoint multi-sampled real-instrument generator** (`80%` `GeneralUser-GS.sf2` `97` pitch-audited melodic bank-`0` presets + `pedalboard` studio FX + `20%` frozen pure-math `synth_lab.py` `v2`) breaks the `~51%` synthetic-to-real domain wall on real VST recordings (`G06 dev`) while lifting both precision and track-separation purity (`ARI`) without safety regression.

### Explicit Binding Governance & Custody Compliance (`#1059`, `E105-R1..R7`, `E106-A1..A4`, `E107-R1..R5`)
1. **Path B Disjoint Data Boundary (`#1059` `DISJOINT CLEAR`):**
   - **Training SoundFont (`80%`, read-only pinned SHA):** `soul-midi-pipeline/ardour_venom_v6_2_pro/externals/GeneralUser-GS.sf2` (`32,319,396 B`, SHA-256 `9575028c7a1f589f5770fccc8cff2734566af40cd26ed836944e9a5152688cfe`, `97` pitch-audited melodic bank-`0` instruments).
   - **Cross-Bank Held-Out Validation SoundFont (`TimGM6mb.sf2`, NEVER seen in training):** `soul-midi-pipeline/.venv/Lib/site-packages/pretty_midi/TimGM6mb.sf2` (`5,994,284 B`, SHA-256 `82475b91a76de15cb28a104707d3247ba932e228bada3f47bba63c6b31aaf7a1`, `100` pitch-audited melodic bank-`0` instruments).
   - **Diversity Mix (`20%`):** Byte-frozen `studies/G06_H1_joint_scene/synth_lab.py` (`091bfcc0...`, `v2` only; retired `synth_lab_v3` excluded).
   - **OS-Enforced Training Audit Guard (`train_h1_v4.py`):** Installed in BOTH main process and every DataLoader worker (`sys.addaudithook`), blocking `TimGM6mb`, `.sfz`, `soundfonts`, `general_separator_bank`, `expansion_bank`, private custody partitions, `blind_v`, `tier_a_dev`, `tier_b_dev`, `benchmarks/G0*`, `AB-Lab`, and `immutable_export`.
2. **`E105-R1..R3` Structural, Clustering & Measured-Only Guarantees:** Hard-asserted `same_pitch_overlaps == 0`, `short_lt_40ms == 0`, `nonpos_dur == 0`; exact `1`-factor `H1_V4_MERGED vs H1_V4_RAW` (`0.0` note drift); measured-only (`0` inferred notes, physical `h = 1..3` `SNR >= 2.5 dB` gate).
3. **`E105-R4` / `E107-R3` Cross-Bank Held-Out Pre-Qualification:** Training selects strictly on within-bank `VS01..VS24` (`GeneralUser-GS.sf2`, seeds `41001..41024`). Final pre-dev generalization is evaluated strictly ONCE on unseen cross-bank `TimGM6mb.sf2` (`R01..R24`, seeds `94001..94024`) alongside frozen `h1_v2_best.pt` and `h1_v31_best.pt` anchors, with all `code_shas` embedded in `h1_v4_heldout_eval.json` (`9f80498b...`) and in both `G06 dev` output receipts.
4. **Strictly `G06 dev` ONLY (`--workers 4`, Single-Shot Fail-Closed `E105-R7` / `E106-A2`):** `blind_v6` remains strictly sealed (`0 / False / 0`, `topup_used = 0`). CPU-only (`CUDA_VISIBLE_DEVICES=-1`, `PYTHONDONTWRITEBYTECODE=1`, `-u -I -B`, `torch.set_num_threads(1)`), `10`-tree zero `__pycache__`, pure LF (`cr=0`), `0` literal at-signs, `0` forbidden tokens, atomic verbatim `coordination/board.json` lock/restore (`a05f88a2...`).

## 2. Explicit 1-to-1 Factor Diff Table (`H1 v2` vs `H1 v3.1` vs `H1 v4.0`)

| Factor | `H1 v2` (`h1_v2_best.pt`) | `H1 v3.1` (`h1_v31_best.pt`) | `H1 v4.0` (`h1_v4_best.pt`) | Isolation Status |
|---|---|---|---|---|
| Front-end (`-40 dB`, `336` bins, `h=0.5, 1..8`) | `stereo_frontend.py` | `stereo_frontend_v31.py` (`0.0` ULP) | **Byte-identical `stereo_frontend_v31.py`** | **HELD FIXED vs `v3.1`** |
| Backbone (`2.38M`, `4` Axial blocks, `18`-D emb) | `4` Axial blocks (`18`-D emb) | `h1_v31_model.py` (`2.38M`) | **Byte-identical `h1_v31_model.py`** | **HELD FIXED vs `v3.1`** |
| Decoder (`on=0.55, fr=0.38, dt>=6, tr<0.45, SNR>=2.5`) | `v2` measured-only | `v2` measured-only + `R1`/`R2` | **Byte-identical `h1_v31_model.py` (`DECODE_PARAMS`)** | **HELD FIXED vs `v3.1`** |
| Loss & `4` Anti-FP/ARI Guards (`[-0.10, 0.88]`) | `v2` `4` guards | `_build_targets_v31` / `_compute_loss_v31` | **Byte-identical `_build_targets_v31` / `_compute_loss_v31`** | **HELD FIXED vs `v3.1`** |
| `E105-R1` Clamps & `E105-R2` Merge (`cos=0.72`) | Absent (`665` ov, `0/60 ExK`) | Active (`[0,0,0]`, `24/60 ExK`) | **Byte-identical (`[0,0,0]`, `merge_cos_thr=0.72`)** | **HELD FIXED vs `v3.1`** |
| **Training Generator (SOLE CHANGED FACTOR)** | `100%` pure-math `synth_lab_v2` | `100%` pure-math `synth_lab_v3` (retired) | **`80%` `GeneralUser-GS.sf2` (`97` real multi-sampled presets + `pedalboard` FX) + `20%` `synth_lab_v2`** | **SOLE `1`-FACTOR INTERVENTION** |
| Training Budget | `2,400` steps (`batch 8`) | `2,400` steps (`batch 8`) | `2,800` steps (`batch 8`, best selected at `step 2200` on `VS01..VS24`) | Selected strictly pre-`R01..R24` |

## 3. Pinned Artifact Digests (Byte-Frozen Prior to Entry 110 Ratification)

| Artifact | SHA-256 |
|---|---|
| `studies/G06_H1_v4_real_sf2/sf2_real_lab_v4.py` | `e48e86c4f9607a0731fbf71c1b6299cc52ca677b4de478d5df16ad722747c234` |
| `studies/G06_H1_v4_real_sf2/train_h1_v4.py` | `97b54d4f8bb43c6c268a5dcd7c0fa33274b5683dcbbd095faa4a56b97168aa14` |
| `studies/G06_H1_v4_real_sf2/eval_heldout_v4.py` | `69598d11c7b904438ca058489d79f4f32c754f485495b124a56e5bb7f9b24c25` |
| `studies/G06_H1_v4_real_sf2/h1_v4_heldout_eval.json` | `9f80498b4a9127cb5af365bf9774928873367a78b44cdc69c0e4b633a93e924c` |
| `studies/G06_H1_v4_real_sf2/h1_v4_best.pt` (gitignored, `19,243,388 B`, `step 2200`) | `050de05fb0e7f3b083be912f96d0546b3dc0ae532be9c5eac5bd842fcc269fc0` |
| `studies/G06_H1_v4_real_sf2/eval_g06_h1_v4.py` | `a28af8e620119be74f02ad3401eea636ad9cedf8474a9a90299c6b515b5bc73f` |
| `studies/G06_H1_v4_real_sf2/analyze_g06_h1_v4_results.py` | `f416e6957fcabf7bd5abb2f2e8fb9c0b8630b87f0aa047f41e4d0ef0355f8273` |
| `studies/G06_H1_v31_clean_bridge/stereo_frontend_v31.py` (reused frozen) | `f6dbcbd90d568ca2c9becec425641149ff99b7ee5a741f4e7675f39f34586f25` |
| `studies/G06_H1_v31_clean_bridge/h1_v31_model.py` (reused frozen) | `aebfc4a114a43dabdfbf7ba564ae64b165164f45b13bd70588f9dc53c519b71d` |
| `studies/G06_H1_joint_scene/synth_lab.py` (reused frozen `20%`) | `091bfcc08f9151cc7e897da2a28d821d367d17dbf2b376c95cc513dc45a29a45` |
| `soul-midi-pipeline/.../GeneralUser-GS.sf2` (train read-only, `#1059` `DISJOINT CLEAR`) | `9575028c7a1f589f5770fccc8cff2734566af40cd26ed836944e9a5152688cfe` |
| `soul-midi-pipeline/.../TimGM6mb.sf2` (val read-only, `#1059` `DISJOINT CLEAR`) | `82475b91a76de15cb28a104707d3247ba932e228bada3f47bba63c6b31aaf7a1` |

## 4. Untouched Cross-Bank Real-Instrument Pre-Qualification (`TimGM6mb.sf2` `R01..R24`, `E105-R4`, `E107-R3`)

Trained `2,800` steps (`50.05 min` on RTX 5070 Ti, `6.06 GB` VRAM, `0` `G01..G06` or `TimGM6mb` reads; best selected at `step 2200` strictly on within-bank `GeneralUser-GS.sf2` `VS01..VS24`) and evaluated strictly ONCE on completely unseen cross-bank `TimGM6mb.sf2` `R01..R24` (`1,016` GT notes; fixed `DECODE_PARAMS`, `0` post-hoc tuning; receipt `9f80498b...`):

| Model & Suite (`E105-R4` / `E107-R3`) | `M50` (`P / R`) | `Off50` | `Fr100` | Median Lag (`abs`) | `ARI` (`MERGED` vs `RAW`) | `ExactK` (`MERGED` vs `RAW`) | Over-Split | `E105-R1` |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`H1 v4.0` on Unseen Cross-Bank `TimGM6mb R01..R24`** | **`0.7825`** (`81.4 / 69.8%`) | **`0.4703`** | **`0.7961`** | **`+0.50 ms`** (`3.20 ms`) | **`0.8145`** vs `0.8117` | **`13/23`** vs `5/23` | **`1.200x`** vs `1.600x` | **`[0, 0, 0]`** |
| Anchor: `H1 v2` on Unseen `TimGM6mb R01..R24` | `0.7086` (`68.2 / 68.3%`) | `0.4384` | `0.7682` | `+4.00 ms` (`4.80 ms`) | `0.7729` (raw) | n/a | n/a | n/a |
| Anchor: `H1 v3.1` on Unseen `TimGM6mb R01..R24` | `0.6614` (`57.1 / 70.9%`) | `0.3821` | `0.6983` | `-0.50 ms` (`3.50 ms`) | `0.6193` vs `0.6109` | `2/23` vs `0/23` | `1.500x` vs `2.083x` | `[0, 0, 0]` |
| **`H1 v4.0` on Within-Bank Selection `VS01..VS24`** | `0.8026` (`81.4 / 71.8%`) | `0.4839` | `0.8240` | `+1.80 ms` | `0.8294` vs `0.8333` | `19/23` vs `5/23` | `1.049x` | `[0, 0, 0]` |

- **Critical Predictive Validity Check:** Unlike pure-math `H01..H24` (where `v3.1` beat `v2` by `+14.5 pts` yet regressed on real VSTs), cross-bank `TimGM6mb R01..R24` **correctly ranked `v2` (`0.7086 / ARI 0.7729`) above `v3.1` (`0.6614 / ARI 0.6193`)** — and **`H1 v4.0` beats `H1 v2` on EVERY SINGLE metric on `TimGM6mb R01..R24`** (`M50 +0.0739`, `Prec +13.2 pts`, `Rec +1.5 pts`, `Off50 +0.0319`, `Fr100 +0.0279`, `ARI +0.0416`, `lag +4.00 -> +0.50 ms`).
- **Bit-Exact CPU Symmetries:** Verified `exact_2x = True`, `exact_swap_notes = True`, `exact_swap_ids = True` on `R01`, `R05`, `R10`, and native `48.0 kHz` `R18`.
- **Pre-Run Solo-Piano Observation:** On unseen real `TimGM6mb` solo piano `R01` (`dry`), `H1 v4.0` achieves `M50 = 1.0000` with `k_hat = 1/1` (`R02` room `M50 = 0.9474`, `k_hat = 2/1`), whereas on retired pure-math `synth_lab_v3` `S14` (never seen in training), `M50 = 0.7647` / `k_hat = 4`. `DECODE_PARAMS` remain frozen identically to `v3.1` with zero post-hoc tuning.

## 5. Pre-Registered Experimental Arms (Single `G06 dev` Pass, `--workers 4`)

All `7` arms are evaluated identically on all `209` `G06 dev` temporal items (`60` TB mixes, `77` `TA10`, `72` reverb-sweep) with `--workers 4`:
1. **`B3_REF`** (Official frozen champion baseline; parity `0.2904 / 0.2448`).
2. **`H1_V2_MONLY_REF`** (Frozen `v2` `dev`-leading candidate; parity `0.5105 / 0.4310 / 0.2889`).
3. **`H1_V31_MERGED_REF`** (Certified `v3.1` clean-bridge reference; parity `0.4901 / 0.4140 / 0.2366`).
4. **`H1_V4_MERGED`** (Primary Path B `H1 v4.0` measured-only + deterministic merge/`K`-estimator).
5. **`H1_V4_RAW`** (`E105-R2` exact `1`-factor contrast `use_merge=False` on bit-identical notes, `0.0` drift).
6. **`H1_V4_S3XC2`** (Stripped `H1 v4.0` notes + byte-frozen `g06_s3x_clust.py` `S3X-C2`, `0.0` drift).
7. **`H1_V4_D15`** (Stripped `H1 v4.0` notes + byte-frozen `D15`, `0.0` drift).

## 6. Exhaustive Pre-Registered Decision Rules (Gap-Free, `E106-A1` + `E107-R2`)

Because `H1` lineage has prior dev exposures (`E105-R5`), **no unseen generalization claim or automatic official champion promotion** follows from `G06 dev` alone. `B3` (`18acc5df...`) and `D15` (`cc7f49fa...`) remain sole official champion and baseline until blind-confirmed promotion. Let `pv2 = paired_det["H1_V4_MERGED_vs_H1_V2_MONLY_REF"]["all_60"]`.

### Material Regression Override (Forces `NULL / REGRESSION` Regardless of `M50`)
Any of the following forces `NULL / REGRESSION`:
- `E105-R1` or symmetry failure (`same_pitch_overlaps > 0`, `short_lt_40ms > 0`, `nonpos_dur > 0`, `digital_silence > 0`, `r0_scale_max_note_diff > 0.0`, `swap_max_note_diff > 0.0`, or `swap_min_clust_ari < 1.0`);
- `det_ctrl["H1_V4_MERGED"]["ta10"] < 0.8755` (`v2` `0.8955 - 0.02`);
- `sweep_rest_fp > 1`, `oct_ctrl_3_fp_ev > 0`, any `rest_*` FP `> 0`, or `m7_06_tp < 6`;
- `clust_paired["H1_V4_MERGED_vs_H1_V2_MONLY_REF"]["all_60"]["ari_snd"]["mean_diff"] < -0.0200` (i.e. `ARI < 0.6374`).

### Mutually Exclusive Outcome Branches (Given Zero Material Regressions)
1. **Breakthrough Leap (`blind_v6` Ready for User Decision):** `H1_V4_MERGED` achieves `all_60 M50_snd >= 0.72` (`pv2["m50_snd"]["p1_t"] < 0.01`), `g06_18 M50_snd >= 0.65`, `all_60 Off50_snd >= 0.42`, AND improves `ExactK` & `oversplit_sum_ratio` over `H1_V4_RAW` (`E105-R2`) with `ARI >= 0.65` -> certify Entry 111, supersede `H1 v2` as `dev`-leading candidate, and present `v4.1` vs `blind_v6` decision to user.
2. **Solid Acoustic-Realism Breakthrough (New `dev`-Leading Candidate; Advance to `v4.1`):** `H1_V4_MERGED` beats `H1_V2_MONLY_REF` with `all_60 M50_snd > 0.56` (`pv2["m50_snd"]["mean_diff"] > +0.0495`, `pv2["m50_snd"]["p1_t"] < 0.01`), `all_60 Off50_snd >= 0.31`, AND improves `ExactK` & `oversplit_sum_ratio` over `H1_V4_RAW` (`E105-R2`) -> certify Entry 111, supersede `H1 v2` as `dev`-leading candidate, and advance cleanly to `H1 v4.1` (disjoint public real-performance audio Option B2 and/or 2-pass iterative residual) toward `80–95%+`.
3. **Marginal Gain (`v4.0` Autopsy Before `v4.1`):** `pv2["m50_snd"]["mean_diff"] > 0.0` (beats `v2`'s `0.5105`), zero material regressions, but does NOT meet **Solid** (`<= 0.56`, or `p1_t >= 0.01`, or `Off50 < 0.31`) -> certify Entry 111 and run zero-new-inference `v4.0` autopsy before deciding next step.
4. **Null / Regression vs `v2`:** `pv2["m50_snd"]["mean_diff"] <= 0.0` OR any Material Regression Override triggers -> record negative finding cleanly and isolate why `GeneralUser-GS.sf2` failed to transfer from `TimGM6mb` to `G06 dev` VSTs before further compute.
- **No `blind_v6` opening is authorized by this protocol.** Any future `blind_v6` run requires explicit user confirmation, completion of `D-E086-5` encrypted Drive vault backup, and a separate Director ratification entry.
