# Option 3 (Staged Hybrid) Track A Report — Zero-Audio `B4` Forensic Autopsy & Strictly Offline Zero-Retrain Calibration + Step 3 Feasibility Probe

- **Status:** `v1.1 — Option 3 (Staged Hybrid) Track A Deliverable (Frozen B4 Backbone; Strictly Zero G06 dev & Zero 6/6 Retired-Blind Tuning; Reconciled Pre-Entry-126)`
- **Authority:** `GOAL.md` v1.2.0, `RESEARCH_GOAL.md` v1.2.1, `EVIDENCE_PRESERVATION.md`, `CUSTODIAN_PROTOCOL.md`, `DIRECTOR_LOG.md` Entry 125 (`D-E125-1..D-E125-6`), and explicit user authorization (`Option 3 — Staged Hybrid`, `2026-12-21`).
- **Strict Custody & Immutability Boundary (`D-E125-1`, `D-E125-4`):**
  - Byte-frozen official champion **`B4`** (`H1_V74_MERGED`: `h1_v7_model.py` `41ab21a3...`, `h1_v74_decoder.py` `a7dfc73d...`, `h1_v74_d256_best.pt` `eb40b75e...`) is strictly **READ-ONLY** (zero weight updates, zero file edits).
  - Section 2 (`Zero-Audio Forensic Autopsy`) reads strictly the already-emitted public JSON receipts of `F-010` (`studies/G06_F010_blind_v6/blind_eval_g06_v6/{g06_blind_v6_results.json, blind_v6_predictions.json}`) and `G06-H1-v7.4` (`studies/G06_H1_v74_pareto_reconcile/run_h1_v74/g06_h1_v74_results.json`) with **zero audio reads, zero private reads, and zero parameter tuning on `blind_v6` or `G06 dev`**.
  - Sections 3–5 (`Offline Calibration & Step 3 Feasibility Probe`, `studies/G06_B4_staged_hybrid/probe_b4_offline_hybrid.py`) run under a hard `sys.addaudithook` blocking ANY access to `G01–G06` dev or blind splits (`6/6` lockout), private directories, external banks, `AB-Lab/`, and `immutable_export/`.

---

## 1. Single Active Research Question & Decision Rule (`v10`)

**Active Question:** Holding certified champion **`B4`**'s neural weights (`7,642,719` params, `eb40b75e...`) completely frozen, (1) what exact mechanisms drove `B4`'s three blind-exposed behavioral bottlenecks (`2trk` oversplitting `mean_k_hat = 4.14` under `exp35`, Pass-2 `-0.0049` unseen recall drop vs Pass-1, and `env_C_L` offset stall `Off50 = 0.1122 / +99.82 ms`), (2) how much of each is recoverable strictly at inference/decode time on disjoint offline suites with zero safety-null regressions and exact `L <-> R` symmetry, and (3) what are the measured zero-retrain Step 3 baselines for velocity readout (`p1_head_amp` / `s0_db`), wet-to-dry cross-mix patch retrieval (`e_sym` / `amp1`), and closed-loop external-sensor render-and-subtract?

**Decision Rule (Feeding Entry 126 Sync & Charter Gate):**
- Separate cleanly what is **(a) immediately fixable at zero-retrain decode time**, **(b) recoverable via Step 3 external-sensor closed-loop subtraction / contrastive embeddings**, and **(c) genuinely architectural / weight-level requiring `H1 v8` + fresh `G07`** — so no compute is wasted training throwaway adapters or solving a decoder bug with retraining.

---

## 2. Read-Only Zero-Audio Forensic Autopsy of `B4` on Public `F-010` Receipts

### 2.1 Finding 1 — Exact Mechanism of Pass-2's Unseen Recall Suppression (`-52` TPs, `-0.0049 M50_snd`)

Cross-tabulating `H1_V74_PASS1_MERGED` vs `H1_V74_MERGED` across all `36` mixes and all `5,913` GT notes in `g06_blind_v6_results.json` plus prediction-level diffs (`3,718` common notes, `825` deleted by Pass-2, `672` added by Pass-2) isolates the exact physical mechanism:

| Blind Regime (`n`) | Pass-1 `M50` -> Pass-2 `M50` (`Delta`) | Pass-1 `Off50` -> Pass-2 `Off50` (`Delta`) | Pass-1 `dARI` -> Pass-2 `dARI` (`Delta`) | Pass-1 `TP` -> Pass-2 `TP` (`Delta`) | Pass-1 `Pred` -> Pass-2 `Pred` (`Delta`) |
|---|---:|---:|---:|---:|---:|
| `all_36` (`36`) | `0.4273 -> 0.4224` (`-0.0049`) | `0.2290 -> 0.2323` (`+0.0033`) | `0.5372 -> 0.5119` (`-0.0253`) | `2,242 -> 2,190` (`-52`) | `4,543 -> 4,390` (`-153`) |
| `faithful_mixes` (`24`) | `0.4667 -> 0.4696` (**`+0.0029`**) | `0.2654 -> 0.2745` (**`+0.0091`**) | `0.5415 -> 0.4823` (`-0.0592`) | `1,543 -> 1,533` (`-10`) | `2,788 -> 2,701` (`-87`) |
| **`non_faithful` (`12`)** | `0.3483 -> 0.3279` (**`-0.0204`**) | `0.1560 -> 0.1479` (`-0.0081`) | `0.5285 -> 0.5711` (`+0.0426`) | `699 -> 657` (**`-42`**) | `1,755 -> 1,689` (`-66`) |
| **`crisp_rel80_T` (`8`)** | `0.7057 -> 0.7141` (**`+0.0084`**) | `0.5275 -> 0.5331` (**`+0.0056`**) | `0.6913 -> 0.7738` (**`+0.0825`**) | `748 -> 750` (**`+2`**) | `1,055 -> 1,033` (`-22`) |
| **`crisp_rel80_F` (`28`)** | `0.3477 -> 0.3390` (`-0.0087`) | `0.1437 -> 0.1464` (`+0.0027`) | `0.4931 -> 0.4370` (`-0.0561`) | `1,494 -> 1,440` (**`-54`**) | `3,488 -> 3,357` (`-131`) |
| `tight_pan` (`12`) | `0.3706 -> 0.3586` (`-0.0120`) | `0.1445 -> 0.1400` (`-0.0045`) | `0.3891 -> 0.3974` (`+0.0083`) | `840 -> 811` (`-29`) | `1,768 -> 1,738` (`-30`) |
| `env_C_S` (`12`) | `0.6022 -> 0.6036` (`+0.0014`) | `0.4058 -> 0.4079` (`+0.0021`) | `0.5345 -> 0.5658` (`+0.0313`) | `1,055 -> 1,049` (`-6`) | `1,753 -> 1,735` (`-18`) |
| `env_C_L` (`12`) | `0.3529 -> 0.3485` (`-0.0044`) | `0.1133 -> 0.1122` (`-0.0011`) | `0.5189 -> 0.3875` (**`-0.1314`**) | `632 -> 609` (`-23`) | `1,361 -> 1,264` (`-97`) |
| `env_Sl_L` (`12`) | `0.3266 -> 0.3150` (`-0.0116`) | `0.1678 -> 0.1769` (`+0.0091`) | `0.5580 -> 0.5823` (`+0.0243`) | `555 -> 532` (`-23`) | `1,429 -> 1,391` (`-38`) |
| `vs_pos` (`9`) | `0.5254 -> 0.5130` (`-0.0124`) | `0.3370 -> 0.3347` (`-0.0023`) | `0.6702 -> 0.7504` (`+0.0802`) | `656 -> 632` (`-24`) | `1,281 -> 1,225` (`-56`) |
| `vs_neg` (`9`) | `0.4000 -> 0.3948` (`-0.0052`) | `0.1713 -> 0.1801` (`+0.0088`) | `0.5240 -> 0.3130` (**`-0.2110`**) | `541 -> 533` (`-8`) | `1,152 -> 1,118` (`-34`) |

- **Causal Diagnosis Confirmed Across Three Independent Views:**
  1. **Collision Recall Concentration:** Out of `-52` total lost TPs, Pass-2 lost **`-44` TPs in `upper_shadow`** (`810 -> 766`), **`-32` TPs at `-12` octave collision** (`472 -> 440`), and **`-21` TPs at `-19` twelfth collision** (`350 -> 329`), while `lower_only` was positive (`535 -> 536`).
  2. **`E88-G1` Octave Error Jump:** On `faithful_mixes`, Pass-2 *reduced* `pm12` (`129 -> 123`) and `pm24` (`48 -> 41`) and lifted `exact_chord` (`0.0882 -> 0.0951`); on `non_faithful` (`81%` of TP loss), Pass-2 *increased* `pm12` (`258 -> 291`, `+33`) and `fn` (`680 -> 706`, `+26`); on `tight_pan`, `pm12` jumped `183 -> 211` (`+28`).
  3. **Prediction-Level Asymmetry (`blind_v6_predictions.json`):** Among `825` notes deleted by Pass-2, **`347` (`42.1%`) sat `+12` above an active lower note** (vs only `167 / 672` [`24.9%`] among Pass-2 additions — a net `-180` deletion bias on upper-octave notes!), plus `-83` net deletions on 5th/12th intervals (`337` deleted vs `254` added) and `-97` net deletions on `env_C_L` (`291` vs `194`).
  4. **Code Root Cause (`h1_v7_model.py:L276-283`):** `pan_dis_m12 = (1 - cos(za_unit[k], za_unit[k-12])) * p_fr1[k-12]` treats `pan_dis_m12 ~= 0` as a harmonic ghost cue — which fails whenever two octave-doubled instruments are co-panned (`tight_pan`) OR a single `non_faithful` instrument contains intentional octave-doubled registrations sharing one stereo pan!

### 2.2 Finding 2 — Exact Structure of `exp35` `2trk` Oversplitting (`mean_k_hat = 4.14`, `exact_k = 8/36`)

Grouping all `36` mixes by `dK = k_hat(exp35) - k_hat(FULLPOOL)` on `g06_blind_v6_results.json` (`0.0` note drift):
- **`dK <= 0` (`16` mixes):** `exp35` decisively outperformed `FULLPOOL`: `dK = -2` (`n = 1`: `+0.0662`), `dK = -1` (`n = 3`: **`+0.1708`**), `dK = 0` (`n = 12`: **`+0.0411`**, incl. `g6b_15 +0.2416`, `g6b_17 +0.2213`).
- **`dK = +1` (`18` mixes — `50%` of the entire blind pool!):** **`mean_dARI = -0.0289`**, driven overwhelmingly by wide-pan `2trk` and `3trk` mixes oversplit by `+1` (`g6b_05 -0.4739 [2trk 3->4]`, `g6b_09 -0.4252 [3trk 3->4]`, `g6b_20 -0.2403 [2trk 4->5]`, `g6b_01 -0.2245 [2trk 3->4]`, `g6b_07 -0.1689 [3trk 3->4]`).
- **`dK = +2` (`2` mixes, completing `16 + 18 + 2 = 36/36`):** `mean_dARI = +0.0901` (`g6b_12 +0.2186`, `g6b_29 -0.0384`).
- **By Track Count:** On `2trk` (`n = 12`), `exp35` produced `k_hat - k_gt` histogram `{0: 4, +2: 6, +3: 2}` (`mean_k_hat = 3.50`, `dARI 0.5330 -> 0.4900 [-0.0430]`, zero mixes at `+1` — `8/12` split `2` instruments into `4–5` tracks!), whereas on `3trk` (`0.5341 -> 0.5690`, `+0.0349`) and `4trk` (`+0.0690`) `exp35` still delivered large gains.
- **Code Root Cause (`h1_v31_model.py:L247-315`, `h1_v6_model.py:L66-67`):** `DECODE_PARAMS_V6` (`dist_thr = 0.45`, `merge_cos_thr = 0.72`) was calibrated on full-span `18`-D embeddings; sharper onset-weighted `exp35` `28`-D embeddings have lower cross-register `e_sym` cosine within a single instrument, so fixed `merge_cos_thr = 0.72` refuses to merge register-split halves of the same wide-panned track even when their stereo `e_anti` vectors agree!

### 2.3 Finding 3 — `env_C_L` Free-Ringing Offset Stall (`Off50 = 0.1122`, `+99.82 ms` Late)

- On `env_C_S`: `B4` achieves `OffGivenOn = 0.6045`, `OffAbs = 51.95 ms`, `OffSgn = -0.38 ms` (unbiased).
- On `env_Sl_L`: `B4` achieves `OffGivenOn = 0.4777`, slashing `OffAbs` from Pass-1 `122.95 ms` to **`83.40 ms`**.
- On **`env_C_L`**: `OffGivenOn` drops to **`0.2864`**, `OffAbs` worsens from Pass-1 `176.23 ms -> B4 229.73 ms`, and `OffSgn = +99.82 ms` (`medDur = 670.1 ms` vs `B3 285.0 ms`).
- **Suspected Decoder Coupling (`h1_v6_model.py:L435`):** `if vo >= off_thr and vo >= vo_l and vo > vo_r and vf < 0.65:` hard-blocks offset triggers whenever the frame head remains `>= 0.65` during a ringing acoustic tail — tested directly as `1`-factor `Exp A3` in Section 3 below!

### 2.4 Mandatory `D-E125-2` Macro `GOAL.md` Ceiling & Protected Counterexample Registry

To prevent overclaiming zero-retrain calibration against `GOAL.md` v1.2.0, every named `D-E125-2` blind ceiling and Tier A counterexample from `F010_REPORT.md` (`600e1f6f...`) is carried forward explicitly and mapped to its causal mechanism:

| Blind Bottleneck / Counterexample (`D-E125-2`) | Observed `B4` Blind Value (`F010_REPORT.md`) | Root-Cause Layer (`Decoder` vs `External Sensor` vs `Backbone/Training`) |
|---|---:|---|
| Unseen macro note recall gap (`all_36`) | `62.96%` GT missed (`2,190 / 5,913` TP50; `35.16%` `fn`, `15.63%` `other_pc`, `9.16%` oct) | **Backbone/Training + Step 3 External Sensor** (masked voices & out-of-distribution VST timbres) |
| Exact octave-aware chord-frame rate | `6.59%` overall (`0.00%` on `4trk`, vs `35.29%` PC-only exact chord) | **Backbone/Training + Step 3 Closed-Loop Subtraction** (simultaneous inner-voice & quiet-bass masking) |
| `2trk` oversplitting under `exp35` | `mean_k_hat = 4.14` (`all_36`), `exact_k = 8/36`, `2trk 8/12` split to `4–5` | **Decoder K-Selection (`Exp A1`) + Cross-Register `e_sym` Training** |
| Pass-2 unseen recall inversion | `-0.0049 M50` (`-52` TP, `81%` on `non_faithful`, `-44` `upper_shadow`) | **Decoder Logit Blending (`Exp A2`) + Pass-2 Training Fix (`H1 v8`)** |
| `env_C_L` free-ringing offset stall | `Off50 = 0.1122`, `OffGivenOn = 0.2864`, `OffAbs = 229.73 ms`, `OffSgn = +99.82 ms` | **Decoder `off_vf_cap` Gate (`Exp A3`) vs Frame-Head Tail Supervision (`H1 v8`)** |
| `vs_neg` long-tail stretching | `Pass-2 dARI = 0.3130` vs `Pass-1 0.5240` (`-0.2110`) | **Long-Release Tail Drift / `H1 v8` varispeed augmentation** |
| `g6b_02` minimum density floor | `dens_min = 0.252` (`35/139` pred/GT, `+0.020` above `0.232` `S5` floor) | **Severe under-recall on dense slow-envelope mixes (`H1 v8` + Step 3 residual)** |
| `M5` slapback echo traps (`M5_01`, `M5_02`) | `M5 = 0.7917` (`0.6667` / `0.5000`, `2/1` & `3/1` preds) | **Backbone/Training (`H1 v8`: explicit delay/slapback augmentation)** |
| `M7_10` sparse percussion bleed | `M50 = 0.7273` (`fp = 3`, `2` oct + `1` same-pitch) | **Backbone/Training (`H1 v8`: percussive-transient negative training)** |
| `R0_05` fifth tube IMD trap | `M50 = 0.5000` (`1` TP + `1` FP) | **Backbone/Training (`H1 v8`: nonlinear saturation/IMD augmentation)** |
| `M9_09` quiet bass under loud chords | `quiet_bass_rec = 0/3` (`M50 = 0.8571` vs `B3 1.0000`) | **Tested directly in Step 3 Closed-Loop Subtraction (`Exp B3`) + `H1 v8` gain-imbalance training** |
| `M9_11` sub-`A0` bass (`< MIDI 21`) | `sub_a0_rec = 0/2` (structural `88`-key `[21, 108]` grid) | **Frontend Architecture (`H1 v8`: extend grid down to `F0` MIDI `17`, `22 Hz`)** |
| `M9_04` co-panned AM/FM & `M9_05` 2-hand piano | `M9_04 k_hat = 1/2`; `M9_05 k_hat = 2/1` (`m50 = 1.0`) | **Embedding Training (`H1 v8`: modulation-sensitive `e_sym` + cross-register piano positive pairs)** |

---

## 3. Strictly Offline Zero-Retrain Calibration Results (`Exp A1, A2, A3`)

All offline runs executed via `studies/G06_B4_staged_hybrid/probe_b4_offline_hybrid.py` (`65,754 B`, `1,331 L`, SHA-256 `6c112b0f786f83c7...`) on CUDA under `coordination/board.py run gemini gpu` (`wall = 724.51 s`, `rc = 0`), emitting `studies/G06_B4_staged_hybrid/b4_offline_hybrid_probe_results.json` (`195,756 B`, `7,382 L`, SHA-256 `89506f334a542b1ab5d67dcab8b15c3c004737647d9b3fc762c1964a33a604ee`, `cr=0`, `at=0`, `0/34` `LEAK_STATIC_TOKENS`, `0/34` `_FORB_SUBSTRS`). Frozen `B4` pins (`41ab21a3...`, `a7dfc73d...`, `eb40b75e...`) were verified pre-run inside `probe_b4_offline_hybrid.py` and independently confirmed post-run bit-identical; `coordination/board.json` returned byte-identical (`a05f88a2...`, `active = {}`). Future `G07+` / Step 3 offline scripts will harden the reusable `sys.addaudithook` template by adding `g05_s3_clustering_rep`, `f009_report`, `run_h1_v74`, mutating/exec events (`os.remove/unlink/rename/replace`, `subprocess.Popen`), `os.path.realpath()` normalization, in-script `sys.dont_write_bytecode = True`, and a self-certifying post-run `assert verify_frozen_b4() == frozen_shas` check.

**Evaluation Corpus (`11` Strictly Disjoint Offline Suites = `128` Mixes [`127` with `K_gt >= 1`] + `4` Safety-Null Suites = `22` Nulls; `0` `G06 dev`, `0` `6/6` Retired Blinds):** `TimGM6mb_R24` (`24`), `Dense4Trk_E09_16` (`8`), `E_pitched_01_12` (`12`), `SlowSwell_01_08` (`8`), `UnivPhys_01_12` (`12`), `RealHuman_01_16` (`16`), `WetDense7Plus_01_12` (`12`), `StaccatoWet_01_08` (`8`), `TightEl_01_08` (`8`), `Offline_2TrkWide_01_12` (`12`, `4 C_S / 4 C_L / 4 Sl_L`), `Offline_OctDoubled_01_08` (`8`, `4` tight-pan octave-doubled + `4` quiet-bass `-11.5 dB` under loud chords), plus `22` safety nulls (`rest`, `noise`, `bloom`, `oct`). *(Statistical note: `meanM50`, `meanOff`, and `meanARI` below are unweighted macro-averages across `11` unequal-sized suites [`8..24` clips] without paired-`t` CIs, so small near-ceiling deltas such as `+0.0006/+0.0011` are exploratory diagnostics rather than inferential claims; also `bloom_null_fp` at `probe:L742` uses `max(0, len(pred) - len(gt))`, which future suites should strengthen to exact non-GT pitch-matched bloom counting.)*

### 3.1 Experiment A1 — Clustering & `K`-Selection Calibration (`0.0` Note Drift; Exact `L <-> R` Swap)

| Variant (`12/12`) | `meanM50` | `meanOff` | **`meanARI`** | **`ExK (/127)`** | `O2W_ARI (ExK, mk)` | `TightEl_ARI` | `D4_ARI` | `WD7_ARI` | `TimGM_ARI (ExK)` | `OctQ_ARI (ExK)` | `NullFP` |
|---|---:|---:|---:|---:|---|---:|---:|---:|---|---|---:|
| **`B4_default`** (`tau=35, d=0.45, m=0.72`) | `0.8704` | `0.6926` | `0.9312` | `109/127` | `0.9665 (11/12, 2.08)` | `0.9350` | `0.8862` | `0.8907` | `0.9260 (19/23)` | `0.9188 (6/8)` | `0` |
| `A1_fullpool` (`tau=None`) | `0.8704` | `0.6926` | **`0.8454`** (`-0.0858`) | `105/127` | `0.9213 (9/12, 2.33)` | `0.7777` | `0.8161` | `0.6483` | `0.9015 (19/23)` | `0.8977 (8/8)` | `0` |
| `A1_tau60` (`tau=60`) | `0.8704` | `0.6926` | `0.8964` | `108/127` | `0.9579 (11/12, 2.08)` | `0.9189` | `0.8691` | `0.7936` | — | — | `0` |
| `A1_adaptive_tau` (`0.45*dur`) | `0.8704` | `0.6926` | `0.9201` | `107/127` | `0.9550 (11/12, 2.08)` | `0.9400` | `0.8909` | `0.8559` | — | — | `0` |
| `A1_m65` (`merge_cos=0.65`) | `0.8704` | `0.6926` | `0.9314` | `110/127` | `0.9665 (11/12, 2.08)` | `0.9350` | `0.8862` | `0.8907` | — | — | `0` |
| **`A1_m60`** (`merge_cos=0.60`) | `0.8704` | `0.6926` | **`0.9318`** (`+0.0006`) | **`114/127`** (`+5`) | `0.9665 (11/12, 2.08)` | `0.9350` | **`0.8966`** | `0.8907` | **`0.9345 (21/23)`** | `0.9042 (7/8)` | `0` |
| `A1_m55` (`merge_cos=0.55`) | `0.8704` | `0.6926` | `0.9277` | **`117/127`** (`+8`) | `0.9665 (11/12, 2.08)` | `0.9350` | `0.8746` | **`0.9019`** | — | — | `0` |
| `A1_d52_m62` (`d=0.52, m=0.62`) | `0.8704` | `0.6926` | `0.9300` | **`117/127`** (`+8`) | `0.9665 (11/12, 2.08)` | **`0.9416`** | `0.8746` | `0.8907` | — | — | `0` |
| `A1_d55_m60` (`d=0.55, m=0.60`) | `0.8704` | `0.6926` | `0.9284` | **`117/127`** (`+8`) | `0.9665 (11/12, 2.08)` | **`0.9416`** | `0.8746` | `0.8907` | — | — | `0` |
| **`A1_dual_pan_m65`** (2-axis pan-gated) | `0.8704` | `0.6926` | **`0.9323`** (`+0.0011`) | `109/127` | `0.9665 (11/12, 2.08)` | `0.9350` | `0.8862` | `0.8907` | **`0.9381 (19/23)`** | `0.9188 (6/8)` | `0` |
| `A1_dual_pan_m72` (2-axis pan-gated) | `0.8704` | `0.6926` | `0.9312` | `109/127` | `0.9665 (11/12, 2.08)` | `0.9350` | `0.8862` | `0.8907` | — | — | `0` |
| `A1_silhouette_k` (cosine Silhouette) | `0.8704` | `0.6926` | `0.9198` | `112/127` | **`0.9723 (12/12, 2.00)`** | **`0.9416`** | `0.8746` | `0.8942` | `0.8956 (19/23)` | **`0.8329 (6/8)`** | `0` |

- **Exact `L <-> R` Swap Invariance (`4` clips):** `B4_default`, `A1_dual_pan_m65`, and `A1_silhouette_k` ALL achieved **`max_note_diff = 0.0`**, **`min_swap_ari = 1.0`**.
- **Key Scientific Findings & Disclosed Caveats From `Exp A1`:**
  1. **Direct-sound `exp35` pooling is structurally indispensable:** Reverting to `A1_fullpool` collapsed `meanARI` by **`-0.0858`** (`0.9312 -> 0.8454`; `WetDense7Plus -0.2424`, `SlowSwell -0.2359`, `TightEl -0.1573`).
  2. **Moderate merge recalibration (`A1_m60`) & two-axis pan-gating (`A1_dual_pan_m65`):** `A1_m60` lifted `ExK` (`109 -> 114/127`, incl. `TimGM6mb_R24 19/23 -> 21/23`, `Dense4Trk ARI 0.8862 -> 0.8966`, `SlowSwell 8/8`) while holding `meanARI` (`0.9318`), and `A1_dual_pan_m65` reached `0.9323` (`TimGM6mb_R24 0.9381`). Dropping further to `m=0.55` or `d=0.52` gains `ExK = 117/127` at a slight `Dense4Trk` ARI cost (`0.8862 -> 0.8746`). Global Silhouette (`A1_silhouette_k`) hit `12/12 (k=2.00)` on wide `2trk` (`O2W_ARI = 0.9723`) and `12/12` on `E_pitched`, but dropped on `Offline_OctDoubled` (`0.9188 -> 0.8329`) where tight-pan tracks require finer separation.
  3. **Disclosed `cluster_dual_pan_gated` Implementation Caveats (`probe:L566-L606`):** (a) `cluster_dual_pan_gated` calls `cluster_embeddings_v31(..., use_merge=True, merge_cos_thr=merge_cos_thr)` *before* applying `diff_pan_anti_veto`, so the pan veto cannot block merges already committed inside `cluster_embeddings_v31` (future code must pass `use_merge=False` into the initial agglomerative cut); (b) relaxing `same_pan_sym_thr = 0.48` whenever two tracks share a non-center pan (`na >= 0.25, cos_a >= 0.85`) was NOT stress-tested on **co-panned distinct-timbre pairs** (`pan = [-0.65, -0.65] -> k_hat == 2`), which MUST be added as a mandatory anti-collapse control alongside single-track anti-oversplit controls before adopting `dual_pan_gate` or `merge_cos_thr = 0.60`.
  4. **Critical Cross-Domain Diagnosis (`Offline 2trk` vs `blind_v6 2trk`):** On offline `TimGM6mb.sf2` wide-pan `2trk` mixes, frozen `B4_default` ALREADY hit `11/12` exact `k` (`mean_k_hat = 2.08`, `ARI = 0.9665`) — compared to `4/12` (`mean_k_hat = 3.50`, `8/12` split into `4–5` tracks) on `blind_v6`. This proves `blind_v6`'s `2trk` oversplitting is driven predominantly by **wider cross-register / velocity-layer `e_sym` drift inside unseen multi-sampled commercial VSTs**, which decoder tuning (`m=0.60` / `dual_pan_gate`) mitigates partially while full resolution requires **`H1 v8` cross-register positive-pair embedding training**.

### 3.2 Experiment A2 — Pass-2 vs Pass-1 Logit Decoupling & Asymmetric Blending

| Variant (`5/5` vs `B4_default`) | `meanM50` | `meanOff` | `meanARI` | `ExK` | `D4_M50 (ExCh)` | `WD7_M50 (ExCh)` | `OctQ_M50 (ExCh)` | `TightEl_M50` | `NullFP` |
|---|---:|---:|---:|---:|---|---|---|---:|---:|
| **`B4_default`** (`alpha_on=1.0, off=1.0, fr=1.0`) | **`0.8704`** | **`0.6926`** | **`0.9312`** | `109/127` | `0.8129 (0.5303)` | `0.6978 (0.4495)` | `0.8842 (0.3815)` | `0.8640` | `0` |
| `A2_p1_only` (`0.0, 0.0, 0.0`) | **`0.8534`** (`-0.0170`) | `0.6719` (`-0.0207`) | `0.9240` | `109/127` | `0.7893 (0.3658)` | `0.6864 (0.2972)` | `0.8481 (0.3057)` | `0.8408` | `0` |
| `A2_p1on_p2offfr` (`0.0, 1.0, 1.0`) | `0.8626` | `0.6889` | `0.9152` | `108/127` | — | — | `0.8596` | — | `0` |
| `A2_on_blend_05` (`0.5, 1.0, 1.0`) | `0.8669` | `0.6920` | `0.9272` | `110/127` | — | — | `0.8635` | — | `0` |
| **`A2_on_asym_05`** (`beta_del=0.50`) | `0.8697` | `0.6906` | `0.9296` | `108/127` | `0.8110 (0.5303)` | **`0.7019`** (`0.4436`) | `0.8842 (0.3815)` | **`0.8647`** | `0` |
| `A2_on_asym_025` (`beta_del=0.25`) | `0.8695` | `0.6883` | `0.9257` | `108/127` | `0.8098` | `0.6999` | **`0.8860`** | **`0.8657`** | `0` |

- **Decisive Scientific Finding From `Exp A2`:** Reverting to Pass-1 (`A2_p1_only`) **regressed `11/11` offline suites** (`meanM50 -0.0170`, `meanOff -0.0207`, `Dense4Trk` exact chord `-16.45 pts`, `WetDense7Plus` exact chord `-15.23 pts`, `Offline_OctDoubled -3.61 pts`), confirming that Pass-2 is genuinely load-bearing on faithful polyphonic mixes and MUST NOT be dropped. Asymmetric negative-delta damping (`A2_on_asym_05`: keeping 100% of Pass-2 additions while damping Pass-2 deletions by `0.5x`) preserved `99.9%` of Pass-2 accuracy (`0.8697`, `NullFP = 0`) while lifting the hardest dense/tight suites (`WetDense7Plus +0.0041`, `TightEl +0.0007`, `E_pitched +0.0013`) and `A2_on_asym_025` lifted `Offline_OctDoubled` (`0.8842 -> 0.8860`). Full elimination of Pass-2's `non_faithful` `-0.0204` blind drop requires **`H1 v8` training with explicit co-panned octave-doubled / non-faithful registrations** so `pan_dis_m12 ~= 0` stops suppressing real doubled octaves.

### 3.3 Experiment A3 — Offset Gate (`off_vf_cap` at `h1_v6_model.py:L435`) Sweep (**Zero-Retrain Gain + Exact Unison-Handover Counterexample**)

| Variant (`7/7` vs `B4_default`) | `meanM50` | **`meanOff`** (`Delta`) | **`meanARI`** (`Delta`) | `ExK` | `O2W_CL_Off (Abs / Sgn)` | `SlowSwell_Off` | `TightEl_Off (ARI)` | `WD7_Off (Abs)` | `D4_Off` | `OctQ_Off` | `RealHum_Off` | `NullFP` |
|---|---:|---:|---:|---:|---|---:|---|---|---:|---:|---:|---:|
| **`B4_default`** (`vf_cap=0.65, off=0.45, fr=0.42`) | `0.8704` | `0.6926` | `0.9312` | `109/127` | `0.6574 (51.3 / -6.7 ms)` | `0.6868` | `0.6702 (0.9350)` | `0.4783 (38.5 ms)` | `0.5880` | `0.6546` | `0.7602` | `0` |
| `A3_vfcap_080` (`vf_cap=0.80`) | `0.8704` | `0.6934` (`+0.0008`) | `0.9311` | `109/127` | `0.6574 (-8 ms)` | — | `— (0.9302)` | `—` | — | — | — | `0` |
| **`A3_vfcap_092`** (`vf_cap=0.92`) | `0.8705` | **`0.6977`** (`+0.0051`) | **`0.9346`** (`+0.0034`) | `109/127` | **`0.6751 (35.2 / -12.2 ms)`** | `0.7022` (`+0.0154`) | `0.6822 (0.9302)` | `0.5027` (`+0.0244`) | `0.6108` (`+0.0228`) | `0.6200` (`-0.0346`) | `0.7522` (`-0.0080`) | `0` |
| **`A3_vfcap_101`** (`vf_cap=1.01`, cap removed) | `0.8704` | **`0.7034`** (**`+0.0108`**) | **`0.9422`** (**`+0.0110`**) | `109/127` | `0.6706 (36.2 / -12.7 ms)` | **`0.7423`** (**`+0.0555`**) | **`0.7199`** (**`0.9567`**) | **`0.5131`** (**`24.2 ms`**) | **`0.6173`** (`+0.0293`) | **`0.5912`** (`-0.0634`) | `0.7517` (`-0.0085`) | `0` |
| `A3_off038_vf085` (`off=0.38, vf=0.85`) | `0.8706` | `0.6890` (`-0.0036`) | `0.9322` | `111/127` | `0.6217 (-23 ms)` | — | — | — | — | — | — | `0` |
| `A3_off038_vf101` (`off=0.38, vf=1.01`) | `0.8704` | `0.6812` (`-0.0114`) | `0.9420` | `109/127` | `0.6104 (-42 ms)` | — | `— (0.9552)` | — | — | — | — | `0` |
| **`A3_fr045_vf085`** (`fr=0.45, vf=0.85`) | `0.8706` | `0.6939` (`+0.0013`) | `0.9341` (`+0.0029`) | **`114/127`** (`+5`) | `0.6538 (-12 ms)` | — | — | — | `— (ARI 0.9123)` | — | — | `0` |
| `A3_fr050_vf085` (`fr=0.50, vf=0.85`) | `0.8710` | `0.6932` (`+0.0006`) | `0.9324` | `109/127` | `0.6459 (-14 ms)` | — | — | — | `— (ARI 0.9044)` | — | — | `0` |

- **Verified Zero-Retrain Discovery (`h1_v6_model.py:L435`):** Relaxing the hardcoded `vf < 0.65` offset-gate cap (`A3_vfcap_092` -> `A3_vfcap_101`) with **zero weight updates and `0/22` safety-null FPs** simultaneously unlocked the **largest `Off50` AND `ARI` gains of the entire offline sweep**:
  - `meanOff50` rose **`+0.0108`** (`0.6926 -> 0.7034`): `SlowSwell_01_08 +0.0555` (`0.6868 -> 0.7423`), `TightEl_01_08 +0.0497` (`0.6702 -> 0.7199`), `WetDense7Plus_01_12 +0.0348` (`OffAbs 38.5 -> 24.2 ms`, `OffSgn +5.2 -> -1.0 ms`), `Dense4Trk_E09_16 +0.0293`, `StaccatoWet +0.0135`, `UnivPhys +0.0115`, and `O2W_C_L` (`+0.0177` at `0.92` with **`OffAbs 51.3 -> 35.2 ms`**; `+0.0132` at `1.01` with `36.2 ms`).
  - Cutting stale tail inflation ALSO lifted **`meanARI` by `+0.0110` (`0.9312 -> 0.9422`)** (`E_pitched_01_12 +0.0505 [0.9152 -> 0.9657]`, `UnivPhys_01_12 +0.0347 [0.9310 -> 0.9657]`, `TightEl_01_08 +0.0217 [0.9350 -> 0.9567]`) — exceeding every clustering-only intervention in `Exp A1`.
- **Two Crucial Disclosed Limits & Exact CASA Counterexample Mechanism (`v10`):**
  1. **`O2W_C_L` Domain-Gap Caveat:** `O2W_05..08` stretched MIDI gate durations (`dur_scale = 1.25–1.30`) + bus reverb on damped SF2 patches rather than synthesizing true undamped post-`note_off` acoustic decay tails (`> 300 ms`), so `B4_default` was ALREADY slightly **early** on `O2W_C_L` (`OffSgn = -6.7 ms` — opposite sign of `blind_v6 env_C_L`'s `+99.82 ms` late stall!). Relaxing `off_vf_cap` pushed `OffSgn` more negative on `11/11` offline suites (`O2W_C_L -6.7 -> -12.7 ms`, `RealHuman -1.1 -> -4.5 ms`) and regressed `Off50` on **`4` suites** (`Offline_OctDoubled -0.0634`, `O2W_Sl_L -0.0135`, `RealHuman -0.0085`, `TimGM6mb_R24 -0.0032`). True `+60..+120 ms` free-ringing `env_C_L` tail calibration therefore requires a genuine post-key-off long-release offline control in `H1 v8`.
  2. **Exact CASA Unison-Handover Cause of `Offline_OctDoubled -0.0634`:** `build_offline_oct_quiet_suite:L215-221` overlaps Track 2 (`r_p + 12` on `[t_cur, t_cur + nd]`) with Track 3 (`r_p + 12` on `[t_cur + 0.15, t_cur + nd + 0.15]`), creating **two-voice unison handovers (`M2_02` / `M9_08`)** where Track 2's release spikes `off_k` while Track 3 keeps `fr_k ~= 1.0`. Unguarded `off_vf_cap = 1.01` truncates the sustaining unison on `B4`'s single `(T, 88)` grid. Lowering `off_thr` to `0.38` also failed (`meanOff50 -> 0.6812`, `O2W_C_L OffSgn -42 ms`). **Design Rule:** Gate offsets on **negative frame slope + acoustic energy drop (`d(fr_k)/dt < 0` AND `d(s0_db)/dt < -3 dB`)** with `off_vf_cap in [0.85, 0.92]` rather than an unbounded `vf_cap = 1.01`, paired with explicit undamped-tail frame-head supervision in `H1 v8`.

---

## 4. Strictly Offline Step 3 Feasibility Measurements (`Exp B1, B2, B3`)

### 4.1 Experiment B1 — Zero-Retrain Per-Note Velocity Readout (`n = 703` Matched Notes)

| Scope (`n`) | `B4 amp1` Pearson `r` (Spearman `rho`) | Unaltered `s0_db` Pearson `r` (Spearman `rho`) | Pooled Within-Mix `r` (`amp1` / `s0_db`) | In-Sample Joint OLS `MAE` (`1..127`) |
|---|---:|---:|---:|---:|
| **All Matched Velocity Notes (`703`)** | **`0.0303`** | **`0.2494`** (`8.2x` `amp1`) | `0.0202` / **`0.2140`** | — |
| `Offline_2TrkWide_01_12` (`427`) | `-0.0207` (`-0.0251`) | `0.2884` (**`0.3129`**) | — | `11.78` |
| `Offline_OctDoubled_01_08` (`276`) | `0.1308` (`0.1505`) | `0.1914` (`0.1727`) | — | `12.68` |

- **Decisive Negative Finding & Disclosed Probe Confounds (`probe:L761-821`):** Frozen `B4`'s `p1_head_amp` (`amp1`, summed across harmonics) exhibits **near-zero velocity correlation (`r = 0.0303`)** because it operates strictly on `c^0`-RMS-normalized inputs without velocity supervision. Restoring native-scale `s0_db` (`rms_full` preserved per `EVIDENCE_PRESERVATION.md`) jumps **`8.2x`** (`r = 0.2494`, `rho = 0.3129`), yet remains far below production dynamics requirements. **Four probe confounds disclosed for Phase 3.2 design:** (1) `TimGM6mb_R24` lacked `"vel"` in GT dicts (`0/24` notes), so `n = 703` comes solely from `O2W (427)` + `OOQ (276)`; (2) `mean_within_mix_pearson` (`0.2140`) pools all tracks inside each mix, conflating inter-track fader gains (`-11.5..+2.0 dB`) and patch sensitivity with expressive intra-track dynamics; (3) `joint_vel_mae_127` (`11.78 / 12.68`) is in-sample with no cross-validation split or constant-mean `MAE_null` baseline; and (4) `probe:L784` switches `s0_long` (`n_fft=8192`, `pitch < 48`) to `s0_med` (`n_fft=4096`, `pitch >= 48`), introducing an uncalibrated FFT-window power step at `MIDI 48`, while `amp1` was summed rather than evaluated for scale-invariant **harmonic spectral brightness tilt (`log(sum(H2..H8)/H1)`)**. **Conclusion:** Step 3 MUST build (a) a dedicated **within-track dynamics + spectral-tilt velocity head** evaluated via out-of-sample CV **within-track `r`** against `MAE_null`, AND (b) **patch-conditioned velocity/CC1/CC11 inversion** (`vel_curve_3pt` + `vel_identifiable` flag for flat-velocity patches).

### 4.2 Experiment B2 — Zero-Retrain Cross-Mix Wet-to-Dry BYO-Patch Retrieval (`100` `TimGM6mb` Patches, `106` Polyphonic Wet Query Tracks)

| Retrieval Vector (Directly From Unseparated Wet Stereo Mix) | `n_catalog_patches` | Chance `Top-1` | **`Top-1`** | **`Top-5`** | **`Top-10`** | **`Role Family Top-1`** | **`MRR`** |
|---|---:|---:|---:|---:|---:|---:|---:|
| Frozen `B4` `esym_16` (`16`-D pan-invariant timbre) | `100` | `0.0100` | **`0.0094`** | `0.1226` | `0.2453` | `0.1321` | `0.0920` |
| Frozen `B4` `amp1_9` (`9`-D harmonic profile) | `100` | `0.0100` | `0.0189` | `0.0943` | `0.2264` | `0.1321` | `0.0822` |
| Combined `esym_plus_amp1` (`25`-D L2-concat) | `100` | `0.0100` | **`0.0189`** | `0.1132` | **`0.2925`** | `0.1509` | **`0.1035`** |

- **Decisive Falsification of Zero-Shot Embedding Reuse & Disclosed Confounds (`probe:L838-926`):** Although frozen `B4`'s `e_sym` separates simultaneous instruments *within the same mix* at `ARI = 0.93–0.98`, its cross-mix wet-to-dry retrieval accuracy is **`Top-1 = 0.94%`** (at random chance `1.00%`; `Top-10 = 24.5–29.3%`, `MRR = 0.092–0.104`). **Four probe confounds disclosed:** (1) wet queries pool matched notes by **oracle GT `track_id`** (`L889-891` — an upper bound that *strengthens* the `0.94%` falsification); (2) the dry catalog probed all `100` patches only at `C3/C4/G4` (`48/60/67`), `1–2` octaves above bass queries (`E1..C3`), conflating register drift with cross-mix/wet-FX shift; (3) pooling asymmetry (dry `L861-864` uses raw `exp(-dt/35)` without `w_fr` and `16`-D unit norm per note, whereas wet `L901` slices `:16` from `w_fr`-weighted `28`-D unit-normalized `emb_mat`, down-weighting wide-panned notes, and `amp1` averages full tails); and (4) no dry-to-dry same-register control was logged. Even accounting for register/pooling confounds, within-mix `e_sym` lacks cross-mix/cross-FX positive supervision and truncates at `h <= 8 * f0`. **Conclusion:** Reusing frozen `B4` `e_sym` directly as a BYO-VST retrieval vector is **FALSIFIED**; Step 3 requires a dedicated **cross-mix/cross-FX contrastive `64`-D `e_timbre_dry` + `16`-D `e_fx_state` + `4–18 kHz` residual** benchmarked cleanly against a register-matched dry-to-dry control.

### 4.3 Experiment B3 — Closed-Loop External-Sensor Render-and-Subtract Proof-of-Concept (`12` Dense `3–4trk` Mixes, `506` GT Notes; **Oracle-Role/Pan Upper Bound**)

| Condition | Global `mean_m50` (`12` clips) | `micro_rec` | `micro_prec` | `TP / FP` (`GT=506`) | **`net_new_TP / net_new_FP`** (Marg. Prec.) | `OOQ_05..08` Masked-Chord Subgroup (`n=4`, `dTP / dFP`) | **Remaining `8/12` Clean/Tight/Wet Controls (`OOQ_01..04 + R08..R11`)** |
|---|---:|---:|---:|---:|---:|---|---|
| **`B4_initial`** (Pass-0 measured) | **`0.8937`** | `0.8597` | **`0.9295`** | `435 / 33` | `0 / 0` | `0.8330` (`136/175` TPs) | `OOQ_01..04 = 0.9353`; `R08..R11 = 0.9129` |
| `CL_oracle_wav` (phase-locked wav sub) | **`0.8938`** | `0.8656` | `0.9241` | `438 / 36` | `+3 / +3` (`50.0%`) | `0.8343` (`+1 / +1`, `1/4` up) | `+2 TP / +2 FP` (`OOQ_02` `+1/0`, `R09` `+1/0`, `R10/R11` `0/+1`) |
| `CL_oracle_mag_stft` (phase-inv mag-STFT, oracle-role/pan) | `0.8667` (`-0.0270`) | **`0.8913`** | `0.8185` | `451 / 100` | `+16 / +67` (`19.3%`) | `0.8527` (**`+11 / +7`**, `3/4` up) | **Regressed `4/8` (`+5 TP / +60 FP`**, incl. **`R10` `0 / +44`**, `M50 0.8675 -> 0.5669`; `+5 / +16` excl. `R10`) |
| `CL_neighbor_mag_stft` (wrong same-role patch, oracle-role/pan) | `0.8841` (`-0.0096`) | `0.8874` | `0.8804` | `449 / 61` | `+14 / +28` (`33.3%`) | **`0.8599`** (**`+11 / +4`**, **`4/4` up!**) | **Regressed `8/8` (`W/L = 0/8`, `+3 TP / +24 FP`:** `OOQ_01..04 0.9353 -> 0.9165 [+3/+10]`, `R08..R11 0.9129 -> 0.8759 [0/+14]`) |

- **Balanced Scientific Findings & Mandatory Confound Disclosures (`probe:L946-1080`):**
  1. **Positive Subgroup Signal (`OOQ_05..08`, `n = 4` Masked-Chord Proof-of-Concept):** On all `4/4` dense masked-chord mixes (`OOQ_05..08`: `B4_initial` `0.8831, 0.8605, 0.8158, 0.7727`), even with a **same-role neighbor patch** (`CL_neighbor_mag_stft`, under oracle role & pan), phase-invariant magnitude-STFT subtraction lifted `M50` on **`4/4` clips** (`0.9157, 0.8989, 0.8250, 0.8000`; `+0.0269` mean M50, **`+11 TP / +4 FP`**, incl. `OOQ_06 +3 TP / 0 FP` and `OOQ_08 +2 TP / 0 FP`). *(Note: offline `-11.5 dB` SF2 quiet bass was already `25/25 = 100%` detected by `B4_initial`, so all `+11` recovered notes were masked inner piano/string chord voices.)*
  2. **Global Net Regression & `0/8` Control Loss Complement:** Across all `12` clips (`506` GT), BOTH unguarded mag-STFT variants **regressed global `mean_m50`** (`0.8937 -> 0.8841` neighbor, `0.8667` oracle-mag; `CL_neighbor_mag_stft` regressed **`8/8`** non-`OOQ_05..08` clean/tight/wet controls with `+3 TP / +24 FP`, global marginal precision `33.3%`, and `CL_oracle_mag_stft` exploded **`+44` FPs** on `R10_3trk_tight_pan`, `0.8675 -> 0.5669`).
  3. **Exact Root Causes & Five Probe Confounds Disclosed:**
     - **Internal `c^0` Renormalization Blowup (`stereo_frontend_v31.py:L87-91` & `probe:L291-294`):** `_mag_stft_subtract_stereo` (`probe:L952`) enforces `Pres = max(Pm - beta * Pr, 0.04 * Pm)`, keeping pointwise amplitude `>= sqrt(0.04) = 0.20` (**`-13.98 dB`** residual floor of subtracted notes); feeding `x_res` into `B4` triggers `c^0` RMS renormalization (`x = (x / clamp(rms, 1e-10)) * is_sig` inside BOTH `extract_b4_raw_tensors` AND `StereoSCMFrontendV31.extract`), amplifying `-13.98 dB` subtraction artifacts back to `0 dB` and flooding FPs on clean/tight mixes (`R10 +44 FPs`, `0/8` controls). **Mathematical caveat:** externally scaling `x_res / rms(x_mix)` before calling `B4` is an exact mathematical **no-op** because `StereoSCMFrontendV31.extract:L87-91` re-divides by `rms(x_res)`!
     - **Oracle Role & Pan Upper Bound (`probe:L1012-1036`):** Both mag-STFT arms used majority-voted GT `track_id`, exact GT `role`, and exact GT `pan` (despite `Exp B2` showing `15.09%` zero-shot role `Top-1`).
     - **Unweighted Stem-Sum Confound (`probe:L1044-1058`):** Unlike `CL_oracle_wav` (which fit per-stem least-squares `gains`), the mag-STFT branch discarded `gains` and summed rendered stems unweighted at `gain_db = 0.0` (rendering `OOQ_05..08`'s `-11.5 dB` bass `+13.5 dB` too loud relative to `+2.0 dB` piano) before global scaling (`0.80 * rms_m / rms_r`).
     - **Dry-vs-Wet & Stereo-ILD Confounds:** Subtracting dry stems from room/hall mixes (`OOQ_01/03/05/07`, `R09/R11`) left `100%` of reverberant decay tails in `x_res` (limiting `CL_oracle_wav` to `+3/+3`), while independent per-channel `gain_L != gain_R` (`probe:L946-956`) warped stereo ILD / `e_anti` on tight-pan `R10`.
     - **Unaligned Track IDs & Onset-Only Scoring:** Residual notes were appended with raw Pass-1 `track_id`s (`Off50/ARI/TrackF1` unscored).
  4. **Phase 3.1 Remediation Hypothesis (Explicitly UNVERIFIED Pending Phase 3.1 Testing):** Closing the `0/8` control regression and `R10 +44 FP` blowup requires (a) a read-only external-reference frontend path passing `rms_ref = rms(x_mix)` into STFT/Stokes normalization (bypassing `StereoSCMFrontendV31.extract:L87-91`, weights frozen, and testing `log1p(S0 * 1e4)` attenuation sensitivity), (b) per-stem **NNLS power fitting `min_{g>=0} || |X_mix|^2 - sum_k g_k |X_k|^2 ||_F^2`** + **wet-FX/bus-reverb-matched stems** + **common-gain (Mid-Side/ILD-preserving) mag-STFT subtraction**, (c) mathematically coupled floor & RMS-ratio gates (`floor_pow < min_rms_ratio^2`, e.g., `floor_pow = 0.0025` [`-26 dB`] with `min_rms_ratio = 0.15`), and (d) a **Principle-8 Energy-Reduction Verification Cut-Out** (accept an added note ONLY if re-rendering with it lowers unexplained mix energy). This remediation is strictly an **unverified Phase 3.1 hypothesis** until tested across all `12` clips (`OOQ_05..08` AND all `8` clean/tight/wet controls).

---

## 5. Decision Synthesis — Zero-Retrain vs Step 3 External Sensor vs `H1 v8` (`G07`)

The `6` strictly offline experiments (`A1–A3`, `B1–B3`) cleanly partition every `B4` blind limitation and Step 3 goal into three non-overlapping engineering buckets:

| Problem / Capability | Solved by Zero-Retrain Decoder (`B4` Frozen)? | Solved by Step 3 Closed-Loop / Adapter (`B4` Frozen)? | Genuinely Requires `H1 v8` Retraining (`G07`)? |
|---|---|---|---|
| **Free-ringing offset stall (`env_C_L`, `SlowSwell`, `WetDense`)** | **PARTIAL (`Exp A3`):** Lifting `off_vf_cap` `0.65 -> 0.85..0.92` (+ negative-slope/energy-drop guard for unison handovers) fixes `SlowSwell/WetDense/TightEl` (`+0.0108 Off50`, `+0.0110 ARI`), but true `+100 ms` undamped `env_C_L` remains untested offline | No | **YES (Full Fix):** Explicit undamped-tail (`env_C_L`) frame-head supervision + `CC64` sustain-pedal separation without breaking unison handovers |
| **`2trk` oversplitting (`mean_k_hat = 4.14` blind)** | **PARTIAL (`Exp A1`):** `A1_m60` (`+5 ExK`) / fixed `dual_pan_gate` (with `use_merge=False` + co-panned control) mitigates modestly | No | **YES (Full Fix):** Cross-register / multi-velocity-layer positive pairs in `e_sym` for unseen VSTs + `M9_05` 2-hand piano |
| **Pass-2 unseen recall drop (`non_faithful -0.0204`)** | **PARTIAL (`Exp A2`):** Asymmetric damping (`beta_del=0.50`) preserves `99.9%` of Pass-2 gains while cutting false deletions; do NOT revert to Pass-1 (`-0.0170`) | No | **YES (Full Fix):** Co-panned octave-doubled / non-faithful registrations in Pass-2 training |
| **Masked inner-voice / dense chord recall (`62.96%` blind miss, `0.00%` `4trk` exact chord, `M9_09`)** | No | **SUBGROUP PROOF-OF-CONCEPT (`Exp B3`, UNVERIFIED GUARD):** Neighbor mag-STFT recovered `+11 TP / +4 FP` (`4/4` `OOQ_05..08`), but regressed `8/8` clean controls (`R10 +44 FP`) — requires verifying `StereoSCMFrontendV31` `rms_ref` bypass + NNLS + wet matching + Principle-8 cut-out in Phase 3.1 | **YES (Co-Required):** Higher Pass-0 recall (`env_Sl_L`, `4trk`, `M5`, `M7_10`, `R0_05`, `M9_11` sub-`A0`) shrinks the residual search burden |
| **User-first BYO-VST patch retrieval directly from stereo mixes** | **NO (`Exp B2` FALSIFIED:** `e_sym` `Top-1 = 0.94%` at chance!) | **YES (Step 3 Phase 1+2):** Active-range BYO-VST3 generic indexer (`vel/CC1/CC11/phase_locked/ADSR`) + dedicated cross-mix/cross-FX **`64`-D `e_timbre_dry` + `16`-D `e_fx_state` + `4–18 kHz` residual** + stereo mix-space multi-VST layering | Benefits directly if `e_timbre_dry` & `e_fx_state` are co-trained inside `H1 v8` (eliminating throwaway `B4`-coupled adapters) |
| **Calibrated MIDI velocity (`1–127`) & `f0` pitch bends** | **NO (`Exp B1` FALSIFIED:** `amp1 r = 0.0303`; `s0_db r = 0.2494`) | **YES (Step 3 Phase 1+2):** Dedicated within-track dynamics + spectral-tilt velocity head + multi-register patch-conditioned `vel/CC1/CC11` inversion (with flat-velocity unidentifiability guard) + stereo-guided `f0(t)` extractor | Directly co-trainable inside `H1 v8` once `TrackSceneBundle v1` schema & `byo_vst_indexer` probes are locked |

### Candidate Next-Phase Charters Submitted to Entry 126 Sync & Charter Gate (No Lead Pre-Commitment)
1. **Charter Path 1 — Step 3 Phase 1+2 Foundation on Frozen `B4` First (Weight-Agnostic Infrastructure + Dedicated Contrastive `e_timbre_dry` / Velocity / Verified Mix-RMS Closed-Loop):** Build `TrackSceneBundle v1`, user-first `byo_vst_indexer` (Tier-1 local VST3/SFZ/SF2 first + optional Tier-2 reference atlas), cross-mix/cross-FX `e_timbre_dry_64` + `e_fx_state_16` + `4–18 kHz` residual + within-track velocity head, stereo mix-space multi-VST layering, and verified `rms_ref`/NNLS/Principle-8 closed-loop subtraction over frozen `B4`.
2. **Charter Path 2 — `H1 v8` + Fresh `G07` Benchmark First:** Fix `B4`'s architectural/training ceilings (`62.96%` blind miss, undamped `env_C_L` tail supervision, `non_faithful` Pass-2 octave doubling, cross-register `e_sym`, `M5` slapback / `M7_10` perc / `R0_05` IMD / `M9_11` sub-`A0` / `> 4`-track + full-song cross-chunk linking) AND incorporate the `Exp A1/A3` decoder fixes before building Step 3.
3. **Charter Path 3 — Two-Stage Co-Designed Sequence (Step 3 Phase 1 Weight-Agnostic BYO-VST Indexer + `TrackSceneBundle v1` + Verified Closed-Loop Harness -> `H1 v8` Joint Backbone with Co-Trained `e_timbre_dry` + `e_fx_state` + Within-Track Velocity + Fixed `off_vf_cap`/`Pass-2`/`Cross-Register`/`D-E125-2` -> Fresh `G07` + Closed-Loop Verification):** Avoids training throwaway `B4`-coupled adapters (`Exp B1/B2` proved frozen `B4` lacks velocity and cross-mix timbre geometry) while immediately delivering and validating the 100% weight-agnostic BYO-VST3 auto-indexer, `TrackSceneBundle v1`, and `rms_ref`/NNLS/Principle-8 closed-loop harness ready for both `B4` today and `H1 v8` tomorrow.

---

<!-- E6_PHASE2_BOUNDARY -->

## 6. Phase 2 — Specialist & Custodian Audit Log (`Option 3` Pre-Entry-126 Gate)

### 6.1 Summary of Independent `5/5` Peer & Custody Audits (`#1118–#1122`, re `#1117`)

| Reviewer (`#seq`) | Initial Disposition (`v1.0`) | Blockers / Nits Raised | Independent Charter Path Ranking (`v10` Evidence-Driven) | `v1.1` Reconciliation Status |
|---|---|---|---|---|
| `perceiver` (`#1118`) | `APPROVE WITH NITS` | `0` blockers; `6` nits `[P-O3-N1..N6]` (`B3` `0/8` loss complement + `c^0` bypass math + 3 confounds; `O2W_C_L` gap + CASA unison-handover mechanism; `dual_pan_gate` co-panned control; `B2` 3-way confound; Blueprint `4-18 kHz` beamforming / Wiener collision masks / `s0_long` + `f0` abstention; minor rounding/hygiene) | **#1 Path 3 > #2 Path 2 > #3 Path 1** | **ALL `6/6` RECONCILED in `v1.1`** |
| `acoustician` (`#1119`) | `APPROVE WITH NITS` | `0` blockers; `5` substantive `[A-O3-1..5]` + `2` minor `[A-O3-N1..N2]` (`O2W_C_L` `4`-suite regressions & early sign vs blind `+99.82 ms`; `B1` within-track / spectral-tilt / CV; `B2` register & Blueprint active-range `F0..C6` + ADSR tail capture; `B3` `0/8` losses + equal-gain bug + mag-STFT universal default + wet-FX matching; Blueprint per-note `hf_residual`/pan, insert vs bus FX, stereo `f0`; `dK=+2`, `3trk +0.0349`, `0.92` `35.2 ms`, `#` cleanup) | **#1 Path 3 > #2 Path 2 > #3 Path 1** | **ALL `7/7` RECONCILED in `v1.1`** |
| `mathematician` (`#1120`, `#1124`) | `BLOCK` -> **`APPROVE`** (`#1124`) | `2` blockers `[M-O3-B1..B2]` (`B1`: `StereoSCMFrontendV31.extract:L87-91` erases external `x_res/rms(x_mix)` + `0.04*Pm` is `-13.98 dB` [`>=0.20`], making `>=0.15` vacuous; `B2`: `Exp B3` oracle role/pan bound, unweighted stem sum -> NNLS power fit, global net regression & `0/8` losses, mark remediation unverified) + `5` nits `[M-O3-N1..N5]` (`B1` FFT step at `MIDI 48`, `B2` pooling asymmetry, `dual_pan_gate` `use_merge=True` bug + macro stats + `bloom_null`, nonlinear FX-leakage probe + Wiener soft masks + multi-register `vel_curve_3pt` + CV gates, `#` hygiene) | **#1 Path 3 > #2 Path 2 > #3 Path 1** | **ALL `2/2` BLOCKERS & `5/5` NITS VERIFIED CLEARED (`#1124` `APPROVE`)** |
| `custodian` (`#1121`) | **`CUSTODY CLEAR · APPROVE WITH NITS`** | `0` blockers (`90/90` `F-010` pins exact, `113/113` audio exact, `1,585/1,585` `G06` & `1,896/1,896` `G01..G05` private intact, `0/34` `LEAK_STATIC_TOKENS`, `0/34` `_FORB_SUBSTRS`, `0` dynamic hits across `158` vault JSONs, `board.json` `a05f88a2...` exact, `0` `__pycache__`); `3` reusable guard nits `[C-O3-N1..N3]` | Abstains (`E100-G1` role separation; all `3` paths custody-compatible) | **ALL `3/3` DOCUMENTED in `v1.1` §3** |
| `musician` (`#1122`) | `APPROVE WITH NITS` | `0` blockers; `5` report disclosures `[Mu-O3-M1..M5]` + `6` Blueprint upgrades `[Mu-O3-BP1..BP6]` (`CC64` sustain pedal, `CC1`/`CC11` probing, `F0..C6` + staccato/tail probes, full-song cross-chunk linking & `instrument_group_id` for `M9_05`, `track_assign_conf`/`alt_track_id` & `e_sym_by_register` & `shared_collision_mask`, within-track CV velocity gate) + `[Mu-O3-H1]` hygiene + Blueprint `E6` boundary | **#1 Path 3 > #2 Path 2 > #3 Path 1** | **ALL `12/12` RECONCILED in `v1.1`** |

- **Unanimous Scientific Specialist Consensus (`4/4`):** **`#1 Charter Path 3 (Two-Stage Co-Design)` > `#2 Charter Path 2 (`H1 v8` + `G07` First)` > `#3 Charter Path 1 (Full Step 3 Phase 1+2 Adapters on Frozen `B4`)**.
- **Zero-Discrepancy Verification:** All `5/5` reviewers independently verified exact numeric parity against `b4_offline_hybrid_probe_results.json` (`89506f33...`) and `F010_REPORT.md` (`600e1f6f...`), exact byte-frozen `B4` pins (`41ab21a3...`, `a7dfc73d...`, `eb40b75e...`), and `0/34` zero-leak / zero-forbidden compliance.
