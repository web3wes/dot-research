# G06-H1-v5.1 (`V51_RES2PASS`) Exposure #5 Evaluation Protocol (v1.0)

## 1. Mandate, `D-E111-G1` & `D-E112-1` Full Offline Clearance, and Custody Boundary

Following Director Entry 111 (`G06-H1-v4.0` certified `NULL / REGRESSION vs v2` due to reverb-tail rest overrides `swFP = 141` / `rest = (14, 21, 39)`, exposing the three-layer `~51%` single-pass ceiling and enacting the `4`-bar offline pre-dev gate `D-E111-G1`), user authorization of Option 1 (`18:43`), and Director Entry 112 (`CONDITIONAL CLEAR_FOR_PROTOCOL`, `D-E112-1..D-E112-3`):

- **`D-E112-1` Pre-Condition CLEARED IN FULL (`0` `G06 dev` reads, `0` retraining):** On the automated pitch-audited (`h1..3 >= 50%`, `6/8` unseen profiles; rejecting the `2/8` Bessel-null FM clangs verified in Entry 112) `12`-mix dense electronic suite `E_pitched_01..12` (`800` GT notes, `max_v4_clip_m50 = 0.9245 <= 0.95`; receipt `v51_pitched_elec_audit.json`, SHA `e115b343...`), **`V51_RES2PASS` hit `M50 = 0.9282`, `Off50 = 0.8313`, `Fr100 = 0.9631`, `Prec = 95.7%`, `Rec = 88.2%`, `lag = +1.8 ms`** — beating `H1_V2` (`0.6561`) by **`+0.2721`** and `H1_V4` (`0.7580`) by **`+0.1702`** (both `>= +0.1500`!).
- **All `4 / 4` `D-E111-G1` Unseen Offline Bars Cleared (`v51_offline_benchmark.json` `b2c77182...` + `v51_pitched_elec_audit.json` `e115b343...`):**
  1. **Bar (a) `swFP_val == 0`:** **`0 / 8`** (down from `H1_V4 = 16 / 8`).
  2. **Bar (b) `TimGM6mb R01..R24 M50 >= 0.82 & ARI >= 0.82`:** **`M50 = 0.8270`** (`+4.45` vs `v4`, `+11.84` vs `v2`), **`Off50 = 0.6206`** (`+15.03` vs `v4`, `+18.22` vs `v2`), **`ARI = 0.9099`** (`+9.54` vs `v4`), `ExactK = 16/23` (`1.117x`).
  3. **Bar (c) Unseen Electronic `M50 >= +0.15` vs BOTH `v2` & `v4`:** **`+0.2721` vs `v2` & `+0.1702` vs `v4`** on `E_pitched_01..12` (preserving untouched `E01..E24` verbatim: `+0.1725` vs `v2` / `+0.1050` vs `v4`).
  4. **Bar (d) `Dense4Trk E09..E16 Rec >= +0.08` vs `v4`:** **`Rec = 67.69%` (`+12.82 pts` vs `v4`'s `54.87%`)**, `M50 = 0.7249`, `Off50 = 0.5251` (`+24.98` vs `v4`), `ARI = 0.8789` (`+15.61` vs `v4`).

**Core Scientific Hypothesis (`G06 dev` Exposure `#5`):** Combining (1) **3-pillar disjoint training data** (full-FX Custodian-cleared `GeneralUser-GS.sf2` + disjoint modern electronic synthesizers + explicit `RT60 = 1.1–2.2 s / -12..-3.5 dB` wet post-release zero-target rest tails with `4x–5x` post-release frame suppression + `synth_lab_v2`) AND (2) the **2-pass differentiable harmonic-residual + multi-horizon (`80/240 ms`) slow-swell observer (`StereoHarmNetV5Res2Pass`, `3.88M` params)** breaks past the `~51%` single-pass ceiling on real VST mixes (`G06 dev`) across `M50`, `Off50`, dense `poly >= 5` recall, slow-swell electronic synths, and `ARI` while restoring `swFP <= 1` and `rest == (0, 0, 0)`.

### Explicit Governance & Custody Compliance (`D-E111-3`, `D-E112-1..D-E112-3`, `E105-R1..R7`, `E106-A1..A4`, `E107-R5`)
- **Zero External Downloads (`D-E111-3`):** Only Custodian `#1059` `DISJOINT CLEAR` `GeneralUser-GS.sf2` (`9575028c...`), validation-only `TimGM6mb.sf2` (`82475b91...`), frozen `synth_lab_v2` (`091bfcc0...`), and pure NumPy/SciPy DSP synthesis (`TRAIN_SYNTH_PROFILES` strictly disjoint from `UNSEEN_VAL_SYNTH_PROFILES`).
- **Strictly `G06 dev` ONLY (`--workers 4`, CPU-only, Single-Shot Fail-Closed):** `blind_v6` remains strictly sealed (`0 / False / 0`, `topup_used = 0`), `B3`/`D15` sole official champion/baseline, `D-E086-5` vault `DEFERRED`. `11`-tree zero `__pycache__`, pure LF (`cr=0`), `0` literal at-signs, `0/34` forbidden tokens, atomic verbatim `coordination/board.json` lock/restore (`a05f88a21c9b7a31...`).

## 2. Explicit Factor Comparison (`H1 v2` vs `H1 v4.0` vs `H1 v5.1`)

| Factor | `H1 v2` (`h1_v2_best.pt`) | `H1 v4.0` (`h1_v4_best.pt`) | `H1 v5.1` (`h1_v51_res2pass_best.pt`) |
|---|---|---|---|
| Front-end (`-40 dB`, `336` bins, `h=0.5, 1..8`) | `stereo_frontend.py` | `stereo_frontend_v31.py` | **Byte-identical `stereo_frontend_v31.py`** + exact `80/240 ms` symmetric `log_s0` slopes |
| Backbone & Pass Structure | `4`-block Axial (`2.38M`, 1-pass) | `4`-block Axial (`2.38M`, 1-pass) | **`StereoHarmNetV5Res2Pass` (`3.88M`): `4`-blk Pass 1 (`d=1,BiGRU,4,12`) -> diff. `336`-bin harmonic residual `R_p1` -> `3`-blk Pass 2** |
| Decoder & `E105-R1/R2/R3` | `v2` measured-only (`665` ov, `0/60 ExK`) | `v2` measured-only + `R1`/`R2` (`0.72`) | **Byte-identical `DECODE_PARAMS` + `E105-R1/R2/R3`** (`0` dev tuning!) |
| Training Data & Loss | `100%` `synth_lab_v2` (`4` guards) | `80%` `GeneralUser-GS` + `20%` `v2` | **3-pillar (`40%` full-FX `GeneralUser-GS` + `30%` hybrid + `20%` disjoint elec + `10%` `v2_tail` + `1/12` `RT60` rest clips) + `4x-5x` post-release `w_fr_neg` + `0.40*L_p1 + 0.15*L_rec`** |
| Training Budget | `2,400` steps (`batch 8`) | `2,800` steps (`best=2200`) | `3,600` steps (`batch 8`, `best=3400` strictly on `VS5_01..VS5_24`) |

## 3. Pinned Artifact Digests (Byte-Frozen Prior to Entry 113 Ratification)

| Artifact | SHA-256 |
|---|---|
| `studies/G06_H1_v5_offline_leap/v5_data_lab.py` | `5ab4b167d0adec63719a2192d3b5e63346f34af94c860d36133c9e3798ca4b79` |
| `studies/G06_H1_v5_offline_leap/h1_v5_res2pass_model.py` | `4cfac915c4f878a6a5442094e37d5f462ced3ce042c3b36b99dd2404e3daf52d` |
| `studies/G06_H1_v5_offline_leap/train_h1_v5_offline.py` | `d7c22f86d0ab7aa8b3df3f539e6c24bee42f92aa26961018cef47b5fad1f7cce` |
| `studies/G06_H1_v5_offline_leap/eval_v5_offline_suite.py` | `aaa901fcee382f53e8cd84087041826031cab6bfc4cf93bcff3a6e279df45f17` |
| `studies/G06_H1_v5_offline_leap/v51_offline_benchmark.json` | `b2c771827ce76508f4018db73396223d3442ce1f4940eaf8e662422e792e11cc` |
| `studies/G06_H1_v5_offline_leap/eval_v51_pitched_elec_audit.py` | `c6c5fb6921e2bad38ba01b69a855c9e479f73a49bc61c8f8a91c2a76a708dbd2` |
| `studies/G06_H1_v5_offline_leap/v51_pitched_elec_audit.json` | `e115b343f3f8901818fbc02864776d0824378b0db789567fca0173258e8eacf7` |
| `studies/G06_H1_v5_offline_leap/analyze_g06_h1_v51_results.py` | `e98a8469c348c33f311eb8da2100aafc2daf6594177e8c4a3715ebaaf5f4ac58` |
| `studies/G06_H1_v5_offline_leap/h1_v51_res2pass_best.pt` (gitignored, `26,451,899 B`, `step 3400`) | `cbc520b826f3981708256d06b02bebcffd778a942b8db748b553807af9427995` |
| `studies/G06_H1_v31_clean_bridge/stereo_frontend_v31.py` (reused frozen) | `f6dbcbd90d568ca2c9becec425641149ff99b7ee5a741f4e7675f39f34586f25` |
| `studies/G06_H1_v31_clean_bridge/h1_v31_model.py` (reused frozen) | `aebfc4a114a43dabdfbf7ba564ae64b165164f45b13bd70588f9dc53c519b71d` |
| `studies/G06_H1_v4_real_sf2/sf2_real_lab_v4.py` (reused frozen) | `e48e86c4f9607a0731fbf71c1b6299cc52ca677b4de478d5df16ad722747c234` |
| `studies/G06_H1_joint_scene/synth_lab.py` (reused frozen) | `091bfcc08f9151cc7e897da2a28d821d367d17dbf2b376c95cc513dc45a29a45` |

## 4. Pre-Registered Experimental Arms (`D-E112-2`, Single `G06 dev` Pass, `--workers 4`)

All `9` arms are evaluated identically on all `209` `G06 dev` temporal items (`60` TB mixes, `77` `TA10`, `72` reverb-sweep):
1. **`B3_REF`** (Official frozen champion; parity `0.2904 / 0.2448`).
2. **`H1_V2_MONLY_REF`** (Frozen `v2` `dev`-leading candidate; parity `0.5105 / 0.4310 / 0.2889`).
3. **`H1_V31_MERGED_REF`** (Certified `v3.1` reference; parity `0.4901 / 0.4140 / 0.2366`).
4. **`H1_V4_MERGED_REF`** (Certified `v4.0` reference; parity `0.5112 / 0.4098 / 0.2549`).
5. **`H1_V51_MERGED`** (Primary candidate: `V51_RES2PASS` Pass-2 refined + `E105-R1/R2`).
6. **`H1_V51_PASS1_MERGED`** (`D-E112-2` zero-extra-forward-pass internal Pass-1 causal ablation + identical decoder).
7. **`H1_V51_RAW`** (`E105-R2` `use_merge=False`, `0.0` note drift vs `H1_V51_MERGED`).
8. **`H1_V51_S3XC2`** (Stripped `H1_V51_MERGED` notes + byte-frozen `S3X-C2`, `0.0` drift).
9. **`H1_V51_D15`** (Stripped `H1_V51_MERGED` notes + byte-frozen `D15`, `0.0` drift).

## 5. Exhaustive Pre-Registered Decision Rules (Gap-Free, `E106-A1` + `E107-R2`, Exposure `#5`)

Because `H1` lineage has prior dev exposures (`E105-R5`), **no unseen generalization claim or automatic official champion promotion** follows from `G06 dev` alone. `B3` (`18acc5df...`) / `D15` (`cc7f49fa...`) remain sole official champion/baseline until blind-confirmed promotion. Let `pv2 = paired_det["H1_V51_MERGED_vs_H1_V2_MONLY_REF"]["all_60"]`.

### Material Regression Override (Forces `NULL / REGRESSION` Regardless of `M50`)
Any of the following forces `NULL / REGRESSION`:
- `E105-R1` or symmetry failure (`same_pitch_overlaps > 0`, `short_lt_40ms > 0`, `nonpos_dur > 0`, `digital_silence > 0`, `r0_scale_max_note_diff > 0.0`, `swap_max_note_diff > 0.0`, or `swap_min_clust_ari < 1.0`);
- `det_ctrl["H1_V51_MERGED"]["ta10"] < 0.8755` (`v2` `0.8955 - 0.02`);
- `sweep_rest_fp > 1`, `oct_ctrl_3_fp_ev > 0`, any `rest_*` FP `> 0`, or `m7_06_tp < 6`;
- `clust_paired["H1_V51_MERGED_vs_H1_V2_MONLY_REF"]["all_60"]["ari_snd"]["mean_diff"] < -0.0200` (i.e. `ARI < 0.6374`).

### Mutually Exclusive Outcome Branches (Given Zero Material Regressions)
1. **Breakthrough Leap (`blind_v6` Ready for User Decision):** `H1_V51_MERGED` achieves `all_60 M50_snd >= 0.65` (`pv2["m50_snd"]["p1_t"] < 0.001`), `g06_18 M50_snd >= 0.55`, `all_60 Off50_snd >= 0.38`, `ARI >= 0.66`, AND improves `ExactK` & `oversplit_sum_ratio` over `H1_V51_RAW` (`E105-R2`) -> certify Entry 114, supersede `H1 v2` as `dev`-leading candidate, and present `v6` vs `blind_v6` (after `D-E086-5` vault) decision to user.
2. **Solid Multi-Layer Breakthrough (New `dev`-Leading Candidate):** `H1_V51_MERGED` beats `H1_V2_MONLY_REF` with `all_60 M50_snd >= 0.56` (`pv2["m50_snd"]["mean_diff"] >= +0.0495`, `pv2["m50_snd"]["p1_t"] < 0.01`), `all_60 Off50_snd >= 0.32`, AND improves `ExactK` & `oversplit_sum_ratio` over `H1_V51_RAW` (`E105-R2`) -> certify Entry 114, supersede `H1 v2` as `dev`-leading candidate, and plan next stage toward `80–95%+`.
3. **Marginal Gain (Autopsy Before Further Training):** `pv2["m50_snd"]["mean_diff"] > 0.0` (beats `v2`'s `0.5105`), zero material regressions, but does NOT meet **Solid** (`< 0.56`, or `p1_t >= 0.01`, or `Off50 < 0.32`) -> certify Entry 114 and run zero-inference autopsy (including `Pass 2 - Pass 1` & source stratification) before next charter decision.
4. **Null / Regression vs `v2`:** `pv2["m50_snd"]["mean_diff"] <= 0.0` OR any Material Regression Override triggers -> certify Entry 114 negative finding cleanly and halt further `H1` dev runs pending root-cause diagnosis.
- **No `blind_v6` opening is authorized by this protocol.** Any future `blind_v6` run requires explicit user confirmation, completion of `D-E086-5` encrypted Drive vault backup, and a separate Director ratification entry.
