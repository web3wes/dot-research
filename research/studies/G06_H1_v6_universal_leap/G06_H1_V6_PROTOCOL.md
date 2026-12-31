# G06-H1-v6.0 (`V6_UNIVERSAL`) Exposure #6 Evaluation Protocol (v1.0)

## 1. Mandate, Offline 6-Suite Clearance, and Custody Boundary

Following Director Entry 114 (`G06-H1-v5.1` certified & byte-frozen as the new `G06 dev`-leading candidate at `0.5598 M50`, `0.3481 Off50`, `0.6563 ARI`, `0.4952 TrkF1`, `25/60 ExactK`, `0.9206 TA10`, `0` rest/sweep/bloom/R1 faults; halting further dev runs pending Option A vs Option B) and user authorization of **Option B Step 1 (`H1 v6-Universal`, zero external downloads)** keeping `blind_v6` strictly sealed (`0 / False / 0`):

- **Zero-Leakage Offline 6-Suite Gate CLEARED (`v6_offline_benchmark.json`, SHA `f87c87e5...`, `0` `G06 dev` reads, `0` `blind_v6` reads):**
  1. **`TimGM6mb R01..R24` (Unseen Multi-Sampled SoundFont 2):** `V51_RES2PASS 0.8270` (`Off 0.6206`, `ExK 16/23`) -> **`V6_UNIVERSAL 0.8345` (`+0.75`, `Off 0.6343 [+1.37]`, `ExK 18/23`)** (`V6_FROZEN_V31DEC = 0.8350 / Off 0.6365`).
  2. **`Dense4Trk E09..E16` (Unseen Dense 4-Track Hybrid):** `V51_RES2PASS 0.7249` (`Rec 67.7%`, `Off 0.5251`) -> **`V6_UNIVERSAL 0.7489` (`+2.40`, `Rec 72.3% [+4.6 pts]`, `Off 0.5438`)**.
  3. **`SlowSwell_01..08` (Unseen `380–920 ms` Buried Slow Pads):** `V51_RES2PASS 0.7168` (`Rec 67.3%`, `Off 0.5140`, `ExK 3/8`) -> **`V6_UNIVERSAL 0.8220` (`+10.52 FULL PTS`, `Rec 78.6% [+11.3 pts]`, `Off 0.6478 [+13.38 PTS]`, `ExK 7/8`)**.
  4. **`UnivPhys_01..12` (Unseen Bends, Rolls, Overdrive/IMD, Pumping, Repeats, Distractors, `+-30 ct`):** `V51_RES2PASS 0.6918` (`Rec 68.7%`, `ARI 0.889`) -> **`V6_UNIVERSAL 0.8263` (`+13.45 FULL PTS`, `Rec 82.3% [+13.6 pts]`, `ARI 0.905`)**.
  5. **`E_pitched_01..12` (Unseen Dense Electronic):** `V51_RES2PASS 0.9282` vs **`V6_UNIVERSAL 0.9238`** (`Off 0.8313 -> 0.8412 [+0.99]`).
  6. **Safety Nulls (`ReverbRest E17..E24` & `NoiseNull_01..04`):** **`swFP = 0 / 8`** AND **`nzFP = 0 / 4`** (`V6_UNIVERSAL`, `V6_FROZEN_V31DEC`, and `V6_PASS1`).
- **Causal Pass 2 - Pass 1 Verified Offline on ALL `5/5` Note Suites:** `TimGM +1.05`, `E_pitched +1.73`, `Dense4Trk +2.78`, `SlowPad +2.60`, `UnivPhys +3.06`.
- **Causal Decoder Ablation Verified Offline (`V6_FROZEN_V31DEC` vs `V6_SLOWBODY_DEC`):** Model+data alone (`frozen v3.1 decoder`) delivers `+10.04` on `SlowPad`, `+13.36` on `UnivPhys`, `+1.75` on `Dense4Trk`, and `+0.80` on `TimGM6mb`, while `v6` sustained-body SNR / rising-verified slow-swell decoding adds `+0.48..+0.65` recall on `SlowPad`/`Dense4Trk`/`E_pitched` at `swFP = 0` & `nzFP = 0`. Both arms are emitted in ONE single forward pass inside Exposure `#6`!

**Core Scientific Hypothesis (`G06 dev` Exposure `#6`):** Addressing all Entry 114 `[D-V51-F4]` mechanisms — (1) bidirectional `+-80 / +-240 ms` slow-swell lookahead slopes + sustained-body physical SNR + rising-verified slow-swell decoding, (2) fused clean-Pass-1 + refined-Pass-2 track embeddings + `4`-block `d=12` Pass 2, (3) balanced sub-octave (`-12`) & low-register bass supervision + explicit inter-note same-pitch gap cuts (`fn_sustain_glue`), and (4) universal acoustic/production physics (continuous bends/slides/vibrato, directional rolls, overdrive/IMD, sidechain pumping, tempo-synced delays, non-note transient distractors, `+-30 ct` global tuning) — lifts `G06 dev` decisively above `H1_V51_MERGED` (`0.5598 M50`, `0.3481 Off50`, `pad_chords 21.3%`, `bass_groove 63.9%`, `fn_octave_pm12 902`, `fn_sustain_glue 811`) while preserving `0` safety overrides.

### Explicit Governance & Custody Compliance (`D-E114-1..D-E114-4`, `E105-R1..R7`, `E107-R5`)
- **Zero External Downloads (Step 1):** Only Custodian `#1059` `DISJOINT CLEAR` `GeneralUser-GS.sf2` (`9575028c...`), validation-only `TimGM6mb.sf2` (`82475b91...`), frozen `synth_lab.py` (`091bfcc0...`), and pure NumPy/SciPy DSP (`20/20` profiles pitch-audited `78.3–100.0%` `h1..3`).
- **Strictly `G06 dev` ONLY (`--workers 4`, CPU-only, Single-Shot Fail-Closed):** `blind_v6` strictly sealed (`0 / False / 0`, `topup_used = 0`), `B3`/`D15` sole official champion/baseline, `D-E086-5` vault `DEFERRED`. `12`-tree zero `__pycache__`, pure LF (`cr=0`), `0` literal at-signs, `0/34` forbidden tokens, atomic verbatim `coordination/board.json` lock/restore (`a05f88a21c9b7a31...`).
- **Canonical Sanitized Source-Family Stratification (`D-E114-3` / `[D-V51-N1]`):** One canonical sanitized mapping (`pure_acoustic_sampled` `n=13`, `hybrid_acoustic_plus_synth` `n=36`, `pure_electronic_synth` `n=11`) pinned across all `v2 / v4.0 / v5.1 / v6.0` comparisons.

## 2. Explicit Factor Comparison (`H1 v5.1` vs `H1 v6.0`)

| Factor | `H1 v5.1` (`h1_v51_res2pass_best.pt`) | `H1 v6.0` (`h1_v6_universal_best.pt`) |
|---|---|---|
| Front-end (`-40 dB`, `336` bins, `h=0.5, 1..8`) | `stereo_frontend_v31.py` + `12`-ch backward slopes (`-80/-240 ms`) | **Byte-identical `stereo_frontend_v31.py` + `24`-ch bidirectional (`+-80/+-240 ms`) slopes** |
| Backbone & Track Embeddings | `3.88M` (`4`-blk P1 + `3`-blk P2, `emb` from `h2`) | **`4.41M` (`4`-blk P1 + `4`-blk P2 `d=12`, gated `h1+h2` fused `emb`)** |
| Decoder & Physical SNR (`E105-R1..R3`) | Frozen `v3.1` (`0..80 ms` SNR only) | **Sustained-body `0..560 ms` SNR + rising-verified slow-swell backtrack** (plus zero-extra-pass `H1_V6_V31DEC_MERGED` ablation!) |
| Training Data & Loss | `v5.1` 3-pillar (`10` basic synths, `4.0x` `-12` ghost) | **`v6` universal physics (`12` pitched synths, bends/rolls/overdrive/pumping/delays/distractors/`+-30 ct`, balanced `2.8x` `-12` + `1.2x` bass + `5.5x` same-pitch gap + `1/12` `RT60` rest + `1/24` noise null)** |
| Training Budget | `3,600` steps (`batch 8`, `best=3400`) | `4,000` steps (`batch 4 x 2 = 8`, `best=3800` on `VS6_01..30`) |

## 3. Pinned Artifact Digests (Byte-Frozen Prior to Entry 115 Ratification)

| Artifact | SHA-256 |
|---|---|
| `studies/G06_H1_v6_universal_leap/v6_data_lab.py` | `2431b63d852c6ef94eae6b60158ab36a167de396b07fca6620163d76ce34e8cb` |
| `studies/G06_H1_v6_universal_leap/h1_v6_model.py` | `2628f179e07aa35b9ca21e2444f3013e374856345e563f519a65d1bbc8f1cdb6` |
| `studies/G06_H1_v6_universal_leap/train_h1_v6_offline.py` | `acb7d99ec1f50aaf27bd194fa7e7d009304334d0893943162c03e442fc09e8a7` |
| `studies/G06_H1_v6_universal_leap/eval_v6_offline_suite.py` | `47b077e2a4e5f724c1d2418f5b9756135ac3cfad7c671ea2efff7dcdd4c80c06` |
| `studies/G06_H1_v6_universal_leap/train_v6_universal_log.json` | `418e8f450584fd5219698bd2c5c5f6ede3bc29dd28cff8d41a33725414cecc27` |
| `studies/G06_H1_v6_universal_leap/v6_offline_benchmark.json` | `f87c87e5f0306efff7bc052ab462b81b2a9fa3c8c72bb6f5c1dda651a929bbb4` |
| `studies/G06_H1_v6_universal_leap/h1_v6_universal_best.pt` (gitignored, `28,585,987 B`, `step 3800`) | `c0558bc530b02618a0763454cab845ecaea206fd841bfa42d1fb24da530bf5be` |
| `studies/G06_H1_v5_offline_leap/eval_g06_h1_v51.py` (reused frozen) | `23f32eb714cb303401f1283bfae0c78e8a1ea9b99579d48384364eee72b1e44a` |
| `studies/G06_H1_v5_offline_leap/run_h1_v51/g06_h1_v51_results.json` (frozen `v5.1` ref) | `0a797cdbdf229d68df6d41446d356c7f8daa42b486be241ede11e4e58a2aead8` |
| `studies/G06_H1_v5_offline_leap/run_h1_v51/g06_h1_v51_predictions.json` (frozen `v5.1` ref) | `b45e5d172ebd0d7f79f25378f9f478d54a555b279b4ac49950f076876ee39034` |

## 4. Pre-Registered Experimental Arms (Single `G06 dev` Pass, `--workers 4`, `11` Arms)

All `11` arms are evaluated identically on all `209` `G06 dev` temporal items (`60` TB mixes, `77` `TA10`, `72` reverb-sweep):
1. **`B3_REF`** (Official frozen champion; parity `0.2904 / 0.2448`).
2. **`H1_V2_MONLY_REF`** (Frozen `v2` ref; parity `0.5105 / 0.4310 / 0.2889`).
3. **`H1_V31_MERGED_REF`** (Frozen `v3.1` ref; parity `0.4901 / 0.4140 / 0.2366`).
4. **`H1_V4_MERGED_REF`** (Frozen `v4.0` ref; parity `0.5112 / 0.4098 / 0.2549`).
5. **`H1_V51_MERGED_REF`** (Certified `G06 dev`-leading candidate; parity `0.5598 / 0.4630 / 0.3481`).
6. **`H1_V6_MERGED`** (Primary candidate: `V6_UNIVERSAL` Pass-2 + sustained-body SNR / rising-verified slow-swell decoder + `E105-R1/R2`).
7. **`H1_V6_V31DEC_MERGED`** (Zero-extra-forward-pass `1`-factor decoder ablation: exact same `V6_UNIVERSAL` Pass-2 probs + byte-frozen `v3.1` decoder).
8. **`H1_V6_PASS1_MERGED`** (Zero-extra-forward-pass internal Pass-1 causal ablation + `v6` decoder).
9. **`H1_V6_RAW`** (`E105-R2` `use_merge=False`, `0.0` note drift vs `H1_V6_MERGED`).
10. **`H1_V6_S3XC2`** (Stripped `H1_V6_MERGED` notes + byte-frozen `S3X-C2`, `0.0` drift).
11. **`H1_V6_D15`** (Stripped `H1_V6_MERGED` notes + byte-frozen `D15`, `0.0` drift).

## 5. Exhaustive Pre-Registered Decision Rules (Gap-Free Against `H1_V51_MERGED_REF`, Exposure `#6`)

Because `H1` lineage has prior dev exposures (`E105-R5`), **no unseen generalization claim or automatic official champion promotion** follows from `G06 dev` alone. `B3` (`18acc5df...`) / `D15` (`cc7f49fa...`) remain sole official champion/baseline until blind-confirmed promotion. Let `pv51 = paired_det["H1_V6_MERGED_vs_H1_V51_MERGED_REF"]["all_60"]`.

### Material Regression Override (Forces `NULL / REGRESSION` Regardless of `M50`)
Any of the following forces `NULL / REGRESSION` (retaining `H1_V51_MERGED` as `dev`-lead):
- `E105-R1` or symmetry failure (`same_pitch_overlaps > 0`, `short_lt_40ms > 0`, `nonpos_dur > 0`, `digital_silence > 0`, `r0_scale_max_note_diff > 0.0`, `swap_max_note_diff > 0.0`, or `swap_min_clust_ari < 1.0`);
- `det_ctrl["H1_V6_MERGED"]["ta10"] < 0.9006` (`v5.1` `0.9206 - 0.02`);
- `sweep_rest_fp > 1`, `oct_ctrl_3_fp_ev > 0`, any `rest_*` FP `> 0`, or `m7_06_tp < 6`;
- `clust_paired["H1_V6_MERGED_vs_H1_V51_MERGED_REF"]["all_60"]["ari_snd"]["mean_diff"] < -0.0250` (i.e. `ARI < 0.6313`).

### Mutually Exclusive Outcome Branches (Given Zero Material Regressions)
1. **Breakthrough Leap (New `dev`-Lead & Ready for Step 2 Real Stems / `blind_v6` Decision):** `H1_V6_MERGED` achieves `all_60 M50_snd >= 0.6200` (`pv51["m50_snd"]["p1_t"] < 0.005`), `all_60 Off50_snd >= 0.4000`, `ARI >= 0.6600`, AND improves `ExactK` & `oversplit_sum_ratio` over `H1_V6_RAW` (`E105-R2`) -> certify Entry 116, supersede `H1_V51_MERGED` as `dev`-lead, and proceed cleanly into Step 2 (`H1 v7` Custodian-audited public multi-instrument stems).
2. **Solid Multi-Axis Gain (New `dev`-Lead):** `H1_V6_MERGED` beats `H1_V51_MERGED_REF` with `all_60 M50_snd >= 0.5850` (`pv51["m50_snd"]["mean_diff"] >= +0.0252`, `pv51["m50_snd"]["p1_t"] < 0.01`), `all_60 Off50_snd >= 0.3650`, AND improves `ExactK` & `oversplit_sum_ratio` over `H1_V6_RAW` -> certify Entry 116, supersede `H1_V51_MERGED` as `dev`-lead, and move into Step 2 (`H1 v7`).
3. **Marginal Gain (Autopsy Before Step 2 Architecture Lock):** `pv51["m50_snd"]["mean_diff"] > 0.0` (beats `v5.1`'s `0.5598`), zero material regressions, but does NOT meet **Solid** -> certify Entry 116 and run zero-audio causal autopsy (`v6dec - v31dec` & `Pass 2 - Pass 1`) to carry strictly winning changes into Step 2 (`H1 v7`).
4. **Null / Regression vs `v5.1`:** `pv51["m50_snd"]["mean_diff"] <= 0.0` OR any Material Regression Override triggers -> certify Entry 116 negative finding cleanly, retain `H1_V51_MERGED` as `dev`-lead, and diagnose before Step 2 (`H1 v7`).
- **No `blind_v6` opening is authorized by this protocol.**
