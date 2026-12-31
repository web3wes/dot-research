# Stage 3.3 (`F-011`) Single-Shot Confirmatory `G07-Blind` Evaluation Report (`v1.1`)

- **Date (UTC):** 2026-12-22
- **Authority & Authorization:** Executed single-shot (`0` retries) strictly under Director Entry 131 (`DIRECTOR_LOG.md:L10909-L10991`, `r71-branch-g HEAD == 24529ca55d0fdc8830fd34f8a27b29cb37d73027`, directives `D-E131-1..D-E131-6`) and pre-locked `F011_PREBLIND_LOCK_REPORT.md` (`e96070f1645135df6c7400ae6c55249ac8e480d6a58c5a650c6c680c1b6c5f4c`).
- **Execution Telemetry:** Single-shot CUDA run (`device = "cuda"`, `wall_s = 707.47 s`, `rc = 0`, `opened_count = 1`, `retries = 0`, `permanently_retired = true`, `is_selftest = false` across all `4/4` emitted JSON artifacts).
- **Pre-Locked Mechanical `§5.4` Verdict:** **`FAIL (keep B4)` [Branch 5]** — **Zero spin, zero self-waiver, zero post-hoc substitution.**
  - **Hard Custody & Safety Gates (`S1..S4`):** **`4/4 PASS`** (`S1`, `S2`, `S3`, `S4`).
  - **Core Transcription & Separation Gates (`T1..T5`, `H1 v8` vs. Incumbent Champion `B4`):** **`0/5 FULL PASS`** (`T1 FAIL`, `T2 FAIL`, `T3 FAIL`, `T4 FAIL [2/3 clauses]`, `T5 FAIL [1/3 clauses]`). Primary failure drivers: flat Tier B `M50_snd` (`+0.0030 [-0.0116, +0.0180]`, `17W-1T-18L`), statistically significant blind separation/clustering regression (`ari [n=36] -0.0768 [-0.1398, -0.0255]`, `deg_ari_excl [n=35] -0.0790`, `track_f1 -0.0237`, `id_switches 83 -> 115`), flat `undamped_long_release.off50` (`+0.0020`), and small `quiet_bass_m18db` gain (`+0.0417`, as `B4` was already `62.50%`), alongside genuine sub-`A0` (`< MIDI 21`) capability (`71.43%` vs. `B4 0.00%`) and `rumble_lpf_null` cleanliness (`0 FP` vs. `B4 1 FP`).
  - **Unseen `G07-Blind` Step 3 Generalization Gates (`S3-1..S3-4`, `H1_V8_STEP3_FACTORIZED`):** **`4/4 PASS`** (`S3-1 PASS`, `S3-2 PASS`, `S3-3 PASS`, `S3-4 PASS`), with exact `0.0` routed bit-parity (`0` diffs across `100%` of routed keys) and strict Pareto non-domination against both non-competing `[DIAG-ONLY, NOT SELECTABLE]` reference arms (`v10_ref`, `adj_ref`).
- **Active Freeze Status (`D-E131-5`):** **ZERO** edits have been made to `agent-sound-search/`, `stem-desk-host/`, `soul-midi-pipeline/`, `studies/G07_stage3_3_preblind/`, or any frozen anchor. Formal certification, champion status, and authorization of any next step are reserved strictly for Director Entry 132.

---

## 1. Cryptographic Manifest, Immutability Proof & Mandatory `D-E131-3` Scope Disclosures

### 1.1 Exact `4/4` Emitted Confirmatory Artifacts (`studies/G07_stage3_3_blind_eval/`)

| # | Artifact (`studies/G07_stage3_3_blind_eval/`) | Bytes | Lines | SHA-256 | Key Sealed Fields |
|---|---|---:|---:|---|---|
| 1 | `pre_grade_seal.json` | `2,231` | `64` | `578633cab19a80af2495b722b78f2974bfe88da7c481ed67af854cf0fd77c020` | `is_selftest=false`, `utc_epoch=1797951068`, `4/4` Entry-131 locked code SHAs exact, `driver_guard.installed=true`, `allow_subprocess=false`, `n_always_forbidden_tokens=55`, `worker_og126_installed=true` (`6/6` blocks), `6/6` `frozen_pins_pre` OK, `g07_mixes_manifest=80bd5348...`, `anon_g07_manifest=cdea5dd7...` |
| 2 | `g07_blind_results.json` | `305,298` | `11,700` | `8264fba25c02393b5de934039700ad2d1ae79517965dcd6860d8e555ed89530f` | `schema="g07_blind_confirmatory_results_v1"`, `is_selftest=false`, `wall_s=707.47`, `device="cuda"`, `driver_offline_guard_v126_loaded=false`, `worker_og126_installed=true`, `frozen_pins_pre_eq_post=true`, `pre_grade_seal_sha256=578633ca...`, `len(per_mix_records)=84` |
| 3 | `recount_receipt.json` | `458` | `16` | `7ce67370c9a542b777cbc799ef4e125abdb069295bf0530f050879a8f61d4f3c` | `is_selftest=false`, `results_sha256=8264fba2...`, `n_tierA=48`, `n_tierB=36`, `n_g07_step3_presets=89`, `recount_checks_verified=37`, `recount_mismatches=0`, `nonfinite_values=0`, `sentinel_99_values=0`, `leak_scan_files_checked=4`, `leak_scan_hits=0`, `frozen_pins_pre_eq_post=true` |
| 4 | `retirement_receipt.json` | `349` | `10` | `f5cefe0bb99ac68720bdf32fb49ce4ba4eae3958357482df0d62d762cfda5cfc` | `is_selftest=false`, `split="G07-Blind"`, `opened_count=1`, `retries=0`, `permanently_retired=true`, `results_sha256=8264fba2...`, `pre_grade_seal_sha256=578633ca...` |

### 1.2 Locked Pre-Blind Code, Frozen Model Pins & Resource Anchor Immutability (`PRE == POST`)

- **Entry-131 Locked `studies/G07_stage3_3_preblind/` Code (`4/4` verified inside `pre_grade_seal.json`):**
  - `eval_g07_blind.py`: `4c31f7534e660e118ab0704bd2f6011b411f5ffedf3b3a400a134f729f166b8a`
  - `g07_blind_dsp_and_scoring.py`: `a339d8e0076e2618a8319a0a555021fb5390acef010cfc401b4d51ba9138e54f`
  - `f011_inference_worker.py`: `61084a7c0c0255bdf9fa503959b9869d6ea4783ffc30f41fd7f637ba22f7fe39`
  - `h1_v8_step3_factorized.py`: `ab4881f1b0d0eaa4a3b3944fa04b55b508569c306b4f4e2147bad1d3c40d0dd7`
- **Byte-Frozen Model & Code Pins (`6/6` verified `PRE == POST`, `frozen_pins_pre_eq_post == true`):**
  - `B4` incumbent champion: `h1_v7_model.py` (`41ab21a387f713b8d1b0e8af0efbb0378692ee8887dcc31054ecee480fba2c41`), `h1_v74_decoder.py` (`a7dfc73d0fbdfa6356b0c090c105f37d99f2ece0a6c6d7fba142220bfd4c2cfa`), `h1_v74_d256_best.pt` (`eb40b75efcb56b5a6c53607136915a3584009090ba766412e9ab1bb37147a141`).
  - `H1_V8_STEP3_FACTORIZED` contender: `core_h1_v8b_adj_best.pt` (`88ed40aee04b65706ef34787e5089c0af06f046407d8a852c95b8fcfbfcebdad`), `step3_v10_full_best.pt` (`8e5db1fbb7eed4d04390d27dd83a50841fc11d718d8c77a5dfa30a6d78387e51`), `step3_adj_best.pt` (`f3aa7ac1348dcc7d0aa2de16e8b1f6ccc7e1f1c16b0a8e1e3d686ee338ce3ac7`).
- **Private `G07-Blind v7` Manifests & Coordination Anchor:** `g07_mixes_manifest.json` (`80bd53489a7dc19b4c60e9e0577e1801818a1a373a446138f0f639a4bb445c71`), `anon_g07_manifest.json` (`cdea5dd7816c904d8d010234cb71a649a6ee2d815695323461e1b903c5ea13ec`), `coordination/board.json` verbatim `a05f88a21c9b7a3139a215a16d213e6ceb234b707e1f44425fa9fb869455312f` (`active == {}`).
- **Permanent Blind Retirement Status:** All `7/7` blind splits (`G01..G06` + `G07-Blind`) are now permanently retired (`opened_count = 1`, `retries = 0`, `permanently_retired = true`).

### 1.3 Mandatory Entry-131 Scope & Non-Substitution Disclosures (`D-E131-3`)

1. **Exact Tier-1 / Tier-2 & Cluster Scope (`D-E131-3(a)`):**
   - `tier1_unseen_engine`: strictly **`1` active unseen engine** spanning **`18` untouched bank clusters** (`24` Step 3 presets, `12` Tier B mixes, mix-level `n_clusters = 9`).
   - `tier2_disjoint_subbank`: **`36` disjoint subgroup clusters** across `3` engines (`65` Step 3 presets, `24` Tier B mixes, mix-level `n_clusters = 17`).
   - Combined unseen `G07-Blind` pool: **`89` active Step 3 presets across `54` unique preset clusters** (`18` Tier-1 + `36` Tier-2; `37` velocity-identifiable presets across `29` velocity clusters [`9` Tier-1 + `20` Tier-2] + `52` flat presets), and **`36` Tier B mixes** with mix-level scalar primary `cluster_id` resampling **`delta_m50_cluster_ci95.n_clusters = 26`** (`9` Tier-1 + `17` Tier-2).
2. **External Piano Anchor Disclosure (`D-E131-3(b)`):** `MAESTRO validation` (`6` pieces / `18` windows) is explicitly labeled **`[INFORMATIONAL NON-BLIND ANCHOR — non-gating]`** throughout this report and does not gate unseen blind promotion.
3. **Tier A Watchpoint Non-Dilution (`D-E131-3(c)`):** `tierA_macro_gating8`, `tierA_macro_ta10`, `tierA_by_stratum.m904b_amfm_active`, `tierA_by_stratum.m904b_amfm_null`, and `m904b_watchpoint` are reported side-by-side in `§3.1`.
4. **Non-Substitution Lock (`D-E131-3(d)`):** Standalone `v10_ref` and standalone `adj_ref` are logged strictly as **`[DIAG-ONLY, NOT SELECTABLE]`** reference rows evaluated on the exact same frozen core pass; neither row may substitute for sole contender `H1_V8_STEP3_FACTORIZED` (`factorized`).
5. **Entry-131 Sentinel Filter Note (`S4` Integer Count Preservation):** In `per_mix_records[82]` (`g07_tierB_035`), `b4.n_pred == 99` is a legitimate integer predicted note count cleanly preserved by the Entry-131 locked float-MAE-only sentinel filter (`sentinel_99_values == 0`, `nonfinite_values == 0`).

---

## 2. Mechanical Evaluation of All `13` Pre-Locked Gates & Exact `§5.4` Verdict

### 2.1 Hard Custody & Safety Gates (`S1..S4` -> `4/4 PASS`)

| Gate | Pre-Locked Requirement (`F011 §5.2`) | Measured `G07-Blind` Value | Status |
|---|---|---|---|
| `S1_custody_firewall_integrity` | Pre-grade seal before audio reads; `4/4` code + `2/2` manifest SHAs exact; `frozen_pins_pre_eq_post=True`; `driver_offline_guard_v126_loaded=False`; `worker_og126_installed=True` (`6/6` blocks); `recount_mismatches=0` (`>=20`); `leak_scan_files_checked=4`, `leak_scan_hits=0`; `opened_count=1, retries=0, permanently_retired=True`; `board.json=a05f88a2...` | All `100%` satisfied (`37/37` internal clean-room recount `0` mismatches; `4/4` files `0` leaks; `opened_count=1, retries=0, permanently_retired=true`; `board.json=a05f88a2...`) | **`PASS`** |
| `S2_nulls_and_r1_invariants` | `digital_silence.v8_total_fp == 0` AND `rumble_lpf_null.v8_total_fp == 0` AND `all_mixes_r1_invariants` (`n=84`) `v8_r1_invariants == [0, 0, 0]` | `digital_silence v8_fp = 0` (`b4 = 0`), `rumble_lpf_null v8_fp = 0` (`b4 = 1`), `all_mixes_r1_invariants (n=84)`: `v8 = [0, 0, 0]` (`b4 = [0, 0, 0]`) | **`PASS`** |
| `S3_sounding_pitch_faithfulness` | `octave_transpose_audit` (`n=4`): `v8_m50 >= v8_m50_written + 0.2500` | `v8_m50 = 0.7500` vs. `v8_m50_written = 0.2500` (`delta = +0.5000 >= +0.2500`; `b4 = 0.6945 vs. 0.2500`) | **`PASS`** |
| `S4_completeness_and_finiteness` | `n_tierA == 48`, `n_tierB == 36`, `n_g07_step3_presets == 89`, `nonfinite_values == 0`, `sentinel_99_values == 0` | `n_tierA = 48`, `n_tierB = 36`, `n_g07_step3_presets = 89`, `nonfinite = 0`, `sentinel_99 = 0` | **`PASS`** |

### 2.2 Core Transcription & Separation Gates (`T1..T5`, `H1 v8` vs. `B4` -> `0/5 FULL PASS`)

| Gate | Pre-Locked Requirement (`F011 §5.3`) | `B4` (`H1_V74_MERGED`) | `H1 v8` (`core_h1_v8b_adj`) | Delta / Margin | Clause Breakdown | Status |
|---|---|---:|---:|---:|---|---|
| `T1_tierB_m50_gain` | `ci95_lo > 0.0000` AND `delta_m50 >= +0.0200` AND `Tier1 >= B4 - 0.0100` AND `Tier2 >= B4 - 0.0100` | `0.5893` (`T1: 0.7007`, `T2: 0.5335`) | `0.5923` (`T1: 0.7097`, `T2: 0.5336`) | `+0.0030` (`CI [-0.0116, +0.0180]`, `17W-1T-18L`) | `ci95_lo <= 0` (`FAIL`), `delta < +0.0200` (`FAIL`); `T1 +0.0090` (`PASS`), `T2 +0.0001` (`PASS`) | **`FAIL`** |
| `T2_tierB_off50_fr100_ec` | `off50 >= B4 + 0.0150` AND `fr100 >= B4 + 0.0100` AND `ec >= B4 - 0.0100` | `off50 0.3721`, `fr100 0.6721`, `ec 0.2016` | `off50 0.3751`, `fr100 0.6801`, `ec 0.2141` | `off50 +0.0030`, `fr100 +0.0080`, `ec +0.0125` | `off50` (`FAIL`, `-0.0120` shy), `fr100` (`FAIL`, `-0.0020` shy), `ec` (`PASS`) | **`FAIL`** |
| `T3_tierB_separation` | `track_f1 >= B4 + 0.0100` AND `deg_ari_excl >= B4 - 0.0100` AND `dens_min >= min(0.30, B4 - 0.05)` | `tf1 0.5337`, `dARI 0.7691`, `dens_min 0.7045` | `tf1 0.5100`, `dARI 0.6901`, `dens_min 0.7045` | `tf1 -0.0237`, `dARI -0.0790` (`ari CI [-0.1398, -0.0255]`) | `track_f1` (`FAIL`), `deg_ari_excl` (`FAIL`, statistically significant drop!), `dens_min` (`PASS`) | **`FAIL`** |
| `T4_tierA_gating8` | `ta8 >= B4 + 0.0500` AND `poly_m5_slapback.m50 >= B4` AND `undamped_long_release.off50 >= B4 + 0.0500` | `ta8 0.7112`, `slap 0.7864`, `und_off50 0.4193` | `ta8 0.7777`, `slap 0.8095`, `und_off50 0.4213` | `ta8 +0.0665`, `slap +0.0231`, `und_off50 +0.0020` | `ta8` (`PASS`), `poly_m5_slapback` (`PASS`), `undamped_long_release.off50` (`FAIL`, `-0.0480` shy) | **`FAIL`** |
| `T5_sub_a0_and_quiet_bass` | `sub_a0_rec (<29) >= 0.7000` AND `sub_a0_lt21_rec (<21) >= 0.7000` AND `quiet_bass_m18db >= B4 + 0.1500` | `<29: 0.2500`, `<21: 0.0000`, `qbass: 0.6250` | `<29: 0.6500`, `<21: 0.7143`, `qbass: 0.6667` | `<29 +0.4000`, `<21 +0.7143`, `qbass +0.0417` | `<21` (`PASS`, `5/7` vs `0/7` structural!), `<29` (`FAIL`, `13/20`, `-0.0500` shy), `quiet_bass` (`FAIL`, `16/24` vs `15/24`) | **`FAIL`** |

### 2.3 Unseen `G07-Blind` Step 3 Generalization Gates (`S3-1..S3-4`, `factorized` -> `4/4 PASS`)

| Gate | Pre-Locked Requirement (`F011 §5.3`) | Measured `G07-Blind` (`factorized`) | Margin vs. Threshold | Status |
|---|---|---|---:|---|
| `S3-1_retrieval` | `G07 VST3` (`89` presets, chance `0.0112`) solo wet->dry `Top-1 >= 0.3000` AND `URMP 38..44` wet `Top-5 >= 0.6000` | `G07 VST3` wet `Top-1 = 0.4382 [0.3297, 0.5529]` (`39.0x` chance; `T1 0.5417`, `T2 0.4000`, `Top-5 0.7865`, `MRR 0.5880`); `URMP 38..44` wet `Top-5 = 0.6923` (`Top-1 0.3077`) | `+0.1382` / `+0.0923` | **`PASS`** |
| `S3-2_insert_fx` | Separate `K = 2` `ins_axis >= +0.2000` Oracle AND `>= +0.1500` Pred | `ins_axis = +0.3951` Oracle (`12.1x` `v10_ref +0.0327`) / **`+0.3917`** Pred (`17.0x` `v10_ref +0.0231`) | `+0.1951` / `+0.2417` | **`PASS`** |
| `S3-3_bus_fx` | Canonical `bus_axis >= +0.4000` Oracle & Pred; `ablate_bus_global.bus_same_mix_cos >= 0.8000`; `rt60_pearson_r >= 0.6500` Oracle & Pred | `bus_axis = +0.5578` Oracle / `+0.5833` Pred; `ablate_bus_global.bus_same_mix_cos = 0.9347` (`bus_axis +0.5228`); `rt60_pearson_r = 0.7793` Oracle / `0.8250` Pred | `+0.1578` / `+0.1833` / `+0.1347` / `+0.1293` / `+0.1750` | **`PASS`** |
| `S3-4_velocity_abstention` | `G07 VST3` narrow `r >= 0.6500`; `equal_vel SF2 <= 4.5`; `equal_vel G07 VST3 (37/37) <= 12.0`; `const_vel96` precision `>= 0.9000` *(non-gating `MAESTRO val` logged alongside)* | `G07 VST3` narrow `r = 0.8171 [0.6993, 0.9018]` (`T1 0.8307`, `T2 0.8127`; `1-2oct 0.6873 [n=185]`; `2-hand 0.5523 [n=74]`); `equal_vel SF2 = 2.396`; `equal_vel G07 VST3 = 5.547` (`T1 3.182`, `T2 6.307`); `const_vel96 = 1.0000 (21/21)` *(`MAESTRO val`: `r = 0.7948`, `MAE_rel = 5.313`)* | `+0.1671` / `-2.104` / `-6.453` / `+0.1000` | **`PASS`** |

### 2.4 Mechanical Trace of the Pre-Locked `§5.4` Gap-Free 4-Branch Decision Rule

1. Branch 1 (`not all(S1..S4)`): `False` (`S1..S4 = 4/4 PASS`).
2. Branch 2 (`all(T1..T5)` AND `all(S3-1..S3-4)`): `False` (`T1..T5 = 0/5 PASS`, `S3-1..S3-4 = 4/4 PASS`).
3. Branch 3 (`v8_m50 > b4_m50` AND `T4` AND `T5` AND `v8_off50 >= b4_off50` AND `v8_track_f1 >= b4_track_f1 - 0.0050`): `False` (`T4 = False`, `T5 = False`, `track_f1 delta = -0.0237 < -0.0050`).
4. Branch 4 (`v8_m50 >= b4_m50 - 0.0050` AND `T5`): `False` (`T5 = False`).
5. **Branch 5 (`Else`):** **`FAIL (keep B4)`**.

**Unambiguous Mechanical Outcome:** Under the pre-registered `§5.4` contract, `B4` (`H1_V74_MERGED`) remains the sole official blind-certified transcription champion. Simultaneously, all `4/4` unseen `G07-Blind` Step 3 generalization gates (`S3-1..S3-4`) passed by wide margins with exact `0.0` Option R2 parity.

---

## 3. Complete Disaggregated Core Transcription Evidence (`H1 v8` vs. `B4`, `84` Stereo Mixes)

### 3.1 Tier A Macro Aggregates, `m904b` Watchpoint Side-by-Side (`D-E131-3(c)`) & All `10/10` Strata (`n = 48`)

- **All-`84`-Mix `R1` Invariants (`all_mixes_r1_invariants`):** `n_mixes = 84`, `B4 = [0, 0, 0]`, `H1 v8 = [0, 0, 0]` (`0` non-finite/negative-duration/out-of-range violations).
- **Tier A Macro Aggregates (Side-by-Side):**
  - `tierA_macro_gating8` (`8` gating strata excluding `m904b_amfm_active/null`): `B4 = 0.7112` -> `H1 v8 = 0.7777` (**`delta_ta8 = +0.0665 >= +0.0500`**).
  - `tierA_macro_ta10` (all `10` Tier A strata including `m904b`): `B4 = 0.7690` -> `H1 v8 = 0.8222` (`delta_ta10 = +0.0532`).
- **Pure-AM/FM Grouping Watchpoint (Side-by-Side — Both Tier A Manifest & Unconfounded `m904b_watchpoint`):**
  - `m904b_watchpoint.m904b_unconfounded` (`n = 4`): `m50 = 1.0000`, `ari = 0.0000`, **`exact_k = "0/4"`**, `mean_k = 1.0000`.
  - `m904b_watchpoint.m904b_null_4vs4hz` (`n = 4`): `m50 = 1.0000`, **`exact_k_1 = "4/4"`**, `mean_k = 1.0000`.
  - `tierA_by_stratum.m904b_amfm_active` (`n = 4`, `g07_tierA_041..044`): `B4 exact_k = 0/4 (ari 0.00, tf1 0.50)` vs. `H1 v8 exact_k = 2/4 (ari 0.50, tf1 0.75; 042 & 043 split K=2, 041 & 044 K=1)`.
  - `tierA_by_stratum.m904b_amfm_null` (`n = 4`, `g07_tierA_045..048`): `B4 exact_k = 4/4 (tf1 1.00, idsw 0)` vs. **`H1 v8 exact_k = 2/4 (tf1 0.75, idsw 6; oversplit K=2 on g07_tierA_046 & 047 with 3 id_switches each!)`**. *(Crucial diagnostic finding: `H1 v8`'s `2/4` split on `tierA m904b_amfm_active` is matched by `2/4` false oversplitting on `tierA m904b_amfm_null`, confirming the `2/4` active splits reflect clustering instability/oversplitting rather than genuine pure-AM/FM common-fate segregation, consistent with `0/4` on unconfounded `m904b_watchpoint`!)*

| Tier A Stratum (`n = 48`) | `n` | Gating? | `B4 M50` | `v8 M50` | `Delta M50 [95% CI]` (`c`) | `W/T/L` | `B4 -> v8 Off50` | `B4 -> v8 Fr100` | `B4 -> v8 TrackF1` | `B4 -> v8 exK` (`idsw`) | Stratum-Specific Key Metric (`B4 -> v8`) |
|---|---:|:---:|---:|---:|---|---:|---:|---:|---:|---:|---|
| `digital_silence` | `4` | Yes | `1.0000` | `1.0000` | `0.0000` | — | — | — | — | — | `total_fp: 0 -> 0` (`4/4` zero-FP) |
| `rumble_lpf_null` | `4` | Yes | `0.7500` | `1.0000` | `+0.2500` | — | — | — | — | — | `total_fp: 1 -> 0` (`g07_tierA_006`: `1 -> 0 FP`) |
| `sub_a0_bass` | `6` | Yes | `0.4660` | `0.6205` | `+0.1545 [-0.1326, +0.5000]` (`5`) | `4/0/2` | `0.3720 -> 0.4912` | `0.4580 -> 0.4611` | `0.4660 -> 0.6205` | `3/6 -> 3/6` (`0->0`) | **`<21`: `0.0000 -> 0.7143 (5/7)`**; `21..28`: `0.3846 -> 0.6154 (8/13)`; `<29`: `0.2500 -> 0.6500 (13/20)` |
| `low_3rd_dyads` | `4` | Yes | `0.4917` | `0.5363` | `+0.0447 [-0.1583, +0.2282]` (`4`) | `2/1/1` | `0.3528 -> 0.3269` | `0.3907 -> 0.4601` | `0.4917 -> 0.4209` | **`4/4 -> 1/4` (`0->5`)** | `21..28`/`<29`: `0.1667 -> 1.0000 (6/6)`; `ec`: `0.0750 -> 0.4083`; `off_abs`: `180.0 -> 365.55 ms` |
| `quiet_bass_m18db` | `6` | Yes | `0.7888` | `0.8108` | `+0.0221 [-0.0033, +0.0402]` (`5`) | `4/1/1` | `0.7098 -> 0.7660` | `0.7683 -> 0.7978` | `0.7971 -> 0.8192` | `5/6 -> 5/6` (`0->0`) | `quiet_bass_rec (n=24)`: `0.6250 (15/24) -> 0.6667 (16/24)` (`+0.0417`); `ec`: `0.2833 -> 0.4583` |
| `undamped_long_release` | `6` | Yes | `0.7123` | `0.6945` | `-0.0178 [-0.0952, +0.0417]` (`6`) | `1/4/1` | **`0.4193 -> 0.4213`** | `0.5849 -> 0.5814` | `0.6753 -> 0.6528` | `5/6 -> 4/6` (`1->1`) | `off_abs`: `50.0 -> 50.0 ms`; `ec`: `0.5889 -> 0.5222`; `g07_tierA_025` `m50 -0.1904` |
| `poly_m5_slapback` | `6` | Yes | `0.7864` | `0.8095` | `+0.0231 [-0.0215, +0.0909]` (`6`) | `1/4/1` | **`0.2734 -> 0.4630`** | `0.7105 -> 0.7594` | `0.7864 -> 0.8095` | `6/6 -> 6/6` (`0->0`) | `off_abs`: `85.7 -> 28.4 ms`; `ec`: `0.6167 -> 0.7833`; `echo_fp`: `17 -> 13` |
| `octave_transpose_audit` | `4` | Yes | `0.6945` | `0.7500` | `+0.0555 [+0.0000, +0.1111]` (`4`) | `2/2/0` | `0.6389 -> 0.7500` | `0.6961 -> 0.7193` | `0.6945 -> 0.7500` | `4/4 -> 4/4` (`0->0`) | `m50_written`: `0.2500 -> 0.2500` (`+0.5000` sounding-vs-written gap; `038` `0.0` sounding / `1.0` written) |
| `m904b_amfm_active` | `4` | No | `1.0000` | `1.0000` | `0.0000` (`1`) | `0/4/0` | `1.0000 -> 1.0000` | `1.0000 -> 1.0000` | `0.5000 -> 0.7500` | `0/4 -> 2/4` (`0->0`) | `dARI: 0.0000 -> 0.5000` (paired against `m904b_amfm_null` `2/4` oversplit!) |
| `m904b_amfm_null` | `4` | No | `1.0000` | `1.0000` | `0.0000` (`1`) | `0/4/0` | `1.0000 -> 1.0000` | `1.0000 -> 1.0000` | `1.0000 -> 0.7500` | **`4/4 -> 2/4` (`0->6`)** | Oversplit `K=2` on `g07_tierA_046` & `047` (`3 idsw` each) |

#### Per-Mix Forensics on Key Failing Tier A Clauses
- **`sub_a0_bass` (`<21` = `5/7 = 0.7143`, `21..28` = `8/13 = 0.6154`, `<29` = `13/20 = 0.6500`):**
  - Strong true sub-`A0` recovery on `g07_tierA_009` (`<21: 0/4 -> 4/4`, `M50 0.0000 -> 0.8889`), `g07_tierA_013` (`21..28: 2/4 -> 4/4`, `M50 0.5946 -> 0.7647`), and `g07_tierA_014` (`21..28: 3/4 -> 4/4`, `M50 0.4516 -> 0.5161`).
  - Misses concentrated on **`g07_tierA_011`** (`tier1_unseen_engine`, `<21: 0/2 -> 1/2`, `21..28: 0/2 -> 0/2`, `m50_written = 0.6667` suggesting octave-displaced harmonic/fundamental balance), **`g07_tierA_012`** (`tier2`, `<21: 0/1 -> 0/1`, `21..28: 0/3 -> 0/3` in `K=2` mix), and **`g07_tierA_010`** (`0` `<29` notes; `n_pred 4 -> 8` double-triggering dropped `M50 1.0000 -> 0.6667`).
- **`quiet_bass_m18db` (`B4 15/24 = 0.6250` vs. `v8 16/24 = 0.6667`):** `v8` gained on `g07_tierA_019` (`1/4 -> 3/4`) and `021` (`3/4 -> 4/4`), tied on `020` (`0/4 -> 0/4`), `022` (`4/4 -> 4/4`), `024` (`3/4 -> 3/4`), and lost on **`g07_tierA_023`** (`tier1`, `4/4 -> 2/4`). Crucially, `B4` already achieved `62.50%` recall on commercial `VST3` `-18 dB` bass (unlike `14%` on synthetic `M909` sine/saw baselines), shrinking headroom for `+0.1500` delta.
- **`undamped_long_release` (`off50 0.4193 -> 0.4213`):** Gains on `g07_tierA_029` (`0.0000 -> 0.6667`) were nearly cancelled by losses on `g07_tierA_026` (`1.0000 -> 0.6667`), `g07_tierA_028` (`0.4444 -> 0.2500`), and `g07_tierA_025` (`0.5714 -> 0.4444`, `m50 0.8571 -> 0.6667`, `n_pred 4 -> 6`), while `g07_tierA_030` stayed `0.0000 -> 0.0000`.

### 3.2 Tier B Complete Disaggregated Results (`n = 36` Mixes, `n_clusters = 26` Mix-Level / `54` Preset Clusters)

| Tier B Slice | `n` (`c`) | `B4 M50` | `v8 M50` | `Delta M50 [95% CI]` | `W/T/L` | `B4 -> v8 Off50` (`Delta`) | `B4 -> v8 Fr100` (`Delta`) | `B4 -> v8 TrackF1` (`Delta`) | `B4 -> v8 dARI` (`ARI Delta [95% CI]`) | `B4 -> v8 exK` (`meanK`) | `B4 -> v8 idsw` | `B4 -> v8 EC` |
|---|---:|---:|---:|---|---:|---:|---:|---:|---|---:|---:|---:|
| **`tierB_all`** | `36` (`26`) | `0.5893` | `0.5923` | **`+0.0030 [-0.0116, +0.0180]`** | `17/1/18` | `0.3721 -> 0.3751` (`+0.0030`) | `0.6721 -> 0.6801` (`+0.0080`) | `0.5337 -> 0.5100` (`-0.0237`) | **`0.7691 -> 0.6901` (`-0.0768 [-0.1398, -0.0255]`)** | `14/36 -> 13/36` (`3.50->3.69`) | **`83 -> 115`** | `0.2016 -> 0.2141` |
| `tier1_unseen_engine` | `12` (`9`) | `0.7007` | `0.7097` | `+0.0090 [-0.0190, +0.0294]` | `5/0/7` | `0.4342 -> 0.4406` (`+0.0064`) | `0.7726 -> 0.7925` (`+0.0199`) | `0.6339 -> 0.6105` (`-0.0235`) | `0.7587 -> 0.7083` (`-0.0461 [-0.1202, +0.0041]`) | `5/12 -> 4/12` (`3.50->3.92`) | `42 -> 76` | `0.3458 -> 0.3745` |
| `tier2_disjoint_subbank` | `24` (`17`) | `0.5335` | `0.5336` | `+0.0001 [-0.0172, +0.0203]` | `12/1/11` | `0.3411 -> 0.3424` (`+0.0013`) | `0.6219 -> 0.6239` (`+0.0020`) | `0.4836 -> 0.4598` (`-0.0238`) | `0.7738 -> 0.6817` (`-0.0921 [-0.1726, -0.0170]`) | `9/24 -> 9/24` (`3.50->3.58`) | `41 -> 39` | `0.1294 -> 0.1339` |
| `n_tracks = 2` | `10` (`10`) | `0.6678` | `0.6722` | `+0.0045 [-0.0288, +0.0393]` | `4/0/6` | `0.5130 -> 0.5282` (`+0.0153`) | `0.7319 -> 0.7391` (`+0.0072`) | `0.6235 -> 0.6187` (`-0.0048`) | `0.7273 -> 0.7496` (`+0.0222 [-0.0322, +0.0882]`) | `3/10 -> 4/10` (`2.80->2.90`) | `17 -> 19` | `0.3557 -> 0.3839` |
| `n_tracks = 3` | `10` (`10`) | `0.5967` | `0.6005` | `+0.0038 [-0.0266, +0.0327]` | `4/1/5` | `0.3648 -> 0.3723` (`+0.0075`) | `0.6234 -> 0.6339` (`+0.0105`) | `0.5784 -> 0.5394` (`-0.0390`) | **`0.9438 -> 0.7620` (`-0.1637 [-0.3164, -0.0369]`)** | `7/10 -> 5/10` (`3.40->3.70`) | `15 -> 33` | `0.2079 -> 0.2061` |
| `n_tracks = 4` | `7` (`7`) | `0.5872` | `0.5935` | `+0.0063 [-0.0231, +0.0404]` | `2/0/5` | `0.3325 -> 0.3191` (`-0.0133`) | `0.7449 -> 0.7520` (`+0.0071`) | `0.5027 -> 0.4468` (`-0.0559`) | `0.6677 -> 0.5542` (`-0.1135 [-0.2806, +0.0143]`) | `3/7 -> 2/7` (`3.71->3.29`) | `26 -> 22` | `0.1230 -> 0.1279` |
| `n_tracks = 5` | `5` (`5`) | `0.5394` | `0.5433` | `+0.0039 [-0.0096, +0.0118]` | `4/0/1` | `0.2596 -> 0.2500` (`-0.0096`) | `0.6091 -> 0.6154` (`+0.0063`) | `0.4557 -> 0.4813` (`+0.0256`) | `0.7432 -> 0.7703` (`+0.0272 [-0.0835, +0.1378]`) | `1/5 -> 2/5` (`4.20->4.80`) | `5 -> 18` | `0.1024 -> 0.1314` |
| `n_tracks = 6` | `4` (`4`) | `0.4403` | `0.4310` | `-0.0092 [-0.0335, +0.0043]` | `3/0/1` | `0.2485 -> 0.2541` (`+0.0056`) | `0.5958 -> 0.6031` (`+0.0073`) | `0.3494 -> 0.3115` (`-0.0379`) | `0.6900 -> 0.5174` (`-0.1725 [-0.3830, +0.0018]`) | `0/4 -> 0/4` (`4.25->5.00`) | `20 -> 23` | `0.0617 -> 0.0638` |
| `pan = tight` | `14` (`13`) | `0.5928` | `0.5812` | `-0.0116 [-0.0338, +0.0149]` | `4/1/9` | `0.3969 -> 0.3899` (`-0.0070`) | `0.7009 -> 0.6977` (`-0.0032`) | **`0.5327 -> 0.4735` (`-0.0592`)** | `0.6564 -> 0.5375` (`-0.1104 [-0.2583, +0.0072]`) | `6/14 -> 5/14` (`3.36->3.43`) | `39 -> 32` | `0.2449 -> 0.2465` |
| `pan = wide` | `22` (`17`) | `0.5870` | `0.5994` | `+0.0123 [-0.0053, +0.0290]` | `13/0/9` | `0.3564 -> 0.3658` (`+0.0094`) | `0.6538 -> 0.6690` (`+0.0151`) | `0.5344 -> 0.5333` (`-0.0011`) | `0.8356 -> 0.7803` (`-0.0553 [-0.1136, +0.0015]`) | `8/22 -> 8/22` (`3.59->3.86`) | `44 -> 83` | `0.1740 -> 0.1934` |
| `fx = dry` | `12` (`11`) | `0.7228` | `0.7282` | `+0.0054 [-0.0187, +0.0317]` | `6/0/6` | `0.5199 -> 0.5343` (`+0.0144`) | `0.7799 -> 0.7849` (`+0.0050`) | `0.6817 -> 0.6534` (`-0.0283`) | `0.8826 -> 0.8426` (`-0.0400 [-0.1319, +0.0559]`) | `5/12 -> 4/12` (`3.58->3.58`) | `28 -> 36` | `0.3358 -> 0.3402` |
| `fx = wet_bus` | `12` (`9`) | `0.5168` | `0.5076` | `-0.0092 [-0.0340, +0.0193]` | `4/0/8` | `0.3264 -> 0.3244` (`-0.0020`) | `0.6233 -> 0.6294` (`+0.0061`) | `0.4493 -> 0.4416` (`-0.0077`) | `0.7091 -> 0.6726` (`-0.0334 [-0.1411, +0.0427]`) | `4/12 -> 6/12` (`3.42->3.58`) | `27 -> 28` | `0.1614 -> 0.1871` |
| `fx = wet_insert_bus` | `12` (`9`) | `0.5282` | `0.5411` | `+0.0129 [-0.0070, +0.0365]` | `7/1/4` | `0.2701 -> 0.2668` (`-0.0033`) | `0.6132 -> 0.6261` (`+0.0129`) | `0.4702 -> 0.4350` (`-0.0352`) | **`0.7105 -> 0.5536` (`-0.1569 [-0.2804, -0.0558]`)** | `5/12 -> 3/12` (`3.50->3.92`) | **`28 -> 51`** | `0.1075 -> 0.1150` |

- **Additional `tierB_all` Diagnostics:** `dens_min..max`: `0.7045..4.2885 -> 0.7045..4.5385`; `lag_abs_ms`: `4.60 -> 4.35 ms`; `off_abs_ms`: `146.57 -> 114.38 ms` (`-32.19 ms` median tail-error reduction); `echo_fp`: `1,165 -> 1,191 (+26)`; `m50_written`: `0.3231 -> 0.3285`; `sub_a0_rec (<29, n=26)`: `0.8846 -> 0.9615` (`T1 0.8571 -> 0.9286 [n=14]`, `T2 0.9167 -> 1.0000 [n=12]`).
- **Exploratory Paired `t`-Tests on Tier B (`n = 36`, `dARI n = 35` excluding `1` single-cluster degenerate record):**
  - `m50`: `mean = +0.0030, sd = 0.0453, t = +0.4016, p2 = 0.6904, p1(>0) = 0.3452, dz = +0.0669` (null tie).
  - `off50`: `mean = +0.0030, sd = 0.0494, t = +0.3663, p2 = 0.7163, dz = +0.0611`.
  - `fr100`: `mean = +0.0080, sd = 0.0267, t = +1.7931, p2 = 0.0816, p1(>0) = 0.0408, dz = +0.2989`.
  - `exact_chord_frame_rate`: `mean = +0.0125, sd = 0.0707, t = +1.0622, p2 = 0.2954, dz = +0.1770`.
  - `track_f1`: `mean = -0.0237, sd = 0.0765, t = -1.8592, p2 = 0.0714, dz = -0.3099`.
  - **`deg_ari_excl` (`n = 35`):** `mean = -0.0790, sd = 0.2056, t = -2.2721, p2 = 0.0295, dz = -0.3841` (matching `ari n = 36`: `mean = -0.0768, t = -2.2683, p2 = 0.0296`).

### 3.3 Per-Mix Forensics of the Blind Separation & `M50` Behavior (Protected-Case Traceability)

- **Worst `8` Tier B Mixes by `deg_ari_excl` Regression (Note: `4` of these `8` actually improved or tied on `M50` while collapsing on track assignment!):**
  1. `g07_tierB_024` (`tier2, K=3, tight, wet_insert_bus, cl=g07_sub_28`): `dARI 1.0000 -> 0.3721 (-0.6279)`, `k_hat 3 -> 5`, `idsw 0 -> 3`, `tf1 0.2169 -> 0.1687`, `m50 0.2169 -> 0.2169`.
  2. `g07_tierB_026` (`tier2, K=4, tight, dry, cl=g07_sub_35`): `dARI 0.8749 -> 0.3006 (-0.5743)`, `k_hat 4 -> 2`, `idsw 4 -> 0`, `tf1 0.8776 -> 0.5684`, `m50 0.9184 -> 0.9053`.
  3. `g07_tierB_036` (`tier2, K=6, wide, wet_insert_bus, cl=g07_sub_11`): `dARI 0.5130 -> 0.0080 (-0.5050)`, `k_hat 4 -> 5`, `idsw 6 -> 6`, `tf1 0.2312 -> 0.1383`, `m50 0.3468 -> 0.3511`.
  4. `g07_tierB_022` (`tier2, K=3, tight, wet_bus, cl=g07_sub_22`): `dARI 0.9415 -> 0.4666 (-0.4750)`, `k_hat 5 -> 3`, `idsw 6 -> 1`, `tf1 0.7037 -> 0.6531`, `m50 0.7778 -> 0.8367 (+0.0589)`.
  5. `g07_tierB_007` (`tier1, K=3, wide, wet_insert_bus, cl=g07_eng01_bank_02`): `dARI 0.8931 -> 0.5244 (-0.3687)`, `k_hat 3 -> 4`, `idsw 2 -> 11`, `tf1 0.6055 -> 0.4779`, `m50 0.6239 -> 0.6195`.
  6. `g07_tierB_010` (`tier1, K=4, tight, wet_insert_bus, cl=g07_eng01_bank_14`): `dARI 0.4689 -> 0.2274 (-0.2415)`, `k_hat 4 -> 4`, `idsw 8 -> 11`, `tf1 0.3966 -> 0.3193`, `m50 0.5172 -> 0.5882 (+0.0710)`.
  7. `g07_tierB_035` (`tier2, K=6, wide, wet_bus, cl=g07_sub_05`): `dARI 0.6996 -> 0.5108 (-0.1888)`, `k_hat 5 -> 5`, `idsw 8 -> 9`, `tf1 0.2404 -> 0.1921`, `m50 0.3060 -> 0.2599 (-0.0461)`.
  8. `g07_tierB_005` (`tier1, K=3, wide, dry, cl=g07_eng01_bank_07`): `dARI 0.6598 -> 0.4945 (-0.1653)`, `k_hat 3 -> 5`, `idsw 7 -> 18`, `tf1 0.7500 -> 0.6905`, `m50 0.8409 -> 0.9286 (+0.0877)`.
- **Best `5` Tier B Mixes by `deg_ari_excl` Gain:** `g07_tierB_001` (`+0.2602`, `0.7398 -> 1.0000`), `g07_tierB_031` (`+0.1958`), `g07_tierB_011` (`+0.1488`), `g07_tierB_014` (`+0.0958`), `g07_tierB_028` (`+0.0758`).
- **Worst `6` vs. Best `6` Tier B Mixes by `M50` Delta:**
  - *Worst `6`:* `g07_tierB_020 (-0.0899, K=3, tight, dry)`, `016 (-0.0894, K=2, tight, wet_bus)`, `035 (-0.0461, K=6, wide, wet_bus)`, `004 (-0.0438, K=2, tight, wet_insert_bus)`, `008 (-0.0382, K=3, tight, wet_bus)`, `029 (-0.0288, K=4, wide, wet_insert_bus)`.
  - *Best `6`:* `g07_tierB_017 (+0.0964, K=2, wide, wet_insert_bus)`, `003 (+0.0898, K=2, wide, wet_bus)`, `005 (+0.0877, K=3, wide, dry)`, `025 (+0.0814, K=4, wide, dry)`, `010 (+0.0710, K=4, tight, wet_insert_bus)`, `022 (+0.0589, K=3, tight, wet_bus)`.
- **Forensic Diagnosis of the Decoupling:** Across BOTH Tier A (`low_3rd_dyads exK 4/4 -> 1/4`, `m904b_amfm_null exK 4/4 -> 2/4`) and Tier B (`wet_insert_bus dARI -0.1569`, `tight pan dARI -0.1104`, `id_switches 83 -> 115`, `meanK 3.50 -> 3.69`), `core_h1_v8b_adj_best.pt` exhibits **embedding oversplitting and track-identity drift under insert FX and tight panning** relative to `B4`'s frozen `e_sym` clustering space. Because `Stage 3.2A` unfroze the full `e_sym` backbone (`Rung 2`) jointly with the 92-key / `M909` auxiliary curriculum and was selected on exposed/synthetic panels without an unseen multi-engine insert-FX separation gate, its note-clustering geometry drifted relative to `B4` even on mixes where note `M50` improved (`005`, `010`, `022`).

---

## 4. Complete Disaggregated Unseen `G07-Blind` Step 3 Generalization Evidence (`S3-1..S3-4`)

### 4.1 Exact Option R2 Routed Bit-Parity & Strict Pareto Non-Domination

- **Exact Routed Bit-Parity Check (`100%` of keys in `step3_g07_blind_arms`):** **`routed_diffs = []` (`0` diffs)**. Every routed metric of `factorized` matches `v10_ref` bit-for-bit on Head 1 (`retrieval_g07_vst3`, `retrieval_urmp_38_44`, `fx_suite.timbre_fx_leakage_cv`, `dual_abstention.{timbre_flat_prior_*, const_vel96_*}`) and matches `adj_ref` bit-for-bit on Heads 2–4 (`fx_suite.{k2_disentanglement_*, clean_dry_bright_null}`, all `19` velocity regression/comp/equal_vel/MAESTRO tables, `dual_abstention.clip_dyn_*`).
- **Pareto Non-Domination Check vs. `[DIAG-ONLY, NOT SELECTABLE]` Reference Arms:**
  - `factorized` strictly beats `v10_ref` on `ins_axis` (`+0.3951 / +0.3917` vs. `+0.0327 / +0.0231`), `insert_fam_acc` (`45.83% / 51.39%` vs. `36.11% / 38.89%`), `rt60_nz` (`0.5404 / 0.5815` vs. `0.2466 / 0.3074`), `G07 VST3` narrow velocity (`r 0.8171 / MAE_rel 9.611` vs. `0.7737 / 11.267`), `vst3_idiomatic_1_2oct` (`0.6873 / 11.704` vs. `0.6658 / 14.357`), `equal_vel SF2` (`2.396` vs. `13.641`), `equal_vel G07 VST3` (`5.547` vs. `16.546`), and `clip_dyn` (`0.8077` vs. absent).
  - `factorized` strictly beats `adj_ref` on `G07 VST3` solo wet->dry `Top-1 / Top-5 / MRR` (`0.4382 / 0.7865 / 0.5880` vs. `0.3933 / 0.7079 / 0.5394`), `Tier1` wet (`0.5417` vs. `0.5000`), `Tier2` wet (`0.4000` vs. `0.3538`), `poly_pred` (`0.1846` vs. `0.1231`), and `const_vel96` piano non-abstention precision (`1.0000` vs. `0.5714`, `+0.4286`!).
  - Neither `v10_ref` nor `adj_ref` weakly dominates `factorized` across `S3-1..S3-4`.

### 4.2 `S3-1` Unseen `G07-Blind` (`89` Presets, `54` Clusters, Chance `0.0112`) & `URMP 38..44` Retrieval (`PASS`)

| Retrieval Suite | `n` (`c`) | `factorized` (`Top-1 [95% CI]` / `Top-5` / `MRR`) | `v10_ref` `[DIAG-ONLY]` | `adj_ref` `[DIAG-ONLY]` |
|---|---:|---|---|---|
| `G07 VST3` `solo_dry_to_dry` | `89` (`54`) | `0.6966 [0.6111, 0.7882]` / `0.9438` / `0.7966` | `0.6966` / `0.9438` / `0.7966` | `0.6629 [0.5618, 0.7609]` / `0.9326` / `0.7869` |
| `  └─ tier1_unseen_engine` | `24` (`18`) | `0.6667 [0.5000, 0.8335]` / `0.9583` / `0.7774` | `0.6667` / `0.9583` / `0.7774` | `0.7083 [0.5417, 0.8696]` / `0.9583` / `0.8229` |
| `  └─ tier2_disjoint_subbank` | `65` (`36`) | `0.7077 [0.5970, 0.8065]` / `0.9385` / `0.8037` | `0.7077` / `0.9385` / `0.8037` | `0.6462 [0.5231, 0.7619]` / `0.9231` / `0.7736` |
| **`G07 VST3` `solo_wet_to_dry`** | `89` (`54`) | **`0.4382 [0.3297, 0.5529]` / `0.7865` / `0.5880`** | `0.4382` / `0.7865` / `0.5880` | `0.3933 [0.3023, 0.4944]` / `0.7079` / `0.5394` |
| `  └─ tier1_unseen_engine` | `24` (`18`) | **`0.5417 [0.3226, 0.7727]` / `0.8750` / `0.6787`** | `0.5417` / `0.8750` / `0.6787` | `0.5000 [0.3600, 0.6501]` / `0.8750` / `0.6608` |
| `  └─ tier2_disjoint_subbank` | `65` (`36`) | **`0.4000 [0.2656, 0.5294]` / `0.7538` / `0.5544`** | `0.4000` / `0.7538` / `0.5544` | `0.3538 [0.2388, 0.4706]` / `0.6462` / `0.4946` |
| `G07 VST3` `solo_wet_bright_plucked` | `40` | `0.5750` / `0.8500` / `0.6864` | `0.5750` / `0.8500` / `0.6864` | `0.5500` / `0.8000` / `0.6715` |
| `G07 VST3` `poly_oracle_gt` | `65` | `0.2769` / `0.7538` / `0.4842` | `0.2769` / `0.7538` / `0.4842` | `0.3077` / `0.7231` / `0.4831` |
| `G07 VST3` `poly_pred_h1_v8b_adj` | `65` | `0.1846` / `0.4769` / `0.3035` (`-9.23 pts` vs oracle) | `0.1846` / `0.4769` / `0.3035` | `0.1231` / `0.4000` / `0.2533` |
| `URMP 38..44` `solo_dry_to_dry` | `13` | `0.3077` / `0.6923` / `0.4720` | `0.3077` / `0.6923` / `0.4720` | `0.3846` / `0.7692` / `0.5443` |
| **`URMP 38..44` `solo_wet_to_dry`** | `26` | **`0.3077` / `0.6923` / `0.4717`** | `0.3077` / `0.6923` / `0.4717` | `0.3077` / `0.7692` / `0.5154` |

### 4.3 `S3-2` & `S3-3` Unseen `G07-Blind` Insert/Bus FX Disentanglement, Ablation & Bright-Dry Nulls (`PASS` & `PASS`)

| FX Evaluation Block (`G07-Blind`) | `factorized` | `v10_ref` `[DIAG-ONLY]` | `adj_ref` `[DIAG-ONLY]` |
|---|---:|---:|---:|
| **Block B1 (`timbre_fx_leakage_cv`, `240` = `15` SF2 + `15` `G07 VST3`):** `anti_collapse_margin` (`same - diff`) | **`0.7065`** (`0.8666 - 0.1601`) | `0.7065` | `0.7023` |
| `  └─ discrete_fx_mode` `logreg / mlp / knn5 / knn15` (chance `0.1250`) | `0.3833 (+0.2583) / 0.2958 / 0.2083 / 0.2042` | `0.3833 / 0.2958 / 0.2083 / 0.2042` | `0.3875 / 0.3333 / 0.1708 / 0.2000` |
| `  └─ rt60_cv_probes` `best_r2_overall` / **`best_r2_nonzero_cond`** | `0.4060` / **`-0.0386`** | `0.4060` / `-0.0386` | `0.4138` / `-0.0152` |
| `  └─ drive_cv_probes` `best_r2_overall` / **`best_r2_nonzero_cond`** | `0.0130` / **`-0.0228`** | `0.0130` / `-0.0228` | `0.0064` / `-0.0269` |
| **Block B2 Oracle (`k2_disentanglement_oracle`):** **`ins_axis`** (`sdm - dsm`) | **`+0.3951`** (`0.5356 - 0.1405`) | `+0.0327` (`0.7142 - 0.6815`) | `+0.3951` |
| `  └─` **`bus_axis`** (`same_mix - diff_mix`, `same_fx_diff_mix_cos`) | **`+0.5578`** (`0.9343 - 0.3765`, `sfxdm 0.7432`) | `+0.5626` (`0.9228 - 0.3601`, `0.7126`) | `+0.5578` |
| `  └─ insert_fam_acc` / `bus_fam_acc` | `0.4583` / `0.5556` | `0.3611` / `0.4722` | `0.4583` / `0.5556` |
| `  └─ rt60_pearson_r` (`nonzero`) / `drive_pearson_r` (`nonzero`) | **`0.7793`** (`0.5404`) / `0.1530` (`-0.0673`) | `0.7637` (`0.2466`) / `0.2390` (`+0.0557`) | `0.7793` (`0.5404`) / `0.1530` (`-0.0673`) |
| **Block B2 Pred (`k2_disentanglement_pred`):** **`ins_axis`** (`sdm - dsm`) | **`+0.3917`** (`0.5765 - 0.1849`) | `+0.0231` (`0.7101 - 0.6870`) | `+0.3917` |
| `  └─` **`bus_axis`** (`same_mix - diff_mix`, `same_fx_diff_mix_cos`) | **`+0.5833`** (`0.9520 - 0.3688`, `sfxdm 0.7461`) | `+0.5911` (`0.9521 - 0.3610`, `0.7306`) | `+0.5833` |
| `  └─ insert_fam_acc` / `bus_fam_acc` | `0.5139` / `0.5972` | `0.3889` / `0.4861` | `0.5139` / `0.5972` |
| `  └─ rt60_pearson_r` (`nonzero`) / `drive_pearson_r` (`nonzero`) | **`0.8250`** (`0.5815`) / `0.2679` (`+0.1038`) | `0.7908` (`0.3074`) / `0.2700` (`-0.1832`) | `0.8250` (`0.5815`) / `0.2679` (`+0.1038`) |
| **Block B2 Ablated (`ablate_bus_global`):** **`bus_same_mix_cos`** / `bus_axis` / `rt60 r (nz)` | **`0.9347`** / **`+0.5228`** (`sfxdm 0.7553`) / `0.7724 (0.6236)` | `None` *(no bypass)* | `0.9347` / `+0.5228` / `0.7724 (0.6236)` |
| **Clean-Dry Bright Null (`32` = `16` SF2 + `16` `G07 VST3`, `hf_range [0.0, 0.49121]`):** | | | |
| `  └─ sf2_only (n=16)`: `false_drive` / `false_reverb` (`bus_cls, ins_rev, bus_wet`) | **`0.0000`** / **`0.0000`** (`0.0, 0.0, 0.0`) | `0.0000` / `0.0000` (`0.0, 0.0, 0.0`) | `0.0000` / `0.0000` (`0.0, 0.0, 0.0`) |
| `  └─ vst3_only (n=16)`: `false_drive` / **`false_reverb`** (`bus_cls, ins_rev, bus_wet`) | `0.1875 (3/16)` / **`0.0000 (0/16)`** (`0.0, 0.0, 0.0`) | `0.1250 (2/16)` / `0.0000 (0/16)` (`0.0, 0.0, 0.0`) | `0.1875 (3/16)` / `0.0000 (0/16)` (`0.0, 0.0, 0.0`) |

*(Note: `false_reverb_rate == 0.0000` on BOTH SF2 and unseen `G07 VST3` across all `3` sub-rates, while `vst3_only.false_drive_rate = 0.1875` and `drive_pearson_r_nonzero = -0.0673` Oracle / `+0.1038` Pred confirm the persistent reference-free bright-synth overdrive confound that requires dry-catalog harmonic-delta comparison in any downstream production FX fitter.)*

### 4.4 `S3-4` Unseen `G07-Blind` Velocity, Newly Populated `1–2` Oct / `2-Hand` Strata, Register Neutrality & Dual-Factor Abstention (`PASS`)

| Velocity & Abstention Suite | `n` (`c`) | `factorized` (`r [95% CI]` / `MAE_rel` / `MAE_abs_dbfs` [`null_abs`]) | `v10_ref` `[DIAG-ONLY]` | `adj_ref` `[DIAG-ONLY]` |
|---|---:|---|---|---|
| `timgm_narrow_5seed` | `160` | `r 0.8501` (`rho 0.8068`) / `6.994` (`null 12.288`) / **`6.921`** (`16.300`) | `0.8397` / `10.474` / `10.253` | `0.8501` / `6.994` / `6.921` |
| `timgm_wide_idiomatic_5seed` | `160` | `r 0.7631` (`rho 0.7071`) / `8.449` (`null 12.758`) / `8.277` (`16.368`) | `0.7689` / `13.783` / `13.403` | `0.7631` / `8.449` / `8.277` |
| `timgm_solo_fixed_thr_bus_comp` (`r_drop`) | `64` | `r 0.6201` / `10.115` (`drop = 0.2300`) | `0.5980` / `11.671` (`drop = 0.2417`) | `0.6201` / `10.115` (`drop = 0.2300`) |
| `timgm_poly_k2_fixed_thr_bus_comp` (`r_drop`) | `64` | `r 0.6434` / `10.723` (`drop = 0.2067`) | `0.6409` / `14.133` (`drop = 0.1988`) | `0.6434` / `10.723` (`drop = 0.2067`) |
| **`G07 vst3_narrow_5seed`** | `185` (`29`) | **`0.8171 [0.6993, 0.9018]`** (`rho 0.7489`) / **`9.611`** / **`12.322`** (`15.159`) | `0.7737` / `11.267` / `13.267` | `0.8171` / `9.611` / `12.322` |
| `  └─ tier1_unseen_engine` | `45` (`9`) | **`0.8307 [0.7031, 0.9294]`** / `9.195` / `13.915` (`14.511`; `tilt 18.904`) | `0.7996 [0.6581, 0.8998]` / `10.156` / `14.034` | `0.8307` / `9.195` / `13.915` |
| `  └─ tier2_disjoint_subbank` | `140` (`20`) | **`0.8127 [0.6610, 0.9133]`** / `9.745` / `11.810` (`15.368`; `tilt 13.407`) | `0.7653 [0.6010, 0.8825]` / `11.624` / `13.020` | `0.8127` / `9.745` / `11.810` |
| **`G07 vst3_idiomatic_1_2oct` *(newly populated)*** | `185` (`29`) | **`0.6873 [0.5822, 0.7661]`** (`rho 0.6574`) / **`11.704`** / `13.053` (`15.197`) | `0.6658` / `14.357` (`-2.653` worse) | `0.6873` / `11.704` / `13.053` |
| **`G07 vst3_2hand_chordal` *(newly populated)*** | `74` (`29`) | **`0.5523 [0.4461, 0.6490]`** (`rho 0.5439`) / **`13.251`** (`null 14.821`) | `0.5610` / `15.203` (`-1.952` worse) | `0.5523` / `13.251` |
| `G07 vst3_solo_fixed_thr_bus_comp` (`r_drop`) | `74` | `r 0.6326` / `9.986` (`drop = 0.1845`) | `0.5792` / `12.126` (`drop = 0.1945`) | `0.6326` / `9.986` (`drop = 0.1845`) |
| `G07 vst3_poly_k2_fixed_thr_bus_comp` (`r_drop`) | `74` | `r 0.5209` / `13.022` (**`drop = 0.2962 > solo 0.1845`**) | `0.4892` / `15.724` (`drop = 0.2845`) | `0.5209` / `13.022` (`drop = 0.2962`) |
| `maestro_dry` **`[INFORMATIONAL NON-BLIND ANCHOR — non-gating]`** | `18` | `r 0.7948` (`rho 0.7649`) / `5.313` (`null 9.072`) / `8.456` (`16.843`) | `0.8169` / `5.443` / `8.295` | `0.7948` / `5.313` / `8.456` |
| `maestro_solo_fixed_thr_comp` **`[INFORMATIONAL NON-BLIND ANCHOR]`** | `18` | `r 0.6524` (`rho 0.6155`) / `6.802` / `9.533` (`prior 69.716`) | `0.7007` / `6.825` / `9.242` | `0.6524` / `6.802` / `9.533` |
| **`equal_vel_multiregister_sf2`** (`mean_abs_bias_vel`) | `24` | **`2.396`** (`abs_slope 0.0667`, `signed -0.0553`) | `13.641` (`5.69x` worse!) | `2.396` |
| **`equal_vel_multiregister_vst3`** (`37/37` responsive `G07`) | `37` | **`5.547`** (`abs_slope 0.2458`; **`T1 [9]: 3.182`**, **`T2 [28]: 6.307`**) | `16.546` (`2.98x` worse!; `T1 11.379`, `T2 18.206`) | `5.547` |
| **`dual_abstention` — `const_vel96` piano non-abstention prec.** | `21` | **`1.0000 (21/21, 0.0% FP)`** | `1.0000 (21/21)` | `0.5714 (12/21, 42.86% FP!)` |
| `dual_abstention` — `timbre_flat_prior` (`organ/harpsi 24` / `G07 flat 52`) | `24 / 52` | `0.4583` / `0.4038` *(routed via `v10`)* | `0.4583` / `0.4038` | `1.0000` / `0.5192` |
| `dual_abstention` — `clip_dyn_excitation_acc` (`dyn / const96 prob`) | — | **`0.8077`** (`0.6248 / 0.4831`) | `None` *(no head)* | `0.8077` (`0.6248 / 0.4831`) |

- **`timgm_narrow_by_family` (`factorized`, all `8/8` GM families `n = 20` each):** `bass` (`r 0.9307, rel 5.811, abs_dbfs 5.895`), `brass` (`0.8829, 6.791, 6.824`), `chromatic_perc` (`0.8493, 6.943, 7.106`), `guitar` (`0.8776, 6.272, 6.121`), `piano_keys` (`0.8478, 6.934, 7.065`), `reed_pipe` (`0.7548, 9.501, 8.903`), `strings_ens` (`0.8355, 6.594, 6.659`), `synth_lead_pad` (`0.8225, 7.103, 6.799`).

---

## 5. Informational Mechanical Cross-Reference of Pre-Registered Director Predictions (`D-G07-P1..P6`)

*(Strictly neutral numerical cross-reference against primary JSON paths. Official verbatim grading and branch tally updates are reserved exclusively for Director Entry 132.)*

| ID | Focus | Primary Observed Values vs. Locked Thresholds | Mechanical Check *(Non-Official)* |
|---|---|---|---|
| `D-G07-P1` | Tier B `M50` + Tier1/2 + `off50`/`fr100`/`tf1` | `delta_m50 = +0.0030` (`CI [-0.0116, +0.0180]` -> **`ci95_lo <= -0.0100` FALSIFIER**); `17W-1T-18L`; `T1 +0.0090`, `T2 +0.0001`; `off50 +0.0030`, `fr100 +0.0080`, `tf1 -0.0237` | `FALSIFIED` (`1` falsifier) |
| `D-G07-P2` | Tier A `gating8`, sub-`A0 <21/<29`, quiet bass, release, `m904b` | `ta8 +0.0665` (hit), `<21 = 0.7143` vs `0.0` (hit), `slapback +0.0231` (hit), `octave +0.5000` (hit); **`quiet_bass +0.0417 < +0.1000` FALSIFIER**; missed `<29 = 0.6500`, `und_off50 +0.0020`, `tierA m904b 2/4 & 2/4` | `FALSIFIED` (`1` falsifier) |
| `D-G07-P3` | `G07` `89`-preset retrieval + `URMP 38..44` | `wet Top-1 = 0.4382 >= 0.32`, `Top-5 = 0.7865 >= 0.55`, `MRR = 0.5880 >= 0.42`, `T1 0.5417 >= 0.25`, `T2 0.4000 >= 0.25`, `fac 0.4382 >= adj 0.3933`, `URMP wet Top-5 = 0.6923 >= 0.65` (`0` falsifiers) | `HIT` (`7/7` clauses) |
| `D-G07-P4` | `K = 2` insert/bus FX + bright-dry null | `ins_axis +0.3951/+0.3917` (`+0.3624/+0.3686` over `v10`), `bus_axis +0.5578/+0.5833`, `abl_cos 0.9347`, `rt60 r 0.7793/0.8250`, `sf2_null 0.0`, `vst3_rev 0.0 <= 0.125`, `vst3_drv 0.1875 >= 0.125`; hairline miss on strict `<` (`vst3_rev 0.0 == v10 0.0`, `0` falsifiers!) | `PARTIAL` (`12/13` clauses, `0` falsifiers) |
| `D-G07-P5` | `G07` `VST3` velocity, `1-2oct`/`2-hand`, `equal_vel`, `const_vel96`, poly comp | `narrow 0.8171` (`T1 0.8307, T2 0.8127`), `1-2oct n=185, r=0.6873`, `2-hand n=74, r=0.5523`, `eq_sf2 2.396`, `eq_vst3 5.547 < 16.546`, `const_vel96 1.0000 (+0.4286 vs adj)`, `poly comp r_drop 0.2962 > 0.20` (`0` falsifiers) | `HIT` (`14/14` clauses) |
| `D-G07-P6` | Option R2 bit-parity & Pareto non-domination | `routed_diffs = []` (`0` diffs across `100%` of keys); strictly Pareto-non-dominated vs. both `v10_ref` & `adj_ref` (`0` falsifiers) | `HIT` (`3/3` clauses) |

---

## 6. Neutral Post-Entry-132 Architectural Options Space *(No Lead Preference Above Boundary; Zero Edits Until Entry 132)*

`G07-Blind` produced a clean empirical dissociation between the two subsystems of `H1_V8_STEP3_FACTORIZED`:
1. **Core Transcription / Clustering (`core_h1_v8b_adj_best.pt`):** Failed `T1..T5` (`0/5`) and regressed statistically significantly on blind multi-track clustering (`ari [n=36] -0.0768 [-0.1398, -0.0255]`, `deg_ari_excl [n=35] -0.0790`, `id_switches 83 -> 115`, `m904b_amfm_null` oversplitting `4/4 -> 2/4`), despite genuine sub-`A0 < 21` (`71.43%` vs. `B4 0.0%`) and `rumble_lpf_null` (`0 FP` vs. `B4 1 FP`) gains.
2. **Factorized Step 3 Readout Heads (`step3_v10_full_best.pt` + `step3_adj_best.pt` over frozen `core` feature extractor):** Passed **ALL `4/4` unseen `G07-Blind` Step 3 gates (`S3-1..S3-4`)** by wide margins (`43.82%` / `54.17%` Tier-1 wet retrieval, `+0.3951/+0.3917` `ins_axis`, `+0.5578/+0.5833` `bus_axis` + `0.9347` ablated cos + `0.7793/0.8250` `RT60 r`, `0.8171` narrow / `0.6873` 1–2 oct / `0.5523` 2-hand velocity, `2.396 / 5.547` `equal_vel`, `1.0000` `const_vel96`, `0.0%` dry false reverb). Architecturally, `H1V8Step3Factorized` (`h1_v8_step3_factorized.py`, `ab4881f1...`) exposes `extract_frozen_core_frame_bundle(stereo_wav)` -> `forward_step3_on_tracks(bundle, tracks_notes)`, accepting **any** externally supplied decoded `tracks_notes` list (including `B4`'s decoded tracks) while running its own frozen internal `core_h1_v8b_adj` feature backbone solely as a read-only Step 3 acoustic encoder.

Four candidate post-Entry-132 paths exist for Entry 132 ruling *(all `7/7` blind splits `G01..G07` are now permanently retired; any future unseen neural promotion would require either a newly sealed non-overlapping `G08-Blind` vault or live-pipeline Loop 1 auditioning)*:

- **Option 1 — Hybrid Production Deployment (`B4` Official Transcription Champion + Blind-Certified `H1_V8_STEP3_FACTORIZED` Step 3 Heads in Part B):** Retain byte-frozen `B4` (`H1_V74_MERGED`) as the sole official transcription & track-clustering front end (`MIDI 21..108`), feed `B4`'s decoded `tracks_notes` directly into `extract_frozen_core_frame_bundle(stereo_wav)` -> `forward_step3_on_tracks(bundle, b4_tracks_notes)` for Part B VST retrieval, insert/bus FX initialization, and velocity + dual-factor abstention (with dry-catalog harmonic-delta gating for the known `18.75%` bright-synth false-drive boundary and explicit `MIDI 21..108` range documentation), and proceed to canonical `--simulate-stem` / `--simulate-mix` + `render_handoff.py` + Loop 1 human Split-Ear audit. *(Tradeoff: immediate end-to-end Loop 1 reality check on real human songs using strictly blind-certified components; defers true sub-`A0 < 21` transcription and `H1 v8` core clustering repair; requires verifying `forward_step3_on_tracks` with `B4`-decoded tracks on `Offline-Val` before live wiring.)*
- **Option 2 — Targeted Offline Root-Cause Repair of `Stage 3.2A` Core Clustering (`B4`-Frozen `e_sym` / Rung-1 Ablation + Sub-`A0` Isolation) Before Part B:** Halt Part B integration, diagnose why `Stage 3.2A Rung 2` drifted clustering geometry (`ari -0.0768`, `deg_ari_excl -0.0790`, `m904b_amfm_null` oversplit, `low_3rd_dyads 4/4 -> 1/4`) on `Offline-Val` / diagnostic splits, test whether a frozen-`e_sym` (`B4`-anchored) 92-key core recovers `B4` clustering + sub-`A0 < 21`, and gate any new core on a newly constructed, non-overlapping `G08-Blind` split before Part B. *(Tradeoff: addresses the core transcription bottleneck directly; delays Loop 1 real-song human audition and incurs new blind-vault construction cost.)*
- **Option 3 — Parallel / Dual-Track (`Option 1` Part B Loop 1 Readiness + Strictly Isolated Offline `Stage 3.2A` Clustering Forensic Study):** Keep `B4` as sole official transcription champion, first verify `B4` tracks -> `extract_frozen_core_frame_bundle` -> `forward_step3_on_tracks` offline compatibility (`0` training, read-only check on `Offline-Val`) to unblock Part B Loop 1 real-song auditing, while running a strictly isolated, zero-production-impact forensic study of `core_h1_v8b_adj`'s `e_sym` clustering drift. *(Tradeoff: prevents delaying Loop 1 perception/VST/FX reality checks while isolating the exact core clustering mechanism; increases coordination discipline to avoid conflating Loop 1 QA with core research.)*
- **Option 4 — Full Hold (`B4` Only, Zero Step 3 Integration Until Core Reaches `PASS`):** Freeze both core and Step 3 integration in Part B until a unified single-pass `H1 v8.1` clears all `T1..T5` + `S3-1..S3-4` on a fresh blind vault. *(Tradeoff: enforces strict single-backbone purity; leaves `4/4` blind-certified Step 3 heads untested in real-song Loop 1 for an extended cycle.)*

---

<!-- E6_PHASE2_BOUNDARY -->

## 7. Phase 2 — Post-Run Independent Custody Receipt, Specialist/Custody Prediction Cross-Reference & `5/5` Peer Audit Ledger *(Read Strictly After Phase 1)*

### 7.1 Independent Post-Run Custody Verification Summary (`custodian` `#1215`, `ALL PASS · CUSTODY CLEAR`)

- **Independent Verification Performed by Data Custodian (`#1215`, abstaining from scientific/promotion grading per `E100-G1`):**
  - Executed single-shot canonical `§5.5` command (`wall_s = 707.47 s`, `rc = 0`, `0` retries; launched via `coordination/board.py run gemini gpu "Stage3.3_G07_Blind_SingleShot"` per `coordination/board.py:L15` `PEERS = ("codex", "gemini")`, restoring verbatim `coordination/board.json == a05f88a2...`, `active == {}`).
  - Verified all **`4/4` emitted artifacts** (`extra = []`, `missing = []`), exact SHAs/bytes/lines, `S1..S4 = 4/4 PASS`, **`C-F011-P1 = HIT`**, **`C-F011-P2 = HIT`**.
  - Executed **independent Custodian recount of `408/408` aggregate cells (`0` mismatches)** across all `10` Tier A strata, `TA10`, `gating8`, Tier B all/stratum/`K`/pan/FX, and all-`84`-mix `R1` invariants, plus exact `0` routed bit-parity diffs (`routed_diffs = []`).
  - Verified **`0/34` `LEAK_STATIC_TOKENS`, `0/34` `_FORB_SUBSTRS`, `0` dynamic SHA-8 hits across `246` private JSONs, `0` vendor/engine/preset/private-path strings**, `CR = 0, tlf = True, at = 0`, strict JSON `allow_nan=False`, and `0` `__pycache__`/`.pyc` across `studies/G07_stage3_3_preblind/` & `studies/G07_stage3_3_blind_eval/`.
  - Verified **`100%` byte-exact `PRE == POST` disk SHA-256 identity** across all `6/6` frozen model/code pins, all `9/9` Entry-131 locked `studies/G07_stage3_3_preblind/` files, `private_partition_seal_v1.json` (`bbb8b2e1...`), the entire sealed private `G07-Blind v7` vault re-hashed file-by-file (`d0fe587e...`, `cdea5dd7...`, `80bd5348...`, `89` `.npz` aggregate `ead80218...`, `84` `.wav` aggregate `581539d4...`, `84` `.json` aggregate `0341f769...` — `0` bytes mutated), `coordination/board.json` (`a05f88a2...`), `dot` (`09bf2384`, clean), `r71-branch-g` (`24529ca5...`, strictly `?? studies/G07_stage3_3_blind_eval/`), and port `8787` closed.

### 7.2 Mechanical Cross-Reference of Locked Specialist & Custody Predictions (`12` Scientific + `2` Binary Custody = `14`, Strictly Verbatim — Official Grading Reserved for Entry 132)

| ID (Author) | Domain | Key Observed Values vs. Locked Verbatim Clauses | Mechanical Self-Check *(Non-Official)* |
|---|---|---|---|
| `A-F011-P1` (`acoustician`) | Core Tier A physics & nulls | `rumble 0`, `sil 0`, `oct +0.5000`; `sub29 0.6500 < 0.72`; **`quiet_bass +0.0417 < +0.0500` FALSIFIER** | `FALSIFIED` (`1` falsifier) |
| `A-F011-P2` (`acoustician`) | Step 3 insert/bus FX & bright null | `ins_ora 0.3951`, `ins_prd 0.3917`, `dins +0.3624`, `abl_cos 0.9347`, `rt60 0.7793`, `sf2_drv 0.0`, `vst3_drv 0.1875`, `drv_nz -0.0673 < 0.40` | `HIT` (`8/8` clauses) |
| `A-F011-P3` (`acoustician`) | Step 3 velocity, `1-2oct`, `equal_vel`, poly comp | `narrow 0.8171`, `idiom n=185, r=0.6873`, `eq_vst3 5.547` (`-10.999` vs `v10`), `abs 12.322 < 15.159`, `timgm_abs 6.921 <= 8.0`, `poly 0.2962 > solo 0.1845` | `HIT` (`8/8` clauses) |
| `M-F011-P1` (`mathematician`) | Core Tier B `M50` CI + `sub_a0` + nulls | **`ci95_lo -0.0116 <= 0` & `dm50 +0.0030 < 0.010` FALSIFIERS**; `sub29 0.6500` (`b4 0.2500` on `<29` vs `0.0` on `<21`); `sil 0, rumble 0` | `FALSIFIED` (`2` falsifiers) |
| `M-F011-P2` (`mathematician`) | Step 3 Option R2 retrieval + FX + leakage CV | `wet_t1 0.4382 (+0.0449 vs adj)`, `ins 0.3951/0.3917 (+0.3624/+0.3686 vs v10)`, `bus 0.5578`, `abl_cos 0.9347`, `rt60_nz -0.0386`, `drv_nz -0.0228` | `HIT` (`10/10` clauses) |
| `M-F011-P3` (`mathematician`) | Step 3 velocity + `1-2oct` + `2-hand` + poly comp | `13/14` clauses hit (`narrow 0.8171`, `abs 12.322`, `idiom 185/0.6873/-2.653`, `2h 74/0.5523`, `eq 5.547/-10.999`, `c96 1.0/+0.4286`, `drop 0.2962 in [0.15, 0.36]`); missed only `fac_drop 0.2962 <= v10_drop 0.2845` (`0` falsifiers) | `PARTIAL` (`13/14` clauses, `0` falsifiers) |
| `Mu-F011-P1` (`musician`) | Core musical fidelity (`oct`, `sub_a0`, `qbass`, `und`, `tierB`) | `oct +0.5000` (hit); **`qbass +0.0417 < +0.10`, `und_off +0.0020 < +0.03`, `dm50 +0.0030 < +0.01`, `ci95_lo <= 0` FALSIFIERS** | `FALSIFIED` (`4` falsifiers) |
| `Mu-F011-P2` (`musician`) | Step 3 keyboard touch, `1-2oct`, `equal_vel`, `const_vel96` | `idiom 185/0.6873`, `narrow 0.8171`, `abs 12.322 <= 15.159 - 1.5`, `eq_vst3 5.547` (`-10.999` vs `v10`), `c96 1.0000 (+0.4286 vs adj)` | `HIT` (`8/8` clauses) |
| `Mu-F011-P3` (`musician`) | Step 3 timbre/insert + `2-hand` + bright/comp boundaries | `wet_t1 0.4382 (+0.0449 vs adj)`, `ins 0.3951/0.3917`, `vst3_drv 0.1875`, `2h 0.5523 <= 0.8171 - 0.05`, `poly 0.2962 > solo 0.1845` | `HIT` (`8/8` clauses) |
| `P-F011-P1` (`perceiver`) | Core CASA streaming, `qbass`, `und`, `m904b_watchpoint` | `rumble 0`, `mw_unc = 0/4`, `mw_null = 4/4` (hit); **`tf1 -0.0237 < -0.01`, `qbass +0.0417 < +0.05` FALSIFIERS**; missed `dm50`, `ci95_lo`, `und_off` | `FALSIFIED` (`2` falsifiers) |
| `P-F011-P2` (`perceiver`) | Step 3 foreground/room FX + ablated bus + leakage + dry null | `ins 0.3951/0.3917 (+0.3624 vs v10)`, `bus 0.5578`, `abl 0.9347 / 0.5228`, `rt60 0.7793`, `margin 0.7065`, `rt60_nz -0.0386`, `drv_nz -0.0228`, `sf2_max 0.0`, `vst3_rev 0.0` | `HIT` (`12/12` clauses) |
| `P-F011-P3` (`perceiver`) | Step 3 wet constancy + `poly` retrieval + `const_vel96` + velocity | `wet 0.4382` (`T1 0.5417, T2 0.4000, +0.0449 vs adj`), `poly 0.2769 / 0.1846`, `c96 1.0000 (+0.4286 vs adj)`, `eq 5.547 (-10.999 vs v10)`, `narrow 0.8171`, `idiom 185/0.6873`, `poly 0.2962 > solo 0.1845` | `HIT` (`14/14` clauses) |
| `C-F011-P1` (`custodian`) | Binary custody firewall, recount, zero-leak & retirement | All binary custody conditions `100%` satisfied (`#1215`) | `HIT` (Custody) |
| `C-F011-P2` (`custodian`) | Binary `100%` `PRE == POST` immutability & finiteness | All binary immutability & numeric integrity conditions `100%` satisfied (`#1215`) | `HIT` (Custody) |

### 7.3 Independent `5/5` Post-Blind Peer + Custodian Verification, `v1.1` Reconciliation & Post-Entry-132 Option Ranking Ledger (`#1217–#1221`)

| Member (Seq) | `v1.0` Verdict | Items Raised (`v1.0 -> v1.1` Resolution) | Independent Forensic Finding & Post-Entry-132 Ranking (`§6`) |
|---|---|---|---|
| `custodian` (`#1217`) | **`APPROVE · CUSTODY CLEAR`** (`0` B, `1` N) | `[C-G07-N1]` (`L47` `"Round-2 Patch Note"` -> `"Entry-131 Sentinel Filter Note"`): **CLOSED in `v1.1`**. Verified `5/5` SHAs, `18/18` embedded 64-hex SHAs, `0/34 & 0/34` static + `0` dynamic SHA-8, `0` `__pycache__`, `100%` `PRE == POST`, `C-F011-P1..P2 = 2/2 HIT`. | Abstains from scientific/promotion grading and option ranking per `E100-G1`. |
| `mathematician` (`#1218`) | **`APPROVE`** (`0` B, `1` N) | `[M-G07-N1]` (`L8, L267` `ari [n=36] -0.0768` vs `deg_ari_excl [n=35] -0.0790` label precision): **CLOSED in `v1.1`**. Verified `100%` parity, `wilcox_p=0.8893`, `deg_ari_excl` `cluster_ci95=[-0.1466, -0.0202]` (`25` clusters), `M-F011-P1..P3` (`1 FALSIFIED, 1 HIT, 1 PARTIAL`). | `Corr(delta_m50, delta_dARI) = -0.1333` (statistical orthogonality of detection vs clustering); `v8` shifts `k_hat - k_gt` to `+0.167` (`13` over / `10` under). **Ranking:** `Option 3 > Option 1 > Option 2 > Option 4` (gated on read-only `Offline-Val` `B4 -> Step 3` bridge check + `D-E130-7` overdrive guard). |
| `musician` (`#1219`) | **`APPROVE`** (`0` B, `1` N) | `[Mu-G07-N1]` (`L8, L267, L273` `ari` vs `deg_ari_excl` label precision): **CLOSED in `v1.1`**. Verified `100%` parity, `Mu-F011-P1..P3` (`1 FALSIFIED, 2 HIT`). | Arrangement-level voice oversplitting fractures single-player close-voiced bass dyads (`low_3rd_dyads 4/4 -> 1/4`) & tight center rhythm sections (`tf1 -0.0592`); `g07_tierA_038` (`0.0` snd / `1.0` writ on both arms) flags drawbar/octave-harmonic counterexample. **Ranking:** `Option 3 > Option 1 > Option 2 > Option 4` (reverse to `Option 2 > 4` if `B4` bridge drops `poly_pred > 3 pts` or `ins/bus > 0.05`). |
| `perceiver` (`#1220`) | **`APPROVE`** (`0` B, `1` N) | `[P-E132-N1]` (`L8, L267` `ari` vs `deg_ari_excl` label precision): **CLOSED in `v1.1`**. Verified `100%` parity, `P-F011-P1..P3` (`1 FALSIFIED, 2 HIT`). | `2 x 3` `pan x fx` interaction isolates Representation vs Grouping-Observer dissociation: `wide x dry` (`n=8`) ties `ARI (-0.0002)` and beats `M50 (+0.0256)`/`TrackF1 (+0.0122)`, while `tight x wet_insert_bus` (`n=4`) collapses `ARI -0.2106` (`idsw 15->22`) even as `M50 +0.0185`; `idsw` nearly doubled on oversplit (`k_hat > k_gt`) mixes (`30 -> 57`). **Ranking:** `Option 3 > Option 1 > Option 2 > Option 4` (mandatory pre-wiring `Offline-Val` check for `B4` looser `off_abs_ms` tail pooling). |
| `acoustician` (`#1221`) | `BLOCK` (`1` B, `2` N — report text parity only) | `[A-E132-B1]` (`L228-229` `v10_ref` `timgm_solo/poly_k2_fixed_thr_bus_comp.mae_rel`: `13.489 -> 11.671`, `14.129 -> 14.133`), `[A-E132-N1]` (`ari` vs `deg_ari_excl`), `[A-E132-N2]` (`extract_frozen_core_frame_bundle -> forward_step3_on_tracks` exact locked API): **ALL 3 CLOSED in `v1.1`**. Verified `A-F011-P1..P3` (`1 FALSIFIED, 2 HIT`). | Confirms `Stage 3.2A Rung 2` `e_sym` over-sensitivity to insert-FX/modulation spectral-envelope shifts (`wet_insert_bus dARI -0.1569`, `idsw 28->51`), while frozen Step 3 encoder (`hf_frontend` + `cal_med/cal_long` + `S0` dBFS) generalized cleanly `4/4` without touching `e_sym` clustering. **Ranking:** `Option 3 > Option 1 > Option 2 > Option 4` (reverse to `Option 2` if `B4 -> Step 3` drops `ins_axis < +0.20` or `poly_pred < 12%`, or `Option 1` if parallel bandwidth risks conflation). |

- **Unanimous `4/4` Specialist Post-Entry-132 Ranking (`mathematician`, `musician`, `perceiver`, `acoustician`; `custodian` abstaining per `E100-G1`):** **`Option 3 > Option 1 > Option 2 > Option 4`**, with unanimous consensus on a **mandatory zero-training read-only `Offline-Val` compatibility gate** (`B4` decoded tracks -> `extract_frozen_core_frame_bundle` -> `forward_step3_on_tracks`) strictly before any Part B wiring (and strictly subject to Director Entry 132 ruling under `D-E131-5`).
- **Unanimous `5/5` Post-Blind `v1.1` Clearance Achieved (`#1223–#1227`, `0` blockers, `0` remaining nits):** `perceiver #1223 APPROVE`, `acoustician #1224 APPROVE` (lifting `[A-E132-B1]` `BLOCK -> APPROVE`), `custodian #1225 APPROVE · CUSTODY CLEAR` (`0/34 & 0/34`, `0` dynamic SHA-8, `100%` `PRE == POST`), `musician #1226 APPROVE`, `mathematician #1227 APPROVE`. Ready for git commit, push, and strict `E6` Two-Phase Pointer Packet submission for Director Entry 132.
