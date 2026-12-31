# `G04` Phase 0 Contract · `S3b-v2` Tracker Chassis + `F3-NMF + g(f)` Representation & Orthogonalized Multi-VST Benchmark (`R71-Branch-G`)

- **Status:** `DRAFT — SUBMITTED FOR ENTRY 061 CERTIFICATION (NO blind_v4 BUILD UNTIL RATIFIED!)`
- **Date:** `2026-12-17 UTC`
- **Authority:** `GOAL.md` v1.2.0, `RESEARCH_GOAL.md` v1.2.1, `EVIDENCE_PRESERVATION.md`, `CUSTODIAN_PROTOCOL.md`, Director Entry 060 (`#442`, unanimous `5/5` hermetic `G03` closure `FAIL [keep B2]` & `G03 blind_v3` permanent retirement `0 -> 1`), Custodian Read-Only Unused Patch Inventory (`#444`), and **Standing Autonomous Research Authorization** (`#386` / Entry 054 `#393`, `2026-12-17 11:05:53 UTC`).
- **Official Frozen Champion Baseline (`B2`, `G02` Winner):**
  - `studies/G02_S3_dense_representation/g02_s3b_observer.py` (`132,479 B`, `552908cc91104a32f114c5589dd20e6e2c4f1d2fe6a16c9c34e023c054ef8d16`) — **explicit `WINNER_S3B_CFG` required** (`use_s3b2_lockout=False, f1_variant="D15", max_poly=8`; `DEFAULT_S3B_CFG L193` stays untouched `True`!). *(Newly exposed flaw on `G03 blind_v3`: `8/54` plate-reverb rest FPs on `M2_06` & `R0_01/02`.)*
  - `studies/G02_S3_dense_representation/g02_s3_observer.py` (`117,932 B`, `4fcab7545441a027c4c1fe25bbce364f97dbc33a515700f8aa0ba67b72976fe7`, `C1_v2`)
  - `studies/G02_S2_track_clustering/g02_s2_clusterer.py` (`85,727 B`, `cc7f49fa3fec2413f7a4f7d9441a27dfae39094cc8760acf9e7b87e4704a36e2`, `D15`)
- **Archived Frozen Non-Champion Research Baselines (DO NOT EDIT):**
  - `B1` (`G01` continuity): `studies/G01_S3_unified_tracker/g01_s3_observer.py` (`164,289 B`, `8a042700062e63e61b81de1c33f5fee3c8f14609796986022ca2a3090b27ca7f`)
  - `S1b`: `studies/G02_S1_residual_tracker/g02_s1_observer.py` (`98,512 B`, `c659c0b31f95dfbdd73197608c89e1ce8c74751e3d198c6ed66f1ea29a818ef8`)
  - `G03-S1` (`F3-Kron` frame solver): `studies/G03_F3_representation/g03_s1_observer.py` (`108,266 B`, `2b8cf03afd65beba31a51a29bf2be6030e4616b93d5e68516b10afa5603366e7`; explicit `F3_FRAME_CFG` required!)
  - `G03-S2` wrapper (`F3-Kron` + `S3b` + `D15`, `+0.0164` closed-loop `12/1/3` & `+0.0173` oracle `10/0/6` over `B2`/`C0_B1` on retired `G03 blind_v3`): `studies/G03_F3_representation/g03_s2_observer.py` (`53,698 B`, `cf905d6e3500aee690847aa878335b3ae88919eb60bcf79e2214e5e13e661154`)
- **Zero-Shot, Zero-Bank, CPU-Only Mandate:** `0` real audio enrolled, `0` `general_separator_bank` reads during inference or grading, `CUDA_VISIBLE_DEVICES=""`, `DISABLE_GPU_DSP="1"`, all `6` BLAS/OMP thread vars `"1"`, `PYTHONHASHSEED="0"`, `PYTHONUTF8="1"`, `PYTHONOPTIMIZE` popped (`__debug__ == True`), `python -I -B`.

---

## 1. Why `G04` & Staged Single-Factor Research Plan (Entry 060 `#442` §4)

`G03 blind_v3` closed honestly as **`FAIL (keep B2)`** (`S 4/5`, `G 4/6`), while proving that `F3-Kron` genuinely lifted closed-loop `M50_snd` by **`+0.0164`** (`12/1/3`, `p₁=0.0176`) and delivered the branch's **first blind oracle win over `C0_B1`** (`0.4507` vs `0.4334`, `+0.0173`, `10/0/6`). Entry 060 verified that the three headline blockers were **tracker-layer and interface defects**, not `F3-Kron` collapsing:
1. Pre-existing `S3b` plate-reverb tail/retrigger defect (`8/54` bit-identical `arm2 == arm3 == no_async` on `M2_06` [`−8.0 dB`], `R0_01/02` [`−10.0 dB`]; `g02_s3b_observer.py:573-574` Wallach predicate & `L1735/L1753-1754` `FP5` `-10 dB / 40 ms` slope).
2. **`2.9×` `S3b` density-calibration inversion** (`1.46×` micro `sum(pred)/sum(gt)` on `2trk` [macro `1.578`] vs `0.51×` micro on `4trk` [macro `0.505`], even though `F3` oracle is *highest* on `4trk` `0.4861`!), plus `B2` precision collapse (`+337` preds for `+52` TPs) & `+74.6%` `native_s0` lag (`0.0244 -> 0.0426`).
3. Wrapper `async_*` stripping (`M4_02` `a3 == no_async`, `octave_doubled_0_m12` `82 -> 67` before `F3` recovered `70`) and missing slow-swell hysteresis (`M4_03` pitch `63` `~5.4 Hz` vibrato split into `7` `40–100 ms` slices + `1` `820 ms` tail while `Fr100` jumped `+0.1062`).

### Authorized Sequential Dependency Order (Strictly `1`-Adjustment Anti-Loop Cap Per Substage)
- **Phase 0 (This Contract + Builders — Mandatory Entry 061 Gate BEFORE building `blind_v4`!):**
  - **Phase 0a:** Build & seal fresh disjoint `G04` benchmark (`Tier A-G04`: `56 dev + 56 blind_v4` + `72`-excerpt `dev`-only plate-reverb sweep; `Tier B-G04`: `8 dev + 12 blind_v4`).
  - **Phase 0b:** Run frozen `B1`, `B2` (`C1_v2 + D15`), `B2_no_async`, and `G03-S2` (`F3-Kron + S3b + D15`) on `G04 dev` (`56 TA + 8 TB + 72 reverb sweep`) to lock exact baseline anchors (`0` `blind_v4` queries). *(Cross-suite `dev` shield also retains `G03 dev` `12 TB + 44 TA`, `G02 dev` `6 TB + 36 TA`, `G01 dev` `4 TB` -> **`30` `Tier B dev` mixes total**!)*
- **`G04-S1` (Unanimous `5/5` `#1` — `S3b-v2` Tracker Chassis + `S3b<->F3` Interface; capped `S1a -> S1b`):** Isolated 1-factor rows:
  1. `S1-R1`: Diffuse plate-tail release (log-power decay slope vs `RT60` + `DoP` drop, augmenting `FP5`'s `-10 dB / 40 ms` predicate) + diffuse modal-beat echo veto (augmenting `_wallach_echo_veto_s3b` at `L573–574`).
  2. `S1-R2`: `2.9×` sparse-vs-dense (`2trk` vs `4trk`) density/capture calibration + `native/2trk` precision & lag (`M4_05` percussive bleed check).
  3. `S1-R3`: Slow-swell Schmitt-trigger / `<= 50–60 ms` gap-bridge hysteresis gated on no fresh onset flux peak (`M4_03`, `M7_05`, protected by `M7_06_ctrl_staccato_restrike_no_merge`!).
  4. `S1-R4`: Selective `async_sub_witness` forwarding into `F3-Kron` (`M4_02`, `M7_07`, `octave_doubled_0_m12`, protected by `M7_08_ctrl_single_pluck_no_oct_async`!), plus isolated `dev` check of `M6_06` `52` swap & `octave_doubled_0_p12 = 0/27`.
- **`G04-S2` (`4/5` `#2` — `F3-NMF + Smooth EQ g(f) + Per-Frame Norm` Oracle + Single-Note Gating; capped `S2a -> S2b`):** Survey `AB-Lab/SOUND_REPRESENTATIONS.md` + concrete outside-`§10` alternatives (`H_+^2` complex residual subtraction replacing `504/504` off-cone clipping, heteroscedastic `SE(ILD)`, `48 kHz` inharmonicity `B`, reassigned-TF sub-frame onset clock, articulation-regime conditioning). Target breaking the `~0.45–0.49` oracle ceiling and `ℂ^2` rank-2 `4trk` wall without breaking `M6_07/08` controls.
- **`G04-S3` (Closed-Loop Integration & `F-008` Pre-Blind Lock -> ONE-SHOT `G04 blind_v4`; capped `S3a -> S3b`):** Integrate winning `G04-S2` solver (or `F3-Kron` if `G04-S2` does not beat it) into `G04-S1` `S3b-v2` + `S2b D15`, verify full `30`-mix `dev` shield, certify `F-008`, then execute ONE-SHOT `G04 blind_v4` (`0 -> 1`, permanent retirement, `0` retries).
- **Parked for `G05`:** Post-tracker `+D` (`n_distinct_pitches >= 3` + non-fragmented/timbre guard), `F1` tight-pan `K`-selection (`g3b_13`, `M3_02`), `t_span`-adaptive Stokes covariance.

---

## 2. Governance, Permanently Retired Splits & Pool Budget (`#444`)

1. **Permanently Retired Prior Blind Splits (`0` Access Ever):**
   - `G01` blind: `tier_a_blind/` (`110`) and `external_eval/arrangements/ext_01..06` (`6`).
   - `G02` blind: `tier_a_blind_v2/` (`36`) and `tier_b_blind_v2/` (`8`, `g2b_01..08`). Original seal receipts `bd260e08...`, `ba0ea1ad...` untouched.
   - `G03` blind: `tier_a_blind_v3/` (`44`) and `tier_b_blind_v3/` (`16`, `g3b_01..16`). Original seal receipts `01a19524...`, `242b17c4...` and retirement receipt `2436ed36...` untouched.
2. **Strict Workspace Isolation:** All `G04` artifacts live strictly inside `R71-Branch-G/branch/benchmarks/G04/` and `R71-Branch-G/branch/studies/G04_*/`. Sealed `blind_v4` data lives exclusively in `@custodian`'s private partition (never hardcoded in any observer/builder/evaluator). Zero writes to `AB-Lab/`, `immutable_export/`, `soul-midi-pipeline/`, `agent-sound-search/`, `benchmarks/G01/`, `benchmarks/G02/`, or `benchmarks/G03/`.
3. **Verified Disjoint Bank Pool (`#444` Read-Only Inventory, `0` Overlap With All `6` Prior Splits):**
   - `305` allowed MIDI-backed non-hazardous patches − `133` excluded (`51` `G01/G02` + `82` `G03`) = **`172` raw unused patches** (`155` train, `17` val; `107` true-stereo, `65` dual-mono; `172/172` unique engine::name & MIDI).
   - After `G03`'s exact quality + isolated-stem pitch screen: **`131 / 172` qualified** (`41` rejected: `32` multi-pitch chord, `9` quality/hit/SNR).
   - After `[21, 108]` pitch-in-range guard (written + primary sounding): **`115 / 131`** at `s = 0`; **`107 / 131`** across all `s ∈ [-4..+4]` (`keyscape 25, surge 30, dexed 21, tal 16, trilian 15`; `faithful_0: 67, octave_doubled_0_m12: 14, octave_doubled_0_p12: 3, transposed_m12: 14, transposed_p12: 9, transposed_p24: 0`).
   - **Role bottlenecks (`ok_all_s`):** `bass_groove = 19` (`11 faithful_0, 8 octave_doubled_0_m12`; `8` `rel <= 80 ms`), `keys_comp = 24`, `pad_chords = 33`, `high_chime = 14` (`22` `ok_s0`), `brass_stabs = 7`, `melodic_lead = 5`, `pluck_riff = 5`.
   - **Release/Attack distributions (`n = 131`):**
     - Release quantiles `[0, 10, 25, 50, 75, 90, 100]%` = **`[15.0, 62.5, 135.0, 315.0, 400.0, 400.0, 400.0] ms`**. Only **`14` `ok_all_s`** (`18` qualified) tracks have `rel <= 80 ms` (`~7/side` under `50/50` split).
     - Attack quantiles = **`[0.0, 0.0, 2.5, 5.0, 20.0, 40.0, 135.0] ms`**. **`12`** tracks have `atk > 40 ms` (`8 pad_chords, 2 bass_groove, 1 brass_stabs, 1 keys_comp`; `~6/side`).
4. **Why `G04 Tier B` Is Sized `8 dev + 12 blind_v4` (And Why Release Stratum Uses `<= 250 ms` Alongside Legacy `<= 80 ms`):**
   - Because `G02`/`G03` consumed most crisp-release and bass patches, a `G03`-sized `12 + 16` (`24` bass slots) **cannot fit** inside `19` remaining `bass_groove` `ok_all_s` patches, and `>= 4/8` legacy `rel_med <= 80 ms` mixes per half is **physically impossible** on the remaining bank alone (`~7` `<= 80 ms` tracks/side, median `315.0 ms`, and a `3`-track mix needs `2/3` tracks `<= 80 ms` for `rel_med <= 80 ms`).
   - Sizing `G04 Tier B` at **`8 dev` (`24` tracks, `6` bass) + `12 blind_v4` (`36` tracks, `8` bass) = `60` tracks (`14` bass)** — paired with the existing `22`-mix cross-suite `dev` shield (`30` `Tier B dev` mixes total!) — leaves **`47` `ok_all_s` (`5` bass) + `8` `ok_s0`-only = `55` patches completely untouched**.
   - **Pre-`G05` Pool Expansion Plan (Recorded Here for Transparency):** Before building `G05` (`~1` future cycle away), `bass_groove` (`5` remaining) and `<= 80 ms` crisp patches will be nearly exhausted in the existing `305`-patch subset. `G05` will expand cleanly via (a) generating deterministic paired MIDI + stereo audio from the `313` currently MIDI-less `general_separator_bank` patches, (b) fresh VST3 renders via the local Rust host, or (c) `Slakh2100` multi-track stems — strictly `0` overlap with `G01–G04`.
5. **Disk Budget (`C:` free `84.860 GB` dec, `#444`):** Hard `G04` combined cap **`<= 650 MB`** (`Tier A`: `~125 MB` × 2 = `250 MB`; `tier_a_dev_reverb_sweep`: `~145 MB`; `Tier B`: `~45 MB` dev + `~68 MB` blind = `~113 MB`; total `~508 MB`). Hard `C:` free floor **`>= 10.0 GB`**.

---

## 3. `Tier A-G04` Controlled Ladders (`56 dev + 56 blind_v4` + `72`-Excerpt `dev` Reverb Sweep, `48 kHz <f8` Stereo)

Built by `benchmarks/G04/build_g04_tier_a.py` (`100%` synthetic, `0` bank cost, reuses untouched `build_g02_tier_a.py` [`31678d92...`] + `build_g03_tier_a.py` [`7d86508b...`]; enforces `0` `audio_sha256` overlap against `G02` & `G03` `Tier A` `dev` and blind manifests):
- **`44` inherited `G03` excerpts (`M1:8, M2:6, M3:6, M4:4, M4_DIAG:2, M5:4, R0:6, M6:8`):** Fresh disjoint `G04` RNG seeds (`20260401` dev; custodian private seed for `blind_v4`), tag `f"g04_{split}"`.
- **`12` NEW `M7` probes (`M7_01..12`, gating; `4` `is_control=True`):**
  1. `M7_01_plate_overlap_m10dB_rt18` (`2.8 s`, `RT60=1.8 s`, `-10 dB`, `rest_windows_s=[[1.90, 2.70]]`, `rest_class="mixed_reverb"`)
  2. `M7_02_plate_overlap_m8dB_rt14_altpitch` (`2.8 s`, `RT60=1.4 s`, `-8 dB`, `rest_class="mixed_reverb"`)
  3. `M7_03_plate_overlap_m6dB_rt14` (`2.8 s`, `RT60=1.4 s`, `-6 dB`, `rest_class="mixed_reverb"`)
  4. `M7_04_plate_scale_twin_ref` (`2.6 s`, `R0_01`-like `elec_bass + warm_pad + lead_synth`, `RT60=1.6 s`, `-8 dB`, `rest_class="mixed_reverb"`)
  5. `M7_05_swell_vib_chorale` (`2.4 s`, `saw_brass` fifth + slow-swelling `bowed_strings`, `vib_cents=18, vib_hz=5.4`)
  6. `M7_06_ctrl_staccato_restrike_no_merge` (`2.4 s`, **`is_control=True`**, `stiff_piano` **`6`** repeated notes, `100 ms` hold + `55 ms` MIDI gap [`~20 ms` acoustic silence after `35 ms` `rel_tau=8 ms` tail] with crisp attacks — gap bridge MUST NOT merge!)
  7. `M7_07_strum_colocated_octaves` (`2.2 s`, `sub_bass` `40+sh` + `acoustic_guitar` `47/52/56/59/64+sh` `25 ms` staggered strum, **all strictly co-located at `pan=+0.40` [`P_⊥ = 0`]** so `+12` & `+24` octaves are genuinely co-located and non-redundant with `M4_02`!)
  8. `M7_08_ctrl_single_pluck_no_oct_async` (`2.2 s`, **`is_control=True`**, `25 ms`-staggered `4`-note bright `h2`-dominant `maj7` chord `[47, 51, 54, 58]+sh` at `pan=+0.40` [`h2 - h1 >= 1.5 dB` per isolated note, **ZERO `+12` octave pairs**] — non-redundant with `M6_07`; `async_sub_witness` MUST NOT hallucinate `+12`!)
  9. `M7_09_ctrl_dry_rest_post_rt60` (`3.2 s`, **`is_control=True`**, short dry chord `[0.15, 0.55]` + `1.5 s` plate `-12 dB` [`ir_len=1.725 s`, support ends `2.725 s`], `rest_windows_s=[[1.75, 2.55]]` inside the active decaying IR crossing `1.0 × RT60`, verified `rest_rms ∈ [-105, -45] dBFS`, **`rest_class="dedicated_trap"`** — hard `0/N`!)
  10. `M7_10_ctrl_perc_bleed_sparse` (`2.4 s`, **`is_control=True`**, sparse `elec_bass + mk80_ep` + unpitched kick/snare/hihat — targets `M4_05` over-firing!)
  11. `M7_11_sparse_2trk_exposed` (`3.2 s`, exposed `2`-track `elec_bass + mk80_ep`, `8` GT notes — probes `1.46×` sparse over-prediction!)
  12. `M7_12_dense_4trk_6poly` (`3.2 s`, dense `4`-track `elec_bass + warm_pad + mk80_ep + lead_synth`, `6`-note simultaneous chords — probes `0.51×` dense under-prediction!)
- **Explicit `rest_class` tagging on every `Tier A` record with `rest_windows_s`:**
  - `dedicated_trap` (hard `0/N`): `R0_03_trap_plate_rest` *(in-tail `0.25 s` post-chord, `−6 dB`, `1.4 s` `RT60`)*, `R0_04_trap_hall_rest` *(in-tail `0.25 s` post-chord, `−6 dB`, `2.6 s` `RT60`)*, `M7_09_ctrl_dry_rest_post_rt60` *(active decaying post-`RT60` tail, `−12 dB`, `1.5 s` `RT60`)*.
  - `mixed_reverb` (deduplicating `R0_01/02` scale twins via `max(fp_R0_01, fp_R0_02)`): `M2_05`, `M2_06`, `R0_01` *(twin group `r0_scale`)*, `R0_02` *(twin group `r0_scale`)*, `M7_01..04` (`3 + 8 = 11` total).
- **`tier_a_dev_reverb_sweep/` (`dev`-ONLY, `72` excerpts, `~141 MB`, optional `--build-reverb-sweep`):** `2` templates (`M2_06` base `43+st` [`43..54`, covering `G03`'s failing `50`!] & `R0_01` base `36+st`, distinct IR seeds per template) × `12` semitones `{0..11}` × `3` wet levels `{-12, -8, -5} dB` (`48 kHz <f8` stereo), verified by `verify_physics_g04` (`72` files, peak `[-30, -0.1] dBFS`, RMS `>= -45 dBFS`, `0` dup/overlap, `<= 160 MB`).

---

## 4. `Tier B-G04` Orthogonalized Real Multi-VST Arrangements (`8 dev + 12 blind_v4`, `44.1 kHz` Float32 Stereo)

Built by `benchmarks/G04/build_g04_tier_b.py` (custodian-executed, `--expected-excluded 133`, `0/0/0/0` overlap vs all `6` prior splits, explicit private `--seed` required on `blind_v4` [rejects `None/20260401/20260402`], reuses untouched `build_g02_tier_b.py` [`1dae0745...`], `build_g03_tier_b.py` [`af5f29ba...`], `audit_g02_dev_patch_octaves.py` [`e4ffc12b...`]):
- **Stratified `50/50` Partition (`sha256("G04::<engine>::<name>")`):** Screens the `172` unused patches **independently** (hardcoded `250.0/40.0 ms` constants, zero cross-patch quantiles) once inside `@custodian`'s sandbox, then partitions the `131` qualified patches `50/50` stratified by **`5`-tuple `(role, engine, ok_all_s, rel_bucket, atk_bucket)`** (balancing `role_cnt[(role, ok_all_s)]` first, then `len(b1) <= len(b0)` so odd remainders favor Bucket 1 `blind_v4` and `bass_groove ok_all_s` splits `9/10`!). Asserts strict `b0 ∩ b1 == ∅` across all `4` keys (`patch_id`, `engine::name`, `midi_sha`, `audio_sha`).
- **Archetypes (`4` bass-bearing + `2` non-bass keyboard/chamber):**
  - `Arch 1` (`2trk`, bass + keys/pluck/brass, dry)
  - `Arch 2` (`2trk`, **non-bass** pad + pad/keys/lead/chime, plate `-13 dB` — preferred slow-attack pair slot; `blind_v4` varispeed uses `s = -4` so `atk_eff` is not compressed, paired with `Arch 1` at `s = +4`!)
  - `Arch 3` (`3trk`, bass + pad/keys + lead_or_keys, plate `-15 dB`, `mid_gap` reentry)
  - `Arch 4` (`3trk`, **non-bass** keys + pad/keys + lead_or_keys, **plate `-14.0 dB`, bus comp `True`**, delay, **`tight_pan` `pan=[0, -0.10, +0.10]` on BOTH `s=0` and `s≠0`!** — eliminates `G03`'s `tight_pan × varispeed` confound!)
  - `Arch 5` (`4trk`, bass + pad + keys + lead_or_keys, plate `-14.5 dB`, bus comp)
  - `Arch 6` (`4trk`, bass + keys + lead_or_keys + pad/lead, plate `-16 dB`, bus comp, `a_first_half` mute)
- **Split Layouts (ABBA-Interleaved Selection — Fixes `G03`'s Greedy Exhaustion Bug!):**
  - **`dev` (`8` mixes, `g4d_01..08`, `24` tracks, `6` bass):** `Arch [1, 3, 4, 5]` × `{s=0, s≠0}` with `s = [-4, +2, -2, +4]` (`2` `vs_neg` + `2` `vs_pos`, balanced `short_med_release` `1/1` across `s` sign, `Arch 4` slow-attack gets `s = -2`; `2× 2trk, 4× 3trk, 2× 4trk`, `2` `tight_pan` [`1` nat + `1` vs]).
  - **`blind_v4` (`12` mixes, `g4b_01..12`, `36` tracks, `8` bass):** `Arch [1, 2, 3, 4, 5, 6]` × `{s=0, s≠0}` with `s = [+4, -4, -2, +2, -1, +1]` (`3` `vs_neg` + `3` `vs_pos`, **`4× 2trk, 4× 3trk, 4× 4trk`**, target `2T/2F` `short_med_release` inside each of `2trk/3trk/4trk` via `Arch 4=F / Arch 5=T`, `2` `tight_pan` [`1` nat + `1` vs]).
- **Dual Release Stratum & Hard Orthogonality Constraints (Verified via Deterministic In-Memory Plan Search `seed + attempt * 97` [`attempt ∈ 0..1999`] Using Identical `round(..., 1)` Thresholding BEFORE Writing WAVs!):**
  - Legacy `is_crisp_release = (rel_med <= 80.0)` preserved untouched + continuous `median_release_lag_ms` (post-varispeed `median(lag / r_speed)`).
  - Orthogonal **`is_short_med_release = (rel_med <= 250.0)`** (pool-matched against `#444` quantiles `[15, 62.5, 135, 315, 400] ms`):
    - **Hard `2×2` orthogonality:** `blind_v4`: exact **`3/3/3/3`** (`|n_nat_short - n_vs_short| == 0`); `dev`: exact **`2/2/2/2`**.
    - **Legacy `<= 80 ms` non-collapse:** `|n_nat_crisp - n_vs_crisp| <= 1` (zero `8/0` greedy exhaustion!).
    - **Nonzero `is_crisp_attack` (`<= 40 ms`) variance:** `>= 1` `is_crisp_attack == False` on `dev`; `>= 2` (`>= 1` nat, `>= 1` vs if feasible, else `>= 2` total with `|nat - vs| <= 1`) on `blind_v4`.
    - **Balanced `is_faithful_mix` & `transposed_*`:** `|n_nat_faithful - n_vs_faithful| <= 1` (`>= 2` per half on `blind_v4`, `>= 1` per half on `dev`); `|n_nat_transposed_tracks - n_vs_transposed_tracks| <= 2`.
  - Pairwise onset Jaccard `< 0.65` on both written and sounding pitch; unit-sum `kaiser(6.5)` anti-aliasing for varispeed; `sounding_class` embedded at seal time (`0` bank reads during inference/grading); `g4b_01..12` strict regex.
  - Supports `--dry-run-plan` (prints strictly aggregate counts & winning `attempt`, `0` files written, `0` patch names/slugs) for fast custodian feasibility check.

---

## 5. Pre-Registered `F-008` Gate Architecture & Evaluator Hardening Blueprint (Entry 060 §4)

*(Exact numeric thresholds will be finalized and SHA-locked in `F008_PRE_BLIND_LOCK.md` after `G04-S3` closes on `dev`. `S1–S4` custody, scale-invariance, event-invariance/overlap, and zero oracle-`K` collapse carry over unchanged from `F-007`. Here `incumbent` refers explicitly to official frozen champion **`B2`**; `G03-S2` `F3-Kron` is tracked as the archived non-regression companion; `B1` is the continuity floor.)*
1. **Decoupled Safety Gate (`S5`):**
   - `dedicated_trap` (`R0_03, R0_04, M7_09`): **HARD `0 / N_ded`**.
   - `mixed_reverb` (`M2_05/06, R0_01/02 [deduplicated via max(fp_R0_01, fp_R0_02) so invariance breaks remain visible!], M7_01..04`): **strict reduction when `B2_rest_fp > 0`** (`0` or `<= floor(0.25 * B2_rest_fp)` — closing the loophole since fixing `S3b`'s plate tail is `G04-S1`'s goal!) and `0` when `B2_rest_fp == 0`, plus per-item regression logging, `incumbent_defect` flag, and a **separate non-gating absolute `0 / N_mix` readiness scorecard**.
   - Explicit `M7` & `M6` hard control sub-clauses: `M6_07/08` & `M7_08` **`0` octave hallucinations**, `M7_06` **non-merge** (`n_pred >= 5` of `6` distinct restrikes), `M7_10` percussive-bleed non-regression vs `B2`, `R0_06 clack_ev`, `M3_05 k_hat`, and dynamic density bounds.
2. **Decoupled Generalization Gates (`G1..G6`, `TA8` excludes `M4_DIAG`):**
   - **Incremental `cand vs B2` (incumbent) + `cand >= G03-S2` (non-regression companion):** Primary promotion gate tests whether `cand` beats `B2` (and stays non-regressive vs `G03-S2` `F3-Kron`) across `all_12 M50_snd`, `faithful`, `Off50_snd`, `Fr100_snd`, `TrackF1_snd`, `TA8` (incl. `M7`), and `2trk/3trk/4trk` density balance. *(Note `n=12` binomial power: `10/12 -> p₁=0.0193`, `9/12 -> p₁=0.0730`, `4/4 -> p₁=0.0625`; decisions pair sign tests with effect sizes, LOO stability, and the `30`-mix `dev` shield.)*
   - **Continuity Floor `cand >= B1`:** Separate non-regression/continuity floor (never requiring `cand` to single-handedly overcome an unexpected `B2 < B1` dip by an extra `+0.020` on top of beating `B2`!).
3. **Mandatory Companion Columns:** `cap_own_ora_snd` AND `cap_own_ora_snd_dbl`, `min_run >= 2` (`>= 40 ms` at `20 ms` hop) persistence-filtered oracle, `no_async` `sounding_class`, `vs_neg` vs `vs_pos`, leave-one-out (LOO) min/max & medians, `is_short_med_release` + legacy `is_crisp_release`, `is_crisp_attack`, `tight_pan` (`1` nat + `1` vs), and `2trk / 3trk / 4trk` density ratios (both micro & macro `pred/gt`).
4. **`eval_g04_blind_v4.py` Hardening Checklist:**
   - `_ge_d` / `_gt_d` `round(x - y, 6)` on every gate comparison (zero IEEE-754 1-ULP tie flips).
   - Live single-shot `ret_path.exists()` overwrite refusal.
   - `FORBIDDEN_MAIN` includes all `3` retired blind splits (`G01`, `G02`, `G03` + `blind_eval_s3b`, `blind_eval_g02_v2`, `blind_eval_g03_v3`).
   - **Leak-scan-before-write:** serialize `blind_v4_predictions.json`, `g04_blind_v4_results.json`, and all receipt JSONs to UTF-8 strings in memory and run `_zero_leak_scan` **BEFORE** calling `.write_text(...)`.
   - Live control-ID presence assertions for all `18` `is_control=True` items (`M1_08, M2_04, M3_02, M3_05, M5_01, M5_02, M6_07, M6_08, M7_06, M7_08, M7_09, M7_10, R0_01, R0_02, R0_03, R0_04, R0_05, R0_06`).
   - `items_ok` (`56/12/expected_gt/expected_faith`) included inside `verified` boolean.
   - Mandatory `--expected-lock-sha` (fail if empty in live mode!).
   - `res_q.get(timeout=...)` + worker `exitcode` crash guard (no indefinite hang if a worker crashes).
