# `G02` Phase 0 Contract · Multi-Track Residual Tracking, Persistent Polyphonic Identity & Broad New-Instrument Generalization (`R71-Branch-G`)

- **Status:** `AMENDED WITH ALL ENTRY 040 (#263–#268) BINDING GUARDRAILS (CONDITIONAL GO — PHASE 0 BUILD AUTHORIZED)`
- **Date:** `2026-12-16 22:25 UTC`
- **Authority:** `GOAL.md` v1.2.0, `RESEARCH_GOAL.md` v1.2.1, `EVIDENCE_PRESERVATION.md`, `CUSTODIAN_PROTOCOL.md`, Director Entry 039 (`#260` — Hermetic Closure of `G01` & Unanimous `6/6` `G02` Priority Ranking `#257–#261`), and User Authorization (`cont.` + explicit new-instrument readiness objective).
- **Archived Frozen Baseline (`B1`):** `studies/G01_S3_unified_tracker/g01_s3_observer.py` — SHA-256 **`8a042700062e63e61b81de1c33f5fee3c8f14609796986022ca2a3090b27ca7f`** (`0` real audio enrolled, `20/20` `--selftest` PASS).
- **Single Active Research Question (`G02-S1`, Unanimous Rank #1 in Entry 039 `#257–#261`):**
  > *Holding our frozen zero-shot `88`-key electromechanical frame basis (`S3a` inside `B1 8a042700...`) strictly fixed (`0` real audio enrolled!), does replacing mix-averaged scalar onset/offset gating (`sf_tot / cd_glob / P_fast`) with **6-channel Bloch active-bed-subtracted residual innovation** $\Delta V^+(t, c, b) = [V_{\mathrm{obs}}(t, c, b) - \hat{V}_{\mathrm{active}}(t, c, b)]_+$ and **joint multi-frame note activity trajectory / causal ON-OFF decoding** $H_k(t)$ eliminate 3-track continuous-mix tracker starvation (`F2`, `ext_05`-class) AND overlapping-mix release collapse (`F4`, `Tier B Off50 = 0.081`) without breaking `0%` Plate/Hall rest safety, `0.5×/2.0×` scale invariance, or sync control safety?*
- **Subsequent Staged `G02` Dependency Order (Strictly 1-Factor Per Stage — Parked Until `G02-S1` Closes):**
  - **`G02-S2` (`F1`):** Song-level persistent polyphonic instrument clustering over `(Bloch-6 spatial vector, spectral timbre, register)` with BIC/MDL track-count selection (curing `14–26 -> 2–4` DAW track fragmentation on `G02-S1` events).
  - **`G02-S3` (`F3`):** Dense-mix / nonlinear / broad-instrument frame representation (`per-source EQ g_m(b)`, intra-song timbre adaptation, `max_poly > 8`, dense/compressed mixes).

---

## 1. Non-Negotiable Governance, Custody, Zero-Recycling & Disk-Budget Guardrails

1. **Permanent Retirement of Spent `G01` Blind Splits:** `custodian_private/G01/tier_a_blind/` (`110` excerpts) and `external_eval/arrangements/ext_01..ext_06` (`6` mixes) had `blind_queries_opened = 1` in Entry 039 and are **PERMANENTLY RETIRED** — NEVER re-run, tuned against, or re-claimed as blind in `G02`!
2. **Strict Workspace Isolation:** All `G02` builders, public `dev` audio/manifests, and baseline receipts live strictly under `R71-Branch-G/branch/benchmarks/G02/` and `R71-Branch-G/branch/studies/G02_*/`. All `G02` sealed blind data and grading scripts live EXCLUSIVELY under `R71-Branch-G/branch/custodian_private/G02/`. **ZERO writes to `AB-Lab/`, `R71-Branch-G/immutable_export/`, `soul-midi-pipeline/`, `agent-sound-search/`, or `benchmarks/G01/`.**
3. **Zero Pipeline/Separator Coupling & Zero Real-Audio Enrollment:** `G02` remains **100% zero-shot (`0` real audio enrolled)**, CPU-only (`CUDA_VISIBLE_DEVICES=''`, all 6 BLAS/OMP thread vars `'1'`, `python -I -B`), with zero calls to `render_handoff.py`, `run_song_pipeline.py`, or any neural stem separator.
4. **Hard Path-Block Enforcement (`sys.addaudithook`):** Every `G02` observer and `dev` harness blocks read/stat/listdir access to `custodian_private/`, `agent-sound-search/gt_benchmark/external_eval/`, AND **`general_separator_bank`** (`0` reads during inference/calibration!).
5. **100% Zero-Overlap Multi-VST Partitioning (No Patch, Audio, MIDI, or Seed Leakage — Entry 040 `#264–#267` Amended):**
   - Read-only bank audit (`#264–#267`) verified that **`309 / 590`** `split == 'train'` patches have unique `.mid` files across **5 real commercial VST engines** (`keyscape [80]`, `surge [74]`, `dexed [57]`, `tal [51]`, `trilian [47]`; `sfz VSCO2-CE` has `0/18` `.mid` files and is **excluded** from `Tier B-G02`). Zero overlap vs `val`, `gt_01..12` (`25` tracks), and retired `ext_01..06` (`12` tracks): `id=0, exact_name=0, midi_sha=0`.
   - Exclude hazardous preset categories (`tal_arp, mpe, atmospheres, splits, chords, sfx, fx, percussion, noise, seq, arp`) before partitioning.
   - Partition deterministically via **`(engine, role)`-stratified split sorted by `sha256(f"{engine}::{name.lower().strip()}")`** (even index -> **Bucket `0` `G02_dev`**, odd index -> **Bucket `1` `G02_blind_v2`**, `@custodian`-only!), guaranteeing **exact `50/50 ± 1` cell balance** AND **`0` ID, `0` exact-name, `0` MIDI-SHA overlap**! (Group identical `engine::name` pairs strictly together.)
   - `@custodian` verifies **`PATCH_ID_OVERLAP == 0`, `EXACT_NAME_OVERLAP == 0`, `AUDIO_SHA256_OVERLAP == 0`, `MIDI_SHA256_OVERLAP == 0`** across `{G01 Tier B dev (gt_01..12), retired G01 blind (ext_01..06), G02 Tier B dev, G02 Tier B blind_v2}`!
   - *Explicit Bank Caveat (`#265` #3):* All `general_separator_bank` clips share `bpm = 112.0, key = C minor` (rotated across 4 starting roots `C / F / Bb / Ab`), and `57/57` `dexed` clips are dual-mono (`is_true_stereo == False`, receiving explicit stereo panning). `Tier A-G02` `M1..M5` vary keys and tempos across excerpts to prevent key/tempo memorization.
6. **Strict Disk-Budget Guard (`<= 245 MB` Hard Target, `< 300 MB` Entry 039 Cap, `C:` Free `>= 4.0 GB` Hard Custodian Floor):**
   - Total `G02` `dev + blind_v2` footprint remains strictly capped at **`<= 245 MB`** (`< 300 MB` Entry 039 cap; actual `dev = 109.6 MB`, `blind_v2 ~ 121 MB`, total `~231 MB`). Host `C:` free fluctuated externally to `5.444 GB` (`#270`, entire `R71-Branch-G/branch/` is only `607 MB`), so `--verify-physics` enforces the standing **`>= 4.0 GB` hard custodian floor** (keeping `~5.32 GB` free post-seal, `> 1.3 GB` above `4.0 GB`).
   - Planned total `G02` footprint across **BOTH `dev` AND `blind_v2`**:
     - `Tier A-G02 dev`: `36` excerpts (`~92 s` total at `48 kHz` `<f8` stereo = `768 KB/s`) -> **`~71 MB`**
     - `Tier A-G02 blind_v2` (`custodian_private/G02/`): `36` private-seed excerpts (`~92 s`) -> **`~71 MB`**
     - `Tier B-G02 dev`: `6` `16.0 s` native `44,100 Hz` 32-bit IEEE `float32` stereo WAV mixes (`5.64 MB` each) -> **`~34 MB`**
     - `Tier B-G02 blind_v2` (`custodian_private/G02/`): `8` `16.0 s` native `44,100 Hz` 32-bit IEEE `float32` stereo WAV mixes -> **`~45 MB`**
     - **GRAND TOTAL (`dev + blind_v2`) = `~221 MB` (`<= 245 MB`, `< 300 MB` cap; `C:` free stays `~5.94 GB` dec / `~5.53 GiB`!).**

---

## 2. `Tier A-G02` Controlled Multi-Track & New-Instrument Ladders (`36` `dev` + `36` Private-Seed `blind_v2`, Native `48 kHz` `<f8` Stereo)

Built by deterministic `benchmarks/G02/build_g02_tier_a.py` (`--split dev` public; `--split blind_v2 --private-seed <SECRET>` invoked EXCLUSIVELY by `@custodian` inside `custodian_private/G02/tier_a_blind_v2/`). Strict cross-bank opposite-take separation on all `AB-Lab`-derived excerpts.

1. **`M1` — `F2` 3-Track Continuous-Mix Overlap Stress (`8` excerpts, `4.0 s` each, `~24.6 MB`):**
   - `2` loud continuous sustaining beds (bass + mid pad/chords spanning `0.05..3.85 s`, keeping continuous energy with zero global silence valleys!) + `3rd` entering melody/arp (`4–8` notes) tested across:
     - `M1_01..02`: Distinct stereo azimuths (`L=-0.7, C=0.0, R=+0.7`, testing 6-channel Bloch binaural unmasking at `-6 dB` & `-12 dB` SIR!).
     - `M1_03..04`: Co-located center/same-register overlap (`-6 dB` & `-12 dB` SIR, testing spectral-residual innovation without spatial separation!).
     - `M1_05..06`: Real-recording `AB-Lab` cross-bank 3-voice sustained bass+mid bed + entering upper notes (`Clav` & `MK-80`, `-6 / -12 dB`).
     - `M1_07`: `4`-track dense continuous overlap (`bass + pad + comp + arp`, `10–14` GT notes).
     - **`M1_08_ctrl_2trk_mod_bed_only` (`is_control = True`, Entry 040 `#263` #2):** `2` loud continuous modulating/chorused beds, **`0` entering melody notes** — falsifies phantom 3rd-track hallucinations from residual `ΔV^+`!
2. **`M2` — `F4` Overlapping-Mix Offset / Release Stress (`6` excerpts, `2.6 s` each, `~12.0 MB`):**
   - `M2_01`: Short notes (`200 ms`, `400 ms`) releasing cleanly while a louder sustaining chord continues across overlapping harmonics (`same register`).
   - `M2_02`: Simultaneous chord re-voicing / voice handover (`C3-E3-G3 -> C3-F3-A3` where `E3, G3` release at the exact instant `F3, A3` strike, `#266` #3!).
   - `M2_03`: Staggered multi-voice releases (`4` simultaneous notes releasing one by one at `0.7, 1.1, 1.5, 1.9 s`).
   - **`M2_04_ctrl_hold_under_release` (`is_control = True`, Entry 040 `#263` #2):** Loud overlapping note releases while a quieter note stays held continuously -> zero premature chop!
   - `M2_05..06`: Overlapping releases inside Plate (`1.4 s`, `-10 dB`) reverb — testing release detection without triggering reverb rest FPs!
3. **`M3` — `F1` Multi-Bar Polyphonic Persistent Streaming Stress (`6` excerpts, `4.2 s` each, `~19.4 MB`):**
   - `M3_01`: `2` distinct instruments (`left-pan` polyphonic `3`-note chord comp with a **`>= 1.8 s` rest gap** + `>= 1`-octave intra-instrument leap [`#266` #3] + `right-pan` melodic lead/arp) -> target `2` persistent tracks!
   - **`M3_02_ctrl_center_pan_timbre` (Entry 040 `#263` #2):** **Center-panned (`L == R`) `2`-instrument contrast** (distinct timbre `a_k` & register only — proves `G02-S2` doesn't cheat via L/R pan!).
   - `M3_03..04`: `3` distinct instruments (`center` bass + `left` polyphonic keys + `right` brass/lead with `>= 1.8 s` rests & octave leaps) -> target `3` persistent tracks.
   - `M3_05`: Linked `2`-instrument single-gesture stack (`Clav + Pad` co-articulated chords -> MUST remain **`1` track**, zero over-split!).
   - `M3_06`: Two independent voices crossing through a **sustained unison** AND a **non-unison octave** (`8–12` GT notes -> **`2` tracks**).
4. **`M4` — `F3` Controlled Parametric/DSP Dense & New-Instrument Probes (`6` excerpts, `2.0 s` each, `~9.2 MB` — Authoritative Unseen-Instrument Gate Is `Tier B-G02`!):**
   - **Gating Controlled Parametric/DSP Physics Probes (`4` excerpts, varied key/tempo):**
     - `M4_01`: Dense `10` notes/s `3`-track bus-compressed (`6 dB` GR) polyphonic passage.
     - `M4_02`: Parametric **acoustic plucked guitar 6-string strum** (`25 ms` stagger + pick transient) + bass.
     - `M4_03`: Parametric **orchestral brass + bowed string ensemble** (`4`-voice chorale, slow attack + micro-vibrato).
     - `M4_04`: Parametric **FM metallic bell/marimba + detuned supersaw pad** (`2`-track contrast).
   - **Non-Gating Diagnostic-Only New-Instrument Boundary Probes (`2` excerpts, explicitly reported separately from pitched `G02` gates!):**
     - `M4_05_diag_perc_bleed`: Pitched bass+keys playing alongside **unpitched kick + snare + hi-hat transient hits** (quantifies drum-transient FP vulnerability!).
     - `M4_06_diag_glide_vibrato`: Continuous **portamento pitch glide + wide `±75 ct` vocal-style vibrato** melody over pad (quantifies 12-TET grid boundary!).
5. **`M5` — Slapback-Echo vs Same-Pitch Restrike Boundary (`4` excerpts, `2.2 s` each, `~6.8 MB`):**
   - `M5_01`: Single-voice **mono/center LPF `180 ms` slapback** (`-7 dB` wet) trap (`ev = 1/1`, `0` phantom echoes!).
   - **`M5_02` (`#268` #3 Wallach Precedence-Effect Trap):** Single-voice **ping-pong opposite-pan (`L -> R`) `375 ms` `-6 dB` stereo slapback** trap (`ev = 1/1`, `0` phantom echoes!).
   - `M5_03..04`: Genuine `250 ms` & `500 ms` same-pitch dry/lightly-wet restrikes with **fresh independent-phase `h=4..10` re-excitation** (`ff->ff` & `ff->mf`, `#264` #5 — never a scaled copy of strike 1! Target `3/3`!).
6. **`R0` — Compact Fresh-Seed Regression Shield (`6` excerpts, `2.0–2.5 s` each, `~10.0 MB`):**
   - **`R0_01 / R0_02` (Entry 040 `#263` #4):** **Multi-onset `3`-track overlap + Plate reverb rest** `0.5× / 2.0×` gain-scale invariance pair (assert `S3a` `0.000e+00` & `G02` exact identical events!).
   - `R0_03`: Hard post-chord silence rest under `1.4 s` Plate (`rest_fp == 0`).
   - `R0_04`: Hard post-chord silence rest under `2.6 s` Hall (`rest_fp == 0`).
   - `R0_05`: Saturated fifth `T-A6-2` (`5%` tube IMD `f_2 - f_1` trap — `0` phantom bass!).
   - **`R0_06` (Entry 040 `#263` #4 & `#264` #5):** Non-overlapping damper-clack (`[0.10..0.85 s]`, `>= 6 dB` clack + post-release collapse) and `5 Hz` tremolo (`[1.15..2.35 s]`) with separate per-window scoring (`0` false splits/re-onsets!).

*Total `Tier A-G02` (`M1 = 2.8 s`, `M2 = 2.6 s`, `M3 = 4.2 s`, `M4 = 2.0 s`, `M5 = 2.2 s`, `R0 = 2.2 s`): `36` excerpts, `~97 s` -> `~74 MB` per split (`~148 MB` combined `dev + blind_v2`).*

---

## 3. `Tier B-G02` Real Multi-VST Arrangements (`6` `dev` + `8` Sealed `blind_v2`, Native `44.1 kHz` 32-bit Float Stereo WAV, `16.0 s` Each = `2` Seamless `8 s` Musical Sections!)

Built by `benchmarks/G02/build_g02_tier_b.py` directly from read-only `general_separator_bank` (`split == 'train'`, `5` MIDI-backed engines `keyscape, surge, dexed, tal, trilian`; stratified `(engine, role)` `sha256(f"{engine}::{name.lower().strip()}")` Bucket `0` for `dev`, Bucket `1` exclusively for `@custodian`'s `blind_v2` — ZERO overlap with `gt_01..12` or retired `ext_01..06`!):
- **Hard Complete-GT Integrity Gate (Entry 040 `#263–#268` Amended):** Every candidate clip (`phrase_a` & `phrase_b`) is verified BEFORE selection to have:
  1. Valid existing `.mid` resolved via normalized `re.sub(r'[^a-z0-9]+', '_', s.lower())` (or exact `midis/{id}.mid`), with **`>= 4` notes** in `phrase_a` (`onset_s < 8.0`, `offset_s <= 8.0`) AND **`>= 4` notes** in `phrase_b` (**float-epsilon safe `#268` #1:** `onset_s >= 8.95`, `t_on_b = max(0.0, onset_s - 9.0)`, drop `onset_s >= 16.95`, clamp `offset_s <= 8.0`!).
  2. **Splice-Click Guard (`#264` #3):** Apply `20 ms` cosine fade-out on `phrase_a` `[7.98, 8.00 s]` before concatenating `phrase_b` at `t = 8.000 s`; assert zero anomalous click transient at `t = 8.0 s`.
  3. **Dual-Phrase Acoustic-MIDI Energy Alignment:** `>= 90%` of GT note onsets carry active stem RMS `>= -42 dBFS` (or `>= peak_rms_db - 28 dB`) inside `[t_on, t_on + 0.15 s]` (`0.35 s` for `pad_chords`) on **BOTH** `phrase_a` and `phrase_b` separately!
  4. **Isolated-Stem Harmonic-Comb Pitch-Purity Gate (`#264` #2, `#265` #3):** Reject 1-finger chord, arpeggiator, transposed, or unpitched presets (`median h=1..4 comb SNR >= +8 dB` on GT MIDI pitches vs off-pitch local median floor inside `[t_on+0.03, min(t_on+0.25, t_off)]`).
  5. **Attack/Release-Lag Observability Gate (`#263` #1, `#268` #2):** Measure & log `(median_attack_lag_ms, median_release_lag_ms)` per stem in `arrangement_meta.json`; enforce `median_attack_lag_ms <= 40 ms` on `>= 4/6` `dev` and `>= 6/8` `blind_v2` arrangements, and `median_release_lag_ms <= 80 ms` on `>= 3/6` `dev` and `>= 4/8` `blind_v2` arrangements (so `Off50` is acoustically observable!).
  6. **Harmonic Root-Progression Matching & Independence (`#263` #1, `#266` #1):** Pair `bass/pad/keys/brass` tracks by **matching starting chord root (`C / F / Bb / Ab`)** so mixes are genuinely musical (no bitonal clashes!), and assert **pairwise MIDI note-onset Jaccard overlap `< 0.65`** across independent tracks!
  7. True stereo (`is_true_stereo == True`) OR explicit controlled stereo panning (mandatory for dual-mono stems incl. `dexed`) documented in `arrangement_meta.json`.
- **Arrangement Archetypes (`6` `dev`: `g2d_01..g2d_06` [`~34 MB`]; `8` `blind_v2`: `g2b_01..g2b_08` [`~45 MB`], `5` Real VST Engines):**
  1. `2`-track clean multi-engine baseline (`Keyscape` keys + `Trilian` bass; distinct pan, crisp release).
  2. `2`-track same-family pad + plucked/arpeggio collision (`Surge` / `TAL` + shared plate send).
  3. `3`-track continuous pad + bass + entering lead/arp (`F2` starvation stress: `Surge` pad + `Trilian` bass + `Keyscape`/`Dexed` lead, with deliberate `2–4 s` drop-outs/re-entries for `F1` persistent track recovery!).
  4. `3`-track acoustic/electro-acoustic showcase (`Keyscape` acoustic piano/EP + `Trilian` upright/fingered bass + `Surge`/`Dexed` brass or strings/keys — crisp attack & release!).
  5. `3`-track dense polyphonic + `Dexed` FM chime/bell + `4:1` nonlinear bus compression (`F3` stress!).
  6. `4`-track full-band commercial-style arrangement (bass + pad + keys/comp + melodic lead/pluck, shared plate send + bus comp + master limiter, `F1+F2+F3+F4` combined stress!).
  - *(Plus `2` extra unseen `blind_v2` arrangements `g2b_07..g2b_08`: `3`-track rhythmic stereo delay + overlapping releases, and `4`-track `Keyscape + Trilian + Dexed + TAL` showcase!)*

**Total Disk Budget Verification:**
- `Tier A-G02 dev`: `~82 MB`
- `Tier A-G02 blind_v2`: `~82 MB`
- `Tier B-G02 dev` (`6 × 5.64 MB`): `~34 MB`
- `Tier B-G02 blind_v2` (`8 × 5.64 MB`): `~45 MB`
- **GRAND TOTAL (`dev + blind_v2`) = `~243 MB` (`< 300 MB` Entry 039 cap; `C:` free stays `>= 6.7 GB` >> `5.5 GB` guard!)**

---

## 4. Mandatory `--verify-physics` & Phase 0b Baseline (`B1 = 8a042700...`) Gate

1. `build_g02_tier_a.py --split dev --verify-physics` AND `build_g02_tier_b.py --split dev --verify-physics` MUST exit `0` with `ALL_PASS = True` (verifying sample rates, `0` NaN/Inf, exact cross-bank separation, acoustic-MIDI energy alignment on `100%` of `Tier B` stems, measured `SIR_dB`, Schroeder `RT60`, `T-A6-2` IMD peak, `0` overlap with `G01` `gt_01..12`, and disk `< 130 MB` for `dev`).
2. `@custodian` runs the exact same builders with private seeds into `custodian_private/G02/{tier_a_blind_v2, tier_b_blind_v2}/`, asserts `0` patch/audio/MIDI overlap against `{G01 dev, retired G01 blind, G02 dev}`, seals SHA-256 receipts (`benchmarks/G02/tier_a_g02_blind_seal_receipt.json` & `tier_b_g02_blind_seal_receipt.json`), and confirms `blind_v2_queries_opened == 0` and `C:` free `>= 5.5 GB`.
3. **Phase 0b Empirical `B1` Baseline on `G02 dev` (`0` Blind Queries):** `@custodian` evaluates frozen `G01` Champion `B1` (`8a042700...`, zero edits!) on `Tier A-G02 dev (36)` + `Tier B-G02 dev (6)` to lock the exact quantitative `B1` collapse numbers on `M1..M5, R0` and `g2d_01..g2d_06` BEFORE writing a single line of `G02-S1` solver code!

---

## 5. Pre-Registered `G02-S1` Success & Stopping Criteria (Verified on `G02 dev` + `G01 dev` Regression Shield Before Any `G02` Blind Lock)

- **Primary `G02-S1` Targets (`F2 + F4`, holding `S3a` `8a042700...` fixed, `0` real audio enrolled):**
  1. `M1` (`F2` 3-track continuous overlap): Lift blind `M50` **`>= +0.20` over `B1`** AND reach `>= 0.75` (`n_pred / n_gt ∈ [0.80, 1.20]`).
  2. `M2` (`F4` overlapping-mix offsets): Lift blind `Off50` **`>= +0.25` over `B1`** AND reach `>= 0.55`.
  3. `Tier B-G02 dev` (`6` real multi-VST mixes): Lift mean blind `M50` **`>= +0.10` over `B1`**, lift **tracker-capture ratio `M50_blind / F1_S3a_Oracle`** (`#265` #4, separating `F2` from `F3`!), AND lift mean `Off50` **`>= +0.15` over `B1`** (and on crisp-release `<= 80 ms` subset).
  4. `M5` (slapback vs restrike): `0` phantom echoes on `M5_01/02` (`1.000`, incl. ping-pong opposite-pan!) AND `>= 0.80` on `M5_03/04` restrikes.
  5. **Hard Safety & `G01 dev` Non-Regression Falsifier (`R0` + `G01 dev`, Entry 040 `#263` #5):** `0/18` (`0.0%`) Plate & Hall rest FPs, `M1_08_ctrl` `0` phantom 3rd-track notes, `M2_04_ctrl` `0` premature chops, bit-exact `0.000e+00` (`S3a`) & exact identical events (`G02-S1`) on `R0_01/02` `0.5× / 2.0×`, `0` relapse on `T-A6-2`, `R0_06` clack & tremolo, `S3a` frozen bit-exact (`0.000e+00`), `G01` Complete-GT `Tier B dev` `M50 >= 0.4131` (lifting `gt_02 [0.284]` / `gt_11 [0.234]` & `Off50`), `G01 A5 Cont >= 0.95` (`0/18` rests), `G01 A4 >= 0.72`, and `G01 A3` lifting toward `>= 0.70`.
- **Hard Anti-Loop Cap:** Maximum `1` diagnostic adjustment (`G02-S1 -> G02-S1b`) before `G02-S1` adjudication; NEVER open `G02 blind_v2` until `G02` `dev` gates clear and Director certifies `F-006` SHA-lock!
