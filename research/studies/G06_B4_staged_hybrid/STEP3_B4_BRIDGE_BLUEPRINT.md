# Step 3 Architectural & Interface Blueprint — Bridging Certified Champion `B4` to BYO-VST Indexing, Multi-VST Layering, Velocity/Expression & Closed-Loop Analysis-by-Synthesis

- **Status:** `v1.1 — Option 3 (Staged Hybrid) Track B Deliverable (Weight-Agnostic Contract on Frozen B4 Backbone; Reconciled Pre-Entry-126)`
- **Scope & Isolation:** Design & interface specification ONLY inside `R71-Branch-G/branch/studies/G06_B4_staged_hybrid/` (`0` edits to byte-frozen `B4` `41ab21a3... / a7dfc73d... / eb40b75e...`, `0` edits to `agent-sound-search/` or `stem-desk-host/`, `0` touches to `6/6` permanently retired blinds `G01–G06`, private custodian directories, `AB-Lab/`, or `immutable_export/`).
- **Authority:** `GOAL.md` v1.2.0, `RESEARCH_GOAL.md` v1.2.1, `DAW_DELIVERY.md`, `EVIDENCE_PRESERVATION.md`, `DIRECTOR_LOG.md` Entry 125 (`D-E125-1..D-E125-6`), `RESEARCH_SNAPSHOT.md` (`L145–L157` Pinned Full-System Roadmap), and explicit user authorization (`Option 3 — Staged Hybrid`, `2026-12-21`).

---

## 1. Strategic Objective & Weight-Agnostic Design Principle

The end-to-end commercial objective is **`Stereo Master -> Independently Editable Multi-Track MIDI + Matched/Layered/Shaped User VSTs + Measured Studio FX -> Faithfully Playable DAW Session`**.

Now that **`B4` (`H1_V74_MERGED`)** is officially blind-certified on `G06 blind_v6` (`0.4224 M50_snd` vs `B3 0.1880`, `+0.2343`, `p = 2.22e-11`, `35/0/1`, breaking all `4/4` parametric frame oracles blind), the downstream production stack in `agent-sound-search/` and `stem-desk-host/` still operates under a **legacy pre-separated stem assumption**:
- `patch_embedding_index.py` (`50`-D hand-crafted multi-phase vector across `32,900+` probes) assumes an isolated `ref_dry` / `ref_wet` stem from Demucs/RoFormer and hardcodes `7` legacy engine adapters (`CANONICAL_ENGINES` in `patch_embedding_index.py:L131`).
- `perceptual_timbre_pro.py` (`solve_arbitrary_n_multilayer_stack`, `1..6` complementary layers with `full / sub_body / upper_attack` roles and MERT/MFCC/CQT84/Bark non-regression guards) scores candidate stacks against an isolated mono reference stem.
- `closed_loop_stem_solver.py` optimizes post-FX knobs (`post_lpf`, `multiband_dyn_eq`, `swell_pedal_follow`) on an isolated stem — it does **not** feed rendered VST audio back into stereo-mix transcription to expose masked notes.
- `inverse_synth` (`104`-D -> `14` continuous synth knobs) & `dynamic_instrument_pro.py` (`extract_single_cycle_wavetable`, `ddsp_harmonic_noise_resynthesize`, `extract_auto_multisample_sfz`) operate on isolated stems.

**Core Coupling Guard (Why This Blueprint Is Strictly Weight-Agnostic):** Every interface below consumes a clean **`TrackSceneBundle v1`** contract (notes + per-note harmonic/stereo/timbre/velocity/f0 trajectories + unexplained stereo residual). Nothing in the BYO-VST indexer, multi-VST residual stacker, velocity identifiability layer, or closed-loop subtraction harness depends on `B4`'s internal PyTorch layer shapes — so **100% of this Step 3 infrastructure survives unchanged** when `B4` later upgrades to `H1 v8`!

---

## 2. Canonical `B4 -> Step 3` Interface Contract (`TrackSceneBundle v1`)

Every transcription backend (`B4`, any future calibrated `B4` decoder, or `H1 v8`) emits a single lossless, reversible structure preserving full original stereo evidence (`EVIDENCE_PRESERVATION.md`):

```json
{
  "schema": "track_scene_bundle_v1",
  "audio_ref": {
    "path": "<unaltered_stereo_master.wav>",
    "sr": 44100,
    "rms_full": 0.142,
    "duration_s": 192.4,
    "global_tuning_cents": 0.0,
    "pitch_grid_midi": [17, 108]
  },
  "backend": {
    "name": "B4_H1_V74_MERGED",
    "model_sha256": "41ab21a3...",
    "decoder_sha256": "a7dfc73d...",
    "weights_sha256": "eb40b75e..."
  },
  "tracks": [
    {
      "track_id": 1,
      "instrument_group_id": "grp_keys_1",
      "hand_split_hint": null,
      "chunk_links": [[0.0, 12.0], [10.0, 22.0]],
      "n_notes": 48,
      "pitch_range_midi": [36, 64],
      "polyphony_p90": 3.0,
      "stereo_pan_est": -0.42,
      "stereo_width_sm": 0.28,
      "e_sym_16": ["... 16-D L2-unit pan-invariant timbre centroid ..."],
      "e_sym_by_register": {"low": null, "mid": null, "high": null},
      "e_anti_12": ["... 12-D stereo spatial centroid ..."],
      "e_timbre_dry_64": null,
      "e_fx_insert_16": null,
      "e_fx_bus_16": null,
      "amp_harm_profile_9": ["... track-median normalized H0.5, H1..H8 ratios ..."],
      "sustain_release_mode": "fingered",
      "cc64_events": [[0.20, 127], [1.85, 0]],
      "notes": [
        {
          "note_id": "t1_n0001",
          "pitch_midi": 48,
          "onset_s": 0.2412,
          "offset_s": 0.8850,
          "conf": 0.914,
          "track_assign_conf": 0.94,
          "alt_track_id": 2,
          "provenance": "measured",
          "acoustic_level_db": -18.4,
          "stereo_pan_note": -0.40,
          "attack_ms": 14.2,
          "decay_slope_db_s": -18.5,
          "amp1_harm_9": ["... 9-D onset/body harmonic amplitudes ..."],
          "hf_residual_4k_18k_note": {"centroid_hz": 6840.0, "air_share_pct": 4.2, "attack_flux_25ms": 0.61, "tonality": 0.44},
          "vel_midi_est": 88,
          "vel_identifiability": "patch_conditioned_pending",
          "f0_bend_cents_curve": [[0.24, 0.0], [0.40, 12.5], [0.70, -4.0]],
          "f0_abstained_frames": 0
        }
      ]
    }
  ],
  "residual_evidence": {
    "s_hat_p1_explained_ratio": 0.68,
    "unexplained_energy_pct_wav": null,
    "unexplained_energy_pct_mag": null,
    "iteration": 0
  }
}
```

**Preservation Guarantees:**
1. Native audio RMS (`rms_full`) is preserved alongside `c^0`-normalized model inference so per-note acoustic loudness (`acoustic_level_db`) is never lost.
2. Every note carries explicit `provenance` (`"measured"` on Pass 0 vs `"external_residual_recovered"` on closed-loop subtraction passes), keeping additive recovered notes separable and toggleable (Principle 8 cut-out).
3. `e_sym_16` and `e_anti_12` remain explicitly separated (never fused into a single pan-entangled vector before patch retrieval!).

---

## 3. Component 1 — User-First BYO-VST Generic Auto-Indexer (`byo_vst_indexer`)

### 3.1 Priority Hierarchy (User-Owned Instruments Always First)
1. **Tier 1 — User's Local Installed Library (Strict Priority 1):** Every `.vst3`, `.au` (macOS), `.sfz`, and `.sf2` present on the user's machine (auto-discovered across `vst_host.vst3_search_dirs()` + user-configured directories). **Retrieval ALWAYS maximizes fidelity within Tier 1 first** (single patch -> live VST parameter shaping -> arbitrary-N multi-VST layering -> wavetable/DDSP synthesis on user's installed synths).
2. **Tier 2 — Optional Shared/Community Reference Atlas (Strictly Advisory, Never Supersedes Tier 1):** An optional pre-cataloged reference atlas of widely known sounds (`shared_reference_index.npz`, storing **only** compact acoustic/neural vectors + metadata, zero copyrighted audio). Queried ONLY when Tier 1 hits an OOD uncertainty trigger (`unknown_edge_alert` / residual Bark L1 `> threshold`), surfacing an explicit non-blocking recommendation (*"Best match from your installed VSTs is X [82%]; external library sound Y would likely fit even closer [93%]"*).

### 3.2 Generic VST3 Enumeration & One-Time Automated Probing Protocol
Extends existing `vst_host.py` (`load_vst3_plugin` via `pedalboard`) + `stem-desk-host/src/vst3_engine.rs` (`Vst3Instrument::load`, `refresh_parameter_index`, `get_state`, `set_state`, `load_vst3_state_bytes`):
1. **Plugin & Preset Discovery (Beyond Hardcoded 7 Engines):**
   - Scan `vst3_search_dirs()` for every `.vst3` where `is_instrument == True`.
   - Enumerate presets in deterministic priority order: (a) native VST3 `IUnitInfo::getProgramListCount` factory bank enumeration (new read-only Rust helper in `vst3_engine.rs`), (b) standard OS preset folders (`Documents/VST3 Presets/<Vendor>/<Plugin>/*.vstpreset`, `.fxp`, `.vststate`), (c) existing product-specific library adapters already wired in `vst_host.py` (`.db`, `.fxp`, `.syx`, `.sfz`, `.sf2`), and (d) existing `sync_plugins.py capture` interactive state capture for DRM/locked samplers.
2. **Active-Range Adaptive Acoustic + Physics Probe Grid (~2.5–4.0 s/preset, Parallelized Across Workers):**
   - **Step A — Automatic Active-Range Loudness Scan (`F0 = 17` / `C1 = 24` .. `C6 = 84`):** Probe sparse octave anchors (`17, 24, 28, 36, 48, 60, 72, 84`) first to auto-locate the patch's true sounding `[p_lo, p_hi]` and `p_center` (preventing silent probes or keyswitch misfires on bass/sub-bass/orchestral libraries when `C4` is outside range!).
   - **Step B — Register, Articulation, Voicing & Adaptive-Tail Probes:** Across `[p_lo, p_center, p_hi]`, render BOTH a **staccato probe (`gate = 0.12 s`)** and a **sustained probe (`gate = 0.50 s`, adaptive tail `>= 2.0 s` up to `4.0 s` or `-60 dB` silence termination)** plus a **`p_center` major triad** (detecting monophonic vs polyphonic patches and extracting explicit ADSR descriptors: `attack_10_90_ms`, `decay_slope_db_s`, `release_rt30_ms`).
   - **Step C — Multi-Register Velocity + `CC1` / `CC11` Sensitivity Probe (Flat-Velocity Unidentifiability Safeguard):** At `>= 2` active registers (e.g., `p_lo_mid` and `p_center`), render `vel = 40, 85, 120` AND sweep **`CC1` (mod-wheel) & `CC11` (expression) at `30, 80, 120`** -> record **`vel_range_db`**, **`vel_curve_3pt`** (with monotonicity check), **`vel_centroid_shift_hz`**, **`cc1_range_db / cc1_centroid_shift_hz`**, and **`cc11_range_db`**! Any patch with `vel_range_db < 1.5 dB` is tagged `vel_identifiable = False` (routing expressive dynamics to `CC1`/`CC11` when responsive, or to CC7 volume automation if completely flat, rather than fabricating fake velocity curves).
   - **Step D — Repeat-Render Phase-Variance Probe (Repeat-Render Phase Safeguard):** Render `p_center (vel = 90)` **twice consecutively** -> compute `repeat_null_db` (waveform) and `repeat_spec_err` (magnitude STFT). Tags free-running oscillator / chorus / round-robin patches as `phase_locked = False`.
   - **Step E — Tuning & Pitch-Drift Gate (`SESSION_HANDOFF.md §4.B`):** Auto-measure early (`0.15–0.55 s`) vs late (`0.75–1.25 s`) pitch error in cents (`<= +-4 ct` clean; auto-detect `transpose_st = +12 / -12` bass-clef octave offsets; flag `> +-10 ct` drifting patches).
3. **Dual-View Catalog Representation (Stored Per User in Local `byo_patch_index_v3.npz` + `_meta.json`):**
   - **View 1 (Legacy Compatible `50`-D Multi-Phase Acoustic Vector):** Exact `patch_embedding_index.py` `FEATURE_NAMES` (`9`-band attack/sustain/tail + envelope + width + octave physics) for instant backward compatibility on clean/dry stems.
   - **View 2 (`B4`/Phase-3.2-Aligned Neural Timbre Vector):** Register-stratified embeddings (`low/mid/high`) combining `e_timbre_dry_64` + `amp1_9` (attack/body/tail split) + `hf_residual_4k_18k` once trained in Phase 3.2!
   - **Metadata Record:** `{engine_type: "generic_vst3" | "sfz" | "sf2" | ..., plugin_path, preset_id, state_bytes_ref, active_pitch_range, transpose_st, is_monophonic, tuning_err_ct, adsr_descriptors, vel_range_db, vel_curve_by_reg, cc1_cc11_sensitivity, phase_locked, repeat_null_db, tier: "user_local" | "shared_ref"}`.

---

## 4. Component 2 — FX-Invariant `64`-D Patch Embedding (`e_timbre_dry`) + Decoupled Insert/Bus FX (`e_fx`) + `4–18 kHz` Residual Branch

Why `B4`'s current `e_sym` (`16`-D) alone is NOT sufficient for cross-song/cross-FX patch retrieval (falsified empirically in Track A Experiment B2 below!):
- `B4`'s `e_sym` was trained strictly with **within-mix contrastive loss** (separating Track 1 from Track 2 *inside the same `12 s` mix* sharing the same bus reverb/EQ). Two notes from the same instrument across *different* mixes, keys, or reverbs were never explicitly pulled together in `e_sym`!
- `B4`'s `StereoSCMFrontendV31` gathers harmonics `h in {0.5, 1, 2, 3, 4, 5, 6, 7, 8}` (`<= 8 * f0`), discarding non-harmonic high-frequency pick/hammer/bow transients and `4–18 kHz` air/sheen above `8 * f0`.

**Two-Head Disentangled Representation Design (Co-Trained in `H1 v8` Under Charter Path 3, or Attached Over Frozen Backbone Features):**
1. **Input (Per Track & Per Note, Directly From Unseparated Stereo Master):**
   - Register-stratified `h_emb` (`low/mid/high`, using `exp35` direct-sound weighting over each track's detected notes),
   - Per-note `amp1` (`9`-harmonic amplitude & decay trajectory `[attack 0..60ms, body 60..300ms, tail 300..800ms]`),
   - **Stereo-Beamformed `4–18 kHz` Residual Branch:** Log-mel / Bark bands spanning `4–18 kHz` gated to each note's onset (`0..60 ms`) and body windows, **directionally weighted toward `stereo_pan_note` with simultaneous cross-track onset exclusion weighting** so concurrent drum/chord transients do not contaminate a track's high-frequency pick/bow/hammer signature.
2. **Disentangled Outputs & Nonlinear Invariance Verification:**
   - **`e_timbre_dry_64` (`64`-D, L2-normalized):** Trained with **Cross-Mix, Cross-Key, Cross-FX SupCon / InfoNCE loss**: positive pairs are the **same dry instrument patch** playing *different notes/chords* across *different registers* inside *different polyphonic mixes* under *different random reverbs, EQs, compressors, and pans*; negatives are different patches (including hard same-family negatives, e.g. tine vs reed electric piano, fingered vs picked bass).
   - **Decoupled `e_fx_insert_16` + `e_fx_bus_16`:** Explicitly separates per-track insert FX (saturation/drive, chorus/modulation, wah/EQ tilt) from shared master-bus FX (send reverb `RT60`/wet ratio, bus compression/pumping, master tilt), feeding directly into `fx_chain_inverter.py` & `ddsp_joint_optimizer.py`.
   - **Nonlinear Invariance Gate (Beyond Linear Cross-Covariance):** Pair linear decorrelation with a **nonlinear FX-leakage probe** (held-out MLP / kNN classifier predicting `fx_mode` from `e_timbre_dry_64` must stay near chance, optionally reinforced via HSIC or gradient-reversal adversarial invariance).
3. **Training Data & Zero-Leak Hygiene:** Trained strictly on Custodian-cleared offline multi-sampled corpora (`GeneralUser-GS.sf2` + `URMP/MAESTRO/GuitarSet` + synthetic multi-FX chains — `0` `G01–G06` dev/blind files, `0` commercial benchmark VSTs), validated on register-matched held-out `TimGM6mb.sf2` cross-bank wet-to-dry (plus dry-to-dry baseline) Top-1 / Top-5 / MRR retrieval!

---

## 5. Component 3 — Multi-VST Layering Directly Against Stereo Masters

Builds directly on existing `perceptual_timbre_pro.solve_arbitrary_n_multilayer_stack` (`perceptual_timbre_pro.py:L500-780`) and `render_handoff._apply_resolved_layers_to_track` (`render_handoff.py:L1338-1389`), lifting its isolated-stem limitation through **4 surgical extensions**:
1. **Stereo-Aware Layer Roles & Pan/Width Preservation:** Each layer carries `(engine, patch/state, stack_role in {"full", "sub_body", "mid_body", "upper_attack", "stereo_air"}, hpf_hz, lpf_hz, pan, stereo_width, gain, delay_ms)` instead of mono-only summation.
2. **Dual Exclusive-Anchor + Soft Collision-Aware Mix-Space Scoring (When No Isolated Stem Exists):** Rather than binary mask subtraction `H(k) - sum_{j!=k} H(j)` (which blinds layering on unison, octave `+12`, and fifth/twelfth collisions!), preserve TWO parallel views (`EVIDENCE_PRESERVATION.md`):
   - **`exclusive_tf_mask` (non-colliding anchor bins):** Used for clean initial single-patch screening and per-track gain estimation;
   - **`shared_collision_mask` (soft `amp1`-weighted Wiener + stereo ILD/IPD responsibility `w_k = H_k / (sum_j H_j + eps)`) + Joint Additive Stereo Mix Residual (`x_mix - sum_k x_hat_k`):** Used for multi-layer residual scoring so layered instruments retain full visibility through octave/unison chords without stealing another track's exclusive energy.
3. **Phase-Invariant + Waveform Dual Objective (`fault_attribution.py:L99-L165` Contract):** Evaluate residual energy using `effective_unexplained_pct = min(unexplained_energy_pct, unexplained_mag_energy_pct)` (`fault_attribution.py:L118-L129`) + 24-band Bark L1 + `H1..H6` harmonic profile + `25 ms` onset flux + local GPU `MERT-v1-95M` cosine — never penalizing a true analog/chorus/round-robin VST for benign oscillator phase drift.
4. **Parsimony & Non-Regression Stopping Gate (`perceptual_timbre_pro.py:L734-L752`):** Start at `K_layer = 1`. Only add Layer `m >= 2` (up to `max_layers = 4..6`, drawn from **Tier 1 user VSTs** plus optional open-source synth wavetable/inverse-synth fallback) when:
   - Structured tonal or transient residual remains (`effective_unexplained_pct >= 18%` OR `bark_l1_db >= 3.0 dB` OR `onset_r < 0.72`),
   - Layer `m` improves composite perceptual score by `>= +0.16` (`min_score_gain`) with `rel_rms_weight >= 0.10` (`min_layer_weight`),
   - Zero regressions on MERT (`-0.015`), MFCC (`-0.025`), CQT84 (`-0.020`), chroma (`ch_cos -0.015`), Bark (`+0.35 dB`), clicks (`d1_ok >= 0.5`), or HF sizzle (`d2_spk <= max(cur + 0.15, 1.35)`).

---

## 6. Component 4 — Calibrated Velocity (`1–127`), `CC1/CC11/CC64` Expression & Continuous `f0` Pitch-Bend Readout

1. **Two-Stage Velocity & Expression Architecture (Respecting Physical Identifiability):**
   - **Stage A (Patch-Independent Within-Track Dynamics — Always Identifiable):** Combine per-note native-scale harmonic level `s0_db` (preserving `rms_full`, with exact FFT-window normalization across `s0_long`/`s0_med` so no step occurs at `MIDI 48`), scale-invariant **harmonic spectral brightness tilt (`log(sum(H2..H8)/H1)`)**, and dedicated **within-track relative dynamics head** trained on velocity-diverse corpora (evaluated strictly via out-of-sample CV within-track Pearson `r` and `MAE < MAE_null`).
   - **Stage B (Multi-Register Patch-Conditioned Velocity / CC Inversion):** Once Track `k`'s BYO-VST patch is selected, invert its register-appropriate `vel_curve_by_reg` to map measured dynamics to MIDI velocity `1..127`. If `vel_range_db < 1.5 dB`, emit `vel = 90`, tag `vel_identifiability = "unidentifiable_flat_patch"`, and route measured dynamics to `CC1`/`CC11` (when probed responsive) or CC7 volume automation; track pedal hold (`cc64_events`) separately from fingered `note_off`.
2. **Stereo-Guided Continuous `f0(t)` Pitch-Bend & Vibrato Contour Extraction (With Collision Abstention):**
   - Use `s0_long` (`n_fft = 8192`) for `< MIDI 48` and `s0_med` (`n_fft = 4096`) for `>= MIDI 48` (`3` log-bins/semitone, `33.33 ct/bin`, `10 ms` hop). Extract quadratic sub-bin peak frequency across `h = 1, 2, 3`, **weighted by stereo directional (`e_anti`/SCM) consistency with `stereo_pan_note`**, with explicit **frame abstention (`f0_abstained_frames`)** on minor-2nd or harmonic-collision frames so interfering voices never inject phantom pitch bends. Emit RPN-0 `+-2 st` bends (`MidiTrackData.pitch_bends`) only when sustained non-abstained deviation exceeds `+-18 ct` (`UNIVERSAL_MUSICAL_PRIORS.md` Layer 3).

---

## 7. Component 5 — Closed-Loop Stereo-Mix Analysis-by-Synthesis Subtraction (External Sensor Loop)

Closes the loop between **`B4` (`R71-Branch-G`)**, **BYO-VST rendering (`stem-desk-host/src/http_bridge.rs:L294-L345` `POST /api/native/render_clip` accepting `{track_key, midi_path, param_automation, cc_automation, t_start, t_end, out_wav}` & `vst_host.py`)**, and **`fault_attribution.py:L99-L250` (`_compute_residual_layer_evidence` & `resolve_cross_track_note_collisions`)**:

```
Unaltered Stereo Master (x_mix)
   |
   v  [Iteration 0: Measured Pass]
Frozen B4 (TrackSceneBundle v1: Tracks 1..K, Notes, Embeddings, Native Acoustic Level)
   |
   v  [Stage 3A: Tier-1 BYO-VST Retrieval + Multi-Layer Stack + Wet-FX / Bus-Reverb Match]
Render Stereo Wet-Matched Track Stems {x_hat_1, ..., x_hat_K} via stem-desk-host / pedalboard
   |
   v  [Stage 3B: External-Sensor Subtraction (Phase-Invariant Mag-STFT Universal Default)]
   |-- Per-stem NNLS power fit: min_{g_k >= 0} || |X_mix|^2 - sum_k g_k |X_hat_k|^2 ||_F^2
   |-- Common-gain (Mid-Side / ILD-preserving) subtraction with coupled floor_pow < min_rms_ratio^2
   |   (Note: raw waveform subtraction r_wav causes +6 dB constructive interference under 6 ms onset lag
   |    even on phase_locked VSTs unless sub-sample lag-aligned per note; mag-STFT is therefore default!)
   |
   v  [Stage 3C: Residual Evidence Audit + External-Ref Frontend Bypass + Principle-8 Cut-Out]
   |-- High residual on ALREADY-DETECTED notes -> WRONG_VST_PATCH / MISSING_LAYER / FX_MISMATCH
   |-- High harmonic residual on UNDETECTED pitches/times ->
   |      Read-only external-reference frontend path passing rms_ref = rms(x_mix)
   |      (explicitly bypassing StereoSCMFrontendV31.extract:L87-91 c^0 renorm; weights frozen!)
   |      -> Emit strictly separable additive notes (`provenance = "external_residual_recovered"`)
   |      -> Guard via coupled rms_res/rms_mix >= min_rms_ratio (sqrt(floor_pow) < min_rms_ratio),
   |         residual_tonality >= 0.45, cross-track collision check, and Principle-8 energy cut-out
   |         (re-render provisionally; accept ONLY if unexplained stereo-mix energy drops!)
   v
Final Verified TrackSceneBundle v1 -> Editable DAW MIDI + Multi-Layer VST Recipes + Stem Desk Live Reload
```

**Mandatory Residual-Normalization Invariants (Motivated by `Exp B3` `R10 +44 FP` & `0/8` Control Regression — Explicitly UNVERIFIED Hypothesis Pending Phase 3.1 Testing):**
When `Exp B3` (`probe:L952`) enforced `Pres = max(Pm - beta * Pr, 0.04 * Pm)`, pointwise amplitude stayed `>= sqrt(0.04) = 0.20` (**`-13.98 dB`** residual floor, NOT `-24 dB`). Feeding `x_res` into `B4` triggered internal `c^0` RMS renormalization inside BOTH `extract_b4_raw_tensors:L291-294` AND **`StereoSCMFrontendV31.extract` (`stereo_frontend_v31.py:L87-91`, `x = (x / clamp(rms, 1e-10)) * is_sig`)**, amplifying `-13.98 dB` subtraction artifacts back to `0 dB` and causing **`+44` FPs on `R10_3trk_tight_pan`** plus `8/8` clean-control regressions. Therefore Stage 3C MUST enforce four mathematical invariants and verify them empirically in Phase 3.1 before production adoption:
1. **True Frontend `rms_ref` Bypass (Not External Pre-Scaling!):** Externally scaling `x_res / rms(x_mix)` before calling `B4` is an exact mathematical **no-op** because `StereoSCMFrontendV31.extract:L87-91` re-divides by `rms(x_res)`. Stage 3C MUST invoke a read-only external-reference frontend path that injects `rms_ref = rms(x_mix)` directly into STFT/Stokes normalization (weights frozen) AND empirically verify that attenuated masked notes stay within `StereoSCMFrontendV31`'s `log1p(S0 * 1e4)` (`L145`) sensitivity range.
2. **Per-Stem NNLS Power Fit + Wet-FX Matching + Common-Gain ILD Preservation:** Replace `Exp B3`'s unweighted equal-gain dry sum and independent per-channel gain (`gain_L != gain_R`, which warped `R10` stereo ILD) with per-stem NNLS power matching, bus-reverb/wet-FX matching, and stereo common-gain / Mid-Side-preserving spectral subtraction.
3. **Non-Vacuous Coupled Floor & RMS-Ratio Gate:** Explicitly satisfy **`floor_pow < min_rms_ratio^2`** (e.g., `floor_pow = 0.0025` [`-26 dB`, amplitude `0.05`] with `min_rms_ratio = 0.15`; by Parseval, `floor_pow = 0.04` forced `rms(x_res)/rms(x_mix) >= 0.20 > 0.15`, making `>= 0.15` mathematically vacuous!) alongside `fault_attribution.py` `residual_tonality >= 0.45`.
4. **Principle-8 Energy-Reduction Verification Cut-Out:** Every candidate residual note (`provenance = "external_residual_recovered"`) is provisionally re-rendered and accepted ONLY if adding it strictly lowers unexplained stereo-mix energy (`effective_unexplained_pct` drops locally with zero cross-track collision); otherwise it is discarded cleanly.

---

## 8. Empirical Step 3 Feasibility Matrix & Phased Implementation Plan

### 8.1 Measured Zero-Retrain Readiness Matrix (From `b4_offline_hybrid_probe_results.json`, SHA `89506f33...`)

| Step 3 Component | Zero-Retrain `B4` Empirical Result (`probe_b4_offline_hybrid.py`) | Verdict & Engineering Consequence |
|---|---|---|
| **Velocity Readout (`Exp B1`, `703` notes from `O2W + OOQ`; `R24` `0` vel)** | `B4 amp1`: `global r = 0.0303` (`pooled within-mix r = 0.0202`); unaltered `s0_db`: `global r = 0.2494` (`pooled within-mix r = 0.2140`, `O2W rho = 0.3129`, in-sample OLS `MAE = 11.78/127`) | **`ZERO-RETRAIN INSUFFICIENT`:** `amp1` carries no velocity; `s0_db` proves native RMS matters (`8.2x`) but track fader gain, FFT step at `MIDI 48`, & patch curves require a **dedicated within-track dynamics + spectral-tilt velocity head + multi-register `vel/CC1/CC11` inversion** (flat-velocity unidentifiability guard). |
| **Cross-Mix Wet->Dry BYO-Patch Retrieval (`Exp B2`, `100` patches, `106` wet tracks, oracle GT track grouping)** | `esym_16`: **`Top-1 = 0.94%`** (`chance = 1.00%`, `Top-5 = 12.26%`, `Top-10 = 24.53%`, `MRR = 0.0920`); `amp1_9`: `Top-1 = 1.89%`; `esym+amp1`: `Top-1 = 1.89%`, `Top-10 = 29.25%`, `MRR = 0.1035`, `role Top-1 = 15.09%` | **`ZERO-RETRAIN FALSIFIED`:** Within-mix `e_sym` does NOT align across mixes or wet/dry FX (even noting `C3/C4/G4` bass register & pooling confounds). Requires **dedicated cross-mix/cross-FX contrastive `e_timbre_dry_64` + decoupled `e_fx_insert_16`/`e_fx_bus_16` + stereo-beamformed `4–18 kHz` residual** benchmarked against a register-matched dry-to-dry control. |
| **Closed-Loop Render-and-Subtract (`Exp B3`, `12` dense mixes, `506` GT; **oracle-role/pan upper bound**)** | `OOQ_05..08` masked-chord subgroup (`n = 4`): `CL_neighbor_mag_stft` lifted **`4/4` clips** (`0.8330 -> 0.8599`, **`+11 TP / +4 FP`**); **global `12`-clip net regression** (`0.8937 -> 0.8841`, **`0/8` on clean/tight/wet controls** `+3 TP / +24 FP`, `33.3%` marginal prec.); unguarded `CL_oracle_mag_stft` hit `+44 FP` on `R10` via `-13.98 dB` floor + `c^0` renorm | **`SUBGROUP SIGNAL / UNVERIFIED GUARD`:** Proves magnitude-STFT subtraction recovers real masked inner-chord notes without oracle patches, **but naive residual inference regresses `8/8` clean controls**. Phase 3.1 MUST verify `StereoSCMFrontendV31` `rms_ref` bypass + NNLS + wet matching + common-gain + `floor_pow < min_rms_ratio^2` + Principle-8 cut-out across ALL `12` clips before adoption. |

### 8.2 Phased Implementation Roadmap & Falsifiable Acceptance Gates (Strictly Post-Entry-126 Authorization)

| Phase | Scope & Deliverables (Weight-Agnostic Unless Noted) | Falsifiable Verification Gate (Strictly Offline Disjoint Suites, `0` Retired Blinds) |
|---|---|---|
| **Phase 3.1 (Zero-Retrain Infrastructure — 100% Weight-Agnostic)** | (1) `TrackSceneBundle v1` emitter wrapping frozen `B4` (with `rms_full`, calibrated `s0_db`, stereo-guided `f0(t)` with collision abstention, `track_assign_conf`/`alt_track_id`, `cc64_events`, chunk linking); (2) active-range `byo_vst_indexer` (`vst3_engine.rs` `IUnitInfo` + `F0..C6` scan + staccato/adaptive-tail ADSR + multi-register `vel/CC1/CC11` + repeat-render `phase_locked` + Tier-1 local priority & optional Tier-2 advisory atlas); (3) stereo dual-mask (`exclusive` + soft Wiener `shared_collision`) multi-VST layering; (4) `rms_ref`-bypassed + NNLS + common-gain + wet-matched + Principle-8 closed-loop harness. | `byo_vst_indexer` probes `>= 95%` of installed VST3/SFZ/SF2 presets deterministically (`vel/CC1/CC11` + `phase_locked` + ADSR verified on flat, orchestral-CC1, & free-running controls); closed-loop harness beats Pass-0 on `>= 3/4` `OOQ_05..08` masked-chord clips **AND achieves strict non-regression across all `8` clean/tight/wet controls (`OOQ_01..04 + R08..R11`: global `mean_m50 >= Pass-0`, `R10` FP `<= 2`, `0` safety-null FPs)**. |
| **Phase 3.2 (Representation Training — Co-Trained Inside `H1 v8` Under Charter Path 3)** | Co-train `e_timbre_dry_64` + decoupled `e_fx_insert_16` / `e_fx_bus_16` + stereo-beamformed `4–18 kHz` residual + within-track spectral-tilt velocity head directly inside **`H1 v8`** alongside fixed `off_vf_cap`/slope-guarded offsets, undamped `env_C_L` tails, co-panned octave-doubled Pass-2, cross-register `e_sym`, `MIDI 17 / F0` grid (`M9_11`), and `M5/M7_10/R0_05/M9_09` — eliminating throwaway `B4`-coupled adapters! | Register-matched cross-bank held-out wet->dry retrieval (`TimGM6mb.sf2` `100` patches, alongside dry->dry baseline): **`Top-1 >= 35%`, `Top-5 >= 65%`, `MRR >= 0.48`** (vs `B4` `1.89% / 11.3% / 0.1035`) with nonlinear FX-leakage probe near chance; out-of-sample CV **within-track velocity Pearson `r >= 0.75` (`MAE <= 7.0 / 127 < MAE_null`)**; clears all `D-E121-G1` + new `env_C_L` / co-panned / single-track offline gates before fresh `G07`. |
| **Phase 3.3 (Production DAW & Stem Desk Integration)** | Wire `TrackSceneBundle v1` + Tier-1 BYO-VST retrieval + stereo multi-VST layering + verified closed-loop subtraction into canonical `render_handoff.py` and `stem-desk-host` live reload with full 24-modality QA & 23/23 Master QA verification. | End-to-end commercial song test clears all `14` stem QA gates + `23/23` Master QA gates + blind ear-test A/B with independently editable multi-track MIDI & user-owned VST3 layers. |

---

<!-- E6_PHASE2_BOUNDARY -->

## 9. Phase 2 — Specialist & Custodian Audit Disposition Pointer

The complete `5/5` independent specialist and Custodian audit log (`#1118–#1122` plus `#1124` mathematical blocker clearance `BLOCK -> APPROVE`, reconciling all `2/2` blockers `[M-O3-B1..B2]` and every acoustic, perceptual, musical, and custody nit into `v1.1`, unanimous `5/5` `APPROVE` / `CUSTODY CLEAR`, `0` open blockers) is recorded strictly below the `E6` phase boundary in `studies/G06_B4_staged_hybrid/B4_FORENSIC_AND_OFFLINE_CALIBRATION_REPORT.md` (`§6`).
