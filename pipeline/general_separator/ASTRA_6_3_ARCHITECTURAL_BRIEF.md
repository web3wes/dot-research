# Master Architectural Brief & Independent Critique Request for GPT-6.3 Astra (Codex)

> **Purpose:** Give GPT-6.3 Astra complete, brutally honest visibility into our audio source-separation + note-level MIDI extraction system from Day 1 through today — goals, exact data inventory, architecture evolution, measured successes, ear-verified failures, newly uncovered mathematical bottlenecks, and a new **90°-Rotated Top-Down Multi-Depth Separation** paradigm proposed by the user — so you can tell us **what we are missing**, challenge our assumptions, and propose the highest-leverage path forward.

---

## 1. North-Star Goal & Hard Non-Negotiable Constraints

We are building a **100% universal, song-agnostic, commercial-grade audio-to-editable-stems-and-MIDI pipeline** (`soul-midi-pipeline` → `agent-sound-search/render_handoff.py`):

1. **Strict 1-Instrument-Per-Track True-Stereo Audio Separation (Arbitrary-$N$):**
   - Stage 1 (BS-RoFormer 6-stem + MDX23C-DrumSep + Karaoke RoFormer) splits a song into `drums`, `bass`, `lead_vocal`, `backing_vocal`, `guitar`, `piano`, `other`.
   - Our core R&D problem is **Stage 2: arbitrary-$N$ universal deep separation of polyphonic `other` (layered synths, keys, pads, arps, plucks, chimes, leads, brass) and `backing_vocal` harmonies** into clean, isolated, true-stereo `44.1 kHz` single-instrument tracks with bit-exact sum conservation (`ReconNull < -100 dB`).
2. **Clean Note-Level Editable MIDI Per Track (Why Overlapping Layers Break Everything):**
   - Downstream, each separated track is transcribed to MIDI, re-synthesized via matched VST3 patches (`Surge`, `Keyscape`, `Trilian`, `TAL`, `Dexed`, `SFZ`, `Kontakt`), FX-matched, and commercially mastered.
   - **If two instruments remain fused on one track** (e.g., a sustained synth pad underneath a 16th-note synth arp, or a high metallic chime riding on top of an analog pluck), **note-level MIDI editing breaks** — you cannot edit, swap, or re-voice either instrument cleanly.
3. **Hard Operational Constraints:**
   - **Zero song-specific hardcoding:** No per-song Hz cutoffs, no fixed slot counts, no per-song anchor timestamps. Must generalize blindly to arbitrary commercial music.
   - **Strict Blind Holdouts:** *Toro y Moi — Rose Quartz* (`other.wav`, 259.7 s) + 6 commercial validation songs have **0% training overlap** (`rose_quartz_leaks = 0`).
   - **Hardware:** Single NVIDIA **RTX 5070 Ti (16.3 GB VRAM)** on Windows; training uses `--batch-size 1 --grad-accum 6` (`bf16` + activation checkpointing).
   - **Verification Standard:** Never trust synthetic dB alone — every milestone is judged by **(a) naked ear listening** on real commercial songs, **(b) 100% full-song Shtuka X-Ray visuals**, **(c) contiguous 5-second `dual_layer_purity_5s` audit**, and **(d) Stage-4 Basic Pitch Gate #14 MIDI purity**.

---

## 2. Exact Data & Codebase Inventory on Disk

All paths below are relative to `<DOT_WORKSPACE>\`:

### Datasets (100% True-Stereo 44.1 kHz — Zero Mono Contamination)
- **Synthetic Multi-Engine VST Patch Bank (`soul-midi-pipeline/models/general_separator_bank/bank_manifest.json`):**
  - **665** true-stereo VST patches (`590` train / `75` val) across **7 engines**: `surge` (320), `keyscape` (131), `trilian` (73), `tal` (60), `dexed` (60), `sfz` (20), `kontakt` (1); spanning 7 musical roles.
  - **336** exact-unison / same-pitch collision renders (`277` train / `59` val) across **5 regimes**: `funk_riff` (94), `pad_chord` (76), `stepped_arp` (70), `pluck_chime` (54), `bass_oct` (42).
  - **Acoustic-Verified Crisp Same-Patch `(pad_chord, stepped_arp)` Pairs:** Filtering identical-patch pairs by real `1,025`-bin power contrast (`pad_sust >= 0.55`, `arp_sust <= 0.65`, `pad_sust - arp_sust >= 0.35`) yields **26 train / 6 val** crisp pairs (excluding slow-release pads whose `stepped_arp` smears into a wash).
  - **378** bit-exact ground-truth `.mid` sidecars aligned with the VST renders (`MIDIRollCache --self-test`: 100.0% audio harmonic match across regular, `pad_chord`, and `stepped_arp`).
- **True-Stereo Vocal Bank (`vocal_manifest.json`):** **94** stereo vocal clips (`74` train / `20` val, 4 voice classes).
- **Commercial Studio Genre Corpus (`genre_corpus/corpus_manifest.json`):**
  - **48** real commercial true-stereo songs (`42` train / `6` val; Toro y Moi, KAYTRANADA, Kendrick Lamar, Smino, Yebba, Drake, Lucky Daye, Leon Thomas, Hiatus Kaiyote, D'Angelo — *Rose Quartz* 100% excluded).
  - **419** mined solo bars + Round-2 SURF purified single-instrument commercial bars (same-song pairs dropped so two fused layers from one song never reinforce co-occurrence).
  - Real-song live **MixIT** remixing across training songs.

### Key Source Files (Inspect Directly in Codex)
- Backbone: `soul-midi-pipeline/general_separator/model_hcf_roformer.py` (29.75M `HCFRoFormer`, `dim=224, depth=8, heads=8`, 48-band RoPE TF-attention + cross-slot attention + differentiable Reassigned Harmonic-Line branch).
- Query Timbre Encoder: `soul-midi-pipeline/general_separator/model_universal_banquet.py` (`TimbrePatchEncoder` — 4-ch mel CNN: Mid, Side-Mid, dTime, dFreq).
- Phase-2.3b Generative Bridge-Flow + MIDI + Cortical Basis: `soul-midi-pipeline/general_separator/model_bridge_flow.py` (`HCFRoFormerPhase2`, `QueryShtukaEncoder`, `QueryCorticalEncoder`, `compute_1025bin_sust_stacc_basis`, `JointSlotMIDIHead`, `ZeroSumBridgeVelocityNet`).
- Phase-Locked Harmonic Cancellation: `soul-midi-pipeline/general_separator/harmonic_cancellation.py`.
- Trainer & Autopsy Suite: `soul-midi-pipeline/general_separator/train_bridge_flow.py`.
- Full-Song Arbitrary-$N$ Inference & Purity Audits: `soul-midi-pipeline/general_separator/hcf_separate_song.py`.
- Dual-Layer Physics Detector & Seed Extractor: `soul-midi-pipeline/general_separator/dual_layer_physics.py`.
- 100% Full-Song Shtuka X-Ray Visuals: `soul-midi-pipeline/general_separator/hcf_visual_diagnostics.py`.

---

## 3. Complete Chronological Trajectory (Beginning → Today)

| Stage / Run | What Changed | Best Verified Metrics (`d_sisdr` dB on unseen val) | What Succeeded vs. What Hit a Wall |
|---|---|---|---|
| **Banquet v3 / v4** | Query-conditioned BiGRU FiLM + greedy iterative residual peel | Good solo isolation (`-90 dB` absent silence on pad) | **Wall:** Greedy peel drifted over 4+ slots and had no cross-slot competition at collisions. |
| **HCF-RoFormer Phase 1a → 1b → v2 29M (Stage 1 & 2)** | Simultaneous joint competitive `K + REST` RoPE transformer (`1,025`-bin complex masks, `g^4` absent gating, bit-exact conservation `ReconNull < -150 dB`, 16 GPU FX, 48-song real MixIT) | Stage 1 MixedFX `+7.48 dB`; Stage 2 `AVG +4.94 / RealGen +5.56` | **Success:** Solved drift & opened arbitrary-$N$ blind separation. **Wall:** Exact pitch unisons & tight pluck-vs-chime collisions still bled. |
| **Phase 1.5 Reassigned Harmonics** | Added analytical instantaneous frequency `dφ/dt`, FM/vibrato velocity, group delay, quarter-tone harmonic comb | `AVG +5.26 / Unison +2.91 / RealGen +5.67` | **Success:** Sharper harmonic tracking on real studio songs. **Wall:** Pure masking cannot synthesize missing phase-cancelled partials under exact unisons. |
| **Phase 2.0 → 2.1 → 2.2b ("Dual-World Shtuka")** | Added 6-harmonic 72-pitch `JointSlotMIDIHead`, `PhaseLockedHarmonicCanceller`, 2-step Phase-Equivariant Zero-Sum Bridge-Flow (`18` rotated-physics ch/bin: polar stereo covariance, fast/slow modulation, reassigned IF/GD/AM), `QueryShtukaEncoder`, Round-2 SURF | `hcf_phase2_2_shtuka` Step 2500: `score +7.27`, `AVG +5.61`, `NULL -46.0`, `Mixed +9.08`, `VocDuet +5.75`, `RealGen +6.34`, `RQ chime/pluck +10.9 dB` | **Success:** Massive jump on real music (`+6.34 dB`), vocal duets (`+5.75 dB`), and Rose Quartz 54s probe. **Wall:** On *Toro y Moi — Freelance* (same-synth `[Sustained Pad + 16th-Note Arp]`), `slot_01` fused both layers (`wcorr = 0.55–0.82`). |
| **Phase 2.2c Same-Synth** | Added `same_synth_pad_arp` regime (real same-patch pairs + gated warm-LPF arps) + pairwise `l_ortho` | `hcf_phase2_2c_samesynth` Step 1200: `score +7.98`, `AVG +5.60`, `Mixed +9.28`, `RealGen +6.54`, `Pad+Arp +9.12`, `SameSynth +3.46 (wc 0.308)`, `RQ +10.2` | **Success:** Strong progress on cross-patch Pad+Arp (`+9.12 dB`). **Wall:** Real *Freelance* chorus STILL fused 20–30% sustained pad underneath 70–80% arp (`wcorr = +0.355`). |
| **Phase 2.3a (Failed Attempt)** | 48-band pooled cortical branch + `4.0 * l_ortho` + uncleaned `stepped_arp` | Stalled at Step 200 (`SameSynth +0.88, wc 0.573`) | **Autopsy proved 4 causes:** (1) 44% of `stepped_arp` clips were slow-release washes; (2) 48-band pooling blurred pad & arp harmonics before min-envelope; (3) energy-weighted query stats hid silent arp gaps; (4) `4.0 * l_ortho` shocked Phase-2.2c. |
| **Phase 2.3b (`1,025`-Bin Cortical Basis — Current Latest)** | GPU `1,025`-bin (`21.5 Hz`) temporal-median Wiener `(X_sust, X_stacc, m_sust)` computed BEFORE pooling; `QueryCorticalEncoder` dual-injected to Backbone & Bridge-Flow; `mix_cort_to_bb`; full-bin `basis_dec` router; crisp same-patch filter (26 train / 6 val); 3-group differential LR | Step 400 Best-Score (`+7.56`, `NULL -47.5`, `Mixed +9.53`, `Unison +3.45`, `Pad+Arp +10.15`); **Step 1000 All-Time Highs:** `AVG +5.90`, `RealGen +6.85 (dSDR +8.16)`, `VocDuet +5.98`, `Hard +4.49`, `Pad+Arp +10.00 (wc 0.046)`, `Mixed +9.42`, `SameSynth +1.96 (wc 0.470, climbing)`, `RQ +15.9 (+19.3 @800)` | **Success:** All-time highs across `AVG`, `RealGen`, `VocDuet`, `Hard`, `Pad+Arp` (`wcorr 0.04`!). Bridge-Flow flipped strongly positive on ALL 5 benchmarks (`Mixed +0.54`, `Unison +0.39`, `Pad+Arp +0.49`, `SameSynth -0.34 → +0.17`). **Wall:** Hit Windows RAM error at Step 1118 (concurrent script), AND real full-song tests STILL fail our two hard ear-test cases (details below!). |

---

## 4. Today's Exact Ear-Verified Outcomes & Failure Modes (Zero Sugarcoating)

### Test 1 — Blind Holdout *Toro y Moi — Rose Quartz* (`other.wav`, 259.7 s)
- **What JUST Succeeded Today (Zero-Shot):**
  - Previously, *Rose Quartz*'s high-frequency metallic chime (`2–12 kHz`, playing on the exact same 16th-note grid as the mid analog pluck at `0–40 s` and `200–240 s`, then playing **solo** at `250–256 s` at `-41.1 dB`) was missed completely because inharmonic metallic chimes have lower spectral sparsity (`0.703 < 0.75`) and got starved by `init_cap = 5` and ghost-pruned by a hardcoded `-42 dB` active-duration cutoff.
  - Fixing those universally (`self_cos >= 0.90 & sp >= 0.65`, `init_anchors = 8`, `-50 dB` psychoacoustic active-duration guard) **auto-discovered `slot_06: 252.0–256.0 s` (`rms = -41.1 dB, self_cos = 0.965`) zero-shot** and extracted the crystalline chime across the entire 259.7 s song (`05_slot_05_wide_pad.wav`, `MaxWCorr = +0.179`, `ReconNull = -162.5 dB`, 5/5 Gate #14 MIDI PASS with `0` minor-2nd clashes on Pluck & Chime).
- **What STILL Fails by Ear:**
  1. On the **54 s probe** (`evaluate_rq_hcf`, 3+REST slots), Step 1000 kills pluck during the solo outro chime down to **`-85.8 dB`** (`+42.9 dB` chime-over-pluck isolation), and lifts most of the shimmer off `33–43 s` (though a faint high shimmer trace remains at `33–38 s`).
  2. On the **259.7 s full song** (`hcf_shtuka23_rose_quartz`, 5+REST slots), `03_slot_03_synth_pluck.wav` (`14.3%`) **STILL has audible high metallic chime ticks** during both the pluck riff (`217–225 s`, `HF > 3.5 kHz` chime minus pluck = `-4.8 dB`!) AND the outro (`248–259 s`) after Self-Clean Refine overwrote the quiet `-41 dB` chime anchor with its attenuated Pass-1 output.
  3. `04_slot_04_wide_pad.wav` (`12.2%`, centroid `389 Hz`) fails `5s_purity` (`13/16` dual windows) because residual high chime + pluck shimmer still leaks above `4 kHz` on top of the low `200–500 Hz` pulsing chords.

### Test 2 — Same-Synth Pad+Arp Benchmark: *Toro y Moi — Freelance* (`other.flac`, 226.6 s)
- **What JUST Succeeded Today (Zero-Shot):**
  - Round-1 Query Purification automatically detected that `slot_01` (`118–122 s`) carried the duplicate sustained pad from `slot_03` (`198–202 s`, solo pad outro, `sust_cos = 0.610`) and stripped it into a pure staccato arp query (`q_sust_prior = 0.006` vs `0.880` for pad!).
- **What STILL Fails Completely by Ear:**
  - Even when fed a **100% pure solo sustained pad query (`q_sust = 0.880`)** vs a **100% pure staccato arp query (`q_sust = 0.006`)** on the chorus (`110–116 s`), our internal stage-by-stage GPU autopsy measured:
    - **Stage 0 (`29.75M` Backbone, raw queries):** `pad = 89.4%`, `arp = 9.8%`, **`wcorr = +0.562`**, `sust(pad) = 0.57`, `sust(arp) = 0.03`.
    - **Stage 2 (Bridge-Flow, raw queries):** `pad = 83.8%`, `arp = 14.9%`, **`wcorr = +0.442`**, `sust(pad) = 0.65`, `sust(arp) = 0.01`.
    - **Stage 2 (Bridge-Flow, peak-normalized queries!):** `pad = 74.4%`, `arp = 23.0%`, **`wcorr = +0.410`**, `sust(pad) = 0.69`, `sust(arp) = 0.01`.
    - **Pure Zero-Shot Analytical `1,025`-Bin Temporal-Median Wiener (`k=45, p=2.5`):** `pad = 33.0%`, `arp = 43.0%`, **`wcorr = +0.318`, `ecorr = -0.016`**!
  - Because the neural model collapsed `slot_01` and `slot_03` at `wcorr = +0.551` in Round 1, algebraic consolidation merged them, leaving `03_slot_03_wide_pad.wav` (`53.2%`, `5s_purity FAIL 6/14`) **still audibly fused `[Sustained Pad + 16th-Note Arp]`** in all three choruses!

---

## 5. Five Exact Mathematical Bottlenecks We Just Uncovered in Our Own Code

1. **Active-Slot Gate Choke & 92/8 Zero-Sum Asymmetry (`model_bridge_flow.py:858, 898`):**
   - `g_b = slot_alive * (0.15 + 0.85 * gates_f)` and `w_act = (g_eff^2 + 1e-8) * pm_f`.
   - When the Backbone mis-gates an active slot (e.g., *Freelance* Arp `gates_f ≈ 0.15` vs Pad `0.90`, or *Rose Quartz* Chime at `4–12 kHz` vs Pluck), Bridge-Flow is **throttled to `0.27×` velocity** on the under-gated slot AND zero-sum projection weights become **92% vs 8%**, structurally blocking Bridge-Flow from rescuing occluded notes/partials even though `slot_alive == 1.0` already enforces `-78 dB` absent silence!
2. **Double Zero-Init Saddle (`0 × 0`) + Starved SameSynth Sampling (`12.1%`):**
   - `query_cort_enc`, `mix_cort_to_bb`, `cortical_enc`, AND `basis_dec` were ALL zero-initialized simultaneously, while `same_synth_pad_arp` was only `0.55 × 0.22 = 12.1%` of micro-batches (~720 clips total over 1,000 steps). As a result, `basis_dec_L2` only reached `0.1398` by Step 1000!
3. **Un-Normalized Query Amplitude in `QueryShtukaEncoder` (`model_bridge_flow.py:481`) & `separate_joint_numpy` (`model_bridge_flow.py:1263`):**
   - Training queries are normalized to `~ -18 dBFS`, whereas full-song inference passed raw `-41 dB` chimes / `-36 dB` pads into `log1p(4 * q_mag)` without peak normalization. Simply peak-normalizing queries immediately jumped *Freelance* Arp recall `14.9% → 23.0%` and dropped `wcorr` `0.442 → 0.410` with zero retraining.
4. **Self-Clean Refine Eroding Quiet Pure Solo Anchors (`hcf_separate_song.py:704`):**
   - Overwriting a quiet (`-41 dB`), already-pure (`self_cos = 0.965`) solo outro chime anchor with its attenuated Pass-1 separated slice degraded Pass-2 chime dominance.
5. **Fundamental Representational Limitation — Flat 2D `(t, f)` Sheet + Crude Binary `X_sust/X_stacc` Collapse:**
   - Even with `compute_1025bin_sust_stacc_basis`, we collapsed the entire temporal modulation spectrum into just **2 fixed bins** (`520 ms` median sustained vs residual) — throwing away BPM-locked rhythm periodicity, modulation phase, harmonicity vs inharmonicity, and explicit 3D stereo soundstage depth!

---

## 6. The User's New Paradigm Idea: "90°-Rotated Top-Down Multi-Depth Map (`Freq × Rhythm × Timbre × Space`)"

The user just asked a profound first-principles question:
> *"Is there any way we can take our visualization and rotate it 90 degrees to see it from the top in a way that lets us separate on things that are currently a blind spot — something like a depth map for frequency, timbre, and rhythm?"*

Conceptually, on a flat 2D `(Time t, Frequency f)` sheet, colliding instruments stack on the **same `(t, f)` pixel** (occlusion). Rotating 90° to look top-down along **3 orthogonal acoustic depth axes** unfolds colliding layers into disjoint islands:

1. **Rhythm-Rate Depth Axis — 3D/4D Auditory Cortical Modulation Cube `(t, f, ω_t)`:**
   - Transform each of the `1,025` fine frequency bins along Time `t` into a **Complex Modulation Filterbank / 2D-STFT** (`ω_t ∈ [0.2 Hz, 25 Hz]` — literally Shamma's STRF / Atlas Modulation Spectrum).
   - Looking top-down onto `(Freq f × Rhythm-Rate ω_t)`: on *Freelance*, the sustained pad sits cleanly at `ω_t ≈ 0.0–0.8 Hz` while the 16th-note arp (`~115 BPM`) forms razor-sharp peaks at `ω_t = 3.8 Hz, 7.7 Hz, 15.3 Hz` — **completely separated in depth even on the exact same `21.5 Hz` frequency bin!** And with an invertible complex modulation filterbank, masking in `(t, f, ω_t)` reconstructs exact phase-coherent waveforms!
2. **Timbre / Harmonic-Comb / Inharmonicity Depth Axis `(f, Ω_f, Δf_inharm)`:**
   - Scale transform `Ω_f` (cycles/octave along log-frequency) + integer harmonicity coherence (`f = k · f0`) vs inharmonic dispersion (`Δf_inharm`) + attack/decay slope.
   - On *Rose Quartz* (`Mid Analog Pluck + High Metallic Chime` hitting on the exact same 16th-note beat!), the analog pluck lies on tight integer harmonic ladders (`k·f0`), while the metallic chime sits at non-integer inharmonic partials + high-`Ω_f` shimmer.
3. **Stereo Soundstage Depth Map — `(Azimuth θ × Front-to-Back Distance / Coherence z)`:**
   - From true-stereo `(L, R)` complex STFT: Azimuth `θ(t, f)` (ILD/IPD) × Front-to-Back Distance `z(t, f) = 1 - IC(t, f)` (where `IC` is local inter-channel coherence).
   - Looking top-down onto the studio soundstage: dry center pluck (`θ ≈ 0, IC ≈ 0.92`) sits dead front-center; wide chorused pad (`IC ≈ 0.35`) sits far back-wide; metallic chime (`width = 0.83`) sits wide high-register.

All 3 depth maps are **100% deterministic analytical transforms** of our existing true-stereo `44.1 kHz` corpus (665 VSTs, 336 unisons, 48 commercial songs) — requiring **zero new raw audio collection**.

---

## 7. Specific Questions for GPT-6.3 Astra (Please Be Brutally Honest!)

Please inspect the referenced files in this workspace (`model_bridge_flow.py`, `model_hcf_roformer.py`, `train_bridge_flow.py`, `hcf_separate_song.py`, `dual_layer_physics.py`) and give us your sharpest, unvarnished critique:

1. **What are we fundamentally missing (from Day 1 until now)?**
   - Are we over-engineering patches on top of a flawed training objective, conditioning mechanism, or problem formulation?
   - Specifically: why does our 29.75M query-conditioned RoFormer STILL collapse same-synth `[Sustained Pad + 16th-Note Arp]` (`S0`: 85% / 13%, `wcorr = 0.56`) even when `TimbreEncoder cos(solo_pad, purified_arp) = 0.465` and `q_sust_prior = [0.880, 0.006]`? Is it the backbone conditioning (`slot_init` additive scalar vector vs per-frame/per-band cross-attention), the query encoder, the training data distribution, or the loss?
2. **Critique the 90°-Rotated Top-Down Multi-Depth Idea (`(t, f, ω_t)` Modulation Cube + Timbre/Inharmonicity Depth + Stereo Soundstage Depth):**
   - Which parts are genuinely breakthrough for **separation** (not just pretty visualizations)?
   - Specifically: does an **invertible Complex Modulation-Filterbank / 2D-STFT (`(t, f, ω_t)`) masking or dual-domain separation branch** strictly dominate our current binary `compute_1025bin_sust_stacc_basis`? What are its artifacts/pitfalls (e.g., modulation phase reconstruction, temporal smearing, note-change transients in pads)?
   - Can a **3D Stereo-Space + Rhythm-Rate + Harmonicity Depth Map** serve BOTH as a **zero-shot anchor discovery / clustering space** (finding every distinct instrument even when two instruments never play solo in time, because they are "solo" in `(θ, IC, ω_t, f)` depth!) AND as a neural architecture inductive bias?
3. **Evaluate the Two Hardest Remaining Failure Modes:**
   - **Failure A (*Freelance* Same-Synth Pad + Arp):** Will fixing our 5 code bugs (removing the `0.15 + 0.85 * gates_f` choke, adding `basis_cort_skip`, peak-normalizing queries, and running a 600–800 step Phase-2.3c finish with 30–35% crisp `same_synth_pad_arp`) actually push real *Freelance* to `wcorr < 0.15` and clean ear-verified separation — OR is there a deeper structural ceiling we should fix first before spending GPU hours?
   - **Failure B (*Rose Quartz* High Metallic Chime on Synchronous 16th-Note Pluck):** When two staccato instruments play on the **exact same 16th-note rhythm** and overlap in `2–10 kHz`, why did the 5-slot full-song pass still leak `-4.8 dB` HF chime on pluck while the 3-slot probe got `+42.9 dB` outro isolation? Is the culprit slot-competition dilution, query contamination (pluck anchor `218–222 s` contains chime!), training hard-negatives, or missing high-frequency / stereo-width loss weighting?
4. **Query-Conditioning vs. Blind / Hybrid Discovery vs. MIDI-Guided Generative Separation:**
   - Remember our ultimate product requirement: **editable note-level MIDI + clean audio for EVERY instrument**.
   - Should we keep pushing pure audio query-conditioned separation first, OR is there a stronger **joint / iterative loop** (e.g., polyphonic multi-pitch/timbre clustering → harmonic synthesis / diffusion / rectified-flow audio-MIDI co-separation, or training a dedicated **single-instrument purity critic / self-play refinement**)?
5. **Concrete Ranked Action Plan (RTX 5070 Ti 16.3 GB, Practical Wall-Clock):**
   - Rank the top 3–5 changes by **expected real-song ear improvement per GPU hour**, clearly separating:
     - **Immediate Zero-Retrain / Inference-Time Wins** (verify in minutes),
     - **Fast Targeted Model/Training Upgrades** (1–2 hours GPU),
     - **Next-Gen Paradigm Shift** (if a deeper architectural jump is genuinely warranted).
