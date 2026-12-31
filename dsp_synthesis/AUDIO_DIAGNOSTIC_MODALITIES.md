# Pinned Audio Diagnostic Modalities Registry (All 24 Modalities)

This document pins the complete, versatile 24-modality audio perception and verification architecture across our universal Stem Desk & MIDI-to-Audio pipeline (`agent-sound-search/`). Every future song and agent thread must be able to invoke these modalities proactively to catch artifacts **before** human review.

## Quick CLI Entry Points
- **10-Category Mix / Master / Stem Audit + 4-Panel Spectrograms:**
  - `python agent-sound-search/mix_audit.py audit <master.wav> --ref <orig.wav> --target-lufs -10.5`
  - `python agent-sound-search/mix_audit.py stems --rendered-dir <dir> --ref-dir <stems_wet> --spectrogram-dir <png_dir>`
  - `python agent-sound-search/mix_audit.py spectrogram --split-wav <split.wav> --out-png <out.png> --t-start <sec>`
- **Deep Multi-Modality Suite (Waveform Zoom, CQT Piano-Roll Diff, Onset-Flux Extra-Attack Detector, Octave-Aware Pitch Confusion, Goniometer/Phase Scope, Bark Perceptual Audibility Map, Null/Decay Slope, & Isolated "Right-Excess-Only" Audio WAV):**
  - `python agent-sound-search/audio_diagnostics_pro.py --split-wav <split.wav> --out-dir <dir> --prefix <name> --t-offset <sec> --midi <track.mid>`

---

## Complete 24-Modality Architecture

### Domain 1 — Time-Frequency & Spectral Views
1. **Log-Frequency STFT Spectrogram (`Left` vs. `Right`)** — `mix_audit.py:render_split_ear_spectrogram`
2. **2D Difference Spectrogram (`Right − Left`, Red/Blue Heatmap)** — `mix_audit.py:compute_tf_spectrogram_residual` & `render_split_ear_spectrogram`
3. **Constant-Q / High-Res Semitone Piano-Roll (`C2–C7`) + `R − L` Residual** — `audio_diagnostics_pro.py:compute_cqt_semitone_matrix`
4. **Dual-Resolution Spectrogram (Short `512`-pt + Long `8192`-pt)** — transient click/flam + pitch-collision verification
5. **Reassigned / Synchrosqueezed Spectrogram** — razor-sharp vibrato, wow/flutter, and micro-onset ridges
6. **Continuous Wavelet Transform (CWT Scalogram)** — adaptive multi-scale time-frequency zoom
7. **3D Waterfall / Cumulative Spectral Decay (CSD)** — resonant frequency tail overhang mapping
8. **Cepstrogram (Quefrency / Liftered Formant vs. Pitch Envelope)** — separates vocal/instrument formant resonance from pitch over time

### Domain 2 — Time-Domain Waveform, Transient & Envelope Views
9. **Zoomed Dual-Channel Sample Waveform Overlay (`L` vs. `R` on attacks & tails)** — `audio_diagnostics_pro.py:render_deep_diagnostic_suite` (`_01_waveform_zoom_and_null.png`)
10. **Fast `10–25 ms` RMS Envelope Overlay + Shaded `R > L` Excess** — `mix_audit.py` + `audio_diagnostics_pro.py`
11. **Per-Event Onset Strength / Spectral Flux Extra-Attack Detector (`L` vs. `R` Spikes)** — `audio_diagnostics_pro.py:compute_onset_flux_events` (`_02_cqt_pianoroll_and_flux.png`)
12. **Per-Chord ADSR Release / Decay-Slope (`dB/sec`) Comparison** — `audio_diagnostics_pro.py:compute_null_and_decay`

### Domain 3 — Pitch, Harmonic & MIDI Alignment Views
13. **MIDI Note-Bar Overlay Drawn Directly on Audio Spectrogram & CQT Roll** — `mix_audit.py` + `audio_diagnostics_pro.py`
14. **Octave-Aware Frame-by-Frame Pitch-Roll Confusion Matrix (Not Octave-Folded Chroma)** — `audio_diagnostics_pro.py:compute_octave_aware_pitch_confusion`
15. **Fundamental-to-Harmonic (`H1 / H2 / H3 / H4 / H5`) Ratio Verification** — `audio_midi_pro.py:refine_polyphonic_midi_pro`
16. **Continuous `f0` Pitch-Contour & Cents-Drift Plot** — tuning drift, glide/slide tracking, vibrato fidelity

### Domain 4 — Phase, Stereo, Null-Test & Loudness Views
17. **Visual Phase Scope / Lissajous Figure / Stereo Goniometer** — `audio_diagnostics_pro.py:render_deep_diagnostic_suite` (`_03_goniometer_and_bark.png`)
18. **Phase Spectrogram & Group-Delay Plot** — localized comb-filtering & all-pass dispersion
19. **Time- & Gain-Aligned Null-Test / Residual Waveform (`R − L`)** — `audio_diagnostics_pro.py:compute_null_and_decay`
20. **Loudness & Macro-Dynamics Meters (LUFS, Short-Term `3s`, Momentary `0.4s`, LRA, PLR, PSR, 4× True Peak)** — `mix_audit.py` Categories 4 & 7

### Domain 5 — Psychoacoustic & Modulation Views
21. **Bark / ERB Critical-Band Perceptual Audibility Masking Residual (24 Zwicker Bands)** — `audio_diagnostics_pro.py:compute_bark_perceptual_residual` (`_03_goniometer_and_bark.png`)
22. **2D Modulation Spectrogram (`1–25 Hz` Rhythmic / Tremolo / Chatter Map)** — chatter, flutter, and sidechain pumping detection

### Domain 6 — Targeted Human-Ear Audition Views
23. **True-Level Solo Split-Ear WAV (`rms_match=False`, Left = Original Wet, Right = Live Render)** — real loudness, timing, and tail parity by ear
24. **Isolated "Right-Excess-Only" Audition WAV (Inverse-STFT of `R > L + 6 dB` Pixels Only)** — `audio_diagnostics_pro.py:render_right_excess_only_wav` (`_RIGHT_EXCESS_ONLY.wav`)

---

## Automated Hard Pass/Fail Gates (`audio_diagnostics_pro.py`)
1. **Waveform Attack-Spike Ratio (`R/L P99.5 Crest <= 1.45x`)**
2. **Fast 20 ms Envelope Correlation (`>= 0.78`)**
3. **Body-to-Peak Sustain Ratio (`0.55..1.55`)**
4. **Decay Slope Parity (`|delta| <= 14.0 dB/s`)**
5. **Bark Perceptual Audible Right Excess (`<= 3.5%`)**
6. **MIDI-Aligned Stray Extra Attacks (`== 0`)**
7. **Octave-Aware Pitch Precision (`C2–C7 >= 0.80`)**
8. **Per-Hit Transient Peak & Crest Factor Parity (`|med_hit_peak_delta| <= 1.80 dB` & `|hit_crest_delta| <= 1.80 dB`)** — catches uncompressed raw sample spikes (`+3..+5 dB`) that whole-window `P99.5` hides on sparse percussion; auto-solved by real-time tape soft-clipper (`crest_match: true` / `clip_ceil`).
9. **Per-Velocity-Tier RMS Parity (`|tier_rms_delta| <= 2.20 dB` across active `Vel 1–60 / 61–90 / 91–110 / 111–127` quartiles)** — catches non-uniform SFZ velocity layers and non-linear velocity encoding; auto-solved by SFZ 160 ms per-key velocity-layer RMS normalization (`sfz_engine.rs`) + exact physics log-to-linear velocity calibration (`audio_midi_pro.py`).
10. **MIDI-Onset-to-Acoustic-Foot & Split-Chord Integrity (`|median_midi_foot_lag_ms| <= 18.0 ms` & `split_chord_late_count == 0`)** — sample-accurate (`hop_exact = hop / sr`) verification that polyphonic MIDI `note_on` events land on the true `10%–12%` acoustic rise foot of `stems_wet` (not pushed `+25..+65 ms` late by high knee thresholds) and contain zero unbroken-swell split-chord double-triggers; auto-solved by `audio_midi_pro.py:refine_polyphonic_midi_pro`.
11. **Rendered-Peak & 20 ms Swell Timing Parity (`|median_peak_lag_ms| <= 45.0 ms` & `|env_xcorr_lag_ms| <= 30.0 ms`)** — verifies that the rendered synth/instrument amplitude envelope blooms and peaks in lockstep with the original stem's acoustic swell (`10% → Peak`); auto-solved dynamically per song by `refine_gauntlet.py:refine_surge_knobs_on_slice` / `solve_surge_attack_to_wet_swell`.
12. **CQT Semitone Voicing & Rolled-Chord Stagger Preservation (`missed_pitch_bins <= 38%`, `wrong_pitch_bins <= 26%`, `rolled_chords_ge15ms` tracked)** — verifies full octave-aware chord voicing integrity across all 18 harmonic scale families and catches rolled/arpeggiated chord flattening or grace-note erasure (`UNIVERSAL_MUSICAL_PRIORS.md` Layers 1–2).
13. **Section Ultra-Low Sub & Low-Mid Mud Parity (`|delta_db| <= 5.0 dB` across active `15–35 / 35–60 / 60–100 / 100–160 / 160–350 Hz` bands at `16384`-pt `2.7 Hz`/bin resolution)** — catches octave-shifted sub-bass boom (`35–60 Hz`), stripped bass pluck definition (`160–350 Hz`), and section-level low-end mud hidden inside full-song averages (`UNIVERSAL_MUSICAL_PRIORS.md` Layer 4).
14. **HARD Gate — MIDI Harmonic Cleanliness, Polyphony Overflow & Unwrapped Tuning Coherence (`m2_clashes <= max(6, 5% notes)`, `max_sim_poly <= 12`, `|unwrapped_tuning_err_ct| <= 16 ct`)** — blocks dissonant minor-2nd semitone cluster explosions, chords stepping on each other across chord changes, and modulo-wrapped pitch-shift misfires; NEVER suppress gate exceptions with `except: pass`. Mandatory **Solo Split-Ear (`L=Orig Wet Stem`, `R=Rendered Stem`)** per stem + quick Solo Rendered check + Master Split-Ear are required before reporting any pass.
