# `dot-research` — Audio-to-Editable-DAW Research, Methodology & DSP Code

`dot-research` is the public research mirror of the **dot** project: investigating how to invert finished stereo recordings into **genuinely editable DAW components** — 1-note-to-1-sound multi-track MIDI, dry instrument/wavetable patches, and explicit reversible FX/mixing parameters — without falling back on brittle black-box audio vocoders.

> **Scope & Safety Notice:** This repository contains **pure research methodology, benchmark builders, experimental records, DSP/ML Python code, Rust VST3/SFZ host code, and 98 deterministic unit/physics contracts**. It intentionally excludes all copyrighted commercial audio, commercial song recipes/MIDI derivatives, proprietary VST states/catalogs, trained neural checkpoints, and private blind-evaluation grading keys.

---

## Core Research Principles

1. **Preserve the Evidence (`methodology/research-methodology-v11/core/01_EVIDENCE_PRESERVATION.md`):**
   Keep native stereo channels, phase, relative gain, timing, faint tails, and uncertainty individually addressable. Never replace the only observation path with pooling, averaging, normalization, or a single summary score that flattens distinct failure modes.
2. **Synthesize Complementary Modes of Perception (`methodology/METHODOLOGY_PERCEPTUAL_SYNTHESIS.md`):**
   Combine orthogonal projections of the same recording (time–frequency, JTFS attack/modulation fibers, unwrapped log-frequency tuning, Stokes/Poincaré stereo polarization, Zwicker Bark masking residuals, and narrowband coprime harmonic ratios) via exact residual chaining and per-axis constraints rather than averaging.
3. **Separate Representation, Observer, Decision, and Grading (`methodology/research-methodology-v11/`):**
   Keep blind evaluation grading/pairing keys strictly outside inference code (`methodology/CUSTODIAN_PROTOCOL.md`), enforce pre-registered falsifiable predictions, and verify every physics invariant with deterministic contracts before running expensive renders.
4. **Reversible Inferred Layer (`methodology/METHODOLOGY_PERCEPTUAL_SYNTHESIS_P8.md`):**
   Track locally masked or inferred events separately (`measured` vs. `inferred` vs. `abstained`) on an additive cut-out layer so inference never silently corrupts cleanly measured audio.

---

## Key Technical Ideas & Where to Find Them

| Research Area | Core Method / Physics | Code & Docs |
|---|---|---|
| **Methodology & Blind Governance (`v11`)** | Evidence preservation, perceptual synthesis, blind custody guards, E6 governance checks, calibration tools | [`methodology/research-methodology-v11/`](methodology/research-methodology-v11/) |
| **Research Trajectory & Learnings** | Cumulative catalog of hits, falsifications, retired directions (`G01`–`G08`), and cross-song zero-recipe audits | [`research/LEARNINGS.md`](research/LEARNINGS.md), [`research/RESEARCH_SNAPSHOT.md`](research/RESEARCH_SNAPSHOT.md), [`research/G08_RESEARCH_RECORD.md`](research/G08_RESEARCH_RECORD.md) |
| **Exact Separable 2D JTFS + 7-Fiber Residuals** | Separable batched 2D Joint Time–Frequency Scattering (`1.06e-7` parity vs. brute-force 2D `ifft2`, `8–23x` faster) capturing causal attack sharpness & modulation texture | [`dsp_synthesis/acoustic_fiber_jtfs.py`](dsp_synthesis/acoustic_fiber_jtfs.py) |
| **Spinor / Symmetry-Exact Polyphonic Transcription (`B4`)** | Exact degree-`0` gain invariance (`c^0`), L↔R stereo equivariance, SU(2) / Möbius / Zeeman / Poincaré blocks, and survival-bond decoding | [`dsp_synthesis/tier2_spinor_audio_blocks.py`](dsp_synthesis/tier2_spinor_audio_blocks.py), [`dsp_synthesis/b4_tier2_model.py`](dsp_synthesis/b4_tier2_model.py) |
| **Pure-Math MIDI Acoustic Hygiene** | Formant-inverted overtone lock (e.g., Harmon-muted brass where `H2/H3 > H1`), coprime `H2/H3` verification, and `+50 ct` Hann-DFT Rayleigh saddle-valley unimodal pruning for wide-chorused synths | [`dsp_synthesis/audio_midi_pro.py`](dsp_synthesis/audio_midi_pro.py), [`dsp_synthesis/hybrid_b4_step3_bridge.py`](dsp_synthesis/hybrid_b4_step3_bridge.py) |
| **Multi-Pitch Source–Filter Wavetable Deconvolution** | Solves `log|X_n(k f_0)| = a_n + S(k) + H(log f)` across `1/3`-oct log knots with Frisch–Waugh within-note centering, held-out pitch CV, and passband-only deconvolution to synthesize editable Surge XT `.fxp` patches | [`dsp_synthesis/surge_wavetable_creator.py`](dsp_synthesis/surge_wavetable_creator.py) |
| **Stereo Polarization & Odd-Symmetric FIR Width Matching** | Zero-phase / odd-symmetric `769`-tap Hann-precompensated stereo-width FIR (`0.000 dB` Stokes `S1` skew), Stokes `S1/S2/S3` polarization bridge, and differentiable GPU channel strip | [`dsp_synthesis/fx_chains.py`](dsp_synthesis/fx_chains.py), [`dsp_synthesis/true_mix_residual_bridge.py`](dsp_synthesis/true_mix_residual_bridge.py), [`dsp_synthesis/ddsp_joint_optimizer.py`](dsp_synthesis/ddsp_joint_optimizer.py) |
| **24-Modality Deep Perception & 10-Category Mix QA** | Contiguous `100%` full-song 16 s tile + 4 s rolling analysis, unwrapped `±650 ct` tuning, Bark masking residual, Gate 12/14/H1/H3/D1/D2, and MIDI-truth `training_admission_v2` | [`dsp_synthesis/audio_diagnostics_pro.py`](dsp_synthesis/audio_diagnostics_pro.py), [`dsp_synthesis/mix_audit.py`](dsp_synthesis/mix_audit.py), [`dsp_synthesis/AUDIO_DIAGNOSTIC_MODALITIES.md`](dsp_synthesis/AUDIO_DIAGNOSTIC_MODALITIES.md) |
| **7-Fiber Fault Attribution & Unison Collision Verification** | Separates MIDI note errors, patch timbre mismatches, FX space deficits, and repeat-render oscillator phase variance before escalating | [`dsp_synthesis/fault_attribution.py`](dsp_synthesis/fault_attribution.py) |
| **Stage 0–4 Separation & Dynamic Instrument Splitting** | Adaptive drum clustering + residual conservation, Bregman-guarded neural sub-splitting (`float64` fold conservation), and stereo/mono drying | [`pipeline/`](pipeline/) |
| **Headless Native Rust VST3 / SFZ Render Host** | Local HTTP/SSE offline clip renderer (`--headless` null-audio mode, zero WASAPI lock) for deterministic VST3 & SFZ rendering | [`rust_host/`](rust_host/) |
| **98 Deterministic Pre-Flight Contracts** | Self-contained synthetic physics & regression verification suite covering every invariant above | [`dsp_synthesis/tests/test_pipeline_contracts.py`](dsp_synthesis/tests/test_pipeline_contracts.py) |

---

## Repository Map

```text
dot-research/
├── README.md
├── LICENSE                            # MIT License
├── CITATIONS.md                       # Full upstream academic & open-source attributions
├── methodology/                       # v11 research methodology kit, perceptual synthesis, & blind custody
├── research/                          # R71-Branch-G learnings, snapshots, G08 record, benchmark builders & study code
├── pipeline/                          # Stage 0–4 separation, dynamic splitting, drying & handoff orchestration
├── dsp_synthesis/                     # Core DSP, JTFS, Spinor/B4 transcription, source–filter WT, QA & 98 contracts
└── rust_host/                         # Headless Rust VST3 / SFZ offline clip renderer
```

---

## Quick Orientation for Collaborators

1. **Read the methodology & empirical lessons first:**
   - [`methodology/research-methodology-v11/README.md`](methodology/research-methodology-v11/README.md)
   - [`research/LEARNINGS.md`](research/LEARNINGS.md) & [`research/G08_RESEARCH_RECORD.md`](research/G08_RESEARCH_RECORD.md)
2. **Explore the standalone math / DSP modules (pure Python + NumPy/SciPy/PyTorch, no commercial plugins required):**
   - `dsp_synthesis/acoustic_fiber_jtfs.py` — separable 2D JTFS + 7-fiber residual
   - `dsp_synthesis/tier2_spinor_audio_blocks.py` — `c^0` & L↔R invariant spinor neural layers
   - `dsp_synthesis/audio_midi_pro.py` — coprime harmonic verification, formant-inverted overtone lock, & chorused saddle-valley `m2` pruning
   - `dsp_synthesis/surge_wavetable_creator.py` — multi-pitch source–filter wavetable deconvolution
   - `dsp_synthesis/true_mix_residual_bridge.py` — Stokes/Poincaré stereo + Bark + CQT60 + modulation bridge
3. **Verify the methodology kit tools:**
   ```bash
   python methodology/research-methodology-v11/tools/verify_kit.py
   ```
4. **Build the headless Rust VST3/SFZ host (optional, requires Rust toolchain):**
   ```bash
   cd rust_host && cargo build --release
   ```

> **Note on External Dependencies & Paths:** Some end-to-end orchestrator scripts (`pipeline/run_song_pipeline.py`, `dsp_synthesis/render_handoff.py`) assume locally downloaded open-source checkpoints (e.g., BS-RoFormer, MDX23C-DrumSep, Surge XT) and environment-configured paths (`<DOT_WORKSPACE>`, `<USER_DOCUMENTS>` placeholders replace local machine paths). All pure-DSP and synthetic benchmark modules can be inspected and adapted directly without proprietary plugins.

---

## Honest Current Limits & Open Research Problems

- **Heavily Chorused Polyphonic Beds (`±30 ct` stereo chorus):** Pure Hann-DFT `+50 ct` saddle-valley pruning removes most unimodal split-bin ghosts while preserving real `Maj7`/`add9` rubs, but onset-simultaneous neural decoder ghosts inside dense chorused stereo pads remain an active research frontier.
- **Out-of-Catalog Acoustic Timbres:** Multi-pitch source–filter wavetable deconvolution closes much of the gap for resonant/formant-inverted leads (e.g., Harmon-muted brass) when no catalog preset exists, but non-stationary breath/reed attack transients and transient-rich electronic drums remain open for generative/controllable synthesis (e.g., flow-matching / physical-control drum models).
- **Varispeed / Tape-Detuned Boundary Quantization:** Songs pitched near `±50 ct` off `A4 = 440 Hz` require consistent per-section tuning coordinates and baseline pitch-bend preservation across every downstream calibration pass.
- **Separator Bleed vs. Separator-Free Joint Scenes:** Stage-2 separation purity still gates downstream transcription quality on heavily fused arrangements; separator-free joint-scene transcription and unsplit-parent reconciliation remain active work.

---

## License & Citations

Released under the **MIT License** ([`LICENSE`](LICENSE)). See [`CITATIONS.md`](CITATIONS.md) for full academic and open-source attributions.
