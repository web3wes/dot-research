# `dot-research` — Audio-to-Editable-DAW Research, Methodology & MIDI Transcription Preview

`dot-research` is the public research mirror of the **dot** project: investigating how to invert finished stereo recordings into **genuinely editable DAW components** — 1-note-to-1-sound multi-track MIDI, dry instrument/wavetable patches, and explicit reversible FX/mixing parameters — without falling back on brittle black-box audio vocoders.

> **Research Preview Status & Beta Roadmap:** You can try our **full current per-track stem separation + polyphonic MIDI transcription stack (`transcribe.py`) right now** at 100% parity with our active research models (Release `v0.2.0-preview`). We are actively working toward an **official beta release once our full pipeline clears our target quality threshold on held-out blind testing**.
>
> **Safety & Provenance Notice:** This repository contains pure research methodology, benchmark builders, experimental records, DSP/ML Python code, Rust VST3/SFZ host code, 98 deterministic unit/physics contracts, and **neural transcription & dry-timbre checkpoints** (via GitHub Release `v0.2.0-preview` — strictly `float32` neural weights, `0` audio or MIDI files). It intentionally excludes all copyrighted commercial audio, commercial song recipes/MIDI derivatives, proprietary VST states/catalogs, and private blind-evaluation grading keys.

---

<a id="general-research-harness"></a>
## General Research Harness & Methodology (`v11` — Domain-Agnostic)

Looking for our **general, domain-agnostic AI research harness and methodology** (not audio-specific)? Start here:

- **Landing Page & Agent Copy-Paste Prompts:** [`methodology/README.md`](methodology/README.md)
- **Self-Contained Portable Kit (`v11`):** [`methodology/research-methodology-v11/`](methodology/research-methodology-v11/)

`research-methodology-v11/` is a standalone research operating system for single autonomous AI agents or multi-agent research teams (Coordinator, Independent `E6` Research Director, Blind Data Custodian, and Domain Specialists) working on hard scientific, engineering, modeling, or empirical problems in **any domain**. It bundles 8 core methodology specifications (`core/`), swappable agent role definitions (`roles/`), study/protocol/report/handoff templates (`templates/`), and zero-dependency Python 3.9+ enforcement tools (`tools/`: `sys.addaudithook` blind custody guard, `E6` two-phase blind boundary & SHA-256 verifier, `M=10` tie-preserving ECE calibration + reversible inferred-layer cut-out, and a 5-stage `verify_kit.py` self-test).

```bash
git clone https://github.com/web3wes/dot-research.git
cd dot-research/methodology/research-methodology-v11
python -I -B tools/verify_kit.py
```

---

## Try It Now — Choose Your Workflow (Research Preview)

Works out of the box on **Windows / macOS / Linux** (CPU, Apple MPS, or NVIDIA CUDA) with zero commercial DAW or VST plugins required. Pick whichever workflow fits your audio:

### Option A — Transcribe a Stem Directly (Fastest, Lightweight Install)

Best if you already have an instrument stem (keys, synth, guitar, bass, vocals, drums) or a 2–4 instrument stereo sub-mix:

```bash
git clone https://github.com/web3wes/dot-research.git
cd dot-research
pip install -r requirements.txt

# Polyphonic melodic stem -> MIDI
# First run auto-downloads `b4_tier2_zeeman_best.pt` (41.1 MB) from Release v0.2.0-preview and verifies SHA-256.
python transcribe.py path/to/your_stem.wav -o out.mid

# Optional: verify your local install end-to-end on synthetic stereo audio (CPU-safe):
python tests/test_transcribe_smoke.py
```

### Option B — Full Song → Per-Track Separated Stems + Per-Track MIDI (`--split-stems`)

Drop any full mixed song (`.mp3`, `.wav`, `.flac`, `.m4a`) and get **our exact current separation & transcription stack**:
- **Stages 0–3 Per-Track Separation:** 6-stem `BS-RoFormer-SW` → per-piece `MDX23C-DrumSep` (`kick`, `snare`, `toms`, `hh`, `crash`, `ride`, `residual`) + `Karaoke RoFormer` lead/backing vocals → Stage-2 neural per-track harmonic sub-splitting using our **`r71_h1_v8_6b` 64-D pitch-register-invariant dry-timbre encoder** + `torchfcpe` monophonic lead peeling → Stage-3 stereo/mono UVR drying (`wet == dry + fx_only`).
- **Full-Parity Per-Track Transcription:** `b4_tier2_zeeman` (`CausalEwald + NoPE + Zeeman-Huginn` + `v6_survival_bond`) with **unsplit-parent separator-free chord reconciliation** (`reconcile_sibling_notes_with_sepfree_parent`), **Layer-4 `< MIDI 29` sub-bass delegation**, **cross-stem Wiener bleed-subtracted drum transcription** (`transcribe_drums_pro`), pure-math acoustic hygiene, and audio-calibrated velocities.

```bash
pip install -r requirements-full.txt

# 1. Full song -> per-track wet/dry/FX WAV stems + per-track MIDI + combined DAW MIDI:
python transcribe.py path/to/full_song.mp3 --split-stems -o out_song/

# 2. Or split per-track WAV stems ONLY (skip MIDI transcription):
python transcribe.py path/to/full_song.mp3 --split-only -o out_song/
```

**Output layout from `--split-stems`:**
```text
out_song/
├── stems_wet/              # Per-track wet stereo WAVs (01_kick.wav, 02_snare.wav, 05_bass.wav, 06_guitar_lead.wav, ...)
├── stems_dry/              # Per-track dereverbed/de-echoed dry WAVs (wet == dry + fx_only)
├── stems_fx_only/          # Per-track isolated reverb/echo FX tails
├── stems_unsplit/          # Stage-0 unsplit drums.wav for cross-stem drum bleed cross-verification
├── midi/                   # Matching per-track MIDI for every stem (01_kick.mid, ..., 06_guitar_lead.mid, ...)
├── 00_drums_combined.mid   # Cross-bleed-subtracted full drum kit on GM channel 10
├── 00_all_tracks.mid       # Single DAW-ready multi-track MIDI (every stem on its own named track)
├── stage2_3_manifest.json  # Stage 0–3 split metadata, purity audit & exact conservation SNR
└── song_report.json        # Full provenance, parent-reconcile & per-stem transcription stats
```

> **Hardware & Auto-Download Note:** Stem-only transcription (`Option A`) runs cleanly on CPU and instantaneously on GPU. Full-song separation (`Option B`) auto-downloads both open-source `audio-separator` weights (`BS-RoFormer-SW`, `MDX23C-DrumSep`, `Karaoke RoFormer`, `UVR De-Echo`) and our verified `v0.2.0-preview` weights into `~/.cache/dot-research/models/` on first run (no 2.2 GB Music-CLAP download needed under default `r71_h1_v8_6b`). Works on CPU/MPS/CUDA; a GPU with `>= 8 GB` VRAM is strongly recommended for full songs.

### Common Modes & Flags

| Use Case | Command |
|---|---|
| **Full song → per-track stems + MIDI** | `python transcribe.py song.mp3 --split-stems -o out_song/` |
| **Full song → per-track stems only** | `python transcribe.py song.mp3 --split-only -o out_song/` |
| **Re-transcribe already-split stems** | `python transcribe.py --from-manifest out_song/stage2_3_manifest.json -o out_song/` |
| **Polyphonic melodic stem** (default `tier2_zeeman`) | `python transcribe.py keys.wav -o keys.mid` |
| **Compare models** (`tier2_zeeman`, `sepfree_6b`, or 100%-synthetic `b4_da_v3`) | `python transcribe.py keys.wav -o keys.mid --model b4_da_v3` |
| **Select Stage-2 backend** (`r71_h1_v8_6b` default, `r71_h1_v8`, `legacy_clap`) | `python transcribe.py song.mp3 --split-stems --stage2-backend r71_h1_v8 -o out/` |
| **Bass stem** (enables `< MIDI 29` sub-bass delegation + pluck-lock) | `python transcribe.py bass.wav -o bass.mid --is-bass` |
| **Detuned / varispeed stem** (auto-detects `A4` offset vs `440 Hz`) | `python transcribe.py tape_keys.wav -o keys.mid --auto-tune` |
| **Multi-track instrument clustering** (stereo pan + timbre embeddings) | `python transcribe.py stereo_duet.wav -o duet.mid --multi-track` |
| **Drum stem** (pure-DSP GM drums on channel 10, no PyTorch needed) | `python transcribe.py drums.wav -o drums.mid --mode drums` |
| **Clean any existing MIDI** against its reference WAV (no PyTorch needed) | `python transcribe.py stem.wav --clean-only --in-mid raw.mid -o clean.mid` |
| **Raw neural output** (skip acoustic ghost pruning to inspect raw `B4`) | `python transcribe.py keys.wav -o raw.mid --no-hygiene` |
| **Force CPU** or use a local checkpoint | `python transcribe.py keys.wav -o out.mid --device cpu --checkpoint path/to/model.pt` |

### Attached Checkpoints & Provenance (`v0.2.0-preview`)

All checkpoints are strictly `float32` neural weights auto-downloaded on demand from [Release `v0.2.0-preview`](https://github.com/web3wes/dot-research/releases/tag/v0.2.0-preview) with exact SHA-256 verification (zero audio/MIDI files stored; zero blind-evaluation leakage):

| Checkpoint | Size | Role | Provenance | SHA-256 (prefix) |
|---|---|---|---|---|
| `b4_tier2_zeeman_best.pt` | `41.1 MB` | **Default transcriber** (`StereoHarmNetV7Tier2`: `CausalEwald + NoPE + Zeeman-Huginn`) | Synthetic physics regimes + fine-tuned on non-redistributed train stems | `737c7723e25aa29b` |
| `b4_sepfree_6b_best.pt` | `39.6 MB` | Stage 6B Arm 3 separator-free & wide-chorus transcriber (`StereoHarmNetV7Universal`) | Synthetic physics regimes + fine-tuned on non-redistributed train stems | `701dca5e31b3c799` |
| `b4_da_pathc_v3_best.pt` | `39.6 MB` | Clean synthetic baseline (`--model b4_da_v3`) & Stage-2 note anchor (`ProdReal M50 = 0.914`) | **100% synthetic + open academic data** (`0` commercial audio) | `1c523eb2ad6534ee` |
| `h1_v8b_adj_best.pt` | `42.4 MB` | Frozen 92-key Stage-3.2A stereo core encoder for Stage-2 timbre clustering | **100% synthetic + open academic data** (`0` commercial audio) | `88ed40aee04b6570` |
| `h1_v8_step3_6b_best.pt` | `6.4 MB` | **Default Stage-2 timbre head** (`r71_h1_v8_6b`, pitch-register-invariant 64-D dry timbre) | Synthetic VST/catalog probes + fine-tuned on non-redistributed train stems | `00bff818b0f4952a` |
| `h1_v8_step3_full_best.pt` | `6.4 MB` | Clean synthetic Stage-2 timbre head (`--stage2-backend r71_h1_v8`) | **100% synthetic + open academic data** (`0` commercial audio) | `8e5db1fbb7eed4d0` |

- **Exact Hard Symmetries (Verified on All Models):** IEEE-754 `0.0` `c^0` gain invariance (`0.5x == 2.0x`), `0.0` `L <-> R` stereo swap equivariance, and `0` digital-silence / reverb-rest / noise-percussion false positives.
- **Default Decoder (`v6_survival_bond`) + Acoustic Hygiene:** Combines the G08 living survival-threshold sustained-bond decoder with pure-math `audio_midi_pro.py` hygiene (formant-inverted overtone lock, coprime `H2/H3` checks, `+50 ct` Hann-DFT Rayleigh saddle-valley pruning for wide-chorused synths, Gate-14 decaying tail trim, and narrowband audio-locked velocity calibration).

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
| **Standalone Transcription & Split CLI** | Stem-in→MIDI-out (`b4_tier2_zeeman` default + `v6_survival_bond` + acoustic hygiene; `b4_da_v3` clean synthetic option) OR full-song `--split-stems` / `--split-only` per-track WAV stems + per-track MIDI | [`transcribe.py`](transcribe.py), [`requirements.txt`](requirements.txt), [`requirements-full.txt`](requirements-full.txt) |
| **Methodology & Blind Governance (`v11`)** | Evidence preservation, perceptual synthesis, blind custody guards, E6 governance checks, calibration tools | [`methodology/research-methodology-v11/`](methodology/research-methodology-v11/) |
| **Research Trajectory & Learnings** | Cumulative catalog of hits, falsifications, retired directions (`G01`–`G08`), and cross-song zero-recipe audits | [`research/LEARNINGS.md`](research/LEARNINGS.md), [`research/RESEARCH_SNAPSHOT.md`](research/RESEARCH_SNAPSHOT.md), [`research/G08_RESEARCH_RECORD.md`](research/G08_RESEARCH_RECORD.md) |
| **Exact Separable 2D JTFS + 7-Fiber Residuals** | Separable batched 2D Joint Time–Frequency Scattering (`1.06e-7` parity vs. brute-force 2D `ifft2`, `8–23x` faster) capturing causal attack sharpness & modulation texture | [`dsp_synthesis/acoustic_fiber_jtfs.py`](dsp_synthesis/acoustic_fiber_jtfs.py) |
| **Spinor / Symmetry-Exact Polyphonic Transcription (`B4`)** | Exact degree-`0` gain invariance (`c^0`), L↔R stereo equivariance, SU(2) / Möbius / Zeeman / Poincaré blocks, and survival-bond decoding | [`dsp_synthesis/tier2_spinor_audio_blocks.py`](dsp_synthesis/tier2_spinor_audio_blocks.py), [`dsp_synthesis/b4_tier2_model.py`](dsp_synthesis/b4_tier2_model.py) |
| **Pure-Math MIDI Acoustic Hygiene** | Formant-inverted overtone lock (e.g., Harmon-muted brass where `H2/H3 > H1`), coprime `H2/H3` verification, and `+50 ct` Hann-DFT Rayleigh saddle-valley unimodal pruning for wide-chorused synths | [`dsp_synthesis/audio_midi_pro.py`](dsp_synthesis/audio_midi_pro.py), [`dsp_synthesis/hybrid_b4_step3_bridge.py`](dsp_synthesis/hybrid_b4_step3_bridge.py) |
| **Multi-Pitch Source–Filter Wavetable Deconvolution** | Solves `log\|X_n(k f_0)\| = a_n + S(k) + H(log f)` across `1/3`-oct log knots with Frisch–Waugh within-note centering, held-out pitch CV, and passband-only deconvolution to synthesize editable Surge XT `.fxp` patches | [`dsp_synthesis/surge_wavetable_creator.py`](dsp_synthesis/surge_wavetable_creator.py) |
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
├── requirements.txt                   # Minimal cross-platform Python deps for stem transcription
├── requirements-full.txt              # Full deps for `--split-stems` / `--split-only` per-track separation + MIDI
├── transcribe.py                      # Standalone stem transcription & full-song split+transcribe CLI
├── tests/                             # CPU-safe end-to-end install smoke tests (`test_transcribe_smoke.py`)
├── methodology/                       # v11 research methodology kit, perceptual synthesis, & blind custody
├── research/                          # R71-Branch-G learnings, snapshots, G08 record, benchmark builders & study code
├── pipeline/                          # Stage 0–4 separation, dynamic splitting, drying & handoff orchestration
├── dsp_synthesis/                     # Core DSP, JTFS, Spinor/B4 transcription, source–filter WT, QA & 98 contracts
└── rust_host/                         # Headless Rust VST3 / SFZ offline clip renderer
```

---

## Quick Orientation for Collaborators

1. **Try transcription immediately:** `pip install -r requirements.txt && python transcribe.py your_stem.wav -o out.mid`
2. **Read the methodology & empirical lessons:**
   - [`methodology/research-methodology-v11/README.md`](methodology/research-methodology-v11/README.md)
   - [`research/LEARNINGS.md`](research/LEARNINGS.md) & [`research/G08_RESEARCH_RECORD.md`](research/G08_RESEARCH_RECORD.md)
3. **Explore the standalone math / DSP modules (pure Python + NumPy/SciPy/PyTorch, no commercial plugins required):**
   - `dsp_synthesis/acoustic_fiber_jtfs.py` — separable 2D JTFS + 7-fiber residual
   - `dsp_synthesis/tier2_spinor_audio_blocks.py` — `c^0` & L↔R invariant spinor neural layers
   - `dsp_synthesis/audio_midi_pro.py` — coprime harmonic verification, formant-inverted overtone lock, & chorused saddle-valley `m2` pruning
   - `dsp_synthesis/surge_wavetable_creator.py` — multi-pitch source–filter wavetable deconvolution
   - `dsp_synthesis/true_mix_residual_bridge.py` — Stokes/Poincaré stereo + Bark + CQT60 + modulation bridge
4. **Verify the methodology kit tools:**
   ```bash
   python methodology/research-methodology-v11/tools/verify_kit.py
   ```
5. **Build the headless Rust VST3/SFZ host (optional, requires Rust toolchain):**
   ```bash
   cd rust_host && cargo build --release
   ```

> **Note on Full-Pipeline Scripts:** Beyond standalone `transcribe.py`, the full song-inversion orchestrators (`pipeline/run_song_pipeline.py`, `dsp_synthesis/render_handoff.py`) assume locally downloaded open-source checkpoints (e.g., BS-RoFormer, MDX23C-DrumSep, Surge XT) and environment-configured paths (`<DOT_WORKSPACE>`, `<USER_DOCUMENTS>` placeholders replace local machine paths).

---

## Honest Current Limits & Open Research Problems

- **Preview Model Scope (`b4_tier2_zeeman` / `b4_da_v3`):** Both the default `b4_tier2_zeeman` (`CausalEwald + NoPE + Zeeman-Huginn`) and the 100%-synthetic `b4_da_v3` baseline (`ProdReal M50 = 0.914`) generalize strongly on clean and FX-wet isolated stems, while heavily chorused real analog synths (`±30 ct` stereo chorus), high-register formant-inverted horns (`F6+`), dense unseparated full mixes, and sub-`A0` (`< MIDI 21`) sub-bass remain active work ahead of our official beta.
- **Heavily Chorused Polyphonic Beds (`±30 ct` stereo chorus):** Pure Hann-DFT `+50 ct` saddle-valley pruning removes most unimodal split-bin ghosts while preserving real `Maj7`/`add9` rubs, but onset-simultaneous neural decoder ghosts inside dense chorused stereo pads remain an active research frontier.
- **Out-of-Catalog Acoustic Timbres:** Multi-pitch source–filter wavetable deconvolution closes much of the gap for resonant/formant-inverted leads (e.g., Harmon-muted brass) when no catalog preset exists, but non-stationary breath/reed attack transients and transient-rich electronic drums remain open for generative/controllable synthesis.
- **Varispeed / Tape-Detuned Boundary Quantization:** Songs pitched near `±50 ct` off `A4 = 440 Hz` benefit from `--auto-tune` or `--tune-cents` before neural inference.
- **Separator Bleed vs. Separator-Free Joint Scenes:** Stage-2 separation purity still gates downstream transcription quality on heavily fused arrangements; separator-free joint-scene transcription and unsplit-parent reconciliation remain active work.

---

## License & Citations

Released under the **MIT License** ([`LICENSE`](LICENSE)). See [`CITATIONS.md`](CITATIONS.md) for full academic and open-source attributions.
