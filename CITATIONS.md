# Citations & Upstream Attributions

This research repository builds on foundational work in harmonic signal processing, time–frequency scattering, psychoacoustics, music information retrieval, differentiable DSP, and open-source audio tooling. If you build on parts of this codebase, please cite the relevant original authors below.

---

## 1. Signal Processing, Scattering & Harmonic Geometry

- **Joint Time–Frequency Scattering (JTFS):**
  - J. Andén, V. Lostanlen, and S. Mallat, *"Joint Time–Frequency Scattering,"* IEEE Transactions on Signal Processing, vol. 67, no. 14, pp. 3704–3718, 2019. (Implemented via exact separable batched 2D FFT/IFFT in `dsp_synthesis/acoustic_fiber_jtfs.py`.)
  - S. Mallat, *"Group Invariant Scattering,"* Communications on Pure and Applied Mathematics, vol. 65, no. 10, pp. 1331–1398, 2012.
- **Frisch–Waugh–Lovell Theorem (Within-Note Source–Filter Centering):**
  - R. Frisch and F. V. Waugh, *"Partial Time Regressions as Compared with Individual Trends,"* Econometrica, vol. 1, no. 4, pp. 387–401, 1933.
  - M. C. Lovell, *"Seasonal Adjustment of Economic Time Series and Multiple Regression Analysis,"* JASA, vol. 58, no. 304, pp. 993–1010, 1963. (Used for multi-pitch source–filter wavetable deconvolution in `dsp_synthesis/surge_wavetable_creator.py`.)
- **Source–Filter Acoustic Decomposition:**
  - G. Fant, *Acoustic Theory of Speech Production*, Mouton, 1960.
- **Stokes Parameters, Poincaré Sphere & SU(2) Stereo Polarization Geometry:**
  - G. G. Stokes, *"On the Composition and Resolution of Streams of Polarized Light from Different Sources,"* Transactions of the Cambridge Philosophical Society, vol. 9, pp. 399–416, 1852.
  - H. Poincaré, *Théorie mathématique de la lumière*, vol. 2, Georges Carré, 1892. (Used for true-stereo phase/width/chirality diagnostics and SU(2) spinor blocks in `dsp_synthesis/true_mix_residual_bridge.py`, `dsp_synthesis/fx_chains.py`, and `dsp_synthesis/tier2_spinor_audio_blocks.py`.)
- **Orthogonal Procrustes Alignment:**
  - P. H. Schönemann, *"A Generalized Solution of the Orthogonal Procrustes Problem,"* Psychometrika, vol. 31, no. 1, pp. 1–10, 1966.
- **Coupled-Oscillator Phase Coherence & Survival-Threshold Dynamics:**
  - Y. Kuramoto, *Chemical Oscillations, Waves, and Turbulence*, Springer, 1984.
  - Project-89 / Coherence-Lattice inspiration for thresholded harmonic survival-bond decoding concepts (`dsp_synthesis/b4_tier2_model.py`, `research/G08_RESEARCH_RECORD.md`).
- **Spinor / Möbius Geometric Neural Blocks:**
  - Architectural inspiration from spinor / Möbius loop formulations adapted into causal, gain-invariant (`c^0`) and L↔R symmetry-preserving audio layers (`dsp_synthesis/tier2_spinor_audio_blocks.py`).

---

## 2. Psychoacoustics, Auditory Scene Analysis & Polyphonic Transcription

- **Computational Auditory Scene Analysis (CASA):**
  - A. S. Bregman, *Auditory Scene Analysis: The Perceptual Organization of Sound*, MIT Press, 1990.
  - D. Wang and G. J. Brown (Eds.), *Computational Auditory Scene Analysis: Principles, Algorithms, and Applications*, Wiley-IEEE Press, 2006.
- **Bark Scale & Zwicker Perceptual Masking / Spreading:**
  - E. Zwicker and H. Fastl, *Psychoacoustics: Facts and Models*, Springer, 1999.
- **Multi-F0, Harmonic Structure & Constant-Q Representations:**
  - A. Klapuri, *"Multiple Fundamental Frequency Estimation by Summing Harmonic Amplitudes,"* ISMIR, 2006.
  - C. Schörkhuber and A. Klapuri, *"Constant-Q Transform Toolbox for Music Processing,"* SMC, 2010.
  - B. McFee et al., *librosa: Audio and Music Signal Analysis in Python*, SciPy, 2015.
- **Differentiable Digital Signal Processing (DDSP):**
  - J. Engel, L. Hantrakul, C. Gu, and A. Roberts, *"DDSP: Differentiable Digital Signal Processing,"* ICLR, 2020. (`dsp_synthesis/ddsp_joint_optimizer.py`.)
- **Cross-Domain Similarity Local Scaling (CSLS) Anti-Hubness Retrieval:**
  - A. Conneau, G. Lample, M. Ranzato, L. Denoyer, and H. Jégou, *"Word Translation Without Parallel Data,"* ICLR, 2018. (`dsp_synthesis/step3_timbre_index.py`.)

---

## 3. Upstream Open-Source Audio Models & Frameworks (Referenced, Not Bundled)

- **BS-RoFormer (6-Stem Separation):**
  - W.-T. Lu, J.-C. Wang, Q. Kong, and Y.-N. Hung, *"Music Source Separation with Band-Split RoPE Transformer,"* ICASSP, 2024.
- **MDX23C-DrumSep & Mel-Band RoFormer Karaoke:**
  - Open-source community music-source-separation checkpoints (Aufr33 / Viperx / ZFTurbo *Music-Source-Separation-Training*).
- **MERT (Music Understanding Representation):**
  - Y. Li et al., *"MERT: Acoustic Music Understanding Model with Large-Scale Self-Supervised Training,"* ICLR, 2024.
- **CLAPSep & Query-Bandit (Banquet):**
  - H. Ma et al., *"CLAPSep: Leveraging Contrastive Pre-trained Models for Multi-Modal Query-Conditioned Target Sound Extraction,"* 2024.
  - K. Watcharasupat and A. Lerch, *"A Generalized Bandsplit Neural Network for Cinematic Audio Source Separation (Banquet),"* 2024.
- **Surge XT (Open-Source GPLv3 Hybrid Synthesizer):**
  - Surge Synth Team, https://surge-synthesizer.github.io/ (Interfaced externally via VST3 & `.fxp` wavetable patch synthesis in `dsp_synthesis/surge_wavetable_creator.py` and `rust_host/`.)
- **sfizz (Open-Source SFZ Sampler), PyTorch, SciPy, NumPy, Pedalboard (Spotify), mido, pyloudnorm, FFmpeg.**
