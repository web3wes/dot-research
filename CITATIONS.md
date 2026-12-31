# Citations & Upstream Attributions

This research repository builds on foundational work in harmonic signal processing, time–frequency scattering, psychoacoustics, music information retrieval, geometric deep learning, differentiable DSP, and open-source audio tooling. Peer-reviewed foundations and conceptual/open-source inspirations are separated explicitly below so provenance stays transparent. If you build on parts of this codebase, please cite the relevant original authors.

---

## 1. Signal Processing, Spectral Resolution & Harmonic Geometry

- **Joint Time–Frequency Scattering (JTFS) & Morlet Wavelets:**
  - J. Andén, V. Lostanlen, and S. Mallat, *"Joint Time–Frequency Scattering,"* IEEE Transactions on Signal Processing, vol. 67, no. 14, pp. 3704–3718, 2019. (Implemented via exact separable batched 2D FFT/IFFT in `dsp_synthesis/acoustic_fiber_jtfs.py`.)
  - S. Mallat, *"Group Invariant Scattering,"* Communications on Pure and Applied Mathematics, vol. 65, no. 10, pp. 1331–1398, 2012.
  - J. Morlet, G. Arens, E. Fourgeau, and D. Giard, *"Wave Propagation and Sampling Theory,"* Geophysics, vol. 47, no. 2, pp. 203–236, 1982; A. Grossmann and J. Morlet, *"Decomposition of Hardy Functions into Square Integrable Wavelets of Constant Shape,"* SIAM J. Math. Anal., vol. 15, no. 4, pp. 723–736, 1984.
- **Rayleigh Resolution Criterion & Hann-Window DFT Mainlobe Theory:**
  - Lord Rayleigh, *"Investigations in Optics, with Special Reference to the Spectroscope,"* Philosophical Magazine, ser. 5, vol. 8, pp. 261–274, 1879.
  - F. J. Harris, *"On the Use of Windows for Harmonic Analysis with the Discrete Fourier Transform,"* Proceedings of the IEEE, vol. 66, no. 1, pp. 51–83, 1978. (Used for the `+50 ct` Hann-DFT Rayleigh saddle-valley unimodal minor-2nd pruner on wide-chorused stereo synths in `dsp_synthesis/audio_midi_pro.py`.)
- **Frisch–Waugh–Lovell Theorem (Within-Note Source–Filter Centering):**
  - R. Frisch and F. V. Waugh, *"Partial Time Regressions as Compared with Individual Trends,"* Econometrica, vol. 1, no. 4, pp. 387–401, 1933.
  - M. C. Lovell, *"Seasonal Adjustment of Economic Time Series and Multiple Regression Analysis,"* JASA, vol. 58, no. 304, pp. 993–1010, 1963. (Used for multi-pitch source–filter wavetable deconvolution in `dsp_synthesis/surge_wavetable_creator.py`.)
- **Source–Filter Acoustic Decomposition & Real Cepstrum:**
  - G. Fant, *Acoustic Theory of Speech Production*, Mouton, 1960.
  - B. P. Bogert, M. J. R. Healy, and J. W. Tukey, *"The Quefrency Alanysis of Time Series for Echoes: Cepstrum, Pseudo-Autocovariance, Cross-Cepstrum and Saphe Cracking,"* Proc. Symp. Time Series Analysis, pp. 209–243, 1963.
- **Stokes Parameters, Poincaré Sphere & SU(2) Stereo Polarization Geometry:**
  - G. G. Stokes, *"On the Composition and Resolution of Streams of Polarized Light from Different Sources,"* Transactions of the Cambridge Philosophical Society, vol. 9, pp. 399–416, 1852.
  - H. Poincaré, *Théorie mathématique de la lumière*, vol. 2, Georges Carré, 1892. (Used for true-stereo phase/width/chirality diagnostics and SU(2) spinor blocks in `dsp_synthesis/true_mix_residual_bridge.py`, `dsp_synthesis/fx_chains.py`, and `dsp_synthesis/tier2_spinor_audio_blocks.py`.)
- **Analytic Signal, Hilbert Transform & Odd-Symmetric FIR Design:**
  - D. Gabor, *"Theory of Communication,"* Journal of the Institution of Electrical Engineers, vol. 93, no. 26, pp. 429–457, 1946. (Used in zero-phase/odd-symmetric stereo-width FIR and analytic envelope analysis in `dsp_synthesis/fx_chains.py`.)
- **Orthogonal Procrustes Alignment:**
  - P. H. Schönemann, *"A Generalized Solution of the Orthogonal Procrustes Problem,"* Psychometrika, vol. 31, no. 1, pp. 1–10, 1966. (Used for metric-preserving cross-space timbre alignment in `dsp_synthesis/step3_timbre_index.py`.)
- **Coupled-Oscillator Phase Coherence:**
  - Y. Kuramoto, *Chemical Oscillations, Waves, and Turbulence*, Springer, 1984.
- **Wiener Masking, KL-NMF & Harmonic–Percussive Separation (HPSS):**
  - N. Wiener, *Extrapolation, Interpolation, and Smoothing of Stationary Time Series*, MIT Press, 1949. (Cross-stem drum bleed subtraction in `dsp_synthesis/audio_midi_pro.py` and `transcribe.py`.)
  - D. D. Lee and H. S. Seung, *"Learning the Parts of Objects by Non-Negative Matrix Factorization,"* Nature, vol. 401, pp. 788–791, 1999; C. Févotte, N. Bertin, and J.-L. Durrieu, *"Nonnegative Matrix Factorization with the Itakura–Saito Divergence: With Application to Music Analysis,"* Neural Computation, vol. 21, no. 3, pp. 793–830, 2009.
  - D. Fitzgerald, *"Harmonic/Percussive Separation Using Median Filtering,"* Proc. Int. Conf. Digital Audio Effects (DAFx), 2010. (`pipeline/stage2_neural_splitter.py`.)
- **Welch Spectral Estimation, Time–Frequency Reassignment & Synchrosqueezing:**
  - P. D. Welch, *"The Use of Fast Fourier Transform for the Estimation of Power Spectra,"* IEEE Trans. Audio and Electroacoustics, vol. 15, no. 2, pp. 70–73, 1967. (`dsp_synthesis/mix_audit.py`, `dsp_synthesis/audio_diagnostics_pro.py`.)
  - K. Kodera, R. Gendrin, and C. de Villedary, *"Analysis of Time-Varying Signals with Small BT Values,"* IEEE Trans. ASSP, 1978; F. Auger and P. Flandrin, *"Improving the Readability of Time–Frequency and Time–Scale Representations by the Reassignment Method,"* IEEE TSP, vol. 43, no. 5, pp. 1068–1089, 1995; I. Daubechies, J. Lu, and H.-T. Wu, *"Synchrosqueezed Wavelet Transforms: An Empirical Mode Decomposition-Like Tool,"* Applied and Computational Harmonic Analysis, vol. 30, no. 2, pp. 243–261, 2011. (`pipeline/general_separator/reassigned_harmonics.py`, `dsp_synthesis/AUDIO_DIAGNOSTIC_MODALITIES.md`.)
- **Robust Losses & Unsupervised Clustering:**
  - P. J. Huber, *"Robust Estimation of a Location Parameter,"* Annals of Mathematical Statistics, vol. 35, no. 1, pp. 73–101, 1964.
  - J. H. Ward Jr., *"Hierarchical Grouping to Optimize an Objective Function,"* JASA, vol. 58, no. 301, pp. 236–244, 1963; P. J. Rousseeuw, *"Silhouettes: A Graphical Aid to the Interpretation and Validation of Cluster Analysis,"* J. Comput. Appl. Math., vol. 20, pp. 53–65, 1987; S. P. Lloyd, *"Least Squares Quantization in PCM,"* IEEE Trans. Inf. Theory, vol. 28, no. 2, pp. 129–137, 1982.

---

## 2. Geometric Deep Learning, Recurrent-Depth Architectures & Representation Learning

- **Ewald Near-/Far-Field Summation & Landau–Lifshitz–Gilbert Damping** (`CausalEwaldAudioAttention` in `dsp_synthesis/tier2_spinor_audio_blocks.py` and `dsp_synthesis/b4_tier2_model.py`):
  - P. P. Ewald, *"Die Berechnung optischer und elektrostatischer Gitterpotentiale,"* Annalen der Physik, vol. 369, no. 3, pp. 253–287, 1921.
  - L. D. Landau and E. M. Lifshitz, *"On the Theory of the Dispersion of Magnetic Permeability in Ferromagnetic Bodies,"* Phys. Z. Sowjetunion, vol. 8, pp. 153–169, 1935; T. L. Gilbert, *"A Phenomenological Theory of Damping in Ferromagnetic Materials,"* IEEE Trans. Magnetics, vol. 40, no. 6, pp. 3443–3449, 2004.
- **Rotary Position Embedding (RoPE) & Zero-Frequency NoPE Length Extrapolation:**
  - J. Su, M. Ahmed, Y. Lu, S. Pan, W. Bo, and Y. Liu, *"RoFormer: Enhanced Transformer with Rotary Position Embedding,"* Neurocomputing, vol. 568, 2024 (arXiv:2104.09864).
  - A. Kazemnejad, I. Padhi, K. Natesan Ramamurthy, P. Das, and S. Reddy, *"The Impact of Positional Encoding on Length Generalization in Transformers,"* NeurIPS, 2023.
- **Zeeman Anchoring & Huginn Recurrent-Depth Latent Reasoning** (`ZeemanHuginnAudioLoop` in `dsp_synthesis/tier2_spinor_audio_blocks.py` and `dsp_synthesis/b4_tier2_model.py`):
  - P. Zeeman, *"On the Influence of Magnetism on the Nature of the Light Emitted by a Substance,"* Philosophical Magazine, ser. 5, vol. 43, pp. 226–239, 1897.
  - J. Geiping, S. McLeish, N. Jain, J. Kirchenbauer, S. Singh, B. R. Bartoldson, B. Kailkhura, A. Bhatele, and T. Goldstein, *"Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach,"* arXiv:2502.05171, 2025.
- **Conformal Möbius Gyrovector & Hyperbolic Poincaré Ball Geometry** (`conformal_mobius_step`, `PoincareLLBPurityHead` in `dsp_synthesis/tier2_spinor_audio_blocks.py`):
  - A. A. Ungar, *Analytic Hyperbolic Geometry and Albert Einstein's Special Theory of Relativity*, World Scientific, 2008.
  - O.-E. Ganea, G. Bécigneul, and T. Hofmann, *"Hyperbolic Neural Networks,"* NeurIPS, 2018.
- **Born Rule & Löwdin Symmetric Orthogonalization** (`ChiralStereoAttention2x2` matrix attention in `dsp_synthesis/tier2_spinor_audio_blocks.py`):
  - M. Born, *"Zur Quantenmechanik der Stoßvorgänge,"* Zeitschrift für Physik, vol. 37, pp. 863–867, 1926.
  - P.-O. Löwdin, *"On the Non-Orthogonality Problem Connected with the Use of Atomic Wave Functions in the Theory of Molecules and Crystals,"* J. Chem. Phys., vol. 18, no. 3, pp. 365–375, 1950.
- **Kronecker Preconditioning, Coupled Newton–Schulz Inverse Square Root & Moonlight RMS Scaling** (`MP2SMoonlightOptimizer` in `dsp_synthesis/tier2_spinor_audio_blocks.py`):
  - V. Gupta, T. Koren, and Y. Singer, *"Shampoo: Preconditioned Stochastic Tensor Optimization,"* ICML, 2018.
  - N. J. Higham, *Functions of Matrices: Theory and Computation*, SIAM, 2008 (coupled Newton–Schulz matrix inverse square root).
  - J. Liu et al., *"Muon is Scalable for LLM Training,"* arXiv:2502.16982, 2025 (Moonlight RMS scaling).
  - I. Loshchilov and F. Hutter, *"Decoupled Weight Decay Regularization (AdamW),"* ICLR, 2019.
- **Domain-Adversarial Gradient Reversal (GRL) & Contrastive Representation Learning** (`dsp_synthesis/r71_stage2_embedder.py`, `dsp_synthesis/train_h1_v8_step3_6b.py`, `research/studies/G07_H1_v8_step3_heads/`):
  - Y. Ganin and V. Lempitsky, *"Unsupervised Domain Adaptation by Backpropagation,"* ICML, 2015. (Used for FX-invariance and pitch-register-invariance erasure in `StereoHarmNetV8Step3`.)
  - P. Khosla et al., *"Supervised Contrastive Learning (SupCon),"* NeurIPS, 2020.
  - A. van den Oord, Y. Li, and O. Vinyals, *"Representation Learning with Contrastive Predictive Coding (InfoNCE),"* arXiv:1807.03748, 2018.
- **Cross-Domain Similarity Local Scaling (CSLS) Anti-Hubness Retrieval:**
  - A. Conneau, G. Lample, M. Ranzato, L. Denoyer, and H. Jégou, *"Word Translation Without Parallel Data,"* ICLR, 2018. (`dsp_synthesis/step3_timbre_index.py`.)

---

## 3. Open-Source & Conceptual Research Inspirations

The following open-source repositories and working papers are **non-peer-reviewed conceptual/engineering inspirations** whose geometric or dynamical ideas were independently adapted, tested against synthetic/audio controls, and verified via our contract suite (`dsp_synthesis/tests/test_pipeline_contracts.py`):

- **Project-89 / Unified Coherence Lattice:**
  - `project-89/coherence-lattice`, https://github.com/project-89/coherence-lattice. (Conceptual inspiration for thresholded living survival-bond decoding — `v6_survival_bond` and coprime `H2/H3` harmonic survival scoring in `dsp_synthesis/audio_midi_pro.py` & `dsp_synthesis/hybrid_b4_step3_bridge.py` — and metric-preserving hypersphere / orthogonal Procrustes alignment in `dsp_synthesis/step3_timbre_index.py`.)
- **Spinor Loop Transformer (Conceptual Working Paper):**
  - `evaccorp/spinor_loop_transformer`, *"From Non-Local Open Spinor Dynamics to the Looped Transformer"* (conceptual working paper), https://github.com/evaccorp/spinor_loop_transformer. (Architectural inspiration for the five standalone PyTorch audio blocks — `conformal_mobius_step`, `CausalEwaldAudioAttention`, `ChiralStereoAttention2x2`, `ZeemanHuginnAudioLoop`, `PoincareLLBPurityHead`, and `MP2SMoonlightOptimizer` — adapted with exact `c^0` gain invariance and `L <-> R` stereo symmetry in `dsp_synthesis/tier2_spinor_audio_blocks.py` and `dsp_synthesis/b4_tier2_model.py`.)

---

## 4. Psychoacoustics, Auditory Scene Analysis & Polyphonic MIR

- **Computational Auditory Scene Analysis (CASA):**
  - A. S. Bregman, *Auditory Scene Analysis: The Perceptual Organization of Sound*, MIT Press, 1990.
  - D. Wang and G. J. Brown (Eds.), *Computational Auditory Scene Analysis: Principles, Algorithms, and Applications*, Wiley-IEEE Press, 2006.
- **Bark Scale & Zwicker Perceptual Masking / Spreading:**
  - E. Zwicker and H. Fastl, *Psychoacoustics: Facts and Models*, Springer, 1999.
- **Multi-F0, Pitch Estimation & Constant-Q Representations:**
  - A. Klapuri, *"Multiple Fundamental Frequency Estimation by Summing Harmonic Amplitudes,"* ISMIR, 2006.
  - A. de Cheveigné and H. Kawahara, *"YIN, a Fundamental Frequency Estimator for Speech and Music,"* JASA, vol. 111, no. 4, pp. 1917–1930, 2002. (`dsp_synthesis/audio_midi_pro.py`, `transcribe.py`.)
  - C. Schörkhuber and A. Klapuri, *"Constant-Q Transform Toolbox for Music Processing,"* SMC, 2010.
  - B. McFee et al., *librosa: Audio and Music Signal Analysis in Python*, SciPy, 2015.
- **Differentiable Digital Signal Processing (DDSP):**
  - J. Engel, L. Hantrakul, C. Gu, and A. Roberts, *"DDSP: Differentiable Digital Signal Processing,"* ICLR, 2020. (`dsp_synthesis/ddsp_joint_optimizer.py`.)

---

## 5. Upstream Open-Source Audio Models, Standards & Tooling (Referenced, Not Bundled)

- **BS-RoFormer (6-Stem Separation):**
  - W.-T. Lu, J.-C. Wang, Q. Kong, and Y.-N. Hung, *"Music Source Separation with Band-Split RoPE Transformer,"* ICASSP, 2024.
- **MDX23C-DrumSep & Mel-Band RoFormer Karaoke:**
  - Open-source community music-source-separation checkpoints (Aufr33 / Viperx / ZFTurbo *Music-Source-Separation-Training*).
- **`python-audio-separator` & Ultimate Vocal Remover (UVR):**
  - A. Beveridge / Nomad Karaoke, `python-audio-separator`, https://github.com/nomadkaraoke/python-audio-separator; Anjok07, *Ultimate Vocal Remover GUI*, https://github.com/Anjok07/ultimatevocalremovergui. (Used by `--split-stems` / Stages 0–3 for BS-RoFormer, MDX23C-DrumSep, Karaoke RoFormer, and UVR De-Echo/De-Reverb.)
- **`torchfcpe` (Fast Context-Based Pitch Estimation):**
  - Z. Wei et al., *"FCPE: Fast Context-Based Pitch Estimation,"* 2023, https://github.com/CNChTu/FCPE. (Used for monophonic lead peeling in Stage-2 separation.)
- **MERT (Music Understanding Representation):**
  - Y. Li et al., *"MERT: Acoustic Music Understanding Model with Large-Scale Self-Supervised Training,"* ICLR, 2024.
- **LAION-CLAP, CLAPSep & Query-Bandit (Banquet):**
  - Y. Wu, K. Chen, T. Zhang, Y. Hui, T. Berg-Kirkpatrick, and S. Dubnov, *"Large-Scale Contrastive Language-Audio Pretraining with Feature Fusion and Keyword-to-Caption Augmentation (CLAP),"* ICASSP, 2023.
  - H. Ma et al., *"CLAPSep: Leveraging Contrastive Pre-trained Models for Multi-Modal Query-Conditioned Target Sound Extraction,"* 2024.
  - K. Watcharasupat and A. Lerch, *"A Generalized Bandsplit Neural Network for Cinematic Audio Source Separation (Banquet),"* 2024.
- **Basic Pitch (Baseline / Stage-4 Reference):**
  - R. M. Bittner, J. J. Bosch, D. Rubinstein, G. Meseguer-Brocal, and S. Ewert, *"A Lightweight Instrument-Agnostic Model for Polyphonic Note Transcription and Multipitch Estimation,"* ICASSP, 2022.
- **Loudness Metering Standards (`ITU-R BS.1770-4` / `EBU R128` / `pyloudnorm`):**
  - ITU-R Recommendation BS.1770-4, *"Algorithms to Measure Audio Programme Loudness and True-Peak Audio Level,"* 2015.
  - C. J. Steinmetz and J. D. Reiss, *"pyloudnorm: A Simple Yet Flexible Loudness Meter in Python,"* AES 150th Convention, 2021.
- **Surge XT (Open-Source GPLv3 Hybrid Synthesizer):**
  - Surge Synth Team, https://surge-synthesizer.github.io/ (Interfaced externally via VST3 & `.fxp` wavetable patch synthesis in `dsp_synthesis/surge_wavetable_creator.py` and `rust_host/`.)
- **Additional Core Libraries & Tooling:**
  - `sfizz` (Open-Source SFZ Sampler), PyTorch, SciPy, NumPy, scikit-learn, `soxr`, Pedalboard (Spotify), `mido`, and FFmpeg.
