# `v10` Methodology Addendum · Multi-Modal Perceptual Synthesis & Observable Possibility-Space Exploration (`R71-Branch-G`)

- **Status:** `v1.0 — BINDING STANDING ADDENDUM (User-Directed 2026-12-18 UTC; strictly additive to frozen Research-Methodology-v10, GOAL.md v1.2.0, RESEARCH_GOAL.md v1.2.1, and EVIDENCE_PRESERVATION.md; zero edits to immutable_export/ or AB-Lab/)`
- **Scope:** Applies to `G06` and every subsequent phase, protocol, diagnostic, study, specialist audit, and Research Director gate inside `R71-Branch-G/branch/`.

---

## 1. Core Premise — Beyond Cleaning One Lens

A research program stalls when it treats understanding an object as polishing a single method or one or two familiar views (the "cleaning one camera lens" trap). Analogous to inspecting a scene with visible light (camera), infrared (heat), and sonar (acoustic reflection), **our core research objective is to explore the observable possibility space across complementary modes of perception, identify which combination highlights each distinct characteristic of the object, synthesize those modes as a unified process, and either achieve the goal or prove why the available modes can or cannot achieve it** — building meaningful, falsifiable predictions that pan out on unseen data.

No stage in this branch may rely exclusively on one or two methods while complementary, physically distinct modes of perception remain untested on the active failure mode.

---

## 2. Seven Binding Principles

### Principle 1 — Separate *Internal Modes* (`A–I`) from *External Sensors* (`J`)
In physics, visible light, infrared, and sonar are distinct physical sensors capturing genuinely new measurements of the world. On a single stereo recording `X = (L[n], R[n])`:
- **Internal modes (`A–I`)** are different projections, rotations, coordinates, summaries, or relational views of **one sensor** (`X`). They reorganize existing evidence so hidden structure becomes linearly or geometrically separable; they do **not** invent unrecorded information. Never treat ten internal views as ten independent recordings or double-count correlated noise.
- **External sensors (`J`)** introduce genuinely **new evidence outside `X`** (e.g., forward rendering through a synthesizer/VST, counterfactual mutes, alternate takes/solos, repeat-render variance probes, or isolated stems).
- Always tag every view in a protocol with both its **evidence class** (`Internal` vs. `External`) and its **information cost** (`Reversible`, `Redundant-Reversible`, `Summary`, `Model`, or `Extra-Evidence`).

### Principle 2 — Separate *Observation Space `X`* from *Possibility (Hypothesis) Space `S`*
- **Re-orient `X` before any irreversible collapse:** Apply reversible rotations or coordinate transforms (`O(n)`, `U(n)` / `SU(2)`, rotating phase reference `e^{-i theta(t)}`, `FrFT`/chirplet TF-plane rotation, exact additive source-remainder `x = x_hat + r`) *before* thresholding, averaging, or discarding phase. Once `f(a) = f(b)`, no downstream transform `g(f(a)) = g(f(b))` can recover the lost distinction.
- **Lift `S` so valid joint explanations can coexist:** Parameterize competing explanations in a space that does not forbid real combinations (e.g., joint `{00, 10, 01, 11}` octave states rather than isolated yes/no switches; full-rank `2x2` Hermitian spatial covariance matrices `H_+^{2x2}` rather than a 1D pan scalar; explicit shared-processing interactions).
- **Guard every wider `S` against impostors (`KeyZone01` rule):** Expanding `S` without sharper axes in `X` and a calibrated complexity/null guard allows newly legal impostor combinations to overturn working cases. Every `S`-lifting study must pair its expanded hypothesis space with single-source/null/impostor controls.

### Principle 3 — Multi-Modal Breadth Before Single-Method Depth
Before committing engineering or compute to deep tuning of any single solver, every major phase opens with a **read-only cross-family separability probe** on exposed `dev` data covering **at least one representative from each distinct applicable family** (e.g., `A–I`). The probe must measure **marginal, unique recovery** (which failing cases each mode catches that earlier modes miss) alongside **redundancy** (overlap matrix) and **false-positive cost** on paired controls — never relying on global averages alone.

### Principle 4 — Synthesize by *Constraint, Residual & Co-Verification*, Never Naive Averaging
Never fuse complementary modes by collapsing them into a single weighted average (`w_1 v_1 + w_2 v_2 + ...`), where blind modes can outvote the one mode that sees the truth. Synthesize modes as a **process**:
1. **Axis-specific constraints:** Assign each mode the distinction it uniquely measures (e.g., stereo `2x2` subspace, phase/IF coherence, quadratic phase coupling between partials, attack/modulation rate & phase, song-wide recurrence, psychoacoustic audibility).
2. **Iterative explain-and-subtract (reversible residual):** Keep unaltered `X` alongside the exact additive pair `(x_hat, r)` where `r = X - x_hat`, and re-read `r` through the complementary modes so quieter/masked structure emerges.
3. **Coarse-to-fine & variance-aware pairing:** Run fast, exact modes first; deploy high-variance or expensive modes (such as higher-order spectra) only on ambiguous overlaps/residuals — and pair short-window high-variance modes with cross-time context (e.g., pooling across recurrent occurrences) when local duration is too short for stable estimation.
4. **Explicit abstention / ambiguity sets:** Whenever the combined modes remain consistent with multiple hypotheses `S_1, S_2`, retain the ambiguity set and per-property uncertainty rather than forcing an arbitrary winner.

### Principle 5 — Prove *Achievability or Exact Limit*
Every phase must conclude with one of three explicit, evidence-backed states:
1. **Achieved / Improved:** The synthesized mode combination yields a verified, net-positive improvement on pre-registered, unseen one-shot blind data while clearing all safety controls.
2. **Open Internal Gap:** One or more untested or uncombined internal modes (`A–I`) still separate failing cases that the current observer collapses — keep exploring.
3. **Proven Observability / Identifiability Limit:** Available evidence cannot distinguish competing sessions `S_1 != S_2` (e.g., exact cancellation `A + (-A) = 0`, identical phase-locked co-panned tones, blind-deconvolution symmetry `X H = (X Q)(H / Q)`, hard-clipping loss). Document the exact equivalence class and name the specific **external sensor (`J`)**, wider context, or prior required to settle it — do not waste iterations trying to rotate away a mathematically non-identifiable ambiguity.

### Principle 6 — Predictions & Unseen Generalization Are the Sole Arbiter
Combining modes is justified **only** when it produces pre-registered, falsifiable predictions (Entry 063 rubric; scientific predictions strictly separated from binary custody invariants) that **pan out on strictly disjoint, one-shot blind data**, accounting explicitly for `dev -> blind` shrinkage. Preserve `v10` discipline:
- Add and remove modes via **single-factor, leave-one-in / leave-one-out ablations** so credit assignment stays exact.
- Retain a mode **only** if it delivers unique, non-redundant gain without violating protected controls.
- Enforce the strict `1`-adjustment anti-loop cap (`Sa -> Sb`, zero `Sc`) and zero-leak custody (`CUSTODIAN_PROTOCOL.md`).

### Principle 7 — Permanently Open Catalog
No finite taxonomy — including the `A–J` summary below or `AB-Lab/SOUND_REPRESENTATIONS.md`'s `32` named views — exhausts continuous mathematics or perception. Every review and contract remains open to new coordinate rotations, geometric lifts, higher-order invariants, dynamical embeddings, and external sensors outside the current catalog.

---

## 3. Compact Reference Taxonomy of Perceptual Families (`A–J`)

| Family | Class | Representative Modes (Non-Exhaustive) | Unique Characteristic Highlighted |
|---|---|---|---|
| **A. Time & Clocks** | Internal | Sample clock, command vs. sound gesture clock, musical/beat time, note-scaled time, Takens delay embedding | When events start/end and nonlinear state-space unfolding |
| **B. Frequency & TF Rotations** | Internal | Complex STFT, CQT, harmonic coords `(h, delta_f, B)`, cepstrum, multi-res, CWT, **FrFT**, chirplet, synchrosqueezed, Cohen's class, EMD/VMD, MUSIC/ESPRIT | Pitch, glides/vibrato via TF-plane tilt, source-filter separation, super-resolution |
| **C. Phase & Complex Geometry** | Internal | Complex plane, rotating frame `e^{-i theta}`, IF (`dphi/dt`), group delay, Hilbert analytic signal, phase-stationarity `gamma`, interference, wavelet scattering | Steady sinusoid vs. diffuse tail, exact transient arrival, drift & deformation stability |
| **D. Stereo & `U(2)` Space** | Internal | Mid/Side, `ILD(f)`/`IPD(f)`, `2x2` Hermitian SCM, Stokes `(I, Q, U, V)`, GEVD/`U(2)` null-steering, `\|gamma_LR\|`, covariance rank, ICA/IVA/FastMNMF, GCC-PHAT | Spatial direction, phase delay, point source vs. widened/diffuse/collided rank-2 |
| **E. Envelope & Modulation** | Internal | Level/shape, ADSR/RMS, **2D modulation spectrum `M(f, nu)` (with phase)**, HPSS/STN/complex flux, decay slope/`RT60`/`DRR`, waveform asymmetry, dynamics/pumping | Attacks, tails, tremolo/vibrato/arpeggio pulse, shared bus compression |
| **F. Timbre & Higher-Order Stats** | Internal | Spectral moments, pitch-aligned partials, formants/LPC, inharmonicity `B`, **bispectrum/bicoherence**, **trispectrum**, **cyclostationary SCF**, cross-harmonic phase-locking `phi_h - h phi_1`, autocorrelation, transient noise | Tone color, **quadratic/cubic phase coupling** (true overtone/IMD vs. independent note), shared LFOs |
| **G. Cross-Time Context & Graphs** | Internal | **Self-similarity/recurrence**, common-fate co-movement, event graphs, DTW/cross-section diff, voice-leading/polyphony/activity priors, CP/Tucker/NTF tensors, Koopman/DMD | Exposed solo bars explaining dense repeats, persistent instrument identity across a song |
| **H. Parts & Possibility Space `S`** | Internal | Exact source-remainder `x = x_hat + r`, templates/NMF/IS-NMF/OMP, control relationships (linked vs. independent), **joint state tensors** (`{00, 10, 01, 11}`), blind deconvolution/system-ID, equivalence classes & per-property uncertainty | Coexisting note/instrument combinations, unexplained residual energy, explicit ambiguity |
| **I. Psychoacoustic / Auditory** | Internal | ERB/Bark/Gammatone filterbanks, inner-hair-cell nervegram, simultaneous/forward/backward masking (Zwicker), Plomp-Levelt roughness/beating, residue pitch, precedence | Perceptual audibility above maskers, beating, human-salient differences |
| **J. External Sensors / Probes** | **External** | Forward VST/synth rendering (analysis-by-synthesis), counterfactual paired mutes, alternate takes/solos, repeat-render variance & velocity probes | Genuinely new physical/generative evidence outside `X` *(kept strictly outside zero-bank blind tracks unless explicitly authorized on a separate track)* |
