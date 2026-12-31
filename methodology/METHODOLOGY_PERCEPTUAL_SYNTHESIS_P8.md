# `v10` Methodology Addendum · Principle 8: Inferring Locally Destroyed or Ambiguous Information (`R71-Branch-G`)

- **Status:** `v1.1 — ADDITIVE USER-DIRECTED ADDENDUM (2026-12-18 UTC; pending formal Director ratification in Entry 085; strictly additive to frozen Research-Methodology-v10, GOAL.md v1.2.0, RESEARCH_GOAL.md v1.2.1, EVIDENCE_PRESERVATION.md, and Entry-084 byte-frozen METHODOLOGY_PERCEPTUAL_SYNTHESIS.md v1.0 [11,155 B, 69 L, SHA-256 be51cd4fe2d80a501b387e8d812a1bbb3ab72d9bd0d82ff70e3b60f13675aab0]; v1.0 pre-audit anchor pinned during G06-S0: 5,809 B, 38 L, SHA-256 539d95da0c052814567e65940f0cc4311a85a66b15b4abf8e5970908220a1229; zero edits to immutable_export/, AB-Lab/, or any Entry-084-frozen artifact)`
- **Scope:** Extends `METHODOLOGY_PERCEPTUAL_SYNTHESIS.md` (`v1.0`, Principles 1–7) with **Principle 8** for all `G06` and subsequent studies, protocols, outputs, diagnostics, and deliverables inside `R71-Branch-G/branch/`. Does **not** alter `G06_CONTRACT.md v1.2` (`cd8b638b01876ddd578122c2fed7420403b7b27cfca2ac6aa470d1d51b06198d`) or the `17/17` locked `G06-S0` predictions.

---

## Principle 8 — Infer Locally Destroyed or Ambiguous Information, With Confidence, Tracking, and Reversible Cut-Out

Respecting an observability wall (Principle 5) does **not** mean stopping when local signal is destroyed, clipped, cancelled (`A + (-A) = 0`), heavily masked, or non-identifiably tied. Recovering an editable, faithful DAW session includes **inferring** what was locally erased whenever valid surrounding structure or prior knowledge exists — under **six** strict engineering rules (`8.1–8.6`):

### 8.1 Measure First, Infer Second
Exhaust all surviving evidence across complementary internal modes (`A–I`) via constraint intersection, exact residuals, and cross-mode conditioning *before* invoking inference, so we never guess what we could have measured. Only when local evidence is destroyed, masked below recovery, or leaves a non-identifiable tie do we invoke inference from:
- **Cross-time context (`G`):** e.g., an unmasked/solo recurrence of the same instrument elsewhere in the song *(tagged non-causal clip-context with strict anti-self-match)*.
- **Surviving harmonics & auditory residue (`B` / `F` / `I`):** e.g., reconstructing a cancelled fundamental from intact upper partials.
- **Continuity & physical/musical priors (`H`):** e.g., phase/envelope continuity across a brief clip, instrument decay physics, or voice-leading constraints.
- **Authorized external synthesis / probes (`J`):** e.g., forward-rendering a candidate synth patch *(strictly outside zero-bank blind tracks unless explicitly authorized on a separate track)*.

### 8.2 Explicit Provenance — Never Blend Measured and Inferred Silently
Every emitted event, partial, track assignment, or reconstructed property must carry explicit, machine-readable provenance rather than an untagged label:
- `evidence_status`: one of `measured` (supported at the calibrated active threshold by surviving local signal without cross-gap reconstruction), `inferred` (reconstructed across erased/masked/tied signal), or `abstained` (unresolved ambiguity).
- `inference_source`: exact mechanism used (e.g., `none`, `recurrence_G`, `missing_fundamental_BFI`, `continuity_H`, `external_J`, or `other`).
- `alternatives`: the surviving ambiguity set (competing hypotheses) whenever the local signal did not uniquely decide.

### 8.3 Calibrated, Gain-Invariant Confidence Score on Every Inferred Item
Every `inferred` item must carry a calibrated `inference_confidence` in `[0, 1]` (plus per-property uncertainty where relevant). Never substitute raw uncalibrated amplitude for probability. Both `evidence_status` and `inference_confidence` must be **exact degree-`0` gain invariant** (scaling `x -> 0.5x` must not flip status or shift confidence beyond floating-point tolerance).
- **Strict calibration lock:** Fit every confidence calibrator (temperature, isotonic, or binning) and decision threshold `tau` strictly on held-out `dev` / zero-shot synthetic controls — **never** on any blind split.
- **Property-matched calibration metrics:** For binary outcomes (`y in {0, 1}`), report Brier score, fixed-binning ECE (`M = 10` equal-mass bins; flag high variance whenever `n_inferred < 50`), accuracy-by-confidence bins, and high-confidence false-event counts. For continuous properties (onset/offset lag, duration, velocity, amplitude), report CRPS, predictive NLL, and empirical interval coverage (e.g., `50%` / `90%`).

### 8.4 Individually Addressable Inference Tracking (For Continuous Improvement)
Track every `inferred` item in an individually addressable audit record (item ID, `mix_id`, timestamp/span, pitch or property, `evidence_status`, `inference_source`, `inference_confidence`, supporting-evidence pointers such as the matching recurrence timestamp or surviving harmonics, and `alternatives`). Always score **`measured_only`** and **`inferred_only`** precision, recall, FP, and FN **separately** so wrong inferences can be inspected by ID and systematically improved without conflating them with upstream measurement failures.

### 8.5 Strict Reversible Separability & End-of-Pipeline Cut-Out Rule
Every inferred contribution must remain on a **strictly separable, removable layer** — never baked irreversibly into the measured waveform, MIDI, or DAW session:
- **Waveform layer:** Maintain unaltered `X` alongside `x_hat_total = x_hat_measured + x_hat_inferred`, with exact residuals `r_measured = X - x_hat_measured` and `r_total = X - x_hat_total` *(exact superposition on the dry pre-bus layer; approximate past nonlinear bus compression/limiting)*.
- **Symbolic MIDI / DAW session layer (non-additive edits & `k_hat` hygiene):**
  - Store **inserted inferred notes** on a toggleable sibling MIDI sub-lane per instrument part (never merged irreversibly into the measured clip and **never counted as an extra played instrument part `k_hat`**).
  - For **inferred edits to a measured note** (shifted masked onset/offset, bridged dropout, split, or merge), record the reversible delta against the untouched measured span so cut-out restores the original measured note verbatim rather than deleting it.
  - For **inferred `track_id` assignments** on a measured note (e.g., voice-leading across a simultaneous unison crossing), cut-out reverts the assignment to `abstained` with its `alternatives` list — never deleting the measured note.
- **Evaluated operating points:** Every evaluator, study output, and deliverable must support emitting and comparing **`measured_only`**, **`measured + inferred(conf >= tau)`**, and **`measured + all_inferred`**.
- **Mandatory Cut-Out Gate (strictly blind-safe):**
  - **At inference / on blind splits (strictly GT-free):** Per-mix post-hoc oracle cut-out using ground truth is **forbidden**. Cut-out decisions on unseen/blind audio must rely exclusively on pre-registered, degree-`0`, `dev`-locked rules (e.g., confidence threshold `tau`, `dev`-calibrated null-FP cap, and observable residual `||r_total||` vs `||r_measured||` evaluated strictly on the **surviving non-cancelled mask**). Note that for an exact-cancellation tone `A + (-A) = 0`, adding an inferred `A` alone to the mix *increases* `||r_total||` on the cancelled span unless paired with `-A` or evaluated on the symbolic MIDI/event layer; likewise, naive `||r_total||` drops must never reward false positives absorbing broadband noise or reverb.
  - **At `dev` / post-seal evaluation (GT-available):** Whenever `measured_only` is already close to a one-to-one reconstruction (or satisfies the active acceptance criterion) and adding `x_hat_inferred` increases residual error, degrades fidelity, or introduces false events/regressions, **cut out (strip/revert) the inferred layer cleanly at output** (keeping `measured_only`, or only the verified-improving confidence subset). Preserve every stripped inferred record in the tracking log (`8.4`) so inference errors remain visible for future improvement.

### 8.6 Same `v10` Blind & Control Discipline
Inferred elements are never exempt from falsification. Every inference mechanism must be ablated as a single factor, tested on protected null/impostor controls (silence `R0`, no-octave `M6_07/08` and `M7_08`, linked-stack `M3_05`, 2-hand `M9_05`, rolled-chord `M9_06`, and `KeyZone01`-style impostors), and judged solely by pre-registered predictions verified on strictly disjoint, one-shot unseen blind data.
