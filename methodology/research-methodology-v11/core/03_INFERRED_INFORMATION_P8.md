# Core 03 · Principle 8: Inferring Locally Destroyed or Ambiguous Information

Respecting an observability limit (`Core 02 · Principle 5`) does **not** mean stopping when local data are masked, corrupted, clipped, missing, or non-identifiably tied. It means actively inferring locally erased information under **six strict engineering rules (`8.1–8.6`)** so inference helps when needed, stays measurable, and can always be cleanly removed if it harms fidelity.

---

## Rule 8.1 — Measure First, Infer Second

Exhaust all surviving evidence across complementary internal modes via constraint intersection, exact residuals, and cross-mode conditioning *before* invoking inference. Never guess what could have been measured directly.

Invoke inference only where local signal is destroyed, masked below recovery, or tied across multiple valid explanations — drawing explicitly from:
- **Cross-context recurrence:** Unmasked occurrences of the same entity/process elsewhere in the sequence *(tagged non-causal context with strict anti-self-match)*.
- **Surviving indirect signatures:** Reconstructing a missing primary variable from intact secondary consequences or conservation relationships.
- **Continuity & domain priors:** Smoothness, physical dynamics, structural grammar, or boundary conditions across brief gaps.
- **Authorized external probes (`J`):** Forward simulation or external tests *(strictly isolated from zero-external-data tracks unless explicitly authorized on a separate track)*.

---

## Rule 8.2 — Explicit Provenance (Never Blend Measured and Inferred Silently)

Every emitted item, prediction, or reconstructed property must carry machine-readable provenance:
- `evidence_status`: one of `measured`, `inferred`, or `abstained`.
- `inference_source`: exact mechanism used (e.g., `none`, `cross_context_recurrence`, `indirect_signature`, `continuity_prior`, `external_probe`, or `other`).
- `alternatives`: the surviving ambiguity set whenever local evidence did not uniquely decide.

---

## Rule 8.3 — Calibrated, Nuisance-Invariant Confidence Score

Every `inferred` item must carry a calibrated `inference_confidence` in `[0, 1]` (plus per-property uncertainty intervals for continuous targets).
- **Never treat raw uncalibrated scores or amplitudes as probabilities.**
- **Exact nuisance invariance:** Both `evidence_status` and `inference_confidence` must be invariant to domain nuisance transformations (e.g., global scale `x -> 0.5x`, channel permutation, unit conversion) within floating-point tolerance.
- **Strict calibration lock:** Fit calibrators (Platt/temperature, isotonic, or binning) and decision thresholds `tau` strictly on held-out `dev` or synthetic controls — **never** on blind test splits.
- **Property-matched calibration metrics (CRITICAL):**
  - For binary outcomes (`y in {0, 1}`): report **Brier score** AND **adaptive tie-preserving equal-mass ECE (`M = 10` bins)** (`tools/calibration.py`). **Never use unbinned exact-value ECE** on continuous probabilities — when probabilities are unique, unbinned ECE degenerates mathematically into binary MAE `E[2p(1-p)]`, which is `0.25–0.37` even for a *perfectly calibrated* predictor! Flag high variance whenever `n_inferred < 50`.
  - For continuous properties: report CRPS, predictive negative log-likelihood, and empirical interval coverage (e.g., `50%` / `90%`).

---

## Rule 8.4 — Individually Addressable Inference Tracking

Record every `inferred` item in an individually addressable audit log containing: item ID, context/sample ID, span/coordinates, predicted value, `evidence_status`, `inference_source`, `inference_confidence`, pointers to supporting context, and `alternatives`.

Always score **`measured_only`** and **`inferred_only`** precision, recall, FP, and FN **separately** so bad inferences can be diagnosed by ID and improved independently of upstream measurement errors.

---

## Rule 8.5 — Strict Reversible Separability & End-of-Pipeline Cut-Out Gate

Every inferred contribution must live on a **strictly separable, removable layer** — never baked irreversibly into the measured output:
- **Continuous / signal layer:** Maintain unaltered `X` alongside `x_hat_total = x_hat_measured + x_hat_inferred`, with exact residuals `r_measured = X - x_hat_measured` and `r_total = X - x_hat_total`.
- **Discrete / structured output layer:**
  - Store **inserted inferred items** on a toggleable sibling layer (never counted as extra observed entities unless explicitly enabled).
  - For **inferred edits to a measured item** (shifted boundaries, bridged gaps, splits, merges), store the reversible delta against the untouched measured record so cut-out restores the original measured item verbatim.
  - For **inferred identity/group assignments** on a measured item, cut-out reverts the assignment to `abstained` with its `alternatives` list — never deleting the measured item.
- **Mandatory operating points:** Every evaluator must emit and compare:
  1. `measured_only`
  2. `measured + inferred(conf >= tau)` (pre-registered threshold)
  3. `measured + all_inferred`
- **Mandatory Cut-Out Gate (`tools/calibration.py`):**
  - **On unseen/blind data (strictly ground-truth-free):** Per-sample oracle cut-out using ground truth is **forbidden**. Cut-out on unseen data must rely exclusively on pre-registered, nuisance-invariant, `dev`-locked rules (confidence threshold `tau`, `dev`-calibrated null-FP cap, and observable residual consistency strictly on the surviving uncorrupted mask).
  - **At `dev` / post-seal evaluation:** Whenever `measured_only` is already near the target fidelity (or passes the active acceptance criterion) and adding `inferred` increases error, degrades fidelity, or adds regressions, **cut out (strip/revert) the inferred layer cleanly at output**. Retain all stripped records in the `8.4` audit log so inference mistakes remain visible for improvement.

---

## Rule 8.6 — Equal Falsification Discipline

Inferred outputs receive zero special exemptions. Ablate each inference mechanism as a single factor, test it on null and impostor controls, and validate it via pre-registered predictions on strictly disjoint, one-shot unseen data.
