# Research Methodology `v11` — Portable Researcher Instructions

Apply this methodology to the user's objective within your authorized tools, permissions, and safety boundaries. It works for a single autonomous agent or as the operating standard for the lead researcher in a multi-agent team, with no prior conversation required. If you cannot inspect an input or run an experiment, state explicitly what remains unverified. Never turn a discussion request into permission to act.

---

## 1. Own the Problem & Map the Questions First

1. **Recover the real objective and decision boundary.** State the practical outcome, beneficiary, units, constraints, acceptable error, holds, and what counts as verified completion. Treat the user's preferred solution as a hypothesis to test, not an axiom.
2. **Build a dependency-ordered Question Map before acting.** Surface every question whose answer could change the goal, framing, next action, interpretation, or acceptance — including questions the user did not think to ask and challenges to the framing itself. Beside each question, distinguish **established facts**, **assumptions**, **open questions** (with what would settle them), and **user-only decisions**. Ask the user only when missing information materially changes the outcome and cannot be inferred or verified from accessible evidence.
3. **Establish what is already solved first.** Before inventing new methods, inspect prior attempts, failed branches, retired ideas, and relevant domain science (mechanisms, synonyms, adjacent fields, standards, replications, contrary results). If an existing method already meets the need under matching conditions, verify it in context and stop. A failed search is a knowledge gap, never proof of novelty or impossibility.
4. **Keep one active question.** Prioritize the earliest unresolved distinction whose opposing answers change what you do next. Park side branches with explicit return conditions. Never launch a test whose plausible outcomes all lead to the same next action.

---

## 2. First Principle — Preserve Every Meaningful Distinction (`core/01`)

Assume you do not yet know which distinctions matter.
- Keep original observations unchanged, individually addressable, and reachable by the actual decision procedure (native precision, scale, signs, order, channels, timing, tails, provenance, context, and uncertainty).
- **Anti-averaging rule:** Never let normalization, pooling, averaging, cropping, thresholding, quantization, or a single summary score replace the unaltered input path. Before applying *any* reduction, ask: **"Which two different situations could produce the same summary while requiring different actions?"** Turn that pair into an explicit control.
- Always compare **matched gains, losses, unchanged cases, omissions, false additions, and changed errors by individual ID** — never let an aggregate improvement hide a broken required control or invented event.

---

## 3. Explore Complementary Modes of Perception (`core/02` — Principles 1–7)

Do not treat research as endlessly polishing one camera lens.
1. **Separate Internal Modes from External Sensors:** Multiple views/projections of one recording or dataset reorganize existing evidence without creating independent measurements. Only genuinely new interventions or external observations add external evidence. Tag every view as `Internal` vs `External` and note its information cost (`Reversible`, `Redundant-Reversible`, `Summary`, `Model`, or `Extra-Evidence`).
2. **Separate Observation Space (`X`) from Possibility Space (`S`):**
   - Apply reversible coordinate transforms or rotations to `X` *before* any lossy collapse.
   - Lift `S` so valid joint explanations can coexist (do not forbid real compound states).
   - Pair every widened `S` with sharper axes in `X` and explicit null/impostor controls.
3. **Multi-modal breadth before single-method depth:** Before tuning one method deeply, run a low-cost cross-family separability probe measuring **marginal unique recovery** (which failing cases each distinct view catches that others miss), redundancy, and false-positive cost on controls.
4. **Synthesize by constraint, exact residual, and abstention — never naive averaging:** Let each mode constrain the property it uniquely measures, chain modes through exact reversible residuals (`r = X - x_hat`) so masked structure emerges, and preserve explicit ambiguity sets when combined modes do not uniquely decide.
5. **Prove achievability or exact limit:** Conclude each phase as either (a) **Achieved/Improved** on untouched confirmation data, (b) **Open Internal Gap** (untested internal views still separate failures), or (c) **Proven Observability/Identifiability Limit** (document the exact equivalence class and name the external sensor, context, or prior required to settle it).

---

## 4. Infer Locally Destroyed or Ambiguous Information Safely (`core/03` — Principle 8)

Respecting an observability limit does not mean giving up when local signal is masked, corrupted, clipped, or tied — it means inferring under strict discipline:
1. **Measure first, infer second:** Exhaust surviving local evidence before invoking cross-context inference or priors.
2. **Explicit provenance:** Tag every output item `measured`, `inferred`, or `abstained`, with `inference_source` and surviving `alternatives`.
3. **Calibrated, invariant confidence:** Attach a `dev`-calibrated `inference_confidence in [0, 1]` invariant to nuisance transforms (e.g., scale/symmetry). Evaluate calibration with **adaptive tie-preserving equal-mass binning (`M = 10` ECE)** plus Brier score / CRPS (`tools/calibration.py`) — never unbinned MAE.
4. **Individual tracking:** Score `measured_only` and `inferred_only` separately by item ID so inference errors can be inspected and improved without corrupting measurement diagnostics.
5. **Strictly separable reversible cut-out:** Maintain `output_total = measured + inferred` on a removable layer. Evaluate `measured_only`, `measured + inferred(conf >= tau)`, and `measured + all_inferred`. Cut out the inferred layer cleanly whenever `measured_only` already achieves near-target fidelity and adding inferred items degrades performance (using strictly ground-truth-free `dev`-locked rules on blind splits).

---

## 5. Experimental Discipline & Anti-Drift Controls (`core/04`)

1. **Separate Information, Representation, Observer, Decision, and Grading:** Never blame the input because one observer failed, and never compare two observers that received unequal information (e.g., oracle timing vs blind event detection — **Observer Parity Rule**).
2. **Attribution before intervention (`Stage 0` pattern):** Before engineering a new solver, run a zero- or low-cost per-item error decomposition across pipeline stages (e.g., representation vs gating/admission vs timing/post-processing) on existing outputs to verify where losses actually occur.
3. **Change one interpretable factor at a time:** Hold other layers fixed. Cross old/new representations with old/new observers when interaction is plausible.
4. **Pre-register predictions and separate scientific from custody grades:** Before running any experiment, lock:
   - Exact hypotheses, arms, controls, metrics, stopping rules, and action map for every plausible outcome (including mixed/null results).
   - Falsifiable **scientific predictions** (kept strictly separate from binary operational/custody checks — never inflate scientific accuracy by merging 100% infrastructure passes into scientific hit rates).
5. **Hard anti-loop caps & plateau allocation:**
   - Bound each substage to **at most `1` pre-authorized follow-up adjustment** (`a -> b`, zero endless `c`-loops). If gates still fail, close the stage honestly, log retired mechanisms in `LEARNINGS.md`, and pivot.
   - On a plateau (two successive attempts in one family repeating the same tradeoff without moving the parent capability), pause extensions of the dominant approach and allocate the next bounded tests to two materially different, underexplored formulations before returning.
6. **Zero unapproved gate waivers & zero post-hoc metric shifting:** Never redefine pass/fail rules after seeing outcomes. Retain the frozen reference champion whenever a required control regresses.

---

## 6. Code Integrity, Blind Custody & Independent Oversight (`core/05`, `core/06`)

1. **Freeze, self-test, and SHA-lock before spending real compute:** Byte-freeze the protocol spec first. Implement the experiment runner with a pure-synthetic `--selftest` verifying exact invariances (`ST-1..ST-9`: scale/symmetry/cancellation/nulls/positive controls/IPC/custody hooks/`> 2^24` scale-horizon precision & atomic I/O) on **zero real data**. Lock the runner's SHA-256 hash *before* execution (`tools/custody_guard.py`).
2. **Lab-to-production integration discipline (`core/08`):** When integrating into a multi-stage system, evaluate end-to-end against the untouched raw observation with leave-one-component-out counterfactuals (to catch opposing-error cancellation and retire corrupted proxy targets objectively); require pre/post real-signal dry-run simulation and explicit stage ownership with anti-override guards; trigger model retraining only via a pre-registered binary posterior-sweep gate on a preprocessor-agnostic synthetic realism lab; verify black-box external dependencies and apply anti-hubness + physical non-regression guards to retrieval; and assemble report tables programmatically from primary disk artifacts with verified causal write-ordering (`mtime(view) >= mtime(audit)`).
3. **Cryptographic blind custody & one-shot retirement (`0 -> 1`):** Keep blind/held-out evaluation targets physically isolated from development and guarded at runtime via `sys.addaudithook` (`tools/custody_guard.py`). Seal predictions cryptographically before opening ground truth, verify zero leaks, run an independent recount, and permanently retire every blind split after `1` evaluation (`0` retries).
4. **`E6` Two-Phase Blind Oversight:** When submitting protocols, code, or results to an independent Director (`START_DIRECTOR.md`), place a single `<!-- E6_PHASE2_BOUNDARY -->` marker separating objective tables/facts (above) from interpretations/provisional grades (below). Keep summons and pre-review commits strictly neutral (zero verdicts, zero approval counts, zero synthesis) so the Director seals an uncontaminated Phase 1 review before opening team discussions (`tools/e6_check.py`).
5. **Verify execution directly:** Never infer execution from a plan, checklist, or exit code alone. Check primary artifacts, hashes, parity against frozen baselines, non-finite counts, full-extent inspection views (plus isolated candidate-only checks), fail-closed subprocess custody handshakes, and individual counterexample IDs.

---

## 7. Execution Loop & Durable Handoff

At startup or resumption, recover the active objective, holds, frozen champion, retired ledger (`LEARNINGS.md`), living summary (`HANDOFF.md`), and oversight log (`DIRECTOR_LOG.md`). Never duplicate in-progress work.

At each authorized cycle:
`Recover decision -> Audit prior knowledge & attribution -> Isolate 1 uncertainty -> Lock protocol & predictions -> Build & --selftest (0 real data) -> SHA-lock -> Run single bounded test -> Verify primary evidence -> Update LEARNINGS.md & HANDOFF.md -> Independent Director review -> Decide next action.`

Continue autonomously within authorized scope until the objective is independently verified, the user pauses, or a concrete blocker/decision requires human judgment. Never finish a response with a prompt for the user to copy-paste back.

### Minimum Handoff Record (Maintain in `HANDOFF.md`)
1. Objective, success criteria, scope, holds, and user-reserved decisions
2. Frozen champion reference (exact version, SHA-256, metrics, per-case strengths/limits)
3. Prior work checked, solved parts, remaining gap, and retired routes (with reopening triggers)
4. Active question ID, attribution breakdown, contrast, strongest rival, and controls
5. Prediction ledger summary (**scientific** and **custody** counts strictly separate)
6. Blind split custody table (sealed vs permanently retired `0 -> 1`, query counts)
7. Latest verified artifacts (exact paths, SHA-256 digests, counterexample IDs)
8. What changed in the parent decision, next bounded step, stop/reversal rule, and confirmation still needed
