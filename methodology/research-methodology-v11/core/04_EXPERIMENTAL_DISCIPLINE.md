# Core 04 · Experimental Discipline, Attribution & Anti-Drift Rules

## 1. Separate Five Distinct Layers

Never conflate failures across these five layers — give each its own test and evidence:
1. **Information (Acquisition):** Does the raw permitted observation contain the distinction?
2. **Representation:** Does the encoding/coordinate transform preserve and expose the distinction?
3. **Observer:** Can the unaided model/algorithm extract and use it across operating conditions?
4. **Decision / Post-Processing:** Does a downstream gate, threshold, or tracker drop or distort an available cue?
5. **Target / Grader:** Is the ground-truth definition, alignment, or scoring metric itself broken or mismatched?

### Observer-Parity Rule
**Never compare two observers that received unequal information as if they were equivalent.** For example, an open-loop oracle given ground-truth locations/timings cannot be directly compared to a closed-loop blind detector that must find locations itself. Always state the exact information asymmetry and compare apples-to-apples before inferring where a gap lives.

---

## 2. Attribution Before Intervention (`Stage 0` Pattern)

Before investing engineering effort in a new algorithm or architecture, run a **zero- or low-cost per-item error attribution** on existing baseline outputs to partition every failure into mutually exclusive, collectively exhaustive buckets across pipeline stages (e.g., `matched`, `timing/alignment miss`, `gating/admission miss`, `upstream representation miss`).

- Pre-register the exact routing rule (including margin and tie-breaker) linking the attribution percentages to the next research axis *before* running the decomposition.
- Report breakdowns by cohort, regime, scale/magnitude, density, and individual item ID — not just a pooled total (to catch Simpson's paradox).

---

## 3. Single-Factor Contrasts & Cause Verification

- **Change one interpretable factor at a time.** Hold upstream/downstream layers fixed so gains and regressions have unambiguous attribution.
- When an interaction between representation and observer is plausible, run a clean `2 x 2` cross (`old/new representation` x `old/new observer`) on identical cases and controls.
- **Verify causal dependence:** Wherever feasible, verify that removing the proposed cause removes the gain, adding it on a matched case produces the gain, and varying an irrelevant nuisance leaves the answer invariant.
- **Compare disciplines before extending a branch:** At every major decision, compare the incumbent scientific discipline with at least one materially different discipline applied to the exact same failing case and protected success. A renamed parameter tweak is NOT a new discipline.
- **Retrain only on objective binary evidence & guard pipeline handoffs (`Core 08`):** Before retraining a certified model, run a read-only raw-posterior sweep to distinguish a threshold/post-processing failure from genuine domain shift, and enforce explicit stage ownership with non-regression guards across multi-stage handoffs so downstream heuristics never silently overwrite validated upstream gains.

---

## 4. Pre-Registered Predictions — Scientific vs. Custody Strictly Separate

Before executing any study:
1. Lock a machine-readable set of falsifiable predictions (`templates/predictions.template.json`), each with:
   - Exact metric path / JSON key
   - Disjoint, exhaustive `HIT` / `PARTIAL` / `FALSIFIED` thresholds
   - Action implied by each outcome
2. **Separate `scientific` predictions from binary `custody / infrastructure` checks:**
   - **Scientific predictions** test domain hypotheses, mechanisms, and empirical effects.
   - **Custody / infrastructure checks** test operational integrity (zero leaks, exact hashes, zero retries, clean parity).
   - **NEVER combine them into one headline accuracy score.** Always report scientific tallies (`X HIT · Y PARTIAL · Z FALSIFIED`) and custody tallies (`K/K HIT`) strictly separately so easy operational passes never mask poor scientific predictability.

---

## 5. Hard Anti-Loop Caps, Zero Waivers & Plateau Effort Allocation

### 5.1 One-Adjustment Anti-Loop Cap
- Every research substage (`S1`, `S2`, ...) is capped at **one pre-authorized follow-up adjustment (`a -> b`, strictly ZERO `c`-loops)** unless a pure infrastructure crash wrote zero scientific outputs (see `core/05`).
- If the stage still fails its pre-registered promotion gates after the single adjustment, **close the stage hermetically**, preserve all negative findings and retired mechanisms in `LEARNINGS.md`, retain the frozen champion, and pivot.

### 5.2 Zero Post-Hoc Gate Waivers
- Never move thresholds, exclude inconvenient failing samples, or waive a failing safety control after inspecting results.
- If a genuine baseline flaw in a legacy metric or gate is discovered, document it honestly, finish grading under the original rule, and amend the gate *prospectively* only in a new pre-registered protocol ratified by the Director before the next run.

### 5.3 Plateau Effort Allocation
Trigger a **plateau reassessment** whenever:
- The user flags a plateau, OR
- Two successive substantive attempts in the same approach family repeat a known tradeoff without advancing the parent capability or resolving a decision-changing uncertainty.

During a plateau:
1. Pause further incremental tweaks to the dominant family at the next safe boundary.
2. Allocate the next **two bounded investigations** to **two materially different, underexplored formulations** on the same failure cases and protected controls (with comparable effort caps, one at a time).
3. Return to the incumbent family only with a new discriminating prediction backed by evidence — never by inertia.
4. Keep a living **Retirement Ledger** (`LEARNINGS.md`) recording every dead end, exact failure mode, and explicit reopening condition so future sessions never re-test retired ideas.
