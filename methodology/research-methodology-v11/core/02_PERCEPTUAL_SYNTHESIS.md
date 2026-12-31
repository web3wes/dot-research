# Core 02 · Multi-Modal Perceptual Synthesis (`Principles 1–7`)

## Core Premise — Beyond Cleaning One Lens

Research programs stall when they treat understanding a phenomenon as endlessly polishing a single feature family or one familiar model (the *"cleaning one camera lens"* trap).

Analogous to inspecting a physical object simultaneously with visible light (camera), infrared (thermal), and sonar (acoustic reflection), **our core scientific objective is to map the observable possibility space across complementary modes of perception, identify which combination exposes each distinct characteristic, synthesize those modes as a unified process, and either achieve the goal or prove why the available modes can or cannot achieve it** — backed by falsifiable predictions verified on unseen data.

No research stage should sink deep tuning into one or two familiar views while physically or structurally distinct perception modes remain untested on the active failure mode.

---

## Seven Binding Principles

### Principle 1 — Separate *Internal Modes* from *External Sensors*
- **Internal modes (`A, B, C, ...`):** Different mathematical projections, rotations, coordinates, multi-scale transforms, relational graphs, higher-order statistics, or residual views derived from **one observation stream `X`**. They reorganize existing evidence so hidden structure becomes separable; they do **not** create independent measurements. Never treat ten internal views as ten independent observations or double-count correlated noise.
- **External sensors / interventions (`J`):** Genuinely **new evidence outside `X`** (e.g., forward simulation through a generative model, controlled counterfactual perturbations, second physical sensors, alternate measurements, or domain experiments).
- **Mandatory tagging:** Tag every candidate view in a protocol with both its **evidence class** (`Internal` vs `External`) and **information cost** (`Reversible`, `Redundant-Reversible`, `Summary`, `Model`, or `Extra-Evidence`).

### Principle 2 — Separate *Observation Space (`X`)* from *Possibility Space (`S`)*
1. **Re-orient `X` before collapse:** Apply reversible coordinate rotations, phase/basis alignments, or exact additive decompositions (`X = x_hat + r`) *before* thresholding, pooling, or discarding coordinates. Once a lossy map collapses `f(a) = f(b)`, no downstream model `g(f(a)) = g(f(b))` can recover the lost distinction.
2. **Lift `S` so valid joint explanations can coexist:** Parameterize hypotheses in a space that does not structurally forbid real compound states (e.g., full joint states `{00, 10, 01, 11}` instead of mutually exclusive switches; full covariance tensors instead of 1D scalars; explicit interaction terms).
3. **Guard every wider `S` against impostors:** Expanding `S` without sharper axes in `X` and calibrated null/complexity guards allows newly legal impostor combinations to overturn working cases. Every `S`-lifting experiment must pair its expanded hypothesis space with explicit single-cause, null, and impostor controls.

### Principle 3 — Multi-Modal Breadth Before Single-Method Depth
Before committing heavy engineering or compute to deep optimization of one solver, every major phase opens with a **low-cost, read-only cross-family separability probe** on exposed development data covering at least one representative from each distinct applicable mode family.

The probe must measure:
- **Marginal unique recovery:** Which failing cases each mode catches that earlier modes miss.
- **Pairwise redundancy / overlap matrix:** Which modes merely duplicate the same information under different names.
- **Control false-positive cost:** How often each mode misfires on paired null/impostor controls.

Never choose modes using global average scores alone.

### Principle 4 — Synthesize by *Constraint, Residual & Abstention* — Never Naive Averaging
Never fuse complementary modes by collapsing them into a single weighted average (`w_1 v_1 + w_2 v_2 + ...`), where blind modes dilute or outvote the one mode that actually observes the signal.

Synthesize complementary modes as an **ordered process**:
1. **Axis-specific constraints:** Assign each mode the exact distinction it uniquely measures (e.g., one mode constrains geometry/localization, another constrains temporal onset/dynamics, another constrains cross-sample recurrence or conservation laws).
2. **Iterative explain-and-subtract (reversible residual):** Keep unaltered `X` alongside the exact additive pair `(x_hat, r)` where `r = X - x_hat`, and re-examine `r` through complementary modes so fainter or masked components emerge cleanly.
3. **Coarse-to-fine & variance-aware chaining:** Run fast, exact, low-variance views first; deploy expensive or high-variance views only on ambiguous residuals or overlapping regions — pairing short local windows with broader context where local variance is too high.
4. **Explicit abstention & ambiguity sets:** Whenever combined modes remain consistent with multiple explanations `{S_1, S_2}`, preserve the ambiguity set and per-property uncertainty rather than forcing an arbitrary winner.

### Principle 5 — Prove *Achievability or Exact Limit*
Every research phase must terminate in one of three explicit, evidence-backed states:
1. **Achieved / Improved:** The synthesized multi-modal process yields a verified, net-positive improvement on pre-registered, unseen one-shot confirmation data while passing all safety and invariance controls.
2. **Open Internal Gap:** One or more untested or uncombined internal modes still separate failing cases that the active observer collapses — continue structured exploration.
3. **Proven Observability / Identifiability Limit:** Available evidence mathematically or physically cannot distinguish competing states `S_1 != S_2` (e.g., exact cancellation `A + (-A) = 0`, non-identifiable gauge symmetry, saturation/clipping erasure, or missing sensor degree of freedom). Document the exact equivalence class and name the specific **external sensor (`J`)**, context, or prior required to settle it. Stop trying to rotate away a non-identifiable ambiguity.

### Principle 6 — Pre-Registered Predictions & Unseen Data Are the Sole Arbiter
Diagnostic separation on exposed data proves only potential signal — never deployable generalization. Every synthesized process must issue falsifiable, pre-registered predictions and be judged on strictly disjoint, one-shot unseen confirmation data (`core/06`).

### Principle 7 — Keep the Search Open Beyond Any Fixed Catalog
No finite table of views exhausts a scientific domain. Treat every mode catalog as a living baseline: at each major phase, survey existing views, classify each as *active*, *evaluator-only*, *excluded (with reason)*, or *untested*, and propose at least one concrete new view or constraint combination outside the current catalog.
