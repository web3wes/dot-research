# Study Protocol · `[STUDY_ID]` — `[SHORT_DESCRIPTIVE_TITLE]`

- **Status:** `v1.0 — DRAFT (Pre-Ratification; ZERO runner authoring/execution until Director Gate 1 freeze)`
- **Data Scope:** `dev` ONLY (`0` sealed blind queries; `0` retired blind splits touched)
- **Active Champion Baseline (Frozen):** `[BASELINE_NAME]` (`path/to/baseline.py`, SHA-256 `[64_HEX_SHA]`)
- **Adjustment Cap:** Maximum `1` pre-authorized follow-up adjustment (`a -> b`, zero `c`-loop)
- **Prior Stage Attribution Anchor:** `[path/to/stage0_attribution.json]`, SHA-256 `[64_HEX_SHA]`

---

## 1. Active Question, Failure Contrast & Attribution Basis

- **Single Active Question:** `[One crisp falsifiable question]`
- **Concrete Failing Case vs. Protected Control:**
  - Failing case ID: `[FAIL_ID]` — expected `[EXPECTED]`, baseline produced `[ACTUAL]` (`[UNITS]`)
  - Matched healthy control ID: `[CTRL_ID]` — baseline produced `[HEALTHY_OUTPUT]`, must remain intact
- **Attribution Evidence:** `[Summary of Stage 0 error decomposition justifying why this axis is prioritized over rivals]`
- **Strongest Rival Discipline / Hypothesis:** `[Rival mechanism + what observation would favor the rival instead]`
- **Observer-Parity Verification:** `[Confirm all compared arms receive equivalent permitted information and identical grading rules]`

---

## 2. Complementary Perception Modes & Possibility Space (`core/02`, `core/03`)

| Mode / View | Evidence Class (`Internal` / `External`) | Info Cost (`Reversible` / `Summary` / `Model` / `Extra`) | Property Uniquely Constrained | Collision / Failure Pair | Status (`Active` / `Untested` / `Excluded`) |
|---|---|---|---|---|---|
| `[Mode A]` | `Internal` | `Reversible` | `[Property]` | `[Case A vs Case B]` | `Active` |
| `[Mode B]` | `Internal` | `Summary` | `[Property]` | `[Case A vs Case B]` | `Active` |
| `[External J]` | `External` | `Extra-Evidence` | `[Property]` | `[N/A]` | `Held` |

- **Fusion Rule:** Constraint intersection + exact reversible residual (`r = X - x_hat`) + explicit abstention (zero destructive averaging on the only path).
- **Principle 8 Inferred Layer (if applicable):** `n_principle8_arms = [0 or N]`. If `> 0`, specify exact `evidence_status` tagging, `dev`-locked `M = 10` tie-preserving ECE calibration, individual audit log schema, and ground-truth-free reversible cut-out rule.

---

## 3. Experimental Arms (Single-Factor Contrasts)

1. **`ARM-0` (Frozen Reference Parity Control):** Exact re-execution of frozen champion (`0.0` parity tolerance required against stored reference).
2. **`ARM-1` (`[Single Factor 1]`):** Exact mathematical definition, coordinate frame, edge-case floors, nuisance invariances (`0.5x/2.0x` scale, channel/coordinate symmetry), and added causality/latency budget.
3. **`ARM-2` (`[Single Factor 2]`):** Exact mathematical definition...

---

## 4. Controls, Promotion Gates, Stopping & Reversal Rules

- **Hard Safety & Invariance Gates (Zero Waivers):**
  - `G-SAFE-1` (Parity): `ARM-0` reproduces frozen reference to exact tolerance.
  - `G-SAFE-2` (Nuisance Invariance): `max_diff <= 1e-12` under scale/symmetry transforms.
  - `G-SAFE-3` (Null / Impostor Controls): false-positive count `<= [CAP]` on null/impostor suite.
  - `G-SAFE-4` (Protected Successes): zero regression beyond tolerance on protected control IDs.
- **Primary Lift Gate:** `[Exact metric, minimum delta, paired test & Holm-corrected alpha, minimum cohort win ratio]`.
- **Decision / Action Map:**
  - If `>= 1` arm passes ALL hard safety + lift gates: advance strictly winning single factor(s) to capped `b` integration (or pre-blind lock).
  - If `0` arms pass: **STOP `[STUDY_ID]` hermetically**, retain frozen champion, log retired mechanisms in `LEARNINGS.md`, and pivot to `[NAMED_NEXT_AXIS]`.

---

## 5. Mandatory Pure-Synthetic `--selftest` Contract (`ST-1..ST-8`, `0` Real Data)

- `ST-1`: Exact nuisance invariance (`0.5x / 2.0x`, extreme dynamic range, symmetry)
- `ST-2`: Null / zero-signal / rank-deficient abstention controls
- `ST-3`: Planted positive synthetic controls proving each arm fires cleanly without ghost artifacts
- `ST-4`: Multi-worker `spawn` IPC + sentinel shutdown + live worker audit-hook block check
- `ST-5`: Calibration / downstream numerical stability (`M = 10` ECE, variance floors, cut-out gate)
- `ST-6`: Exact pass/fail boundary tests on promotion & safety gate logic
- `ST-7`: Statistical test, Holm correction, and provenance/causality tag cross-check
- `ST-8`: All pinned SHA-256 anchors exact, `0` real data touched, `0` disk writes, `0` bytecode caches

---

## 6. Frozen Input Pins (`SHA-256`)

| Artifact | Exact Path | SHA-256 |
|---|---|---|
| Frozen Baseline | `[path]` | `[64_hex]` |
| Dataset Manifest | `[path]` | `[64_hex]` |
| Blind Seal Receipt (`opened=0`) | `[path]` | `[64_hex]` |

<!-- E6_PHASE2_BOUNDARY -->

## 7. Pre-Registered Locked Predictions (Strictly Post-Boundary)

> Always track **Scientific Predictions** and **Binary Custody Checks** strictly separately. Independent Director predictions (`D-[STUDY_ID]-P1..P3`) are locked in `DIRECTOR_LOG.md` during Phase 1 before reading this section.

### 7.1 Scientific Predictions (`[N_SCI]` Total)
- **`S1-[STUDY_ID]-P1` (`[Specialist 1]`):**
  - Metric path: `[json.path.to.metric]`
  - `HIT`: `[Exact inequality]`
  - `PARTIAL`: `[Disjoint middle range]`
  - `FALSIFIED`: `[Exact complement]`
- *(Repeat for all specialist scientific predictions)*

### 7.2 Binary Custody Checks (`2` Total — Reported Strictly Separately)
- **`C-[STUDY_ID]-P1` (Custodian):** `HIT` iff `blind_queries_opened == 0`, `retired_blind_queries == 0`, `main_blocked == 0`, `worker_blocked == 0`, all `PRE == POST` SHAs exact, `0` non-finite values, `0` skipped items; else `FALSIFIED`.
- **`C-[STUDY_ID]-P2` (Custodian):** `HIT` iff `0` leak hits across all code, JSON outputs, and reports (`0` private paths/seeds/blind tokens); else `FALSIFIED`.
