# Study Results Report · `[STUDY_ID]` (`v1.0` — `E6` Two-Phase Compliant)

> **Phase 1 Neutral Zone (Strictly Above the Phase 2 Boundary):** Facts, file hashes, execution receipts, raw metric tables, and per-item case tables ONLY. Zero team verdicts, zero approval counts, zero prediction IDs/grades, zero narrative conclusions.

---

## 1. Execution Receipt & Frozen Artifact Pins

- **Protocol (Byte-Frozen):** `[path/to/PROTOCOL.md]` (SHA-256 `[64_hex]`)
- **Runner Module(s) (SHA-Locked):** `[path/to/runner.py]` (SHA-256 `[64_hex]`)
- **Primary Result JSON:** `[path/to/results.json]` (`[BYTES] B`, SHA-256 `[64_hex]`)
- **Run Metadata:** UTC `[START -> END]`, wall `[WALL_S] s`, workers `[N_WORKERS]`, exit code `0`, scientific retries `0`, gate waivers `0`
- **Integrity Checks:** `PRE == POST` SHAs `[K/K exact]`, `ARM-0` parity `[0 diffs]`, `skip_counts = 0`, `nonfinite = 0`, `main_blocked = 0`, `worker_blocked = 0`, `blind_queries_opened = 0`, `retired_blind_queries = 0`

---

## 2. Primary Metric & Gate Matrix

| Arm | Primary Metric | Delta vs `ARM-0` | Paired `p_1` (Holm) | Win / Tie / Loss | Null FP | Protected Controls | Hard Gates Passed | `all_pass` |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| `ARM-0` | `0.0000` | `+0.0000` | `—` | `—` | `0/N` | `PASS` | `K/K` | `REF` |
| `ARM-1` | `0.0000` | `+0.0000` | `0.0000` | `0/0/0` | `0/N` | `PASS` | `K/K` | `False` |

---

## 3. Cohort, Regime & Principle 8 Decomposition

- **Micro TP / FP / FN & Cohort Breakdowns:** `[Table of exact micro counts and regime slices]`
- **Principle 8 Operating Points (if applicable):** `measured_only` vs `measured + inferred(conf >= tau)` vs `measured + all_inferred`, plus `M = 10` adaptive tie-preserving ECE and Brier score (`tools/calibration.py`).

---

## 4. Per-Item Case Accounting (Gains, Losses & Strongest Counterexamples)

| Item ID | Cohort | `ARM-0` | Candidate | Delta | Transition (`Fixed` / `Broken` / `Changed Error` / `Unchanged`) | Observed Mechanism |
|---|---|---:|---:|---:|---|---|
| `[ID_1]` | `[Cohort]` | `0.0000` | `0.0000` | `+0.0000` | `Fixed` | `[Direct measurement]` |
| `[ID_2]` | `[Cohort]` | `0.0000` | `0.0000` | `-0.0000` | `Broken` | `[Counterexample]` |

<!-- E6_PHASE2_BOUNDARY -->

## 5. Coordinator Synthesis & Interpretation (Strictly Post-Boundary)

- **Outcome vs. Stopping Rule:** `[Plain-language summary of what worked, what failed, and which pre-registered branch fired]`
- **Retired Mechanisms (Move to `LEARNINGS.md`):** `[Exact list with reopening triggers]`
- **Carried Findings / Next Recommended Question:** `[Concrete next step or pivot]`

## 6. Provisional Prediction Grading (Coordinator — Pending Official Director Ruling)

> Subsets reported strictly separately. Official grades are issued by the Independent Research Director in `DIRECTOR_LOG.md`.

- **Scientific Predictions (`[N_SCI]`):** `[H] HIT · [P] PARTIAL · [F] FALSIFIED` (`[H%] / [P%] / [F%]`)
- **Binary Custody Checks (`2`):** `[C_H] HIT · [C_F] FALSIFIED` (official live verification by Custodian)

| Prediction ID | Subset (`scientific` / `custody`) | Observed Value | Provisional Grade | Evidence Reference |
|---|---|---:|:---:|---|
| `S1-[STUDY_ID]-P1` | `scientific` | `[val]` | `HIT / PARTIAL / FALSIFIED` | `results.json:...` |
| `C-[STUDY_ID]-P1` | `custody` | `0/0/0/0` | `HIT` | `results.json:custody` |
