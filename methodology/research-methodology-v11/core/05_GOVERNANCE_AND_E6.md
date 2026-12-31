# Core 05 · Governance, `E6` Two-Phase Blind Oversight & SHA-Locked Execution

Independent oversight fails when a reviewer reads a persuasive summary or a "unanimous 5/5 APPROVE" headline *before* inspecting raw evidence. The `E6` Two-Phase Protocol eliminates confirmation bias and rubber-stamping structurally.

---

## 1. The `E6` Two-Phase Blind Review Protocol

Every major decision gate (Protocol Freeze, Runner SHA-Lock, Report Certification) follows a strict two-phase sequence verified by `tools/e6_check.py`:

### 1.1 Hard Document Boundary (`<!-- E6_PHASE2_BOUNDARY -->`)
Every protocol (`PROTOCOL.md`) and report (`REPORT.md`) MUST contain **exactly one** line:
```html
<!-- E6_PHASE2_BOUNDARY -->
```
- **Strictly ABOVE the boundary (Phase 1 neutral zone):**
  - Exact file paths, byte sizes, line counts, SHA-256 digests, git commit hashes
  - Objective math definitions, experimental arms, controls, and raw metric tables
  - **ZERO** specialist votes, approval counts (`"5/5"`, `"unanimous"`), discussion thread references, prediction IDs/grades, or narrative verdicts
- **Strictly BELOW the boundary (Phase 2 zone):**
  - Locked specialist predictions (in protocols)
  - Coordinator interpretation, synthesis, and provisional prediction grades (in reports)

### 1.2 Neutral Director Summons & Pre-Review Commit Hygiene
When summoning the Independent Research Director (or committing artifacts prior to Director review):
- **Never include** panel verdicts, `"APPROVE"`, `"CUSTODY CLEAR"`, `"0 blockers"`, approval counts, or message summaries in the summons or git commit subject.
- Provide **only** factual pointers: file paths, byte sizes, SHA-256 digests, commit hashes, `--selftest` execution receipts, factual list of any code-vs-spec deltas submitted for independent ruling, and the message range to open *strictly after Phase 1 seal*.
- Never mention or tag the Director inside specialist review threads (prevents accidental early waking).

### 1.3 Cryptographic Phase 1 Seal Before Opening Team Discussion
1. The Director inspects **only** primary files (above `<!-- E6_PHASE2_BOUNDARY -->`, raw code, raw result JSONs, hashes, git diffs) and writes Phase 1 findings + provisional rulings (or independent Director predictions `D-*-P1..P3`) to `DIRECTOR_LOG.md`.
2. The Director **seals Phase 1 on disk** by recording the exact file size, line count, and **SHA-256 hash of `DIRECTOR_LOG.md`** (`tools/e6_check.py seal`) *before* reading any specialist thread or anything below `<!-- E6_PHASE2_BOUNDARY -->`.
3. Only **after** sealing Phase 1 does the Director open team reviews and post-boundary sections, explicitly recording every convergence, disagreement, and anti-self-bias correction in Phase 2 before issuing final rulings.

---

## 2. Three-Gate Execution Lifecycle (Zero Code Before Spec, Zero Run Before SHA-Lock)

Every study progresses through three strict, auditable gates:

1. **Gate 1 — Protocol Ratification & Byte-Freeze:**
   - Author `PROTOCOL.md` with hypotheses, arms, controls, stop rules, and pre-registered predictions (`scientific` and `custody` separate).
   - Clear read-only specialist + custodian review (`0` blockers).
   - Commit & push (`E6`-neutral subject) -> Director `E6` review -> **byte-freeze `PROTOCOL.md`** (zero edits afterward; any later binding clarification is recorded cleanly as an explicit Director Amendment in `DIRECTOR_LOG.md`).
2. **Gate 2 — Runner Implementation, Synthetic `--selftest` & SHA-Lock:**
   - Author experiment code (`0` dataset execution yet).
   - Build a mandatory **pure-synthetic `--selftest` suite (`0` real data touched, `0` disk writes, `0` bytecode side effects)** verifying:
     - **ST-1 (Exact Nuisance Invariances):** scale/gain (`0.5x`, `2.0x`, extreme orders of magnitude), channel/coordinate symmetry, permutation invariance
     - **ST-2 (Null & Abstention Controls):** zero/noise inputs, rank-deficient edge cases, boundary guards
     - **ST-3 (Positive Synthetic Controls):** known planted ground-truth signals confirming each proposed mechanism fires cleanly with zero ghost artifacts
     - **ST-4 (Multi-Worker IPC & Shutdown Safety):** real multi-process spawn round-trip + clean sentinel shutdown + live runtime audit-hook block verification
     - **ST-5 (Calibration / Downstream Math):** edge-case invariance & numerical stability
     - **ST-6 (Gate & Safety Logic):** exact pass/fail transitions on synthetic boundary cases
     - **ST-7 (Statistical & Reporting Parity):** exact test statistics, multiple-testing corrections, causality/provenance tag cross-checks
     - **ST-8 (Custody & Hygiene):** all pinned file SHAs exact, runtime hooks active, clean output paths, zero forbidden tokens, zero disk writes
     - **ST-9 (Scale-Horizon, Numerical Precision & Atomic I/O):** long-horizon `float64` / `int64` exactness past `2^24` steps, absence of silent buffer/length truncation caps, bounded-memory streaming diagnostics, and thread-safe atomic writes (`Core 08`)
   - Run `--selftest` cleanly **twice back-to-back**, clear specialist + custodian code audit to `0` blockers, commit & push -> Director `E6` review -> **SHA-lock all runner files** and authorize **strictly `1` execution**.
3. **Gate 3 — Single Run, Report & Certification:**
   - Checkpoint the Gate 2 Director log before launching the run.
   - Execute **strictly `1`** run of the SHA-locked runner (`0` code edits, `0` silent retries).
   - Verify `PRE == POST` SHAs across all frozen dependencies, live fail-closed subprocess custody handshake, exact parity against frozen baseline anchors, `0` non-finite outputs, and `0` skipped items.
   - Generate every report table and headline number **programmatically from primary disk JSON/logs** (zero hand-transcribed summary literals) into an `E6`-compliant `REPORT.md`, clear `5/5` audit -> Director `E6` review -> certify, byte-freeze, grade predictions officially, and decide next step (`follow-up adjustment` vs `STOP`).

---

## 3. Infrastructure Crash vs. Scientific Retry

- **Scientific retry (`0` allowed):** Changing code, thresholds, or seeds after inspecting any real experimental output counts as a retry and is strictly forbidden without a new pre-registered protocol.
- **Pure infrastructure abort (e.g., OS file-lock error, OOM, IPC deadlock):** If a run crashes cleanly **having written zero scientific outputs and exposed zero metrics**, stop immediately, preserve the crash log, request a narrow Director recovery micro-gate authorizing the minimal infra-only patch, record the multi-SHA lineage (`R1 -> R2`), re-run `--selftest` and custody clearance, and launch the single authorized run (`0` scientific retries consumed).

---

## 4. Byte-Exact Repository Hygiene

- Enforce `core.autocrlf = false` and `.gitattributes` `* -text` so cross-platform Git never alters line endings (`CRLF` vs `LF`) and breaks SHA-256 pins.
- Use UTF-8 with LF (`\n`), trailing newline, and zero stale bytecode caches (`python -I -B`, `PYTHONDONTWRITEBYTECODE=1`).
- Install a pre-commit custody/size/secret guard so private splits, secrets, or unapproved binaries can never enter version control.
