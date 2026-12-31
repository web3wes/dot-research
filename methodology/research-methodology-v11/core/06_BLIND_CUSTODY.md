# Core 06 · Cryptographic Blind Custody, One-Shot Retirement & Human Spot-Checks

When an autonomous agent iterates rapidly on a benchmark, subtle data leakage and test-set overfitting are the #1 silent killers of scientific validity. This protocol enforces hard technical barriers — not honor-system promises.

---

## 1. Strict Partition Separation

Maintain a physical directory separation between three zones:
1. **`dev/` (Public Development Data):** Accessible to researchers and specialists for error analysis, attribution, ablations, and `dev`-locked calibration. **Never claim `dev` gains prove unseen generalization.**
2. **`blind_private/` (Custodian-Only Blind Vault):** Contains held-out evaluation ground truth, private pairing maps, generation seeds, and metadata.
   - **ONLY the Data Custodian** may list, read, or inspect this directory.
   - Researchers, specialists, and the Director NEVER read or recursively list it.
   - Excluded from version control via `.gitignore` + pre-commit guard + encrypted offline backup.
3. **`blind_public_inputs/` (Input-Only Blind Audio/Data, Opened Only at Authorized One-Shot Run):** Contains strictly the raw test inputs (no labels, no provenance leaking class/source identity), sealed with a cryptographic manifest (`opened = 0`, `permanently_retired = false`).

---

## 2. Runtime Filesystem Enforcement (`tools/custody_guard.py`)

Never rely on "we promised not to read blind files." Install a live Python runtime audit hook (`sys.addaudithook`) in both the main process and every spawned worker process before loading any data (`tools/custody_guard.py:install_audit_hook`):
- Monitors `open`, `os.listdir`, `os.scandir`, `os.walk`, `os.stat`, `os.lstat`, `os.path.realpath`, `glob.glob`, `shutil.*`, `subprocess.Popen`, `os.system`, etc.
- Immediately raises `PermissionError` and increments a blocked-attempt counter if any code path touches a forbidden private path, retired blind split, or unauthorized directory.
- Verified explicitly inside `--selftest` (`ST-4` / `ST-8`) by running live negative probes proving both main and worker hooks actually block forbidden accesses (`blocked_probes == expected`, `run_blocked == 0`).

---

## 3. One-Shot Blind Evaluation & Permanent Retirement (`0 -> 1`)

Every blind split is a **single-use scientific instrument**:
1. **Pre-Blind Lock:** Freeze candidate model(s), frozen champion baseline, exact evaluation script SHA-256, primary confirmatory test, safety gates, and predictions *before* opening the blind split.
2. **Pre-Grade Cryptographic Seal (`pre_grade_seal.json`):** Run inference strictly on blind inputs (zero ground-truth access), save predictions to disk, hash the predictions file (`SHA-256`), and write `pre_grade_seal.json` (`targets_opened = false`, timestamp, runner SHA, predictions SHA) **strictly BEFORE opening blind ground truth**.
3. **Grading & Independent Clean-Room Recount (`recount_receipt.json`):** Open ground truth strictly once to score the sealed predictions. Verify `recount_mismatches == 0`, `nonfinite == 0`, `PRE == POST` hashes on every frozen dependency, and `0` leaks across every public output file.
4. **Permanent Retirement (`retirement_receipt.json`):** Atomically mark the blind split `opened = 1`, `permanently_retired = true`, `retries = 0`. Once opened, **that split is permanently retired forever** — never retune on it and never re-claim it as unseen. Future evaluations require a freshly generated, strictly disjoint blind split (`0` item/source/seed overlap).

---

## 4. Zero-Leak Public Hygiene Scan

Before committing any protocol, runner, results JSON, or report, the Custodian runs an automated **zero-leak scan** (`tools/custody_guard.py:scan_text_for_leaks`) confirming `0` hits for:
- Private directory names, ground-truth filenames, or secret seeds
- Blind-set identifiers or source labels leaking into public logs/code
- API keys, tokens, credentials, or unintended host paths

---

## 5. Non-Blocking Blinded Human Verification (Anti-Metric-Drift Check)

Metrics can silently drift away from real human/domain quality even when every automated gate passes. Pair autonomous research with an optional, **non-blocking blinded human spot-check**:
- Sample `10–20` hard wins, edge cases, and controls from `dev` (NEVER from sealed blind splits).
- Present outputs under randomized blind tokens (`A` vs `B`) with identical normalization/cropping.
- Include at least **`2` hidden identical null pairs (`A == B`)** to calibrate the human evaluator's false-alarm rate.
- Keep the blind key (`manifest_PRIVATE.json`, gitignored) unrevealed until ratings are saved, then compute agreement/disagreement between human judgments and automated metrics.
- Pair side-by-side `A` vs `B` checks with **isolated candidate-only inspection** (especially after relaxing or refining an automated gate) so a clean reference cannot perceptually or visually mask artifacts inside the candidate.
- For full-extent diagnostic visuals/artifacts used in human or agent review, enforce **causal write-ordering** (`mtime(diagnostic_view) >= mtime(audit_json)`) and stamp machine-checked full-extent coverage metadata (`Core 08`).
- Run asynchronously so human review informs direction without stalling autonomous loops.
