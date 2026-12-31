# Custodian Boundary, Streaming & Blind Evaluation Protocol · `R71-Branch-G`

**Status:** Active · Verified Read-Only Against `AB-Lab` & `immutable_export/R71-handoff`  
**Owner:** Data Custodian & Blind Evaluator (`custodian`)  
**Scope:** Strictly `<DOT_WORKSPACE>/R71-Branch-G/branch/` (zero writes to `AB-Lab/`, `immutable_export/`, `soul-midi-pipeline/`, or `agent-sound-search/`).  
**Governing Contracts:** `DATA.md`, `TEAM.md`, `EVIDENCE_PRESERVATION.md` (`1.0.0`), `RESEARCH_GOAL.md` (`1.2.1`), `Research-Methodology-v10`, `BRANCH_INIT.json`.

---

## 1. Verified Read-Only Environment & Integrity Checkpoints

All baseline integrity and streaming checks were executed read-only with assertions enabled (`python -B`, `__debug__ == True`) and zero modifications to any source or export file:

| Check | Command / Source | Result |
|---|---|---|
| Export manifest | `python -B verify.py` | **PASS** · `827` files verified in `immutable_export/R71-handoff` |
| Source audio bank inventory | `python -B verify.py AB-Lab` | **PASS** · `788` files verified in `AB-Lab` (`data-inventory.json`) |
| Historical decision recount | `verify.py` (`UpperIdentity01`) | **PASS** · `14,378` note decisions -> `5,824` edits (`old`: `134` `111`, `8` `110`, `10` `011`, `8` `101`; `new`: `141` `111`, `19` `011`) |
| Goal & methodology lock | `research_goal.signature()` | **PASS** · `goal_version 1.2.1` (`7d4653e4...`), `methodology_version 10` (`1b442294...`) |
| Portable v10 formal checker | `node Research-Methodology-v10/verify.cjs` | **PASS** · `7/7` checks |
| Quick custodian stream check | `python -B custodian.py AB-Lab` | **PASS** · first enrollment + first query verified on both `old` and `new` |
| **Full 2,440-recording stream check** | `python -B custodian.py AB-Lab --full` | **PASS** (`32.61 s`) · `old` (`667` enroll + `553` query) and `new` (`667` enroll + `553` query) verified bit-for-bit against `transport.json` (including all SciPy `fftconvolve` filtered signals on `old`) |
| Cross-copy control parity | SHA-256 comparison `immutable_export` vs `AB-Lab` | **PASS** · byte-identical on `pairing.json`, `composition.json`, `enrollment.json`, `lessons.json`, `transport.json`, `summary.json`, `complete.csv`, `cases.csv` |

### Verified Runtime & Frozen Control Digests

- **Verified Python Runtime:** `<DOT_WORKSPACE>/soul-midi-pipeline/.venv/Scripts/python.exe` — Python `3.11.13`, NumPy `2.4.6`, SciPy `1.17.1`.
- **Canonical 2,440-Recording Input Fingerprint** (matching `UpperIdentity01/verified.json` and `IndependentAtoms01/verified.json`):
  - `samples`: `680504f6b0acea021c539ebf958a3799eb1ea2a6ca227094092e7035bdf7147e` (`36,669` unique `6000 × 2` `<f8` tiles = `3,520,224,000` bytes)
  - `windows`: `78cb62cf13152658297cb7828f67c8e465127f99b3b90453e8d879819fb0f81b` (SHA-256 over all `2,440` `[498000, 582000)` support window digests)
  - `book`: `1d6b759e5dcf551ff42476694c064b391dbeeb289c56fcbe63ef918f63d94e74` (SHA-256 of `(667, 49)` `<f8` public enrollment label matrix)
  - `records`: `2440`
- **Pinned Immutable Export Artifact SHA-256 Digests:**
  - `custodian.py`: `b8799824bc06851e9cdff2bcbd1f1a021c272cdcb45f96ec3699ff5087135434`
  - `verify.py`: `400b38b5ff50d3c81c30bdf78097e0a8f40fdadab2ede823fc89bb3bb7a9c485`
  - `research_goal.py`: `e5db6ce56984a692be58322a0c08127f220893cca8b75dfd61895bb5bae75607`
  - `manifest.json`: `9244d32a96c9a5671db34cefe54001ed1c09e98d996b5272de8b79786613ac15`
  - `data-inventory.json`: `168368a06c893e0d0d06208225da1286c0f98f0c30d381b4b7c603ec6fa56aa4`
  - `separation/FreshAcceptance01/anonymous/lessons.json`: `f417ddf3b615399f55ceff723bab3caec5e9764bc76bea0b3de0a7f07cd32841`
  - `separation/StateExchange01/enrollment.json`: `e8baf03f4adfc952f9cd3efc4ead5403ed4d9e770b122fc373a4c3159fdb42ca`
  - `separation/TransferSource01/pairing.json`: `949e1a63481d978a23588c925e374cb5bbe20e409f1a024fe543f54cdc0991e2`
  - `separation/FullScoreTransfer01/composition.json`: `44c998525d0dc555d5974753ccd3e6a01ff9df59b74b0b0ab219df247f3dd54e`
  - `separation/UpperIdentity01/transport.json`: `5d5e0924270ca0949061ecbb16666443227e0b663e4950e66aa274cd1cd0b9d0`

---

## 2. Read-Only Streaming Contract (`old` and `new` Panels)

Only the trusted custodian preparation side may call `custodian.stream(DATA_ROOT, panel, kind)` with `DATA_ROOT = <DOT_WORKSPACE>/AB-Lab`. Inference workers **must never** import `custodian.py`, open `AB-Lab/`, or read `immutable_export/`.

### 2.1 Panel Routing & Opposite-Bank Symmetry

Let `banks = ['KeyReturnConfirm01', 'FreshAcceptance01']` and source index `(panel == 'new') ^ (kind == 'enrollment')`:

| Panel | Kind | Read-Only Source Bank | `transport.json` Slice | Count | Audio Construction (Custodian Side) |
|---|---|---|---:|---:|---|
| `old` | `enrollment` | `FreshAcceptance01` (opposite bank) | `0 .. 666` | `667` | Decode 196 24-bit stereo WAVs (`576,000 × 2` int32, verifying WAV & MIDI SHA-256), linearly sum per `lessons.json['refs']` into `w[6000:-6000]` of `(588000, 2) <f8`. |
| `old` | `query` | `KeyReturnConfirm01` | `667 .. 1219` | `553` | First `537`: load `(576000, 2)` int32 from `anonymous/waves.npz`, apply `material(x, changed)` (zero-pad `(6000, 6000)` to `<f8`; apply archived 2,401-tap Hanning-windowed cosine `fftconvolve` when processed, zeroing analytically zero-support FFT roundoff `< 1e-5`). Final `16` (`537..552`): exact linear sum of two constituent single interiors via `FullScoreTransfer01/composition.json['old']`, zero-padded via `material(..., False)`. |
| `new` | `enrollment` | `KeyReturnConfirm01` (opposite bank) | `1220 .. 1886` | `667` | Same verified 24-bit WAV decode & linear sum construction from opposite bank (`KeyReturnConfirm01`). |
| `new` | `query` | `FreshAcceptance01` | `1887 .. 2439` | `553` | First `537`: load native `(588000, 2) <f8` from `anonymous/waves.npz`. Final `16` (`537..552`): exact linear sum of two constituent single interiors via `FullScoreTransfer01/composition.json['new']`, zero-padded via `material(..., False)`. |

### 2.2 Mandatory Per-Signal Verification Invariants

Every recording `w` across all `2,440` streamed items must satisfy ALL of the following assertions before leaving custodian preparation:

1. **Exact Tensor Geometry & Immutability:** `w.shape == (588000, 2)`, `w.dtype == np.dtype('<f8')` (little-endian IEEE 754 float64), `48,000 Hz`, `np.isfinite(w).all()`, `w.flags.writeable == False`.
2. **Evidence Preservation (`P01`/`P02`):** Original signed digital PCM units (`24-bit` integer scale embedded lossless in `float64`), exact stereo channel identity `(L, R)`, exact `G = 6,000`-sample (`125 ms`) head/tail guards around `576,000` active frames (`12.0 s`; total `12.25 s`), and intact tails. Zero normalization, scaling, resampling, mono-summing, or cropping on the primary path.
3. **Matched Registered Support:** Frames `[498000, 582000)` (`84,000` frames = `1.75 s`, tile indices `83:97` of `98` × `6,000`-frame tiles). The full `(588000, 2)` record remains accessible alongside the registered support coordinates; matched R71 comparisons constrain evaluation to `[498000, 582000)` unless a new branch is explicitly declared and registered (`DATA.md`).
4. **Dual Cryptographic Identity:**
   - Full recording SHA-256 `digest(w) == transport.json['recordings'][i]['audio']`
   - Matched support SHA-256 `digest(w[498000:582000]) == transport.json['support'][i]`
5. **Nonzero Enrollment/Query Disjointness:** Within each panel, the set of `666` nonzero enrollment support-window SHA-256 hashes (`0..665`) has empty intersection with all `553` query support-window SHA-256 hashes.
6. **Zero Tolerance for Floating-Point Drift:** Any hash mismatch (e.g., from a changed NumPy/SciPy version on `fftconvolve`) is an unresolved reproduction failure. Halt immediately, preserve both versions, and investigate — **never** round, normalize, or bypass assertions.

---

## 3. Inference Worker Interface: Permitted vs. Quarantined Data

### 3.1 Public Enrollment Fields Permitted to Inference Workers (`667` rows per panel)

For a single panel (`old` OR `new`, reset completely between directions), inference workers may receive ONLY:

| Field | Type / Shape | Permitted Contents |
|---|---|---|
| `enroll_id` | opaque string `e_000 .. e_666` | Panel-local opaque enrollment identifier |
| `waveform` | read-only `ndarray(588000, 2, '<f8')` | Intact stereo recording at `48 kHz` (`w.flags.writeable == False`) |
| `support_slice` | `(498000, 582000)` | Registered `1.75 s` (`84,000`-frame) matched support coordinates |
| `labels` | `tuple[int, ...]` / `ndarray(667, 49, '<f8')` | Permitted MIDI pitch labels in `36 .. 84` (`C2 .. C6`, `49` columns) |

**Verified Public Enrollment Breakdown (identical label matrix `book` on both panels):**
- **Total rows:** `667`
- **Single-tag rows (`len(label) == 1`):** **`490`** rows — exactly **`10`** rows per pitch across all `49` permitted MIDI keys `36 .. 84` (internally composed of `196` isolated single takes + `294` same-key two-take mixtures; sub-type distinction is **not** exposed in the public label contract).
- **Two-pitch combo rows (`len(label) == 2`):** **`176`** rows — exactly `16` rows each across `11` unique two-pitch label sets: `(36, 48)`, `(39, 52)`, `(40, 47)`, `(40, 52)`, `(40, 53)`, `(40, 64)`, `(42, 54)`, `(42, 55)`, `(52, 53)`, `(52, 64)`, `(54, 55)`.
- **Empty control (`len(label) == 0`):** **`1`** row (index `666`, label `()`, exact all-zero stereo waveform).

**Strictly Withheld Enrollment Metadata (Custodian-Only):**
- `StateExchange01/enrollment.json` (source filenames, instrument program tags, velocities, MIDI command hashes, cross-bank source indices).
- `FreshAcceptance01/anonymous/lessons.json['refs']` (latent source-component graph — not yielded by `custodian.stream()` and not passed to workers).
- Any enrollment or query waveform/metadata from the opposite panel.

### 3.2 Anonymous Query Tensors Permitted to Inference Workers (`553` rows per panel)

For a single panel (`old` OR `new`), inference workers may receive ONLY:

| Field | Type / Shape | Permitted Contents |
|---|---|---|
| `query_id` | opaque string `<panel>_q000 .. <panel>_q552` | Opaque identifier assigned under a custodian-private random permutation `π_panel` of `{0, ..., 552}` |
| `waveform` | read-only `ndarray(588000, 2, '<f8')` | Intact stereo recording at `48 kHz` (`w.flags.writeable == False`) |
| `support_slice` | `(498000, 582000)` | Registered `1.75 s` (`84,000`-frame) matched support coordinates |

**Mandatory Query-Side Isolation Rules:**
1. **Opaque Permuted Identifiers (No Order-as-Feature):** The custodian generates a private random permutation `π_panel` per panel before handing queries to inference. Private roster order is NEVER exposed to inference workers, and `π_panel` stays strictly inside the custodian private boundary.
2. **One Query at a Time / Provable Row Independence:** Workers must process one query at a time (or algebraically row-independent batches verified by a mandatory pre-run unit fixture confirming bit-identical output when a query is scored alone vs. in a shuffled batch). Zero cross-query statistics, zero batch normalization across queries, zero transductive adaptation.
3. **Full Reset Between Directions:** `old` and `new` runs execute with cleanly reset model state (prefer separate worker process invocation or explicit state re-initialization verified to carry zero state across panels).
4. **Hard Runtime & Filesystem Sandbox:** Every inference worker executes under:
   - `python -I -B` (isolated mode, no bytecode writes, assertions enabled `__debug__ == True`)
   - Single-thread CPU-only environment (`MKL_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `NUMEXPR_NUM_THREADS=1`, `BLIS_NUM_THREADS=1`, `VECLIB_MAXIMUM_THREADS=1`, `CUDA_VISIBLE_DEVICES=''`, `DISABLE_GPU_DSP='1'`, `threadpool_limits(1)`)
   - `sys.addaudithook` filesystem/process/network guard (modeled on `BassRegister01/worker_dg.py:guard()`): permits read-only access ONLY to the custodian-prepared anonymous input buffer and write access ONLY to the worker's assigned output subdirectory inside `R71-Branch-G/branch/runs/<run_id>/workers/<arm>/`; blocks all `AB-Lab/`, `immutable_export/`, `custodian_private/`, `subprocess.*`, `socket.*`, and directory enumeration outside the worker sandbox.

### 3.3 Strictly Quarantined Custodian-Only Assets (Zero Leakage Policy)

The following assets may be accessed **exclusively** by the custodian/evaluator (read-only from `AB-Lab/` / `immutable_export/` or inside `R71-Branch-G/branch/custodian_private/`), and must **NEVER** be posted to the swarm board, embedded in worker-readable files, or leaked in prompts/logs:

- `TransferSource01/pairing.json` (private query UIDs, roster order, targets, eligibility flags)
- `FullScoreTransfer01/composition.json` (two-octave composition links)
- `KeyReturnConfirm01/private.json` and `FreshAcceptance01/private.json` (source/role registries)
- `StateExchange01/enrollment.json` (instrument/velocity source maps)
- Custodian permutation maps `π_old`, `π_new` and permutation RNG seeds
- Private query-to-target, query-to-audio-hash, and query-to-cohort join tables (`custodian_private/<run_id>/`)

---

## 4. Resource & Storage Discipline (`R71-Branch-G`)

- **Write Boundary:** Write ONLY under `R71-Branch-G/branch/`. Zero writes to `AB-Lab/`, `immutable_export/`, or production repositories.
- **CPU-Only Execution:** GPU is off-limits while shared with peer (`CUDA_VISIBLE_DEVICES=''`, `DISABLE_GPU_DSP='1'`).
- **Disk Budget (`~9.29 GB` free at branch init):**
  - Never copy raw WAV/NPZ banks into `branch/`.
  - A full 2-panel tile store (`36,669` tiles × `96,000` bytes) occupies `3.52 GB`. To maintain ample disk headroom (`>= 4.0 GB` free required at all times), the custodian should construct **panel-scoped transient read-only tile buffers** (`~1.76 GB` per panel, `old` then `new`), verify tile SHA-256 before and after worker execution, and immediately unlink the transient tile buffer upon worker seal.
  - Retain only compact sealed numpy prediction arrays, JSON receipts, and sanitized audit tables.

---

## 5. Seal/Hash Handoff Format & Blind Grading Workflow

Every branch experiment follows a strict **5-phase cryptographic handoff** combining `UpperIdentity01`/`IndependentAtoms01` sealing with portable `Research-Methodology-v10/formal/check.cjs` validation.

### 5.1 Run Directory Layout (`R71-Branch-G/branch/runs/<run_id>/`)

```text
R71-Branch-G/branch/
  runs/<run_id>/
    plan.json                  # Pre-registered v10 plan (passes `node check.cjs plan.json`)
    Protocol.md                # Frozen human-readable protocol & decision rules
    pre_run_manifest.json      # Phase 1: code/env/plan/input hashes + perm_commit_sha256
    workers/<arm>/             # Phase 2: isolated worker sandbox outputs (opaque IDs only)
      ready.json               #   PID, single-thread proof, fixture pass, input digest echo
      scores_<route>.npy       #   (553, 49) or (553, K) float64 continuous evidence (per panel)
      calls_<route>.npy        #   (553, 49) int8 ternary calls in {-1, 0, 1} (per panel)
      proof.json               #   inverse/fidelity checks, timing, wall/CPU stats, array digests
      seal.json                #   SHA-256 of every file written by worker + resource usage
      worker.log               #   stdout/stderr log
    pre_grade_seal.json        # Phase 3: custodian lock BEFORE reading private answer keys
    decisions.npz              # Phase 3: frozen opaque-ID calls & continuous evidence arrays
    grade_summary.json         # Phase 4: sanitized public-safe aggregate & cohort grade receipt
    observations.json          # Phase 4: v10 `check.cjs` paired case observations (opaque/sanitized IDs)
    Batch.md                   # Phase 4: concise human-readable batch summary (zero private leakage)
    review.json                # Phase 4/5: v10 formal review (passes `node check.cjs review.json`)
    recount_receipt.json       # Phase 5: independent readback verification receipt
  custodian_private/<run_id>/  # QUARANTINED (Custodian & Authorized Non-Inference Auditor ONLY)
    perm_map.json              #   π_old, π_new, RNG seed (matches perm_commit_sha256)
    complete_private.csv       #   full 553-row per-panel private join (all 49 pitches)
    cases_private.csv          #   full 224-trio per-panel private join (X/B/U status)
    verified_private.json      #   full private-side audit & 6-guard replay residuals
```

### 5.2 Phase-by-Phase Sealing & Handoff Specification

#### Phase 1 — Pre-Run Registration & Code Lock (`pre_run_manifest.json`)
Before any worker runs:
1. Validate `plan.json` via `node Research-Methodology-v10/formal/check.cjs runs/<run_id>/plan.json` (must exit `0`); record returned `plan_sha256`.
2. Record SHA-256 of every worker module, custodian harness script, `Protocol.md`, `research_goal.py` signature (`1.2.1` / `v10`), Python/NumPy/SciPy versions, and pinned `DATA_ROOT` inventory digests.
3. Generate custodian-private permutations `π_old`, `π_new`, write `custodian_private/<run_id>/perm_map.json` (exclusive create `'x'`), and publish ONLY its digest `perm_commit_sha256 = sha256(perm_map.json)` into `pre_run_manifest.json`.
4. Verify free disk `>= 4.0 GB` and confirm zero GPU devices visible.

#### Phase 2 — Blind Inference & Worker Seal (`workers/<arm>/seal.json`)
For each panel (`old`, then `new`, completely reset):
1. Custodian streams `667` enrollment `(w, labels)` pairs + `553` permuted anonymous query `w` arrays via `custodian.stream()`, asserting all full-signal and `[498000, 582000)` SHA-256 digests match `transport.json`.
2. Worker verifies input digests (`samples`, `windows`, `book`), runs deterministic synthetic unit fixtures (including: zero/empty input -> all `0`, half-gain/level control, tie/unresolved -> `-1`, exact inverse check for any invertible auxiliary view, and single-query vs shuffled-batch bit-identity check), writes `ready.json`.
3. Under `sys.addaudithook` sandbox, worker computes continuous evidence arrays AND discrete ternary calls `calls ∈ {-1, 0, 1}^{553 × 49}` (using the pre-registered decision rule; `int8`, finite floats, zero NaNs/Infs).
4. Worker writes all `.npy`/`.json` files exclusively (`'x'`/`'xb'`), immediately reads back every saved file to assert exact `np.array_equal` / JSON equality, and seals SHA-256 digests + process/CPU timing into `seal.json`.
5. If multiple concurrent arms run in parallel, supervisor records OS process CPU ticks (`cpu.json`) verifying positive CPU progress during a shared wall-clock overlap (`overlap_ns > 0`, `min(cpu_progress_ns) > 0`).

#### Phase 3 — Pre-Grade Decision Freeze (`pre_grade_seal.json` + `decisions.npz`)
**BEFORE** opening `TransferSource01/pairing.json` or any target key:
1. Custodian verifies zero drift in all code files, `plan.json`, `pre_run_manifest.json`, and transient tile buffer SHA-256 (then unlinks transient tile buffer).
2. Custodian assembles `decisions.npz` (`allow_pickle=False`) containing, for every planned route and both panels (`old`, `new`), the frozen opaque-ID `calls` (`(553, 49) int8`) and unthresholded continuous `scores` / `margins` (`float64`), with immediate readback equality assertion.
3. Custodian writes `pre_grade_seal.json` (`'x'`) containing:
   - `run_id`, `utc_timestamp`, `plan_sha256`, `pre_run_manifest_sha256`, `perm_commit_sha256`
   - `input_fingerprint` (`samples`, `windows`, `book`, `records == 2440`)
   - `code_sha256` map and `worker_seals_sha256` map
   - `decisions_npz_sha256` and per-array tensor SHA-256 digests
   - `private_targets_opened: false`
4. Custodian records `pre_grade_seal_sha256` (immutable commitment point — no inference edits or tuning permitted after this hash is minted).

#### Phase 4 — Single Blind Private Grade (Custodian-Only)
1. Custodian asserts `sha256(pre_grade_seal.json)` and `sha256(decisions.npz)` match the locked commitment, and `sha256(perm_map.json) == perm_commit_sha256`.
2. Custodian reads `TransferSource01/pairing.json` (read-only), inverts `π_old` and `π_new` to align sealed predictions to canonical roster indices `0..552`, and verifies all 6 historical reference guards against immutable archived records:
   - `sorted_ref` (`TimedSpectrum01` actual sorted, `532` common eligible): **`134 / 141`** native trios (primary matched reference)
   - `ordered_ref` (`TimedSpectrum01` actual ordered, `532` common eligible): **`129 / 136`** native trios
   - `original` (`ReturnReadout01` `space_near`, `532` common eligible, defines `97` protected cohort on `old`): **`97 / 88`** native trios
   - `rest` (`PartnerExposure02`, `548` eligible): **`137 / 107`** native trios
   - `native_fit` (`ReadoutAlignment01`, `548` eligible): **`140 / 114`** native trios
   - `extra_fit` (`RepeatTeaching01`, `548` eligible): **`140 / 113`** native trios
3. **Exact Registered Scoring & Harm Metrics (per panel):**
   - **Population:** `553` queries = `548` eligible + `5` excluded ambiguities (`exact='-'`); `224` three-part edit trios = `160` native (`protected=97`, `mixture=36`, `solo=16`, `both=11`) + `48` processed + `16` two-octave; `102` linked single-control stacks; null/empty controls.
   - **Exactness:** Row `i` is exact iff `eligible[i]` and `(calls[i] == target[i]).all()` across all `49` MIDI keys `36..84` (zero missed, zero invented, zero `-1` unresolved/tied).
   - **Edit Trio Completion:** Status bits `X B U` = `(exact[mixture], exact[lower], exact[upper])`; `complete == (status == '111')`.
   - **Damaged Decisions (`harm`, `assess_cu.py:split`):**
     `injury = (((calls != target) & (ref == target)) | ((ref >= 0) & (calls < 0)) | ((target == 0) & (ref != 1) & (calls == 1))) & eligible[:, None]`
     Reported BOTH against `sorted_ref` alone (`harm_sorted_ref`, `new_edits`, `lost_edits`) AND as union across all `6` historical guards (`harm_all_guards`, `harm_rows`), alongside missed pitches, invented pitches, unresolved ties, cohort counts (`protected`, `mixture`, `solo`, `both`), `processed`, `two_octave`, and `linked` (`102`).
   - **Branch Decision Rule:**
     - `invalid`: any integrity, replay, fixture, isolation, or schema assertion fails.
     - `protected`: at least one pre-registered route achieves `harm_all_guards == 0` AND `new_edits > 0` (vs `sorted_ref`) on **both** `old` and `new` panels.
     - `trade`: `new_edits > 0` on either panel with `harm_all_guards > 0` (or regression on any required control).
     - `flat`: zero `new_edits` on both panels.
4. **Sanitized Public Release vs. Quarantined Private Record:**
   - Write full row-level private joins (`complete_private.csv`, `cases_private.csv`, `verified_private.json`) ONLY to `custodian_private/<run_id>/`.
   - Write public-safe `grade_summary.json`, `Batch.md`, and v10 `observations.json` (using opaque case keys `old_c000..old_c547`, `new_c000..new_c547` with `role ∈ {'target', 'protected'}` and error counts `-n_wrong_bits`, never exposing `pairing.json` keys or query-to-waveform identity) to `runs/<run_id>/`.
   - Note on previously published public benchmark anchor cases (e.g., cases already named in `RESEARCH_SNAPSHOT.md` / `R71-cases.md` / `UpperIdentity01/Batch.md`): high-level pass/fail status on already-published public anchor cases may be reported in `Batch.md` ONLY without revealing their anonymous `waves.npz` index, permutation slot, or private pairing mapping.

#### Phase 5 — Independent Readback Verification (`recount_receipt.json`)
Modeled on `IndependentAtoms01/recount.py` and required by `TEAM.md` ("A separate reviewer should reconstruct the score from primary records"):
1. A clean-room verification script (`recount.py`, read-only on primary artifacts, zero inference/fitting/feedback) independently checks:
   - `node Research-Methodology-v10/formal/check.cjs runs/<run_id>/plan.json` and `review.json` both exit `0`, and `review.planHash == pre_run_manifest.plan_sha256 == pre_grade_seal.plan_sha256`.
   - Every SHA-256 in `pre_run_manifest.json`, `workers/<arm>/seal.json`, `pre_grade_seal.json`, and `review.json['artifacts']` matches bytes on disk.
   - Every discrete `calls` matrix in `decisions.npz` is deterministically reconstructed from the sealed unthresholded continuous evidence array(s) under the declared decision rule (with exact tolerance `1e-7` / `1e-10` or registered rule).
   - Every exact row bit (`548` eligible + `5` excluded per panel), every 3-part edit trio (`224` per panel = `160` native + `48` processed + `16` two-octave), every cohort count (`97/36/16/11`), every `harm` bit against all `6` historical guards, and every `observations.json` value matches `grade_summary.json` and `Batch.md` identically.
   - Every worker concurrency/CPU overlap check (when parallel) and zero-drift code check passes.
2. Independent readback over `custodian_private/` may be executed ONLY by the custodian clean-room verifier or an authorized non-inference reviewer (e.g., `@director` or user-designated auditor) who does not author inference code or leak private mappings to inference workers.
3. Emit `recount_receipt.json` containing verified counts, `pre_grade_seal_sha256`, `decisions_npz_sha256`, `recount_script_sha256`, and `status: "VERIFIED"`.

---

## 6. Explicit Scope & Non-Generalization Limits (`DATA.md`)

- **Instrument & Recording Scope:** Native material is strictly Clavinet and MK-80, MIDI `36..84`, velocities `37/119` (`old`) and `33/115` (`new`), `48 kHz` stereo, matched `[498000, 582000)` support.
- **No Unexposed Confirmation Included:** Both `old` (`KeyReturnConfirm01`) and `new` (`FreshAcceptance01`) have already been exposed and share opposite-bank enrollment material (`FreshAcceptance01` is **not** unseen).
- **Promotion Boundary:** Passing `protected` on both exposed panels freezes a qualifying method for a separate, independently controlled unexposed confirmation panel — it never proves generalization to unknown timing, instruments, or full songs.
