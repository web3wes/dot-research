# Core 08 · Lab-to-Production System Integration, Proxy Retirement & Scale-Transition Contracts

A model or estimator that passes every isolated benchmark can still fail silently when embedded inside a multi-stage real-world system operating at full problem scale. This module extends `Cores 01–07` with strictly domain-agnostic rules governing the **Lab-to-Production Bridge**.

---

## 1. End-to-End Uncorrupted-Observation Evaluation & Proxy Retirement

Multi-component pipelines often evaluate individual modules against an upstream preprocessor or intermediate proxy target (e.g., an estimated decomposition, segmented mask, or denoised intermediate signal). Relying solely on proxy targets creates two fatal blind spots:
1. **Corrupted-proxy penalization:** A faithful downstream module gets penalized for noise, bleed, or artifacts introduced by the upstream proxy.
2. **Opposing-error cancellation:** Component `A` incurs error `+e` while Component `B` incurs `-e`; the combined output error looks near zero (`~0`), hiding severe compensating errors inside both components.

### Binding Rules
- **Evaluate against the untouched raw observation (`X`):** Pair per-component checks with complementary-view evaluation directly against the uncorrupted system input `X` (never relying solely on unaligned scalar error or single-metric null norms).
- **Leave-one-component-out counterfactual attribution:** Re-evaluate the system residual with each component's error isolated or substituted against a reference to detect opposing-error cancellation pairs explicitly.
- **Transparent proxy-target retirement:** Retire a component's corrupted proxy target *only* when an objective, logged criterion proves (a) the proxy itself is dominated by cross-component bleed or corruption on that span, AND (b) the component's counterfactual impact on the uncorrupted end-to-end observation is below a pre-registered tolerance. Always log every retired span in the primary audit artifact rather than silently skipping it.

---

## 2. Objective Binary Trigger Before Model Retraining

Never authorize expensive model retraining on intuition — and never tune downstream thresholds endlessly when the upstream model's raw outputs have collapsed under domain shift.

1. **Read-only posterior sweep first:** Before modifying weights or training data, sweep decision thresholds across the frozen model's raw outputs on failing real-world specimens to separate **post-processing / threshold defects** from **genuine upstream domain shift**.
2. **Pre-registered binary retrain gate:** Authorize retraining *only* when an objective pre-registered criterion proves no threshold or decoder adjustment can recover the target regime from the frozen model's raw outputs.
3. **Preprocessor-agnostic synthetic domain-realism lab:** When retraining is triggered, generate training data from a synthetic realism lab that models the real-world nuisance mechanisms directly and stays **strictly disjoint** from target evaluation specimens and upstream preprocessor artifacts (never train on target test cases or overfit to one preprocessor's quirks).
4. **Side-by-side frozen champion preservation:** Keep the prior certified champion byte-frozen and flag-selectable alongside the new candidate so every production comparison remains a strict `1`-factor `A/B` contrast.

---

## 3. Read-Only Real-Signal Dry-Run Simulator & Anti-Override Handoff Ownership

Two chronic engineering failures destroy credit assignment in multi-stage pipelines: blind trial-and-error over slow full runs, and silent downstream overrides.

- **Simulate and prove before editing or launching full runs:** Maintain a fast, read-only **real-signal dry-run simulator** that traces an individual failing specimen through every pipeline stage without mutating outputs. Run it *before* editing (to prove the exact stage where the failure originates) and *after* editing (to prove the failing gate flips `FAIL -> PASS` cleanly) before committing compute to a full end-to-end run.
- **Fix at the true upstream layer:** Never force a downstream optimizer, clamp, or heuristic filter to mask an upstream representation, sensor, or model error.
- **Explicit stage ownership & anti-override guards:** When Stage `k` validates and adopts an improved decision or candidate under strict physical/domain guards, no downstream heuristic at Stage `k + 1` may silently overwrite it without passing an equivalent or stricter non-regression check.

---

## 4. Black-Box External Dependencies & Retrieval Anti-Hubness

Integrating third-party libraries, external simulators, or high-dimensional retrieval catalogs introduces failure modes absent in self-contained code:

1. **Active output verification before indexing:** Never trust metadata, filenames, or exit codes from external black-box tools. Probe every external component on a deterministic test input before indexing to verify non-empty output, absence of corruption/watermarks/trial-mode artifacts, and repeatability.
2. **Resource-bounded batch isolation:** Isolate memory-heavy external dependencies in bounded concurrency batches with explicit cleanup so resource exhaustion cannot silently return empty or truncated outputs.
3. **Anti-hubness + physical non-regression guards for retrieval:** High-dimensional nearest-neighbor search (e.g., cosine similarity in a learned embedding space) suffers from **hubness** — generic or high-variance items winning queries across unrelated inputs. Pair embedding retrieval with:
   - Anti-hubness normalization (e.g., local neighborhood scaling / CSLS),
   - Domain-physical dry-run non-regression checks before adopting any retrieved candidate over the incumbent, and
   - Explicit **`abstain_out_of_catalog`** when no candidate clears both similarity and physical-consistency bars.

---

## 5. Scale-Transition & Horizon-Precision Contracts (`ST-9`)

Code passing `100%` of small-scale (`1x`) unit tests routinely breaks at `10x–30x` real-world duration, volume, or concurrency. Every production-bound runner must verify four scale invariants inside `--selftest` (`ST-9`):

1. **No silent horizon truncation caps:** Explicitly test inputs exceeding realistic production horizons to catch hardcoded buffer/length limits or timeout cutoffs.
2. **Numerical-precision horizon safety (`> 2^24` steps):** Single-precision `float32` loses integer exactness past `2^24 = 16,777,216` steps, causing out-of-bounds index rounding and accumulated phase/state drift. Use `int64` for indices and `float64` for long-horizon phase/time accumulators, verified by a direct unit test past `2^24` steps.
3. **Bounded-memory streaming diagnostics:** Verify that evaluation and diagnostic routines operate in bounded memory (chunked/overlapped blocks) rather than allocating `O(N)` full-horizon temporary arrays that OOM on long specimens.
4. **Thread-safe atomic I/O:** Verify concurrent writers use process- and thread-unique temporary paths followed by atomic replace so parallel workers never collide or leave truncated files.

---

## 6. Full-Extent Diagnostic Artifacts, Causal Write-Ordering & Programmatic Reporting

- **100% full-extent inspection coverage:** Never rely exclusively on cropped short windows or song/run-wide averages when generating human- or agent-inspectable diagnostic visuals. Stamp every full-extent diagnostic artifact with machine-verified coverage metadata so localized cliffs (e.g., silent truncation in the final quartile) are impossible to miss.
- **Causal write-ordering invariant:** Generate summary/diagnostic views strictly *after* flushing the current run's primary audit JSONs, and verify `mtime(diagnostic_view) >= mtime(audit_json)` programmatically so stale artifacts from a prior run can never be mistaken for current evidence.
- **Isolated candidate-only verification:** Pair side-by-side reference-vs-candidate inspection with **isolated candidate-only checks** (especially whenever a gate is refined), because a clean reference signal presented alongside a candidate can perceptually or visually mask artifacts inside the candidate.
- **Zero-hardcoded programmatic report assembly:** Build every report table and headline number via a deterministic collector script that parses primary disk JSONs/logs directly (zero hand-transcribed summary literals), asserting `0` non-finite values, `PRE == POST` frozen-dependency hashes, and a fail-closed live subprocess custody handshake on every canonical run.
