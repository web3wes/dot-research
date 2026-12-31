# Core 07 · Field Notes: Why Each `v11` Rule Exists

Every guardrail in this kit exists because a real, subtle failure occurred in practice and nearly misled an otherwise rigorous research loop. Keep these concrete patterns in mind when auditing any new domain:

1. **Naive Multi-Cue Averaging Masks Rare Signal (`Core 01`, `Core 02 · P4`)**
   - *Failure observed:* Combining `K` complementary views via a weighted average allowed `K - 1` blind views to outvote the `1` view that clearly saw a faint or overlapped phenomenon.
   - *Fix codified:* Synthesize by **axis-specific constraints, exact reversible residuals (`r = X - x_hat`), and explicit abstention** — never average blind and seeing cues on the only path.

2. **Unbinned Exact-Value ECE Self-Falsifies Continuous Calibrators (`Core 03 · 8.3`)**
   - *Failure observed:* Computing Expected Calibration Error by grouping on exact predicted probability values `p` worked on discrete grids, but when a continuous logistic/Platt calibrator produced unique probabilities, every bin had `n = 1` and ECE collapsed mathematically to binary MAE `E[2p(1-p)]` (`0.25–0.37` even for a *perfectly calibrated* oracle!).
   - *Fix codified:* Always use **adaptive tie-preserving equal-mass binning (`M = 10`)** (`tools/calibration.py`) alongside Brier score / CRPS.

3. **Unequal-Observer Comparisons Create Phantom Bottlenecks (`Core 04 · §1`)**
   - *Failure observed:* Comparing an open-loop oracle (`0.50`, given ground-truth locations/timings) against a closed-loop system (`0.29`, detecting events blindly) made downstream event tracking look like the dominant bottleneck. An exact per-item loss decomposition (`Stage 0` attribution) later proved **`57%` of all misses actually occurred upstream in the representation**, while timing accounted for only `10%`.
   - *Fix codified:* Always run **zero-cost per-item attribution** before choosing an intervention axis, and enforce the **Observer-Parity Rule**.

4. **Coordinate-Frame Double-Subtraction & Scale-Breaking Floors (`Core 05 · §2`)**
   - *Failure observed:* When plugging a pre-projected or residual view into a downstream solver that also subtracted the active baseline model, the baseline got subtracted *twice* (killing true signal). Separately, adding an absolute floor `eps = 1e-12` to an `O(c^2)` quantity or multiplying two `O(c^2)` terms without normalization created `O(c^4)` vs `O(c^2)` scale drift across `50 dB` dynamic ranges.
   - *Fix codified:* Require **exact mathematical coordinate verification** during pre-run review AND **synthetic multi-order-of-magnitude scale-invariance tests (`ST-1`)** + **planted positive controls (`ST-3`)** inside `--selftest` before touching real data.

5. **Over-Aggressive Variance Clamps Silently Erase Annealing/Temperature (`Core 05 · §2`)**
   - *Failure observed:* Applying a prior variance floor `sigma_0^2` inside the inner distance helper silently overwrote a scheduled EM temperature (`s_em^2 = sigma^2 * T^2 < sigma_0^2`), completely neutralizing the annealing schedule and collapsing separated clusters `K = 2 -> 1`.
   - *Fix codified:* Keep numerical underflow guards (`1e-12`) strictly separate from statistical prior floors, and test every algorithmic mechanism with a targeted synthetic unit control inside `--selftest`.

6. **Multi-Process IPC Sentinel Ordering Aborts Clean Runs (`Core 05 · §2`)**
   - *Failure observed:* Enqueuing worker shutdown sentinels (`None`) one line *before* draining the final result phase caused an otherwise clean 43-minute multi-worker run to throw an unexpected `DONE` message on the last phase.
   - *Fix codified:* Include a real multi-worker `spawn` multi-phase straggler + sentinel-shutdown test inside every parallel runner's `--selftest` (`ST-4`).

7. **Merging Easy Custody Checks With Scientific Predictions Inflates Accuracy (`Core 04 · §4`)**
   - *Failure observed:* Reporting `"9/17 HIT"` when `2` of the hits were trivial binary custody checks (`0` blind leaks, `PRE == POST` hashes) obscured the true scientific prediction rate (`7/15`).
   - *Fix codified:* Always declare, store, and report **`scientific`** and **`custody`** prediction tallies strictly separately (`tools/e6_check.py`).

8. **Groupthink & Confirmation Bias Under Consensus Summaries (`Core 05 · §1`)**
   - *Failure observed:* Showing a reviewer `"5/5 unanimous APPROVE, 0 blockers"` before they inspect primary code or data strongly anchors them to miss subtle math bugs.
   - *Fix codified:* Enforce **`E6` Two-Phase Blind Oversight** (`<!-- E6_PHASE2_BOUNDARY -->`, neutral summons/commits, cryptographic Phase 1 seal before reading peer consensus).

9. **Silent Unverified Metric Drift (`Core 06 · §5`)**
   - *Failure observed:* A system improved a headline score solely by pruning uncertain detections (`-2 TP, -57 FP`), hiding genuine recall ceilings behind higher precision.
   - *Fix codified:* Report micro TP/FP/FN decomposition alongside macro scores, maintain individual ID accounting, and pair automated gates with non-blocking blinded human spot-checks (`A/B/X` + hidden `A == B` nulls) plus isolated candidate-only checks.

10. **Opposing-Error Cancellation & Corrupted Proxy Targets (`Core 08 · §1`)**
    - *Failure observed:* Grading components strictly against noisy upstream proxy targets penalized correct renders for upstream bleed, while in the summed output Component `A`'s `-6 dB` error cancelled Component `B`'s `+3 dB` error (`-0.3 dB` net), masking `> 5 dB` of opposing errors.
    - *Fix codified:* Evaluate directly against the untouched raw observation `X` via complementary views paired with **leave-one-component-out counterfactual attribution**, and retire corrupted proxy spans only under an objective, logged criterion.

11. **Cancellation-Blind Multi-Channel Reductions & Reference-Frame Drift (`Core 01 · §2`)**
    - *Failure observed:* Summing multi-channel measurements before computing power (`(A + B) / 2`) went completely blind on anti-symmetric (`A = -B`) energy, while fixed discrete bin boundaries misclassified clean specimens carrying a uniform global calibration offset.
    - *Fix codified:* Require **anti-symmetric (`A = -B`) and zero-leakage symmetry controls** on derived observers, and estimate specimen-level reference-frame alignment before discrete categorization.

12. **Scale-Horizon Precision & Truncation Cliffs Past `2^24` Steps (`Core 05 · ST-9`, `Core 08 · §5`)**
    - *Failure observed:* Code passing `100%` of short (`1x`) lab tests failed silently on `20x`-longer real-world specimens: a hardcoded horizon cap truncated the final `25%` to zero, `float32` rounding past `2^24` (`16,777,216`) caused out-of-bounds index gathers and accumulated phase drift, and an `O(N)` diagnostic buffer spiked to `1.5+ GB`.
    - *Fix codified:* Enforce **`ST-9`** (`float64`/`int64` tests past `2^24` steps, no silent length caps, bounded-RAM streaming diagnostics, thread-safe atomic writes) and **100% full-extent inspection visuals** so localized cliffs cannot hide.

13. **Silent Downstream Overrides & Unchecked Retraining (`Core 08 · §2–§3`)**
    - *Failure observed:* A validated upstream candidate adoption was silently overwritten by a legacy downstream heuristic stage, and teams risked blind trial-and-error tuning before proving whether failure lived in thresholds vs. upstream model posteriors.
    - *Fix codified:* Require **pre-change and post-change read-only real-signal simulation**, **explicit stage ownership with anti-override non-regression guards**, and an **objective binary posterior-sweep trigger** before authorizing any model retraining.

14. **Retrieval Embedding Hubness & Unverified Black-Box Dependencies (`Core 08 · §4`)**
    - *Failure observed:* Raw cosine nearest-neighbor search suffered cross-source hubness (generic catalog items dominating unrelated queries), while external black-box dependencies silently emitted empty outputs under memory pressure or injected trial-mode watermarks.
    - *Fix codified:* Probe external dependencies on deterministic inputs before indexing, isolate heavy external tools in bounded batches, and pair embedding retrieval with anti-hubness normalization, physical non-regression guards, and explicit `abstain_out_of_catalog`.

15. **Stale Diagnostic Artifacts & Hand-Transcribed Report Errata (`Core 05 · §2`, `Core 08 · §6`)**
    - *Failure observed:* A diagnostic visualization rendered *before* the current run's audit JSON flushed silently displayed stale data, and hand-copying numbers from raw logs into Markdown prose introduced transcription mismatches.
    - *Fix codified:* Enforce **causal write-ordering (`mtime(diagnostic_view) >= mtime(audit_json)`)** and **zero-hardcoded programmatic report assembly** directly from primary disk JSONs/logs.
