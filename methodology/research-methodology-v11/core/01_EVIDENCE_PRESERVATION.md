# Core 01 · Evidence Preservation & Anti-Averaging

## 1. First Principle

**Assume you do not yet know which distinctions matter.**

Keep every original observation and its context unchanged, individually addressable, and directly accessible to the actual decision procedure throughout exploration, inference, training, comparison, and audit. This includes:
- Native numeric precision and units
- Relative amplitude / scale / gain (never erase global or cross-channel levels on the only path)
- Time, sequence, and ordering
- Separate sensors, channels, coordinates, and phase / sign / polarity
- Faint, transient, or rare components and full duration including boundaries/tails
- Source relationships, provenance, and uncertainty

A backup sitting outside the receiver cannot substitute for access inside the receiver. Keep grading secrets strictly outside the receiver.

---

## 2. The Anti-Averaging Law

**Never normalize, pool, average, crop, discard coordinates, filter, threshold, quantize, or compress away information on the only path.**

Check *implicit* averages as rigorously as explicit ones:
- Spatial/temporal pooling, moving-window smoothing, and downsampling
- Averaging gradients, losses, or scores across heterogeneous regimes
- Normalized distances (cosine similarity, z-scoring, L2 normalization) that erase magnitude or sign
- Majority voting, max/median collapse, or single composite scores

A single summary score, similarity value, or winning label may **never** replace its raw inputs or certify that a missing distinction was absent.

### Mandatory Collision Control Before Any Reduction
Whenever a reduction or summary is genuinely needed, document all five items before adopting it:
1. **Values & axis combined:** Exactly what is being collapsed and over which coordinate.
2. **Purpose:** Why the reduction is needed.
3. **Distinction at risk:** Name two concrete, distinct situations (`Case A` vs `Case B`) that can produce the **exact same summary** while requiring **different actions**.
4. **Collision control:** Turn `(Case A, Case B)` into an explicit paired control alongside a nuisance-variation control (where inputs vary in an irrelevant way while the required action stays fixed).
5. **Reversible / parallel path:** Keep the derived view *alongside* the unaltered path with provenance, scale factor, and inverse (when available).

### Cancellation-Blindness & Reference-Frame Alignment Controls
- **Anti-symmetric cancellation & zero-leakage symmetry controls:** Any observer that sums signed, vector, complex, or multi-channel measurements before computing magnitude or energy (`(A + B) / 2`) is mathematically blind to opposite-sign cancellation (`A = -B`). Before adopting any derived observer, verify it on (a) an **anti-symmetric cancellation control (`A = -B`)** so opposing channels cannot cancel silently, and (b) a **zero-leakage symmetry control** confirming pure 1D/symmetric inputs produce exact `0` cross-channel leakage.
- **Global reference-frame alignment before discrete categorization:** When evaluating continuous physical observations against discrete bin boundaries or categorical grids, estimate and verify the specimen's global calibration offset (sensor bias, clock/rate drift, or coordinate frame shift) against raw observations *before* discretizing, and record that offset alongside the score.

---

## 3. Reversible Transforms vs. Lossy Summaries

When proposing a new representation `T(X)`:
- **Distinguish** a reversible coordinate transform (`T^{-1}(T(X)) == X` within numeric tolerance) from a lossy summary, learned inference, or injection of external evidence.
- **Verify round-trip fidelity** on real inputs if reversibility is claimed, specifying the exact inverse and numerical tolerance.
- **Remember:** A precise round trip proves information preservation only — it never proves identification, controllability, or separation.
- **Compare fairly:** Always evaluate `T(X)` against the unchanged input `X` using an equivalent receiver, budget, and split.

---

## 4. Per-Item Case Accounting

Never accept an aggregate metric improvement (`mean +2%`) if it conceals:
- Broken required controls or protected working cases
- Newly invented false events
- Changed error types (e.g., trading one failure mode for a worse one)
- Simpson's paradox across mixed cohorts or imbalanced subsets

Always report matched **fixed**, **newly broken**, **still failing**, **still passing**, **abstained**, and **changed-error** cases by individual item ID.
