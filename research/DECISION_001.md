# Decision Record 001 · Branch `R71-Branch-G` · Post-`IndependentAtoms01` Pivot

**Date:** 2026-12-16 04:53 UTC  
**Active Question:** `R71` (open; user-declared plateau active under methodology v10)  
**Common Reconciled Baseline:** `UpperIdentity01` `baseline` (`134/160` old, `141/160` new native trios; `102/102` linked; `11/48` & `35/48` EQ; `81/97` original) + reconciled source closure of `IndependentAtoms01` (`04:32 UTC`, `sorted_fit` `52/37`, isolated `s036`/`s008` collapsed to `-`, second-panel `p13_36` reversed `0.023971 -> 0.02262`, non-octave `p36_137` hit `0.0` exact in 4/6 arms).

---

## 1. Reconciliation with Independent Research Director & Findings `F-001..F-003`

The Independent Research Director (`director`, Entry 001 in `DIRECTOR_LOG.md`, completed strictly before seeing lead or specialist preferences) independently ranked the earliest unsupported assumptions (`U1a -> U1b -> U1c`) and allocated the next two v10 plateau slots (`0` prior probes in both):
- **Slot #1 (Lead — Pure Observer Change, `OBSERVER.md` Cell B):** Mathematical Modeling / Statistical Learning — scale- & tilt-adaptive **heteroscedastic generative model comparison** ($H_0$ vs $H_1(k_1)$ vs $H_2(k_1, k_2)$) using scale-invariant / phase-marginalized variance-additive log-likelihood (Itakura–Saito / Multichannel Complex-Gaussian) with explicit missing-partial absence penalty and regularized per-pitch conic dispersion on the **fixed `8 × 10,500`-frame (`4.57 Hz`) complex stereo STFT** (`R_0`).
- **Slot #2 (Strongest Rival — Representation Change, `OBSERVER.md` Cell C/D):** Instrument Acoustics / Physical Signal Processing — **epoch-aligned tapered multi-resolution partial physics** (`E_sus` `35–735 ms` strictly before the `750 ms` yarn-damper Note-Off and past the `25 ms` EQ FIR half-width; `<-92 dB` Blackman-Harris sidelobes; `1.43 Hz` / `0.57 Hz` fine frequency): odd-vs-even harmonic partitioning, octave partial detuning/splitting, LTI-EQ-invariant Phase-III decay divergence, partial-resolved stereo parity, and `E_sus` `TBCR` absence veto.

### Explicit Lead Acknowledgment of Director Findings (`F-001`..`F-003`)
- **`F-001` (Acknowledged & Adopted):** We will **NOT** revive rigid-level `16 Hz` `PredictiveVariation01` and will **NOT** fit an unregularized unimodal Gaussian $\mathcal{N}(\mu_k, \Sigma_k)$ to the 10 heterogeneous single-tag enrollment columns per pitch (`4` isolated takes + `6` same-key linked sums; rank-deficient and $34.5\times$ variance-inflated per `mathematician`). Instead, $H_1(k)$ uses a **scale-adaptive within-pitch 10-column conic power/covariance model** $\mathbf{\Sigma}_k(\mathbf{w}) = \sum_{j=1}^{10} w_j \mathbf{\Sigma}_{k,j}$ (absorbing continuous velocity scaling and all `102/102` linked stacks) paired with cross-pitch pooled regularization and verified first on single-key controls (`s036`, `s008`, `s033`, `s111`, `102` linked).
- **`F-002` (Acknowledged & Adopted):** Any representation change (`R_1`, Slot #2) explicitly addresses dual-mono octaves (`L == R` on `p13_36`, `p9_32`) via mono odd-vs-even partial physics (`Δ_split`, `Δ_decay`, odd->even velocity-tilt residual), explicitly distinguishes odd+even stereo energy (linked `l40_119`/`l42_119`) from even-only stereo energy (cross-timbre octave `p9_130`), and passes non-octave `p36_137` (`54+55`) while vetoing `42 55` via absent `F#2` odd harmonics.
- **`F-003` (Acknowledged & Adopted):** Retired incumbents (`UpperIdentity01` retrieval, `IndependentAtoms01` unweighted additive NNLS, global 49-D linear/polynomial rules, `FrequencyRelations01`) stay strictly paused. We enforce one-side-at-a-time `OBSERVER.md` 2×2 attribution (`Cell A` reused baseline, `Cell B` observer-only on fixed `R_0`, `Cell C` representation-only, `Cell D` joint) under `@custodian`'s 5-phase blind sealing & independent readback protocol (`CUSTODIAN_PROTOCOL.md`).

---

## 2. Cross-Disciplinary Convergence Summary (4 Independent Specialist Briefs)

All four specialists (`musician`, `acoustician`, `perceiver`, `mathematician`) independently verified primary literature and converged on four complementary mechanisms (zero grading keys accessed):
1. **Instrument Physics Asymmetry (`acoustician`):** Keyscape Clavinet C is physical mono (`L == R`), exhibits `97/98` cold-start round-robin variance + `750 ms` yarn-damper clack (straddled by Window 3 of the legacy `8×10,500`-frame rectangular grid!), while Keyscape MK-80 is 1989 digital SA synthesis (`98/98` deterministic, true stereo `L != R`, velocity-switched `H2` bark explaining `s111`).
2. **Scale-Invariant Variance-Additive Likelihood (`mathematician`, `director`):** Replaces non-additive $\sqrt{|A+B|}$ (which caused the `p13_36` reversal `0.02397 -> 0.02262`) and unweighted L2 (which ignored missing partials on `s033 -> 39,52` and collapsed `p36_137` to `0.0`) with scale-invariant **Itakura–Saito / Multichannel Complex-Gaussian GLRT** (`Févotte et al. 2009`, `Ozerov & Févotte 2010`, `Scharf & Friedlander 1994`).
3. **Odd (`O_k`) vs. Even (`E_k`) Harmonic Partition & Epoch Alignment (`musician`, `acoustician`, `perceiver`):** Odd harmonics of lower key $k$ are physically uncontaminated by upper octave $k+12$, providing an anchor for (i) single-key velocity/touch & linked-stack prediction, (ii) LTI-EQ-invariant Phase-III (`E_sus`) decay/modulation parity (`0.75–48 Hz`), (iii) partial-level binaural parity (`Δ_stereo`: `0` on dual-mono & linked stacks, high on cross-timbre octaves `p9_130`), and (iv) odd-harmonic absence vetoes (`s033->39`, `p36_137->42 55`).
4. **Explicit Disagreements / Testable Tensions:**
   - Does `Cell B` (observer change alone on the legacy `8×10,500` `4.57 Hz` grid) already rescue `p13_36`, `s033`, `p36_137`, `s036`, `s008`, `s111` (Director/Math Rank #1), OR does the legacy rectangular window's `750 ms` Note-Off straddle & `-13 dB` sidelobe smearing physically hide same-timbre octave `p13_36` and `11 Hz` semitone `p36_137`, requiring `E_sus` tapered `R_1` (Acoustics/Musician/Perceiver Rank #2)?
   - Does Keyscape Clavinet C actually exhibit measurable octave partial detuning $|\Delta f_m| \ge 0.25\text{ Hz}$ inside `E_sus` (`acoustician` F1)?

---

## 3. Ordered Causes (By Evidence) & Ordered Investigations (By Decision Value)

### Ranked Plausible Causes (By Current Primary Evidence)
1. **Unmodeled within-pitch single-source variation (velocity, timbre tilt, round-robin state, micro-detuning)** under rigid exemplars / fixed atoms (`TouchReplay01`, `KeyForecast01`, `s033`, `s111`, `s036`, `s008`).
2. **Coordinate/metric misspecification:** concave $\sqrt{|A+B|}$ non-additivity (`p13_36` reversal) + unweighted L2 lacking missing-partial absence penalties (`s033 -> 39,52`, `p36_137 -> 0.0`, `power_fit` 1,502 phantoms).
3. **Legacy `8×10,500` rectangular grid defects:** Window 3 straddling `750 ms` Note-Off damper clack, `-13 dB` sidelobes smearing `11 Hz` `p36_137`, `4.57 Hz` bin width erasing sub-Hz detuning, time-sorting erasing decay/modulation trajectories (`ordered` vs `sorted` `s033`/`s009` swap).
4. **Contaminated 10-column dictionary & scale-confounded `0.5` cutoff** (`s036`/`s008 < 0.5`, `col 179 -> {9,304,305}` jump).

### Ranked Bounded Investigations (By Decision Value, Zero Query Leakage First)
1. **Stage 0 — Zero-Query Public-Enrollment Audit (`< 20 s` CPU, strictly `667` public enrollment rows ONLY, executed by `@custodian`, ZERO blind queries touched):**
   - Directly measures on the actual `old` & `new` enrollment banks: (a) Clavinet C & MK-80 octave detuning $|\Delta f_m|$ (`acoustician` F1), `E_sus` `TBCR`, odd-vs-even `Δ_decay`, `Δ_stereo`, and `2401`-tap EQ invariance; (b) leave-one-realization-out `HS-MCG-GLRT` ($H_0 / H_1 / H_2$) separation on `R_0` (`4.57 Hz`, Cell B) vs `R_1` (`E_sus` tapered, Cell D) across soft singles, hard singles, linked stacks, and enrolled `(42,54)`, `(40,52)`, `(54,55)`, `(39,52)` pairs.
   - **Action under each Stage 0 outcome (Director Reversal Rule):**
     - If `R_0` (`Cell B`) separates all 4 public enrollment regimes cleanly without reversal -> proceed to **Stage 1 (`S01_MCG_GLRT_2x2`)** prioritizing `Cell B` (observer-only) alongside matched `Cell C`/`Cell D` representation controls.
     - If `R_0` collapses enrolled dual-mono `(42,54)` inside `H_1(42)` while `R_1` (`E_sus` tapered) cleanly separates them -> immediately invoke Director's Reversal Rule and test `Cell B` + `Cell C` + `Cell D` jointly so the `OBSERVER.md` 2×2 proves representation vs. observer credit cleanly.
     - If `|\Delta f_m| < 0.25 Hz` on Clavinet C -> retire `Δ_split` immediately (`acoustician` F1) before writing Stage 1 inference code.
     - If `H_1(k)` fails held-out single-tag enrollment rows -> fix single-key variation model BEFORE touching blind queries (`director` `F-001`).
2. **Stage 1 — Blind Sealed `Study S01_MCG_GLRT_2x2` (`< 120 s` CPU total, strictly per `CUSTODIAN_PROTOCOL.md` Phases 1–5):**
   - Full `553 × 2` panels blind evaluation under `plan.json` (`check.cjs`), `pre_run_manifest.json`, sandboxed `-I -B` + `sys.addaudithook` worker, `pre_grade_seal.json`, single blind grade across all 6 guards, and independent clean-room `recount_receipt.json`.
   - **Decision Rule & Stop Condition:**
     - `protected`: `harm_all_guards == 0` AND `new_edits > 0` vs `baseline` (`134/141`) on **both** `old` and `new` panels (strictly protecting `p9_32`, `p9_130`, `s036`, `s008`, `s013`, `s111`, `s033`, `p32_132`, `s109`, `102/102` linked, `8` nulls) -> freeze & prepare untouched confirmation request.
     - `trade` or `flat`: close this bounded formulation, inspect per-case continuous margins & `2×2` cell attribution (`A/B/C/D`), and advance cleanly to the next distinct underexplored discipline (`Rank #3` continuous CASA AM/FM modulation coherence).
   - **Effort Ceiling:** Stage 0 `< 60 s` CPU; Stage 1 `< 300 s` CPU across all `2×2` arms (`0` GPU, `>= 4 GB` free disk invariant).
