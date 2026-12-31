# `G05-S1b` Addendum · Pure-Subset Winning Combination (`R71-Branch-G`, `dev` ONLY)

- **Status:** `v1.0 — STRICTLY PURE SUBSET OF G05-S1a-TESTED FLAGS (0 CODE EDITS, 0 NEW THRESHOLDS, 0 blind_v5 QUERIES); FINAL CAPPED ADJUSTMENT (ZERO S1c LOOP)`
- **Date:** `2026-12-18 UTC`
- **Authority:** `G05_S1_PROTOCOL.md` (`v1.1`, `f3d525dcec9786cb5ed3caa92b22a12219dd9c92d2a1ec1953f9ab2efd66219a`), Director Entry 075 (`#621`, `D-E075-5`: *"If `S1b` is strictly a pure subset of `S1a`-tested flags, proceed to `S1b` after `5/5` audit and summon Entry 076 to close `G05-S1` and gate `G05-S2`"*), `G05_S1A_REPORT.md`, and Standing Autonomous Authorization (`#386` / Entry 054 `#393`).
- **Anti-Loop Cap:** This is the **sole and final** `G05-S1` follow-up (`1/1` cap; **ZERO `S1c` loop**).
- **Zero Code Edits (`234252d`, already `5/5` audited `#623–#627`):**
  - `g05_s1_observer.py`: `75,440 B`, `1,499 L`, `cr=0`, SHA-256 `76ef82501a0985dbd5d6b6ab5a7a8df7f2f053461fe82f8a27f77b7eae0cf745` (`33/33` `--selftest` PASS, unchanged).
  - `eval_g05_s1.py`: `47,638 B`, `997 L`, `cr=0`, SHA-256 `27404de7409b2f7e13f1c0399549dff1ffef8d70cea8c8c4e8b037d1dc87dc7e` (`11/11` `--selftest` PASS, unchanged).
  - All `10/10` frozen observer modules remain zero-byte-edited. No threshold, branch, or constant is changed.

---

## 1. Why `G05-S1b` (Single-Sentence Rationale)

In `G05-S1a`, three single-factor mechanisms (`S1-A1b`, `S1-A2a`, `S1-A3`) each passed `22/22` hard safety gates, improved `G05 TB dev` and `TA9`, and scored `>= 0.0000` on **all `5/5`** `Tier B dev` benchmarks (`G05..G01`), whereas `S1-A1a` dragged `G05 TB dev` down (`-0.0016` `M50`, `-0.0086` `TF1`, `4/5` suites negative, `-2 TP / +20 FP`) and `S1-A2b` dropped `G05 TB dev` (`-0.0005` `M50`, `crisp_atk_F -0.0021`, `TA9 -0.0033`). Because `s1_all` included `A1a` while `s1_a1b_a3` omitted `A2a`, `G05-S1b` evaluates the **pure-subset union `A1b + A2a + A3`** (`s1b_a1b_a2a_a3`, already present in `eval_g05_s1.py` `ARM_SPECS`) plus its two pairwise ablations and the `A2b` replacement comparator.

## 2. Exact `G05-S1b` Arms (`5` Arms — All Pre-Registered in `eval_g05_s1.py` `ARM_SPECS`)

`--arms s1_0_b3_parity,s1b_a1b_a2a_a3,s1b_a1b_a2a,s1b_a2a_a3,s1b_a1b_a2b_a3`

| # | Arm ID | `use_a1a` | `use_a1b` | `use_a2a` | `use_a2b` | `use_a3` | Role |
|---:|---|---:|---:|---:|---:|---:|---|
| 1 | `s1_0_b3_parity` | `False` | `False` | `False` | `False` | `False` | Frozen `B3` parity anchor (kept in `--arms` so all `22/22` shield gates & parity run per `[M-N4]/[A-N3]/[P-N2]`) |
| 2 | **`s1b_a1b_a2a_a3`** | `False` | **`True`** | **`True`** | `False` | **`True`** | **Primary candidate** (union of the `3` winning `S1a` single-factor flags; `frame-local-f3kron+env-bt`) |
| 3 | `s1b_a1b_a2a` | `False` | `True` | `True` | `False` | `False` | Leave-`A3`-out ablation (`frame-local-f3kron+env-bt`) |
| 4 | `s1b_a2a_a3` | `False` | `False` | `True` | `False` | `True` | Leave-`A1b`-out ablation (`frame-local-f3kron+env-bt`) |
| 5 | `s1b_a1b_a2b_a3` | `False` | `True` | `False` | `True` | `True` | Non-primary `A2b`-swap comparator (tests whether `A3` neutralizes `A2b`'s `M4_03` drag) |

*(CLI: `--out-dir studies/G05_S1_envelope_tracker/dev_run_s1b --run-tag s1b --workers 14 --worker-timeout-s 14400`, `365` items, `46` `PRE == POST` SHAs, `T1.1 + T1.5` per-song in-memory caching, CPU-only, `python -I -B`, est. `~7–9 min`.)*

## 3. Selection & Acceptance Rule (Entry 076)

- **Hard safety (`22/22`):** Any candidate advancing as the `G05-S1` winner (and baseline chassis carried into `G05-S2`) MUST pass all `22/22` hard safety gates (including `0/35, 0/51` `G05` rest, `sweep <= 7/468`, `M7_06 >= 5/6` [per-gap explanation if `5/6`], `R0_06 max_trem_ev <= 3`, `M6_07/08/M7_08 = 0/0/0`, `M8_09 upper_oct_rec == 1.0`, `M3_05 k_hat == 1`, `0` overlaps/nonpos across `365` items, `r0_scale_inv_g05 = True`, `f1_inv_delta = 0.0`, all `4` shield `TB` deltas `>= -0.0050`, and `0` new dedicated rest-trap FPs across `G01..G04`).
- **Rule 2 primary-vs-ablation winner:** Select `s1b_a1b_a2a_a3` over `s1_a1b_a3` (`0.2173`, `TF1 = 0.1733`, `TA9 = 0.8428`) iff it clears `22/22`, strictly beats `s1_a1b_a3` on `G05 TB dev all_12 M50_snd` by `>= +0.0010` (`>= 0.2183`), holds `TF1_snd >= 0.1710` and `TA9 >= 0.8428`, and stays `>= -0.0010` vs `s1_a1b_a3` on every shield `TB` suite (`G01..G04`). Otherwise compare `s1_a1b_a3` (`frame-local-f3kron`, `0` extra lookahead) and the best `22/22` arm cleanly for Entry 076 adjudication.

## 4. Pre-Registered `G05-S1b` Predictions (`6` Predictions; Strict-Falsifier Rubric, Graded in `G05_S1B_REPORT.md §8` ONLY)

| ID | Target / Arm | Predicted Outcome | Explicit Falsifier |
|---|---|---|---|
| `S1B-P1` | `s1_0_b3_parity` (`G05`) | Exact `0.0000` delta & `77/77` identical events vs Phase 0b `B3` | Any nonzero delta or differing event |
| `S1B-P2` | `s1b_a1b_a2a_a3` `G05 TB` `M50_snd` | `>= 0.2185` (`>= +0.0042` vs `B3`, matching or beating `s1_all 0.2185` without `A1a`) and `all_11 >= 0.2225` | `< 0.2173` (fails to beat `s1_a1b_a3`) or `22/22` gate failure |
| `S1B-P3` | `s1b_a1b_a2a_a3` `TF1_snd` & `idsw/60` | `TF1_snd >= 0.1720` (reversing `s1_all`'s `A1a`-induced drop to `0.1644`) AND `idsw_per_tp60_snd <= 0.1850` | `TF1_snd < 0.1680` or `idsw_per_tp60_snd >= 0.1950` |
| `S1B-P4` | `s1b_a1b_a2a_a3` `TA9` & `M8` | `TA9 >= 0.8443` (`M8_02 = 1.0000`, `M8_03 = 1.0000`, `M8_04 = 0.9600`, `M4_03 = 0.7500`, `M7_06 = 6/6`) | `TA9 < 0.8400` or `M7_06 m50_tp < 6` |
| `S1B-P5` | `s1b_a1b_a2a_a3` `42`-mix shield | Positive (`> +0.0000`) on all `5/5` suites (`G05..G01`), with `macro5 >= 0.345500` and `w42 >= 0.315500` | Any of `5/5` suites `< 0.0000` vs `B3`, or `macro5 < 0.344000` |
| `S1B-P6` | `s1b_a1b_a2a_a3` vs `s1b_a1b_a2b_a3` | `s1b_a1b_a2a_a3` beats `s1b_a1b_a2b_a3` on `G05 TB` `M50_snd` by `>= +0.0015` AND on `crisp_atk_F` by `>= +0.0040` | `s1b_a1b_a2b_a3` beats `s1b_a1b_a2a_a3` on `G05 TB` `M50_snd` by `>= +0.0010` |
