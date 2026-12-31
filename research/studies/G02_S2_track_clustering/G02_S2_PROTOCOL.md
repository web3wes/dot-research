# `G02-S2` Study Protocol (v2 — Entry 044 Amended) · Song-Level Persistent Polyphonic Instrument Clustering (`F1`, Decoupled Post-Event Module)

- **Date:** `2026-12-17 00:46 UTC` *(v1 `0f2811bd5f01ce42e361d79a285ea30456e217bfd577754d7adae25d85cab08c` amended per unanimous Entry 044 `#299–#303` pre-code audit)*
- **Authority:** `G02_CONTRACT.md` (`76fad43a...`), Director Entry 039 (`#260`), Director Entry 043 (`#297`), and **Director Entry 044 (`#303` `CONDITIONAL GO`)** consolidating independent audits from `@mathematician (#299)`, `@musician (#300)`, `@acoustician (#301)`, `@perceiver (#302)`, and `@director (#303)`.
- **Single Active Research Question (`G02-S2`, `F1`):**
  > *Holding detected `(pitch_midi, onset_s, offset_s)` event lists **100% strictly fixed** (`M50 / M100 / Off50 / Fr100` `Δ == 0.000e+00`) across three apples-to-apples arms (**frozen `B1 8a042700...`**, **archived `S1b c659c0b3...`**, and **GT-oracle events**), does replacing `assign_tracks_s3b`'s causal `1.60 s`-TTL monophonic Hungarian matcher with a **deterministic, polyphonic-native, confidence-weighted fixed-variance spherical GMM (`σ_0 = 0.55`, `Δd_K = D_eff + 1` BIC `K ∈ [1, min(12, M)]`, exact missing-dim Gaussian marginalization `m_{i,d} ∈ [0, 1]`)** over shared **mixture-only degree-`0` phase-wrap-invariant `D = 13` orthogonal features** (with span-bounded gesture-node contraction, unison CANNOT-LINK, post-BIC minimum inter-centroid separation merge `τ_sep = 0.95`, guarded singleton merge, and symmetric post-cluster common-fate merge `f_co_sym >= 0.70`) collapse `22–34 -> 2–4` DAW track fragmentation while beating BOTH `assign_tracks_s3b` AND the trivial `K = 1 always` baseline on `M3`, `A6b`, `Tier B-G02 dev`, and `G01 Tier B dev` without breaking `M3_02_ctrl` (center-pan), `M3_05_ctrl` (linked stack), `M3_06` (unison crossing), `M4_02` (1-note bass), `M2_02/03` (mono staggered-release chords), `A6b_01/02` (`M=2` linked stacks), or `R0_01 == R0_02` scale invariance?*
- **Strict 1-Factor & Custody Boundaries:**
  - **ZERO edits** to frozen `B1` (`g01_s3_observer.py 8a042700...`) or archived `S1b` (`g02_s1_observer.py c659c0b3...`). Both verified `PRE == POST` SHA-256.
  - **ZERO `blind_v2` queries (`0` reads of `custodian_private/G02/` or retired `G01` blind files); ZERO real audio enrolled (`0` reads of `general_separator_bank` during inference/clustering!).**
  - All `G02-S2` harnesses & `main()`/`run_selftest()` install `sys.addaudithook` blocking `custodian_private`, `external_eval`, `build_external_eval`, `general_separator_bank`, `pairing.json`, **`composition.json`**, and `waves.npz`. `install_blind_guard()` is **never** called at module import time (matching `B1`/`S1b`).
  - All `F3` / onset-clock / `gt_06` / `R0_04` / `A4_07–08` / `M2_04_ctrl` fixes remain **strictly parked for `G02-S3`**.

---

## Summary of Entry 044 v1 -> v2 Amendments (`#299–#303`)

| ID | Source | v1 Defect | v2 Fix |
|---|---|---|---|
| **P1** | `#299 #1–#2, #301 #3, #302 #1, #303 #1` | Free diagonal-GMM `d_K = 29 K` forced `K* ≡ 1` on `M <= 8` & `M4_02`, and `σ_{v,d}^2` cancelled `w_d`; `b_mono = 1.9` risked splitting `M2_03`; `M_eff = 60` stereo piano over-split under `Δd_K = 3`. | **Fixed-variance spherical GMM** (`σ_0 = 0.55`) on weighted `x_d = w_d * raw_d`; **`Δd_K = D_eff + 1`** where `D_eff = sum_{d active} w_d^2 / max_{d active} w_d^2` over active dims (`std_raw_d > 0.02`, `n_valid >= 2`); cap **`b_mono <= 1.5`**; add **post-BIC minimum inter-centroid separation merge `‖μ_u - μ_v‖_2 < τ_sep = 0.95`** (no CANNOT-LINK). |
| **P2** | `#300 #2, #303 #4` | `\|Δatk_sharp\| <= 0.75` allowed `20.1×` (`13 dB`), and unbounded union-find chained across `<= 40 ms` steps. | Tighten to **`\|Δatk_sharp\| <= 0.30`** (`3.3×`), add `\|Δh_slope\| <= 0.50` & `\|Δlat\| <= 0.35` (when jointly unmasked), and enforce **component span caps**: `max(t_on)-min(t_on) <= 0.060 s`, `max(t_off)-min(t_off) <= 0.120 s`, `max(ILD)-min(ILD) <= 0.25`, no duplicate pitch inside a component. |
| **P3** | `#299 #3, #300 #1/#4, #301 #2/#4, #302 #3, #303 #3` | Empty harmonic subsets clipped to `±2.0`; `17.9%` of `Tier B` notes `< 120 ms` (`38.0% < 200 ms`) walked past `t_off`; forward `LAT` skewed by `GT` vs `B1/S1b` clock lag; `< 613 Hz` `P_fast` bleed; `iso == 0` snuck into top-50%; raw band sum bias; `h1`-masked `formant` jump. | **Exact per-dim validity mask `m_{i,d} ∈ [0, 1]`** (marginalized in E/M-step, zero imputation): mask `atk_sharp` for `dur < 0.14 s`, `sustain/decay_diff` for `dur < 0.20 s`, `lat/atk_sharp/onset_noise` when `[t_on, t_on+0.08]` is `>= 50%` same-pitch-masked, `odd_even/h_slope/decay_diff` if either subset has `0` exclusive bands (divide by **active exclusive band count**!), `formant` if `h=1` is absent from `B_excl`. **`LAT`:** `t_peak = argmax` of baseline-subtracted `max(P_src(t) - P_src(t_on-0.02), 0)` (`P_fast` over `f_b >= 613 Hz`, `P_tot` fallback) on `[max(0, t_on-0.04), min(t_off, t_on+0.30)]`, walking **backward** to `t_90, t_10` with linear sub-hop interpolation. Strictly drop `iso == 0` frames whenever ANY `iso > 0` frame exists (incremental-onset `ILD` fallback if `iso == 0` everywhere & `t_on_i > t_on_parent + 0.06`). |
| **P4** | `#300 #3, #301 #1, #302 #2, #303 #2` | Header said `13` while listing `14`; band-summed `dop_i ≡ 1 - disp_i`; `r_xy_i ≡ sqrt(dop^2 - ild^2)` double-counted `ILD`; hard `dop < 0.85` `ms` gate spiked; typo `s_i`. | **`D = 13` orthogonal dims** (`4` spatial + `8` timbre + `1` reg): fix `s_i -> I_i = P_L + P_R`; set `dop_temp_i` = power-weighted mean of per-band **temporal** EMA `fe["dop"][t, b]`; keep `disp_i` as cross-harmonic `V6_ema` dispersion; drop `r_xy_i` from primary vector (save `r_xy_i` & `\|IC\|_i` as auxiliary cache columns for ablation); apply smooth taper `m_{i,ms} = clip((dop_temp_i - 0.60)/0.25, 0, 1)^2` so `w_ms_eff = 0.25 * sqrt(m_{i,ms})`. |
| **P5** | `#299 #4, #300 #4–#5, #303 #6` | `T_body` edge-trim ran before same-pitch masking (`A6b_03` `100 ms` slices); `1e-16` seed tie-break; unspecified Gauss-Seidel order & `BIC` penalty scope. | Apply same-pitch masking **before** `±0.02 s` trim (skip overlap-boundary trim when unmasked `dur <= 0.12 s`). Keep `\|ΔILD\| >= 0.40` strict on `gap <= 0.060 s`. Round farthest-first tie-break distances to `1e-9`. Sort Gauss-Seidel traversal by `(min_onset_s, min_pitch_midi)`. Soft CANNOT-LINK enters E-step (`-4.0` per violated active neighbor) AND `BIC`'s `LL_w(K)` as `-4.0 * min(C_m, C_n)` per violated edge `(m < n)` (zero double-counting). |
| **P6** | `#299 #4–#5, #302 #4–#5, #303 #5` | Asymmetric `f_co >= 0.82` could swallow `2`-note bass into `100`-note pad; `\|C_v\| == 1` ambiguity; `sqrt(mean_d)` divided by `sqrt(14)` allowing `‖Δ‖_2 = 4.94` merges! | **Symmetric `f_co_sym = (n_paired_u + n_paired_v) / (\|E_u\| + \|E_v\|) >= 0.70`** with `min(\|E_u\|, \|E_v\|) >= 2` across `>= 2` distinct onset clusters (`> 0.05 s`), `\|Δt_on\| <= 0.040 s`, `\|Δt_off\| <= max(0.120 s, 0.20 * min(dur_i, dur_j))`, `\|ΔILD\| <= 0.25`. Singleton check uses **`len(events_in_v) == 1`** and **un-averaged** `‖x_v - μ_u‖_2 / σ_0 <= 2.2` (`‖Δ‖_2 <= 1.21`, over jointly valid dims). |
| **P7** | `#299 #5, #300 #4, #301 #5, #302 #5, #303 #7` | `S1b L119` rebinds `assign_tracks_s3b`; `_pol6/_aspec` not deep-copied; `M60` matcher mismatch; `ARI/NMI` on `K_gt=1`. | Wrap **both** `b1_mod.assign_tracks_s3b` AND `s1b_mod.assign_tracks_s3b` inside `try/finally`, deep-copy `_pol6/_aspec` before calling `orig_assign_tracks_s3b`, assert `captured is not None and len(captured) == len(ev)` (empty-list safe), align by stable `(onset_s, pitch_midi)` sort, use `FS_REF = 8388608.0` on `44.1 kHz` `Tier B` (`cal441_g02` for `G02 Tier B`, `cal441_g01` for `G01 Tier B` matching prior harnesses bit-identically). Compute `M60` from the **exact same `pairs` list** as `_score_track_f1` (`B1 L2327–2342`) so `Track-F1 / M60 == tp_track / len(pairs) <= 1.000` strictly. Average `ARI/NMI/V-measure` strictly over `K_gt >= 2` items (judge `K_gt = 1` on exact `K_hat == 1` & `Track-F1 / M60`). |

---

## 1. One-Time Audited Read-Only Event Cache (`S2-1`)

`@custodian` runs **`studies/G02_S2_track_clustering/cache_g02_s2_events.py`** **ONCE** (`dev` ONLY, skipping `eval_oracle_s3a`, `~22–28 min` CPU wall-time) over **`50` items**:
1. `G02 Tier A dev` (`36` excerpts, `48 kHz` `<f8` stereo)
2. `G02 Tier B dev` (`6` `16 s` multi-VST mixes `g2d_01..g2d_06`, `44.1 kHz` float32 stereo × `FS_REF`)
3. `G01 A6b dev` (`4` continuous voice-streaming excerpts, `48 kHz` `<f8` stereo)
4. `G01 Tier B dev` (`4` complete-GT mixes `gt_01/02/06/11`, `44.1 kHz` float32 stereo × `FS_REF` — also logs `M100`)

Outputs public `dev_cache/g02_s2_event_cache.npz` + `dev_cache/g02_s2_event_cache.json` (`< 15 MB`) containing, for all 3 arms (`B1`, `S1b`, `GT-oracle`), exact `(pitch_midi, onset_s, offset_s)`, untouched `s3b_track_id` (and `gt_track_id` for `GT-oracle` only — never passed to any clusterer!), deep-copied un-truncated `_pol6` `(6,)` & `_aspec` `(8,)` + `aspec_len`, isolated-body `D=13` `raw` & `mask`, admission-window `D=13` `raw_adm` & `mask_adm`, confidence `c_i`, auxiliary spatial `(r_xy, ic_abs, ic_mask)`, and exact baseline `M50/M100/Off50/Fr100/Track-F1` scores from untouched `track_notes_*`.

---

## 2. Shared Mixture-Only Degree-`0` Feature Vector (`D = 13`)

1. **Spatial (`4` dims, `0..3`):** `0: ild`, `1: dop_temp`, `2: ms` (soft mask `clip((dop_temp-0.60)/0.25, 0, 1)^2`), `3: disp`.
2. **Exclusive-Band Temporal & Harmonic Timbre (`8` dims, `4..11`):** `4: lat` (backward sub-hop `10–90%`), `5: atk_sharp`, `6: sustain`, `7: decay_diff`, `8: odd_even`, `9: h_slope`, `10: formant` (masked if `h1 ∉ B_excl`), `11: onset_noise`.
3. **Register (`1` dim, `12`):** `12: r_i = (k_i - mu_k) / 40.0` (confidence-weighted song mean pitch `mu_k`).
4. **Weights:** `w = [1.9, 0.85, 0.25, 0.70, 0.50, 0.50, 0.50, 0.50, 0.50, 0.50, 0.50, 0.50, 0.55]`. Continuous mono boost `b_mono = 1.0 + 0.50 * clip((0.15 - std_ild) / 0.10, 0, 1) ∈ [1.0, 1.5]` multiplies `w[4:13]`.

---

## 3. Polyphonic-Native Clustering Pipeline

1. **Span-bounded gesture contraction (MUST-LINK)** per **P2** -> nodes `m = 0..M-1` with weighted mean `x_{m,d}`, mean validity `m_{m,d}`, weight `C_m = min(sum_{i in m} c_i, 2.5)`.
2. **Unison CANNOT-LINK** per **P5** (`overlap >= 0.100 s` with `|ΔILD| >= 0.22` or raw timbre L2 `>= 0.90`; OR `0 <= gap <= 0.060 s` with strict `|ΔILD| >= 0.40`).
3. **Deterministic fixed-variance spherical GMM (`σ_0 = 0.55`, `K ∈ [1, min(12, M)]`, `0` RNG):**
   - Farthest-first init with distances rounded to `1e-9` and tie-break `(min_onset_s, min_pitch_midi)`.
   - Weighted EM (`max_iter = 40`, `tol = 1e-5`) with exact missing-dim Gaussian marginalization and sorted sequential Gauss-Seidel soft CANNOT-LINK (`-4.0`).
   - `BIC(K) = -2 * LL_w(K) + [K * (D_eff + 1) - 1] * log(max(M_eff, 2.0))`, where `LL_w(K)` includes `-4.0 * min(C_m, C_n)` per violated CANNOT-LINK edge `(m < n)` (evaluated at final argmax assignments).
4. **Post-BIC minimum inter-centroid separation merge (`τ_sep = 0.95`):** Iteratively merge closest pair `(u, v)` with no CANNOT-LINK edge if `‖μ_u - μ_v‖_2 < 0.95` over jointly valid dims.
5. **Guarded singleton merge:** While `K >= 2` and `N_events >= 4`, merge cluster `v` with `len(events_in_v) == 1` into nearest compatible cluster `u` (no CANNOT-LINK) iff `‖x_v - μ_u‖_2 / σ_0 <= 2.2` (`1.21`).
6. **Symmetric common-fate linked-stack merge:** Iteratively merge compatible `(u, v)` with `min(|E_u|, |E_v|) >= 2`, `>= 2` distinct onset clusters (`> 0.05 s`) each, `f_co_sym >= 0.70`, `|mean_ild(u) - mean_ild(v)| <= 0.25`.
7. **Canonical `track_id` ordering:** Sort clusters by `(min_onset_s, min_pitch_midi)` -> `"track_1".."track_K"`; emit exact verbatim `(pitch_midi, onset_s, offset_s)`.

---

## 4. Expanded `--selftest` Gate (`20/20`, Zero Real Audio!)

1. Audit guard blocks all forbidden paths (incl. `composition.json`).
2. Empty & single-event (`M=0, M=1`) determinism & zero crash.
3. Exact `0.5× / 2.0×` scale invariance on `extract_event_features` (`max_abs_diff < 1e-12`) & identical `track_id`s.
4. Pure polyphonic chord streaming (`3`-note chords with `2.5 s` phrase gap -> `K*=1`, beating `1.60 s` TTL!).
5. Permutation / input-order invariance on `assign_tracks_g02s2` & canonical `(min_onset, min_pitch)` IDs.
6. Verbatim `(pitch_midi, onset_s, offset_s)` preservation (`Δ == 0.0`).
7. Unison crossing CANNOT-LINK (both `overlap >= 0.100 s` GT-oracle and `gap <= 0.060 s` `|ΔILD| >= 0.40` handoff -> `K*=2`).
8. Unbounded union-find chaining blocked (`5` events `35 ms` apart spanning `140 ms > 60 ms` do NOT collapse into 1 node) + `|Δatk_sharp| = 0.60` does NOT weld.
9. Symmetric `f_co_sym`: `M3_05`-style `4+4` co-onset/offset dyads (`f_co_sym = 1.0`) merge to `K*=1`; `2`-note downbeat bass + `40`-note pad (`f_co_sym = 0.095`) stays `K*=2`!
10. Same-pitch unison masking before `T_body` edge-trim (`A6b_03`-style `100 ms` unoverlapped windows preserve `ILD` & mask buried note's `lat`/`atk_sharp`).
11. `iso == 0` frame drop + incremental-onset `ILD` fallback on octave-masked synthetic stereo tone.
12. `M=6` hard-pan synthetic feature split (`K*=2`, `#299 #5`).
13. `M=6` center-pan (`std_ild = 0`) synthetic timbre+register split (`K*=2`, `#299 #5`).
14. `M=2` `M4_02`-style `1`-note distinct bass + strum (`K*=2`, `#299 #5`, `#300 #5`).
15. `M=2` `A6b_01/02`-style same-pan minor velocity drift (`K*=1`, `#300 #5`).
16. `M=4` `M2_03`-style mono staggered-release chord (`K*=1`, `#301 #3`).
17. `M=20` & `M_eff = 60` stereo-spread key-mapped piano (`K*=1`, `#299 #5`, `#302 #1`).
18. `3`-track dense `mean(c_i) = 0.25` split (`K*=3`, `#301 #5`).
19. Masked-harmonic sawtooth (`48+60` -> `odd_even` masked `m=0`, no fake `+2.0` clip; `h1`-masked `formant` `m=0`) & `60 ms` staccato (`atk_sharp/sustain/decay_diff` masked `m=0`, backward `LAT` clock-skew invariance).
20. Guarded singleton merge un-averaged L2 scale (`‖Δ‖_2 = 1.64` `M4_02` stays `K*=2`, `‖Δ‖_2 = 1.05` outlier merges to `K*=1`, `#302 #5`) + `dop_temp` vs `disp` orthogonality & smooth `ms` taper.

---

## 5. Pre-Registered Gates & Anti-Loop Cap

- **Primary Gates (Blind-`K` `assign_tracks_g02s2`):**
  1. Beat **both** `assign_tracks_s3b` AND `K = 1 always` on mean `Track-F1`, `Track-F1 / M60`, `ARI` (`K_gt >= 2`), `NMI` (`K_gt >= 2`), and `|K_hat - K_gt|` across `M3` (`6`), `Tier B-G02` (`6`), `G01 A6b` (`4`), and `G01 Tier B` (`4`) across all 3 arms (`Tier B-G02` mean `|K_hat - K_gt| <= 1.5`, `GT-oracle Track-F1 >= 0.70`).
  2. Controls: `M3_01..04, M3_06` `K_hat >= 2` (`M3_02_ctrl = 2`); `M3_05_ctrl = 1`; `A6b_01/02 = 1`; `A6b_03/04 = 2`; `M2_02/03 = 1`; `M4_02 = 2`.
  3. Exact invariance: `M50/M100/Off50/Fr100` `Δ == 0.000e+00`; `R0_01 == R0_02` identical `track_id`s; `20/20` `--selftest` PASS; `0` `blind_v2` queries; `0` enrollment reads.
- **Hard Anti-Loop Cap:** Maximum **`1`** surgical refinement (`G02-S2 -> G02-S2b`, `< 2 s` on cache!) before **Entry 045/046 `G02-S2` Closure -> `G02-S3`**.
