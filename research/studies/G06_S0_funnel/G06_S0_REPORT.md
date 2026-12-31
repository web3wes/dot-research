# `G06-S0` Five-Stage Loss Funnel & Stage 0b `A–I` Cross-Family Probe Report (`v1.1`)

> **STATUS:** `v1.1 — AUTHORED UNDER ENTRY 084 (D-E084-3); E6 TWO-PHASE ISOLATED; PENDING ENTRY 085 CERTIFICATION`
> - **Date:** `2026-12-18 UTC` (`run_s0_live` finished `2026-12-18T19:14:32Z`)
> - **Authority:** `benchmarks/G06/G06_CONTRACT.md v1.2` (`cd8b638b01876ddd578122c2fed7420403b7b27cfca2ac6aa470d1d51b06198d`, byte-frozen), `METHODOLOGY_PERCEPTUAL_SYNTHESIS.md v1.0` (`be51cd4fe2d80a501b387e8d812a1bbb3ab72d9bd0d82ff70e3b60f13675aab0`, byte-frozen), `METHODOLOGY_PERCEPTUAL_SYNTHESIS_P8.md` (`v1.0` anchor pinned during run: `539d95da0c052814567e65940f0cc4311a85a66b15b4abf8e5970908220a1229`), Entry 084 (`DIRECTOR_LOG.md:L6330–6458`, `D-E084-2`, `D-E084-3`).
> - **Single Active Research Question (`v10`):** Across the `42` existing exposed `G01–G05 dev` Tier B mixes (`6,719` primary GT notes; `6,707` in-range `MIDI [21, 108]`, `12` sub-`A0` primary), `65` `G05 dev` Tier A excerpts, and `12` synthetic stereo noise/reverb controls, where exactly does frozen `B3` (`arm5_g04_s3b_b2_b1_d15`) lose signal across Stages `0–4`, and how much marginal unique recovery on `F3_SKIRT`-missed notes (`n = 4,008`) do six previously untested internal perceptual families (`B, C, E, F, G, I`) supply in Stage 0b?
> - **`E6` Isolation Notice:** **Phase 1 (`§1–§8`, above `E6_PHASE2_BOUNDARY`)** is strictly factual/technical: zero specialist review verdicts/tallies, zero prediction labels or grades, zero literal at-signs, zero private paths/seeds, and zero vendor/engine/patch names. **Phase 2 (`§9+`, below the boundary)** contains provisional `17/17` prediction grades (scientific vs custody strictly separated) and peer-audit reconciliation.

---

## 1. Execution Provenance, Custody & Hygiene (`D-E084-2`)

- **Runner:** `studies/G06_S0_funnel/run_g06_s0_funnel.py` (`161,850 B, 3,055 L, cr=0` LF, SHA-256 `7d668b5df5fdea5afa818950109ddb4175711a5915da6d9f57956cf1c6be1a1a`, `--selftest` `10/10` pass, `ETA_PA_CSW = 0.001`).
- **Launch parameters:** `python.exe -u -I -B`, `PYTHONOPTIMIZE` stripped (`__debug__ == True`), CPU-only (`CUDA_VISIBLE_DEVICES=""`, `DISABLE_GPU_DSP="1"`), `6` BLAS/OMP thread vars pinned to `"1"`, `--workers 14`, `--timeout-s 7200.0`, transient `coordination/board.json` `"cpu"` reservation restored to exact original bytes (`a05f88a21c9b`, `git status coordination/` empty).
- **Initial IPC crash transparency (zero scientific retry):** An initial launch at `18:29 UTC` (`13:29 EST`) aborted at `out_q.get(timeout=min(60.0, rem_t))` after `60 s` because the first LPT Tier B mix took `~163 s` and `queue.Empty` was uncaught. **Zero output files were written** (`run_s0_live/` verified completely empty `[]`), zero outputs were inspected, and `coordination/board.json` was restored via `git checkout -- coordination/board.json`. Adding `try/except queue.Empty`, dead-worker detection, `finally` worker cleanup, and a `None` guard on `s0b_max_seq_marginal_01`, re-running `--selftest` (`10/10` pass), and launching the single completed execution at `18:44 UTC` (`13:44 EST`) produced all results below with **`0` retries**.
- **Completed run checks:**
  - Wall-time: **`1,811.46 s` (`30.19 min`)** (`rc = 0`, `119/119` jobs collected: `42` TB + `65` TA + `12` noise).
  - `PRE == POST` SHA-256: **`29/29` exact** (`13/13` frozen observers + `eval_g05_dev` + `G05` public seals [`0` `int`, `False`] + `F-009` `3` files + `G06_CONTRACT.md v1.2` + `METHODOLOGY_PERCEPTUAL_SYNTHESIS.md v1.0` + `P8 v1.0` + `dev_patch_pitch_audit.json` + `5` dev manifests + `self_script`).
  - Live `B3` parity vs frozen caches: **`g05 = 0/77` diffs, `g04 = 0/8` diffs** (exact bit-for-bit event match).
  - Audit hook (`FORBIDDEN_MAIN` + explicit `os.stat`/`os.lstat` wrapper): **`main_blocked = 0, worker_blocked = 0, blocked_events = []`**.
  - Disk: `C:` free `83.968 GB` pre -> **`84.328 GB` post** (`>= 10.0 GB`).
  - Output hygiene: `0` non-finite (`allow_nan=False`), `cr = 0` LF, `tlf = True`, **`0` literal at-signs**, **`0` vendor/private-root token hits across all `5/5` files (including `g06_s0_summary.json` itself)**, **`0` `__pycache__`** inside `studies/G06_S0_funnel/`.
  - Stage 0b `R0_01` (`0.5×`) vs `R0_02` (`2.0×`) exact degree-`0` gain invariance (`max|Δ|`): `B = 0.0`, `C = 0.0`, `E = 1.5543e-15`, `F = 0.0`, `G = 0.0`, `I = 0.0`.
  - **`E84-G3` View `#21` clarification:** `G06_CONTRACT.md:L111` lists `AB-Lab/SOUND_REPRESENTATIONS.md` View `#21` (`Self-similarity`) as deferred past `G06-S1`, whereas Stage 0b (`L100`, added in `v1.2`) probes Family `G` song-wide recurrence **read-only** inside `G06-S0` (with strict `|Δt| > 0.5 s` anti-self-match, tagged `non_causal_clip_context`). Closed-loop deployment remains deferred past `G06-S0`.

| Output File (`studies/G06_S0_funnel/run_s0_live/`) | Bytes | `cr` / `tlf` / at-signs / vendor hits | SHA-256 |
|---|---:|---|---|
| `g06_s0_b3_events.json` | `469,655` | `0 / True / 0 / 0` | `430c88d5f722e148ad6c17ad2af80e2619e5dc648e6577db534036c06e15a323` |
| `g06_s0_mixes.json` | `275,641` | `0 / True / 0 / 0` | `76c07d10dc13aaf9fad48c6843f0772275648ba276052f6ec98d78792ba9a564` |
| `g06_s0_notes.jsonl` | `5,787,412` | `0 / True / 0 / 0` | `754c4b070cad0cbc468575772a484a1434f36d06a83a75f5038caeab5dc4c62a` |
| `g06_s0_predictions_raw.json` | `4,066` | `0 / True / 0 / 0` | `2074f96a42deefd6149f708e5b7815599840e67df30f2489cdbd13bd4f36c31d` |
| `g06_s0_summary.json` | `49,441` | `0 / True / 0 / 0` | `2dc6dfef19d638c7ac6404cec09750a8a77d8549d19342e8601cb4fe3c133e25` |

---

## 2. Dataset Inventory (`42` TB Mixes, `6,719` Primary GT Notes)

- Primary GT notes: **`6,719`** (`6,707` in-range `MIDI [21, 108]`, **`12` sub-`A0` primary** [all in `G02_TB::g2d_03`, `transposed_m12`, MIDI `15..20`: `4×20, 4×19, 2×17, 1×18, 1×15`], `0` super-`C8` primary). Secondary doubled shadows outside `[21, 108]`: `103` sub-`A0`, `8` super-`C8`.
- `sounding_class` distribution (`6,719`): `faithful_0 = 4,994`, `transposed_p12 = 564`, `octave_doubled_0_m12 = 537`, `transposed_m12 = 516`, `octave_doubled_0_p12 = 70`, `octave_doubled_0_m24 = 38`.
- Median TB RMS (`FS_REF` scale): `893,085.9079`. Verified `g01_s3:L450` `I` vs `P_tot` median ratio across all mixes: **`2.000000`** (`ptot_2x_ratio_median = 2.0`).

---

## 3. Stage 0 (Stereo-Whitened `PA-CSW`) & Stage 1 (`Step 0` Gate) Findings

**Core finding:** The signal is physically present in the stereo waveform for nearly every in-range note — **`6,329 / 6,707 = 94.36%`** have `SNR_sp >= 0 dB` and **`6,705 / 6,707 = 99.97%`** have `SNR_sp >= -12 dB` (**`0 / 6,707`** fall below `-20 dB`, minimum **`-13.02 dB`**, `0` exact-`0.0`, `0` `None`). Almost half (**`3,322 / 6,707 = 49.53%`**) fail `Step 0` `ok_tonal` at the 5-frame probe window, whereas only **`14 / 3,385 = 0.41%`** of `ok_tonal`-passing notes are dropped before `pre_rank[:14]` (**`237.29×`** ratio `3,322 / 14`).

- **`SNR_sp` quantiles (`dB`, `n = 6,707`):** `[0, 1, 5, 10, 25, 50, 75, 90, 99, 100]%` = `[-13.02, -4.12, -0.26, 1.71, 5.24, 10.15, 16.28, 21.35, 27.06, 28.93]`.
- **Stage 0 buckets (`n = 6,707`):**
  - `SNR_sp`: `unmasked (>= 0 dB) = 6,329` (`94.36%`), `partially_masked ([-12, 0) dB) = 376` (`5.61%`), `buried ([-20, -12) dB) = 2` (`0.03%`), `deep_buried (< -20 dB) = 0` (`0.00%`).
  - `ΔP_H1_dB`: `unmasked = 1,343` (`20.02%`), `partially_masked = 4,162` (`62.05%`), `buried = 880` (`13.12%`), `deep_buried (< -20 dB) = 322` (`4.80%`).
- **On `F3_SKIRT`-missed notes (`n = 4,008` in-range):** `f_masked_all_dir (SNR_sp < 0 dB) = 0.0746` (`7.46%`); `f_dp_buried_f3m (ΔP_H1_dB < -20 dB) = 0.0711` (`7.11%`); `SNR_sp < -20 dB = 0.0000`.
- **Stereo unmasking vs `TBCR`:** Among `2,610` in-range notes failing `P_tot` `TBCR_db < 7.5 dB`, **`49.96%`** still achieve stereo-whitened `SNR_sp >= 7.5 dB`.
- **Register & IOI breakdown:**
  - Among `SNR_sp >= 0 dB` notes (`6,329`): `sub ∪ low` (`MIDI 21–59`, `n = 2,578`, `600/350 ms` Hann) fails `ok_tonal` at **`0.5807`**, vs `mid/high` (`MIDI >= 60`, `n = 3,751`, `140/46 ms` Hann) at **`0.4140`** (`+0.1667` difference).
  - Within `sub ∪ low` (`MIDI 21–59`) with `SNR_sp >= -12 dB` and finite `ioi_ms`: fast (`ioi_ms <= 250 ms`, `n = 972`) fails `ok_tonal` at **`0.6800`**, vs slow (`ioi_ms > 500 ms`, `n = 901`) at **`0.6038`** (**`+0.0763`** = `+7.63 pp`).

### 3.1 Full Note-Level Loss Funnel (`6,719` Primary GT Notes)

*(Note: `3,322` in-range notes have `ok_tonal == False` at the 5-frame probe window, of which `557` still achieve `in_m50 == True` via another frame or upper-harmonic path, leaving `2,765` assigned to `rung_lost == "stage1_step0_gate"`. Stage 1–2 `rung_lost` bridge to Stage 0b: `2,765 + 3 + 484 + 789 = 4,041`; subtracting `414` notes with `ok_tonal == False & in_f3_skirt == True & in_m50 == False` and adding `381` notes with `in_f3_skirt == False & in_m50 == True` equals exact `4,008` in Stage 0b — so `381/4,008 = 9.5%` of Stage 0b's `in_f3_skirt == False` pool were already `recovered_m50` outside the 5-frame probe window.)*

| Rung (`rung_lost`) | Count | Share (`6,719`) | Exact Clause Breakdown (`exact_clause`) |
|---|---:|---:|---|
| `recovered_m50` | **`1,876`** | `27.92%` | `recovered = 1,876` |
| `stage0_out_of_range` | `12` | `0.18%` | `sub_a0 = 12` (`G02_TB::g2d_03`, MIDI `15..20`) |
| `stage1_step0_gate` | **`2,765`** | **`41.15%`** | `fail_tb_h1_lt7.5 = 2,238`, `fail_n_real_h_lt2 = 248`, `fail_tb_7.5_10_nreal_lt3 = 136`, `fail_step0_combo = 105`, `fail_h1_rel_and_odd_med = 17`, `fail_k97_tb_lt12 = 13`, `fail_dr_lt_m25_and_odd_med = 7`, `fail_k97_dr_lt_m18 = 1` |
| `stage1_prerank14` | `3` | `0.04%` | `dropped_prerank14 = 3` *(total `ok_tonal & !in_prerank14` incl. recovered = `14`)* |
| `stage1_step2_residual` | `484` | `7.20%` | `dropped_step2_res = 484` |
| `stage2_f3_solver` | `789` | `11.74%` | `rejected_f3_skirt = 789` |
| `stage3_active_unemitted` | `232` | `3.45%` | `sustain_glue_or_gate = 232` |
| `stage3_lag_50_250` | `148` | `2.20%` | `lag_50_250ms = 148` |
| `stage3_lag_gt250` | `270` | `4.02%` | `lag_gt_250ms = 270` |
| `stage3_wrong_octave` | `106` | `1.58%` | `wrong_octave_50ms = 106` |
| `stage3_unemitted_other` | `34` | `0.51%` | `not_emitted_by_b3 = 34` |
| **Total** | **`6,719`** | **`100.00%`** | Exact sum verified |

---

## 4. Stage 2 (Frame-Level Solver & Chance-Corrected Octave Analysis)

**Core finding:** Simply bypassing `Step 0` `ok_tonal` and `pre_rank[:14]` on GT pitches only lifts `F3_SKIRT` micro frame recall from **`0.3926` to `0.4072` (`+0.0146`)**, and raising `max_poly` `8 -> 16` only lifts it to **`0.3939` (`+0.0013`)**. Meanwhile, raw single-key `S0_SNR_sp` thresholding reaches `R = 0.8889` at `0 dB` but with `P = 0.0897` (peak `F1 = 0.2218` at `12 dB`), below `S1_TBCR` (peak `F1 = 0.3683` at `7.5 dB`), and feeding `S0` directly into frozen `F3_SKIRT` drops to `micro_r = 0.1560`. Thus `Step 0` gate loosening alone cannot unlock the `4,008` missed notes — `F3_SKIRT` itself (its `g01_s3` features + `7`-atom KL solver + Step 2 residual) rejects them without a new joint representation/solver, and stereo whitening (`PA-CSW`) must be paired with overtone suppression / harmonic unmixing.

| Stage 2 Arm | `TP` | `FP` | `FN` | `micro_P` | `micro_R` | `micro_F1` | `macro_R` | `macro_F1` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `s1_f3_skirt` (frozen baseline) | `12,265` | `10,386` | `18,977` | `0.5415` | `0.3926` | `0.4552` | `0.4365` | `0.4620` |
| `s1_f3_mp16` (`max_poly = 16`) | `12,307` | `10,459` | `18,935` | `0.5406` | `0.3939` | `0.4557` | `0.4382` | `0.4625` |
| `s1_f3_ok_tonal_bypass` *(GT forced feasible)* | `12,723` | `10,204` | `18,519` | `0.5549` | **`0.4072`** | `0.4698` | `0.4588` | `0.4816` |
| `s0_f3_skirt` (raw `S0` into frozen `F3`) | `4,874` | `18,166` | `26,368` | `0.2115` | `0.1560` | `0.1796` | `0.1952` | `0.1878` |

- **Oracle `k_t` top-`K` recall:** `S0 = 0.2316`, `S1 = 0.3470`.
- **Single-key threshold sweep (`S0_SNR_sp` vs `S1_TBCR`):** `S0` `0 dB`: `F1=0.1630, R=0.8889, P=0.0897`; `S0` peak `12 dB`: `F1=0.2218, R=0.3041, P=0.1746`. `S1` `0 dB`: `F1=0.2428, R=0.8859, P=0.1407`; `S1` peak `7.5 dB`: `F1=0.3683, R=0.6217, P=0.2616`; `S1` `12 dB`: `F1=0.3415, R=0.4027, P=0.2964`.
- **Pooled framewise confusion (`s1_f3_skirt`):** `exact_snd = 12,265`, `pm12 = 3,290`, `pm24 = 1,456` (`±12 / ±24 = 2.2596`), `pm7_pm19 = 2,015`, `other_pc = 9,470`, `fn = 2,746`.
- **Chance-corrected octave folding (`42`-mix macro):** `snd_f1 = 0.4620`, `oct_f1 = 0.7133` (`+0.2513` raw gap), `oct_f1_shuffle = 0.6248` (**`shuffle_f1_contrib = +0.1628` = `64.8%` of raw `F1` gap is pure `12`-class chance collision!**). `snd_r = 0.4365`, `oct_r = 0.6896`, `oct_r_shuffle = 0.6119`, **`excess_share_unif = 0.2983`** (empirical-distribution baseline `excess_share_dist = 0.1821`). Verified **`0/42` mixes have `oct_r <= snd_r`** (min `+0.0696` on `G02_TB::g2d_01`, max `+0.4296` on `G05_TB::g5d_07`); pooled ratio of means `(0.6896 - 0.6119) / (0.6896 - 0.4365) = 0.3070`.

---

## 5. Stage 3 (Dual-Clock Onset Lag & Duration Stratification)

- **`macro42` (`B3`):** `M50_snd = 0.3049`, `M100 = 0.3459`, `M150 = 0.3683`, `M200 = 0.3809`, `M250_snd = 0.3904` (`+0.0856`), `Fr100_snd = 0.4111` (`+0.1062`), **`lag_share_42 = 0.8054`** (inflated relative to `G04/G05` because `G01` has `Fr100 - M50 = +0.0048` and `G02` has `M250 = 0.5213 > Fr100 = 0.5079`). `M50_shift = 0.3188` (`+0.0139`), `M50_snd_clock = 0.3231` (`+0.0182`; `G02–G05` `+0.0201`).
- **`G05_TB` (`n = 12`):** `M50_snd = 0.2143`, `M50_shift = 0.2418` (`+0.0274`), `M50_snd_clock = 0.2434` (`+0.0291`), `M250_snd = 0.3123` (`M250 - shift = 0.0705`), `Fr100_snd = 0.3641` (`ratio = 0.6542`).
- **Per-suite `M50 / M250 / Fr100` (and ratio):** `G01` (`n=4`): `0.4335 / 0.4730 / 0.4383` (`8.2723`); `G02` (`n=6`): `0.4323 / 0.5213 / 0.5079` (`1.1772`); `G03` (`n=12`): `0.3085 / 0.4002 / 0.4059` (`0.9413`); `G04` (`n=8`): `0.2754 / 0.3536 / 0.4033` (`0.6114`); `G05` (`n=12`): `0.2143 / 0.3123 / 0.3641` (`0.6542`).
- **Unmatched `FN50` partition (`tot_fn50 = 4,831`):** `e_lag_gt_250 = 1,642` (`33.99%`), `b_active_unemitted = 1,236` (`25.58%`), `c_wrong_octave = 850` (`17.59%`), `a_never_active_frame = 618` (`12.79%`), `d_lag_50_250 = 485` (**`10.04%`**).
- **Duration-stratified recall (pooled reversal = `~2/3` suite-composition Simpson's paradox + `~1/3` within-mix Stage-1 effect):** Pooled across all `42` mixes, short notes (`<= 100 ms`) have nearly `2×` higher `M50` recall than long notes (`> 600 ms`: `0.4246` vs `0.2147`). However, in **`3/5` individual suites (`G01, G03, G04`), long notes beat short notes** (`G01`: `0.543 vs 0.517`, `G03`: `0.227 vs 0.167`, `G04`: `0.196 vs 0.143`; only `G02`: `0.347 vs 0.500` and `G05`: `0.128 vs 0.302` reverse). `G01+G02` supply `433/610 = 71.0%` of `<= 100 ms` (`G01` alone `319/610 = 52.3%`), whereas `G03–G05` supply `1,845/2,198 = 83.9%` of `> 600 ms` (`G05` `838/2,198 = 38.1%`). In the `atk <= 20, k >= 60` slice, `G01` drops out (`0/654` non-null `attack_lag_ms`), so `G02` supplies `111/202 = 55.0%` of `<= 100 ms` vs `125/754 = 16.6%` of `> 600 ms`. Within-mix (`m = 15` mixes with `n >= 5` in both bins), `short > long` still holds in `10/15` mixes but shrinks `3×` to `mean_diff = -0.0710` (`M50`), and is already larger upstream at Stage 1 (`ok_tonal` `-0.2321` [`11/15`], `F3_SKIRT` `-0.1621` [`13/15`]), pointing to sustained-chord vs staccato-melody crowding (`poly 1–3`: `0.580 vs 0.362`; `poly >= 7`: `0.185 vs 0.133`) alongside Stage-2/3 sustain gating:

| Duration Bin | All In-Range `n` | `ok_tonal` | `in_f3` | `M50` `rec` | `M250` `rec` | `med_atk` / `med_poly` / `med_pitch` | De-confounded (`atk<=20, k>=60`) `n` / `M50` |
|---|---:|---:|---:|---:|---:|---|---:|
| `<= 100 ms` | `610` | `0.667` | `0.557` | **`0.4246`** | `0.454` | `2.5 ms / 6.0 / 68.5` | `202` / **`0.411`** |
| `(100, 250] ms` | `974` | `0.606` | `0.499` | `0.4179` | `0.459` | `7.5 ms / 6.0 / 63` | `435` / `0.372` |
| `(250, 600] ms` | `2,925` | `0.521` | `0.403` | `0.2523` | `0.328` | `6.3 ms / 6.0 / 63` | `1,371` / `0.191` |
| `> 600 ms` | `2,198` | `0.394` | `0.316` | **`0.2147`** | `0.308` | `12.5 ms / 7.0 / 60` | `754` / **`0.248`** |
| `> 250 ms` (union) | `5,123` | — | — | `0.2362` | — | — | — |

---

## 6. Stage 4 (`D15` Clustering Attrition — GT vs `B3` Events)

**Core finding (MAJOR SURPRISE):** Post-BIC merges (Steps `4, 5, 6`) fired on **`0 / 42` mixes** in **both** `4a_gt` and `4c_b3` (`k_bic == k_s4 == k_s5 == k_s6 == k_hat` everywhere; `g02_s2_clusterer.py:L1424–1425` returns both `"k_hat": k_fin` and pre-merge `"k_bic": k_bic`, set at `L1266/1283` before `L1309` `enable_post_merges=True`). `100%` of `D15` under-splitting originates inside Step 3 (BIC / isotropic EM / `14.44×` `ILD^2` / `iso == 0` fallback) rather than post-BIC merges. Also, `4a_gt` raises `TrackF1` sharply (**`0.2534 -> 0.7336`**, `+0.4802`) while raising `ARI` only **`+0.0314`** (`0.4273 -> 0.4587`) because `B3` filters out the hardest overlapping notes (`iso_zero_rate` `0.1393` on `4c_b3` vs `0.3247` on `4a_gt`, `0.4751` on `4trk`, `0.5463` on `tight_pan`). Zero `oracle_k` collapses occurred in `4b_gt_fk` or `4d_b3_fk` (`42/42` exact `K_gt`).

| Slice (`n`) | `4a_gt` `exact_k` | `4a_gt` `k_hat` (`k_bic`) | `4a_gt` `ARI` | `4a_gt` `TrackF1` | `4a_gt` `iso0` | `4b_gt_fk` `ARI` | `4c_b3` `exact_k` | `4c_b3` `k_hat` | `4c_b3` `ARI` | `4d_b3_fk` `ARI` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `all_42` (`42`) | `26/42` (`0.6190`) | `2.619` (`2.619`) | `0.4587` | `0.7336` | `0.3247` | `0.4659` | `16/42` (`0.3810`) | `2.476` | `0.4273` | `0.4177` |
| `g05_12` (`12`) | `5/12` (`0.4167`) | `2.667` (`2.667`) | `0.2760` | `0.6095` | `0.3758` | `0.3065` | `6/12` (`0.5000`) | `2.250` | `0.2401` | `0.2477` |
| `n_trk_2` (`15`) | `12/15` (`0.8000`) | `2.333` (`2.333`) | `0.6482` | `0.8503` | `0.2665` | — | `10/15` (`0.6667`) | `2.400` | `0.5151` | — |
| `n_trk_3` (`18`) | `12/18` (`0.6667`) | `2.667` (`2.667`) | `0.3656` | `0.6906` | `0.2980` | — | `6/18` (`0.3333`) | `2.500` | `0.4066` | — |
| `n_trk_4` (`9`) | `2/9` (`0.2222`) | `3.000` (`3.000`) | `0.3289` | `0.6251` | `0.4751` | `0.3231` | `0/9` (`0.0000`) | `2.556` | `0.3223` | `0.3228` |
| `n_trk_ge3` (`27`) | `14/27` (`0.5185`) | `2.778` (`2.778`) | `0.3534` | `0.6688` | `0.3570` | `0.3636` | `6/27` (`0.2222`) | `2.519` | `0.3785` | `0.3586` |
| `tight_pan_true` (`5`) | `3/5` (`0.6000`) | `2.600` (`2.600`) | **`0.0988`** | `0.5009` | **`0.5463`** | `0.1056` | `1/5` (`0.2000`) | `2.000` | `0.0165` | `0.0155` |

- **Under-split rate (`k_hat < K_gt`):** `all_42` `4a = 0.3095` / `4c = 0.4524`; `n_trk_4` `4a = 7/9 (0.7778)` / `4c = 9/9 (1.0000)`; `n_trk_ge3` `4a = 13/27 (0.4815)` / `4c = 19/27 (0.7037)`. On `4a_gt`, `D15` reaches `k_hat = 4` on `2/9` `4trk` mixes (`G03_TB::g3d_06` `ari=0.586`, `G05_TB::g5d_12` `ari=0.083`).
- **`tight_pan_true` (`5` mixes, `E84-G4`):** `G03_TB::g3d_11` (`4a k=3, ari=0.030`), `G04_TB::g4d_03` (`k=2, ari=0.019, iso0=0.761`), `G04_TB::g4d_07` (`k=3, ari=0.022, iso0=0.691`), `G05_TB::g5d_04` (`k=3, ari=0.317`), `G05_TB::g5d_10` (`k=2, ari=0.105, iso0=0.627`).
- **`G02_TB` pan metadata (`E84-G4`, all wide-pan, `min spread = 0.60`):** `g2d_01 [-0.15, 0.45]`, `g2d_02 [-0.4, 0.45]`, `g2d_03 [-0.2, -0.55, 0.65]`, `g2d_04 [0.0, -0.6, 0.6]`, `g2d_05 [0.0, -0.5, 0.55]`, `g2d_06 [0.0, -0.6, 0.35, 0.75]`.
- **`G05 TA` controls (`4a_gt`):** `M3_05` (`k_gt=1`) -> **`k_hat = 1`** (`k_bic = 1, ari = 1.0`). `M8_09` (`k_gt=2`) -> **`k_hat = 1`** (`k_bic = 1, ari = 0.0, m8_09_upper_iso_zero_rate = 1.0000 [4/4]`).

---

## 7. Stage 0b (`A–I` Cross-Family Unique-Separability Probe, `n = 4,008` `F3_SKIRT`-Missed Notes)

**Core finding:** At `1%` noise/silence FPR (`fpr_01`, `n_neg = 1,258`), the `6` internal families cover **`3,038 / 4,008 = 75.80%`** of `F3_SKIRT`-missed notes in union (**`3,589 / 4,008 = 89.55%`** at `fpr_05`), with **low pairwise Jaccard overlap (`0.034–0.370`)** — demonstrating strong complementarity rather than redundancy. Both sequential greedy addition and leave-one-out (`LOO`) unique recovery select the **exact same `4` families** clearing `>= +0.020` at `fpr_01`: **`B_frft_ridge`, `G_recurrence`, `I_erb_smr`, `C_gd_scat`**.

**Critical overtone guardrail:** Because thresholds are calibrated on noise/silence, single-family detectors trigger heavily on the physically present 2nd harmonic (`2 * f0`) of the `20` solo no-octave control keys (`M6_07/08, M7_08, M8_06`) at `fpr_01`: `B = 20/20`, `G = 17/20`, `C = 16/20`, `F = 16/20`, `I = 7/20`, while **`E_mod_plv = 1/20`** *(note `E_mod_plv` jumps to **`15/20`** at `fpr_05` [`thr = 0.5911`], so `1/20` does not hold at `fpr_05`!)*. None may be deployed standalone; they must be fused by **constraint + residual** (pairing presence families `B/C/G/I` with harmonic-coupling/modulation discrimination `F_1mb2`/`E`).

| Family (Tag / Causality) | `fpr_01` `thr` | `fpr_01` Ind `R` | `fpr_01` Seq `+R` (`+n`) | `fpr_01` LOO `+R` (`+n`) | `fpr_01` No-Oct FP (`/20`) | `fpr_05` Ind `R` | `fpr_05` Seq `+R` | `fpr_05` LOO `+R` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `B_frft_ridge` (Internal, local) | `8.4751` | **`0.5546`** | **`+0.5546`** (`+2,223`) | **`+0.1492`** (`598`) | `20/20` | `0.6594` | `+0.6594` | `+0.0719` |
| `G_recurrence` (Internal, non-causal) | `4.4917` | `0.3373` | **`+0.0981`** (`+393`) | **`+0.0454`** (`182`) | `17/20` | `0.4661` | `+0.0674` | `+0.0272` |
| `I_erb_smr` *(Internal, local; slope bug)* | `16.4204` | `0.3169` | **`+0.0551`** (`+221`) | **`+0.0384`** (`154`) | `7/20` | `0.4279` | `+0.0314` | `+0.0200` |
| `C_gd_scat` (Internal, local) | `1.4739` | `0.2076` | **`+0.0322`** (`+129`) | **`+0.0287`** (`115`) | `16/20` | `0.2665` | `+0.0147` | `+0.0135` |
| `F_bicoh_hpl` *(Internal, local+G; HPL bug)* | `0.4655` | `0.1527` | `+0.0150` (`+60`) | `+0.0140` (`56`) | `16/20` | `0.2512` | `+0.0132` | `+0.0132` |
| `E_mod_plv` (Internal, `0.32 s` local) | `0.8537` | `0.0367` | `+0.0030` (`+12`) | `+0.0030` (`12`) | **`1/20`** | `0.4763` | **`+0.1093`** | **`+0.0324`** |

- **`fpr_01` pairwise Jaccard (`B, C, E, F, G, I`):** `B-C 0.214`, `B-E 0.044`, `B-F 0.202`, `B-G 0.367`, `B-I 0.370`, `C-E 0.036`, `C-F 0.152`, `C-G 0.288`, `C-I 0.237`, `E-F 0.069`, `E-G 0.034`, `E-I 0.069`, `F-G 0.172`, `F-I 0.156`, `G-I 0.287`.
- **`octave_doubled_0_p12` AUROC (`n = 62` valid pos from `70` TB notes [the `8` excluded have `ks in {98, 100, 102}` with `ks + 12 > 108`, `0` `None`] vs `n = 20` solo TA no-oct controls):**
  - `F_1mb2`: **`0.9685`** (`95% CI [0.9161, 0.9976]`; `F_b2 = 0.0315 [0.0016, 0.0799]`, `F_hpl = 0.0331 [0.0, 0.1065]`, `F_bicoh_hpl = 0.0323 [0.0, 0.1040]`; tiny `0.0008–0.0040` CI asymmetry between `F_b2` and `1 - F_1mb2` arises purely from bootstrap seed `BOOT_CI_SEED + len(mkey)`).
  - `C_gd_scat = 0.0065 [0.0, 0.0218]`, `G_recurrence = 0.0073 [0.0, 0.0258]`, `B_frft_ridge = 0.3290 [0.1968, 0.4758]`, `I_erb_smr = 0.4121 [0.2701, 0.5710]`, `E_mod_plv = 0.4194 [0.2604, 0.5799]`.
  - **Confound check (strictly within polyphonic TB — `n = 70` `octave_doubled_0_p12` vs `n = 2,851` `faithful_0` among notes with `s0b_scores`):** `G = 0.3012`, `C = 0.3058`, `E = 0.3432`, `F_bicoh_hpl = 0.3460` (`med 0.229 vs 0.282`), `B = 0.3953`, `I = 0.4061`. **Strong caveat (2-track density/SNR confound):** All `70` `octave_doubled_0_p12` notes originate from strictly **`2` tracks** (`G04_TB::g4d_08 t3 = 32`, `G05_TB::g5d_12 t1 = 38`, `med poly = 10.0`, `med SNR = 5.54 dB`, incl. `6` `in_f3_skirt == True` notes vs `2,851` `faithful_0` strictly `in_f3_skirt == False`, `med poly = 6.0`, `med SNR = 7.41 dB`; restricting to the `64` `in_f3_skirt == False` doubled notes gives `F = 0.3405, C = 0.2962, G = 0.3063`). All `6/6` families are `< 0.50` (`F` is less extreme than `G/C/E`), `s0b_scores` stores only averaged `F_bicoh_hpl` at `f0` (not `F_1mb2` at `2*f0`), and restricted to the **sole shared mix `G05_TB::g5d_12`** (`38` vs `27`), `F_bicoh_hpl` AUROC drops to **`0.4581`** (`med 0.224 vs 0.239`, `1 - F = 0.5419`). Therefore, neither the raw `0.9685` (polyphonic TB vs solo TA) nor the pooled `0.3460` (`2`-track density/SNR) uniquely proves harmonic-phase separation; validate `F_1mb2` strictly within-mix on true `2*f0` overtones vs doubled notes in `G06-S1`.

### 7.1 Exhaustive Known Implementation Caveats & Code Bugs (Documented, Zero Silent Retry)

1. **`I_erb_smr` inverted spreading slopes (`run_g06_s0_funnel.py:L1035–1038`):** With `diff_e = target - masker`, `diff_e > 0` (upward masking) applied `-24 dB/ERB` (steep) and `diff_e < 0` (downward) applied `-12 dB/ERB` (shallow) — inverted relative to Zwicker/Schroeder (`~ -10..-12` upward, `-24..-27` downward). Still exact degree-`0` (`0.0` `R0` diff); flip slopes before interpreting or retaining `I` in `G06-S1`. Also `40` ERB centers start at `25 Hz` (**above** `E0 = 20.6 Hz` by `4.4 Hz`, leaving `20.6–25.0 Hz` below the lowest ERB center).
2. **`F_hpl` cross-anchor interleaving (`L908–913, L936–944`):** `used_c` interleaves segment centers round-robin across recurrent `G` anchors (`> 0.5 s` apart, plus `valid`-mask gaps), yet `u[1:] * conj(u[:-1])` and `np.arange(len(u))` treat frames as uniformly spaced, distorting `F_hpl` (and `F_bicoh_hpl`) whenever `len(rec_anchors) >= 1` or gaps occur (and `1` free slope on `n_seg = 4` mildly inflates `hpl`). **`F_b2` and `F_1mb2` are permutation-invariant and 100% unaffected** (note normalization is Kim-Powers 1979 `[0, 1]`-bounded; comment says Hinich). Fix `F_hpl` per-anchor in `G06-S1`.
3. **Stage 0b `(R4)` & AUROC design caveats (`L1833–1878, L2171–2261, L2880–2892`):** (a) `s0b_oct_rows` contrasts polyphonic TB vs solo synthetic TA (polyphony confound; within-TB `2`-track caveat reported above); (b) bootstrap CI is note-level (not mix-clustered); (c) `r0_sil` is pooled into `noise_neg` (slightly lowering quantile `thr`); (d) `no_oct_ctrl_fp` is logged diagnostically rather than forced `== 0` in `(R4)`, and `r4_clear_fams_auroc` takes `max(F_bicoh_hpl, F_1mb2)` by `|AUROC - 0.5|`; (e) `L1833–1834` is a benign dead duplicate of `L1832`.
4. **Stage 0b `E / C / B` resolution limits (`L994–1001, L1063–1088, L1123–1140`):** `E_mod_plv` spans `320 ms` (`5` bins `3.125–15.625 Hz`, `df_e = 21.5 Hz` aliasing sub-`C4` semitones, unwindowed `log(env)` conflating onset/decay with AM/FM; note `g06_s0_summary.json` metadata string `stage0b.meta.E_mod_plv.causality` says `"local_window_0.5s"` while the actual window is `0.32 s`); `C_gd_scat` uses unweighted `0.5*(L+R)` (halving hard-panned solo `gd_coh`) and a single-window DFT `s2_ratio` (not Morlet scattering); `B_frft_ridge` uses frequency-independent `alphas = (-80, -30, 0, 30, 80) Hz/s`. `G_recurrence` covers `MIDI 21..108` (`df = 10.77 Hz` below `MIDI 45`).
5. **`h1_pass` accounting (`L2735–2738`):** `n_step0_drop_ok_and_tb6` omits `h1_rel >= flat_h1` (`== n_step0_drop_ok` identically); any `ok_tonal and not h1_pass` note falls into the `14` `drop_pr14_given_ok` (`3` `stage1_prerank14`), so true `pre_rank[:14]` drop is `<= 0.0041`.
6. **Minor verified-benign items:** `FastPaCswBank:L726` clips sidebands above `f_Nyq - 104 Hz`; `rung_lost` checks `snr_sp_db < -20` before `in_f3/in_m250` (confirmed `0` notes `< -20 dB`, so `0` effect); `s1_f3_ok_tonal_bypass` forces GT `act_ks` feasible (only `micro_r` is used for `(R1)`); `is_deg_1x1` matches greedily in GT iteration order; `run_g06_s0_funnel.py` contains `9` raw at-sign characters in source (`7` matrix-multiply operators, `1` stdout print label `L3047`, `1` harmless comment at `L2946`; `0` in all emitted outputs and docs); self-leak scan skipped `g06_s0_summary.json` (verified `0` hits externally in `§1`).

---

## 8. Pre-Registered Reversal Rules `(R1–R4)` & Technical Routing

| Rule | Trigger Condition | Measured Value(s) | Outcome | Routing Effect |
|---|---|---|---|---|
| **`(R1)`** *(binding `E84-G8`)* | `lag_share_42 > 0.60` **AND** `s1_f3_ok_byp_micro_r >= 0.70` | `0.8054 > 0.60`, **`0.4072 < 0.70`** *(old `OR` diag `s0 >= 0 dB = 0.9436` -> `True`)* | **`DOES NOT FIRE`** | **Keep `G06-S1` ahead of `G06-S2`!** (`E84-G8` prevented a false swap.) |
| **`(R2)`** | `f_masked_all_dir > 0.60` OR `f_dp_buried_f3m > 0.60` | `0.0746`, `0.0711` | **`DOES NOT FIRE`** | Most missed notes are NOT energy-masked in stereo or `<-20 dB` buried. |
| **`(R3)`** *(small-`n` heuristic)* | Defer if `4trk_ek >= 0.75 & tp_ari >= 0.50`; advance if `tp_ek <= 0.25 or tp_k1 >= 0.50` | `4trk_ek = 2/9 (0.2222)`, `tp_ari = 0.0988`, `tp_ek = 3/5 (0.60)`, `tp_k1 = 0.0` | **Neither trigger** | Keep `G06-S3` sequenced after `S1/S2` (monitoring `tight_pan ARI = 0.0988` & `4trk 0.2222`). |
| **`(R4)`** *(Stage 0b)* | `>= +0.020` marginal unique `R` (or `|AUROC - 0.5| >= 0.08`) | `fpr_01` seq **&** LOO: **`4` (`B, G, I, C`)**; `union_or_auroc = 6` *(caveats `§7.1`)* | **Fires for `B, G, I, C`** *(fix `I` slope & `F_hpl` first; gate overtone FP!)* | Add constrained Stage 0b slots (`B`, fixed `I`, `C`, plus `F_1mb2` overtone rejector & `E` modulation at `G06-S1` / `G` non-causal context under Principle 8). |

**Technical synthesis for `G06-S1`:** `G06-S0` establishes a clean two-part bottleneck: (1) `94.36%` of in-range GT notes survive at `SNR_sp >= 0 dB` in stereo (`0% < -20 dB`), yet `49.53%` fail `Step 0` `ok_tonal` (led by `fail_tb_h1_lt7.5 = 2,238`) — AND bypassing `ok_tonal` + `pre_rank[:14]` only lifts frozen `F3_SKIRT` recall `+0.0146` (`0.3926 -> 0.4072`), while raw `S0` threshold sweeps lack overtone precision (`P = 0.0897` at `0 dB`). Therefore `G06-S1` must replace both the long-Hann/`0.5*(PL+PR)` front end and the single-key/KL solver with joint **stereo + harmonic-comb + phase/overtone-suppression** arms (`PA-CSW`, `CS-HSR`, `IS-MNMF-SC`, `VR-Tensor`) plus strictly single-factor constrained Stage 0b extensions (`B`, slope-fixed `I`, `C`, `F_1mb2` overtone gate + per-anchor `F_hpl`, and `E` modulation). (2) In `G06-S3`, `0/42` post-BIC merges pin `100%` of `D15` under-splitting to Step 3 BIC + `iso == 0` feature degradation (`32.5%–54.6%`).

<!-- E6_PHASE2_BOUNDARY -->

---

## 9. Phase 2 — Provisional `17/17` Prediction Grades & Part-A Audit Reconciliation *(Read Strictly After Phase 1)*

### 9.1 Provisional `17/17` Pre-Registered `G06-S0` Prediction Grades (Entry 063 Rubric; Strictly Separated)

#### A. Scientific / Behavioral Predictions (`15/15` -> **`5 HIT` / `3 PARTIAL` / `7 FALSIFIED`**)

| ID | Author | Key Observed Values (`g06_s0_predictions_raw.json`) | Provisional Grade | Exact Basis |
|---|---|---|---|---|
| `P-G06S0-P1` | `perceiver` | `f_masked = 0.0746`, `f_s1_sublow = 0.5807`, `diff = +0.1667` | **`HIT`** | All `3` clauses satisfied (`<=0.45`, `>=0.25`, `>=+0.05`); `0` falsifiers. |
| `P-G06S0-P2` | `perceiver` | `shift-m50 = +0.0139`, `s_lag = 0.1004`, `R_long - R_short = -0.1884` (`0.2362` vs `0.4246`) | **`FALSIFIED`** | Triggered falsifier `R_short >= R_long + 0.02` (`0.4246 >= 0.2562`); also `shift-m50 = +0.0139 < +0.0150`. |
| `P-G06S0-P3` | `perceiver` | `4trk k>=4 = 0.2222`, `all42 ek = 0.6190`, `mean(k_bic-k_hat) = 0.0000`, `M3_05=1`, `M8_09=1 (iso0=1.0)` | **`FALSIFIED`** | `5/6` clauses right; triggered falsifier `mean(k_bic - k_hat) == 0.0`. |
| `M-G06S0-P1` | `mathematician` | `drop_ok = 0.4952`, `drop_pr14 = 0.0041` *(incl. `h1_pass`)*, `snr>=7.5\|tbcr<7.5 = 0.4996` | **`HIT`** | All `3` clauses satisfied (`[0.2,0.7]`, `<0.10`, `>=0.15`); `0` falsifiers. |
| `M-G06S0-P2` | `mathematician` | `M250-M50 = +0.0856`, `lag_share = 0.8054`, `sc-m50 = +0.0182`, `shuf = +0.1628` | **`PARTIAL`** | `lag_share = 0.8054` outside `[0.25, 0.70]`; `0` falsifiers triggered. |
| `M-G06S0-P3` | `mathematician` | `4c post_bic_reduced = 0/42`, `ARI_4a-4c = +0.0314`, `4c 4trk = 0.0`, `collapses = 0`, `4d-4c = -0.0096` | **`FALSIFIED`** | Triggered falsifier `0` of `42` mixes see a post-BIC `k` reduction; also `ARI_4a-4c = +0.0314 < +0.10`. |
| `Mu-G06S0-P1` | `musician` | `shift-m50 = +0.0139`, `r_gt600 - r_le100 = -0.2099` (`0.2147` vs `0.4246`) | **`FALSIFIED`** | Triggered falsifier `micro_rec(<=100) >= micro_rec(>600)`; also `shift-m50 = +0.0139 < +0.0200`. *(See `§5` suite-composition caveat.)* |
| `Mu-G06S0-P2` | `musician` | `excess_share_unif = 0.2983` *(dist `0.1821`)*, `±12/±24 = 3290/1456 = 2.2596` | **`HIT`** | Both clauses satisfied (`[0.20, 0.70]`, `>=2.0`, sum `4,746 >= 50`); `0` falsifiers. |
| `Mu-G06S0-P3` | `musician` | `M8_09=1`, `M3_05=1`, `ek_diff = 26-16 = +10`, `k>=3 4a ek = 14/27 = 0.5185` | **`HIT`** | All `4` clauses satisfied; `0` falsifiers. |
| `A-G06S0-P1` | `acoustician` | `s0>=-12 = 0.9997`, `drop_ok = 0.4952` *(companion `rung_lost == stage1_step0_gate`: `2,763/6,705 = 0.4121`)* | **`HIT`** | Both clauses satisfied (`>=0.60`, `>=0.20`). |
| `A-G06S0-P2` | `acoustician` | `fail_fast = 0.6800`, `fail_slow = 0.6038`, `diff = +0.0763` (`+7.63 pp`; companion `rung_lost`: `+12.69 pp`) | **`FALSIFIED`** | Zero-`PARTIAL` boundary on `ok_tonal`: `+7.63 pp < +8.00 pp` (`0.37 pp` short; direction right). |
| `A-G06S0-P3` | `acoustician` | `k>=3 under_split = 13/27 = 0.4815`, `deg_ari 4b-4a = +0.0072` | **`FALSIFIED`** | Zero-`PARTIAL` boundary: `0.4815 < 0.5000` (`1` mix short; `13/27` vs `14/27`). |
| `D-G06S0-P1` | `director` | `drop_ok = 0.4953`, `ratio = 237.29×`, `s0>=0 = 0.9436`, `diff = +0.4389`, `dp<-20 = 0.0480 > 0.0` *(denom `6,707`; over `6,719`: `0.4944`, `0.9420`)* | **`PARTIAL`** | `s0>=0 = 0.9436 > 0.9000` upper bound; all other clauses hit, `0` falsifiers. |
| `D-G06S0-P2` | `director` | `lag_share = 0.8054`, `r_250_600 - r_le100 = -0.1723`, `g05 shift-m50 = +0.0274`, `m250-shift = 0.0705` | **`FALSIFIED`** | Triggered falsifier `r_le100 >= r_250_600` (`0.4246 >= 0.2523`); also `lag_share = 0.8054 > 0.70`. |
| `D-G06S0-P3` | `director` | `4a-4c = +0.0314`, `4a ek = 0.6190`, `g05 k = 2.6667`, `4b-4a = +0.0072`, `s0b seq01/loo01 = 4` *(one-sided AUROC `>=0.58` -> `5`, two-sided -> `6`)* | **`PARTIAL`** | `4a-4c < +0.10`, `4b-4a < +0.015`, and raw `union = 5` (one-sided) / `6` (two-sided) outside `{1..4}` (while `seq01 = loo01 = 4`); `0` falsifiers. |

#### B. Binary Custody / Integrity Invariants (`2/2` -> **`2/2 HIT`**, Independent Custodian Verified `#789`)

| ID | Author | Observed Values | Grade |
|---|---|---|---|
| `C-G06S0-P1` | `custodian` | `main_blocked = 0, worker_blocked = 0, PRE == POST 29/29` (`28/29` on disk; sole superseded entry is `P8 v1.0` `539d95da...` updated post-run), `13/13` observers, `47/47` `EXPECTED_PUBLIC_SHAS`, `5/5` `blind_eval_g05_v5/` JSONs, `4/4` `G05` seals (`0` `int`, `False`, `retries=0`), `8/8 + 3/3` private `mtime_ns`, `board.json` exact (`a05f88a21c9b`) | **`HIT`** |
| `C-G06S0-P2` | `custodian` | `42/42` TB, `65/65` TA, `6,719` notes, `0` NaN/Inf, `cr=0`, `0` at-signs in docs/outputs, `0` confirmed leaks (`3,381` dyn + `471` PNM + `8` seeds, `#789`), `0` `__pycache__`, `C:` `84.328 GB` | **`HIT`** |

### 9.2 Part-A Parallel Audit Reconciliation (`#779 -> #780–#783`, `4/4` Scientific Specialists)

- `acoustician` (`#780`): `BLOCK` (`[A-B1]`, `7` nits `[A-N1..A-N7]`).
- `perceiver` (`#781`): `BLOCK` (`[P-B1]`, `5` nits `[P-N1..P-N5]`).
- `musician` (`#782`): `BLOCK` (`[Mu-B1]`, `4` nits `[Mu-N1..Mu-N4]`).
- `mathematician` (`#783`): `BLOCK` (`[M-B1..M-B3]`, `24` nits `[M-N1..M-N24]`).
- **All `3` unique Phase 0b blockers closed & re-selftested `3/3 PASS` (`0` `__pycache__`, zero edits to `P8` or `run_g06_s0_funnel.py` while live run was active):**
  - `[A/P/Mu/M-B1]` (`build_g06_tier_a.py` `M9_11` unseeded SHA collision) -> added seeded `rng` (shared `h * ph0` + permuted `pitches11[1:]`), `4 ms` end-taper, `sqrt(2)` parity, and `12/12` 2-seed disjointness assertion in `--selftest`.
  - `[M-B2]` (`build_g06_tier_a.py` missing private-root `blind_v6` `--out-dir` guard) -> enforced private-root parent check for `blind_v6` + frozen bank/expansion rejection + bumped `blind_v6` `min_excluded_shas` to `623`. Also equalized `M9_04` `roll = 1.1`, extended `M9_01/02/04/06/07` buffers, recomputed `M9_06` IOI/spans from `notes`, and added `h3` bloom checks on `M9_10/12`.
  - `[M-B3]` (`build_g06_expansion.py` dead `40_80__gt555` top-up key + negative-count budget bypass) -> added `_select_topup_cell` virtual `40_80__gt555` routing, `_parse_topup_spec` non-negative integer guard, crash-resume `topup_attempted` persistence + `topup_pass = 1` tagging, `gt80*` priority tiers, `atk > 0.04` slow-bass clamp, `assert s_a != s_b`, and updated `G06_POOL_EXPANSION_PLAN.md` (`Sl_L < 46`, staged summary note, `protect_slow_attack_role` delegation note).
  - `build_g06_tier_b.py` nits -> post-partition `b0 >= 14, b1 >= 28` guard for `matrix_tier = 0`, `dev` shift multiset assert, independent `if/if` `min_hit`/`comb_snr` + raw/qualified `rel0`, frozen bank/expansion `out_dir` guard, dropped unused `statistics`.
  - `METHODOLOGY_PERCEPTUAL_SYNTHESIS_P8.md` (`v1.0 -> v1.1`, updated strictly *after* `G06-S0` exited) -> folded `[A-N1/A-N2/P-N4/Mu-N1/M-N1/M-N2]` (`five -> six`, degree-`0` + `dev`-locked calibration, CRPS/NLL + `M=10` ECE + `n<50`, GT-free blind cut-out gate + non-additive MIDI edits & `k_hat` lane hygiene + `A+(-A)=0` surviving-mask caveat).
  - `run_g06_s0_funnel.py` caveats (`[A-N7/P-N1/P-N5/M-N15..M-N24]`) -> preserved verbatim in `§7.1` (zero silent retry of `G06-S0`).

### 9.3 Part-B Audit Reconciliation (`#784 -> #785–#789`, Unanimous `5/5` `APPROVE WITH NITS`, `0` Blockers, `CUSTODY CLEAR`)

- **Pre-polish `v1.0` anchor (`G06_S0_REPORT.md`):** `33,990 B, 226 L`, SHA-256 `1f6af30b9db6f7d0d305ed830f8b56fc6276c0eb03f46ab2ad06d96492ed945c`.
- **Verdicts (`5/5`, `0` blockers, `15/15` scientific grades concurred, `2/2` binary custody `HIT`):**
  - `acoustician` (`#785`): **`APPROVE WITH NITS`** (`0` blockers, `3` nits `[A-B-N1..3]`; `[A-B1]` & `7/7` Part-A nits closed).
  - `perceiver` (`#786`): **`APPROVE WITH NITS`** (`0` blockers, `4` nits `[P-N1..4]`; `[P-B1]` & all Part-A nits closed).
  - `mathematician` (`#787`): **`APPROVE WITH NITS`** (`0` blockers, `10` nits `[M-N25..34]`; `3/3` Part-A blockers & `24/24` nits closed; `0` numeric discrepancies across all tables).
  - `musician` (`#788`): **`APPROVE WITH NITS`** (`0` blockers, `3` nits `[Mu-B-N1..3]`; `[Mu-B1]` & `4/4` Part-A nits closed).
  - `custodian` (`#789`): **`APPROVE WITH NITS · CUSTODY CLEAR`** (`0` blockers, `7` nits `[C-N1..7]`; `C-G06S0-P1..P2 = 2/2 HIT`; `0` confirmed leaks across `12/12` files [`3,381` dyn + `471` PNM + `8` seeds, `16.14 s`]; read-only `tempfile` `10`-split `4`-key dry-runs `339/328/325/745`: `build_g06_expansion.py --dry-run-select` `rc = 0`, `pool_kept = 2,516`, `478` selected `<= 480` cap, spread `[416, 46, 16]`; `build_g06_tier_b.py --split dev --dry-run-plan` `rc = 0`, `46.19 s`, `342` clean / `293` `ok_all_s` / `{C_S: 180, C_L: 98, Sl_S: 9, Sl_L: 6}`, exact `#764` parity; `TMP_DELETED = True`, `MTIMES_POST` identical, `priv_g06_exists = False`).
- **Surgical `v1.0 -> v1.1` Part-B Polish Folded (re-selftested `3/3 PASS`; `P8 v1.1` `b4cbf865...` untouched with `0` Part-B nits):**
  - `G06_S0_REPORT.md` (`v1.1`): `[A-B-N1/P-N2/M-N25]` (`below -> above`), `[P-N1/M-N26]` (within-TB `2`-track density/SNR confound + `g5d_12` `0.4581`), `[Mu-B-N1]` (duration-reversal Simpson's paradox + within-mix `-0.0710`), `[Mu-B-N2]` (`4,041 - 414 + 381 = 4,008` bridge), `[P-N3]` (`F_1mb2` + per-anchor `F_hpl`), `[M-N27..30/Mu-B-N3/C-N7]` (`ks in {98,100,102}`, `L1424–1425`, `68.5`, `E_mod_plv` `15/20` at `fpr_05`, `causality` label `0.5s` vs `0.32s`, `9` raw at-signs in runner source, `C-G06S0-P1..P2 = 2/2 HIT`), `[M-N32/P-N4/A-B-N2(a)]` (secondary missed clauses & companion denominators).
  - `build_g06_expansion.py`: `[C-N1]` (`staged["selection_seed"] = SELECTION_SEED`), `[C-N5]` (fail-closed `load_g05_exp_skip_ids` + `expansion_seal_receipt.json` SHA assert + post-receipt `0.95 GB` check), `[A-B-N2(b)/M-N34]` (dropped unused `rest_q`). `G06_PRIMARY_TARGETS` unchanged so `#789` `478`-patch dry-run selection stays exact.
  - `G06_POOL_EXPANSION_PLAN.md` (`v1.1`): `[C-N2/M-N33]` (updated header `v1.1`, `478` dry-run realized `<= 480` cap, `374` post-reroute `le80` `keys_pluck` [`28+52+294`, `419` raw], `43+5 = 48` catalog slow bass).
  - `build_g06_tier_a.py`: `[C-N3/M-N34]` (locked `blind_v6` inside `priv/G06` excl. `expansion_bank_v2`; locked `dev` & sweep out of `priv` & `benchmarks/G01..G05`), `[C-N6]` (explicit `m9_vs_sweep_disjoint` check).
  - `build_g06_tier_b.py`: `[C-N3/M-N34]` (same airtight `out_dir` guard), `[C-N4]` (assert expansion `midi_sha256`/`flac_sha256_a`/`flac_sha256_b` parity + `g06_expansion_bank_v2_excl10 == 0`).
