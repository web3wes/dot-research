# `G05-S1b` Report · Pure-Subset Winning Combination (`R71-Branch-G`, `dev` ONLY)

- **Status:** `COMPLETED ON dev — 0 CODE EDITS — 0 NEW THRESHOLDS — 0 blind_v5 QUERIES — ALL 5/5 ARMS 22/22 HARD SAFETY GATES — s1_0 BIT-IDENTICAL PARITY (77/77, 0.0) — FINAL 1/1 CAPPED FOLLOW-UP (ZERO S1c LOOP)`
- **Date:** `2026-12-18 UTC` (`2026-12-18T08:55:36Z`)
- **Authority:** `G05_S1_PROTOCOL.md` (`v1.1`, `34,425 B`, `172 L`, `cr=0`, `f3d525dcec9786cb5ed3caa92b22a12219dd9c92d2a1ec1953f9ab2efd66219a`), Director Entry 075 (`#621`, `DIRECTOR_LOG.md:L5008–5130`, `D-E075-5`), `G05_S1A_REPORT.md` (`35,616 B`, `214 L`, `cr=0`, `fbdafaa599d9203fecaefbd455b59a47d1683025a9e72c9444473c58d475dcdb`), `G05_S1B_ADDENDUM.md` (`v1.0`, `5,952 B`, `46 L`, `cr=0`, `7996b6b3d7d59f52466101e0a51cb7f85db58904c6647c4ff373d25638d9cec9`), unanimous `5/5` read-only `#629` review (`#630–#634`, `0` blockers, `CUSTODY CLEAR`), and Standing Autonomous Authorization (`#386` / Entry 054 `#393`).
- **Pre-Launch Commit (`dirty = 0` all `5/5` repos):** `r71-branch-g @ 86adef7`, `dot-workspace @ 970cf84` (`violations = 0`).
- **Primary Output Artifacts (`studies/G05_S1_envelope_tracker/dev_run_s1b/`):**
  - `g05_s1b_results.json`: `1,356,190 B`, `42,819 L`, `cr=0`, SHA-256 `1ba962a532136675e7cad85c75d8389675fb81cdfa424a03fd93e1781ebee544`
  - `g05_s1b_events.json`: `1,028,850 B`, `49,454 L`, `cr=0`, SHA-256 `50d21d7ef4f011d7e02a002c89e6851571baeb287a008fd98abe8d60dbc35118`
- **Cross-Run `S1a` Anchor (`dev_run_s1a/`, unchanged at `86adef7`):**
  - `g05_s1a_results.json`: `2,175,124 B`, `68,854 L`, `cr=0`, SHA-256 `97e99521ce62e95cb47bf9a30927bd4cbbff544508c82955fb148edea0a617df`
  - `g05_s1a_events.json`: `1,662,041 B`, `79,874 L`, `cr=0`, SHA-256 `38615a57b8580306621887e54b22fbf53a9faba70cb9ad622947bb738e876b30`
- **Audited Code Artifacts (zero edits since `234252d` / `#623–#627`):**
  - `g05_s1_observer.py`: `75,440 B`, `1,499 L`, `cr=0`, SHA-256 `76ef82501a0985dbd5d6b6ab5a7a8df7f2f053461fe82f8a27f77b7eae0cf745` (`33/33` `--selftest`, `rc=0`)
  - `eval_g05_s1.py`: `47,638 B`, `997 L`, `cr=0`, SHA-256 `27404de7409b2f7e13f1c0399549dff1ffef8d70cea8c8c4e8b037d1dc87dc7e` (`11/11` `--selftest`, `rc=0`)
- **`E6` Note:** Provisional outcomes for the `6` pre-registered predictions (`S1B-P1..P6`) are isolated strictly inside **`§8`** at the end of this document.

---

## 1. Execution Integrity, Custody & `G05-S1a` Audit Errata

- **Single Active Question (`G05-S1b`, pure subset of `S1a` flags):** With zero code edits and zero new thresholds, does combining the three `22/22`-safe, `5/5`-suite-non-negative `S1a` winners (`S1-A1b + S1-A2a + S1-A3` = `s1b_a1b_a2a_a3`) — dropping `S1-A1a` and `S1-A2b` — beat frozen `B3`, `s1_a1b_a3` (`0.2173`), `s1_all` (`0.2185`), both pairwise leave-one-out ablations (`s1b_a1b_a2a`, `s1b_a2a_a3`), and the `A2b`-swap comparator (`s1b_a1b_a2b_a3`) under `G05_S1B_ADDENDUM.md §3` Rule 2 while clearing all `22/22` hard safety gates?
- **Execution & Runtime:** CPU-only (`CUDA_VISIBLE_DEVICES=""`, `DISABLE_GPU_DSP="1"`, all `6` BLAS/OMP thread vars `"1"`), `python -I -B` (`__debug__ = True`), `14` spawn workers, `365` `dev` items (`12` `G05 TB` + `65` `G05 TA` + `72` `G05` reverb sweep + `216` `G04..G01` shield), `5` pre-registered `ARM_SPECS` arms (`1,825` item-arm passes). Zero-shot calibrations built in `32.51 s` (`0` real audio); worker-pool elapsed wall-clock `495.73 s` (`init max = 1.1 s`, worker elapsed `min/max = 449.47 / 460.97 s` [`1.026×` skew], cumulative worker CPU-seconds `= 6,351.76 s`); total end-to-end evaluator `wall_s = 498.42 s` (`exit code 0`).
- **Custody, Integrity & `PRE == POST` SHAs:**
  - `sha_pre_eq_post = True`, **`n_shas_verified = 46`** (`shas_verified` dict identical to `g05_s1a_results.json` across all `46/46` entries).
  - `blind_v5_queries_opened = 0`, `retired_blind_queries = 0`, `enrollment_files_touched = 0`, `bank_files_touched = 0`, `nonfinite_count = 0`, `f1_max_inv_delta = 0.0`, `same_pitch_overlaps_all_items = 0` (`5/5`), `nonpos_dur_all_items = 0` (`5/5`), `short_lt_40ms = 0` (`5/5` on `G05`).
  - `C:` free: `88.768 GB` pre -> `88.957 GB` post (`>= 10.0 GB` hard floor).
- **Exact `s1_0_b3_parity` Parity:**
  - Vs frozen `Phase 0b B3` (`05325453...` / `1ab1bbcb...`): `ok = True`, `n_keys_checked = 77`, `n_event_diffs = 0`, `max_abs_dt = 0.0`, `max_metric_diff = 0.0`, `metric_diffs = {}`.
  - Vs `S1a`'s `s1_0_b3_parity` (`97e99521...` / `38615a57...`): **`0/77` event diffs**, and exact dict equality on `g05_tb_slices`, `g05_ta_macro_9`, `g05_ta_rest`, and `shield_rest_by_suite` — anchoring all cross-run `s1_a1b_a3` / `s1_all` comparisons cleanly (`[Mu-N6]/[M-N12]`).
- **Tier 1 `dev`-Only Caching (`T1.1` `writeable=False` + `T1.5` per-song in-memory `proxy_cache`):**
  - `n_proxy_cache_hits_by_arm` (`149` `G05` items): `s1_0_b3_parity: 0`, `s1b_a1b_a2a_a3: 2065`, `s1b_a1b_a2a: 2162`, `s1b_a2a_a3: 2166`, `s1b_a1b_a2b_a3: 2162`.
  - `n_proxy_cache_hits_by_arm_all_items` (`365` items): `s1_0_b3_parity: 0`, `s1b_a1b_a2a_a3: 6729`, `s1b_a1b_a2a: 7150`, `s1b_a2a_a3: 7137`, `s1b_a1b_a2b_a3: 7150`. *(Note: `s1b_a1b_a2a_a3` ran first after `s1_0_b3_parity`, populating the `A1b`-shifted `active`-set cache keys reused by `s1b_a1b_a2a` and `s1b_a1b_a2b_a3`.)*
- **Gain-Scale Invariance (`R0_01` `0.5×` vs `R0_02` `2.0×`):** All `5/5` arms satisfy `events_identical = True`, `tracks_exact = True`, `max_dt_on = 0.0`, `max_dt_off = 0.0`, `track_partition_ari = 1.0` (`n = 2`) on **both** `G05_TA` and `G04_TA`.
- **Errata & Logged Non-Blocking Nits from `#629` `5/5` Review (`#630–#634`, `0` blockers; `G05_S1A_REPORT.md` `fbdafaa5...` & `G05_S1B_ADDENDUM.md` `7996b6b3...` kept byte-frozen):**
  - *Factual prose errata in `G05_S1A_REPORT.md` (`0` table-cell errors across `1,690/1,690` verified cells):*
    1. `[M-N1]/[P-N1]/[Mu-N5]` (`L175`): `G04_TA::M6_04_tilt_contrast_4note` in `s1_a1b_a3`'s `a3_top5_widest_ild` printed `(0.8005, 10 ms)`; `g05_s1a_results.json` stores **`gap_ms = 80.0`** (`80 ms`, `ild_diff = 0.800453`, `pol_cd = 0.147933`). *(In `S1b` `s1b_a1b_a2a_a3`, `A2a` backtracks that segment `70 ms` earlier, so `gap_ms` actually becomes `10.0 ms`; see `§6`.)*
    2. `[M-N3]` (`L155–157`): `s1_a1a_innov`'s `n_a1a_innov_admit = 541` is the `149`-item `counts_g05` total (while `+20` pred is `12`-mix `G05 TB`; `G05 TA` net delta is `0`), and `L156`'s TP-delta breakdown omitted `g5d_09`'s **`-1` TP** (`44 -> 43`, already in `L79`) yielding net `-2` (`-2 - 2 + 3 - 1 = -2`).
    3. `[M-N9]/[Mu-N3]` (`L155`): `r4_s7b_admit` `122 -> 119` (`117` in `s1_all`) is the `149`-item `counts_g05` total (`G05 TB all_12` is `100 -> 97`, `95` in `s1_all`).
    4. `[M-N10]` (`L20`): `640.95 s` was worker-pool elapsed wall-clock (not cumulative CPU-seconds, which was `8,407.77 s`).
  - *Rounding, scope & wording nits (`#630–#634`):* `[M-N2]/[P-N2]` (`L178`: 3-single 4-dp `TA9` sum is `0.8442`, `TF1` `0.1726`; `0.8443` / `0.173+` correspond to `s1_a1b_a3 + A2a` / unrounded `mean9`); `[M-N4]` (`g5d_09` `103.68%` share reflects slight net-positive `TF1` on the other `11` mixes); `[M-N5]/[A-N4]` (`A2a` `M100` `0.2628 - 0.2589 = +0.0039` vs `paired_stats.mean_diff_4dp = +0.0040`, raw `+0.003992`, plus two exact `.xxx5` ties); `[M-N6]` (`L148` `5/5 >= 0` list omitted `s1_all`, and `G02 TF1` dipped `0.3232 -> 0.3227`); `[M-N7]` (`L48` median/LOO omitted `a1a` `0.2160 [0.1971, 0.2308]` and `a2b` `0.2167 [0.1988, 0.2320]`); `[M-N8]/[P-N3]` (`P1`/`D-G05S1-P3` event-level on `77/77` `TB+TA` and metric/`failing_items`-level on `72` sweep items); `[A-N1]` (`M8_04 p=47` `low`-band Hann smoothing under `t_next` clamp); `[A-N2]` (`A2b` `n_s50_snaps` `918 -> 921` via `_gather_occ` `on_e < t_det - 0.020`); `[Mu-N2]` (`M8_02` single `p=61` shift; `g5d_04` `p=53` + `p=48` + `20` `D15` swaps); `[Mu-N4]` (`M8_01` two small already-TP `A2b` shifts `p=65/66`); `[C-N1]` (`G05_S1B_ADDENDUM.md:L5` omits `fbdafaa5...` hash — cited above); `[M-N11]/[P-N4]` (`A2b` slash-list nuance resolved by retaining `s1b_a1b_a2b_a3`); `[Mu-N1]` (`M4_03` pitch-split between `p=64` and `p=71` — verified below in `§6`!); `[A-N3]/[P-N6]/[Mu-N6]/[M-N12]` (extra cross-arm paired stats computed directly below in `§4` via `eval_g05_dev._paired_stats_g05`); `[P-N5]/[M-N13]` (`Rule 2` edge clarity & `S1B-P4` parenthetical — evaluated verbatim in `§8`); `[P-N7]` (`M8_04` surviving `p=47` track flip & `G06 M9` queue).

---

## 2. Primary `G05 Tier B dev` (`all_12`, `1,911` GT) & Non-Gating `all_11_no_g5d12` Footnote

| Arm | Run | `M50_snd` | `Δ` vs `B3` | `M100` | `M150` | `M200` | `M250` | `snd_dbl` | `uP` | `uR` | `TP` | `Pred` | `Off50` | `Off100` | `Fr100` | `TF1_snd` | `idsw/tp60` | `ARI` | `ek` | `gap200` `(S/X/T)` | `capO` / `capM` | `all_11` `M50` *(fn)* |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `s1_0_b3_parity` | `s1b` | `0.2143` | `0.0000` | `0.2589` | `0.2854` | `0.2988` | `0.3123` | `0.2308` | `0.2742` | `0.1811` | `346` | `1262` | `0.0463` | `0.0654` | `0.3641` | `0.1696` | `70/368 (0.1902)` | `0.2401` | `6/12` | `104/47/151` | `0.5471/0.5859` | `0.2178` |
| **`s1b_a1b_a2a_a3`** | `s1b` | **`0.2196`** | **`+0.0053`** | **`0.2667`** | `0.2912` | **`0.3032`** | **`0.3163`** | **`0.2361`** | **`0.2843`** | **`0.1821`** | **`348`** | **`1224`** | `0.0503` | **`0.0692`** | `0.3620` | **`0.1729`** | `69/370 (0.1865)` | `0.3112` | `5/12` | **`81/33/114`** | **`0.5606/0.6004`** | **`0.2234`** |
| `s1b_a1b_a2a` | `s1b` | `0.2184` | `+0.0041` | `0.2651` | `0.2894` | `0.3022` | `0.3152` | `0.2349` | `0.2797` | `0.1821` | `348` | `1244` | `0.0483` | `0.0665` | `0.3619` | `0.1702` | `73/370 (0.1973)` | `0.2285` | `5/12` | `97/37/134` | `0.5575/0.5971` | `0.2222` |
| `s1b_a2a_a3` | `s1b` | `0.2179` | `+0.0036` | `0.2647` | `0.2887` | `0.3006` | `0.3142` | `0.2344` | `0.2806` | `0.1821` | `348` | `1240` | `0.0488` | `0.0692` | `0.3646` | `0.1721` | `77/370 (0.2081)` | `0.3115` | `5/12` | `87/42/129` | `0.5562/0.5958` | `0.2216` |
| `s1b_a1b_a2b_a3` | `s1b` | `0.2168` | `+0.0025` | `0.2633` | **`0.2916`** | `0.3027` | `0.3158` | `0.2334` | `0.2819` | `0.1805` | `345` | `1224` | **`0.0505`** | `0.0680` | `0.3620` | **`0.1729`** | **`64/366 (0.1749)`** | **`0.4006`** | `5/12` | `81/33/114` | `0.5534/0.5928` | `0.2217` |
| *`s1_a1b_a3` (ref)* | *`s1a`* | *`0.2173`* | *`+0.0030`* | *`0.2626`* | *`0.2900`* | *`0.3027`* | *`0.3158`* | *`0.2338`* | *`0.2827`* | *`0.1811`* | *`346`* | *`1224`* | *`0.0498`* | *`0.0680`* | *`0.3616`* | *`0.1733`* | *`65/368 (0.1766)`* | *`0.3190`* | *`5/12`* | *`83/31/114`* | *`0.5547/0.5941`* | *`0.2210`* |
| *`s1_all` (ref)* | *`s1a`* | *`0.2185`* | *`+0.0042`* | *`0.2643`* | *`0.2895`* | *`0.3019`* | *`0.3155`* | *`0.2367`* | *`0.2789`* | *`0.1816`* | *`347`* | *`1244`* | *`0.0507`* | *`0.0701`* | *`0.3621`* | *`0.1644`* | *`79/368 (0.2147)`* | *`0.3734`* | *`6/12`* | *`88/33/121`* | *`0.5578/0.5974`* | *`0.2230`* |

*(Notes: `capO` = `cap_own_ora_snd_rom`, `capM` = `cap_own_mr2_snd_rom`. Non-gating `all_11_no_g5d12_footnote` `M100 / Off50 / Fr100 / TF1`: `s1_0` `0.2645/0.0505/0.3821/0.1728`, `s1b_a1b_a2a_a3` `0.2728/0.0548/0.3798/0.1751`, `s1b_a1b_a2a` `0.2712/0.0527/0.3797/0.1735`, `s1b_a2a_a3` `0.2708/0.0532/0.3826/0.1742`, `s1b_a1b_a2b_a3` `0.2692/0.0551/0.3799/0.1763`. Median `M50_snd` / LOO range across all `5` `S1b` arms: `s1_0` `0.2205 [0.1993, 0.2325]`, `s1b_a1b_a2a_a3` `0.2266 [0.2046, 0.2356]`, `s1b_a1b_a2a` `0.2263 [0.2036, 0.2345]`, `s1b_a2a_a3` `0.2217 [0.2031, 0.2338]`, `s1b_a1b_a2b_a3` `0.2226 [0.2016, 0.2352]`. `G05 TB all_12` `n_r4_s7b_admit / n_proxy_calls`: `s1_0` & `s1b_a2a_a3` `100/1397 (0.071582)`; `s1b_a1b_a2a_a3`, `s1b_a1b_a2a`, & `s1b_a1b_a2b_a3` `98/1394 (0.070301)`. `fr100_minus_m50` / `ora_minus_m50`: `s1_0` `0.1498 / 0.1774` -> `s1b_a1b_a2a_a3` `0.1425 / 0.1722`. `sounding_class` recall (`s1_0 -> s1b_a1b_a2a_a3`): `faithful_0` `279/1437 (0.1942) -> 281/1437 (0.1955)`; `octave_doubled_0_m12` `31/132 (0.2348)`, `octave_doubled_0_p12` `0/38 (0.0000)`, `transposed_m12` `21/213 (0.0986)`, `transposed_p12` `15/91 (0.1648)` all unchanged.)*

---

## 3. Key `G05 TB` Slices, `2×2` (`attack × release`), & Per-Mix Breakdown

### 3.1 Key Slices (`M50_snd`)

| Slice | `n` | `s1_0` | **`s1b_a1b_a2a_a3`** | `s1b_a1b_a2a` | `s1b_a2a_a3` | `s1b_a1b_a2b_a3` | *`s1_a1b_a3` (ref)* |
|---|---:|---:|---:|---:|---:|---:|---:|
| `crisp_atk_F` | `6` | `0.1458` | **`0.1528`** | `0.1515` | `0.1519` | `0.1459` | *`0.1480`* |
| `crisp_atk_T` | `6` | `0.2828` | `0.2863` | `0.2853` | `0.2838` | **`0.2877`** | *`0.2866`* |
| `short_med_rel_F` | `6` | `0.2348` | **`0.2399`** | `0.2386` | `0.2376` | `0.2380` | *`0.2389`* |
| `short_med_rel_T` | `6` | `0.1939` | **`0.1992`** | `0.1982` | `0.1981` | `0.1956` | *`0.1957`* |
| `crisp_rel80_T` | `3` | `0.2797` | `0.2794` | `0.2786` | `0.2778` | **`0.2842`** | *`0.2822`* |
| `crisp_rel80_F` | `9` | `0.1925` | **`0.1996`** | `0.1984` | `0.1979` | `0.1943` | *`0.1957`* |
| `atk_C_rel_S` | `3` | `0.2797` | `0.2794` | `0.2786` | `0.2778` | **`0.2842`** | *`0.2822`* |
| `atk_C_rel_L` | `3` | `0.2860` | **`0.2932`** | `0.2920` | `0.2898` | `0.2911` | *`0.2911`* |
| `atk_Sl_rel_S` | `3` | `0.1080` | **`0.1189`** | `0.1178` | `0.1184` | `0.1069` | *`0.1093`* |
| `atk_Sl_rel_L` | `3` | `0.1835` | **`0.1867`** | `0.1853` | `0.1854` | `0.1849` | *`0.1867`* |
| `native_s0` | `6` | `0.2460` | **`0.2549`** | `0.2532` | `0.2536` | `0.2491` | *`0.2491`* |
| `varispeed_s_ne0` | `6` | `0.1826` | `0.1842` | `0.1837` | `0.1821` | **`0.1845`** | *`0.1856`* |
| `vs_neg` | `3` | `0.0975` | `0.0989` | `0.0980` | `0.0984` | **`0.1015`** | *`0.0989`* |
| `vs_pos` | `3` | `0.2677` | **`0.2695`** | `0.2693` | `0.2658` | `0.2675` | *`0.2723`* |
| `faithful_mixes` | `7` | `0.2530` | **`0.2610`** | `0.2596` | `0.2585` | `0.2561` | *`0.2571`* |
| `2trk` | `4` | `0.1777` | **`0.1888`** | `0.1880` | `0.1858` | `0.1838` | *`0.1816`* |
| `3trk` | `4` | `0.2782` | **`0.2811`** | `0.2794` | `0.2798` | `0.2798` | *`0.2816`* |
| `4trk` | `4` | `0.1870` | **`0.1888`** | `0.1878` | `0.1879` | `0.1867` | *`0.1888`* |
| `arch_1345` (`no_sfz`) | `8` | `0.2264` | `0.2287` | `0.2274` | `0.2276` | **`0.2299`** | *`0.2289`* |
| `arch_26` | `4` | `0.1901` | **`0.2013`** | `0.2004` | `0.1984` | `0.1906` | *`0.1941`* |
| `tight_pan` | `2` | `0.2147` | **`0.2196`** | `0.2178` | `0.2195` | `0.2128` | *`0.2164`* |

### 3.2 Per-Mix `M50_snd (TP/Pred)` & `TF1_snd (idsw, k_hat)`

| Mix | `GT` | `k_gt` | `s1_0` | **`s1b_a1b_a2a_a3`** | `s1b_a1b_a2a` | `s1b_a2a_a3` | `s1b_a1b_a2b_a3` | *`s1_a1b_a3` (ref)* |
|---|---:|---:|---|---|---|---|---|---|
| `g5d_01` | `135` | `2` | `0.3792 (51/134)` | `0.3835 (51/131)` | `0.3820 (51/132)` | `0.3806 (51/133)` | `0.3835 (51/131)` | *`0.3835 (51/131)`* |
| `g5d_02` | `80` | `2` | `0.0139 (1/64)` | **`0.0429 (3/60)`** | `0.0417 (3/64)` | **`0.0429 (3/60)`** | `0.0143 (1/60)` | *`0.0143 (1/60)`* |
| `g5d_03` | `113` | `3` | `0.3216 (32/86)` | `0.3299 (32/81)` | `0.3265 (32/83)` | `0.3265 (32/83)` | `0.3299 (32/81)` | *`0.3299 (32/81)`* |
| `g5d_04` | `206` | `3` | `0.2875 (46/114)` | `0.2947 (47/113)` | `0.2928 (47/115)` | **`0.2956 (47/112)`** | `0.2884 (46/113)` | *`0.2884 (46/113)`* |
| `g5d_05` | `258` | `4` | `0.1684 (32/122)` | `0.1693 (32/120)` | `0.1689 (32/121)` | `0.1689 (32/121)` | `0.1693 (32/120)` | *`0.1693 (32/120)`* |
| `g5d_06` | `218` | `4` | `0.3055 (53/129)` | `0.3090 (53/125)` | `0.3072 (53/127)` | `0.3072 (53/127)` | `0.3090 (53/125)` | *`0.3090 (53/125)`* |
| `g5d_07` | `78` | `2` | `0.0529 (6/149)` | `0.0529 (6/149)` | `0.0526 (6/150)` | `0.0531 (6/148)` | **`0.0617 (7/149)`** | *`0.0529 (6/149)`* |
| `g5d_08` | `80` | `2` | `0.2649 (20/71)` | `0.2759 (20/65)` | `0.2759 (20/65)` | `0.2667 (20/70)` | `0.2759 (20/65)` | *`0.2759 (20/65)`* |
| `g5d_09` | `155` | `3` | `0.3621 (44/88)` | `0.3554 (43/87)` | `0.3554 (43/87)` | `0.3539 (43/88)` | **`0.3636 (44/87)`** | *`0.3636 (44/87)`* |
| `g5d_10` | `177` | `3` | `0.1418 (20/105)` | `0.1444 (20/100)` | `0.1429 (20/103)` | `0.1434 (20/102)` | `0.1372 (19/100)` | *`0.1444 (20/100)`* |
| `g5d_11` | `198` | `4` | `0.0979 (16/129)` | `0.0994 (16/124)` | `0.0985 (16/127)` | `0.0988 (16/126)` | **`0.1056 (17/124)`** | *`0.0994 (16/124)`* |
| `g5d_12` | `213` | `4` | `0.1761 (25/71)` | `0.1773 (25/69)` | `0.1767 (25/70)` | `0.1767 (25/70)` | `0.1631 (23/69)` | *`0.1773 (25/69)`* |

*(Per-mix `TF1_snd (idsw, k_hat)` for `s1_0 -> s1b_a1b_a2a_a3` [and `s1_a1b_a3` where different]: `g5d_01` `0.3346(14,2) -> 0.3383(14,2)`, `g5d_02` `0.0139(1,2) -> 0.0571(0,2)` [`a1b_a3: 0.0286(0,2)`], `g5d_03` `0.3116(1,3) -> 0.3196(1,3)`, `g5d_04` `0.1875(9,2) -> 0.1567(15,2)` [`a1b_a3: 0.1818(11,2)`], `g5d_05` `0.1316(4,2) -> 0.1323(4,2)`, `g5d_06` `0.1499(14,2) -> 0.1516(14,2)`, `g5d_07` `0.0705(1,2) -> 0.0705(1,2)`, `g5d_08` `0.2252(2,2) -> 0.2207(4,2)`, `g5d_09` `0.3128(9,2) -> 0.3058(9,2)` [`a1b_a3: 0.3140(9,2)`], `g5d_10` `0.0780(6,3) -> 0.0866(0,2)` [`s1b_a1b_a2a: k=1`], `g5d_11` `0.0856(3,3) -> 0.0870(3,3)`, `g5d_12` `0.1338(6,2) -> 0.1489(4,2)`. `g5d_02` `M100 / lag250_p50`: `s1_0` `0.0972 / 119.85 ms` -> `s1b_a1b_a2a_a3` `0.1429 / 104.15 ms`.)*

---

## 4. Paired Statistical Suite (`n = 12`, `G05 TB dev`, `eval_g05_dev._paired_stats_g05`)

*(Note: `mean_diff_4dp` is `round(mean(a_4dp - b_4dp), 4)`, which can differ by `0.0001` from subtracting stored 4-dp slice means — e.g., `s1b_a1b_a2a_a3` vs `s1_0` `M50_snd` stored `0.2196 - 0.2143 = +0.0053` vs raw `+0.005233 -> +0.0052`, `Fr100` `-0.0021` vs `-0.0020`; vs `s1_a1b_a3` `M50_snd` `+0.0023` vs raw `+0.002225 -> +0.0022`; `s1b_a2a_a3` `M50_snd` `+0.0036` vs raw `+0.003542 -> +0.0035`; `s1b_a1b_a2b_a3` `M100` `+0.0044` vs `+0.0045`. Rows 1–17 are verbatim from `g05_s1b_results.json["paired_stats"]`; rows 18–26 are extra cross-arm contrasts computed from stored per-item `4`-dp arrays reusing `eval_g05_dev._paired_stats_g05` without editing `eval_g05_s1.py` per `[A-N3]/[P-N6]/[Mu-N6]/[M-N12]`.)*

| Contrast | Metric | `mean_diff_4dp` | `W/T/L` | Sign `p1` | Paired `t` (`d_z`) | `t` `p1` | Analytic `t` 95% CI | Wilcoxon `p1` | Boot 95% CI |
|---|---|---:|---:|---:|---:|---:|---|---:|---|
| `s1b_a1b_a2a_a3` vs `s1_0` | `m50_snd` | `+0.0052` | `10/1/1` | `0.00586` | `+2.073 (+0.599)` | `0.03121` | `[-0.0003, +0.0108]` | `0.00928` | `[+0.0011, +0.0106]` |
| `s1b_a1b_a2a_a3` vs `s1_0` | `m100_snd` | `+0.0078` | `11/1/0` | `0.00049` | `+2.152 (+0.621)` | `0.02724` | `[-0.0002, +0.0158]` | `0.00049` | `[+0.0027, +0.0156]` |
| `s1b_a1b_a2a_a3` vs `s1_0` | `off50_snd` | `+0.0040` | `9/2/1` | `0.01074` | `+1.465 (+0.423)` | `0.08549` | `[-0.0020, +0.0100]` | `0.01809` *(approx)* | `[-0.0004, +0.0096]` |
| `s1b_a1b_a2a_a3` vs `s1_0` | `fr100_snd` | `-0.0020` | `4/4/4` | `0.63672` | `-1.188 (-0.343)` | `0.86999` | `[-0.0058, +0.0017]` | `0.80859` | `[-0.0057, +0.0008]` |
| `s1b_a1b_a2a_a3` vs `s1_0` | `track_f1_snd` | `+0.0033` | `8/1/3` | `0.11328` | `+0.686 (+0.198)` | `0.25355` | `[-0.0074, +0.0141]` | `0.16016` | `[-0.0056, +0.0130]` |
| `s1b_a1b_a2a` vs `s1_0` | `m50_snd` | `+0.0041` | `10/0/2` | `0.01929` | `+1.667 (+0.481)` | `0.06180` | `[-0.0013, +0.0095]` | `0.01400` *(approx)* | `[+0.0002, +0.0093]` |
| `s1b_a1b_a2a` vs `s1_0` | `m100_snd` | `+0.0062` | `11/0/1` | `0.00317` | `+1.834 (+0.529)` | `0.04689` | `[-0.0012, +0.0137]` | `0.00267` *(approx)* | `[+0.0015, +0.0136]` |
| `s1b_a1b_a2a` vs `s1_0` | `off50_snd` | `+0.0020` | `8/2/2` | `0.05469` | `+1.094 (+0.316)` | `0.14872` | `[-0.0020, +0.0059]` | `0.03676` *(approx)* | `[-0.0011, +0.0056]` |
| `s1b_a1b_a2a` vs `s1_0` | `track_f1_snd` | `+0.0006` | `8/0/4` | `0.19385` | `+0.183 (+0.053)` | `0.42896` | `[-0.0070, +0.0082]` | `0.20497` *(approx)* | `[-0.0060, +0.0073]` |
| `s1b_a2a_a3` vs `s1_0` | `m50_snd` | `+0.0035` | `11/0/1` | `0.00317` | `+1.388 (+0.401)` | `0.09631` | `[-0.0021, +0.0092]` | `0.01343` | `[-0.0004, +0.0090]` |
| `s1b_a2a_a3` vs `s1_0` | `m100_snd` | `+0.0059` | `11/1/0` | `0.00049` | `+1.591 (+0.459)` | `0.06992` | `[-0.0022, +0.0140]` | `0.00049` | `[+0.0013, +0.0137]` |
| `s1b_a2a_a3` vs `s1_0` | `off50_snd` | `+0.0025` | `9/2/1` | `0.01074` | `+0.982 (+0.283)` | `0.17356` | `[-0.0031, +0.0082]` | `0.02950` *(approx)* | `[-0.0012, +0.0079]` |
| `s1b_a2a_a3` vs `s1_0` | `track_f1_snd` | `+0.0025` | `10/0/2` | `0.01929` | `+0.517 (+0.149)` | `0.30757` | `[-0.0081, +0.0130]` | `0.06790` *(approx)* | `[-0.0061, +0.0121]` |
| `s1b_a1b_a2b_a3` vs `s1_0` | `m50_snd` | `+0.0025` | `10/0/2` | `0.01929` | `+1.301 (+0.375)` | `0.11000` | `[-0.0017, +0.0067]` | `0.05826` *(approx)* | `[-0.0013, +0.0058]` |
| `s1b_a1b_a2b_a3` vs `s1_0` | `m100_snd` | `+0.0045` | `10/1/1` | `0.00586` | `+2.491 (+0.719)` | `0.01500` | `[+0.0005, +0.0084]` | `0.00928` | `[+0.0014, +0.0081]` |
| `s1b_a1b_a2b_a3` vs `s1_0` | `off50_snd` | `+0.0042` | `11/1/0` | `0.00049` | `+2.552 (+0.737)` | `0.01345` | `[+0.0006, +0.0078]` | `0.00164` *(approx)* | `[+0.0014, +0.0075]` |
| `s1b_a1b_a2b_a3` vs `s1_0` | `track_f1_snd` | `+0.0033` | `10/0/2` | `0.01929` | `+1.958 (+0.565)` | `0.03805` | `[-0.0004, +0.0070]` | `0.03198` | `[+0.0003, +0.0066]` |
| `s1b_a1b_a2a_a3` vs `s1_a1b_a3` *(x-run)* | `m50_snd` | `+0.0022` | `2/9/1` | `0.50000` | `+0.869 (+0.251)` | `0.20172` | `[-0.0034, +0.0079]` | `0.37500` | `[-0.0014, +0.0077]` |
| `s1b_a1b_a2a_a3` vs `s1_a1b_a3` *(x-run)* | `m100_snd` | `+0.0041` | `2/10/0` | `0.25000` | `+1.150 (+0.332)` | `0.13730` | `[-0.0037, +0.0119]` | `0.25000` | `[+0.0000, +0.0118]` |
| `s1b_a1b_a2a_a3` vs `s1_a1b_a3` *(x-run)* | `track_f1_snd` | `-0.0004` | `1/9/2` | `0.87500` | `-0.118 (-0.034)` | `0.54604` | `[-0.0078, +0.0070]` | `0.62500` | `[-0.0067, +0.0064]` |
| `s1b_a1b_a2a_a3` vs `s1b_a1b_a2b_a3` *(extra)* | `m50_snd` | `+0.0028` | `4/5/3` | `0.50000` | `+0.914 (+0.264)` | `0.19023` | `[-0.0039, +0.0094]` | `0.28906` | `[-0.0023, +0.0089]` |
| `s1b_a1b_a2a_a3` vs `s1b_a1b_a2b_a3` *(extra)* | `m100_snd` | `+0.0033` | `3/8/1` | `0.31250` | `+0.836 (+0.241)` | `0.21036` | `[-0.0054, +0.0120]` | `0.31250` | `[-0.0028, +0.0118]` |
| `s1b_a1b_a2a_a3` vs `s1_all` *(x-run)* | `m50_snd` | `+0.0010` | `7/2/3` | `0.17188` | `+0.543 (+0.157)` | `0.29908` | `[-0.0031, +0.0051]` | `0.22215` *(approx)* | `[-0.0024, +0.0045]` |
| `s1b_a1b_a2a_a3` vs `s1_all` *(x-run)* | `track_f1_snd` | `+0.0086` | `6/2/4` | `0.37695` | `+1.063 (+0.307)` | `0.15532` | `[-0.0092, +0.0263]` | `0.28741` *(approx)* | `[-0.0032, +0.0256]` |
| `s1b_a1b_a2a_a3` vs `s1b_a1b_a2a` *(extra)* | `m50_snd` | `+0.0011` | `10/2/0` | `0.00098` | `+3.973 (+1.147)` | `0.00109` | `[+0.0005, +0.0017]` | `0.00252` *(approx)* | `[+0.0006, +0.0017]` |
| `s1b_a1b_a2a_a3` vs `s1b_a2a_a3` *(extra)* | `m50_snd` | `+0.0017` | `9/1/2` | `0.03272` | `+2.194 (+0.633)` | `0.02532` | `[-0.0000, +0.0034]` | `0.00816` *(approx)* | `[+0.0005, +0.0034]` |

*(Remaining built-in `off100_snd` vs `s1_0`: `s1b_a1b_a2a_a3` `+0.0038 (9/1/2, tp1=0.11393)`, `s1b_a1b_a2a` `+0.0011 (8/1/3)`, `s1b_a2a_a3` `+0.0038 (10/2/0)`, `s1b_a1b_a2b_a3` `+0.0026 (9/1/2)`. Remaining `fr100_snd` vs `s1_0`: `s1b_a1b_a2a` `-0.0022 (4/4/4)`, `s1b_a2a_a3` `+0.0005 (4/5/3)`, `s1b_a1b_a2b_a3` `-0.0020 (5/1/6)`.)*

---

## 5. `G05 Tier A` (`65` Excerpts), Hard Safety Gates (`22/22`), & `42`-Mix Cross-Suite Shield

### 5.1 `G05 Tier A`, `M8_01..09` & Key Controls

| Arm | `TA9` | `TA8` | `M1` | `M4` | `M6` | `M7` | `M8` | `M4_03` `(p, gS/X)` | `M7_05` `(p)` | `M7_06` `(tp)` | `M8_01` `(p, l90)` | `M8_02` `(p, l90)` | `M8_03` `(p)` | `M8_04` `(p)` | `Rest` | `Sweep` | `Gates` |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|---:|---:|---|---|---|---:|---|
| `s1_0_b3_parity` | `0.8300` | `0.8315` | `0.6606` | `0.7069` | `0.8871` | `0.8410` | `0.8177` | `0.5000 (8, 0/4)` | `0.4000 (6)` | `1.0000 (6)` | `0.7778 (10, 48.0)` | `0.8750 (8, 56.0)` | `0.8696 (13)` | `0.9231 (14)` | `0/35, 0/51` | `7/468 (4)` | `22/22` |
| **`s1b_a1b_a2a_a3`** | **`0.8443`** | **`0.8422`** | **`0.6691`** | **`0.7694`** | **`0.8931`** | **`0.8498`** | **`0.8610`** | **`0.7500 (4, 0/0)`** | **`0.4444 (5)`** | **`1.0000 (6)`** | `0.8750 (8, 48.0)` | **`1.0000 (8, 50.0)`** | **`1.0000 (10)`** | **`0.9600 (13)`** | `0/35, 0/51` | `7/468 (4)` | **`22/22`** |
| `s1b_a1b_a2a` | `0.8354` | `0.8335` | `0.6691` | `0.7069` | `0.8931` | `0.8426` | `0.8502` | `0.5000 (8, 0/4)` | `0.4000 (6)` | `1.0000 (6)` | `0.7778 (10, 48.0)` | `1.0000 (8, 50.0)` | `1.0000 (10)` | `0.9600 (13)` | `0/35, 0/51` | `7/468 (4)` | `22/22` |
| `s1b_a2a_a3` | `0.8404` | `0.8402` | `0.6606` | `0.7694` | `0.8871` | `0.8480` | `0.8424` | `0.7500 (4, 0/0)` | `0.4444 (5)` | `1.0000 (6)` | `0.8750 (8, 48.0)` | `1.0000 (8, 50.0)` | `0.8696 (13)` | `0.9231 (14)` | `0/35, 0/51` | `7/468 (4)` | `22/22` |
| `s1b_a1b_a2b_a3` | `0.8374` | `0.8344` | `0.6691` | `0.7069` | `0.8931` | `0.8498` | `0.8610` | `0.5000 (4, 0/0)` | `0.4444 (5)` | `1.0000 (6)` | **`1.0000 (8, 19.68)`** | `0.8750 (8, 56.0)` | `1.0000 (10)` | `0.9600 (13)` | `0/35, 0/51` | `7/468 (4)` | `22/22` |

*(Invariant tiers across all `5/5` arms: `M2 = 0.9259`, `M3 = 0.8624`, `M4_DIAG = 0.5416`, `M5 = 1.0000`, `R0 = 0.7682`. Invariant controls across all `5/5` arms: `M5_01/02/03/04 = 1.0000`, `M3_05 = 1.0000 (k=1, p=6)`, `M6_07/08/M7_08 = 1.0000 (oct=0, other=0)`, `M7_06 = 1.0000 (tp=6/6, non_merge_ge5_tp=True, p=6, m7_06_tp_eq_6_target=True)`, `M7_09 = 1.0000`, `M7_10 = 0.8889`, `M8_05 = 0.7500 (p=4, g=0/0)`, `M8_06 = 0.3636 (o=3, t=3, d=0)`, `M8_07 = 1.0000 (tr=1, cl=1)`, `M8_08 = 0.8000 (tr=2, cl=1)`, `R0_06 = 0.6667 (tr=3, cl=1; max_trem_ev=3, max_clack_ev=1)`, `M8_09 = 1.0000 (upper_oct_rec=1.0, k=1)`. `reverb_sweep`: identical `4` failing items [`SW_m206_st07_w05: 4`, `SW_r001_st01_w05: 1`, `SW_r001_st05_w05: 1`, `SW_r001_st11_w05: 1`, all at `-5.0 dB`] across all `5/5` arms. All `10/10` changed `G05 TA` rows on `s1b_a1b_a2a_a3` improved `m50` [`0` regressions across all `65` excerpts]: `M1_02 0.6000->0.6316`, `M1_08 0.3636->0.4000`, `M4_03 0.5000->0.7500`, `M6_04 0.6667->0.7143`, `M7_05 0.4000->0.4444`, `M7_12 0.7027->0.7647`, `M8_01 0.7778->0.8750`, `M8_02 0.8750->1.0000`, `M8_03 0.8696->1.0000`, `M8_04 0.9231->0.9600`. On `M8_03`, `k_hat` improved `3/2 -> 2/2` [`TF1 0.6957 -> 0.9000`]; on `M6_04`, `A1b` unified `(45, 1.3886, 1.83)` [`p=7->6`], collapsing `D15` `k_hat` `2/2 -> 1/2` [`TF1 0.6667 -> 0.4286`].)*

### 5.2 `42`-Mix Cross-Suite `dev` Shield (`G05..G01`)

| Arm | `G05 (12)` | `G04 (8)` | `G03 (12)` | `G02 (6)` | `G01 (4)` | `macro5` | `w42` | `G04_TA8` | `G03_TA7` | Shield `TF1` `(G04/G03/G02/G01)` | Shield Rest `(raw, ded)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `s1_0_b3_parity` | `0.2143` | `0.2754` | `0.3085` | `0.4682` | `0.4335` | `0.339980` | `0.310000` | `0.8125` | `0.7917` | `0.2447 / 0.2613 / 0.3232 / 0.2906` | `0, 0` all `4` |
| **`s1b_a1b_a2a_a3`** | **`0.2196`** | **`0.2805`** | `0.3155` | **`0.4772`** | **`0.4406`** | **`0.346680`** | **`0.316448`** | **`0.8181`** | `0.7991` | `0.2477 / 0.2697 / 0.3261 / 0.3093` | `0, 0` all `4` |
| `s1b_a1b_a2a` | `0.2184` | `0.2791` | `0.3148` | `0.4755` | `0.4401` | `0.345580` | `0.315348` | `0.8175` | `0.7941` | `0.2460 / 0.2700 / 0.3262 / 0.3083` | `0, 0` all `4` |
| `s1b_a2a_a3` | `0.2179` | `0.2793` | `0.3124` | `0.4732` | `0.4339` | `0.343340` | `0.313638` | `0.8130` | `0.7966` | `0.2491 / 0.2670 / 0.3264 / 0.2928` | `0, 0` all `4` |
| `s1b_a1b_a2b_a3` | `0.2168` | `0.2801` | **`0.3161`** | `0.4745` | **`0.4406`** | `0.345620` | `0.315357` | `0.8162` | **`0.8051`** | `0.2489 / 0.2679 / 0.3244 / 0.3117` | `0, 0` all `4` |
| *`s1_a1b_a3` (ref)* | *`0.2173`* | *`0.2781`* | *`0.3121`* | *`0.4738`* | *`0.4406`* | *`0.344380`* | *`0.313876`* | *`0.8181`* | *`0.7991`* | *`0.2469 / 0.2643 / 0.3227 / 0.3093`* | *`0, 0` all `4`* |
| *`s1_all` (ref)* | *`0.2185`* | *`0.2808`* | *`0.3178`* | *`0.4762`* | *`0.4403`* | *`0.346720`* | *`0.316676`* | *`0.8181`* | *`0.7991`* | *`0.2473 / 0.2683 / 0.3252 / 0.3119`* | *`0, 0` all `4`* |

*(Deltas vs `B3` for `s1b_a1b_a2a_a3`: `G05 +0.0053`, `G04 +0.0051`, `G03 +0.0070`, `G02 +0.0090`, `G01 +0.0071`, `macro5 +0.006700`, `w42 +0.006448`, `TF1` positive on **all `5/5`** suites [`+0.0033 / +0.0030 / +0.0084 / +0.0029 / +0.0187`]. `G01_TA A5 sync_ctrl_fp = 0/4` on all `5/5` arms; `G03_TB faithful` `0.3426 -> 0.3465`; `G02_TB raw` `0.3449 -> 0.3495`. Shield dedicated/mixed rest traps: `G01 0/36`, `G02 0/28 & 0/26`, `G03 0/28 & 0/26`, `G04 0/35 & 0/58` on all `5/5` arms.)*

---

## 6. Mechanistic Diagnostics, Additivity & Event-Level Findings

- **Near-Exact Additivity Across All `42` Mixes (`S1a` 3-single-factor forecast vs `s1b_a1b_a2a_a3` observed):**
  - `G05`: `0.2198` forecast vs `0.2196` observed (`-0.0002`); `G04`: `0.2806` vs `0.2805` (`-0.0001`); `G03`: `0.3153` vs `0.3155` (`+0.0002`); `G02`: `0.4771` vs `0.4772` (`+0.0001`); `G01`: `0.4405` vs `0.4406` (`+0.0001`); `macro5`: `0.346660` vs `0.346680` (`+0.000020`); `w42`: `0.316443` vs `0.316448` (`+0.000005`). `{A1b, A2a, A3}` compose almost orthogonally with zero cross-suite destructive interference, and **`s1b_a1b_a2a_a3` beats both leave-one-out ablations (`s1b_a1b_a2a` `10/2/0`, `s1b_a2a_a3` `9/1/2`) and `s1_a1b_a3` (`+0.0023` stored)**.
- **Every `s1_diag` Counter & Coupling (`s1b_a1b_a2a_a3`, `causality = frame-local-f3kron+env-bt`):**
  - `G05` (`149` items): `a1b_post = 16`, `a1b_rs = 16`, `a2a_bt = 28` (`26 low, 2 mid/short`, vs `30` [`27/3`] in `s1b_a2a_a3` because `A1b` vetoed `2` tail retriggers first), `a3_vib_merges = 31` (vs `33` in `s1b_a2a_a3`), `r4_s7b_admit = 120` (`98` on `G05 TB all_12`), `s50_snaps = 910`.
  - All `365` items: `a1b_post = 64`, `a1b_rs = 86`, `a2a_bt = 82` (`74 low, 8 mid/short`, vs `83` [`75/8`] in `s1b_a2a_a3`), `a3_vib_merges = 84` (`+1` vs `83` in `s1_a1b_a3` from `A2a` backtracking pulling a shield onset inside `5–140 ms`; `87` in `s1b_a2a_a3`), `r4_s7b_admit = 492`, `s50_snaps = 3531`.
  - `s1b_a1b_a2b_a3` comparator (`A2b`): `a2b_flp = 126`, `a2b_rej_rt = 114` (`G05`); `343` vs `470` (`57.8%` rejected, all `365`); `a3_vib_merges = 31 / 83`; `s50_snaps = 913 / 3543`.
  - `A1b` chains (`s1b_a1b_a2a_a3`): `max_cnt = 2/4` (`G05`/all), `max_span = 0.74/1.10 s`, `n_ge2 = 10`, **`n_gt1p5 = 0`**; top-5: `G01_TB::gt_01` `(4, 1.10 s)`, `G01_TB::gt_02` `(3, 0.80 s)`, `G01_TB::gt_06` `(2, 0.74 s)`, `G05_TB::g5d_03` `(2, 0.74 s)`, `G05_TA::M8_03` `(2, 0.72 s)` (identical to `S1a`).
  - `A3` spatial quantiles (`ild_diff` = dimensionless normalized `(PL-PR)/(PL+PR)` contrast in `[0, 2]`): `G05` (`n = 31`): `n_cd_ge_03 = 0`, `n_ild_ge_05 = 1`, `max ild_diff = 0.506875`, `max pol_cd = 0.151625`, `gap_ms p50 = 77.32 ms`; all `365` (`n = 84`): **`n_cd_ge_03 = 0`**, `n_ild_ge_05 = 9`, `max ild_diff = 1.092708`, `max pol_cd = 0.252145`, `gap_ms p50 = 80.0 ms`; top-5: `G03_TB::g3d_02` (`1.092708, 10.0 ms`), `G01_TB::gt_06` (`0.804408, 80.0 ms`), `G04_TA::M6_04` (`0.800453, 10.0 ms` — shrunk from `80.0 ms` in `s1_a1b_a3` via `A2a`!), `G04_TB::g4d_07` (`0.694068, 80.0 ms`), `G01_TA::A6b_04_indep_octave_cross` (`0.648281, 60.0 ms`).
- **Why `idsw/tp60` is `0.1865` (`69/370`) vs `s1_a1b_a3` `0.1766` (`65/368`):**
  - `100%` (`+4/4`) of the `idsw` increase occurs on a **single mix (`g5d_04`: `11 -> 15`)**; all other `11/12` mixes have identical `idsw` (`tp60` rose `368 -> 370`: `g5d_02 +2`, `g5d_04 +1`, `g5d_09 -1`). On `g5d_04`, `A2a` changed only `2` note onsets (`p=48` `10.65 -> 10.57 s`, `p=53` `7.17 -> 7.11 s`), triggering `8` pure `track_1 <-> track_2` `0.0 ms` label flips in `D15` (`TF1 0.1818 -> 0.1567`; same `idsw = 15` as standalone `s1_a2a_h1_backtrack` in `S1a`). Overall `idsw/tp60` still improves over `B3` (`0.1902 -> 0.1865`, `-0.0037`).
- **`M4_03` Pitch-Split Confirmation (`#633 [Mu-N1]`):**
  - Exactly as predicted pre-run, `A2b` in `s1b_a1b_a2b_a3` over-pulled **`p=64`** (`0.33 -> 0.21 s`, `-90 ms` early vs GT `0.30 s`, `-1 TP`), while `A3` merged **`p=71`**'s `5` segments into `(71, 0.4436, 1.85)`. Thus `A3` did **not** repair `p=64`'s onset error; removing `p=71`'s `4` split FPs left `M4_03` at `2 TP / 4 pred = 0.5000` (vs `s1b_a1b_a2a_a3` `3 TP / 4 pred = 0.7500`). Meanwhile `s1b_a1b_a2b_a3` did achieve `M8_01 = 1.0000` (`8/8`, `l90 = 19.68 ms`, shifting `p=68` `1.21 -> 1.1384 s`, `p=65` `0.43 -> 0.4222 s`, `p=66` `2.51 -> 2.4986 s`), while `s1b_a1b_a2a_a3` achieved `M8_02 = 1.0000` (`8/8`, `l90 = 50.0 ms`, shifting `p=61` `1.31 -> 1.27 s`) and beat `s1b_a1b_a2b_a3` on `G05 TB` by `+0.0028` (`0.2196` vs `0.2168`) and on `crisp_atk_F` by `+0.0069` (`0.1528` vs `0.1459`).
- **Remaining Slow-Attack Gap & `G05-S2/S3` Scope:** `s1b_a1b_a2a_a3` lifts `crisp_atk_F` by `+0.0070` (`0.1458 -> 0.1528`, `5.1%` of `B3`'s `0.1370` `cT - cF` gap) and `crisp_atk_T` by `+0.0035` (`0.2828 -> 0.2863`), narrowing `cT - cF` from `0.1370` to `0.1335`. `M8_06` (`o=3, t=3, d=0`), `M8_09` (`u=1.0, k=1`), and `Off50` (`0.0503` vs `0.0463`, `+0.0040`) remain cleanly orthogonal for upstream `G05-S2` (`b2_am_cd`, gated `B1` `async_nov` `am_cd`, `Off50` release-slope offset, `D1`/`D2`) and `G05-S3` (`F1` track continuity, beyond-`ℂ^2`).

---

## 7. `Rule 2` Selection & `G05-S1` Closure Summary (for Entry 076 Adjudication)

Checking `s1b_a1b_a2a_a3` against `G05_S1B_ADDENDUM.md §3` Rule 2 (`0` code edits, final `1/1` capped follow-up, **ZERO `S1c` loop**):

| Rule 2 Criterion | Threshold | Observed (`s1b_a1b_a2a_a3`) | Status |
|---|---|---|---|
| Hard safety gates | `22/22` (`0` failed, `0/35, 0/51` rest, `sw <= 7/468`, `0` new shield ded rest) | `22/22` (`failed=[]`, `0/35, 0/51`, `sw=7/468`, `M7_06=6/6`, `0/0/0/0`) | `MEETS` |
| `G05 TB all_12 M50_snd` vs `s1_a1b_a3` (`0.2173`) | `>= +0.0010` (`>= 0.2183`) | `0.2196` (`+0.0023` stored; `+0.0053` vs `B3`; `10/1/1` vs `B3`) | `MEETS` |
| `G05 TB all_12 TF1_snd` | `>= 0.1710` | `0.1729` (`+0.0033` vs `B3`; `-0.0004` vs `s1_a1b_a3`) | `MEETS` |
| `G05 TA9` | `>= 0.8428` | `0.8443` (`+0.0143` vs `B3`; `+0.0015` vs `s1_a1b_a3`) | `MEETS` |
| Every shield `TB` suite vs `s1_a1b_a3` | `>= -0.0010` on `G01..G04` | `G04 +0.0024`, `G03 +0.0034`, `G02 +0.0034`, `G01 +0.0000` | `MEETS` |

- **Proposed `G05-S1` Closing Action (for Entry 076):** Close `G05-S1` cleanly (**ZERO `S1c` loop**), freeze `studies/G05_S1_envelope_tracker/g05_s1_observer.py` (`76ef8250...`) as the **`11th` zero-byte-edit frozen observer module**, select **`s1b_a1b_a2a_a3`** (`use_a1a_innov=False, use_a1b_tail_veto=True, use_a2a_h1_bt=True, use_a2b_fe10_flp=False, use_a3_vib_bridge=True`) as the `G05-S1` `dev` chassis carried into **`G05-S2`** (NOT yet promoted over frozen branch champion `B3` — promotion remains strictly contingent on one-shot `F-009` `G05 blind_v5` after `G05-S3`), and authorize drafting `G05_S2_PROTOCOL.md` (with `G05-S2` allowed to toggle `G04S3Config` flags `use_b2_am_cd`, `use_d1_res_fm`, `use_d2_s8` via its own sextuple caller guard without editing `g05_s1_observer.py`).

---

## 8. Provisional Pre-Registered Prediction Grading (`6/6`, Entry 063 Rubric — `E6` Isolated)

*(Strict-falsifier rubric per Entry 063 `#480`: any triggered explicit falsifier -> `FALSIFIED`; all clauses of Predicted hit with no falsifier -> `HIT`; strictly between Predicted and Falsifier -> `PARTIAL`. Stored `4`-dp scalars unless integer. Subject to independent Director verification at Entry 076.)*

| ID | Target / Arm | Observed (`g05_s1b_results.json`) | Falsifier Triggered? | Provisional Grade |
|---|---|---|---|---|
| `S1B-P1` | `s1_0_b3_parity` (`G05`) | `ok = True`, `77/77` events identical vs Phase 0b `B3` (and `0/77` diffs vs `S1a`), `max_abs_dt = 0.0`, `max_metric_diff = 0.0`, `sweep = 7/468` identical | No | **`HIT`** |
| `S1B-P2` | `s1b_a1b_a2a_a3` `G05 TB` `M50_snd` | `M50_snd = 0.2196` (`>= 0.2185`, `+0.0053` vs `B3`, beats `s1_all 0.2185` and `s1_a1b_a3 0.2173`), `all_11 = 0.2234` (`>= 0.2225`), `22/22` safe | No | **`HIT`** |
| `S1B-P3` | `s1b_a1b_a2a_a3` `TF1_snd` & `idsw/60` | `TF1_snd = 0.1729` (`>= 0.1720`); `idsw_per_tp60_snd = 0.1865` (`69/370`, beats `B3 0.1902`, `+0.0015` above `<= 0.1850` solely from `g5d_04` `11 -> 15`) | No (`>= 0.1680` & `< 0.1950`) | **`PARTIAL`** |
| `S1B-P4` | `s1b_a1b_a2a_a3` `TA9` & `M8` | `TA9 = 0.8443` (`>= 0.8443`, `mean9 = 0.844322`), `M8_02 = 1.0000`, `M8_03 = 1.0000`, `M8_04 = 0.9600`, `M4_03 = 0.7500`, `M7_06 = 6/6` | No | **`HIT`** |
| `S1B-P5` | `s1b_a1b_a2a_a3` `42`-mix shield | Positive on all `5/5` (`+0.0053 / +0.0051 / +0.0070 / +0.0090 / +0.0071`), `macro5 = 0.346680 >= 0.345500`, `w42 = 0.316448 >= 0.315500` | No | **`HIT`** |
| `S1B-P6` | `s1b_a1b_a2a_a3` vs `s1b_a1b_a2b_a3` | `M50_snd` `0.2196 - 0.2168 = +0.0028` (`>= +0.0015`); `crisp_atk_F` `0.1528 - 0.1459 = +0.0069` (`>= +0.0040`) | No | **`HIT`** |

- **Provisional Tally (`6/6`):** **`5 HIT · 1 PARTIAL · 0 FALSIFIED · 0 PENDING`**.
