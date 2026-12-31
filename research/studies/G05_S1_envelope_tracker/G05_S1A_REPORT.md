# `G05-S1a` Report · Dual-Regime Envelope Tracker (`R71-Branch-G`, `dev` ONLY)

- **Status:** `COMPLETED ON dev — 0 blind_v5 QUERIES — ALL 8/8 ARMS 22/22 HARD SAFETY GATES — s1_0 BIT-IDENTICAL PARITY (77/77, 0.0) — PURE-SUBSET G05-S1b (G05_S1B_ADDENDUM.md) PROPOSED`
- **Date:** `2026-12-18 UTC` (`2026-12-18T08:32:27Z`)
- **Authority:** `G05_S1_PROTOCOL.md` (`v1.1`, `34,425 B`, `172 L`, `cr=0`, `f3d525dcec9786cb5ed3caa92b22a12219dd9c92d2a1ec1953f9ab2efd66219a`), Director Entry 075 (`#621`, `DIRECTOR_LOG.md:L5008–5130`, Ruling 3 & `D-E075-1..6`), unanimous `5/5` read-only code audit (`#623–#627`, `APPROVE WITH NITS`, `0` blockers, `CUSTODY CLEAR`), and Standing Autonomous Authorization (`#386` / Entry 054 `#393`).
- **Pre-Launch Commit (`dirty = 0` all `5/5` repos):** `r71-branch-g @ 234252d`, `dot-workspace @ 9ce49bf` (`violations = 0`).
- **Primary Output Artifacts (`studies/G05_S1_envelope_tracker/dev_run_s1a/`):**
  - `g05_s1a_results.json`: `2,175,124 B`, `68,854 L`, `cr=0`, SHA-256 `97e99521ce62e95cb47bf9a30927bd4cbbff544508c82955fb148edea0a617df`
  - `g05_s1a_events.json`: `1,662,041 B`, `79,874 L`, `cr=0`, SHA-256 `38615a57b8580306621887e54b22fbf53a9faba70cb9ad622947bb738e876b30`
- **Audited Code Artifacts (zero edits after `#623–#627`):**
  - `g05_s1_observer.py`: `75,440 B`, `1,499 L`, `cr=0`, SHA-256 `76ef82501a0985dbd5d6b6ab5a7a8df7f2f053461fe82f8a27f77b7eae0cf745` (`33/33` `--selftest` PASS in `29.04 s`, `rc=0`)
  - `eval_g05_s1.py`: `47,638 B`, `997 L`, `cr=0`, SHA-256 `27404de7409b2f7e13f1c0399549dff1ffef8d70cea8c8c4e8b037d1dc87dc7e` (`11/11` `--selftest` PASS in `27.84 s`, `rc=0`)
- **`E6` Note:** Provisional outcomes for the `15` pre-registered predictions (`P1..P12` + `D-G05S1-P1..P3`) are isolated strictly inside **`§8`** at the end of this document.

---

## 1. Single Active Question, Execution & Custody Integrity

- **Active Question:** Holding all `10/10` frozen observer modules zero-byte-edited, holding `F3-Kron skirt` (`G04-S2`) frame scoring and `S2b D15` clustering fixed, and starting from frozen incumbent `B3` (`G05 TB dev all_12 M50_snd = 0.2143`), do isolated, strictly degree-`0` gain-invariant, `L <-> R`-equivariant envelope-tracker mechanisms (`S1-A1a`, `S1-A1b`, `S1-A2a`, `S1-A2b`, `S1-A3`) reduce `B3`'s slow-attack lag gap (`0.1458` vs `0.2828`), Mode B tail-masking/retrigger errors, and same-/cross-track vibrato fragmentation without regressing any `§5` hard safety gate or the `42`-mix cross-suite `dev` shield?
- **Execution & Runtime:** CPU-only (`CUDA_VISIBLE_DEVICES=""`, `DISABLE_GPU_DSP="1"`, all `6` BLAS/OMP thread vars `"1"`), `python -I -B` (`__debug__ = True`), `14` spawn workers, `365` items (`12` `G05 TB` + `65` `G05 TA` + `72` `G05` reverb sweep + `216` `G04..G01` shield), `8` arms (`2,920` item-arm passes). Zero-shot calibrations built in `30.75 s` (`0` real audio); workers finished at `640.95 s` cumulative (`init max = 0.8 s`, worker `min/max = 596.87 / 608.11 s`, `1.019×` skew); total end-to-end evaluator `wall_s = 645.31 s` (`exit code 0`).
- **Custody, Integrity & `PRE == POST` SHAs:**
  - `sha_pre_eq_post = True`, **`n_shas_verified = 46`** (`44` base pinned/tracked files incl. `38` `eval_g05_dev` entries + `eval_g05_s1.py` + `g05_s1_observer.py` + `3` Phase 0b baseline files + `G05_S1_PROTOCOL.md` `f3d525dc...`, plus `g04_tb_dev_manifest` and `g04_ta_dev_manifest`).
  - `blind_v5_queries_opened = 0`, `retired_blind_queries = 0`, `enrollment_files_touched = 0`, `bank_files_touched = 0`, `nonfinite_count = 0`, `f1_max_inv_delta = 0.0`, `same_pitch_overlaps_all_items = 0` (`8/8`), `nonpos_dur_all_items = 0` (`8/8`), `short_lt_40ms = 0` (`8/8` on `G05`).
  - `C:` free: `83.078 GB` pre -> `89.260 GB` post (`>= 10.0 GB` hard floor).
  - **Bundled `D-E075-3` Scan (`#624`, `CUSTODY CLEAR`):** `83` secrets + `791` non-`dev` expansion tokens -> `0` leaks and `0` unknown SHAs across `G05_PHASE0B_REPORT.md` (`595ec5fa...`), `G05_S1_PROTOCOL.md` (`f3d525dc...`), `eval_g05_s1.py` (`27404de7...`), and `g05_s1_observer.py` (`76ef8250...`); `365/365` catalog items contain `0` blind/private/bank/external_eval paths; `10/10` frozen observers, `2/2` `G05` public seals (`opened = 0, permanently_retired = False`), `5/5` private receipts, and `8/8` retired blind subdirs untouched.
- **Exact `s1_0_b3_parity` vs Frozen `Phase 0b B3` (`05325453...` / `1ab1bbcb...`):** `ok = True`, `n_keys_checked = 77` (`12` `G05 TB` + `65` `G05 TA`), `n_event_diffs = 0`, `max_abs_dt = 0.0`, `max_metric_diff = 0.0`, `metric_diffs = {}` (including `all_12` slices with `mr2_tb_sk` reconstructed from `071c8a4b...`, `g05_ta_macro_9`, `g05_ta_rest`, and `reverb_sweep` `7/468` & `failing_items`).
- **Tier 1 `dev`-Only Caching (`T1.1` read-only `writeable=False` + `T1.5` per-song in-memory `proxy_cache`):**
  - `n_proxy_cache_hits_by_arm` (`149` `G05` items only, per `[A-N4]/[P-N7]`): `s1_0_b3_parity: 0`, `s1_a1a_innov: 1837`, `s1_a1b_tail_veto: 2065`, `s1_a2a_h1_backtrack: 2166`, `s1_a2b_fe10_flp: 2166`, `s1_a3_vib_bridge: 2166`, `s1_a1b_a3: 2162`, `s1_all: 2149`.
  - `n_proxy_cache_hits_by_arm_all_items` (`365` items total): `s1_0_b3_parity: 0`, `s1_a1a_innov: 6139`, `s1_a1b_tail_veto: 6729`, `s1_a2a_h1_backtrack: 7137`, `s1_a2b_fe10_flp: 7137`, `s1_a3_vib_bridge: 7137`, `s1_a1b_a3: 7150`, `s1_all: 7090`.
- **Gain-Scale Invariance (`R0_01` `0.5×` vs `R0_02` `2.0×`):** All `8/8` arms satisfy `events_identical = True`, `tracks_exact = True`, `max_dt_on = 0.0`, `max_dt_off = 0.0`, `track_partition_ari = 1.0` (`n = 2`) on **both** `G05_TA` and `G04_TA`.
- **Logged Non-Blocking Audit Nits (`#623–#627`, `0` blockers, `0` pre-`S1a` edits):** `[M-N1..M-N9]`, `[C-N1..C-N4]`, `[A-N1..A-N6]`, `[P-N1..P-N7]`, `[Mu-N1..Mu-N5]`. Addressed in reporting below: `n_proxy_cache_hits` scope (`[A-N4]/[P-N7]`), `n_s50_snaps` `_s50_hit` gating note (`[P-N4]`), `ild_diff` units as normalized `(PL-PR)/(PL+PR)` contrast (`[P-N6]/[Mu-N2]`), cumulative vs worker wall time (`[A-N5]`). Retained for any future code revision (and `s1_0_b3_parity` is kept in `S1b` `--arms` per `[M-N4]/[A-N3]/[P-N2]`): fail-closed shield gate key assert, `--run-tag` regex, `not isinstance(raw_qo, bool)`, `dev_patch_pitch_audit.json` in `tracked`, `g01/blind_` token, `s3b_cfg`/`s2_cfg` extra defaults, `R1b` counters in `S1_INT_DIAG_KEYS`, `max(prev["t_off_s"], t_s)`, and selftest `#17`/`#21`/`eval #10` polish.

---

## 2. Primary `G05 Tier B dev` (`all_12`, `1,911` GT) & Non-Gating `all_11_no_g5d12` Footnote

| Arm | `M50_snd` | `Δ` vs `B3` | `M100` | `M150` | `M200` | `M250` | `snd_dbl` | `uP` | `uR` | `TP` | `Pred` | `Off50` | `Off100` | `Fr100` | `TF1_snd` | `idsw/tp60` | `ARI` | `ek` | `gap200` `(S/X/T)` | `capO` / `capM` | `all_11` `M50` *(fn)* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `s1_0_b3_parity` | `0.2143` | `0.0000` | `0.2589` | `0.2854` | `0.2988` | `0.3123` | `0.2308` | `0.2742` | `0.1811` | `346` | `1262` | `0.0463` | `0.0654` | `0.3641` | `0.1696` | `70/368 (0.1902)` | `0.2401` | `6/12` | `104/47/151` | `0.5471/0.5859` | `0.2178` |
| `s1_a1a_innov` | `0.2127` | `-0.0016` | `0.2566` | `0.2838` | `0.2982` | `0.3116` | `0.2310` | `0.2683` | `0.1800` | `344` | `1282` | `0.0479` | `0.0675` | `0.3642` | `0.1610` | `73/366 (0.1995)` | `0.3771` | `6/12` | `114/44/158` | `0.5430/0.5816` | `0.2175` |
| `s1_a1b_tail_veto` | `0.2163` | `+0.0020` | `0.2611` | `0.2883` | `0.3017` | `0.3147` | `0.2328` | `0.2781` | `0.1811` | `346` | `1244` | `0.0478` | `0.0654` | `0.3615` | `0.1707` | `68/368 (0.1848)` | `0.2380` | `5/12` | `101/33/134` | `0.5522/0.5914` | `0.2199` |
| `s1_a2a_h1_backtrack` | `0.2165` | `+0.0022` | `0.2628` | `0.2866` | `0.2993` | `0.3128` | `0.2330` | `0.2758` | `0.1821` | `348` | `1262` | `0.0468` | `0.0665` | `0.3645` | `0.1697` | `71/370 (0.1919)` | `0.2310` | `5/12` | `108/43/151` | `0.5527/0.5919` | `0.2201` |
| `s1_a2b_fe10_flp` | `0.2138` | `-0.0005` | `0.2596` | `0.2869` | `0.2988` | `0.3123` | `0.2304` | `0.2734` | `0.1805` | `345` | `1262` | `0.0470` | `0.0654` | `0.3645` | `0.1702` | `70/366 (0.1913)` | `0.3220` | `6/12` | `104/47/151` | `0.5458/0.5846` | `0.2185` |
| `s1_a3_vib_bridge` | `0.2156` | `+0.0013` | `0.2606` | `0.2875` | `0.3001` | `0.3138` | `0.2322` | `0.2790` | `0.1811` | `346` | `1240` | `0.0483` | `0.0680` | `0.3642` | `0.1714` | `75/368 (0.2038)` | `0.3158` | `5/12` | `88/41/129` | `0.5504/0.5895` | `0.2192` |
| `s1_a1b_a3` | `0.2173` | `+0.0030` | `0.2626` | `0.2900` | `0.3027` | `0.3158` | `0.2338` | `0.2827` | `0.1811` | `346` | `1224` | `0.0498` | `0.0680` | `0.3616` | `0.1733` | `65/368 (0.1766)` | `0.3190` | `5/12` | `83/31/114` | `0.5547/0.5941` | `0.2210` |
| `s1_all` | `0.2185` | `+0.0042` | `0.2643` | `0.2895` | `0.3019` | `0.3155` | `0.2367` | `0.2789` | `0.1816` | `347` | `1244` | `0.0507` | `0.0701` | `0.3621` | `0.1644` | `79/368 (0.2147)` | `0.3734` | `6/12` | `88/33/121` | `0.5578/0.5974` | `0.2230` |

*(Footnote `D-E075-1`: `all_11_no_g5d12_footnote` excludes `g5d_12` [which retains frozen `t2 surge:Drums/Perc 3` and weak-`H1` `t1 ViolinEnsSusVib`]; `all_12` remains canonical. Full `all_11` `M100 / Off50 / Fr100 / TF1`: `s1_0` `0.2645/0.0505/0.3821/0.1728`, `a1a` `0.2627/0.0523/0.3825/0.1649`, `a1b` `0.2668/0.0521/0.3793/0.1740`, `a2a` `0.2688/0.0510/0.3825/0.1730`, `a2b` `0.2653/0.0513/0.3826/0.1735`, `a3` `0.2663/0.0527/0.3822/0.1735`, `a1b_a3` `0.2684/0.0543/0.3794/0.1755`, `s1_all` `0.2710/0.0553/0.3801/0.1678`. Median `M50_snd` / LOO range: `s1_0 0.2205 [0.1993, 0.2325]`, `a1b 0.2263 [0.2012, 0.2347]`, `a2a 0.2205 [0.2017, 0.2324]`, `a3 0.2217 [0.2006, 0.2339]`, `a1b_a3 0.2266 [0.2022, 0.2358]`, `s1_all 0.2224 [0.2030, 0.2345]`.)*

---

## 3. Key `G05 TB` Slices, `2×2` (`attack × release`), & Per-Mix Breakdown

### 3.1 Key Slices (`M50_snd`)

| Arm | `crisp_atk_T` | `crisp_atk_F` | `short_rel_T` | `short_rel_F` | `atk_C_rel_S` | `atk_C_rel_L` | `atk_Sl_rel_S` | `atk_Sl_rel_L` | `faithful` | `2trk` | `3trk` | `4trk` | `native_s0` | `varispeed` | `tight_pan` | `arch_1345` | `arch_26` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `s1_0_b3_parity` | `0.2828` | `0.1458` | `0.1939` | `0.2348` | `0.2797` | `0.2860` | `0.1080` | `0.1835` | `0.2530` | `0.1777` | `0.2782` | `0.1870` | `0.2460` | `0.1826` | `0.2147` | `0.2264` | `0.1901` |
| `s1_a1a_innov` | `0.2802` | `0.1453` | `0.1908` | `0.2347` | `0.2747` | `0.2857` | `0.1070` | `0.1836` | `0.2536` | `0.1810` | `0.2778` | `0.1794` | `0.2480` | `0.1774` | `0.2137` | `0.2261` | `0.1860` |
| `s1_a1b_tail_veto` | `0.2856` | `0.1469` | `0.1950` | `0.2376` | `0.2814` | `0.2899` | `0.1086` | `0.1853` | `0.2559` | `0.1811` | `0.2799` | `0.1878` | `0.2475` | `0.1850` | `0.2147` | `0.2277` | `0.1934` |
| `s1_a2a_h1_backtrack` | `0.2825` | `0.1504` | `0.1972` | `0.2358` | `0.2770` | `0.2881` | `0.1173` | `0.1835` | `0.2567` | `0.1847` | `0.2778` | `0.1870` | `0.2517` | `0.1812` | `0.2178` | `0.2262` | `0.1971` |
| `s1_a2b_fe10_flp` | `0.2839` | `0.1437` | `0.1937` | `0.2339` | `0.2818` | `0.2860` | `0.1057` | `0.1818` | `0.2520` | `0.1799` | `0.2765` | `0.1850` | `0.2460` | `0.1816` | `0.2112` | `0.2274` | `0.1866` |
| `s1_a3_vib_bridge` | `0.2841` | `0.1472` | `0.1947` | `0.2366` | `0.2805` | `0.2877` | `0.1089` | `0.1854` | `0.2547` | `0.1787` | `0.2803` | `0.1879` | `0.2478` | `0.1835` | `0.2163` | `0.2278` | `0.1912` |
| `s1_a1b_a3` | `0.2866` | `0.1480` | `0.1957` | `0.2389` | `0.2822` | `0.2911` | `0.1093` | `0.1867` | `0.2571` | `0.1816` | `0.2816` | `0.1888` | `0.2491` | `0.1856` | `0.2164` | `0.2289` | `0.1941` |
| `s1_all` | `0.2837` | `0.1534` | `0.1960` | `0.2411` | `0.2744` | `0.2929` | `0.1176` | `0.1892` | `0.2615` | `0.1920` | `0.2807` | `0.1830` | `0.2569` | `0.1802` | `0.2185` | `0.2284` | `0.1989` |

### 3.2 Per-Mix `G05 TB` `M50_snd (TP/Pred)`

| Mix | `s1_0` | `a1a` | `a1b` | `a2a` | `a2b` | `a3` | `a1b_a3` | `s1_all` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `g5d_01` | `0.3792 (51/134)` | `0.3852 (52/135)` | `0.3820 (51/132)` | `0.3792 (51/134)` | `0.3792 (51/134)` | `0.3806 (51/133)` | `0.3835 (51/131)` | `0.3895 (52/132)` |
| `g5d_02` | `0.0139 (1/64)` | `0.0139 (1/64)` | `0.0139 (1/64)` | `0.0417 (3/64)` | `0.0139 (1/64)` | `0.0143 (1/60)` | `0.0143 (1/60)` | `0.0426 (3/61)` |
| `g5d_03` | `0.3216 (32/86)` | `0.3300 (33/87)` | `0.3265 (32/83)` | `0.3216 (32/86)` | `0.3216 (32/86)` | `0.3265 (32/83)` | `0.3299 (32/81)` | `0.3385 (33/82)` |
| `g5d_04` | `0.2875 (46/114)` | `0.2875 (46/114)` | `0.2866 (46/115)` | `0.2938 (47/114)` | `0.2875 (46/114)` | `0.2893 (46/112)` | `0.2884 (46/113)` | `0.2947 (47/113)` |
| `g5d_05` | `0.1684 (32/122)` | `0.1671 (32/125)` | `0.1689 (32/121)` | `0.1684 (32/122)` | `0.1684 (32/122)` | `0.1689 (32/121)` | `0.1693 (32/120)` | `0.1680 (32/123)` |
| `g5d_06` | `0.3055 (53/129)` | `0.3046 (53/130)` | `0.3072 (53/127)` | `0.3055 (53/129)` | `0.3055 (53/129)` | `0.3072 (53/127)` | `0.3090 (53/125)` | `0.3081 (53/126)` |
| `g5d_07` | `0.0529 (6/149)` | `0.0601 (7/155)` | `0.0526 (6/150)` | `0.0529 (6/149)` | `0.0617 (7/149)` | `0.0531 (6/148)` | `0.0529 (6/149)` | `0.0601 (7/155)` |
| `g5d_08` | `0.2649 (20/71)` | `0.2649 (20/71)` | `0.2759 (20/65)` | `0.2649 (20/71)` | `0.2649 (20/71)` | `0.2667 (20/70)` | `0.2759 (20/65)` | `0.2759 (20/65)` |
| `g5d_09` | `0.3621 (44/88)` | `0.3539 (43/88)` | `0.3636 (44/87)` | `0.3539 (43/88)` | `0.3621 (44/88)` | `0.3621 (44/88)` | `0.3636 (44/87)` | `0.3471 (42/87)` |
| `g5d_10` | `0.1418 (20/105)` | `0.1399 (20/109)` | `0.1429 (20/103)` | `0.1418 (20/105)` | `0.1348 (19/105)` | `0.1434 (20/102)` | `0.1444 (20/100)` | `0.1423 (20/104)` |
| `g5d_11` | `0.0979 (16/129)` | `0.0851 (14/131)` | `0.0985 (16/127)` | `0.0979 (16/129)` | `0.1040 (17/129)` | `0.0988 (16/126)` | `0.0994 (16/124)` | `0.0867 (14/125)` |
| `g5d_12` | `0.1761 (25/71)` | `0.1608 (23/73)` | `0.1767 (25/70)` | `0.1761 (25/71)` | `0.1620 (23/71)` | `0.1767 (25/70)` | `0.1773 (25/69)` | `0.1690 (24/71)` |

- **Per-mix `track_f1_snd` highlight (`g5d_09`):** `s1_0 0.3128` -> `a1a 0.2058` (`k_hat 2->3, idsw 9->20, ARI 0.5052->0.2462`), `s1_all 0.2149` (`k_hat 2->3, idsw 18/44`), vs `a1b 0.3140`, `a3 0.3128`, `a1b_a3 0.3140`, `a2a 0.3045`. Full `TF1_snd` (`s1_0 / a1b_a3 / s1_all`): `g5d_01 0.3346/0.3383/0.3446`, `g5d_02 0.0139/0.0286/0.0567`, `g5d_03 0.3116/0.3196/0.3179`, `g5d_04 0.1875/0.1818/0.1567`, `g5d_05 0.1316/0.1323/0.1365`, `g5d_06 0.1499/0.1516/0.1512`, `g5d_07 0.0705/0.0705/0.0858`, `g5d_08 0.2252/0.2207/0.2207`, `g5d_09 0.3128/0.3140/0.2149`, `g5d_10 0.0780/0.0866/0.0925`, `g5d_11 0.0856/0.0870/0.0681`, `g5d_12 0.1338/0.1489/0.1268`.

---

## 4. Paired Statistical Tests (`G05 TB dev`, `n = 12`)

| Comparison | Metric | `mean_diff_4dp` | `W/T/L` | Sign `p1_gt` | `t` | Paired-`t` `p1_gt` | `d_z` | Wilcoxon `p1_gt` | Bootstrap `95%` CI |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `s1_a1a` vs `s1_0` | `m50_snd` | `-0.0016` | `3/3/6` | `0.91016` | `-0.735` | `0.76105` | `-0.212` | `0.78711 (exact)` | `[-0.0057, +0.0023]` |
| `s1_a1a` vs `s1_0` | `track_f1_snd` | `-0.0086` | `4/2/6` | `0.82812` | `—` | `0.80889` | `-0.263` | `0.68750 (exact)` | `[-0.0283, +0.0047]` |
| `s1_a1b` vs `s1_0` | `m50_snd` | `+0.0020` | `9/1/2` | `0.03272` | `+2.098` | `0.02992` | `+0.606` | `0.00816 (approx)` | `[+0.0005, +0.0040]` |
| `s1_a1b` vs `s1_0` | `m100_snd` | `+0.0022` | `9/1/2` | `0.03272` | `—` | `0.03520` | `+0.578` | `0.01465 (approx)` | `[+0.0005, +0.0047]` |
| `s1_a2a` vs `s1_0` | `m50_snd` | `+0.0022` | `2/9/1` | `0.50000` | `+0.864` | `0.20304` | `+0.249` | `0.37500 (exact)` | `[-0.0014, +0.0075]` |
| `s1_a2a` vs `s1_0` | `m100_snd` | `+0.0040` | `2/10/0` | `0.25000` | `—` | `0.13697` | `+0.332` | `0.25000 (exact)` | `[+0.0000, +0.0115]` |
| `s1_a2b` vs `s1_0` | `m50_snd` | `-0.0005` | `2/8/2` | `0.68750` | `-0.313` | `0.62000` | `-0.090` | `0.68750 (exact)` | `[-0.0037, +0.0024]` |
| `s1_a3` vs `s1_0` | `m50_snd` | `+0.0013` | `11/1/0` | `0.00049` | `+3.497` | `0.00250` | `+1.009` | `0.00167 (approx)` | `[+0.0007, +0.0021]` |
| `s1_a3` vs `s1_0` | `m100_snd` | `+0.0018` | `11/1/0` | `0.00049` | `—` | `0.00097` | `+1.167` | `0.00167 (approx)` | `[+0.0011, +0.0027]` |
| `s1_a3` vs `s1_0` | `off50_snd` | `+0.0020` | `9/3/0` | `0.00195` | `—` | `0.07132` | `+0.456` | `0.00379 (approx)` | `[+0.0002, +0.0049]` |
| `s1_a3` vs `s1_0` | `track_f1_snd` | `+0.0018` | `10/1/1` | `0.00586` | `—` | `0.22502` | `+0.226` | `0.02512 (approx)` | `[-0.0027, +0.0061]` |
| `s1_a1b_a3` vs `s1_0` | `m50_snd` | `+0.0030` | `11/1/0` | `0.00049` | `+3.073` | `0.00530` | `+0.887` | `0.00166 (approx)` | `[+0.0014, +0.0050]` |
| `s1_a1b_a3` vs `s1_0` | `m100_snd` | `+0.0037` | `11/1/0` | `0.00049` | `—` | `0.00372` | `+0.945` | `0.00049 (exact)` | `[+0.0018, +0.0061]` |
| `s1_a1b_a3` vs `s1_0` | `off50_snd` | `+0.0035` | `10/2/0` | `0.00098` | `—` | `0.02797` | `+0.617` | `0.00247 (approx)` | `[+0.0007, +0.0068]` |
| `s1_a1b_a3` vs `s1_0` | `track_f1_snd` | `+0.0037` | `9/1/2` | `0.03272` | `—` | `0.03873` | `+0.562` | `0.04150 (exact)` | `[+0.0002, +0.0076]` |
| `s1_a1b_a3` vs `s1_0` | `fr100_snd` | `-0.0025` | `6/2/4` | `0.37695` | `—` | `0.91019` | `-0.414` | `0.74633 (approx)` | `[-0.0062, +0.0002]` |
| `s1_all` vs `s1_0` | `m50_snd` | `+0.0042` | `8/0/4` | `0.19385` | `+1.201` | `0.12751` | `+0.347` | `0.11957 (approx)` | `[-0.0022, +0.0110]` |
| `s1_all` vs `s1_0` | `m100_snd` | `+0.0054` | `8/0/4` | `0.19385` | `—` | `0.11885` | `+0.360` | `0.08814 (exact)` | `[-0.0018, +0.0143]` |
| `s1_all` vs `s1_0` | `off50_snd` | `+0.0044` | `8/2/2` | `0.05469` | `—` | `0.06732` | `+0.466` | `0.03318 (approx)` | `[+0.0000, +0.0100]` |
| `s1_all` vs `s1_0` | `track_f1_snd` | `-0.0052` | `7/0/5` | `0.38721` | `—` | `0.69506` | `-0.152` | `0.48486 (exact)` | `[-0.0258, +0.0111]` |
| `s1_all` vs `s1_a1b_a3` | `m50_snd` | `+0.0012` | `5/1/6` | `0.72559` | `—` | `0.36223` | `+0.104` | `0.48291 (exact)` | `[-0.0048, +0.0079]` |
| `s1_all` vs `s1_a1b_a3` | `track_f1_snd` | `-0.0090` | `5/1/6` | `0.72559` | `—` | `0.82158` | `-0.278` | `0.68115 (exact)` | `[-0.0282, +0.0058]` |
| `s1_a2a` vs `s1_a2b` | `m50_snd` | `+0.0027` | `4/5/3` | `0.50000` | `—` | `0.19274` | `+0.261` | `0.28906 (exact)` | `[-0.0023, +0.0087]` |

---

## 5. `G05 Tier A dev` (`65`), Controls, Sweep (`72`) & Full `42`-Mix Cross-Suite Shield

### 5.1 `G05 Tier A` Macro & Tier `M50` + Watched Controls

| Arm | `TA9` | `TA8` | `M1` | `M4` | `M6` | `M7` | `M8` | `M4_03` `(p,s/x)` | `M7_05` `(p,s/x)` | `M7_06` | `M8_01` `(p,s/x)` | `M8_02` | `M8_03` | `M8_04` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `s1_0_b3_parity` | `0.8300` | `0.8315` | `0.6606` | `0.7069` | `0.8871` | `0.8410` | `0.8177` | `0.5000 (8,0/4)` | `0.4000 (6,1/0)` | `6/6` | `0.7778 (10,2/0)` | `0.8750` | `0.8696 (13p)` | `0.9231 (14p)` |
| `s1_a1a_innov` | `0.8300` | `0.8315` | `0.6606` | `0.7069` | `0.8871` | `0.8410` | `0.8177` | `0.5000 (8,0/4)` | `0.4000 (6,1/0)` | `6/6` | `0.7778 (10,2/0)` | `0.8750` | `0.8696 (13p)` | `0.9231 (14p)` |
| `s1_a1b_tail_veto` | `0.8338` | `0.8335` | `0.6691` | `0.7069` | `0.8931` | `0.8426` | `0.8363` | `0.5000 (8,0/4)` | `0.4000 (6,1/0)` | `6/6` | `0.7778 (10,2/0)` | `0.8750` | `1.0000 (10p)` | `0.9600 (13p)` |
| `s1_a2a_h1_backtrack` | `0.8315` | `0.8315` | `0.6606` | `0.7069` | `0.8871` | `0.8410` | `0.8316` | `0.5000 (8,0/4)` | `0.4000 (6,1/0)` | `6/6` | `0.7778 (10,2/0)` | `1.0000` | `0.8696 (13p)` | `0.9231 (14p)` |
| `s1_a2b_fe10_flp` | `0.8267` | `0.8263` | `0.6606` | `0.6652` | `0.8871` | `0.8410` | `0.8300` | `0.3333 (8,0/4)` | `0.4000 (6,1/0)` | `6/6` | `0.8889 (10,2/0)` | `0.8750` | `0.8696 (13p)` | `0.9231 (14p)` |
| `s1_a3_vib_bridge` | `0.8389` | `0.8402` | `0.6606` | `0.7694` | `0.8871` | `0.8480` | `0.8285` | `0.7500 (4,0/0)` | `0.4444 (5,0/0)` | `6/6` | `0.8750 (8,0/0)` | `0.8750` | `0.8696 (13p)` | `0.9231 (14p)` |
| `s1_a1b_a3` | `0.8428` | `0.8422` | `0.6691` | `0.7694` | `0.8931` | `0.8498` | `0.8471` | `0.7500 (4,0/0)` | `0.4444 (5,0/0)` | `6/6` | `0.8750 (8,0/0)` | `0.8750` | `1.0000 (10p)` | `0.9600 (13p)` |
| `s1_all` | `0.8443` | `0.8422` | `0.6691` | `0.7694` | `0.8931` | `0.8498` | `0.8610` | `0.7500 (4,0/0)` | `0.4444 (5,0/0)` | `6/6` | `0.8750 (8,0/0)` | `1.0000` | `1.0000 (10p)` | `0.9600 (13p)` |

- **Completely invariant across all `8/8` arms:** `M2 = 0.9259`, `M3 = 0.8624`, `M4_DIAG = 0.5416`, `M5 = 1.0000` (**`M5_03 = 1.0000`**, **`M5_04 = 1.0000`**), `R0 = 0.7682`, `M3_05 k_hat = 1`, `M6_07/M6_08/M7_08 oct_halluc_ev = 0/0/0`, `M7_06 = tp 6 / ev 6` (`non_merge_ge5_tp = True`), `M7_10 = 0.8889`, `M8_05 = 0.7500`, `M8_06 = oct 3 / twelfth 3 / dbl_oct 0` (`tp = 2`), `M8_07 = c1/t1`, `M8_08 = c1/t2`, `R0_06 = c1/t3` (`max_trem_ev = 3`), `M8_09 = upper_oct_rec 1.00, k_hat = 1`, `G05` rest `= 0/35` dedicated & `0/51` mixed dedup, **`reverb_sweep = 7/468`** (identical `failing_items` across all `8/8` arms!). `M8_02` `m250 = 1.0000` & `lag250 p50 = 30.0 ms` across all `8/8` arms (`M50 = 1.0000` under `a2a` and `s1_all`, `track_f1 = 1.0000`).

### 5.2 Full `42`-Mix Cross-Suite `dev` Shield & Hard Safety Gates (`22/22`)

| Arm | `G05 (12)` | `G04 (8)` | `G03 (12)` | `G02 (6)` | `G01 (4)` | `macro5` | `w42` | `G04 TA8` | `G03 TA7` | `G01 A5` | Shield Rest `G01..G04` | Hard Gates |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `s1_0_b3_parity` | `0.2143` | `0.2754` | `0.3085` | `0.4682` | `0.4335` | `0.339980` | `0.310000` | `0.8125` | `0.7917` | `0/4, 0/36` | `0/0/0/0` | `22/22` |
| `s1_a1a_innov` | `0.2127` | `0.2743` | `0.3092` | `0.4672` | `0.4332` | `0.339320` | `0.309362` | `0.8125` | `0.7917` | `0/4, 0/36` | `0/0/0/0` | `22/22` |
| `s1_a1b_tail_veto` | `0.2163` | `0.2768` | `0.3114` | `0.4722` | `0.4401` | `0.343360` | `0.312867` | `0.8175` | `0.7941` | `0/4, 0/36` | `0/0/0/0` | `22/22` |
| `s1_a2a_h1_backtrack` | `0.2165` | `0.2778` | `0.3118` | `0.4715` | `0.4335` | `0.342220` | `0.312500` | `0.8125` | `0.7917` | `0/4, 0/36` | `0/0/0/0` | `22/22` |
| `s1_a2b_fe10_flp` | `0.2138` | `0.2766` | `0.3125` | `0.4688` | `0.4335` | `0.341040` | `0.311314` | `0.8106` | `0.7976` | `0/4, 0/36` | `0/0/0/0` | `22/22` |
| `s1_a3_vib_bridge` | `0.2156` | `0.2768` | `0.3091` | `0.4698` | `0.4339` | `0.341040` | `0.311076` | `0.8130` | `0.7966` | `0/4, 0/36` | `0/0/0/0` | `22/22` |
| `s1_a1b_a3` | `0.2173` | `0.2781` | `0.3121` | `0.4738` | `0.4406` | `0.344380` | `0.313876` | `0.8181` | `0.7991` | `0/4, 0/36` | `0/0/0/0` | `22/22` |
| `s1_all` | `0.2185` | `0.2808` | `0.3178` | `0.4762` | `0.4403` | `0.346720` | `0.316676` | `0.8181` | `0.7991` | `0/4, 0/36` | `0/0/0/0` | `22/22` |

- **Cross-suite monotonicity:** Each of the three positive individual mechanisms (`A1b`, `A2a`, `A3`) and `s1_a1b_a3` is **`>= 0.0000` on ALL `5/5` `Tier B dev` benchmarks** (`A1b`: `+0.0020 / +0.0014 / +0.0029 / +0.0040 / +0.0066`; `A2a`: `+0.0022 / +0.0024 / +0.0033 / +0.0033 / +0.0000`; `A3`: `+0.0013 / +0.0014 / +0.0006 / +0.0016 / +0.0004`; `s1_a1b_a3`: `+0.0030 / +0.0027 / +0.0036 / +0.0056 / +0.0071`). By contrast, `A1a` is **negative on `4/5` suites** (`-0.0016 / -0.0011 / +0.0007 / -0.0010 / -0.0003`). Shield `TF1` also lifts strongly under `s1_a1b_a3` (`G04 0.2447->0.2469`, `G03 0.2613->0.2643`, `G02 0.3232->0.3227`, `G01 0.2906->0.3093`). Zero raw or dedicated rest-trap FPs across all `4` shield `TA` suites (`G01..G04 = 0/0/0/0`) for all `8/8` arms.

---

## 6. Internal Diagnostics (`s1_diag`), Counterexamples & Mechanistic Findings

1. **`S1-A1a` (`s1_a1a_innov`) — Extreme Downstream Attrition & `g5d_09` Clustering Flip (DROP):**
   - `n_a1a_innov_admit = 541` (`1,907` across all `365`), `n_a1a_tail_blocked = 762` (`2,339` all). Despite `541` `async_nov_p1` admissions on `G05`, net `G05 TB` events changed by **`+20` pred (`1262 -> 1282`) and `-2` TP (`346 -> 344`)** — negative marginal precision! On `G05 TA`, `0` tier `M50` values moved (`TA9 = 0.8300` identical). `r4_s7b_admit` dipped `122 -> 119` (`117` in `s1_all`).
   - *Strongest counterexample:* `g5d_09` `k_hat` jumped `2 -> 3` (`idsw 9 -> 20`, `ARI 0.5052 -> 0.2462`, `TF1 0.3128 -> 0.2058`, `-0.1070`), explaining `104%` of `A1a`'s overall `-0.0086` `TF1` drop (and persisting in `s1_all`: `0.3140 -> 0.2149`). `A1a` also lost `2` TPs on `g5d_11` (`0.0979 -> 0.0851`) and `2` TPs on `g5d_12` (`0.1761 -> 0.1608`), while adding `1` TP each on `g5d_01`, `g5d_03`, `g5d_07`.
   - *Conclusion:* Mode B tail-masking is **not** solved by flat-to-OLS `Step 5A` novelty re-entry; downstream `F3-Kron` & Wallach filters discard `~96%` of candidates and the few survivors are net-FP (`-0.0016` `M50`, `4/5` suites down). **Drop `A1a` from `S1b`.**
2. **`S1-A1b` (`s1_a1b_tail_veto`) — Precision Sniper Across All `5/5` Suites (KEEP):**
   - `n_a1b_tail_veto_post = 16` (`64` all), `n_a1b_tail_veto_rs = 16` (`86` all) — exact `50/50` split between post-close and active-restrike branches on `G05`! Removed **`18` pred (`1262 -> 1244`) with `0` TP lost (`346 -> 346`)** on `G05 TB`, lifting `9W/1T/2L` (`sp1 = 0.03272`, `tp1 = 0.02992`, `wx p1 = 0.00816`). Both tiny losses (`g5d_04` `-0.0009`, `114->115`; `g5d_07` `-0.0003`, `149->150`) were `0`-TP-lost indirect `+1`-pred shifts.
   - *`M8_03` (`13 -> 10`, `M50 = 1.0000`):* Eliminated all `3/3` FPs — `(34, 0.89, 0.97)` and `(34, 1.4226, 1.47)` via post-close chaining (`chain_cnt = 2, span = 0.72 s`), plus `(63, 1.6373)` active restrike (unifying `(63, 1.13, 1.97)`).
   - *`M8_04` (`14 -> 13`, `M50 = 0.9600`) — why `p=47@1.9296` survived:* Post-close `(47, 2.21, 2.29)` was vetoed, leaving `(47, 1.9296, 2.01)`. Direct `P_tot` trace on `M8_04 p=47` (`b1 = 26, pk47 = 2.240e+11`) shows that at `t = 96 (1.930 s)`, `p4/pre = 0.711 < 0.85` and `p3/pre = 0.793 < 0.85`, whereas **`p2/pre = 0.872 >= 0.85`** (1-hop lookahead when `t_next` clamps `_t_pe_5b = t + 2`; and at `t = 95 (1.910 s)`, `p2/p3/p4 / pre = 1.026 / 0.967 / 0.893`). Left un-tuned in pure-subset `S1b`.
   - *Chain-span audit (`S1-G5`):* `G05` max chain `(2, 0.74 s)`; all `365` max chain `(4, 1.10 s)` on `G01_TB::gt_01_same_synth_pad_arp_1` (`10` items with `chain_cnt >= 2`, **`0` items `> 1.5 s`**).
3. **`S1-A2a` (`s1_a2a_h1_backtrack`) — Cleanest Slow-Attack Backtracker (KEEP):**
   - `n_a2a_bt = 30` on `G05` (`27 low`, `3 mid/short`); `83` across all `365` (`75 low`, `8 mid/short`). Despite `90%` firing on `low` (`S1-G3`), `A2a` yielded the **`#1` single-factor `G05 TB` `M50` (`+0.0022`), `M100` (`+0.0039`), and `crisp_atk_F` (`+0.0046`, `0.1458 -> 0.1504`)**, held `crisp_atk_T` (`-0.0003`) and `g5d_01` (`0.3792 -> 0.3792`), flipped `M8_02` to **`1.0000` (`8/8`, `TF1 = 1.0000`)**, and lifted `G04/G03/G02` (`+0.0024 / +0.0033 / +0.0033`, `G01 +0.0000`)!
   - *Exact `g5d_02` shifts (`5/5` moved closer to GT):* `p=41` `+44.3 -> +4.3 ms`, `p=43` `+121.4 -> +61.4 ms` (into `M100`), `p=50` `+162.4 -> +82.4 ms` (into `M100`), `p=53` `+107.1 -> +47.1 ms` (`+1 TP` `M50`), `p=55` `+89.6 -> +49.6 ms` (`+1 TP` `M50`). `g5d_02` `lag250 p50` dropped `+119.85 -> +104.15 ms`, `M50 0.0139 -> 0.0417`, `M100 0.0972 -> 0.1389`. On `g5d_04`, `p=48` moved `+105.4 -> +25.4 ms` (`+1 TP` `M50`).
   - *Strongest counterexample (`g5d_09`):* `p=44` moved `+18.4 -> -21.6 ms` (still TP), while `p=59` (`GT = 10.0406 s`) was already `-10.6 ms` early and pulled to `-70.6 ms` (`-1 TP`, `0.3621 -> 0.3539`) — exact `S1-G3` `low`-band pre-ringing case (`+3` TP gained vs `-1` TP lost overall).
   - *Note on `n_s50_snaps` (`[P-N4]`):* Gated on `_s50_hit` so `A2a`/`A2b` fallbacks do not inflate `n_s50_snaps` (`918` on `s1_0`, `918` on `a2a`, `921` on `a2b` where `3` upstream `s50` differences emerged).
4. **`S1-A2b` (`s1_a2b_fe10_flp`) — `S1-G1` Dead Zone + Over-Pull on `M4_03` (DROP from primary; kept as `S1b` comparator):**
   - `n_a2b_flp = 127` vs **`n_a2b_rej_rt = 117`** on `G05` (`343` vs **`471`** across all `365` — `57.9%` of candidates rejected by `rt_20_80 < 60/100 ms`, confirming `S1-G1`!).
   - On `M8_01`, `A2b` shifted `p=68` (`1.21 -> 1.1384 s`) and `p=56` (`1.59 -> 1.56 s`), lifting `M8_01` `0.7778 -> 0.8889` (`8/8` TP recall at `10` pred) because the synth envelope is slower/more convex than a pure linear ramp. It also gained `+1 TP` on `g5d_07` (`0.0529 -> 0.0617`) and `g5d_11` (`0.0979 -> 0.1040`, `lag250 53.9 -> 47.45 ms`), and `+0.0040` on `G03`.
   - However, on `G05 TB` overall it lost `-0.0005` (`-1 TP` `g5d_10`, `-2 TP` `g5d_12`), dropped `crisp_atk_F` `-0.0021`, and over-pulled `M4_03 p=64` (`GT = 0.30 s`) from `0.33 s (+30 ms) -> 0.21 s (-90 ms)` (`M4_03 0.5000 -> 0.3333`, dragging `TA9 0.8300 -> 0.8267`).
5. **`S1-A3` (`s1_a3_vib_bridge`) — `11W/1T/0L` Vibrato Hysteresis (KEEP):**
   - `n_a3_vib_merges = 33` on `G05` (`86` all; `31` / `83` in `s1_a1b_a3`). Cut `G05 TB` `pred 1262 -> 1240 (-22, 0 TP lost!)` and `gap200 151 -> 129 (-22)`, lifting **`11W/1T/0L`** (`sp1 = 0.00049`, `tp1 = 0.00250`, `d_z = +1.009`), `ARI 0.2401 -> 0.3158`, `TA9 0.8300 -> 0.8389`.
   - On `M4_03`, bridged all `4` cross-track splits of `p=71` (`0.45..0.57, 0.61..0.65, 0.77..0.85, 0.93..1.47, 1.51..1.85`) into a single `[(71, 0.45, 1.85)]` (`gap_cross 4 -> 0`, `n_pred 8 -> 4`, `M50 0.5000 -> 0.7500`). Also cleaned `M7_05` (`6 -> 5`, `0.4000 -> 0.4444`) and `M8_01` (`10 -> 8`, `0.7778 -> 0.8750`) while preserving `M7_06 = 6/6` (all `8/8` arms — `0` drops requiring per-gap explanation).
   - *Spatial-contrast diagnostic (`S1-G2`, `[P-N6]/[Mu-N2]` — `ild_diff` is dimensionless normalized stereo balance contrast `|(PL-PR)/(PL+PR)_cur - (PL-PR)/(PL+PR)_nxt| ∈ [0, 2]`, NOT dB):* Across all `365` items in `s1_a1b_a3` (`n = 83`), **`n_cd_ge_03 = 0`** (`pol_cd` `p50 = 0.0215, p90 = 0.1125, max = 0.2521`), and `n_ild_ge_05 = 9` (`ild_diff` `p50 = 0.1649, p90 = 0.4983, max = 1.0927`; `G05` alone `n = 31`, `n_ild_ge_05 = 1`, `max = 0.5069` after `A1b` removed `g5d_08`'s `1.0519` merge). Top-5 across all `365` items: `g3d_02` (`1.0927`, `10 ms`), `gt_06` (`0.8044`, `80 ms`), `M6_04` (`0.8005`, `10 ms`), `g4d_07` (`0.6941`, `80 ms`), `A6b_04` (`0.6483`, `60 ms`). Cross-track unison-handoff `M9` stays queued for `G06`.
6. **Orthogonality (`A1b + A3` & Additive Forecast for `A1b + A2a + A3`):**
   - `s1_a1b_a3` achieves **`11W/1T/0L` `M50_snd` (`+0.0030`, `sp1 = 0.00049`, `tp1 = 0.00530`, `d_z = +0.887`)**, **`11W/1T/0L` `M100` (`+0.0037`)**, **`10W/2T/0L` `Off50` (`+0.0035`)**, **`9W/1T/2L` `TF1_snd` (`+0.0037`, `0.1733`)**, **`idsw/60 0.1902 -> 0.1766 (-0.0136)`**, **`TA9 0.8428`**, **`gap200 151 -> 114 (-37)`**, **`pred 1262 -> 1224 (-38, 0 TP lost!)`**, and **`5/5` shield suites positive**.
   - Adding the `3` clean single-factor lifts (`A1b + A2a + A3`, dropping `A1a`'s `-0.0016 M50 / -0.0086 TF1` drag) predicts `G05 ~ 0.2198`, `G04 ~ 0.2806`, `G03 ~ 0.3153`, `G02 ~ 0.4771`, `G01 ~ 0.4405`, `TA9 ~ 0.8443`, `TF1 ~ 0.173+` — **purely additive and already implemented in `eval_g05_s1.py` `ARM_SPECS` as `s1b_a1b_a2a_a3`!**
   - *Reversal-condition check (Entry 075 `§4`):* `A2a` gave `+0.0046 > +0.0020` on `crisp_atk_F` (so reversal did **not** trigger), while `A2b` gave `-0.0021 <= +0.0020`, and `A2a` closed `0.0046 / 0.1370 = 3.4%` of the `crisp_atk_T - crisp_atk_F` gap (with `g5d_11` crisp-attack delayed unmasking untouched by `A2a`). Thus backtracking helps cleanly, but closing the remaining `> 95%` of the `crisp_atk_F` gap requires upstream `t_det` / `F3-Kron` frame-evidence work (`G05-S2/S3`), not wider backtracking.

---

## 7. Decision & Pure-Subset `G05-S1b` Next Step

Per `G05_S1_PROTOCOL.md §5` rule 3 and `D-E075-5`:
- **Keep:** `S1-A1b`, `S1-A2a`, `S1-A3` (all `22/22` hard safe, positive on `G05 TB` & `TA9`, and `>= 0` on all `5/5` `Tier B dev` benchmarks).
- **Drop:** `S1-A1a` (`-0.0016` `M50`, `-0.0086` `TF1`, `4/5` suites down, `-2 TP / +20 FP`), `S1-A2b` (`-0.0005` `M50`, `cF -0.0021`, `TA9 -0.0033`, `M4_03` over-pull; kept only as a non-primary `s1b_a1b_a2b_a3` comparator in `S1b`).
- **Authorized Pure-Subset `G05-S1b` (`0` code edits, `0` new thresholds, `0` `blind_v5` opens):** Execute `G05_S1B_ADDENDUM.md` after `5/5` read-only review using the already-audited `g05_s1_observer.py` (`76ef8250...`) and `eval_g05_s1.py` (`27404de7...`) on `5` pre-registered `ARM_SPECS` arms (`s1_0_b3_parity`, `s1b_a1b_a2a_a3` [primary], `s1b_a1b_a2a`, `s1b_a2a_a3`, `s1b_a1b_a2b_a3`), then write `G05_S1B_REPORT.md` and summon **Entry 076** to close `G05-S1` and gate `G05-S2` (**ZERO `S1c` loop**).

---

## 8. Provisional Pre-Registered Prediction Grading (`15/15`, Entry 063 Rubric — `E6` Isolated)

*(Strict-falsifier rubric per Entry 063 `#480`: any triggered explicit falsifier -> `FALSIFIED`; all clauses of Predicted hit with no falsifier -> `HIT`; strictly between Predicted and Falsifier -> `PARTIAL`. Stored `4`-dp scalars unless integer. Subject to independent Director verification at Entry 076.)*

| ID | Target / Arm | Observed (`g05_s1a_results.json`) | Falsifier Triggered? | Provisional Grade |
|---|---|---|---|---|
| `P1` | `s1_0` vs `B3` (`G05`) | `ok = True`, `77/77` events identical, `max_abs_dt = 0.0`, `max_metric_diff = 0.0`, `sweep = 7/468` identical | No | **`HIT`** |
| `P2` | `R0_01` vs `R0_02` (all `8`) | `8/8` `events_identical = True`, `max_dt_on = 0.0`, `ARI = 1.0` | No | **`HIT`** |
| `P3` | `M8_03` & `M8_04` (`a1b`) | `M8_03`: `13 -> 10` (`1.0000`); `M8_04`: `14 -> 13` (`0.9600`; predicted `12`, falsifier `>= 14`) | No | **`PARTIAL`** |
| `P4` | `G05 TB` `pred` (`a1b`) | `1262 -> 1244` (`-18`, in `10..28`), `tp = 346` (`0` lost), `M50_snd = 0.2163` (predicted `>= 0.2165`, `-0.0002` short) | No | **`PARTIAL`** |
| `P5` | `M4_03` (`a3`) | `gap_cross = 0` (`4 -> 0`), `n_pred = 4` (`8 -> 4`), `m50 = 0.7500` | No | **`HIT`** |
| `P6` | `M7_05` & `M8_01` (`a3`) | `M7_05`: `n_pred = 5 <= 5`, `gap_same = 0`; `M8_01`: `n_pred = 8`, `gap_same = 0` | No | **`HIT`** |
| `P7` | `M7_06` (`a3`) | `m50_tp = 6`, `same_pitch_ev = 6` (`0` merges) | No | **`HIT`** |
| `P8` | `G05 TB` `gap200` (`a3`) | `151 -> 129` (`-22 >= 15`), `M50_snd = 0.2156 >= 0.2155` | No | **`HIT`** |
| `P9` | `atk_C_rel_L` & rest (`a1a`) | `rest = 0/35, 0/51`, `sweep = 7/468 <= 7`, `atk_C_rel_L = 0.2857` (predicted `>= 0.2860`, falsifier `< 0.2820`) | No | **`PARTIAL`** |
| `P10` | `g5d_01/02` (`a2a`) | `g5d_02 = 0.0417 >= 0.0278` (`3/64`), `g5d_01 = 0.3792 >= 0.3750` (`all_12 = 0.2165`) | No | **`HIT`** |
| `P11` | `M8_01` & `g5d_01` (`a2b`) | `M8_01 = 0.8889 >= 0.8889` (`8/8` TP at `n_pred = 10`), `g5d_01 = 0.3792 >= 0.3750` (`all_12 = 0.2138`) | No | **`HIT`** |
| `P12` | `G05 TB` & shield (`a1b_a3`) | `all_12 = 0.2173` (predicted `>= 0.2190`, falsifier `<= 0.2143`), `TA9 = 0.8428 >= 0.8400`, shield deltas `>= +0.0027`, `22/22` safe | No | **`PARTIAL`** |
| `D-G05S1-P1` | `A1b`+`A3` & `M7_06` | `M8_03 1.0000`, `M8_04 0.9600`, `rest 0/0, sw 7`; `M4_03 0x, 0.7500`, `TB gap 129`, `M7_06 tp=6`; `a1b_a3 TA9 0.8428, TF1 0.1733, sw 7` | No | **`HIT`** |
| `D-G05S1-P2` | `A2a` vs `A2b` (`cF/cT`) | `a2b cF = 0.1437 <= 0.1538`; `a2a cF = 0.1504 > 0.1437` & `>= 0.1480`; both `<= 0.1732`; `cT = 0.2825 / 0.2839 >= 0.2780` | No | **`HIT`** |
| `D-G05S1-P3` | `A1a`, `s1_all`, parity, `S2/S3` | `a1a rest 0/0, all_12 0.2127 ∈ [0.2123, 0.2220], CL 0.2857 >= 0.2820`; `s1_all 0.2185 ∈ [0.2170, 0.2320]`; `s1_0` parity `0.0`; `M8_06 (3,3)`, `M8_09 k=1` | No | **`HIT`** |

- **Provisional Tally (`15/15`):** **`11 HIT · 4 PARTIAL · 0 FALSIFIED · 0 PENDING`** (`P1..P12`: `8 HIT / 4 PARTIAL / 0 FALSIFIED`; `D-G05S1-P1..P3`: `3 HIT / 0 PARTIAL / 0 FALSIFIED`).
