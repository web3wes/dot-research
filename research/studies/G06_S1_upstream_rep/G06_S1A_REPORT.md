# `G06-S1` Stage `S1a` Report — Open-Loop Upstream Representation & Joint Solver Evaluation (`dev` ONLY)

- **Version:** `v1.1` (prose-only wording/attribution updates vs `v1.0` `13e1c775e08c646fd76502359a3d09961184d3da327aa475a977b916426a2182`; `0` table cells altered; `E6`-clean — zero peer/custody verdicts, zero at-signs, zero prediction grades; official `17/17` prediction grading and `S1b` vs `STOP` adjudication are deferred to Entry 088).
- **Authority:** Director Entry 086 (`DIRECTOR_LOG.md:L6682-L6802`), Entry 086b (`L6806-L6831`), and Entry 087 (`L6835-L6991`, Rulings 1-3, `D-E087-2..3`).
- **Protocol & Frozen Runners (byte-locked, `0` edits):**
  - `studies/G06_S1_upstream_rep/G06_S1_PROTOCOL.md` (`v1.1`, `65,391 B, 276 L`, SHA-256 `2b63fdec4810b0f9d822bcd7437457cb50d97e854be34eb36ee00e84e75d7de7`)
  - `studies/G06_S1_upstream_rep/eval_g06_s1.py` (`129,669 B, 2,504 L`, SHA-256 `b39e2dd778415d9181f5f417ce483ea488372e0441c8c09e10ec7eb443968d68`)
  - `studies/G06_S1_upstream_rep/g06_s1_frontend.py` (`70,941 B, 1,517 L`, SHA-256 `bfdfce9811b12a746d7adb32fe574f3ffd4248710cd4f770ea7437f1cfb95069`)
  - `studies/G06_S1_upstream_rep/g06_s1_solvers.py` (`107,724 B, 2,210 L`, SHA-256 `0f56235293519b0675f22f2e880efd6619b742086a1ad3ca1ac1ec375c070a32`)
- **Primary `S1a` Outputs (`studies/G06_S1_upstream_rep/run_s1a/` — strictly `2` files, `progress.json` & `.json.tmp` unlinked):**
  - `g06_s1a_results.json`: `428,583 B`, `18,835 L`, `cr=0`, `tlf=True`, `at=0`, SHA-256 `e1b3a0e950fb7ef306c3ac10680f278c72a068277ac3a49c4e406fdbe8b5a168`
  - `g06_s1a_predictions.json`: `10,133,957 B`, `913,368 L`, `cr=0`, `tlf=True`, `at=0`, SHA-256 `0e36e0402b5f977969e75511ab3be4f972a7baf9511a952d24a8ac619cd25585`
- **Sole Official Champion:** Frozen `B3` (`arm5_g04_s3b_b2_b1_d15`, `studies/G04_S3_integration/g04_s3_observer.py`, `18acc5dff05902c0078efe1f26f4da688c7478ae2b7024c557bde4119afd7683`).
- **Active Holds:** `S1b` (held for Entry 088), `G06-S2..S4`, `blind_v6` (`0` opened / `permanently_retired = False` / `retries = 0`), `5/5` retired blind splits (`G01-G05`), `topup_used = 0`, and `D-E086-5` encrypted vault backup (`DEFERRED`, private `G06/` `1,504,734,487 B` raw / `3,728,690 B` JSON-only; hard gate strictly prior to any `blind_v6` evaluation / `F-010`).

## 1. Execution Provenance, Custody & `D-E087-2` Invariants

- **Invocation (`1` run, `0` scientific retries, exit `rc = 0`):** CPU-only (`CUDA_VISIBLE_DEVICES=""`, `6` BLAS/OMP `"1"`, `PYTHONOPTIMIZE` stripped, `PYTHONDONTWRITEBYTECODE=1`, `python.exe -u -I -B`, CPython `3.11.13`), `--mode s1a --workers 14 --out-dir studies/G06_S1_upstream_rep/run_s1a` (default `--worker-timeout-s 7200.0`).
- **Timing & Coverage:** Launch `2026-12-19T00:22:07Z`, completion `2026-12-19T00:38:50Z`, `wall_s = 1000.45 s` (`16.67 min`, worker `init max = 1.2 s`, `workers done in 972.42 s`, per-worker min/max `830.34 / 932.73 s`, ratio `1.123`). Scheduled/completed: **`227/227`** (`prior_42 = 42`, `g06_18 = 18`, `all_60 = 60`, `G06_TA = 77`, `G06_SW = 72`, `G01_SC = 18`). `skip_counts = {'empty_wav': 0, 'wav_too_short': 0, 'zero_energy': 0}`.
- **Hard Invariants (`D-E087-2`):** `sha_pre_eq_post = True` (`n_shas_verified = 72`), `main_blocked = 0`, `worker_blocked = 0`, `blind_v6_queries_opened = 0`, `retired_blind_queries = 0`, `nonfinite_count = 0`, `measured_only_max_diff_vs_s1a = 0.0`, `0` `__pycache__` under `benchmarks/G06/` and `studies/G06_S1_upstream_rep/`, `progress.json` & `.json.tmp` unlinked, `coordination/board.json` restored verbatim (`a05f88a21c9b7a3139a215a16d213e6ceb234b707e1f44425fa9fb869455312f`, `active = {}`), `c_free_gb_pre = 79.699` / `c_free_gb_post = 79.59` (`>= 10.0 GB`).
- **Public `G06` Seal Receipts (unchanged):** `tier_a_g06_blind_seal_receipt.json` `63acf27fdf97c07f73c56fc1e644aacb5d969656e51c7f9f1f4251484ad9f945`, `tier_b_g06_blind_seal_receipt.json` `b2075a284f9dca97a9e6ea0b57cf40f56dc5102e87411da23db883a83e28b6a8` (`blind_v6_queries_opened = 0`, `permanently_retired = False`, `retries = 0`).
- **`S1-0` Parity vs Frozen `G06-S0` (`E87-G4`):** **`exact_counts = True`**, **`exact_4dp = True`** — `tp = 12,265`, `fp = 10,386`, `fn = 18,977`, `macro_f1 = 0.4620`, `micro_f1 = 0.4552`, `micro_r = 0.3926`, `micro_p = 0.5415` (exact match to `G06-S0` anchor; `E87-G4` halt does not trigger). Also on fresh `G06 TB (18)`, `S1-0` `macro_f1 = 0.4509`, matching Phase 0c `F3_SKIRT` oracle `0.4509` exactly.

## 2. Headline `Tier B` Results (`all_60`, `prior_42`, `g06_18`, `macro6` & Octave-Invariant `oct_f1`)

All `14` `S1a` arms scored on open-loop onset-cluster oracle frames (`MIDI [21, 108]`, `measured_only`, `45,899` total active GT frame-note instances across `60` mixes; true secondary sub-`A0` shadows excluded from FP, unmatched `k < 21` penalized as FP). `S1-R4-G` row reflects its strictly isolated `measured_only` layer (`0.0` diff vs `S1-A`).

| Arm | `all_60` `macro_f1` | `micro_f1` | `micro_r` | `micro_p` | `TP` | `FP` | `FN` | `n_pred` | `prior_42` `macro_f1` | `g06_18` `macro_f1` | `macro6` | `oct_f1` macro (`all_60`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `S1-0` | `0.4587` | `0.4506` | `0.3814` | `0.5504` | `17,508` | `14,299` | `28,391` | `31,807` | `0.4620` | `0.4509` | `0.4719` | `0.7082` |
| `S1-0-cal` | `0.1945` | `0.1853` | `0.1394` | `0.2762` | `6,397` | `16,760` | `39,502` | `23,157` | `0.2003` | `0.1812` | `0.2058` | `0.3934` |
| `S1-A` | `0.2860` | `0.2718` | `0.2838` | `0.2607` | `13,026` | `36,930` | `32,873` | `49,956` | `0.2943` | `0.2668` | `0.2992` | `0.6258` |
| `S1-B` | `0.2791` | `0.2775` | `0.2810` | `0.2740` | `12,898` | `34,167` | `33,001` | `47,065` | `0.2887` | `0.2567` | `0.2907` | `0.5867` |
| `S1-C` | `0.3168` | `0.3011` | `0.2397` | `0.4050` | `11,001` | `16,162` | `34,898` | `27,163` | `0.3269` | `0.2932` | `0.3384` | `0.5670` |
| `S1-D` | `0.3037` | `0.3001` | `0.3146` | `0.2869` | `14,438` | `35,890` | `31,461` | `50,328` | `0.3126` | `0.2829` | `0.3138` | `0.6357` |
| `S1-D19` | `0.3037` | `0.3002` | `0.3134` | `0.2880` | `14,385` | `35,559` | `31,514` | `49,944` | `0.3118` | `0.2847` | `0.3132` | `0.6333` |
| `S1-R4-B` | `0.2817` | `0.2687` | `0.2897` | `0.2506` | `13,296` | `39,767` | `32,603` | `53,063` | `0.2900` | `0.2623` | `0.2940` | `0.6258` |
| `S1-R4-I` | `0.2640` | `0.2557` | `0.3310` | `0.2082` | `15,194` | `57,767` | `30,705` | `72,961` | `0.2693` | `0.2515` | `0.2725` | `0.6245` |
| `S1-R4-C` | `0.2877` | `0.2740` | `0.2893` | `0.2603` | `13,280` | `37,742` | `32,619` | `51,022` | `0.2953` | `0.2699` | `0.3004` | `0.6278` |
| `S1-R4-F` | `0.2847` | `0.2705` | `0.2792` | `0.2623` | `12,817` | `36,056` | `33,082` | `48,873` | `0.2931` | `0.2652` | `0.2982` | `0.6246` |
| `S1-R4-E` | `0.2835` | `0.2693` | `0.2755` | `0.2634` | `12,646` | `35,372` | `33,253` | `48,018` | `0.2918` | `0.2640` | `0.2971` | `0.6236` |
| `S1-R4-FE` | `0.2848` | `0.2705` | `0.2794` | `0.2621` | `12,824` | `36,097` | `33,075` | `48,921` | `0.2931` | `0.2653` | `0.2982` | `0.6246` |
| `S1-R4-G` | `0.2860` | `0.2718` | `0.2838` | `0.2607` | `13,026` | `36,930` | `32,873` | `49,956` | `0.2943` | `0.2668` | `0.2992` | `0.6258` |

### 2.1 Per-Suite `macro_f1` (`G01_TB`..`G06_TB`)

| Arm | `G01_TB` (`n=4`) | `G02_TB` (`n=6`) | `G03_TB` (`n=12`) | `G04_TB` (`n=8`) | `G05_TB` (`n=12`) | `G06_TB` (`n=18`) | `sub_a0_sh` | `sub_a0_fp` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `S1-0` | `0.4953` | `0.5534` | `0.4705` | `0.4695` | `0.3917` | `0.4509` | `0` | `0` |
| `S1-0-cal` | `0.1985` | `0.3246` | `0.2079` | `0.1747` | `0.1481` | `0.1812` | `0` | `0` |
| `S1-A` | `0.2914` | `0.4056` | `0.2807` | `0.3046` | `0.2463` | `0.2668` | `170` | `212` |
| `S1-B` | `0.2807` | `0.3941` | `0.2803` | `0.2789` | `0.2537` | `0.2567` | `89` | `56` |
| `S1-C` | `0.3657` | `0.4765` | `0.3149` | `0.3336` | `0.2466` | `0.2932` | `73` | `65` |
| `S1-D` | `0.2785` | `0.4235` | `0.2934` | `0.3252` | `0.2795` | `0.2829` | `154` | `183` |
| `S1-D19` | `0.2793` | `0.4189` | `0.2909` | `0.3230` | `0.2826` | `0.2847` | `154` | `183` |
| `S1-R4-B` | `0.2833` | `0.3955` | `0.2768` | `0.3007` | `0.2458` | `0.2623` | `170` | `212` |
| `S1-R4-I` | `0.2526` | `0.3525` | `0.2569` | `0.2882` | `0.2332` | `0.2515` | `170` | `212` |
| `S1-R4-C` | `0.2911` | `0.4053` | `0.2813` | `0.3067` | `0.2480` | `0.2699` | `170` | `212` |
| `S1-R4-F` | `0.2902` | `0.4075` | `0.2802` | `0.3032` | `0.2432` | `0.2652` | `170` | `212` |
| `S1-R4-E` | `0.2921` | `0.4036` | `0.2792` | `0.3018` | `0.2418` | `0.2640` | `170` | `212` |
| `S1-R4-FE` | `0.2900` | `0.4072` | `0.2801` | `0.3033` | `0.2433` | `0.2653` | `170` | `212` |
| `S1-R4-G` | `0.2914` | `0.4056` | `0.2807` | `0.3046` | `0.2463` | `0.2668` | `170` | `212` |

### 2.2 Paired Statistics vs `S1-0` (`raw p1_t`, Holm `m = 12` & Core-Only `m = 5` Companion)

| Arm | `all_60` `Delta` | `95%` boot CI | `d_z` | `W/T/L` | `p1_t` | `p1_holm` (`m=12`) | `p1_holm` (`m=5` core) | `dTP` | `dPred` | `dMiR` | `dMiP` | `prior_42` `Delta` (`dTP`) | `g06_18` `Delta` (`95%` CI, `dTP`) |
|---|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| `S1-0-cal` | `-0.2641` | `[-0.2892, -0.2394]` | `-2.6520` | `0/0/60` | `1.000000` | `1.000000` | `-` | `-11,111` | `-8,650` | `-0.2421` | `-0.2742` | `-0.2617` (`-7,672`) | `-0.2697` (`[-0.3147, -0.2218]`, `-3,439`) |
| `S1-A` | `-0.1726` | `[-0.1982, -0.1469]` | `-1.6870` | `3/0/57` | `1.000000` | `1.000000` | `1.000000` | `-4,482` | `+18,149` | `-0.0976` | `-0.2897` | `-0.1677` (`-2,696`) | `-0.1841` (`[-0.2244, -0.1421]`, `-1,786`) |
| `S1-B` | `-0.1795` | `[-0.2050, -0.1535]` | `-1.6989` | `2/0/58` | `1.000000` | `1.000000` | `1.000000` | `-4,610` | `+15,258` | `-0.1004` | `-0.2764` | `-0.1733` (`-2,906`) | `-0.1942` (`[-0.2285, -0.1551]`, `-1,704`) |
| `S1-C` | `-0.1419` | `[-0.1685, -0.1153]` | `-1.3403` | `7/0/53` | `1.000000` | `1.000000` | `1.000000` | `-6,507` | `-4,644` | `-0.1418` | `-0.1454` | `-0.1351` (`-4,269`) | `-0.1577` (`[-0.1950, -0.1188]`, `-2,238`) |
| `S1-D` | `-0.1549` | `[-0.1797, -0.1303]` | `-1.5576` | `2/0/58` | `1.000000` | `1.000000` | `1.000000` | `-3,070` | `+18,521` | `-0.0669` | `-0.2636` | `-0.1494` (`-1,740`) | `-0.1680` (`[-0.2034, -0.1300]`, `-1,330`) |
| `S1-D19` | `-0.1550` | `[-0.1797, -0.1304]` | `-1.5584` | `2/0/58` | `1.000000` | `1.000000` | `1.000000` | `-3,123` | `+18,137` | `-0.0680` | `-0.2624` | `-0.1502` (`-1,779`) | `-0.1662` (`[-0.2015, -0.1284]`, `-1,344`) |
| `S1-R4-B` | `-0.1770` | `[-0.2023, -0.1515]` | `-1.7523` | `3/0/57` | `1.000000` | `1.000000` | `-` | `-4,212` | `+21,256` | `-0.0918` | `-0.2999` | `-0.1720` (`-2,488`) | `-0.1886` (`[-0.2276, -0.1476]`, `-1,724`) |
| `S1-R4-I` | `-0.1947` | `[-0.2197, -0.1695]` | `-1.9212` | `3/0/57` | `1.000000` | `1.000000` | `-` | `-2,314` | `+41,154` | `-0.0504` | `-0.3422` | `-0.1927` (`-1,193`) | `-0.1994` (`[-0.2415, -0.1527]`, `-1,121`) |
| `S1-R4-C` | `-0.1710` | `[-0.1965, -0.1454]` | `-1.6845` | `3/0/57` | `1.000000` | `1.000000` | `-` | `-4,228` | `+19,215` | `-0.0921` | `-0.2902` | `-0.1667` (`-2,518`) | `-0.1810` (`[-0.2214, -0.1386]`, `-1,710`) |
| `S1-R4-F` | `-0.1739` | `[-0.1994, -0.1482]` | `-1.7117` | `3/0/57` | `1.000000` | `1.000000` | `-` | `-4,691` | `+17,066` | `-0.1022` | `-0.2882` | `-0.1689` (`-2,842`) | `-0.1857` (`[-0.2255, -0.1441]`, `-1,849`) |
| `S1-R4-E` | `-0.1752` | `[-0.2007, -0.1498]` | `-1.7314` | `3/0/57` | `1.000000` | `1.000000` | `-` | `-4,862` | `+16,211` | `-0.1059` | `-0.2871` | `-0.1702` (`-2,968`) | `-0.1869` (`[-0.2269, -0.1447]`, `-1,894`) |
| `S1-R4-FE` | `-0.1739` | `[-0.1994, -0.1482]` | `-1.7114` | `3/0/57` | `1.000000` | `1.000000` | `-` | `-4,684` | `+17,114` | `-0.1021` | `-0.2883` | `-0.1689` (`-2,837`) | `-0.1856` (`[-0.2255, -0.1440]`, `-1,847`) |

### 2.3 Key Head-to-Head Paired Contrasts (`all_60`)

| Contrast | `Delta` (`mean`) | `95%` boot CI | `d_z` | `W/T/L` | `p1_t` | `p2_wilc` | `dTP` |
|---|---:|---|---:|---|---:|---:|---:|
| `S1-C_minus_S1-A` | `+0.0308` | `[+0.0178, +0.0442]` | `+0.5798` | `41/0/19` | `0.000017` | `0.000141` | `-2,025` |
| `S1-D19_minus_S1-D` | `-0.0000` | `[-0.0017, +0.0016]` | `-0.0071` | `32/2/26` | `0.521796` | `0.747977` | `-53` |
| `S1-R4-B_minus_S1-A` | `-0.0043` | `[-0.0068, -0.0020]` | `-0.4515` | `18/0/42` | `0.999550` | `0.000129` | `+270` |
| `S1-R4-I_minus_S1-A` | `-0.0220` | `[-0.0327, -0.0124]` | `-0.5514` | `18/0/42` | `0.999964` | `0.000066` | `+2,168` |
| `S1-R4-C_minus_S1-A` | `+0.0016` | `[+0.0001, +0.0032]` | `+0.2723` | `41/2/17` | `0.019592` | `0.003384` | `+254` |
| `S1-R4-F_minus_S1-A` | `-0.0013` | `[-0.0022, -0.0004]` | `-0.3490` | `22/5/33` | `0.995526` | `0.008517` | `-209` |
| `S1-R4-E_minus_S1-A` | `-0.0026` | `[-0.0048, -0.0006]` | `-0.3070` | `20/2/38` | `0.989660` | `0.008193` | `-380` |
| `S1-R4-FE_minus_S1-A` | `-0.0013` | `[-0.0022, -0.0004]` | `-0.3575` | `21/5/34` | `0.996250` | `0.005408` | `-202` |

## 3. `G06_S1_PROTOCOL.md §6` Promotion Gate Check (`all_60`, `measured_only`)

**Result: `0 / 12` non-baseline arms pass `all_pass` (`0 / 5` core arms clear `+0.0150` or `> 0.0000` vs `S1-0`; `S1-R4-G` is omitted from Table 3 because its `measured_only` layer is identical to `S1-A`).** Every new arm except `S1-0-cal` passes Gate 5 (`bloom`, `R0` scale invariance `<= 1e-12`, and `L <-> R` swap invariance `<= 1e-12`). Every arm (including `S1-0` baseline itself on `R0_03/04` at `9/12`) fails Gate 4 (see `§4` and `§8.3` item `4` for exact breakdown).

| Arm | `g1_all60` (`>=+0.025, p1<.05`) | `g1_strict_030` | `g2_g06_gt0` | `g3_tp_gt0` | `g4_safety` | `g5_bloom` | `g5_r0_inv` | `g5_swap_inv` | `all_pass` |
|---|---|---|---|---|---|---|---|---|---|
| `S1-0-cal` | `False` | `False` | `False` | `False` | `False` | `True` | `True` | `False` | `False` |
| `S1-A` | `False` | `False` | `False` | `False` | `False` | `True` | `True` | `True` | `False` |
| `S1-B` | `False` | `False` | `False` | `False` | `False` | `True` | `True` | `True` | `False` |
| `S1-C` | `False` | `False` | `False` | `False` | `False` | `True` | `True` | `True` | `False` |
| `S1-D` | `False` | `False` | `False` | `False` | `False` | `True` | `True` | `True` | `False` |
| `S1-D19` | `False` | `False` | `False` | `False` | `False` | `True` | `True` | `True` | `False` |
| `S1-R4-B` | `False` | `False` | `False` | `False` | `False` | `True` | `True` | `True` | `False` |
| `S1-R4-I` | `False` | `False` | `False` | `False` | `False` | `True` | `True` | `True` | `False` |
| `S1-R4-C` | `False` | `False` | `False` | `False` | `False` | `True` | `True` | `True` | `False` |
| `S1-R4-F` | `False` | `False` | `False` | `False` | `False` | `True` | `True` | `True` | `False` |
| `S1-R4-E` | `False` | `False` | `False` | `False` | `False` | `True` | `True` | `True` | `False` |
| `S1-R4-FE` | `False` | `False` | `False` | `False` | `False` | `True` | `True` | `True` | `False` |

## 4. `Tier A`, Controls, `M9_09`, `M9_11`, `M9_08`, `G06_SW`, `G01_SC` & Invariance

| Arm | `R0_03/04` rest | `TA` rest | `SW` rest | `oct3` fr | `oct3` `p12/19/24` | `oct3` GT hit | `ctrl6` `p12/19/24` | `M8_06` | `M9_12` | `M9_10` | `G01_SC` (`/18`) | `M9_11` `16..20` rec | `R0` `max|d|` | `L<->R` `max|d|` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `S1-0` | `9/12` | `31/37` | `180/180` | `0` | `0` | `0/11` (`0.0000`) | `17` | `6` | `6` | `5` | `1/18` | `0.0000` (`0/2`) | `2.50e-16` | `-` |
| `S1-0-cal` | `10/12` | `32/37` | `180/180` | `2` | `2` | `2/11` (`0.1818`) | `7` | `1` | `2` | `2` | `17/18` | `0.0000` (`0/2`) | `0.00e+00` | `8.87e-04` |
| `S1-A` | `10/12` | `32/37` | `180/180` | `0` | `0` | `0/11` (`0.0000`) | `1` | `0` | `0` | `1` | `14/18` | `1.0000` (`2/2`) | `0.00e+00` | `0.00e+00` |
| `S1-B` | `10/12` | `32/37` | `180/180` | `5` | `2` | `2/11` (`0.1818`) | `14` | `4` | `4` | `4` | `16/18` | `1.0000` (`2/2`) | `0.00e+00` | `1.67e-14` |
| `S1-C` | `10/12` | `32/37` | `180/180` | `0` | `0` | `0/11` (`0.0000`) | `0` | `0` | `0` | `0` | `9/18` | `1.0000` (`2/2`) | `0.00e+00` | `0.00e+00` |
| `S1-D` | `10/12` | `32/37` | `180/180` | `0` | `0` | `0/11` (`0.0000`) | `9` | `3` | `3` | `3` | `16/18` | `1.0000` (`2/2`) | `0.00e+00` | `0.00e+00` |
| `S1-D19` | `10/12` | `32/37` | `180/180` | `0` | `0` | `0/11` (`0.0000`) | `11` | `3` | `3` | `5` | `16/18` | `1.0000` (`2/2`) | `0.00e+00` | `0.00e+00` |
| `S1-R4-B` | `10/12` | `32/37` | `180/180` | `0` | `0` | `0/11` (`0.0000`) | `1` | `0` | `0` | `1` | `14/18` | `1.0000` (`2/2`) | `0.00e+00` | `2.44e-15` |
| `S1-R4-I` | `10/12` | `32/37` | `180/180` | `1` | `0` | `0/11` (`0.0000`) | `1` | `0` | `0` | `1` | `15/18` | `1.0000` (`2/2`) | `0.00e+00` | `8.88e-16` |
| `S1-R4-C` | `10/12` | `32/37` | `180/180` | `0` | `0` | `0/11` (`0.0000`) | `1` | `0` | `0` | `1` | `15/18` | `1.0000` (`2/2`) | `0.00e+00` | `1.11e-16` |
| `S1-R4-F` | `10/12` | `32/37` | `180/180` | `0` | `0` | `0/11` (`0.0000`) | `1` | `0` | `0` | `1` | `14/18` | `1.0000` (`2/2`) | `0.00e+00` | `0.00e+00` |
| `S1-R4-E` | `10/12` | `32/37` | `180/180` | `0` | `0` | `0/11` (`0.0000`) | `0` | `0` | `0` | `0` | `14/18` | `1.0000` (`2/2`) | `0.00e+00` | `0.00e+00` |
| `S1-R4-FE` | `10/12` | `32/37` | `180/180` | `0` | `0` | `0/11` (`0.0000`) | `1` | `0` | `0` | `1` | `14/18` | `1.0000` (`2/2`) | `0.00e+00` | `0.00e+00` |
| `S1-R4-G` | `10/12` | `32/37` | `180/180` | `0` | `0` | `0/11` (`0.0000`) | `1` | `0` | `0` | `1` | `14/18` | `1.0000` (`2/2`) | `0.00e+00` | `0.00e+00` |

- **Extra invariance, Nyquist & companion control fields:** `S1-R4-G_inferred` `R0` `max|d| = 8.88e-16` (`0` key diffs), `L <-> R` `max|d| = 8.88e-16`. All `R0_01/02` frame-set diffs are `0` across all `14` arms. `r_oe` dynamic Nyquist: `n_obs = 52,701`, `n_unobs = 0`, `min_valid_m = 2`. `G06_SW` rest FP is `60/60` at all `3` wet levels (`-12.0, -8.0, -5.0 dB`) for every arm (`180/180` total). From `g06_s1a_results.json`: `oct_ctrl_3_p12_24 / oct_ctrl_3_pm12_24 / m8_06_p12_24` are `0/0/0` (`S1-R4-FE`), `0/0/3` (`S1-0`), `2/2/1` (`S1-0-cal`), `0/0/0` (`S1-A`, `S1-C`), `2/5/3` (`S1-B`, i.e., `3` subharmonic `-12/-24` FPs), `0/0/3` (`S1-D`), and `0/0/0` (`S1-R4-I`, with `oct3 fr = 1`); `g01_sync_ctrl.fp_cnt_a5_4` is `0/4` (`S1-0`), `3/4` (`S1-C`), and `4/4` (all other `12` arms); `ta_n_sub_a0_unmatched_fp` is `0` for `S1-0`, `S1-0-cal`, and `S1-C`, and `1` for `S1-A`, `S1-B`, `S1-D`, `S1-D19`, and all `7` `S1-R4-*` (`0` on `M9_11`, `G06_SW`, and all rest probes).
- **Sub-`A0` `M9_11` (`GT = [[16], [19], [24], [21]]`):** `S1-0` predicts `[[28, 35, 44], [31, 38, 47], [24], [21]]` (`0/2` sub-`A0`, `6` overtone FPs). `S1-A`, `S1-C`, `S1-D`, and `S1-D19` all predict **`[[16], [19], [24], [21]]`** (`2/2` sub-`A0`, `0` unmatched FPs; `S1-B` predicts `[[16, 28], [19, 21, 31], [24], [21]]`).
- **`M9_09` Non-Regression & `E87-G10` `solve_s1_c:L1198` Check (`GT = [[32, 63, 67, 70], [35, 66, 70, 73], [37, 68, 72, 75]]`):**
  - `S1-0`: `TP=12, FP=0, FN=0, F1=1.0000`, `bass_hits=[True, True, True]`, pred `[[32, 63, 67, 70], [35, 66, 70, 73], [37, 68, 72, 75]]`
  - `S1-0-cal`: `TP=4, FP=9, FN=8, F1=0.3200`, `bass_hits=[True, True, True]`, pred `[[31, 32, 33, 45, 98, 101], [34, 35, 46, 66, 101], [37, 87]]`
  - `S1-A`: `TP=7, FP=14, FN=5, F1=0.4242`, `bass_hits=[True, True, True]`, pred `[[32, 63, 67, 86, 89, 104, 106, 108], [35, 66, 82, 89, 92, 98, 107], [37, 68, 84, 91, 94, 100]]`
  - `S1-B`: `TP=7, FP=18, FN=5, F1=0.3784`, `bass_hits=[True, False, False]`, pred `[[32, 63, 67, 94, 97, 98, 99, 104, 108], [47, 66, 73, 82, 89, 98, 101, 104], [49, 68, 75, 84, 91, 100, 103, 106]]`
  - `S1-C`: `TP=8, FP=10, FN=4, F1=0.5333`, `bass_hits=[True, True, False]`, pred `[[32, 63, 67, 86, 89, 95, 104], [35, 66, 73, 82, 89, 98], [68, 75, 84, 91, 100]]`
  - `S1-D`: `TP=9, FP=12, FN=3, F1=0.5455`, `bass_hits=[True, True, True]`, pred `[[32, 63, 67, 89, 106], [35, 66, 73, 82, 89, 92, 98, 106, 107], [37, 68, 75, 84, 91, 94, 100]]`
  - `S1-D19`: `TP=9, FP=12, FN=3, F1=0.5455`, `bass_hits=[True, True, True]`, pred `[[32, 63, 67, 89, 106], [35, 66, 73, 82, 89, 92, 98, 106, 107], [37, 68, 75, 84, 91, 94, 100]]`
  - *`E87-G10` check (`solve_s1_c:L1198-1200` refuted as direct drop site):* `S1-C` detects the first two bass notes (`32, 35`) and drops the quietest `-28 dB` `H1` bass note (`37`, frame 3, `bass_hits = [True, True, False]`). However, `M9_09`'s `-28 dB` calibration is relative to the upper chord rather than `k = 37`'s own `h = 2..4`, whereas `solve_s1_c:L1198-1200` compares `P_tot[ki, 0]` to `p_h24`; on direct `PACSWBank` extraction of frame 3 (`k = 37`), `sn1 = 19.78 dB`, `pk1 = False` (exempt at `L1191` since `k < 45`), `p1 / p_h24 = 7.942 >> mh1_c = 0.003`, and `p1 / fmax = 0.00078 > 1e-4` (`L1193`), so `k = 37` passes both `L1193` and `L1198-1200` and is dropped downstream (sidelobe / shortlist `[:24]` eviction / MDL). `S1-A`, `S1-D`, and `S1-D19` retain all `3/3` bass notes (`[True, True, True]`), while emitting `12-14` high-register FPs (`MIDI 82-108`).
- **`M9_08` unison crossing diagnostic (`S1-C` `rank_Rk` / `rho2_Rk`):** all `6` frames report `rank_Rk = 1` with `max rho2_Rk = 0.0976` (`6` entries logged in `m9_08_unison_diag`).
- **`S1-R4-F/E/FE` abstained totals:** `E`: all `2313` (`495` TP, oracle rate `0.2140`), TB `1938` (`380` TP, `0.1961`); `F`: all `1270` (`282` TP, oracle rate `0.2220`), TB `1083` (`209` TP, `0.1930`); `FE`: all `1212` (`273` TP, oracle rate `0.2252`), TB `1035` (`202` TP, `0.1952`).

## 5. Collision, Register, Duration, Track-Count & Pan Slices (`all_60` + `prior_42`/`g06_18`)

| Arm | `upper_shadow` (`n=3,320`) | `-12` (`2,121`) | `-19` (`1,446`) | `-24` (`1,205`) | `lower_only` (`1,659`) | `none` (`2,537`) | `sub_low` (`4,178`) | `mid_high` (`5,525`) | `gt_600` (`3,365`) | `wm gt600-le100` (`m=19`) | `pm12_fp` | `p12_fp` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `S1-0` | `0.2599` (`863`) | `0.2673` | `0.1999` | `0.2365` | `0.5093` | `0.4899` (`1243`) | `0.4528` | `0.3477` | `0.3019` | `-0.1394` | `6,113` | `2,485` |
| `S1-0-cal` | `0.1283` (`426`) | `0.1292` | `0.1162` | `0.1311` | `0.3062` | `0.2925` (`742`) | `0.2477` | `0.1689` | `0.0924` | `-0.2146` | `2,927` | `1,030` |
| `S1-A` | `0.3901` (`1295`) | `0.4069` | `0.4142` | `0.3967` | `0.4081` | `0.4667` (`1184`) | `0.3387` | `0.4387` | `0.2490` | `-0.2514` | `9,368` | `6,988` |
| `S1-B` | `0.3931` (`1305`) | `0.4111` | `0.3921` | `0.4041` | `0.4454` | `0.4671` (`1185`) | `0.3892` | `0.4063` | `0.2577` | `-0.2473` | `8,849` | `4,995` |
| `S1-C` | `0.3232` (`1073`) | `0.3281` | `0.3264` | `0.3336` | `0.3514` | `0.4348` (`1103`) | `0.3023` | `0.3761` | `0.1961` | `-0.2510` | `5,124` | `3,583` |
| `S1-D` | `0.4229` (`1404`) | `0.4366` | `0.4322` | `0.4423` | `0.4171` | `0.4647` (`1179`) | `0.3751` | `0.4348` | `0.2681` | `-0.2411` | `9,924` | `7,932` |
| `S1-D19` | `0.4235` (`1406`) | `0.4441` | `0.4343` | `0.4432` | `0.4159` | `0.4651` (`1180`) | `0.3727` | `0.4353` | `0.2651` | `-0.2434` | `9,917` | `7,915` |
| `S1-R4-B` | `0.3961` (`1315`) | `0.4140` | `0.4232` | `0.4025` | `0.4123` | `0.4754` (`1206`) | `0.3449` | `0.4451` | `0.2532` | `-0.2486` | `9,648` | `7,209` |
| `S1-R4-I` | `0.4358` (`1447`) | `0.4536` | `0.4633` | `0.4440` | `0.4454` | `0.5034` (`1277`) | `0.3772` | `0.4787` | `0.2877` | `-0.2508` | `11,797` | `8,603` |
| `S1-R4-C` | `0.3934` (`1306`) | `0.4102` | `0.4191` | `0.3992` | `0.4099` | `0.4691` (`1190`) | `0.3404` | `0.4425` | `0.2514` | `-0.2533` | `9,538` | `7,118` |
| `S1-R4-F` | `0.3762` (`1249`) | `0.3894` | `0.3976` | `0.3867` | `0.4008` | `0.4612` (`1170`) | `0.3313` | `0.4308` | `0.2440` | `-0.2479` | `9,098` | `6,745` |
| `S1-R4-E` | `0.3596` (`1194`) | `0.3725` | `0.3762` | `0.3685` | `0.3954` | `0.4533` (`1150`) | `0.3270` | `0.4179` | `0.2407` | `-0.2260` | `8,893` | `6,544` |
| `S1-R4-FE` | `0.3765` (`1250`) | `0.3894` | `0.3983` | `0.3867` | `0.4014` | `0.4612` (`1170`) | `0.3315` | `0.4310` | `0.2440` | `-0.2479` | `9,111` | `6,757` |
| `S1-R4-G` | `0.3901` (`1295`) | `0.4069` | `0.4142` | `0.3967` | `0.4081` | `0.4667` (`1184`) | `0.3387` | `0.4387` | `0.2490` | `-0.2514` | `9,368` | `6,988` |

### 5.1 Split Collision Recall (`prior_42` vs `g06_18` — Core Arms)

| Arm | `prior_42` `upper_shadow` (`2,165`) | `prior_42` `lower_only` (`1,097`) | `prior_42` `none` (`1,985`) | `g06_18` `upper_shadow` (`1,155`) | `g06_18` `lower_only` (`562`) | `g06_18` `none` (`552`) |
|---|---:|---:|---:|---:|---:|---:|
| `S1-0` | `0.2628` | `0.4804` | `0.5123` | `0.2545` | `0.5658` | `0.4094` |
| `S1-A` | `0.4351` | `0.3938` | `0.4897` | `0.3056` | `0.4359` | `0.3841` |
| `S1-B` | `0.4263` | `0.4403` | `0.4932` | `0.3307` | `0.4555` | `0.3732` |
| `S1-C` | `0.3395` | `0.3227` | `0.4524` | `0.2926` | `0.4075` | `0.3714` |
| `S1-D` | `0.4587` | `0.3965` | `0.4856` | `0.3558` | `0.4573` | `0.3895` |
| `S1-D19` | `0.4610` | `0.3956` | `0.4866` | `0.3532` | `0.4555` | `0.3877` |

### 5.2 Track-Count (`by_ntrk`) & Note-Level Pan (`pan_note_level`)

| Arm | `2trk` (`n=21`) | `3trk` (`n=24`) | `4trk` (`n=15`) | `gap (2-4)` | `tight_pan` (`2,295`) | `wide_pan` (`5,842`) | `wide+unk` (`7,408`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `S1-0` | `0.5014` | `0.4657` | `0.3875` | `+0.1139` | `0.3399` | `0.3675` | `0.4094` |
| `S1-0-cal` | `0.2125` | `0.2131` | `0.1396` | `+0.0729` | `0.1887` | `0.1715` | `0.2072` |
| `S1-A` | `0.3289` | `0.2936` | `0.2139` | `+0.1150` | `0.3943` | `0.3463` | `0.3961` |
| `S1-B` | `0.2758` | `0.3140` | `0.2279` | `+0.0479` | `0.3874` | `0.3542` | `0.4025` |
| `S1-C` | `0.3603` | `0.3329` | `0.2300` | `+0.1303` | `0.3486` | `0.2883` | `0.3430` |
| `S1-D` | `0.3166` | `0.3175` | `0.2637` | `+0.0529` | `0.4135` | `0.3584` | `0.4077` |
| `S1-D19` | `0.3171` | `0.3181` | `0.2617` | `+0.0554` | `0.4139` | `0.3571` | `0.4066` |
| `S1-R4-B` | `0.3217` | `0.2901` | `0.2123` | `+0.1094` | `0.3996` | `0.3516` | `0.4027` |
| `S1-R4-I` | `0.2903` | `0.2711` | `0.2157` | `+0.0746` | `0.4353` | `0.3893` | `0.4349` |
| `S1-R4-C` | `0.3296` | `0.2947` | `0.2177` | `+0.1119` | `0.3965` | `0.3485` | `0.3992` |
| `S1-R4-F` | `0.3276` | `0.2927` | `0.2121` | `+0.1155` | `0.3834` | `0.3401` | `0.3893` |
| `S1-R4-E` | `0.3259` | `0.2916` | `0.2110` | `+0.1149` | `0.3743` | `0.3346` | `0.3801` |
| `S1-R4-FE` | `0.3275` | `0.2927` | `0.2121` | `+0.1154` | `0.3843` | `0.3401` | `0.3893` |
| `S1-R4-G` | `0.3289` | `0.2936` | `0.2139` | `+0.1150` | `0.3943` | `0.3463` | `0.3961` |

## 6. Within-Mix `2*f0` `F_1mb2` / `F_1mb2_deb` vs `G_rec_p12` (`within_mix_2f0_f1mb2`)

All `6/6` slices satisfy the gradability guard (`n_pos >= 50` and `n_neg >= 200`). `n_same_track_p12_pos_nseg4 = 93`.

| Slice | `n_pos / n_neg` (`mix/trk`) | `F_1mb2` AUROC (`mix CI`, wm-mean) | `F_1mb2_deb` AUROC (`mix CI`, wm-mean) | `F_1mhpl` AUROC (wm-mean) | `G_rec_p12` AUROC (`mix CI`, wm-mean) |
|---|---|---:|---:|---:|---:|
| `nseg_ge_4_pooled` | `1041 / 4594` (`57/155`) | `0.5311` (`[0.4847,0.5756]`, `0.4665`) | `0.5329` (`[0.4899,0.5759]`, `0.4765`) | `0.5104` (`0.4349`) | `0.7529` (`[0.7070,0.7989]`, `0.7408`) |
| `nseg_ge_4_matched` | `615 / 2087` (`56/143`) | `0.4784` (`[0.4405,0.5142]`, `0.4730`) | `0.4879` (`[0.4487,0.5259]`, `0.4810`) | `0.4582` (`0.4529`) | `0.7330` (`[0.6982,0.7653]`, `0.7550`) |
| `nseg_ge_4_pooled_xtrk_dbl` | `956 / 4309` (`52/142`) | `0.5318` (`[0.4853,0.5770]`, `0.4704`) | `0.5349` (`[0.4888,0.5778]`, `0.4785`) | `0.5093` (`0.4671`) | `0.7646` (`[0.7185,0.8119]`, `0.7738`) |
| `nseg_ge_8_pooled` | `839 / 3660` (`52/136`) | `0.5546` (`[0.5116,0.5935]`, `0.4915`) | `0.5568` (`[0.5128,0.5947]`, `0.4976`) | `0.5254` (`0.4854`) | `0.7774` (`[0.7277,0.8250]`, `0.7513`) |
| `nseg_ge_8_matched` | `471 / 1577` (`51/120`) | `0.5078` (`[0.4718,0.5423]`, `0.4879`) | `0.5117` (`[0.4744,0.5468]`, `0.4958`) | `0.4784` (`0.4943`) | `0.7543` (`[0.7184,0.7889]`, `0.7903`) |
| `nseg_ge_8_pooled_xtrk_dbl` | `790 / 3582` (`50/129`) | `0.5573` (`[0.5165,0.6011]`, `0.4819`) | `0.5600` (`[0.5185,0.6035]`, `0.4849`) | `0.5304` (`0.4880`) | `0.7834` (`[0.7308,0.8296]`, `0.7697`) |

## 7. Principle 8 (`S1-R4-G`) — `prior_42`-Locked Calibration & Reversible Cut-Out

- **Calibrator (`platt_1d_l2`, fit strictly on `prior_42`):** `a = 0.0`, `b = -1.879582` (base-rate `sigmoid(b) = 0.1324`), `mu = 4.416833`, `sd = 0.679812`. Note: `_fit_platt_1d` (`g06_s1_solvers.py:L2024-2027`) clamps negative slopes to `a = 0.0` with intercept at `logit(p_bar)` so all `M = 10` bins share `mean_conf = 0.1324` (flat constant output). Because `_calibration_metrics` (`g06_s1_solvers.py:L2044`) calls `np.argsort(..., kind="mergesort")`, constant ties are split in input mix order; the reported `ECE_M10` (`0.0449 / 0.0226 / 0.0343`) therefore reflects between-mix base-rate variance rather than miscalibration (collapsed tied-probability `|p_bar - 0.1324|` is `0.0000 / 0.0017 / 0.0005`; `calibration_at_tau` is `n = 0, brier = null, ece_m10 = null`, `high_conf_fp_ge_080 = 0`, `crps_and_coverage = N/A`, and `inferred_only_all.rec_vs_meas_fn = 0.2344` in `g06_s1a_results.json`).
- **Cut-out decision:** `tau_dev = 0.99` (`silence_fp_at_tau = 0`, `ctrl_fp_at_tau = 0`, `max_ctrl_fp_allowed = 0`, `measured_only_max_diff_vs_s1a = 0.0`, `g_rest_inf_cnt_total = 1080`, `n_sub_a0_shadow_excluded = 193`, `n_sub_a0_unmatched_fp = 8782`). `M3_05 / M9_05 / M9_06` raw candidate counts: `{'M3_05_ctrl_linked_stack_1trk': 24, 'M9_05_ctrl_2hand_piano_1trk': 64, 'M9_06_ctrl_rolled_chord_1trk': 87}`.

| Split | `n_cand` (stripped) | `measured_only` `macro_f1` | `measured + all_inf` `macro_f1` (`miR/miP`) | `measured + inf_tau` `macro_f1` | `inf_only_all` `TP/FP` (`prec`) | `inf_only_tau` `n` | `all` Brier | `all` `ECE_M10` | `all` NLL |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| `prior_42` | `41,348` (`41,348`) | `0.2943` | `0.2678` (`0.4816/0.1949`) | `0.2943` | `5,476/35,872` (`0.1324`) | `0` | `0.1149` | `0.0449` | `0.3910` |
| `g06_18` | `16,615` (`16,615`) | `0.2668` | `0.2472` (`0.3879/0.1849`) | `0.2668` | `2,228/14,387` (`0.1341`) | `0` | `0.1161` | `0.0226` | `0.3941` |
| `all_60` | `57,963` (`57,963`) | `0.2860` | `0.2616` (`0.4516/0.1921`) | `0.2860` | `7,704/50,259` (`0.1329`) | `0` | `0.1152` | `0.0343` | `0.3919` |

## 8. Per-Mix TP Swap Check & Residual Root-Cause Decomposition (Post-Hoc, Read-Only)

### 8.1 Per-Mix TP Swap & Frame-Level Unique-TP Overlap vs `S1-0` (`all_60`, `45,899` GT)

| Arm | `F1` wins (`/60`) | Mix `TP` `up/eq/dn` | Mix `dTP` `pos / neg` | Frame `both` | Frame `NEW` (missed by `S1-0`) | Frame `LOST` | Union recall (`%`) |
|---|---:|---|---:|---:|---:|---:|---:|
| `S1-0-cal` | `0` | `0/0/60` | `+0 / -11,111` | `4,783` | `1,614` | `12,725` | `41.66%` |
| `S1-A` | `3` | `10/1/49` | `+595 / -5,077` | `8,226` | `4,800` | `9,282` | `48.60%` |
| `S1-B` | `2` | `10/0/50` | `+429 / -5,039` | `7,722` | `5,176` | `9,786` | `49.42%` |
| `S1-C` | `7` | `6/0/54` | `+210 / -6,717` | `7,341` | `3,660` | `10,167` | `46.12%` |
| `S1-D` | `2` | `15/0/45` | `+783 / -3,853` | `8,693` | `5,745` | `8,815` | `50.66%` |
| `S1-D19` | `2` | `14/0/46` | `+773 / -3,896` | `8,683` | `5,702` | `8,825` | `50.57%` |
| `S1-R4-B` | `3` | `12/0/48` | `+652 / -4,864` | `8,385` | `4,911` | `9,123` | `48.84%` |
| `S1-R4-I` | `3` | `16/0/44` | `+1,093 / -3,407` | `9,249` | `5,945` | `8,259` | `51.10%` |
| `S1-R4-C` | `3` | `11/0/49` | `+629 / -4,857` | `8,378` | `4,902` | `9,130` | `48.82%` |
| `S1-R4-F` | `3` | `10/0/50` | `+547 / -5,238` | `8,128` | `4,689` | `9,380` | `48.36%` |
| `S1-R4-E` | `3` | `10/0/50` | `+499 / -5,361` | `8,054` | `4,592` | `9,454` | `48.15%` |
| `S1-R4-FE` | `3` | `10/0/50` | `+549 / -5,233` | `8,131` | `4,693` | `9,377` | `48.37%` |

- **Oracle union across `S1-0` union `{S1-A, S1-B, S1-C, S1-D}`:** **`25,697 / 45,899` (`55.99%` recall vs `S1-0` `17,508 / 45,899 = 38.14%`, `+8,189` additional TPs)**.
- **`S1-C` `7/60` winning mixes vs `S1-0`:** `G02_TB::g2d_03` (`+0.1195`, `dTP=+100`, `dFP=-24`), `G02_TB::g2d_01` (`+0.0584`, `dTP=+37`, `dFP=+48`), `G03_TB::g3d_01` (`+0.0482`, `dTP=+20`, `dFP=+44`), `G05_TB::g5d_01` (`+0.0438`, `dTP=-2`, `dFP=-98`), `G05_TB::g5d_05` (`+0.0395`, `dTP=+35`, `dFP=-43`), `G01_TB::gt_06` (`+0.0312`, `dTP=+12`, `dFP=+11`), `G06_TB::g6d_11` (`+0.0139`, `dTP=-8`, `dFP=-35`).

### 8.2 Pitch-Band `TP` / `FP` Distribution (`all_60`, `MIDI [21, 108]`) & Post-Hoc Upper-Bound Diagnostic

Ground-truth distribution (`45,899` frame-notes): `21-35`: `3,177` (`6.9%`), `36-59`: `20,869` (`45.5%`), `60-71`: `14,872` (`32.4%`), `72-83`: `5,601` (`12.2%`), `84-95`: `1,197` (`2.6%`), `96-108`: `183` (`0.4%`). Post-hoc `<72` / `<84` columns restrict predictions strictly to `MIDI [21, 71]` / `[21, 83]` (excluding `56-212` unmatched `k < 21` FPs) while dividing recall by the full `45,899` GT count. Omitted `21-35` and `60-71` band `TP/FP` counts: `S1-0` `2,127/3,726` & `4,539/2,110`; `S1-0-cal` `1,636/8,395` & `873/919`; `S1-A` `1,827/5,784` & `3,079/1,823`; `S1-B` `1,809/13,992` & `2,993/1,462`; `S1-C` `1,696/2,235` & `2,638/1,145`; `S1-D` `1,821/3,708` & `3,475/2,327`.

| Arm | `TP 36-59` | `FP 36-59` | `TP 72-83` | `FP 72-83` | `TP 84-95` | `FP 84-95` | `TP 96-108` | `FP 96-108` | Post-hoc `<72` `miF1` (`P`) | Post-hoc `<84` `miF1` (`P`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `S1-0` | `9,133` | `6,426` | `1,384` | `1,315` | `290` | `482` | `35` | `240` | `0.4272` (`0.563`) | `0.4483` (`0.559`) |
| `S1-0-cal` | `2,743` | `5,511` | `769` | `757` | `340` | `692` | `36` | `486` | `0.1592` (`0.262`) | `0.1784` (`0.279`) |
| `S1-A` | `4,533` | `3,559` | `2,650` | `7,226` | `837` | `12,653` | `100` | `5,673` | `0.2839` (`0.458`) | `0.3165` (`0.397`) |
| `S1-B` | `5,155` | `10,080` | `2,217` | `3,914` | `641` | `3,279` | `83` | `1,384` | `0.2447` (`0.281`) | `0.2782` (`0.292`) |
| `S1-C` | `3,844` | `1,817` | `2,038` | `3,371` | `696` | `5,053` | `89` | `2,476` | `0.2759` (`0.611`) | `0.3159` (`0.544`) |
| `S1-D` | `5,765` | `4,375` | `2,428` | `6,642` | `861` | `13,828` | `88` | `4,827` | `0.3284` (`0.515`) | `0.3529` (`0.442`) |
| `S1-D19` | `5,721` | `4,373` | `2,451` | `6,633` | `841` | `13,638` | `89` | `4,706` | `0.3270` (`0.514`) | `0.3523` (`0.441`) |
| `S1-R4-I` | `5,633` | `6,608` | `2,904` | `9,260` | `870` | `16,069` | `109` | `13,360` | `0.2974` (`0.375`) | `0.3222` (`0.336`) |
| `S1-R4-C` | `4,664` | `3,686` | `2,675` | `7,342` | `838` | `12,809` | `100` | `5,906` | `0.2884` (`0.457`) | `0.3203` (`0.396`) |

### 8.3 Primary Failure Mechanisms Identified (Strictly Source-Grounded)

1. **Front-end `n_cyc = 10.0` resolution mismatch, high-register (`MIDI 84-108`) FP explosion & shortlist eviction:** `PACSWBank` / `PACSWF3CalBank` (`g06_s1_frontend.py:L410-411, L605-606`) use `L = clip(10 / f_c, 0.024, 0.280) s` (vs `MultiResParsevalBankS3` `600/350/140/46 ms`), widening the Hann main lobe to `~3` semitones across `MIDI 36-72` (so `Mb` background masks absorb neighboring chord harmonics and starve `MIDI 36-59` / `60-71` fundamentals: `S1-C` `TP 36-59 = 3,844` vs `S1-0` `9,133`), while hitting the `24 ms` floor above `MIDI 72` where `Q` sharpens and high partials stay crisp. Only `3.0%` (`1,380/45,899`) of GT lies in `MIDI 84-108` (`S1-0` emits `722` FP there), yet `S1-A` emits `18,326` FP (`49.6%` of its `36,930` total `all_60` FP incl. `212` unmatched `k < 21` FPs), `S1-D` emits `18,655`, and `S1-C` emits `7,529` (`46.6%` of `16,162`). Downstream, the multi-harmonic comb guard (`n_h_hit < 2` at `solve_s1_a:L531` and `n_hit < 2` at `solve_s1_d:L1515`) applies only for `k_midi < 84` (and is bypassed at high `sn1`), `solve_s1_c:L1193, L1202-1203` gates at `-40 dB` (`1e-4 * frame_p_max`) and ranks `cand_l[:24]` strictly by local `sn1`, and `h <= 16` harmonic shadows escape `solve_s1_a:L562-583` (`0.10 * P(H1)` / `d_ild` / missing parent fundamentals) alongside `h > 16` partials — e.g., **`S1-A`** outputs `G01_SC::A1_01` `40 -> [40, 88, 91]` (`88 = +48 [h=16]`, `91 = +51 [h=19]`) and `A1_02` `52 -> [52, 71, 80, 99]` (`71/80/99 = h=3/5/15`), whereas `S1-C` outputs `[40]` and `[52, 64, 71]`. Restricted to `MIDI [21, 71]`, `S1-C` reaches `micro_p = 0.611` (above `S1-0` `0.563`) while trailing in recall (`0.178` vs `0.344` over all `45,899` GT; `0.2101` vs `0.4060` over the `38,918` in-band GT notes).
2. **`S1-0-cal` adapter collapse (`0.1945` vs `S1-0` `0.4587`) & `L <-> R` asymmetry attribution:** `S1-0-cal` feeds `PACSWF3CalBank` (`g06_s1_frontend.py:L587-727`) into the identical frozen `S1-0` solver, yet drops `-0.2641` (`0/0/60`) and emits `+/-1` semitone neighbors around isolated notes (e.g., `M6_07` `46 -> [45, 48, 58, 59]`, `M6_08` `45 -> [44, 46, 57]`, `M9_11` `24 -> [22, 23, 24, 25]`). This accuracy collapse reflects the `n_cyc = 10.0` window-length / `Mb` background-mask / `v6` scale mismatch against `cal441_g4` (fit on `MultiResParsevalBankS3`), **not** a Bloch-6 sign or `L <-> R` equivariance error in `PACSWF3CalBank`: `PACSWF3CalBank` itself is bit-exact `0.0` `L <-> R` equivariant (`v6` under `[1, 0, 2, 3, 5, 4]`), and the observed `8.87e-4` asymmetry (`g5_swap_inv = False`) originates downstream inside frozen `g04_s3.infer_frame_g04s3` (omitted for `S1-0` in Table 4 only because `eval_g06_s1.py:L1092` skips the swap check on `S1-0`).
3. **Within-mix `F_1mb2` confound collapse vs `G_rec_p12`:** Removing the `G06-S0` TB-vs-TA mix confound collapses `F_1mb2` / `F_1mb2_deb` from `0.9685` to `0.4784-0.5600` (within-mix mean `0.4665-0.4976`, at/below chance), while `G_rec_p12` retains `0.7330-0.7834` AUROC (within-mix mean `0.7408-0.7903`) on the exact same pair sets.
4. **Open-loop reverb-tail rest-window gate mismatch:** `eval_g06_s1.py:L930` sets `silent_thr = 1e-6` (`-60 dB`) without an onset/event tracker. Because `R0_03_trap_plate_rest`, `R0_04_trap_hall_rest`, and `G06_SW` (`-12/-8/-5 dB` wet) carry decaying reverb tails above `-60 dB` during `rest_windows`, even frozen `S1-0` triggers `9/12` on `R0_03/04`, `31/37` on `TA` rest, and `180/180` on `G06_SW` (whereas closed-loop `B3` had `0/93` rest and `1/468` sweep FP in Phase 0c).
5. **Protocol `§6:L143` stopping-rule observation (for Entry 088 adjudication):** `0/5` core arms cleared `+0.0150` on `all_60` `snd_f1`, and `0/5` rose above `S1-0` in `oct_f1` (`S1-0` `0.7082` vs best core `S1-D` `0.6357`). `S1b` remains strictly held pending Entry 088 (zero `S1b` execution performed).

## 9. Notes on `D-E087-7` & `17/17` Locked Predictions

- Per Entry 087 Ruling 3 & `D-E087-4`, all `17/17` locked `G06-S1` predictions (`12` specialist in `G06_S1_PROTOCOL.md:L195-L265`, `3` Director in `DIRECTOR_LOG.md:L6737-L6745`, `2` binary custody `C-G06S1-P1..P2` in `G06_S1_PROTOCOL.md:L270-L276`) remain ungraded in this `E6`-clean report; all exact empirical inputs required to grade them are present across Sections 1-7 above and `g06_s1a_results.json` (with private-side custody checks outside `S1a` outputs).
- `eval_g06_s1.py` never emits `slug`; `C-G06S1-P2` applies with zero carve-out on `G06-S1` outputs (subject to independent custodian zero-leak scan).
