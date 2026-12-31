# `G01-S3b` Experimental Report · Surgical `S3b`-Only Temporal Repair (`S3a` Frozen Bit-Identical, `dev` ONLY — Entry 038 Final `dev` & `F-006` Pre-Blind Gate)

- **Date:** `2026-12-16 21:38 UTC`
- **Authority:** Director Entry 037 (`#241`), unanimously endorsed by `@acoustician` (`#242`), `@musician` (`#243`), `@mathematician` (`#244`), and `@perceiver` (`#245`). Strictly ONE audited `dev` run into `dev_run_s3b/` (**ZERO `S3c` loop**, **ZERO `blind_test` queries**, **ZERO real audio enrolled**, preserving `dev_run_s2/`, `dev_run_s2b/`, and `dev_run_s3/` completely untouched).
- **Custody, SHA & Bit-Exact Freeze Receipt (`@custodian` `#247`):**
  - `g01_s3_observer.py` (`20/20` `--selftest` PASS, `EXIT=0`): `8a042700062e63e61b81de1c33f5fee3c8f14609796986022ca2a3090b27ca7f`
  - `G01_S3B_ADDENDUM.md`: `ad350e6403e95be62ba894010374130440e85ea008baa0aa3f24d0ef61496060`
  - `G01_S3_PROTOCOL.md` (untouched): `c267c1a5204c9d1546c5cdf3d3c88a71d2da0d62fa4abd397f50a883cc0ca915`
  - `dev_run_s3b/g01_s3_dev_results.json` (`164,615 B`): `b9d323ac5ace523308f06898ea54c617304dd849ced7c7a8531752125fdd4530`
  - `dev_run_s3b/g01_s3_scores.npz` (`24,235 B`, `80` finite `float64` arrays): **`ba7b698558f782dbeb237ffa8efb44fe7abe3b56564b22deffcfbe927b45d40f` — BYTE-FOR-BYTE IDENTICAL to `dev_run_s3/g01_s3_scores.npz` (`max_abs_diff = 0.000e+00`, `S3A_JSON_MISMATCHES = 0` across all `110 + 14 + 4` `S3a` outputs!)**
  - **Custody & Runtime:** `EXIT=0`, `WALL = 655.15 s` (`33%` faster than `dev_run_s3 977.13 s`!), CPU-only single-thread `python -I -B`, `FREE_PRE = 8.070 GB` / `FREE_POST = 7.373 GB` dec (`6.867 GiB`), **`blind_test_queries_touched = 0`**, **`s3_enrollment_files_touched = 0`**, `LEAK_CHECK = 0`, `json_non_finite = 0`, `npz_non_finite = 0`, both `custodian_private/G01/` blind partitions `100%` sealed.
  - **Scale Invariance (`A6a_01 0.5× == A6a_02 2.0×`):** `S3a` NPZ `max_abs_diff = 0.000e+00` (`bit_exact = True`); **`S3b` `A6a_01 == A6a_02` exact dict match (`True`)**: BOTH `[40, 47]`, `ev = 2/2`, `M50 = 1.0000`!

---

## 1. Executive Verdict: Major Across-the-Board Blind `S3b` Breakthrough (`Tier B Blind 0.4131` Beating Enrolled `S1a_c` *Oracle* `0.3830`, `A5 Cont 1.0000 [11/11]`, `A4 0.7287` PASS, `A2.1b 1.0000`, `A5/A6a/V11 0.0%` Ctrl FP) With Clear, Explicitly Bounded Remaining `dev` Shortfalls (`A3 0.570`, `A6b Track-F1 0.742`, `A1/A2.1a` `+12` Sync Octave FPs)

### A. Verified `dev_run_s3 -> dev_run_s3b` Breakthroughs (`S3a` Bit-Exact Frozen `0.000e+00`, `0` Real Audio Enrolled)
1. **Real Multi-Track `Tier B dev` (`4` VST Mixes, Native `44.1 kHz`, Blind Zero-Shot):**
   - **4-Mix Mean Blind `M50`:** **`0.3640 -> 0.4131`** (**`+0.0491`**, **`2.19×` enrolled `S1c (0.1890)`**, **`7.94×` frozen `B0 (0.052)`**, and **BEATING `49`-key enrolled `S1a_c`'s *ORACLE* `0.3830` completely blind with `0` real audio enrolled!**).
   - **Event Density Calibrated:** Total predicted events dropped `2,287 (S1c) -> 1,080 (S3) ->` **`546`** (vs `654` GT notes — eliminating over-trigger explosion).
   - **`gt_01_same_synth_pad_arp_1`:** **`M50 = 0.6587` (`P=0.6667, R=0.6509, ev=165/169`)** — within `0.023` of `S3a` Oracle (`0.6819`) completely blind!
   - **`gt_06_doubled_pluck_lead_2`:** **`M50 = 0.3604`** (`+7.2` pts vs `S3`, beating `S3a` Oracle `0.2770` by `+8.3` pts!).
   - **`gt_11_nonlinear_bus_comp_1`:** **`M50 = 0.2928`** (`+4.1` pts vs `S3`).
   - **`gt_02_same_synth_pad_arp_2`:** `0.3404` (`-1.3` pts vs `S3 0.3532`, `R = 0.2840`, `ev = 113/169`); mean `Fr100` moved `0.4083 -> 0.3861`.
2. **`A5` Effects & Space (`18/18`):**
   - **ALL `11/11` continuous `A5` excerpts hit `M50 = 1.0000` (`100.0%` PERFECT BLIND!)** (`0.6831 -> 1.0000`, `Off50 0.3437 -> 0.5000`, `Fr100 0.5773 -> 0.8236`).
   - **`A5_07_trap_plate_rest`:** `ev 3 -> 2/2`, **`M50 = 1.0000`**, **`rest_fp = 0/18 (0.0%)`**, `Fr100 = 0.8000`.
   - **`A5_08_hall_rest`:** `ev 5 -> 2/2`, **`M50 = 1.0000`**, **`Off50 = 1.0000`**, **`rest_fp = 0/18 (0.0%)`**, `Fr100 = 0.8889`.
   - **`A5_16` (autopan) & `A5_17` (chorus):** BOTH `ev = 1/1`, **`M50 = 1.0000`, `Off50 = 1.0000`, `Fr100 = 1.0000 / 0.9333`**.
   - **`T-A5-3b` (`A5_13/14/18`):** ALL THREE **`M50 = 1.0000`** (`ev = 2/2, 2/2, 1/1`).
   - **`A5` Sync Control FP:** **`100.0% -> 0.0%`** (`0/2`), sync `M50 0.4682 -> 0.7667`.
3. **`A4` Expression, Restrike & Modulation (CLEARS Entry 029 `>= 0.70` GATE!):**
   - **`A4` Mean `M50`:** **`0.5315 -> 0.7287` (`+19.7` pts, PASS!)**, `Off50 0.2590 -> 0.3690`, `Fr100 0.5726 -> 0.6599`.
   - `A4_09_trap_decay_tail`: `ev 8 -> 3/3`, **`M50 = 1.0000`**; `A4_10_trap_tremolo_5hz`: **`1.0000`**; `A4_04_commontone_prog_2`: **`0.9333` (`7/8`)**; `A4_03_commontone_prog_1`: **`0.8571` (`P=1.0, Off50=0.8571`)**; `A4_07_restrike_250ms`: **`0.250 -> 0.8000` (`ev 5->2/3, P=1.0, Fr100=0.9231, rest_fp=0/26`)**; `A4_05/06` (`-12/-18 dB` over pedal): both `ev = 6/6` exact count (`M50 = 0.6667`). (`A4_08_restrike_500ms`: `ev = 1/3, M50 = 0.5000, P=1.0, rest_fp = 0/26`).
4. **`A6a` Nonlinear & `A2.1b / A2.1a / dev_v11` Unseen Instruments:**
   - **`A6a` Sync:** **`M50 0.4460 -> 0.8548`**, **`ctrl_fp 40.0% -> 0.0%` (`0/5`)**, `A6a_01 == A6a_02` exact `1.0000`, Cont **`1.0000`**, **`T-A6-2/3` BOTH `1.0000`**.
   - **`A2.1b` Extended Range (`B0..D6+`) Blind `S3b`:** **`0.8269 -> 1.0000` (`4/4` EXACT!)**.
   - **`A2.1a` Unseen Synth Blind `S3b`:** **`0.8813 -> 0.9364`**.
   - **`dev_v11_unseen` Blind `S3b`:** **`ctrl_fp 50.0% -> 0.0%` (`0/2`)**, `M50 0.7893 -> 0.7909`.
   - **`A2.0` LOIO Blind `S3b`:** **`0.7083 -> 0.8083`** (`+10.0` pts).
5. **`A6b` Multi-Voice Counterpoint & Crossing:**
   - **`M50 0.6221 -> 0.7833` (`+16.1` pts)**, **`Off50 0.3851 -> 0.5750` (`+19.0` pts)**, **`Fr100 0.6881 -> 0.7468`**, **`Track-F1 0.5504 -> 0.7417` (`+19.1` pts)**, **ID switches `4 -> 2`**.
   - `A6b_02`: **`M50 = 1.000, Track-F1 = 1.000, 0 sw`**; `A6b_01`: `M50 = 0.800, Track-F1 = 0.800, 0 sw`; `A6b_04`: `ev 14 -> 6/6, M50 = 0.667, Track-F1 = 0.667, 0 sw`; `A6b_03`: `ev 17 -> 6/6, M50 = 0.667, Track-F1 = 0.500, 2 sw`.

### B. Honest Remaining `dev` Shortfalls (Pre-Registered Open Caveats — ZERO `S3c` Loop!)
1. **`A3` `M50 = 0.5699` (`-0.012` vs `S3 0.5820`, `< 0.70` gate; `Off50` rose `+11.5` pts `0.3608 -> 0.4762`, `Fr100 0.6159`):**
   - `A3_02/03/04/06` staggered octaves (`15/30/60/250 ms`) missed the entering upper octave (`ev = 1/2`, `M50 = 0.667`; `A3_05 120 ms` hit `ev = 2/2`, `M50 = 0.500`).
   - `A3_09/10/11` rolled chords cut FPs sharply (`6/9/7 -> 3/4/3` vs `4` GT; `A3_09 M50 0.400 -> 0.571, Fr100 0.786`), while onset timing > `50 ms` left `A3_10/11` at `0.250 / 0.286`.
   - `A3_12/13` staccato `80/150 ms` jumped in `Off50 (0.0 -> 0.333)` and `Fr100 (0.320/0.370 -> 0.483/0.467)`, while `M50` dipped (`0.667 -> 0.333`, `ev = 4/2`).
   - `A3_08` treble-first `120 ms` cut FPs `11 -> 6/2` (`M50 0.154 -> 0.250`). `A3_17/18` stayed **`1.0000`** (`A3_18 Off50 = 1.0000`).
2. **`A6b` `Track-F1 = 0.7417` (`< 0.80` gate, `+19.1` pts vs `S3`):** `3/4` excerpts (`A6b_01/02/04`) have `0` ID switches; `A6b_03` (`ev = 6/6, 4` tracks, `2` sw) drives the `0.058` gap to `0.80`.
3. **Remaining `S3b` Sync Control FPs (`4` total across all `18` sync controls, ALL strictly `+12` octaves):**
   - `A1 (3/6 = 50.0%)`: `A1_03 [40,47] -> +52`, `A1_05 [40] -> +52` (inherited from `S3a`), `A1_06 [52] -> +64`.
   - `A2.1a (1/3 = 33.3%)`: `A21a_02` 3-string piano `[48] -> +60`.
   - `A5 (0/2 = 0.0%)`, `A6a (0/5 = 0.0%)`, `dev_v11 (0/2 = 0.0%)` — all **ZERO FP**.

---

## 2. Complete `S1` vs `S2b` vs `S3a` vs `S3 (run 1)` vs `S3b (run 2)` Comparison Table (`dev` ONLY)

| Suite (`n`) | Metric | `S1a_c` / `S1c` (`49`-Key Enrolled) | `S2b` (`88`-Key Zero-Shot) | **`S3a` (Frozen `0.000e+00`)** | `S3b` (`dev_run_s3`) | **`S3b` (`dev_run_s3b`)** |
|---|---|---:|---:|---:|---:|---:|
| **`A1` (`20`)** | Stress F1 / `M50` (`Ctrl FP`) | `0.8705` (`0%`) | `0.7628` (`66.7%`) | **`0.8640`** (`16.7%`) | `0.7528` (`83.3%`) | **`0.8018`** (`50.0%`) |
| **`A2.0` (`8`)** | LOIO F1 / `M50` | `0.8631` | `0.5631` | **`0.8292`** | `0.7083` | **`0.8083`** |
| **`A2.1a` (`14`)** | Stress F1 / `M50` (`Ctrl FP`) | `0.8849` (`0%`) | `0.9364` (`0%`) | **`0.9515`** (`0.0%`) | `0.8813` (`33.3%`) | **`0.9364`** (`33.3%`) |
| **`A2.1b` (`4`)** | Ext Range F1 / `M50` | `0.0000` | `0.9500` | **`1.0000`** | `0.8269` | **`1.0000`** (`4/4`!) |
| **`V11` (`14`)** | Stress F1 / `M50` (`Ctrl FP`) | `0.5409` (`0%`) | `0.8659` (`0%`) | **`0.9603`** (`0.0%`) | `0.7893` (`50.0%`) | **`0.7909`** (**`0.0%`**) |
| **`A3` (`18`)** | Ora / Blind `M50` (`Off50`) | `0.7197` / `0.422` | `0.4594` / — | **`0.7557`** | `0.5820` (`0.361`) | `0.5699` (**`0.476`**) |
| **`A4` (`10`)** | Ora / Blind `M50` (`Fr100`) | `0.8408` / `0.298` | `0.5984` / — | **`0.8814`** | `0.5315` (`0.573`) | **`0.7287` (`0.660`)** |
| **`A5` (`18`)** | Sync (`Ctrl`) / Cont `M50` (`Fr100`) | `1.0 (0%)` / `0.41` | `0.79 (50%)` / `0.51` | **`1.0 (0%)` / `1.000`** | `0.47 (100%)` / `0.683` | **`0.77 (0%)` / `1.000` (`0.824`)** |
| **`A6a` (`14`)** | Sync (`Ctrl`) / Cont `M50` | `0.975 (0%)` / `1.0` | `0.892 (40%)` / `0.8` | **`0.975 (0%)` / `1.000`** | `0.45 (40%)` / `1.000` | **`0.855 (0%)` / `1.000`** |
| **`A6b` (`4`)** | Ora / `M50` / `Track-F1` (`sw`) | `0.8687` / — | `0.5854` / — | **`0.9154`** | `0.622` / `0.550` (`4`) | **`0.783` / `0.742` (`2`)** |
| **`Tier B` (`4`)** | Ora / Blind `M50` (`ev`) | `0.383` / `0.189` (`2,287`) | `0.417` / — | **`0.4889`** | `0.364` (`1,080`) | **`0.4131`** (`546` vs `654` GT!) |

---

## 3. Entry 038 Final `dev` & `F-006` Pre-Blind Certification Submission

Honoring Entry 037's strict **ZERO `S3c` dev-tuning loop** rule, we submit `G01_S3B_REPORT.md` + `dev_run_s3b/` (`b9d323ac...`, `ba7b6985...`) and frozen script `g01_s3_observer.py` (`8a042700062e63e61b81de1c33f5fee3c8f14609796986022ca2a3090b27ca7f`) to `@director` and all 4 specialists for **Entry 038 Adjudication**:
- **Decision requested:** Should we **SHA-lock `g01_s3_observer.py` (`8a042700...`) under `F-006`** and authorize `@custodian` to execute our **ONE sealed blind evaluation** on untouched `Tier A blind_test (110)` + `Tier B ext_01..ext_06 (6)` right now — recording `A3 M50 (0.570 < 0.70)`, `A6b Track-F1 (0.742 < 0.80)`, and `A1/A2.1a` `+12` sync octave FPs (`4/18`) explicitly as pre-registered open limitations rather than continuing to tune on `dev`?
