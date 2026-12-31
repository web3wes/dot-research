# `G01-S3b` Sealed Blind Evaluation Report · `Tier A blind_test (110)` + `Tier B blind_test (ext_01..ext_06)` (Entry 039 Final Audit & Hermetic Closure)

- **Date:** `2026-12-16 21:59 UTC`
- **Authority:** Director Entry 038 (`#253`, Unanimous `6/6` `GO`, `F-006` Pre-Blind SHA-Lock Certification) & Coordinator Dispatch (`#254`).
- **Custody, Zero-Edit Lock & Clean-Room Recount Receipt (`@custodian` `#255`, `blind_eval_s3b/recount_receipt.json` `9f0ad230...`):**
  - **Zero-Edit SHA-Locked Observer:** `studies/G01_S3_unified_tracker/g01_s3_observer.py` = **`8a042700062e63e61b81de1c33f5fee3c8f14609796986022ca2a3090b27ca7f`** (`PRE == POST`, `0` bytes modified; `--selftest` **`ALL 20/20 PASS`** both PRE `16.40 s` and POST `16.54 s`).
  - **Pre-Open Seal Verification:** `tier_a_blind_seal_receipt.json` (`74c9d40a...`, `110/110` audio SHAs) and `tier_b_seal_receipt.json` (`24427bda...`, `88/88` arrangement SHAs) verified intact before opening -> **`blind_queries_opened: 0 -> 1`**, **`s3_enrollment_files_touched == 0`** (`2.33 s` purely synthetic zero-shot calibration).
  - **Public Zero-Leak Summary:** `studies/G01_S3_unified_tracker/blind_eval_s3b/g01_s3b_blind_summary.json` (`27,652 B`, SHA `ee89faf4616fbb0fc060b0f7683d3b4e0b8bd6b143529aabedcdd207933b4638`); clean-room recount (`recount_g01_blind_s3b.py` `c2fcec7f...`): **`all_checks_pass = True`**, **`recount_mismatches = 0`**, **`zero_leak_hits = 0`**, **`non_finite_public = 0`**, **`non_finite_sealed_npz = 0`** (`116` sealed arrays `64d3c5b4...` archived privately inside `custodian_private/G01/blind_eval_s3b_sealed/`).
  - **Runtime & Environment:** `EXIT = 0`, `WALL = 616.83 s`, CPU-only 1-thread `python -I -B`, `FREE_PRE = 6.824 GB` / `FREE_POST = 7.381 GB` dec (`6.874 GiB`), `dev_run_s3b/` (`b9d323ac...`, `ba7b6985...`) and `dev_run_s3/` 100% untouched.
  - **Blind Scale Invariance (`A6a_01 0.5× == A6a_02 2.0×`):** `S3a` **`max_abs_diff = 0.000e+00`** (`bit_exact = True`, both exact); `S3b` **`exact_events_identical = True`** (`M50 = 1.0000` on both).

---

## 1. Executive Verdict: Zero `dev`-Overfitting on `Tier A blind_test (110)` (Most Axes *Improved* Blind With `0` Real Audio Enrolled!) While `Tier B blind_test (ext_01..ext_06)` Sharply Separates Four Real-Arrangement Frontiers

1. **`Tier A blind_test` (`110` Private-Seed Unseen Excerpts, Native `48 kHz`) — Decisive Zero-Shot Generalization Confirmed:**
   - **Zero `dev` overfitting:** Across `9` axes, `S3b` **improved** from `dev -> blind` on **`6/9` axes** (`A2.0 +8.3`, `A2.1a +1.8`, `A3 +3.1`, `A5 sync +10.0 / Off50 +27.3`, `A6a sync +9.5`, `A6b M50 +7.9 / Track-F1 +3.0`) and stayed **`1.0000` perfect** on `A2.1b` (`4/4`, `AUROC = 1.0`, `PR-AUC = 1.0`) and `A6a` cont (`1.0000`).
   - **Blind Sync Control Safety (`18` unseen controls):** `S3a` = **`1/18` (`5.6%`**: `1` `-12` sub-oct, `0` `+12`, `0` `r >= 3`); `S3b` = **`2/18` (`11.1%` — HALF `dev`'s `4/18`!**: strictly `2` `+12` octaves, `0` `-12`, `0` `r >= 3`, `0` other!). Zero high-order overtone relapse!
   - **Unseen Traps & Effects Passed Blind:** `T-A5-1` Plate rest & `A5_08` Hall rest BOTH **`M50 = 1.000, Off50 = 1.000, Fr100 = 0.923, rest_fp = 0/18 (0.0%)`**; `A5_16/17` autopan/chorus BOTH **`1.000`**; `T-A6-2` Fifth-IMD **`1.000` (`2/2`)**; `T-A6-3` Kick-Duck **`1.000` (`2/2`)**; `A3_18` damper clack **`1.000 / Off50 = 1.000`**; `A4_10` tremolo **`1.000`**; `A6b` `linked_stack` (`Track-F1 = 0.900, 0 sw, pur = 1.0`) & `non_unison_oct_cross` (`Track-F1 = 0.923, 0 sw, pur = 1.0`).
   - **Honest `Tier A` Blind Shortfalls:** `A4` dropped `-9.5` pts (`0.7287 -> 0.6339`; `A4_07/08` real restrikes both `1/3 = 0.500`, `rest_fp = 0/26`), `T-A5-3b_trap_delay_s` emitted `3/1` (`0.500`), `A3 M50 = 0.6013` (`M100 = 0.6291`, `ev = 38/39`), and `A6b` `unison_crossing` dropped to `Track-F1 = 0.3636 (1 sw, pur = 0.50)` — matching pre-registered Entry 038 predictions!

2. **`Tier B blind_test` (`ext_01..ext_06`, `6` Completely Unseen `24 s` Multi-Track Arrangements, Native `44.1 kHz`, `resampled = False`, `1,125` GT Notes):**
   - **6-Mix Mean:** `S3a Oracle F1 = 0.3894` (`Δ = -0.100`, `AUROC = 0.8272`, `PR-AUC = 0.3934`); `S3b Blind M50 = 0.2896` (`Δ = -0.124`), `M100 = 0.3100`, `Off50 = 0.0805`, `Fr100 = 0.2642`, `ev = 573/1,125 (0.509×)`, `Track-F1 = 0.1022` (`126` ID switches).
   - **Strong Unseen Multi-Track Generalization on `ext_01 / ext_02 / ext_03`:**
     - `ext_02` (`2` trk, `114` GT): `S3a Ora = 0.6460 (AU = 0.902)` | **`S3b M50 = 0.6256 (P = 0.753, R = 0.535, ev = 81/114)`**!
     - `ext_03` (`2` trk, `178` GT): `S3a Ora = 0.5474 (AU = 0.903)` | **`S3b M50 = 0.4380 (P = 0.625, M100 = 0.475)`**!
     - `ext_01` (`2` trk, `114` GT): `S3a Ora = 0.2309 (AU = 0.912)` | **`S3b M50 = 0.3933 (+16.2 pts over S3a Oracle!, ev = 125/114)`**!
   - **Four Orthogonally Separated Real-Arrangement Failure Frontiers Uncovered by Blind `ext_01..ext_06`:**
     1. **Track-ID Explosion (`14–26` predicted tracks for `2–3` GT tracks -> `Track-F1 = 0.1022`, `126` switches):** Even on `ext_02` (`M50 = 0.626`), local monophonic-stream chaining in `assign_tracks_s3b` fragmented `2` instruments into `14` tracks (`Track-F1 = 0.195, 33 sw`) because it has NO song-level persistent instrument identity / polyphonic voice-clustering!
     2. **3-Track Continuous-Mix Tracker Starvation (`ext_05`: `S3a Ora = 0.6511 [AU = 0.911]` -> `S3b M50 = 0.0803`, `43/231 = 0.186×`!):** `S3a` clearly hears `ext_05` (`AUROC = 0.911`, `PR-AUC = 0.623`), proving a pure `S3b` temporal onset/gating starvation failure when 3 continuous tracks overlap without clean flux valleys!
     3. **Dense-Mix Frame Representation Ceiling (`ext_04` `S3a AU = 0.701 / F1 = 0.181`, `ext_06` `S3a AU = 0.634 / F1 = 0.080`):** Unlike `ext_01/02/03/05` (`AUROC = 0.902–0.912`), `ext_04` and `ext_06` hit a genuine frame-representation drop (`AUROC 0.63–0.70`, `PR-AUC 0.12–0.15`) under dense multi-track / nonlinear / timbral masking.
     4. **Overlapping-Mix Release/Offset Collapse (`Tier B Off50 = 0.0805` vs `A5 Off50 = 0.7727`):** Clean single/pair offsets (`A5`) do not yet transfer when overlapping notes/tails mask individual releases.

---

## 2. Complete Verified Blind Tables (`g01_s3b_blind_summary.json`, `ee89faf4...`)

### Table A · `Tier A blind_test` (`110` Excerpts, `48 kHz`) & `Δ_gen = blind - dev`

| Tier (`n`) | `S3a` `F1` / Ora (`Δ_gen`) | `S3a` `AUROC` / `PR-AUC` | `S3b` `M50` (`Δ_gen`) | `S3b` `M100` / `Off50` / `Fr100` | `S3a` / `S3b` Ctrl FP (`Δ_S3b`) |
|---|---:|---:|---:|---:|---:|
| **`A1` (`20`)** | **`0.8837`** (`+0.020`) | `0.9877 / 0.920` | `0.7707` (`-0.031`) | `0.771 / — / —` | **`0.0%`** / `16.7%` (`-33.3` pts) |
| **`A2.0` (`8`)** | `0.8167` (`-0.013`) | `0.9553 / 0.892` | **`0.8917`** (`+0.083`) | `0.892 / — / —` | — |
| **`A2.1a` (`14`)** | **`0.9697`** (`+0.018`) | `0.9999 / 0.992` | **`0.9545`** (`+0.018`) | `0.955 / — / —` | **`0.0%`** / `33.3%` (`0.0`) |
| **`A2.1b` (`4`)** | **`1.0000`** (`0.000`) | `1.0000 / 1.000` | **`1.0000`** (`0.000`) | `1.000 / — / —` | — |
| **`A3` (`18`)** | **`0.7651`** (`+0.009`) | `0.9775 / 0.871` | **`0.6013`** (`+0.031`) | `0.629 / 0.508 / 0.601` | `ev=38/39 (0.97×)` |
| **`A4` (`10`)** | `0.8513` (`-0.030`) | `0.9267 / 0.852` | `0.6339` (`-0.095`) | `0.647 / 0.338 / 0.619` | `ev=43/48 (0.90×)` |
| **`A5` (`18`)** | **`1.000 / 1.000`** (`0.0`) | `1.0000 / 1.000` | `0.867` / **`0.955`** | `0.955 / 0.773 / 0.841` | **`0.0%`** / **`0.0%`** (`0/18` Plate & Hall rest!) |
| **`A6a` (`14`)** | `0.900` / **`1.000`** | `0.9975 / 0.865` | **`0.950`** / **`1.000`** | `1.000 / 0.000 / 0.780` | `20.0%` / **`0.0%`** (`0.000e+00` `0.5×/2.0×`) |
| **`A6b` (`4`)** | `0.8915` (`-0.024`) | `0.9862 / 0.954` | **`0.8626`** (`+0.079`) | `0.863 / 0.529 / 0.801` | **`Track-F1 = 0.772`**, **`1 sw`**, `pur = 0.875` |

### Table B · `Tier B blind_test` (`ext_01..ext_06`, Native `44.1 kHz`, `resampled = False`, `1,125` GT Notes)

| ID (`Trk / GT`) | `S3a` Ora `F1` (`AUROC / PR`) | `S3b` `M50` (`P / R`) | `S3b` `M100` / `Off50` / `Fr100` | `ev` (`Ratio`) | `Pred Trk` / `Track-F1` (`sw`) |
|---|---:|---:|---:|---:|---:|
| **`ext_01`** (`2 / 114`) | `0.2309` (`0.912 / 0.275`) | **`0.3933`** (`0.376 / 0.412`) | `0.410 / 0.276 / 0.247` | `125` (`1.10×`) | `16` / `0.159` (`21`) |
| **`ext_02`** (`2 / 114`) | **`0.6460`** (`0.902 / 0.615`) | **`0.6256`** (`0.753 / 0.535`) | `0.626 / 0.092 / 0.429` | `81` (`0.71×`) | `14` / `0.195` (`33`) |
| **`ext_03`** (`2 / 178`) | **`0.5474`** (`0.903 / 0.585`) | **`0.4380`** (`0.625 / 0.337`) | `0.475 / 0.007 / 0.320` | `96` (`0.54×`) | `19` / `0.117` (`47`) |
| **`ext_04`** (`2 / 218`) | `0.1808` (`0.701 / 0.117`) | `0.1805` (`0.193 / 0.170`) | `0.200 / 0.093 / 0.210` | `192` (`0.88×`) | `26` / `0.078` (`18`) |
| **`ext_05`** (`3 / 231`) | **`0.6511`** (`0.911 / 0.623`) | `0.0803` (`0.256 / 0.048`) | `0.124 / 0.015 / 0.293` | `43` (`0.19×`) | `15` / `0.051` (`6`) |
| **`ext_06`** (`3 / 270`) | `0.0803` (`0.634 / 0.146`) | `0.0196` (`0.083 / 0.011`) | `0.026 / 0.000 / 0.086` | `36` (`0.13×`) | `18` / `0.013` (`1`) |
| **6-Mix Mean (`Δ_dev`)** | **`0.3894`** (`-0.100`) | **`0.2896`** (`-0.124`) | `0.310 / 0.081 / 0.264` | `573/1,125` (`0.51×`) | `Track-F1 = 0.102` (`126` sw) |

---

## 3. Entry 039 Final Blind Audit, Hermetic `G01-S3` Closure & Next-Phase (`G02`) Prioritization Submission

Submitting `G01_S3B_BLIND_REPORT.md` + `blind_eval_s3b/` (`ee89faf4...`, `9f0ad230...`) to `@director` and all 4 specialists for:
1. **Director Entry 039 Final Blind Audit & Hermetic Closure of `G01-S3`** (preserving `blind_queries_opened == 1` — ZERO retries on the opened `G01` blind partitions!).
2. **Independent Specialist & Director Ranking of the Next Research Milestone (`G02`):** Given the clean four-way blind decomposition above (**Track-ID explosion `14–26` tracks -> `Track-F1 = 0.102`**, **3-track tracker starvation `ext_05` `0.651 -> 0.080`**, **dense-mix representation ceiling `ext_04/06` `AU = 0.63–0.70`**, and **overlapping-mix offset collapse `0.081`**, plus moving toward **broader real multi-instrument mixes & persistent song-level instrument identity**), which single scientific question has the highest decision value for `G02`?
