# `G02` Phase 0b Report · Fresh Sealed `G02 blind_v2` Receipts & Empirical `B1` (`8a042700...`) Baseline (`G02 dev` ONLY — Entry 041 Gate)

- **Date:** `2026-12-16 22:55 UTC`
- **Authority:** Director Entry 039 (`#260`), Entry 040 (`#263`), Entry 040a (`#271`), `@custodian` receipts `#273` & `#275`.
- **Archived Frozen Baseline (`B1`):** `studies/G01_S3_unified_tracker/g01_s3_observer.py` = `8a042700062e63e61b81de1c33f5fee3c8f14609796986022ca2a3090b27ca7f` (`0` edits, `0` real audio enrolled, `0` `blind_v2` queries).
- **Host Disk:** `FREE_DISK = 93.585 GB` dec (`87.158 GiB`) after cleanup. Total `G02` footprint (`dev + blind_v2`) = **`231.21 MB`** (`< 300 MB` Entry 039 cap).

---

## 1. Task 1 — 100% Fresh Disjoint `G02 blind_v2` Custody & Overlap Verification (`blind_v2_queries_opened = 0`)

- **`G02_CONTRACT.md` (Entry 040/040a amended):** `76fad43ad196d0bf6064972b6459c3643054239f813f10e21bebc5d0cf7922aa`
- **`build_g02_tier_a.py`:** `31678d92276d25a28ea0b89c938d7cc2d69379e70ad6354a48c957f292f8a1be`
- **`build_g02_tier_b.py`:** `1dae074504a26d9c5286c8d7959006ba84da93ec84c16642d6d3ddcdfb7a20ee`
- **`Tier A-G02 dev` (`36` excerpts, `75.73 MB`, `ALL_PASS=True`):** manifest `a01b0ba0...`
- **`Tier B-G02 dev` (`6` mixes `g2d_01..g2d_06`, `924` GT notes, `33.87 MB`, `136/141` stems qualified, `ALL_PASS=True`):** manifest `809fde34...`
- **`Tier A-G02 blind_v2` (`custodian_private/G02/`, `36` private-seed excerpts, `75.83 MB`, `ALL_PASS=True`, `0` audio SHA overlap vs `dev`):**
  - Public zero-leak seal receipt `benchmarks/G02/tier_a_g02_blind_seal_receipt.json`: **`bd260e0814ee4dce4793196c2b07682575705e5256f0389babfa3331fc2dcfd4`**
- **`Tier B-G02 blind_v2` (`custodian_private/G02/`, `8` mixes `g2b_01..g2b_08`, `1,243` GT notes, `7/8` crisp attack & release, `max_jaccard <= 0.0268`, `45.46 MB`, `ALL_PASS=True`):**
  - **4-Way Overlap (`patch_id / name / midi / audio`):** `g2b vs gt_01..12 = 0/0/0/0`, `g2b vs ext_01..06 = 0/0/0/0`, `g2b vs g02_tier_b_dev = 0/0/0/0`!
  - Public zero-leak seal receipt `benchmarks/G02/tier_b_g02_blind_seal_receipt.json`: **`ba0ea1ade7da6ddc60e3d9fa1cc825d1ff221d221542a3ba7c664a982a024299`**

---

## 2. Task 2 — Empirical `B1` (`8a042700...`) Baseline on `G02 dev` (`f853dcbc...`, `WALL = 807.47 s`, `0` Blind Queries)

**Scale Invariance (`R0_01 0.5× == R0_02 2.0×`, multi-onset 3-track + Plate rest):** `s3a_max_abs_diff = 5.551e-17` (`float64` machine epsilon), **`tracker_events_identical = True`** (`m50 = 0.5000`, `rest_fp = 0/7`).

### Table A · `Tier A-G02 dev` (`36` Excerpts, Native `48 kHz` `<f8` Stereo)

| Tier (`n`) | `S3a` Ora (`AUROC`) | `B1` `M50` (`M100`) | `B1` `Off50` | `B1` `Fr100` | `Track-F1` (`sw`) | Events (`Ratio`) | `rest_fp` | Key Empirical Diagnosis |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`M1` (`8`, `F2`)** | `0.691` (`0.977`) | **`0.476`** (`—`) | **`0.160`** | `0.464` | `0.308` (`13`) | `75/78` (`0.96×`) | `—` | **Binaural collapse:** `M1_01=0.316`, `M1_02=0.235` (vs `Ora 0.621/0.604`)! `M1_08_ctrl`: `1` FP. |
| **`M2` (`6`, `F4`)** | `0.876` (`0.998`) | `0.754` | **`0.401`** | `0.755` | `0.540` (`7`) | `24/22` (`1.09×`) | `0/12` | `M2_01` short-rel-under-pad: `Ora 0.952 -> M50 0.333, Off50 0.000`! `M2_02` handover: `Ora 1.0 -> Off50 0.500`. |
| **`M3` (`6`, `F1`)** | `0.927` (`0.990`) | `0.871` | `0.543` | `0.838` | `0.679` (`11`) | `57/59` (`0.97×`) | `—` | `2` trk -> `4` pred trk; `3` trk -> `5–6` pred trk; `M3_05` linked `1.000` (`2/1` trk). |
| **`M4` (`4`, gating)** | `0.852` (`0.988`) | `0.602` | `0.379` | `0.749` | `0.507` (`3`) | `24/33` (`0.73×`) | `—` | `M4_04` FM+supersaw: `Ora 0.952 -> M50 0.444, Off50 0.000`! `M4_01` 10 nps: `0.667`. |
| **`M4_DIAG` (`2`, non-gating)** | `0.900` (`0.914`) | `0.364` | `0.091` | `0.703` | — | `10/6` | `—` | `M4_05` perc bleed: `0.727 (7/4)`; `M4_06` `±75 ct` glide: `0.000 (Fr100 0.517)`. |
| **`M5` (`4`)** | `1.000` (`1.000`) | `0.950` | `0.350` | `0.807` | `0.950` (`0`) | `7/8` | `—` | `M5_01=1.0`, `M5_02 (ping-pong)=1.0`, `M5_03=0.80 (2/3)`, `M5_04=1.00 (3/3)`. |
| **`R0` (`6`)** | `0.951` (`0.996`) | `0.729` | `0.181` | `0.688` | — | `18/18` | `2/42` | `R0_01/02`: `Ora 0.952 -> 0.500 (Off50 0.000)`; `R0_03=0/14`; `R0_04=2/14`; `R0_06`: clack `1`, **tremolo `4`**! |

### Table B · `Tier B-G02 dev` (`6` Real Multi-VST Mixes, `924` GT Notes, Native `44.1 kHz` Float32)

| Arrangement (`Trk / GT`, Crisp?) | `S3a` Ora (`AUROC`) | `B1` `M50` (`P / R`) | `B1` `Off50` | `cap = M50/Ora` | Events | `Pred Trk` / `Track-F1` (`sw`) |
|---|---:|---:|---:|---:|---:|---:|
| **`g2d_01`** (`2/116`, crisp) | `0.539` (`0.868`) | `0.522` (`0.49 / 0.56`) | `0.434` | `0.97` | `133/116` | `22/2` / `0.410` (`31`) |
| **`g2d_02`** (`2/105`, pad) | **`0.715` (`0.907`)** | **`0.284`** (`0.38 / 0.23`) | **`0.130`** | **`0.40`** | `64/105` | `25/2` / `0.059` (`13`) |
| **`g2d_03`** (`3/169`, crisp) | `0.226` (`0.678`) | `0.168` (`0.22 / 0.14`) | `0.080` | `0.74` | `105/169` | `34/3` / `0.058` (`14`) |
| **`g2d_04`** (`3/165`, crisp) | `0.404` (`0.861`) | `0.218` (`0.25 / 0.19`) | `0.102` | `0.54` | `128/165` | `33/3` / `0.061` (`26`) |
| **`g2d_05`** (`3/212`, crisp) | `0.492` (`0.871`) | `0.268` (`0.38 / 0.21`) | `0.061` | `0.54` | `117/212` | `22/3` / `0.116` (`29`) |
| **`g2d_06`** (`4/157`, crisp) | `0.326` (`0.771`) | `0.154` (`0.20 / 0.13`) | `0.031` | `0.47` | `102/157` | `29/4` / `0.077` (`13`) |
| **6-Mix Mean** | **`0.4503` (`0.8261`)** | **`0.2691`** (`M100 0.300`) | **`0.1397`** (`crisp 0.142`) | **`0.6113`** | `649/924` | `Track-F1 = 0.1302` (`126` sw) |

*Remarkable calibration match vs retired `G01` blind `ext_01..ext_06`:* `AUROC 0.8261 vs 0.8272`, `PR-AUC 0.3865 vs 0.3934`, `M50 0.2691 vs 0.2896`, `Track-F1 0.1302 vs 0.1022` (`126 vs 126` sw!), `Off50 0.1397 vs 0.0805` — **all four `F1–F4` walls are cleanly reproduced on `G02 dev` with `0` blind queries touched!**

*Note on `M2_04`:* `S3a Ora = 0.667 (1/2)` missed the synchronous `-8 dB` `+12` octave `60` at `t=0`, so `max_end = 0.0` is an `S3a` onset miss rather than a premature release chop; `G02-S1` retains `S3a` frozen bit-identical and validates premature-chop safety directly on `M2_02` common-tone `C3` hold + synthetic `--selftest #23` (non-octave quiet hold)!
