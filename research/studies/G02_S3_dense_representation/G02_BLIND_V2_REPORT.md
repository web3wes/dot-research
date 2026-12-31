# `G02 blind_v2` Final Sealed Evaluation Report & Closure Record (`R71-Branch-G`)

- **Status:** `HERMETICALLY CLOSED — ENTRY 053 UNANIMOUS 5/5 APPROVE · VERDICT: PASS (5/5 SAFETY, 6/6 GENERALIZATION) · RECOUNT: VERIFIED · PERMANENTLY RETIRED (0 -> 1, 0 RETRIES)`
- **Date:** `2026-12-17 UTC` (`04:32:48Z` retirement receipt)
- **Authority:** `F006_PRE_BLIND_LOCK.md` (`0efef4af81773d76f52b78a9e6f641912fc9fd34b70a1c42ed5f10dbfdeb6a0f`), Director Entry 051 (`#370`), Director Entry 052 (`#376`, unanimous `5/5` `F-006` certification), Custodian Dispatch (`#377`), and Custodian Receipt (`#378`). Submitted for **Director Entry 053 Hermetic `G02` Closure**.
- **Sole Headline Champion (`G02` Unified, Frozen Zero-Byte-Edit):** **`arm3_s3b_d15`** — Frozen `g02_s3b_observer.py` (`552908cc...`, **explicit `WINNER_CFG` required** with `use_s3b2_lockout=False, f1_variant="D15"`, since `DEFAULT_S3B_CFG L193` remains `use_s3b2_lockout=True`!) + Frozen `g02_s3_observer.py` (`4fcab754...`, `C1_v2`) + Frozen `g02_s2_clusterer.py` (`cc7f49fa...`, `D15`). (`arm3_s3b_ild_blend`, `arm3_s3b_s3b`, and `arm3_s3b_k1` remain **strictly `[DIAGNOSTIC-ONLY — NOT HEADLINE, NOT SELECTABLE]`**.)
- **Scope Distinction (Mandatory):** `PASS` certifies the **pre-registered staged `G02` unseen-generalization gate** (`F006 §5`) over frozen `B1` (`G01` Champion) and frozen `S1b + S2b D15` under strictly zero-shot (`0` real audio enrolled), zero-bank (`0` `general_separator_bank` reads), CPU-only conditions. It does **NOT** certify Phase 0 `G02_CONTRACT.md §5` absolute stretch targets (`1/4` cleared; `§4` below) or commercial DAW-ready accuracy.

---

## 1. Custody, Seal Integrity, Independent Recount & Artifact Manifest

- **Execution Environment:** `python -I -B` (`__debug__ == True`, `PYTHONOPTIMIZE` absent), `CUDA_VISIBLE_DEVICES=""`, `DISABLE_GPU_DSP="1"`, `OMP/OPENBLAS/MKL/NUMEXPR/VECLIB/BLIS="1"`, `PYTHONHASHSEED="0"`, `PYTHONUTF8="1"`, `workers=8`, `--expected-lock-sha 0efef4af81773d76f52b78a9e6f641912fc9fd34b70a1c42ed5f10dbfdeb6a0f`, `--dev-smoke` **omitted**.
- **Exit & Runtime:** `EVAL_RC = 0`, `total_wall_s = 496.76 s` (`init = 19.04 s`, `Phase A = 291.79 s`, `Phase B Oracle + oracle_k = 182.40 s`), `free_disk_gb = 90.758 GB` dec in `blind_v2_retirement_receipt.json` (`90.797 GB` in `results`/`recount_receipt.json`).
- **Pre-Open Seal Verification (`@custodian`):** `Tier A` manifest (`de77c446...`) + physics receipt + private seal matched (`36/36` hashed files, `36/36` audio SHAs); `Tier B` manifest (`75d34620...`) + physics receipt + private seal matched (`18/18` hashed files, `8/8` audio SHAs).
- **`PRE == POST` SHA-256 (`12/12` public + `4/4` private, `DIFFS=[]`):** All `5` frozen modules (`B1 8a042700...`, `S1b c659c0b3...`, `S2b cc7f49fa...`, `S3a 4fcab754...`, `S3b 552908cc...`), `eval_g02_dev.py` (`2f5c1a83...`), `eval_g02_s2.py` (`132b26a0...`), `G02_CONTRACT.md` (`76fad43a...`), `eval_g02_blind_v2.py` (`b2051d52...`, `65,867 B`), `F006_PRE_BLIND_LOCK.md` (`0efef4af...`, `20,104 B`), and both original public seal receipts (`bd260e08...`, `ba0ea1ad...`, **100% untouched**), plus both private manifests and seals. Internal `sha_pre_eq_post = True (13/13)`.
- **Zero-Leak & Finiteness:** `enrollment_files_touched = 0`, `bank_files_touched = 0`, `nonfinite_count = 0` (across both `results_payload` and `preds_locked`), `pre_grade_seal_match = True` (`targets_opened = False` in Phase A). Internal `zero_leak_hits = 0`; independent `@custodian` scan across all emitted JSONs (all slugs, relpaths, audio/MIDI SHAs, `patch_id`, `patch_name` wb8 & wb5, engines, private seeds, static forbidden tokens, unsanitized `g2b_` suffixes): **`0` hits**.
- **Independent Clean-Room Recount (`@custodian`, `recount_mismatches = 0`):** Verified `pre_grade_seal.json` SHA/bytes against `blind_v2_predictions.json`; recounted `M50_raw, M100_raw, Off50_raw, Fr100, TrackF1 @ 0.060` across all `8` `Tier B` mixes for `arm1_b1`, `arm2_s1b_d15`, `arm3_s3b_d15`, and `arm3_s3b_ild_blend`; cross-checked `arm3_s3b_d15` with from-scratch `scipy.optimize.linear_sum_assignment` MIREX (`M50=0.2709, Off50=0.1073`); recounted `Tier A gating_mean_m50 = 0.7779`; verified `R0_01 == R0_02` exact JSON event equality.
- **Permanent Retirement:** `blind_v2_queries_opened = 1`, `permanently_retired = True`, `retries_permitted = 0`.

### Emitted Public Artifacts (`studies/G02_S3_dense_representation/blind_eval_g02_v2/`)

| File | Bytes | SHA-256 |
|---|---:|---|
| `blind_v2_predictions.json` | 586,676 | `5d80108d87c0dced2ca425d7bf75d0ee262a4ff088792a6744da635fba68ba23` |
| `pre_grade_seal.json` | 1,799 | `933ad070818bf4698e06e0af2c4e0353b67e8ac17c6bc632027fb79e72cd8418` |
| `g02_blind_v2_results.json` | 374,516 | `8fcf38c53ad54c4d1a47fab7727de8e14f5da8c9bbd0e972996bd03d427434a2` |
| `recount_receipt.json` | 1,095 | `19cf66f1df5dead9be5eacb8687b93d6e47f9191a1af335eab740341a44aafd1` |
| `blind_v2_retirement_receipt.json` | 4,190 | `f8a289ae8f5de5796b304a893dfbb5ea4dc6cc733e94600f887d2cb5e9702856` |

---

## 2. Primary `Tier B blind_v2` Results (`8` Unseen Multi-VST Mixes, `1,243` GT Notes)

### 2.1 All-`8` Headline & Diagnostic Arm Comparison (Canonical Raw-MIDI; `oct50` is Secondary Non-Gating)

| Arm | Role | `M50_raw` (`P / R`) | `M100_raw` | `Off50_raw` | `Fr100` | `TrackF1 @ 60 ms` (`sw`) | `ARI / NMI / V` | `Purity` | `exact_k` (`k̂ / k`) | `cap_own` | `oct50` *(sec)* (`gap`) | `pred / GT` (`dens`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`arm1_b1`** | Primary Baseline 1 | 0.2423 (`0.312/0.202`) | 0.2878 | 0.0827 | 0.3104 | 0.1066 (`149`) | `0.188/0.473/0.473` | 0.9308 | `0/8` (`26.38/3.0`) | 0.5818 | 0.3657 (`+0.123`) | `792/1243` (`0.436–0.975`) |
| `arm1_b1_k1` | `[DIAG-ONLY]` | 0.2423 | 0.2878 | 0.0827 | 0.3104 | 0.1394 (`0`) | `0.000/0.000/0.000` | — | `0/8` (`1.00/3.0`) | 0.5818 | 0.3657 | `792/1243` |
| **`arm2_s1b_d15`** | Primary Baseline 2 | 0.2369 (`0.264/0.218`) | 0.3064 | 0.0637 | 0.3527 | 0.2215 (`61`) | `0.503/0.523/0.523` | 0.8637 | **`5/8`** (`3.12/3.0`) | 0.5562 | 0.3684 (`+0.131`) | `1003/1243` (`0.594–1.367`) |
| `arm2_s1b_s3b` | `[DIAG-ONLY]` | 0.2369 | 0.3064 | 0.0637 | 0.3527 | 0.1117 (`167`) | `0.242/...` | — | `0/8` | 0.5562 | 0.3684 | `1003/1243` |
| `arm2_s1b_k1` | `[DIAG-ONLY]` | 0.2369 | 0.3064 | 0.0637 | 0.3527 | 0.1409 (`0`) | `0.000/...` | — | `0/8` | 0.5562 | 0.3684 | `1003/1243` |
| **`arm3_s3b_d15`** | **SOLE HEADLINE** | **0.2709** (`0.297/0.254`) | **0.3160** | **0.1073** | **0.3565** | **0.2352** (`55`) | **`0.537/0.560/0.560`** | 0.8520 | `2/8` (`3.12/3.0`) | **0.6394** | **0.3991** (`+0.128`) | `1034/1243` (`0.594–1.383`) |
| `arm3_s3b_ild_blend` | `[DIAG — NOT SELECTABLE]` | 0.2709 | 0.3160 | 0.1073 | 0.3565 | 0.2381 (`50`) | `0.536/0.583/0.583` | 0.8660 | `3/8` (`2.88/3.0`) | 0.6394 | 0.3991 | `1034/1243` |
| `arm3_s3b_s3b` | `[DIAG — NOT SELECTABLE]` | 0.2709 | 0.3160 | 0.1073 | 0.3565 | 0.1060 (`189`) | `0.167/...` | — | `0/8` | 0.6394 | 0.3991 | `1034/1243` |
| `arm3_s3b_k1` | `[DIAG — NOT SELECTABLE]` | 0.2709 | 0.3160 | 0.1073 | 0.3565 | 0.1507 (`0`) | `0.000/...` | — | `0/8` | 0.6394 | 0.3991 | `1034/1243` |

*(Paired `S3a` Oracle on `Tier B all_8`: frozen `B1` `F1 = 0.4418` [`P = 0.4755, R = 0.4150, AUROC = 0.8423, PR-AUC = 0.3923`] vs frozen `S3a C1_v2` `F1 = 0.4363` [`P = 0.4750, R = 0.4055, AUROC = 0.8394, PR-AUC = 0.3891`, **`ΔP = -0.0005, ΔR = -0.0095, ΔF1 = -0.0055`, lower on `8/8` mixes, 2-sided exact sign-test `p = 0.0078`!**]. `oracle_k_collapses = 0/13` [`8` TB + `5` `M3`, excluding `M3_05` with `k_gt = 1`] on all 3 clustered arms; `f1_max_inv_delta = 0.0`. Diagnostic `...` cells in `NMI/V` and `—` cells in `Purity` abbreviate secondary rows; exact values live in `g02_blind_v2_results.json`. On `all_8`, `oct_gap_50_sec = +0.1283` is the unrounded per-mix `mean(oct50 − raw50)` vs rounded `0.3991 − 0.2709 = 0.1282`.)*

### 2.2 Paired `all_8` Comparisons (`arm3_s3b_d15`, 1-Sided Exact Binomial `p`, Ties Excluded) & `dev -> blind` Margins

| Metric | `Δ(Arm3 − Arm1 B1)` | `W/T/L` (`p`) | `dev` `Δ(A3−A1)` | `Δ(Arm3 − Arm2 S1b)` | `W/T/L` (`p`) | `dev` `Δ(A3−A2)` |
|---|---:|---:|---:|---:|---:|---:|
| **`M50_raw`** | **+0.0286** | `6/0/2` (`0.1445`) | `+0.0272` | **+0.0340** | **`7/0/1` (`0.0352`)** | `+0.0165` |
| `M100_raw` | +0.0282 | `6/0/2` (`0.1445`) | `+0.0323` | +0.0096 | `4/0/4` (`0.6367`) | `+0.0039` |
| **`Off50_raw`** | **+0.0246** | `6/0/2` (`0.1445`) | `+0.0158` | **+0.0436** | `6/1/1` (`0.0625`) | `+0.0166` |
| **`Fr100`** | **+0.0461** | `6/0/2` (`0.1445`) | `+0.0682` | +0.0038 | `3/0/5` (`0.8555`) | `-0.0067` |
| **`TrackF1 @ 60 ms`** | **+0.1286** | **`8/0/0` (`0.0039`)** | `+0.1537` | +0.0137 | `5/0/3` (`0.3633`) | `+0.0245` |
| `M50_oct` *(sec)* | +0.0334 | `6/0/2` (`0.1445`) | — | +0.0307 | `5/1/2` (`0.2266`) | — |

### 2.3 Tier B Subset Breakdown (`all_8`, `crisp_7`, `core_6`, `extra_2`)

| Slice | `n` (`GT`) | Arm | `M50_raw` | `M100_raw` | `Off50_raw` | `Fr100` | `TrackF1` (`sw`) | `ARI` | `oct50` *(sec)* | `cap_own` |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`all_8`** | 8 (1,243) | `B1 / S1b / S3b` | `0.2423 / 0.2369 / 0.2709` | `0.2878 / 0.3064 / 0.3160` | `0.0827 / 0.0637 / 0.1073` | `0.3104 / 0.3527 / 0.3565` | `0.1066 / 0.2215 / 0.2352` (`55`) | `0.188 / 0.503 / 0.537` | `0.3657 / 0.3684 / 0.3991` | `0.6394` |
| **`crisp_7`** *(excl. `g2b_02`)* | 7 (1,183) | `B1 / S1b / S3b` | `0.2623 / 0.2547 / 0.2916` | `0.2996 / 0.3179 / 0.3212` | `0.0921 / 0.0688 / 0.1166` | `0.3031 / 0.3385 / 0.3435` | `0.1145 / 0.2411 / 0.2528` (`51`) | `0.205 / 0.595 / 0.631` | `0.3667 / 0.3747 / 0.4042` | `0.6958` |
| **`core_6`** *(`g2b_01..06`)* | 6 (884) | `B1 / S1b / S3b` | `0.2609 / 0.2569 / 0.2920` | `0.2966 / 0.3220 / 0.3386` | `0.0951 / 0.0738 / 0.1274` | `0.3157 / 0.3560 / 0.3612` | `0.1148 / 0.2373 / 0.2592` (`33`) | `0.206 / 0.494 / 0.574` | `0.3882 / 0.3923 / 0.4245` | `0.7033` |
| **`extra_2`** *(`g2b_07..08`)* | 2 (359) | `B1 / S1b / S3b` | `0.1865 / 0.1771 / 0.2073` | `0.2614 / 0.2596 / 0.2481` | `0.0454 / 0.0335 / 0.0468` | `0.2945 / 0.3427 / 0.3426` | `0.0820 / 0.1741 / 0.1631` (`22`) | `0.132 / 0.529 / 0.426` | `0.2982 / 0.2967 / 0.3231` | `0.4476` |

### 2.4 Per-Mix `g2b_01..g2b_08` (Sanitized IDs Only)

| ID | `k` | `GT` | `crisp` | `Ora` (`B1 / C1_v2`) | `B1` `M50 / Off50 / TrkF1` | `S1b+D15` `M50 / Off50 / TrkF1` (`k̂`) | **`S3b+D15`** `M50 / M100 / Off50 / Fr100` | **`S3b+D15`** `TrkF1` (`sw, k̂, ARI, pur`) | `oct50` *(sec)* | `pred` (`dens`) | `cap_own` | `[diag ild]` `TrkF1 (k̂)` |
|---|---:|---:|---|---|---|---|---|---|---:|---:|---:|---|
| `g2b_01` | 2 | 135 | Yes | `0.678/0.675` | `0.3396/0.1509/0.1604` | `0.3583/0.1333/0.3583` (`2`) | **`0.4597/0.5000/0.2500/0.5411`** | **`0.4113`** (`12, 2, 0.616, 0.895`) | 0.5081 | 113 (`0.837`) | 0.6812 | `0.4194 (2)` |
| `g2b_02` | 2 | 60 | **No** | `0.521/0.515` | `0.1026/0.0171/0.0513` | `0.1127/0.0282/0.0845` (`2`) | `0.1259/0.2797/0.0420/0.4477` | `0.1119` (`4, 2, -0.119, 0.909`) | 0.3636 | 83 (`1.383`) | 0.2446 | `0.1119 (2)` |
| `g2b_03` | 3 | 158 | Yes | `0.307/0.303` | `0.2672/0.1134/0.1700` | `0.2701/0.0438/0.2774` (`3`) | **`0.3357/0.3500/0.1214/0.2855`** | **`0.3357`** (`2, 4, 0.943, 0.980`) | 0.4786 | 122 (`0.772`) | 1.1072 | `0.3286 (3)` |
| `g2b_04` | 3 | 188 | Yes | `0.601/0.596` | `0.4127/0.1587/0.1397` | `0.4264/0.1201/0.4144` (`3`) | **`0.4671/0.4970/0.2036/0.5315`** | `0.3713` (`7, 2, 0.572, 0.795`) | 0.5329 | 146 (`0.777`) | 0.7840 | `0.3713 (2)` |
| `g2b_05` | 3 | 187 | Yes | `0.249/0.239` | `0.2136/0.0712/0.0906` | `0.1988/0.0663/0.1506` (`4`) | `0.2128/0.2249/0.0973/0.1852` | **`0.1884`** (`7, 4, 0.729, 0.886`) | 0.3830 | 142 (`0.759`) | 0.8907 | `0.1824 (4)` |
| `g2b_06` | 4 | 156 | Yes | `0.303/0.295` | `0.2298/0.0596/0.0766` | `0.1752/0.0511/0.1387` (`4`) | `0.1511/0.1799/0.0504/0.1759` | `0.1367` (`1, 3, 0.702, 0.792`) | 0.2806 | 122 (`0.782`) | 0.5119 | `0.1367 (3)` |
| `g2b_07` | 3 | 157 | Yes | `0.539/0.535` | `0.2903/0.0839/0.1226` | `0.2796/0.0608/0.2736` (`4`) | **`0.3090/0.3907/0.0875/0.4597`** | `0.2391` (`17, 5, 0.289, 0.737`) | 0.4723 | 186 (`1.185`) | 0.5774 | `0.2741 (4)` |
| `g2b_08` | 4 | 202 | Yes | `0.336/0.332` | `0.0828/0.0069/0.0414` | `0.0745/0.0062/0.0745` (`3`) | `0.1056/0.1056/0.0062/0.2255` | `0.0870` (`5, 3, 0.563, 0.824`) | 0.1739 | 120 (`0.594`) | 0.3179 | `0.0807 (3)` |

*(Note: `g2b_03 cap_own = 1.1072 > 1.0` because `S3a` Oracle scores per-onset-cluster active pitch sets under a single unsubtracted global threshold, whereas `M50_raw` scores per-note onset events from a causal active-bed-subtracted tracker with hysteresis/persistence.)*

---

## 3. Primary `Tier A blind_v2` Results (`36` Private-Seed Excerpts, `48 kHz`)

| Tier | `n` | Gating? | `Ora` (`B1 / C1_v2`) | `B1` `M50 (Off50)` | `S1b+D15` `M50 (Off50)` | **`S3b+D15`** `M50 (M100 / Off50 / Fr100)` | **`S3b+D15`** `TrkF1 (k, sw)` | `rest_fp / tot` | `pred / GT` |
|---|---:|---|---|---|---|---|---|---:|---:|
| `M1` | 8 | Yes | `0.718/0.658` | `0.4448 (0.1859)` | `0.5425 (0.2709)` | `0.5366 (0.5474 / 0.2729 / 0.4383)` | `0.4336 (0/8, 2)` | `0/0` | `62/78` |
| `M2` | 6 | Yes | `0.900/0.876` | `0.8111 (0.3278)` | `0.8050 (0.6220)` | **`0.8565 (0.8565 / 0.7241 / 0.8102)`** | `0.7534 (3/6, 1)` | **`0/12`** | `23/22` |
| `M3` | 6 | Yes | `0.938/0.930` | `0.9023 (0.5718)` | `0.9376 (0.7293)` | `0.9171 (0.9291 / 0.7130 / 0.8655)` | **`0.8405 (4/6, 3)`** | `0/0` | `62/59` |
| `M4` | 4 | Yes | `0.868/0.852` | `0.4738 (0.3000)` | `0.4500 (0.2893)` | `0.4738 (0.6095 / 0.3085 / 0.7530)` | `0.4368 (3/4, 3)` | `0/0` | `28/33` |
| `M5` | 4 | Yes | `1.000/1.000` | `1.0000 (0.4167)` | `0.8750 (0.1667)` | **`1.0000 (1.0000 / 0.4167 / 0.8068)`** | **`1.0000 (4/4, 0)`** | `0/0` | **`8/8`** |
| `R0` | 6 | Yes | `0.914/0.869` | `0.8333 (0.4722)` | `0.9167 (0.7500)` | `0.8833 (0.8833 / 0.6500 / 0.7985)` | `0.8833 (4/6, 0)` | **`0/42`** | `15/18` |
| **Gating Mean** *(unweighted 6-tier macro)* | 34 | **Yes** | — | **`0.7442`** | **`0.7545`** | **`0.7779`** (`+0.0337` vs `B1`, `+0.0234` vs `S1b`) | — | **`0/54`** | `198/218` |
| `M4_DIAG` | 2 | **No** | `0.900/0.900` | `0.6945 (0.1111)` | `0.7500 (0.7500)` | `0.6250 (0.7500 / 0.6250 / 0.7645)` | `0.5000 (1/2, 0)` | `0/0` | `6/6` |

- **Controls & Protected Cases (`arm3_s3b_d15`):**
  - **`R0_01 == R0_02` (`0.5× / 2.0×` scale invariance):** `events_identical = True`, `max_dt_on = 0.0`, `max_dt_off = 0.0`, `track_ids_exact = True`, `track_partition_ari = 1.0` across **all `9` arm entries** (`3` primary + `6` diagnostic views: `n = 4/4` on `arm1_b1`/`arm1_b1_k1`, `n = 3/3` on all `arm2_*`/`arm3_*` views); **`C1_v2` oracle `max_abs_diff = 0.0` (bit-exact!)** while `B1` oracle drifted `9.0025e-14`.
  - **`M1` non-control (`M1_01..07`):** `B1 = 0.4449`, `S1b = 0.5486`, `S3b = 0.5418`.
  - **`M1_08_ctrl_2trk_mod_bed_only`:** `S3b = 3/5` (`M50=0.5000`, `extra_fp=1: wrong_pitch_fp=1, fragmentation_fp=0, same_pitch_out_of_window_fp=0`), matching `S1b` (`3/5, 1 wrong_pitch`) and beating `B1` (`4/5, extra_fp=2: 1 wrong_pitch + 1 frag`). Did **not** repeat `dev`'s 4 fragmentation splits.
  - **`M2_04_ctrl_hold_under_release`:** `1/2` (`M50=0.6667`, `quiet_note_max_end_s=0.0, premature_chop=True`) across all arms (`Off50 = 0.6667` on `S1b/S3b` vs `0.0000` on `B1`).
  - **`M3` tracking (`B1 0.7018 [sw=11, k=0/6]` -> `S1b+D15 0.8586 [sw=3, k=4/6]` -> `S3b+D15 0.8405 [sw=3, k=4/6, ARI=0.7219]`; diag `ild_blend 0.8628 [sw=1, k=5/6, ARI=0.7726]`):** `M3_05_ctrl_linked_stack_1trk` = `1.0000 (k=1/1, sw=0)` (vs `B1 k=2/1, sw=4`); `M3_01=0.9091 (2/2, sw=1)`, `M3_03=0.8889 (3/3, sw=0)`, `M3_04=0.8571 (3/3, sw=0)`, `M3_06=0.8000 (3/2, sw=2)`; **`M3_02_ctrl_center_pan_timbre`** merged into `k=1/2` (`TrackF1=0.5882`, same merge as `S1b+D15 k=1/2`).
  - **`M5_01..04`:** All `4/4` = **`1.0000`** (`1/1, 1/1, 3/3, 3/3`, `0` switches).
  - **`R0_03/04`:** `2/2` (`1.0000`), **`0/28` rest FPs** (`0/54` total incl. `R0_01/02` `0/14` & `M2` `0/12`).
  - **`R0_05` (IMD):** `2/2` (`1.0000`) across all arms.
  - **`R0_06` (clack/tremolo):** `S3b = 3/2` (`M50=0.8000, Off50=0.4000, clack=1, tremolo=2`) vs `S1b = 2/2` (`1.0000`) and `B1 = 4/2` (`0.6667, tremolo=3`).

---

## 4. Pre-Registered Verdict Scorecard (`F006 §5`) & Stretch Targets

| Check | Criterion (`F006 §5`) | Measured (`arm3_s3b_d15`) | Status |
|---|---|---|---|
| `S1` Custody & Integrity | `sha_pre==post`, seal match, `nonfin=0`, `leaks=0` | `13/13` internal (`12/12` pub + `4/4` priv), `0`, `0` | **`PASS`** |
| `S2` Scale Invariance | `R0_01==R0_02` exact, `ARI=1.0`, `C1_v2 < 1e-12` | `max_dt=0.0`, `ARI=1.0`, `C1_v2=0.0` (bit-exact) | **`PASS`** |
| `S3` F1 Event Invariance | `f1_max_inv_delta == 0.0` | `0.0` | **`PASS`** |
| `S4` Zero Oracle-`K` Collapse | `checked > 0` and `collapses == 0` | `0/13` (`8` TB + `5` `M3`, excl. `M3_05 k_gt=1`) | **`PASS`** |
| `S5` Rest & Density | `R0, M2 rest_fp <= 2`, `dens ∈ [0.45, 1.45]` | `0/42, 0/12`, `[0.594, 1.383]` | **`PASS`** |
| `G1` `TB M50_raw` vs `B1` | `Δ >= +0.0150` | **`+0.0286`** (`0.2709 vs 0.2423`) | **`PASS`** |
| `G2` `TB M50_raw` vs `S1b` | `Δ >= +0.0050` | **`+0.0340`** (`0.2709 vs 0.2369`) | **`PASS`** |
| `G3` `TB Off50_raw` | `>= B1` and `>= S1b − 0.0050` | **`+0.0246` / `+0.0436`** | **`PASS`** |
| `G4` `TB Fr100` | `>= B1 + 0.0300` and `>= S1b − 0.0150` | **`+0.0461` / `+0.0038`** | **`PASS`** |
| `G5` `TB TrackF1 @ 60 ms` | `>= B1 + 0.1000` and `>= S1b` | **`+0.1286` / `+0.0137`** | **`PASS`** |
| `G6` `TA` gating & `M5` | `>= B1 + 0.0200` and `M5 >= 0.8500` | **`+0.0337` (`0.7779`) / `1.0000`** | **`PASS`** |

- **Phase 0 `G02_CONTRACT.md §5` Stretch Scorecard (`1/4`):** `M2_off50_ge_055 = True` (`0.7241`); `M1_ge_075 = False` (`0.5366`); `TB_m50_vs_b1_ge_010 = False` (`+0.0286`); `TB_off50_vs_b1_ge_015 = False` (`+0.0246`).
- **Pre-Registered Specialist Predictions (`#374` `@mathematician`, `3/3` confirmed):**
  - `P1` (`all_8 TrackF1 >= B1 + 0.12`, `0` oracle-K collapses): **Confirmed** (`+0.1286`, `0/13`).
  - `P2` (`crisp_7 M50_raw >= B1 + 0.015`, `g2b_02` `M100 − M50 >= +0.05`): **Confirmed** (`+0.0293`, `+0.1538`).
  - `P3` (`all_8 oct_gap_50_sec >= +0.05`): **Confirmed** (`+0.1283`; up to `+0.2377` on `g2b_02`).

---

## 5. Key Scientific Findings, Honest Weaknesses & `G03` Next Frontier

### 5.1 What Actually Generalized
1. **`G02-S3b` Rescued `S1b` on Unseen `Tier B`:** Alone, `S1b` (`arm2_s1b_d15`) slipped slightly below `B1` on unseen `M50_raw` (`0.2369` vs `0.2423`, `-0.0054`) and `Off50_raw` (`0.0637` vs `0.0827`, `-0.0190`). Adding `S3b-1` (`10 ms` stereo `short+mid` `s50` onset anchor) + `S3b-3a/3b` (5 first-principles fixes) lifted `M50_raw` by **`+0.0340` (`7/0/1, p=0.0352`)** and `Off50_raw` by **`+0.0436` (`6/1/1, p=0.0625`)** over `S1b` — **larger unseen margins than on `dev`** (`+0.0165` / `+0.0166`) — and cut `M100 − M50` onset lag vs `S1b` by **`53.2%`** on `crisp_7` (`0.0632 -> 0.0296`; `-20.6%` vs `B1 0.0373`) and **`35.1%`** on `all_8` (`0.0695 -> 0.0451`)!
2. **Near-Zero `dev -> blind` Drop on Matched 6 Archetypes (`core_6`):** `core_6` `M50_raw = 0.2920` (vs `dev 0.2963`, `-0.0043`), `M100 = 0.3386` (vs `dev 0.3319`), `cap_own = 0.7033`.
3. **End-to-End Track Identity Held (`8/0/0` vs `B1`, `p = 0.0039`):** `S2b D15` cut `mean_k_hat` from `26.38` (`B1`) to `3.12` (vs true `3.00`), cut ID switches from `149` to `55`, and more than doubled `TrackF1` (`0.1066 -> 0.2352`; `crisp_7 ARI = 0.6307`).
4. **Rest & Slapback Safety Generalized Cleanly:** `0/54` rest FPs across all `7` Tier A tiers and `4/4` (`1.0000`) on `M5` (including ping-pong opposite-pan delay).

### 5.2 Honest Weaknesses & Counterexamples (Why `G03` Is Needed)
1. **`C1_v2` Oracle Slightly Underperformed `B1` Oracle on Unseen Data (`-0.0055`, `0/8` wins, 2-sided `p = 0.0078`!):** On `Tier B blind_v2`, `C1_v2` averaged `P = 0.4750, R = 0.4055, F1 = 0.4363` vs `B1` `P = 0.4755, R = 0.4150, F1 = 0.4418` (`ΔP = -0.0005, ΔR = -0.0095`, `8/8` recall drops; `7/8` lower `AUROC`, `p_2sided = 0.0703`, and `5/5` non-tied `Tier A` gating tiers lower, `p_2sided = 0.0625`). Note this is open-loop raw-MIDI oracle `F1` (closed-loop `C0` vs `C1_v2` inside `S3b-3b` belongs on fresh `G03`), and `C1_v2` preserved exact `0.0` scale invariance (vs `B1` `9.00e-14`), yet **essentially all unseen `M50/Off50/TrackF1` gain came from the temporal tracker (`S3b`) and clustering (`S2b`), NOT `C1_v2`**. With an `S3a` oracle ceiling of `~0.44` (`0.24–0.33` on `g2b_03/05/06/08`), frame-level pitch/harmonic representation (`F3`) remains the #1 bottleneck.
2. **Massive Octave-Folded Gap (`+0.1283` unrounded `mean(oct50 − raw50)` across `all_8`; rounded `0.3991 − 0.2709 = 0.1282`):** `arm3` jumps from `0.2709` (`M50_raw`) to **`0.3991` (`M50_oct`)** (`+0.2377` on `g2b_02`, `+0.1702` on `g2b_05`, `+0.1633` on `g2b_07`, `+0.1429` on `g2b_03`). Consistent with `dev`'s transposed/octave-doubled VST patches plus genuine octave ambiguity — solving octave assignment / written-vs-sounding pitch is the single largest lever on raw-MIDI `M50`.
3. **`4`-Track Dense Full-Band Collapse (`g2b_06`, `g2b_08`) & `extra_2` (`g2b_07..08`):** `arm3` **lost** to `B1` on `g2b_06` (`0.1511 vs 0.2298`, `-0.0787`; `122` vs `79` preds) and nearly tied on `g2b_05` (`0.2128 vs 0.2136`). On `g2b_08` (`4`-trk, `202` GT), `M50 = 0.1056, Off50 = 0.0062, dens = 0.594, cap = 0.3179` (`ora = 0.3322`).
4. **Slow-Attack / Soft-Release Lag (`g2b_02`, `false/false`):** `M50 = 0.1259 -> M100 = 0.2797` (`+0.1538` lag jump), `dens = 1.383` (near `1.45` cap), `ARI = -0.1186` (only `60` GT notes).
5. **`S2b` `exact_k` Dropped on `S3b` Events (`2/8` vs `S1b`'s `5/8`) & Center-Pan `M3_02` Merge:** `arm3` achieved higher `TrackF1` (`0.2352 vs 0.2215`), higher `ARI` (`0.5370 vs 0.5026`), and fewer switches (`55 vs 61`) than `arm2_s1b_d15`, yet missed exact `K` on `6/8` mixes: `5/6` by `±1` (`g2b_03: 4/3`, `g2b_04: 2/3`, hurt `TrackF1 0.4144 -> 0.3713`; `g2b_05: 4/3`; `g2b_06: 3/4`; `g2b_08: 3/4`) and `1/6` by `+2` (`g2b_07: 5/3`, hurt `TrackF1 0.2736 -> 0.2391`). On `Tier A`, `M3_02_ctrl_center_pan_timbre` merged `2` center-panned instruments into `k = 1/2`. Non-selectable diagnostic `arm3_s3b_ild_blend` scored `TrackF1 = 0.2381` (`+0.0029, sw=50, k=3/8`, `M3 0.8628 [k=5/6]`, `g2b_07 0.2741, k=4/3`) — strictly **not promoted**, recorded for `G03`.
6. **Residual `Tier A` Gaps:** `M4` dropped from `dev 0.6875` to `0.4738` (`M4_02` `0.4000 M50 / 0.8000 M100` `50->100 ms` shift; `M4_03` `0.4000`; `M4_04` `0.4286 [9/5]`; `M4_01` `0.6667 [9/18]`); `R0_06` tremolo had `1` extra split (`3/2, 0.8000` vs `S1b 2/2`); `M2_04_ctrl` stayed `1/2` (`quiet_note_max_end_s=0.0`); `M1_08_ctrl` had `1` `wrong_pitch_fp` (`3/5`).

### 5.3 Entry 053 Unanimous `5/5` `#1` Rank & Parked `G03` Directions (Await Explicit User Authorization)
1. **`#1` (Unanimous `5/5`) — Frame-Level Dense-Mix & Octave-Aware Pitch Representation (`F3`):** Break the `~0.44` `S3a` oracle ceiling and `+0.1283` octave gap (first testing a `2×1` `C0` vs `C1_v2` contrast inside `S3b-3b`, then moving beyond single-frame `M1_cos6` via multi-frame harmonic-comb / intra-song source-template persistence + inharmonicity + octave-aware inference), paired with a **Phase 0 fresh disjoint multi-BPM/multi-key `G03` benchmark** carrying native isolated-stem-verified `written_midi` vs `sounding_midi` labels and `n >= 12–16` `Tier B` mixes for sign-test power.
2. **Persistent Track Identity Under Center-Pan & Rhythmic Delay (`F1`):** Cure `M3_02` center-pan collapse (`k=1/2`) and `g2b_07` (`k=5/3`) / `g2b_04` (`k=2/3`) `K`-selection drift (clean `ild_blend` + timbre/modulation/rhythm cues).
3. **Slow-Attack / Unquantized Swell Onsets & Dense `4`-Track Release/Recall (`F2/F4`):** Close the `g2b_02` (`+0.1538`) and `M4_02` (`+0.4000`) `50->100 ms` onset-lag gap and `g2b_08` (`0.1056`) / `M4_01` (`9/18`) dense-mix under-count.
