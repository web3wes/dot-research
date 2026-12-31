# `G04-S1b` Final Evaluation Report · `S3b-v2` Tracker Chassis (`R71-Branch-G`)

- **Status:** `G04-S1b COMPLETE — PASS (38/38 re-scoped chassis gates on 3/3 core arms) / PARTIAL (dev M50_snd)` · **FINAL RUN OF `G04-S1` (ZERO `S1c` loop per Entry 063 `#480`)** · Submitted for **Entry 064** (`G04-S1` mandatory closure + `G04-S2` protocol authorization).
- **Timestamp:** `2026-12-17T18:36:02Z` (`wall_s = 2585.6 s`, `wall_workers_s = 2582.58 s`, `init max = 21.6 s`, `15` CPU workers, `CUDA_VISIBLE_DEVICES=""`, `DISABLE_GPU_DSP=1`, `1`-thread BLAS, `python -I -B`, `__debug__=True`).
- **Scope:** `dev` ONLY (`288` items: `8` `G04_TB` + `56` `G04_TA` + `72` `G04_SW` + `12` `G03_TB` + `44` `G03_TA` + `6` `G02_TB` + `36` `G02_TA` + `4` `G01_TB` + `50` `G01_TA/A5`; `30` long mixes + `258` short items), `10` arms (`--include-shield` ON, `--include-sweep` ON; `s1b_r4_dk12` skipped per Entry 063 after pre-run trace failed `M7_08`).
- **Sole Official Branch Champion (Unchanged):** Frozen **`B2`** (`g02_s3b_observer.py` `552908cc...`, explicit `WINNER_S3B_CFG`).
- **Strict Pre-Registered Selection Rule Winner (`G04_S1B_ADDENDUM.md §4`, Rule 2):** **`s1b_core_12`** (`R1_v2 + R2a`, `{"use_r1_plate": True, "use_r1_v2": True, "use_r2a_restrike": True}`) — pending Entry 064 custodian audit & Director ruling.

---

## 1. Custody, Integrity & Parity Receipts

| Check | Result |
|---|---|
| `PRE == POST` SHA verification | **`30/30` exact match** (`sha_pre_eq_post = True`; `27` from `S1a` + `G04_S1B_ADDENDUM.md` + `g04_s1a_results.json` + `g04_s1a_events.json`) |
| `7/7` frozen observers (`B1, S1b, S2b, S3a, S3b, G03_S1, G03_S2`) | Zero-byte-edited, verified in `30/30` |
| `6/6` prior seal & retirement receipts (`bd260e08, ba0ea1ad, 01a19524, 242b17c4, f8a289ae, 2436ed36`) | Untouched, verified in `30/30` |
| `G04` public seal receipts (`20014146, 082f1739`) | Untouched, verified in `30/30` (`82/82` `blind_v4` re-hash delegated to `@custodian`) |
| Immutable `G04_S1_PROTOCOL.md` (`v1.2`), `G04_S1A_REPORT.md`, `dev_run_s1a/` | Untouched (`dd28b4a4...`, `195210f5...`, `13b28f8e...`, `d505f26b...`) |
| `blind_v4_queries_opened` / `retired_blind_queries` | **`0` / `0`** |
| `enrollment_files_touched` / `bank_files_touched` | **`0` / `0`** |
| `s1b_0_parity` vs Phase 0b / `G03-S2a` / `S1a` | **`13/13` exact `0.0`** (all float diffs `0.0`, all int diffs `0`) |
| `R0_01 == R0_02` (`0.5×/2.0×` scale invariance) | **`30/30` exact** (`10` arms × `{G04, G03, G02}`: `events_identical=True`, `tracks_exact=True`, `max_dt_on=0.0`, `max_dt_off=0.0`, `ARI=1.0`) |
| `f1_max_inv_delta` / `nonfinite_count` | **`0.0` / `0`** |
| `same_pitch_overlaps` / `nonpos_dur` | **`0` / `0`** across all `10/10` arms |
| `short_lt_40ms` split (`g04` / `non_eof` / tuple subset) | **`0` / `0` / `True`** across all `10/10` arms; sole tuple is pre-existing `("G02_TA::M1_03_3trk_center_m6dB", 58, 2.77, 2.8)` |
| `R2b-i` `n_r2b_pk_sf_cands` | **`0`** across all `10/10` arms × all suites (permanently removed) |
| `g04_s1b_events.json` contents | Strictly `64` `dev` items (`G04_TB`: `8`, `G04_TA`: `56`; `0` blind/sweep IDs) |
| `g04_s1_observer.py` `--selftest` | `PASS 33/33 in 29.82s` (pre-run, `AST top_expr=[]`) |
| `C:` free space (pre / post) | `88.952 GB` / `74.431 GB` (`>= 10.0 GB` hard floor; parallel public Drive staging active during run) |

### Full SHA-256 Registry (`studies/G04_S1_tracker_chassis/`)
- `g04_s1_observer.py` (`159,210 B`): `d5ca22ddf017f5e40de896f02565492bf56a0d4c20d3f860ca282586c024c5c7`
- `eval_g04_s1.py` (`35,829 B`): `a2a7f9400e0877ba9e14a472bcbe239c464dc8cd205d2daf1e6344957a1328ab`
- `G04_S1B_ADDENDUM.md` (`8,183 B`): `7ed424054730b6428a163a84bb7ed753573700536e7e545e7ae956c94c773ab8`
- `dev_run_s1b/g04_s1b_results.json` (`1,047,483 B`): `ba34c955bc5e7ee942db9ba06afbb5053aabf43da002f2c1be34016df1f993da`
- `dev_run_s1b/g04_s1b_events.json` (`891,327 B`): `6a399b5885ad23d6d7e2eb490d7cebb972bb732f20e95596f479eca6b2afc39b`
- `G04_S1_PROTOCOL.md` (`28,340 B`, untouched): `dd28b4a4285925e61354a6e17d91800f4546b110f4f7c6f852938d51a0f2763e`
- `G04_S1A_REPORT.md` (`20,092 B`, untouched): `195210f56f3dac68197564636e93929bf9a4fc55ad69851a02ee46f6a33a0426`

*(Note: `G04-S1a` consolidated errata for immutable `G04_S1A_REPORT.md` remain recorded in `G04_S1B_ADDENDUM.md §1` and `LEARNINGS.md §6o`.)*

---

## 2. Full `10`-Arm Results (`288` Items)

### 2.1 Primary Metrics, Companions & Gate Totals

| Arm | `G04 M50s` | `Off50` | `Fr100` | `TF1` | `med` | `macro4` | `w30` | `TA8` | `Sweep` (`r001/m206`) | `M7_03` | `M7_06` (`tp`) | `M7_07` | `M7_08` (`oct/s`) | `G3 TB` | `G2 TB` | `G1 TB` | `G3 TA7` | Gates |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---|---:|---|---:|---:|---:|---:|---|
| `s1b_0_parity` | 0.2517 | 0.0945 | 0.3835 | 0.2250 | 0.1920 | 0.351025 | 0.327393 | 0.7998 | `6/468` (`2/4`) | 4 | `3 (3)` | 0.4444 | `1/0.04` | 0.2867 | 0.4525 | 0.4132 | 0.7833 | `38/38` |
| `s1b_r1v2` | 0.2517 | 0.0945 | 0.3835 | 0.2250 | 0.1920 | 0.351300 | 0.327833 | 0.8013 | **`1/468` (`0/1`)** | **3** | `3 (3)` | 0.4444 | `1/0.04` | 0.2878 | 0.4525 | 0.4132 | 0.7833 | `38/38` |
| `s1b_r2b_ii` | 0.2517 | 0.0945 | 0.3835 | 0.2250 | 0.1920 | 0.351325 | 0.328027 | 0.7998 | `6/468` (`2/4`) | 4 | `3 (3)` | 0.4444 | `1/0.04` | 0.2880 | 0.4544 | 0.4112 | 0.7833 | `38/38` |
| `s1b_r3v2` | 0.2530 | 0.0942 | 0.3876 | 0.2249 | 0.1924 | 0.350925 | 0.327313 | 0.8005 | `6/468` (`2/4`) | 4 | `3 (3)` | 0.4444 | `1/0.04` | 0.2859 | 0.4527 | 0.4121 | 0.7826 | `38/38` |
| `s1b_r4_sub` | 0.2507 | 0.0939 | 0.3844 | 0.2239 | 0.1920 | 0.351250 | 0.327267 | 0.7934 | `6/468` (`2/4`) | 4 | `3 (3)` | 0.4444 | `2/0.08` | 0.2866 | 0.4512 | 0.4165 | 0.7803 | `36/38` |
| **`s1b_core_12`** | **0.2505** | **0.0933** | **0.3831** | **0.2252** | **0.1941** | **0.351600** | **0.327633** | **0.8048** | **`1/468` (`0/1`)** | **3** | **`6 (6)`** | 0.4444 | **`1/0.04`** | **0.2873** | **0.4515** | **0.4171** | **0.7833** | **`38/38`** |
| `s1b_core_123` | 0.2508 | 0.0970 | 0.3854 | 0.2242 | 0.1945 | 0.351300 | 0.327447 | 0.8055 | `1/468` (`0/1`) | 3 | `6 (6)` | 0.4444 | `1/0.04` | 0.2871 | 0.4513 | 0.4160 | 0.7826 | `38/38` |
| `s1b_core_123_2bii` | 0.2508 | 0.0970 | 0.3854 | 0.2242 | 0.1945 | 0.351625 | 0.327940 | 0.8055 | `1/468` (`0/1`) | 3 | `6 (6)` | 0.4444 | `1/0.04` | 0.2876 | 0.4541 | 0.4140 | 0.7826 | `38/38` |
| `s1b_core_123_r4sub` | 0.2497 | 0.0964 | 0.3862 | 0.2231 | 0.1945 | 0.351475 | 0.327313 | 0.7994 | `2/468` (`1/1`) | 3 | `6 (6)` | 0.4444 | `2/0.08` | 0.2871 | 0.4501 | 0.4190 | 0.7796 | `35/38` |
| `s1b_core_123_2bii_r4sub` | 0.2497 | 0.0964 | 0.3862 | 0.2231 | 0.1945 | 0.351750 | 0.327773 | 0.7994 | `2/468` (`1/1`) | 3 | `6 (6)` | 0.4444 | `2/0.08` | 0.2876 | 0.4528 | 0.4169 | 0.7796 | `35/38` |

**Failing gates (all `3` failures are `R4_sub` arms):**
- `s1b_r4_sub` (`36/38`): `m7_08_nonreg=False` (`2/0.08s`), `ta8_nonreg=False` (`0.7934 < 0.7950`).
- `s1b_core_123_r4sub` & `s1b_core_123_2bii_r4sub` (`35/38`): `m7_08_nonreg=False` (`2/0.08s`), `sweep_ok=False` (`2/468 > 1/468`, re-introducing `SW_r001_st10_w05`), `floor_m50=False` (`0.2497 < 0.2500`).

**Universal `10/10` safety controls (identical across every arm):**
- Dedicated/mixed rest FPs: `G04 0/35` & `0/51`, `G03 0/54`, `G02 0/54`, `G01 0/36`.
- `G01 A5 sync_ctrl`: `0/4`.
- `G04` & `G03` `M6_07/08` octave controls: `0/0` (`oct_halluc_ev=0, other_wrong_pitch_ev=0`).
- `M2_04 Off50 = 0.5000`, `M3_05 k_hat = 1`, `M5_01..04 = 1.0000`, `R0_06 clack=1, trem=2`, `M7_05 = 5` preds (`0.4444`).
- `M7_10 fp_ev = 0` on all `7` non-`R4_sub` arms (`1` on all `3` `R4_sub` arms).
- `octave_doubled_0_p12 = 0/32` across all `10/10` arms.

### 2.2 Density, Counts, Tracking (`ARI` / `exact_k`) & `G03_TB` Companions

| Arm | `d2` | `d3` | `d4` | `all8` | `d2/d4` | `smF` | `G4 TP/pred` (`1485`) | `G4 ARI` | `G4 idsw` | `G4 k` | `G3 ARI` | `G3 idsw` | `G3 k` | `G3 TF1` | `G3 Off50` |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---|---:|---:|---|---:|---:|
| `s1b_0_parity` | 0.9489 | 0.5044 | 0.3747 | 0.5354 | 2.5324 | 0.3872 | `267/795` | 0.4143 | 33 | `4/8` | 0.5386 | 67 | `6/12` | 0.2424 | 0.1149 |
| `s1b_r1v2` | 0.9489 | 0.5044 | 0.3747 | 0.5354 | 2.5324 | 0.3872 | `267/795` | 0.4143 | 33 | `4/8` | 0.5387 | 67 | `6/12` | 0.2434 | 0.1160 |
| `s1b_r2b_ii` | 0.9489 | 0.5044 | 0.3747 | 0.5354 | 2.5324 | 0.3872 | `267/795` | 0.4143 | 33 | `4/8` | 0.5364 | 69 | `6/12` | 0.2433 | 0.1170 |
| `s1b_r3v2` | 0.9532 | 0.5019 | 0.3703 | 0.5333 | 2.5741 | 0.3827 | `268/792` | 0.3891 | 37 | `4/8` | 0.4546 | 67 | `6/12` | 0.2410 | 0.1169 |
| `s1b_r4_sub` | 0.9617 | 0.5044 | 0.3747 | 0.5374 | 2.5666 | 0.3872 | `267/798` | 0.4143 | 33 | `4/8` | 0.5386 | 67 | `6/12` | 0.2422 | 0.1148 |
| `s1b_core_12` | 0.9617 | 0.5207 | 0.3747 | 0.5461 | 2.5666 | 0.3927 | `268/811` | **0.4243** | 34 | `4/8` | **0.5447** | **57** | `3/12` | **0.2452** | 0.1180 |
| `s1b_core_123` | 0.9617 | 0.5181 | 0.3703 | 0.5434 | 2.5971 | 0.3883 | `268/807` | 0.3989 | 38 | `4/8` | 0.4806 | 58 | `3/12` | 0.2435 | 0.1219 |
| `s1b_core_123_2bii` | 0.9617 | 0.5181 | 0.3703 | 0.5434 | 2.5971 | 0.3883 | `268/807` | 0.3989 | 38 | `4/8` | 0.4780 | 59 | `3/12` | 0.2434 | 0.1232 |
| `s1b_core_123_r4sub` | 0.9745 | 0.5181 | 0.3703 | 0.5455 | 2.6317 | 0.3883 | `268/810` | 0.3989 | 38 | `4/8` | 0.4806 | 58 | `3/12` | 0.2435 | 0.1219 |
| `s1b_core_123_2bii_r4sub` | 0.9745 | 0.5181 | 0.3703 | 0.5455 | 2.6317 | 0.3883 | `268/810` | 0.3989 | 38 | `4/8` | 0.4780 | 59 | `3/12` | 0.2434 | 0.1232 |

### 2.3 Per-Mix `G04_TB` (`M50_snd`) & Paired WTL (`n=8`)

| Arm | `g4d_01` | `g4d_02` | `g4d_03` | `g4d_04` | `g4d_05` | `g4d_06` | `g4d_07` | `g4d_08` | WTL vs `s0` (`mean_diff`) | WTL vs `B2` (`mean_diff`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `s1b_0_parity` | 0.5247 | 0.2768 | 0.1312 | 0.2529 | 0.5744 | 0.0932 | 0.1019 | 0.0588 | — | `4/0/4 (+0.0285)` |
| `s1b_r1v2` | 0.5247 | 0.2768 | 0.1312 | 0.2529 | 0.5744 | 0.0932 | 0.1019 | 0.0588 | `0/8/0 (0.0000)` | `4/0/4 (+0.0285)` |
| `s1b_r2b_ii` | 0.5247 | 0.2768 | 0.1312 | 0.2529 | 0.5744 | 0.0932 | 0.1019 | 0.0588 | `0/8/0 (0.0000)` | `4/0/4 (+0.0285)` |
| `s1b_r3v2` | 0.5152 | 0.2768 | 0.1312 | 0.2536 | 0.5846 | 0.0932 | 0.1026 | 0.0664 | `4/3/1 (+0.0012)` | `4/0/4 (+0.0297)` |
| `s1b_r4_sub` | 0.5247 | 0.2768 | 0.1312 | 0.2529 | 0.5657 | 0.0932 | 0.1019 | 0.0588 | `0/7/1 (−0.0011)` | `4/0/4 (+0.0274)` |
| `s1b_core_12` | 0.5247 | 0.2768 | 0.1354 | 0.2529 | 0.5556 | 0.0976 | 0.1019 | 0.0588 | `2/5/1 (−0.0013)` | `4/1/3 (+0.0272)` |
| `s1b_core_123` | 0.5152 | 0.2768 | 0.1354 | 0.2536 | 0.5584 | 0.0976 | 0.1026 | 0.0664 | `5/1/2 (−0.0010)` | `4/1/3 (+0.0275)` |
| `s1b_core_123_2bii` | 0.5152 | 0.2768 | 0.1354 | 0.2536 | 0.5584 | 0.0976 | 0.1026 | 0.0664 | `5/1/2 (−0.0010)` | `4/1/3 (+0.0275)` |
| `s1b_core_123_r4sub` | 0.5152 | 0.2768 | 0.1354 | 0.2536 | 0.5500 | 0.0976 | 0.1026 | 0.0664 | `5/1/2 (−0.0020)` | `4/1/3 (+0.0265)` |
| `s1b_core_123_2bii_r4sub` | 0.5152 | 0.2768 | 0.1354 | 0.2536 | 0.5500 | 0.0976 | 0.1026 | 0.0664 | `5/1/2 (−0.0020)` | `4/1/3 (+0.0265)` |

### 2.4 Key `G04_TB` Slice Comparison (`M50_snd / Off50_snd / density_micro`)

| Slice | `s1b_0_parity` | `s1b_core_12` | `s1b_core_123` | `s1b_core_123_2bii` |
|---|---|---|---|---|
| `all_8` | `0.2517 / 0.0945 / 0.535` | `0.2505 / 0.0933 / 0.546` | `0.2508 / 0.0970 / 0.543` | `0.2508 / 0.0970 / 0.543` |
| `native_s0` | `0.2964 / 0.0931 / 0.544` | `0.2974 / 0.0931 / 0.551` | `0.2953 / 0.0924 / 0.551` | `0.2953 / 0.0924 / 0.551` |
| `varispeed_s_ne0` | `0.2071 / 0.0959 / 0.525` | `0.2035 / 0.0936 / 0.541` | `0.2063 / 0.1017 / 0.535` | `0.2063 / 0.1017 / 0.535` |
| `short_med_rel_T` | `0.3673 / 0.1693 / 0.766` | `0.3637 / 0.1670 / 0.785` | `0.3620 / 0.1729 / 0.785` | `0.3620 / 0.1729 / 0.785` |
| `short_med_rel_F` | `0.1362 / 0.0197 / 0.387` | `0.1372 / 0.0197 / 0.393` | `0.1395 / 0.0212 / 0.388` | `0.1395 / 0.0212 / 0.388` |
| `crisp_rel80_T` | `0.0932 / 0.0287 / 0.567` | `0.0976 / 0.0348 / 0.612` | `0.0976 / 0.0348 / 0.612` | `0.0976 / 0.0348 / 0.612` |
| `tight_pan` | `0.1166 / 0.0127 / 0.400` | `0.1187 / 0.0126 / 0.411` | `0.1190 / 0.0127 / 0.406` | `0.1190 / 0.0127 / 0.406` |
| `2trk` | `0.5495 / 0.2896 / 0.949` | `0.5402 / 0.2821 / 0.962` | `0.5368 / 0.2938 / 0.962` | `0.5368 / 0.2938 / 0.962` |
| `3trk` | `0.1508 / 0.0308 / 0.504` | `0.1529 / 0.0323 / 0.521` | `0.1531 / 0.0323 / 0.518` | `0.1531 / 0.0323 / 0.518` |
| `4trk` | `0.1559 / 0.0267 / 0.375` | `0.1559 / 0.0267 / 0.375` | `0.1600 / 0.0297 / 0.370` | `0.1600 / 0.0297 / 0.370` |

---

## 3. Component-Level Causal Diagnosis

1. **`R1_v2` (CONFIRMED — `6/468 -> 1/468`, `r001 = 0/252`, `M7_03 = 3/3`):**
   - Eliminated `SW_r001_st10_w05` (`1/7 -> 0/7`, `n_r1b_i_vetoes = 2` on `G04_SW`) alongside `SW_m206_st10_w08` (`3/6 -> 0/6`) and `SW_r001_st03_w05` (`1/7 -> 0/7`).
   - Sole surviving sweep FP is **`SW_m206_st03_w05` (`1/6`, `m50=1.0, n_pred=3`)**, matching the pre-run trace (`G04_S1B_ADDENDUM.md §2a`): 2-frame smoothed `disp_2f` dropped `disp_min` to `0.021`, and `vr[t=93] = 0.1370` fell `0.003` below the locked Entry 063 `0.14` floor (kept verbatim; fires `t=95 = 1.91 s`, `10 ms` past `1.90 s`).
   - **Zero `G04_TB` event regressions:** `s1b_r1v2` vs `s1b_0_parity` has `n_r1a_hits = 1` on `G04_TB` with **`0/8` event diffs** in `g04_s1b_events.json` (`0/8/0` ties), and **`1/56` event diff** on `G04_TA` (`M7_03` `4 -> 3`, removing `(57, 0.9448, 1.03)`). On `SHIELD`, `G03_TB` improved `0.2867 -> 0.2878 (+0.0011)` (`tp 453 -> 455`, `n_r1a_hits=21, n_r1b_ii_vetoes=1`).
2. **`R2a` (CONFIRMED VERBATIM — `M7_06 = 6/6 [tp=6]`):**
   - Recovered all `6/6` staccato restrikes on `M7_06` (`M50 0.667 -> 1.000`, `~155 ms` IOI: `[0.1995..0.3545..0.5098..0.6645..0.8198..0.9746..1.11]`), lifting `G04_TA M7` `0.7864 -> 0.8261` and `TA8` `0.7998 -> 0.8048` (`+0.0035` over `r1v2`).
   - Preserved known tradeoff: `g4d_05` dropped `0.5744 -> 0.5556` (`4/4` bass-pitch-change splits, Entry 063 `#477`; `h1`-jump guard deferred to `G05`), driving `G04_TB` `0.2517 -> 0.2505 (−0.0012)` while improving `g4d_03` (`+0.0042`), `g4d_06` (`+0.0044`), median (`0.1920 -> 0.1941`), `G01_TB` (`0.4132 -> 0.4171`), and `G03_TB` (`TF1 0.2424 -> 0.2452`, `ARI 0.5386 -> 0.5447`, `idsw 67 -> 57`), while dropping `G03_TB exact_k` **`6/12 -> 3/12`** (`pred 1416 -> 1460`, `tp 453 -> 460`).
3. **`R2b-ii` (CLEAN ISOLATED — `0` `G04` Event Diffs, Safe on `A5` & `M7_08`):**
   - Retiring `R2b-i` (`sf_key`) completely eliminated both `S1a` safety failures: `G01 A5 = 0/4`, `M7_08 = 1/0.04s`, `0` rest FPs.
   - Despite `n_r2b_anov_adds = 69` (`G04_TB`), `19` (`G04_TA`), `40` (`G04_SW`), `359` (`SHIELD`), `s1b_r2b_ii` produced **`0/64` event diffs** on `G04` and `0` change on `G04_SW` (`s1b_core_123_2bii` vs `s1b_core_123` is likewise `0/64` identical on `G04`).
   - On `SHIELD`, `s1b_r2b_ii` shifted `G03_TB` `0.2867 -> 0.2880 (+0.0013)` (`20%` of `S1a` `R2b`'s `+0.0064`), `G02_TB` `0.4525 -> 0.4544 (+0.0019)`, and `G01_TB` `0.4132 -> 0.4112 (−0.0020)`.
   - Confirms **`100%` of `S1a` `R2b`'s `G04` delta (and both safety bugs) came from retired `R2b-i`**, and `4trk` starvation (`d4 = 0.3747`) is an upstream `G04-S2` representation/solver limit (not `cand_set`).
4. **`R3a_v2/R3b` (`r3a_rise_fac = 1.05` — MIXED `Off50/Fr100` vs `ARI` Tradeoff):**
   - `M7_05` remained `5` events (`(61, 0.49, 0.55)` = `60 ms` blip vs parity `40 ms` `(61, 0.49, 0.53)`), matching the pre-run trace (`h1/prev = 0.950 < 0.96` at `t=27`).
   - Solo `s1b_r3v2` lifted `G04_TB` `0.2517 -> 0.2530 (+0.0012` unrounded `WTL 4/3/1`), `Fr100` `0.3835 -> 0.3876`, `M1_08 fp` `4 -> 3`, and in `s1b_core_123` vs `s1b_core_12` lifted `G04_TB Off50` `0.0933 -> 0.0970 (+0.0037)`, `Fr100` `0.3831 -> 0.3854 (+0.0023)`, `TA8` `0.8048 -> 0.8055` (`M1_08 +0.0455`, `M6_04 +0.0368`, `M3_04 −0.0295`), `G04_TB M50_snd` `0.2505 -> 0.2508 (+0.0003)`, `4trk` `0.1559 -> 0.1600`, `G03_TB Off50` `0.1180 -> 0.1219`.
   - **Exposed regression (`ARI`):** `s1b_r3v2` dropped `G04_TB ARI` `0.4143 -> 0.3891 (−0.0252)` and `G03_TB ARI` **`0.5386 -> 0.4546 (−0.0840)`**; in `s1b_core_123`, `G04_TB ARI` dropped `0.4243 -> 0.3989 (−0.0254)` and `G03_TB ARI` dropped **`0.5447 -> 0.4806 (−0.0641)`**, with `G04_TB idsw` `34 -> 38`, `d2/d4` `2.5666 -> 2.5971`, and `smF` `0.3927 -> 0.3883`.
5. **`R4_sub` (FALSIFIED / REJECTED — `36/38` solo, `35/38` in combos):**
   - `proxy_summary` verified symmetric `async_nov_forwarded = 0` (`~1,155–1,162` dropped) and `async_sub_forwarded = 126–128` (`0` dropped).
   - **Exact mechanism split exposed:** Dropping generic `async_novelty` **lost** `M7_07` (`0.600 -> 0.4444`, `3` preds, missing `49`), proving `S1a`'s `M7_07` gain came from generic `async_novelty`, **not** `async_sub_witness`. Meanwhile `async_sub_witness` alone **retained** both `M7_08` (`2/0.08s`, emitting `(63, 0.69, 0.73)`) and `M1_04` (`6 -> 11`, `Fr100 0.4229 -> 0.5970`, `M50 0.7500 -> 0.5714`), hurt `12/13` changed `G04_TA` items (only `M6_01` rose `0.5714 -> 0.8571`), added `M7_10 fp = 1`, dropped `TA8` `0.7998 -> 0.7934`, and in combos dropped `G04_TB` `0.2508 -> 0.2497 (< 0.2500)` and re-opened `SW_r001_st10_w05` (`sweep 1 -> 2/468`; `n_r1b_i_vetoes 2 -> 1`, `n_r3b_merges 0 -> 1`). Defer octave/sub-witness admission to `G04-S2` upstream representation (`F3-NMF + g(f)` + `F3(A)` `use_a` fix).

---

## 4. Pre-Registered Selection Rule Application (`G04_S1B_ADDENDUM.md §4`)

- **Eligible pool (`100%`-passing `38/38` full-chassis arms with `use_r1_plate=True` and `use_r2a_restrike=True`):** `s1b_core_12`, `s1b_core_123`, `s1b_core_123_2bii`. *(Note: `s1b_r1v2` passed `38/38` only under the ablation-relaxed `m7_06_ok >= 3` rule when `use_r2a_restrike=False`; it scored `M7_06 = 3/6`, below the full-chassis `>= 5/6 [tp>=5]` gate, and is excluded by the pre-registered header.)*
- **Step 1 (lowest `sweep rest_fp`):** All `3` tie at **`1/468`** (`SW_m206_st03_w05`).
- **Step 2 (highest `G04 TB M50_snd`, requiring `>= +0.0015` over a simpler strictly-nested passing subset; else simpler wins):**
  - `s1b_core_12 ⊂ s1b_core_123 ⊂ s1b_core_123_2bii` (strictly nested flag sets in `eval_g04_s1.py:44–46`).
  - `s1b_core_123` (`0.2508`, mean-of-8 `0.250750`) − `s1b_core_12` (`0.2505`, mean-of-8 `0.250463`) = **`+0.0003` (`+0.000288`) < `+0.0015`**.
  - `s1b_core_123_2bii` (`0.2508`, mean-of-8 `0.250750`) − `s1b_core_12` (`0.2505`, mean-of-8 `0.250463`) = **`+0.0003` (`+0.000288`) < `+0.0015`**.
  - **Strict Rule 2 Winner:** **`s1b_core_12`** (`R1_v2 + R2a`, fewest flags, highest `G04_TB ARI 0.4243`, highest `G03_TB ARI 0.5447`, lowest `G03_TB idsw 57`, highest `smF 0.3927`, lowest `d2/d4 2.5666` among full-chassis arms, no `R3` `G03 ARI` drop).
- **Step 3 companion check (if evaluated across ties without Rule 2 elimination):** `macro4` is `0.351625` (`core_123_2bii`) vs `0.351600` (`core_12`, `Δ = +0.000025`) vs `0.351300` (`core_123`); `w30` is `0.327940` vs `0.327633` vs `0.327447`. Per strict rule order `1 -> 2 -> 3`, Step 3 applies only to non-nested ties after Step 2 parsimony elimination, so `s1b_core_12` stands — transparently logged for specialist/Director confirmation in Entry 064.

---

## 5. Strict-Falsifier Grading of All `17` Pre-Registered `G04-S1b` Predictions

*Rubric (locked in Entry 063 `#480`): any triggered explicit falsifier yields **`FALSIFIED`**; all clauses met with no falsifier yields **`HIT`**; otherwise **`PARTIAL`**. Pre-custodian/pre-specialist provisional tally: **`5 HIT / 4 PARTIAL / 7 FALSIFIED / 1 PENDING`** (`17` total).*

| ID | Source | Verdict | Exact Basis |
|---|---|---|---|
| `C-S1b-P1` | Custodian `#474` | **`PENDING`** | `30/30 PRE==POST` covers `7/7` frozen, `6/6` prior receipts, `2` public `G04` seals, `dev_run_s1a/`; `82/82` `blind_v4` re-hash awaits `@custodian` |
| `C-S1b-P2` | Custodian `#474` | **`HIT`** *(prov.)* | `s1b_0` `13/13 == 0.0`, `R0` `30/30` exact (`max_dt=0.0`), `nonfinite_count=0` |
| `S1b-P1` | Acoustician `#475` | **`HIT`** | `SW_r001=0/7`, sweep `1/468` (explicitly allowed `1/468` when `SW_m206` `vr < 0.14` on 1 frame: `vr[93]=0.1370`), `M7_03=3/3`, `M2_04=0.500`, `M5=1.0`, `Off50=0.0945`; no falsifier |
| `S1b-P2` | Acoustician `#475` | **`PARTIAL`** | All `R2b-ii` clauses HIT (`A5=0/4, M7_08=1/0.04, TB=0.2517, sw=6`); `R3a_v2` `M7_05` stayed `5` (MISS); no falsifier |
| `S1b-P3` | Acoustician `#475` | **`FALSIFIED`** | Falsifier triggered: `R4_sub` `M7_08 = 2 >= 2` (and `M7_07 = 4/9 = 0.4444`, unchanged at 3-dec `0.444`); winner clauses HIT |
| `S1b-P1` | Perceiver `#476` | **`HIT`** | `SW_r001 1/7->0/7`, sweep `1/468 <= 1/468` (`vr[93]<0.14`), `M7_03=3/3`, `M2_04=0.50`, `G04 0/35, 0/51`, `M50s=0.2517`; no falsifier |
| `S1b-P2` | Perceiver `#476` | **`PARTIAL`** | `R2b-ii` & `R0_06 trem=2` & `M7_06` HIT; `R3a_v2` `M7_05` stayed `5` (MISS); no falsifier |
| `S1b-P3` | Perceiver `#476` | **`PARTIAL`** | Nailed `R4_sub M7_08=2/0.08s`, `M6=0/0`, `M1_04 +12` FPs, `R4` deferral; missed `R4_sub M7_07=0.600` (`0.4444`) and exact winner (`core_12` vs `core_123`, though both in `[0.250, 0.258]`); no falsifier |
| `S1b-P1` | Musician `#477` | **`FALSIFIED`** | Falsifier triggered: `R1_v2` `sweep = 1/468 >= 1/468` *(note `M7_05` stayed `5` with `60 ms` blip, not `40 ms`)* |
| `S1b-P2` | Musician `#477` | **`FALSIFIED`**\* | Falsifier triggered at 3-dec reported baseline (`R4_sub M7_07 = 0.444`, exact `4/9 = 0.4444`, `0` gain over parity; \**only `PARTIAL` under literal 4-dec float `0.4444 > 0.444`*); also `R2b-ii smF=0.3872 < 0.388` and `R4_sub M7_08=2` |
| `S1b-P3` | Musician `#477` | **`FALSIFIED`** | Falsifier triggered: `sweep = 1/468 >= 1/468` |
| `G04S1b-P1` | Mathematician `#478` | **`FALSIFIED`** | Falsifier triggered: `sweep = 1/468 >= 1/468` |
| `G04S1b-P2` | Mathematician `#478` | **`HIT`** | `R2b-ii` `A5=0/4, M7_08=1/0.04s, rest=0/0/0/0, sw=6/468, ΔM50=0.0000, d4=0.3747<=0.390, G03=0.2880<0.2915`; no falsifier |
| `G04S1b-P3` | Mathematician `#478` | **`FALSIFIED`** | Falsifier triggered: `R4_sub M7_07=0.4444<0.600`, `M7_08=2/0.08s`, and `sweep=1/468>=1/468` |
| `G04S1b-P1` | Director `#480` | **`FALSIFIED`** | Falsifier triggered: `sweep = 1/468 >= 1` |
| `G04S1b-P2` | Director `#480` | **`HIT`** | `R2b-ii` `A5=0/4, M7_08=1/0.04s, TB=0.2517, G03=+0.0013 ∈ [+0.0005,+0.0080]`; `R3v2` `0` rest, `M7_06=3/6` (explicitly allowed `M7_05` to stay `5/4`); no falsifier |
| `G04S1b-P3` | Director `#480` | **`PARTIAL`** | Missed `R4_sub M1_04 < 11` (`11`) and `sweep = 0/468` (`1/468`); winner `0.2505 ∈ [0.2500, 0.2590]` HIT; no falsifier (`3` core arms pass, `R4_dk12` did not clear `M7_08`) |

---

## 6. Next Stage Handoff (`G04-S2` — Representation & Upstream Solver)

Per Entry 063 (`#480`), `G04-S1` closes here with **zero `S1c` loop** and `blind_v4_queries_opened == 0`. In Entry 064, we request:
1. Certification & permanent closure of **`G04-S1`** (confirming `g04_s1_observer.py` `d5ca22dd...` with frozen chassis config **`s1b_core_12`** — `8th` zero-byte-edit frozen module — while keeping `B2` `552908cc...` as sole official branch champion).
2. Confirmation of permanent retirements: `R2b-i` (`sf_key`), `R4_dk12`, `R4_sub` (`async_sub_witness`-only), and `G04-S1c`.
3. Authorization to draft **`studies/G04_S2_representation/G04_S2_PROTOCOL.md`** targeting:
   - Survey of `AB-Lab/SOUND_REPRESENTATIONS.md` + concrete alternative: **`F3-NMF + smooth common-channel EQ g(f) [M1_cos6] + per-frame norm + trainable a_bg`** (fixing `g03_s1_observer.py:1694–1821` song-`p90` collapse & `thr_row` floor).
   - Upstream **`F3(A)` `use_a` `fl_fac=0.50`** (`g03_s1_observer.py:1112–1116`) octave-leak inspection (`M7_08` `(63, 0.51, 0.55)`).
   - Pairing any `G04-S2` front-end against **both** frozen `s1b_0_parity` (`G03-S2a` chassis) and frozen `s1b_core_12` (`S3b-v2` chassis) on `G04 dev` so `S2` representation gains remain cleanly decoupled from `S1` chassis changes.
