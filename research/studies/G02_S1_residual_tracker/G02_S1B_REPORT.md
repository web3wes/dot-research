# `G02-S1b` Final Evaluation Report (`dev_run_s1b/`) · `G02-S1` Closure & Entry 043 Adjudication

- **Date:** `2026-12-17 00:32 UTC`
- **Authority:** Director Entry 042 (`#285`, `CONDITIONAL GO`, hard cap = `1`, **ZERO `G02-S1c` loop!**), `G02_S1B_ADDENDUM.md` (`ad8c50e2...`, integrating `#285–#289` `F01–F22` + `#26a`), `@custodian` audited receipt (`#291`), `G02_CONTRACT.md` (`76fad43a...`).
- **Custody & Integrity (`ALL_PRE_EQ_POST = True` [11/11], `RC = 0`, `blind_v2_queries_opened == 0`, `0` real audio enrolled):**
  - `g02_s1_observer.py`: `c659c0b31f95dfbdd73197608c89e1ce8c74751e3d198c6ed66f1ea29a818ef8` (`ALL 26/26 SELFTESTS PASS`, `34.30 s`; `install_blind_guard()` moved out of import into `run_selftest()`/`main()`).
  - `eval_g01_shield.py`: `9d8616a582147ea7203c7121b1bc7ae78b79d15362820a2d34bb48407e4ddd7a` (`endswith("_rest")` fixed).
  - Frozen `B1` (`g01_s3_observer.py`): `8a042700062e63e61b81de1c33f5fee3c8f14609796986022ca2a3090b27ca7f` (untouched).
  - `dev_run_s1/` preserved untouched (`116591c4...`, `bd432f8e...`).
  - `blind_v2` receipts untouched/unopened (`bd260e08...`, `ba0ea1ad...`).
  - Outputs (`nonfinite = 0`, `leak_hits = []`):
    - `dev_run_s1b/g02_s1b_dev_results.json` (`wall = 950.30 s`, `-29%` vs `S1`, `< 1500 s`, SHA `a72e71e75b3be1e72b631530741ad9d00d782fb18bc79102e2b2ecee86a86bb3`).
    - `dev_run_s1b/g01_shield_results.json` (`wall = 436.32 s`, `-33%` vs `S1`, SHA `b1a8817c20c40b5e2f57b0b9c23a25a276440af51d7b93ea487819e8b578a759`).
  - **`S3a` invariance:** `0.000e+00` (`168` fields vs `B1` on `G02 dev`; `7/7` bit-exact on `G01` shield).
  - **Scale invariance (`R0_01 == R0_02`):** `s3a_max_abs_diff = 5.551e-17`, **`tracker_events_identical = True`** (`m50 = 0.5714`, `+0.0714` vs `B1`, `rest = 0/7` each!).
  - **Disk free:** `92.821 GB` dec (`86.446 GiB`).

---

## 1. Executive Verdict Proposal — Close `G02-S1` Honestly as `PARTIAL / TRADE` (Zero `G02-S1c` Loop; Hold `blind_v2`; Advance to `G02-S2`!)

Per `G02_CONTRACT.md` §5 and Entry 042, **`G02-S1` has exhausted its `1` allowed diagnostic adjustment (`S1 -> S1b`)** and must close cleanly with **no `G02-S1c` loop**.

1. **`S1 -> S1b` Cleanup (`F01–F22` + `#26a`) Worked Exactly as Predicted:**
   - Slashed over-emission **`1,505 -> 773`** (`-732` FPs, `0.837×` GT vs `B1` `649`) on `Tier B-G02`, and **`1,135 -> 658`** (`1.006×` GT vs `654` GT!) on `G01 Tier B`.
   - Cut runtime **`-29%` (`1340 -> 950 s`)** on `G02 dev` and **`-33%` (`652 -> 436 s`)** on `G01` shield.
   - Restored **every** `S1` control & effect trap: `A5` sync ctrl FP `0.75 -> 0.00`, `A5_03/13/14` `12/2, 12/2, 11/2 -> 2/2 (1.000)`, `A5_12` phaser `5/1 -> 1/1 (1.000)`, `A5_17` chorus `4/1 -> 1/1 (1.000)`, `A5_01` dry `5/2 -> 2/2 (1.000)`, `A5` rest **`0/36`**, `M1_08_ctrl` `10/5 -> 4/5 (0.667)`, `R0_01/02` rest `4/7 -> 0/7`, `M2_05/06` `1.000 / 1.000`.
2. **Real, Broad `S1b` Gains Over `B1` (`10/10` Real VST Mixes Improved on `Fr100`!):**
   - **`Fr100` beat `B1` on `10/10` (`100%`) of real multi-VST mixes** (`6/6` `G02`: **`0.3294 -> 0.4043 [+0.0749]`**, `g2d_02` **`0.5178 -> 0.7465 [+0.2287]`**; `4/4` `G01`: **`0.3861 -> 0.4294 [+0.0433]`**)!
   - **`Tier B-G02 dev`:** `M50 0.2691 -> 0.2798 (+0.0107)`, `M100 0.2996 -> 0.3280 (+0.0284, 5/6 mixes beat B1!)`, `cap 0.6113 -> 0.6254 (g2d_01 = 1.007 > Oracle!)`, `Track-F1 0.1302 -> 0.1378`. `Off50` beat `B1` on `4/6` mixes (`g2d_02 +0.049`, `g2d_06 +0.031`, `g2d_05 +0.020`, `g2d_03 +0.013`), held flat (`0.1397 -> 0.1389`) strictly by `g2d_01 -0.1045`.
   - **`Tier A-G02 dev`:** `M1 M50 0.476 -> 0.523 (+0.047; M1_02 -12 dB binaural 0.235 -> 0.455 [+0.220]!)`, `M1 Off50 +0.073`; **`M2 M50 0.754 -> 0.787`, `Off50 0.401 -> 0.565 (+0.164!)`** (`M2_01 Off 0.000 -> 0.400`, `M2_02 0.500 -> 0.800 [M100 = 1.000!]`, `M2_03 0.571 -> 0.857`); **`M3 Off50 0.543 -> 0.683 (+0.141)`**; **`R0 M50 0.729 -> 0.790 (+0.062)`, `Off50 0.181 -> 0.445 (+0.264)`**, **`R0_06 0.571 -> 0.800 (+0.229, clack=1, trem=2 vs 4)`**; `M4_DIAG 0.364 -> 0.445 (+0.081)`.
   - **`G01` `A3/A4/A5`:** `A3 M50 0.5699 -> 0.6199 (+0.0500, A3_10 +0.350, A3_11 +0.381, 0 regressions!)`; **`Off50` rose on ALL three** (`A3 +0.054`, `A4 +0.051`, `A5 +0.046`).
3. **Honest Pre-Registered Shortfalls (Why `PARTIAL / TRADE`, Not `PASS`):**
   - `M1 M50` (`0.523`, `+0.047`) missed `>= +0.20` (`>= 0.75`). (`M1_01` slipped `0.560 [S1] -> 0.353 [S1b]`, `15 -> 7/10`.)
   - `M2 Off50` (`0.565`, `+0.164`) cleared the `>= 0.55` contract floor but missed `>= +0.25` (`>= 0.65`).
   - `Tier B-G02 M50` (`0.2798`, `+0.0107`) missed `>= +0.10` (`>= 0.37`); `Off50` (`0.1389`, `-0.0008`) missed `>= +0.15` (`>= 0.29`).
   - `R0_04` Hall rest returned to `2/14` (same as `B1`, up from `0/14` in `S1`); `R0_06` tremolo `2/1` (target `1`, improved from `4` in `B1`); `M5_04` `2/3` (`0.800`, passes `>= 0.80`, down from `3/3`).
   - `G01` shield: `A4 M50 0.6948` (`-0.025` below `0.72` target, driven by `A4_07/08` restrike timing); `A5 cont 0.9697` (passes `>= 0.95`, sole miss `A5_18_trap_delay_s 2/1`); **`G01 Tier B M50 0.3657` vs `B1 0.4131` (`-0.0474`, driven by `gt_06 0.3604 -> 0.2545 [-0.1059, ev 186/89]`, `gt_01 -0.0446`, `gt_11 -0.0465`)**.

---

## 2. Exact Verified Comparison Tables (`B1 -> S1 -> S1b`)

### Table A · `Tier A-G02 dev` (`36` Excerpts)
| Tier (`n`) | `B1` `M50` | `S1` `M50` | `S1b` `M50` (`Δ vs B1`) | `B1 -> S1b` `Off50` | `B1 -> S1b` `Fr100` | Events (`B1 -> S1 -> S1b / GT`) | `rest_fp` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `M1` (`8`) | `0.476` | `0.486` | **`0.523`** (`+0.047`) | `0.160 -> 0.233` (`+0.073`) | `0.464 -> 0.515` | `75 -> 119 -> 71 / 78` | `0/0` |
| `M2` (`6`) | `0.754` | `0.666` | **`0.787`** (`+0.033`) | `0.401 -> 0.565` (`+0.164`) | `0.755 -> 0.802` | `24 -> 31 -> 20 / 22` | `0/12` |
| `M3` (`6`) | `0.871` | `0.798` | `0.858` (`-0.013`) | `0.543 -> 0.683` (`+0.141`) | `0.838 -> 0.858` | `57 -> 77 -> 56 / 59` | `0/0` |
| `M4` (`4`) | `0.602` | `0.587` | `0.602` (`+0.000`) | `0.379 -> 0.375` (`-0.005`) | `0.749 -> 0.760` | `24 -> 27 -> 24 / 33` | `0/0` |
| `M4_DIAG` (`2`) | `0.364` | `0.308` | **`0.445`** (`+0.081`) | `0.091 -> 0.222` (`+0.131`) | `0.703 -> 0.735` | `10 -> 12 -> 7 / 6` | `0/0` |
| `M5` (`4`) | `0.950` | `0.850` | `0.900` (`-0.050`) | `0.350 -> 0.200` (`-0.150`) | `0.807 -> 0.875` | `7 -> 12 -> 6 / 8` | `0/0` |
| `R0` (`6`) | `0.729` | `0.672` | **`0.790`** (`+0.062`) | `0.181 -> 0.445` (`+0.264`) | `0.688 -> 0.708` | `18 -> 34 -> 14 / 18` | `2/42` |

### Table B · `Tier B-G02 dev` (`6` Real Multi-VST Mixes, `924` GT)
| Mix (`atk / rel ms`) | `Ora` | `B1 -> S1b` `M50` | `B1 -> S1b` `M100` (`Δ vs M50`) | `B1 -> S1b` `Off50` | `B1 -> S1b` `Fr100` | `ev` (`/ GT`) | `cap` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `g2d_01` (`6.2 / 43.8`) | `0.539` | `0.522 -> 0.543` | `0.546 -> 0.601` (`+0.058`) | `0.434 -> 0.329` | `0.415 -> 0.449` | `127/116` | `1.007` |
| `g2d_02` (`55.0 / 87.5`) | `0.715` | `0.284 -> 0.328` | `0.367 -> 0.418` (`+0.089`) | `0.130 -> 0.179` | **`0.518 -> 0.747`** | `96/105` | `0.459` |
| `g2d_03` (`0.0 / 30.0`) | `0.226` | `0.168 -> 0.173` | `0.182 -> 0.179` (`+0.007`) | `0.080 -> 0.093` | `0.156 -> 0.171` | `132/169` | `0.765` |
| `g2d_04` (`5.0 / 50.0`) | `0.404` | `0.218 -> 0.198` | `0.239 -> 0.243` (`+0.045`) | `0.102 -> 0.089` | `0.265 -> 0.316` | `148/165` | `0.490` |
| `g2d_05` (`5.0 / 55.0`) | `0.492` | `0.268 -> 0.299` | `0.286 -> 0.328` (`+0.029`) | `0.061 -> 0.081` | `0.355 -> 0.395` | `136/212` | `0.608` |
| `g2d_06` (`11.2 / 27.5`) | `0.326` | `0.154 -> 0.138` | `0.178 -> 0.199` (`+0.062`) | `0.031 -> 0.062` | `0.266 -> 0.349` | `134/157` | `0.422` |
| **Mean** | **`0.4503`** | **`0.2691 -> 0.2798`** | **`0.2996 -> 0.3280` (`+0.048`)** | `0.1397 -> 0.1389` | **`0.3294 -> 0.4043`** | `773/924` | `0.6254` |

### Table C · `G01 dev` Shield (`B1 -> S1b`)
| Slice | `B1` `M50` | `S1b` `M50` (`Δ`) | `B1 -> S1b` `Off50` | `B1 -> S1b` `Fr100` | Notes |
|---|---:|---:|---:|---:|---|
| `A3` (`18`) | `0.5699` | **`0.6199`** (`+0.0500`) | `0.4762 -> 0.5297` | — | `A3_10 +0.350`, `A3_11 +0.381`, `0` regressions |
| `A4` (`10`) | `0.7287` | `0.6948` (`-0.0339`) | `0.3690 -> 0.4197` | — | `A4_07 -0.400`, `A4_08 -0.100` (timing) |
| `A5` cont (`11`) | `1.0000` | `0.9697` (`-0.0303`) | `0.5000 -> 0.5455` | — | Sole miss `A5_18_trap_delay_s 2/1`; `rest = 0/36` |
| `A5` sync (`7`) | `—` | `0.9000` (`ctrl 0/4`) | — | — | `A5_01/03/12/13/14/17 = 1.000` |
| `gt_01` | `0.6587` | `0.6141` (`-0.0446`) | `— -> 0.0282` | `0.5360 -> 0.5928` | `ev 186/169` |
| `gt_02` | `0.3404` | `0.3478` (`+0.0074`) | `— -> 0.0435` | `0.4137 -> 0.5066` | `ev 107/169` |
| `gt_06` | `0.3604` | `0.2545` (`-0.1059`) | `— -> 0.0727` | `0.2520 -> 0.2565` | `ev 186/89` (main `G01` regression) |
| `gt_11` | `0.2928` | `0.2463` (`-0.0465`) | `— -> 0.0296` | `0.3425 -> 0.3616` | `ev 179/227` |
| **`G01 Tier B` Mean** | `0.4131` | `0.3657` (`-0.0474`) | `— -> 0.0435` | **`0.3861 -> 0.4294`** | `658/654` (`1.006×` GT) |

---

## 3. Permanent Scientific Lessons From `G02-S1` (`F2 + F4` Under Frozen `S3a`)
1. **Why `Fr100` jumped on `10/10` real mixes while `M50` only rose `+0.011` — the `50–100 ms` residual onset-clock gap:** `M50 -> M100` widened from `+0.030` (`B1`) to **`+0.048` (`S1b`: `0.280 -> 0.328`)** (`g2d_02 +0.089`, `g2d_06 +0.062`, `g2d_01 +0.058`, `g2d_04 +0.045`, `M1_07 +0.138`, `M1_06 +0.125`, `M2_02 +0.200 [0.80 -> 1.00]`). Matched-res `V6_tot` (`140–350 ms` Hann `< 950 Hz`) + `diff_rho_streak >= 2` (`40 ms`) accurately recovers the **pitch and duration** (`Fr100 +0.075`!), but shifts onset timestamps into `50–90 ms` (just outside `M50`!). Repairing that onset clock belongs cleanly inside `G02-S3` (front-end/representation), not another heuristic tracker tweak.
2. **Real-mix `M50` is now dominated by `F3` (`S3a Oracle = 0.450`) and `F1` (`Track-F1 = 0.138`, `22–32` tracks vs `2–4`):** `S1b` already captures `1.007×` of Oracle on `g2d_01` and `0.625×` mean (`0.765×` on `g2d_03`, `0.608×` on `g2d_05`). Further squeezing a frozen single-EQ `S3a` tracker hits diminishing returns (`M1_01` vs `A5` precision tradeoff).
3. **Recommended Immediate Path (`G02-S2` -> `G02-S3` -> Sealed `blind_v2`):**
   - Close `G02-S1` honestly as **`PARTIAL / TRADE`** (ZERO `G02-S1c` loop; keep `g02_s1_observer.py c659c0b3...` archived alongside frozen `B1 8a042700...`, `blind_v2` strictly unopened).
   - Advance immediately to **`G02-S2` (`F1`: song-level persistent polyphonic instrument clustering)** as a **decoupled `< 1 s` post-event module `assign_tracks_g02s2`** evaluated in a clean **3-way factorial** on cached event streams from **`B1` (`8a042700...`), `S1b` (`c659c0b3...`), AND GT-oracle events** (no `S3a` recomputation, no premature choice between `B1` and `S1b` before `G02-S3`!).
   - Then tackle **`G02-S3` (`F3`: dense-mix representation + per-source EQ / intra-song timbre adaptation + crisp `46 ms` residual onset clock)** before opening the single one-shot sealed `G02 blind_v2` evaluation!
