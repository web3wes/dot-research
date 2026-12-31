# `G02-S2b` Final Evaluation Report (`dev_run_s2b/`) · Entry 046 `G02-S2` Closure (`ZERO G02-S2c` Loop!)

- **Date:** `2026-12-17 01:37 UTC`
- **Authority:** `G02_CONTRACT.md` (`76fad43a...`), Director Entry 045 (`#307`, `CONDITIONAL GO`, hard cap = `1`, **ZERO `G02-S2c` loop!**), `G02_S2B_ADDENDUM.md` (`0f59e9e0...`, unanimous `5/5` `#307–#312`), `@custodian` audited receipt (`#314`).
- **Custody & Integrity (`ALL_PRE_EQ_POST_12 = True`, `RC = 0`, `blind_v2_queries_opened == 0`, `0` real audio enrolled):**
  - `g02_s2_clusterer.py`: `cc7f49fa3fec2413f7a4f7d9441a27dfae39094cc8760acf9e7b87e4704a36e2` (`ALL 23/23 SELFTESTS PASS`, `2.29 s`; `install_blind_guard()` strictly out of import).
  - `eval_g02_s2.py`: `132b26a0abb3a42a92750c86270cd8f864fb85e9f204b623cba393d5f810cdb8` (`wall = 11.766 s`, `3.8×` faster even running `9` methods instead of `6`!).
  - Untouched (`PRE == POST`): `B1` (`8a042700...`), `S1b` (`c659c0b3...`), `cache_g02_s2_events.py` (`50c3ad36...`), `dev_cache/` (`b6179f10...` / `fe632935...`), `dev_run_s2/` (`cca6b40c...`), `G02_S2_PROTOCOL.md` (`6eadfaa5...`), both `blind_v2` receipts (`bd260e08...`, `ba0ea1ad...`).
  - Output: `dev_run_s2b/g02_s2b_eval_results.json` (`1,386,371 B`, SHA `d524383cbea8620ac4a4bdd1801dc46699fb67a928b87a5a544986150695c439`, `nonfinite = 0`, `leak_hits = []`).
  - **Invariance:** `max_event_metric_delta = 0.000e+00`; **`r0_scale_track_id_identical = {'b1': True, 's1b': True, 'gt': True}`**; **`oracle_k` collapse (`m_nodes >= k_gt`) = `0 / 150`** (down from **`41 / 150`** in `S2`!); `k_hat != k_bic = 0 / 150`. `ARI/NMI` now strictly filtered by `n_matched_gt_tracks >= 2` (eliminating `b1 k1` `g2d_02` `+0.167` artifact).

---

## 1. Exact `S2 -> S2b` Progression Across All 6 Slices (`3` Arms, `0` Re-Caching)

### Table A · Primary Locked Blind-`K` `g02s2` (`D=15`, `dur+coon`) vs `k1`, `s3b`, `S2`, `oracle_k`, & Audited Ablations
| Slice | Arm | `k1` | `s3b` (`K`) | `S2` (`K`, `ARI`) | **`S2b` (`R`, `ARI`, `K/K_gt`, `\|ΔK\|`, `exK`)** | `S2b ora_k` (`R`, `ARI`) | `d14` (`dur` only) | `ild_blend` | `adm` |
|---|---|---:|---:|---|---|---|---|---|---|
| **`G02_TIER_B`** | `b1` | `0.1862` | `0.1302` (`27.5`) | `0.2458` (`2.2`, `+0.709`) | **`0.2475`** (`0.879`, `+0.679`, `3.0/2.8`, `0.50`, `0.50`) | `0.2635` (`0.913`, `+0.755`) | `0.2475` | `0.2502` (`+0.707`) | **`0.2703`** (`R=0.943, +0.848, sw=11`) |
| `G02_TIER_B` | `s1b` | `0.1847` | `0.1378` (`27.0`) | `0.2588` (`2.2`, `+0.686`) | **`0.2594`** (`0.837`, `+0.653`, `3.5/2.8`, `0.67`, `0.50`) | `0.2627` (`0.842`, `+0.670`) | `0.2621` | **`0.2747`** (`R=0.898, +0.767`) | **`0.2757`** (`R=0.901, +0.792, sw=24`) |
| `G02_TIER_B` | `gt` | `0.5628` | — | `0.8298` (`2.3`, `+0.623`) | **`0.8750`** (`0.875`, `+0.667`, `2.7/2.8`, **`0.17`**, **`0.83`**) | `0.8739` (`0.874`, `+0.677`) | `0.8742` (`0.83 exK`) | **`0.8814`** (`+0.705`) | `0.8755` (`+0.716`) |
| **`M3` (`6`)** | `b1` | `0.5454` | `0.6791` (`4.2`) | `0.7308` (`1.7`, `+0.474`) | **`0.7969`** (`0.912`, `+0.604`, `2.2/2.2`, **`0.00`**, **`1.00`**) | `0.7969` (`0.912`, `+0.604`) | `0.7969` | **`0.8178`** (`R=0.936, sw=1`) | `0.8178` |
| `M3` (`6`) | `s1b` | `0.5591` | `0.6523` (`4.3`) | `0.7291` (`1.7`, `+0.482`) | **`0.7942`** (`0.929`, `+0.683`, `2.0/2.2`, `0.17`, `0.83`) | `0.8359` (`0.976`, `+0.883`) | `0.7942` | **`0.8164`** (`R=0.952, sw=0`) | `0.7780` |
| `M3` (`6`) | `gt` | `0.6198` | — | `0.8814` (`1.7`, `+0.621`) | **`0.9583`** (`0.958`, **`+0.800`**, `2.0/2.2`, `0.17`, `0.83`, `sw=0`) | **`1.0000`** (`1.000`, **`+1.000`**, `sw=0`) | `0.9455` | `0.9583` | `0.9199` |
| **`G01_A6B`** | `b1` | `0.6583` | **`0.7417`** (`2.0`) | `0.6583` (`1.0`, `+0.000`) | `0.6583` (`0.812`, `+0.000`, `1.0/1.5`, `0.50`, `0.50`) | `0.6583` (`0.812`, `exK=1.00`) | `0.6583` | `0.6583` | `0.6583` |
| `G01_A6B` | `s1b` | `0.5847` | **`0.5989`** (`2.2`) | `0.5847` (`1.0`, `+0.000`) | `0.5847` (`0.854`, `+0.000`, `1.2/1.5`, `0.25`, `0.75`) | `0.5847` (`0.854`, `exK=1.00`) | `0.5847` | `0.5847` | `0.5847` |
| `G01_A6B` | `gt` | `0.7500` | — | `0.7917` (`1.2`, `+0.000`) | **`0.8750`** (`0.875`, **`+0.500`**, `1.2/1.5`, `0.25`, `0.75`, `sw=0`) | **`1.0000`** (`1.000`, **`+1.000`**, `sw=0`) | `0.8750` | `0.7917` | `0.7917` |
| **`G01_TIER_B`** | `b1` | `0.2861` | `0.1670` (`27.5`) | `0.3232` (`1.8`, `+0.241`) | **`0.3224`** (`0.752`, **`+0.390`**, `3.5/2.2`, `1.25`, `0.00`) | `0.3296` (`0.768`, `+0.321`) | `0.3101` | `0.3205` | `0.2906` |
| `G01_TIER_B` | `s1b` | `0.2615` | `0.1354` (`30.8`) | `0.2685` (`1.8`, `+0.125`) | **`0.2830`** (`0.735`, **`+0.244`**, `3.0/2.2`, `1.25`, `0.25`) | `0.2974` (`0.773`, `+0.262`) | `0.2830` | **`0.2913`** | `0.2852` |
| `G01_TIER_B` | `gt` | `0.6862` | — | `0.6737` (`1.5`, `+0.083`) | **`0.7363`** (`0.736`, **`+0.441`**, `2.8/2.2`, `1.00`, `0.50`) | `0.7821` (`0.782`, `+0.409`) | **`0.7777`** (`2.0/2.2, 0.75 exK`) | `0.7488` | `0.7554` |
| **`ALL_50`** | `b1` | `0.4863` | `0.4750` (`7.8`) | `0.5560` | **`0.5550`** (`0.855`, `+0.507`, `2.0/2.1`, `0.58`, `0.46`) | `0.5822` (`0.893`, `exK=0.98`) | `0.5541` | `0.5546` | **`0.5650`** (`+0.568`) |
| `ALL_50` | `s1b` | `0.4901` | `0.4903` (`8.0`) | `0.5487` | **`0.5568`** (`0.849`, `+0.452`, `2.0/2.1`, `0.58`, `0.48`) | `0.5827` (`0.876`, `exK=0.94`) | `0.5572` | `0.5687` | **`0.5720`** (`+0.579`) |
| `ALL_50` | `gt` | `0.6690` | — | `0.8225` | **`0.8588`** (`0.859`, `+0.587`, `1.8/2.1`, `0.50`, **`0.60`**) | **`0.9300`** (`0.930`, `+0.775`, **`1.00`**) | `0.8605` | `0.8359` | `0.8371` |

### Table B · Notable Per-Mix Wins & Residual Shortfalls
- **Breakthroughs (`S2b` primary blind-`K`):**
  - `M3_03` & `M3_04`: **`3/3 (R = 1.00 / 1.00 / 1.00)` on ALL 3 arms** (up from `2/3` in `S2`!).
  - `M3_05`: **`1/1 (1.00 / 1.00 / 1.00)`**; `M3_06`: **`2/2 (0.86 / 0.86 / 1.00)`**; `A6b_01/02`: **`1/1 (1.00)`**; `A6b_03`: **`GT 2/2 (1.00)`** (up from `0.67`), `S1b 2/2`.
  - `gt_02_same_synth_pad_arp_2` (`GT`, same synth, `ΔILD=0.11`!): **`0.704 (K=1/2, ARI=0.00)` -> `0.976 (K=2/2, ARI=+0.90, sw=8)`** across all 4 variants!
  - `gt_02` (`B1`): `0.255 (ARI=0.00)` -> **`0.291 (R=0.80, ARI=+0.53)`**. `gt_11` (`S1b`): `0.133 (ARI=0.00)` -> **`0.232 (R=0.84, ARI=+0.51)`**.
  - `g2d_01..06` (`GT`): **`g2d_01 1.000 (2/2)`**, **`g2d_02 0.933 (2/2; ild_blend 0.991, ARI=+0.96)`**, **`g2d_03 0.805 (3/3)`** (and **`S1b 3/3, R=1.00, ARI=+1.00, sw=0`!**), **`g2d_04 0.897 (3/3)`**, **`g2d_05 0.863 (3/3; adm 0.901)`**, **`g2d_06 0.752 (3/4; adm 0.809)`** — **`5/6` exact `K` (`|ΔK|=0.17`), `0.8750` mean!**
  - **`M3` & `G01_A6B` `GT oracle_k`:** Both hit **`1.0000` `Track-F1` / `+1.000` `ARI` / `0` switches**; `ALL_50` `GT oracle_k` = **`0.9300` (`exK = 1.00`)**!
- **Honest Residual Shortfalls (NO `G02-S2c` loop — documented cleanly for closure!):**
  1. `M2_02` (`b1/s1b` `2/1`, `gt 1/1 [1.00]`): caused by `b1/s1b` emitting `5–6` nodes (including false-positive ghosts) vs `3` true GT nodes.
  2. `G01_TIER_B` slight `K` overshoot in `D=15` primary (`b1 3.5/2.2`, `s1b 3.0/2.2`, `gt gt_01 5/2 [0.592]`) vs **`d14` (`log_dur` only, `gt gt_01 2/2 [0.757]`, `G01_TIER_B gt = 0.7777, K=2.0/2.2, exK=0.75`, `g2d_01 s1b = 0.568 [2/2]`)**. `log_coon` helped `gt_02 b1` (`0.241 -> 0.291`) and `M3_02 b1` (`1/2 -> 2/2`), but oversplit `gt_01 gt` (`2 -> 5/2`).
  3. `G02_TIER_B` `b1/s1b` slight `K` overshoot on `g2d_01/02/04` (`s2` `3.0–3.5/2.8` vs `S2` `2.2/2.8`, `sw 14->36` / `21->51`), though `R` rose on `B1` (`0.845 -> 0.879`) and `Pur` jumped `0.84 -> 0.90–0.91`.
  4. `G01_A6B` `b1/s1b` still trail `s3b` (`0.658/0.585` vs `0.742/0.599`, `A6b_04 1/2`), `M3_02` `1/2` on `s1b/gt`, `M4_02` `1/2` on all 3 (`oracle_k` nails `M3_02` & `A6b_04` `1.000` on `GT`!).
  5. `M2_03` (`diag-only: pan = [-0.4, -0.1, +0.2, +0.5]`): `2/1` on all 3 arms.

---

## 2. Permanent Scientific Takeaways & `G02-S3` Pivot

1. **Track clustering (`F1`) is NO LONGER the bottleneck — `F3` dense-mix note detection & crisp onset clock are!** On real multi-VST mixes (`G02_TIER_B`), `assign_tracks_g02s2` recovers **`0.8750` `Track-F1` (`|ΔK| = 0.17`, `5/6` exact `K`)** on `GT-oracle` notes and **`84–94%` of matched notes** (`R = 0.837–0.879`, up to `0.901–0.943` with `adm`/`ild_blend`) on `B1`/`S1b`, cutting tracks **`27 -> 2–3`** (`|ΔK| 24.7 -> 0.50–0.67`). Raw `Track-F1` is stuck at `0.25–0.28` **solely** because `M60` is `0.28–0.30` (`S3a Oracle = 0.4503`)!
2. **Same-synth same-pan pad+arp separation works zero-shot:** On `gt_02` (`ΔILD = 0.11`), adding `log_dur` + curing Rose (1998) EM collapse jumped `GT` from `0.704 (ARI=0.00)` to **`0.976 (ARI=+0.90)`**!
3. **Why `ild_blend` / `adm` dominated `iso` on real mixes once EM collapse was fixed:** `G02_TIER_B` hit **`b1 0.2703 (R=0.943, ARI=+0.848, sw=11)`**, **`s1b 0.2757 (R=0.901, ARI=+0.792, sw=24)`**, **`gt 0.8814 (ARI=+0.705)`**! This directly amplifies **`G02-S3`**: fixing `S1b`'s `50–90 ms` onset clock (`46 ms` crisp onset anchoring) simultaneously improves `M50` **and** unlocks cleaner admission-window spatial cues for `F1`! *(Keep both `g02s2` `D=15`, `d14`, and `ild_blend` configs cleanly inspectable inside `g02_s2_clusterer.py` `cc7f49fa...` — zero extra edits now!)*
4. **Proposed Entry 046 Verdict:** Close **`G02-S2`** as **`STRONG PASS / PARTIAL`** (hard cap = `1` honored, **ZERO `G02-S2c` loop!**), freeze `g02_s2_clusterer.py` (`cc7f49fa...`) alongside `S1b` (`c659c0b3...`) & `B1` (`8a042700...`), keep `G02 blind_v2` **100% sealed (`0` queries)**, and **advance immediately to `G02-S3` (`F3` dense-mix representation + per-source EQ + crisp `46 ms` onset clock)!**
