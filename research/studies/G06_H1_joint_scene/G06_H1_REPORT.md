# G06-H1 Zero-Shot `G06 dev` Evaluation Report (`H1-StereoHarmNet v2`)

- **Study / Protocol:** `G06-H1` (`studies/G06_H1_joint_scene/G06_H1_PROTOCOL.md`, `v1.0`, SHA-256 `9495579d40e5515044d8e7422b4b9932540ad4587ca4b8e9699f87edb4b51b5e`)
- **Authorizing Entry:** Director Entry 104 (`DIRECTOR_LOG.md:L8915-L9019`, `APPROVE WITH AMENDMENTS` `E104-A1..A5`, single zero-shot `G06 dev`-ONLY CPU pass)
- **Run Timestamp (UTC):** `2026-12-19T15:29:54Z` (`wall_s = 756.28 s`, `wall_inference_s = 740.48 s`, `workers = 8` CPU-only)
- **Run Commits (`E104-A2` Clean Pre-Run State):**
  - `r71-branch-g`: `4911e77ffe81453dd817c0be451bffcf0ed6b87b`
  - `dot-workspace`: `f82799f8cf6b92ddaacc3dd033a7734d363ce1f9`
- **Primary Result Artifacts (Byte-Frozen):**
  - `run_h1_v2/g06_h1_results.json`: `161,292 B`, SHA-256 `0cb66c43cb4be6b081d29d22d38e6f324646c85989305ffe1f0103d3413db6bf`
  - `run_h1_v2/g06_h1_predictions.json`: `6,025,147 B`, SHA-256 `4faf5cdd73f6bdbcd5bbf2f990df6ec98f2822e0f179d44ca8d8e1bd33eaf86d`
  - `analyze_g06_h1_results.py`: `4,888 B`, SHA-256 `8c0a1288714b3f8dec35552362caa5d9403a50017e7440a41bd7a9d811c96e3e`
- **Pinned Input Digests (`111/111` `PRE == POST` Verified):**
  - `eval_g06_h1.py`: `8689e769f2dfaea990fda46e34f72d308b5361a16c246dd205e00565cfac126e`
  - `stereo_frontend.py`: `ea8cab4213a353640fdafb2f678b2ae714a1f1237cf14abaae55e29c22904af8`
  - `h1_stereo_harmnet.py`: `30dab80a3942c73c73a024bfc11f5f7db0d81058431c8fe4decb910d13813a82`
  - `synth_lab.py`: `091bfcc08f9151cc7e897da2a28d821d367d17dbf2b376c95cc513dc45a29a45`
  - `train_h1.py`: `8abc5933e3ee351df2dd4d75415fef18bc0ecb662922e69250f86409d5d3efae`
  - `h1_v2_best.pt`: `6,677,828 B`, SHA-256 `d4dbecb8a2f5555e0401fea1791d9e26025ccec564a705712c2670e362e4180d` (git-ignored `*.pt`; queued alongside `h1_v1_best.pt` for Tier 1-3 Google Drive vault backup under `D-E087-1`)
  - `g06_s3x_clust.py`: `e5e4fc8d6339629851e7d89f26845521630e037565108be7220026bf52f65a8d`

---

## 1. Executive Summary & Custody Verification

- **Custody & Invariants (`PASS`):**
  - `blind_v6_queries_opened = 0`, `retired_blind_queries = 0`, `blind_v6` seals remain `opened = 0 / permanently_retired = False / retries = 0 / topup_used = 0`.
  - `audit_blocked_main = 0`, `audit_blocked_workers = 0`, `sha_pre_eq_post = True` (`111` SHAs verified).
  - `coordination/board.json` restored byte-identical: SHA-256 `a05f88a21c9b7a3139a215a16d213e6ceb234b707e1f44425fa9fb869455312f` (`active = {}`).
  - `7`-tree recursive `__pycache__ = []`; `C:` free `90.177 GB` pre / `82.522 GB` post (`82.457 GB dec / 76.794 GiB bin` verified post-run).
  - Exact `B3_REF` parity verified (`all_60 M50_snd = 0.2904`, `g06_18 M50_snd = 0.2448`); sole official detection champion remains `arm5_g04_s3b_b2_b1_d15` (`B3`) and clustering baseline `D15` until a ratified promotion.
  - Exact single-shot compliance (`E104-A3`): thresholds (`on_thr = 0.55`, `fr_thr = 0.38`, `off_thr = 0.50`, `dist_thr = 0.45`) and checkpoint `h1_v2_best.pt` held strictly fixed. After this run, `G06 dev` counts as **seen** by the `H1` lineage; any successor (`v3`) requires a fresh protocol and Director ratification, and unseen generalization requires `blind_v6` (only after `D-E086-5` vault sync and a separate Director entry).
- **Mandatory Labelling Caveats (`E104-A5`):**
  - The prior `20`-clip synthetic torture-suite figures (`0.9373` vs `B3 0.7678`, `protocol §4`) are **development / model-selection results** (`[D-H1-F2]`), not held-out test results (`train_h1.py` selected `best` on that suite every `200` steps and `v1 -> v2` inspected its errors).
  - Although `synth_lab.py` performed `0` file reads and saw `0` real recordings, sample libraries, VSTs, banks, or `G01..G06` audio (`0` data leakage, verified statically in Entry 104), the procedural synthesis families encode researcher knowledge of `G01..G06` dev failure modes (`[D-H1-F3]`: tremolo/clack, `±28 ct` tuning, reverb tails, ping-pong delay, unison detune, `ST-9c` triads). Therefore `G06 dev` is **not** an unbiased generalization estimate; only `blind_v6` can certify unbiased unseen generalization.
- **Outcome Against Protocol `§5` & `E104-A1`:**
  - Every `§5` **Strong Transfer Breakthrough** criterion and `E104-A1` significance requirement is satisfied on the real unseen multi-VST `G06 dev` panel (`60` mixes, `9,703` GT notes):
    - `H1_V2_EMB`: `all_60 M50_snd = 0.5101` (`+0.2197` vs `B3 0.2904`, `p1_t = 0.0`, `W/T/L = 60/0/0`), `g06_18 M50_snd = 0.4297` (`+0.1849`, `p1_t = 1e-6`, `18/0/0`), `all_60 Off50_snd = 0.2883` (`+0.1970`, `3.16x`, `p1_t = 0.0`, `58/0/2`), `all_60 Fr100_snd = 0.6348` (`+0.2260`, `p1_t = 0.0`, `59/0/1`), `all_60 ARI = 0.6570` (`+0.2655` vs `B3 0.3916`, `49/2/9`), `digital_silence_ev = 0`, `R0` exact `0.0` diff (`identical = True`), `SWAP` exact `0.0` diff (`0` diffs).
    - `H1_V2_MONLY` (Principle-8 cut-out control): `all_60 M50_snd = 0.5105` (`+0.2201`, `p1_t = 0.0`, `60/0/0`), `g06_18 M50_snd = 0.4310` (`+0.1862`, `p1_t = 2e-6`, `18/0/0`), `all_60 Off50_snd = 0.2889` (`+0.1976`, `p1_t = 0.0`, `58/0/2`).
- **Disclosed Diagnostic Defects (Mandatory Fixes Before Any Future Promotion):**
  1. `same_pitch_overlaps = 694` (`665` on `H1_V2_MONLY`) and `short_lt_40ms = 1` (`39.9 ms` on `G05_TB::g5d_11`) in `det_ctrl`, caused by sub-frame parabolic peak offset clamping (`min 0.10 ms`, `median 2.40 ms`, `max 5.00 ms` — strictly `<= 0.5` hop).
  2. `H1_V2_EMB` `ExactK = 0/60` (`mean_k_hat = 5.98 / 2.90`, `k_hat = 6` on `59/60` mixes, `k_hat = 5` on `1/60`) despite `0.6570` ARI (`+0.2655` vs `B3`) and `0.5734` tight-pan ARI (`14.4x` `B3`), caused by `1-5`-note singleton outlier clusters splitting off under fixed `dist_thr = 0.45` (`132` of `359` clusters have `<= 5` notes; `62` have `<= 2` notes).
  3. Principle-8 cut-out rule (`E104-A4`) triggered: the `194` `inferred` TB notes contributed `39 TP / 155 FP` (`79.9%` FP rate), so `H1_V2_MONLY` outperformed `H1_V2_EMB` on both `all_60` and `g06_18` `M50_snd` and `Off50_snd`. The inferred layer is therefore cut out for any successor (`H1 v3`).

---

## 2. Detection Results (`all_60`, `prior_42`, `g06_18`) & `E104-A1` Significance

### 2.1 Main Tier B Sounding-Pitch Detection Table (`60` Real Multi-VST Mixes, `9,703` GT Notes)

| Arm | Split | `M50_snd` | `M100_snd` | `M250_snd` | `Off50_snd` | `Fr100_snd` | `TP50 / GT` | `Pred` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `B3_REF` | `all_60` | `0.2904` | `0.3305` | `0.3809` | `0.0913` | `0.4088` | `2524 / 9703` | `7459` |
| `H1_V2_EMB` | `all_60` | `0.5101` | `0.5550` | `0.6082` | `0.2883` | `0.6348` | `5133 / 9703` | `9943` |
| `H1_V2_MONLY` | `all_60` | `0.5105` | `0.5544` | `0.6072` | `0.2889` | `0.6309` | `5094 / 9703` | `9749` |
| `B3_REF` | `prior_42` | `0.3100` | `0.3459` | `0.3904` | `0.1065` | `0.4111` | `1910 / 6707` | `5460` |
| `H1_V2_EMB` | `prior_42` | `0.5446` | `0.5858` | `0.6299` | `0.3210` | `0.6448` | `3776 / 6707` | `6920` |
| `H1_V2_MONLY` | `prior_42` | `0.5446` | `0.5849` | `0.6288` | `0.3210` | `0.6415` | `3752 / 6707` | `6815` |
| `B3_REF` | `g06_18` | `0.2448` | `0.2944` | `0.3587` | `0.0560` | `0.4036` | `614 / 2996` | `1999` |
| `H1_V2_EMB` | `g06_18` | `0.4297` | `0.4833` | `0.5574` | `0.2122` | `0.6115` | `1357 / 2996` | `3023` |
| `H1_V2_MONLY` | `g06_18` | `0.4310` | `0.4832` | `0.5570` | `0.2139` | `0.6063` | `1342 / 2996` | `2934` |

### 2.2 Paired Significance vs `B3_REF` (`E104-A1` & `E104-A4` Per-Mix `W/T/L`)

| Arm | Split | `m50_snd` `mean_diff` | `p1_t` | `W/T/L` | `off50_snd` `mean_diff` | `p1_t` | `W/T/L` | `fr100_snd` `mean_diff` | `p1_t` | `W/T/L` |
|---|---|---:|---:|---|---:|---:|---|---:|---:|---|
| `H1_V2_EMB` | `all_60` | `+0.219683` | `0.0` | `60 / 0 / 0` | `+0.197010` | `0.0` | `58 / 0 / 2` | `+0.225960` | `0.0` | `59 / 0 / 1` |
| `H1_V2_EMB` | `g06_18` | `+0.184939` | `1e-06` | `18 / 0 / 0` | `+0.156256` | `5e-06` | `18 / 0 / 0` | `+0.207944` | `0.0` | `17 / 0 / 1` |
| `H1_V2_MONLY` | `all_60` | `+0.220092` | `0.0` | `60 / 0 / 0` | `+0.197558` | `0.0` | `58 / 0 / 2` | `+0.222072` | `0.0` | `59 / 0 / 1` |
| `H1_V2_MONLY` | `g06_18` | `+0.186183` | `2e-06` | `18 / 0 / 0` | `+0.157939` | `5e-06` | `18 / 0 / 0` | `+0.202706` | `0.0` | `17 / 0 / 1` |

Every single one of the `60` unseen real multi-VST mixes improved on `M50_snd` (`60/0/0`). Both `H1_V2_EMB` and `H1_V2_MONLY` satisfy `E104-A1` (`mean_diff > 0` and `p1_t < 0.05`) by orders of magnitude.

---

## 3. Stratified Detection Breakdown (`E104-A4`)

### 3.1 By Suite (`G01..G06`)

| Suite | `n` | `B3 M50` | `EMB M50` | `Delta` | `MONLY M50` | `B3 Off50` | `EMB Off50` | `B3 Fr100` | `EMB Fr100` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `G01` | `4` | `0.4335` | `0.6229` | `+0.1894` | `0.6216` | `0.0646` | `0.2627` | `0.4383` | `0.5409` |
| `G02` | `6` | `0.4682` | `0.7047` | `+0.2365` | `0.7052` | `0.2174` | `0.5001` | `0.5079` | `0.6957` |
| `G03` | `12` | `0.3085` | `0.5842` | `+0.2757` | `0.5851` | `0.1337` | `0.4275` | `0.4059` | `0.6388` |
| `G04` | `8` | `0.2754` | `0.5391` | `+0.2637` | `0.5388` | `0.0937` | `0.2752` | `0.4033` | `0.6843` |
| `G05` | `12` | `0.2143` | `0.4024` | `+0.1881` | `0.4021` | `0.0463` | `0.1748` | `0.3641` | `0.6336` |
| `G06` | `18` | `0.2448` | `0.4297` | `+0.1849` | `0.4310` | `0.0560` | `0.2122` | `0.4036` | `0.6115` |

### 3.2 By Register (`E104-A4` Mandatory Stratum)

| Register | `GT` | `B3 M50` | `EMB M50` | `Delta` | `MONLY M50` | `B3 Off50` | `EMB Off50` | `MONLY Off50` | `MONLY TP/Pred` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `low_21_47` | `2076` | `0.2963` | `0.4776` | `+0.1813` | `0.4763` | `0.0614` | `0.3210` | `0.3203` | `1175 / 2716` |
| `mid_48_83` | `7132` | `0.2773` | `0.5029` | `+0.2256` | `0.5036` | `0.1068` | `0.2785` | `0.2792` | `3619 / 6581` |
| `high_84_108` | `495` | `0.2821` | `0.4921` | `+0.2100` | `0.4926` | `0.1757` | `0.2679` | `0.2679` | `267 / 452` |

### 3.3 By Note Duration

| Duration Band | `B3 M50` | `EMB M50` | `MONLY M50` | `B3 Off50` | `EMB Off50` | `MONLY Off50` |
|---|---:|---:|---:|---:|---:|---:|
| `le_100` (`<= 100 ms`) | `0.1506` | `0.3559` | `0.3590` | `0.0563` | `0.1965` | `0.1973` |
| `d100_250` (`100-250 ms`) | `0.3187` | `0.5265` | `0.5264` | `0.0988` | `0.3119` | `0.3136` |
| `d250_600` (`250-600 ms`) | `0.3189` | `0.5274` | `0.5276` | `0.0911` | `0.3035` | `0.3034` |
| `gt_600` (`> 600 ms`) | `0.2830` | `0.4546` | `0.4549` | `0.0964` | `0.2336` | `0.2349` |

### 3.4 `G06_18` Acoustic Slices

| Slice | `B3 M50` | `EMB M50` | `Delta` | `B3 Off50` | `EMB Off50` | `MONLY M50` | `MONLY M250` | `MONLY Fr100` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `2trk` | `0.2428` | `0.3957` | `+0.1529` | `0.0380` | `0.1979` | `0.3963` | `0.5461` | `0.5879` |
| `3trk` | `0.2889` | `0.4665` | `+0.1776` | `0.0949` | `0.2381` | `0.4669` | `0.6004` | `0.5984` |
| `4trk` | `0.2026` | `0.4269` | `+0.2243` | `0.0350` | `0.2006` | `0.4296` | `0.5243` | `0.6325` |
| `env_C_S` (`crisp_rel80_T`) | `0.3169` | `0.6016` | `+0.2847` | `0.1046` | `0.3335` | `0.6039` | `0.6703` | `0.6796` |
| `env_C_L` | `0.2653` | `0.4567` | `+0.1914` | `0.0241` | `0.1847` | `0.4597` | `0.5285` | `0.5311` |
| `env_Sl_L` | `0.1521` | `0.2308` | `+0.0787` | `0.0392` | `0.1184` | `0.2293` | `0.4720` | `0.6081` |
| `crisp_rel80_F` | `0.2087` | `0.3437` | `+0.1350` | `0.0317` | `0.1516` | `0.3445` | `0.5003` | `0.5696` |
| `tight_pan` | `0.2669` | `0.5057` | `+0.2388` | `0.0821` | `0.2271` | `0.5083` | `0.6157` | `0.6221` |
| `wide_pan` | `0.2337` | `0.3917` | `+0.1580` | `0.0429` | `0.2048` | `0.3923` | `0.5276` | `0.5983` |

**Primary Domain-Gap Finding (`v3` Target):** On `crisp_rel80_T` (`env_C_S`), `H1 v2` reaches `0.6039 M50` (`0.6796 Fr100`) zero-shot (`+0.2870` over `B3`), whereas `env_Sl_L` drops to `0.2293 M50` (`37.5 pt` spread) **yet retains `0.4720 M250` (`+24.3 pts`!) and `0.6081 Fr100`** — proving the network already hears slow-attack pitches nearly as well as crisp ones (`60.8%` vs `68.0%`), and the single largest remaining domain gap is `50-250 ms` slow-attack S-curve onset lag plus dense long-release / reverberant overlap masking.

---

## 4. Full Safety & Control Vector `det_ctrl` (`E104-A4` Mandatory Disclosure)

| Control Metric | `B3_REF` | `H1_V2_EMB` | `H1_V2_MONLY` | Status / Note |
|---|---:|---:|---:|---|
| `ta10` (`77` excerpts) | `0.7931` | `0.8954` | `0.8955` | `+0.1024` gain over `B3` |
| `digital_silence_ev` | `0` | `0` | `0` | Exact zero |
| `rest_dedicated_fp` | `0` | `0` | `0` | Exact zero |
| `rest_mixed_dedup_fp` | `0` | `0` | `0` | Exact zero |
| `rest_total_raw_fp` | `0` | `0` | `0` | Exact zero |
| `sweep_rest_fp` (`72` reverb sweep) | `1` | `0` | `0` | Eliminated `B3`'s `1` FP |
| `m7_06_tp` | `6` | `6` | `6` | `6/6` preserved |
| `oct_ctrl_3_fp_ev` | `0` | `0` | `0` | Exact zero |
| `bloom_m8_06` | `6` | `1` | `1` | Reduced `6 -> 1` |
| `bloom_m9_12` | `6` | `0` | `0` | Reduced `6 -> 0` |
| `bloom_m9_10` | `6` | `0` | `0` | Reduced `6 -> 0` |
| `bloom_max` | `6` | `1` | `1` | Reduced `6 -> 1` |
| `r0_06_max_clack_ev` | `1` | `1` | `1` | Matched |
| `r0_06_max_trem_ev` | `5` | `1` | `1` | Reduced `5 -> 1` |
| `r0_scale_max_diff` (`0.5x vs 2.0x`) | `0.0` | `0.0` | `0.0` | Exact `c^0` invariance |
| `r0_scale_events_identical` | `True` | `True` | `True` | Bit-identical |
| `lr_swap_max_diff` (`L <-> R`) | `0.0` | `0.0` | `0.0` | Exact Siamese symmetry |
| `lr_swap_n_event_diffs` | `0` | `0` | `0` | Bit-identical |
| `nonpos_dur` | `0` | `0` | `0` | Exact zero |
| `same_pitch_overlaps` | `0` | **`694`** | **`665`** | **DEFECT (diagnostic here, binding fix for `v3`)**: `min 0.10 ms`, `med 2.40 ms`, `p90 4.90 ms`, `max 5.00 ms` from unclamped sub-frame parabolic shift `[-0.5, +0.5] * 10 ms` |
| `short_lt_40ms` | `0` | **`1`** | **`1`** | **DEFECT (`v3` fix)**: `G05_TB::g5d_11` pitch `71`, `39.9 ms` (`0.1 ms` rounding boundary below `40.0 ms`) |

---

## 5. Exact 1-Factor Track Clustering Contrasts (`E104-A4`)

All `3` `H1` clustering arms (`H1_V2_EMB`, `H1_V2_S3XC2`, `H1_V2_D15`) operate on the exact same `H1_V2_EMB` note events (`max_clust_note_drift == 0.0`, `r0_scale_clust_ari == 1.0`, `swap_min_clust_ari == 1.0`).

| Arm | `all60 ARI` | `Delta vs B3` | `W/T/L` | `TrkF1` | `ExK` | `mean k / GT` | `k1` | `id_sw` | `g18 ARI` | `2trk` | `3trk` | `4trk` | `tight_pan` | `wide_pan` |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `B3_REF` | `0.3916` | `0.0000` | — | `0.2362` | `22/60` | `2.48 / 2.90` | `1` | `490` | `0.3081` | `0.5001` | `0.2007` | `0.2237` | `0.0397` | `0.4424` |
| `H1_V2_EMB` | **`0.6570`** | **`+0.2655`** | **`49 / 2 / 9`** | **`0.4507`** | **`0/60`** | **`5.98 / 2.90`** | `0` | `912` | **`0.6361`** | `0.6512` | `0.6867` | `0.5705` | **`0.5734`** | `0.6675` |
| `H1_V2_S3XC2` | `0.3973` | `+0.0057` | `29 / 2 / 29` | `0.3969` | `24/60` | `2.35 / 2.90` | `4` | `998` | `0.3309` | `0.5636` | `0.2902` | `0.1389` | `0.0922` | `0.4502` |
| `H1_V2_D15` | `0.3933` | `+0.0017` | `29 / 2 / 29` | `0.3986` | `21/60` | `2.35 / 2.90` | `3` | `1046` | `0.3064` | `0.5463` | `0.2293` | `0.1435` | `0.0325` | `0.4433` |

### Hijack Metrics (`clust_tb[*]["hijack_metrics"]`)

| Arm | `kge2_mixes` | `mixes_ge90pct_tp_in_1_cluster` | `fp_dom_cluster_rate` |
|---|---:|---:|---:|
| `B3_REF` | `59` | `7` | `0.3514` |
| `H1_V2_EMB` | `60` | `3` | `0.4540` |
| `H1_V2_S3XC2` | `56` | `7` | `0.2263` |
| `H1_V2_D15` | `57` | `8` | `0.1957` |

**Key 1-Factor Contrast Finding:** On identical `H1` notes (`0.0` drift), learned exact-symmetry stereo+timbre embeddings (`H1_V2_EMB`) beat byte-frozen pan-anchored `S3X-C2` by **`+0.2597` ARI** (`0.6570` vs `0.3973`), and beat `B3` by **`+0.2655` ARI (`49/2/9`)** with a **`14.4x` lift on `tight_pan` (`0.5734` vs `0.0397`)**. Top gain: `G06_TB::g6d_05` (`B3 0.0284 -> H1_V2_EMB 0.9370`, `+0.9086`). However, fixed `dist_thr = 0.45` with average linkage over-split `1-5`-note outlier clusters up to `max_k = 6` (`k_hat = 6` on `59/60` mixes, `ExactK = 0/60`, `132/359` clusters `<= 5` notes, `62/359` `<= 2` notes, raising `fp_dom_cluster_rate = 0.4540`). Fixing outlier-cluster absorption / calibrated linkage on synthetic dev is a high-leverage `v3` improvement.

---

## 6. Principle-8 Separable Inferred-Layer Audit (`E104-A4` Cut-Out Rule)

| Metric | `H1_V2_EMB` (`measured + inferred`) | `H1_V2_MONLY` (`measured_only`) | Delta (`MONLY - EMB`) |
|---|---:|---:|---:|
| `all_60 M50_snd` | `0.5101` | **`0.5105`** | **`+0.0004`** |
| `all_60 Off50_snd` | `0.2883` | **`0.2889`** | **`+0.0006`** |
| `g06_18 M50_snd` | `0.4297` | **`0.4310`** | **`+0.0013`** |
| `g06_18 Off50_snd` | `0.2122` | **`0.2139`** | **`+0.0017`** |
| `all_60 Fr100_snd` | `0.6348` | `0.6309` | `-0.0039` |
| `all_60 TP50 / Pred` | `5133 / 9943` | `5094 / 9749` | `-39 TP / -194 Pred` (`-155 FP`) |
| `ta10` | `0.8954` | **`0.8955`** | `+0.0001` |

Across all `60` real mixes, the `194` `inferred` (`direct_snr_db < 2.5 dB`) notes yielded `39 TP` and `155 FP` (`79.9%` false-positive rate). Because `H1_V2_MONLY` meets `MONLY >= EMB` on `all_60 M50_snd` (`0.5105 >= 0.5101`) and `g06_18 M50_snd` (`0.4310 >= 0.4297`), the **`E104-A4` Principle-8 cut-out rule triggers**: any successor (`H1 v3`) will drop the inferred layer from default output.

---

## 7. Entry 104 Director Predictions (`D-G06H1-P1..P3`) Raw Leaf Summary

Official grading is reserved to the Independent Research Director in Entry 105; raw verified JSON leaves from `run_h1_v2/g06_h1_results.json` are recorded here:
- `D-G06H1-P1` leaf (`paired_vs_b3["H1_V2_EMB"]["all_60"]["m50_snd"]`): `mean_diff = +0.219683`, `p1_t = 0.0`, `wtl = [60, 0, 0]`.
- `D-G06H1-P2` leaf (`paired_vs_b3["H1_V2_EMB"]["all_60"]["off50_snd"]`): `mean_diff = +0.197010`, `p1_t = 0.0`, `wtl = [58, 0, 2]`.
- `D-G06H1-P3` leaf (`clust_tb["H1_V2_S3XC2"]["all_60"]["ari_snd"] - clust_tb["H1_V2_EMB"]["all_60"]["ari_snd"]`): `0.3973 - 0.6570 = -0.2597` (exact `0.397273 - 0.657005 = -0.259732`). Note: Entry 104 `§3` referenced `ari_mean`, while `g06_h1_results.json` stores the mean ARI key as `ari_snd` (`ev3a._score_clust_regime` schema).
