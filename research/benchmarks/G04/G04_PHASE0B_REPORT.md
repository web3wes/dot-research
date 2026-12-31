# `G04` Phase 0b Dev Baseline & Oracle Report (`R71-Branch-G`, `dev` ONLY)

- **Status:** `COMPLETE — SUBMITTED FOR ENTRY 062 & G04-S1 AUTHORIZATION (0 blind_v4 QUERIES)`
- **Date:** `2026-12-17 UTC`
- **Authority:** `G04_CONTRACT.md` (`22,907 B`, `b5214a494111821809f5ef906cc7163e55f23a52980be79e0f93c638fcdc29b6`), Director Entry 061 (`#458`, unanimous `5/5`, `AUTO-GO Phase 0a/0b`), Custodian Phase 0a Seal (`#460`, `4/4 ALL_PASS=True`, `498.17 MB <= 650 MB`, `blind_v4_queries_opened == 0`).
- **Custody & Integrity Receipts (`python -I -B`, `__debug__ == True`, CPU-only, `15` workers, 1-thread BLAS):**
  - `eval_g04_dev.py`: `82,692 B`, `d8f47dbe1010577bf3b84ac0c16fcfcc845920363fd917cbe2d8fb65cc28d657` (`AST top_expr=[]`, `bad_load=[]`, `priv=False`)
  - `phase0b_baseline/g04_dev_baseline_results.json`: `553,858 B`, `750c6a605b3078219b23ad9cb501dbcd2dadefcbf68bc7d9d2a7fb9a00fbec40`
  - `phase0b_baseline/g04_dev_baseline_events.json`: `428,129 B`, `31c109e6a6cf4e5c44fa250e73ca04b8f4548f1a12c779b8e34104232bda945d`
  - `phase0b_baseline/g04_dev_oracle_scores.npz`: `312,523 B`, `3f4f83ced2e5eb11e56ba26f8f57487559646a9b5bc48dbb2e9fc16b13521763`
  - `PRE == POST` SHAs: **`22/22`** (all `7` frozen observer modules + `3` `G04` Phase 0 files + `4` prior `G02/G03` seal receipts + `2` new `G04` seal receipts [`20014146...`, `082f1739...`] + `3` `G04 dev` manifests + `eval_g04_dev` + `eval_g02_dev` + `eval_g02_s2`).
  - Scale invariance (`R0_01` vs `R0_02`): Oracle `{'C0_B1': 0.0, 'C1_v2': 0.0, 'F3_FRAME': 0.0}` bit-exact; closed-loop `events_identical = True` on all `5` arms.
  - `F1` invariance delta: `0.0`; non-finite values: `0`; `blind_v4_queries_opened = 0`; `retired_blind_queries = 0`; `enrollment_files_touched = 0`; `bank_files_touched = 0`.
  - Wall time: `1,837.14 s` (`15` workers; `init max = 32.1 s`; note `include_shield=False`, `n_items=136`, and `1,250–1,454 s` on the longest `Tier B` workers came from unbatched per-frame `min_run >= 2` `bank.extract` calls — closed-loop tracking itself took `45–103 s`/pass; `22`-mix cross-suite shield anchors remain locked in `g03_s2a_results.json` `50b8b328...` and are verified live in `G04-S1a`).
  - `C:` free: `93.675 GB` pre -> `92.819 GB` post (`>= 10.0 GB` hard floor).
  - *Minor logged accounting bug in `eval_g04_dev.py` `proxy_summary`:* `min_max_poly_seen` was aggregated via `collections.Counter` sum (`417`/`425`) instead of `min`; does not affect any score, metric, or gate. Fixed in `G04-S1` evaluator.

---

## 1. Phase 0a Sealed Benchmark Summary (`#460`)

- **`Tier A dev` (`56`, `seed=20260401`):** `ALL_PASS=True` (`36/36`), `120.90 MB`, manifest `f2706a29d13ddbbe9d1cf42fc9b9f835ea3e03cfda776f0f132a7e0de0db7435`.
- **`tier_a_dev_reverb_sweep` (`72`):** `141.18 MB`, manifest `90382029e6d56ac187b52ae9bc15028e6e1132188136c7b7c91d16f9c338ab67`.
- **`Tier A blind_v4` (`56`, private seed):** `ALL_PASS=True` (`32/32`), `120.90 MB`, manifest `e578f744...`, public seal `tier_a_g04_blind_seal_receipt.json` (`2,053 B`, `200141468cff3ae9510d5d7007d22b40801b3d1ac68fc7b4fc5dc4c2220f752d`), `opened=0`.
- **`Tier B dev` (`8` mixes, `24` tracks, `1,485` GT notes, `3/8` faithful mixes, `attempt=0`, `n_cross_role=0`):** `ALL_PASS=True` (`23/23`), `46.07 MB`, manifest `4162338fe1d0b11ecf19a372d39d93d11838c4f590bb62067e74193ca53ca337`. Exact `2×2` `native × short_med_release <= 250 ms` = `2/2/2/2`; `crisp80_nat_vs = [0, 1]`; `slow_atk_gt40 = [1, 0]`; `faithful_mix = [2, 1]`; `transposed_trk = [2, 2]`; `oct_dbl_trk = [0, 4]`.
- **`Tier B blind_v4` (`12` mixes, `36` tracks, `2,001` GT notes, `5/12` faithful mixes, `attempt=0`, `n_cross_role=0`):** `ALL_PASS=True` (`23/23`), `68.88 MB`, manifest `a9ac897d...`, public seal `tier_b_g04_blind_seal_receipt.json` (`3,353 B`, `082f1739a510128eed1b149bec49138c266f3a593f540a2d2b17ae49f5ae8754`), `opened=0`. Exact `2×2` `native × short_med_release` = `3/3/3/3`; `slow_atk_gt40 = [1, 1]`; `tight_pan = 2` (`1` nat + `1` vs); transparent note: `crisp80_nat_vs = [0, 0]` (valid under `|cr_n - cr_v| <= 1`, kept un-rerolled with `0` seed cherry-picking).
- **Disjointness:** `6`-way `Tier A` `15/15 == 0`, sweep-vs-blind `0`, `8`-way `Tier B` `0/0/0/0`, **`0` retired blind split directories opened**, **`0` leaks** (`288` tokens).

---

## 2. Open-Loop Frame Oracles (`G04 Tier B dev`, `n = 8`, `1,485` GT)

| Oracle | `snd_f1` (`P / R`) | `snd_dbl_f1` | `raw_f1` | `2trk / 3trk / 4trk` | `min_run >= 2` `snd_f1` | `oct_fr` (`M6_07 / M6_08 / M7_08`) |
|---|---:|---:|---:|---|---:|---|
| `C0_B1` | `0.4451` (`0.5820 / 0.3678`) | `0.4778` | `0.4504` | `0.5785 / 0.4362 / 0.3294` | `0.4246` | `0 / 0 / 0` |
| `C1_v2` | `0.4362` (`0.5768 / 0.3586`) | `0.4701` | `0.4394` | `0.5719 / 0.4280 / 0.3170` | `0.4160` | `0 / 0 / 0` |
| `F3_FRAME` | **`0.4655`** (`0.6041 / 0.3893`) | **`0.4993`** | **`0.4680`** | `0.6636 / 0.4321 / 0.3344` | **`0.4435`** | **`0 / 0 / 1`** |

- Paired W/T/L (`snd_f1`): `F3_FRAME vs C1_v2` = **`7/0/1`** (`p₁ = 0.0352`, `+0.0293`); `F3_FRAME vs C0_B1` = `4/0/4` (`+0.0204`); `C1_v2 vs C0_B1` = `1/0/7` (`−0.0088`).
- `min_run >= 2` (`>= 40 ms` at `20 ms` hop) shifts all three oracles down uniformly by `~0.020–0.022`, preserving exact ranking (`F3_FRAME` `+0.0275` over `C1_v2`, `+0.0189` over `C0_B1`).

---

## 3. Closed-Loop Baseline Arms (`G04 TB dev` `n=8`, `TA dev` `n=56`, `Sweep` `n=72`)

| Arm | `M50_snd` | `faith_3` | `Off50_snd` | `Fr100_snd` | `TF1_snd` (`sw`, `k`) | `dens_mi (2/3/4)` | `cap_s / cap_d` | `TA8` (`M7`) | `rest` (`ded / mix_dd`) | `sweep (72)` | `oct (67/68/78)` | `M7_06` | `ov` |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---|---|---:|
| `b1` | `0.2105` | `0.3435` | `0.0696` | `0.2939` | `0.0778` (`133`, `0/8`) | `0.932 / 0.349 / 0.226` | `0.4730 / 0.4661` | `0.7465` (`0.7207`) | **`4/35`** / `0/51` | **`25/468`** (`17/72`) | `0/0/0` | `4/6` | `1` |
| `b2_c1v2_d15` *(champion)* | `0.2233` | `0.3796` | `0.0731` | `0.3662` | `0.1944` (`35`, `3/8`) | `0.966 / 0.549 / 0.395` | `0.5119 / 0.5344` | `0.7907` (`0.8007`) | `0/35` / `0/51` | **`6/468`** (`4/72`) | `0/0/0` | **`3/6`** | `0` |
| `b2_c1v2_no_async_d15` | `0.2144` | `0.3755` | `0.0680` | `0.3539` | `0.1951` (`27`, `2/8`) | `0.894 / 0.506 / 0.368` | `0.4915 / 0.5176` | `0.7904` (`0.8040`) | `0/35` / `0/51` | **`6/468`** (`4/72`) | `0/0/0` | **`3/6`** | `0` |
| `g3s2_f3_frame_d15` | **`0.2517`** | **`0.4586`** | **`0.0945`** | **`0.3835`** | `0.2250` (`33`, `4/8`) | `0.949 / 0.504 / 0.375` | **`0.5407 / 0.5610`** | **`0.7998`** (`0.7864`) | `0/35` / `0/51` | **`6/468`** (`4/72`) | **`0/0/1`** | **`3/6`** | `0` |
| `g3s2_f3_frame_ild` *(`[DIAG]`)* | `0.2517` | `0.4586` | `0.0945` | `0.3835` | `0.2280` (`21`, `3/8`) | `0.949 / 0.504 / 0.375` | `0.5407 / 0.5610` | `0.7998` (`0.7864`) | `0/35` / `0/51` | — | `0/0/1` | `3/6` | `0` |

- **Paired W/T/L (`M50_snd`):** `F3 vs B2` = `4/0/4` (`+0.0285`); `F3 vs no_async` = **`6/0/2`** (`+0.0374`); `F3 vs B1` = `5/0/3` (`+0.0413`); `no_async vs B2` = `3/0/5` (`−0.0089` — **nearly 7× larger `async_*` stripping penalty than on `G03`!**).
- **Per-item `G04 TB dev` (`M50_snd`, `B1 / B2 / NA / F3` | `pred` | `lag50_abs ms`):**
  - `g4d_01` (`2trk`, `s=0`, `rel=115`, faith): `0.3970 / 0.4231 / 0.3936 / 0.5247` (`126/119/108/122`, lag `12.9/11.3/10.4`)
  - `g4d_02` (`3trk`, `s=0`, `rel=122.5`, faith): `0.2270 / 0.2800 / 0.2838 / 0.2768` (`114/132/128/121`, lag `25.0/18.8/16.4`)
  - `g4d_03` (`3trk`, `s=0`, `rel=400`, `tight_pan`, slow atk): `0.1708 / 0.1354 / 0.1214 / 0.1312` (`38/82/70/77` of `243` GT!, Ora `F3=0.4420`)
  - `g4d_04` (`4trk`, `s=0`, `rel=343.8`): `0.2236 / 0.2191 / 0.2126 / 0.2529` (`75/118/110/110` of `238` GT)
  - `g4d_05` (`2trk`, `s=-4`, `rel=91.3`, faith): `0.4064 / 0.4356 / 0.4490 / 0.5744` (`93/108/102/101` of `94` GT, lag `10.4/10.6/10.5`)
  - `g4d_06` (`3trk`, `s=+2`, `rel=31.2`): `0.1095 / 0.1405 / 0.1197 / 0.0932` (`96/121/106/101` of `178` GT, lag `12.9/6.1/5.6`)
  - `g4d_07` (`3trk`, `s=-2`, `rel=449`, `tight_pan`): `0.1162 / 0.1083 / 0.0903 / 0.1019` (`31/104/100/104` of `210` GT!, Ora `F3=0.5353`)
  - `g4d_08` (`4trk`, `s=+4`, `rel=317.5`): `0.0333 / 0.0440 / 0.0446 / 0.0588` (`27/60/56/59` of `213` GT)

### De-Confounded `2×2` & Companion Slices (`M50_snd`, `B1 / B2 / NA / F3` | `dens_mi F3`)
- `nat × short_med_rel_T` (`n=2`): `0.3120 / 0.3516 / 0.3387 / 0.4008` (`dens_mi = 0.786`)
- `nat × short_med_rel_F` (`n=2`): `0.1972 / 0.1772 / 0.1670 / 0.1920` (`dens_mi = 0.389`)
- `vs × short_med_rel_T` (`n=2`): `0.2580 / 0.2881 / 0.2843 / 0.3338` (`dens_mi = 0.743`)
- `vs × short_med_rel_F` (`n=2`): `0.0747 / 0.0761 / 0.0675 / 0.0804` (`dens_mi = 0.385`)
- `vs_neg` (`n=2`): `0.2613 / 0.2719 / 0.2697 / 0.3382` vs `vs_pos` (`n=2`): `0.0714 / 0.0922 / 0.0822 / 0.0760`
- `tight_pan` (`n=2`): `0.1435 / 0.1218 / 0.1058 / 0.1166` (`R = 0.081`, `dens_mi = 0.400`)
- `crisp_atk_T` (`n=7`): `F3 = 0.2690` (`dens 0.578`) vs `crisp_atk_F` (`n=1`, `g4d_03`): `F3 = 0.1312` (`dens 0.317`)
- **`sounding_class` recall (`B1 / B2 / NA / F3`):**
  - `faithful_0` (`924`): `185 (20.0%) / 213 (23.1%) / 203 (22.0%) / 235 (25.4%)`
  - `octave_doubled_0_m12` (`179`): `9 (5.0%) / 9 (5.0%) / 5 (2.8%) / 7 (3.9%)`
  - `octave_doubled_0_p12` (`32`): **`0 / 0 / 0 / 0`** (matches `0/27` on `G03 blind_v3`!)
  - `transposed_m12` (`40`): `1 / 3 / 4 / 4`
  - `transposed_p12` (`310`): `20 / 21 / 16 / 21`

---

## 4. `Tier A-G04` By Tier, `M7_01..12` & `72`-Excerpt Reverb Sweep

| Tier | `B1` | `B2` | `no_async` | `F3_FRAME` | `Off50` (`B2 / F3`) |
|---|---:|---:|---:|---:|---|
| `M1` (`8`) | `0.4627` | `0.5419` | `0.5564` | **`0.6154`** | `0.2901 / 0.3286` |
| `M2` (`6`) | `0.7413` | `0.8327` | `0.8327` | **`0.8565`** | `0.7123 / 0.7361` |
| `M3` (`6`) | `0.8311` | `0.8553` | `0.8563` | **`0.8585`** | `0.6463 / 0.6468` |
| `M4` (`4`) | `0.5975` | `0.6571` | `0.6611` | **`0.6694`** | `0.5602 / 0.5694` |
| `M4_DIAG` (`2`, excl.) | `0.7000` | `0.5179` | `0.5179` | `0.5179` | `0.3750 / 0.3750` |
| `M5` (`4`) | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `0.4167 / 0.4167` |
| `M6` (`8`) | `0.8278` | **`0.8472`** | `0.8220` | `0.8220` | `0.7900 / 0.7770` |
| `M7` (`12`) | `0.7207` | `0.8007` | **`0.8040`** | `0.7864` | `0.5197 / 0.4886` |
| `R0` (`6`) | `0.7905` | `0.7905` | `0.7905` | `0.7905` | `0.5452 / 0.5452` |
| **`TA8` (excl. `M4_DIAG`)** | `0.7465` | `0.7907` | `0.7904` | **`0.7998`** | — |

- **`72`-Excerpt Plate-Reverb Sweep (`468` total rest frames):**
  - `B1`: **`25/468` (`17/72` items)** — `m206@-12: 0/72`, `@-8: 7/72 (3/12)`, `@-5: 4/72 (4/12)`; `r001@-12: 0/84`, `@-8: 5/84 (2/12)`, `@-5: 9/84 (8/12)`.
  - **`B2 == no_async == F3_FRAME` (bit-identical `6/468`, `4/72` items):**
    - `SW_m206_st03_w05`: `1/6`
    - `SW_m206_st10_w08`: `3/6`
    - `SW_r001_st03_w05`: `1/7`
    - `SW_r001_st10_w05`: `1/7`
  - Single-seed `G04 TA` had `0/35` dedicated + `0/51` dedup mixed (`B1`: `4/35` on `R0_04_trap_hall_rest`), confirming the `72`-excerpt sweep is essential to expose `S3b`'s plate-tail flaw before blind evaluation.

- **`M7_01..12` Individual Baseline (`M50`: `B1 / B2 / NA / F3`):**
  - `M7_01_plate_overlap_m10dB_rt18`: `1.000 / 1.000 / 1.000 / 1.000` (`0/8` rest)
  - `M7_02_plate_overlap_m8dB_rt14_altpitch`: `1.000 / 1.000 / 1.000 / 1.000` (`0/8` rest)
  - `M7_03_plate_overlap_m6dB_rt14`: `1.000 / 0.857 / 0.857 / 0.857` (`4/3` pred on `S3b`, `0/8` rest)
  - `M7_04_plate_scale_twin_ref`: `0.600 / 0.667 / 0.750 / 0.750` (`0/8` rest)
  - `M7_05_swell_vib_chorale`: `0.000 / 0.571 / 0.571 / 0.444` — `F3` detected `61` (`t0=0.30`) at `0.49->0.53` (`40 ms` blip) then `0.737->2.07`, whereas `B1/B2` missed `61` completely.
  - **`M7_06_ctrl_staccato_restrike_no_merge` (`6` GT notes, `155 ms` IOI):** **`0.800 (4/6) / 0.667 (3/6) / 0.667 (3/6) / 0.667 (3/6)`** — `S3b` baseline merges `3` of `6` restrikes into `[(64, 0.20, 0.354), (64, 0.354, 0.82), (64, 0.82, 1.13)]` **even before any gap bridge!** *(Entry 062 alert: update `F-008` `M7_06` threshold from tentative `>= 5/6` to `>= B2` non-regression + aim for `>= 5/6` via `S1-R3`/restrike fix!)*
  - `M7_07_strum_colocated_octaves` (`P_⊥ = 0`): `0.462 / 0.600 / 0.444 / 0.444` — `B2` recovered octave `49 = 37 + 12` via `async_*`; `no_async` and `F3` identically dropped `49`.
  - **`M7_08_ctrl_single_pluck_no_oct_async` (`maj7`, `0` `+12` pairs):** `0.750 / 0.750 / 0.750 / 0.667` — **`F3_FRAME` emitted `1` `+12` octave hallucination `(63, 0.51, 0.55)` (`51 + 12`, `40 ms` blip) AND `1` oracle `oct_fr`** (`B1/B2/NA = 0`).
  - `M7_09_ctrl_dry_rest_post_rt60`: `1.000 / 1.000 / 1.000 / 1.000` (`0/7` rest all arms).
  - `M7_10_ctrl_perc_bleed_sparse`: `0.800 / 0.889 / 1.000 / 1.000` (`F3 fp_ev = 0`).
  - `M7_11_sparse_2trk_exposed` (`8` GT): `0.737 (11) / 0.941 (9) / 0.941 (9) / 0.941 (9)`.
  - `M7_12_dense_4trk_6poly` (`18` GT): `0.500 (14) / 0.667 (12) / 0.667 (12) / 0.667 (12)`.

---

## 5. Key Diagnostic Takeaways & Proxy Counters (`G04-S1` Inputs)

- **Long release (`> 250 ms`) is a primary driver of `S3b` starvation, independent of varispeed:** `dens_mi` drops from `0.786 / 0.743` (`rel <= 250 ms`) to `0.389 / 0.385` (`rel > 250 ms`), and `M50_snd` drops by `−0.209` (native) and `−0.253` (varispeed). `g4d_03` (`400 ms`) and `g4d_07` (`449 ms`) emit only `77/243` and `104/210` despite strong `F3` oracles (`0.4420`, `0.5353`).
- **`async_*` stripping hurts `G04` by `−0.0089` (`3/0/5`):** `F3` dropped `1,166` `async_novelty` and `135` `async_sub_witness` calls across `G04 dev` (`v6_res` Stokes-cone projection fired `328` calls / `147,429` bands).
- **Onset lag is NOT worse on `B2/F3` than `B1` under native `cal441`:** `F3` had lower `lag50_abs` than `B1` on `7/8` `G04 TB dev` mixes (e.g., `g4d_07` `4.35 ms` vs `13.1 ms`).
- **Pre-`F-008` gate-baseline catches for Entry 062:** (1) `M7_06` baseline is `3/6` on `B2/F3` (`4/6` on `B1`), not `5/6`; (2) `M7_08` baseline is `0` on `B2` and `1` on `F3_FRAME` (`(63, 0.51, 0.55)`); (3) `G04 TB` has `0` `octave_doubled_0_p12` recalls across all `4` arms (`0/32`, matching `G03 blind_v3` `0/27`); (4) `M7_03` has `4/3` preds (`0/8` rest) on `S3b`.
