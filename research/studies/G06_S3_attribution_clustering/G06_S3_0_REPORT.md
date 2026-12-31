# `G06-S3` Stage `S3-0` Report — Zero-Audio Per-Note Loss Attribution & Routed `S3a` Detection Axis (`v1.0`)

- **Branch & Authority:** `R71-Branch-G/branch` (strictly isolated; zero writes outside `studies/G06_S3_attribution_clustering/run_s3_0/`). Executed under **Entry 096 Ruling 3 & `D-E096-2`** (`DIRECTOR_LOG.md:L8108-L8172`, SHA-256 `77d478c0abd14787e80a07ff14d23b09f15dc0b8a359dc7570bd13524987d3dd`, git `215e68af726daa2f65ec5570f13b4211d4c76b2d`; `dot-workspace` `f172e6a6b02cec7c691c1d6e3adb8916862521cc`) against byte-frozen `G06_S3_PROTOCOL.md v1.2` (`b8b8730ca2aa26c5caa916e55d55f3f4afd249a682c8784b2778148e88971bed`) and SHA-locked `eval_g06_s3_0.py` (`d04a9789ba1bff8c74fe2a293314dadd676651f6a130b7ef8ad8069f8951e806`).
- **Execution Receipt (`1` run, `0` retries, `0` waivers, `rc = 0`):** `utc_timestamp = 2026-12-19T07:42:24Z`, `wall_s = 4.16 s` CPU-only (`CUDA_VISIBLE_DEVICES=''`, `6` BLAS/OMP `'1'`, `PYTHONOPTIMIZE` stripped, `PYTHONDONTWRITEBYTECODE=1`), `zero_audio_reads = True`, `n_audio_files_opened = 0`, `main_blocked = 0`, `blind_v6_queries_opened = 0`, `retired_blind_queries = 0`, `n_shas_verified = 90` (`hardcoded_anchors = 65`, `self_and_modules = 1`, `manifests = 8`, `seals = 16`), `sha_pre_eq_post = True`, `nonfinite_count = 0`, `n_principle8_arms = 0`, `c_free_gb_pre = 74.662 GB` / `c_free_gb_post = 74.662 GB`, `coordination/board.json` restored verbatim (`a05f88a21c9b7a3139a215a16d213e6ceb234b707e1f44425fa9fb869455312f`, `active = {}`), `run_s3_0/` contains strictly `g06_s3_0_results.json` (`131,808 B`, SHA-256 `c89264bbf1d1c5e02e2644fbf82ce6a8657015b6b759d2a5791d9475d796199d`), `5`-tree recursive `__pycache__`/`.pyc`/`.pyo` = `[]`.
- **Scope & Champion Lock (`dev`-ONLY, `0` Generalization Claim):** Strictly exposed `dev` mixes (`all_60 = 60` mixes, `9,703` in-range `MIDI [21, 108]` GT notes, `12` excluded `G02_TB::g2d_03` OOR notes, `7,278` pre-filter clusters). Sole official champion remains frozen **`B3`** (`arm5_g04_s3b_b2_b1_d15`, `g04_s3_observer.py` `18acc5dff05902c0078efe1f26f4da688c7478ae2b7024c557bde4119afd7683`). All holds remain intact (`S3a/S3b` runner work, `G06-S4` / `F-010`, External `J`, `blind_v6` `0/False/0`, `5/5` retired splits, `topup_used = 0`, `D-E086-5` vault `DEFERRED`).

---

## 1. Executive Outcome & Pre-Registered Stage `S3-0` Routing Decision

> **Mandatory `E94-G1` Oracle-Onset Asymmetry Disclosure (applies to EVERY `admission` figure in this report):** *E94-G1 asymmetry: S2-RC2 and S2-OL0 are evaluated on oracle GT onset-cluster frames (0 ms onset uncertainty), whereas S2-0 localizes onsets blind (+-250 ms event window); admission counts therefore upper-bound pure closed-loop candidate-formation loss and must not be equated with blind achievable gain.*

> **Mandatory Entry 095 Ruling 4 (`E95-G2`) Open-Loop Carry-Over Disclosure (paired beside EVERY `admission` figure):** Across `all_60`, **`1,195 / 2,318` (`0.5155`, `51.55%`)** of `admission` notes — rising to **`388 / 677` (`0.5731`, `57.31%`)** on `g06_18` and **`893 / 1,562` (`0.5717`)** in `mid_36_71` — are preceded by an earlier same-pitch in-range GT note ending within `<= 250 ms` (`h.onset_s < g.onset_s` and `h.offset_s >= g.onset_s - 0.250`), compared with `1,619 / 4,108` (`0.3941`) on `representation` notes (`+12.14 pp` carry-over enrichment in `admission`). Disclosed bounds: at most `53 / 9,703` notes across `all_60` are `<= 15 ms` micro-staggered unisons inside the same onset cluster (rather than prior decay tails), and `E95-G2` keys strictly on `pitch_snd` (mild lower bound on `94` `G02_TB` `octave_doubled_0_m12` notes).

- **Single Active Question Answer (`all_60`, `9,703` GT notes = `2,524` matched + `7,179` missed):**
  - **`representation` (`4,108 / 7,179` = `0.572225`, `57.22%`)** is the unambiguous **Case 1 dominant loss class** (`f1 >= 0.40`, `margin = +0.249338` `>= 0.05`, `used_tie_rule = False`, `tie_branch = None`). Over half of all missed notes are invisible to **both** closed-loop `S2-0` and both open-loop oracle-onset detectors (`S2-OL0` and `S2-RC2`) at the note's exact ground-truth onset cluster.
  - **`admission` (`2,318 / 7,179` = `0.322886`, `32.29%`; upper bound under `E94-G1` and `E95-G2` carry-over `51.55%`)** is the secondary class (`adm_both = 1,460`, `adm_rc2_only = 858` [`37.01%`], `adm_ol0_only = 0`; closed-loop sustain-glue `adm_s2_0_already_open = 450` [`19.41%` of `admission`, `non_glue_adm_frac = 0.260203`]).
  - **`timing` (`(50, 250] ms`: `753 / 7,179` = `0.104889`, `10.49%`)** is the smallest of the three classes, strongly late-biased (`timing_late = 570` vs `timing_early = 183`, `75.70%` late, signed median `80.90 ms`, abs median `106.10 ms`, abs p90 `214.20 ms`).
- **Pre-Registered Routing Verdict (`rule_version = g06_s3_0_routing_v1.2`):**
  - **`primary_1to1` (`all_60`):** **`AXIS_REPRESENTATION`** (`f_rep = 0.572225`, `f_adm = 0.322886`, `f_tim = 0.104889`, `margin = 0.249338`, `used_tie_rule = False`, `tie_branch = None`).
  - **`sensitivity_nearest_any` (`all_60`):** **`AXIS_REPRESENTATION`** (`f_rep = 0.567731`, `f_adm = 0.304825`, `f_tim = 0.127444`, `margin = 0.262906`, `used_tie_rule = False`, `tie_branch = None`).
  - **Sensitivity Consistency Guard (`v1.2 L38`):** `routing_agrees_1to1_vs_any = True` (no divergence halt triggered; `delta_vs_1to1`: `d_matched = +70`, `d_timing = +153`, `d_admission = -151`, `d_representation = -72`, zero-sum exact).

---

## 2. Exact Parity Checks (`7/7` Exact Against Certified `G06-S2`)

| Parity Check | Exact | Got | Expected |
|---|---|---|---|
| `s2_0_all60_tp50` | `True` | `2524` | `2524` |
| `s2_0_prior42_tp50` | `True` | `1910` | `1910` |
| `s2_0_g06_18_tp50` | `True` | `614` | `614` |
| `per_suite_gt_and_tp50` | `True` | `{'G01': {'n_gt': 654, 'tp50': 300}, 'G02': {'n_gt': 912, 'tp50': 423}, 'G03': {'n_gt': 1745, 'tp50': 528}, 'G04': {'n_gt': 1485, 'tp50': 313}, 'G05': {'n_gt': 1911, 'tp50': 346}, 'G06': {'n_gt': 2996, 'tp50': 614}}` | `{'G01': {'n_gt': 654, 'tp50': 300}, 'G02': {'n_gt': 912, 'tp50': 423}, 'G03': {'n_gt': 1745, 'tp50': 528}, 'G04': {'n_gt': 1485, 'tp50': 313}, 'G05': {'n_gt': 1911, 'tp50': 346}, 'G06': {'n_gt': 2996, 'tp50': 614}}` |
| `cluster_count_7278` | `True` | `{'g02_g2d_03': 142, 'total': 7278}` | `{'g02_g2d_03': 142, 'total': 7278}` |
| `cluster_alignment_max_diff_le_15ms` | `True` | `0.015` | `0.015` |
| `s2_0_all_inrange_21_108` | `True` | `0` | `0` |

- Exact Pass-3 `G02_TB` `octave_doubled_0_m12` (`k - 12 >= 21`) matches: **`n_g02_dbl_m12_matched_pass3 = 34`** (reconciling `2,490 + 34 = 2,524` verbatim with `G06_S3_PROTOCOL.md v1.2 §2.1`).
- Exact notes with zero `Fr100` bin centers `(t + 0.5) * 0.10` inside `[g.onset_s, g.offset_s)`: **`n_zero_fr100_centers = 250`** (`250 / 9,703`).

---

## 3. Complete Disaggregated Stage `S3-0` Attribution Tables

*Note on every `admission` column (`*`): subject to `E94-G1` oracle-onset asymmetry (`0 ms` GT onset frames vs `+-250 ms` blind events) and `E95-G2` open-loop same-pitch carry-over (`51.55%` on `all_60`, `57.31%` on `g06_18`; see Table 3.2). Per `E96-G1`, `adm_reused_ev_250ms` (`151`) and `rep_reused_ev_250ms` (`72`) count `S2-0` events consumed in Step 1 **or Step 2** (`151 + 72 = 223 == d_matched + d_timing = 70 + 153`).*

### 3.1 Totals (`primary_1to1` & Companion `sensitivity_nearest_any`)

| Slice | `n_gt` | `n_matched` | `f_matched` | `n_miss` | `timing` (`f_tim`) | `admission` (`f_adm`)* | `representation` (`f_rep`) | `tim e/l` (`sgn/abs/p90 ms`) | `adm b/rc2/ol0` | `adm open/reu/fr100/late/oct/s30` | `rep open/reu/fr100/late/oct_s2/oct_ol/s30` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `1to1:all_60` | `9,703` | `2,524` | `0.2601` | `7,179` | `753` (`0.1049`) | `2,318` (`0.3229`) | `4,108` (`0.5722`) | `183/570` (`80.90` / `106.10` / `214.20`) | `1460/858/0` | `450` / `151` / `666` / `191` / `745` / `17` | `156` / `72` / `689` / `504` / `1484` / `2170` / `29` |
| `1to1:prior_42` | `6,707` | `1,910` | `0.2848` | `4,797` | `487` (`0.1015`) | `1,641` (`0.3421`) | `2,669` (`0.5564`) | `125/362` (`77.80` / `106.10` / `206.88`) | `977/664/0` | `286` / `88` / `409` / `116` / `546` / `14` | `102` / `45` / `417` / `296` / `1020` / `1508` / `19` |
| `1to1:g06_18` | `2,996` | `614` | `0.2049` | `2,382` | `266` (`0.1117`) | `677` (`0.2842`) | `1,439` (`0.6041`) | `58/208` (`85.60` / `105.90` / `217.45`) | `483/194/0` | `164` / `63` / `257` / `75` / `199` / `3` | `54` / `27` / `272` / `208` / `464` / `662` / `10` |
| `any:all_60` | `9,703` | `2,594` | `0.2673` | `7,109` | `906` (`0.1274`) | `2,167` (`0.3048`) | `4,036` (`0.5677`) | `276/630` (`74.15` / `109.30` / `214.80`) | `1339/828/0` | `386` / `0` / `531` / `175` / `699` / `17` | `142` / `0` / `628` / `495` / `1462` / `2133` / `28` |
| `any:prior_42` | `6,707` | `1,943` | `0.2897` | `4,764` | `587` (`0.1232`) | `1,553` (`0.3260`) | `2,624` (`0.5508`) | `188/399` (`71.90` / `108.20` / `213.92`) | `908/645/0` | `242` / `0` / `329` / `108` / `518` / `14` | `91` / `0` / `378` / `289` / `1005` / `1480` / `19` |
| `any:g06_18` | `2,996` | `651` | `0.2173` | `2,345` | `319` (`0.1360`) | `614` (`0.2618`) | `1,412` (`0.6021`) | `88/231` (`82.80` / `109.90` / `217.36`) | `431/183/0` | `144` / `0` / `202` / `67` / `181` / `3` | `51` / `0` / `250` / `206` / `457` / `653` / `9` |

### 3.2 Entry 095 Ruling 4 (`E95-G2`) Additive Open-Loop Carry-Over (`director_addenda`)

| Slice | `n_admission` | `adm_prev_same_pitch_le250ms` | `adm_frac` | `n_representation` | `rep_prev_same_pitch_le250ms` | `rep_frac` | `adm - rep` Carry-Over Enrichment |
|---|---:|---:|---:|---:|---:|---:|---:|
| `totals.all_60` | `2,318` | `1,195` | `0.515531` | `4,108` | `1,619` | `0.394109` | `+12.14 pp` |
| `totals.prior_42` | `1,641` | `807` | `0.491773` | `2,669` | `1,033` | `0.387036` | `+10.47 pp` |
| `totals.g06_18` | `677` | `388` | `0.573117` | `1,439` | `586` | `0.407227` | `+16.59 pp` |
| `reg.sub_low` | `102` | `21` | `0.205882` | `179` | `21` | `0.117318` | `+8.86 pp` |
| `reg.mid_36_71` | `1,562` | `893` | `0.571703` | `2,947` | `1,242` | `0.421446` | `+15.03 pp` |
| `reg.mid_72_83` | `510` | `243` | `0.476471` | `777` | `312` | `0.401544` | `+7.49 pp` |
| `reg.high_84_108` | `144` | `38` | `0.263889` | `205` | `44` | `0.214634` | `+4.93 pp` |

- **Mandatory `E95-G2` Methodological Disclosures:** (i) Per `Mu-S3-R-N1`, across `all_60` exactly `53 / 9,703` in-range notes have an earlier same-pitch GT note within `<= 15 ms` (micro-staggered unison inside the same onset cluster rather than a prior decay tail), capping any unison-stagger contribution inside `1,195` (`adm`) or `1,619` (`rep`) at `<= 53` (`>= 1,142 / 2,318 = 49.27%` genuine prior-note carry-over in `admission`); (ii) per `E96-G3`, `E95-G2` keys strictly on `h.pitch_snd == g.pitch_snd` (matching Ruling 4 verbatim), making it a mild lower bound on `G02_TB`'s `94` `octave_doubled_0_m12` notes (`< 1%` of `9,703`).

### 3.3 By Suite (`G01..G06`, `primary_1to1`)

| Slice | `n_gt` | `n_matched` | `f_matched` | `n_miss` | `timing` (`f_tim`) | `admission` (`f_adm`)* | `representation` (`f_rep`) | `tim e/l` (`sgn/abs/p90 ms`) | `adm b/rc2/ol0` | `adm open/reu/fr100/late/oct/s30` | `rep open/reu/fr100/late/oct_s2/oct_ol/s30` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `G01` | `654` | `300` | `0.4587` | `354` | `29` (`0.0819`) | `179` (`0.5057`) | `146` (`0.4124`) | `7/22` (`58.48` / `77.53` / `228.60`) | `117/62/0` | `59` / `15` / `55` / `6` / `41` / `0` | `4` / `5` / `25` / `18` / `51` / `95` / `0` |
| `G02` | `912` | `423` | `0.4638` | `489` | `73` (`0.1493`) | `248` (`0.5072`) | `168` (`0.3436`) | `24/49` (`69.90` / `112.00` / `210.32`) | `131/117/0` | `44` / `15` / `61` / `12` / `66` / `0` | `7` / `2` / `17` / `11` / `60` / `85` / `4` |
| `G03` | `1,745` | `528` | `0.3026` | `1,217` | `153` (`0.1257`) | `404` (`0.3320`) | `660` (`0.5423`) | `44/109` (`76.70` / `96.10` / `192.78`) | `241/163/0` | `56` / `15` / `95` / `35` / `151` / `0` | `21` / `10` / `64` / `41` / `307` / `395` / `8` |
| `G04` | `1,485` | `313` | `0.2108` | `1,172` | `91` (`0.0776`) | `359` (`0.3063`) | `722` (`0.6160`) | `22/69` (`74.70` / `103.10` / `184.70`) | `202/157/0` | `44` / `16` / `73` / `23` / `141` / `8` | `26` / `5` / `104` / `75` / `288` / `458` / `3` |
| `G05` | `1,911` | `346` | `0.1811` | `1,565` | `141` (`0.0901`) | `451` (`0.2882`) | `973` (`0.6217`) | `28/113` (`89.20` / `110.00` / `215.00`) | `286/165/0` | `83` / `27` / `125` / `40` / `147` / `6` | `44` / `23` / `207` / `151` / `314` / `475` / `4` |
| `G06` | `2,996` | `614` | `0.2049` | `2,382` | `266` (`0.1117`) | `677` (`0.2842`) | `1,439` (`0.6041`) | `58/208` (`85.60` / `105.90` / `217.45`) | `483/194/0` | `164` / `63` / `257` / `75` / `199` / `3` | `54` / `27` / `272` / `208` / `464` / `662` / `10` |

### 3.4 By Register Band (`sub_low`, `mid_36_71`, `mid_72_83`, `high_84_108`, `primary_1to1`)

| Slice | `n_gt` | `n_matched` | `f_matched` | `n_miss` | `timing` (`f_tim`) | `admission` (`f_adm`)* | `representation` (`f_rep`) | `tim e/l` (`sgn/abs/p90 ms`) | `adm b/rc2/ol0` | `adm open/reu/fr100/late/oct/s30` | `rep open/reu/fr100/late/oct_s2/oct_ol/s30` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `sub_low` | `726` | `326` | `0.4490` | `400` | `119` (`0.2975`) | `102` (`0.2550`) | `179` (`0.4475`) | `28/91` (`81.00` / `99.50` / `194.96`) | `93/9/0` | `53` / `3` / `69` / `17` / `26` / `0` | `7` / `0` / `42` / `33` / `93` / `101` / `0` |
| `mid_36_71` | `6,736` | `1,660` | `0.2464` | `5,076` | `567` (`0.1117`) | `1,562` (`0.3077`) | `2,947` (`0.5806`) | `129/438` (`82.80` / `106.20` / `215.40`) | `1088/474/0` | `326` / `102` / `495` / `155` / `528` / `16` | `128` / `58` / `604` / `457` / `1112` / `1539` / `26` |
| `mid_72_83` | `1,746` | `402` | `0.2302` | `1,344` | `57` (`0.0424`) | `510` (`0.3795`) | `777` (`0.5781`) | `22/35` (`58.48` / `113.30` / `218.00`) | `227/283/0` | `65` / `37` / `88` / `14` / `155` / `1` | `21` / `12` / `41` / `13` / `225` / `427` / `2` |
| `high_84_108` | `495` | `136` | `0.2747` | `359` | `10` (`0.0279`) | `144` (`0.4011`) | `205` (`0.5710`) | `4/6` (`61.05` / `113.83` / `186.67`) | `52/92/0` | `6` / `9` / `14` / `5` / `36` / `0` | `0` / `2` / `2` / `1` / `54` / `103` / `1` |

### 3.5 By Duration Stratum (`le_100`, `d100_250`, `d250_600`, `gt_600`, `primary_1to1`)

| Slice | `n_gt` | `n_matched` | `f_matched` | `n_miss` | `timing` (`f_tim`) | `admission` (`f_adm`)* | `representation` (`f_rep`) | `tim e/l` (`sgn/abs/p90 ms`) | `adm b/rc2/ol0` | `adm open/reu/fr100/late/oct/s30` | `rep open/reu/fr100/late/oct_s2/oct_ol/s30` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `le_100` | `791` | `306` | `0.3869` | `485` | `21` (`0.0433`) | `225` (`0.4639`) | `239` (`0.4928`) | `5/16` (`55.27` / `72.90` / `204.40`) | `141/84/0` | `50` / `24` / `34` / `0` / `75` / `17` | `17` / `7` / `8` / `0` / `87` / `167` / `29` |
| `d100_250` | `1,462` | `589` | `0.4029` | `873` | `81` (`0.0928`) | `354` (`0.4055`) | `438` (`0.5017`) | `27/54` (`58.40` / `79.60` / `149.70`) | `192/162/0` | `69` / `14` / `72` / `0` / `122` / `0` | `17` / `4` / `20` / `0` / `165` / `248` / `0` |
| `d250_600` | `4,085` | `1,011` | `0.2475` | `3,074` | `323` (`0.1051`) | `1,066` (`0.3468`) | `1,685` (`0.5481`) | `102/221` (`73.03` / `107.80` / `203.10`) | `690/376/0` | `197` / `54` / `272` / `46` / `324` / `0` | `64` / `29` / `132` / `44` / `594` / `928` / `0` |
| `gt_600` | `3,365` | `618` | `0.1837` | `2,747` | `328` (`0.1194`) | `673` (`0.2450`) | `1,746` (`0.6356`) | `49/279` (`97.90` / `110.20` / `218.02`) | `437/236/0` | `134` / `59` / `288` / `145` / `224` / `0` | `58` / `32` / `529` / `460` / `638` / `827` / `0` |

### 3.6 By `g06_18` Physical Slices (`10` Slices, `primary_1to1`)

| Slice | `n_gt` | `n_matched` | `f_matched` | `n_miss` | `timing` (`f_tim`) | `admission` (`f_adm`)* | `representation` (`f_rep`) | `tim e/l` (`sgn/abs/p90 ms`) | `adm b/rc2/ol0` | `adm open/reu/fr100/late/oct/s30` | `rep open/reu/fr100/late/oct_s2/oct_ol/s30` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `2trk` | `659` | `156` | `0.2367` | `503` | `85` (`0.1690`) | `157` (`0.3121`) | `261` (`0.5189`) | `18/67` (`99.50` / `110.50` / `216.18`) | `104/53/0` | `39` / `6` / `66` / `26` / `47` / `0` | `7` / `7` / `80` / `66` / `105` / `149` / `0` |
| `3trk` | `927` | `250` | `0.2697` | `677` | `91` (`0.1344`) | `211` (`0.3117`) | `375` (`0.5539`) | `15/76` (`105.10` / `117.50` / `219.00`) | `158/53/0` | `55` / `46` / `96` / `19` / `67` / `1` | `19` / `7` / `72` / `54` / `145` / `176` / `4` |
| `4trk` | `1,410` | `208` | `0.1475` | `1,202` | `90` (`0.0749`) | `309` (`0.2571`) | `803` (`0.6681`) | `25/65` (`67.60` / `85.85` / `200.82`) | `221/88/0` | `70` / `11` / `95` / `30` / `85` / `2` | `28` / `13` / `120` / `88` / `214` / `337` / `6` |
| `env_C_S` | `1,068` | `292` | `0.2734` | `776` | `87` (`0.1121`) | `325` (`0.4188`) | `364` (`0.4691`) | `27/60` (`68.50` / `83.90` / `169.40`) | `234/91/0` | `58` / `41` / `104` / `21` / `102` / `2` | `17` / `12` / `70` / `54` / `143` / `183` / `9` |
| `env_C_L` | `987` | `211` | `0.2138` | `776` | `66` (`0.0851`) | `213` (`0.2745`) | `497` (`0.6405`) | `13/53` (`71.40` / `90.40` / `194.60`) | `138/75/0` | `68` / `14` / `93` / `30` / `63` / `0` | `23` / `6` / `95` / `68` / `159` / `256` / `0` |
| `env_Sl_L` | `941` | `111` | `0.1180` | `830` | `113` (`0.1361`) | `139` (`0.1675`) | `578` (`0.6964`) | `18/95` (`109.50` / `129.00` / `226.96`) | `111/28/0` | `38` / `8` / `60` / `24` / `34` / `1` | `14` / `9` / `107` / `86` / `162` / `223` / `1` |
| `crisp_rel80_T` | `1,068` | `292` | `0.2734` | `776` | `87` (`0.1121`) | `325` (`0.4188`) | `364` (`0.4691`) | `27/60` (`68.50` / `83.90` / `169.40`) | `234/91/0` | `58` / `41` / `104` / `21` / `102` / `2` | `17` / `12` / `70` / `54` / `143` / `183` / `9` |
| `crisp_rel80_F` | `1,928` | `322` | `0.1670` | `1,606` | `179` (`0.1115`) | `352` (`0.2192`) | `1,075` (`0.6694`) | `31/148` (`100.50` / `115.50` / `225.56`) | `249/103/0` | `106` / `22` / `153` / `54` / `97` / `1` | `37` / `15` / `202` / `154` / `321` / `479` / `1` |
| `tight_pan` | `1,271` | `275` | `0.2164` | `996` | `95` (`0.0954`) | `315` (`0.3163`) | `586` (`0.5884`) | `19/76` (`80.90` / `86.80` / `221.16`) | `225/90/0` | `81` / `51` / `124` / `27` / `91` / `2` | `23` / `14` / `96` / `71` / `181` / `299` / `8` |
| `wide_pan` | `1,725` | `339` | `0.1965` | `1,386` | `171` (`0.1234`) | `362` (`0.2612`) | `853` (`0.6154`) | `39/132` (`87.10` / `111.30` / `215.40`) | `258/104/0` | `83` / `12` / `133` / `48` / `108` / `1` | `31` / `13` / `176` / `137` / `283` / `363` / `2` |

### 3.7 Mix-Level Distribution & Exact-Integer Dominance (`mix_level_summary`)

| Split | `n_mix` (`with_miss`) | `f_tim` mean / med (`q25..q75`, `iqr`) | `f_adm`* mean / med (`q25..q75`, `iqr`) | `f_rep` mean / med (`q25..q75`, `iqr`) | Dom `rep` / `adm` / `tim` / `tie` |
|---|---:|---:|---:|---:|---:|
| `all_60` | `60` (`60`) | `0.1253` / `0.1096` (`0.0637..0.1552`, `0.0915`) | `0.3436` / `0.3411` (`0.2337..0.4534`, `0.2198`) | `0.5311` / `0.5515` (`0.4288..0.6508`, `0.2221`) | `42` / `16` / `1` / `1` |
| `prior_42` | `42` (`42`) | `0.1215` / `0.1077` (`0.0558..0.1500`, `0.0942`) | `0.3675` / `0.3596` (`0.2447..0.4619`, `0.2172`) | `0.5110` / `0.5514` (`0.3593..0.6314`, `0.2722`) | `27` / `15` / `0` / `0` |
| `g06_18` | `18` (`18`) | `0.1341` / `0.1177` (`0.0723..0.1692`, `0.0968`) | `0.2880` / `0.2876` (`0.2316..0.3697`, `0.1381`) | `0.5779` / `0.5594` (`0.5060..0.6965`, `0.1905`) | `15` / `1` / `1` / `1` |

- Single timing-dominated mix (`all_60`): `G06_TB::g6d_03` (`2trk`, `Sl_L`, `wide_pan`: `31` `timing` / `27` `admission` / `13` `representation`). Single exact-integer tie mix: `G06_TB::g6d_16` (`4trk`, `C_S`, `wide_pan`: `73` `admission` vs `73` `representation`, `12` `timing`).

### 3.8 Complete `60`-Mix Disaggregated Table (`primary_1to1.per_mix`)

| `pub_key` | `trk` | `env` | `tight_pan` | `n_gt` | `n_m` | `n_miss` | `tim` (`f_tim`) | `adm` (`f_adm`)* | `rep` (`f_rep`) | `adm b/rc2/open` | `rep fr100/late/oct_s2/oct_ol` |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `G01_TB::gt_01` | `2` | `None` | `None` | `169` | `122` | `47` | `3` (`0.0638`) | `34` (`0.7234`) | `10` (`0.2128`) | `28/6/12` | `5/5/3/5` |
| `G01_TB::gt_02` | `2` | `None` | `None` | `169` | `70` | `99` | `4` (`0.0404`) | `40` (`0.4040`) | `55` (`0.5556`) | `28/12/15` | `10/8/18/41` |
| `G01_TB::gt_06` | `2` | `None` | `None` | `89` | `44` | `45` | `5` (`0.1111`) | `30` (`0.6667`) | `10` (`0.2222`) | `15/15/10` | `0/0/3/7` |
| `G01_TB::gt_11` | `3` | `None` | `None` | `227` | `64` | `163` | `17` (`0.1043`) | `75` (`0.4601`) | `71` (`0.4356`) | `46/29/22` | `10/5/27/42` |
| `G02_TB::g2d_01` | `2` | `None` | `None` | `116` | `76` | `40` | `5` (`0.1250`) | `23` (`0.5750`) | `12` (`0.3000`) | `9/14/4` | `0/0/3/7` |
| `G02_TB::g2d_02` | `2` | `None` | `None` | `105` | `37` | `68` | `25` (`0.3676`) | `31` (`0.4559`) | `12` (`0.1765`) | `7/24/0` | `4/3/6/10` |
| `G02_TB::g2d_03` | `3` | `None` | `None` | `157` | `81` | `76` | `10` (`0.1316`) | `41` (`0.5395`) | `25` (`0.3289`) | `27/14/8` | `0/0/3/5` |
| `G02_TB::g2d_04` | `3` | `None` | `None` | `165` | `85` | `80` | `12` (`0.1500`) | `36` (`0.4500`) | `32` (`0.4000`) | `21/15/7` | `6/2/13/11` |
| `G02_TB::g2d_05` | `3` | `None` | `None` | `212` | `89` | `123` | `9` (`0.0732`) | `76` (`0.6179`) | `38` (`0.3089`) | `40/36/17` | `0/0/15/18` |
| `G02_TB::g2d_06` | `4` | `None` | `None` | `157` | `55` | `102` | `12` (`0.1176`) | `41` (`0.4020`) | `49` (`0.4804`) | `27/14/8` | `7/6/20/34` |
| `G03_TB::g3d_01` | `2` | `None` | `False` | `98` | `37` | `61` | `2` (`0.0328`) | `22` (`0.3607`) | `37` (`0.6066`) | `11/11/1` | `0/0/17/26` |
| `G03_TB::g3d_02` | `2` | `None` | `False` | `104` | `40` | `64` | `9` (`0.1406`) | `15` (`0.2344`) | `40` (`0.6250`) | `15/0/5` | `0/0/28/34` |
| `G03_TB::g3d_03` | `3` | `None` | `False` | `161` | `44` | `117` | `17` (`0.1453`) | `8` (`0.0684`) | `92` (`0.7863`) | `4/4/1` | `2/1/40/42` |
| `G03_TB::g3d_04` | `3` | `None` | `False` | `168` | `87` | `81` | `15` (`0.1852`) | `38` (`0.4691`) | `28` (`0.3457`) | `19/19/3` | `2/2/15/13` |
| `G03_TB::g3d_05` | `3` | `None` | `False` | `160` | `40` | `120` | `11` (`0.0917`) | `60` (`0.5000`) | `49` (`0.4083`) | `45/15/10` | `2/1/20/30` |
| `G03_TB::g3d_06` | `4` | `None` | `False` | `196` | `42` | `154` | `24` (`0.1558`) | `41` (`0.2662`) | `89` (`0.5779`) | `25/16/9` | `15/10/43/53` |
| `G03_TB::g3d_07` | `2` | `None` | `False` | `95` | `59` | `36` | `6` (`0.1667`) | `19` (`0.5278`) | `11` (`0.3056`) | `16/3/0` | `0/0/8/11` |
| `G03_TB::g3d_08` | `2` | `None` | `False` | `67` | `4` | `63` | `19` (`0.3016`) | `7` (`0.1111`) | `37` (`0.5873`) | `6/1/1` | `8/6/8/20` |
| `G03_TB::g3d_09` | `3` | `None` | `False` | `160` | `40` | `120` | `18` (`0.1500`) | `20` (`0.1667`) | `82` (`0.6833`) | `16/4/5` | `10/4/49/55` |
| `G03_TB::g3d_10` | `3` | `None` | `False` | `151` | `63` | `88` | `10` (`0.1136`) | `49` (`0.5568`) | `29` (`0.3295`) | `19/30/6` | `0/0/15/20` |
| `G03_TB::g3d_11` | `3` | `None` | `True` | `188` | `34` | `154` | `7` (`0.0455`) | `68` (`0.4416`) | `79` (`0.5130`) | `29/39/7` | `10/7/25/38` |
| `G03_TB::g3d_12` | `4` | `None` | `False` | `197` | `38` | `159` | `15` (`0.0943`) | `57` (`0.3585`) | `87` (`0.5472`) | `36/21/8` | `15/10/39/53` |
| `G04_TB::g4d_01` | `2` | `None` | `False` | `141` | `77` | `64` | `10` (`0.1562`) | `32` (`0.5000`) | `22` (`0.3438`) | `16/16/4` | `4/3/15/14` |
| `G04_TB::g4d_02` | `3` | `None` | `False` | `168` | `42` | `126` | `23` (`0.1825`) | `45` (`0.3571`) | `58` (`0.4603`) | `34/11/17` | `20/15/32/41` |
| `G04_TB::g4d_03` | `3` | `None` | `True` | `243` | `29` | `214` | `6` (`0.0280`) | `48` (`0.2243`) | `160` (`0.7477`) | `35/13/3` | `29/20/62/109` |
| `G04_TB::g4d_04` | `4` | `None` | `False` | `238` | `52` | `186` | `16` (`0.0860`) | `64` (`0.3441`) | `106` (`0.5699`) | `25/39/6` | `15/12/33/59` |
| `G04_TB::g4d_05` | `2` | `None` | `False` | `94` | `57` | `37` | `12` (`0.3243`) | `15` (`0.4054`) | `10` (`0.2703`) | `9/6/1` | `1/1/4/7` |
| `G04_TB::g4d_06` | `3` | `None` | `False` | `178` | `25` | `153` | `5` (`0.0327`) | `43` (`0.2810`) | `105` (`0.6863`) | `28/15/1` | `4/2/55/61` |
| `G04_TB::g4d_07` | `3` | `None` | `True` | `210` | `23` | `187` | `9` (`0.0481`) | `61` (`0.3262`) | `117` (`0.6257`) | `25/36/8` | `23/19/35/73` |
| `G04_TB::g4d_08` | `4` | `None` | `False` | `213` | `8` | `205` | `10` (`0.0488`) | `51` (`0.2488`) | `144` (`0.7024`) | `30/21/4` | `8/3/52/94` |
| `G05_TB::g5d_01` | `2` | `None` | `False` | `135` | `51` | `84` | `4` (`0.0476`) | `38` (`0.4524`) | `42` (`0.5000`) | `12/26/2` | `1/0/12/9` |
| `G05_TB::g5d_02` | `2` | `None` | `False` | `80` | `1` | `79` | `19` (`0.2405`) | `9` (`0.1139`) | `51` (`0.6456`) | `8/1/2` | `27/26/11/13` |
| `G05_TB::g5d_03` | `3` | `None` | `False` | `113` | `32` | `81` | `10` (`0.1235`) | `17` (`0.2099`) | `54` (`0.6667`) | `15/2/3` | `23/19/18/26` |
| `G05_TB::g5d_04` | `3` | `None` | `True` | `206` | `46` | `160` | `14` (`0.0875`) | `74` (`0.4625`) | `72` (`0.4500`) | `48/26/28` | `13/4/20/56` |
| `G05_TB::g5d_05` | `4` | `None` | `False` | `258` | `32` | `226` | `12` (`0.0531`) | `55` (`0.2434`) | `159` (`0.7035`) | `39/16/2` | `17/9/51/48` |
| `G05_TB::g5d_06` | `4` | `None` | `False` | `218` | `53` | `165` | `15` (`0.0909`) | `67` (`0.4061`) | `83` (`0.5030`) | `38/29/11` | `19/15/32/63` |
| `G05_TB::g5d_07` | `2` | `None` | `False` | `78` | `6` | `72` | `19` (`0.2639`) | `13` (`0.1806`) | `40` (`0.5556`) | `10/3/5` | `11/10/19/17` |
| `G05_TB::g5d_08` | `2` | `None` | `False` | `80` | `20` | `60` | `7` (`0.1167`) | `15` (`0.2500`) | `38` (`0.6333`) | `6/9/6` | `17/15/22/20` |
| `G05_TB::g5d_09` | `3` | `None` | `False` | `155` | `44` | `111` | `10` (`0.0901`) | `39` (`0.3514`) | `62` (`0.5586`) | `31/8/12` | `19/10/14/23` |
| `G05_TB::g5d_10` | `3` | `None` | `True` | `177` | `20` | `157` | `7` (`0.0446`) | `53` (`0.3376`) | `97` (`0.6178`) | `31/22/6` | `18/13/27/60` |
| `G05_TB::g5d_11` | `4` | `None` | `False` | `198` | `16` | `182` | `18` (`0.0989`) | `29` (`0.1593`) | `135` (`0.7418`) | `17/12/2` | `30/26/61/68` |
| `G05_TB::g5d_12` | `4` | `None` | `False` | `213` | `25` | `188` | `6` (`0.0319`) | `42` (`0.2234`) | `140` (`0.7447`) | `31/11/4` | `12/4/27/72` |
| `G06_TB::g6d_01` | `2` | `C_S` | `False` | `98` | `27` | `71` | `11` (`0.1549`) | `24` (`0.3380`) | `36` (`0.5070`) | `17/7/1` | `0/0/16/15` |
| `G06_TB::g6d_02` | `2` | `C_L` | `False` | `142` | `9` | `133` | `5` (`0.0376`) | `52` (`0.3910`) | `76` (`0.5714`) | `29/23/15` | `24/19/31/60` |
| `G06_TB::g6d_03` | `2` | `Sl_L` | `False` | `98` | `27` | `71` | `31` (`0.4366`) | `27` (`0.3803`) | `13` (`0.1831`) | `21/6/12` | `1/1/2/8` |
| `G06_TB::g6d_04` | `3` | `C_S` | `False` | `158` | `48` | `110` | `14` (`0.1273`) | `31` (`0.2818`) | `65` (`0.5909`) | `20/11/7` | `8/5/24/29` |
| `G06_TB::g6d_05` | `3` | `C_L` | `True` | `160` | `45` | `115` | `5` (`0.0435`) | `29` (`0.2522`) | `81` (`0.7043`) | `20/9/10` | `8/5/24/41` |
| `G06_TB::g6d_06` | `3` | `Sl_L` | `False` | `126` | `19` | `107` | `19` (`0.1776`) | `16` (`0.1495`) | `72` (`0.6729`) | `12/4/3` | `19/15/33/29` |
| `G06_TB::g6d_07` | `4` | `C_S` | `True` | `252` | `62` | `190` | `15` (`0.0789`) | `86` (`0.4526`) | `89` (`0.4684`) | `51/35/8` | `21/18/38/57` |
| `G06_TB::g6d_08` | `4` | `C_L` | `False` | `219` | `29` | `190` | `12` (`0.0632`) | `44` (`0.2316`) | `134` (`0.7053`) | `34/10/10` | `28/18/27/61` |
| `G06_TB::g6d_09` | `4` | `Sl_L` | `True` | `276` | `23` | `253` | `18` (`0.0711`) | `35` (`0.1383`) | `200` (`0.7905`) | `29/6/9` | `16/13/41/84` |
| `G06_TB::g6d_10` | `2` | `C_S` | `False` | `143` | `54` | `89` | `19` (`0.2135`) | `25` (`0.2809`) | `45` (`0.5056`) | `13/12/3` | `26/23/30/26` |
| `G06_TB::g6d_11` | `2` | `C_L` | `False` | `98` | `37` | `61` | `8` (`0.1311`) | `4` (`0.0656`) | `49` (`0.8033`) | `2/2/2` | `3/2/15/18` |
| `G06_TB::g6d_12` | `2` | `Sl_L` | `False` | `80` | `2` | `78` | `11` (`0.1410`) | `25` (`0.3205`) | `42` (`0.5385`) | `22/3/6` | `26/21/11/22` |
| `G06_TB::g6d_13` | `3` | `C_S` | `True` | `220` | `62` | `158` | `16` (`0.1013`) | `86` (`0.5443`) | `56` (`0.3544`) | `74/12/25` | `9/2/18/27` |
| `G06_TB::g6d_14` | `3` | `C_L` | `False` | `134` | `42` | `92` | `16` (`0.1739`) | `27` (`0.2935`) | `49` (`0.5326`) | `17/10/6` | `9/9/24/18` |
| `G06_TB::g6d_15` | `3` | `Sl_L` | `True` | `129` | `34` | `95` | `21` (`0.2211`) | `22` (`0.2316`) | `52` (`0.5474`) | `15/7/4` | `19/18/22/32` |
| `G06_TB::g6d_16` | `4` | `C_S` | `False` | `197` | `39` | `158` | `12` (`0.0759`) | `73` (`0.4620`) | `73` (`0.4620`) | `59/14/14` | `6/6/17/29` |
| `G06_TB::g6d_17` | `4` | `C_L` | `True` | `234` | `49` | `185` | `20` (`0.1081`) | `57` (`0.3081`) | `108` (`0.5838`) | `36/21/25` | `23/15/38/58` |
| `G06_TB::g6d_18` | `4` | `Sl_L` | `False` | `232` | `6` | `226` | `13` (`0.0575`) | `14` (`0.0619`) | `199` (`0.8805`) | `12/2/4` | `26/18/53/48` |

---

## 4. Physical Mechanism Synthesis & Implications for `G06_S3a_ADDENDUM.md` (`dev`-Only)

1. **Why `AXIS_REPRESENTATION` Won by `+24.93 pp` (and Why `G01/G02` Previously Masked It):**
   - On early benchmarks (`G01`: `adm 50.57%` vs `rep 41.24%`; `G02`: `adm 50.72%` vs `rep 34.36%`), `admission` slightly outnumbered `representation`. On dense multi-track / diverse-envelope benchmarks (`G03` `54.23%`, `G04` `61.60%`, `G05` `62.17%`, `G06` `60.41%`), `representation` crosses `60%` of all misses (`15/18` mixes in `g06_18`, `42/60` mixes overall).
   - Moreover, `E95-G2` (`director_addenda`) reveals that `51.55%` (`1,195 / 2,318`; `>= 49.27%` even after subtracting the `<= 53` micro-stagger ceiling) of `admission` hits follow an earlier same-pitch note within `250 ms`, reinforcing `E94-G1`: raw `admission` (`32.29%`) is an optimistic upper bound, while `representation` (`57.22%`, `4,108` notes) is the true hard wall.
2. **Two Physically Distinct Sub-Mechanisms Inside the `4,108` `representation` Misses:**
   - **Sub-Mechanism A — Mid-Register Polyphonic / Octave-Shadow Invisibility (`mid_36_71` = `2,947 / 4,108` = `71.74%` of all `representation` misses!):** Contrary to the intuitive treble-only narrative, **`mid_36_71` (`C2-B4`) has the HIGHEST `f_representation` of all `4` registers (`0.5806` > `mid_72_83` `0.5781` > `high_84_108` `0.5710` > `sub_low` `0.4475`)**, while `high_84_108` actually has the highest `f_admission` (`0.4011`, with `92/144 = 63.9%` `adm_rc2_only`). Across all `4,108` `representation` misses, **`2,170` (`52.82%`) have a `+-12 / +-24` wrong-octave pitch active in `S2-RC2 | S2-OL0`** and **`1,484` (`36.12%`) have a wrong-octave pitch emitted in closed-loop `S2-0`**! Combined with the sharp `2trk -> 4trk` jump (`51.89% -> 66.81%`), over half of invisible notes are suppressed or absorbed into harmonic/octave shadows in dense `C2-B4` chords.
   - **Sub-Mechanism B — Slow-Attack Swell Beyond the Onset-Cluster Probe (`gt_600` & `env_Sl_L`):** `f_representation` climbs monotonically with note duration (`le_100` `49.28%` -> `d100_250` `50.17%` -> `d250_600` `54.81%` -> `gt_600` `63.56%`) and envelope attack/release (`env_C_S` `46.91%` -> `env_C_L` `64.05%` -> `env_Sl_L` `69.64%`, `crisp_rel80_F` `66.94%`). Crucially, **`504` (`12.27%`) of `representation` misses — and `460 / 1,746` (`26.35%`) on `gt_600` (`529` `Fr100`-active = `30.30%`) — trigger a genuine `> 250 ms` late closed-loop `S2-0` onset during the note span!** These slow-attack swells are missed at GT onset because the front-end probe sits inside the pre-swell silence/masking interval, NOT because the sustained note lacks harmonic energy later.
3. **Closed-Loop Sustain-Glue & Reused-Event Bounds:**
   - Closed-loop sustain-glue (`already_open`) accounts for `450` `admission` + `156` `representation` = `606 / 7,179` (`8.44%` of all misses; `19.41%` of `admission`), confirming it is a genuine secondary mechanism rather than the dominant bottleneck.
   - Reused-event restrike collisions (`E96-G1`, Step 1 or Step 2 consumption) equal `151` (`adm`) + `72` (`rep`) = `223 / 7,179` (`3.11%`), matching `sensitivity_nearest_any`'s `d_matched + d_timing = 70 + 153 = 223` identically and shifting `f_representation` by only `-0.45 pp` (`0.5722 -> 0.5677`).
4. **Direct Hand-Off to `G06_S3a_ADDENDUM.md` (Pending Entry 097 Authorization — ZERO `S3a` Runner Authoring Yet):**
   - Track `S3a-Det` routes cleanly to **`AXIS_REPRESENTATION`** (`<= 4` strictly single-factor arms attacking front-end invisibility, strictly outside retired `PACSWBank n_cyc = 10`, standalone `F_1mb2`, and `S2-RC1`): directly targeting Sub-Mechanism A (mid-register `C2-B4` harmonic/octave shadow unmixing & multi-partial covariance/residual representation) and Sub-Mechanism B (post-onset swell visibility on `Sl_L` / `gt_600`), with `S2-T6` (`Hinge-Off mod`) available as pre-registered post-loop offset stage.
   - Independent charter tracks remain unchanged and strictly non-cross-gating: **`G06-Clust`** (`D15` parity baseline targeting `D-E085-4(f)` Step 3 BIC + `iso == 0`, protecting `M3_05 = M9_05 = M9_06 = 1` & `0` `oracle_k` collapses) and bounded **`<= 3` single-factor `G01_SC`** open-loop arms (`S3-G1`, `S3-G2`, `S3-G3`).

---

## 5. Cryptographic Anchors & Custody Summary (`PRE == POST`, `90/90` Verified)

- `studies/G06_S3_attribution_clustering/G06_S3_PROTOCOL.md` (`v1.2`, frozen): `b8b8730ca2aa26c5caa916e55d55f3f4afd249a682c8784b2778148e88971bed`
- `studies/G06_S3_attribution_clustering/eval_g06_s3_0.py` (SHA-locked): `d04a9789ba1bff8c74fe2a293314dadd676651f6a130b7ef8ad8069f8951e806`
- `studies/G06_S3_attribution_clustering/run_s3_0/g06_s3_0_results.json` (`131,808 B`): `c89264bbf1d1c5e02e2644fbf82ce6a8657015b6b759d2a5791d9475d796199d`
- `studies/G06_S2_dual_clock/run_s2/g06_s2_results.json` (frozen): `f7f652631765c3a4e47893dc323976c497231634bb0d7b22e5ffa8a44fcce15a`
- `studies/G06_S2_dual_clock/run_s2/g06_s2_predictions.json` (frozen, `.gitignore`d): `dddc3e09605f51b3cd6bda127dadb4d69586f3f3abe7cfb8114eeb6015169139`
- `studies/G04_S3_integration/g04_s3_observer.py` (`B3` sole champion): `18acc5dff05902c0078efe1f26f4da688c7478ae2b7024c557bde4119afd7683`
- `studies/G02_S2_track_clustering/g02_s2_clusterer.py` (`S2b` / `D15`): `cc7f49fa3fec2413f7a4f7d9441a27dfae39094cc8760acf9e7b87e4704a36e2`
- `benchmarks/G06/tier_a_g06_blind_seal_receipt.json` (`0 / False / 0`): `63acf27fdf97c07f73c56fc1e644aacb5d969656e51c7f9f1f4251484ad9f945`
- `benchmarks/G06/tier_b_g06_blind_seal_receipt.json` (`0 / False / 0`): `b2075a284f9dca97a9e6ea0b57cf40f56dc5102e87411da23db883a83e28b6a8`
- `coordination/board.json` (workspace root, restored verbatim `active = {}`): `a05f88a21c9b7a3139a215a16d213e6ceb234b707e1f44425fa9fb869455312f`

---

<!-- E6_PHASE2_BOUNDARY -->

## 6. Phase 2 — Coordinator Pre-Registered Stage `S3-0` Prediction Grading (`17/17`, Subsets Strictly Separate)

*(Read strictly after Entry 097 Phase 1 seal. All `17` predictions were locked before Stage `S3-0` execution: `12` specialist scientific in `G06_S3_PROTOCOL.md v1.2` `L346-L409`, `3` independent research-director scientific in `DIRECTOR_LOG.md:L8049-L8062` [Phase 1 seal `6bd0fc55b15d8df8e42abe56899a4cf641a39fe5ac40550f49a3e880f477c1ed`], and `2` binary custody invariants in `G06_S3_PROTOCOL.md v1.2` `L413-L420`.)*

### 6.1 Scientific Subset (`15/15` — Strictly Separate From Custody)

- **Coordinator Scientific Tally (`15/15`):** **`11 HIT · 3 PARTIAL · 1 FALSIFIED`** (`73.3% / 20.0% / 6.7%`).

| ID | Owner | Proposed Grade | Exact Numerical Trace Against `run_s3_0/g06_s3_0_results.json` |
|---|---|---|---|
| `A-G06S3-P1` | `acoustician` | **`HIT`** | `c1 = True` (`f_tim = 0.104889 < 0.25`); `c2 = True` (`late = 570 > early = 183`, `med = +80.90 ms > 50.0`); `c3 = True` (`0.104889 < 0.322886` & `< 0.572225`); `3/3`. |
| `A-G06S3-P2` | `acoustician` | **`HIT`** | `c1 = True` (`adm_rc2_only/n_adm = 858/2318 = 0.370147 >= 0.15`); `c2 = True` (`already_open/n_adm = 450/2318 = 0.194133 in [0.05, 0.50]`); `c3 = True` (`gt_600 f_tim = 0.119403 > le_100 0.043299`); `3/3`. |
| `A-G06S3-P3` | `acoustician` | **`HIT`** | `c1 = True` (`high f_rep = 0.571031 > sub_low 0.447500`); `c2 = True` (`rep_wrong_octave_ol = 2170 > s2_0 1484` & `>= 200`); `c3 = True` (`d_m + d_t = 70 + 153 = 223 in (0, 360]`, `agrees = True`); `3/3`. |
| `P-G06S3-P1` | `perceiver` | **`HIT`** | All `6/6` `HIT` clauses hold: `f_tim = 0.104889 in [0.05, 0.25]`, `< f_adm (0.322886)`, `< f_rep (0.572225)`, `t_late 570 > t_early 183`, `lag_med = +80.90 > 0.0`, `agrees = True`. |
| `P-G06S3-P2` | `perceiver` | **`HIT`** | All `6/6` `HIT` clauses hold: `f_adm = 0.322886 >= 0.20`, `n_adm = 2318 > 0`, `adm_both 1460 > adm_rc2_only 858`, `r_rc2 = 0.370147 >= 0.15`, `r_open = 0.194133 in [0.05, 0.45]`, `d_m + d_t = 223 <= 500`. |
| `P-G06S3-P3` | `perceiver` | **`HIT`** | All `4/4` `HIT` clauses hold: `fr_sub (0.447500) < fr_hi (0.571031)`, `ft_gt600 (0.119403) > ft_le100 (0.043299)`, `fr_all = 0.572225 >= 0.35`, `n_dom_rep + n_dom_adm = 42 + 16 = 58 >= 40`. |
| `M-G06S3-P1` | `mathematician` | **`HIT`** | All `6/6` `HIT` clauses hold: `all_60` `0.104889 < 0.20`, `< 0.322886 < 0.572225 >= 0.40`; `g06_18` `0.111671 < min(0.284215, 0.604114)`; `agrees = True`. |
| `M-G06S3-P2` | `mathematician` | **`HIT`** | All `7/7` `HIT` clauses hold: `n_tim = 753 > 0`, `late/n_tim = 0.756972 >= 0.60`, `med = +80.90 >= 20.0`, `n_adm = 2318 > 0`, `adm_both 1460 > adm_rc2_only 858`, `rc2/n_adm = 0.370147 >= 0.15`, `open/n_adm = 0.194133 in [0.05, 0.40)`. |
| `M-G06S3-P3` | `mathematician` | **`PARTIAL`** | `C1_hi = False`, `C1_lo = False` (`high 0.571031 - mid_36_71 0.580575 = -0.009544`); `C2 = True` (`gt_600 0.119403 > le_100 0.043299`); `C3_hi = C3_lo = True` (`rep_wrong_octave_s2_0/n_rep = 1484/4108 = 0.361246 >= 0.20`); `2/3` `{C1_lo, C2, C3_lo}` -> `PARTIAL`. |
| `Mu-G06S3-P1` | `musician` | **`HIT`** | All `8/8` `HIT` clauses hold: `f_tim = 0.104889 in [0.06, 0.25]`, `< f_adm`, `< f_rep`, `late 570 > early 183`, `lag_med = +80.90 > 20.0`, `rc2/n_adm = 0.370147 >= 0.10`, `ax1 = AXIS_REPRESENTATION`, `agrees = True`. |
| `Mu-G06S3-P2` | `musician` | **`FALSIFIED`** | `FALSIFIED` trigger `3` fires: `r_sub.f_admission (0.255000) <= r_hi.f_admission (0.401114)` (`0.2550 <= 0.4011`; also `r_hi.f_rep 0.571031 < r_mid.f_rep 0.580575` and `r_sub abs_med 99.50 < r_mid72 113.30`). |
| `Mu-G06S3-P3` | `musician` | **`HIT`** | All `6/6` `HIT` clauses hold: `late_gt = (288+529)/2747 = 0.297415`, `late_le = (34+8)/485 = 0.086598` (`diff = +0.210817 >= 0.1000`); `d_gt f_tim 0.119403 > d_le 0.043299`; `d_le f_adm 0.463918 > d_gt 0.244995`; `glue_share = 0.194133 in [0.02, 0.40]`; `g18 f_tim = 0.111671 < 0.30`; `g18 f_rep = 0.604114 >= 0.30`. |
| `D-G06S3-P1` | `director` | **`HIT`** | `f_t = 0.104889 in [0.06, 0.16]` AND `tl = 570 > te = 183` -> `HIT`. |
| `D-G06S3-P2` | `director` | **`PARTIAL`** | `ax = AXIS_REPRESENTATION != AXIS_ADMISSION` and `f_a = 0.322886 < 0.40` (fails `HIT`), while `ax != AXIS_TIMING` and `f_a = 0.322886 >= 0.30` (avoids `FALSIFIED`) -> `PARTIAL`. |
| `D-G06S3-P3` | `director` | **`PARTIAL`** | `g = (450+156)/7179 = 0.084413` (`< 0.15` fails `HIT`, `>= 0.08` avoids `FALSIFIED`); `r_sub_low = 0.447500 < r_mid_36_71 (0.580575)` AND `< r_high_84_108 (0.571031)` -> `PARTIAL`. |

### 6.2 Binary Custody Subset (`2/2` — Strictly Separate, Subject to Independent `custodian` Verification)

- **Coordinator Provisional Custody Tally (`2/2`):** **`2 HIT · 0 PARTIAL · 0 FALSIFIED`** (`100.0%`, subject to independent `custodian` live re-hash, seal/mtime/bank check, and zero-leak scan with zero carve-out).

| ID | Owner | Provisional Grade | Observed Evidence in `run_s3_0/g06_s3_0_results.json` |
|---|---|---|---|
| `C-G06S3-P1` | `custodian` | **`HIT` (provisional)** | `zero_audio_reads = True`, `n_audio_files_opened = 0`, `main_blocked = 0`, `blind_v6_queries_opened = 0`, `retired_blind_queries = 0`, `sha_pre_eq_post = True`, `n_shas_verified = 90 == len(shas_verified) >= 80`, `65 + 1 + 8 + 16 = 90`, `board.json` restored verbatim `a05f88a21c9b7a3139a215a16d213e6ceb234b707e1f44425fa9fb869455312f` (`active = {}`), `run_s3_0/` strictly `['g06_s3_0_results.json']`. |
| `C-G06S3-P2` | `custodian` | **`HIT` (provisional)** | `schema = g06_s3_0_results_v1.0`, `n_mixes = 60/60`, `n_gt_excluded_oor = 12`, `n_principle8_arms = 0`, `sole_official_champion = arm5_g04_s3b_b2_b1_d15`, `sum(per_mix) = 9,703 / 2,524 / 7,179`, exact conservation everywhere, non-empty `oracle_onset_asymmetry_note`, `7/7` `parity_checks` `exact = True`, `cr = 0, tlf = True, nonfinite_count = 0`, `5`-tree `__pycache__ = []`, `c_free_gb_pre/post = 74.662 >= 10.0`. |

### 6.3 Secondary Combined & Cumulative `G06` Reference Tallies *(Subsets Always Primary)*

- **Stage `S3-0` Combined (`17/17`, secondary):** `13 HIT · 3 PARTIAL · 1 FALSIFIED` (`15` sci `11/3/1` + `2` cust `2/0/0`).
- **Cumulative `G06` (`85/85`, provisional pending Entry 097; subsets strictly separate):**
  - Scientific (`75/75` = `S0 5/3/7` + `S1 0/1/14` + `S1R 2/8/5` + `S2 3/7/5` + `S3-0 11/3/1`): **`21 HIT · 22 PARTIAL · 32 FALSIFIED`** (`28.0% / 29.3% / 42.7%`).
  - Binary Custody (`10/10`): **`10 HIT · 0 PARTIAL · 0 FALSIFIED`** (`100.0%`).
