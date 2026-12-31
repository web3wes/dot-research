# `G04-S2b` Report · Single Capped Adjustment — Log-Sum `F3-NMF-ls`, Tighter `S2-A`, Predictive `S2-C2` & Hybrid Proposal Probe (`Phase A + Phase B`, `dev` ONLY)

- **Status:** **COMPLETE — SUBMITTED FOR ENTRY 067 (`PARTIAL / MEASURED` — MANDATORY `G04-S2` CLOSURE)** *(Immutable once written; append any post-review errata to `LEARNINGS.md`, never edit this file in place. Hard `1`-adjustment anti-loop cap `G04-S2a -> G04-S2b` is now **EXHAUSTED — ZERO `G04-S2c` loop!**)*
- **Authorization:** Director Entry 066 (`DIRECTOR_LOG.md:L3770–3888`, board `#504`, `2026-12-17 21:52–21:56 UTC`, unanimous `6/6` consensus: `AUTO-GO G04-S2b`, no separate pre-run ratification gate), Entry 066 · Addendum B (`DIRECTOR_LOG.md:L3889–3898`, board `#506`, `22:00 UTC`, authorizing `T1.1` & `T1.5` strictly `dev`-only), and Entry 066 · Addendum C (`DIRECTOR_LOG.md:L3899–3911`, board `#508`, `22:51 UTC`, authorizing Phase B **Option B**: `4` reps / `8` arms = `s2_0_f3kron_ref,s2a_1_skirt,s2a_1_step2only,s2b_hybrid_prop`, strictly `dev`-only).
- **Mandatory Entry 066 · Addendum C Condition 2 Tag (`#508`):** Throughout this report, **`s2b_hybrid_prop`** (`s2b_hybrid_prop__p0` and `s2b_hybrid_prop__c12`) is explicitly tagged as a **`non-advancing exploratory dev probe` (`G04 all_8 = 0.4646 <= 0.4655`, `−0.0009` miss) and `non-causal`** (song-level `nmf_model`) — **not eligible for automatic pre-registered promotion without an explicit Entry 067 specialist + Director ruling.** Raw primary outputs `g04_s2b_phase_a_results.json` (`advancement.s2b_advancing == []` verbatim) and `g04_s2b_phase_b_results.json` are preserved strictly byte-untouched as written by `eval_g04_s2.py` (`239e9980...`, Condition 3: zero code edits prior to Phase B).
- **Split & Custody Scope:** Strictly **`dev` ONLY** (`0` `blind_v4` queries opened, `0` retired blind splits touched, `0` real-audio enrollment files touched, `0` `general_separator_bank` reads). Sole official branch champion remains frozen **`B2`** (`g02_s3b_observer.py` `552908cc...` [explicit `WINNER_S3B_CFG`] + `g02_s3_observer.py` `4fcab754...` + `g02_s2_clusterer.py` `cc7f49fa...`). `g04_s2_observer.py` (`0a5517d3...`) is **ready to freeze as the `9th` zero-byte-edit module** pending Entry 067 closure ruling.
- **Fixed Bars (`G04_S2B_ADDENDUM.md`):** `g02_tb_nonreg = 0.4475` (`eval_g04_s1.py:L563`), `G03 all_12 > 0.4686` (binding Phase B entry) / `> 0.4752` (non-blocking `+D` song-level parity milestone), `R4_async` post-`use_a` strictly deferred to `G04-S3`. Tier 1 `dev`-only speedups only (`0.0` bit-identical); Tier 2 (`numba`) is **parked** by explicit user directive (`2026-12-17 17:24-05:00`).

---

## 1. Executive Verdict & Headline Findings

1. **Concave EQ-invariant group log-sum MM (`D-S2b-1..3`) fixed `3` of the `4` `F3-NMF-v2` root causes — lifting `s2b_ls_oct` from `6/17` (`0.3825`) to `14/17` (`0.4289`), clearing `M6_07/08`, `R0_05`, and `M7_08` completely — while `G01 sc = 15/18` remains the sole blocker on standalone pure-NMF:**
   - **Joint atom `0+1` collapse broken:** `a01_share_mean` dropped from **`0.8715`** (`s2b_ctrl_leg_hp`, range `[0.6628, 0.9988]`) to **`0.4430`** (`s2b_ls_base` / `s2b_ls_oct`, range `[0.0003, 0.9361]`), restoring multi-harmonic atom `4` (`0.2631`) and atom `3` (`0.1762`).
   - **EQ span unlocked (`mu_eq = 40.0 * T_act`):** `g_b_minmax = [0.41855, 2.87001]`, `g_b_db_span_mean = 3.3595 dB` (`G04` mean **`3.3099 dB`**, max **`8.2829 dB`** vs `S2a` `[0.942, 1.072]` = `0.56 dB`).
   - **Relative `delta_oct` + sub-octave swap + `tb1_post` fix worked as designed:** `n_pruned_tot` jumped **`0 -> 455`** (`s2b_ls_oct`) and **`5 -> 473`** (`s2b_ls_m6`). On `G04/G03` **`M6_07/08`**, `s2b_ls_base/oct/m6` all dropped to **`(0,0),(0,0)`** (down from `(2,1),(3,2)`!). On **`R0_05`**, all three jumped to **`1.0000 / 1.0000`** (up from `0.3333 / 0.2222`!). On **`M7_08`**, `s2b_ls_oct` & `s2b_ls_m6` turned **`(4, 0/0, 0.0000, 0/15/10)` -> `(0, 0/0, 0.8333, 10/4/0)`** (`pre_prune_oct_frames = 4 -> 0`, `AUROC = 0.9942`, `PR-AUC = 0.7143`, matching `s2a_1_skirt`'s `0.8333` with `0/0` other wrong-pitch frames!). `G04 TA8` jumped **`0.6219 -> 0.8517`**, `g4d_01` jumped **`0.3402 -> 0.5980` (`+0.2578`)**, `g4d_05` reached **`0.7188`** (beating `F3-Kron` `0.7025`!), `g3d_11` reached **`0.6256`** (`+0.2064` over `F3-Kron` `0.4192`!), `G04` precision hit **`0.6241`** (**highest of all `12` arms!**), and `M6_05` prefix controls were exact **`1.0000 -> 1.0000`** on both `G04` & `G03`.
   - **Remaining standalone gap (`14/17`, `0` standalone advancing):** `s2b_ls_oct` failed only `g01_sync_le_1_18` (`15/18`, `pre=16/18`; log-sum cleaned `A21a_03_trap_stereo_piano`, oct-gate cleaned `A1_06_ctrl_linked_2`), `noncol_g3d_02` (`0.1632` vs `0.5224`, up from `0.0583`), and `noncol_g3d_08` (`0.0909` vs `0.3533`, up from `0.0665`). `s2b_ls_m6` (`13/17`) also failed `noncol_m1_04` (`0.6122 < 0.6586`). Meanwhile, `s2b_ctrl_leg_hp` (`G04 = 0.4347` vs `S2a s2b_1 = 0.3827`, `+0.0520`) isolated how much of `S2a`'s drop was strictly the `(0.5, 0.35)` calibration shift (`R: 0.3036 -> 0.3904`). Note also `F3-NMF-ls` `G04 AUROC` dropped from `0.8615` (`S2a`) to `0.7370` (`s2b_ls_oct`) because log-sum MM aggressively drives non-active `H[t,m,k] -> 0` (sharper binary sparsity, less continuous ranking margin on suppressed keys), while `PR-AUC` held (`0.4399` vs `0.4440`).
2. **Tighter `S2-A` variants (`s2a_1_step2only`, `s2a_1_skirt12`, `s2a_1_fl15`) isolated the exact `G02_TB −0.0051` mechanism to `L987` (Step 2) — leaving `s2a_1_skirt` unchanged as the best clean `S2-A` arm (`41/41 p0`, `40/41 c12`):**
   - **Phase A (`12` arms):** `s2a_1_skirt` (`0.4695`, `17/17`), `s2a_1_step2only` (`0.4694`, `17/17`, `best_tighter_s2a`), `s2a_1_skirt12` (`0.4689`, `17/17`), and `s2c_2_pred_ild` (`0.4696`, `17/17`) all cleared **`17/17`** programmatically once `rest_true_silent_0` (`0/5+0/3`) and `silent_2_zero` (`0/2`) were fixed. **`s2a_1_fl15` failed `g04_m7_08_oct_0` (`oct_fr = 1`, `16/17`) -> retired.**
   - **Phase B (`s2a_1_step2only` vs `s2a_1_skirt`):** Identical across **all `15` headline metrics** (`41/41 p0`, `40/41 c12`, sole fail `g02_tb_nonreg = 0.4464 < 0.4475`, `−0.0011` miss; `0/6` `G02_TB` diffs on both `p0` & `c12`!) — differing on strictly **`1` event across all `64` `G04` items** (identical on `p0` & `c12`): `g4d_02` `(39, 7.3917 -> 7.3938, 7.55, track_1)` (`+2.1 ms` onset shift). Proves Step 2b (`L1188`, `S2a` `L1070`) contributes **`0.0000`** of the `G02_TB` `−0.0051` drop; the entire drop comes from Step 2 (`L987`, `S2a` `L889`) `off in (0, 12, 19)` (`g2d_01 0.6000->0.5950`, `g2d_03 0.4920->0.4747`, `g2d_04 0.4539->0.4474`, `g2d_05 0.4688->0.4643`, `g2d_06 0.3592->0.3617`, `g2d_02 0.3350` unchanged). Note `s2a_1_skirt12` was not run in Phase B under Addendum C Option B (`0.4689 < 0.4694`).
3. **Predictive-scale `S2-C2` (`s2c_2_pred_ild` on `s2a_1_skirt`) cut null `max_z` `4.0×` (`34.5702 -> 8.6425`), still above the `5.0` ceiling, with negligible effect (`+0.0001` `G04`):**
   - `48 kHz`: `8.6425` (`z_pred = 5.0, exceeds = True`); `44.1 kHz`: `34.9784 -> 8.7446` (`z_pred = 5.0, exceeds = True`). `se_ild_diag = {'band_eval': 7806, 'band_pass': 488, 'chimera_eval': 1648}`. On `G04_TB`, only `g4d_07` moved (`snd 0.5372 -> 0.5384`, `raw 0.5329 -> 0.5342`; `G04 all_8 0.4695 -> 0.4696`). `G02_TB`, `G01_TB`, and all `12` `G03_TB` per-item `snd_f1` values were identical, with tiny `−0.0001..−0.0003` shifts on `G03_TB` aggregate `oct_f1` (`0.7220 -> 0.7219`), `oct_p` (`0.7509 -> 0.7508`), `oct_r` (`0.7111 -> 0.7110`), `snd_dbl_prauc` (`0.4469 -> 0.4468`), and `3trk` (`snd_auroc 0.8368 -> 0.8367`, `oct_f1 0.7080 -> 0.7078`).
4. **`s2b_hybrid_prop` *(non-advancing exploratory `dev` probe, non-causal)* showed the strongest multi-suite Phase A & `G03/G01` closed-loop signal yet — AND exposed the exact `extra_cands` gate-bypass causing `G04` `2trk` over-admission:**
   - **Phase A (`17/17` gates, `s2b_advancing = []`, `s2b_milestone_plus_d = ['s2b_hybrid_prop']`):** Smashed the non-blocking `+D` milestone (`> 0.4752`) with **`G03 all_12 = 0.4843` (`+0.0157` vs `s2_0`, `9W/0T/3L`, `4trk 0.4970`, `g3d_01 +0.0816`, `g3d_12 +0.0313`)**, **`G02 TB = 0.5695` (`+0.0157`)**, **`G01 TB = 0.5056` (`+0.0121`)**, and the **highest `AUROC` on ALL `4/4` Tier B suites** (`G04 0.8656`, `G03 0.8503`, `G02 0.8999`, `G01 0.9178`) + highest `G04 PR-AUC` (`0.4779`), while keeping `G01 sc = 1/18`, `M6 = 0/0`, `M7_08 = (0, 1/1, 0.8333)`. Missed the binding `G04 all_8 > 0.4655` bar by **`−0.0009`** (`0.4646`; `6W/0T/2L`, dragged down solely by `g4d_02 −0.0220` and `g4d_05 −0.0303`; `4trk = 0.3378`, `tight_pan = 0.4992` highest of all `12`).
   - **Phase B (`35/41` on both `p0` & `c12`; fails: `g01_a5_sync_0, g02_tb_nonreg, floor_m50, floor_off50, floor_fr100, floor_tf1`):** Achieved the **highest `G03_TB`** (`0.2997 [+0.0130] / 0.2991 [+0.0118]`, `faithful 0.3507 / 0.3505`, `c12 exact_k 3/12 -> 5/12`), **highest `G01_TB`** (`0.4238 [+0.0106] / 0.4268 [+0.0097]`, `TF1 0.2939`), **highest `G03 TA7`** (`0.7903` vs `0.7833`), **highest `macro4 / w30`** on `c12` (`0.352475 / 0.329167`), and **`M7_08 = (0, 0, 0.00 s, M50 = 0.7500)`** (first arm ever with `0` octave AND `0` other wrong-pitch events — emitting true `62` `(62, 0.25, 0.29, track_2)` instead of `81`!). **However**, `G04_TB M50_snd` dropped to **`0.2349 / 0.2373`** (`c12 total_pred 811 -> 876` while `total_tp_snd` stayed `268 -> 268`; `g4d_05` jumped `104 -> 145` preds vs `94 GT` [`dens_max = 1.543`!] even though `tp` rose `55 -> 58`; `g4d_02` `121 -> 140` [`tp 40 -> 38`]; `g4d_04` `110 -> 115` [`tp 44 -> 40`]), `G01 A5 sync_ctrl_fp` jumped `0/4 -> 2/4`, `M7_10 fp_ev 0 -> 1`, `M1_08 fp_ev 4 -> 5`, and `G02_TB` dropped to `0.4465 / 0.4467`. **Exact root cause (`g04_s2_observer.py:L733–741, L789–792, L1074–1086`):** `extra_list` (`extract_nmf_ls_proposals(..., thr=-0.5)`) bypassed `ok_tonal` & `h1_pass` in Step 1 and bypassed `tb_h1 >= 3.5` / `h1_post_ratio`, `suspected_alias` `ct_err`, and `n_tonal >= 2 or allow_single` in Step 2 (this same bypass also caused `white_noise_no_ref = 1` on `s2b_hybrid_prop` even though `s2b_ls_oct` itself scored `0`).
5. **Tier 1 bit-identical `dev`-only speedups (`T1.1–T1.5, T1.8`) worked cleanly (`0.0` diff):**
   - Phase B (`8` arms = **`2×`** `S2a`'s `4` arms, including `2` non-causal hybrid arms!) ran in **`933.19 s` (`15.55 min`)** — **faster than `S2a`'s `4`-arm `1,079.2 s` (`17.99 min`)!** Worker skew dropped to **`1.02×`** (`904.64 / 923.04 s`), `T1.1` passed **`22/22` sentinel runs with `max_diff = 0.0`**, `T1.5` hit **`96.2–96.3%`** on all three `c12` arms (`5,078/5,279`, `5,078/5,279`, `5,085/5,282`), and live `s2a_1_skirt__{p0,c12}` matched uncached `S2a` **`0/64` event diffs** on `G04` (only schema additions `per_item` & `short_lt_40ms_tuples` differed).
6. **`11` Locked Pre-Registered Predictions (`§8`, strict-falsifier rubric):** **`1 PENDING_CUSTODIAN / 1 HIT (pend. cust.) / 1 PARTIAL / 8 FALSIFIED`** (`1+1+1+8 = 11`; sensitivity: `1 PENDING / 1 HIT / 0 PARTIAL / 9 FALSIFIED` if `A-S2b-P2` uses rounded-input `G02_TB` mean `0.446350 < 0.4464` instead of stored JSON `0.4464`).

---

## 2. Cryptographic Provenance, `--selftest`, Environment, Tier 1 Verification & `44/44 PRE == POST`

- **Execution environment:** `python -I -B`, `CUDA_VISIBLE_DEVICES=""`, `DISABLE_GPU_DSP="1"`, `OMP/OPENBLAS/MKL/NUMEXPR/VECLIB_MAXIMUM/BLIS_NUM_THREADS="1"`, `PYTHONHASHSEED="0"`, `__debug__ == True`, `sys.addaudithook` active inside `main()` / `_worker_fn_*()` / `run_selftest()`, `AST top_expr == []`, `allow_pickle=False`, `0` raw private literals, `15` CPU workers, outputs strictly under `studies/G04_S2_representation/dev_run_s2b/` (`3` JSONs only).
- **Deterministic `--selftest`:** **`34/34` PASS in `30.67 s`** (`0` real audio; all `28` prior tests plus `[29/34] logsum_mm_monotone_and_invariants (wT1=0.00e+00, wT6=0.00e+00, flat_eta=0.3412)`, `[30/34] logsum_bright49_and_suboct_swap (S_b49=[49], swap=[61]->[49])`, `[31/34] tb1_post_fix_and_tighter_s2a (old=[48, 60]->new=[48], 3 tight S2-A pass)`, `[32/34] predictive_se_ild_and_cal (max_z_pred=8.6425, z_pred=5.0, exceeds=True)`, `[33/34] hybrid_prop_and_proxy (S_hyb=[51, 62], S_act=[48, 64])`, `[34/34] t15_proxy_cache_bit_id_and_collision (f3kron & nmf_ls 0.0 diff, 9/9 collision misses, deepcopy safe)`).
- **Logged `pins` (`cal_meta["pins"]`, `21` total):** `D-S2-1..12, D-S2-14, D-S2b-1..6, T1.1, T1.5`.
- **Backup & `D-S2b-sync` status:** `scripts/sync_drive_assets.py` (`25,898 B`, `571` lines, `c9914412222eba3b51033b6daf85cbe98f7cd858033b7fc0bd958334170e69d3`) untouched while the resumed guarded Tier 3 `AB-Lab/` upload (`--skip-offline`) is running (`environment/DRIVE_MANIFEST.json`: `47` total archives, `32` `tier3_ab_lab/` shards verified as of `18:11-05:00`, `separation.part05.tar` packing). `D-S2b-sync` (`quiet_names` & `is_vault` passed to `build_tar_from_files`) is queued to apply strictly after Tier 3 completes and before any future `--tiers vault` run.
- **Directory hygiene note (`#498 S2-N1`):** `studies/G04_S2_representation/__pycache__/` is empty (`[]`, `0` `.pyc` files) but still held by a OneDrive directory lock (`WinError 5`); removal will be retried at Entry 067 closure.

### Primary `G04-S2b` Artifact Manifest (Exact Bytes, Lines & Full SHA-256)

| File | Bytes | Lines | Full SHA-256 | Notes |
|---|---:|---:|---|---|
| `G04_S2_PROTOCOL.md` (`v1.1`) | `35,351` | `216` | `75b7e99340d70023a79ada8e123ac5f2946a6841c8faca389b6b86c8e51fb17c` | Frozen Entry 065; **untouched** |
| `G04_S2A_REPORT.md` | `45,021` | `277` | `2b4dbebca192fafb98833831fd315cddc7c280bcb0f68a8a94005394ee937143` | Immutable Entry 066; **untouched** |
| `G04_S2B_ADDENDUM.md` | `20,859` | `116` | `68e61e3cb2211f82451e9865f900876a7d8252217c7ca892da3b389d6ea5628a` | Frozen pre-run addendum; **untouched** |
| `g04_s2_observer.py` | `180,983` | `3,723` | `0a5517d3266b8f571e697e57b73781ed83a30e0c53f8b68e5c1757973bf36eca` | **Identical across Phase A & B**; `34/34` selftest |
| `eval_g04_s2.py` | `118,061` | `2,115` | `239e9980455529dcc060ec7224ba41e5ece291eb8b5c89e8d0f7ee981cbc5d3b` | **Identical across Phase A & B** (Addendum C Cond. 3) |
| `dev_run_s2b/g04_s2b_phase_a_results.json` | `370,099` | `14,440` | `9ce8d130f8190b4bf18cc58bff029623aa9365fdfe43842e8eb9e47f185b3d93` | `2026-12-17T22:47:56Z`, `1,815.07 s`, `148` items, `NF=0` |
| `dev_run_s2b/g04_s2b_phase_b_results.json` | `839,892` | `29,154` | `e6d080c37cd96b7a919c57a1f9000316d90a11b22acda4461606ac91aab5067a` | `2026-12-17T23:07:02Z`, `933.19 s`, `288` items, `NF=0` |
| `dev_run_s2b/g04_s2b_phase_b_events.json` | `722,071` | `1` | `977e5438928096d6d6b755f7af307dc949b84a86bcf8918913b9d72a2903e519` | Strictly `64` `G04` `dev` items (`8` TB + `56` TA), `NF=0` |
| `dev_run_s2a/g04_s2a_phase_a_results.json` | `290,944` | `11,265` | `c2588147cc383bb07c7802953720811cd7c75fcdf01d74c75a672239ba022c57` | Frozen `S2a`; **untouched** |
| `dev_run_s2a/g04_s2a_phase_b_results.json` | `411,378` | `14,273` | `81273f29cc2a1439e1c0195c57850a2ccb82e9573f3bc02e7a59befb75dadcd1` | Frozen `S2a` (`T1.1` source); **untouched** |
| `dev_run_s2a/g04_s2a_phase_b_events.json` | `356,296` | `1` | `66107ef7e2d47cbd269cb5a91ac8052fe92118524db4a5c8aca3cbe6f34101aa` | Frozen `S2a` (`T1.1` source); **untouched** |

### Run Integrity Counters & Tier 1 Verification (`dev`-Only, `0.0` Diff)

| Metric | Phase A (`g04_s2_phase_a_v1`, `s2b`) | Phase B (`g04_s2_phase_b_v1`, `s2b`) |
|---|---:|---:|
| `utc_timestamp` | `2026-12-17T22:47:56Z` | `2026-12-17T23:07:02Z` |
| `wall_s` (breakdown) | `1,815.07 s` (P1 `1,282.48 s`, P2 `530.96 s`) | `933.19 s` (workers `929.12 s`) |
| `T1.3` single `cal48/cal441` build in `main()` | `33.03 s` (`init max = 3.5 s`) | `31.77 s` (`init max = 2.7 s`) |
| `T1.2` worker min / max (skew, `15` workers) | P1 `1,040.03 / 1,275.80 s` (`1.23×`); P2 `416.82 / 530.61 s` (`1.27×`) | `904.64 / 923.04 s` (**`1.02×`**) |
| `n_items` / arms | `148` / `12` (`10` P1 + `2` P2, `T1.4` persistent) | `288` / `8` (`4` reps × `{p0, c12}`) |
| `sha_pre_eq_post` (`n_shas_verified`) | `True` (`44/44`) | `True` (`44/44`; `0` diffs vs Phase A) |
| `nonfinite_count` (logged & recursive) | `0` (`0`) | `0` (`0` results, `0` events) |
| `f1_max_inv_delta` | — | `0.0` |
| `blind_v4 / retired / enrollment / bank` | `0 / 0 / 0 / 0` | `0 / 0 / 0 / 0` |
| `c_free_gb_pre` -> `c_free_gb_post` *(dec GB)* | `72.863` -> `72.573` | `72.425` -> `82.651` *(Tier 3 tar staging)* |

- **`44/44 PRE == POST` verification:** `37/39` unchanged vs `S2a` (`G04_S2A_REPORT.md §2`; the `2` intentionally updated `S2b` source files are `g04_s2_observer.py` `0a5517d3...` and `eval_g04_s2.py` `239e9980...`), plus `5` newly added immutable `S2a/S2b` files (`G04_S2A_REPORT.md`, `g04_s2a_phase_a_results.json`, `g04_s2a_phase_b_results.json`, `g04_s2a_phase_b_events.json`, `G04_S2B_ADDENDUM.md`) — all `44/44` verified bit-identical across Phase A pre/post AND Phase B pre/post (`0` diffs).
- **Exact `0.0` parity (`8/8`):**
  - Phase A: `s2_0_g04_diff = 0.0` (`0.4655`), `s2_0_g03_diff = 0.0` (`0.4686`), `s2_0_g02_diff = 0.0` (`0.5538`), `s2b_0_g03_diff = 0.0` (`0.3449`). Both `s2_0_f3kron_ref` and `s2a_1_skirt` `g04_tb_slices["all_8"]` are 100% identical to `S2a`.
  - Phase B: `s2_0_f3kron_ref__p0_m50_diff = 0.0`, `__p0_g03_diff = 0.0`, `__c12_m50_diff = 0.0`, `__c12_g03_diff = 0.0`.
- **`T1.1` (`s2_0` reuse from `S2a`, strictly `dev`-only):** Verified exact SHAs `81273f29...` & `66107ef7...`; live-ran `11` sentinels (`22` runs: `G04_TB::g4d_01`, `g4d_05`, `G04_TA::M7_08_ctrl_single_pluck_no_oct_async`, `R0_01_scale_05x_3trk_plate`, `R0_02_scale_20x_3trk_plate`, plus all `6` `G02_TB` mixes `g2d_01..06`). **`s2_0_sentinel_max_diff = 0.0` (`22/22 PASS`)**; `G02_TB` aggregate parity exact (`p0: 0.3228/0.4525/0.3052/31`, `c12: 0.3221/0.4515/0.3045/31`).
- **`T1.5` (`S3aProxyG04S2` cache, strictly `dev`-only):** `proxy_cache_enabled = True`; fresh `s3a_cache = {}` passed into `g04_s1.track_notes_g04s1` on every call; full Addendum B `#506` key (incl. `nmf_model_hash` for `s2b_hybrid_prop`). Cache hit rates on `c12` (warmed by `p0` on the same `(song, rep, worker)`): `s2a_1_skirt__c12` **`5,078 / 5,279` (`96.2%`, `201` misses)**, `s2a_1_step2only__c12` **`5,078 / 5,279` (`96.2%`, `201` misses)**, `s2b_hybrid_prop__c12` **`5,085 / 5,282` (`96.3%`, `197` misses)**. Live cached `s2a_1_skirt__{p0,c12}` vs uncached `S2a` had **`0/64` event diffs** and **`0` metric diffs** across all `288` items (sole JSON diffs vs `S2a` are the newly added `shield.g02_tb.per_item` and `short_lt_40ms_detail.short_lt_40ms_tuples` fields).

---

## 3. Zero-Shot Calibration Provenance (`cal_meta`, `0` Real Audio)

- **Legacy Parts 1 & 2 (`14/14` keys bit-identical to `S2a` at both `48 kHz` and `44.1 kHz`):** `n_z_ild_qualifying_bands = 71`, `max_z_ild_null = 34.5702` (`48`) / `34.9784` (`44.1`), `z_ild_cal = 5.0`, legacy `nmf_lam_l1 = 0.5, nmf_tau_h = 0.35, nmf_delta_oct = 2.0` (`nmf_zero_fp_found = False`, `fp/tp = 11/5` stack & `t1`, `n_null = 8`), legacy `g03_nmf = (1.5, 0.22)`.
- **New `G04-S2b` Calibration Fields (`13` single-note nulls + `2` `-12 dB` multi-note recall controls [`6` GT notes]):**

| Sample Rate | `max_z_ild_null_pred` (`z_pred`, `exceeds`) | `nmf_ls` `(lam, tau, drel)` | `ls_zero_fp_found` | Stacked `fp / tp` (`13`) | `T=1` `fp / tp / fn` (`13`) | Ctrl `tp / fn / fp` (`6`) | `64`-pt curve summary |
|---|---|---|---|---|---|---|---|
| `48 kHz` | **`8.6425`** (`5.0`, `True`) | `(30.0, 0.25, 0.20)` | `False` | **`0 / 13`** | `2 / 12 / 1` | `4 / 2 / 0` | `5/64` have `fp_stk=0`; `min fp_t1=2` |
| `44.1 kHz` | **`8.7446`** (`5.0`, `True`) | `(30.0, 0.25, 0.02)` | `False` | **`0 / 13`** | `4 / 11 / 2` | `4 / 2 / 0` | `4/64` have `fp_stk=0`; `min fp_t1=4` *(4-way tie on `drel`, lex picked `0.02`)* |

- *Interpretation:* Predictive `SE(ILD)` (`std * sqrt(1 + 1/ns)`, floor `0.08`) reduced `max_z_ild_null` by **`4.0×`** (`34.57 -> 8.64` at `48 kHz`, `34.98 -> 8.74` at `44.1 kHz`), still above the `5.0` safety ceiling. On log-sum NMF, the joint `13`-null stacked fit achieved **perfect `0 FP / 13/13 TP`** at both sample rates (eliminating all `11` stacked FPs from `S2a`!), while `ls_zero_fp_found` stayed `False` solely because `T=1` frozen-model scoring still emits `2` (`48 kHz`) / `4` (`44.1 kHz`) FPs. At `44.1 kHz`, `(30.0, 0.25, drel)` tied identically across `drel ∈ {0.02, 0.05, 0.10, 0.20}`, so lexicographic tie-break picked `drel = 0.02` (meaning all `44.1 kHz` Tier B mixes `G01–G04` ran with `drel = 0.02` vs `0.20` at `48 kHz`). Both sample rates missed `2/6` `-12 dB` control notes (`0` control FPs).

---

## 4. Phase A · Open-Loop Oracle Ablation (`148` Items, `4,153` Clusters, `12` Arms)

`advancement`: `g03_binding_bar = 0.4686`, `g03_milestone_bar = 0.4752`, `se_ild_base = "s2a_1_skirt"`, `s2a_advancing = ['s2a_1_skirt', 's2a_1_step2only', 's2a_1_skirt12', 's2c_2_pred_ild']`, `best_s2a = 's2c_2_pred_ild'`, `best_tighter_s2a = 's2a_1_step2only'`, **`s2b_advancing = []`**, `best_s2b = None`, `s2b_milestone_plus_d = ['s2b_hybrid_prop']`. Parked mono inharmonicity probe skipped (`{"skipped": true, "reason": "parked_mono_probe_Entry066"}`).

### 4.1 Complete `12`-Arm Scorecard — Accuracy & Shields

| Arm | `G4 all_8` (`P / R`) | `G4 raw / dbl` | `G4 AU / PR` | `G4 2t / 3t / 4t` | `G4 fth / nat / vs / tp` | `G3 all_12` (`AU / PR`) | `G3 2t / 3t / 4t` | `G3 fth / hi4` | `G2 TB` (`AU`) | `G1 TB` (`AU`) | `TA8 / TA7` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `s2_0_f3kron_ref` | `0.4655` (`0.6041/0.3893`) | `0.4680/0.4993` | `0.8432/0.4673` | `0.6636/0.4321/0.3344` | `0.6270/0.5060/0.4251/0.4887` | `0.4686` (`0.8220/0.3924`) | `0.4762/0.4630/0.4701` | `0.5115/0.5930` | `0.5538` (`0.8713`) | `0.4935` (`0.8889`) | `0.8915/0.8992` |
| **`s2a_1_skirt`** | `0.4695` (`0.6053/0.3941`) | `0.4714/0.5030` | `0.8481/0.4729` | `0.6643/0.4376/0.3384` | `0.6310/0.5131/0.4259/0.4924` | `0.4705` (`0.8272/0.3961`) | `0.4814/0.4614/0.4759` | `0.5106/0.5915` | `0.5528` (`0.8739`) | `0.4953` (`0.8924`) | `0.8933/0.9002` |
| `s2a_1_step2only` | `0.4694` (`0.6052/0.3940`) | `0.4713/0.5030` | `0.8477/0.4725` | `0.6643/0.4374/0.3384` | `0.6308/0.5129/0.4259/0.4924` | `0.4704` (`0.8270/0.3965`) | `0.4812/0.4613/0.4759` | `0.5103/0.5917` | `0.5530` (`0.8740`) | `0.4954` (`0.8924`) | `0.8933/0.9002` |
| `s2a_1_skirt12` | `0.4689` (`0.6055/0.3933`) | `0.4701/0.5023` | `0.8469/0.4719` | `0.6636/0.4374/0.3371` | `0.6308/0.5118/0.4260/0.4925` | `0.4689` (`0.8257/0.3946`) | `0.4782/0.4608/0.4744` | `0.5101/0.5912` | `0.5534` (`0.8735`) | `0.4947` (`0.8917`) | `0.8928/0.8992` |
| `s2a_1_fl15` | `0.4680` (`0.6057/0.3918`) | `0.4699/0.5015` | `0.8463/0.4705` | `0.6659/0.4348/0.3366` | `0.6295/0.5105/0.4256/0.4905` | `0.4714` (`0.8265/0.3961`) | `0.4825/0.4626/0.4753` | `0.5116/0.5933` | `0.5523` (`0.8726`) | `0.4920` (`0.8897`) | `0.8919/0.9002` |
| `s2c_2_pred_ild` | **`0.4696`** (`0.6056/0.3942`) | `0.4715/0.5032` | `0.8481/0.4731` | `0.6643/0.4379/0.3384` | `0.6310/0.5131/0.4262/0.4930` | `0.4705` (`0.8272/0.3961`) | `0.4814/0.4614/0.4759` | `0.5106/0.5915` | `0.5528` (`0.8739`) | `0.4953` (`0.8924`) | `0.8933/0.9002` |
| `s2b_hybrid_prop`‡ | `0.4646` (`0.5753/0.4063`) | `0.4681/0.4971` | **`0.8656/0.4779`** | `0.6505/0.4350/0.3378` | `0.6110/0.5077/0.4215/`**`0.4992`** | **`0.4843`** (**`0.8503/0.4181`**) | `0.4979/0.4710/`**`0.4970`** | `0.5201/0.6038` | **`0.5695`** (**`0.8999`**) | **`0.5056`** (**`0.9178`**) | `0.8910/0.8962` |
| `s2b_0_nmf_legacy` | `0.4460` (`0.5377/0.4095`) | `0.3859/0.4519` | `0.8477/0.4486` | `0.5520/0.3735/`**`0.4849`** | `0.4948/0.4457/0.4463/0.4439` | `0.3449` (`0.8244/0.3280`) | `0.2200/0.4262/0.3508` | `0.3192/0.3921` | `0.5042` (`0.8833`) | `0.4548` (`0.8868`) | `0.6261/0.5821` |
| `s2b_ctrl_leg_hp` | `0.4347` (`0.5409/0.3904`) | `0.3750/0.4396` | `0.8324/0.4417` | `0.5481/0.3608/0.4691` | `0.4876/0.4324/0.4369/0.4279` | `0.3381` (`0.8155/0.3207`) | `0.2177/0.4186/0.3374` | `0.3160/0.3877` | `0.4982` (`0.8787`) | `0.4474` (`0.8776`) | `0.6265/0.5714` |
| `s2b_ls_base` | `0.4040` (`0.6012/0.3234`) | `0.3473/0.4092` | `0.7052/0.4048` | `0.5613/0.3268/0.4010` | `0.4914/0.4034/0.4046/0.3831` | `0.3339` (`0.7048/0.3094`) | `0.2303/0.4100/0.3129` | `0.3122/0.3841` | `0.4941` (`0.8372`) | `0.4366` (`0.7973`) | `0.8397/0.8376` |
| **`s2b_ls_oct`** | `0.4289` (**`0.6241`**`/0.3482`) | `0.3890/0.4352` | `0.7370/0.4399` | `0.6584/0.3395/0.3783` | `0.5715/0.4588/0.3990/0.3853` | `0.3581` (`0.7215/0.3304`) | `0.2536/0.4376/0.3282` | `0.3437/0.4350` | `0.5094` (`0.8512`) | `0.4822` (`0.8238`) | `0.8517/0.8448` |
| `s2b_ls_m6` | `0.4279` (`0.6202/0.3479`) | `0.3892/0.4344` | `0.7393/0.4390` | `0.6521/0.3383/0.3830` | `0.5649/0.4550/0.4008/0.3868` | `0.3586` (`0.7229/0.3324`) | `0.2499/0.4426/0.3241` | `0.3424/0.4343` | `0.5110` (`0.8521`) | `0.4809` (`0.8243`) | `0.8491/0.8438` |

`‡` `s2b_hybrid_prop` is a **`non-advancing exploratory dev probe` (`0.4646 <= 0.4655`, `−0.0009` miss) and `non-causal`** (Addendum C Condition 2).

### 4.2 Complete `12`-Arm Scorecard — Safety, Controls, Symmetry & Gates

| Arm | `G1sc` (`pre`) | `G4 M6_07,08` | `G3 M6_07,08` | `M7_08` `(oct,oth_f/t,F1,tp/fp/fn,AU,PR)` | `R0_05` `(G4/G3)` | `M1_02 / M1_04` | `sil2` (`wnnr`) | `rest` `(sil, wet)` | `R0 max` `(G4/G3)` | `L<->R` max | Gates |
|---|---|---|---|---|---|---|---|---|---:|---:|---|
| `s2_0_f3kron_ref` | `1/18` (`0`) | `(0,0),(0,0)` | `(0,0),(0,0)` | `(1, 2/3, 0.6923, 9/7/1, 0.9408, 0.7682)` | `0.80/0.80` | `0.7143/0.7586` | `0` (`0`) | `0+0, 32+19` | `2.08e-17/2.05e-15` | `3.968e-04` | `16/17` |
| `s2a_1_skirt` | `1/18` (`0`) | `(0,0),(0,0)` | `(0,0),(0,0)` | `(0, 1/1, 0.8333, 10/4/0, 0.9982, 0.9327)` | `0.80/0.80` | `0.7143/0.7458` | `0` (`0`) | `0+0, 32+19` | `2.08e-17/2.05e-15` | `3.968e-04` | **`17/17`** |
| `s2a_1_step2only` | `1/18` (`0`) | `(0,0),(0,0)` | `(0,0),(0,0)` | `(0, 1/1, 0.8333, 10/4/0, 0.9982, 0.9327)` | `0.80/0.80` | `0.7143/0.7458` | `0` (`0`) | `0+0, 32+19` | `2.08e-17/2.05e-15` | `3.968e-04` | **`17/17`** |
| `s2a_1_skirt12` | `1/18` (`0`) | `(0,0),(0,0)` | `(0,0),(0,0)` | `(0, 1/1, 0.8333, 10/4/0, 0.9982, 0.9327)` | `0.80/0.80` | `0.7143/0.7458` | `0` (`0`) | `0+0, 32+19` | `2.08e-17/2.05e-15` | `3.968e-04` | **`17/17`** |
| `s2a_1_fl15` | `1/18` (`0`) | `(0,0),(0,0)` | `(0,0),(0,0)` | `(1, 2/3, 0.6923, 9/7/1, 0.9408, 0.7682)` | `0.80/0.80` | `0.7143/0.7458` | `0` (`0`) | `0+0, 32+19` | `2.08e-17/2.05e-15` | `3.968e-04` | `16/17` |
| `s2c_2_pred_ild` | `1/18` (`0`) | `(0,0),(0,0)` | `(0,0),(0,0)` | `(0, 1/1, 0.8333, 10/4/0, 0.9982, 0.9327)` | `0.80/0.80` | `0.7143/0.7458` | `0` (`0`) | `0+0, 32+19` | `2.08e-17/2.05e-15` | `3.968e-04` | **`17/17`** |
| `s2b_hybrid_prop`‡ | `1/18` (`0`) | `(0,0),(0,0)` | `(0,0),(0,0)` | `(0, 1/1, 0.8333, 10/4/0, 0.9982, 0.9327)` | `0.80/0.80` | `0.7143/0.8000` | `0` (`1`) | `0+0, 32+19` | `2.08e-17/2.05e-15` | `3.968e-04` | **`17/17`** |
| `s2b_0_nmf_legacy` | `17/18` (`0`) | `(2,1),(3,2)` | `(2,1),(3,2)` | `(4, 0/0, 0.0000, 0/19/10, 0.8651, 0.1246)` | `0.3333/0.2222` | `0.8710/0.7586` | `0` (`1`) | `0+0, 21+9`† | `0.0/0.0` | `8.142e+00` | `8/17` |
| `s2b_ctrl_leg_hp` | `17/18` (`17`) | `(2,1),(3,2)` | `(2,1),(3,2)` | `(4, 0/0, 0.0000, 0/18/10, 0.8694, 0.1299)` | `0.3333/0.2222` | `0.8525/0.7586` | `0` (`0`) | `0+0, 32+19` | `0.0/0.0` | `7.105e-15` | `8/17` |
| `s2b_ls_base` | `16/18` (`16`) | **`(0,0),(0,0)`** | **`(0,0),(0,0)`** | `(4, 0/0, 0.0000, 0/15/10, 0.8899, 0.1532)` | **`1.00/1.00`** | `0.8276/0.6923` | `0` (`0`) | `0+0, 32+19` | `0.0/0.0` | `1.421e-14` | `13/17` |
| **`s2b_ls_oct`** | `15/18` (`16`) | **`(0,0),(0,0)`** | **`(0,0),(0,0)`** | **`(0, 0/0, 0.8333, 10/4/0, 0.9942, 0.7143)`** | **`1.00/1.00`** | `0.7857/0.6667` | `0` (`0`) | `0+0, 32+19` | `0.0/0.0` | `1.421e-14` | `14/17` |
| `s2b_ls_m6` | `15/18` (`16`) | **`(0,0),(0,0)`** | **`(0,0),(0,0)`** | **`(0, 0/0, 0.8333, 10/4/0, 0.9942, 0.7143)`** | **`1.00/1.00`** | `0.7857/0.6122` | `0` (`0`) | `0+0, 32+19` | `0.0/0.0` | `1.776e-14` | `13/17` |

- `wnnr` = non-gating `white_noise_no_ref` diagnostic (`eval_g04_s2.py:L620`). `s2b_hybrid_prop` scored `1` because `extract_nmf_ls_proposals(..., thr=-0.5)` returns sub-threshold (`−0.5 < raw_val <= 0`) candidates that bypass Step 1 `ok_tonal` (`g04_s2_observer.py:L733–741, L789–792`).
- `†` `s2b_0_nmf_legacy` `rest_split.g03.wet_fp` shifted `10` (`S2a`) -> `9` (`S2b`) because `eval_g04_s2.py:L502–508` now filters `r_t <= 1e-6 * s_ref_it` true-silent rest frames out before calling `g03_s1.infer_song_f3_nmf(frames + act_rest, ...)` (active `frames` at `L499` are untouched: `s2b_0_g03_diff = 0.0`). `min_r_t` unchanged: `2.882144784754937e-12` (`G04`), `1.0382451861091561e-09` (`G03`).
- **Exact failed Phase A gates per arm:**
  - `s2a_1_skirt`, `s2a_1_step2only`, `s2a_1_skirt12`, `s2c_2_pred_ild`, `s2b_hybrid_prop` (`17/17`): `[]`.
  - `s2_0_f3kron_ref`, `s2a_1_fl15` (`16/17`): `['g04_m7_08_oct_0']`.
  - `s2b_ls_oct` (`14/17`): `['g01_sync_le_1_18', 'noncol_g3d_02', 'noncol_g3d_08']`.
  - `s2b_ls_base` (`13/17`): `['g04_m7_08_oct_0', 'g01_sync_le_1_18', 'noncol_g3d_02', 'noncol_g3d_08']`.
  - `s2b_ls_m6` (`13/17`): `['g01_sync_le_1_18', 'noncol_g3d_02', 'noncol_g3d_08', 'noncol_m1_04']` (`0.6122 < 0.7586 − 0.10 = 0.6586`).
  - `s2b_0_nmf_legacy`, `s2b_ctrl_leg_hp` (`8/17`): `['g04_m6_07_clean', 'g04_m6_08_clean', 'g03_m6_07_clean', 'g03_m6_08_clean', 'g04_m7_08_oct_0', 'g01_sync_le_1_18', 'r0_05_imd_ge_08', 'noncol_g3d_02', 'noncol_g3d_08']`.

### 4.3 Phase A Per-Item `G04_TB` (`snd_f1`) & Key `G03_TB` Mixes

| Arm | `g4d_01` | `g4d_02` | `g4d_03` | `g4d_04` | `g4d_05` | `g4d_06` | `g4d_07` | `g4d_08` | `W/T/L` | `G03` `02 / 08 / 11 / 12` (`W/T/L`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `s2_0_f3kron_ref` | `0.6247` | `0.5539` | `0.4420` | `0.4033` | `0.7025` | `0.1971` | `0.5353` | `0.2654` | ref | `0.5224 / 0.3533 / 0.4192 / 0.3825` |
| `s2a_1_skirt` | `0.6283` | `0.5645` | `0.4476` | `0.4119` | `0.7003` | `0.2011` | `0.5372` | `0.2649` | `6/0/2` | `0.5357 / 0.3571 / 0.4197 / 0.3888` (`8/0/4`) |
| `s2a_1_step2only` | `0.6283` | `0.5638` | `0.4476` | `0.4119` | `0.7003` | `0.2011` | `0.5372` | `0.2649` | `6/0/2` | `0.5357 / 0.3543 / 0.4197 / 0.3888` (`8/0/4`) |
| `s2a_1_skirt12` | `0.6269` | `0.5651` | `0.4478` | `0.4072` | `0.7003` | `0.1996` | `0.5372` | `0.2670` | `7/0/1` | `0.5357 / 0.3571 / 0.4188 / 0.3863` (`6/1/5`) |
| `s2a_1_fl15` | `0.6269` | `0.5568` | `0.4492` | `0.4090` | `0.7048` | `0.2014` | `0.5318` | `0.2642` | `6/0/2` | `0.5376 / 0.3552 / 0.4215 / 0.3863` (`8/0/4`) |
| `s2c_2_pred_ild` | `0.6283` | `0.5645` | `0.4476` | `0.4119` | `0.7003` | `0.2011` | `0.5384` | `0.2649` | `6/0/2` | `0.5357 / 0.3571 / 0.4197 / 0.3888` (`8/0/4`) |
| `s2b_hybrid_prop`‡ | `0.6289` | `0.5319` | `0.4620` | `0.4078` | `0.6722` | `0.2096` | `0.5365` | `0.2678` | `6/0/2` | `0.5308 / 0.3636 / 0.4374 / 0.4138` (`9/0/3`) |
| `s2b_0_nmf_legacy` | `0.4017` | `0.3805` | `0.4222` | `0.5782` | `0.7022` | `0.2257` | `0.4655` | `0.3916` | `3/0/5` | `0.0896 / 0.1031 / 0.6054 / 0.4691` (`2/0/10`) |
| `s2b_ctrl_leg_hp` | `0.3973` | `0.3665` | `0.3977` | `0.5682` | `0.6989` | `0.2207` | `0.4581` | `0.3700` | `3/0/5` | `0.0842 / 0.1031 / 0.5808 / 0.4489` (`2/0/10`) |
| `s2b_ls_base` | `0.3988` | `0.3517` | `0.3421` | `0.5209` | **`0.7238`** | `0.1893` | `0.4242` | `0.2811` | `3/0/5` | `0.0917 / 0.1042 / 0.6105 / 0.3860` (`2/0/10`) |
| `s2b_ls_oct` | `0.5980` | `0.3976` | `0.3492` | `0.4904` | `0.7188` | `0.1896` | `0.4214` | `0.2662` | `3/0/5` | `0.1632 / 0.0909 / 0.6256 / 0.3929` (`3/0/9`) |
| `s2b_ls_m6` | `0.5854` | `0.3905` | `0.3559` | `0.4881` | `0.7188` | `0.1891` | `0.4176` | `0.2779` | `3/0/5` | `0.1721 / 0.0856 /` **`0.6292`** `/ 0.3797` (`1/0/11`) |

- **`s2b_hybrid_prop`‡ vs `s2_0` all-12 `G03_TB` (`9W/0T/3L`):** `g3d_01 +0.0816`, `02 +0.0084`, `03 −0.0017`, `04 +0.0140`, `05 −0.0146`, `06 +0.0223`, `07 −0.0134`, `08 +0.0103`, `09 +0.0119`, `10 +0.0199`, `11 +0.0182`, `12 +0.0313`. **`G04_TB` deltas:** `[+0.0042, −0.0220, +0.0200, +0.0045, −0.0303, +0.0125, +0.0012, +0.0024]` (`mean = 0.464587`).
- **`G04_TA` tier means (key arms):** `s2_0`: `M1 0.7148, M2 0.9180, M3 0.9465, M4 0.9042, M5 1.0000, M6 0.8773, M7 0.9027, R0 0.8686`. `s2a_1_skirt / step2only / s2c_2_pred_ild` (identical): `M1 0.7176, M7 0.9145` (other 6 unchanged). `s2b_hybrid_prop`‡: `M1 0.7243, M7 0.9220, R0 0.8353` (other 5 unchanged). `s2b_ls_oct`: `M1 0.7837, M2 0.8638, M3 0.9232, M4 0.8730, M5 0.8500, M6 0.8379, M7 0.8274, R0 0.8545`.
- **`s2a_1_step2only` vs `s2a_1_skirt` Phase A per-item diffs:** `G04`: strictly `g4d_02` (`0.5645 -> 0.5638`). `G03`: `g3d_04` (`0.6575 -> 0.6564`), `g3d_07` (`0.6753 -> 0.6775`), `g3d_08` (`0.3571 -> 0.3543`), `g3d_09` (`0.4079 -> 0.4083`).

### 4.4 NMF Diagnostics (`nmf_diag`), `se_ild_diag` & `M6_05/06` Prefix Control

| Arm | `n_pruned` | `n_reg0/1` | `mean_a_bg` | `g_b_minmax` | `g_b_db_span` (`mean / G04 / max`) | `alpha_m_mean` (`a0..a6`) | `a01_share` (`mean [min, max]`) |
|---|---:|---|---:|---|---|---|---|
| `s2b_ctrl_leg_hp` | `0` | `4153/0` | `9.200675` | `[1.0, 1.0]` | `0.0 / 0.0 / 0.0 dB` | `[0.5812, 0.2903, 0.0118, 0.0876, 0.0219, 0.0058, 0.0016]` | `0.8715 [0.6628, 0.9988]` |
| `s2b_ls_base` | `0` | `4153/0` | `4.931829` | `[0.41855, 2.87001]` | `3.3595 / 3.3099 / 8.2829 dB` | `[0.2988, 0.1441, 0.0227, 0.1762, 0.2631, 0.0547, 0.0403]` | **`0.4430 [0.0003, 0.9361]`** |
| `s2b_ls_oct` | **`455`** | `4153/0` | `4.931829` | `[0.41855, 2.87001]` | `3.3595 / 3.3099 / 8.2829 dB` | `[0.2988, 0.1441, 0.0227, 0.1762, 0.2631, 0.0547, 0.0403]` | **`0.4430 [0.0003, 0.9361]`** |
| `s2b_ls_m6` | **`473`** | `4153/0` | `4.947022` | `[0.43627, 2.86852]` | `3.3567 / 3.3320 / 8.1791 dB` | `[0.2991, 0.1459, 0.0233, 0.1790, 0.2540, 0.0574, 0.0413]` | `0.4450 [0.0005, 0.9344]` |

- **`M6_05/06` Prefix Control (`no_prefix -> with_prefix`, `chord_idx=4`):**
  - `s2b_0_nmf_legacy`: `G04_M6_05` `1.0000 -> 0.8889` (`+74`); `G04_M6_06` `0.5882 -> 0.5882`; `G03_M6_05` `1.0000 -> 1.0000`; `G03_M6_06` `0.6154 -> 0.6154`.
  - `s2b_ctrl_leg_hp`: `G04_M6_05` `1.0000 -> 0.8000` (`+70,74`); `G04_M6_06` `0.5556 -> 0.5882`; `G03_M6_05` `1.0000 -> 1.0000`; `G03_M6_06` `0.5000 -> 0.6154`.
  - `s2b_ls_base`: `G04_M6_05` **`1.0000 -> 1.0000`**; `G04_M6_06` `0.6667 -> 0.6667` (`[48,55,63,72]`); `G03_M6_05` **`1.0000 -> 1.0000`**; `G03_M6_06` `0.5714 -> 0.5714` (`[64,67]`).
  - `s2b_ls_oct`: `G04_M6_05` **`1.0000 -> 1.0000`**; `G04_M6_06` **`0.7500 -> 0.7500`** (`[36,48,63] -> [36,60,63]`); `G03_M6_05` **`1.0000 -> 1.0000`**; `G03_M6_06` `0.5714 -> 0.5714` (`[40,67]`).
  - `s2b_ls_m6`: `G04_M6_05` **`1.0000 -> 1.0000`**; `G04_M6_06` **`0.7500 -> 0.7500`** (`[48,55,63] -> [36,60,63]`); `G03_M6_05` **`1.0000 -> 1.0000`**; `G03_M6_06` `0.5714 -> 0.5714` (`[40,67]`).
- **`se_ild_diag` (`s2c_2_pred_ild`):** `{'band_eval': 7806, 'band_pass': 488, 'chimera_eval': 1648}`.

---

## 5. Phase B · Paired `4×2` Closed-Loop `30`-Mix `dev` Shield (`288` Items, `8` Arms)

Invoked per Entry 066 · Addendum C (`#508`, Option B): `--phase b --run-tag s2b --phase-b-arms s2_0_f3kron_ref,s2a_1_skirt,s2a_1_step2only,s2b_hybrid_prop --reuse-s2-0-from dev_run_s2a --proxy-cache`. Explicit `WINNER_S3B_CFG` + explicit `G04S1Config` + fresh `s3a_cache = {}` on every call.

### 5.1 Complete `8`-Arm Phase B Scorecard

| Arm | `G4 M50s` (`med`) | `G4 raw / dbl` | `Off50 / Fr100` | `TF1 / ARI` (`idsw, k`) | `dens` `[min, max]` | `d4 / d2:d4 / smF` | `TA8` (`M7`) | `sweep` | `M7_03 / 06 / 07` | `M7_08` `(oct/oth/dur/M50)` | `G3 TB` (`fth, ARI, idsw, k`) | `G2 TB` (`TF1`) | `G1 TB` | `macro4 / w30` | Gates |
|---|---:|---:|---:|---|---:|---:|---:|---|---|---|---|---|---|---:|---|
| `s2_0__p0` | `0.2517` (`0.1920`) | `0.2383/0.2801` | `0.0945/0.3835` | `0.2250/0.4143` (`33, 4/8`) | `0.5354` `[0.277,1.074]` | `0.3747/2.5324/0.3872` | `0.7998` (`0.7864`) | `6/468` | `4/3 / 3(3) / 0.4444` | `(1/1/0.04/0.6667)` | `0.2867` (`0.3392,0.5386,67,6/12`) | `0.4525` (`0.3052`) | `0.4132` | `0.351025/0.327393` | `41/41`* |
| `s2_0__c12` | `0.2505` (`0.1941`) | `0.2379/0.2799` | `0.0933/0.3831` | `0.2252/0.4243` (`34, 4/8`) | `0.5461` `[0.277,1.106]` | `0.3747/2.5666/0.3927` | `0.8048` (`0.8261`) | `1/468` | `3/3 / 6(6) / 0.4444` | `(1/1/0.04/0.6667)` | `0.2873` (`0.3386,0.5447,57,3/12`) | `0.4515` (`0.3045`) | `0.4171` | `0.351600/0.327633` | `41/41`* |
| `s2a_1_skirt__p0` | `0.2507` (`0.1934`) | `0.2364/0.2795` | `0.0958/0.3811` | `0.2257/0.4250` (`28, 4/8`) | `0.5293` `[0.286,1.053]` | `0.3769/2.4951/0.3772` | `0.8007` (`0.7934`) | `6/468` | `4/3 / 3(3) / 0.4444` | **`(0/1/0.00/0.7500)`** | `0.2882` (`0.3389,0.5388,66,5/12`) | `0.4478` (`0.2978`) | `0.4161` | `0.350700/0.327173` | **`41/41`**† |
| `s2a_1_skirt__c12` | `0.2503` (`0.1991`) | `0.2361/0.2802` | `0.0947/0.3802` | `0.2243/0.4284` (`34, 5/8`) | `0.5387` `[0.286,1.085]` | `0.3769/2.5291/0.3805` | `0.8057` (`0.8331`) | `1/468` | `3/3 / 6(6) / 0.4444` | **`(0/1/0.00/0.7500)`** | `0.2890` (`0.3387,0.5379,64,2/12`) | `0.4464` (`0.3006`) | `0.4199` | `0.351400/0.327613` | `40/41` |
| `s2a_1_step2only__p0` | `0.2507` (`0.1934`) | `0.2364/0.2795` | `0.0958/0.3811` | `0.2257/0.4250` (`28, 4/8`) | `0.5293` `[0.286,1.053]` | `0.3769/2.4951/0.3772` | `0.8007` (`0.7934`) | `6/468` | `4/3 / 3(3) / 0.4444` | **`(0/1/0.00/0.7500)`** | `0.2882` (`0.3389,0.5388,66,5/12`) | `0.4478` (`0.2978`) | `0.4161` | `0.350700/0.327173` | **`41/41`**† |
| `s2a_1_step2only__c12` | `0.2503` (`0.1991`) | `0.2361/0.2802` | `0.0947/0.3802` | `0.2243/0.4284` (`34, 5/8`) | `0.5387` `[0.286,1.085]` | `0.3769/2.5291/0.3805` | `0.8057` (`0.8331`) | `1/468` | `3/3 / 6(6) / 0.4444` | **`(0/1/0.00/0.7500)`** | `0.2890` (`0.3387,0.5379,64,2/12`) | `0.4464` (`0.3006`) | `0.4199` | `0.351400/0.327613` | `40/41` |
| `s2b_hybrid_prop__p0`‡ | `0.2349` (`0.1753`) | `0.2222/0.2603` | `0.0833/0.3760` | `0.1984/0.3701` (`44, 3/8`) | `0.5832` `[0.296,1.489]` | `0.3991/2.7935/0.3960` | `0.7978` (`0.7804`) | `6/468` | `4/3 / 3(3) / 0.4000` | **`(0/0/0.00/0.7500)`** | **`0.2997`** (`0.3507,0.5555,66,5/12`) | `0.4465` (`0.2932`) | `0.4238` | `0.351225/0.328327` | `35/41` |
| `s2b_hybrid_prop__c12`‡ | `0.2373` (`0.1816`) | `0.2246/0.2640` | `0.0841/0.3763` | `0.2057/0.4057` (`38, 3/8`) | `0.5899` `[0.296,1.543]` | `0.3947/2.8786/0.3949` | `0.8028` (`0.8201`) | `1/468` | `3/3 / 6(6) / 0.4000` | **`(0/0/0.00/0.7500)`** | `0.2991` (`0.3505,0.5470,64,5/12`) | `0.4467` (`0.2935`) | **`0.4268`** | **`0.352475/0.329167`** | `35/41` |

- `*` `(is_ref/p0-relaxed)` on `s2_0__p0` and `(is_ref)` on `s2_0__c12` (`eval_g04_s2.py:L1921–1952`: `m7_08_oct_ok <= 1` for `is_ref`, `sweep_ok <= 6` & `m7_06 >= 3` & `m7_03 True` for `not is_core`). `†` `(p0-relaxed)`.
- **Exact failed Phase B gates:** `s2a_1_skirt__c12` & `s2a_1_step2only__c12` (`40/41`): `['g02_tb_nonreg']` (`0.4464 < 0.4475`). `s2b_hybrid_prop__p0` & `__c12` (`35/41`): `['g01_a5_sync_0', 'g02_tb_nonreg', 'floor_m50', 'floor_off50', 'floor_fr100', 'floor_tf1']` (floors: `0.2500 / 0.0900 / 0.3800 / 0.2200`).
- **Shared invariants across ALL `8/8` arms:** `G04/G03/G02 R0` `{"events_identical": true, "tracks_exact": true, "track_partition_ari": 1.0, "max_dt_on": 0.0, "max_dt_off": 0.0, "n": 2}` (**`24/24`!**); `same_pitch_overlaps = 0`; `nonpos_dur = 0`; `short_lt_40ms = 1` (`g04_short_lt_40ms = 0, short_lt_40ms_non_eof = 0, subset_of_allowed_preexist = True`; `short_lt_40ms_tuples = [['G02_TA::M1_03_3trk_center_m6dB', 58, 2.77, 2.8]]` on all `6` live arms, `'inherited_from_s2a_unlogged'` on `2` `T1.1`-reused `s2_0` arms); `G04/G03 M6_07/08 = (0,0),(0,0)` (`oct` & `other`); `M3_05 k_hat = 1`; `R0_06 clack_ev = 1, trem_ev = 2`; rests `0/35, 0/51, 0/54, 0/54, 0/36`; `octave_doubled_0_p12 = 0/32`; `c12` sole sweep FP `SW_m206_st03_w05` (`1/6`).
- **Per-arm control deltas on `s2b_hybrid_prop`‡ (vs identical `6` `f3kron` arms):** `G01 A5 sync_ctrl_fp`: `2/4` (vs `0/4`; note `eval_g04_dev` logs only aggregate `sync_ctrl_fp` count, not individual failing IDs); `M7_10 fp_ev`: `1` (vs `0`, added `(54, 1.3884, 1.57, track_1)`); `M1_08 fp_ev`: `5` (vs `4`, split `(52, 0.97, 1.45)` into `0.97..1.01` + `1.07..1.45`); `M7_07 n_pred`: `4` (`m50 0.4000`, `k_hat=2`, added `(36, 0.15, 0.23, track_2)`) vs `3` (`0.4444`, `k_hat=1`); `M7_08 k_hat`: `2` (vs `1`); `G03 TA7`: `0.7903` (vs `0.7833`); `G04 TA7_compat`: `0.8003` (vs `0.8018`).
- **Proxy summary (`n_calls / n_fit_frames / n_fit_reg0 / hits / misses / n_v6_proj_calls / bands`):**
  - `s2_0__p0`: `5280 / 0 / 0 / — / — / 1157 / 497,584`; `s2_0__c12`: `5280 / 0 / 0 / — / — / 1154 / 499,672` *(reused `S2a`)*.
  - `s2a_1_skirt__p0`: `5281 / 0 / 0 / 0 / 5281 / 1155 / 497,432`; `__c12`: `5279 / 0 / 0 / 5078 / 201 / 1151 / 499,140`.
  - `s2a_1_step2only__p0`: `5281 / 0 / 0 / 0 / 5281 / 1155 / 497,492`; `__c12`: `5279 / 0 / 0 / 5078 / 201 / 1151 / 499,200`.
  - `s2b_hybrid_prop__p0`‡: `5274 / 11650 / 11647 / 0 / 5274 / 1132 / 484,477`; `__c12`‡: `5282 / 11650 / 11647 / 5085 / 197 / 1136 / 488,591`.

### 5.2 Phase B Per-Item `G04_TB`, `G02_TB` & Exact Event Diffs

- **`G04_TB` (`m50_snd (n_pred, tp_snd)`; `s2a_1_step2only` is 100% identical to `s2a_1_skirt`):**

| Arm | `g4d_01` (`2t,141`) | `g4d_02` (`3t,168`) | `g4d_03` (`3t,243`) | `g4d_04` (`4t,238`) | `g4d_05` (`2t,94`) | `g4d_06` (`3t,178`) | `g4d_07` (`3t,210`) | `g4d_08` (`4t,213`) | `W/T/L` (`mean Δ`) | `tot pred / tp` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `s2_0__p0` | `0.5247 (122,69)` | `0.2768 (121,40)` | `0.1312 (77,21)` | `0.2529 (110,44)` | `0.5744 (101,56)` | `0.0932 (101,13)` | `0.1019 (104,16)` | `0.0588 (59,8)` | ref | `795 / 267` |
| `s2_0__c12` | `0.5247 (122,69)` | `0.2768 (121,40)` | `0.1354 (82,22)` | `0.2529 (110,44)` | `0.5556 (104,55)` | `0.0976 (109,14)` | `0.1019 (104,16)` | `0.0588 (59,8)` | ref | `811 / 268` |
| `s2a_1__p0` | `0.5019 (122,66)` | `0.2749 (123,40)` | `0.1274 (71,20)` | `0.2594 (109,45)` | `0.5803 (99,56)` | `0.1004 (101,14)` | `0.1032 (100,16)` | `0.0584 (61,8)` | `4/0/4 (−0.001000)` | `786 / 265` |
| `s2a_1__c12` | `0.5019 (122,66)` | `0.2749 (123,40)` | `0.1388 (74,22)` | `0.2594 (109,45)` | `0.5612 (102,55)` | `0.1045 (109,15)` | `0.1032 (100,16)` | `0.0584 (61,8)` | `5/0/3 (−0.000175)` | `800 / 267` |
| `hybrid__p0`‡ | `0.5171 (122,68)` | `0.2353 (138,36)` | `0.1308 (78,21)` | `0.2197 (117,39)` | `0.4957 (140,58)` | `0.1049 (108,15)` | `0.1032 (100,16)` | `0.0725 (63,10)` | `3/0/5 (−0.016838)` | `866 / 263` |
| `hybrid__c12`‡ | `0.5171 (122,68)` | `0.2468 (140,38)` | `0.1366 (79,22)` | `0.2266 (115,40)` | `0.4854 (145,58)` | `0.1103 (112,16)` | `0.1032 (100,16)` | `0.0725 (63,10)` | `4/0/4 (−0.013150)` | `876 / 268` |

- **`G02_TB` per-item (`m50_snd (n_pred)`; `s2a_1_step2only` is 100% identical to `s2a_1_skirt` on all `6`):**

| Arm | `g2d_01` (`116`) | `g2d_02` (`105`) | `g2d_03` (`169`) | `g2d_04` (`165`) | `g2d_05` (`212`) | `g2d_06` (`157`) | Mean of rounded | Stored `m50_snd` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `s2_0__p0` | `0.5923 (117)` | `0.3402 (89)` | `0.4935 (151)` | `0.4570 (137)` | `0.4688 (125)` | `0.3630 (124)` | `0.452467` | `0.4525` |
| `s2_0__c12` | `0.6000 (124)` | `0.3350 (92)` | `0.4920 (156)` | `0.4539 (139)` | `0.4688 (125)` | `0.3592 (127)` | `0.451483` | `0.4515` |
| `s2a_1__p0` | `0.5872 (119)` | `0.3402 (89)` | `0.4790 (152)` | `0.4503 (137)` | `0.4643 (124)` | `0.3656 (122)` | `0.447767` | `0.4478` |
| `s2a_1__c12` | `0.5950 (126)` | `0.3350 (92)` | `0.4747 (159)` | `0.4474 (139)` | `0.4643 (124)` | `0.3617 (125)` | `0.446350` | `0.4464` |
| `hybrid__p0`‡ | `0.5840 (134)` | `0.3560 (86)` | `0.4952 (154)` | `0.4481 (143)` | `0.4657 (123)` | `0.3298 (128)` | `0.446467` | `0.4465` |
| `hybrid__c12`‡ | `0.5914 (141)` | `0.3505 (89)` | `0.4860 (164)` | `0.4466 (144)` | `0.4657 (123)` | `0.3403 (131)` | `0.446750` | `0.4467` |

- **`s2a_1_skirt` vs `s2a_1_step2only` exact `G04` event diff (`1/64` items, identical on `p0` & `c12`):** `G04_TB::g4d_02` (`123` vs `123`): `only_skirt = [(39, 7.3917, 7.55, 'track_1')]`, `only_step2only = [(39, 7.3938, 7.55, 'track_1')]` (`+2.1 ms`).
- **`G04_TA` diffs vs `s2_0` (identical on `p0` & `c12`):** `s2a_1_skirt` & `s2a_1_step2only`: `1/56` (`M7_08` only). `s2b_hybrid_prop`‡: `8/56` (`M1_03 0.5714->0.6000`, `M1_06 0.5333->0.5000`, `M1_08 0.5000->0.4615`, `M3_04 0.8571->0.8276`, `M4_06 0.2857->0.2500`, `M7_07 0.4444->0.4000`, `M7_08 0.6667->0.7500`, `M7_10 1.0000->0.8889`).
- **`M7_08` closed-loop events (`p0` & `c12` identical):**
  - `s2_0`: `[(51, 0.25, 1.55, t1), (55, 0.25, 1.55, t1), (58, 0.25, 1.55, t1), (81, 0.25, 0.29, t1), (63, 0.51, 0.55, t1)]`.
  - `s2a_1_skirt` / `s2a_1_step2only`: `[(51, 0.25, 1.55, t1), (55, 0.25, 1.55, t1), (58, 0.25, 1.55, t1), (81, 0.25, 0.29, t1)]`.
  - `s2b_hybrid_prop`‡: `[(51, 0.25, 1.55, t1), (55, 0.25, 1.55, t1), (58, 0.25, 1.55, t1), (62, 0.25, 0.29, t2)]` *(emits true pitch `62` cleanly on `track_2` with `0` oct & `0` other wrong-pitch events; onset `0.25` misses `±50 ms` match to `0.325 s`, so `M50 = 0.7500`)*.

---

## 6. `G04` `2×2` & Sounding-Class Slices (Phase B `c12`)

- **Sounding-class recall (`faithful_0 / oct_m12 / oct_p12 / trans_m12 / trans_p12` out of `924 / 179 / 32 / 40 / 310`):**
  - `s2_0__p0` (`267`): `235 / 7 / 0 / 4 / 21` (`0.2543 / 0.0391 / 0.0 / 0.1000 / 0.0677`)
  - `s2_0__c12` (`268`): `236 / 8 / 0 / 4 / 20` (`0.2554 / 0.0447 / 0.0 / 0.1000 / 0.0645`)
  - `s2a_1_skirt__p0` / `step2only__p0` (`265`): `233 / 7 / 0 / 4 / 21` (`0.2522 / 0.0391 / 0.0 / 0.1000 / 0.0677`)
  - `s2a_1_skirt__c12` / `step2only__c12` (`267`): `234 / 8 / 0 / 4 / 21` (`0.2532 / 0.0447 / 0.0 / 0.1000 / 0.0677`)
  - `s2b_hybrid_prop__p0`‡ (`263`): `231 / 9 / 0 / 4 / 19` (`0.2500 / 0.0503 / 0.0 / 0.1000 / 0.0613`)
  - `s2b_hybrid_prop__c12`‡ (`268`): `235 / 10 / 0 / 4 / 19` (`0.2543 / 0.0559 / 0.0 / 0.1000 / 0.0613`)
- **`G04_TB` slices (`m50_snd / density_micro`, `c12` — `s2_0 -> s2a_1_skirt -> s2b_hybrid_prop`‡):** `native_s0` `0.2974/0.5506 -> 0.2938/0.5418 -> 0.2818/0.5772`; `varispeed_s_ne0` `0.2035/0.5410 -> 0.2068/0.5353 -> 0.1928/0.6043`; `faithful_mixes` `0.4524/0.8610 -> 0.4460/0.8610 -> 0.4164/1.0099`; `tight_pan` `0.1187/0.4106 -> 0.1210/0.3841 -> 0.1199/0.3951`; `short_med_rel_T` `0.3637/0.7849 -> 0.3606/0.7849 -> 0.3399/0.8933`; `short_med_rel_F` `0.1372/0.3927 -> 0.1399/0.3805 -> 0.1347/0.3949`; `2trk` `0.5402/0.9617 -> 0.5315/0.9532 -> 0.5012/1.1362`; `3trk` `0.1529/0.5207 -> 0.1553/0.5081 -> 0.1492/0.5394`; `4trk` `0.1559/0.3747 -> 0.1589/0.3769 -> 0.1495/0.3947`.

---

## 7. Scientific Root-Cause Summary (What `G04-S2b` Proved)

1. **`F3-NMF-ls` works physically — the remaining `G01 sc = 15/18` is a `T=1` single-note residual/template mismatch, not `L1` collapse:** Replacing unit-sum `L1` with concave EQ-invariant group log-sum MM (`a01_share 0.8715 -> 0.4430`), relaxing `mu_eq` (`3.36 dB` mean span), and adding relative `delta_oct` + sub-octave swap (`455` pruned) eliminated all `M6_07/08` and `M7_08` hallucinations on pure NMF and boosted `R0_05` to `1.0000/1.0000`. Yet `15/18` real-instrument `G01` sync controls (Clavinet/MK-80/B3/autopan/chorus/tube/comp) still emit spurious extra pitches because real-patch harmonic spectra deviate from the `7`-atom basis on single-note frames (consistent with `T=1` calibration retaining `2–4` FPs even on the `13` synthetic nulls despite `0/13` stacked FPs).
2. **`s2b_hybrid_prop` proves NMF proposals carry genuine complementary signal — they simply cannot bypass `F3-Kron`'s tonality gates:** Across all `4` Tier B suites, `s2b_hybrid_prop` achieved the highest `AUROC` (`0.8656 / 0.8503 / 0.8999 / 0.9178`), smashed `+D` (`G03 0.4843`), lifted closed-loop `G03 +0.0118` and `G01 +0.0097`, and produced `M7_08 = (0, 0)`. The `G04_TB` drop (`0.2505 -> 0.2373`) is `100%` explained by `extra_list` (`thr = -0.5`) bypassing `ok_tonal` / `h1_pass` (`L733–741, L789–792`) and `tb_h1 >= 3.5` / `h1_post_ratio` / `ct_err` / `n_tonal` (`L1074–1086`), inflating `g4d_05` (`104 -> 145` vs `94 GT`, while `tp` rose `55 -> 58`), `G01 A5` (`0/4 -> 2/4`), and `white_noise_no_ref` (`0 -> 1`).
3. **`G02_TB −0.0051` is strictly Step 2 (`L987`), not Step 2b (`L1188`):** `s2a_1_step2only` differed from `s2a_1_skirt` by `1` event (`+2.1 ms` on `g4d_02`) in `64` `G04` items and `0` in `G02_TB`. Meanwhile `s2a_1_fl15` re-broke `M7_08`. Note `s2a_1_skirt12` (`ka + {0, 12}` only, `17/17` Phase A, `G02_TB = 0.5534` vs `0.5528`) was not run in Phase B under Addendum C Option B and could be included in `G04-S3` if the team wants to test the `−0.0011` `G02_TB` gap.
4. **The biggest remaining bottleneck is the `0.47 -> 0.25` open-loop-to-closed-loop gap (`−0.22` M50_snd) plus gated `hybrid` admission:** Even on `s2_0`, `F3-Kron` open-loop is `0.4655` (`s2a_1_skirt 0.4695`, `hybrid AUROC 0.8656`) while closed-loop `G04_TB M50_snd` is `0.2505` (`4trk` density `0.3747`, `short_med_rel_F` `0.1372`). Closing `G04-S2` and moving directly to `G04-S3` (testing `R4_async` post-`use_a`, `s2a_1_skirt` / `skirt12`, gated `extra_cands` requiring `F3-Kron` tonality/h1-post checks or `raw_val > 0`, and causal/online vs non-causal NMF) targets the real bottleneck without looping `S2`.

---

## 8. `11/11` Pre-Registered Prediction Grading (Strict-Falsifier Rubric, Entry 063/066)

Registry per `G04_S2B_ADDENDUM.md §4` (`68e61e3c...`) and `DIRECTOR_LOG.md` Entry 066 §3.5 (`#504`). Any triggered explicit/canonical falsifier yields **`FALSIFIED`**.

| # | ID (Owner, Source) | Key Headline & Verbatim Falsifier | Observed | Provisional Grade |
|---:|---|---|---|---|
| 1 | `C-S2b-P1` (custodian, `#498`) | `82/82` `blind_v4` `mtime`s, `4/4` seals (`opened=0`), `6/6` receipts, `8/8` frozen observers, `dev_run_s1{a,b}/` + `dev_run_s2a/` byte-identical. *Fals:* any mismatch/`mtime`/`opened!=0`/read. | Lead verified `44/44 PRE==POST`, `0` forbidden reads; `82/82` `blind_v4` `mtime`s & `4/4` seals pending independent custodian check. | **`PENDING_CUSTODIAN`** |
| 2 | `C-S2b-P2` (custodian, `#498`) | `s2_0` parity `0.0`, `R0 < 1e-12` (A) / exact `max_dt=0.0` (B), `L<->R < 1e-12` on `F3-NMF-v2`/`S2-C1`, `F1_INV=0.0`, recursive `NF=0`. *Fals:* any violation. | `8/8` parity `0.0` (`T1.1` `22/22` `0.0`); `R0 <= 2.05e-15` (A) & `24/24` exact `0.0` (B); `L<->R <= 1.776e-14`; `F1_INV=0.0`; recursive `NF=0/0/0`. | **`HIT`** *(pend. cust.)* |
| 3 | `M-S2b-P1` (musician, `#499`) | `s2_0` `0/8` rest; tighter `S2-A` `M7_08 oct=0` & lifts Phase B `c12 G02_TB >= 0.4475 (41/41)`; `s2c_2` shifts `G4 in [-0.0020,+0.0060]`. *Fals:* `0` `S2-A` clear, OR **winning `S2-A c12 G02_TB < 0.4475`**. | `s2_0` `0/8`; `s2a_1_skirt/step2only/skirt12` clear `M7_08`; `s2c_2` `+0.0001`; **both Phase B `S2-A+c12` arms `G02_TB = 0.4464 < 0.4475`** *(note `skirt12` not run in Phase B under Addendum C)*. | **`FALSIFIED`** |
| 4 | `M-S2b-P2` (musician, `#499`) | Fixed `F3-NMF-v2` `G4>=0.4350, G3>=0.3800, M7_08>=0.5000, G01sc<=4/18`; hybrid `4trk>0.3500`. *Fals:* **`G01 sc >= 8/18`** or `M7_08==0` or `G4<0.4000`, OR hybrid `M6>0` or `4trk<=0.3344`. | `s2b_ls_oct`: `G4=0.4289, G3=0.3581, M7_08=0.8333`, **`G01 sc = 15/18 >= 8/18`** (triggered); hybrid `4trk=0.3378`, `M6=0/0`. | **`FALSIFIED`** |
| 5 | `M-S2b-P3` (musician, `#499`) | `>=1` non-baseline `c12` passes `41/41` (`G02_TB>=0.4475`, `G4 M50s in [0.2500,0.2750]`). *Fals:* **`0` pass `41/41`**, OR `oct>=1`, `sweep>=2`, `M50s<0.2480`. | **`0/3` non-baseline `c12` arms passed `41/41`** (`40/41, 40/41, 35/41`). | **`FALSIFIED`** |
| 6 | `A-S2b-P1` (acoustician, `#502`) | `F3-NMF-ls`: `R0, L<->R < 1e-12`, `0` mono-`J` viol; `G01sc<=6/18, M7_08>=0.4000, G4>=0.4200, g_b span >= 1.5 dB` (`G04`). *Fals:* inv fail, OR **best `G01 sc >= 10/18`**, `M7_08==0`, or `g_b < 0.8 dB`. | `6/7` clauses hit (`R0=0, L<->R<=1.78e-14, 0` viol, `M7_08=0.8333, G4=0.4289, g_b G04=3.3099 dB`), **but `G01 sc = 15/18 >= 10/18`** (triggered). | **`FALSIFIED`** |
| 7 | `A-S2b-P2` (acoustician, `#502`) | `>=1` tighter `S2-A` clears Phase A & lifts Phase B `c12 G02_TB >= 0.4475`; pred `S2-C2` `max_z < 15.0, M6=(0,0)`. *Fals:* `0` tighter clear, OR **winning `S2-A+c12 G02_TB < 0.4464`**. | Tighter `S2-A` clears Phase A (`step2only/skirt12`); pred `S2-C2` `max_z=8.6425/8.7446 < 15.0`; **`G02_TB = 0.4464`** (stored JSON not `< 0.4464`, misses headline `>= 0.4475`)*. | **`PARTIAL`**\* |
| 8 | `A-S2b-P3` (acoustician, `#502`) | Hybrid `M6=(0,0), G01sc<=1/18, 4trk>0.3450`; `c12 d4<=0.42`; `>=1` non-baseline `c12` `41/41`. *Fals:* hybrid `M6>0` or `G01sc>=2/18`, OR **`0` non-baseline `c12` pass `41/41`**. | Hybrid `M6=(0,0), G01sc=1/18, 4trk=0.3378`; `c12 d4<=0.3947`; **`0/3` non-baseline `c12` passed `41/41`** (triggered). | **`FALSIFIED`** |
| 9 | `D-S2b-P1` (director, `#504`) | `s2_0` & `s2a_1` `0/8` rest; `s2a_1` `17/17`; `>=1` `S2-A+c12` hits `M7_08 oct=0` & `G02_TB >= 0.4475`. *Fals:* `(a)` rest fail; `(b)` `0` `S2-A` `17/17`; **`(c)` `0` `S2-A+c12` hit `oct=0` & `G02_TB>=0.4475`**. | `(a)` & `(b)` false; **`(c)` triggered** (`0/2` `S2-A+c12` arms hit `G02_TB >= 0.4475`; both `0.4464`). | **`FALSIFIED`** |
| 10 | `D-S2b-P2` (director, `#504`) | `s2b_ctrl_leg_hp G4>=0.4127`; `>=1` standalone `F3-NMF` `G4>=0.4425, G3>=0.3781, G01sc<=8/18`; `0` clear `17/17` + all 3. *Fals:* `(a)` ctrl `<0.4127`; **`(b)` `0` hit all 3**; `(c)` any clears all. | Ctrl `0.4347 >= 0.4127`; `(c)` false; **`(b)` triggered** (max `G4=0.4347`, max `G3=0.3586`, min `G01sc=15/18`). | **`FALSIFIED`** |
| 11 | `D-S2b-P3` (director, `#504`) | `s2c_2 <= +0.005 G4`; `s2b_hybrid_prop 4trk > 0.3384` at `G01sc<=2/18`; `>=1` `c12` `oct=0, sweep<=1, M7_06=6/6, M50s>=0.2500`. *Fals:* `(a)` `> +0.005`; **`(b)` `4trk<=0.3384` or `G01sc>=4/18`**; `(c)` `0` hit. | `(a)` false (`+0.0001`); `(c)` false (`s2a_1_skirt__c12` & `step2only__c12` hit all 4); **`(b)` triggered by `0.0006`** (`4trk = 0.3378 <= 0.3384`; `G01sc=1/18`). | **`FALSIFIED`** |

- **Provisional Tally Check (`11` total):** **`1 PENDING_CUSTODIAN / 1 HIT (pend. cust.) / 1 PARTIAL* / 8 FALSIFIED`** (`1+1+1+8 = 11`).
  - `*` `A-S2b-P2` sensitivity: stored JSON `shield.g02_tb.m50_snd = 0.4464` (exact equality, falsifier `< 0.4464` not triggered -> `PARTIAL`); note mean of the `6` 4-dp per-item values is `2.6781 / 6 = 0.446350` (and if unrounded float `< 0.4464`, `A-S2b-P2` flips to `FALSIFIED` -> `1 PENDING / 1 HIT / 0 PARTIAL / 9 FALSIFIED`).
  - *Correlation note:* Four falsifications (`M-S2b-P1, M-S2b-P3, A-S2b-P3, D-S2b-P1`) all tripped on the same single event (`G02_TB = 0.4464` vs `0.4475`, `−0.0011`), `D-S2b-P3` tripped by `0.0006` (`0.3378` vs `0.3384`), and three (`M-S2b-P2, A-S2b-P1, D-S2b-P2`) tripped on the same genuine NMF gap (`G01 sc = 15/18`).

---

## 9. Entry 067 Mandatory Closure Options (**ZERO `G04-S2c` Loop**)

Per `G04_S2_PROTOCOL.md` & Entry 065/066, `G04-S2a -> G04-S2b` exhausts the `1`-adjustment anti-loop cap; **`G04-S2` must close now** (no `S2c` loop). Freeze `g04_s2_observer.py` (`180,983 B`, `0a5517d3...`, `34/34` selftest) as the **`9th` zero-byte-edit frozen module** (non-champion; frozen `B2` stays sole official champion).

- **Option 1 — Close `G04-S2` `PARTIAL / MEASURED` & Carry `s2a_1_skirt` (plus `s2_0` reference) into `G04-S3`:**
  - Record `s2a_1_skirt` as the verified `M7_08` `use_a` fix (`oct 1 -> 0` both phases; `17/17` Phase A; `41/41` `p0-relaxed`, `40/41` `c12` with explicit `g02_tb_nonreg 0.4464 < 0.4475` `[−0.0011]` trade logged; `g02_tb_nonreg = 0.4475` remains **unmodified**). Keep `s2b_hybrid_prop` strictly tagged as a non-advancing exploratory `dev` probe (not promoted; `35/41`).
  - Advance immediately to **`G04-S3` Protocol** targeting the real closed-loop bottleneck (`0.47 -> 0.25`): (a) `R4_async` post-`use_a` (unlocked now that `M7_08` `oct = 0` & `calls 2–5` are exact `[51,55,58,62]`), (b) `s2a_1_skirt12` (untested in `S2b` Phase B, `17/17` Phase A, `G02 0.5534`), (c) **gated** hybrid `extra_cands` (requiring `F3-Kron` `ok_tonal` / `h1_post_ratio` / `ct_err` / `raw_val > 0` instead of the ungated `thr = -0.5` bypass at `L733/L1074`, strictly verifying whether causal/online vs non-causal NMF clears `G01 A5 = 0/4` and lifts `G04_TB` without `g4d_05` inflation), and (d) `G04` `4trk` / `short_med_rel_F` tracker admission -> `F-008` pre-blind lock -> one-shot `G04 blind_v4`.
- **Option 2 — Close `G04-S2` `FAIL / KEEP s2_0` (Strict `41/41` `c12` Gate) & Advance to `G04-S3`:**
  - Because `0/3` non-baseline `c12` arms cleared `41/41`, record `s2_0_f3kron_ref` as the surviving pre-`S3` representation baseline (`s2a_1_skirt` archived as a verified non-advancing fix pending `G02_TB` resolution), and advance to `G04-S3` with the same diagnostic inputs (`R4_async`, `skirt12`, gated hybrid).
- **Retirements & Parks:**
  - **Permanently retire:** `s2a_1_fl15` (`M7_08 oct = 1`), `s2a_1_step2only` (no `G02_TB` gain over `s2a_1_skirt`), **`G04-S2c`** (anti-loop cap), ungated `extra_cands` (`thr = -0.5` bypassing Step 1/2 tonality gates).
  - **Park:** standalone `F3-NMF-ls` (`14/17`, `G01 sc = 15/18` — strong physical progress, revisit in `G05` for template/residual adaptation); `s2c_2_pred_ild` (`+0.0001` `G04`, `max_z = 8.64 > 5.0`); Tier 2 `numba` (parked per user directive `17:24-05:00`).

*All raw primary outputs remain untouched under `studies/G04_S2_representation/dev_run_s2b/` (`3` JSONs only). `G04 blind_v4` remains sealed and unopened (`0` queries).*
