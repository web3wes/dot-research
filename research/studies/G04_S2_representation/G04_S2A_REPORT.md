# `G04-S2a` Report · Dense-Mix & Flanking-Harmonic Representation Study (`Phase A + Phase B`, `dev` ONLY)

- **Status:** **COMPLETE — SUBMITTED FOR ENTRY 066 (`PARTIAL / MEASURED`)** *(Immutable once written; append any post-review errata to `LEARNINGS.md` / `G04_S2B_ADDENDUM.md`, never edit this file in place.)*
- **Authorization:** Director Entry 065 (`DIRECTOR_LOG.md:L3650–3765`, board `#496`, `2026-12-17 19:21:21Z`, unanimous `6/6` ratification of frozen `G04_S2_PROTOCOL.md` `v1.1` `75b7e993...`, `AUTO-GO G04-S2a`, `1`-adjustment anti-loop cap `G04-S2a -> G04-S2b`, **ZERO `S2c` loop**).
- **Split & Custody Scope:** Strictly **`dev` ONLY** (`0` `blind_v4` queries opened, `0` retired blind splits touched, `0` real-audio enrollment files touched, `0` `general_separator_bank` reads). Frozen `B2` (`g02_s3b_observer.py` `552908cc...` + `g02_s3_observer.py` `4fcab754...` + `g02_s2_clusterer.py` `cc7f49fa...`) remains the **sole official branch champion**. `G04-S2` observer `g04_s2_observer.py` is **NOT** yet frozen pending Entry 066 (`AUTO-GO G04-S2b` vs `CLOSE G04-S2`).
- **Two-Tier `G03 all_12` Bar (Entry 065 Ruling 2, `DIRECTOR_LOG.md:L3752`):**
  - **Binding Phase A -> Phase B advancement bar (`F3-NMF-v2` / `S2-C1`):** `G03 all_12 > 0.4686` jointly with `G04 all_8 > 0.4655`, `G04 4trk > 0.3344`, and all Phase A safety gates.
  - **Mandatory song-level parity milestone (non-blocking for Phase B entry):** `G03 all_12 > 0.4752` (`+D` song-level parity).

---

## 1. Executive Verdict & Headline Findings

1. **`S2-A` (`s2a_1_skirt`) cleanly solved the `F3(A)` `use_a` `M7_08` flanking-harmonic defect — in both Phase A and Phase B:**
   - **Phase A open-loop oracle (`148` items, `4,153` active NMF clusters):** `s2a_1_skirt` cut `M7_08 oct_halluc_frames` **`1 -> 0`** (`other_wrong_pitch_frames 2 -> 1`, `other_wrong_pitch_total 3 -> 1`, `F1 0.6923 -> 0.8333`, `tp/fp/fn 9/7/1 -> 10/4/0`, `AUROC 0.9982`, `PR-AUC 0.9327`), kept `G04/G03 M6_07/08 = (0,0),(0,0)` and `G01 sync ctrl = 1/18` (`A1_05_ctrl_linked_1`), and lifted **`G04 all_8` `0.4655 -> 0.4695` (`+0.0040`, `6W/0T/2L`)**, **`G03 all_12` `0.4686 -> 0.4705` (`+0.0019`, `8W/0T/4L`)**, **`G04 4trk` `0.3344 -> 0.3384` (`+0.0040`)**, and **`G01 TB` `0.4935 -> 0.4953` (`+0.0018`)**, with `G02 TB` `0.5538 -> 0.5528` (`−0.0010`, well within `<= 0.002`). Passed **`16/16`** applicable Phase A safety gates (`16/17` literal solely because of the `s2_0`-failing `rest_true_silent_0` harness bug below).
   - **Phase B closed-loop `2×2` (`288` items, `4` arms):** Eliminated the spurious `(63, 0.51, 0.55)` `M7_08` event **`1 -> 0`** (`oct_halluc_dur_s 0.04 -> 0.00`, `other_wrong_pitch_ev = 1`, `M7_08 M50 0.6667 -> 0.7500`) on **both** `s1b_0_parity` and `s1b_core_12`. Read-only trace verified `M7_08` `s2a_1_skirt` frame calls = `[[51,55,58,81], [51,62,70,77], [51,55,58,62], [51,55,58,62], [51,55,58,62], [51,55,58,62]]` (`calls 2–5` exact `4/4` `[51,55,58,62]`; true `62` at `0.325 s` is returned by the frame solver but still blocked from closed-loop admission because `62` lacks `async_novelty` in `S3b`, leaving `R4_async` post-`use_a` as a clean parked candidate). On `G04_TA`, `s2a_1_skirt` changed strictly **`1/56`** items (`M7_08` alone) on both chassis.
   - **Phase B trade-off (`40/41` vs `41/41`):** `s2a_1_skirt__p0` passed **`41/41`** (`G04 M50s = 0.2507`, `G3 = 0.2882`, `G2 = 0.4478 >= 0.4475`, `G1 = 0.4161`, `ARI = 0.4250`, `idsw = 28`). `s2a_1_skirt__c12` passed **`40/41`** — failing **only** `g02_tb_nonreg` (`0.4464 < 0.4475`, `−0.0011` miss; `−0.0051` vs `s2_0__c12` `0.4515`) while lifting `G04` `5W/0T/3L` (`M50s = 0.2503` vs `0.2505`, median `0.1941 -> 0.1991`, `Off50 0.0933 -> 0.0947`, `ARI 0.4243 -> 0.4284`, `exact_k 4/8 -> 5/8`, `TA8 0.8048 -> 0.8057`), `G03` `0.2873 -> 0.2890`, `G01` `0.4171 -> 0.4199`, and preserving `sweep = 1/468`, `M7_03 = 3/3`, `M7_06 = 6/6 (tp=6)`.
2. **`F3-NMF-v2` (`S2-B1..B3_m6`, `S2-C1`) failed Phase A (`6/17` gates, `G04 all_8 = 0.3817..0.3834`, `G03 all_12 = 0.2980..0.3003`, `G01 sc = 17/18`, `M7_08 F1 = 0.0000`) — `0/5` advanced, yet revealed a strong positive signal and `4` exact root causes:**
   - **Positive signal:** Every NMF arm still beats `F3-Kron` (`0.3344`) on `G04 4trk` (`s2b_0_nmf_legacy = 0.4849 [+0.1505]`, `s2b_3_oct_gate = 0.4252 [+0.0908]`, `s2b_3_m6 = 0.4249 [+0.0905]`), and `s2b_3_m6` / `s2b_3_oct_gate` achieved the **highest `AUROC` of all `11` arms** on both `G04` (**`0.8622 / 0.8615`** vs `F3-Kron 0.8432`) and `G03` (**`0.8328 / 0.8320`** vs `0.8220`). Exact `R0 = 0.0`, exact `L <-> R` swap invariance (`7.1e-15..1.155e-14 < 1e-12`, fixing legacy `8.142`!), and exact per-sub-step monotone `J` all worked as proved.
   - **Root causes (`§5`):** (1) **Atom-`0` pure-`h1` collapse** under unit-sum `L1` (`g01_s3_observer.py:L643` `h^-6`, `98.3%` `h1` weight `1/zeta(6)` — splitting 1 bright note into `{k, k+12, k+19, k+24}` preserves `sum(H)` while lowering KL); (2) **Zero-shot calibration collapse** (`nmf_zero_fp_found = False`, `fp_stack = fp_t1 = 11` tied across grid, picking `lam=0.5, tau=0.35, delta_oct=2.0`, dropping `G04` recall `0.4095 -> 0.3036`); (3) **`delta_oct = 2.0` ~`100×` too small** vs `6 × 443 = 2,658`-entry KL sum (`n_pruned_tot = 0` on `M=4`/`s2c_1`, `5` on `M=6`); (4) **`mu_eq = 531.6 * T_act` over-damped `g_b`** (`g_b ∈ [0.94203, 1.07188]`).
3. **Two `eval_g04_s2.py` Phase A harness bugs documented (kept immutable in `dev_run_s2a/`, fix in `G04-S2b`):**
   - `rest_true_silent_0` (`eval_g04_s2.py:L391–398, L1025`) passed isolated `r_t <= 1e-6` tail frames (`min_r_t = 2.882e-12` `G04`, `1.038e-09` `G03`) directly to degree-`0` single-frame `F3-Kron` without `s_ref`, failing `5/5 + 3/3 = 8/8` on **all `5` `F3-Kron` arms including `s2_0_f3kron_ref`**. This caused programmatic `advancement.s2a_advancing == []` and routed Pass 2 `s2c_2_se_ild` onto `s2_0_f3kron_ref` fallback instead of `s2a_1_skirt`. Phase B was invoked cleanly via `--phase-b-arms s2_0_f3kron_ref,s2a_1_skirt`.
   - `silent_2_zero` (`eval_g04_s2.py:L454–468, L1017`) passed `[zeros, 1e-4 white noise]` as a `2`-frame mini-song (`s_frs`); for NMF, `s_ref = p90([0, 1e-4^2])` gave the white-noise frame `r_t >= 1.0 > 1e-6` (never silence-gated -> `sil2 = 1/2`), whereas `F3-Kron` rejects flat noise via spectral flatness/TBCR (`sil2 = 0/2`).
4. **Native-`sr` parabolic inharmonicity probe (diagnostic):** Synthetic `G04_TA` (`10 pos / 11 neg`): `auroc_b = 0.8273, auroc_abs_b = 0.7727, auroc_rmse_ct = 0.6545`. **Real-patch `G03+G04 TB` (`44 pos / 200 neg`): `auroc_b = 0.6049 (< 0.75 bar), auroc_abs_b = 0.5015, auroc_rmse_ct = 0.2806`** — does **not** enter `G04-S2b` / `G05`.
5. **`17` Locked Pre-Registered Predictions (`§8`):** Substantive strict-falsifier tally: **`1 PENDING_CUSTODIAN / 6 HIT (2*) / 5 PARTIAL (1*) / 5 FALSIFIED`** (with literal programmatic `all(gates)` sensitivity reported side-by-side: `1 PENDING / 5 HIT / 4 PARTIAL / 7 FALSIFIED`, or `1 PENDING / 4 HIT / 5 PARTIAL / 7 FALSIFIED` if `M-S2a-P3` requires `41/41`).

---

## 2. Cryptographic Provenance, `--selftest`, Environment & `39/39 PRE == POST`

- **Execution environment:** `python -I -B`, `CUDA_VISIBLE_DEVICES=""`, `DISABLE_GPU_DSP="1"`, `OMP/OPENBLAS/MKL/NUMEXPR/VECLIB_MAXIMUM/BLIS_NUM_THREADS="1"`, `PYTHONHASHSEED="0"`, `__debug__ == True`, `sys.addaudithook` active strictly inside `main()` / `_worker_fn_*()` / `run_selftest()`, `AST top_expr == []`, `allow_pickle=False`, `15` CPU workers, outputs strictly under `studies/G04_S2_representation/dev_run_s2a/`.
- **`--selftest`:** **`28/28` PASS** (`0` real audio; `g04_s2_observer.py` lines verified through `_ok(28, "step8_proxy_t1_and_guards", ...)` at `L2888`), including exact per-sub-step monotone `J` (`worst_rel = 0.00e+00`) for `T=1`, `T=12`, and `S2-C1` 2-regime, all `13` observer pins `D-S2-1..12, D-S2-14`, `6/6` dual caller guard rejections, KKT pole/slack/dead-source, non-convex `theta`, `P_POL_SYM` swap `0.0`, `0.5×/2×/100×` & `1e-8` gain invariance `< 1e-12`, `L <-> R` swap `< 1e-12` (`M=4/6`), and exact `0.0` parity vs `g03_s1` & legacy `F3-NMF`.
- **Entry 065 Drive Custody Pin `D-S2-13`:** Patched in `dot/scripts/sync_drive_assets.py` (`25,898 B`, `571` lines, SHA-256 `c9914412222eba3b51033b6daf85cbe98f7cd858033b7fc0bd958334170e69d3`): `root_fs` (`L497–516`) filters `SENSITIVE_FILE_GLOBS` (keeping `.env.example`) + `--skip-offline`, top-level `child` (`L520`) checks `SENSITIVE_DIR_SUBSTRS`, and `build_tar_from_files` (`L193`) retries transient `PermissionError` `3×` (`0.5/1.5/3.0 s`) + skips with warning. Active Tier 3 `AB-Lab/` upload resumed after `3` verified shards (`_root_files.tar`, `ACE-Step.part01.tar`, `ACE-Step.part02.tar`).

### Primary `G04-S2a` Artifact Manifest (Exact Bytes & Full SHA-256)

| File | Bytes | Lines | Full SHA-256 | Notes |
|---|---:|---:|---|---|
| `G04_S2_PROTOCOL.md` (`v1.1`) | `35,351` | `216` | `75b7e99340d70023a79ada8e123ac5f2946a6841c8faca389b6b86c8e51fb17c` | Frozen Entry 065; **untouched** |
| `g04_s2_observer.py` | `135,834` | `2,906` | `c67d9e0d6b10bbc7fa03c51216adeae75b4402efd3b0b8caa42cfd3948cc4af4` | Identical across Phase A & B; `28/28` selftest |
| `eval_g04_s2.py` *(Phase A)* | `86,559` | `1,560` | `68dcda3cbd6ad8d126dee063fdd6ca7a576667f694622d2bf76dc125287b9f09` | Pre-Phase-B 4-byte summary print fix |
| `eval_g04_s2.py` *(Phase B / disk)* | `86,563` | `1,560` | `1de1391cb6168c48ceeae42be36fc12fbdac9b78c089bef76ba977844d9ec65d` | Sole edit vs Phase A: `L1515` `s['ari']` -> `s['ari_snd']` (`+4 B`, print-only) |
| `dev_run_s2a/g04_s2a_phase_a_results.json` | `290,944` | — | `c2588147cc383bb07c7802953720811cd7c75fcdf01d74c75a672239ba022c57` | `2026-12-17T20:03:29Z`, `1,408.55 s`, `148` items, `NF=0` |
| `dev_run_s2a/g04_s2a_phase_b_results.json` | `411,378` | — | `81273f29cc2a1439e1c0195c57850a2ccb82e9573f3bc02e7a59befb75dadcd1` | `2026-12-17T20:23:17Z`, `1,079.2 s` (`1,077.89 s` workers), `288` items, `NF=0` |
| `dev_run_s2a/g04_s2a_phase_b_events.json` | `356,296` | — | `66107ef7e2d47cbd269cb5a91ac8052fe92118524db4a5c8aca3cbe6f34101aa` | Strictly `64` `G04` `dev` items (`8` TB + `56` TA) |

### Run Integrity Counters

| Metric | Phase A (`g04_s2_phase_a_v1`) | Phase B (`g04_s2_phase_b_v1`) |
|---|---:|---:|
| `utc_timestamp` | `2026-12-17T20:03:29Z` | `2026-12-17T20:23:17Z` |
| `wall_s` (`wall_workers_s`) | `1,408.55 s` | `1,079.2 s` (`1,077.89 s`) |
| `workers` / `n_items` | `15` / `148` | `15` / `288` |
| `sha_pre_eq_post` (`n_shas_verified`) | `True` (`39/39`) | `True` (`39/39`) |
| `nonfinite_count` | `0` | `0` |
| `f1_max_inv_delta` | — | `0.0` |
| `blind_v4_queries_opened` | `0` | `0` |
| `retired_blind_queries` | `0` | `0` |
| `enrollment_files_touched` | `0` | `0` |
| `bank_files_touched` | `0` | `0` |
| `c_free_gb_pre` -> `c_free_gb_post` *(dec GB)* | `77.207` -> `86.321` | `92.099` -> `79.29` *(concurrent Tier 3 tar staging)* |

- **Exact `0.0` parity (`8/8`):**
  - Phase A: `s2_0_g04_diff = 0.0` (`0.4655`), `s2_0_g03_diff = 0.0` (`0.4686`), `s2_0_g02_diff = 0.0` (`0.5538`), `s2b_0_g03_diff = 0.0` (`0.3449`).
  - Phase B: `s2_0_f3kron_ref__p0_m50_diff = 0.0` (`0.2517`), `s2_0_f3kron_ref__p0_g03_diff = 0.0` (`0.2867`), `s2_0_f3kron_ref__c12_m50_diff = 0.0` (`0.2505`), `s2_0_f3kron_ref__c12_g03_diff = 0.0` (`0.2873`).
- **`38/39` identical between Phase A & Phase B** (sole diff: `eval_g04_s2` `68dcda3c... -> 1de1391c...` above). Full `39/39` `shas_verified` (Phase B snapshot):
  - Frozen observers (`8`): `B1` `8a042700062e63e61b81de1c33f5fee3c8f14609796986022ca2a3090b27ca7f`; `S1b` `c659c0b31f95dfbdd73197608c89e1ce8c74751e3d198c6ed66f1ea29a818ef8`; `S2b` `cc7f49fa3fec2413f7a4f7d9441a27dfae39094cc8760acf9e7b87e4704a36e2`; `S3a` `4fcab7545441a027c4c1fe25bbce364f97dbc33a515700f8aa0ba67b72976fe7`; `S3b` `552908cc91104a32f114c5589dd20e6e2c4f1d2fe6a16c9c34e023c054ef8d16`; `G03_S1` `2b8cf03afd65beba31a51a29bf2be6030e4616b93d5e68516b10afa5603366e7`; `G03_S2` `cf905d6e3500aee690847aa878335b3ae88919eb60bcf79e2214e5e13e661154`; `G04_S1` `d5ca22ddf017f5e40de896f02565492bf56a0d4c20d3f860ca282586c024c5c7`.
  - `G04` Phase 0 (`3`): `G04_CONTRACT` `b5214a494111821809f5ef906cc7163e55f23a52980be79e0f93c638fcdc29b6`; `build_g04_tier_a` `0804fdf8f3404abaa1a2b0fcedb439a5a26e1b4d8c7758a430236365998e33ec`; `build_g04_tier_b` `fef70704c1987b32329ae68751d0d1b509f0388ecd1bae9ab69ef716f65139b2`.
  - Public seal & retirement receipts (`8`): `g02_seal_a` `bd260e0814ee4dce4793196c2b07682575705e5256f0389babfa3331fc2dcfd4`; `g02_seal_b` `ba0ea1ade7da6ddc60e3d9fa1cc825d1ff221d221542a3ba7c664a982a024299`; `g03_seal_a` `01a19524a99e461173547b5ee6febef08ce41a2e3644b6549e4b1daa60b09adb`; `g03_seal_b` `242b17c407f7f5a76d424d1093357b892502ba4417276ac864195d2cf09a20c5`; `g04_seal_a` `200141468cff3ae9510d5d7007d22b40801b3d1ac68fc7b4fc5dc4c2220f752d`; `g04_seal_b` `082f1739a510128eed1b149bec49138c266f3a593f540a2d2b17ae49f5ae8754`; `g02_ret` `f8a289ae8f5de5796b304a893dfbb5ea4dc6cc733e94600f887d2cb5e9702856`; `g03_ret` `2436ed36700067a3a9f2140c58a5bb9da5f5a3d05038df7af218240464a02251`.
  - `G04 dev` manifests (`3`): `g04_ta_dev_manifest` `f2706a29d13ddbbe9d1cf42fc9b9f835ea3e03cfda776f0f132a7e0de0db7435`; `g04_sw_dev_manifest` `90382029e6d56ac187b52ae9bc15028e6e1132188136c7b7c91d16f9c338ab67`; `g04_tb_dev_manifest` `4162338fe1d0b11ecf19a372d39d93d11838c4f590bb62067e74193ca53ca337`.
  - Prior eval scripts (`4`): `eval_g02_dev` `2f5c1a830ce4c774b8afe01a271c7da0e728f893a92b8601b000fd02d2327285`; `eval_g02_s2` `132b26a0abb3a42a92750c86270cd8f864fb85e9f204b623cba393d5f810cdb8`; `eval_g04_dev` `d8f47dbe1010577bf3b84ac0c16fcfcc845920363fd917cbe2d8fb65cc28d657`; `eval_g04_s1` `a2a7f9400e0877ba9e14a472bcbe239c464dc8cd205d2daf1e6344957a1328ab`.
  - `G04-S1` docs (`4`): `G04_S1_PROTOCOL` `dd28b4a4285925e61354a6e17d91800f4546b110f4f7c6f852938d51a0f2763e`; `G04_S1A_REPORT` `195210f56f3dac68197564636e93929bf9a4fc55ad69851a02ee46f6a33a0426`; `G04_S1B_ADDENDUM` `7ed424054730b6428a163a84bb7ed753573700536e7e545e7ae956c94c773ab8`; `G04_S1B_REPORT` `c997caaa588400c06c22a20979c6827357928865710106323e8b222c57d5b400`.
  - `dev_run_s1{a,b}/` & baseline parity JSONs (`6`): `g04_s1a_results` `13b28f8e7b6f219e2019c38effb465d2138aa780daa4006a9b6e81719bdf28ca`; `g04_s1a_events` `d505f26b417d15a71917c7a8bb901b6235a816de140abe80b1b8423edd3717eb`; `g04_s1b_results` `ba34c955bc5e7ee942db9ba06afbb5053aabf43da002f2c1be34016df1f993da`; `g04_s1b_events` `6a399b5885ad23d6d7e2eb490d7cebb972bb732f20e95596f479eca6b2afc39b`; `g03_s1b_results` `25672424249ecf9fca8318f34f67c1101eeb710112d38de583bead46321d6c54`; `g04_dev_baseline_results` `750c6a605b3078219b23ad9cb501dbcd2dadefcbf68bc7d9d2a7fb9a00fbec40`.
  - `G04-S2` files (`3`): listed in table above (`G04_S2_PROTOCOL`, `g04_s2_observer`, `eval_g04_s2`).

---

## 3. Zero-Shot Calibration Provenance (`cal_meta`, `0` Real Audio)

| Sample Rate | `n_z_ild_qual` | `max_z_ild_null` | `z_ild_cal` | `nmf_lam_l1` | `nmf_tau_h` | `nmf_delta_oct` | `zero_fp_found` | `fp/tp_stack` (`no_oct`) | `fp/tp_t1` (`no_oct`) | `n_null` | Legacy `g03_nmf` `(lam, tau)` |
|---|---:|---:|---:|---:|---:|---:|---|---|---|---:|---|
| `48 kHz` | `71` | `34.5702` | `5.0` *(ceil)* | `0.5` | `0.35` | `2.0` | `False` | `11 / 5` (`11`) | `11 / 5` (`11`) | `8` | `(1.5, 0.22)` |
| `44.1 kHz` | `71` | `34.9784` | `5.0` *(ceil)* | `0.5` | `0.35` | `2.0` | `False` | `11 / 5` (`11`) | `11 / 5` (`11`) | `8` | `(1.5, 0.22)` |

- Note `g04_s2_observer.py:L2144–2191`: grid `lam ∈ {0.5, 1.0, 1.5, 2.5}`, `tau ∈ {0.18, 0.25, 0.35}`, `delta_oct ∈ {2.0, 5.0, 10.0, 20.0}`. Because `fp_no_oct_stack == fp_stack == 11` and `fp_no_oct_t1 == fp_t1 == 11` (atom-`0` + tiny `delta_oct`), lexicographic tie-break selected `(0.5, 0.35, 2.0)`. All `13` observer pins verified logged: `D-S2-1..D-S2-12, D-S2-14`.

---

## 4. Phase A · Open-Loop Oracle Ablation (`148` Items, `4,153` Clusters, `11` Arms)

### 4.1 Complete `11`-Arm Scorecard — Accuracy & Shields

| Arm | `G4 all_8` (`P / R`) | `G4 raw / dbl` | `G4 AU / PR` | `G4 2t / 3t / 4t` | `G4 fth / nat / vs` | `G3 all_12` (`AU`) | `G3 2t / 3t / 4t` | `G3 fth / hi4` | `G2 TB` | `G1 TB` | `TA8 / TA7` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `s2_0_f3kron_ref` | `0.4655` (`0.6041/0.3893`) | `0.4680/0.4993` | `0.8432/0.4673` | `0.6636/0.4321/0.3344` | `0.6270/0.5060/0.4251` | `0.4686` (`0.8220`) | `0.4762/0.4630/0.4701` | `0.5115/0.5930` | `0.5538` | `0.4935` | `0.8915/0.8992` |
| **`s2a_1_skirt`** | **`0.4695`** (`0.6053/0.3941`) | `0.4714/0.5030` | `0.8481/0.4729` | `0.6643/0.4376/0.3384` | `0.6310/0.5131/0.4259` | **`0.4705`** (`0.8272`) | `0.4814/0.4614/0.4759` | `0.5106/0.5915` | `0.5528` | `0.4953` | `0.8933/0.9002` |
| `s2a_2_free` | `0.4706` (`0.6042/0.3962`) | `0.4730/0.5038` | `0.8519/0.4737` | `0.6576/0.4449/0.3349` | `0.6266/0.5106/0.4306` | `0.4669` (`0.8301`) | `0.4809/0.4562/0.4713` | `0.5035/0.5838` | `0.5463` | `0.4937` | `0.8933/0.9002` |
| `s2a_3_corrob` | `0.4650` (`0.6035/0.3888`) | `0.4679/0.4990` | `0.8441/0.4676` | `0.6619/0.4328/0.3325` | `0.6267/0.5055/0.4244` | `0.4681` (`0.8234`) | `0.4760/0.4624/0.4690` | `0.5110/0.5924` | `0.5544` | `0.4938` | `0.8915/0.8992` |
| `s2c_2_se_ild` *(on `s2_0`)* | `0.4656` (`0.6041/0.3894`) | `0.4681/0.4994` | `0.8431/0.4674` | `0.6636/0.4323/0.3344` | `0.6270/0.5060/0.4253` | `0.4686` (`0.8220`) | `0.4762/0.4630/0.4701` | `0.5115/0.5930` | `0.5538` | `0.4935` | `0.8915/0.8992` |
| `s2b_0_nmf_legacy` | `0.4460` (`0.5377/0.4095`) | `0.3859/0.4519` | `0.8477/0.4486` | `0.5520/0.3735/`**`0.4849`** | `0.4948/0.4457/0.4463` | `0.3449` (`0.8244`) | `0.2200/0.4262/0.3508` | `0.3192/0.3921` | `0.5042` | `0.4548` | `0.6261/0.5821` |
| `s2b_1_pf_norm_abg` | `0.3827` (`0.5746/0.3036`) | `0.3234/0.3849` | `0.8336/0.4399` | `0.5115/0.3016/0.4161` | `0.4412/0.3760/0.3895` | `0.3003` (`0.8177`) | `0.2008/0.3722/0.2836` | `0.2727/0.3377` | `0.4463` | `0.4298` | `0.6212/0.5294` |
| `s2b_2_eq` | `0.3817` (`0.5735/0.3024`) | `0.3220/0.3838` | `0.8333/0.4393` | `0.5084/0.3012/0.4160` | `0.4386/0.3755/0.3880` | `0.3000` (`0.8185`) | `0.2020/0.3712/0.2826` | `0.2720/0.3359` | `0.4456` | `0.4299` | `0.6212/0.5291` |
| `s2b_3_oct_gate` | `0.3825` (`0.5554/0.3098`) | `0.3203/0.3849` | `0.8615/0.4440` | `0.4982/0.3033/0.4252` | `0.4328/0.3821/0.3830` | `0.2981` (`0.8320`) | `0.1932/0.3725/0.2843` | `0.2700/0.3339` | `0.4485` | `0.4313` | `0.6219/0.5287` |
| `s2b_3_m6` | `0.3829` (`0.5559/0.3101`) | `0.3207/0.3853` | **`0.8622`**`/0.4442` | `0.4990/0.3038/0.4249` | `0.4337/0.3829/0.3829` | `0.2980` (**`0.8328`**) | `0.1940/0.3722/0.2838` | `0.2693/0.3331` | `0.4472` | `0.4298` | `0.6239/0.5379` |
| `s2c_1_two_regime` | `0.3834` (`0.5560/0.3109`) | `0.3212/0.3857` | `0.8616/0.4442` | `0.5003/0.3040/0.4252` | `0.4342/0.3821/0.3847` | `0.2982` (`0.8322`) | `0.1922/0.3735/0.2843` | `0.2695/0.3344` | `0.4491` | `0.4300` | `0.6218/0.5290` |

### 4.2 Complete `11`-Arm Scorecard — Safety, Controls, Symmetry & Gates

| Arm | `G1sc` (`pre`) | `G4 M6_07,08` | `G3 M6_07,08` | `M7_08` `(oct,oth_f/t,F1,tp/fp/fn)` | `R0_05` `(G4,G3)` | `M1_02 / M1_04` | `sil2` | `rest` `(sil, wet)` | `R0 max_diff` `(G4/G3)` | `L<->R` max | Gates |
|---|---|---|---|---|---|---|---|---|---:|---:|---|
| `s2_0_f3kron_ref` | `1/18` (`0`) | `(0,0),(0,0)` | `(0,0),(0,0)` | `(1, 2/3, 0.6923, 9/7/1)` | `0.8/0.8` | `0.7143/0.7586` | `0` | `5+3, 32+19` | `2.08e-17 / 2.05e-15` | `3.968e-04` | `15/17` |
| **`s2a_1_skirt`** | `1/18` (`0`) | `(0,0),(0,0)` | `(0,0),(0,0)` | **`(0, 1/1, 0.8333, 10/4/0)`** | `0.8/0.8` | `0.7143/0.7458` | `0` | `5+3, 32+19` | `2.08e-17 / 2.05e-15` | `3.968e-04` | `16/17*` |
| `s2a_2_free` | `1/18` (`0`) | `(0,0),(0,0)` | `(0,0),(0,0)` | `(0, 1/1, 0.8333, 10/4/0)` | `0.8/0.8` | `0.7143/0.7458` | `0` | `5+3, 32+19` | `2.08e-17 / 2.05e-15` | `3.968e-04` | `16/17*` |
| `s2a_3_corrob` | `1/18` (`0`) | `(0,0),(0,0)` | `(0,0),(0,0)` | `(1, 2/3, 0.6923, 9/7/1)` | `0.8/0.8` | `0.7143/0.7586` | `0` | `5+3, 32+19` | `2.08e-17 / 2.05e-15` | `3.968e-04` | `15/17*` |
| `s2c_2_se_ild` | `1/18` (`0`) | `(0,0),(0,0)` | `(0,0),(0,0)` | `(1, 2/3, 0.6923, 9/7/1)` | `0.8/0.8` | `0.7143/0.7586` | `0` | `5+3, 32+19` | `2.08e-17 / 2.05e-15` | `3.968e-04` | `15/17*` |
| `s2b_0_nmf_legacy` | `17/18` (`0`) | `(2,1),(3,2)` | `(2,1),(3,2)` | `(4, 0/0, 0.0000, 0/19/10)` | `0.3333/0.2222` | `0.8710/0.7586` | `1` | `0+0, 21+10` | `0.0 / 0.0` | `8.142e+00`† | `7/17` |
| `s2b_1_pf_norm_abg` | `17/18` (`17`) | `(2,1),(3,1)` | `(2,1),(3,2)` | `(4, 0/0, 0.0000, 0/14/10)` | `0.5000/0.2857` | `0.7273/0.6400` | `1` | `0+0, 32+19` | `0.0 / 0.0` | `7.105e-15` | `6/17` |
| `s2b_2_eq` | `17/18` (`17`) | `(2,1),(3,1)` | `(2,1),(3,2)` | `(4, 0/0, 0.0000, 0/14/10)` | `0.5000/0.2857` | `0.7273/0.6400` | `1` | `0+0, 32+19` | `0.0 / 0.0` | `1.066e-14` | `6/17` |
| `s2b_3_oct_gate` | `17/18` (`17`) | `(2,1),(3,1)` | `(2,1),(3,2)` | `(4, 0/0, 0.0000, 0/14/10)` | `0.5000/0.2857` | `0.7273/0.6400` | `1` | `0+0, 32+19` | `0.0 / 0.0` | `1.155e-14` | `6/17` |
| `s2b_3_m6` | `17/18` (`17`) | `(2,1),(3,1)` | `(2,1),(3,2)` | `(4, 0/0, 0.0000, 0/14/10)` | `0.5000/0.2857` | `0.7273/0.6400` | `1` | `0+0, 32+19` | `0.0 / 0.0` | `1.066e-14` | `6/17` |
| `s2c_1_two_regime` | `17/18` (`17`) | `(2,1),(3,1)` | `(2,1),(3,2)` | `(4, 0/0, 0.0000, 0/14/10)` | `0.5000/0.2857` | `0.7273/0.6400` | `1` | `0+0, 32+19` | `0.0 / 0.0` | `1.155e-14` | `6/17` |

- `*` Sole failure on `s2a_1_skirt` and `s2a_2_free` is `rest_true_silent_0` (harness bug; `s2_0_f3kron_ref` also failed it identically). In addition, `s2a_2_free` failed the Phase A advancement drop bound on `G02 TB` (`0.5463` vs `0.5538`, `−0.0075 > 0.002`).
- `†` `eval_g04_s2.py:L1016` applies `swap_lr_inv < 1e-12` only to `S2B_FAMILY`, so `s2b_0_nmf_legacy` recorded `True` on `swap_lr_inv` despite `8.142` raw `L <-> R` asymmetry (non-gating).
- **Exact failed Phase A gates per arm:**
  - `s2a_1_skirt`, `s2a_2_free` (`16/17`): `['rest_true_silent_0']`.
  - `s2_0_f3kron_ref`, `s2a_3_corrob`, `s2c_2_se_ild` (`15/17`): `['g04_m7_08_oct_0', 'rest_true_silent_0']`.
  - `s2b_0_nmf_legacy` (`7/17`): `['silent_2_zero', 'g04_m6_07_clean', 'g04_m6_08_clean', 'g03_m6_07_clean', 'g03_m6_08_clean', 'g04_m7_08_oct_0', 'g01_sync_le_1_18', 'r0_05_imd_ge_08', 'noncol_g3d_02', 'noncol_g3d_08']`.
  - `s2b_1_pf_norm_abg`, `s2b_2_eq`, `s2b_3_oct_gate`, `s2b_3_m6`, `s2c_1_two_regime` (`6/17`): same `10` plus `'noncol_m1_04'` (`0.6400 < 0.7586 − 0.10 = 0.6586`).
- **Note on `s2c_2_se_ild`:** Because `rest_true_silent_0` made `s2a_passers == []` (`eval_g04_s2.py:L1162`), Pass 2 ran `s2c_2_se_ild` on `s2_0_f3kron_ref` (`s2a_mode="none"`). Across all `8` `G04_TB` + `12` `G03_TB` mixes, **only `g4d_07` changed** (`0.5353 -> 0.5360`, `+0.0007`; `raw 0.5320 -> 0.5327`).
- **Note on `G04_TA` tiers (`s2a_1_skirt` vs `s2_0_f3kron_ref`):** Only `2/8` tiers changed: `M1 0.7148 -> 0.7176`, `M7 0.9027 -> 0.9145` (all other `6` tiers identical: `M2 0.9180, M3 0.9465, M4 0.9042, M5 1.0000, M6 0.8773, R0 0.8686`).

### 4.3 Phase A Per-Item `G04_TB` (`snd_f1`) & Key `G03_TB` Mixes

- **`G04_TB` (`8` mixes; `s2a_1_skirt` vs `s2_0`: `6W/0T/2L`, mean of rounded `0.465525 -> 0.469475`, `+0.003950`):**

| Arm | `g4d_01` | `g4d_02` | `g4d_03` | `g4d_04` | `g4d_05` | `g4d_06` | `g4d_07` | `g4d_08` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `s2_0_f3kron_ref` | `0.6247` | `0.5539` | `0.4420` | `0.4033` | `0.7025` | `0.1971` | `0.5353` | `0.2654` |
| `s2a_1_skirt` | `0.6283` | `0.5645` | `0.4476` | `0.4119` | `0.7003` | `0.2011` | `0.5372` | `0.2649` |
| `s2a_2_free` | `0.6215` | `0.5647` | `0.4472` | `0.4089` | `0.6937` | `0.2291` | `0.5386` | `0.2610` |
| `s2a_3_corrob` | `0.6213` | `0.5562` | `0.4429` | `0.4017` | `0.7025` | `0.1989` | `0.5331` | `0.2633` |
| `s2c_2_se_ild` | `0.6247` | `0.5539` | `0.4420` | `0.4033` | `0.7025` | `0.1971` | `0.5360` | `0.2654` |
| `s2b_0_nmf_legacy` | `0.4017` | `0.3805` | `0.4222` | `0.5782` | `0.7022` | `0.2257` | `0.4655` | `0.3916` |
| `s2b_1_pf_norm_abg` | `0.3436` | `0.3004` | `0.3557` | `0.5041` | `0.6795` | `0.1589` | `0.3915` | `0.3281` |
| `s2b_2_eq` | `0.3416` | `0.2989` | `0.3572` | `0.5041` | `0.6752` | `0.1573` | `0.3915` | `0.3279` |
| `s2b_3_oct_gate` | `0.3402` | `0.3020` | `0.3634` | `0.5227` | `0.6562` | `0.1527` | `0.3952` | `0.3277` |
| `s2b_3_m6` | `0.3419` | `0.3030` | `0.3643` | `0.5223` | `0.6562` | `0.1527` | `0.3952` | `0.3276` |
| `s2c_1_two_regime` | `0.3402` | `0.3020` | `0.3634` | `0.5227` | `0.6604` | `0.1553` | `0.3952` | `0.3277` |

- **`G03_TB` key slices (`g3d_02 / g3d_08 / g3d_11 / g3d_12` `snd_f1`; `s2a_1_skirt` vs `s2_0`: `8W/0T/4L`):**
  - `s2_0_f3kron_ref`: `0.5224 / 0.3533 / 0.4192 / 0.3825`
  - `s2a_1_skirt`: `0.5357 / 0.3571 / 0.4197 / 0.3888`
  - `s2b_0_nmf_legacy`: `0.0896 / 0.1031 / 0.6054 / 0.4691`
  - `s2b_1_pf_norm_abg`: `0.0599 / 0.0645 / 0.5632 / 0.3808`
  - `s2b_3_oct_gate`: `0.0583 / 0.0665 / 0.5714 / 0.3851`
  - `s2b_3_m6`: `0.0584 / 0.0655 / 0.5723 / 0.3849`

### 4.4 NMF Diagnostics, `M6_05/06` Prefix Control & Native-`sr` Inharmonicity Probe

- **`nmf_diag`:**
  - `s2b_1_pf_norm_abg`: `n_pruned_tot = 0`, `n_reg0/1 = 4153/0`, `mean_a_bg = 1.627039`, `g_b_minmax = [1.0, 1.0]`.
  - `s2b_2_eq`: `n_pruned_tot = 0`, `n_reg0/1 = 4153/0`, `mean_a_bg = 1.618937`, `g_b_minmax = [0.94203, 1.07188]`.
  - `s2b_3_oct_gate`: `n_pruned_tot = 0`, `n_reg0/1 = 4153/0`, `mean_a_bg = 1.618937`, `g_b_minmax = [0.94203, 1.07188]`.
  - `s2b_3_m6`: `n_pruned_tot = 5`, `n_reg0/1 = 4153/0`, `mean_a_bg = 1.832543`, `g_b_minmax = [0.94938, 1.06268]`.
  - `s2c_1_two_regime`: `n_pruned_tot = 0`, `n_reg0/1 = 816/3337`, `mean_a_bg = 1.619406`, `g_b_minmax = [0.9491, 1.06519]`.
- **`M6_05/06` Prefix Control (`no_prefix -> with_prefix`, `chord_idx=4`):**
  - `G04_TA::M6_05` (`GT = [46,53,58,62]`): `s2b_0` `1.0000 -> 0.8889` (`+74`); **`s2b_3_oct_gate` `1.0000 ([46,53,58,62]) -> 0.8571 ([53,58,62], dropped 46)`**; `s2b_3_m6` `1.0000 -> 1.0000`.
  - `G04_TA::M6_06` (`GT = [36,48,55,60,63]`): `s2b_0` `0.5882 -> 0.5882`; `s2b_3_oct_gate` & `s2b_3_m6` `0.5333 -> 0.5333`.
  - `G03_TA::M6_05` (`GT = [48,55,60,64]`): `s2b_0`, `s2b_3_oct_gate`, `s2b_3_m6` all `1.0000 -> 1.0000`.
  - `G03_TA::M6_06` (`GT = [40,52,59,64,67]`): `s2b_0` `0.6154 -> 0.6154`; `s2b_3_oct_gate` & `s2b_3_m6` `0.7500 ([59,64,67]) -> 0.7500`.
- **Native-`sr` Parabolic Inharmonicity Probe (diagnostic only):**
  - Synthetic `G04_TA` (`10 pos / 11 neg`): `pos_b_med = 9.7e-5`, `neg_b_med = -1.0e-6`, `pos_rmse_med = 1.307`, `neg_rmse_med = 0.486`, `auroc_b = 0.8273`, `auroc_abs_b = 0.7727`, `auroc_rmse_ct = 0.6545`.
  - Real-patch `G03+G04 TB` (`44 pos / 200 neg`): `pos_b_med = 9.5e-5`, `neg_b_med = 1.5e-5`, `pos_rmse_med = 3.75`, `neg_rmse_med = 6.107`, **`auroc_b = 0.6049`**, `auroc_abs_b = 0.5015`, `auroc_rmse_ct = 0.2806` (fails `>= 0.75` bar; parked/excluded from `S2b`/`G05`).
- **`rest_split` `min_r_t`:** `G04`: `sil_n=5, wet_n=32, min_r_t = 2.882144784754937e-12`; `G03`: `sil_n=3, wet_n=19, min_r_t = 1.0382451861091561e-09`.

---

## 5. Exact Root-Cause Analysis of `F3-NMF-v2` Phase A Collapse (`4` Independent Mechanisms)

1. **Atom-`0` pure-`h1` collapse (conservation-of-energy-blind `L1`):** In frozen `g01_s3_observer.py:L643`, `A_k` atom `0` is `cols[:, 0] += (h ** -6.0) * kv`, placing `1 / sum_{h=1}^{64} h^-6 = 98.3%` (`1 / zeta(6)`) of harmonic weight on `h1` (`h2 = 1/64`, `h3 = 1/729`). Because `B_base` columns are unit-L1-normalized (`g03_s1_observer.py:L676–677`) and `g04_s2_observer.py:L1727, L1818` applies `den_H = 3 * (1 + lam/3) * tensordot(Wr, g_b)`, at `theta = 0` (`g_b = 1`) **splitting one bright note `k` into `{k, k+12, k+19, k+24}` using atom `0` preserves `sum_{m,k} H[t,m,k]` identically** while strictly reducing KL divergence (because independent per-partial amplitudes fit arbitrary spectral envelopes better than any single fixed-tilt atom). This explains `G01 sc = 17/18` (`pre = 17/18`), `M7_08 F1 = 0.0000` (`0/14/10`), `M6_07/08 = (2,1),(3,1)`, and `g3d_02/08 = 0.058/0.067`.
2. **Zero-shot calibration recall drop:** Under atom-`0` collapse, `cal48/441` could not achieve `0` FP on the `8` synthetic nulls (`fp_stack = fp_t1 = 11`, `tp = 5/8`, `nmf_zero_fp_found = False`), selecting `tau_h = 0.35, lam_l1 = 0.5` (vs legacy `(0.22, 1.5)`). This drove `G04` precision *up* (`0.5377 -> 0.5746`) while slashing recall (`0.4095 -> 0.3036`), explaining why `s2b_1` (`0.3827`) trailed `s2b_0` (`0.4460`) in F1 despite `s2b_3_oct_gate` **beating** `s2b_0` in `AUROC` (`0.8615` vs `0.8477`).
3. **`delta_oct = 2.0` is ~`100×` too small:** On the `6 × 443 = 2,658`-entry normalized KL sum (with `mean(V_t) = 1.0`), `dKL` from dropping a ghost harmonic `k_sub` is `O(10–500)`, so `delta_oct = 2.0` (the grid minimum in `{2, 5, 10, 20}`) pruned **`0` keys** across all `4,153` clusters on `s2b_3_oct_gate` and `s2c_1_two_regime` (and only **`5`** on `s2b_3_m6`).
4. **`mu_eq = 531.6 * T_act` over-damped `g_b`:** `0.20 * 6 * 443 = 531.6` per active frame constrained power gain `g_b` to `[0.94203, 1.07188]` (`[-0.26, +0.30] dB`), too tight to absorb genuine multi-dB instrument/bus tilt (`s2b_2_eq` shifted `G04 all_8` only `−0.0010`).

---

## 6. Phase B · Paired `2×2` Closed-Loop `30`-Mix `dev` Shield (`288` Items, `4` Arms)

Invoked via `--phase b --phase-b-arms s2_0_f3kron_ref,s2a_1_skirt` (strictly explicit `WINNER_S3B_CFG`, explicit `G04S1Config`, fresh `s3a_cache = {}` per song and arm).

### 6.1 Complete `4`-Arm Phase B Scorecard

| Arm | `G4 M50s` (`med`) | `G4 raw / dbl` | `Off50 / Fr100` | `TF1 / ARI` (`idsw`, `k`) | `dens` `[min, max]` | `d4 / d2:d4 / smF` | `TA8` (`M7`) | `sweep` (`m206/r001`) | `M7_03 / 06 / 07` | `M7_08` `(oct/oth/dur/M50)` | `G3 TB` (`ARI,idsw,k`) | `G2 TB` (`TF1`) | `G1 TB` | `macro4 / w30` | Gates |
|---|---:|---:|---:|---|---:|---:|---:|---|---|---|---|---|---|---:|---|
| `s2_0__p0` | `0.2517` (`0.1920`) | `0.2383/0.2801` | `0.0945/0.3835` | `0.2250/0.4143` (`33, 4/8`) | `0.5354` `[0.277,1.074]` | `0.3747/2.5324/0.3872` | `0.7998` (`0.7864`) | `6/468` (`4/2`) | `4/3 / 3(3) / 0.4444` | `(1/1/0.04/0.6667)` | `0.2867` (`0.5386,67,6/12`) | `0.4525` (`0.3052`) | `0.4132` | `0.351025/0.327393` | `41/41` |
| `s2_0__c12` | `0.2505` (`0.1941`) | `0.2379/0.2799` | `0.0933/0.3831` | `0.2252/0.4243` (`34, 4/8`) | `0.5461` `[0.277,1.106]` | `0.3747/2.5666/0.3927` | `0.8048` (`0.8261`) | `1/468` (`1/0`) | `3/3 / 6(6) / 0.4444` | `(1/1/0.04/0.6667)` | `0.2873` (`0.5447,57,3/12`) | `0.4515` (`0.3045`) | `0.4171` | `0.351600/0.327633` | `41/41` |
| `s2a_1__p0` | `0.2507` (`0.1934`) | `0.2364/0.2795` | `0.0958/0.3811` | `0.2257/0.4250` (`28, 4/8`) | `0.5293` `[0.286,1.053]` | `0.3769/2.4951/0.3772` | `0.8007` (`0.7934`) | `6/468` (`4/2`) | `4/3 / 3(3) / 0.4444` | **`(0/1/0.00/0.7500)`** | `0.2882` (`0.5388,66,5/12`) | `0.4478` (`0.2978`) | `0.4161` | `0.350700/0.327173` | **`41/41`** |
| `s2a_1__c12` | `0.2503` (`0.1991`) | `0.2361/0.2802` | `0.0947/0.3802` | `0.2243/0.4284` (`34, 5/8`) | `0.5387` `[0.286,1.085]` | `0.3769/2.5291/0.3805` | `0.8057` (`0.8331`) | `1/468` (`1/0`) | `3/3 / 6(6) / 0.4444` | **`(0/1/0.00/0.7500)`** | `0.2890` (`0.5379,64,2/12`) | `0.4464`† (`0.3006`) | `0.4199` | `0.351400/0.327613` | `40/41`† |

- `†` Sole Phase B gate failure across all `4` arms (`163/164` passed): `s2a_1_skirt__c12` `g02_tb_nonreg` (`eval_g04_s2.py:L1446`, `0.4464 < 0.4475`, `−0.0011`).
- **Shared invariants (all `4/4` arms):** `G04/G03/G02 R0` `events_identical=True, tracks_exact=True, ARI=1.0, max_dt_on=0.0, max_dt_off=0.0` (`12/12`); `same_pitch_overlaps = 0`; `nonpos_dur = 0`; `short_lt_40ms = 1` (`g04_short_lt_40ms = 0, short_lt_40ms_non_eof = 0, subset_of_allowed_preexist = True`); `G04/G03 M6_07/08 = (0,0),(0,0)` (`oct` & `other`); `M3_05 k_hat = 1`; `M1_08 fp_ev = 4`; `R0_06 clack=1, trem=2`; `M7_10 fp_ev = 0`; `G01 A5 sync = 0/4`; rests `0/35, 0/51, 0/54, 0/54, 0/36`; `G03 TA7 = 0.7833`; `G04 TA7_compat = 0.8018`; `octave_doubled_0_p12 = 0/32` (non-gating).
- **Proxy summary (`n_calls / n_v6_proj_calls / n_v6_proj_bands`):** `s2_0__p0` `5280 / 1157 / 497,584`; `s2_0__c12` `5280 / 1154 / 499,672`; `s2a_1__p0` `5281 / 1155 / 497,432`; `s2a_1__c12` `5279 / 1151 / 499,140` (`n_silent_queries = 0`, `min_max_poly_seen = 1` all `4`).

### 6.2 Phase B Per-Item `G04_TB` & `g4d_01` / `M7_08` Event Diffs

- **`s2a_1_skirt__c12` vs `s2_0_f3kron_ref__c12` (`5W/0T/3L`, `mean_b = 0.250463 -> mean_c = 0.250287`, `mean_d = −0.000175`; `pred 811 -> 800`, `tp 268 -> 267`):**
  - `g4d_01` (`2t, 141 GT`): `0.5247 -> 0.5019` (`−0.0228`; `pred 122->122`, `tp 69->66`)
  - `g4d_02` (`3t, 168 GT`): `0.2768 -> 0.2749` (`−0.0019`; `pred 121->123`, `tp 40->40`)
  - `g4d_03` (`3t, 243 GT`): `0.1354 -> 0.1388` (`+0.0034`; `pred 82->74`, `tp 22->22`)
  - `g4d_04` (`4t, 238 GT`): `0.2529 -> 0.2594` (`+0.0065`; `pred 110->109`, `tp 44->45`)
  - `g4d_05` (`2t, 94 GT`): `0.5556 -> 0.5612` (`+0.0056`; `pred 104->102`, `tp 55->55`)
  - `g4d_06` (`3t, 178 GT`): `0.0976 -> 0.1045` (`+0.0069`; `pred 109->109`, `tp 14->15`)
  - `g4d_07` (`3t, 210 GT`): `0.1019 -> 0.1032` (`+0.0013`; `pred 104->100`, `tp 16->16`)
  - `g4d_08` (`4t, 213 GT`): `0.0588 -> 0.0584` (`−0.0004`; `pred 59->61`, `tp 8->8`)
- **`s2a_1_skirt__p0` vs `s2_0_f3kron_ref__p0` (`4W/0T/4L`, `mean_b = 0.251738 -> mean_c = 0.250738`, `mean_d = −0.001000`; `pred 795 -> 786`, `tp 267 -> 265`).**
- **`g4d_01` exact event diff (`s2_0__c12` vs `s2a_1__c12`, `122` vs `122`; `8` differing events at 4 dp, `7` at 3 dp since `14.8583/14.8579` round to `14.858`):**
  - Only `s2_0__c12`: `(38, 14.8509, 14.93)`, `(43, 3.6304, 4.05)`, `(43, 14.8423, 15.87)`, `(55, 14.8429, 14.93)`, `(59, 14.57, 14.8583)`, `(59, 14.8583, 15.57)`, `(60, 3.3608, 3.53)`, `(67, 3.3993, 4.05)`.
  - Only `s2a_1__c12`: `(38, 14.854, 14.93)`, `(43, 3.6559, 4.05)`, `(43, 14.57, 15.43)`, `(55, 3.35, 3.49)`, `(59, 14.57, 14.8579)`, `(59, 14.8579, 15.59)`, `(60, 3.3608, 3.69)`, `(67, 3.6174, 3.95)`.
- **`M7_08` closed-loop events (`8/8` `G04_TB` & `1/56` `G04_TA` changed on both `p0` and `c12`):**
  - `s2_0__{p0,c12}`: `[(51, 0.25, 1.55), (55, 0.25, 1.55), (58, 0.25, 1.55), (81, 0.25, 0.29), (63, 0.51, 0.55)]`.
  - `s2a_1__{p0,c12}`: `[(51, 0.25, 1.55), (55, 0.25, 1.55), (58, 0.25, 1.55), (81, 0.25, 0.29)]`.

---

## 7. `G04` `2×2` & Sounding-Class Slices (Phase B `s2_0__c12 -> s2a_1__c12`)

- **Sounding-class recall (`s2_0__c12 -> s2a_1__c12`):** `faithful_0` `236 -> 234/924` (`0.2554 -> 0.2532`), `octave_doubled_0_m12` `8 -> 8/179` (`0.0447`; vs `7/179` on `p0`), `octave_doubled_0_p12` `0 -> 0/32` (`0.0000`), `transposed_m12` `4 -> 4/40` (`0.1000`), `transposed_p12` `20 -> 21/310` (`0.0645 -> 0.0677`).
- **Sounding-class totals:** `s2_0__c12`: `236 + 8 + 0 + 4 + 20 = 268`; `s2a_1__c12`: `234 + 8 + 0 + 4 + 21 = 267`; `s2_0__p0`: `235 + 7 + 0 + 4 + 21 = 267`; `s2a_1__p0`: `233 + 7 + 0 + 4 + 21 = 265` (all `4` match `total_tp_snd` exactly).
- **`G04_TB` slices (`M50s / dens`, `s2_0__c12 -> s2a_1__c12`):** `native_s0` `0.2974/0.5506 -> 0.2938/0.5418`; `varispeed_s_ne0` `0.2035/0.5410 -> 0.2068/0.5353`; `faithful_mixes` `0.4524/0.8610 -> 0.4460/0.8610`; `tight_pan` `0.1187/0.4106 -> 0.1210/0.3841`; `short_med_rel_T` `0.3637/0.7849 -> 0.3606/0.7849`; `short_med_rel_F` `0.1372/0.3927 -> 0.1399/0.3805`; `2trk` `0.5402/0.9617 -> 0.5315/0.9532`; `3trk` `0.1529/0.5207 -> 0.1553/0.5081`; `4trk` `0.1559/0.3747 -> 0.1589/0.3769`.

---

## 8. `17/17` Pre-Registered Prediction Grading (Strict-Falsifier Rubric, Entry 063/065)

Registry per `DIRECTOR_LOG.md:L3757–3764` (`#496`). Any triggered explicit falsifier yields **`FALSIFIED`**. Asterisks (`*`) mark harness-bug or gate-nuance items explicitly flagged for independent specialist/Director ruling.

| # | ID (Owner, Source) | Key Headline & Canonical/Explicit Falsifier | Observed | Provisional Grade |
|---:|---|---|---|---|
| 1 | `C-S2-P1` (custodian, `#490`) | `82/82` `blind_v4` `mtime`s, `4/4` seals, `6/6` receipts, `8/8` frozen observers, `dev_run_s1{a,b}/` byte-identical; `0` forbidden reads. *Fals:* any SHA/`mtime`/`opened!=0`/read. | Lead verified `39/39 PRE==POST`, `0` forbidden reads; `82/82` `blind_v4` `mtime`s & `4/4` seals pending custodian check. | **`PENDING_CUSTODIAN`** |
| 2 | `C-S2-P2` (custodian, `#490`) | `s2_0` exact `0.0` parity (Phase A & B); `R0 < 1e-12` (A) & `max_dt=0.0` (B); `L<->R < 1e-12` on `S2-B1..B3/C1`; `NF == 0`. *Fals:* any violation. | `8/8` parity `0.0`; `R0 <= 2.05e-15` (A) & `12/12` exact `0.0` (B); `L<->R <= 1.155e-14`; `NF = 0`. | **`HIT`** *(pend. cust.)* |
| 3 | `A-S2a-P1` (acoustician, `#491`) | All `3` `S2-A` arms `M7_08 oct==0`; `>=1` clears `M6_07/08=0/0`, `G01<=1/18`, `G04 in [-0.002,+0.010]`. *Fals:* `0/3` clear 3 controls, OR `s2a_1 < 0.4600`. | `s2a_1/2` clear (`0.4695/+0.0040`), **but `s2a_3_corrob oct=1`** (misses "All 3"). Falsifier not triggered. | **`PARTIAL`** |
| 4 | `A-S2a-P2` (acoustician, `#491`) | `s2b_1 >= +0.040`, `s2b_2 >= +0.005`, `s2b_3 4trk > 0.355`. *Fals:* `s2b_3 < s2b_0+0.050` on `G03`, OR `G04 < 0.4200`, OR `R0/L<->R >= 1e-12`. | `s2b_3 G03 = 0.2981 < 0.3949` AND `G04 = 0.3825 < 0.4200`. | **`FALSIFIED`** |
| 5 | `A-S2a-P3` (acoustician, `#491`) | Phase B `c12`: `M7_08 oct=0, oth=1, sweep<=1/468, M7_06=6/6, M50s>=0.2505, d4<0.45`; probe `AUROC in [0.55,0.90]`. *Fals:* `oct>=1`, `sweep>=2`, `M50s<0.2480`. | `oct=0, oth=1, sweep=1/468, M7_06=6(6), d4=0.3769`, probe `0.8273/0.6049`; **`M50s = 0.2503 < 0.2505`** (`>= 0.2480`). | **`PARTIAL`** |
| 6 | `P-S2a-P1` (perceiver, `#492`) | `s2a_1_skirt`: `M7_08 oct_fr=0` (`calls 2–5` exact `[51,55,58,62]`), `oct_ev=0 (oth=1)`, `M6=0/0`, `G01<=1/18`, `G4/G3 Δ in [-0.002,+0.005]`. *Fals:* any violation (`>0.005` drop). | `oct_fr=0`, `calls 2–5` exact `[51,55,58,62]` (Phase B trace), `oct_ev=0, oth=1`, `M6=0/0`, `G01=1/18`, `G4 +0.0040`, `G3 +0.0019`. | **`HIT`** |
| 7 | `P-S2a-P2` (perceiver, `#492`) | `s2b_1 g3d_08 >= 0.25`, `s2b_3 M6=0/0`, `G4 in [0.43,0.50]`. *Fals:* `s2b_1 g3d_08 < 0.20`, `s2b_3 M6 >= 1`, or `s2b_3 G4 < 0.40`. | `s2b_1 g3d_08 = 0.0645`, `s2b_3 M6 = (2,1),(3,1)`, `s2b_3 G4 = 0.3825`. | **`FALSIFIED`** |
| 8 | `P-S2a-P3` (perceiver, `#492`) | `s2c_2` lifts `tight_pan` or `4trk >= +0.002` over `S2-A`; Phase B `c12` keeps `sweep=1/468, M7_03=3, M7_06=6(6), G01 A5=0/4, oct=0, d4<=0.45`. *Fals:* `oct>=1, A5>=1/4, sweep>=2, M50s<0.245`. | `s2c_2` (on `s2_0` fallback) `+0.00035` `tight_pan` (`g4d_07 +0.0007`), `+0.0000` `4trk`; all Phase B clauses met (`M50s=0.2503`). | **`PARTIAL`** |
| 9 | `M-S2a-P1` (musician, `#493`) | `s2_0` `0.0` parity & `oct_fr=1`; `>=1` `s2a` `oct_fr=0 (f1>=0.7800)`, `M6=0/0`, `G01<=1/18`, `G4 in [0.4635,0.4760]`. *Fals:* parity`!=0`, `0/3` clear, `s2a_1 < 0.4610`. | `s2_0` exact; `s2a_1` `oct_fr=0, f1=0.8333`, `M6=0/0`, `G01=1/18`, `G4=0.4695`. | **`HIT`** |
| 10 | `M-S2a-P2` (musician, `#493`) | `s2b_1-s2b_0 >= +0.0300` `G3`, `s2b_3 M6 oct=0`. *Fals:* `s2b_1-s2b_0 < +0.0100`, `4trk < 0.3344`, `G4 < 0.4000`, or `M6 oct > 0`. | `s2b_1-s2b_0 = -0.0446`, `G4 = 0.3825`, `M6 oct = 2,3`. | **`FALSIFIED`** |
| 11 | `M-S2a-P3` (musician, `#493`) | Phase B `c12`: `oct_ev=0, oth<=1, M6=0/0, sweep<=1/468, M7_06=6/6, R0=0, M50s in [0.2495,0.2750], d2/d4>1.5, M7_07<=4, d4<=0.40`. *Fals:* any of 6 violations. | All quantitative clauses met (`0.2503, 2.5291, 3, 0.3769`). *Nuance:* `s2a_1__c12` was `40/41` (`g02_tb_nonreg 0.4464 < 0.4475`). | **`HIT*`** |
| 12 | `Math-S2a-P1` (mathematician, `#494`) | All `3` `S2-A` `oct_fr=0`, `s2_0=0.0`, controls clean, `>=1` in `[-0.002,+0.005]` on `G4/G3/G2`. *Fals:* `s2a_2 oct>=1`, OR **`0/3` clear Phase A safety**, OR `G4>0.480`. | `s2a_3 oct=1` misses "All 3"; `s2a_1` `16/16` applicable safety (`+0.0040/+0.0019/-0.0010`). *Nuance:* literal `all(gates)` = `0/3` via `s2_0`-failing `rest_true_silent_0` -> `FALSIFIED`. | **`PARTIAL*`** |
| 13 | `Math-S2a-P2` (mathematician, `#494`) | `s2b_3 G3 >= 0.445`, `4trk > 0.3344`, `0` clear all gates + 3 targets. *Fals:* `s2b_3 G3 < 0.445`, `4trk <= 0.3344`, or any clears all. | `s2b_3 G3 = 0.2981 < 0.445`. | **`FALSIFIED`** |
| 14 | `Math-S2a-P3` (mathematician, `#494`) | `s2c_2 in [-0.008,+0.015]` of base; `s2b_3 F1(full)>=F1(chord-only)` on `M6_05/06`; Phase B `s2_0=0.0`, `oct=0, oth=1, sweep=1/468, d4<=0.40`. *Fals:* drop `>0.012`, `G01>=3/18`, parity`>0`, `oct>=1/oth>=2/sweep>=2/d4>0.42`. | `s2c_2` `+0.0001` vs `s2_0` (`-0.0039` vs `s2a_1`); **`G04::M6_05` `1.0000 -> 0.8571` (missed!)**; Phase B clauses met. | **`PARTIAL`** |
| 15 | `D-S2a-P1` (director, `DIRECTOR_LOG.md:L3724–3725`, `#496`) | `>=1` `S2-A` clears `M7_08 oct=0`, `M6_07/08=0/0`, `G01<=1/18`, `G4/G3/G2` drop `<=0.002`, `\|delta_G4\| <= 0.005`. *Fals:* `(a)` `0/3` clear those 4; OR `(b)` `\|delta_G4\| > 0.005`. | `s2a_1_skirt` clears all 4 enumerated clauses (`+0.0040/+0.0019/-0.0010`), `\|delta_G4\| = 0.0040 <= 0.005`. | **`HIT`** |
| 16 | `D-S2a-P2` (director, `DIRECTOR_LOG.md:L3726–3727`, `#496`) | `>=1` `F3-NMF-v2` `G3 >= 0.4249` w/ `G01<=3/18`, `s2b_3 4trk > 0.3344`, `0` clear all + `0.4752`. *Fals:* `(a)` none `G3>=0.4249` & `G01<=3/18`; `(b)` `4trk<=0.3344`; `(c)` any clears all. | Clause `(a)` triggered (`max G3 = 0.3003`, `G01 = 17/18`). (`4trk = 0.4252 > 0.3344`.) | **`FALSIFIED`** |
| 17 | `D-S2a-P3` (director, `DIRECTOR_LOG.md:L3728–3729`, `#496`) | Advancing `S2-A/C2 + c12` hits `M7_08 oct_ev=0 (oth<=1)` & `\|delta_d4\| <= 0.020` vs `0.3747`. *Fals:* `(a)` **zero `S2-A/C2` advance to Phase B**; `(b)` `M7_08` fails; `(c)` `\|delta_d4\| > 0.020`; `(d)` `S2-B` mismatch. | `s2a_1__c12` `oct=0, oth=1, d4=0.3769 (\|delta\|=0.0022)`. *Nuance:* programmatic `advancement.s2a_advancing == []` via `rest_true_silent_0` bug; if literal, clause `(a)` -> `FALSIFIED`. | **`HIT*`** |

- **Provisional Tally Check (`17` total):**
  - Substantive (`rest_true_silent_0` recognized as `s2_0`-failing harness bug; `M-S2a-P3` `HIT*`): **`1 PENDING_CUSTODIAN / 6 HIT (2*) / 5 PARTIAL (1*) / 5 FALSIFIED`** (`1+6+5+5 = 17`).
  - Literal programmatic `all(gates)` (`Math-S2a-P1` & `D-S2a-P3` -> `FALSIFIED`): **`1 PENDING_CUSTODIAN / 5 HIT (1*) / 4 PARTIAL / 7 FALSIFIED`** (`1+5+4+7 = 17`); if `M-S2a-P3` also requires `41/41` (`PARTIAL`): **`1 PENDING_CUSTODIAN / 4 HIT / 5 PARTIAL / 7 FALSIFIED`** (`1+4+5+7 = 17`).

---

## 9. `G04-S2b` Single-Capped Adjustment Options (Zero `S2c` Loop)

Per `G04_S2_PROTOCOL.md` & Entry 065, **at most `1` capped adjustment (`G04-S2b`, writing strictly to `dev_run_s2b/`, never overwriting `dev_run_s2a/`)** is permitted before closing `G04-S2`.

- **Option A — `AUTO-GO G04-S2b` (Surgical `F3-NMF-v2` + Harness Fix + `s2a_1_skirt` `G02` Audit):**
  1. **Harness fixes (`eval_g04_s2.py`):** (a) Pass per-item `s_ref_it` / `r_t <= 1e-6` guard consistently for degree-`0` `rest_true_silent_0` (or evaluate against song-context `s_ref_it` parity with `s2_0`), restoring programmatic `s2c_2_se_ild` selection on top of `s2a_1_skirt`; (b) fix `silent_2_zero` (`L454–468`) so the `1e-4` white-noise probe is evaluated against a `0 dB` reference frame (or spectral-flatness guard) rather than its own `p90`.
  2. **`F3-NMF-v2` `4`-root-cause surgical fix (preserving exact monotone KL-MM, `R0`, `L<->R`):**
     - **Break atom-`0` pure-`h1` conservation-of-energy-blind `L1`:** (i) re-parameterize sparsity as a concave cardinality penalty (iteratively reweighted log-sum `lam * sum log(1 + H/eps)` — exact MM upper bound preserving monotone `J`!) and/or floor/exclude pure-`h1` atom `0` (`h^-6`, `98.3% h1`) in favor of atoms `1..6` (or add a multi-harmonic concentration penalty on `alpha_0`).
     - **Re-scale `delta_oct` & `mu_eq` to actual KL units:** Express `delta_oct` as a *relative* or expanded absolute KL-drop grid (e.g., `{20, 60, 150, 350, 800}` or fractional `dKL / KL_base`), relax `mu_eq` from `0.20 * 6 * 443 = 531.6` (e.g. `~10–50`, scaled so `g_b` can span `±6 dB` like `S03/G03`), and re-run zero-shot synthetic calibration (`tau_h` + `lam` + `delta_oct`) plus add `n_h1_frac` check on `M6_07/08` & `G01 sc`.
     - **Optional Phase A hybrid arm:** `F3-NMF-v2` score-proposal / `F3-Kron` validation (exploiting NMF's `0.8622/0.8328` `AUROC` and `+0.1505` `G04 4trk` lift without NMF's `17/18` single-note FP collapse).
  3. **`s2a_1_skirt` & `s2c_2_se_ild`:** Re-run `s2c_2_se_ild` cleanly on `s2a_1_skirt` (not `s2_0` fallback), and inspect whether `s2a_1_skirt__c12` `g02_tb_nonreg` (`0.4464` vs `0.4475`, `−0.0011`) comes from `fl_fac = 0.10` (`skirt` width/floor) or `R2a` interaction (`s2a_1__p0` passes at `0.4478`).
- **Option B — `CLOSE G04-S2` Now (Zero `S2b`):** Freeze `g04_s2_observer.py` (`c67d9e0d...`) as `9th` frozen module with `s2a_1_skirt` (`M7_08 oct 1->0` fixed, `s2a_1__p0 41/41`, noting `s2a_1__c12 40/41` `g02_tb_nonreg −0.0011` and `s2c_2` fallback caveat), deferring `F3-NMF-v2` to `G05` and advancing directly to `G04-S3` closed-loop integration + `F-008` pre-blind lock.

*All raw primary outputs remain untouched under `studies/G04_S2_representation/dev_run_s2a/`. `G04 blind_v4` remains sealed and unopened (`0` queries).*
