# `F-010` One-Shot Blind Evaluation Report · `G06 blind_v6` (Permanently Retired)

- **Status:** `v1.1 — POST-RUN CUSTODY CLEAR (rc = 0, status = VERIFIED, blind_v6_queries_opened = 1 [PERMANENTLY_RETIRED], retries = 0); PENDING MANDATORY INDEPENDENT ENTRY 125 RESEARCH DIRECTOR CERTIFICATION (Phase 2 record strictly below the E6 phase boundary)`
- **Provisional Headline Verdict (Machine-Computed, Uncertified):** **`PASS (promote B4)`** — **provisional pending mandatory independent Entry 125 Research Director certification (`D-E124-5`)**. Sole headline contender **`H1_V74_MERGED`** (`StereoHarmNetV7Universal(d=256, h=8)`, `h1_v7_model.py` `41ab21a3...`, `h1_v74_decoder.py` `a7dfc73d...`, `h1_v74_d256_best.pt` `eb40b75e...`) cleared all **`5/5`** decoupled safety/custody gates (`S1..S5`, including **`13/13`** atomic `S5` gating clauses), all **`6/6`** non-dominated generalization gates (`G1..G6`), all **`6/6`** continuity-floor checks (`C1..C6`), and `beat_archived = True` against sole official incumbent champion **`B3`** (`arm5_g04_s3b_b2_b1_d15`, `g04_s3_observer.py` `18acc5df...`). **Zero** fallback-arm substitution occurred (`12` companion arms remain strictly `[DIAG-ONLY, NOT SELECTABLE]`), **`B3`** remains sole official champion until Entry 125 ratification, and **`G06 blind_v6` is permanently retired (`0 -> 1`, `retries = 0`)**.
- **Date & Execution Window:** `2026-12-21 UTC` (`2026-12-21T12:24:10Z` launch -> `13:20:31Z` Phase A pre-grade seal -> `15:15:07Z` results -> `15:15:09Z` recount & permanent retirement; evaluator wall `10,258.02 s` [`170.97 min`], wrapper wall `10,275.50 s`; decoupled CPU-only two-pool execution: Pool A1 `2` PyTorch workers -> full RAM reclamation -> Pool A2+B `8` pure-NumPy workers; `python 3.11.13`, `numpy 2.4.6`, `scipy 1.17.1`, `torch 2.11.0+cu128`).
- **Branch & Isolation:** `R71-Branch-G/branch` (strictly isolated; pre-launch git checkpoint `r71-branch-g` `2530d37feaf6dc258400e7493bfb5d627d50d358`, `dot-workspace` `f098dcbcc59aca84367d8ae55255edf29faa499d`, `dirty = 0`; zero writes to `AB-Lab/`, `immutable_export/`, `benchmarks/G01..G06/`, or any prior retired blind split; `coordination/board.json` restored byte-identical `a05f88a21c9b7a3139a215a16d213e6ceb234b707e1f44425fa9fb869455312f`, `active == {}`).
- **Authority:** `GOAL.md` v1.2.0, `RESEARCH_GOAL.md` v1.2.1, `DAW_DELIVERY.md`, `EVIDENCE_PRESERVATION.md`, `CUSTODIAN_PROTOCOL.md`, `Research-Methodology-v10`, `G06_CONTRACT.md` v1.2 (`cd8b638b...`, `§8.1–§8.2`), `METHODOLOGY_PERCEPTUAL_SYNTHESIS.md` (`be51cd4f...`), `METHODOLOGY_PERCEPTUAL_SYNTHESIS_P8.md` (`b4cbf865...`), `DIRECTOR_LOG.md` Entry 086 (`D-E086-3`, `D-E086-5`), Entry 087 (`D-E087-6`), Entry 123 (`H1_V74_MERGED` unified `dev`-lead designation), Entry 124 (`D-E124-1..D-E124-5`, SHA-locking `F010_PRE_BLIND_LOCK.md` v1.1 `7434268e...` & `eval_g06_blind_v6.py` v1.1 `a124522c...`), user explicit authorization (`Option A`, 2026-12-21), and Custodian live execution receipt (`CUSTODY CLEAR`).
- **Report Independence Split (`E6`, `D-E124-5`):** **Phase 1 (`§1–§7`, strictly above `E6_PHASE2_BOUNDARY`)** reports purely empirical measurements, cryptographic receipts, gate evaluations, statistical comparisons, ablations, counterexamples, limitations, and scientific implications — containing **zero** pre-registered prediction grades, **zero** prediction tallies, **zero** peer-review votes, and **zero** board `#seq` references. **Phase 2 (`§8`, strictly below `E6_PHASE2_BOUNDARY`)** contains the provisional `17/17` prediction grading table (explicitly separating `15` discriminative scientific predictions from `2` binary custody invariants), diagnostic takeaways, Custodian execution log summary, and post-blind `5/5` peer-review disposition log.
- **Single Active Research Question (`v10`):** Did the unified `G06 dev`-leading candidate **`H1_V74_MERGED`** (`StereoHarmNetV7Universal`, `d=256, h=8`, `7,642,719` params, `exp35` direct-sound exponential pooling `tau = 35.0` frames, `noncausal-12s-chunk-neural-2pass-exp35-global-clust`) generalize to strictly unseen, disjoint, full-factorial **`G06 blind_v6`** (`77` Tier A excerpts [`31` controls] + `36` Tier B mixes [`g6b_01..36`, `108` disjoint tracks, `5,913` primary GT notes]) with a statistically significant, recall-increasing macro `M50_snd` leap over sole official incumbent **`B3`** (`causal-tracker-f3kron-plus-clip-d15`) while clearing `S1..S5` (`13/13` `S5`), `G1..G6`, `C1..C6`, and `beat_archived`?
- **Short Factual Answer (Provisional):** **Yes across every locked gate (`S1..S5 = 5/5`, `S5 = 13/13`, `G1..G6 = 6/6`, `C1..C6 = 6/6`, `beat_archived = True`).** On the sole confirmatory test (`all_36 M50_snd`), `H1_V74_MERGED` reached **`0.4224`** vs incumbent `B3 = 0.1880` (**`mean_diff_4dp = +0.2343`**, `t = 9.3775`, `df = 35`, **`p1_gt = 2.2167e-11`**, `Cohen d_z = 1.5629`, `HO 95% CI [1.0761, 2.0498]`, **`W/T/L = 35/0/1`**, sole loss `g6b_20` `-0.0239`). The gain is overwhelmingly recall- and precision-dominant: `TP50` more than doubled from `905` to **`2,190` (`+1,285`, `2.42x`)**, micro recall jumped `0.1531 -> 0.3704` (**`+0.2173`**), and micro precision more than doubled `0.2287 -> 0.4989` (`2.18x`). `H1_V74_MERGED` broke above all `4` open-loop parametric frame oracles completely blind (`M50_snd = 0.4224` vs `F3_SKIRT` oracle `0.3887`; `Fr100_snd = 0.6148` vs `0.3887`), lifted `faithful_24 M50_snd` `0.1995 -> 0.4696` (`+0.2701`), `Off50_snd` `0.0511 -> 0.2323` (`4.55x`), `TrackF1_snd` `0.1537 -> 0.3586` (`+0.2049`), marginal `deg_ari_excl` `0.2487 (n=35) -> 0.5119 (n=36)` (`+0.2632`; paired `n=35` `md4 = +0.2704`), `tight_pan` `deg_ari_excl` `0.0400 -> 0.3974` (`9.94x`), and `TA10` `0.7994 -> 0.9243` (`+0.1249`).
- **Executive Disclosure — Macro `GOAL.md` Ceiling & Nuanced Blind Findings:** Even with this `+23.43 pt` blind breakthrough, `H1_V74_MERGED` still misses **`62.96%` of `G06 blind_v6` GT notes** (`2,190 / 5,913` matched; `35.16%` pure `fn`, `15.63%` `other_pc`, `7.00%` `+-12`, `2.16%` `+-24`, `3.01%` `+-7/19`), reaches only **`6.59%` exact chord-frame rate** (`0.00%` on `4trk`, vs `B3 0.85%`; `35.29%` pitch-class exact chord rate vs `B3 7.34%`), oversplits tracks (`mean_k_hat = 4.14` vs `K_gt = 3.00`, `exact_k = 8/36` vs `B3 11/36`, `0` `k=1` collapses vs `B3 6`), and drops to `0.3150` on `env_Sl_L` and `0.3400` on `4trk`. In addition, three `dev`-calibrated secondary expectations shrank or inverted on unseen `blind_v6`: (1) 1-factor `exp35` pooling lift over `FULLPOOL` shrank from `dev +0.0908` to **`+0.0203`** on `all_36 deg_ari_excl` (`p1 = 0.2498`, while remaining positive on `TrackF1 +0.0140`, `idsw_per_tp60 -0.0442`, `tight_pan ARI +0.0733 p1 = 0.0285`, and `4trk ARI +0.0690`); (2) `[DIAG-ONLY] H1_V74_PASS1_MERGED` edged `H1_V74_MERGED` on raw `all_36 M50_snd` (`0.4273` vs `0.4224`, `-0.0049`) while `H1_V74_MERGED` won `faithful_24`, `Off50`, `Off100`, `TrackF1`, `idsw_per_tp60`, and `micro_p`; and (3) `varispeed_s_ne0` outperformed `native_s0` on both `M50_snd` (`0.4539` vs `0.3908`) and `deg_ari_excl` (`0.5317` vs `0.4920`). All `6/6` blind splits (`G01–G06`) are now permanently retired.

---

## 1. Execution Provenance, Custody & Emitted Artifacts (`D-E124-1`, `D-E124-2`, `D-E124-4`)

### 1.1 Five Emitted Public JSONs (`studies/G06_F010_blind_v6/blind_eval_g06_v6/`)

| File | Bytes | Lines (`\n`) | `cr` | Trailing LF | Embedded `utc_timestamp` | SHA-256 | Key Receipt State |
|---|---:|---:|---:|---:|---|---|---|
| `blind_v6_predictions.json` | `5,234,390` | `1` | `0` | `True` | `2026-12-21T13:20:31Z` | `ec60dc4c64c5df92073d44a01858c909d535fb7ee347bd7e122d64571fdb619d` | Sealed before GT load (`targets_opened = false` in `pre_grade_seal.json`, `n_items = 113`) |
| `pre_grade_seal.json` | `10,407` | `174` | `0` | `True` | `2026-12-21T13:20:31Z` | `7d6ea5ed1f893d79faf4099ceba931fb8c7039d34ab627854e8eb0a33a583f9e` | `targets_opened=False`, `predictions_bytes=5,234,390`, `predictions_sha256` exact |
| `g06_blind_v6_results.json` | `8,970,672` | `315,568` | `0` | `True` | `2026-12-21T15:15:07Z` | `fb2004d48eed0e377ee4ba36f895ddb41a7507a4d4ada8bc484d1c9dea8db75e` | `mode=LIVE_BLIND_V6`, `headline_verdict=PASS (promote B4)`, `17` arms, `47` slices |
| `recount_receipt.json` | `3,128` | `120` | `0` | `True` | `2026-12-21T15:15:09Z` | `9337d85b7cc0fd7f98ef4cfe01d44e4fec52d0b9c5da5f0b433261765c7309ce` | `status=VERIFIED`, `verified=True`, `recount_mismatches=0`, `zero_leak_hits=0` |
| `blind_v6_retirement_receipt.json` | `1,047` | `32` | `0` | `True` | `2026-12-21T15:15:09Z` | `c8fc76e1d350fb55b309c6284def7bb954e20d6f9bca0f91f94805eda383add7` | `status=PERMANENTLY_RETIRED`, `opened=1`, `retired=True`, `retries=0` |

*(Ordered UTC barrier verified: `blind_v6_predictions.json` and `pre_grade_seal.json` sealed at `13:20:31Z` strictly prior to Phase B GT opening, followed by `g06_blind_v6_results.json` at `15:15:07Z`, and `recount_receipt.json` [`results_utc_timestamp = 2026-12-21T15:15:07Z`] & `blind_v6_retirement_receipt.json` at `15:15:09Z`. All `5/5` files are strictly `< 10 MiB` (`max 8.97 MB`), `allow_nan=False`, `cr=0`, trailing LF, `0` literal at-signs, `0` non-finite values; `progress.json` and `progress.json.tmp` absent post-run.)*

### 1.2 Launch Parameters, Decoupled Two-Pool Runtime Profile & Resource Telemetry

- **Executor & Command:** Custodian-only canonical invocation via `soul-midi-pipeline/.venv/Scripts/python.exe -u -I -B` (`Python 3.11.13`, `numpy 2.4.6`, `scipy 1.17.1`, `torch 2.11.0+cu128`, `__debug__ == True`, `PYTHONOPTIMIZE` stripped, `PYTHONDONTWRITEBYTECODE=1`, `CUDA_VISIBLE_DEVICES=""`, `DISABLE_GPU_DSP="1"`, `6/6` BLAS/OMP threads `= 1`, `--h1-workers 2 --workers 8 --worker-timeout-s 14400`, locked `--expected-lock-sha 7434268e764a7aca3adf869205eed93ac00139221e27c80f9a51cd743a2e81ff`, `--expected-eval-sha a124522ce423ff2582b25a851f5c2b7955ff739eb6190caa47da7b75dadb1c0b`). **Exit code `rc = 0`, `retries = 0`.**
- **Decoupled Two-Pool RAM Isolation Verified Live:** Startup `free_ram_gb_pre = 17.504 GB`, `avail_commit_gb_pre = 48.07 GB`; `free_disk_gb = 45.245 -> 42.769 GB` (`>= 10.0 GB` hard floor). Pool A1 (`2` PyTorch workers, no Parseval banks) completed cleanly in **`2021.67 s`** (`2021.56..2021.67 s`, `1.0001x` balance) and exited completely, reclaiming 100% of PyTorch/oneDNN memory before Pool A2+B (`8` pure-NumPy workers asserting `torch not in sys.modules`) spawned.
- **Phase Wall Times:** `cal = 35.96 s`, `init = 3.39 s`, `Phase A1 (neural) = 2021.67 s`, `Phase A2 (parametric) = 1313.06 s` (`1291.97..1313.06 s`, `1.016x`), `Phase A total = 3334.73 s` (`55.58 min`), **`Phase B (dynamic LPT oracles + oracle_k) = 6728.00 s`** (`6498.27..6728.00 s`, **`1.035x` load balance** — eliminating `F-009`'s `4.32x` static-pinning tail!), `total_wall_s = 10258.02 s` (`170.97 min`).

### 1.3 Cryptographic Immutability, Custody, Zero-Leak Disclosure & `proxy_audit_by_arm`

- **Tracked File Immutability (`90/90` `PRE == POST`):** `sha_pre_eq_post = True`, `n_tracked_files = 90` (`84` frozen `G06`-scoped public anchors + locked `F010_PRE_BLIND_LOCK.md` + locked `eval_g06_blind_v6.py` + `2` private seals + `2` live blind manifests). Independent Custodian external verification confirmed `15/15` `PRE == POST` anchors: `113/113` live `G06` audio `file_sha256` (`77 TA + 36 TB`), `1,585/1,585` private `G06` files (`1,504,734,487 B`, unchanged `max_mtime_ns`), `4/4` original `G06` seals (`0 / False / 0`), `g06_expansion_summary_public.json` (`74dd18ec...`, strict `int` `topup_used == 0`), `4/4` original `G05` seals, `5/5` `blind_eval_g05_v5/` JSONs (incl. all `4` non-retirement JSONs `6200103a`, `9c4e67d5`, `9ef861e3`, `0772fd2d`), `5/5` retired blind splits (`G01–G05`), `12/12` `G01..G05` private subdirs, `3/3` audio banks, `13/13` frozen observers, `immutable_export/`, `AB-Lab/`, `coordination/board.json` (`a05f88a2...`), and `0` `__pycache__`/`.pyc`/`.pyo` under `studies/` & `benchmarks/G06/`.
- **Count & Split Parity (`12/12` `items_ok = True`):** `manifest_splits_checked = blind_v6 / blind_v6`, `controls_present_31 = True`, `n_ta = 77`, `n_tb = 36`, `total_tb_gt = 5,913`, `n_tb_faithful = 24`, `n_tb_native = 18`, `n_tb_varispeed = 18`, `n_tb_short_med_rel = 12`, `n_tb_tight_pan = 12`, `n_tb_crisp_atk = 24`, `n_tb_crisp_rel80 = 8`, `n_tb_sfz_tracks_total = 1`, `n_controls = 31`, `skip_counts = {'empty_wav': 0, 'wav_too_short': 0, 'zero_energy': 0}`.
- **Zero-Cache, Zero-Leak & Transparent Dual-Scanner Custody Disclosure:** `audit_blocked_main = 0`, `audit_blocked_workers = 0`, `retired_blind_queries = enrollment_files_touched = bank_files_touched = external_corpora_files_touched = 0`; `t11_reuse_disabled = t11_fe_sharing_disabled = t15_proxy_cache_disabled = all_proxy_cache_hits_zero = True`; `pre_grade_seal_match = True`; `nonfinite_count = 0`; `recount_mismatches = 0` across all `7` `RECOUNT_ARMS` + `total_tp50_snd` / `micro_r_snd` / `S1` components + `confirmatory_test` + `S/S5(13)/G/C/verdict`; `zero_leak_hits = 0` in `results`, `recount_receipt`, and `retirement_receipt`; independent Custodian zero-leak scan reported **`INDEP_ZERO_LEAK_HITS = 0`** across all dynamic secrets/paths/seeds/hashes/slugs/patch-and-engine names AND **`0/34` raw hits on `eval_g06_blind_v6.LEAK_STATIC_TOKENS`** across all `5/5` emitted JSONs. **Transparent Entry 125 disclosure (zero self-waiver):** if the separate source-code scanner `eval_g06_s3x._FORB_SUBSTRS` (`34` tokens, `0/34` on `eval_g06_blind_v6.py`, `F010_PRE_BLIND_LOCK.md`, and this report) is raw-substring-matched against the emitted JSON payloads, `3/5` receipts (`pre_grade_seal`, `recount_receipt`, `retirement_receipt`) have `0/34` hits while `blind_v6_predictions.json` and `g06_blind_v6_results.json` hit `2` 4-char tokens (`forb_idx 0/1`, `sha8 8470cc33 / 7541aca4`; `1+1` in predictions, `18+18` in results) verified `100%` (`38/38`) exclusively inside the `2` inherited public `G02..G06` parametric Tier A excerpt IDs (`M1_05` and `M1_06`) that already appear verbatim in frozen `benchmarks/G06/tier_a_dev/manifest.json` (`d555a850...`) and frozen `F-009` `g05_blind_v5_results.json` (`9ef861e3...`). Masking strictly those `2` inherited public Tier A excerpt IDs yields `0/34` hits on `eval_g06_s3x._FORB_SUBSTRS` across all `5/5` emitted JSONs.

| Parametric Parent Arm (`4/4`) | `n_items_checked` | `n_calls` | `n_fit_frames` | `n_proxy_cache_hits` |
|---|---:|---:|---:|---:|
| `arm1_b1` | `113` | `0` | `0` | `0` |
| `arm2_b2_c1v2_d15` | `113` | `0` | `0` | `0` |
| `arm3_g3s2_f3_frame_d15` | `113` | `4,810` | `0` | `0` |
| `arm5_g04_s3b_b2_b1_d15` | `113` | `4,801` | `0` | `0` |

---

## 2. Sole Confirmatory Test & Decoupled `S / G / C_floor` Gates (`G06_CONTRACT.md §8.2`)

### 2.1 Strictly ONE Pre-Designated Confirmatory Test (`G06_CONTRACT.md §8.2`)

| Field | Value | Notes |
|---|---|---|
| Contrast & Metric | `H1_V74_MERGED` vs `arm5_g04_s3b_b2_b1_d15` (`B3`), `all_36 M50_snd` | Sole confirmatory test (`G06_CONTRACT.md §8.2`) |
| Stored Slice Means (`H1` vs `B3`) | **`0.4224`** vs `0.1880` (`round(H1 - B3, 4) = +0.2344`) | `m50_snd_mean_of_4dp`: `0.422353` vs `0.188042` (`±0.0001` rounding vs `md4`) |
| `mean_diff_4dp` (mean of `36` rounded diffs) | **`+0.2343`** (`W/T/L = 35/0/1`) | `35` wins, `0` ties, `1` loss (`g6b_20`, `-0.0239`) |
| One-Sided Paired-`t` (`H1: mu_d > 0`) | `n = 36`, `df = 35`, **`t = 9.3775`**, `zero_variance = False` | `scipy.stats.ttest_1samp(diff_conf, 0.0, alternative="greater")` |
| **One-Sided `p1_gt` (`alpha = 0.05`)** | **`2.2167e-11`** (`2.2166943943291137e-11`) | **`significant_alpha_005 = True`** (clears `alpha = 0.05` by `> 9` orders of magnitude) |
| Effect Size `Cohen d_z` | **`+1.5629`** | Asymptotic Hedges-Olkin `95%` CI **`[+1.0761, +2.0498]`**; exact noncentral-`t` (`df = 35`) `95%` CI **`[+1.0682, +2.0473]`** (vs `dev` `d_z = +2.275`) |
| Analytic `t` `95%` CI | **`[+0.1836, +0.2850]`** | Entire interval strictly `> +0.18` (`> 7x` the `+0.0250` `G1` floor) |
| Percentile Bootstrap `95%` CI | **`[+0.1868, +0.2829]`** | `B = 10,000, seed = 20260610` |
| Robust Location (`LOO med` / `10% trim`) | **`+0.2350`** / **`+0.2243`** | Paired-diff `LOO` range **`[+0.2231, +0.2417]`**; standalone `H1 m50_snd LOO` range `[0.4085, 0.4323]`; zero outlier fragility |
| Recall-Dominance Check (`G1`) | `TP50`: `905 -> 2,190` (**`+1,285`**); `micro_r`: **`+0.2173`** | `total_pred`: `3,957 -> 4,390` (`+433`); `micro_p`: `0.2287 -> 0.4989` |

*(All other statistical comparisons below — including exploratory exact sign test `35/0/1`, `p1 = 0.0` and exact Wilcoxon `W = 1.0`, `p1 = 0.0` — are strictly **unadjusted exploratory**.)*

### 2.2 `S1..S5` Hard Safety & Custody Invariants (`5/5 PASS`)

| Gate | Status | Exact Observed Values vs Locked Rule (`F010_PRE_BLIND_LOCK.md §5.2`) |
|---|---|---|
| `S1_custody_and_integrity` | **`PASS`** | `sha_pre_eq_post=True (90/90)`, `pre_grade_seal_match=True`, `items_ok=True (12/12)`, `controls_present_31=True`, `splits=blind_v6/blind_v6`, `seals_unopened_pre=True`, `topup_used_zero=True`, `all_proxy_cache_hits_zero=True`, `audit_blocked=0/0`, `recount_mm=0`, `nonfinite=0`, `zero_leak_hits=0` |
| `S2_scale_swap_silence_oracle_inv` | **`PASS`** | `H1` `R0_01==R0_02`: `events_identical=True`, `tracks_exact=True`, `ari=1.0`, `max_dt=0.0/0.0 (n=5)`; `L<->R` swap `40/40`: `max_note_diff=0.0`, `min_clust_ari=1.0` (plus `fullpool/raw` exact `0.0/1.0`); `digital_silence=0/8` (`44.1 & 48 kHz`); `float64` oracles `F3_SKIRT/F3_FRAME` `max_abs_diff=2.558e-14 < 1e-12`, `same_sign=True` |
| `S3_invariance_overlap_dur` | **`PASS`** | `f1_max_inv_delta=0.0`, `max_clust_note_drift=0.0` (`MERGED == FULLPOOL == RAW == S3XC2 == D15`); `H1` `same_pitch_overlaps=0`, `nonpos_dur=0`, `short_lt_40ms_non_eof=0`, `short_lt_40ms_events=0` |
| `S4_zero_collapse` | **`PASS`** | `oracle_k_h1_d15`: `0/41` (`>= 36`), `oracle_k_h1_s3xc2`: `0/41` (`>= 36`); `H1` Tier B `k_hat == 1` collapses **`0/36`** (`<= 2`, vs `B3 = 6/36`) |
| `S5_controls_traps_density` | **`PASS`** | Exact **`13/13`** atomic gating clauses passed (`14` companion flags emitted below) |

#### `S5` Atomic `13/13` Gating Clauses & `14` Non-Gating Companion Flags

| # | `S5` Gating Clause (`13/13`) | Status | `B3` (`arm5`) | `H1_V74_MERGED` | Locked Threshold / Note |
|---:|---|---|---:|---:|---|
| 1 | `dedicated_trap_ok` | **`PASS`** | `0/35` | `0/35` | `== 0` (`arm1_b1` was `1/35`) |
| 2 | `mixed_reverb_ok` | **`PASS`** | `0/51` (`0/58` raw) | `0/51` (`0/58` raw) | `<= 1`; `mixed_reverb_abs_zero = True` |
| 3 | `oct_controls_ok` | **`PASS`** | `0/0/0` | `0/0/0` | `M6_07`, `M6_08`, `M7_08` all `oct_halluc_ev == 0` |
| 4 | `m7_06_ok` | **`PASS`** | `sp=6, tp=6` | `sp=6, tp=6` | `same_pitch_ev >= 5` AND `m50_tp >= 5` (`6/6` exact) |
| 5 | `r0_06_multishift_clack_ok` | **`PASS`** | `max=1` | `max=1` | `<= 2` across `R0_06, M8_07, M8_08` |
| 6 | `r0_06_multishift_trem_ok` | **`PASS`** | `max=5` | `max=2` | `<= 6` (`R0_06=1, M8_07=1, M8_08=2` vs `B3` max `5`) |
| 7 | `m3_05_ok` | **`PASS`** | `k_hat=1` | `k_hat=1` | `<= max(1, B3) = 1` (linked stack `1`-track, `m50=1.0, off50=1.0`) |
| 8 | `m8_05_vibrato_no_chatter_ok` | **`PASS`** | `0/0, pr=3/4` | `0/0, pr=3/4` | `same<=1, cross<=1, n_pred<=6` (`m50=0.5714`, tied `B3`, `0/0` chatter) |
| 9 | `m8_06_m9_12_fm_bloom_ok` | **`PASS`** | `max=6` (`0.5000`/`0.3636`) | `max=0` (`0.8571`/`1.0000`) | `oct+12th <= 2 & <= B3`, `m50 >= 0.7000` (`bloom_pair_abs_zero = True`) |
| 10 | `m9_10_wet_bloom_ok` | **`PASS`** | `oct+12th=5` | `oct+12th=0` (`m50=1.0000`) | `<= 2` and `<= B3` (`m9_10_abs_zero = True`) |
| 11 | `m8_09_upper_oct_rec_ok` | **`PASS`** | `rec=1.0000, k=1` | `rec=1.0000, k=2` | Non-vacuous `upper_oct_rec >= 1.0` AND `k_hat == 2` (`off50: 0.5 -> 1.0`) |
| 12 | `m9_06_rolled_chord_ok` | **`PASS`** | `k=1, m50=0.9091` | `k=1, m50=1.0000` | Non-`B3`-coupled `k_hat == 1` AND `m50 >= 0.7000` |
| 13 | `density_ok` | **`PASS`** | `0.7517/0.6692 [0.282,1.327]` | `0.8111/0.7424 [0.252,1.649]` | `mac in [0.45,1.40], mic in [0.40,1.40], min>=0.232, max<=1.850` |

**`14` Non-Gating `companion_flags` (`12/14 True`, `2/14 False` matching disclosed `dev` behavior):**
- `True (12)`: `bloom_pair_abs_zero`, `h1_k1_collapse_zero`, `m1_08_abs_zero_fp` (`0` vs `B3 2`), `m7_06_exact_6_of_6`, `m8_09_k_hat_eq_2` (`2` vs `B3 1`), `m9_01_k_hat_eq_4` (`4` vs `B3 2`), `m9_02_k_hat_ge_3` (`3` vs `B3 2`), `m9_03_k_hat_eq_2` (`2` vs `B3 1`), `m9_06_k_hat_eq_1` (`1`), `m9_10_abs_zero` (`0` vs `B3 5`), `mixed_reverb_abs_zero` (`0/51`), `r0_06_multishift_trem_le_b3` (`2 <= 5`).
- `False (2, pre-disclosed in F010_PRE_BLIND_LOCK.md §1.2)`: `m7_10_fp_le_b3` (`M7_10` sparse percussion bleed: `fp = 3` vs `B3 0`, exact match to `dev fp = 3`) and `m9_05_2hand_k_hat_eq_1` (`M9_05` two-hand piano: `k_hat = 2` vs `1`, exact match to `dev k_hat = 2`, `m50 = 1.0000`). Additional disclosed companions: `M9_04` co-panned AM/FM `k_hat = 1/2` (tied with `B3`), `M9_11` sub-`A0` recall `0.0` (`0/2`, structural `88`-key `[21, 108]` grid on both `B3` and `H1`).

### 2.3 `G1..G6` Generalization Gates (`6/6 PASS`), `C1..C6` Continuity Floor (`6/6 PASS`) & Verdict Branch

| Gate | Status | Observed (`H1_V74_MERGED` vs Reference) | Locked Rule & Margin |
|---|---|---|---|
| `G1_confirmatory_all36_m50_snd` | **`PASS`** | `0.4224` vs `B3 0.1880` (`md4 = +0.2343`), `p1 = 2.2167e-11`, `TP50 +1,285`, `dmR = +0.2173` | `p1 < 0.05`, `md4 >= +0.0250` (`+0.2093` margin), `TP50 > 0`, `dmR >= +0.0100` (`+0.2073` margin) |
| `G2_faithful24_m50_snd` | **`PASS`** | `0.4696` vs `B3 0.1995` (`+0.2701`, `23/0/1`) | `>= +0.0250` (`+0.2451` margin) |
| `G3_off50_snd` | **`PASS`** | `0.2323` vs `B3 0.0511` (`+0.1812`, `4.55x`, `34/0/2`) | `>= +0.0200` (`+0.1612` margin) |
| `G4_fr100_snd` | **`PASS`** | `0.6148` vs `B3 0.3370` (`+0.2778`), `B2 0.3149`, `G03-S2 0.3164` | `>= B3 + 0.0100` (`+0.2678` margin), `>= B2`, `>= G03-S2` |
| `G5_track_f1_and_ari_snd` | **`PASS`** | `TF1 0.3586` vs `B3 0.1537` (`+0.2049`), `B2 0.1419`, `G03-S2 0.1440`; marginal `deg_ari_excl 0.5119 (n=36)` vs `B3 0.2487 (n=35)` (`+0.2632`) | `TF1 >= B3 + 0.0200` (`+0.1849` margin) & `>= B2, G03-S2`; `deg_ari_excl >= B3 + 0.0200` (`+0.2432` margin) |
| `G6_ta10_and_tier_floors` | **`PASS`** | `TA10 0.9243` vs `B3 0.7994` (`+0.1249`); `M5=0.7917`, `M6=0.9821` (`+0.1480`), `M7=0.9280` (`+0.0317`), `M8=0.9143` (`+0.1838`), `M9=0.9132` (`+0.1495`) | `TA10 >= B3 + 0.0200`, `M5 >= 0.5000`, `M6 >= B3 - 0.015`, `M7 >= B3 - 0.010`, `M8 >= B3 + 0.010`, `M9 >= B3 + 0.010` |

**`C_floor` vs `B1` (`arm1_b1`, `6/6 PASS`):** `C1` `M50_snd` `0.4224 >= 0.1608` (`+0.2616`); `C2` `faithful_24` `0.4696 >= 0.1580` (`+0.3116`); `C3` `Off50_snd` `0.2323 >= 0.0459` (`+0.1864`); `C4` `Fr100_snd` `0.6148 >= 0.2541` (`+0.3607`); `C5` `TrackF1_snd` `0.3586 >= 0.0722` (`+0.2864`); `C6` `TA10` `0.9243 >= 0.7214` (`+0.2029`). **`beat_archived = True`** (`0.4224 >= B2 0.1683` and `>= G03-S2 0.1711`).

**Four-Branch Verdict Resolution (`F010_PRE_BLIND_LOCK.md §5.5`):** **`PASS (promote B4)`** (Branch 2 MET: `all(S1..S5) == True`, `all(G1..G6) == True`, `all(C1..C6) == True`, `beat_archived == True`; provisional pending Entry 125).

---

## 3. All `17` Arms, `1`-Factor Causal Ablations & `G06 dev -> blind_v6` Shrinkage

### 3.1 Core `5` Arms & `6` Primary `H1_V74` Diagnostic Ablations (`all_36` Tier B + `77` TA)

| Arm ID | Role | `M50_snd` | `M50_raw` | `M50_oct` | `M100` | `faith_24` | `Off50` | `Off100` | `Fr100` | `TF1_60` | `dARI (n)` | `tARI (n)` | `ex_k (mk)` | `TP50 / pred` | `uR / uP` | `idsw / r60` | `TA10 (off50)` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `arm1_b1` | Continuity `B1` | `0.1608` | `0.1529` | `0.2333` | `0.1910` | `0.1580` | `0.0459` | `0.0609` | `0.2541` | `0.0722` | `0.1222` (`33`) | `0.1628` (`12`) | `0/36` (`19.28`) | `650/2,207` | `0.1099/0.2945` | `371/0.5416` | `0.7214` (`0.3941`) |
| `arm2_b2_c1v2_d15` | Gating `B2` | `0.1683` | `0.1615` | `0.2611` | `0.2149` | `0.1810` | `0.0467` | `0.0722` | `0.3149` | `0.1419` | `0.3044` (`35`) | `0.1173` (`12`) | `12/36` (`2.25`) | `771/3,685` | `0.1304/0.2092` | `156/0.1889` | `0.7938` (`0.4935`) |
| `arm3_g3s2_f3_frame_d15` | Gating `G03-S2` | `0.1711` | `0.1635` | `0.2599` | `0.2171` | `0.1839` | `0.0485` | `0.0692` | `0.3164` | `0.1440` | `0.2860` (`35`) | `0.1138` (`12`) | `11/36` (`2.19`) | `771/3,480` | `0.1304/0.2216` | `143/0.1746` | `0.7996` (`0.4923`) |
| `arm5_g04_s3b_b2_b1_d15` | **Incumbent `B3`** | `0.1880` | `0.1824` | `0.2843` | `0.2382` | `0.1995` | `0.0511` | `0.0755` | `0.3370` | `0.1537` | `0.2487` (`35`) | `0.0400` (`12`) | `11/36` (`2.14`) | `905/3,957` | `0.1531/0.2287` | `183/0.1910` | `0.7994` (`0.4873`) |
| `H1_V74_MERGED` | **Sole Contender** | `0.4224` | `0.4063` | `0.5162` | `0.4814` | `0.4696` | `0.2323` | `0.2844` | `0.6148` | `0.3586` | `0.5119` (`36`) | `0.3974` (`12`) | `8/36` (`4.14`) | `2,190/4,390` | `0.3704/0.4989` | `495/0.2185` | `0.9243` (`0.8602`) |
| `H1_V74_FULLPOOL_MERGED` | `[DIAG]` 1-factor `exp35` | `0.4224` | `0.4063` | `0.5162` | `0.4814` | `0.4696` | `0.2323` | `0.2844` | `0.6148` | `0.3446` | `0.4916` (`36`) | `0.3241` (`12`) | `12/36` (`3.67`) | `2,190/4,390` | `0.3704/0.4989` | `595/0.2627` | `0.9243` (`0.8602`) |
| `H1_V74_PASS1_MERGED` | `[DIAG]` Pass-1 only | `0.4273` | `0.4119` | `0.5160` | `0.4846` | `0.4667` | `0.2290` | `0.2762` | `0.6155` | `0.3518` | `0.5372` (`36`) | `0.3891` (`12`) | `7/36` (`4.19`) | `2,242/4,543` | `0.3792/0.4935` | `539/0.2332` | `0.9295` (`0.8581`) |
| `H1_V74_V31DEC_MERGED` | `[DIAG]` v3.1 decoder | `0.4190` | `0.4020` | `0.5108` | `0.4738` | `0.4651` | `0.2326` | `0.2809` | `0.6107` | `0.3514` | `0.5224` (`36`) | `0.4145` (`12`) | `7/36` (`4.03`) | `2,157/4,307` | `0.3648/0.5008` | `477/0.2145` | `0.9237` (`0.8596`) |
| `H1_V74_RAW` | `[DIAG]` unmerged `E105-R2` | `0.4224` | `0.4063` | `0.5162` | `0.4814` | `0.4696` | `0.2323` | `0.2844` | `0.6148` | `0.3501` | `0.5024` (`36`) | `0.3895` (`12`) | `1/36` (`5.36`) | `2,190/4,390` | `0.3704/0.4989` | `547/0.2415` | `0.9243` (`0.8602`) |
| `H1_V74_S3XC2` | `[DIAG]` `H1`+`S3X-C2` | `0.4224` | `0.4063` | `0.5162` | `0.4814` | `0.4696` | `0.2323` | `0.2844` | `0.6148` | `0.3345` | `0.3587` (`36`) | `0.1597` (`12`) | `21/36` (`2.47`) | `2,190/4,390` | `0.3704/0.4989` | `516/0.2278` | `0.9243` (`0.8602`) |
| `H1_V74_D15` | `[DIAG]` `H1`+`D15` | `0.4224` | `0.4063` | `0.5162` | `0.4814` | `0.4696` | `0.2323` | `0.2844` | `0.6148` | `0.3277` | `0.2856` (`36`) | `0.1210` (`12`) | `14/36` (`2.39`) | `2,190/4,390` | `0.3704/0.4989` | `564/0.2490` | `0.9243` (`0.8602`) |

### 3.2 Remaining `6` Floor / Invariance Diagnostic Mirrors (`*_k1`, `*_s3b`)

| Arm ID | `M50_snd` | `Off50` | `Fr100` | `TF1_60` | `ARI` | `dARI (n)` | `ex_k` | `mean_k_hat` | `TA10` | `n_slices` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `arm1_b1_k1` | `0.1608` | `0.0459` | `0.2541` | `0.1114` | `0.1111` | `0.0000` (`31`) | `0/36` | `1.00` | `0.7214` | `47` |
| `arm2_s3b` | `0.1683` | `0.0467` | `0.3149` | `0.0660` | `0.1288` | `0.1288` (`36`) | `0/36` | `21.64` | `0.7938` | `47` |
| `arm3_s3b` | `0.1711` | `0.0485` | `0.3164` | `0.0672` | `0.1391` | `0.1391` (`36`) | `0/36` | `20.53` | `0.7996` | `47` |
| `arm5_s3b` | `0.1880` | `0.0511` | `0.3370` | `0.0796` | `0.1570` | `0.1570` (`36`) | `0/36` | `21.64` | `0.7994` | `47` |
| `arm5_k1` | `0.1880` | `0.0511` | `0.3370` | `0.1299` | `0.0278` | `0.0000` (`35`) | `0/36` | `1.00` | `0.7994` | `47` |
| `H1_V74_MERGED_K1` | `0.4224` | `0.2323` | `0.6148` | `0.2797` | `0.0000` | `0.0000` (`36`) | `0/36` | `1.00` | `0.9243` | `47` |

*(Exact `f1_max_inv_delta = 0.0` and `max_clust_note_drift = 0.0` confirm zero note drift across every clustering/floor mirror.)*

### 3.3 `1`-Factor Blind Causal Ablations (`[DIAG-ONLY, NOT SELECTABLE]`)

1. **Direct-Sound `exp35` Pooling vs Uniform Full-Span Pooling (`H1_V74_MERGED` vs `H1_V74_FULLPOOL_MERGED`, `0.0` Note Drift):**
   - **`all_36` (`n = 36`):** `deg_ari_excl = 0.5119` vs `0.4916` (**`md4 = +0.0203`**, `W/T/L = 22/1/13`, `t = 0.6824`, `p1 = 0.249750`, `95% CI [-0.0401, +0.0808]`); `TrackF1_snd` **`0.3586` vs `0.3446` (`md4 = +0.0140`**, `23/1/12`, sign `p1 = 0.044766`, Wilcoxon `p1 = 0.041992`); `id_switches` dropped **`595 -> 495` (`idsw_per_tp60_snd 0.2627 -> 0.2185`, `-0.0442`)**.
   - **Hard Regimes (`tight_pan` & `4trk`):** On `tight_pan` (`n = 12`), `exp35` lifted `deg_ari_excl` `0.3241 -> 0.3974` (**`+0.0733`**, `9/0/3`, `t = 2.1258`, **`p1 = 0.028497`**, bootstrap `95% CI [+0.0140, +0.1421]`); on `4trk` (`n = 12`), `0.4076 -> 0.4766` (**`+0.0690`**); on `env_Sl_L` (`n = 12`), `0.5420 -> 0.5823` (`+0.0403`).
   - **Why `all_36` ARI shrank `4.5x` from `dev +0.0908` to `+0.0203`:** Sharp `exp35` embeddings under byte-frozen `DECODE_PARAMS_V6` pushed `mean_k_hat` from `3.67` (`FULLPOOL`, `exact_k = 12/36`) to `4.14` (`MERGED`, `exact_k = 8/36`), causing `2trk` oversplit losses (`2trk dARI: 0.5330 -> 0.4900`; worst `6` overall — `5/6` `+1` oversplits: `3` `2trk` [`g6b_05 -0.4739` (`4 vs 3`), `g6b_20 -0.2403` (`5 vs 4`), `g6b_01 -0.2245` (`4 vs 3`)], `2` `3trk` [`g6b_09 -0.4252` (`4 vs 3`), `g6b_07 -0.1689` (`4 vs 3`)], and `1` `4trk` [`g6b_33 -0.1581` (`6 vs 6`)]) that partially offset large wins on dense/tight-pan mixes (`g6b_31 +0.3906`, `g6b_30 +0.3285`, `g6b_15 +0.2416`, `g6b_17 +0.2213`, `g6b_12 +0.2186`, `g6b_27 +0.1970`).
2. **Learned `28`-D Neural Embeddings vs Frozen Parametric Clusterers (`0.0` Note Drift):**
   - On identical `H1_V74` notes across `all_36`, `H1_V74_MERGED` beat `H1_V74_S3XC2` (`0.5119` vs `0.3587`, **`md4 = +0.1532`**, `26/4/6`, `p1 = 0.001613`, `TrackF1 +0.0241`) and `H1_V74_D15` (`0.5119` vs `0.2856`, **`md4 = +0.2263`**, `30/1/5`, `p1 = 5e-6`, `TrackF1 +0.0309`). On `tight_pan` (`n = 12`), the separation widens dramatically: `0.3974` vs `S3XC2 0.1597` (**`+0.2377`**, `11/0/1`, `p1 = 0.002342`) and `D15 0.1210` (**`+0.2764`**, `11/0/1`, `p1 = 0.001560`). Trade-off: `S3X-C2` achieved much higher `exact_k` (`21/36`, `mean_k_hat = 2.47`, `1` `k=1` collapse on `g6b_16`) than `H1_V74_MERGED` (`8/36`, `4.14`, `0` collapses).
3. **Pass-2 vs Pass-1 (`H1_V74_MERGED` vs `[DIAG-ONLY] H1_V74_PASS1_MERGED`) & `v6` Slow-Body Decoder (`H1_V74_V31DEC_MERGED`):**
   - **Honest Blind Pass-2 Inversion:** Unlike `G06 dev` (`+0.0060 all_60`, `+0.0025 g06_18`), `[DIAG-ONLY] H1_V74_PASS1_MERGED` reached slightly higher `all_36 M50_snd` (`0.4273` vs `0.4224`, `H1 - Pass1 = -0.0049`, `14/0/22`, `p1 = 0.8501`; `TP50 2,242` vs `2,190`, `pred 4,543` vs `4,390`) and `deg_ari_excl` (`0.5372` vs `0.5119`), whereas headline `H1_V74_MERGED` beat `Pass1` on `faithful_24 M50_snd` (`0.4696` vs `0.4667`), `Off50` (`0.2323` vs `0.2290`), `Off100` (`0.2844` vs `0.2762`), `TrackF1` (`0.3586` vs `0.3518`), `idsw_per_tp60` (`0.2185` vs `0.2332`), `micro_p` (`49.89%` vs `49.35%`), and `same_pitch_gaps` (`1,324` vs `1,482`). Strictly zero arm substitution occurred (`D-E124-3`).
   - **`v6` Slow-Body Decoder Lift Held:** `H1_V74_MERGED - H1_V74_V31DEC_MERGED` remained positive on `M50_snd` (`+0.0033`, `20/1/15`, `+33 TP50`), `M100` (`+0.0076`), `Fr100` (`+0.0041`), and `TrackF1` (`+0.0072`).

### 3.4 `G06 dev` (`n = 18`) vs Unseen `G06 blind_v6` (`n = 36`) Shrinkage Audit

| Metric | `G06 dev` (`n=18`) `B3 -> H1` (`Delta`) | `G06 blind_v6` (`n=36`) `B3 -> H1` (`Delta`) | Retained Share / Generalization Pattern |
|---|---:|---:|---|
| `M50_snd` (`all`) | `0.2448 -> 0.5075` (`+0.2627`) | `0.1880 -> 0.4224` (`+0.2343 md4`) | `89.2%` of `dev` delta retained (both `B3 -0.0568` & `H1 -0.0851` shifted on harder blind pool) |
| `faithful_mixes M50` | `0.2979 -> 0.6047` (`+0.3068`, `n=10`) | `0.1995 -> 0.4696` (`+0.2701`, `n=24`) | `88.0%` retained (`23/0/1`, `d_z = 1.6562`) |
| `non_faithful M50` | `0.1784 -> 0.3861` (`+0.2077`, `n=8`) | `0.1651 -> 0.3279` (`+0.1628`, `n=12`) | `78.4%` retained |
| `env_C_S M50` | `0.3169 -> 0.6733` (`+0.3564`, `n=6`) | `0.3140 -> 0.6036` (`+0.2896`, `n=12`) | `81.3%` retained |
| `env_C_L M50` | `0.2653 -> 0.5221` (`+0.2568`, `n=6`) | `0.1424 -> 0.3485` (`+0.2061`, `n=12`) | `80.3%` retained (`B3` dropped `-0.1229`, `H1 -0.1736`) |
| `env_Sl_L M50` | `0.1521 -> 0.3270` (`+0.1749`, `n=6`) | `0.1077 -> 0.3150` (`+0.2073`, `n=12`) | **`118.5%` retained** (`H1` barely moved `0.3270 -> 0.3150`, `-0.0120`!) |
| `Off50_snd` (`all`) | `0.0560 -> 0.2585` (`+0.2025`) | `0.0511 -> 0.2323` (`+0.1812`) | `89.5%` retained (`34/0/2`, `4.55x` `B3`) |
| `Fr100_snd` (`all`) | `0.4036 -> 0.6381` (`+0.2345`) | `0.3370 -> 0.6148` (`+0.2778`) | **`118.5%` retained** (`35/0/1`, `d_z = 2.3175`) |
| `TrackF1_snd` (`all`) | `0.1960 -> 0.4456` (`+0.2495`) | `0.1537 -> 0.3586` (`+0.2049`) | `82.1%` retained (`34/0/2`, `2.33x` `B3`) |
| `deg_ari_excl` (`all`) | `0.3081 -> 0.6362` (`+0.3281`) | `0.2487 (n=35) -> 0.5119 (n=36)` (`+0.2632` marg / `+0.2704` paired) | `80.2%` marginal / `82.4%` paired retained |
| `tight_pan deg_ari_excl` | `0.0397 -> 0.5316` (`+0.4919`, `n=6`) | `0.0400 -> 0.3974` (`+0.3574`, `n=12`) | `72.7%` retained (`9.94x` `B3`, `11/0/1`) |
| `exp35 - FULLPOOL dARI` | `0.5455 -> 0.6362` (`+0.0908`) | `0.4916 -> 0.5119` (`+0.0203`, `tight_pan +0.0733`) | **`22.4%` retained** (`4.5x` shrinkage on `all_36`, strong on `tight_pan`/`4trk`) |
| `TA10` (`77` excerpts) | `0.7931 -> 0.9293` (`+0.1362`) | `0.7994 -> 0.9243` (`+0.1249`) | `91.7%` retained (`H1` shrank only `-0.0050`!) |
| `M5` (`n = 4`) | `1.0000 -> 0.7917` (`-0.2083`) | `0.9500 -> 0.7917` (`-0.1583`) | Exact `H1 = 0.7917` reproduction on unseen blind |
| `F3_SKIRT` oracle `snd_f1` | `0.4509` (`mr2 0.4356`) | `0.3887` (`mr2 0.3740`) | `-0.0622` harder blind pool (explaining `B3 -0.0568` & most of `H1 -0.0851`) |

*(Additional `all_36` companion scalars, `B3 -> H1_V74_MERGED`: `m50_snd_dbl 0.2004 -> 0.4382`, `m50_snd_clock 0.2045 -> 0.4191`, `m50_snd_p 0.2287 -> 0.4918`, `m50_snd_r 0.1696 -> 0.3973`, `m50_snd_med 0.1331 -> 0.4154`, `m150 0.2621 -> 0.5088`, `m200 0.2790 -> 0.5282`, `m250 0.2961 -> 0.5395`, `r50_faithful_trk 0.1745 -> 0.4079`, `total_tp60_snd 958 -> 2,265`, `oct_gap_50_sec_vs_snd 0.0963 -> 0.0938`, `cap_own_ora_snd_rom/mor 0.4837/0.4729 -> 1.0867/1.1092` [blind `H1` exceeds `100%` of parametric oracle!], `lag50 abs/sgn 14.350/5.375 -> 6.025/2.900 ms`, `lag100 abs/p10/p50/p90 20.100/-26.345/8.500/55.840 -> 7.575/-8.865/3.125/29.940 ms`, `off50_given_on 0.2292 -> 0.4562`, `off50_err abs/sgn 215.65/46.35 -> 141.18/47.05 ms`, `off50_agnostic_f1 0.1460 -> 0.3632` [`sgn 30.8 -> 8.2 ms`], `dur_strata_rec le100/100_250/250_600/gt600 0.2308/0.2508/0.1588/0.1187 -> 0.3846/0.4821/0.3806/0.3316`, `collision_rec +12/-12/0/none 0.1837/0.0647/0.0778/0.2290 -> 0.4178/0.2766/0.2454/0.4344`, `frac_dur_le_100ms 0.2412 -> 0.0440`, `med/p90/max_dur_ms 294.05/1156.665/8773.4 -> 647.275/1820.71/11645.4`, `same_pitch_gaps_le_200ms same/cross/total 433/107/540 -> 884/440/1324`, `n_sub_a0_shadow_hits = 0 -> 0`.)*

---

## 4. All `32` Paired Comparisons, All `47` Slices, `E88-G1` Pitch/Chord Diagnostics & `sounding_class`

### 4.1 All `32` Paired Comparisons (Strictly Exploratory Except `confirmatory_test` in §2.1)

*(Per Entry 124 `O3` / `D-E124-5`: `*_deg_ari_excl` paired comparisons filter mixes that are non-degenerate in BOTH compared arms, whereas marginal `tier_b_slices.*.deg_ari_excl` averages over each arm's own non-degenerate mixes. Specifically, `B3` has `1` degenerate `1x1` contingency table (`g6b_24`, `deg_ari_excl_n = 35`) while `H1_V74_MERGED` has `0` (`deg_ari_excl_n = 36`), so marginal `H1 - B3` is `0.5119 - 0.2487 = +0.2632` whereas paired `h1_vs_b3_deg_ari_excl` (`n = 35`, excluding `g6b_24`) is `md4 = +0.2704`.)*

| Key (`32/32`) | `n` | `md4` | `t` | `d_z` | `p1 (t)` | `p2 (t)` | Analytic `t` `95%` CI | Bootstrap `95%` CI | `W/T/L` (Sign `p1`) | Wilcoxon `W` (`p1`, method) | `LOO med` / `trim10` |
|---|---:|---:|---:|---:|---:|---:|---|---|---|---:|---:|
| `h1_vs_b1_m50_snd` | `36` | `+0.2615` | `9.6233` | `+1.6039` | `0.0` | `0.0` | `[+0.2064, +0.3167]` | `[+0.2094, +0.3146]` | `36/0/0` (`0.0`) | `0.0` (`0.0`, exact) | `+0.2622` / `+0.2528` |
| `h1_vs_b2_arch_1345_no_sfz_m50_snd` | `20` | `+0.2581` | `7.1243` | `+1.5930` | `0.0` | `1.0000e-06` | `[+0.1822, +0.3339]` | `[+0.1876, +0.3283]` | `19/0/1` (`2.0000e-05`) | `2.0` (`3.0000e-06`, exact) | `+0.2581` / `+0.2558` |
| `h1_vs_b2_m50_snd` | `36` | `+0.2540` | `9.7454` | `+1.6242` | `0.0` | `0.0` | `[+0.2011, +0.3070]` | `[+0.2043, +0.3048]` | `35/0/1` (`0.0`) | `2.0` (`0.0`, exact) | `+0.2542` / `+0.2457` |
| `h1_vs_b3_arch_1345_m50_snd` | `21` | `+0.2410` | `7.2385` | `+1.5796` | `0.0` | `1.0000e-06` | `[+0.1715, +0.3104]` | `[+0.1779, +0.3052]` | `20/0/1` (`1.0000e-05`) | `1.0` (`1.0000e-06`, exact) | `+0.2408` / `+0.2372` |
| `h1_vs_b3_arch_1345_no_sfz_m50_snd` | `20` | `+0.2357` | `6.8206` | `+1.5251` | `1.0000e-06` | `2.0000e-06` | `[+0.1634, +0.3080]` | `[+0.1689, +0.3037]` | `19/0/1` (`2.0000e-05`) | `1.0` (`2.0000e-06`, exact) | `+0.2354` / `+0.2304` |
| `h1_vs_b3_ari_snd` | `36` | `+0.2423` | `3.8804` | `+0.6467` | `0.000220` | `0.000441` | `[+0.1155, +0.3690]` | `[+0.1192, +0.3604]` | `28/2/6` (`9.8000e-05`) | `91.0` (`0.000105`, exact) | `+0.2423` / `+0.2570` |
| `h1_vs_b3_deg_ari_excl` | `35` | `+0.2704` | `4.7109` | `+0.7963` | `2.0000e-05` | `4.1000e-05` | `[+0.1537, +0.3870]` | `[+0.1592, +0.3794]` | `28/2/5` (`3.3000e-05`) | `61.0` (`1.2000e-05`, exact) | `+0.2712` / `+0.2736` |
| `h1_vs_b3_faithful_m50_snd` | `24` | `+0.2701` | `8.1136` | `+1.6562` | `0.0` | `0.0` | `[+0.2012, +0.3390]` | `[+0.2069, +0.3333]` | `23/0/1` (`1.0000e-06`) | `1.0` (`0.0`, exact) | `+0.2702` / `+0.2634` |
| `h1_vs_b3_fr100_snd` | `36` | `+0.2778` | `13.9051` | `+2.3175` | `0.0` | `0.0` | `[+0.2373, +0.3184]` | `[+0.2378, +0.3155]` | `35/0/1` (`0.0`) | `1.0` (`0.0`, approx) | `+0.2775` / `+0.2868` |
| `h1_vs_b3_m100_snd` | `36` | `+0.2431` | `10.6792` | `+1.7799` | `0.0` | `0.0` | `[+0.1969, +0.2893]` | `[+0.1997, +0.2878]` | `35/0/1` (`0.0`) | `1.0` (`0.0`, approx) | `+0.2433` / `+0.2356` |
| `h1_vs_b3_m250_snd` | `36` | `+0.2434` | `11.2623` | `+1.8770` | `0.0` | `0.0` | `[+0.1996, +0.2873]` | `[+0.2022, +0.2847]` | `35/0/1` (`0.0`) | `2.0` (`0.0`, exact) | `+0.2433` / `+0.2428` |
| `h1_vs_b3_m50_snd` | `36` | `+0.2343` | `9.3775` | `+1.5629` | `0.0` | `0.0` | `[+0.1836, +0.2850]` | `[+0.1868, +0.2829]` | `35/0/1` (`0.0`) | `1.0` (`0.0`, exact) | `+0.2350` / `+0.2243` |
| `h1_vs_b3_m50_snd_clock` | `36` | `+0.2146` | `9.8326` | `+1.6388` | `0.0` | `0.0` | `[+0.1703, +0.2589]` | `[+0.1733, +0.2563]` | `34/0/2` (`0.0`) | `3.0` (`0.0`, exact) | `+0.2147` / `+0.2103` |
| `h1_vs_b3_off100_snd` | `36` | `+0.2089` | `7.0084` | `+1.1681` | `0.0` | `0.0` | `[+0.1484, +0.2695]` | `[+0.1536, +0.2695]` | `36/0/0` (`0.0`) | `0.0` (`0.0`, exact) | `+0.2106` / `+0.1880` |
| `h1_vs_b3_off50_snd` | `36` | `+0.1812` | `6.1478` | `+1.0246` | `0.0` | `0.0` | `[+0.1214, +0.2410]` | `[+0.1272, +0.2396]` | `34/0/2` (`0.0`) | `3.0` (`0.0`, approx) | `+0.1830` / `+0.1595` |
| `h1_vs_b3_tf1_snd` | `36` | `+0.2048` | `8.6219` | `+1.4370` | `0.0` | `0.0` | `[+0.1566, +0.2531]` | `[+0.1604, +0.2522]` | `34/0/2` (`0.0`) | `3.0` (`0.0`, exact) | `+0.2059` / `+0.1977` |
| `h1_vs_b3_tight_pan_ari_snd` | `12` | `+0.3574` | `4.1089` | `+1.1861` | `0.000867` | `0.001733` | `[+0.1659, +0.5488]` | `[+0.2031, +0.5278]` | `11/0/1` (`0.003174`) | `1.0` (`0.000488`, exact) | `+0.3662` / `+0.3391` |
| `h1_vs_b3_tight_pan_deg_ari_excl` | `12` | `+0.3574` | `4.1089` | `+1.1861` | `0.000867` | `0.001733` | `[+0.1659, +0.5488]` | `[+0.2031, +0.5278]` | `11/0/1` (`0.003174`) | `1.0` (`0.000488`, exact) | `+0.3662` / `+0.3391` |
| `h1_vs_fullpool_ari_snd` | `36` | `+0.0203` | `0.6824` | `+0.1137` | `0.249750` | `0.499499` | `[-0.0401, +0.0808]` | `[-0.0403, +0.0764]` | `22/1/13` (`0.087733`) | `236.0` (`0.100590`, exact) | `+0.0196` / `+0.0303` |
| `h1_vs_fullpool_deg_ari_excl` | `36` | `+0.0203` | `0.6824` | `+0.1137` | `0.249750` | `0.499499` | `[-0.0401, +0.0808]` | `[-0.0403, +0.0764]` | `22/1/13` (`0.087733`) | `236.0` (`0.100590`, exact) | `+0.0196` / `+0.0303` |
| `h1_vs_fullpool_tf1_snd` | `36` | `+0.0140` | `1.6353` | `+0.2726` | `0.055475` | `0.110949` | `[-0.0034, +0.0313]` | `[-0.0028, +0.0312]` | `23/1/12` (`0.044766`) | `209.5` (`0.041992`, approx) | `+0.0141` / `+0.0132` |
| `h1_vs_fullpool_tight_pan_ari_snd` | `12` | `+0.0733` | `2.1258` | `+0.6137` | `0.028497` | `0.056994` | `[-0.0026, +0.1492]` | `[+0.0140, +0.1421]` | `9/0/3` (`0.072998`) | `18.0` (`0.054932`, exact) | `+0.0773` / `+0.0592` |
| `h1_vs_fullpool_tight_pan_deg_ari_excl` | `12` | `+0.0733` | `2.1258` | `+0.6137` | `0.028497` | `0.056994` | `[-0.0026, +0.1492]` | `[+0.0140, +0.1421]` | `9/0/3` (`0.072998`) | `18.0` (`0.054932`, exact) | `+0.0773` / `+0.0592` |
| `h1_vs_g3s2_m50_snd` | `36` | `+0.2513` | `9.7401` | `+1.6233` | `0.0` | `0.0` | `[+0.1989, +0.3036]` | `[+0.2022, +0.3013]` | `35/0/1` (`0.0`) | `1.0` (`0.0`, exact) | `+0.2517` / `+0.2430` |
| `h1_vs_h1_d15_ari_snd` | `36` | `+0.2263` | `5.1552` | `+0.8592` | `5.0000e-06` | `1.0000e-05` | `[+0.1372, +0.3154]` | `[+0.1449, +0.3134]` | `30/1/5` (`1.1000e-05`) | `56.0` (`2.0000e-06`, exact) | `+0.2276` / `+0.2110` |
| `h1_vs_h1_d15_deg_ari_excl` | `36` | `+0.2263` | `5.1552` | `+0.8592` | `5.0000e-06` | `1.0000e-05` | `[+0.1372, +0.3154]` | `[+0.1449, +0.3134]` | `30/1/5` (`1.1000e-05`) | `56.0` (`2.0000e-06`, exact) | `+0.2276` / `+0.2110` |
| `h1_vs_h1_d15_tight_pan_deg_ari_excl` | `12` | `+0.2764` | `3.7662` | `+1.0872` | `0.001560` | `0.003121` | `[+0.1149, +0.4379]` | `[+0.1543, +0.4248]` | `11/0/1` (`0.003174`) | `1.0` (`0.000488`, exact) | `+0.2818` / `+0.2441` |
| `h1_vs_h1_s3xc2_ari_snd` | `36` | `+0.1532` | `3.1626` | `+0.5271` | `0.001613` | `0.003225` | `[+0.0549, +0.2516]` | `[+0.0607, +0.2487]` | `26/4/6` (`0.000268`) | `104.0` (`0.001037`, exact) | `+0.1545` / `+0.1520` |
| `h1_vs_h1_s3xc2_deg_ari_excl` | `36` | `+0.1532` | `3.1626` | `+0.5271` | `0.001613` | `0.003225` | `[+0.0549, +0.2516]` | `[+0.0607, +0.2487]` | `26/4/6` (`0.000268`) | `104.0` (`0.001037`, exact) | `+0.1545` / `+0.1520` |
| `h1_vs_h1_s3xc2_tight_pan_deg_ari_excl` | `12` | `+0.2377` | `3.5336` | `+1.0201` | `0.002342` | `0.004685` | `[+0.0896, +0.3857]` | `[+0.1244, +0.3717]` | `11/0/1` (`0.003174`) | `1.0` (`0.000488`, exact) | `+0.2434` / `+0.2129` |
| `h1_vs_pass1_m50_snd` | `36` | `-0.0049` | `-1.0524` | `-0.1754` | `0.850079` | `0.299842` | `[-0.0144, +0.0046]` | `[-0.0137, +0.0042]` | `14/0/22` (`0.933751`) | `249.5` (`0.905219`, approx) | `-0.0047` / `-0.0068` |
| `h1_vs_v31dec_m50_snd` | `36` | `+0.0033` | `1.4401` | `+0.2400` | `0.079360` | `0.158721` | `[-0.0014, +0.0080]` | `[-0.0010, +0.0080]` | `20/1/15` (`0.249780`) | `223.0` (`0.065891`, approx) | `+0.0033` / `+0.0021` |

**Historical Incumbent Continuity Anchor (Unseen `G06 blind_v6`):** Incumbent `B3` independently beat all three prior frozen parametric systems on unseen `G06 blind_v6` — vs `B2`: `md4 = +0.0197` (`t = 5.3323, p1 = 2.9321e-06, d_z = 0.8887, 29/0/7`); vs `G03-S2`: `md4 = +0.0169` (`t = 5.7881, p1 = 7.3434e-07, d_z = 0.9647, 30/0/6`); vs `B1`: `md4 = +0.0272` (`t = 3.0451, p1 = 0.002199, d_z = 0.5075, 26/0/10`). `H1_V74_MERGED` then added `+0.2343` (`d_z = 1.5629`) on top of this validated incumbent.

### 4.2 All `47` Tier B Slices (`B3` vs `H1_V74_MERGED` vs `H1_V74_FULLPOOL_MERGED`, Reporting Marginal `deg_ari_excl_n`)

| Slice (`47/47`) | `n` | `M50` `B3 -> H1` (`Delta`) | `Off50` `B3 -> H1` (`Delta`) | `Fr100` `B3 -> H1` (`Delta`) | `TF1` `B3 -> H1` (`Delta`) | `dARI (n)` `B3 -> H1` `[FP]` | `ex_k` `B3 -> H1` (`mk`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `2trk` | `12` | `0.2533->0.5209` (`+0.2676`) | `0.0739->0.3701` (`+0.2962`) | `0.4121->0.6531` (`+0.2410`) | `0.2339->0.4766` (`+0.2427`) | `0.3852`(`11`)->`0.4900`(`12`) [`0.5330`] | `9/12->4/12` (`2.33->3.50`) |
| `3trk` | `12` | `0.1707->0.4061` (`+0.2354`) | `0.0492->0.1981` (`+0.1489`) | `0.3504->0.6496` (`+0.2992`) | `0.1311->0.3387` (`+0.2076`) | `0.1749`(`12`)->`0.5690`(`12`) [`0.5341`] | `1/12->1/12` (`1.83->4.42`) |
| `4trk` | `12` | `0.1401->0.3400` (`+0.1999`) | `0.0303->0.1288` (`+0.0985`) | `0.2484->0.5416` (`+0.2932`) | `0.0961->0.2603` (`+0.1642`) | `0.1974`(`12`)->`0.4766`(`12`) [`0.4076`] | `1/12->3/12` (`2.25->4.50`) |
| `all_36` | `36` | `0.1880->0.4224` (`+0.2344`) | `0.0511->0.2323` (`+0.1812`) | `0.3370->0.6148` (`+0.2778`) | `0.1537->0.3586` (`+0.2049`) | `0.2487`(`35`)->`0.5119`(`36`) [`0.4916`] | `11/36->8/36` (`2.14->4.14`) |
| `arch_1` | `6` | `0.3371->0.5975` (`+0.2604`) | `0.1068->0.4152` (`+0.3084`) | `0.4424->0.6113` (`+0.1689`) | `0.3354->0.5685` (`+0.2331`) | `0.5366`(`6`)->`0.6872`(`6`) [`0.7157`] | `6/6->2/6` (`2.00->3.50`) |
| `arch_1345` | `21` | `0.2113->0.4523` (`+0.2410`) | `0.0636->0.2516` (`+0.1880`) | `0.3657->0.6290` (`+0.2633`) | `0.1847->0.3922` (`+0.2075`) | `0.3054`(`21`)->`0.5634`(`21`) [`0.5579`] | `7/21->4/21` (`1.95->4.24`) |
| `arch_1345_no_sfz` | `20` | `0.2179->0.4536` (`+0.2357`) | `0.0662->0.2617` (`+0.1955`) | `0.3682->0.6384` (`+0.2702`) | `0.1911->0.3897` (`+0.1986`) | `0.3111`(`20`)->`0.5415`(`20`) [`0.5391`] | `7/20->3/20` (`1.95->4.30`) |
| `arch_2` | `6` | `0.1696->0.4443` (`+0.2747`) | `0.0409->0.3250` (`+0.2841`) | `0.3818->0.6948` (`+0.3130`) | `0.1324->0.3847` (`+0.2523`) | `0.2035`(`5`)->`0.2929`(`6`) [`0.3503`] | `3/6->2/6` (`2.67->3.50`) |
| `arch_26` | `9` | `0.1544->0.3829` (`+0.2285`) | `0.0388->0.2500` (`+0.2112`) | `0.3311->0.6175` (`+0.2864`) | `0.1205->0.3376` (`+0.2171`) | `0.2325`(`8`)->`0.4355`(`9`) [`0.3950`] | `4/9->3/9` (`2.89->3.78`) |
| `arch_3` | `6` | `0.2083->0.4718` (`+0.2635`) | `0.0569->0.2544` (`+0.1975`) | `0.3960->0.6844` (`+0.2884`) | `0.1706->0.4408` (`+0.2702`) | `0.3418`(`6`)->`0.7896`(`6`) [`0.8243`] | `1/6->1/6` (`2.17->4.00`) |
| `arch_4` | `6` | `0.1332->0.3404` (`+0.2072`) | `0.0416->0.1418` (`+0.1002`) | `0.3048->0.6149` (`+0.3101`) | `0.0917->0.2366` (`+0.1449`) | `0.0080`(`6`)->`0.3485`(`6`) [`0.2439`] | `0/6->0/6` (`1.50->4.83`) |
| `arch_5` | `3` | `0.1221->0.3465` (`+0.2244`) | `0.0344->0.1386` (`+0.1042`) | `0.2733->0.5814` (`+0.3081`) | `0.0976->0.2539` (`+0.1563`) | `0.3649`(`3`)->`0.2932`(`3`) [`0.3375`] | `0/3->1/3` (`2.33->5.00`) |
| `arch_6` | `3` | `0.1240->0.2601` (`+0.1361`) | `0.0347->0.1001` (`+0.0654`) | `0.2299->0.4630` (`+0.2331`) | `0.0967->0.2435` (`+0.1468`) | `0.2809`(`3`)->`0.7206`(`3`) [`0.4843`] | `1/3->1/3` (`3.33->4.33`) |
| `arch_7` | `6` | `0.1571->0.3768` (`+0.2197`) | `0.0261->0.1382` (`+0.1121`) | `0.2452->0.5609` (`+0.3157`) | `0.0951->0.2720` (`+0.1769`) | `0.0720`(`6`)->`0.4462`(`6`) [`0.4042`] | `0/6->1/6` (`1.67->4.33`) |
| `atk_C_rel_L` | `12` | `0.1424->0.3485` (`+0.2061`) | `0.0274->0.1122` (`+0.0848`) | `0.2942->0.5124` (`+0.2182`) | `0.1097->0.2785` (`+0.1688`) | `0.1225`(`12`)->`0.3875`(`12`) [`0.3961`] | `3/12->4/12` (`2.08->4.00`) |
| `atk_C_rel_S` | `12` | `0.3140->0.6036` (`+0.2896`) | `0.1046->0.4079` (`+0.3033`) | `0.4178->0.6894` (`+0.2716`) | `0.2494->0.5136` (`+0.2642`) | `0.3513`(`12`)->`0.5658`(`12`) [`0.5365`] | `5/12->2/12` (`2.42->4.08`) |
| `atk_Sl_rel_L` | `12` | `0.1077->0.3150` (`+0.2073`) | `0.0214->0.1769` (`+0.1555`) | `0.2988->0.6425` (`+0.3437`) | `0.1020->0.2836` (`+0.1816`) | `0.2746`(`11`)->`0.5823`(`12`) [`0.5420`] | `3/12->2/12` (`1.92->4.33`) |
| `atk_Sl_rel_S` | `0` | — *(empty by factorial design: `0` slow-atk short-rel mixes)* | — | — | — | — | — |
| `crisp_atk_F` | `12` | `0.1077->0.3150` (`+0.2073`) | `0.0214->0.1769` (`+0.1555`) | `0.2988->0.6425` (`+0.3437`) | `0.1020->0.2836` (`+0.1816`) | `0.2746`(`11`)->`0.5823`(`12`) [`0.5420`] | `3/12->2/12` (`1.92->4.33`) |
| `crisp_atk_T` | `24` | `0.2282->0.4760` (`+0.2478`) | `0.0660->0.2600` (`+0.1940`) | `0.3560->0.6009` (`+0.2449`) | `0.1796->0.3960` (`+0.2164`) | `0.2369`(`24`)->`0.4767`(`24`) [`0.4663`] | `8/24->6/24` (`2.25->4.04`) |
| `crisp_rel80_F` | `28` | `0.1332->0.3390` (`+0.2058`) | `0.0269->0.1464` (`+0.1195`) | `0.2941->0.5746` (`+0.2805`) | `0.1053->0.2748` (`+0.1695`) | `0.1686`(`27`)->`0.4370`(`28`) [`0.4226`] | `6/28->6/28` (`1.96->4.21`) |
| `crisp_rel80_T` | `8` | `0.3800->0.7141` (`+0.3341`) | `0.1358->0.5331` (`+0.3973`) | `0.4868->0.7553` (`+0.2685`) | `0.3232->0.6517` (`+0.3285`) | `0.5192`(`8`)->`0.7738`(`8`) [`0.7328`] | `5/8->2/8` (`2.75->3.88`) |
| `env_C_L` | `12` | `0.1424->0.3485` (`+0.2061`) | `0.0274->0.1122` (`+0.0848`) | `0.2942->0.5124` (`+0.2182`) | `0.1097->0.2785` (`+0.1688`) | `0.1225`(`12`)->`0.3875`(`12`) [`0.3961`] | `3/12->4/12` (`2.08->4.00`) |
| `env_C_S` | `12` | `0.3140->0.6036` (`+0.2896`) | `0.1046->0.4079` (`+0.3033`) | `0.4178->0.6894` (`+0.2716`) | `0.2494->0.5136` (`+0.2642`) | `0.3513`(`12`)->`0.5658`(`12`) [`0.5365`] | `5/12->2/12` (`2.42->4.08`) |
| `env_Sl_L` | `12` | `0.1077->0.3150` (`+0.2073`) | `0.0214->0.1769` (`+0.1555`) | `0.2988->0.6425` (`+0.3437`) | `0.1020->0.2836` (`+0.1816`) | `0.2746`(`11`)->`0.5823`(`12`) [`0.5420`] | `3/12->2/12` (`1.92->4.33`) |
| `faithful_mixes` | `24` | `0.1995->0.4696` (`+0.2701`) | `0.0576->0.2745` (`+0.2169`) | `0.3649->0.6643` (`+0.2994`) | `0.1723->0.4061` (`+0.2338`) | `0.3063`(`23`)->`0.4823`(`24`) [`0.4883`] | `10/24->7/24` (`2.25->4.08`) |
| `ioi_fast_le150` | `34` | `0.1858->0.4242` (`+0.2384`) | `0.0523->0.2325` (`+0.1802`) | `0.3353->0.6229` (`+0.2876`) | `0.1493->0.3542` (`+0.2049`) | `0.2490`(`33`)->`0.5126`(`34`) [`0.4840`] | `9/34->7/34` (`2.15->4.18`) |
| `ioi_med_150_350` | `1` | `0.3218->0.2979` (`-0.0239`) | `0.0460->0.1277` (`+0.0817`) | `0.2919->0.2412` (`-0.0507`) | `0.2989->0.2872` (`-0.0117`) | `0.0000`(`1`)->`0.0000`(`1`) [`0.2403`] | `1/1->0/1` (`2.00->5.00`) |
| `ioi_slow_gt350` | `1` | `0.1316->0.4845` (`+0.3529`) | `0.0175->0.3299` (`+0.3124`) | `0.4379->0.7133` (`+0.2754`) | `0.1579->0.5773` (`+0.4194`) | `0.4878`(`1`)->`1.0000`(`1`) [`1.0000`] | `1/1->1/1` (`2.00->2.00`) |
| `n_sfz_gt0` | `1` | `0.0795->0.4255` (`+0.3460`) | `0.0114->0.0511` (`+0.0397`) | `0.3153->0.4405` (`+0.1252`) | `0.0568->0.4426` (`+0.3858`) | `0.1923`(`1`)->`1.0000`(`1`) [`0.9338`] | `0/1->1/1` (`2.00->3.00`) |
| `nat_x_short_F` | `12` | `0.1040->0.2878` (`+0.1838`) | `0.0191->0.1195` (`+0.1004`) | `0.3046->0.6179` (`+0.3133`) | `0.0861->0.2408` (`+0.1547`) | `0.1844`(`12`)->`0.4674`(`12`) [`0.4633`] | `3/12->4/12` (`2.00->4.17`) |
| `nat_x_short_T` | `6` | `0.3212->0.5967` (`+0.2755`) | `0.0971->0.3828` (`+0.2857`) | `0.4086->0.6434` (`+0.2348`) | `0.2476->0.5015` (`+0.2539`) | `0.3564`(`6`)->`0.5412`(`6`) [`0.5821`] | `1/6->0/6` (`2.17->4.17`) |
| `native_s0` | `18` | `0.1764->0.3908` (`+0.2144`) | `0.0451->0.2073` (`+0.1622`) | `0.3393->0.6264` (`+0.2871`) | `0.1399->0.3277` (`+0.1878`) | `0.2417`(`18`)->`0.4920`(`18`) [`0.5029`] | `4/18->4/18` (`2.06->4.17`) |
| `non_faithful` | `12` | `0.1651->0.3279` (`+0.1628`) | `0.0383->0.1479` (`+0.1096`) | `0.2811->0.5156` (`+0.2345`) | `0.1165->0.2634` (`+0.1469`) | `0.1383`(`12`)->`0.5711`(`12`) [`0.4981`] | `1/12->1/12` (`1.92->4.25`) |
| `short_med_rel_F` | `24` | `0.1251->0.3317` (`+0.2066`) | `0.0244->0.1445` (`+0.1201`) | `0.2965->0.5774` (`+0.2809`) | `0.1058->0.2810` (`+0.1752`) | `0.1952`(`23`)->`0.4849`(`24`) [`0.4691`] | `6/24->6/24` (`2.00->4.17`) |
| `short_med_rel_T` | `12` | `0.3140->0.6036` (`+0.2896`) | `0.1046->0.4079` (`+0.3033`) | `0.4178->0.6894` (`+0.2716`) | `0.2494->0.5136` (`+0.2642`) | `0.3513`(`12`)->`0.5658`(`12`) [`0.5365`] | `5/12->2/12` (`2.42->4.08`) |
| `tight_pan` | `12` | `0.1451->0.3586` (`+0.2135`) | `0.0338->0.1400` (`+0.1062`) | `0.2750->0.5879` (`+0.3129`) | `0.0934->0.2543` (`+0.1609`) | `0.0400`(`12`)->`0.3974`(`12`) [`0.3241`] | `0/12->1/12` (`1.58->4.58`) |
| `tight_pan_3trk` | `6` | `0.1332->0.3404` (`+0.2072`) | `0.0416->0.1418` (`+0.1002`) | `0.3048->0.6149` (`+0.3101`) | `0.0917->0.2366` (`+0.1449`) | `0.0080`(`6`)->`0.3485`(`6`) [`0.2439`] | `0/6->0/6` (`1.50->4.83`) |
| `tight_pan_4trk` | `6` | `0.1571->0.3768` (`+0.2197`) | `0.0261->0.1382` (`+0.1121`) | `0.2452->0.5609` (`+0.3157`) | `0.0951->0.2720` (`+0.1769`) | `0.0720`(`6`)->`0.4462`(`6`) [`0.4042`] | `0/6->1/6` (`1.67->4.33`) |
| `tight_pan_nat` | `6` | `0.1058->0.2911` (`+0.1853`) | `0.0165->0.0994` (`+0.0829`) | `0.2678->0.5739` (`+0.3061`) | `0.0634->0.1945` (`+0.1311`) | `-0.0062`(`6`)->`0.3576`(`6`) [`0.2819`] | `0/6->1/6` (`1.33->4.33`) |
| `tight_pan_vs` | `6` | `0.1845->0.4261` (`+0.2416`) | `0.0511->0.1806` (`+0.1295`) | `0.2821->0.6019` (`+0.3198`) | `0.1235->0.3141` (`+0.1906`) | `0.0862`(`6`)->`0.4371`(`6`) [`0.3662`] | `0/6->0/6` (`1.83->4.83`) |
| `varispeed_s_ne0` | `18` | `0.1997->0.4539` (`+0.2542`) | `0.0572->0.2574` (`+0.2002`) | `0.3346->0.6032` (`+0.2686`) | `0.1675->0.3894` (`+0.2219`) | `0.2561`(`17`)->`0.5317`(`18`) [`0.4802`] | `7/18->4/18` (`2.22->4.11`) |
| `vs_neg` | `9` | `0.1902->0.3948` (`+0.2046`) | `0.0398->0.1801` (`+0.1403`) | `0.3502->0.5910` (`+0.2408`) | `0.1549->0.3082` (`+0.1533`) | `0.1812`(`9`)->`0.3130`(`9`) [`0.2840`] | `3/9->1/9` (`2.44->4.67`) |
| `vs_pos` | `9` | `0.2092->0.5130` (`+0.3038`) | `0.0745->0.3347` (`+0.2602`) | `0.3190->0.6153` (`+0.2963`) | `0.1801->0.4707` (`+0.2906`) | `0.3404`(`8`)->`0.7504`(`9`) [`0.6764`] | `4/9->3/9` (`2.00->3.56`) |
| `vs_x_short_F` | `12` | `0.1461->0.3756` (`+0.2295`) | `0.0297->0.1695` (`+0.1398`) | `0.2884->0.5370` (`+0.2486`) | `0.1256->0.3212` (`+0.1956`) | `0.2070`(`11`)->`0.5024`(`12`) [`0.4748`] | `3/12->2/12` (`2.00->4.17`) |
| `vs_x_short_T` | `6` | `0.3068->0.6105` (`+0.3037`) | `0.1122->0.4330` (`+0.3208`) | `0.4270->0.7354` (`+0.3084`) | `0.2513->0.5258` (`+0.2745`) | `0.3462`(`6`)->`0.5904`(`6`) [`0.4909`] | `4/6->2/6` (`2.67->4.00`) |
| `wide_pan` | `24` | `0.2095->0.4542` (`+0.2447`) | `0.0598->0.2785` (`+0.2187`) | `0.3679->0.6282` (`+0.2603`) | `0.1839->0.4107` (`+0.2268`) | `0.3576`(`23`)->`0.5691`(`24`) [`0.5753`] | `11/24->7/24` (`2.42->3.92`) |

**Key Slice Observations (Honest Non-Averaged Breakdown):**
1. **Every Non-Empty Factorial Stratum Swept (`45/46` non-empty slices won on `M50_snd`):** The sole negative slice is `n = 1` `ioi_med_150_350` (`g6b_20`, `0.3218 -> 0.2979`, `-0.0239`). `H1_V74_MERGED` beat `B3` by `+0.1361` to `+0.3529` across every single `n >= 2` slice (`2trk +0.2676`, `3trk +0.2354`, `4trk +0.1999`, `env_C_S +0.2896`, `env_C_L +0.2061`, `env_Sl_L +0.2073`, `faithful +0.2701`, `non_faithful +0.1628`, `tight_pan +0.2135`, `wide_pan +0.2447`, `crisp_rel80_T 0.3800 -> 0.7141 [+0.3341]`, and sole SFZ mix `g6b_26` `0.0795 -> 0.4255 [+0.3460, ARI 1.0000, exact_k 3/3]`).
2. **Envelope Hierarchy Preserved with Tighter `C_L` vs `Sl_L` Gap:** `env_C_S (0.6036) > env_C_L (0.3485) > env_Sl_L (0.3150)` (`C_S - Sl_L = +0.2886`), while `C_L - Sl_L` narrowed from `dev +0.1951` to `+0.0335` because `env_C_L` mixes on `blind_v6` were particularly dense/long-release (`off50_err_signed_med_ms = +99.82 ms`, `off50_snd = 0.1122` vs `env_C_S 0.4079` [`-0.38 ms`] and `env_Sl_L 0.1769` [`+61.95 ms`]).
3. **`native_s0` vs `varispeed_s_ne0` Inversion (`n = 18` each):** Mirroring `F-009`, `varispeed_s_ne0` outperformed `native_s0` on BOTH `M50_snd` (`0.4539` vs `0.3908`, `-0.0631`) and `deg_ari_excl` (`0.5317` vs `0.4920`, `-0.0397`), driven by `vs_pos` (`n = 9`: `M50 = 0.5130`, `dARI = 0.7504`) vs `vs_neg` (`n = 9`: `M50 = 0.3948`, `dARI = 0.3130`), whereas the parametric oracles slightly favored `native_s0` (`F3_SKIRT 0.3986` vs `0.3788`).

### 4.3 Post-Seal `E88-G1` Pitch Confusion & Chord-Frame Diagnostics (`11` Slices, `B3` vs `H1_V74_MERGED`)

| Slice (`11/11`) | `n_gt_88` | `exact_snd` `B3 -> H1` | `pm12` `B3 -> H1` | `pm24` `B3 -> H1` | `pm7_19` `B3 -> H1` | `other_pc` `B3 -> H1` | `fn` `B3 -> H1` | `oct_f1` `B3 -> H1` | `oct_f1_cc` `B3 -> H1` (`Delta`) | `ex_chord` `B3 -> H1` | `ex_chord_pc` `B3 -> H1` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `all_36` | `5,913` | `0.1531->0.3704` | `0.0567->0.0700` | `0.0255->0.0216` | `0.0409->0.0301` | `0.2674->0.1563` | `0.4565->0.3516` | `0.6858->0.8660` | `0.2722->0.3789` (`+0.1067`) | `0.0085->0.0659` | `0.0734->0.3529` |
| `faithful_mixes` | `3,697` | `0.1677->0.4147` | `0.0471->0.0333` | `0.0219->0.0111` | `0.0392->0.0287` | `0.2524->0.1409` | `0.4717->0.3714` | `0.6800->0.8746` | `0.2340->0.3346` (`+0.1006`) | `0.0100->0.0951` | `0.0756->0.3956` |
| `non_faithful` | `2,216` | `0.1286->0.2965` | `0.0727->0.1313` | `0.0316->0.0393` | `0.0438->0.0325` | `0.2924->0.1819` | `0.4310->0.3186` | `0.6979->0.8484` | `0.3443->0.4388` (`+0.0945`) | `0.0054->0.0060` | `0.0688->0.2653` |
| `env_C_S` | `1,972` | `0.2505->0.5319` | `0.0563->0.0756` | `0.0264->0.0330` | `0.0431->0.0243` | `0.2221->0.1065` | `0.4016->0.2287` | `0.7210->0.9037` | `0.2580->0.4329` (`+0.1749`) | `0.0219->0.1448` | `0.0925->0.4522` |
| `env_C_L` | `2,008` | `0.1106->0.3033` | `0.0483->0.0568` | `0.0209->0.0154` | `0.0378->0.0359` | `0.2615->0.1633` | `0.5209->0.4253` | `0.6463->0.8051` | `0.2365->0.3085` (`+0.0720`) | `0.0005->0.0069` | `0.0476->0.2025` |
| `env_Sl_L` | `1,933` | `0.0978->0.2752` | `0.0657->0.0781` | `0.0295->0.0166` | `0.0419->0.0300` | `0.3197->0.1997` | `0.4454->0.4004` | `0.6896->0.8853` | `0.3213->0.4257` (`+0.1044`) | `0.0032->0.0468` | `0.0802->0.4054` |
| `2trk` | `1,248` | `0.2708->0.5417` | `0.0601->0.0449` | `0.0264->0.0136` | `0.0337->0.0232` | `0.1763->0.0737` | `0.4327->0.3029` | `0.7056->0.8442` | `0.2651->0.2573` (`-0.0078`) | `0.0231->0.1223` | `0.1260->0.4038` |
| `3trk` | `1,999` | `0.1401->0.3807` | `0.0595->0.0795` | `0.0230->0.0290` | `0.0485->0.0295` | `0.2661->0.1566` | `0.4627->0.3247` | `0.7127->0.8860` | `0.3065->0.4232` (`+0.1167`) | `0.0027->0.0765` | `0.0653->0.3962` |
| `4trk` | `2,666` | `0.1077->0.2824` | `0.0529->0.0746` | `0.0270->0.0199` | `0.0386->0.0338` | `0.3110->0.1947` | `0.4629->0.3946` | `0.6429->0.8638` | `0.2486->0.4266` (`+0.1780`) | `0.0000->0.0000` | `0.0295->0.2600` |
| `tight_pan` | `2,662` | `0.1104->0.3047` | `0.0488->0.0793` | `0.0229->0.0319` | `0.0417->0.0342` | `0.2742->0.1972` | `0.5019->0.3527` | `0.6908->0.8724` | `0.3178->0.4269` (`+0.1091`) | `0.0016->0.0430` | `0.0546->0.3247` |
| `wide_pan` | `3,251` | `0.1879->0.4242` | `0.0631->0.0624` | `0.0277->0.0132` | `0.0403->0.0268` | `0.2618->0.1227` | `0.4193->0.3507` | `0.6831->0.8624` | `0.2457->0.3507` (`+0.1050`) | `0.0120->0.0774` | `0.0827->0.3671` |

*(Exact integer sum invariant verified across all `11/11` slices: `all_36 H1` `2190 + 414 + 128 + 178 + 924 + 2079 = 5,913`. Notice why `oct_f1_chance_corr` rose by `+0.1067` (`0.2722 -> 0.3789`) despite raw `oct_f1_21_108` surging `+0.1802` (`0.6858 -> 0.8660`): higher predicted polyphony raised the `12`-class random-shuffle baseline `0.5683 -> 0.7843` (`+0.2160`), shrinking `1 - baseline`! Meanwhile, exact octave-aware `[21, 108]` frame F1 `snd_f1_21_108` jumped `0.3422 -> 0.6494` (`+0.3072`), `exact_chord_frame_rate` jumped `7.75x` (`0.0085 -> 0.0659`, reaching `0.1448` on `env_C_S` and `0.1223` on `2trk`, still `0.0000` on `4trk`), and `pm12` errors concentrate heavily in `non_faithful` [`13.13%` vs `3.33%` in `faithful_mixes`].)*

### 4.4 `sounding_class` Recall Decomposition (`5,913` Primary GT Notes)

| `sounding_class` | `n` GT | `B3` TP (`rec`) | `H1_V74_MERGED` TP (`rec`) | `Delta rec` | `H1` Exact CP `95%` CI |
|---|---:|---:|---:|---:|---|
| `faithful_0` | `4,744` | `790` (`0.1665`) | `1,910` (`0.4026`) | `+0.2361` | `[0.3886, 0.4167]` |
| `octave_doubled_0_m12` | `643` | `72` (`0.1120`) | `130` (`0.2022`) | `+0.0902` | `[0.1718, 0.2353]` |
| `octave_doubled_0_p12` | `58` | `2` (`0.0345`) | `8` (`0.1379`) | `+0.1034` | `[0.0615, 0.2538]` |
| `transposed_m12` | `261` | `34` (`0.1303`) | `76` (`0.2912`) | `+0.1609` | `[0.2368, 0.3504]` |
| `transposed_p12` | `207` | `7` (`0.0338`) | `66` (`0.3188`) | `+0.2850` | `[0.2560, 0.3870]` |

---

## 5. Per-Mix Tier B Table (`36` Mixes), Counterexamples, Tier A (`77`) & `4` Open-Loop Oracles

### 5.1 Complete `36`-Mix Tier B Ledger (`B3` vs `H1_V74_MERGED` vs `FULLPOOL` & `F3_SKIRT` Oracle)

| Mix | `k/a/f/n/env/tp` | `GT` | `M50` `B3->H1` (`Delta`) | `Off50` `B3->H1` | `Fr100` `B3->H1` | `TF1` `B3->H1` | `ARI` `B3->H1` `[FP]` | `k_hat` `B3->H1` | `TP/pr` `B3->H1` | `F3_SKIRT` (`ex`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `g6b_01` | `2/1/1/1/C_S/0` | `131` | `0.5939->0.9064` (`+0.3125`) | `0.2445->0.8390` | `0.6160->0.8535` | `0.5939->0.8315` | `1.0000`->`0.7755` [`1.0000`] | `2->4` | `68/98->121/136` | `0.7023` (`0.2397`) |
| `g6b_02` | `2/1/0/1/C_L/0` | `139` | `0.0956->0.1609` (`+0.0653`) | `0.0147->0.0115` | `0.1787->0.2300` | `0.0809->0.1379` | `0.2498`->`0.7370` [`0.6493`] | `2->4` | `13/133->14/35` | `0.2253` (`0.0000`) |
| `g6b_03` | `2/1/1/1/Sl_L/0` | `98` | `0.1316->0.4845` (`+0.3529`) | `0.0175->0.3299` | `0.4379->0.7133` | `0.1579->0.5773` | `0.4878`->`1.0000` [`1.0000`] | `2->2` | `15/130->47/96` | `0.4195` (`0.0000`) |
| `g6b_04` | `2/2/0/1/C_S/0` | `104` | `0.5471->0.6873` (`+0.1402`) | `0.1345->0.4942` | `0.6101->0.6676` | `0.4036->0.6332` | `0.5194`->`0.8048` [`0.7418`] | `4->4` | `61/119->89/155` | `0.7051` (`0.0392`) |
| `g6b_05` | `2/2/1/1/C_L/0` | `80` | `0.0523->0.2586` (`+0.2063`) | `0.0131->0.0862` | `0.3766->0.7047` | `0.0261->0.1724` | `0.0000`->`0.1255` [`0.5994`] | `2->4` | `4/73->15/36` | `0.4515` (`0.0000`) |
| `g6b_06` | `2/2/1/1/Sl_L/0` | `80` | `0.0714->0.1299` (`+0.0585`) | `0.0000->0.0390` | `0.1729->0.5716` | `0.0595->0.0909` | `0.3478`->`0.0116` [`-0.0784`] | `3->5` | `6/88->10/74` | `0.1960` (`0.0000`) |
| `g6b_07` | `3/3/1/1/C_S/0` | `122` | `0.4167->0.8571` (`+0.4404`) | `0.1250->0.4874` | `0.5792->0.8396` | `0.2917->0.7479` | `0.4273`->`0.8002` [`0.9691`] | `2->4` | `50/118->102/116` | `0.6262` (`0.0000`) |
| `g6b_08` | `3/3/1/1/C_L/0` | `166` | `0.3106->0.6765` (`+0.3659`) | `0.0833->0.4000` | `0.3882->0.6591` | `0.2879->0.6235` | `0.6906`->`0.7892` [`0.6543`] | `2->5` | `41/98->115/174` | `0.4020` (`0.0075`) |
| `g6b_09` | `3/3/1/1/Sl_L/0` | `162` | `0.0065->0.0729` (`+0.0664`) | `0.0065->0.0162` | `0.2749->0.6854` | `0.0131->0.0729` | `0.0000`->`0.2396` [`0.6648`] | `2->4` | `1/144->9/85` | `0.3511` (`0.0000`) |
| `g6b_10` | `3/4/0/1/C_S/1` | `171` | `0.0672->0.1275` (`+0.0603`) | `0.0149->0.0406` | `0.1548->0.3084` | `0.0224->0.0870` | `0.0000`->`0.2311` [`0.2021`] | `1->6` | `9/97->22/174` | `0.1919` (`0.0000`) |
| `g6b_11` | `3/4/1/1/C_L/1` | `246` | `0.1442->0.4371` (`+0.2929`) | `0.0251->0.2096` | `0.5374->0.8120` | `0.0752->0.2395` | `0.0327`->`0.2468` [`0.1879`] | `2->4` | `23/73->73/88` | `0.5957` (`0.0000`) |
| `g6b_12` | `3/4/0/1/Sl_L/1` | `160` | `0.0562->0.2151` (`+0.1589`) | `0.0080->0.0876` | `0.3640->0.7487` | `0.0402->0.1912` | `0.0000`->`0.6215` [`0.4029`] | `1->5` | `7/89->27/91` | `0.3799` (`0.0000`) |
| `g6b_13` | `4/5/1/1/C_S/0` | `270` | `0.1828->0.5864` (`+0.4036`) | `0.0574->0.3682` | `0.3263->0.6606` | `0.1201->0.4909` | `0.1914`->`0.6504` [`0.5540`] | `3->5` | `35/113->129/170` | `0.3747` (`0.0000`) |
| `g6b_14` | `4/5/0/1/C_L/0` | `263` | `0.0686->0.3125` (`+0.2439`) | `0.0158->0.0208` | `0.2903->0.6108` | `0.0528->0.1771` | `0.1209`->`0.0513` [`0.1226`] | `2->4` | `13/116->60/121` | `0.3723` (`0.0000`) |
| `g6b_15` | `4/6/1/1/Sl_L/0` | `194` | `0.0635->0.1544` (`+0.0909`) | `0.0000->0.0421` | `0.2491->0.6350` | `0.0508->0.1754` | `0.3538`->`0.7255` [`0.4839`] | `3->4` | `10/121->22/91` | `0.3426` (`0.0000`) |
| `g6b_16` | `4/7/0/1/C_S/1` | `226` | `0.1194->0.4156` (`+0.2962`) | `0.0060->0.0675` | `0.1652->0.5306` | `0.0537->0.2182` | `0.0000`->`-0.0148` [`0.0257`] | `1->2` | `20/109->80/159` | `0.2280` (`0.0000`) |
| `g6b_17` | `4/7/1/1/C_L/1` | `179` | `0.1131->0.3172` (`+0.2041`) | `0.0060->0.0207` | `0.1170->0.4325` | `0.0655->0.2345` | `-0.0701`->`0.3157` [`0.0944`] | `2->4` | `19/157->46/111` | `0.1860` (`0.0000`) |
| `g6b_18` | `4/7/0/1/Sl_L/1` | `241` | `0.1345->0.2340` (`+0.0995`) | `0.0392->0.1702` | `0.2686->0.6113` | `0.1232->0.1968` | `0.0000`->`0.7454` [`0.7786`] | `1->5` | `24/116->44/135` | `0.4239` (`0.0000`) |
| `g6b_19` | `2/1/1/0/C_S/0` | `135` | `0.6029->0.8722` (`+0.2693`) | `0.2721->0.7444` | `0.6134->0.8265` | `0.5882->0.8722` | `0.9033`->`1.0000` [`0.8798`] | `2->2` | `82/137->116/131` | `0.6429` (`0.1395`) |
| `g6b_20` | `2/1/1/0/C_L/0` | `98` | `0.3218->0.2979` (`-0.0239`) | `0.0460->0.1277` | `0.2919->0.2412` | `0.2989->0.2872` | `0.0000`->`0.0000` [`0.2403`] | `2->5` | `28/76->28/90` | `0.3213` (`0.0000`) |
| `g6b_21` | `2/1/1/0/Sl_L/0` | `143` | `0.2769->0.8633` (`+0.5864`) | `0.0462->0.4388` | `0.5165->0.8035` | `0.2923->0.7050` | `0.5790`->`0.6104` [`0.5251`] | `2->4` | `36/117->120/135` | `0.5873` (`0.0455`) |
| `g6b_22` | `2/2/1/0/C_S/0` | `80` | `0.2113->0.8378` (`+0.6265`) | `0.0845->0.7568` | `0.5054->0.8969` | `0.1831->0.7568` | `0.1501`->`0.5559` [`0.4921`] | `2->2` | `15/62->62/68` | `0.4733` (`0.0000`) |
| `g6b_23` | `2/2/1/0/C_L/0` | `80` | `0.1053->0.3036` (`+0.1983`) | `0.0132->0.1250` | `0.4051->0.5836` | `0.0921->0.3036` | `0.0000`->`0.0000` [`0.0088`] | `3->2` | `8/72->17/32` | `0.3890` (`0.0000`) |
| `g6b_24` | `2/2/1/0/Sl_L/0` | `80` | `0.0299->0.4485` (`+0.4186`) | `0.0000->0.4485` | `0.2205->0.7444` | `0.0299->0.3515` | `1.0000` [1x1]->`0.2598` [`0.3379`] | `2->4` | `2/54->37/85` | `0.2129` (`0.0000`) |
| `g6b_25` | `3/3/1/0/C_S/0` | `102` | `0.3363->0.5500` (`+0.2137`) | `0.1150->0.4083` | `0.3441->0.7491` | `0.2920->0.5167` | `0.7408`->`0.9366` [`0.9489`] | `3->4` | `38/124->66/138` | `0.3743` (`0.0000`) |
| `g6b_26`* | `3/3/1/0/C_L/0` | `100` | `0.0795->0.4255` (`+0.3460`) | `0.0114->0.0511` | `0.3153->0.4405` | `0.0568->0.4426` | `0.1923`->`1.0000` [`0.9338`] | `2->3` | `7/76->50/135` | `0.3329` (`0.0000`) |
| `g6b_27` | `3/3/0/0/Sl_L/0` | `97` | `0.1000->0.2490` (`+0.1490`) | `0.0000->0.1634` | `0.4744->0.7329` | `0.0818->0.2412` | `0.0000`->`0.9717` [`0.7747`] | `2->4` | `11/123->32/160` | `0.5351` (`0.0119`) |
| `g6b_28` | `3/4/1/0/C_S/1` | `233` | `0.2151->0.4537` (`+0.2386`) | `0.0814->0.2555` | `0.4754->0.8408` | `0.1744->0.2643` | `0.0284`->`0.0714` [`0.0402`] | `2->5` | `37/111->103/221` | `0.5072` (`0.0249`) |
| `g6b_29` | `3/4/1/0/C_L/1` | `244` | `0.1024->0.2961` (`+0.1937`) | `0.0216->0.0503` | `0.1617->0.5452` | `0.0647->0.1341` | `-0.0133`->`0.0077` [`0.0461`] | `2->5` | `19/127->53/114` | `0.2836` (`0.0000`) |
| `g6b_30` | `3/4/0/0/Sl_L/1` | `196` | `0.2139->0.5129` (`+0.2990`) | `0.0983->0.2071` | `0.1352->0.4341` | `0.1734->0.5035` | `0.0000`->`0.9127` [`0.5842`] | `1->4` | `37/150->109/229` | `0.1940` (`0.0000`) |
| `g6b_31` | `4/6/1/0/C_S/0` | `194` | `0.1488->0.4153` (`+0.2665`) | `0.0536->0.1661` | `0.3003->0.5486` | `0.1131->0.3642` | `0.2216`->`0.6671` [`0.2765`] | `4->6` | `25/142->65/119` | `0.3290` (`0.0000`) |
| `g6b_32` | `4/6/0/0/C_L/0` | `133` | `0.1597->0.2105` (`+0.0508`) | `0.0504->0.0921` | `0.1403->0.2055` | `0.1261->0.1908` | `0.2672`->`0.7692` [`0.6926`] | `3->3` | `19/105->32/171` | `0.1905` (`0.0000`) |
| `g6b_33` | `4/5/1/0/Sl_L/0` | `200` | `0.1150->0.1405` (`+0.0255`) | `0.0300->0.0268` | `0.2032->0.4729` | `0.1200->0.0936` | `0.7824`->`0.1778` [`0.3359`] | `2->6` | `23/200->21/99` | `0.2876` (`0.0000`) |
| `g6b_34` | `4/7/0/0/C_S/1` | `204` | `0.3263->0.5341` (`+0.2078`) | `0.0665->0.2670` | `0.3237->0.5506` | `0.1571->0.3807` | `0.0328`->`0.3113` [`0.3082`] | `3->5` | `54/127->94/148` | `0.3673` (`0.0000`) |
| `g6b_35` | `4/7/1/0/C_L/1` | `280` | `0.1560->0.4851` (`+0.3291`) | `0.0279->0.1510` | `0.3283->0.6836` | `0.0891->0.3982` | `0.0000`->`0.6079` [`0.5237`] | `1->5` | `28/79->106/157` | `0.4654` (`0.0000`) |
| `g6b_36` | `4/7/0/0/Sl_L/1` | `282` | `0.0932->0.2748` (`+0.1816`) | `0.0110->0.1527` | `0.2683->0.5569` | `0.0822->0.2036` | `0.4694`->`0.7119` [`0.6947`] | `2->5` | `17/83->54/111` | `0.3252` (`0.0000`) |

*(Flags: `k=k_gt, a=archetype, f=is_faithful_mix, n=is_native_s0, env=envelope, tp=is_tight_pan`; `*` marks `g6b_26` containing the sole `n_sfz_tracks = 1` track; `[1x1]` marks `B3`'s sole degenerate `1x1` ARI mix `g6b_24`. `H1` `k_hat - k_gt` histogram: `{-2: 1, -1: 1, 0: 8, +1: 11, +2: 12, +3: 3}`, `0` `k=1` collapses; `B3` `k_hat - k_gt`: `{-3: 3, -2: 7, -1: 12, 0: 11, +1: 2, +2: 1}`, `6` `k=1` collapses on `g6b_10/12/16/18/30/35`.)*

### 5.2 Named Tier B Counterexamples & Largest Gains (`tb_outliers_cand_vs_b3`)

- **Sole `M50_snd` Loss (`1/36`):** **`g6b_20`** (`2trk, A1, faithful, varispeed, env_C_L, wide_pan, 98 GT`, sole `ioi_med_150_350` mix): `M50_snd = 0.2979` vs `B3 0.3218` (`-0.0239`; identical `TP50 = 28` on `90` vs `76` preds; `Fr100 0.2412` vs `0.2919`; `TrackF1 0.2872` vs `0.2989`; `ARI = 0.0000` vs `0.0000` with `k_hat = 5/2`, while `FULLPOOL` reached `ARI = 0.2403` and `H1` still beat `B3` on `Off50 0.1277` vs `0.0460`).
- **Secondary-Axis Losses (`Off50` / `TrackF1` / Low-Recall Tails):** `g6b_02` (global `dens_min = 0.252` mix from `S5` clause `#13` [`35/139`, `+0.020` above the `0.232` `density_ok` floor — tightest margin of all `13` `S5` clauses]: `M50 +0.0653 [0.0956->0.1609]`, `ARI 0.2498->0.7370`, yet `Off50 0.0147->0.0115 [-0.0032]`, severe under-recall); `g6b_33` (`4trk, Sl_L`, `M50 +0.0255 [0.1150->0.1405]`, yet `Off50 0.0300->0.0268`, `TF1 0.1200->0.0936`, `ARI 0.7824->0.1778`, `k_hat 6/4`); `g6b_09` (`3trk, Sl_L`, `M50 0.0065->0.0729`, `9/162` TPs); `g6b_06` (`2trk, Sl_L`, `M50 0.0714->0.1299`, `ARI 0.0116`); `g6b_10` (`3trk, tight_pan, non_faithful`, `M50 0.0672->0.1275`, `k_hat 6/3`); `g6b_16` (`4trk, tight_pan`, `M50 +0.2962`, yet `ARI -0.0148`, `k_hat 2/4`).
- **Top `6` Gains (`M50_snd`):** `g6b_22` (`+0.6265`: `0.2113 -> 0.8378`, `Off50 0.0845 -> 0.7568`, `exact_k 2/2`), `g6b_21` (`+0.5864`: `0.2769 -> 0.8633`, `Sl_L`!), `g6b_07` (`+0.4404`: `0.4167 -> 0.8571`), `g6b_24` (`+0.4186`: `0.0299 -> 0.4485`, `Off50 0.0 -> 0.4485`), `g6b_13` (`+0.4036`: `0.1828 -> 0.5864`, `4trk`!), `g6b_08` (`+0.3659`: `0.3106 -> 0.6765`); highest absolute `M50_snd`: **`g6b_01` (`0.9064`, `Off50 = 0.8390`, `121/131` TPs)** and **`g6b_19` (`0.8722`, `ARI = 1.0000`, `TF1 = 0.8722`, `exact_k 2/2`)**.

### 5.3 Tier A Summary (`11` Tiers, `77` Excerpts) & All Key Control Excerpts

| Tier | `n` | `B3` `M50` (`Off50`) | `H1_V74_MERGED` `M50` (`Off50`) | `Delta M50` | `Delta Off50` | `B3 -> H1` `TrackF1` |
|---|---:|---:|---:|---:|---:|---:|
| `M1` | `8` | `0.6197` (`0.3367`) | `0.9922` (`0.9766`) | `+0.3725` | `+0.6399` | `0.4812 -> 0.8210` |
| `M2` | `6` | `0.8873` (`0.6317`) | `0.9293` (`0.8434`) | `+0.0420` | `+0.2117` | `0.7841 -> 0.8460` |
| `M3` | `6` | `0.9030` (`0.6411`) | `1.0000` (`0.9280`) | `+0.0970` | `+0.2869` | `0.8264 -> 0.9583` |
| `M4` | `4` | `0.6190` (`0.3454`) | `0.8750` (`0.8750`) | `+0.2560` | `+0.5296` | `0.5423 -> 0.8472` |
| `M4_DIAG` | `2` | `0.5416` (`0.4166`) | `0.5666` (`0.4834`) | `+0.0250` | `+0.0668` | `0.4166 -> 0.4834` |
| `M5` | `4` | `0.9500` (`0.3500`) | `0.7917` (`0.6250`) | `-0.1583` | `+0.2750` | `0.9500 -> 0.7917` |
| `M6` | `8` | `0.8341` (`0.7575`) | `0.9821` (`0.9464`) | `+0.1480` | `+0.1889` | `0.6582 -> 0.8762` |
| `M7` | `12` | `0.8963` (`0.6037`) | `0.9280` (`0.8990`) | `+0.0317` | `+0.2953` | `0.7521 -> 0.8990` |
| `M8` | `9` | `0.7305` (`0.2993`) | `0.9143` (`0.7772`) | `+0.1838` | `+0.4779` | `0.6124 -> 0.9143` |
| `M9` | `12` | `0.7637` (`0.4739`) | `0.9132` (`0.8980`) | `+0.1495` | `+0.4241` | `0.5303 -> 0.8173` |
| `R0` | `6` | `0.7905` (`0.4333`) | `0.9167` (`0.8333`) | `+0.1262` | `+0.4000` | `0.7905 -> 0.9167` |

- **Tier A Win/Tie/Loss (`77` excerpts, `H1_V74_MERGED` vs `B3`):** `M50`: **`44/26/7`** (`57.14%` wins, `9.09%` losses); `Off50`: **`57/12/8`** (`74.03%` wins, `10.39%` losses). **All `7` Tier A `M50` regressions (`H1 < B3`, zero hidden):**
  1. `M5_02_trap_slapback_pingpong_375ms`: `1.0000 -> 0.5000` (`-0.5000`, `3/1` pred/GT — pre-disclosed slapback echo).
  2. `M5_01_trap_slapback_mono_180ms`: `1.0000 -> 0.6667` (`-0.3333`, `2/1` pred/GT — pre-disclosed slapback echo).
  3. `R0_05_trap_fifth_tube_imd`: `0.8000 -> 0.5000` (`-0.3000`, `2/2` pred/GT, `1` TP + `1` FP — tube IMD trap).
  4. `M7_10_ctrl_perc_bleed_sparse`: `1.0000 -> 0.7273` (`-0.2727`, `7/4`, `3` FPs [`2` oct + `1` same-pitch] — pre-disclosed).
  5. `M9_09_quiet_bass_under_chord`: `1.0000 -> 0.8571` (`-0.1429`, `9/12`, `quiet_bass_rec = 0/3` vs `B3 3/3` — quiet bass masking).
  6. `M2_02_chord_revoicing_handover`: `1.0000 -> 0.9091` (`-0.0909`).
  7. `M9_11_sub_a0_bass`: `0.3077 -> 0.2222` (`-0.0855`, `sub_a0_rec = 0/2` on both arms, `in_range_tp 1/2` vs `B3 2/2`).
- **Top Tier A Gains (`M50`):** `M4_02_param_acoustic_guitar_strum` (`0.3636 -> 1.0000`, `+0.6364`), `M9_12_ctrl_m8_06_shift_p1` (`0.3636 -> 1.0000`, `0` bloom vs `6`), `M9_10_ctrl_wet_fm_bloom_no_oct` (`0.4000 -> 1.0000`, `0` bloom vs `5`), `M1_01_3trk_binaural_m6dB` (`0.4444 -> 1.0000`), `M6_01_oct_double_m6dB` (`0.5000 -> 1.0000`), `M9_02_ctrl_4trk_tightpan` (`0.5000 -> 1.0000`, `k_hat 2 -> 3`), `M1_06` (`0.5714 -> 1.0000`), `R0_01`/`R0_02` (`0.5714 -> 1.0000`, `k_hat 2 -> 3`), `M1_08_ctrl_2trk_mod_bed_only` (`0.6000 -> 1.0000`, `0` FP vs `2`), `M1_05` (`0.6154 -> 1.0000`). *(Full inherited `G02..G06` `M1_05`/`M1_06` IDs recorded in `g06_blind_v6_results.json`.)*

| Key Control / `M5` / `M8` / `M9` / `R0` Excerpt | `B3` `m50 / off50 / k_hat` (`pr/gt`) | `H1` `m50 / off50 / k_hat` (`pr/gt`) | Key Diagnostics (`B3 -> H1`) |
|---|---:|---:|---|
| `M1_08_ctrl_2trk_mod_bed_only` | `0.6000 / 0.4000 / 1` (`5/5`) | `1.0000 / 1.0000 / 2` (`5/5`) | fp `2 -> 0`, `k_hat 1 -> 2` |
| `M3_02_ctrl_center_pan_timbre` | `0.8235 / 0.7059 / 2` (`9/8`) | `1.0000 / 1.0000 / 1` (`8/8`) | `m50 0.8235->1.0`, `k_hat 2->1` (center pan merged) |
| `M3_05_ctrl_linked_stack_1trk` | `1.0000 / 0.1667 / 1` (`6/6`) | `1.0000 / 1.0000 / 1` (`6/6`) | — |
| `M5_01_trap_slapback_mono_180ms` | `1.0000 / 0.0000 / 1` (`1/1`) | `0.6667 / 0.0000 / 1` (`2/1`) | — |
| `M5_02_trap_slapback_pingpong_375ms` | `1.0000 / 0.0000 / 1` (`1/1`) | `0.5000 / 0.5000 / 2` (`3/1`) | — |
| `M5_03_restrike_260ms_ffff` | `0.8000 / 0.4000 / 1` (`2/3`) | `1.0000 / 1.0000 / 1` (`3/3`) | — |
| `M5_04_restrike_500ms_ffmf` | `1.0000 / 1.0000 / 1` (`3/3`) | `1.0000 / 1.0000 / 1` (`3/3`) | — |
| `M6_07_ctrl_bright_single_no_oct` | `1.0000 / 1.0000 / 1` (`2/2`) | `1.0000 / 1.0000 / 1` (`2/2`) | oct_halluc `0 -> 0` |
| `M6_08_ctrl_solo_then_chord_no_oct` | `1.0000 / 1.0000 / 1` (`5/5`) | `1.0000 / 1.0000 / 1` (`5/5`) | oct_halluc `0 -> 0` |
| `M7_06_ctrl_staccato_restrike_no_merge` | `1.0000 / 0.3333 / 1` (`6/6`) | `1.0000 / 1.0000 / 1` (`6/6`) | same_pitch `6->6`, `tp 6->6`, `off50 0.3333->1.0` |
| `M7_08_ctrl_single_pluck_no_oct_async` | `0.8571 / 0.8571 / 1` (`3/4`) | `1.0000 / 1.0000 / 1` (`4/4`) | oct_halluc `0 -> 0` |
| `M7_10_ctrl_perc_bleed_sparse` | `1.0000 / 0.5000 / 1` (`4/4`) | `0.7273 / 0.7273 / 4` (`7/4`) | fp `0 -> 3` (`2` oct, `1` same-pitch; pre-disclosed) |
| `M8_01_slow_atk_2trk_60ms` | `0.8235 / 0.1176 / 2` (`9/8`) | `1.0000 / 1.0000 / 2` (`8/8`) | — |
| `M8_02_slow_atk_2trk_120ms_plate` | `0.7500 / 0.1250 / 2` (`8/8`) | `1.0000 / 1.0000 / 2` (`8/8`) | — |
| `M8_03_long_rel_onset_in_tail_400ms` | `0.7500 / 0.0000 / 3` (`14/10`) | `1.0000 / 0.5000 / 2` (`10/10`) | — |
| `M8_04_long_rel_tightpan_3trk` | `0.8800 / 0.0800 / 2` (`13/12`) | `1.0000 / 0.6667 / 3` (`12/12`) | — |
| `M8_05_ctrl_vibrato_no_chatter_cross` | `0.5714 / 0.5714 / 2` (`3/4`) | `0.5714 / 0.5714 / 2` (`3/4`) | chatter gaps `0/0 -> 0/0` |
| `M8_06_ctrl_dry_fm_harm_bloom_no_oct` | `0.5000 / 0.0000 / 2` (`9/3`) | `0.8571 / 0.8571 / 1` (`4/3`) | oct+12th `3+3=6 -> 0+0=0`, `other_wp=1` |
| `M8_07_ctrl_r0_06_multishift_p1` | `0.8000 / 0.8000 / 1` (`3/2`) | `1.0000 / 1.0000 / 1` (`2/2`) | clack `1->1`, trem `2->1` |
| `M8_08_ctrl_r0_06_multishift_m2` | `0.5000 / 0.5000 / 1` (`6/2`) | `0.8000 / 0.4000 / 1` (`3/2`) | clack `1->1`, trem `5->2` |
| `M8_09_ctrl_2trk_simul_oct_double` | `1.0000 / 0.5000 / 1` (`8/8`) | `1.0000 / 1.0000 / 2` (`8/8`) | upper_oct_rec `1.0->1.0`, `k_hat 1->2`, `off50 0.5->1.0` |
| `M9_01_ctrl_clean_4trk_wide` | `0.8750 / 0.5625 / 2` (`16/16`) | `0.9697 / 0.9697 / 4` (`17/16`) | `k_hat 2 -> 4` (gt `4`) |
| `M9_02_ctrl_4trk_tightpan` | `0.5000 / 0.1250 / 2` (`16/16`) | `1.0000 / 1.0000 / 3` (`16/16`) | `k_hat 2 -> 3` (gt `4`) |
| `M9_03_ctrl_homorhythmic_noncoll_5th` | `1.0000 / 0.6250 / 1` (`8/8`) | `1.0000 / 1.0000 / 2` (`8/8`) | `k_hat 1 -> 2` (gt `2`) |
| `M9_04_ctrl_copan_amfm_indep_2trk` | `1.0000 / 0.8750 / 1` (`8/8`) | `1.0000 / 1.0000 / 1` (`8/8`) | `k_hat 1->1` (co-panned AM/FM merged on both) |
| `M9_05_ctrl_2hand_piano_1trk` | `0.9000 / 0.3000 / 1` (`10/10`) | `1.0000 / 1.0000 / 2` (`10/10`) | `k_hat 1->2` (2-hand register split, pre-disclosed) |
| `M9_06_ctrl_rolled_chord_1trk` | `0.9091 / 0.8182 / 1` (`11/11`) | `1.0000 / 1.0000 / 1` (`11/11`) | `k_hat 1->1`, `m50 0.9091->1.0`, `off50 0.8182->1.0` |
| `M9_07_async_duo_2trk` | `1.0000 / 0.5000 / 1` (`8/8`) | `1.0000 / 1.0000 / 2` (`8/8`) | `k_hat 1 -> 2` (gt `2`) |
| `M9_08_unison_crossing_2trk` | `0.9091 / 0.7273 / 1` (`5/6`) | `0.9091 / 0.7273 / 2` (`5/6`) | `k_hat 1 -> 2` (gt `2`) |
| `M9_09_quiet_bass_under_chord` | `1.0000 / 1.0000 / 1` (`12/12`) | `0.8571 / 0.8571 / 1` (`9/12`) | quiet_bass_rec `3/3 -> 0/3` |
| `M9_10_ctrl_wet_fm_bloom_no_oct` | `0.4000 / 0.0000 / 1` (`7/3`) | `1.0000 / 1.0000 / 1` (`3/3`) | oct+12th `3+2=5 -> 0+0=0`, `tp 2->3` |
| `M9_11_sub_a0_bass` | `0.3077 / 0.1538 / 1` (`9/4`) | `0.2222 / 0.2222 / 1` (`5/4`) | sub_a0_rec `0/2 -> 0/2`, `in_range 2/2 -> 1/2` |
| `M9_12_ctrl_m8_06_shift_p1` | `0.3636 / 0.0000 / 1` (`8/3`) | `1.0000 / 1.0000 / 1` (`3/3`) | oct+12th `3+3=6 -> 0+0=0`, `tp 2->3` |
| `R0_01_scale_05x_3trk_plate` | `0.5714 / 0.0000 / 2` (`2/5`) | `1.0000 / 1.0000 / 3` (`5/5`) | — |
| `R0_02_scale_20x_3trk_plate` | `0.5714 / 0.0000 / 2` (`2/5`) | `1.0000 / 1.0000 / 3` (`5/5`) | — |
| `R0_03_trap_plate_rest` | `1.0000 / 0.5000 / 1` (`2/2`) | `1.0000 / 1.0000 / 1` (`2/2`) | — |
| `R0_04_trap_hall_rest` | `1.0000 / 0.5000 / 1` (`2/2`) | `1.0000 / 1.0000 / 1` (`2/2`) | — |
| `R0_05_trap_fifth_tube_imd` | `0.8000 / 0.8000 / 2` (`3/2`) | `0.5000 / 0.5000 / 1` (`2/2`) | — |
| `R0_06_trap_clack_and_tremolo` | `0.8000 / 0.8000 / 1` (`3/2`) | `1.0000 / 0.5000 / 1` (`2/2`) | clack `1->1`, trem `2->1` |

### 5.4 All `4` Open-Loop `float64` Parametric Oracles (`+ min_run >= 2`)

| Oracle | `all_36 snd` (`raw / oct / dbl`) | `mr2 all_36` | `faithful` (`mr2`) | `nat / vs` | `C_S / C_L / Sl_L` | `2trk / 3trk / 4trk` | `AUROC / PR-AUC` | `0`-Exact Mixes | `R0 max|d|` | `oct_ctrl` (`M6_07/08/M7_08/M8_06/M9_10/12`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `C0_B1` | `0.3789` (`0.3595/0.6969/0.4010`) | `0.3645` | `0.3991` (`0.3843`) | `0.3893/0.3684` | `0.4459/0.3494/0.3413` | `0.4284/0.3933/0.3149` | `0.7974/0.3465` | `26/36` | `2.559e-14` | `0/0/0/3/3/3` |
| `C1_v2` | `0.3739` (`0.3538/0.6968/0.3961`) | `0.3584` | `0.3945` (`0.3782`) | `0.3838/0.3641` | `0.4408/0.3468/0.3342` | `0.4257/0.3874/0.3087` | `0.7956/0.3440` | `24/36` | `2.558e-14` | `0/0/0/3/3/3` |
| `F3_FRAME` | `0.3889` (`0.3696/0.7002/0.4103`) | `0.3727` | `0.4106` (`0.3941`) | `0.3990/0.3788` | `0.4595/0.3526/0.3546` | `0.4465/0.3959/0.3243` | `0.7886/0.3475` | `30/36` | `2.558e-14` | `0/0/1/3/3/3` |
| `F3_SKIRT` | `0.3887` (`0.3693/0.7027/0.4107`) | `0.3740` | `0.4106` (`0.3970`) | `0.3986/0.3788` | `0.4602/0.3513/0.3546` | `0.4439/0.3978/0.3244` | `0.7938/0.3496` | `29/36` | `2.558e-14` | `0/0/0/3/3/3` |

*(Landmark ceiling break: completely blind `H1_V74_MERGED` surpassed the strongest open-loop parametric frame oracle `F3_SKIRT` on `all_36` by **`+0.0337`** on `M50_snd` [`0.4224` vs `0.3887`] and **`+0.2261`** on `Fr100_snd` [`0.6148` vs `0.3887`], and beat `F3_SKIRT` on `2trk`, `3trk`, `4trk`, `env_C_S`, `faithful_mixes`, `native_s0`, and `varispeed_s_ne0`!)*

---

## 6. Exact Two-Sided Clopper-Pearson `95%` Confidence Intervals (`G06_CONTRACT.md §8.2`, `D-E124-5`)

| Quantity | `k / n` | Proportion | Exact CP `95%` CI |
|---|---:|---:|---|
| `M50_snd` `H1 vs B3` sign `W / 36` | `35 / 36` | `0.9722` | `[0.8547, 0.9993]` |
| `M50_snd` `H1 vs B3` sign `L / 36` | `1 / 36` | `0.0278` | `[0.0007, 0.1453]` |
| `faithful_24 M50` `H1 vs B3` sign `W / 24` | `23 / 24` | `0.9583` | `[0.7888, 0.9989]` |
| `Off50_snd` `H1 vs B3` sign `W / 36` | `34 / 36` | `0.9444` | `[0.8134, 0.9932]` |
| `Off100_snd` `H1 vs B3` sign `W / 36` | `36 / 36` | `1.0000` | `[0.9026, 1.0000]` |
| `Fr100_snd` `H1 vs B3` sign `W / 36` | `35 / 36` | `0.9722` | `[0.8547, 0.9993]` |
| `TrackF1_snd` `H1 vs B3` sign `W / 36` | `34 / 36` | `0.9444` | `[0.8134, 0.9932]` |
| `deg_ari_excl` `H1 vs B3` sign `W / nonzero` | `28 / 33` | `0.8485` | `[0.6810, 0.9489]` |
| `tight_pan dARI` `H1 vs B3` sign `W / 12` | `11 / 12` | `0.9167` | `[0.6152, 0.9979]` |
| `deg_ari_excl` `H1 vs FULLPOOL` sign `W / nonzero` | `22 / 35` | `0.6286` | `[0.4492, 0.7853]` |
| `tight_pan dARI` `H1 vs FULLPOOL` sign `W / 12` | `9 / 12` | `0.7500` | `[0.4281, 0.9451]` |
| `TrackF1` `H1 vs FULLPOOL` sign `W / nonzero` | `23 / 35` | `0.6571` | `[0.4779, 0.8087]` |
| `deg_ari_excl` `H1 vs S3XC2` sign `W / nonzero` | `26 / 32` | `0.8125` | `[0.6356, 0.9279]` |
| `deg_ari_excl` `H1 vs D15` sign `W / nonzero` | `30 / 35` | `0.8571` | `[0.6974, 0.9519]` |
| `M50_snd` `H1 vs PASS1` sign `W / 36` | `14 / 36` | `0.3889` | `[0.2314, 0.5654]` |
| `M50_snd` `H1 vs V31DEC` sign `W / nonzero` | `20 / 35` | `0.5714` | `[0.3935, 0.7368]` |
| `H1` `exact_k` `all_36` | `8 / 36` | `0.2222` | `[0.1012, 0.3915]` |
| `B3` `exact_k` `all_36` | `11 / 36` | `0.3056` | `[0.1635, 0.4811]` |
| `FULLPOOL` `exact_k` `all_36` | `12 / 36` | `0.3333` | `[0.1856, 0.5097]` |
| `H1+S3XC2` `exact_k` `all_36` | `21 / 36` | `0.5833` | `[0.4076, 0.7449]` |
| `H1+D15` `exact_k` `all_36` | `14 / 36` | `0.3889` | `[0.2314, 0.5654]` |
| `H1` `exact_k` `2trk` | `4 / 12` | `0.3333` | `[0.0992, 0.6511]` |
| `H1` `exact_k` `3trk` | `1 / 12` | `0.0833` | `[0.0021, 0.3848]` |
| `H1` `exact_k` `4trk` | `3 / 12` | `0.2500` | `[0.0549, 0.5719]` |
| `H1` `exact_k` `tight_pan` | `1 / 12` | `0.0833` | `[0.0021, 0.3848]` |
| `B3` `exact_k` `2trk` | `9 / 12` | `0.7500` | `[0.4281, 0.9451]` |
| `B3` `exact_k` `3trk` | `1 / 12` | `0.0833` | `[0.0021, 0.3848]` |
| `B3` `exact_k` `4trk` | `1 / 12` | `0.0833` | `[0.0021, 0.3848]` |
| `B3` `exact_k` `tight_pan` | `0 / 12` | `0.0000` | `[0.0000, 0.2646]` |
| `H1` `k_hat == 1` collapses (`all_36`) | `0 / 36` | `0.0000` | `[0.0000, 0.0974]` |
| `B3` `k_hat == 1` collapses (`all_36`) | `6 / 36` | `0.1667` | `[0.0637, 0.3281]` |
| `oracle_k_h1_d15` collapses | `0 / 41` | `0.0000` | `[0.0000, 0.0860]` |
| `oracle_k_h1_s3xc2` collapses | `0 / 41` | `0.0000` | `[0.0000, 0.0860]` |
| `F3_SKIRT` oracle `0.0000` exact-chord mixes | `29 / 36` | `0.8056` | `[0.6398, 0.9181]` |
| `TA` `M50` improvements (`H1 > B3`) | `44 / 77` | `0.5714` | `[0.4535, 0.6837]` |
| `TA` `M50` regressions (`H1 < B3`) | `7 / 77` | `0.0909` | `[0.0373, 0.1784]` |
| `TA` `Off50` improvements (`H1 > B3`) | `57 / 77` | `0.7403` | `[0.6277, 0.8336]` |
| `TA` `Off50` regressions (`H1 < B3`) | `8 / 77` | `0.1039` | `[0.0459, 0.1945]` |
| `H1` dedicated rest FP | `0 / 35` | `0.0000` | `[0.0000, 0.1000]` |
| `H1` mixed-reverb dedup rest FP | `0 / 51` | `0.0000` | `[0.0000, 0.0698]` |
| `H1` `micro_r_snd` (`TP50 / GT`) | `2,190 / 5,913` | `0.3704` | `[0.3580, 0.3828]` |
| `B3` `micro_r_snd` (`TP50 / GT`) | `905 / 5,913` | `0.1531` | `[0.1440, 0.1625]` |
| `H1` `micro_p_snd` (`TP50 / pred`) | `2,190 / 4,390` | `0.4989` | `[0.4840, 0.5138]` |
| `B3` `micro_p_snd` (`TP50 / pred`) | `905 / 3,957` | `0.2287` | `[0.2157, 0.2421]` |

---

## 7. Scientific Interpretation, Honest Limits & Post-`G06` Implications

1. **Decisive Generalization Confirmation (`PASS (promote B4)` Provisional Pending Entry 125):**
   - Replacing frame-local parametric tracking (`B3`) with the equivariant stereo harmonic neural architecture (`H1_V74_MERGED`, trained with `0` commercial VST3s, `0` `Slakh2100`, `0` `MusicNet` train, `0` bank reads, and `0` `blind_v6` reads) delivered a `+23.43 pt` unseen macro `M50_snd` leap (`p1 = 2.22e-11`, `d_z = 1.5629`, `35/0/1`), `2.42x` true note recall (`+1,285` TPs), `2.18x` precision (`49.89%`), `4.55x` `Off50_snd` (`0.2323`), `9.94x` `tight_pan` clustering `deg_ari_excl` (`0.3974`), `0` `k=1` collapses, `0/8` digital silence, `40/40` exact `L<->R` swap symmetry, `0` bloom hallucinations across `M8_06/M9_10/M9_12`, and `TA10 = 0.9243` (`-0.0050` from `dev`).
   - Completely blind `H1_V74_MERGED` broke through the open-loop parametric frame-oracle ceiling (`0.4224 M50 / 0.6148 Fr100` vs `F3_SKIRT` oracle `0.3887`), validating Entry 101/104's architectural pivot away from `B3` local bolt-ons.
   - `H1_V74_MERGED` retained `89.2%` of its `G06 dev` delta over `B3` (`+0.2627 -> +0.2343`), confirming that the `9` dev exposures did NOT overfit away true unseen-soundbank generalization.
2. **Exact Remaining Architectural Ceilings & Actionable `G07` / Step 3 Agenda:**
   - **Macro Recall, Inner-Voice & Doubled-Octave Ceiling:** `62.96%` of unseen notes remain missed (`35.16%` pure `fn`, `15.63%` `other_pc`, `9.16%` octave errors), `exact_chord_frame_rate` is `6.59%` (`0.00%` on `4trk`, echoing `M9_09` `0/3` quiet bass under loud chords), `pm12` octave confusion jumps `3.94x` from `3.33%` on `faithful_mixes` to `13.13%` on `non_faithful` (`octave_doubled_0_p12 = 13.79%`, `0_m12 = 20.22%` vs `faithful_0 = 40.26%`), and `env_Sl_L` (`0.3150`) + `env_C_L` (`0.3485`, `Off50 = 0.1122`, `off_abs = 229.73 ms`) + `non_faithful` (`0.3279`) lag far behind `env_C_S` (`0.6036`) and `crisp_rel80_T` (`0.7141`).
   - **Clustering `ExK` vs `ARI` Calibration:** `exp35` excelled on `tight_pan` (`+0.0733`, `p1 = 0.0285`) and `4trk` (`+0.0690`) and cut switches (`-0.0442`), but `DECODE_PARAMS_V6` oversplit `2trk` mixes (`mean_k_hat = 4.14`, `exact_k = 8/36` vs `S3X-C2 21/36`). Recalibrating `dist_thr`/`merge_cos_thr` (or hybrid neural+BIC `K`-selection) directly targets this gap.
   - **Pass-2 Refinement Audit:** Because `[DIAG-ONLY] H1_V74_PASS1_MERGED` achieved `+0.0049` higher `M50_snd` and `+0.0253` higher `ARI` on unseen mixes while losing on `Off50`/`TrackF1`/`idsw`/`faithful_24`, future `H1 v8` work should diagnose Pass-2's unseen recall suppression on non-faithful/dense mixes.
   - **Disclosed Edge Cases for `H1 v8`:** Slapback echo traps (`M5 = 0.7917`), sparse percussive bleed (`M7_10 fp = 3`), tube IMD (`R0_05 = 0.5000`), quiet bass under loud chords (`M9_09 0/3`), sub-`A0` extension (`< MIDI 21`, `M9_11`), co-panned AM/FM (`M9_04`), two-hand piano grouping (`M9_05`), and full-song cross-chunk track linking + `> 4` track scaling.
   - **Step 3 Bridge (`RESEARCH_SNAPSHOT.md` Pinned Roadmap):** Upon Entry 125 `B4` ratification, frozen `B4` provides a blind-verified backbone for Step 3 velocity/expression heads, FX-invariant BYO-VST patch-indexing embeddings, and closed-loop analysis-by-synthesis subtraction in Stem Desk.
   - **Operational Carryover (`D-E124-4` / `O1`):** Extend future `G07+` blind evaluators' `try/except BaseException` crash-retirement envelope through the final post-Phase-B write; decoupled two-pool execution (`--h1-workers 2` -> `--workers 8`) and dynamic LPT Phase B (`1.035x` balance) are validated production patterns.

---

<!-- E6_PHASE2_BOUNDARY -->

## 8. Phase 2 — Provisional `17/17` Prediction Grading, Custodian `#1107` Summary & Peer Audit

*(Per `E6` and `D-E124-5`, this section MUST remain unread during Entry 125 Phase 1. All `17` grades below are **provisional** pending mandatory independent Entry 125 Research Director certification under the Entry 063 / `G06_CONTRACT.md §8.2` strict-falsifier rubric: any triggered explicit falsifier -> **`FALSIFIED`**; all predicted clauses met & zero falsifiers -> **`HIT`**; otherwise -> **`PARTIAL`**. Sources: `F010_PRE_BLIND_LOCK.md:L198-L294` [`12` specialist scientific + `2` binary custody] and `DIRECTOR_LOG.md` Entry 124 `L10452-L10471` [`3` independent Director scientific predictions `D-F010-P1..P3`].)*

### 8.1 Provisional Tally Summary (Strictly Separated per `E100-G1` & `D-E124-5`)

| Subset | `n` | `HIT` | `PARTIAL` | `FALSIFIED` | Notes |
|---|---:|---:|---:|---:|---|
| **Scientific / Behavioral Predictions** (`A1-3, P1-3, M1-3, Mu1-3, D1-3`) | **`15`** | **`5`** (`33.3%`) | **`7`** (`46.7%`) | **`3`** (`20.0%`) | Discriminative empirical predictions (`0` custody clauses) |
| **Binary Custody / Integrity Invariants** (`C-F010-P1..P2`) | **`2`** | **`2*`** (`100.0%*`) | **`0`** (`0.0%`) | **`0`** (`0.0%`) | `*C-F010-P2` subject to Entry 125 ruling on separate source-code scanner (`2` inherited public Tier A IDs) |
| **Combined Locked Predictions** | **`17`** | **`7*`** (`41.2%*`) | **`7`** (`41.2%`) | **`3`** (`17.6%`) | Always report `15`-item scientific rate separately from `2`-item binary custody |

*(Per-author scientific breakdown: `musician` `2 HIT, 1 PARTIAL, 0 FALSIFIED`; `perceiver` `1 HIT, 2 PARTIAL, 0 FALSIFIED`; `mathematician` `1 HIT, 2 PARTIAL, 0 FALSIFIED`; `director` `1 HIT, 0 PARTIAL, 2 FALSIFIED`; `acoustician` `0 HIT, 2 PARTIAL, 1 FALSIFIED`; `custodian` [binary custody] `2* HIT, 0 PARTIAL, 0 FALSIFIED`.)*

### 8.2 Clause-by-Clause Provisional Grading Table (`17/17`)

| ID | Category | Source | Provisional Grade | Predicted Clauses (Observed vs Rule) | Explicit Falsifiers (Observed vs Rule) |
|---|---|---|---|---|---|
| `A-F010-P1` | Scientific | `LOCK:L200-202` (`#1093`) | **`PARTIAL`** | 4/6 PASS, 2 FAIL: `C_S - C_L = +0.2551 >= +0.04` PASS; **`C_L - Sl_L = +0.0335 < +0.06` FAIL**; `Sl_L - B3 = +0.2073 >= +0.08` PASS; `Off C_S - C_L = +0.2957 >= +0.08` PASS; `C_L sgn = +99.82 >= 30.0` PASS; **`all_36 abs = 141.18 > 0.65 * 215.65 = 140.17` FAIL** (`0.6547`). | 0/7 triggered (`C_S > C_L > Sl_L`, `Sl_L - B3 = +0.2073`, `Off C_S > C_L`, `C_L sgn` non-`None` & `+99.82 > 0`, `141.18 < 215.65`). |
| `A-F010-P2` | Scientific | `LOCK:L204-206` (`#1093`) | **`PARTIAL`** | 5/6 PASS, 1 FAIL: `drift = 0.0` PASS; **`exp35 - FP dARI = +0.0203 < +0.0250` FAIL**; `exp35 - FP TF1 = +0.0140 >= +0.0050` PASS; `all vs max(S3X,D15) = +0.1532 >= +0.1200` PASS; `tight_pan dARI = 0.3974 >= 0.3000` PASS; `tp vs max(S3X,D15) = +0.2377 >= +0.2000` PASS. | 0/5 triggered (`+0.0203 > 0`, `+0.0140 >= -0.005`, `+0.1532 > +0.03`, `0.3974 >= 0.18`, `+0.2377 > +0.05`). |
| `A-F010-P3` | Scientific | `LOCK:L208-210` (`#1093`) | **`FALSIFIED`** | 3/6 PASS, 3 FAIL: **`le100 - B3 = +0.1538 < +0.1800` FAIL**; `gt600 - B3 = +0.2129 >= +0.1000` PASS; **`le100 - gt600 = +0.0530 < +0.1000` FAIL**; `clk - m50 = -0.0033 <= +0.0150` PASS; `|nat - vs| m50 = 0.0631 <= 0.0800` PASS; **`nat - vs dARI = -0.0397 < +0.0600` FAIL**. | **1/6 TRIGGERED:** **`H1 native_s0 dARI (0.4920) <= varispeed_s_ne0 dARI (0.5317)`** (`-0.0397`). |
| `P-F010-P1` | Scientific | `LOCK:L214-219` (`#1095`) | **`HIT`** | 5/5 PASS: `d = 0.0`; `tp - B3 = +0.3574 >= +0.1500`; `tp - max(D15,S3X) = +0.2377 >= +0.1000`; `all - max(D15,S3X) = +0.1532 >= +0.0800`; `TF1 - max(D15,S3X) = +0.0241 >= +0.0200`. | 0/5 triggered. |
| `P-F010-P2` | Scientific | `LOCK:L221-226` (`#1095`) | **`PARTIAL`** | 3/4 PASS, 1 FAIL: `d = 0.0` PASS; **`dARI - FP = +0.0203 < +0.0250` FAIL**; `TF1 - FP = +0.0140 >= +0.0050` PASS; `idsw - FP = -0.0442 <= -0.0150` PASS. | 0/4 triggered (`+0.0203 > 0`, `+0.0140 >= -0.005`, `-0.0442 < +0.010`). |
| `P-F010-P3` | Scientific | `LOCK:L228-233` (`#1095`) | **`PARTIAL`** | 5/6 PASS, 1 FAIL: `C_S (0.6036) > C_L (0.3485) > Sl_L (0.3150)` PASS; `Sl_L - B3 = +0.2073 >= +0.0600` PASS; `+12 col = +0.2341 >= +0.1000` PASS; `-12 col = +0.2119 >= +0.1200` PASS; `off50_given_on = +0.2270 >= +0.1000` PASS; **`|sgn| = 47.05 >= B3 46.35` FAIL** (`+0.70 ms`). | 0/6 triggered (`47.05 < 46.35 + 25.0 = 71.35`). |
| `M-F010-P1` | Scientific | `LOCK:L237-240` (`#1096`) | **`HIT`** | 6/6 PASS: `p1 = 2.22e-11 < 0.001`; `md4 = +0.2343 in [+0.14, +0.34]`; `dz = 1.5629 >= 1.10`; `w = 35 >= 30`; `dmR = +0.2173 >= +0.14`; `Fr100 = 0.6148 >= F3_SKIRT 0.3887 + 0.08 = 0.4687`. | 0/7 triggered. |
| `M-F010-P2` | Scientific | `LOCK:L242-245` (`#1096`) | **`PARTIAL`** | 3/5 PASS, 2 FAIL: `drift = 0.0` PASS; **`fp_ari md4 = +0.0203 < +0.0250` FAIL**; **`fp_ari p1 = 0.24975 >= 0.05` FAIL**; `s3xc2_ari md4 = +0.1532 >= +0.1200` PASS; `d15_ari md4 = +0.2263 >= +0.1200` PASS. | 0/4 triggered (`+0.0203 > 0`, `+0.1532 > +0.02`, `+0.2263 > +0.02`). |
| `M-F010-P3` | Scientific | `LOCK:L247-250` (`#1096`) | **`PARTIAL`** | 4/5 PASS, 1 FAIL: `C_S - C_L = +0.2551 >= +0.05` PASS; **`C_L - Sl_L = +0.0335 < +0.08` FAIL**; `tp dARI - B3 = +0.3574 >= +0.20` PASS; `mean_k_hat = 4.14 in [3.15, 4.45]` PASS; `exact_k_n = 8 <= 18` PASS. | 0/6 triggered (`C_S > C_L > Sl_L`, `tp - B3 = +0.3574`, `4.14 in [2.8, 5.0]`, `8 < 26`). |
| `Mu-F010-P1` | Scientific | `LOCK:L254-262` (`#1097`) | **`HIT`** | 5/5 PASS: `C_S > C_L > Sl_L` & gap `+0.2886 >= 0.15`; beats `B3` by `+0.2896 / +0.2061 / +0.2073`; `Off C_S - C_L = +0.2957 >= 0.08`; `Off50 = 0.2323 >= 0.16` & `+0.1812 >= 0.10`; `off50_given_on = 0.4562 >= 0.38` & `+0.2270 >= 0.12`. | 0/6 triggered. |
| `Mu-F010-P2` | Scientific | `LOCK:L264-272` (`#1097`) | **`HIT`** | 5/5 PASS: `tp dARI = 0.3974 >= 0.32` & `+0.3574 >= 0.20`; `tp - D15 = +0.2764 >= 0.15` & `tp - S3X = +0.2377 >= 0.15`; `tp TF1 - B3 = +0.1609 >= 0.14`; `all dARI - FP = +0.0203 >= 0.0200`; `mean_k_hat = 4.14 in [3.20, 4.70]` & `k1_collapses = 0 <= 2`. | 0/8 triggered. |
| `Mu-F010-P3` | Scientific | `LOCK:L274-282` (`#1097`) | **`PARTIAL`** | 4/5 PASS, 1 FAIL: **(1) `4trk`: `M50 = 0.3400 >= 0.33`, `TF1 - B3 = +0.1642 >= 0.12`, `dens_mac - B3 = 0.6264 - 0.5870 = +0.0394 < +0.15` FAIL**; (2) `faith - nf = +0.1417 >= 0.08` & `nf - B3 = +0.1628 >= 0.10` PASS; (3) `6/6` `G5S` PASS; (4) `M8_09 rec = 1.0, k = 2` PASS; (5) `TA10 = 0.9243 >= 0.85`, `+0.1249 >= 0.06`, `M5 = 0.7917 in [0.50, 0.95]` PASS. | 0/10 triggered (`4trk dens 0.6264 > B3 0.5870`; all other falsifiers clear). |
| `D-F010-P1` | Scientific | `DIRLOG:L10452-10456` | **`HIT`** | 7/7 PASS: `m50_snd = 0.4224 in [0.42, 0.58]`, `md4 = +0.2343 >= +0.15`, `p1 = 2.22e-11 < 1e-4`, `TP50 +1,285 >= 600`, `dmR = +0.2173 >= 0.10`; `faith +0.2701 >= 0.18`; `Off50 +0.1812 >= 0.10`; `Fr100 +0.2778 >= 0.14`; `TF1 +0.2049 >= 0.14` & `dARI +0.2632 >= 0.15`; `TA10 +0.1249 >= 0.06` & `0.9243 >= 0.86`. | 0/4 triggered. |
| `D-F010-P2` | Scientific | `DIRLOG:L10458-10463` | **`FALSIFIED`** | 2/3 PASS, 1 FAIL: **(1) `exp35 - FP dARI = +0.0203 < +0.0250` FAIL** (`TF1 +0.0140 >= +0.0050` PASS); (2) `H1 - S3X = +0.1532 >= 0.12` & `H1 - D15 = +0.2263 >= 0.12` PASS; (3) `tp dARI = 0.3974 >= 0.35`, `+0.3574 >= 0.20`, `B3 0.0400 <= 0.25` PASS. | **1/4 TRIGGERED:** **`dARI(H1) - dARI(FULLPOOL) = +0.0203 < +0.0250`** (missed boundary by `0.0047`). |
| `D-F010-P3` | Scientific | `DIRLOG:L10465-10471` | **`FALSIFIED`** | 3/4 PASS, 1 FAIL: (1) `C_S > C_L > Sl_L`, gap `+0.2886 >= 0.18`, beats `B3` by `+0.2896/+0.2061/+0.2073 >= 0.08` PASS; (2) `faith - nf = +0.1417 >= 0.10`, beats `B3` both PASS; **(3) `oct_f1_chance_corr H1 - B3 = 0.3789 - 0.2722 = +0.1067 < +0.1200` FAIL**; (4) `mean_k_hat = 4.14 in [3.15, 4.40]` & `exK = 8 <= 18` PASS. | **1/5 TRIGGERED:** **`oct_f1_chance_corr(H1) - oct_f1_chance_corr(B3) = +0.1067 < +0.1200`** (missed by `0.0133`). |
| `C-F010-P1` | Custody (Binary) | `LOCK:L288-290` (`#1094`) | **`HIT`** | 5/5 PASS: All `5` emitted JSON schemas, `mode = LIVE_BLIND_V6`, `n_items = 113`, `targets_opened = False`, `sha_pre_eq_post = True`, `items_ok = True`, `controls_present_31 = True`, `all_proxy_cache_hits_zero = True`, `audit_blocked = 0/0`, `recount_mismatches = 0`, `S1 = True`, `opened = 1`, `retired = True`, `retries = 0`, `zero_leak_hits = 0`, and all cross-file artifact SHAs/bytes exact. | 0 triggered. |
| `C-F010-P2` | Custody (Binary) | `LOCK:L292-294` (`#1094`) | **`HIT*`** *(Entry 125 ruling)* | Clauses `(2)-(4)` `100%` PASS (`0` `progress.json*`, `15/15` `PRE == POST` anchors, `board.json a05f88a2...`, `0` `__pycache__`, `free_disk = 42.769 >= 10.0 GB`); clause `(1)`: `cr=0, tlf=True, at=0, nf=0`, `zero_leak_hits = 0`, `INDEP_ZERO_LEAK_HITS = 0`, and `0/34` hits on `eval_g06_blind_v6.LEAK_STATIC_TOKENS` across all `5/5` JSONs. *Transparently discloses `#1107` separate source-code scanner (`eval_g06_s3x._FORB_SUBSTRS`) hitting `2` 4-char tokens strictly inside `2` inherited public `G02..G06` Tier A excerpt IDs (`38/38` instances; `0/34` outside those `2` IDs); zero self-waiver.* | 0 under `eval_g06_blind_v6.LEAK_STATIC_TOKENS` & independent dynamic leak scan; left strictly to Entry 125 Director ruling on whether the separate source-code scanner's `2` inherited public Tier A IDs count under `34/34 forbidden tokens`. |

### 8.3 Diagnostic Takeaways from the `3` Scientific Falsifications & Calibration Notes

1. **`exp35` Pooling Magnitude (`D-F010-P2` falsified at `+0.0203 < +0.0250`; `A/P/M-P2` `PARTIAL`; `Mu-P2` `HIT` at `>= +0.0200`):** Direct-sound exponential pooling remained directionally positive across `all_36` (`+0.0203 dARI`, `+0.0140 TrackF1`, `-0.0442 idsw_per_tp60`) and statistically positive on `tight_pan` (`+0.0733`, `p1 = 0.0285`) and `4trk` (`+0.0690`), proving the physical mechanism transfers, while confirming that un-recalibrated `DECODE_PARAMS_V6` oversplits `2trk` mixes under sharper `exp35` embeddings (`mean_k_hat 3.67 -> 4.14`).
2. **`oct_f1_chance_corr` Baseline Inflation Under Higher Polyphony (`D-F010-P3` falsified at `+0.1067 < +0.1200`):** `H1_V74_MERGED` raised raw `[21, 108]` pitch-class `oct_f1_21_108` by `+0.1802` (`0.6858 -> 0.8660`) and exact octave-aware `snd_f1_21_108` by `+0.3072` (`0.3422 -> 0.6494`), but because higher predicted polyphony raised the `12`-class random-shuffle baseline from `0.5683` to `0.7843` (`+0.2160`), chance-corrected lift landed at `+0.1067`.
3. **`native_s0` vs `varispeed_s_ne0` Clustering Inversion (`A-F010-P3` falsified at `-0.0397`):** Varispeed formant shifting did not degrade `H1_V74_MERGED` clustering overall (`0.5317 > 0.4920`). Crucially, `vs_pos` (`n = 9`, `s in {+1,+2,+4}`) and `vs_neg` (`n = 9`, `s in {-4,-2,-1}`) are factorially balanced across `env` (`3/3/3`), `k_gt` (`3/3/3`), and `tight_pan` (`3/9`), with `vs_neg` even holding higher `faithful` (`7/9` vs `6/9`); thus the `+0.4374` `deg_ari_excl` gap (`vs_pos 0.7504` vs `vs_neg 0.3130`) reflects signed tape-speed release-tail compression/expansion (`2^(-s/12)` yielding median `median_release_lag_ms = 317.5 ms` [`crisp_rel80 = 3/9`] vs `390.6 ms` [`crisp_rel80 = 1/9`]; sole loss `g6b_20` at `s = -4` stretched to `504.0 ms`) and register shift, rather than pure mix-draw variance.

### 8.4 Custodian `#1107` Execution Receipt & Post-Blind `5/5` Peer-Audit Log

- **`#1107` (`custodian`, `2026-12-21 10:25:19` local):** `rc = 0`, **`CUSTODY CLEAR`**, `status = VERIFIED`, `headline_verdict = PASS (promote B4)`, `5/5` emitted JSONs byte/line/LF/SHA-256 verified, `INDEP_ZERO_LEAK_HITS = 0`, `0/34` raw hits on `eval_g06_blind_v6.LEAK_STATIC_TOKENS` across all `5/5` JSONs (with transparent disclosure of the `2` inherited public Tier A excerpt IDs under the separate source-code scanner `eval_g06_s3x._FORB_SUBSTRS`), `15/15` external `PRE == POST` anchors exact, `0` `__pycache__`, `coordination/board.json` verbatim `a05f88a2...` (`active == {}`).
- **Post-Blind `5/5` Peer & Custody Audit (`v1.0` `f1285f1d...` -> reconciled into `v1.1`, `0` blockers across all `5/5`):**
  - **`#1109` (`mathematician`, `10:42:37`):** **`APPROVE WITH NITS`** (`0` blockers, `0` numeric/grading/`E6` mismatches across `> 1,500` cells; `[M-R-N1..N2]` paired-diff LOO range `[+0.2231, +0.2417]`, exact noncentral-`t` `d_z` CI `[+1.0682, +2.0473]`, and exact stored `3`-dp `647.275`/`1156.665` reconciled into `v1.1`).
  - **`#1110` (`musician`, `10:44:21`):** **`APPROVE WITH NITS`** (`0` blockers, `0` numeric/grading/`E6` errors; `[Mu-Post-N1..N3]` nested backtick cleanup, `g6b_02` `dens_min = 0.252` traceability, and `M9_09` + `3.94x` `pm12` cross-ref reconciled into `v1.1`).
  - **`#1111` (`custodian`, `10:44:27`):** **`APPROVE · CUSTODY CLEAR`** (`0` blockers, `0` nits; `0` hits across `LEAK_STATIC_TOKENS`, `_FORB_SUBSTRS`, and all `158` dynamic private vault JSON tokens; `90/90` live `sha_pre` pins, `5/5` JSON SHAs, `0` `__pycache__`, `board.json a05f88a2...`, `0` table mismatches across all `10` tables).
  - **`#1112` (`perceiver`, `10:46:23`):** **`APPROVE`** (`0` blockers, `0` nits; `0` mismatches across every table, `E6` split, and all `17/17` provisional grades).
  - **`#1113` (`acoustician`, `10:49:11`):** **`APPROVE WITH NITS`** (`0` blockers, `3,570 / 3,570` cells exact; `[A-R1..A-R4]` nested backticks, worst-`6` `exp35 - FP` mix-count precision, `vs_pos`/`vs_neg` factorial tape-speed tail physics, and `A-F010-P1` `0/7` atomic falsifier denominator reconciled into `v1.1`).
