# `G04-S3a` Primary Results Report · Closed-Loop 1-Factor Integration (`R71-Branch-G`)

- **Status:** `IMMUTABLE PRIMARY RECORD (dev ONLY; blind_v4_queries_opened == 0; submitted for 5/5 specialist + custodian review & independent Director Entry 069 gate)`
- **Date / Completion UTC:** Phase A `2026-12-18T00:43:22Z` · Phase B `2026-12-18T01:12:45Z`
- **Protocol Authority:** `studies/G04_S3_integration/G04_S3_PROTOCOL.md` `v1.1` (`55,104 B`, `293` lines, `9404765389191264372bff92fe39949f3ecc8cab4400979b73947dac68797483`), ratified unanimously (`6/6`) in **Director Entry 068** (`DIRECTOR_LOG.md:L4047–4163`, board `#524`), with binding implementation pins `D-S3-1..D-S3-8`.
- **Anti-Loop Cap:** `G04-S3a` complete; maximum **`1`** remaining diagnostic adjustment (`G04-S3b`; **ZERO `S3c` loop**).
- **Sole Official Branch Champion (Unchanged):** Frozen **`B2`** (`studies/G02_S3_dense_representation/g02_s3b_observer.py`, `552908cc91104a32f114c5589dd20e6e2c4f1d2fe6a16c9c34e023c054ef8d16`, explicit `WINNER_S3B_CFG`). No `dev` arm replaces `B2` until it beats `B2` on a strictly one-shot, live, uncached sealed blind split (`F-008` -> `G04 blind_v4`).
- **Speedup Policy:** Strictly **Tier 1 `dev`-only bit-identical speedups** (`T1.1`, `T1.3`, `T1.5`). **Tier 2 (`numba`) remains parked.** `F-008` `G04 blind_v4` must run strictly live & uncached (`T1.1`/`T1.5` hard-asserted OFF).
- **Executive Headline (`dev` ONLY):**
  - Pre-registered `§6.3` winner (`is_fallback = false`, sole strict `43/43` non-baseline `c12` arm): **`s3_b2_r4_s7b_admit__c12`** (`s2a_mode = "skirt"` + `s1b_core_12` + `use_b2_s7b_admit = True`, strictly **`frame-local-f3kron`**, `0` real audio enrolled, `0` blind reads).
  - On `G04_TB` (`8` mixes, `1,485` GT notes), `s3_b2_r4_s7b_admit__c12` reached **`M50_snd = 0.2734`** (**`+0.0231`** over `base_rep` `s3_a1_skirt__c12` `0.2503`, **`+0.0229`** over anchor `s3_0_ref__c12` `0.2505`, **`+0.0501`** over official champion `B2` `0.2233`), winning **`8W/0T/0L`** against both `s3_a1_skirt__c12` and `s3_0_ref__c12` (1-sided sign-test $p = 1/256 = 0.0039$, `7W/0T/1L` vs `s3_0_ref__p0`) and **`12/12`** primary diagnostic slices while improving **both** micro-precision (`0.3337 -> 0.3466`, `+0.0129`) and micro-recall (`0.1798 -> 0.2047`, `+0.0249`; `+37` TPs on `+77` net predictions = `48.1%` marginal precision vs `14.1%` raw ungated `(b)` base rate).
  - Cross-suite shield gains (all stored 4-dp): `G03_TB` `0.2890 -> 0.3057` (`+0.0167`), `G02_TB` `0.4464 -> 0.4673` (`+0.0209`, `5W/0T/1L`), `G01_TB` `0.4199 -> 0.4283` (`+0.0084`), `G03_TA7` `0.7833 -> 0.7978` (`+0.0145`), `G04_TA8` `0.8057 -> 0.8066` (`+0.0009`), `macro4 = 0.3687` (vs `0.3514`), `w30 = 0.3458` (vs `0.3276`), while preserving `sweep = 1/468`, `G01 A5 = 0/4` (`0/36` rest), `M7_08 oct = 0`, `M7_06 = 6(6)`, `M7_10 fp = 0`, `short_lt_40ms = 0`, and `M7_07 = 0.6000` (`3/5`, up from `4/9 = 0.4444`).
  - **Honest Complementarity & Scratches:** `s3_b2` emitted `1` extra octave event on `R0_06_trap_clack_and_tremolo` (`pitch 71 = 59 + 12` at `1.31–1.45 s`, `m50 0.8000 -> 0.6667`, `trem_ev 2 -> 3` sitting at the exact `<= 3` boundary of `r0_06_ok`), dipped slightly on `G04_TA M1` (`0.6154 -> 0.6108`), `g2d_01` (`0.5950 -> 0.5882`), `G04_TB id_switches_snd` (`34 -> 49`, `exact_k 5/8 -> 3/8`), and `G01_TB track_f1` (`0.2729 -> 0.2639`). Meanwhile **Tracks B1, D1, and D2** proved clean orthogonal mechanisms: `B1` caught `M7_07` `49 @ 0.25 s` (while `B2` caught `61 @ 0.31 s`), `D1` lifted `G04_TB` to `0.2564` (`+0.0061`, `6W/0T/2L`) and `G03_TB` to `0.2961` (`+0.0071`), and `D2` rescued `M7_08` flanked note `62 @ 0.3373 s` (`+12.3 ms` from GT `0.325 s`, `M7_08 m50 = 0.8889`, `oct = 0`). **Track C** (gated `F3-NMF-ls`) cleared `18/18` Phase A (`wn = 0`, `R0_06 = 1.0000`) with a non-zero but tiny residual lift (`+0.0003` `G04` / `+0.0006` `G03` on `s3_c3`), and `0.0000` `G04` / `+0.0008` `G03` in Phase B (identical between `non-causal` and `causal-dictionary` twins) — confirming ~`95%` of `G04-S2b` hybrid's `+0.0157` `G03` jump was the `C5` filter bypass.

---

## 1. Execution Provenance, SHA-256 Integrity & Pre-Run Checks

### 1.1 Exact Artifact Manifest (`studies/G04_S3_integration/`)
| File | Bytes | Lines | Full SHA-256 | Role |
|---|---:|---:|---|---|
| `G04_S3_PROTOCOL.md` | `55,104` | `293` | `9404765389191264372bff92fe39949f3ecc8cab4400979b73947dac68797483` | Frozen `v1.1` protocol (`#49`) |
| `step0_funnel_diag.py` | `41,374` | `769` | `571f765806d409c7f129ef8fe0b797e947c1e2ea91d9ccc536bcfc5aec04cb4e` | Frozen Step 0 script (`#52`) |
| `step0_funnel_results.json` | `84,221` | `2,945` | `56958d345cc1e4742c2dbb43203d2251519cab04e613b3589b6a4d797f9014cf` | Frozen Step 0 JSON (`#53`) |
| `g04_s3_observer.py` | `86,934` | `1,654` | `5ced276ba1b175874d7c0c1e2d26e7dd9d2a03ddc10b099cbf0eb3f5246a214b` | Byte-frozen `S3a` observer (`#50`) |
| `eval_g04_s3.py` | `71,903` | `1,295` | `c7c6bcf33844a295a6fb4bf7f1a4b6e02ef518de87ebad7e4264b62ac5137f9c` | Byte-frozen `S3a` evaluator (`#51`) |
| `dev_run_s3a/g04_s3a_phase_a_results.json` | `186,793` | `7,338` | `a3276b74321deae40b5f34f2cd783e797eed43390a2277aad489283e685b20ff` | Phase A output (`148` items) |
| `dev_run_s3a/g04_s3a_phase_b_results.json` | `1,168,338` | `40,615` | `9e116241c9b1ea63d936862d6e7023c19e704d2f7ae54783dc69fa78a865eb9f` | Phase B output (`288` items) |
| `dev_run_s3a/g04_s3a_phase_b_events.json` | `995,347` | `1` | `29ea07b3cb3995acc5e50f60fbacf559d869fc9e1686e7ae553c28588a11ea25` | Phase B events (`68` keys: `G01_TA/G04_TA/G04_TB`) |

### 1.2 Pre-Run Self-Tests, Runtime & Integrity Invariants
- **Observer `--selftest`:** **`45/45 PASS` in `55.25 s`** (`0` real audio, `0` blind access; covers `C7` `48/44.1 kHz = 0.20/0.20`, `D-S3-6` `d_am = d_pm = d_gb = d_sr = 0.0` at both `48/44.1 kHz` with `n_ec = 3`, `D-S3-3` spy `c_none = 1, c_nov = 0`, `B1` behavioral retention `src = True, ret = True`, `L <-> R` swap `7.46e-14`, `T1.5` shared cache `hits = 2`, `R0` `100×` `1.47e-15`, `protocol_v11_sha_match` `940476538919`).
- **Evaluator `--selftest`:** **`ALL PASS`** (`AST top_expr = []`, `allow_pickle = False`, `53/53` SHAs verified, hard `"blind"` guard on `--run-tag`, `--out-dir`, and manifest paths/splits).
- **Environment & Command:** `python -I -B eval_g04_s3.py --phase all --workers 15 --run-tag s3a --reuse-s2a-dir .../dev_run_s2a --reuse-s2b-dir .../dev_run_s2b --proxy-cache` with `CUDA_VISIBLE_DEVICES=""`, `DISABLE_GPU_DSP="1"`, all BLAS threads `1`, `PYTHONHASHSEED="0"`, `PYTHONUTF8="1"`, `PYTHONDONTWRITEBYTECODE="1"`, `PYTHONOPTIMIZE` unset.
- **Wall-Clock Timing:** `C7` `T1.3` shared calibration `31.23 s`; Phase A **`1,368.66 s`** (`22.8 min`, worker min/max `1,031.19 / 1,361.69 s`); Phase B **`1,763.45 s`** (`29.4 min`: Pass B1 `414.22 s` [`6.9 min`, worker min/max `391.57 / 410.09 s`], Pass B2 `1,345.60 s` [`22.4 min`, worker min/max `1,306.47 / 1,343.18 s`]); total `C7 + A + B` ≈ **`3,163.34 s` (`52.7 min`)**, exit code **`0`**.
- **SHA-256 `PRE == POST`:** **`53/53` verified** in Phase A (`sha_pre_eq_post = True`) AND Phase B (`sha_pre_eq_post = True`), `pa["shas_verified"] == pb["shas_verified"]` (`True`). All `9/9` frozen observer modules untouched.
- **Blind & Isolation Counters:** `blind_v4_queries_opened = 0`, `retired_blind_queries = 0`, `enrollment_files_touched = 0`, `bank_files_touched = 0` in both JSONs. Both public `G04` seal receipts verified directly: `opened = 0, permanently_retired = False`. *(Full `82/82` `blind_v4` + private-seal re-hash is reserved for `@custodian`.)*
- **Non-Finite & Invariance Checks:** Recursive non-finite counts: Phase A `0`, Phase B `0`, Phase B events `0`. `f1_max_inv_delta = 0.0`. `T1.1` sentinels: **`33/33` live sentinel runs exact `max_diff = 0.0`** (`11 × 3` across `s3_0_ref__p0`, `s3_0_ref__c12`, `s3_a1_skirt__c12`), with `g02_tb_parity` exact match (`0.4525`, `0.4515`, `0.4464`).
- **Parity (`10/10` exact `0.0`):**
  - Phase A (`6/6`): `s3_p_0_ref` `G04/G03/G02` diffs all `0.0`; `s3_p_skirt12` `G04/G03/G02` diffs all `0.0`.
  - Phase B (`4/4`): `s3_0_ref__p0_m50_diff = 0.0`, `s3_0_ref__c12_m50_diff = 0.0`, `s3_a1_skirt__c12_m50_diff = 0.0`, `s3_a1_skirt__c12_g03_diff = 0.0`.
- **Disk & Git:** `C:` free `75.875 GB` pre-A -> `69.952 GB` post-A -> `69.670 GB` post-B (`69.615 GB` dec / `64.834 GiB` verified post-run; `>= 10.0 GB` floor). `r71-branch-g` repo (`R71-Branch-G/branch`) HEAD `63ad811`, zero modified tracked files, strictly new `studies/G04_S3_integration/{g04_s3_observer.py, eval_g04_s3.py, dev_run_s3a/, G04_S3A_REPORT.md}`, `0` new `__pycache__`. *(Concurrent user-authorized Tier 3 Drive upload active in background; unrelated read-only UI monitor resides outside `R71-Branch-G/` in `scripts/r71_monitor/`.)*

---

## 2. Phase A Results — Track C Gated Hybrid Oracle Verification (`148` Items)

`C7` descending `drel` tie-break (`c7_drel_desc_applied = True`): `cal48_drel = 0.2000`, `cal441_drel = 0.2000` (`cal441_g04s2.nmf_ls_drel = 0.2000`).

| Arm | `G04 all_8` | `2trk` | `3trk` | `4trk` | `G03 all_12` | `G02` | `G01` | `TA8` | `TA7` | `R0` mean | `R0_06` (`G4/G3`) | `G01 sc` | `wn` | `sil` | `M6_07/08` (`G4/G3`) | Gates | Fail |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---|---:|---|
| `s3_p_0_ref` | `0.4655` | `0.6636` | `0.4321` | `0.3344` | `0.4686` | `0.5538` | `0.4935` | `0.8915` | `0.8992` | `0.8686` | `1.0000/1.0000` | `1/18` | `0` | `0` | `all 0` | `17/18` | `g04_m7_08_oct_0` |
| `s3_p_skirt12` | `0.4689` | `0.6636` | `0.4374` | `0.3371` | `0.4689` | `0.5534` | `0.4947` | `0.8928` | `0.8992` | `0.8686` | `1.0000/1.0000` | `1/18` | `0` | `0` | `all 0` | `18/18` | `[]` |
| `s3_c1_hyb_raw0` | `0.4689` | `0.6636` | `0.4374` | `0.3371` | `0.4691` | `0.5534` | `0.4947` | `0.8928` | `0.8992` | `0.8686` | `1.0000/1.0000` | `1/18` | `0` | `0` | `all 0` | `18/18` | `[]` |
| `s3_c2_hyb_scur` | `0.4689` | `0.6636` | `0.4374` | `0.3371` | `0.4691` | `0.5534` | `0.4947` | `0.8928` | `0.8992` | `0.8686` | `1.0000/1.0000` | `1/18` | `0` | `0` | `all 0` | `18/18` | `[]` |
| **`s3_c3_hyb_scur_fl10`** | **`0.4692`** | **`0.6643`** | `0.4374` | **`0.3378`** | **`0.4695`** | **`0.5537`** | `0.4947` | **`0.8933`** | **`0.9002`** | `0.8686` | `1.0000/1.0000` | `1/18` | `0` | `0` | `all 0` | **`18/18`** | `[]` |

**Phase A Invariance & Track C Diagnostics (`5/5` arms):**
- `r0_g04.max_abs_diff = 2.08e-17` (`same_sign = True`), `r0_g03.max_abs_diff = 2.05e-15` (`same_sign = True`) on all `5` arms.
- `swap_lr_max_diff = 3.97e-04` (`0.0` on `M6_07`, `3.9675e-04` on `R0_01_scale_05x_3trk_plate` — inherited identically from `F3-Kron` across all `5` arms). `nmf_swap_max_diff = 1.4211e-14` on all `3` Track C arms (`< 1e-12`).
- `M6_05/06` prefix control parity: `True` (`no_prefix == with_prefix`) on all `5` arms × `4` items.
- Promotion / rejection counters (`s3_c_diag`):
  - `s3_p_skirt12`: `n_shortlist_gt10 = 2,488`.
  - `s3_c1_hyb_raw0`: `s1 = 8,348`, `s2 = 735`, `rej_suboct = 2`, `sub24 = 0`, `gt10 = 2,488`.
  - `s3_c2_hyb_scur`: `s1 = 6,040`, `s2 = 307`, `rej_suboct = 10`, `sub24 = 0`, `gt10 = 2,488`.
  - `s3_c3_hyb_scur_fl10`: `s1 = 6,040`, `s2 = 312`, `rej_suboct = 10`, `sub24 = 0`, `gt10 = 2,493`.
- **Track C Advancement (`§5.1 L168`):** All `3` Track C arms cleared `18/18` + `R0_06 = 1.0000` and beat `s3_p_skirt12` (`0.4689`) on `G03_TB` (and `s3_c3` also beat on `G04_TB`). Winner: **`s3_c3_hyb_scur_fl10`** (`extra_mode = "scur_fl10"`, `reason = "beats_skirt12_g04_or_g03"`), advancing paired with its `causal-dictionary` twin.
- **Scientific Verdict on `S3-OC1`:** Closing all `C5` bypasses eliminated 100% of white-noise hallucinations (`wn = 0`), restored `G04_TA R0_06` from `0.8000` -> `1.0000`, and reduced Track C's `G03_TB` lift from `S2b`'s ungated `+0.0157` down to `+0.0002` (`c1/c2`) and `+0.0006` (`c3`). Thus `S3-OC1` is strictly **non-zero** (not 100% bypass), while **~96%** of `S2b`'s `+0.0157` `G03` jump was the `C5` filter bypass.

---

## 3. Phase B Results — Closed-Loop `30`-Mix `dev` Shield (`288` Items, `43` Gates)

### 3.1 Pass B1 -> Pass B2 Deterministic `base_rep` Selection (`§5.2 L180`)
- `s3_a2_skirt12__c12` recovered `g2d_03` (`0.4747 -> 0.4873`, `+0.0126`), cleared unmodified `g02_tb_nonreg >= 0.4475` (`0.4485`, unrounded `0.448467`), and held `M7_08 oct = 0`, `M7_06 = 6(6)`, `M7_10 fp = 0`, `G01 A5 = 0/4`, `sweep = 1/468` — passing **`42/43`** gates.
- Its **sole failure** was **`floor_fr100`** (`0.3792 < 0.3800`, margin **`-0.0008`**; driven by `g4d_06` `0.1276 -> 0.1236 [-0.0040]`, `g4d_03` `0.2542 -> 0.2515 [-0.0027]`, `g4d_05` `0.6719 -> 0.6707 [-0.0012]`, `g4d_01` `0.5419 -> 0.5422 [+0.0003]`, `4` unchanged).
- `s3_a2_skirt12__p0` likewise failed solely `floor_fr100` (`0.3799 < 0.3800`, `-0.0001`).
- Because `§5.2 L180` restricts `42/43` `skirt12` selection to failing **at most** `g02_tb_nonreg`, the evaluator deterministically set **`base_rep = "skirt"`** (`fallback_skirt_a2_fails = ['floor_fr100']`, `pair_shift_skirt12_to_skirt = True`). All `6` Pass B2 arms are strictly `1`-factor deltas on top of `s3_a1_skirt__c12`.

### 3.2 Complete `11`-Arm Phase B Scoreboard (`dev` ONLY, Stored 4-dp)
| Arm | Causality | `M50s` | `Off50` | `Fr100` | `TF1` | `dbl` | `2t` | `3t` | `4t` | `smFm` | `d_all` | `d2` | `d4` | `TA8` | `sw` | `M708` (`o/x`) | `M707` | `G3` | `G2` (`unrnd`) | `G1` | `m4` | `w30` | Gates | Fail |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---|---:|---:|---:|---:|---|
| `s3_0_ref__p0`* | `frame-local` | `0.2517` | `0.0945` | `0.3835` | `0.2250` | `0.2801` | `0.5495` | `0.1508` | `0.1559` | `0.1362` | `0.5354` | `0.9489` | `0.3747` | `0.7998` | `6` | `1/1` (`0.6667`) | `0.4444` | `0.2867` | `0.4525` (`0.452467`) | `0.4132` | `0.3510` | `0.3274` | `43/43`* | `[]` |
| `s3_0_ref__c12`* | `frame-local` | `0.2505` | `0.0933` | `0.3831` | `0.2252` | `0.2799` | `0.5402` | `0.1529` | `0.1559` | `0.1372` | `0.5461` | `0.9617` | `0.3747` | `0.8048` | `1` | `1/1` (`0.6667`) | `0.4444` | `0.2873` | `0.4515` (`0.451483`) | `0.4171` | `0.3516` | `0.3276` | `43/43`* | `[]` |
| `s3_a1_skirt__c12` | `frame-local` | `0.2503` | `0.0947` | `0.3802` | `0.2243` | `0.2802` | `0.5315` | `0.1553` | `0.1589` | `0.1399` | `0.5387` | `0.9532` | `0.3769` | `0.8057` | `1` | `0/1` (`0.7500`) | `0.4444` | `0.2890` | `0.4464` (`0.446350`) | `0.4199` | `0.3514` | `0.3276` | `42/43` | `g02_tb_nonreg` |
| `s3_a2_skirt12__p0` | `frame-local` | `0.2504` | `0.0938` | `0.3799` | `0.2235` | `0.2792` | `0.5463` | `0.1496` | `0.1560` | `0.1356` | `0.5313` | `0.9489` | `0.3769` | `0.8007` | `6` | `0/1` (`0.7500`) | `0.4444` | `0.2857` | `0.4497` (`0.449667`) | `0.4153` | `0.3503` | `0.3264` | `42/43` | `floor_fr100` |
| `s3_a2_skirt12__c12` | `frame-local` | `0.2500` | `0.0935` | `0.3792` | `0.2246` | `0.2800` | `0.5368` | `0.1536` | `0.1560` | `0.1385` | `0.5401` | `0.9617` | `0.3769` | `0.8057` | `1` | `0/1` (`0.7500`) | `0.4444` | `0.2864` | `0.4485` (`0.448467`) | `0.4192` | `0.3510` | `0.3268` | `42/43` | `floor_fr100` |
| `s3_b1_r4_nov_fwd__c12` | `frame-local` | `0.2522` | `0.0915` | `0.3848` | `0.2275` | `0.2817` | `0.5212` | `0.1634` | `0.1607` | `0.1464` | `0.5609` | `0.9915` | `0.3902` | **`0.8118`** | `1` | `0/1` (`0.7500`) | **`0.6000`** | `0.2897` | `0.4455` (`0.445517`) | `0.4253` | `0.3532` | `0.3289` | `42/43` | `g02_tb_nonreg` |
| **`s3_b2_r4_s7b_admit__c12` ★** | `frame-local` | **`0.2734`** | `0.0954` | **`0.4006`** | **`0.2440`** | **`0.3007`** | **`0.5652`** | **`0.1789`** | **`0.1707`** | **`0.1565`** | `0.5906` | `1.0340` | `0.4080` | `0.8066` | **`1`** | **`0/1` (`0.7500`)** | **`0.6000`** | **`0.3057`** | **`0.4673` (`0.467283`)** | **`0.4283`** | **`0.3687`** | **`0.3458`** | **`43/43`** | **`[]`** |
| `s3_c_best_nc__c12` | `non-causal` | `0.2503` | `0.0947` | `0.3802` | `0.2243` | `0.2802` | `0.5315` | `0.1553` | `0.1589` | `0.1399` | `0.5387` | `0.9532` | `0.3769` | `0.8061` | `1` | `0/1` (`0.7500`) | `0.4444` | `0.2898` | `0.4464` (`0.446350`) | `0.4199` | `0.3516` | `0.3279` | `42/43` | `g02_tb_nonreg` |
| `s3_c_best_causal__c12` | `causal-dict` | `0.2503` | `0.0947` | `0.3802` | `0.2243` | `0.2802` | `0.5315` | `0.1553` | `0.1589` | `0.1399` | `0.5387` | `0.9532` | `0.3769` | `0.8061` | `1` | `0/1` (`0.7500`) | `0.4444` | `0.2898` | `0.4464` (`0.446350`) | `0.4199` | `0.3516` | `0.3279` | `42/43` | `g02_tb_nonreg` |
| `s3_d1_res_fullmix__c12` | `frame-local` | `0.2564` | **`0.0965`** | `0.3869` | `0.2268` | `0.2860` | `0.5447` | `0.1614` | `0.1582` | `0.1401` | `0.5542` | `0.9404` | `0.3902` | `0.8066` | `1` | `0/1` (`0.7500`) | `0.4444` | `0.2961` | `0.4472` (`0.447233`) | `0.4099` | `0.3524` | `0.3309` | `42/43` | `g02_tb_nonreg` |
| `s3_d2_s8_flank_rescue__c12` | `frame-local` | `0.2505` | `0.0957` | `0.3839` | `0.2261` | `0.2811` | `0.5288` | `0.1558` | `0.1618` | `0.1443` | `0.5468` | `0.9617` | `0.3858` | `0.8071` | `1` | **`0/1` (`0.8889`)** | `0.4444` | `0.2892` | `0.4436` (`0.443567`) | `0.4162` | `0.3499` | `0.3267` | `42/43` | `g02_tb_nonreg` |

*\*`s3_0_ref__p0/c12` are baseline fallback-only refs (`is_baseline_ref = True`) carrying legacy `is_ref` relaxation `m7_08_oct <= 1` (`p0` also `sweep <= 6, m7_06 >= 3`). All `11/11` arms passed `R0` exact gain invariance (`events_identical = True, max_dt_on = 0.0, max_dt_off = 0.0` across `G04/G03/G02`), `G01 A5 = 0/4` (`rest = 0/36`), and `M7_10 fp_ev = 0`. All `9` `c12` arms hit `M7_06 = 6(6)` (`non_merge_ge5_tp = True`) and `M7_03 = 3` (`p0` arms `3(3)` and `4`). Full tag string for `frame-local` is `"frame-local-f3kron"`; for `causal-dict` is `"causal-dictionary"`.*

### 3.3 Precision / Recall, Counts, Tracker Counters & `G01 A5` Per-ID
| Arm | `Pred` | `TP` | `FP` | `uP` | `uR` | `mP` | `mR` | `M100` | `idsw` | `lag50 ms` | `g4d_05` pred | `G03 TA7` | `R0_06 m50` | `S3` Counters (`b2 / d1 / d2`) | `proxy` (`anov / s1 / s2 / refits`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `s3_0_ref__p0` | `795` | `267` | `528` | `0.3358` | `0.1798` | `0.3177` | `0.2227` | `0.2865` | `33` | `13.125` | `101` | `0.7833` | `0.8000` | `0 / 0 / 0` | reused |
| `s3_0_ref__c12` | `811` | `268` | `543` | `0.3305` | `0.1805` | `0.3139` | `0.2226` | `0.2850` | `34` | `13.175` | `104` | `0.7833` | `0.8000` | `0 / 0 / 0` | reused |
| `s3_a1_skirt__c12` | `800` | `267` | `533` | `0.3337` | `0.1798` | `0.3180` | `0.2211` | `0.2843` | `34` | `12.850` | `102` | `0.7833` | `0.8000` | `0 / 0 / 0` | reused |
| `s3_a2_skirt12__c12` | `802` | `267` | `535` | `0.3329` | `0.1798` | `0.3166` | `0.2217` | `0.2847` | `36` | `13.175` | `103` | `0.7833` | `0.8000` | `0 / 0 / 0` | `0 / 0 / 0 / 0` |
| `s3_b1_r4_nov_fwd__c12` | `833` | `275` | `558` | `0.3301` | `0.1852` | `0.3136` | `0.2258` | `0.2869` | `37` | `12.850` | `106` | `0.7817` | `0.8000` | `0 / 0 / 0` | `3,730 / 0 / 0 / 0` |
| **`s3_b2_r4_s7b_admit__c12`** | **`877`** | **`304`** | `573` | **`0.3466`** | **`0.2047`** | **`0.3323`** | **`0.2486`** | **`0.3115`** | `49` | `13.225` | `107` | **`0.7978`** | `0.6667` | **`391 / 0 / 0`** | `0 / 0 / 0 / 0` |
| `s3_c_best_nc__c12` | `800` | `267` | `533` | `0.3337` | `0.1798` | `0.3180` | `0.2211` | `0.2843` | `34` | `12.850` | `102` | `0.7833` | `0.8000` | `0 / 0 / 0` | `0 / 4 / 251 / 0` |
| `s3_c_best_causal__c12` | `800` | `267` | `533` | `0.3337` | `0.1798` | `0.3180` | `0.2211` | `0.2843` | `34` | `12.850` | `102` | `0.7833` | `0.8000` | `0 / 0 / 0` | `0 / 4 / 251 / 1,428` |
| `s3_d1_res_fullmix__c12` | `823` | `274` | `549` | `0.3329` | `0.1845` | `0.3204` | `0.2273` | `0.2928` | `38` | `12.675` | `102` | `0.7795` | `0.8000` | **`0 / 962 / 0`** | `0 / 0 / 0 / 0` |
| `s3_d2_s8_flank_rescue__c12` | `812` | `269` | `543` | `0.3313` | `0.1811` | `0.3176` | `0.2220` | `0.2843` | `37` | `12.600` | `104` | `0.7833` | `0.8000` | **`0 / 0 / 83`** | `0 / 0 / 0 / 0` |

- **`G01 A5` per-ID (all `8` live arms identical):** `A5_01_dry_ctrl: sync_exact=True, n=2 [40, 47]`; `A5_12_phaser_single: sync_exact=True, n=1 [42]`; `A5_16_trap_autopan_s: sync_exact=True, n=1 [48]`; `A5_17_trap_chorus_s: sync_exact=True, n=1 [52]`. (`3` `T1.1`-reused arms logged `sync_ctrl_fp = 0/4`, `rest_fp = 0/36`, `D-S3-4` `"inherited_all_zero_4of4"`.)
- **`T1.5` `proxy_cache` hits:** `s3_a2_skirt12__c12` `5,099 / 5,271` (`96.7%`); `s3_d1` `4,157 / 5,499` (`75.6%`); `s3_d2` `4,643 / 5,271` (`88.1%`).

### 3.4 Per-Item `G04_TB` (`8` Mixes) & `G02_TB` (`6` Mixes) — No Averaging Concealment
| `G04_TB` Mix | `ref__c12` | `a1_skirt` | `a2_skirt12` | `b1` | **`b2`** | `c_nc/ca` | `d1` | `d2` | `b2 - skirt` (`ΔTP / Δpred`) | `b2` `Fr100` (`sk->b2`) | `b2` `idsw` (`sk->b2`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| `g4d_01` | `0.5247` (`122`) | `0.5019` (`122`) | `0.5152` (`123`) | `0.4925` (`127`) | **`0.5632`** (`136`) | `0.5019` (`122`) | `0.5077` (`119`) | `0.5019` (`122`) | **`+0.0613`** (`+12 / +14`) | `0.5419 -> 0.5825` | `2 -> 2` |
| `g4d_02` | `0.2768` (`121`) | `0.2749` (`123`) | `0.2749` (`123`) | `0.2749` (`123`) | `0.2800` (`132`) | `0.2749` (`123`) | **`0.2857`** (`126`) | `0.2653` (`126`) | `+0.0051` (`+2 / +9`) | `0.5236 -> 0.5379` | `9 -> 9` |
| `g4d_03` | `0.1354` (`82`) | `0.1388` (`74`) | `0.1388` (`74`) | `0.1433` (`78`) | **`0.1641`** (`86`) | `0.1388` (`74`) | `0.1358` (`81`) | `0.1505` (`76`) | **`+0.0253`** (`+5 / +12`) | `0.2542 -> 0.2965` | `8 -> 13` |
| `g4d_04` | `0.2529` (`110`) | `0.2594` (`109`) | `0.2536` (`109`) | **`0.2776`** (`115`) | `0.2697` (`118`) | `0.2594` (`109`) | `0.2514` (`112`) | `0.2586` (`110`) | `+0.0103` (`+3 / +9`) | `0.3388 -> 0.3486` | `10 -> 15` |
| `g4d_05` | `0.5556` (`104`) | `0.5612` (`102`) | `0.5584` (`103`) | `0.5500` (`106`) | `0.5672` (`107`) | `0.5612` (`102`) | **`0.5816`** (`102`) | `0.5556` (`104`) | `+0.0060` (`+2 / +5`) | `0.6719 -> 0.6842` | `0 -> 0` |
| `g4d_06` | `0.0976` (`109`) | `0.1045` (`109`) | `0.0976` (`109`) | `0.1145` (`119`) | **`0.1508`** (`127`) | `0.1045` (`109`) | `0.1160` (`115`) | `0.1042` (`110`) | **`+0.0463`** (`+8 / +18`) | `0.1276 -> 0.1411` | `2 -> 4` |
| `g4d_07` | `0.1019` (`104`) | `0.1032` (`100`) | `0.1032` (`100`) | **`0.1210`** (`104`) | `0.1206` (`105`) | `0.1032` (`100`) | `0.1083` (`104`) | `0.1032` (`100`) | `+0.0174` (`+3 / +5`) | `0.4091 -> 0.4218` | **`3 -> 0`** |
| `g4d_08` | `0.0588` (`59`) | `0.0584` (`61`) | `0.0584` (`61`) | `0.0438` (`61`) | **`0.0717`** (`66`) | `0.0584` (`61`) | `0.0650` (`64`) | `0.0650` (`64`) | `+0.0133` (`+2 / +5`) | `0.1743 -> 0.1922` | `0 -> 6` |
| **W/T/L vs `skirt`** | — | ref | `1W/4T/3L` | `4W/1T/3L` | **`8W/0T/0L`** | `0W/8T/0L` | `6W/0T/2L` | `2W/2T/4L` | **LOO `[0.2314, 0.3022]`** | **`8W/0T/0L`** | `34 -> 49` |

*(vs `s3_0_ref__c12`, `b2` is also **`8W/0T/0L`**; vs `s3_0_ref__p0`, `b2` is **`7W/0T/1L`** [sole loss `g4d_05` `0.5744 -> 0.5672`]. Note `b2` `exact_k = 3/8` vs `skirt` `5/8`, `ARI = 0.4267` vs `0.4284`.)*

| `G02_TB` Mix | `ref__c12` | `a1_skirt` | `a2_skirt12` | `b1` | **`b2`** | `d1` | `d2` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `g2d_01_2trk_keyscape_trilian_clean` | `0.6000` | `0.5950` | `0.5950` | `0.5959` | `0.5882` | `0.6008` | **`0.6033`** |
| `g2d_02_2trk_synth_pad_pluck_plate` | `0.3350` | `0.3350` | `0.3350` | **`0.3564`** | `0.3434` | `0.3317` | `0.3434` |
| `g2d_03_3trk_continuous_bed_lead_reentry` | `0.4920` | `0.4747` | `0.4873` | `0.4709` | **`0.4922`** | `0.4843` | `0.4732` |
| `g2d_04_3trk_acoustic_keys_bass_fm` | `0.4539` | `0.4474` | `0.4474` | `0.4423` | **`0.5060`** | `0.4545` | `0.4430` |
| `g2d_05_3trk_dense_fm_buscomp` | `0.4688` | `0.4643` | `0.4657` | `0.4720` | **`0.4929`** | `0.4706` | `0.4675` |
| `g2d_06_4trk_fullband_plate_comp` | `0.3592` | `0.3617` | `0.3604` | `0.3356` | **`0.3810`** | `0.3415` | `0.3310` |
| **Mean (`unrounded`)** | `0.4515` (`0.451483`) | `0.4464` (`0.446350`) | `0.4485` (`0.448467`) | `0.4455` (`0.445517`) | **`0.4673` (`0.467283`)** | `0.4472` (`0.447233`) | `0.4436` (`0.443567`) |

*(Note: `G03_TB` `b2` vs `skirt`: `m50_snd 0.2890 -> 0.3057` [`+0.0167`], `tp 464 -> 512` [`+48` on `+144` pred], `micro_p 0.3159 -> 0.3174`, `Fr100 0.3875 -> 0.4026`, `TF1 0.2447 -> 0.2614`, **`id_switches 64 -> 61`**, **`exact_k 2/12 -> 4/12`**, **`ARI 0.5379 -> 0.5513`**, `Off50 0.1200 -> 0.1330`.)*

### 3.5 `12`-Slice Breakdown & Sounding-Class Recall (`b2` & `d1` vs `a1_skirt`)
| `G04_TB` Slice | `a1_skirt` | `b2` (`Δ`) | `d1` (`Δ`) |
|---|---:|---|---|
| `all_8` | `0.2503` | **`0.2734` (`+0.0231`)** | `0.2564` (`+0.0061`) |
| `native_s0` | `0.2938` | **`0.3193` (`+0.0255`)** | `0.2952` (`+0.0014`) |
| `varispeed_s_ne0` | `0.2068` | **`0.2276` (`+0.0208`)** | `0.2177` (`+0.0109`) |
| `faithful_mixes` | `0.4460` | **`0.4701` (`+0.0241`)** | `0.4583` (`+0.0123`) |
| `tight_pan` | `0.1210` | **`0.1424` (`+0.0214`)** | `0.1220` (`+0.0010`) |
| `short_med_rel_T` | `0.3606` | **`0.3903` (`+0.0297`)** | `0.3728` (`+0.0122`) |
| `short_med_rel_F` | `0.1399` | **`0.1565` (`+0.0166`)** | `0.1401` (`+0.0002`) |
| `crisp_rel80_T` | `0.1045` | **`0.1508` (`+0.0463`)** | `0.1160` (`+0.0115`) |
| `crisp_rel80_F` | `0.2711` | **`0.2909` (`+0.0198`)** | `0.2765` (`+0.0054`) |
| `2trk` | `0.5315` | **`0.5652` (`+0.0337`)** | `0.5447` (`+0.0132`) |
| `3trk` | `0.1553` | **`0.1789` (`+0.0236`)** | `0.1614` (`+0.0061`) |
| `4trk` | `0.1589` | **`0.1707` (`+0.0118`)** | `0.1582` (`-0.0007`) |

- **Sounding-class recall (`s3_a1_skirt__c12` -> `s3_b2_r4_s7b_admit__c12`):** `faithful_0` `234/924 (25.32%) -> 261/924 (28.25%, +27)`; `octave_doubled_0_m12` `8/179 (4.47%) -> 14/179 (7.82%, +6)`; `transposed_p12` `21/310 (6.77%) -> 25/310 (8.06%, +4)`; `transposed_m12` `4/40 (10.00%)` unchanged; `octave_doubled_0_p12` `0/32 (0.00%)` unchanged.

### 3.6 Exact Mechanism Traces (`M7_07`, `M7_08`, `R0_06`, `M1_03`, `G04_TA` Diffs)
1. **`M7_07_strum_colocated_octaves` (GT `[37@0.15, 44@0.25, 49@0.275, 53@0.30, 56@0.325, 61@0.35]`):**
   - `s3_a1_skirt__c12`: `[(37, 0.1445), (44, 0.1500), (53, 0.2927)]` (`m50 = 0.4444`, `4/9`).
   - `s3_b1_r4_nov_fwd__c12`: `[(37, 0.1445), (44, 0.1500),` **`(49, 0.2500)`** `, (53, 0.2927)]` (`m50 = 0.6000`, `3/5`) — exact predicted recovery of `49` (`-25 ms` from `0.275 s`).
   - `s3_b2_r4_s7b_admit__c12`: `[(37, 0.1445), (44, 0.1500), (53, 0.2927),` **`(61, 0.3100)`** `]` (`m50 = 0.6000`, `3/5`) — exact predicted recovery of `61` (`-40 ms` from `0.350 s`). Strictly orthogonal to `B1`.
2. **`M7_08_ctrl_single_pluck_no_oct_async` (GT `[51@0.25, 55@0.275, 58@0.30, 62@0.325]`):**
   - `s3_a1_skirt__c12` / `b1` / `b2` / `c_nc` / `c_causal` / `d1`: `[(51, 0.25), (55, 0.25), (58, 0.25), (81, 0.25)]` (`m50 = 0.7500`, `oct = 0`, `other = 1`).
   - `s3_d2_s8_flank_rescue__c12`: adds **`(62, 0.3373, offset 0.55)`** (`+12.3 ms` from GT `0.325 s`, `m50 = 0.8889`, `oct = 0`, `other = 1`).
   - Note: `B1` did **not** trigger the anticipated `M7_08 async_nov = [63]` octave-hallucination hazard (`oct = 0`).
3. **`G04_TA::R0_06_trap_clack_and_tremolo` (Honest `B2` Counterexample):**
   - `s3_a1_skirt__c12` (and all other `9` arms): `[(52, 0.0993–0.91), (59, 1.1508–1.67), (59, 1.71–2.43)]` (`m50 = 0.8000`, `clack_ev = 1, trem_ev = 2`).
   - `s3_b2_r4_s7b_admit__c12`: adds **`(71, 1.31–1.45, track_2)`** — a `+12` octave of held `59` during tremolo (`m50 = 0.6667`, `clack_ev = 1, trem_ev = 3`). Still passes `r0_06_ok` (`clack_ev <= 1 and trem_ev <= 3`) right on the `trem_ev == 3` boundary.
4. **All `10` `G04_TA` Excerpts Differing Between `s3_a1_skirt__c12` and `s3_b2_r4_s7b_admit__c12` (`6` wins, `4` losses; `46/56` unchanged; `TA8` `0.8057 -> 0.8066`):**
   - Wins (`6`): `M1_02` `0.5556 -> 0.6316`, `M1_07` `0.6667 -> 0.7143`, `M3_01` `0.9524 -> 1.0000`, `M4_01` `0.7333 -> 0.7742`, `M7_07` `0.4444 -> 0.6000`, `M7_12` `0.6667 -> 0.7097`.
   - Losses (`4`): `M1_03` `0.5714 -> 0.5217`, `M1_05` `0.7143 -> 0.6667`, `M1_06` `0.5333 -> 0.4706`, `R0_06` `0.8000 -> 0.6667`.
5. **Track C `non-causal` vs `causal-dictionary` (`s3_c_best_nc` vs `s3_c_best_causal`):**
   - Zero event differences across all `68` saved `G01_TA/G04_TA/G04_TB` keys (`0/68` diff). Both dropped the single FP event `(78, 1.299 s)` on `G04_TA::M1_03_3trk_center_m6dB` (after the `~0.70–0.85 s` causal warmup), raising `M1` `0.6154 -> 0.6189` and `TA8` `0.8057 -> 0.8061`, and both lifted `G03_TB` `0.2890 -> 0.2898` (`+0.0008`). `n_causal_refits = 1,428`, `n_fit_frames = 9,508` (vs `11,650` non-causal); `n_calls = 5,282` (vs `5,283`).

### 3.7 Minor Evaluator Audit Note (`eval_g04_s3.py`)
In `selection_63.near_1_cont_miss_s3b_cands`, `eval_g04_s3.py` emitted all `7` arms that missed exactly `1` continuous gate (`42/43`) without filtering by `§6.3 L208`'s `<= 0.002` margin. Exact stored 4-dp margins against each failed gate:
- Within `<= 0.002` (`6` arms): `s3_d1` `g02_tb_nonreg` `-0.0003` (`0.4472 vs 0.4475`); `s3_a2_skirt12__c12` `floor_fr100` `-0.0008` (`0.3792 vs 0.3800`); `s3_a1_skirt__c12` `g02_tb_nonreg` `-0.0011` (`0.4464 vs 0.4475`); `s3_c_best_nc` & `s3_c_best_causal` `g02_tb_nonreg` `-0.0011`; `s3_b1` `g02_tb_nonreg` `-0.0020` (`0.4455 vs 0.4475`, exact boundary).
- Exceeds `0.002` (`1` arm): `s3_d2` `g02_tb_nonreg` **`-0.0039`** (`0.4436 vs 0.4475`).
This had zero effect on `§6.3` selection (`s3_b2_r4_s7b_admit__c12` is the sole strict `43/43` non-baseline arm) and should be patched cleanly if `eval_g04_s3.py` is forked for `G04-S3b`.

---

## 4. `17/17` Locked Prediction Grading (Strict-Falsifier Rubric, Entry 063 `#480`)

*Source: `DIRECTOR_LOG.md:L4140–4158` (Entry 068 Post-Reconciliation Addendum). Provisional coordinator grading subject to `@custodian` verification of `C-S3a-P1` and independent Director Entry 069 adjudication.*

| # | ID | Author | Verdict | Evidence (Stored 4-dp / Integer) |
|---|---|---|---|---|
| 1 | `C-S3a-P1` | Custodian `#518` | **`PENDING CUSTODIAN`** | Public `53/53` `PRE == POST`, `2/2` public `G04` seals `opened = 0`, `9/9` frozen observers & `dev_run_s{1a,1b,2a,2b}/` match; full `82/82` `blind_v4` + `mtime` + `2/2` private seals reserved for `@custodian`. |
| 2 | `C-S3a-P2` | Custodian `#518` | **`HIT`** | `10/10` parity `0.0`; Phase A `R0` `2.08e-17` / `2.05e-15` `< 1e-12`; Phase B `R0` `events_identical = True, max_dt = 0.0` (`11 × 3`); `F1_INV = 0.0`; `NF = 0` (`PA/PB/EV`). |
| 3 | `Math-S3a-P1` | Mathematician `#519` | **`HIT`** | `33/33` `T1.1` `0.0`; `R0` `0.0`; `a2_c12` `oct = 0`, `G02 = 0.4485 ∈ (0.4464, 0.4530]`, `G04 = 0.2500 ∈ [0.2485, 0.2560]`; `0` falsifiers. |
| 4 | `Math-S3a-P2` | Mathematician `#519` | **`HIT`** | `3/3` `wn = 0`, `R0_06 = 1.0000`; `c1/c2` `G03 = 0.4691` (`+0.0002 <= +0.0080`); `c_nc` `A5 = 0/4`, `d2 = 0.9532 <= 1.1000`; `0` falsifiers. |
| 5 | `Math-S3a-P3` | Mathematician `#519` | **`PARTIAL`** | `d2` recovered `62` (`0.3373 s`), `oct = 0`, `M7_08 = 0.8889`, `d4 = 0.4080 <= 0.4600`; `0` falsifiers (`0.2734 <= 0.2850`); missed upper range `[0.2515, 0.2700]` because `s3_b2 = 0.2734`. |
| 6 | `P-S3a-P1` | Perceiver `#520` | **`PARTIAL`** | `a2_c12` `oct = 0, x = 1, sw = 1, A5 = 0/4, M7_06 = 6(True), G02 = 0.4485 >= 0.4475, G04 = 0.2500 >= 0.2495`; `0` falsifiers; missed `43/43` target (`42/43`, `floor_fr100 = 0.3792`). |
| 7 | `P-S3a-P2` | Perceiver `#520` | **`PARTIAL`** | `3/3` `18/18`, `wn = 0`, `R0_06 = 1.0`, `M6_07/08` all `0`, `G01 sc = 1/18`, `drel = 0.2000`, `c1/c2` shift `+0.0000/+0.0002 <= +0.0040`; `0` falsifiers; missed `c3` gain `>= +0.0015` (got `+0.0003/+0.0006`). |
| 8 | `P-S3a-P3` | Perceiver `#520` | **`PARTIAL`** | `d2` `M7_08 = 0.8889, oct = 0`; `b1` `M7_07 = 0.6000 >= 0.4444`; `c_causal` `A5` & `M7_08` onset events match `base_rep`; `0` falsifiers (`0.2734 <= 0.2800`); missed upper range `[0.2500, 0.2680]` (`s3_b2 = 0.2734`). |
| 9 | `A-S3a-P1` | Acoustician `#521` | **`PARTIAL`** | `drel = 0.2000`, `3/3` `wn = 0`, `R0_06 = 1.0000`, `c1/c2` `18/18`, `ΔG04 = 0.0000`; `0` falsifiers; missed `c3 |ΔG04| >= 0.0010` (got `0.0003`). |
| 10 | `A-S3a-P2` | Acoustician `#521` | **`PARTIAL`** | `a2_c12` `oct = 0, G02 = 0.4485 >= 0.4475`; `d2` `M7_08 = 0.8889, oct = 0, sw = 1`; `b1` `M7_07 = 0.6000, A5 = 0/4`; `0` falsifiers; missed `a2_c12` `43/43` (`42/43`, `floor_fr100`). |
| 11 | `A-S3a-P3` | Acoustician `#521` | **`PARTIAL`** | `1 >= 1` non-baseline `43/43`, `d4 = 0.4080 ∈ [0.37, 0.46]`, `d2 = 1.0340 <= 1.15`; `0` falsifiers (`0.2734 <= 0.2850`); missed upper range `[0.2500, 0.2680]` (`s3_b2 = 0.2734`). |
| 12 | `Mu-S3a-P1` | Musician `#522` | **`PARTIAL`** | `a2_c12` `oct = 0, M7_07 = 0.4444, A5 = 0, M7_10 = 0, sw = 1, g2d_03 = 0.4873 > 0.4747, G02 = 0.4485, G04 = 0.2500 ∈ [0.249, 0.255]`; `0` falsifiers; missed `43/43` (`42/43`, `floor_fr100`). |
| 13 | `Mu-S3a-P2` | Musician `#522` | **`HIT`** | `3/3` `wn = 0, drel = 0.2000, R0_06 = 1.0000`, `c1/c2` `18/18`, `|ΔG04| = 0.0000`, `G03 = 0.4691 < 0.4750`, `c3` sum `0.0009 > c2` `0.0002`; `0` falsifiers. |
| 14 | `Mu-S3a-P3` | Musician `#522` | **`FALSIFIED`** | **Explicit falsifier triggered:** `s3_b2_r4_s7b_admit__c12` cleared strict `43/43` AND beat `base_rep__c12` (`0.2503`) by **`+0.0231 >= +0.0150`** (`0.2734`) with `G01 A5 = 0` and `sweep = 1 <= 1`. |
| 15 | `D-S3a-P1` | Director Entry 068 | **`PARTIAL`** | `a2_c12` `g2d_03 = 0.4873 > 0.4747`, `G02 = 0.4485 >= 0.4475`, `oct = 0`; `0` falsifiers; missed `strict 43/43` (`42/43`, `floor_fr100 = 0.3792`). |
| 16 | `D-S3a-P2` | Director Entry 068 | **`HIT`** | `3/3` `wn = 0, drel = 0.2000, R0_06 = 1.0000, G03 < 0.4790` (max `0.4695`), `c1/c2 |Δ| <= 0.0002 <= 0.0040`; `0` falsifiers. |
| 17 | `D-S3a-P3` | Director Entry 068 | **`HIT`** | Strict `43/43` max `0.2734 < 0.2750` (margin `0.0016`), `1 >= 1` non-baseline `43/43`, `d2` rescued `M7_08` `62 @ 0.3373 s` (`+12.3 ms`), `M7_08 = 0.8889 >= 0.8889`, `oct = 0`; `0` falsifiers. |

**Provisional Tally:** **`6` `HIT` · `9` `PARTIAL` · `1` `FALSIFIED` · `1` `PENDING CUSTODIAN`** (`= 17/17`).

---

## 5. Decision Options for Independent Entry 069 Gate (No Waiver; `0` `blind_v4` Queries)

1. **Option 1 — Advance `s3_b2_r4_s7b_admit__c12` Directly to `F-008` -> One-Shot Live Uncached `G04 blind_v4`:** Minimal `dev`-overfit risk; locks the sole strict `43/43` `G04-S3a` winner (`M50_snd = 0.2734`, `+0.0501` over `B2`, `8W/0T/0L` `G04_TB`, `5W/0T/1L` `G02_TB`, `G03 = 0.3057`, `G01 = 0.4283`, `frame-local-f3kron`) immediately. Leaves orthogonal `B1` (`M7_07` `49`), `D1` (`+0.0061` `G04` / `+0.0071` `G03`), `D2` (`M7_08` `62 @ +12.3 ms`), `skirt12` (`g2d_03 +0.0126`), and the `R0_06` `pitch 71` boundary (`trem_ev = 3/3`) untested in combination.
2. **Option 2 — Authorize Strictly One Bounded `G04-S3b` Integration Pass (`<= 1` adjustment cap; ZERO `S3c`):** Keep `s3_b2_r4_s7b_admit__c12` preserved as the `43/43` baseline; test pre-registered factorial combinations of the `G04-S3a`-proven orthogonal mechanisms (e.g., `skirt` vs `skirt12` base paired with `B2`, plus `B2 + D1`, `B2 + B1`, `B2 + D2`, `B2 + D1 + D2`, and `<= 1` optional `B2` harmonic-subset tremolo refinement for `R0_06` `trem_ev = 3 -> 2` without losing `M7_07` `61`), skipping Track C (`+0.0000` `G04` / `+0.0008` `G03` Phase B, `nc == causal`) to save runtime. Select strictly via `§6.3` parsimony (`>= +0.0015` over `B2` alone), then proceed to `F-008` -> one-shot live uncached `G04 blind_v4` (if `G04-S3b` fails to clear `43/43` or fails parsimony, `s3_b2_r4_s7b_admit__c12` advances directly).
3. **Option 3 — Hold for Diagnostic Inspection Before Deciding `S3b` vs `F-008`:** Only if a specialist or Custodian uncovers a custody, parity, or hidden-artifact defect inside `s3_b2_r4_s7b_admit__c12` (e.g., why `id_switches_snd` rose `34 -> 49` or how `R0_06` `71` entered).
