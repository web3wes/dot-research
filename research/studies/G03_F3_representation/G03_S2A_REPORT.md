# `G03-S2a` Final Report & `G03-S2` Closure (`PASS · 22/22 Gates`, Zero `S2b` Loop · `R71-Branch-G`)

- **Date:** `2026-12-17 13:57 UTC`
- **Status:** `G03-S2a COMPLETE — SUBMITTED FOR ENTRY 058 CLOSURE (PASS 22/22, ZERO S2b LOOP) & F-007 PRE-BLIND LOCK AUTHORIZATION (dev ONLY; blind_v3_queries_opened == 0)`
- **Authority:** `DIRECTOR_LOG.md` Entry 057 (`#418`, unanimous `5/5` `AUTO-GO S2a`), `G03_S2_PROTOCOL.md` (`12,171 B`, `8fc5d46f79896172236695064a20ffac625b0bb8d09a18a5c70e1db50d5aa114`).
- **Anti-Loop Cap:** `1` adjustment was allowed (`S2a -> S2b`), **`0` used** — **`g3s2_f3_frame_d15` cleared `22/22` pre-registered `dev` gates (`11/11` lift, `5/5` safety, `6/6` cross-suite shield) on the very first run!**

---

## 1. Custody, Integrity & Exact SHA-256 Receipts

- **Observer Wrapper (Candidate Frozen `G03` Unified Wrapper):** `studies/G03_F3_representation/g03_s2_observer.py` (`53,698 B`, `sha256=cf905d6e3500aee690847aa878335b3ae88919eb60bcf79e2214e5e13e661154`) — `AST top_expr=[]`, `priv=False`, `bad_load=[]`, **`17/17` `--selftest` PASS** (`25.76 s`, incl. non-vacuous `T16` `+D` rescue & clamp `d_added=1`, `0.5×/2×/100×` `dt=0.0e+00 ARI=1.000`, `0.0` exact Stokes-cone no-op on valid `v6` & `rel_deg0=4.08e-17` on off-cone `v6`).
- **Evaluator:** `studies/G03_F3_representation/eval_g03_s2.py` (`48,458 B`, `sha256=dae37b9516489a0000429de93054240c54d34b85520338f451d883af54a43644`) — `AST top_expr=[]`, `priv=False`, `bad_load=[]`, `EXIT=0`, **`684.51 s`** (`152` items: `22` long / `130` short, `15` CPU workers, `BLAS=1`, `python -I -B`, native `cal441` across all `44.1 kHz` suites, fresh per-arm `s3a_cache={}`).
- **Results JSON:** `studies/G03_F3_representation/dev_run_s2a/g03_s2a_results.json` (`193,417 B`, `sha256=50b8b3283faeb2c98870cb26ce487d687c9d2f8323f131e99c88b83d7af8aa05`).
- **Events JSON:** `studies/G03_F3_representation/dev_run_s2a/g03_s2a_events.json` (`1,470,183 B`, `sha256=db84c8eb4aeba9de26c26d1c7c67e449f4f251ddb8aac043802ef529aa11dfb6`).
- **Protocol & `#327` Sync:** `G03_S2_PROTOCOL.md` (`8fc5d46f...`), `LEARNINGS.md` (`86,800 B`, `51e577e3...`), `RESEARCH_SNAPSHOT.md` (`28,956 B`, `cb34a858...`).
- **Custody & Parity (`ALL EXACT`):**
  - **`phase0b_b2_parity`:** `{'all12_m50_snd_diff': 0.0, 'all12_off50_snd_diff': 0.0, 'all12_fr100_snd_diff': 0.0, 'all12_track_f1_snd_diff': 0.0, 'faith_m50_snd_diff': 0.0, 'sw_diff': 0, 'ta7_diff': 0.0, 'rest_diff': 0}` (bit-exact `0.0` vs Phase 0b `b2_c1v2_d15`!).
  - **`11/11` tracked SHAs `PRE == POST`:** all `6` frozen parents (`B1 8a042700`, `S1b c659c0b3`, `S2b cc7f49fa`, `S3a 4fcab754`, `S3b 552908cc`, `G03_S1 2b8cf03a`), `g03_s2_observer.py`, `eval_g03_s2.py`, `G03_S2_PROTOCOL.md`, and both untouched `G03` seal receipts (`01a19524`, `242b17c4`).
  - `f1_max_inv_delta = 0.0`, `same_pitch_overlaps = 0` on **every** arm, `0` non-finite, `blind_v3_queries_opened = 0`, `enrollment_files_touched = 0`, `bank_files_touched = 0`, `C:` free **`86.522 GB`** dec (`>= 10.0 GB`).
- **Runtime Note:** `g3s2_f3_frame_d15` ran **faster** than frozen `b2_c1v2_d15` on `22/22` `Tier B` mixes (e.g., `g3d_05: 71.19 s vs 103.11 s`, `g3d_11: 109.33 s vs 140.18 s`, `gt_11: 110.42 s vs 155.35 s`).

---

## 2. Full `6`-Arm `G03-S2a` Summary (`6` Suites, `152` Items)

| Arm | `M50_snd` | `faith6` | `fRec` | `M50_raw` | `M50_oct` | `Off50s` | `Fr100s` | `TF1s` (`sw`, `k`) | `dens [min,max]` | `TA7` (`M1` / `M6`) | `G3rst` | `R0` | `M6_78` | `G2s` / `G2r` (`TF1`) | `G1tb` (`A5sc`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `b2_c1v2_d15` *(ref)* | `0.2630` | `0.3007` | `0.2139` | `0.2350` | `0.4157` | `0.1053` | `0.3687` | `0.2217` (`62`, `4/12`) | `0.975 [0.528,1.776]` | `0.7645` (`0.5348`/`0.8381`) | `0/54` | `True` | `0/0` | `0.3960`/`0.2963` (`0.2839`) | `0.4114` (`0`) |
| `b2_c1v2_no_async_d15` *`[DIAG]`* | `0.2618` | `0.3046` | `0.2138` | `0.2336` | `0.4122` | `0.1078` | `0.3654` | `0.2211` (`65`, `4/12`) | `0.925 [0.497,1.701]` | `0.7704` (`0.5649`/`0.8298`) | `0/54` | `True` | `0/0` | `0.3993`/`0.2876` (`0.2691`) | `0.4141` (`0`) |
| **`g3s2_f3_frame_d15` *(SELECTED)*** | **`0.2867`** | **`0.3392`** | **`0.2296`** | **`0.2590`** | **`0.4325`** | **`0.1149`** | **`0.3851`** | **`0.2424`** (`67`, **`6/12`**) | **`0.883 [0.492,1.478]`** | **`0.7833`** (**`0.6275`**/`0.8469`) | **`0/54`** | **`True`** | **`0/0`** | **`0.4525`/`0.3228` (`0.3052`)** | **`0.4132` (`0`)** |
| `g3s2_f3_frame_ild` *`[DIAG]`* | `0.2867` | `0.3392` | `0.2296` | `0.2590` | `0.4325` | `0.1149` | `0.3851` | `0.2414` (`54`, `6/12`) | `0.883 [0.492,1.478]` | `0.7833` (`0.6275`/`0.8469`) | `0/54` | `True` | `0/0` | `0.4525`/`0.3228` (`0.3064`) | `0.4132` (`-`) |
| `g3s2_f3_song_d15` *(+D)* | `0.2866` | `0.3385` | `0.2307` | `0.2632` | `0.4317` | `0.1157` | `0.3894` | `0.2421` (`64`, `6/12`) | `0.912 [0.497,1.597]` | `0.7811` (`0.6224`/`0.8645`) | `0/54` | `True` | `0/0` | `0.4524`/`0.3230` (`0.3045`) | `0.4159` (`0`) |
| `g3s2_f3_song_ild` *`[DIAG]`* | `0.2866` | `0.3385` | `0.2307` | `0.2632` | `0.4317` | `0.1157` | `0.3894` | `0.2445` (`64`, `7/12`) | `0.912 [0.497,1.597]` | `0.7811` (`0.6224`/`0.8645`) | `0/54` | `True` | `0/0` | `0.4524`/`0.3230` (`0.3045`) | `0.4159` (`-`) |

- **Additional `all_12` columns (`b2_c1v2_d15` -> `g3s2_f3_frame_d15`):** `M100_snd 0.3097 -> 0.3297 (+0.0200)`, `M50_snd_dbl 0.2951 -> 0.3193 (+0.0242)`, `ARI_snd 0.5062 -> 0.5386 (+0.0324)`, `mean_k_hat 2.50 -> 2.58`, `total_pred 1,552 -> 1,416 (−136 events, total_gt = 1,745)`.
- **Paired W/T/L (`G03 Tier B all_12 M50_snd`):**
  - `g3s2_f3_frame_d15` vs `b2_c1v2_d15`: **`10/0/2` (`p₁ = 0.019287`)** — wins **`6/6` `faithful_mixes`** (`g3d_03/04/06/07/08/10`)!
  - `g3s2_f3_frame_d15` vs `b2_c1v2_no_async_d15`: **`10/0/2` (`p₁ = 0.019287`)**, **`+0.0249`** (`0.2867` vs `0.2618`)!
  - `g3s2_f3_song_d15` vs `g3s2_f3_frame_d15`: `4/2/6` (`p₁ = 0.828125`), `−0.0001`.
- **`10/10` `G03 Tier B` slices strictly UP (`b2_c1v2_d15` -> `g3s2_f3_frame_d15`):**
  - `all_12`: `0.2630 -> 0.2867 (+0.0237)` | `native_s0`: `0.3005 -> 0.3333 (+0.0328)` | `varispeed_s_ne0`: `0.2256 -> 0.2401 (+0.0145)` | `native_excl_arch5`: `0.3248 -> 0.3536 (+0.0288)` | `varispeed_excl_arch5`: `0.2432 -> 0.2577 (+0.0145)` | `faithful_mixes`: `0.3007 -> 0.3392 (+0.0385)` | `tight_pan`: `0.1373 -> 0.1524 (+0.0151)` | `2trk`: `0.2919 -> 0.2955 (+0.0036)` | `3trk`: `0.2723 -> 0.3101 (+0.0378)` | `4trk`: `0.1776 -> 0.1989 (+0.0213)`.
- **Per-mix `G03 Tier B` (`b2` -> `frame`):**
  - `g3d_01`: `0.2707 -> 0.2661 (−0.0046)` *(na=`0.2283`; P `0.2366->0.2417`, R `0.3163->0.2959`, TF1 `0.227->0.266`, `k 3->2/2`)*
  - `g3d_02`: `0.3874 -> 0.3892 (+0.0018)` | `g3d_03 [F]`: `0.2935 -> 0.3446 (+0.0511)` | `g3d_04 [F]`: `0.4566 -> 0.5133 (+0.0567, TF1 0.500)` | `g3d_05`: `0.1792 -> 0.2317 (+0.0525)` | `g3d_06 [F]`: `0.2157 -> 0.2549 (+0.0392, k 2->4/4)` | `g3d_07 [F]`: `0.4771 -> 0.4906 (+0.0135)` | `g3d_08 [F]`: `0.0323 -> 0.0361 (+0.0038, dens 1.776->1.478)` | `g3d_09`: `0.2383 -> 0.2230 (−0.0153)` *(na=`0.2296`, P `0.2821->0.2752`, R `0.2062->0.1875`)* | `g3d_10 [F]`: `0.3289 -> 0.3958 (+0.0669)` | `g3d_11`: `0.1373 -> 0.1524 (+0.0151)` | `g3d_12`: `0.1395 -> 0.1429 (+0.0034)`.
- **Cross-Suite `G02` & `G01` Shield (`b2` -> `frame`):**
  - **`G02 Tier B dev` (`6/6` wins on `M50_snd`!):** `0.3960 -> 0.4525 (+0.0565)` (`g2d_01 0.5425->0.5923`, `g2d_02 0.3184->0.3402`, **`g2d_03 0.3654->0.4935 [+0.1281!]`**, `g2d_04 0.3824->0.4570`, `g2d_05 0.4307->0.4688`, `g2d_06 0.3368->0.3630`); `M50_raw 0.2963 -> 0.3228 (+0.0265)`; `Off50_raw 0.1555 -> 0.1709 (+0.0154)`; `Fr100_raw 0.3976 -> 0.4224 (+0.0248)`; `TrackF1 0.2839 -> 0.3052 (+0.0213)`.
  - **`G02 Tier A dev` (`36`):** `m50 0.7679 -> 0.7732 (+0.0053)`, `rest = 0/54`, `R0_01 == R0_02` exact (`n=2`, verified directly from `g03_s2a_events.json`).
  - **`G01 Tier A shield` (`50`):** `A3 0.6186 -> 0.6291 (+0.0105)`, `A4 0.7741 -> 0.8026 (+0.0285)`, `A5 sync 0.9429 -> 0.9714 (+0.0285, 0/4 ctrl FP, 0/36 rest)`. *(Honest minor dips: `A5 cont 1.0000 -> 0.9697`, `A6b 0.7486 -> 0.7238`.)*
  - **`G01 Tier B dev` (`4`, native `cal441`):** `0.4114 -> 0.4132 (+0.0018)` (`gt_01 0.6409->0.6648`, `gt_02 0.4354->0.4170`, `gt_06 0.3050->0.3007`, `gt_11 0.2644->0.2704`), `Off50 0.0573 -> 0.0588`, `Fr100 0.4239 -> 0.4317`, `TrackF1 0.2699 -> 0.2689`. *(Note: legacy `cal441_g01` gave `B2 = 0.4106`; native `cal441` gave `B2 = 0.4114` and `frame = 0.4132`.)*
- **`G03 Tier A` (`44`) Key Controls & `M6` (`b2` -> `frame`):**
  - **`8/8` tiers `>= b2`:** `M1 0.5348 -> 0.6275 (+0.0927!)`, `M2 0.8040 -> 0.8040`, `M3 0.8783 -> 0.8947 (+0.0164)`, `M4 0.5280 -> 0.5416 (+0.0136)`, `M4_DIAG 0.5000 -> 0.5000`, `M5 1.0000 -> 1.0000`, `M6 0.8381 -> 0.8469 (+0.0088)`, `R0 0.7682 -> 0.7682`.
  - `M1_08_ctrl`: `0.2667 (10/5, fp=8) -> 0.3077 (8/5, fp=6)` (improved!). `M2_04_ctrl`: `0.5000 (2/2)` (tied). `M3_05_ctrl`: **`1.0000 (6/6, k_hat=1)`**. `R0_06`: `0.6667 (clack=1, trem=3)` (exact tie with `b2`). `R0_01 == R0_02`: **`events_identical=True, tracks_exact=True, track_partition_ari=1.0, max_dt_on=0.0, max_dt_off=0.0`**. `M6_07/08`: **`0/0` octave hallucinations**. `M6_01`: `0.3636 -> 0.5000`; `M6_06`: `0.9412 -> 0.8750` (note `no_async` also dropped `M6_06` to `0.8750`).

---

## 3. Three Decisive Scientific & Engineering Findings

1. **`v6_res` Stokes-Cone Projection (`#416` catch) fired 1-for-1 on EVERY residual call:** Across `152` items, `f3_proxy` logged `n_calls = 3,749`, **`n_v6_proj_calls = 811` (`342,202` bands)** — **exact 1-for-1** with **`n_max_poly_overrides = 811`** (on `G03_TB`: `366/366`, `151,359` bands!). Without `@musician`'s Entry 057 catch, all `811` residual-pass `S_res` calls would have fed off-cone `v6_res` into `compute_coprime_anchor`.
2. **Dropping `async_*` was NOT a material confound (`b2_c1v2_no_async_d15`):** Stripping `async_novelty`/`async_sub_witness` shifted `B2` only **`−0.0012`** on `G03_TB M50_snd` (`0.2630 -> 0.2618`, `7/0/5`), actually *raised* `M50_faithful` (`0.3007 -> 0.3046`), `M1` (`0.5348 -> 0.5649`), `M1_08_ctrl` (`0.2667 -> 0.4000`, `fp 8->3`), `TA7` (`0.7645 -> 0.7704`), `G02_TB snd` (`0.3960 -> 0.3993`), and `G01_TB` (`0.4114 -> 0.4141`), while dipping `M6_06` (`0.9412 -> 0.8750`) and `g3d_01` (`0.2707 -> 0.2283`). Therefore `F3`'s closed-loop gain (`+0.0237` vs `b2`, **`+0.0249` vs `no_async`**) is overwhelmingly genuine **`F3` representation lift**, and **no `S2b` `async_*` forwarding loop is needed** (preserving `g03_s1_observer.py` `2b8cf03a...` strictly zero-byte-edited!).
3. **Why post-tracker `+D` (`g3s2_f3_song_d15`) was cleanly rejected:** On `G03_TB`, `+D` added `42` events (`M50_snd 0.2867 -> 0.2866 [−0.0001]`, `4/2/6`, `faith −0.0007`), though it lifted `M50_raw (+0.0042)`, `Fr100 (+0.0043)`, `M6 (0.8469 -> 0.8645: M6_04 0.80->0.875, M6_06 0.875->0.9412)`, and `G01_TB (+0.0027, TF1 +0.0320)`. Crucially, it **failed `r0_06_clack_trem_ok` (`clack_ev: 1 -> 3`)**: in `G03_TA::R0_06_trap_clack_and_tremolo`, `+D` harvested the `3` tremolo fragments of `62` (`1.1512, 1.93, 2.3078 s`) as `n = 3` distinct template observations, then matched the single bright Clavinet note `55` (`0.0992 s`) against that dark tremolo template and hallucinated `55+12=67` and `55+19=74`. **Pre-registered selection:** `g3s2_f3_frame_d15` wins BOTH by eligibility (`22/22` vs `21/22`) AND by Entry 057 Delta (iii) parsimony. Post-tracker `+D` is logged and **NOT promoted** (note: in `G04`, any intra-song template harvesting should require distinct pitches or non-fragmented notes `n_distinct_pitches >= 3` rather than raw event count!).

---

## 4. Pre-Registered Gate Scorecard & Entry 057 Specialist Predictions

- **`g3s2_f3_frame_d15` Gate Verdict:** **`PASS (22/22)`** — Lift `11/11` (`M50_snd=0.2867>=0.2780`, `faith=0.3392>=0.3157`, `WTL=10/12>=8`, `TF1=0.2424>=0.2217`, `Fr100=0.3851>=0.3687`, `Off50=0.1149>=0.1000`, `natX5=0.3536>0.3248`, `vsX5=0.2577>0.2432`, `dens_mean=0.883∈[0.50,1.35]`, `dens_min=0.492>=0.45`, `dens_max=1.478<=1.876`), Safety `5/5` (`G03 rest 0/54`, `R0 exact ARI=1.0`, `M6_07/08=0/0`, `TA7=0.7833>=0.7595`, `R0_06 clack=1 trem=3`), Shield `6/6` (`G02 snd 0.4525>=0.3910`, `G02 raw 0.3228>=0.2863`, `G02 rest 0/54`, `G01 A5 sync ctrl 0<=0`, `G01 A5 rest 0/36`, `G01 TB 0.4132>=0.3964`).
- **`g3s2_f3_song_d15` Gate Verdict:** `FAIL` on `1/22` (`r0_06_clack_trem_ok`: `clack_ev=3 > 1`; all other `21/22` PASS).
- **Pre-`S2a` Prediction Grades (Honest):**
  - `mathematician (#413)`: `P1` **HIT** (`0.2867>=0.2780`, `0.3392>=0.3157`, `Fr100=0.3851>=0.375`, `WTL=10/12`); `P2` **PARTIAL** (`no_async` dropped `0.0012` vs `0.002..0.010`, `M1` *rose* `+0.0301`, `frame - na > frame - b2` HIT); `P3` **PARTIAL** (`0/54`, `M6_07/08=0/0`, `Off50 +0.0008` HIT; `M50_snd −0.0001` vs `+0.002..+0.008` MISS).
  - `perceiver (#414)`: `S2a-P1` **MISS** (`no_async` dropped only `0.0012` vs `0.008..0.025`, `M1` & `A3` both rose!); `S2a-P2` **HIT** (`+0.0249 >= +0.020` vs `na`, `+0.0237` vs `b2`, `0/54`, `0/0`, `R0<1e-12`); `S2a-P3` **PARTIAL** (`Off50 +0.0008`, `0/54` HIT; `M50_snd −0.0001` MISS).
  - `acoustician (#415)`: `S2a-P1` **HIT** (`0.2867∈[0.278,0.295]`, `0.3392>=0.316`, `0/54`, `0/0`, `R0<1e-12`); `S2a-P2` **MISS** (`no_async` `−0.0012`, `M1` rose `+0.0301`); `S2a-P3` **PARTIAL** (`0/54`, `Off50 +0.0008` HIT; `M50_snd −0.0001` MISS).
  - `musician (#416)`: `S2a-P1` **HIT** (`0.2867>=0.2780`, `0.3392>=0.3157`, `0/54`, `0/0`); `S2a-P2` **PARTIAL** (`0/54`, `Fr100 +0.0043 >= +0.002`, `Off50 +0.0008` HIT; `M50_snd −0.0001` MISS); `S2a-P3` **PARTIAL** (`v6_res` projection fired **`366`** times on `G03_TB` `>= 1` **BIG HIT!**; `no_async` `−0.0012`, `M1` rose).
- **Note on `eval_g03_s2.py` `cap_own_ora_snd` field:** Left `0.0` placeholder in `g03_s2a_results.json` (ratio `m50_snd / ora_snd` across `all_12` is `0.2867 / 0.4686 = 0.6118` vs `B2` `0.2630 / 0.4404 = 0.5972`; `eval_g03_blind_v3.py` will compute exact per-mix `cap_own_ora_snd` directly from the sealed blind oracle score matrices!).
