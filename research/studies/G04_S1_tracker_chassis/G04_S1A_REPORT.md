# `G04-S1a` Report · `S3b-v2` Tracker Chassis & `S3b <-> F3` Interface (`R71-Branch-G`)

- **Status:** `PARTIAL / MEASURED — SUBMITTED FOR ENTRY 063` (`dev` ONLY; `blind_v4_queries_opened == 0`; `retired_blind_queries == 0`; `enrollment_files_touched == 0`; `bank_files_touched == 0`)
- **Date:** `2026-12-17 UTC`
- **Authority:** Director Entry 062 (`#470`, unanimous `6/6`, `AUTO-GO G04-S1a`), `G04_S1_PROTOCOL.md` `v1.2` (`dd28b4a4285925e61354a6e17d91800f4546b110f4f7c6f852938d51a0f2763e`), `G04_CONTRACT.md` (`b5214a49...`), and Standing Autonomous Authorization (`#386` / Entry 054 `#393`).
- **Sole Official Branch Champion (Unchanged):** Frozen `B2` (`g02_s3b_observer.py` `552908cc...`, explicit `WINNER_S3B_CFG`).
- **Anti-Loop Cap:** `G04-S1a` executed (`1/1` initial run). At most **one** targeted `G04-S1b` adjustment remains before mandatory `G04-S1` closure (**zero `S1c` loop**).

---

## 1. Custody, Execution & Exact Parity Receipts

| Artifact / Check | Value / SHA-256 |
|---|---|
| `g04_s1_observer.py` | `726125d78e286a381bb243d5b2d2e2246ad9edb730e8d5c2dab3b32cd6b79b10` (`--selftest` **`PASS 27/27`** in `22.30 s`; `AST top_expr=[]`, `RAW_PRIV=0`) |
| `eval_g04_s1.py` | `acb42c1352d7ac99db3f4f9e76272d8a9f535ba332400516bc675896d3040bb1` (`AST top_expr=[]`, `RAW_PRIV=0`, `--include-shield` ON) |
| `G04_S1_PROTOCOL.md` (`v1.2`) | `dd28b4a4285925e61354a6e17d91800f4546b110f4f7c6f852938d51a0f2763e` |
| `dev_run_s1a/g04_s1a_results.json` | `730,547 B` · `13b28f8e7b6f219e2019c38effb465d2138aa780daa4006a9b6e81719bdf28ca` |
| `dev_run_s1a/g04_s1a_events.json` | `640,057 B` · `d505f26b417d15a71917c7a8bb901b6235a816de140abe80b1b8423edd3717eb` (`G04_TB` + `G04_TA` `64` items only) |
| Scope & Runtime | `288` items (`30` `Tier B dev` mixes + `258` `Tier A`/sweep), `7` arms (`2,016` arm-item runs), `15` CPU-only workers (`1`-thread BLAS, `__debug__=True`, `python -I -B`), `wall_s = 1,937.68 s` (`wall_workers_s = 1,935.49 s`, `init max = 22.4 s`) |
| `PRE == POST` SHAs | **`27/27` (`sha_pre_eq_post = True`)** — all `7` frozen observer modules untouched |
| Blind / Bank / Enrollment | `blind_v4_queries_opened = 0`, `retired_blind_queries = 0`, `enrollment_files_touched = 0`, `bank_files_touched = 0` |
| `F1_INV` / `nonfinite_count` | `f1_max_inv_delta = 0.0` · `nonfinite_count = 0` |
| `R0` `0.5×` vs `2.0×` invariance | **`21/21` exact** across all `7` arms × `{G04, G03, G02}` (`events_identical=True`, `tracks_exact=True`, `track_partition_ari=1.0`, `max_dt_on=0.0`, `max_dt_off=0.0`) |
| Structural validity | `same_pitch_overlaps = 0` (all `7` arms), `nonpos_dur = 0` (all `7` arms), `short_lt_40ms = 1` (all `7` arms — see §1.1) |
| `C:` Free Disk (dec) | Pre `92.160 GB` · Post `77.248 GB` *(during parallel Tier 2 `15.5 GB` Drive staging; always `>= 10.0 GB` hard floor)* |

### 1.1 Exact `s1_0_f3_parity` Check (`13/13` Keys `0.0` Exact) & `short_lt_40ms = 1` Note

- **`s1_0_f3_parity` vs Phase 0b (`g04_dev_baseline_results.json`) & `G03-S2a` (`g03_s2a_results.json`):** `g04_m50_snd_diff=0.0`, `g04_off50_snd_diff=0.0`, `g04_fr100_snd_diff=0.0`, `g04_tf1_snd_diff=0.0`, `g04_ta8_diff=0.0`, `g04_sweep_diff=0`, `g03_tb_m50_snd_diff=0.0`, `g02_tb_m50_snd_diff=0.0`, `g01_tb_m50_diff=0.0`, `g03_ta7_diff=0.0`, `g03_rest_diff=0`, `g02_rest_diff=0`, `g01_rest_diff=0`.
- **Pre-existing `short_lt_40ms = 1` (`G02_TA::M1_03_3trk_center_m6dB`):** All `7` arms (including `s1_0_f3_parity`) report `short_lt_40ms = 1` (`0` on `G04` `64` items). Cross-checked directly against frozen `G03-S2a` (`g03_s2a_events.json`): `('G02_TA::M1_03_3trk_center_m6dB', {'pitch_midi': 58, 'onset_s': 2.77, 'offset_s': 2.8, 'track_id': 'track_1'})` — a `30 ms` end-of-file clip at `dur = 2.80 s` that was absent from Phase 0b because Phase 0b ran `include_shield=False`. Zero new `< 40 ms` events were created by any `G04-S1a` arm.

---

## 2. Headline Results (`7` Arms × `288` Items)

### 2.1 `G04 Tier B (8)` + `G04 TA (56)` + `72`-Sweep + Key Controls

| Arm | `M50s` | `med` | `LOO_min` | `Off50s` | `Fr100s` | `TF1s` | `smF dm` | `d2/d4` | `dens [min,max]` | `TA8` | `Sweep` | `Rest d/m` | `M7_03` | `M7_06 (tp)` | `M7_07` | `M7_08 (ev/dur)` | `WTL vs S1-0` | `WTL vs B2` | `Gates` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---|---:|
| `s1_0_f3_parity` | `0.2517` | `0.1920` | `0.2056` | `0.0945` | `0.3835` | `0.2250` | `0.3872` | `2.532` | `[0.277,1.074]` | `0.7998` | `6/468` | `0/0` | `4` | `3 (3)` | `0.444` | `1 / 0.040s` | ref | `4/0/4` | `33/37` |
| `s1_r1_plate` | `0.2517` | `0.1920` | `0.2056` | `0.0945` | `0.3835` | `0.2250` | `0.3872` | `2.532` | `[0.277,1.074]` | `0.8013` | **`2/468`** | `0/0` | **`3`** | `3 (3)` | `0.444` | `1 / 0.040s` | `0/8/0` | `4/0/4` | `32/37` |
| `s1_r2a_restrike` | `0.2505` | `0.1941` | `0.2069` | `0.0933` | `0.3831` | `0.2252` | `0.3927` | `2.567` | `[0.277,1.106]` | **`0.8033`** | `6/468` | `0/0` | `4` | **`6 (6)`** | `0.444` | `1 / 0.040s` | `2/5/1` | `4/1/3` | `33/37` |
| `s1_r2b_starve` | `0.2428` | `0.1935` | `0.2005` | `0.0897` | `0.3839` | `0.2151` | `0.4071` | `2.711` | `[0.286,1.170]` | `0.7982` | `6/468` | `0/0` | `4` | `4 (4)` | `0.444` | **`2 / 0.760s`** | `2/0/6` | `5/0/3` | `29/37` |
| `s1_r3_swell` | `0.2527` | `0.1916` | `0.2053` | `0.0934` | **`0.3878`** | `0.2240` | `0.3861` | `2.544` | `[0.272,1.074]` | `0.8005` | `6/468` | `0/0` | `4` | `3 (3)` | `0.444` | `1 / 0.040s` | `3/3/2` | `4/0/4` | `33/37` |
| `s1_r4_async` | **`0.2544`** | **`0.2035`** | **`0.2107`** | `0.0910` | `0.3872` | **`0.2267`** | `0.3982` | `2.570` | `[0.272,1.128]` | `0.7950` | `6/468` | `0/0` | `4` | `3 (3)` | **`0.600`** | `2 / 0.080s` | `4/1/3` | **`6/0/2`** | `32/37` |
| `s1_all_f3_d15` | `0.2399` | `0.1992` | `0.2010` | `0.0860` | `0.3888` | `0.2161` | `0.4226` | `2.879` | `[0.277,1.287]` | `0.7976` | **`2/468`** | `0/0` | **`3`** | **`6 (6)`** | **`0.600`** | **`3 / 0.800s`** | `2/0/6` | `5/0/3` | `28/37` |

*(Note: `octave_doubled_0_p12` recall = **`0/32 (0.0)`** on ALL `7/7` arms. `M5_01..04 = [1.0, 1.0, 1.0, 1.0]`, `M2_04 Off50 = 0.500`, `M3_05 k_hat = 1`, `R0_06 clack=1 / trem=2`, `M7_11 = 9/8`, `G04 M6_07/08 = 0/0`, and `G03 M6_07/08 = 0/0` [verified directly in `task-52057`] on ALL `7/7` arms.)*

### 2.2 Per-Item `G04 Tier B` `M50_snd (n_pred/n_gt)` & `2×2` / Track-Count Density

| Arm | `g4d_01` (2t,S) | `g4d_02` (3t,S) | `g4d_03` (3t,L) | `g4d_04` (4t,L) | `g4d_05` (2t,S) | `g4d_06` (3t,S) | `g4d_07` (3t,L) | `g4d_08` (4t,L) | `d2 / d3 / d4` | `nsT / nsF / vsT / vsF` |
|---|---|---|---|---|---|---|---|---|---|---|
| `s1_0_f3_parity` | `0.525 (122/141)` | `0.277 (121/168)` | `0.131 (77/243)` | `0.253 (110/238)` | `0.574 (101/94)` | `0.093 (101/178)` | `0.102 (104/210)` | `0.059 (59/213)` | `0.949 / 0.504 / 0.375` | `0.401 / 0.192 / 0.334 / 0.080` |
| `s1_r1_plate` | `0.525 (122/141)` | `0.277 (121/168)` | `0.131 (77/243)` | `0.253 (110/238)` | `0.574 (101/94)` | `0.093 (101/178)` | `0.102 (104/210)` | `0.059 (59/213)` | `0.949 / 0.504 / 0.375` | `0.401 / 0.192 / 0.334 / 0.080` |
| `s1_r2a_restrike` | `0.525 (122/141)` | `0.277 (121/168)` | `0.135 (82/243)` | `0.253 (110/238)` | `0.556 (104/94)` | `0.098 (109/178)` | `0.102 (104/210)` | `0.059 (59/213)` | `0.962 / 0.521 / 0.375` | `0.401 / 0.194 / 0.327 / 0.080` |
| `s1_r2b_starve` | `0.511 (133/141)` | `0.264 (135/168)` | `0.146 (85/243)` | `0.241 (111/238)` | `0.539 (110/94)` | `0.102 (116/178)` | `0.081 (111/210)` | `0.058 (61/213)` | `1.034 / 0.559 / 0.381` | `0.388 / 0.194 / 0.321 / 0.070` |
| `s1_r3_swell` | `0.515 (123/141)` | `0.277 (121/168)` | `0.131 (77/243)` | `0.252 (111/238)` | `0.585 (101/94)` | `0.093 (101/178)` | `0.102 (103/210)` | `0.066 (58/213)` | `0.953 / 0.503 / 0.375` | `0.396 / 0.192 / 0.339 / 0.084` |
| `s1_r4_async` | `0.515 (127/141)` | `0.277 (121/168)` | `0.136 (81/243)` | `0.271 (116/238)` | `0.560 (106/94)` | `0.112 (109/178)` | `0.121 (105/210)` | `0.044 (58/213)` | `0.992 / 0.521 / 0.386` | `0.396 / 0.204 / 0.336 / 0.082` |
| `s1_all_f3_d15` | `0.491 (140/141)` | `0.263 (136/168)` | `0.166 (94/243)` | `0.232 (115/238)` | `0.512 (121/94)` | `0.117 (131/178)` | `0.086 (114/210)` | `0.051 (59/213)` | `1.111 / 0.595 / 0.386` | `0.377 / 0.199 / 0.314 / 0.069` |

### 2.3 Full `30`-Mix Cross-Suite `dev` Shield (`G03 / G02 / G01`)

| Arm | `G03 TB M50s` | `G03 Off` | `G03 Fr` | `G03 TF1` | `G03 faith` | `G03 TA7` | `G03 rest` | `G02 TB M50s` | `G02 rest` | `G01 TB M50` | `G01 A5 sync ctrl` | `G01 rest` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `s1_0_f3_parity` | `0.2867` | `0.1149` | `0.3851` | `0.2424` | `0.3392` | `0.7833` | `0/54` | `0.4525` | `0/54` | `0.4132` | `0/4` | `0/36` |
| `s1_r1_plate` | **`0.2878`** | `0.1160` | `0.3860` | `0.2434` | `0.3413` | `0.7833` | `0/54` | `0.4525` | `0/54` | `0.4132` | `0/4` | `0/36` |
| `s1_r2a_restrike` | `0.2873` | `0.1180` | `0.3849` | `0.2452` | `0.3386` | `0.7833` | `0/54` | `0.4515` | `0/54` | `0.4171` | `0/4` | `0/36` |
| `s1_r2b_starve` | **`0.2931`** | **`0.1222`** | `0.3839` | `0.2446` | **`0.3419`** | **`0.7889`** | `0/54` | **`0.4555`** | `0/54` | `0.4022` | **`1/4` (FAIL)** | `0/36` |
| `s1_r3_swell` | `0.2858` | `0.1162` | `0.3828` | `0.2403` | `0.3383` | `0.7826` | `0/54` | `0.4527` | `0/54` | `0.4121` | `0/4` | `0/36` |
| `s1_r4_async` | `0.2857` | `0.1121` | `0.3839` | `0.2402` | `0.3336` | `0.7795` | `0/54` | `0.4504` | `0/54` | **`0.4190`** | `0/4` | `0/36` |
| `s1_all_f3_d15` | `0.2889` | `0.1240` | `0.3808` | `0.2388` | `0.3302` | `0.7789` | `0/54` | `0.4545` | `0/54` | `0.4190` | **`1/4` (FAIL)** | `0/36` |

### 2.4 Diagnostic & Proxy Counter Summary (`G04_TB` + `G04_SW`)

- `s1_r1_plate`: `TB`: `r1a=0, r1b_i=0, r1b_ii=0` (**zero** collateral triggers on `G04 TB`); `SW`: `r1a=9, r1b_i=1, r1b_ii=1`.
- `s1_r2a_restrike`: `TB`: `r2a_sat_hits=9` (`n_s50_restrike_snaps 26 -> 35`); `SW`: `0`.
- `s1_r2b_starve`: `TB`: `n_s3a_calls 827 -> 997`, **`r2b_pk_sf_cands=245`**, `r2b_anov_adds=84`; `SW`: `r2b_pk_sf_cands=30`, `r2b_anov_adds=49`.
- `s1_r3_swell`: `TB`: `r3a_guards=754`, `r3b_merges=1`; `SW`: `r3a_guards=1,412`, `r3b_merges=0`.
- `s1_r4_async`: `proxy`: `n_async_nov_forwarded=1,154` (`dropped=0`), `n_async_sub_forwarded=128` (`dropped=0`), `min_max_poly_seen=2` (incoming pre-override; `1` on `s1_all`).

---

## 3. Exact Root-Cause Instrumentation of Every Remaining Miss

1. **`S1-R1` (`6/468 -> 2/468`; `M7_03 4/3 -> 3/3` [`1.000`]):**
   - Eliminated `SW_m206_st10_w08` (`3/6 -> 0/6`, `R1b-i`), `SW_r001_st03_w05` (`1/7 -> 0/7`, `R1a`), and `M7_03` `(57, 0.945, 1.03)` (`4/3 -> 3/3`, `M50=1.000`, `R1b-ii`) with **`0/8/0` ties** (`0.0000` delta) on `G04 TB` and `+0.0011` on `G03 TB`.
   - **Remaining `1/7` — `SW_r001_st10_w05` (`k=58`, `1.49..1.79`):** Traced at `t_s = 1.490`: `ratio = post_tot / prev["tot"] = 0.0565 (-12.48 dB)`, `dt_off = 0.480`, `vr = 0.3649 (>= 0.25)`, `dop = 0.6127 (< 0.80)`, `disp = 0.4593`, `cd_k = 0.2145 (< 0.30)`, **`fj = -3.82 dB` (actively decaying!)**. Every clause passed except `0.0565 <= 0.05` (`-13.0 dB`), missing by `0.52 dB`.
   - **Remaining `1/6` — `SW_m206_st03_w05` (`k=58`, `0.951..1.93`, rest starts `1.85` -> `f0 = 1.90`):** Traced `t=84..96`: `disp_on = 0.164` was contaminated at polyphonic onset (`k=46` active), whereas mid-sustain `disp` dropped to **`0.046`** at `t=84` (`1.69 s`) and then climbed to **`0.197`** at `t=91` (`+0.151` above the sustain minimum). At `t=92..94` (`1.85..1.89 s`): `hrel = -15.68..-17.76 dB`, `mono=True`, `isam=False`, `cd = 0.012..0.016`, `vr = 0.115..0.163`, **`dp_on_k = 0.204..0.208`**, yet `disp_now - disp_on = +0.024..-0.002` missed `+0.08`. Closing `>= 2` frames earlier (`<= 1.89 s`) eliminates the last sweep FP.
2. **`S1-R2b` (`G04 TB 0.2517 -> 0.2428`, `M7_08 1->2/0.76s`, `G01 A5 0->1`, vs `G03 +0.0064 / G02 +0.0030`):**
   - **Both safety regressions are `100%` `R2b-i` (`sf_key` `cand_set`), with `n_r2b_anov_adds == 0` on both:**
     - `G01 A5_16_trap_autopan_s`: `n_r2b_pk_sf_cands=1, n_r2b_anov_adds=0` -> added `(67, 0.0, 0.09)` (`48+19`).
     - `M7_08_ctrl_single_pluck_no_oct_async`: `n_r2b_pk_sf_cands=2, n_r2b_anov_adds=0` -> added `(74, 0.31, 1.03)` (`0.72 s`) and stretched `(81, 0.31, 1.55)`.
   - **Crucial density discovery (`2trk` vs `4trk`):** Even with `+245` extra `R2b-i` candidates (`n_s3a_calls 827 -> 997`), `d2` jumped `0.949 -> 1.034` (`g4d_01 122->133`, `g4d_05 101->110`) while **`d4` barely moved (`0.375 -> 0.381`: `g4d_04 110->111`, `g4d_08 59->61`)**, worsening `d2/d4` (`2.532 -> 2.711`). Adding `cand_set` calls cannot fix `4trk` starvation; the bottleneck on `4trk` sits inside `F3-Kron`'s frame solver (`G04-S2` `F3-NMF + g(f)`) and guarded-band admission. Meanwhile `R2b-ii` (`dop < 0.65`) had `0` fires on both `A5_16` and `M7_08` and may carry the `+0.0064 G03 / +0.0030 G02` gains cleanly once `R2b-i` is retired.
3. **`S1-R3` (`M50s +0.0010`, `Fr100 +0.0043`, `M1_08 fp 4->3`, `M7_05` unchanged):**
   - Traced `M7_05` `k=61` at `t=26` (`0.53 s`): `age=2`, **`pk/padm = 1.099`**, `pk/prev = 1.099`, `h1/prev = 1.069`, `cd = 0.097`, `fdb = -4.0`, `dop = 0.944`, `hrel = -13.77`, `sw = False`. It missed `pk/padm >= 1.10` by **`0.001` (`0.004 dB`)**. (`R3b` fired only once on `G04 TB`, `0` merges on `M7_06`.)
4. **`S1-R4` (`G04 TB 0.2517 -> 0.2544`, `med +0.0115`, `M7_07 0.444 -> 0.600`, `M6_01 0.571 -> 0.857`, `G01 +0.0058`, vs `TA8 0.7998 -> 0.7950`):**
   - The `TA8` drop (`−0.0048`) concentrates in `M1` (`0.6154 -> 0.5689`, especially `M1_04_3trk_center_m12dB` `0.750 -> 0.571`, `n 6 -> 11`, admitting `+12/+19` center-panned bleed: `(51, 0.65)`, `(74, 1.294)`, `(56, 2.29)`, `(56, 2.35)`), plus `M7_08` gaining a second `40 ms` blip `(63, 0.69, 0.73)` (`oct 1->2, dur 0.04->0.08`, downstream of upstream `F3(A)` `use_a` bug owned by `G04-S2`).
5. **`S1-R2a` (`M7_06 3/6 -> 6/6` [`tp=6`], `TA8 +0.0035`, `G01 +0.0039`, `G03 +0.0006`):**
   - Exact `M7_06` events: `[(64, 0.2, 0.354), (64, 0.354, 0.51), (64, 0.51, 0.664), (64, 0.664, 0.82), (64, 0.82, 0.975), (64, 0.975, 1.11)]` (`~155 ms` IOI). `G04 TB` `WTL = 2/5/1` (`mean -0.0012` from `g4d_05 0.574 -> 0.556 [101->104]`, `med +0.0021`, `LOO_min +0.0013`), `9` `r2a_sat_hits` across all `8` mixes (`g4d_03 +5` preds, `g4d_07 +0`).

---

## 4. Grading of ALL Pre-Registered `G04-S1a` Predictions (`#464–#468` & Director `G04S1-P1..P3`)

| Source | ID | Summary & Outcome | Verdict |
|---|---|---|---|
| **Director** (`#470`) | `G04S1-P1` | `R1` sweep `6-> <=1/468` (`2/468` — missed by `1`), ded/mix `0/35, 0/51` (PASS), `M7_03` `4/3 -> 3/3` (PASS) | **PARTIAL** |
| **Director** (`#470`) | `G04S1-P2` | `R2a` `M7_06 >= 5/6, tp>=5` (`6/6, tp=6`), `M5_01..04=1.0`, `R0_06 clack<=1` (`1`) | **HIT** |
| **Director** (`#470`) | `G04S1-P3` | `R2b` `smF >= 0.44` (`0.4071`, MISS); `R4` `>= +0.0045` (`+0.0027`, MISS); `M7_08 oct=1` (`1` on `R1/R2a/R3`, `2` on `R2b/R4`, `3` on `ALL`) | **FALSIFIED** |
| **Custodian** (`#464`) | `C-P1` | `s1_0` exact `0.0` parity vs Phase 0b & `G03-S2a` across all `288` items (`13/13` keys `0.0`) | **HIT** |
| **Custodian** (`#464`) | `C-P2` | `82/82` `blind_v4` + `6` prior receipts untouched, `opened=0` *(pending Custodian post-`S1a` re-hash; script reports `0`)* | **PENDING AUDIT** |
| **Custodian** (`#464`) | `C-P3` | All `7` arms `R0_01==R0_02` exact `<1e-12` on `G04/G03/G02` (`21/21` `0.0`) & `0` non-finite | **HIT** |
| **Acoustician** (`#465`) | `S1-P1` | `R1` sweep `<=1/468` (`2/468`, MISS; falsifier `>=3` not triggered), `M7_03 3/3` (HIT), `Off50` in `[-0.004,+0.006]` (`0.000`, HIT) | **PARTIAL** |
| **Acoustician** (`#465`) | `S1-P2` | `R2a` `M7_06 5–6/6` (`6/6`), `G04 TB` in `[-0.002,+0.008]` (`-0.0012`); `R2b` `smF 0.45..0.55` (`0.4071`, falsifier `<0.42`!) & `d2/4 1.85..2.25` (`2.711`, MISS) | **PARTIAL** |
| **Acoustician** (`#465`) | `S1-P3` | `R4` `M7_07 0.600` (HIT), `M6_07/08=0/0` (HIT), `M7_08 <=1` (`2`, falsifier triggered!), `G04 TB +0.005..+0.018` (`+0.0027`, MISS) | **PARTIAL** |
| **Musician** (`#466`) | `S1-P1` | `R1` sweep `<=1` (`2`, falsifier triggered!), `M7_03 3/3`, `M2_04>=0.50`, `TB ±0.006`; `R2a` `M7_06 6/6`, `M5=1.0`, `R0_06 ok`, `<=4` snaps on `g4d_03/07` (`9` total across 8 mixes, `g4d_03 +5` preds, `g4d_07 +0`) | **PARTIAL** |
| **Musician** (`#466`) | `S1-P2` | `R2b` `smF>=0.44` (`0.4071`, falsifier `<0.42`), `G04 TB +0.002..+0.018` (`-0.0089`, falsifier `<0.245`!); `R3` `M7_05 4/4` (`5/4`, MISS), `M7_06>=3`, `TB +0.001` | **FALSIFIED** |
| **Musician** (`#466`) | `S1-P3` | `R4` `M7_07>=0.600` (HIT), `M7_08=1` (`2`, falsifier), `TB +0.0027`; `S1-ALL TB>=0.260` (`0.2399`, falsifier); **`p12 == 0/32` all `7` arms (HIT!)** | **PARTIAL** |
| **Mathematician** (`#467`) | `G04S1-P1` | `R1` sweep `<=1` (`2`, falsifier), `M7_03 3/3`, `TB 0.2517`, `R0 0.0`; `R2a` `M7_06 6/6 (tp=6)`, `R0_06 ok` | **PARTIAL** |
| **Mathematician** (`#467`) | `G04S1-P2` | `R2b` `smF [0.43,0.58]` (`0.4071`), `TB < 0.245` (`0.2428`, falsifier); `R4` `[+0.003,+0.012]` (`+0.0027`), `M7_07 0.600`, `M7_08 > 1` (`2`, falsifier) | **FALSIFIED** |
| **Mathematician** (`#467`) | `G04S1-P3` | `s1_0` exact `0.0` (HIT); `S1-ALL TB < 0.255` (`0.2399`, falsifier) & `sweep >= 2` (`2`, falsifier); `R3 <= +0.004` (`+0.001`, HIT) | **PARTIAL** |
| **Perceiver** (`#468`) | `P1` | `R1` sweep `<=1` (`2`, MISS; falsifier `>=3` not triggered), `M7_03 3/3`, `M2_04 0.50`, `M2 Off50 0.7361 >= 0.586` | **PARTIAL** |
| **Perceiver** (`#468`) | `P2` | `R2a` `M7_06 6/6`, `M5=1.0`, `R0_06 1/2`; `R3` `M7_06=3/6` (HIT), `R0_06 trem 2->1` (`2`, MISS), `M7_05 2->1` (MISS — `0.001` short); `S1-ALL` `M7_06=6/6` (no merge!) | **PARTIAL** |
| **Perceiver** (`#468`) | `P3` | `R4` `M7_07 0.600`, `M6_07/08=0/0`, `M7_08 >= 1` (`2`, warned explicitly!), `TB +0.0027`; `R2b` `smF >= 0.44` (`0.4071`); `S1-ALL [0.260,0.285]` (`0.2399`) | **PARTIAL** |

*(Tally excluding `C-P2` pending audit: **`3 HIT / 11 PARTIAL / 3 FALSIFIED`**.)*

---

## 5. Proposed Single-Capped `G04-S1b` Adjustment (for Entry 063 Adjudication — Zero `S1c` Loop!)

1. **Retire `R2b-i` (`sf_key` `cand_set`) permanently** (`100%` of `M7_08` & `G01 A5_16` regressions; `2trk` inflation `0.949 -> 1.034` with zero `4trk` relief `0.375 -> 0.381`).
2. **Isolate `R2b-ii` (`dop < 0.65` unguarded `async_nov_p1`):** Test alone (`0` fires on `A5_16` & `M7_08`) to check whether it retains `G03 +0.0064 / G02 +0.0030` without `G04 TB` loss.
3. **Surgical `R1_v2` (from `2/468 -> 0/468`):**
   - `R1a`: track `disp_min = min(disp_min, disp_now)` while `h_rel_db > -10.0` (initialized from `disp_on`) so polyphonic onset contamination (`SW_m206_st03_w05` `0.164` vs sustain `0.046`) does not blind dispersion growth; fire at `disp_now >= disp_min + 0.08` (all other `R1a` clauses intact, keeping dry `M2_04` `vr=0.00, dp=0.01` untouched).
   - `R1b(i)`: extend `post_tot <= 0.05 * pk_r1` (`-13 dB`) to `0.08 * pk_r1` (`-11 dB`) **strictly when `fast_jump_db < 0.0`** (actively decaying tail, never a rising onset — captures `SW_r001_st10_w05` `0.0565, fj=-3.82`).
4. **Keep `R2a` verbatim** (`M7_06 = 6/6`, `TA8 +0.0035`, `G01 +0.0039`).
5. **Surgical `R3a_v2` (`p_k_now >= 1.05 * p_tot_admit` instead of `1.10`):** Captures `M7_05 k=61` (`1.099`, `0.001` below `1.10`); keep `R3b` verbatim.
6. **Test `R4_sub` (`async_sub_witness` only, `dk_sub == 12`) vs `R4_dk12` (`dk_sub == 12` only, dropping `dk_sub in (19, 24)` bleed) vs omitting `R4` until `G04-S2` fixes `F3(A)` `use_a`:** Evaluate clean combinations (`R1v2+R2a+R3v2`, `+R2b_ii`, `+R4_sub`, `+R4_dk12`) so the winning subset is strictly `S1-0`-non-regressing, `0/468` sweep, `0` new `< 40 ms` events, `0` `G01 A5` sync FPs, `M7_08 <= 1/0.04s`, `M7_06 >= 5/6`, `M7_03 == 3/3`.
7. **Re-scope `4trk` `d2/d4` & `smF` lift gate honestly to `G04-S2`:** `G04-S1a` proved `4trk` starvation (`d4 = 0.375 -> 0.381`) is a frame-solver ceiling (`F3-Kron`), not a `cand_set` shortage, while `G04-S1b` locks the clean tracker chassis (`0/468` sweep, `6/6` `M7_06`, `3/3` `M7_03`, `0/4` `G01 A5`) and advances immediately to `G04-S2` (`F3-NMF + smooth EQ g(f) + per-frame norm` + `F3(A)` `use_a` `fl_fac` fix).
