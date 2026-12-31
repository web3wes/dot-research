# `G04-S1b` Addendum · Single-Capped Tracker-Chassis Adjustment (`R71-Branch-G`)

- **Status:** `LOCKED — AUTO-GO G04-S1b` (Director Entry 063 `#480`, unanimous `6/6` across `#474–#478` + Director; `dev` ONLY; `blind_v4_queries_opened == 0`; **ZERO `S1c` loop**; `G04_S1_PROTOCOL.md` `v1.2` `dd28b4a4...` and `dev_run_s1a/` `13b28f8e...` / `d505f26b...` and `G04_S1A_REPORT.md` `195210f5...` stay strictly untouched).
- **Date:** `2026-12-17 UTC`
- **Sole Official Branch Champion (Unchanged):** Frozen `B2` (`g02_s3b_observer.py` `552908cc...`, explicit `WINNER_S3B_CFG`).

---

## 1. Entry 063 Consolidated Errata for Immutable `G04_S1A_REPORT.md` (`195210f5...`)

1. **Strict-falsifier rubric locked (`G04-S1b+`):** Any triggered explicit falsifier yields **`FALSIFIED`**. Combined with finalized Custodian `C-P2 = HIT` (`#474`), the `18` Entry 062 predictions reconcile to **`4 HIT / 5 PARTIAL / 9 FALSIFIED`** (flipping Acoustician `S1-P2/P3`, Musician `S1-P1/P3`, and Mathematician `G04S1-P1/P3` from `PARTIAL` to `FALSIFIED`).
2. **`M1_04_3trk_center_m12dB` (`§3.4 L99`):** `s1_r4_async` added **`+5`** events (`6 -> 11`), omitting `(58, 2.33, 2.80)` and early close of `39` (`2.77 -> 1.83 s`). Both `(51, 0.65, 2.80)` and `(58, 2.33, 2.80)` are **real late-entering `warm_pad` GT notes (`0.08..2.60 s`)**, boosting `M1_04 Fr100 0.4229 -> 0.5970 (+0.1741)`. All `3` genuine wrong-pitch octave FPs (`74 = 62+12` [piano `55` ended at `0.80 s`], `56 = 44+12` × 2) are `dk_sub == 12`.
3. **`4trk` starvation nuance (`#477`):** `G04 dev` `4trk` `F3` oracle is `0.3344` (frame-solver ceiling), whereas `G03 blind_v3` `4trk` oracle was `0.4861` (highest) — so `4trk` starvation reflects *both* frame-solver ceiling and guarded-band / `in_S_NOT_in_anov` admission.
4. **`R2a` `g4d_05` (`#477`):** `4/4` spurious splits (`0.693 p44`, `2.371 p32`, `5.770 p49`, `8.608 p34`) occurred on bass pitch changes (`-> 39, 30, 32, 39`), not same-pitch restrikes; `R2a` stays verbatim in `S1b` (`h1`-jump guard deferred to `G05`).
5. **Rounding & gate note:** Unrounded `paired_wtl` `mean_diff`: `-0.0013` (`r2a`), `+0.0026` (`r4`), `-0.0119` (`all`). `s1_r1_plate` `32/37` reflects `sweep_ok` tightening from `<= 6/468` to `<= 1/468` (`2/468`).

---

## 2. Mandatory Pre-Run Traces (Executed Prior to `G04-S1b` Launch, `dev` ONLY)

- **(a) `SW_m206_st03_w05` (`k=58`, `t=78..96`, rest `[1.85, 2.55]` -> `f0 = 1.90`):**
  - 2-frame smoothed `disp_2f = max(disp_now, disp_prev)` cleanly dropped `disp_min` to **`0.021`** (vs polyphonic onset `0.164`).
  - `t=92 (1.85 s)`: `hrel=-15.68, vr=0.1151, dp=0.204, disp=0.188`; `t=93 (1.87 s)`: `hrel=-16.65, vr=0.1370, dp=0.207, disp=0.175`; `t=94 (1.89 s)`: `hrel=-17.76, vr=0.1634, dp=0.208, disp=0.162`; `t=95 (1.91 s)`: `hrel=-18.99, vr=0.1956, dp=0.207, disp=0.154`.
  - Verified `events_to_grid100`: `off <= 1.89 s -> (0, 6)`, `off >= 1.91 s -> (1, 6)`.
  - Because `vr[t=93] = 0.1370` is `0.003` below the locked Entry 063 `vr_ratio_k >= 0.14` threshold, `rev_cnt=2` fires at `t=95 (1.91 s)` (`20 ms` earlier than `S1a`'s `1.93 s`, `10 ms` past `1.90 s`), yielding `1/6` on `SW_m206_st03_w05` and **`1/468` total sweep** (which **passes** `sweep <= 1/468`). Per strict anti-curve-fitting governance, **`vr_ratio_k >= 0.14` is kept verbatim as ratified in Entry 063** (zero unratified threshold tweak).
- **(b) `M7_05_swell_vib_chorale` (`k=61`, `t=24..42`, `r3a_rise_fac = 1.05`):**
  - `t=26 (0.53 s)`: `pk/padm=1.099, pk/prev=1.099, h1/prev=1.069 -> sw=True` (saved!).
  - `t=27 (0.55 s)`: `pk/padm=1.164, pk/prev=1.059, h1/prev=0.950 (< 0.96) -> sw=False` -> closes at `0.55 s` (`(61, 0.49, 0.55)`). Thus `M7_05` stays `5` events (matching Director `G04S1b-P2`'s explicit note); `r3a_rise_fac = 1.05` is kept strictly as ratified (no extra `h1/prev` loosening).
- **(c) `R4_dk12` vs `R4_sub` on `M7_08`, `M7_07`, `M1_04`:**
  - `M7_08`: `R4_dk12` -> **`6` events** (STILL emits `(63, 0.69, 0.73)`); `R4_sub` -> **`6` events** (also emits `(63, 0.69, 0.73)`).
  - `M7_07`: `R4_dk12` -> `4` events (keeps `49`); `R4_sub` -> `3` events (misses `49`).
  - `M1_04`: both `11` events (identical).
  - Per Entry 063 `#480 §3`, **`s1b_r4_dk12` is SKIPPED** (failed `M7_08 <= 1/0.04s`); the matrix is strictly the **`10`** ratified arms below.

---

## 3. Exact `G04-S1b` Patches & `10`-Arm Matrix (`g04_s1_observer.py` — `33/33` `--selftest`)

1. **`R2b-i` (`sf_key` `cand_set`) permanently retired** (removed from `g04_s1_observer.py`; `n_r2b_pk_sf_cands == 0` enforced in selftest). Isolated `use_r2b_ii_anov` retains `dop < 0.65` unguarded `async_nov_p1` relief only.
2. **`R1_v2` (`use_r1_plate=True, use_r1_v2=True`):**
   - Dual-site `"disp_min"` & `"disp_prev"` init to `disp_on` / `disp_r` in both `_admit_note` and `_run_step5b_restrike` (asserted in selftest `18_d2_dual_site_init`).
   - Updated strictly for `r1a_hit` (`base_rev_hit` untouched at `disp_on + 0.18` for `0.0` parity) via `disp_2f = max(disp_now, disp_prev)` iff `age_admit >= 2 and h_rel_db > -10.0 and (not is_am) and cd_k < 0.20`.
   - `R1b(i)` explicit two-branch: `((post_tot <= 0.05 * pk_r1) and (fast_jump_db < 3.0)) or (use_r1_v2 and (post_tot <= 0.08 * pk_r1) and (fast_jump_db < 0.0))` (never overwrites `prev["tot"]`).
3. **`R2a` & `R3b` kept verbatim.** **`R3a_v2`:** `r3a_rise_fac = 1.05` (default `1.10`).
4. **`R4_sub` (`use_r4_sub_only=True`):** Forwards `async_sub_witness` (`0.14`, `dk_sub == 12`) ONLY, passing `async_novelty=None` symmetrically in `Step 2b` & `Step 5`.

### `10`-Arm Matrix (`288` Items, `--include-shield` ON, `--include-sweep` ON, `0` `blind_v4` Queries)
1. `s1b_0_parity`: `{}` (all `False`, `r3a_rise_fac=1.10`) — exact `13/13 == 0.0` parity vs Phase 0b & `G03-S2a`
2. `s1b_r1v2`: `{use_r1_plate: True, use_r1_v2: True}`
3. `s1b_r2b_ii`: `{use_r2b_ii_anov: True}`
4. `s1b_r3v2`: `{use_r3_swell: True, r3a_rise_fac: 1.05}`
5. `s1b_r4_sub`: `{use_r4_sub_only: True}`
6. `s1b_core_12`: `R1_v2 + R2a`
7. `s1b_core_123`: `R1_v2 + R2a + R3a_v2/R3b`
8. `s1b_core_123_2bii`: `R1_v2 + R2a + R3a_v2/R3b + R2b-ii`
9. `s1b_core_123_r4sub`: `R1_v2 + R2a + R3a_v2/R3b + R4_sub`
10. `s1b_core_123_2bii_r4sub`: `R1_v2 + R2a + R3a_v2/R3b + R2b-ii + R4_sub`

---

## 4. Re-Scoped Chassis Gates, `30/30` SHAs & Selection Rule (`_ge_d` = `round(x - y, 6) >= 0`)

- **Re-scoped to `G04-S2` (logged as companions):** `d2/d4 < 2.30`, `short_med_rel_F density_micro >= 0.44`, `+0.008 M50_snd` leap (`0.2597`).
- **Hard Custody & Structural (`30/30` `PRE==POST` SHAs = `27` from `S1a` + `G04_S1B_ADDENDUM.md` + `g04_s1a_results.json` + `g04_s1a_events.json`):** `s1b_0_parity` `13/13 == 0.0`, `R0_01 == R0_02` exact on `G04/G03/G02` (`30/30`), `F1_INV == 0.0`, `nonfinite_count == 0`, `same_pitch_overlaps == 0`, `nonpos_dur == 0`, **`g04_short_lt_40ms == 0`**, **`short_lt_40ms_non_eof == 0`**, **`short_lt_40ms_set <= {("G02_TA::M1_03_3trk_center_m6dB", 58, 2.77, 2.80)}`**, `0` `blind_v4`/retired/enrollment/bank reads, `C:` free `>= 10.0 GB`.
- **Hard Safety:** `G04` ded rest `0/35`, mix dedup `0/51`; `G03/G02/G01` rest `0/54, 0/54, 0/36`; `G01 A5 sync_ctrl == 0/4`; `G04` & **`G03` `M6_07/08 == 0/0`**; `M7_08` `oct<=1, other<=1, dur<=0.04s`; `sweep <= 1/468` (when `use_r1_plate=True`, else `<= 6/468`); `M7_06` `>= 5/6 (tp>=5)` (when `use_r2a_restrike=True`, else `>= 3`); `M7_03 == 3` (when `use_r1_plate=True`); `M7_10 fp<=1`, `M1_08 fp<=5`, `R0_06 clack<=1 & trem<=3`, `M2_04 Off50>=0.50`, `M3_05 k_hat==1`, `M5_01..04 == 1.000`; density caps `2trk <= 1.15`, `all_8 <= 1.10`.
- **Non-Regression Floor:** `G04 TB M50_snd >= 0.2500`, `Off50 >= 0.0900`, `Fr100 >= 0.3800`, `TrackF1 >= 0.2200`, `TA8 >= 0.7950`, `G03 TB >= 0.2817`, `G03 TA7 >= 0.7783`, `G02 TB >= 0.4475`, `G01 TB >= 0.3982`.
- **Pre-Registered Selection Rule (among `100%`-passing chassis arms with `use_r1_plate=True` and `use_r2a_restrike=True`):**
  1. Lowest `sweep rest_fp` (`0` beats `1`).
  2. Highest `G04 TB M50_snd`, requiring **`>= +0.0015`** over a simpler strictly-nested passing subset (else simpler wins).
  3. Tie-break (`|Δ| <= 0.0005`): 4-suite macro `M50` (with `30`-mix weighted `M50` companion) -> `G04 TB` median -> `TA8` -> fewest active flags.
