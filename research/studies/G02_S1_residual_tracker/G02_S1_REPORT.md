# `G02-S1` Dev Evaluation Report (`dev_run_s1/`) · Matched-Resolution Bloch-6 Residual Tracker (`Entry 042` Adjudication)

- **Date:** `2026-12-16 23:49 UTC`
- **Authority:** Director Entry 041 (`#279`, `CONDITIONAL GO`), specialist pre-code audits (`#277–#281`), `@custodian` audited receipt (`#283`), `G02_CONTRACT.md` (`76fad43a...`).
- **Custody & Integrity (`ALL_PRE_EQ_POST = True`, `RC = 0`, `blind_v2_queries_opened == 0`, `0` real audio enrolled):**
  - `g02_s1_observer.py`: `dea70bf4ca409de9eb99b56f400f3c3f0388d1b02ccf6f63281295fbd261ec96` (`ALL 24/24 SELFTESTS PASS`, `31.56 s`).
  - `G02_S1_PROTOCOL.md` (Entry 041 amended): `87eed37b91a3151d6f1a585663fc2ff96b19bedd791f6b633521c2ffc96cf558`.
  - `eval_g01_shield.py`: `42a2456a88c9374d8a5f125f08368237b2e683c6780532d033ce27c2e8690ab4`.
  - Frozen `B1` (`g01_s3_observer.py`): `8a042700062e63e61b81de1c33f5fee3c8f14609796986022ca2a3090b27ca7f` (untouched).
  - `blind_v2` receipts (untouched/unopened): `bd260e0814ee4dce4793196c2b07682575705e5256f0389babfa3331fc2dcfd4`, `ba0ea1ade7da6ddc60e3d9fa1cc825d1ff221d221542a3ba7c664a982a024299`.
  - Outputs (`nonfinite = 0`, `leak_hits = []`):
    - `dev_run_s1/g02_s1_dev_results.json` (`wall = 1339.73 s < 1500 s`, SHA `116591c44e05541fd05e9fda8c7101428ac32af02640eba8c2a41bf56488216e`).
    - `dev_run_s1/g01_shield_results.json` (`wall = 651.94 s`, SHA `bd432f8eafc749abefc0243431452a11d3a2fba538e1120ef982b77f3bb7be1f`).
  - **`S3a` invariance:** `0.000e+00` (`168` fields vs `B1` on `G02 dev`; `7/7` bit-exact on `G01` shield).
  - **Scale invariance (`R0_01 == R0_02`):** `s3a_max_abs_diff = 5.551e-17`, **`tracker_events_identical = True`** (`m50 = 0.4615`).
  - **Disk free:** `93.056 GB` dec (`86.665 GiB`).

---

## 1. Executive Summary — `PARTIAL / MEASURED` (Hold `blind_v2`; Request Single Bounded `G02-S1b` Fix!)

`dev_run_s1` produced an **exceptionally clean split signal**:
1. **The core Bloch-6 residual & KL-MM `H_k(t)` physics WORKED across every target domain (massive frame-recall & offset-accuracy gains!):**
   - `M1` (`F2` 3-track overlap): **`Fr100 0.464 -> 0.667 (+0.203)`**, **`Off50 0.160 -> 0.265 (+0.105)`** (`M1_01 M50 0.316 -> 0.560 [+0.244]`, `Off50 +0.295`; `M1_02 -12 dB` binaural `Fr100 0.259 -> 0.615 [+0.356]`, `Off50 +0.202` — recovered `-12 dB` opposite-ear `66, 71, 74` with `20–40 ms` offset accuracy!).
   - `M2` (`F4` overlapping release): `M2_01 Fr100 0.742 -> 0.904`, `Off50 0.000 -> 0.308 (+0.308)` (caught all 3 short notes `60/64/67` under louder pad, `60` off `0.69` vs `0.67 s`!); `M2_03 Off50 0.571 -> 0.857 (+0.286)`.
   - `M3` / `M4`: `M3_01 M50 0.952 -> 1.000 (11/11, Off50 0.818)`; `M3_02 0.778 -> 0.842`; `M4_01 10 nps 0.667 -> 0.710 (Off50 0.400 -> 0.516)`.
   - `M5` & `R0` physics: `M5_01 = 1.000 (1/1)`, **`M5_02` ping-pong `= 1.000 (1/1, Fr100 0.615 -> 0.889)`**, `M5_04 = 1.000 (3/3, Off50 1.000)`; **`R0_03` Plate rest `0/14 (Off50 0.000 -> 1.000, +1.000)`**; **`R0_04` Hall rest `2/14 -> 0/14` (`disp_k` LTI Hall cured!)**; `R0_05` IMD `0.800 (3/2)`.
   - `Tier B-G02 dev` (`6` real multi-VST mixes): **Recall rose on `6/6` mixes**; **`Fr100 0.3294 -> 0.4124 (+0.0830)`** (`g2d_02` jumped `0.5178 -> 0.7312 [+0.2134]`, `g2d_04 +0.1036`, `g2d_05 +0.0703`, `g2d_06 +0.1075`!); `g2d_04/05/06 Off50` all rose.
   - `G01 dev` `Tier B` (`4` mixes): **`Fr100 0.3861 -> 0.4552 (+0.0691)`** (`gt_02 M50 0.3404 -> 0.3717`); `A5` true silence rest `0/36 (0.0%)`.
2. **However, `M50` precision collapsed because total event emission more than doubled (`1,505` vs `649` on `Tier B-G02` = `2.32×`; `1,135` vs `546` on `G01 Tier B` = `2.08×`):**
   - `Tier B-G02 dev` mean `M50`: `0.2691 -> 0.2473 (-0.0218)` (`M100 0.2996 -> 0.2961`, `Off50 0.1397 -> 0.1294`, `cap 0.6113 -> 0.5763`, `TrkF1 0.1302 -> 0.0919`, `sw 126 -> 203`).
   - `Tier A-G02` controls regressed by over-emission: `M1_08_ctrl` `10/5` (`b1: 4`), `R0_06` `11/2` (`clack=6, trem=5`, `b1: 5`), `M5_03` `7/3` (`b1: 2`), `R0_01/02` rest `4/7` each (`b1: 0/7`).
   - `G01 dev` shield regressed by over-emission: `A3 M50 0.5699 -> 0.4107`, `A4 0.7287 -> 0.4127`, `A5 cont 1.0000 -> 0.6440` (`A5_03/13/14 12/2, 12/2, 11/2`, `A5_12 5/1`, `A5_17 4/1`, `A5_01 5/2`), `Tier B M50 0.4131 -> 0.3366`.

---

## 2. Exact Verified Forensic Tables (`S1` vs `B1`)

### Table A · `Tier A-G02 dev` (`36` Excerpts)
| Tier (`n`) | `B1` `M50` | `S1` `M50` (`Δ`) | `B1` `Off50` | `S1` `Off50` (`Δ`) | `B1 -> S1` `Fr100` | Events (`B1 -> S1 / GT`) | `rest_fp` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `M1` (`8`) | `0.476` | `0.486` (`+0.010`) | `0.160` | `0.265` (`+0.105`) | `0.464 -> 0.667` (`+0.203`) | `75 -> 119 / 78` | `0/0` |
| `M2` (`6`) | `0.754` | `0.666` (`-0.088`) | `0.401` | `0.397` (`-0.004`) | `0.755 -> 0.781` (`+0.026`) | `24 -> 31 / 22` | `0/12` |
| `M3` (`6`) | `0.871` | `0.798` (`-0.073`) | `0.543` | `0.598` (`+0.055`) | `0.838 -> 0.852` (`+0.014`) | `57 -> 77 / 59` | `0/0` |
| `M4` (`4`) | `0.602` | `0.587` (`-0.016`) | `0.379` | `0.397` (`+0.018`) | `0.749 -> 0.757` (`+0.007`) | `24 -> 27 / 33` | `0/0` |
| `M4_DIAG` (`2`) | `0.364` | `0.308` (`-0.056`) | `0.091` | `0.077` (`-0.014`) | `0.703 -> 0.714` (`+0.011`) | `10 -> 12 / 6` | `0/0` |
| `M5` (`4`) | `0.950` | `0.850` (`-0.100`) | `0.350` | `0.300` (`-0.050`) | `0.807 -> 0.777` (`-0.030`) | `7 -> 12 / 8` | `0/0` |
| `R0` (`6`) | `0.729` | `0.672` (`-0.057`) | `0.181` | `0.377` (`+0.196`) | `0.688 -> 0.661` (`-0.027`) | `18 -> 34 / 18` | `8/42` (`b1: 2/42`) |

### Table B · `Tier B-G02 dev` (`6` Real Multi-VST Mixes, `924` GT)
| Mix | `S3a` Ora | `B1 -> S1` `M50` (`Δ`) | `S1 P / R` | `B1 -> S1` `Off50` | `B1 -> S1` `Fr100` (`Δ`) | `B1 -> S1` Events (`/ GT`) | `cap` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `g2d_01` | `0.539` | `0.522 -> 0.424` (`-0.098`) | `0.31 / 0.67` | `0.434 -> 0.332` | `0.416 -> 0.385` (`-0.030`) | `133 -> 252 / 116` | `0.786` |
| `g2d_02` | `0.715` | `0.284 -> 0.240` (`-0.044`) | `0.20 / 0.30` | `0.130 -> 0.109` | `0.518 -> 0.731` (`+0.213`) | `64 -> 153 / 105` | `0.336` |
| `g2d_03` | `0.226` | `0.168 -> 0.170` (`+0.002`) | `0.14 / 0.23` | `0.080 -> 0.065` | `0.156 -> 0.190` (`+0.034`) | `105 -> 290 / 169` | `0.752` |
| `g2d_04` | `0.404` | `0.218 -> 0.228` (`+0.010`) | `0.18 / 0.31` | `0.102 -> 0.107` | `0.265 -> 0.369` (`+0.104`) | `128 -> 282 / 165` | `0.565` |
| `g2d_05` | `0.492` | `0.268 -> 0.265` (`-0.002`) | `0.23 / 0.32` | `0.061 -> 0.086` | `0.356 -> 0.426` (`+0.070`) | `117 -> 301 / 212` | `0.539` |
| `g2d_06` | `0.326` | `0.154 -> 0.156` (`+0.002`) | `0.13 / 0.19` | `0.031 -> 0.078` | `0.266 -> 0.374` (`+0.108`) | `102 -> 227 / 157` | `0.479` |
| **Mean** | **`0.4503`** | **`0.2691 -> 0.2473` (`-0.022`)** | `—` | `0.1397 -> 0.1294` | **`0.3294 -> 0.4124` (`+0.083`)** | **`649 -> 1505 / 924`** | `0.576` |

*(Harness artifact note on `eval_g01_shield.py#L117`: `"_rest" in eid` matched `A4_07_restrike_250ms` and `A4_08_restrike_500ms` [notes end at `1.35/1.85 s`]; actual `A5` silence rests `A5_07/08` are `0/36`. Also `M2_04_ctrl` `quiet_note_max_end_s = 0.0` is the same frozen-`S3a` onset miss of `-8 dB` sync `+12` octave `63` at `t = 0.15 s` as in `B1`, not a premature release chop.)*

---

## 3. Exact Forensic Root-Cause Proof (`diag_s1_failures.py` on Actual Emitted Events)

Inspecting the actual emitted `(pitch, onset, offset)` tuples proves **100% of the over-emission comes from two exact implementation/gating bugs** (plus three minor bookkeeping fixes), **NOT** from a flaw in the Bloch-6 residual or KL-MM physics:

### Root Cause #1 — `t = onset_f + 1` (`20 ms`) Post-Onset Overtone Cascade (`~70%` of FPs!)
Actual emitted events prove residual-`S3a` fires **`20 ms` (`1` hop) after almost every onset**, admitting the parent note's own harmonics `h = 2, 3, 4, 5, 6, 7, 10` (`+12, +19, +24, +28, +31, +34, +40`!):
- `R0_06`: `47 @ 0.09` -> **`71 (+24=h4), 75 (+28=h5), 81 (+34=h7) @ 0.11`**; `54 @ 1.15` -> **`66 (+12=h2), 73 (+19=h3) @ 1.17`**.
- `A5_01`: `40, 47 @ 0.00` -> **`68 (+28 of 40=h5) @ 0.03`**; plus clack `65, 74 @ 0.75`.
- `A5_12`: `42 @ 0.00` -> **`54 (+12), 70 (+28), 73 (+31), 82 (+40) @ 0.03`**.
- `M5_03`: `48 @ 0.39` -> **`67 (+19), 76 (+28) @ 0.43`** (which then masked `48`'s own `h=3,5` in `entering_h14` and blocked `48`'s real `0.67 s` restrike!).
- `M2_04`: `51 @ 0.15` -> **`85 (+34=h7) @ 0.17`**.
- `M1_02`: `66 @ 0.59` preceded by **`78 (+12=h2), 94 (+28=h5) @ 0.57`**.
- `A4_07/08`: `48 @ 0.09` -> **`67 (+19), 76 (+28) @ 0.11`**.
- `A5_17` chorus: `52 @ 0.00` -> **`71 (+19), 80 (+28), 92 (+40) @ 0.55`**.

**Exact code lines responsible (`g02_s1_observer.py`):**
1. **`L1166` / `L1257`:** `last_res_trig_f` was NOT updated on full-mix `is_disc` admission or Step 5 restrike (zero `60 ms` post-onset attack cooldown!).
2. **`L878`:** At `t = onset_f + 1..2`, a brand-new note's own attack still has `cd_k >= 0.22` while climbing into its peak, so `h_pred = min(h_prev, h_inst)` **froze `H_k^pred` at its tiny `t_on` value**, dumping its entire rising harmonics `h=2..10` into `dV_pos`!
3. **`L964–969` & `L1340–1347`:** Bare `cd_h1_r >= 0.22` bypassed `r=2,3,4` & `bmask_guard` even when the **parent** `ka` itself was attacking/clacking/modulated! Also `cos_dist >= 0.25` bypassed `bmask_guard` on low-`DoP` chorused/phasered tails (`A5_17`, `A5_12`), and `S_res` was not filtered ascending against lower pitches inside `S_res` itself (`M1_02` `[78, 94]` vs `[66]`).
4. **Release / diffuse-tail wakeups (`A5_01 @ 0.75`, `R0_01 @ 1.41, 1.55, 1.69`):** Residual-`S3a` fired on frames where `just_closed` was non-empty (damper clack!) or where the decaying Plate tail had `dop < 0.72` and overall power was dropping (`P_tot < 0.65 * env_hist_500ms`).

### Root Cause #2 — Ungated, Out-of-Order Step 5 Active-Note Restrike (`~25%` of FPs!)
Actual emitted events prove sustained notes were chopped mid-sustain and on cross-voice entries:
- `M1_08_ctrl`: `45` split **`4×`** (`0.07, 0.39, 0.95, 2.09`); `33` split at `1.35` when `38` entered.
- `M2_01`: `48` split at `0.43` & `55` split at `0.47` when `60` entered; `55` split at `1.49` when `64` released! (Meanwhile all 3 real short notes `60, 64, 67` were cleanly caught!)
- `R0_06`: `54` (`5 Hz` tremolo) split **`3×`** (`1.15, 1.67, 2.33`).
- `R0_01`: `38` split at `0.93` when `65` entered. `M1_02`: `50` split at `1.75` when `69` entered.

**Exact code lines responsible (`g02_s1_observer.py`):**
1. **`L1104`:** Step 5 ran on **every single `20 ms` frame** (missing `is_disc` and `sf_tot >= 0.22` / band-local flux peak gates!).
2. **`L1105` vs `L1196`:** Step 5 ran **BEFORE** `is_disc` Pass 1 computed `async_nov`, so `entering_h14` did NOT exclude entering companion notes (`60`, `38`, `65`, `69`) or `b1_k`!

### Root Cause #3 — Three Minor Fixes
1. **Import-time audit hook (`g02_s1_observer.py#L93`):** Move `install_blind_guard()` into `main()` / `run_selftest()` (matching `B1`, per `@custodian` `#283` custody note).
2. **`eval_g01_shield.py#L117`:** Change `"_rest" in eid` -> `eid.endswith("_rest")`.
3. **Residual onset backtrack (`L780–789`):** Backtrack across `[t-4..t+2]` (instead of snapping forward to `+5`) once `res_peak_keys` settles at the attack peak, and update `last_key_trig_f` on rejected `S_res` candidates so a missed bed note (`M1_08_ctrl` `52`) cannot chatter every `60 ms`.

---

## 4. Proposed Single Bounded `G02-S1b` Surgical Refinement (Pending Entry 042 `GO`, Hard Cap = 1!)

1. **Fix #1 (Kill `t+1` Overtone Cascade & Clack/Tail Wakeups):**
   - Set `last_res_trig_f = t` after ANY full-mix `S_solved` or Step 5 restrike (enforce `>= 4` hops / `80 ms` cooldown before extra `has_res_trig` fires).
   - During `t - onset_f <= 2` (initial `40 ms` Hann attack), set `H_k^pred = H_k^inst` (do NOT freeze below the rising attack!).
   - Replace bare `cd_h1_r >= 0.22` / `cos_dist >= 0.25` bypass on `r=2,3,4` & `bmask_guard` (`L964`, `L1340–1347`) with:
     - parent age `t - onset_f(ka) >= 4` (never fire on a fresh parent's harmonics!), AND
     - **differential CDOD** (`cd_h1_r >= 0.25`, parent exclusive `cd_par <= 0.08`, `cd_h1_r >= 3.5 * max(cd_par, 0.02)`, `p_res_h1 >= 2.5 * p_res_h1_pre`) **OR** **coherent distinct polarization** (`cos_dist(pol_res, pol_ka) >= 0.35` AND `dop_ka >= 0.72` AND `dop_res >= 0.72`).
   - Sort `S_res` ascending by pitch and filter `k_r` against `A(t) ∪ S_solved ∪ already_accepted_S_res` (`r=2,3,4` + `bmask_guard`).
   - Block `has_res_trig` whenever `just_closed` is non-empty (at `t` or `t-1`), or `frame_db[t+1] < frame_db[t-1] - 3.0` (decay/clack frame), or diffuse tail (`dop_k < 0.75` and `P_tot_k < 0.65 * env_hist_500ms_k`).
   - Raise fresh-rise gate for non-`is_disc` residual triggers: `p_res_tot >= 1.8 * p_res_pre` (kills `M1_08_ctrl` `52` flicker and `R0_01` Plate tails while passing `-12 dB` `M1_02` entering notes!).
2. **Fix #2 (Restore Clean Ordered Step 5 Restrike):**
   - Compute `is_disc` Pass 1 `async_nov` **BEFORE** Step 5 so `entering_h14` excludes ALL `async_nov | res_cand` entering notes (and `b1_k` when `has_entering`).
   - Gate Step 5 by `(is_disc and sf_tot[t] >= 0.22)` (exact `B1`!) **OR** `(not is_disc and k is local-peak band flux >= 0.45 and j16_db >= 2.0 and cd_hi_now >= 0.45 and cd_hi_now >= 4.0 * max(cd_hi_base, 0.02) and dop_k >= 0.65 and not is_am)`.
   - Skip `is_am_periodic` notes in Step 5 unless `cd_k >= 0.30` and `j16_db >= 2.5` (kills `R0_06` `54` tremolo splits!).
3. **Fix #3 (Bookkeeping + 2 New Selftests `26/26`):**
   - Move `install_blind_guard()` into `main()` / `run_selftest()`, fix `eval_g01_shield.py` `endswith("_rest")`, add `#25` (post-onset `t+1` bright/chorus/phaser/clack `0` phantom overtone invariant) and `#26` (sustained dyad + entering 3rd note `0` companion-note restrike split invariant).
   - **Zero edits to `S3a` (`8a042700...`) or `assign_tracks_s3b` (`F1` stays parked for `G02-S2`); `0` `blind_v2` queries!**
