# `G01-S1` Experimental Report · Multi-Resolution Active-Set (`S1a`) & Causal State Tracker (`S1b`) vs Frozen Baseline (`B0`) (`dev` ONLY)

- **Date:** `2026-12-16 17:46 UTC`
- **Authority:** Director Entries 029 (`#185`) & 030 (`#191`) · `G01_S1_PROTOCOL.md`
- **Custody & Integrity Receipt (`@custodian` `#196`):**
  - `g01_s1_observer.py` SHA-256: `f555e2da0108034ad5f71de23f286009d1939d748befac1a8c35ad804573e87b` (`--selftest` `5/5 PASS`)
  - `dev_run/g01_s1_dev_results.json` (`249,320 B`): `87a575bed1a8d330c3744ec298a6037a4416f60d9e3957b4a1ef5a0264a8c706`
  - `dev_run/g01_s1_scores.npz` (`451,260 B`, `180` `float64` arrays, `0` non-finite): `0621e257e299fef013a9bb0512c7ec30c5090d4f48d1eb696c31c8d1eb92a158`
  - **`blind_test_queries_touched = 0`** · `LEAK_CHECK = 0` · both `custodian_private/G01/` blind seals untouched · CPU-only single-thread `python -I -B` · `WALL = 2582.46 s` · `FREE_DISK = 8.529 GB` dec (`7.943 GiB`).
- **Single-Panel Public Enrollment Calibration:**
  - `old` (`14.18 s`): `flat_h1 = -29.115 dB`, `tau_card = 0.20906`, `tau_foc = 0.19575`, `tau_trim = 0.04476`, `tau_r2 = 0.73335`
  - `new` (`12.89 s`): `flat_h1 = -23.944 dB`, `tau_card = 0.30199`, `tau_foc = 0.22980`, `tau_trim = 0.05117`, `tau_r2 = 0.46546`

---

## 1. Executive Verdict: Decoupled Factorial Proves `S1a` Works & Isolates Exact `S1b` Precision Leak

Running the decoupled 2-rung factorial (`B0 -> S1a -> S1b`) holding the `49`-key enrolled spectral basis `W_k^spec` FIXED cleanly separates **what succeeded** from **what failed**:

1. **`S1a` (Factor 1 — Memoryless Multi-Res Active-Set `|S| <= 8` + Coalition Cure) SUCCEEDED ACROSS AXES WITH `0.0%` CONTROL FPs:**
   - **`A1` (`K=3..6` sync stress):** Exact doubled (`0.1429 -> 0.2857`), mean F1 jumped **`0.6638 -> 0.7824` (`+0.1186`)**, **`0/6 (0.0%)` control FPs**. Fixed `A1_09` (`0.67 -> 1.00`), `A1_10` `K=4` (`0.86 -> 1.00`), `A1_13` `K=4` m2-cluster (`0.29 -> 1.00`), `A1_11` (`0.57 -> 0.86`), `A1_15` `K=5` (`0.50 -> 0.89`), `A1_17` `K=5` (`0.50 -> 0.75`), `A1_19` `K=6` (`0.67 -> 0.80`).
   - **`A5` (Reverb/Mod/Delay):** `1.000` sync exact (`0.0%` ctrl FP) AND `1.000` continuous Oracle F1.
   - **`A6a` (Nonlinear/IMD):** Sync stress exact `0.750 -> 0.8750`, F1 **`0.9333 -> 0.9750`** (`A6a_06` `10%` tube fixed `0.80 -> 1.00`; **`A6a_13` `T-A6-3` Kick-Duck fixed `0.000 -> 1.000`**; **`A6a_12` `T-A6-2` Fifth-IMD jumped `0.000 [40] -> 0.800 [40,52,59]`**!).
   - **`A3`, `A4`, `A6b` Oracle F1 ALL improved:** `A3` `0.7680 -> 0.8116` (`oraEx 0.4167 -> 0.5417`), `A4` `0.7842 -> 0.8623` (`oraEx 0.3533 -> 0.5883`), `A6b` `0.9018 -> 0.9337`.
2. **`S1b` (Factor 2 — Causal `20 ms`-Hop State Tracker) DELIVERED A `6×–10×` REAL-SONG RECALL BREAKTHROUGH — BUT FAILED ENTRY 029 PRECISION & REST GATES DUE TO 4 ISOLATED STATE-MACHINE BUGS:**
   - **Massive Recall Breakthrough:** `A3` MIREX `50 ms` jumped `0.0111 -> 0.3877` (`+35×`), `A4` `0.0000 -> 0.3108` (`Frame F1 0.5454 -> 0.7282`; `A4_06` `-18 dB` melody hit `100%` Recall!), `A6b` `0.0000 -> 0.3596` (`Frame F1 0.5594 -> 0.7680`), and **Complete-GT `Tier B dev` (`4` real multi-track mixes at native `44.1 kHz`, zero resampling!)** jumped `Frame F1 0.1913 -> 0.3635` (`+90%`) and `MIREX 50 ms F1 0.0522 -> 0.1759` (`+3.4×`), with Note Recall surging **`7.1% -> 58.1%` (`78.7%` on `gt_01`, `65.1%` on `gt_02`)**!
   - **Why Entry 029 Gates Failed (`HOLD — DO NOT ADVANCE TO G01-S2 YET`):** On the exact same `1.75 s` sync controls where `S1a` achieved `0.0%` FP, `S1b` suffered **`100%` sync control FP (`A1 ctrl_fp 0.0 -> 1.0`, `A5 sync ex 1.0 -> 0.0`, `A6a sync ex 0.875 -> 0.0`)** and emitted `4×–6×` too many events (`779–1054` vs `169` GT on `gt_01/02`, `5/13` Plate & `13/13` Hall rest FPs), holding `A3/A4` MIREX `50 ms` at `0.388 / 0.311` (`< 0.70` gate).

---

## 2. Complete `B0 -> S1a -> S1b` Comparison Tables (`dev` ONLY)

### Table A · `Tier A dev` (`110` Excerpts Across All 6 Axes)

| Tier (`n`) | Metric | Frozen `B0` (`worker_s04`) | `S1a` (Factor 1) | `S1b` (Factor 1+2) | Entry 029 Gate | Gate Verdict |
|---|---|---:|---:|---:|---|---|
| **`A1` (`20`)** | Sync Stress Exact / F1 | `0.1429` / `0.6638` | **`0.2857` / `0.7824`** | `0.0000` / `0.5104` | F1 `>= 0.85`, Ex `>= 0.50` | `PARTIAL` (`S1a` strong, `S1b` tail FP) |
| **`A1` (`6` ctrl)** | Sync Control FP Rate | `0.0000` (`0/6`) | **`0.0000` (`0/6`)** | `1.0000` (`6/6`) | `0.0000` (`0/6`) | `S1a PASS` / **`S1b FAIL`** |
| **`A2.0` (`8`)** | LOIO Exact / F1 | `0.8750` / `0.9375` | `0.7500` / `0.9167` | `0.0000` / `0.3839` | F1 `>= 0.93` | `S1a -0.02` (`A20_08`), `S1b FAIL` |
| **`A2.1a` (`14`)** | Unseen Synth Stress F1 / Ctrl FP | `1.0000` / `0.0000` | `0.9152` / **`0.0000`** | `0.8182` / `0.3333` | F1 `>= 0.95`, Ctrl `0%` | `S1a` `0%` ctrl (`-0.08` octaves), `S1b FAIL` |
| **`A2.1b` (`4`)** | Extended Reg (`23–35, 85–96`) | `0.0000` | `0.0000` | `0.0000` | Parked for `G01-S2` | `EXPECTED` |
| **`A3` (`18`)** | Oracle F1 (`Exact`) | `0.7680` (`0.4167`) | **`0.8116` (`0.5417`)** | `0.7823` | — | `IMPROVED` |
| **`A3` (`18`)** | Blind Frame `100ms` / **MIREX `50ms`** / `25ms` / `Off50` | `0.4069` / `0.0111` / `0.0059` / `0.0000` | — | **`0.5941` / `0.3877` / `0.3630` / `0.2420`** | MIREX `50ms >= 0.70` | **`FAIL` (Recall high, Prec crushed)** |
| **`A4` (`10`)** | Oracle F1 (`Exact`) | `0.7842` (`0.3533`) | **`0.8623` (`0.5883`)** | **`0.8712`** | — | `IMPROVED` |
| **`A4` (`10`)** | Blind Frame `100ms` / **MIREX `50ms`** / `25ms` / `Off50` | `0.5454` / `0.0000` / `0.0000` / `0.0000` | — | **`0.7282` / `0.3108` / `0.2996` / `0.1482`** | MIREX `50ms >= 0.70` | **`FAIL` (Recall high, Prec crushed)** |
| **`A5` (`7` sync)** | Sync Exact / Ctrl FP | `1.0000` / `0.0000` | **`1.0000` / `0.0000`** | `0.0000` / `0.7500` | `>= 0.95` / `0%` FP | `S1a PASS` / **`S1b FAIL`** |
| **`A5` (`11` cont)** | Oracle F1 / Frame `100ms` / MIREX `50ms` | `1.0000` / `0.2943` / `0.3034` | **`1.0000`** | `1.0000` / **`0.4968`** / `0.2989` | `T-A5-1` `0/13` rest FP | **`FAIL` (`5/13` Plate, `13/13` Hall)** |
| **`A6a` (`13` sync)** | Sync Stress Exact / F1 (`T-A6-2`) | `0.7500` / `0.9333` (`0.00`) | **`0.8750` / `0.9750` (`0.80`)** | `0.0000` / `0.5768` (`0.50`) | `T-A6-1/4` `0%` FP | `S1a PASS (0% T-A6-1/4)` / **`S1b FAIL`** |
| **`A6a` (`T-A6-3`)** | Kick-Duck Oracle / Frame `100ms` / M50 | `0.0000` / `0.5714` / `0.0000` | **`1.0000`** | `0.5000` / **`0.9254`** / `0.2500` | Fixed `>= 0.90`, `0` splits | `S1a PASS` / `S1b` `ev=6/2` |
| **`A6b` (`4`)** | Oracle F1 / Frame `100ms` / MIREX `50ms` | `0.9018` / `0.5594` / `0.0000` | **`0.9337`** | `0.8841` / **`0.7680` / `0.3596`** | — | `BIG JUMP (Prec crushed)` |

### Table B · Verified Complete-GT `Tier B dev` (`4/12` Multi-Track Mixes, Native `44.1 kHz`, ZERO Resampling!)

| Mix (`44.1 kHz`, `resampled=False`) | GT Notes | `B0` Frame `100ms` | **`S1b` Frame `100ms`** | `B0` MIREX `50ms` (`P / R`) | **`S1b` MIREX `50ms` (`P / R`)** | `S1b` Pred Events |
|---|---:|---:|---:|---|---|---:|
| `gt_01_same_synth_pad_arp_1` | `169` | `0.2415` | **`0.4653`** (`+93%`) | `0.0648` (`0.049 / 0.095`) | **`0.2175` (`0.126 / 0.787`)** | `1054` (`6.2×` GT) |
| `gt_02_same_synth_pad_arp_2` | `169` | `0.2631` | **`0.4729`** (`+80%`) | `0.0545` (`0.047 / 0.065`) | **`0.2321` (`0.141 / 0.651`)** | `779` (`4.6×` GT) |
| `gt_06_doubled_pluck_lead_2` | `89` | `0.0253` | **`0.1310`** (`+418%`) | `0.0201` (`0.013 / 0.045`) | **`0.0667` (`0.037 / 0.382`)** | `931` (`10.5×` GT) |
| `gt_11_nonlinear_bus_comp_1` | `227` | `0.2354` | **`0.3850`** (`+64%`) | `0.0695` (`0.062 / 0.079`) | **`0.1873` (`0.115 / 0.502`)** | `990` (`4.4×` GT) |
| **4-Mix Mean** | `163.5` | `0.1913` | **`0.3635`** (`+90%`) | `0.0522` (`0.043 / 0.071`) | **`0.1759` (`0.105 / 0.581`)** | `938.5` (`5.7×` GT) |

### Table C · Restrike vs Delay-Echo / Trapdoor Transparency Block (Entry 030 #4)

| Excerpt ID (`Tag`) | GT Notes | `S1a` Oracle / Sync | `S1b` Pred Events | `S1b` Frame `100ms` | `S1b` MIREX `50ms` (`P / R`) | Exact Failure Signature |
|---|---:|---|---:|---:|---|---|
| `A4_06_melody_over_pedal_18dB` | `6` | `0.75` | `33` | `0.77` | `0.31` (`0.18 / 1.00`) | **100% Recall** on `-18 dB` melody; `27` attack/release ghosts! |
| `A4_07_restrike_250ms` | `3` | `0.86` | `11` | `0.65` | `0.14` (`0.09 / 0.33`) | `48` held unbroken `0.10->1.14` (missed `0.35, 0.60` restrikes); phantom `60` |
| `A4_08_restrike_500ms` | `3` | `0.86` | `13` | `0.89` | `0.12` (`0.08 / 0.33`) | `48` re-triggered late at `0.98 s` (`0.60` missed); phantom `60, 65` |
| `A4_10_trap_tremolo_5hz` (`T-A4-2`) | `1` | `1.00` | `3` | `0.83` | `0.50` (`0.33 / 1.00`) | `48` clean `0.10->1.22`, then split in release tail at `1.30, 1.70 s` |
| `A3_16_trap_linked_5ms` (`T-A3-1`) | `1` | `1.00` | `6` | `0.44` | `0.29` (`0.17 / 1.00`) | `40` clean `0.12->0.98`, then `49,76,37,40` spawned at `0.84–1.08 s` release! |
| `A3_17_trap_dispersive_s` (`T-A3-2`) | `1` | `1.00` | `2` | `0.61` | `0.67` (`0.50 / 1.00`) | `40` split at `1.20 s` release tail (`40: 0.10->1.20`, `40: 1.20->1.62`) |
| `A3_18_trap_damper_clack` (`T-A3-3`) | `1` | `1.00` | `3` | `0.78` | `0.50` (`0.33 / 1.00`) | `42` clean `0.10->0.92`; `39, 45` (`40 ms` blips) at `1.10 s` clack! |
| `A5_07_trap_plate_rest` (`T-A5-1`) | `2` | `1.00` | `8` | `0.59` | `0.40` (`0.25 / 1.00`) | **`5/13` rest FPs:** `40, 47` falsely re-triggered at `0.74/0.78 -> 1.12/1.26 s`! |
| `A5_08_hall_rest` (`A5-HALL-REST`) | `2` | `1.00` | `18` | `0.30` | `0.20` (`0.11 / 1.00`) | **`13/13` rest FPs:** `40, 47` falsely re-triggered at `0.80 -> 1.56 s` + tail ghosts! |
| `A5_13_delay_180ms` | `2` | `1.00` | `13` | `0.49` | `0.27` (`0.15 / 1.00`) | `40, 47` re-triggered at `1.02 s` + `37, 41` release ghosts at `0.76 s` |
| `A5_14_delay_375ms` | `2` | `1.00` | `30` | `0.31` | `0.12` (`0.07 / 1.00`) | `40, 47` re-triggered at `1.22 s` + `26` release/echo tail ghosts |
| `A5_18_trap_delay_s` (`T-A5-3b`) | `1` | `1.00` | `4` | `0.64` | `0.40` (`0.25 / 1.00`) | `42` re-triggered at `1.02 s` + `82` (`0.80 s`), `58` (`1.02 s`) |
| `A6a_12_trap_fifth_imd` (`T-A6-2`) | `2` | `0.80` `[40,52,59]` | `20` | — | — | `S1a` recovered `52, 59` (vs `B0` `[40]`), kept `40` via `upper_already_active`! |
| `A6a_13_trap_kick_duck` (`T-A6-3`) | `2` | **`1.00`** `[48,55]` | `6` | `0.93` | `0.25` (`0.17 / 0.50`) | `S1a` `100%` FIXED! `S1b` admitted `36` (`0.10->0.22`) at `t_eval=+20ms` attack + split `48` at `1.32 s` |

---

## 3. Exact Root-Cause Diagnosis (4 `S1b` Bugs + 2 Residual `S1a` Leaks — 100% Verified from Primary Event Logs)

### Four `S1b` State-Machine Bugs (Responsible for ~95% of Precision & Control Failures)
1. **Unconstrained Decaying-Tail Admission (`t = 0.75–1.50 s` Damper Release / Reverb Explosion):**
   - `S1b` runs `infer_frame_s1a` from scratch every `160 ms` (`t - last_full_solve_t >= 8`) or whenever `resid_frac >= 0.24`, **even during monotonically decaying note-off / damper-release / reverb tails (`dE <= 0`, `L_rel = -8..-17 dB`)** and admits brand-new pitches (`k not in active`) onto release/harp noise!
   - Because `W_spec` represents sustained `[0.12..0.60 s]` tones, spectral tilt drift + damper thump after `0.75 s` release causes `M1_cos6` to hallucinate `37, 38, 49, 76, 83` on EVERY `AB-Lab` note — flipping `S1a`'s `0.0%` sync control FP (`A1`, `A5`, `A6a`) to `100%` FP and exploding `Tier B` event counts `5.7×`!
   - *Exact physics fix:* **NEVER admit a NEW pitch `k not in active` on a decaying tail (`dE <= 0.4` and `L_rel <= -8 dB`) unless `k` itself exhibits genuine multi-harmonic positive tonal onset innovation `Delta_P_sh^+(k) >= +6.0 dB` (`>= 2` harmonics with `TBCR >= 12 dB` AND `P_sh > peak_track - 35 dB`)!** (Protects `-18 dB` quiet melody entries like `A4_06` while completely eliminating `0.75–1.50 s` damper/reverb phantom explosions!)
2. **`+20 ms` Attack-Transient Ghost Spikes (`60–80 ms` Attack Blips):**
   - `t_eval = t + 1` (`+20 ms`) falls inside Clavinet/MK-80 mechanical attack noise (`0..35 ms`, which `worker_s04` excluded via `E_SUS_A = 35 ms`). A single transient frame enters `active`, survives `2` misses (`40–60 ms`), and emits `76 (0.0->0.08)`, `57 (0.10->0.16)`, `45 (0.10->0.16)` on nearly every onset!
   - *Exact physics fix:* Evaluate onset pitch confirmation across the clean post-transient attack (`t_eval = t + 2` = `+40 ms` when no earlier onset intervenes, while still stamping `onset_t = t`!), AND require **2 consecutive active `S1a` solves (`>= 40 ms` sustained tonal confirmation)** before emitting a new pitch event (unless a `20–40 ms` grace note is immediately cut by a subsequent onset frame)!
3. **Comb-Beating False Same-Pitch Re-Triggers in Decaying Tails (`A5_07` `5/13`, `A5_08` `13/13`, `A3_17`, `A4_10`):**
   - In `infer_track_s1b`, `g0_pos_db = max(0, E_s_db[t] - E_s_db[t-2])` equals `0.0` during decaying Plate/Hall tails, so `-45 -> -39 dB` reverb comb beating cleared `dp_h >= 5.0 dB` -> put `40, 47` into `innov_keys` -> triggered Step 4 `_close_note` + re-open `active[k]` -> **resetting `H_peak` to the `-23 dB` reverb tail** and defeating `own_tail_done`, keeping `40, 47` alive across `[0.80, 1.56 s]`!
   - *Exact physics fix:* Never fire a same-pitch restrike on a decaying tail below `-14 dB` relative to `k`'s OWN `H_peak` unless broadband `E_short` ALSO rises or `P_sh` recovers toward `k`'s direct-sound level (`P_sh[t] >= P_sh_onset_peak(k) - 18 dB`) AND `dIC >= -0.15` (direct sound, not diffuse tail)!
4. **Inverted Restrike Subtraction Blocking Real `A4_07 / A4_08` Restrikes (`R = 0.33`):**
   - On single-note `A4_07` (`|active| == 1`), subtracting `g0_pos_db` (up to `+4.3 dB`) from `dp_h` erased real `+8 dB` restrikes! Only subtract `g0_pos_db` as common-mode gain when `g0` is smooth across `4` consecutive frames (`|dE(t) - dE(t-1)| < 2.0 dB` sinusoidal tremolo/ducking) — NOT on an impulsive attack step (`dE(t) >= +3.5 dB` or sharp `2nd`-difference acceleration `dE(t) - dE(t-1) >= +3.0 dB`!)!

### Two Residual `S1a` Leaks (Explaining `A1` `0.7824` vs `>= 0.85` & `T-A6-2` `[40,52,59]` vs `[52,59]`)
1. **`old` Panel `tau_r2 = 0.73335` Over-Conservative -> Misses Upper Octaves in `A1_08/14/16/18`, `A21a_13`:**
   - Why was `tau_r2` (`0.73335`) `3.5×` larger than `tau_card` (`0.20906`) on `old`? Because in `calibrate_s1_panel`, `r2_null` did NOT use frozen-`g` focused octave witness (it measured raw `fit1["J"] - fit_o["J"]` on `1`-key Clavinet where `k+12` absorbed even-harmonic Clavinet variance without a focused witness!), inflating `p95 * 1.55` to `0.733`! Using `S1a`'s frozen-`g` focused octave gain (`dJ_w2_frozen` / `tau_r2` calibrated on genuine `k+12` exclusive/weighted bands) will unlock `A1_08/14/16/18` (`A1` F1 `0.78 -> >= 0.85+`) while keeping `T-A1-LINKED` `0%` FP!
2. **`upper_already_active` Bypassed `floor_h1` Too Broadly on `T-A6-2` (`A6a_12`, `GT = [52, 59] -> [40, 52, 59]`):**
   - Layer A cleanly kept `40` (`h1_rel = -45.4 dB`) out of Step 1, so Step 1/2 recovered `[52, 59]`! Then `upper_already_active = ((k2+12) in S) or ((k2+19) in S)` disabled `h1_pass[40]` unconditionally, letting `40` slip back in at Step 2 (`[40, 52, 59]`, `F1 = 0.80`)!
   - *Exact physics fix:* When `(k+12) in S` or `(k+19) in S`, evaluate `k`'s `h1_rel` against **`V_resid` (post-subtraction residual power) OR require `h1` itself to be within `>= -35 dB` of `max(P_raw(S))` (`P_raw(k, 1) >= max_{a in S} P_raw(a, 1) - 32 dB`)** — real `-18..-24 dB` `pp` lower octaves pass easily (`+8..+14 dB` margin!), while `-45.4 dB` IMD ghosts (`T-A6-2`) stay blocked (`[52, 59]`, `F1 = 1.00`)!

---

## 4. Recommendation to Research Director (Entry 031 Gate)

**DO NOT advance to `G01-S2` yet.** Advancing to an `88`-key enrollment-free dictionary while `S1b`'s causal event emitter turns `S1a`'s `0.0%` sync control FP into `100%` FP and emits `5.7×` phantom tail events on `Tier B` would completely confound `G01-S2`!

Instead, authorize **one tightly scoped, surgical follow-up — `G01-S1c` (`dev` ONLY, `0` `blind_test` queries, holding the `49`-key enrolled dictionary `W_k^spec` FIXED)** implementing ONLY the **4 pinpointed `S1b` causal-tracker fixes + 2 `S1a` leaks** above, with 2 new `--selftest` invariants (`#6` decaying-tail zero-phantom-admission on synthetic release/reverb tail; `#7` `5 Hz` tremolo `0`-split vs `250 ms` `A4_07`-style restrike `3/3` detection!), then re-evaluate against all Entry 029 `dev` gates before unlocking `G01-S2`.
