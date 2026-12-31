# `G02-S2` Evaluation Report (`dev_run_s2/`) · Entry 045 Audit & `G02-S2b` Design

- **Date:** `2026-12-17 01:24 UTC`
- **Authority:** `G02_CONTRACT.md` (`76fad43a...`), Director Entry 043 (`#297`), Director Entry 044 (`#303`, `CONDITIONAL GO`), `G02_S2_PROTOCOL.md` (v2, `6eadfaa5c164ca39a15fc40c945c0615d8b7ec24b5b01d2b1da9b2f7dae2b970`), and `@custodian` audited receipt (`#305`).
- **Custody & Integrity (`ALL_PRE_EQ_POST = True` [12/12], `RC = 0`, `blind_v2_queries_opened == 0`, `0` real audio enrolled):**
  - `g02_s2_clusterer.py`: `f85fdd1c7b5b083b5068a36cf13b5db62ecb0b4134ee4a66b8551fa151e6f62e` (`ALL 20/20 SELFTESTS PASS`, `2.59 s`, `install_blind_guard()` strictly out of import).
  - `cache_g02_s2_events.py`: `50c3ad361b1916d570a8e2e4ffa16ee5e3d94711b81d0c4388514f180c8566f1` (`wall = 1597.35 s`, `50` items).
  - `eval_g02_s2.py`: `d843f6b08cb328ec703026ae8810b23e62d80d160ce93d3c588d3b81d4109275` (`wall = 44.882 s`).
  - Frozen `B1` (`8a042700...`), archived `S1b` (`c659c0b3...`), `dev_run_s1/`, `dev_run_s1b/`, and both `blind_v2` receipts (`bd260e08...`, `ba0ea1ad...`) verified `PRE == POST`.
  - Outputs (`nonfinite = 0`, `leak_hits = []`, `1,200` NPZ arrays):
    - `dev_cache/g02_s2_event_cache.npz` (`1,420,714 B`, SHA `b6179f1093179b441a267190787ff8471e4153f98e15f378cc432b05332bbfc5`)
    - `dev_cache/g02_s2_event_cache.json` (`1,166,196 B`, SHA `fe63293552cfe31f75a8790ada4b1b9e8c52f0fb0003622ff3343a84c5bc62cf`)
    - `dev_run_s2/g02_s2_eval_results.json` (`845,734 B`, SHA `cca6b40c630d3d7be0e1d50deca503853589988856635e738b8df319676335b6`)
  - **Invariance:** `max_event_metric_delta = 0.000e+00` (`M50/M100/Off50/Fr100` untouched); **`r0_scale_track_id_identical = {'b1': True, 's1b': True, 'gt': True}`**; exact `s3b` `Track-F1` & `id_switches` parity asserted against `B1._score_track_f1`.
  - **Bonus `G01_TIER_B` `M50 -> M100` (confirms `+0.048` `S1b` Hann-clock lag for `G02-S3`):** `B1 0.4131 -> 0.4424 (+0.0293)` | `S1b 0.3657 -> 0.4136 (+0.0479)`.

---

## 1. Headline Breakthrough — `27 -> 2.2` Track Collapse & `+88%` `Track-F1` on Real Multi-VST Mixes!

### Table A · `G02_TIER_B` (`6` Real `16 s` Multi-VST Mixes, `924` GT, `mean K_gt = 2.83`)
| Arm | Tracker | `TrkF1` | `M60` | `TrkF1/M60` | `R100` | `Pur` | `ARI` | `NMI` | `sw` (`sw/m`) | `K_hat / K_gt` | `\|ΔK\|` | `exK` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `b1` | `k1` | `0.1862` | `0.2818` | `0.644` | `0.605` | `0.644` | `+0.167*` | `0.167*` | `0` (`0.000`) | `1.0 / 2.8` | `1.83` | `0.00` |
| `b1` | `s3b` | `0.1302` | `0.2818` | `0.405` | `0.403` | `0.945` | `+0.189` | `0.403` | `126` (`0.578`) | `27.5 / 2.8` | `24.67` | `0.00` |
| **`b1`** | **`g02s2`** | **`0.2458`** | `0.2818` | **`0.845`** | **`0.837`** | `0.850` | **`+0.709`** | **`0.732`** | **`14` (`0.064`)** | **`2.2 / 2.8`** | **`0.67`** | **`0.50`** |
| `b1` | `oracle_k` | `0.2600` | `0.2818` | `0.895` | `0.893` | `0.907` | `+0.765` | `0.768` | `21` (`0.096`) | `2.8 / 2.8` | `0.00` | `1.00` |
| `b1` | `adm` / `pol6` | `0.2447` / `0.1986` | `0.2818` | `0.853` / `0.705` | — | — | `+0.687` / `+0.369` | — | `18` / `8` | `2.3` / `1.7` | `0.50` / `1.17` | — |
| `s1b` | `k1` | `0.1847` | `0.2972` | `0.603` | `0.568` | `0.603` | `+0.000` | `0.000` | `0` (`0.000`) | `1.0 / 2.8` | `1.83` | `0.00` |
| `s1b` | `s3b` | `0.1378` | `0.2972` | `0.430` | `0.421` | `0.928` | `+0.221` | `0.447` | `149` (`0.613`) | `27.0 / 2.8` | `24.17` | `0.00` |
| **`s1b`** | **`g02s2`** | **`0.2588`** | `0.2972` | **`0.841`** | **`0.825`** | `0.841` | **`+0.686`** | **`0.698`** | **`21` (`0.086`)** | **`2.2 / 2.8`** | **`0.67`** | **`0.50`** |
| `s1b` | `oracle_k` | `0.2666` | `0.2972` | `0.869` | `0.857` | `0.876` | `+0.697` | `0.719` | `35` (`0.144`) | `2.8 / 2.8` | `0.00` | `1.00` |
| `s1b` | `adm` / `pol6` | `0.2472` / `0.2159` | `0.2972` | `0.794` / `0.727` | — | — | `+0.570` / `+0.406` | — | `29` / `14` | `2.2` / `1.8` | `0.67` / `1.00` | — |
| `gt` | `k1` | `0.5628` | `1.0000` | `0.563` | `0.563` | `0.563` | `+0.000` | `0.000` | `0` (`0.000`) | `1.0 / 2.8` | `1.83` | `0.00` |
| **`gt`** | **`g02s2`** | **`0.8298`** | `1.0000` | **`0.830`** | **`0.830`** | `0.830` | **`+0.623`** | **`0.624`** | `149` (`0.161`) | **`2.3 / 2.8`** | **`0.50`** | **`0.67`** |
| `gt` | `oracle_k` | `0.8436` | `1.0000` | `0.844` | `0.844` | `0.846` | `+0.609` | `0.630` | `215` (`0.233`) | `2.8 / 2.8` | `0.00` | `1.00` |
| `gt` | `adm` | `0.8463` | `1.0000` | `0.846` | `0.846` | `0.846` | `+0.678` | `0.683` | `107` (`0.116`) | `2.3 / 2.8` | `0.50` | `0.67` |

*\*Note: `b1 k1` `ARI/NMI = +0.167` is an evaluator edge case on `g2d_02` where `b1` matched only `1` of `2` GT tracks (`1/6 = 0.167`); see `S2b-4`.*

- **Per-mix `G02_TIER_B` (`g02s2`):**
  - `g2d_01` (`Keyscape+Trilian`, `22 -> 2/2`): **`R = 1.00`, `ARI = +1.00`, `sw = 0` on ALL 3 arms** (`b1 0.546`, `s1b 0.568`, `gt 1.000`)!
  - `g2d_02` (`24–25 -> 2/2`): `b1 R=1.00 (sw=0)`, `s1b R=0.97 (ARI=+0.88, sw=2)`, `gt 0.924 (ARI=+0.71, adm 0.943)`.
  - `g2d_03` (`32–34 -> 2/3`): `b1 R=0.96 (sw=0)`, `s1b R=0.96 (sw=0)`, `gt 0.710` (merges `T0` & `T1` which share `ild ≈ +0.38` despite `ms +0.89 vs +0.28`, `disp 0.03 vs 0.24`, `reg -0.50 vs +0.25`!).
  - `g2d_04` (`29–33 -> 3/3` on all 3 arms!): `b1 R=0.88`, `s1b R=0.94 (ARI=+0.78, sw=4)`, `gt 0.897`.
  - `g2d_05` (`22–26 -> 2/3` on `b1/s1b`, `3/3` on `gt`!): `b1 0.158` (`oracle_k 0.243, R=0.85`!), `s1b 0.190` (`oracle_k 0.230`), `gt 0.849` (`adm 0.887`).
  - `g2d_06` (`29 -> 2/4`): `b1 0.116`, `s1b 0.096`, `gt 0.599` (`oracle_k 0.681`).

### Table B · `M3` (`6`), `G01_A6B` (`4`), `G01_TIER_B` (`4`), & `G02_TIER_A_ALL` (`36`)
| Slice | Arm | `k1` `TrkF1` | `s3b` `TrkF1` (`K`) | `g02s2` `TrkF1` (`R`, `ARI`, `K`, `\|ΔK\|`, `sw`) | `oracle_k` `TrkF1` (`R`) |
|---|---|---:|---:|---|---:|
| **`M3` (`6`)** | `b1` | `0.5454` | `0.6791` (`4.2`) | **`0.7308`** (`0.824`, `+0.474`, `1.7/2.2`, `0.50`, `sw=2`) | `0.8128` (`0.929`) |
| `M3` (`6`) | `s1b` | `0.5591` | `0.6523` (`4.3`) | **`0.7291`** (`0.839`, `+0.482`, `1.7/2.2`, `0.50`, `sw=2`) | `0.8359` (`0.976`) |
| `M3` (`6`) | `gt` | `0.6198` | — | **`0.8814`** (`0.881`, `+0.621`, `1.7/2.2`, `0.50`, `sw=0`) | `0.9455` (`0.946`) |
| **`G01_A6B` (`4`)** | `b1` | `0.6583` | **`0.7417`** (`2.0`) | `0.6583` (`0.812`, `+0.000`, `1.0/1.5`, `0.50`, `sw=0`) | `0.6583` (`0.812`) |
| `G01_A6B` (`4`) | `s1b` | `0.5847` | **`0.5989`** (`2.2`) | `0.5847` (`0.854`, `+0.000`, `1.0/1.5`, `0.50`, `sw=0`) | `0.5847` (`0.854`) |
| `G01_A6B` (`4`) | `gt` | `0.7500` | — | **`0.7917`** (`0.792`, `+0.000`, `1.2/1.5`, `0.25`, `sw=2`) | `0.7917` (`0.792`) |
| **`G01_TIER_B` (`4`)** | `b1` | `0.2861` | `0.1670` (`27.5`) | **`0.3232`** (`0.752`, `+0.241`, `1.8/2.2`, `0.50`, `sw=62`) | `0.3232` (`0.752`) |
| `G01_TIER_B` (`4`) | `s1b` | `0.2615` | `0.1354` (`30.8`) | **`0.2685`** (`0.675`, `+0.125`, `1.8/2.2`, `1.00`, `sw=52`) | `0.2734` (`0.693`) |
| `G01_TIER_B` (`4`) | `gt` | **`0.6862`** | — | `0.6737` (`0.674`, `+0.083`, `1.5/2.2`, `0.75`, `sw=97`) | `0.6825` (`0.682`) |
| **`G02_TIER_A_ALL`** | `b1` | `0.5395` | `0.5371` (`3.0`) | **`0.6222`** (`0.868`, `+0.585`, `1.5/2.1`, `0.64`, `sw=2`) | `0.6446` (`0.893`) |
| `G02_TIER_A_ALL` | `s1b` | `0.5559` | `0.5765` (`2.9`) | **`0.6242`** (`0.841`, `+0.483`, `1.4/2.1`, `0.69`, `sw=2`) | `0.6634` (`0.895`) |
| `G02_TIER_A_ALL` | `gt` | `0.6758` | — | **`0.8412`** (`0.841`, `+0.522`, `1.5/2.1`, `0.61`, `sw=1`) | `0.8806` (`0.881`) |

- **Controls (`blind-K g02s2`, `b1 / s1b / gt`):**
  - **PASS:** `A6b_01 (1/1)`, `A6b_02 (1/1)`, `M2_02 (1/1)`, `M3_01 (2/2, R=1.00 all 3!)`, `M3_05 (1/1, R=1.00 all 3!)`, `M3_06 (2/2, R=0.86/0.86/1.00!)`.
  - **MISS (all systematic under-splits, plus 1 `gt`-only over-split on `M2_03`!):**
    - `M3_02_ctrl`: `1/2` (`d_eff = 7.61`!)
    - `M3_03` / `M3_04`: `2/3` (`oracle_k = 1.00 / 0.92` on `gt`, `0.976` mean `M3` on `s1b`!)
    - `A6b_03`: `1/2` on `b1/s1b`, `2/2` on `gt`; `A6b_04`: `1/2` on all 3 (`s3b` got `0.938`!)
    - `M4_02`: `1/2` on all 3 (`M_eff = 1.2`!)
    - `M2_03`: `1/1` on `b1/s1b`, `2/1` on `gt` (`saw_brass` 4 voices are literally panned `+0.61, +0.21, -0.11, -0.67`, `|ΔILD| = 1.28`, despite identical `t_on=0.15`, `dop=1.00`, `disp=0.00..0.06`, `lat=0.91..0.98`, `hsl=-0.78..-1.11`!)
    - `G01_TIER_B gt`: `gt_01 0.710 (ARI=+0.17)`, `gt_02 1/2 (0.704)`, `gt_06 0.708 (ARI=+0.17)`, `gt_11 1/3 (0.573)`.

---

## 2. Exact Primary-Data Root Causes (Zero Re-Caching Required for `G02-S2b`!)

1. **Missing Duration / Articulation Cue (`G01_TIER_B` & `g2d_05/06` — HUGE!):** Masking `atk_sharp` (`< 0.14 s`) and `sustain` (`< 0.20 s`) cleanly eliminated fake pad-like numbers — **but hid the #1 cue distinguishing staccato arps/plucks from sustained pads/leads!**
   - `gt_01/02` (`gt`): `stepped_arp = 0.07s [0.07..0.07]` (`0/119` valid `atk/sust`!) vs `sustained_pad = 2.03s [1.74..2.06]` (`50/50` valid!). On **blind `S1b`**: `gt_01` `0.16s [0.12..0.26]` vs `0.82s [0.39..1.75]` (**5.1×, zero p10–p90 overlap!**); `gt_02` `0.38s` vs `2.40s` (**6.3×!**).
   - `gt_06` (`gt`): `analog_pluck = 0.13s [0.09..0.16]` vs `melodic_lead = 0.48s [0.24..0.96]` (**3.7×**).
   - `gt_11` (`gt`): `pluck_riff = 0.07s [0.04..0.08]` vs `bass = 0.38s` / `keys = 0.53s` (`S1b`: `0.16s [0.08..0.29]` vs `0.68s [0.13..1.35]`).
   - `g2d_05/06` (`gt`): `T2 = 0.12s / 0.14s` vs `T1 = 0.53s / 1.98s`.
2. **`D_eff` `3.8×` Spike on Pure Mono (`M3_02_ctrl` `K=1/2`):** When `std_ild = 0.00`, dropping `w_ild = 1.9` from `max(w^2)` jumped `D_eff` from `1.99` -> **`7.61`** (`pen = 8.61 * ln(5.8) = 15.1 nats`), crushing `M3_02_ctrl` even though `T0` (`lat=+0.81, odd=+0.64, hsl=-1.22, form=-0.54, reg=-0.45`) and `T1` (`lat=+0.44, odd=+0.13, hsl=-0.32, form=+0.27, reg=+0.20`) are textbook-separated!
3. **`b_mono` Threshold Too Narrow + Under-Weighted `ms` & `disp` (`A6b_03/04`, `gt_11`, `g2d_03`):**
   - On `A6b_03/04`, both `Clav` and `MK-80` are centered (`ild ≈ 0`), separated cleanly by `disp` (`0.04 vs 0.45`), `ms` (`0.92 vs 0.51`), `lat` (`0.93 vs 0.53`), and `hsl` (`+0.05 vs -0.78`), yet overlap bleed pushed `std_ild = 0.20 > 0.15` -> **`b_mono = 1.00`**!
   - Similarly on `g2d_03` (`T0 vs T1`: same `ild ≈ +0.38`, `ms +0.89 vs +0.28`, `disp 0.03 vs 0.24`, `reg -0.50 vs +0.25`) and `gt_11` (`keys ms=+0.06, disp=0.43` vs `bass/pluck ms=+0.82/+0.80, disp=0.17/0.27`). `w_ms = 0.25` was too weak!
4. **`C_m` / `M_eff` Starvation in BIC (`M3_03/04`, `M4_02`, `M1`, `R0`):** Heavy masking shrinks `c_i -> 0.08..0.33` (`M3_03` `M_eff = 6.3` vs `13` notes, `M4_02` `1.2` vs `6`, `M1_01` `2.1` vs `10`, `R0_01` `0.9` vs `5`), cutting `2*ΔLL` `2–5×` while `ln(max(M_eff, 2.0))` stays pinned at `>= 0.69`! (Hence `M3_03/04` got `K=2/3` even though `oracle_k = 1.00 / 0.92` and `ild = [+0.15, +0.87, -0.91]`!)
5. **Evaluator Edge Case & Speed:** `ARI/NMI` filtered `k_gt >= 2` instead of `n_matched_gt_tracks >= 2` (causing `b1 k1 ari = +1.00` on `g2d_02`). `eval_g02_s2.py` took `44.9 s` (Python `f_co_sym` / Gauss-Seidel loops on `K=1..12`); vectorizing brings it under `3 s`.
6. **Zero-Re-Cache Audit of `G02-S2b` Proposals (Hard Cap = `1` Refinement!):**
   - **`S2b-1`:** Append `dur_i = clip(log2(max(t_off - t_on, 0.02) / 0.25) / 2.5, -2.0, 2.0)` (`D = 14`, `m = 1.0`, weight `w_dur` — ask `@musician` / `@perceiver` for safe weight vs `M2_03` & `g2d_04` mixed-duration tracks!).
   - **`S2b-2`:** Stabilize `D_eff` so dropping `w_ild` never spikes `1.99 -> 7.61` (ask `@mathematician` for principled formula without losing `K=1` safety!).
   - **`S2b-3`:** Raise `w_ms` (`0.25 -> 0.55`) & `w_disp` (`0.70 -> 1.05`), and widen `b_mono` ramp (`0.15/0.10 -> 0.28/0.15`, or check `std_ild` on high-`c_i` / MAD instead of noisy raw `std`!).
   - **`S2b-4`:** Normalize `C_m` so mean node weight is `1.0` (or keep relative `c_i` weighting while fixing `M_eff` starvation in `BIC`, checking `tau_sep` & `sigma_0 = 0.50` so `M=60` piano and `K=1` controls don't over-split!).
   - **`S2b-5`:** Fix `ARI/NMI` `n_matched_gt_tracks >= 2` filter & speed up `eval_g02_s2.py`. *(Note on `M2_03`: `saw_brass` 4 notes at `t_on=0.15` have `ild = [+0.61, +0.21, -0.11, -0.67]` — discuss whether `M2_03` is a benchmark-generation panning artifact or whether common-onset `<= 25 ms` matching-timbre notes shouldn't be split even when wide-panned!)*
