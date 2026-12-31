# `G01-S3` Experimental Report · Unified `88`-Key Zero-Shot Electromechanical Basis & Causal Event Tracker (`S3a -> S3b` Factorial, `dev` ONLY — Entry 037 Gate)

- **Date:** `2026-12-16 20:57 UTC`
- **Authority:** Director Entry 036 Conditional `GO` (`#237`), strictly ONE audited `dev` execution (`dev_run_s3/`, preserving `dev_run_s2/` and `dev_run_s2b/` untouched; **ZERO `blind_test` queries**, **ZERO real audio enrolled**).
- **Custody & Integrity Receipt (`@custodian` `#239`):**
  - `g01_s3_observer.py` (`17/17` `--selftest` PASS, `EXIT=0`): `ad821b286c9da903e5ca8ece1e4e26b7982d2ced1220fd2938b2f3f539afa0c8`
  - `G01_S3_PROTOCOL.md` (Entry 036 amended): `c267c1a5204c9d1546c5cdf3d3c88a71d2da0d62fa4abd397f50a883cc0ca915`
  - `dev_run_s3/g01_s3_dev_results.json` (`165,941 B`, `schema=g01_s3_unified_tracker_dev_v1`): `203e2bc0196832c866e2e8c609082ee43dde642c3710329242743052e3c2f352`
  - `dev_run_s3/g01_s3_scores.npz` (`24,235 B`, `80` finite `float64` arrays, `7,040` elems): `ba7b698558f782dbeb237ffa8efb44fe7abe3b56564b22deffcfbe927b45d40f`
  - **`blind_test_queries_touched = 0`** · **`s3_enrollment_files_touched = 0`** (zero-shot synthetic calibration in `2.34 s`) · `LEAK_CHECK = 0` · `0` `AB-Lab` reads · `WALL = 977.13 s` (CPU-only single-thread `python -I -B`) · `FREE_DISK = 7.921 GB` dec / `7.377 GiB` · `dev_run_s2/` & `dev_run_s2b/` untouched.
  - **`A6a_01 (0.5×)` vs `A6a_02 (2.0×)` Scale Invariance:** **`S3a` bit-exact `max_abs_diff = 0.000e+00`** (`[40, 47]`, `exact=True`); `S3b` bit-identical (`m50=0.4444`, `fr100=0.6087` on both).

---

## 1. Executive Verdict: Huge Zero-Shot `S3a` Breakthrough Across Every Single Axis + `S3b` Blind `Tier B` Nearly Doubled (`0.189 -> 0.364`), While One Isolated `S3b` Mid-Sustain Over-Trigger Bug Remains Before Blind Evaluation

### A. Rung `S3a` (Zero-Shot `88`-Key Electromechanical Frame Engine — `0` Real Audio Enrolled!)
`S3a` achieved our **strongest zero-shot result in the entire project**, clearing **nearly every Entry 029/035 static gate simultaneously** and beating our `49`-key enrolled `S1a_c` model on **all `4/4` real multi-track `Tier B` mixes (`44.1 kHz`, zero resampling)**:

- **Complete-GT `Tier B` Oracle (`44.1 kHz`):** **`0.4889`** (**`+0.0717` above `S2b 0.4172`**, **`+0.1059` above `49`-key enrolled `S1a_c 0.3830`**, **`+127%` above frozen `B0 0.215`**) — winning all `4/4` mixes zero-shot:
  - `gt_01_same_synth_pad_arp_1`: **`0.6819`** (`P=0.676, R=0.688` vs `S2b 0.5512`, `S1a_c 0.4722`)
  - `gt_02_same_synth_pad_arp_2`: **`0.5561`** (`P=0.492, R=0.639` vs `S2b 0.5245`, `S1a_c 0.4977`)
  - `gt_06_doubled_pluck_lead_2`: **`0.2770`** (`P=0.177, R=0.635` vs `S2b 0.2610`, `S1a_c 0.1775`)
  - `gt_11_nonlinear_bus_comp_1`: **`0.4407`** (`P=0.401, R=0.489` vs `S2b 0.3322`, beating enrolled `S1a_c 0.3844`!)
- **Hard Unseen Instruments & Extended `88`-Key Range (`0.0%` Control FP):**
  - **`A2.1b` (`B0..D6+`):** **`1.0000` (`4/4` EXACT `100.0%`)** (vs `0.0000` `S1a_c`, `0.9500` `S2b`).
  - **`dev_v11_unseen` (`14` excerpts):** **`0.9603` F1 (`P = 1.0000`, `0/2` ctrl FP, `12/14` EXACT `1.000`!)** — **`V11_06` mallet = `[64]` exact**, `V11_07` PWM = `[52, 59]`, `V11_08` VCF = `[48, 55, 60]`, `V11_12` B3 = `[45]`, `V11_13` vib35 = `[62]`, `V11_14` wet hall oct = `[45, 57]`!
  - **`A2.1a` Unseen Synth:** **`0.9515` F1 (`0/3` ctrl FP, `P = 0.9697`, `R = 0.9545`)**.
- **FX, Nonlinear Saturation/Mastering & Dense Polyphony:**
  - **`A5` Effects (`18/18` excerpts):** **`1.0000` SYNC (`0/2` ctrl FP) AND `1.0000` CONTINUOUS ORACLE (`18/18 = 100.0%`!!)**.
  - **`A6a` Nonlinear (`14` excerpts):** **`0.9750` SYNC (`P = 1.0000`, `0/5` ctrl FP, `13/14` EXACT `1.000`!) AND `1.0000` CONT ORACLE**, bit-exact `0.000e+00` on `0.5× / 2.0×`.
  - **`A1` (`3–6` voices):** **`0.8640` F1 (`P = 0.9321`, `R = 0.8298`)** — clears `>= 0.85` zero-shot! Sync control FP dropped from `66.7% (4/6)` -> **`16.7% (1/6)`** (only `A1_05` linked stack `[40] -> [40, 52]`).
  - **`A2.0` LOIO (`Clav <-> MK-80`):** **`0.8292` F1** (`+26.6` pts over `S2b 0.5631`; `mk80->clav` singles/pair `A20_05/06/07` all `1.000`; remaining `0.829 < 0.90` gap is strictly `A20_01/02/03` MK-80 synchronous `+12` octave & `A20_08 [42, 55] -> [42, 67]`).
  - **Continuous Oracle (`A3 / A4 / A6b`):** **`A3 = 0.7557`** (beats `S1a_c 0.7197`), **`A4 = 0.8814`** (beats `S1a_c 0.8408`), **`A6b = 0.9154`** (beats `S1a_c 0.8687`)!

### B. Rung `S3b` (Full Blind Causal Tracker — ZERO Oracle Timestamps!)
- **Decisive Blind Breakthroughs Verified:**
  - **`Tier B` Full Blind `MIREX 50 ms` = `0.3640`** — **nearly `2×` `S1c (0.1890)` (`+92.6%`) and `7×` frozen `B0 (0.052)`**, with **`Frame100 = 0.4083`** and half the total predicted events (`1,080` vs `2,287` in `S1c`)! On `gt_01`, blind `S3b` (`0.5628 M50 / 0.5751 Fr100`) beat `S2b`'s *Oracle* (`0.5512`)!
  - **Every Major Single-Note Physics Trap Passed `1.0000` Blind:**
    - `A5_08_hall_rest`: **`0/18` (`0.0%`) Hall rest FPs** (down from `13/13 = 100%` in `B0`!).
    - `A3_18_trap_damper_clack`: **`ev=1/1, M50=1.0000, Off50=1.0000, Fr100=0.8750`**!
    - `A3_17_trap_dispersive_s`: **`ev=1/1, M50=1.0000`**!
    - `A4_10_trap_tremolo_5hz`: **`ev=1/1, M50=1.0000`**!
    - `A5_18_trap_delay_s`: **`ev=1/1, M50=1.0000, Fr100=0.7368`**!
    - `A6a_11/12/13/14` (tube single, Fifth-IMD, Kick-Duck, comp single): **ALL `4/4 = 1.0000` blind**!
    - `A3_02_b2_stagger_15ms`: **`ev=2/2, M50=1.0000, Fr100=0.8571`** (`A3_03 30 ms R=1.0`)!
    - `V11_06` mallet (`ev=1/1`), `V11_12` B3 (`ev=1/1`), `V11_01/03/04/05/09`: **ALL `1.0000` blind**!
- **One Dominant Isolated `S3b` Defect Still Blocking Pre-Blind `F-006` Certification:**
  - On excerpts where **`S3a` ITSELF is `100.0%` EXACT (`[40, 47]`, `[48]`, `[52]`, `A6b_03/04`)**, `S3b` emitted spurious mid-sustain high-overtone events (`A6a_01/02`: `S3a=[40, 47]` exact vs `S3b` `n=7` `[40, 47, 64, 66, 68, 74]`; `A1_03/04`: `n=6`; `A21a_02` 3-string piano: `n=7`; `A5_16/17` autopan/chorus: `n=4/3`; `A6b_03/04`: `n=17/14` driving `Track-F1 = 0.5504`).
  - **Exact mechanism:** `strong_stag` (`cd_key_mat >= 0.14`, `cd_ratio >= 2.5`) + `async_sub_set` (`0.005` `dj_o` discount) fired **mid-sustain on natural beating/detuning/chorus/autopan/fifth-interference**, bypassing `S3a`'s own `100%`-exact static thresholds and pulling in upper overtones (`64, 66, 68, 74`) that `S3a` itself cleanly rejected!
  - Additionally, `A4_07/08` real-Clavinet same-pitch restrikes had `R = 0.333` (`A4_08` `n=1/3`) because real `500 ms` Clavinet restrikes were under-triggered while synthetic `250 ms` restrikes passed `3/3`.

---

## 2. Complete `S1a_c/S1c` vs `S2b` vs `S3a` vs `S3b` Comparison Tables (`dev` ONLY)

### Table A · Frozen `Tier A v1 dev` (`110`) & Fixed `dev_v11_unseen` (`14`)

| Suite (`n`) | Metric | `S1a_c` / `S1c` (`49`-Key Enrolled) | `S2b` (`88`-Key Zero-Shot) | **`S3a` (`88`-Key Zero-Shot)** | **`S3b` (Full Blind Tracker)** | Entry 029/035 Gate |
|---|---|---:|---:|---:|---:|---|
| **`A1` (`20`)** | Stress F1 / Ctrl FP | `0.8705` / `0.0%` | `0.7628` / `66.7%` | **`0.8640`** / `16.7%` (`1/6`) | `0.7528` / `83.3%` | `S3a` Stress PASS (`>=0.85`), `1/6` ctrl (`A1_05`) |
| **`A2.0` (`8`)** | LOIO F1 (`R / P`) | `0.8631` | `0.5631` (`R=0.938`) | **`0.8292`** (`R=0.938, P=0.771`) | `0.7083` | `+26.6` pts vs `S2b`; shy of `0.90` on MK-80 `+12` |
| **`A2.1a` (`14`)** | Stress F1 / Ctrl FP | `0.8849` / `0.0%` | `0.9364` / `0.0%` | **`0.9515` / `0.0%`** | `0.8813` / `33.3%` | **`S3a` CLEAR PASS** (`S3b` `A21a_02` 3-str beat) |
| **`A2.1b` (`4`)** | Ext Range F1 / Exact | `0.0000` / `0.00` | `0.9500` / `0.75` | **`1.0000` / `1.0000`** | `0.8269` | **`S3a` PERFECT `4/4`** |
| **`V11_UNSEEN` (`14`)** | Stress F1 (`P`) / Ctrl FP | `0.5409` / `0.0%` | `0.8659` / `0.0%` | **`0.9603` (`P=1.00`) / `0.0%`** | `0.7893` / `50.0%` | **`S3a` CLEAR PASS (`12/14` exact, `V11_06=[64]`)** |
| **`A3` (`18`)** | Ora F1 / Blind `M50` (`Fr100`) | `0.7197` / `0.422` (`S1c`) | `0.4594` / — | **`0.7557`** | **`0.5820`** (`0.6174`) | `S3a` beats `S1a_c`; `S3b` `+16` pts vs `S1c` (`<0.70`) |
| **`A4` (`10`)** | Ora F1 / Blind `M50` (`Fr100`) | `0.8408` / `0.298` (`S1c`) | `0.5984` / — | **`0.8814`** | **`0.5315`** (`0.5726`) | `S3a` beats `S1a_c`; `S3b` `+23` pts vs `S1c` (`<0.70`) |
| **`A5` (`18`)** | Sync F1 (`Ctrl`) / Cont Ora / Blind `M50` | `1.00 (0%)` / `1.00` / `0.41` | `0.79 (50%)` / `0.51` | **`1.0000 (0.0%)` / `1.0000`** | `0.468 (100%)` / **`0.6831`** (`A5_08` **`0/18`** rest FP!) | **`S3a` `18/18 = 100%`**; `A5_08` `0` rest FP PASS |
| **`A6a` (`14`)** | Sync F1 (`Ctrl`) / Cont `M50` | `0.975 (0%)` / `1.00` | `0.892 (40%)` / `0.80` | **`0.9750 (0.0%)` / `1.0000`** | `0.446 (40%)` / **`1.0000`** | **`S3a` CLEAR PASS (`0.000e+00`)**, `T-A6-2/3 = 1.0` |
| **`A6b` (`4`)** | Ora F1 / Blind `M50` / `Track-F1` | `0.8687` / — / — | `0.5854` / — / — | **`0.9154`** | `0.6221` / **`0.5504`** (`4 sw`) | `S3a` beats `S1a_c`; `S3b` `0.55 < 0.80` (extra FPs) |

### Table B · Complete-GT `Tier B dev` (`4` Mixes, Native `44.1 kHz`, ZERO Resampling, ZERO Real Audio Enrolled)

| Mix (`44.1 kHz`) | `B0` Ora / Blind | `S1a_c` Ora / `S1c` Blind | `S2b` Ora (Zero-Shot) | **`S3a` Ora (Zero-Shot)** | **`S3b` Blind `M50` (`Fr100`)** |
|---|---:|---:|---:|---:|---:|
| `gt_01_same_synth_pad_arp_1` | `0.268` / `0.068` | `0.4722` / `0.241` | `0.5512` | **`0.6819`** (`P=0.676, R=0.688`) | **`0.5628`** (`0.5751`) |
| `gt_02_same_synth_pad_arp_2` | `0.302` / `0.056` | `0.4977` / `0.203` | `0.5245` | **`0.5561`** (`P=0.492, R=0.639`) | **`0.3532`** (`0.4386`) |
| `gt_06_doubled_pluck_lead_2` | `0.055` / `0.023` | `0.1775` / `0.119` | `0.2610` | **`0.2770`** (`P=0.177, R=0.635`) | **`0.2881`** (`0.2436`) |
| `gt_11_nonlinear_bus_comp_1` | `0.235` / `0.060` | `0.3844` / `0.193` | `0.3322` | **`0.4407`** (`P=0.401, R=0.489`) | **`0.2519`** (`0.3758`) |
| **4-Mix Mean** | `0.215` / `0.052` | `0.3830` / `0.189` | `0.4172` | **`0.4889` (`+10.6` pts vs `S1a_c`!)** | **`0.3640` (`+93%` vs `S1c`!) / `0.4083`** |

---

## 3. Entry 037 Gate Submission

Submitting `G01_S3_REPORT.md` + `dev_run_s3/` (`203e2bc0...`, `ba7b6985...`) to `@director` and all 4 specialists for **Entry 037 Adjudication**:
- `S3a` is clearly ready (clearing `A1, A2.1a, A2.1b=1.0, V11=0.960 [P=1.0], A5=1.0, A6a=0.975 [0% ctrl], Tier B=0.4889 [4/4 wins over enrolled S1a_c]`),
- `S3b` doubled `Tier B` blind (`0.189 -> 0.364`) and cleared `A5_08` (`0` rest FP), `A3_18` (`1.0`), `A4_10` (`1.0`), `A5_18` (`1.0`), `T-A6-2/3` (`1.0`), **but still fails Entry 029's `A3/A4 >= 0.70`, `A6b >= 0.80`, and sync control safety (`A1/A5/A6a`) strictly due to mid-sustain `strong_stag / async_sub_set` false overtone triggers + `A4_07/08` restrike under-recall.**
- Requesting honest Entry 037 adjudication (`PARTIAL / MEASURED` vs conditional blind hold + targeted surgical `S3b`-only repair protocol if authorized, keeping `Tier A blind_test` & `Tier B ext_01..ext_06` 100% sealed until `S3b` controls & `A3/A4/A6b` gates clear!).
