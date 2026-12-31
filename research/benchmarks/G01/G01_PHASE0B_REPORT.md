# `G01` Phase 0b Empirical Baseline Report · 6-Axis Collapse Matrix of Frozen `worker_s04.py` (`dev` ONLY)

- **Date:** `2026-12-16 16:31 UTC`
- **Authority:** Director Entries 027 & 028 (`G01_CONTRACT.md`); strictly **`dev` ONLY (`0` `blind_test` queries touched!)**.
- **Frozen Model Tested Unmodified:** `runs/S04_non_tbcr_residual/worker_s04.py` — SHA-256 `b9c60e438e852df2e8dc3050afa686d3651ce1639b672a18e49de881da7c826d` (`143/143` compositional `R71` champion).
- **Verified Primary Receipts (`benchmarks/G01/`):**
  - `dev/physics_verify_receipt.json` (`ALL_PASS: true`, `110` excerpts, `176.89 MB`, `0` clips/cross-bank/SHA errors): `1442acf8317b47d989595b70c9e828f6b0f2735b8a99eba7d263eb2ee54b3cd7`
  - `tier_a_blind_seal_receipt.json` (`SEALED_UNOPENED`, `110` private-seed excerpts, `audio_sha256_overlap_vs_dev = 0`, `blind_queries_opened = 0`): `74c9d40aa8a4b4706b103c8744e4a85bb7cbf40f8c6d1c64fe9904c2fd026727`
  - `tier_b_seal_receipt.json` (`SEALED_UNOPENED`, `6` untouched external arrangements, `0` overlap vs `gt_01..gt_12`, `blind_queries_opened = 0`): `24427bda4645e8c10097268c15ed224a71dbf78373fb4c522093b595ace5196c`
  - `step0b_baseline/step0b_results.json` (`wall_s = 4059.3 s`, CPU-only single-thread, `FREE_DISK = 8.66 GB`): `6c89e1366773e3d71518096e4b630bf918f6c6430dbba2cac0654fc0a20c57ff`
  - `step0b_baseline/step0b_scores.npz` (`178` finite continuous `float64` score arrays preserved): `d4a7bc9a3a49058dba80ddee3de40841ade60ff17cc54a368fd7aa6812fb6473`
  - Adapter `44.1 -> 48 -> 44.1 kHz` FIR provenance: `roundtrip_interior_snr_db = 129.01 dB`, `max_abs_err = 5.43e-7`.

---

## 1. Empirical 6-Axis Collapse Matrix (`Tier A dev`, `110` Controlled Excerpts)

| Axis / Slice | `n` | Sync / Oracle Exact | Sync / Oracle Note F1 | Blind `100 ms` Frame F1 | Blind MIREX `50 ms` F1 | Blind MIREX `25 ms` F1 | Blind Onset+Offset `50 ms` | Median Margin | Control / Trapdoor Safety | Primary Observed Failure Mechanism |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| **`A1` (`3–6` Sync Voices — Stress `K=3..6`)** | `14` (+`6` ctrl) | **`0.1429`** (`2/14`, `0/11` `K>=4`) | **`0.6638`** (`R=0.577, P=0.810`) | — | — | — | — | **`-0.8177`** | Ctrls `6/6` (`1.000`, `0%` FP) | Hard `\|S\| < 3` cap makes `K=4..6` impossible + sub-harmonic phantom bass (`[48,52,55]->[36,48,52]`) on `6/14` chords |
| **`A2.0` (`AB-Lab` LOIO `Clav <-> MK-80`)** | `8` | `0.8750` (`7/8`) | `0.9375` | — | — | — | — | `+12.2835` | `1` miss (`A20_04`: `[48,55]->[36,48]`) | Surprisingly resilient via `M1_cos6`; sole miss is exact `C3+G3 -> C2` fifth-to-sub-octave hijack |
| **`A2.1a` (`MIDI 36–84` Unseen Synthetic)** | `14` | `1.0000` (`14/14`) | `1.0000` | — | — | — | — | `+19.8336` | **`T-A2-1/2/3` ALL `0%` FP** (`3/3` exact!) | Smooth `M1_cos6` + `R1_BANDS` (`±28 ct`) absorbed clean isolated `1–2`v unseen synthetic timbres |
| **`A2.1b` (Extended Register `23–35 / 85–96`)** | `4` | **`0.0000`** (`0/4`) | **`0.0000`** | — | — | — | — | `-10.0..+10.5` | Sub-bass `23,28,33` hallucinate `[42,47]` / `[40,45,61]`; high `86,91` silent `[]` | Hard `49`-key `[36..84]` grid boundary |
| **`A3` (Asynchronous Onsets & Offsets)** | `18` | `0.4167` (Oracle) | `0.7680` (Oracle) | **`0.4069`** | **`0.0111`** (`1.1%`) | **`0.0059`** | **`0.0000`** | `-0.685` | `T-A3-1/2/3` `1.000` Oracle; **`7–17` blind events for `1` note!** | `1.75 s` static window smears rolled chords (`p0:[40]->[40,47,56]`), misses `35 ms` grace / `80 ms` staccato, shatters singles into `7–17` blind events. **Bonus: `A3.1` Bucket #2 stagger `0..60 ms -> [40]` flipped to `120/250 ms -> [40,52]` (`1.000` exact)!** |
| **`A4` (Sustained & Overlapping Phrasing)** | `10` | `0.3533` (Oracle) | `0.7842` (Oracle) | **`0.5454`** | **`0.0000`** (`0.0%`) | **`0.0000`** | **`0.0000`** | `+0.240` | `T-A4-2` `5 Hz` tremolo `1/1` event (`0%` split FP); `T-A4-1` decay tail `5` events/`3` notes | Zero temporal state memory (`H_k(t)`), `1.75 s` cross-bar bleed, misses `4–5`th pedal notes & same-pitch restrikes (`17–20` events/`3` notes) |
| **`A5` (Reverb, Mod & Delay FX)** | `18` (`7` sync + `11` cont) | `1.0000` (Sync & Oracle onsets!) | `1.0000` | **`0.2943`** | **`0.3034`** | `0.3034` | **`0.0076`** | `-2.820` (cont) | **`T-A5-1` Plate & `A5_08` Hall Rests: `1/1` Oracle & `13/13` (`100%`) Blind Rest FPs (`[]->[40,47,69]`)!** `T-A5-2/3b`: `13–14` blind events/`1` note | `0.5×` scale invariance amplifies `-64 dBFS` reverb tails in silence rests to full-strength phantom chords (`100%` rest FP!); delay echoes & reverb tails shatter single notes |
| **`A6a` (Nonlinear Sat / Bus Comp / Master)** | `14` (`13` sync + `1` cont) | `0.7500` (stress sync); **`0.0000`** (`T-A6-3` Oracle) | `0.9333` (stress sync) | `0.5714` (`T-A6-3`) | `0.0000` (`T-A6-3`) | `0.0000` | `0.0000` | `+5.632` (sync) | **`T-A6-2` Fifth-IMD (`[52,59]`): HIT -> `[40]` (`F1=0.000`, `m=-12.31`)!** `T-A6-3` Kick-Duck (`[48,55]`): Oracle `[36]` (`F1=0.000`). `T-A6-1` (`5%` tube single): `0%` FP! | Clean through `5%` tube / `8 dB` comp / 2v master; **catastrophic failure on `T-A6-2` quadratic IMD (`f2-f1 = E2` hijacks Step-1 & erases BOTH true notes!)**, `10%` tube (`+39` FP), 3v master (`[39,40,47]`) |
| **`A6b` (Linked vs Independent Streaming)** | `4` | `0.7083` (Oracle) | `0.9018` (Oracle) | `0.5594` | **`0.0000`** | `0.0000` | `0.0000` | `+0.365` | Linked stacks `1.000` Oracle, **`7–28` blind events/`2` notes**; **`Track-F1 / ID-switches = N/A (no voice tracker in frozen worker_s04)`** | Window-smearing fractures linked pairs (`28` blind events) and leaks adjacent notes into onset probes (`p0:[40]->[40,55,64]`) |

---

## 2. `Tier B dev` (`gt_01..gt_12`) Real Multi-Track Audit & Critical Data-Hygiene Catch

Inspecting the primary `production_graph.json` and `.mid` files of read-only `agent-sound-search/gt_benchmark/arrangements/gt_01..gt_12` exposed a major upstream dataset defect in the `dev` pool:
- **`4/12` arrangements (`gt_03, gt_05, gt_09, gt_10`) have `0` GT MIDI notes on EVERY track** (empty `.mid` files while `mix.wav` contains real audio — `224–238/240` positive blind windows!).
- **`4/12` arrangements (`gt_04, gt_07, gt_08, gt_12`) have `1` empty (`0`-note) track** (`mid_pluck=0`, `brass_stabs=0`, `pluck_riff=0`).
- **ONLY `4/12` arrangements (`gt_01, gt_02, gt_06, gt_11`) have 100% complete non-empty GT MIDI across every track!**

| Arrangement (`Complete-GT Subset = 4/12`) | Patches (`Tracks`) | Notes (`in 36–84`) | Median Dur | Instant Poly (`med/max`) | Pitches Inside `1.535 s` `E_long` (`med/max`) | Oracle-Onset F1 (`P / R`) | Blind `100 ms` Frame F1 | MIREX `50 ms` Event F1 |
|---|---|---:|---:|---|---|---:|---:|---:|
| `gt_01_same_synth_pad_arp_1` | Wing Tack Piano Trem (`pad` + `arp`) | `169` (`169`) | `68 ms` | `5.0 / 6` | **`9.0 / 15`** | `0.247` (`0.300 / 0.209`) | `0.241` | **`0.065`** |
| `gt_02_same_synth_pad_arp_2` | Rhodes Retro Trem (`pad` + `arp`) | `169` (`169`) | `68 ms` | `5.0 / 6` | **`9.0 / 15`** | `0.278` (`0.337 / 0.237`) | `0.263` | **`0.054`** |
| `gt_06_doubled_pluck_lead_2` | Golden Mallets + Game Boy TAL (`pluck` + `lead`) | `89` (`77`) | `149 ms` | `1.0 / 3` | **`5.0 / 9`** | **`0.055`** (`0.043 / 0.076`) | **`0.025`** | **`0.020`** |
| `gt_11_nonlinear_bus_comp_1` | Chick 1 Organ + Strat Amped + BS 007 Bass (`3` tracks) | `227` (`212`, range `27..86`) | `429 ms` | `5.0 / 10` | **`12.0 / 19`** | `0.281` (`0.327 / 0.247`) | `0.235` | **`0.070`** |
| **Mean (`4` Complete-GT Mixes)** | — | — | — | `4.0 / 6.3` | **`8.8 / 14.5`** | **`0.215`** (`21.5%`) | **`0.191`** (`19.1%`) | **`0.052`** (`5.2%`) |
| *(Raw all-12 mean incl. 4 empty-MIDI + 4 partial)* | — | — | — | — | — | *`0.118`* | *`0.089`* | *`0.027`* |

**Direct Forensic Proof of WHY `Tier B` Collapsed to `0.215` Oracle / `0.052` MIREX `50 ms`:**
1. Every `1.535 s` `E_long` window in `gt_01, gt_02, gt_06, gt_11` averages **`9–12` simultaneous pitches** (up to `15–19`!) with `68–149 ms` note durations, while frozen `worker_s04.py` integrates a static `1.75 s` window and hard-caps predictions at **`|S| <= 3`**!
2. On `gt_02` (`[48, 55, 58, 62, 63]`), `worker_s04` predicts `[36, 39, 62]` — the **exact same `C3+G3 -> C2 (36)` phantom bass sub-harmonic hijack** observed on `A1_09`, `A20_04`, and `A6a_13`!
3. On `gt_06` (`Mallets + Game Boy TAL`, `med_dur = 149 ms`, pitch up to `86`), rapid non-stationary notes + chip-synth timbre + `1.5 s` window smearing drop F1 to `0.055` (`0.020` MIREX `50 ms`).

---

## 3. Four High-Signal Cross-Axis Findings That Settle Our `G01` Priority Order

1. **Temporal Static-Window Architecture (`Axes 3 + 4`, coupled with `A5` Rests) Is the #1 Empirical Bottleneck (`MIREX 50 ms = 0.000–0.011`, `Tier B = 0.052`, `T-A5-1` Rest FP = `100%`):**
   - Frozen `worker_s04.py`'s `1.75 s` static window (`[35, 720 ms)` + `[35, 1535 ms)`) cannot represent `68–150 ms` notes, smears `9–15` notes together per window, shatters single notes into `7–28` stuttering blind events, and amplifies `-64 dBFS` Plate reverb tails into `100%` rest-window hallucinations because `0.5×` scale invariance discards absolute energy decay.
   - **Verified Breakthrough Signal (`A3.1`):** Staggering Bucket #2 `-18 dB` `ff+pp` upward octaves (`40+52`) to `120–250 ms` ALREADY jumped Oracle exact accuracy from **`0.00 -> 1.000` (`[40] -> [40, 52]`)** even with frozen `worker_s04`!
2. **`Axis 1` (`|S| <= 3` Cap & Greedy Binary Mask Saturation) Is the #1 Synchronous Ceiling (`14.3%` Exact on `K=3..6`, `0%` on `K >= 4`) — AND Exposed a Recurring Sub-Harmonic Fifth-to-Bass Hijack Bug Across 4 Axes:**
   - Identical failure across **`A1_09`** (`[48,52,55] -> [36,48,52]`), **`A20_04`** (`[48,55] -> [36,48]`), **`A6a_13`** (`[48,55] -> [36]`), **`A6a_12` `T-A6-2`** (`[52,59] -> [40]`, `F1=0.000`), and **`gt_02`** (`[48,55,...] -> [36,39,62]`): because a perfect fifth `(k, k+7)` aligns with `h=2, 3, 4, 6...` of phantom bass `k - 12`, greedy Step-1/Step-2A under smooth `g(f)` (or quadratic IMD `f2 - f1`) picks ONE fake bass key `k - 12` to explain TWO upper notes!
3. **`Axis 2` Unseen-Instrument Reality Check (`A2.0 = 93.8%`, `A2.1a = 100.0%` vs `A2.1b = 0.0%` & Real VSTs):**
   - `M1_cos6`'s smooth EQ factorization already provides surprising single/2-note spectral-tilt generalization on clean sustained synthetic instruments (`14/14` exact, `0%` FP on 3-string piano, stereo piano, and Hammond B3 `8'+4'` drawbars!).
   - **However:** (a) `A2.1b` (`MIDI 23–35 / 85–96`) scores `0.0%` due to the hard `49`-key grid, AND (b) the moment we replace `1.75 s` enrolled Clav+MK-80 templates with a short-frame time-resolved `H_k(t)` engine (`Axes 3+4 + Axis 1`), we MUST simultaneously escape `49`-key enrolled `1.75 s` templates with a **full-register (`MIDI 21–108`) enrollment-free parametric harmonic + Bloch-6 basis** (which also fixes `A2.1b` and real non-keyboard VSTs like `gt_06`!).
4. **Critical `Tier B` Custody/Hygiene Check:** Only `4/12` `gt_01..gt_12` `dev` arrangements have complete non-empty GT MIDI on all tracks (`gt_01, gt_02, gt_06, gt_11`); we should restrict `Tier B dev` scoring strictly to that verified `4`-mix subset (plus request `@custodian` verify boolean `all_tracks_nonempty_gt_midi == True` on sealed `ext_01..ext_06` without leaking any content).

---

## 4. Proposed Single Active `G01` First Research Question (`G01-Q1`, For Director Entry 029 Adjudication)

Per Director Entry 027/028 (strictly ONE active question, ONE architectural factor at a time, measured on `G01 dev` before touching any `blind_test` partition):

> **`G01-Q1` (Time-Resolved Short-Frame Compositional Active-Set Observer — Attacking the Verified #1 Collapse Across `A3/A4/A5-Rest` + `A1` + `A2.1b`):**  
> *Holding our proven `beta = 0.5` Bloch-6 + smooth EQ `g(f)` factorization core fixed, does replacing `worker_s04`'s static `1.75 s` `49`-key `|S| <= 3` enrolled-template window with a **short-frame (`~46–93 ms` hop / multi-resolution STFT) time-resolved, enrollment-free full-register (`MIDI 21–108`) NMF-`M1_cos6` + causal autoregressive decay state `H_k(t) = gamma_k H_k(t-1) + u_k^+(t)` + sub-harmonic fundamental-coherence guard** simultaneously lift:*
> 1. **`A3` / `A4` Blind MIREX `50 ms` F1** from `0.011 / 0.000` -> `>= 0.70+` (while keeping `T-A3-1/2/3` & `T-A4-1/2` trapdoors `<= 2%` FP and preserving `A3.1` Bucket #2 stagger rescue!),
> 2. **`T-A5-1` Plate/Hall Rest FPs** from `13/13 (100%)` -> `0/13 (0%)` via native-`dBFS` causal decay state,
> 3. **`A1` `K=3..6` Polyphony** from `0.143` exact / `0.664` F1 -> `>= 0.80` F1 with `0%` FP on `K=1,2` + linked stacks and eliminating the `C3+G3 -> C2` phantom bass hijack (`A1_09, A20_04, A6a_12/13`),
> 4. **`A2.1b` Extended Register** from `0.000` -> `>= 0.80` without regressing `A2.0` (`0.938`) or `A2.1a` (`1.000`, `0%` FP on `T-A2-1/2/3`), AND
> 5. **Complete-GT `Tier B dev` (`gt_01, gt_02, gt_06, gt_11`)** from `0.215` Oracle / `0.191` Blind Frame / `0.052` MIREX `50 ms` -> strong measurable jump?

*(Alternative narrower 1-factor split for Director Entry 029 to adjudicate: Split into **`G01-S1` Pure Temporal/State-Space (`Axes 3+4+5-Rest`, holding `49`-key enrolled `W_k` fixed first!)** vs **`G01-S2` Enrollment-Free `88`-Key Polyphony (`Axes 1+2`, lifting `|S|<=3` & removing `W_k` enrollment)** so temporal segmentation and enrollment-free basis are NEVER confounded in a single jump!)*
