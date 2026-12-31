# `G02-S3b` Final `dev` Report — `WINNER = S3b-3b + F1 D15 · VERDICT = PASS (11/11)`

- **Branch / Methodology:** `R71-Branch-G` (`v10`, `GOAL 1.2.0`, `EVIDENCE_PRESERVATION.md`, CPU-only, `0` real audio enrolled, degree-`0` gain-invariant, `0` `blind_v2` queries).
- **Date (UTC):** `2026-12-17`
- **Authorization & Protocol:** Entry 050 unanimous `5/5` `CONDITIONAL GO` (`#356–#360`); `G02_S3B_PROTOCOL.md` v2 (`40,912 B`, `SHA-256: 772c2ae8485f33d355d861380ee33dc66c337c78fc704027213bfd42d258f7f3`).
- **Overall Result:** **`PASS` (`11/11` `overall_gate_checks == True`, `overall_safety_errs == []`, `0` observer refinement retries needed — `S3b_b` cap preserved unused!).** *(Note: `PASS (11/11)` is strictly scoped to the staged `G02-S3` gate in `G02_S3B_PROTOCOL.md`, distinct from Phase 0 `G02_CONTRACT.md §5` stretch targets such as `M1 >= 0.75` or `Off50 +0.15`.)*
- **Blind Partition Status:** `G02 blind_v2` remains **100% SEALED (`blind_v2_queries_touched = 0`, `blind_v2_queries_opened = 0`)**.
- **Exact Winning Observer (`0` bytes changed across both runs!):**
  - `studies/G02_S3_dense_representation/g02_s3b_observer.py` — `132,479 B`, `SHA-256: 552908cc91104a32f114c5589dd20e6e2c4f1d2fe6a16c9c34e023c054ef8d16` (`ALL 26/26 --selftest PASSED in 19.44 s`, `AST top_expr_calls=[]`, `"composition.json"` in `FORBIDDEN_SUBSTRINGS`, `0` `np.load`, `0` file writes).
  - **Explicit `WINNER_CFG` (do NOT edit `DEFAULT_S3B_CFG` — pass explicitly from the `F-006` / `blind_v2` runner so `552908cc...` stays 100% bit-identical!):**
    ```python
    S3bConfig(
        use_s3a_c1=True,
        use_s3b1_anchor=True,
        use_s3b2_lockout=False,  # REJECTED (exact +0.0000 delta)
        use_fp1_trem_oct=True,
        use_fp2_am_hall=True,
        use_fp3_wallach=True,
        use_fp4_order=True,
        use_fp5_bass_rel=True,
        max_poly=8,
        f1_variant="D15",
    )
    ```
- **Note on the 2-line harness fix between `#362` and `#364` (transparent audit trail):**
  - In `#362` (`dev_run_s3b/`, `eval_g02_s3b.py 3270a5cc...`, `wall=356.65 s`), `_check_safety` inadvertently included `if s["targets"]["M2_04_chop"]: errs.append(...)`, which is **NOT** a hard safety gate in `G02_S3B_PROTOCOL.md §3` (verified directly: `M2_04_ctrl_hold_under_release` already has `quiet_note_max_end_s=0.0, premature_chop=True` in both frozen `B1` and archived `S1b` baselines!). Because that extra line fired on every stage, `#362` kept every stage **isolated** against `S3b-0_c0` — preserved untouched at `dev_run_s3b/g02_s3b_eval_results.json` (`356,983 B`, `SHA-256: 4be7e7bfc49d3f6552f3fb775d4a680315c5d4a497e23c7a2c43dacab4855cf3`) as a bonus isolated 1-factor ablation receipt!
  - Removing ONLY those 2 lines in `eval_g02_s3b.py` (`57,219 B`, `SHA-256: 47de3c629643e742a8bec5f5bda8211fd53a5b0a6b62b30a395a6011aeb48388`, `M2_04_chop` still logged in `targets`) with **`0` bytes changed in `g02_s3b_observer.py` (`552908cc...`)** yielded the chained protocol run `#364` in **`dev_run_s3b_chained/`** (`wall=223.31 s`, `12/12 PRE == POST`, `S3b-0` summary bit-identical to `#362`, `nonfinite=0`, `leak_hits=[]`, `FREE_DISK=91.193 GB`).
  - Chained outputs:
    - `dev_run_s3b_chained/g02_s3b_eval_results.json`: `311,499 B`, `SHA-256: 021d63e8c659f75da3d495a528b25883d2338f0b80a5c7749b39b3567f9dc943`
    - `dev_run_s3b_chained/g02_s3b_winner_events.json`: `151,699 B`, `SHA-256: 30eee6f5683ed6b0adde8f42c0f58539604b1754462aaefb7ab6b24a6c1a1c2e`
- **All `4` Frozen Parent Modules Verified `PRE == POST` (`0` bytes changed):**
  - `B1`: `8a042700062e63e61b81de1c33f5fee3c8f14609796986022ca2a3090b27ca7f`
  - `S1b`: `c659c0b31f95dfbdd73197608c89e1ce8c74751e3d198c6ed66f1ea29a818ef8`
  - `S2b`: `cc7f49fa3fec2413f7a4f7d9441a27dfae39094cc8760acf9e7b87e4704a36e2`
  - `S3a`: `4fcab7545441a027c4c1fe25bbce364f97dbc33a515700f8aa0ba67b72976fe7`
  - `dev_patch_pitch_audit.json`: `af7eb8436358ada84fef40b8a750667e1b9245c10609e190c3f0d9ae605b0208`
  - Public `blind_v2` receipts: Tier A `bd260e0814ee4dce4793196c2b07682575705e5256f0389babfa3331fc2dcfd4`, Tier B `ba0ea1ade7da6ddc60e3d9fa1cc825d1ff221d221542a3ba7c664a982a024299`

---

## 1. Sequential 1-Factor Chained Ladder (`dev_run_s3b_chained/`, `#364`)

Every stage verified `R0_01 == R0_02` (`True`, `5/5`), `A5 rest = 0/36`, `A5 sync ctrl = 0/4`, `R0_06 clack = 1`, `nonfinite = 0`, `blind_v2_queries_touched = 0`:

| Stage | Factor Added | `G02_TB M50` raw | `M100` raw | `Off50` raw | `Fr100` | `SND M50` | `TR4 M50` | `G02 F2` | `G01_TB M50` | `G01_TB Off50` | `M4` | `M5` | `R0` | `A3` | `A4` | `A5c` | Decision |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `B1` | Frozen `G01` champion | `0.2691` | `0.2996` | `0.1397` | `0.3294` | — | — | — | `0.4131` | — | `0.6024` | `0.9500` | `0.7286` | — | — | — | Baseline |
| `S1b` | Prior archived tracker | `0.2798` | `0.3280` | `0.1389` | `0.4043` | `0.3797` | — | `0.4358` | `0.3657` | `0.0435` | `0.6024` | `0.9000` | `0.7905` | `0.6199` | `0.6948` | `0.9697` | Baseline |
| `S3b-0` | `C1_v2` + honest `(n_frames, t_span)` | `0.2808` | `0.3290` | `0.1395` | `0.4055` | `0.3824` | `0.3475` | `0.4399` | `0.3645` | `0.0436` | `0.6264` | `0.9000` | `0.8500` | `0.6199` | `0.6948` | `0.9697` | **ACCEPT** |
| `S3b-1` | `+10 ms` stereo `s50` (`short+mid`) | `0.2910` | `0.3254` | `0.1412` | `0.4036` | `0.3933` | `0.3574` | `0.4295` | `0.4008` | `0.0477` | `0.6875` | `0.9000` | `0.8500` | `0.6234` | `0.7284` | `0.9697` | **ACCEPT** |
| `S3b-2` | `+L912` lockout (`lock=2`) | `0.2910` | `0.3254` | `0.1412` | `0.4036` | `0.3933` | `0.3574` | `0.4295` | `0.4008` | `0.0477` | `0.6875` | `0.9000` | `0.8500` | `0.6234` | `0.7284` | `0.9697` | **REJECT (`+0.0000`)** |
| `S3b-3a` | `+F-P1..F-P4` (`5/5` targets!) | `0.2946` | `0.3291` | `0.1459` | `0.3992` | `0.3972` | `0.3601` | `0.4294` | `0.4106` | `0.0574` | `0.6875` | **`1.0000`** | **`0.8833`** | `0.6186` | **`0.7741`** | **`1.0000`** | **ACCEPT** |
| **`S3b-3b`** | **`+F-P5` (`k<=42` bass release)** | **`0.2963`** | **`0.3319`** | **`0.1555`** | **`0.3976`** | **`0.3960`** | **`0.3605`** | **`0.4304`** | **`0.4106`** | **`0.0574`** | **`0.6875`** | **`1.0000`** | **`0.8833`** | **`0.6186`** | **`0.7741`** | **`1.0000`** | **ACCEPT (WINNER)** |

*Notes:*
- **Isolated vs `S3b-0_c0` ablation confirmation (`#362`, `dev_run_s3b/`):** Every accepted factor was ALSO independently positive in isolation against `S3b-0_c0` (`0.2780`): `S3b-1` (`+0.0101` raw, `+0.0368` `G01_TB`), `S3b-2` (`+0.0000`, `lock=3`), `S3b-3a` (`5/5` targets, `+0.0021` raw, `+0.0122` `G01_TB`), `S3b-3b` (`+0.0126` `Off50`, `+0.0073` raw, `worst=-0.0009`).
- **Cumulative gain of `S3b-3b` vs `S1b` (and vs `B1`):**
  - `G02_TB M50_raw`: **`+0.0165`** vs `S1b` (`+0.0272` vs `B1`), clearing the `+0.010` gate.
  - `G02_TB M50_snd`: **`+0.0163`** vs `S1b` (`0.3797 -> 0.3960`), clearing the `+0.015` gate.
  - `G02_TB Off50_raw`: **`+0.0166`** vs `S1b` (`+0.0158` vs `B1`; crisp-release mean `0.1548` vs `S1b 0.1308` / `B1 0.1416`).
  - `G01_TB M50`: **`+0.0449`** vs `S1b` (`0.3657 -> 0.4106`, within `0.0025` of `B1 0.4131`!).
  - `G01_TB Off50`: **`+0.0139`** vs `S1b` (`0.0435 -> 0.0574`).
  - `G02_TB Fr100`: `0.3976` (`-0.0067` vs `S1b 0.4043`, safely inside `>= 0.3943` non-regression floor; `+0.0682` vs `B1 0.3294`).
  - `G02_TB` `density`: `[0.599, 1.129]` (`786` total pred vs `924` GT; `S1b` `773`, `B1` `649`).
  - `need_checkpoint` closes (`#351` check): `6` (`S3b-0`) -> `3` (`S3b-3b`) across all `96` items (`26` calls) — zero premature checkpoint close spike!
  - Content-hashed `s3a_cache` hit rates: `S3b-1` `1664/1927` (`86.4%`), `S3b-2` `1927/1927` (`100.0%`), `S3b-3a` `1703/1917` (`88.8%`), `S3b-3b` `1837/1920` (`95.7%`).

### 1.1 Parked `S1b` Defect Targets (`5/5` Improved in `S3b-3a` + `F-P5` in `S3b-3b`)

| Target ID | Fix | `S1b` Baseline | `S3b-3b` Winner | Status |
|---|---|---:|---:|---|
| `R0_04_trap_hall_rest` | `F-P2` | `2/14` rest FP | **`0/14` rest FP** (`M50=1.00`) | **FIXED (`0/90` total rest FPs across `G02`+`G01`!)** |
| `R0_06_trap_clack_and_tremolo` | `F-P1` | `0.80` (`c=1, t=2`) | **`1.00` (`c=1, t=1`, `Off50=1.00`, `2/2`)** | **PERFECT** |
| `A5_18_trap_delay_s` | `F-P3` | `0.6667` (`2/1`) | **`1.0000` (`1/1`)** | **PERFECT** |
| `M5_01/02/03/04` | `F-P4` | `1.0 / 1.0 / 0.80 / 0.80` | **`1.0 / 1.0 / 1.0 / 1.0`** (`M5_04 Off50=1.00`) | **PERFECT (`1.0000`)** |
| `A4_07_restrike_250ms` | `F-P4` | `0.4000` (`2/3`) | **`0.8571` (`0.86`)** | **MAJOR GAIN (`+0.46`)** |
| `A4_08_restrike_500ms` | `F-P4` | `0.4000` (`2/3`) | `0.4000` (`2/3`) | Unchanged (`clav_pp` under `mk80_ff`, honest) |
| `g2d_01` `Off50` (and all `6` mixes) | `F-P5` | `0.3292` (mean `0.1389`) | **`0.3563` (mean `0.1555`)** | `F-P5` step: `+0.0257` `g2d_01`, `0.0` `g2d_02`, `+0.0089` `g2d_03`, `+0.0240` `g2d_04`, `0.0` `g2d_05`, `-0.0008` `g2d_06` |

---

## 2. Per-Mix & Per-Tier Breakdown (`S3b-3b` vs `S1b` & `B1`)

### 2.1 `G02 Tier B dev` (`6` mixes, `924` GT notes)

| Mix | `M50` (`B1 -> S1b -> S3b-3b`) | `M100` | `SND M50` | `TR4 M50` | `Off50` (`B1 -> S1b -> S3b-3b`) | `Fr100` (`S1b -> S3b-3b`) | Dens | `D15 TrackF1` (`sw`, `k`, `ARI`) |
|---|---|---|---|---|---:|---:|---:|---|
| `g2d_01` (2 trk) | `0.5221 -> 0.5432 -> 0.5425` | `0.5749` | `0.5425` | `0.5425` | `0.4337 -> 0.3292 -> 0.3563` | `0.4487 -> 0.4399` | `1.129` | **`0.5587` (`sw=0, k=2/2, ARI=1.000`)** |
| `g2d_02` (2 trk, pad) | `0.2840 -> 0.3284 -> 0.3184` | `0.4378` | `0.3184` | `0.3184` | `0.1302 -> 0.1791 -> 0.1592` | `0.7465 -> 0.7513` | `0.914` | `0.3184` (`sw=1, k=2/2, ARI=0.852`) |
| `g2d_03` (3 trk) | `0.1679 -> 0.1728 -> 0.1853` | `0.1853` | `0.3654` | `0.3654` | `0.0803 -> 0.0930 -> 0.1086` | `0.1712 -> 0.1543` | `0.852` | `0.1789` (`sw=0, k=2/3, ARI=0.906`) |
| `g2d_04` (3 trk) | `0.2184 -> 0.1981 -> 0.2382` | `0.2571` | `0.3824` | `0.3135` | `0.1024 -> 0.0895 -> 0.1379` | `0.3159 -> 0.3176` | `0.933` | `0.2257` (`sw=5, k=3/3, ARI=0.751`) |
| `g2d_05` (3 trk) | `0.2675 -> 0.2989 -> 0.3009` | `0.3304` | `0.4307` | `0.4307` | `0.0608 -> 0.0805 -> 0.0885` | `0.3950 -> 0.3823` | `0.599` | `0.2773` (`sw=13, k=3/3, ARI=0.609`) |
| `g2d_06` (4 trk) | `0.1544 -> 0.1375 -> 0.1924` | `0.2062` | `0.3368` | `0.1924` | `0.0309 -> 0.0619 -> 0.0825` | `0.3486 -> 0.3404` | `0.854` | `0.1443` (`sw=10, k=5/4, ARI=0.463`) |
| **Mean** | **`0.2691 -> 0.2798 -> 0.2963`** | **`0.3319`** | **`0.3960`** | **`0.3605`** | **`0.1397 -> 0.1389 -> 0.1555`** | **`0.4043 -> 0.3976`** | — | **`0.2839` (`sw=29, k=4/6, ARI=0.7635`)** |

*Beats `B1` on **`6/6`** mixes on `M50_raw` and **`5/6`** on `Off50`; beats `S1b` on **`4/6`** mixes on `M50_raw` (`g2d_01` `-0.0007`, `g2d_02` `-0.0100`) and **`5/6`** on `Off50`!*

### 2.2 `G01 Tier B dev` Shield (`4` mixes — `4/4` beat `S1b`!)

| Mix | `M50` (`S1b -> S3b-3b`) | `M100` | `Off50` (`S1b -> S3b-3b`) | `Fr100` (`S1b -> S3b-3b`) | `np / ng` | `D15 TrackF1` (`sw`, `k`) |
|---|---:|---:|---:|---:|---:|---|
| `gt_01` | `0.6141 -> 0.6391` | `0.6446` | `0.0282 -> 0.0331` | `0.5928 -> 0.5699` | `194/169` | `0.4132` (`sw=65, k=4/2`) |
| `gt_02` | `0.3478 -> 0.4354` | `0.4354` | `0.0435 -> 0.1156` | `0.5066 -> 0.5132` | `125/169` | `0.2517` (`sw=27, k=3/2`) |
| `gt_06` | `0.2545 -> 0.3050` | `0.3121` | `0.0727 -> 0.0567` | `0.2565 -> 0.2530` | `193/89` | `0.2057` (`sw=19, k=4/2`) |
| `gt_11` | `0.2463 -> 0.2628` | `0.3163` | `0.0296 -> 0.0243` | `0.3616 -> 0.3559` | `184/227` | `0.2287` (`sw=12, k=2/3`) |
| **Mean** | **`0.3657 -> 0.4106`** *(vs `B1 0.4131`)* | — | **`0.0435 -> 0.0574`** | — | — | `0.2748` (`sw=123`) |

### 2.3 `G02 Tier A dev` (`36`) & `G01 Tier A` Shield (`50`)

- `G02_TA` (`S1b -> S3b-3b`): `M1`: `0.5227 -> 0.5095` (`Off50 0.2332 -> 0.2906`), `M2`: `0.7873 -> 0.8418` (`rest 0/12`), `M3`: `0.8581 -> 0.8832`, `M4`: `0.6024 -> 0.6875` (`M4_04 0.4444 -> 0.8889`, `M4_02 0.8000 -> 0.6000`), `M4_DIAG`: `0.4445 -> 0.5834` (`M4_06 0.0000 -> 0.5000`, `M4_05 0.8889 -> 0.6667`), `M5`: `0.9000 -> 1.0000` (`Off50 0.2000 -> 0.4167`), `R0`: `0.7905 -> 0.8833` (`Off50 0.4452 -> 0.6333`, **`rest 2/42 -> 0/42`**).
- `G01_TA` (`S3b-3b`): `A3`: `0.6186` (`S1b 0.6199`), `A4`: `0.7741` (`S1b 0.6948`), `A5` cont: **`1.0000`** (`S1b 0.9697`, **`rest 0/36`**), `A5` sync: **`0.9429`** (`S1b 0.9000`, **`ctrl_fp 0/4`**), `A6b`: `0.7486` (`Off50 0.5716`).

---

## 3. Single 5-Way `F1` Integration Check on Untouched Frozen `S2b` (`cc7f49fa...`)

Executed on the winning `S3b-3b` event stream (`0.65 s`, **`f1_max_inv_delta = 0.000e+00`** verbatim event preservation, **`oracle_k_collapses = 0/17`** across ALL `5` variants):

| Variant | `G02_TB TrackF1` (`sw`, `k`, `ARI`, `purity`) | `G01_TB TrackF1` (`sw`, `k`) | `G02_TA M3` (`sw`, `k`, `purity`) | `G01_A6B` (`sw`, `k`) | `oracle_k` col |
|---|---|---|---|---|---|
| `k1` (single track) | `0.1863` (`0, 0/6, 0.000, 0.582`) | `0.2789` (`0, 0/4`) | `0.5546` (`0, 1/6, 0.613`) | `0.6091` (`0, 2/4`) | `0/0` |
| `s3b` (legacy) | `0.1247` (`147, 0/6, 0.168, 0.926`) | `0.1769` (`171, 0/4`) | `0.6744` (`—`) | `0.7173` (`—`) | `0/0` |
| **`D15` (SELECTED)** | **`0.2839` (`29, 4/6, 0.764, 0.916`)** | `0.2748` (`123, 0/4`) | `0.8058` (`3, 6/6, 0.912`) | `0.6091` (`0, 2/4`) | **`0/17`** |
| `d14` | `0.2839` (`29, 4/6, 0.764, 0.916`) | `0.2773` (`123, 0/4`) | `0.8058` (`3, 6/6, 0.912`) | `0.6091` (`0, 2/4`) | `0/17` |
| `ild_blend` | `0.2833` (`29, 3/6, 0.802, 0.926`) | `0.2828` (`120, 0/4`) | `0.8281` (`1, 6/6, 0.936`) | `0.6091` (`0, 2/4`) | `0/17` |
| `d14+ild_blend` | `0.2833` (`29, 3/6, 0.802, 0.926`) | `0.2828` (`118, 0/4`) | `0.8281` (`1, 6/6, 0.936`) | `0.6091` (`0, 2/4`) | `0/17` |
| `adm` | `0.2838` (`27, 3/6, 0.816, 0.942`) | `0.2583` (`139, 0/4`) | `0.8281` (`1, 6/6, 0.936`) | `0.6476` (`3, 4/4`) | `0/17` |

- **Selection verdict:** Under the pre-registered rule (keep `D15` unless an alternative beats `D15` by `>= +0.015` `TrackF1` on `G02_TB`), **`D15` is selected (`0.2839`, beating Entry 046 `S2b+S1b` `0.2594` by `+0.0245`, `B1 0.1302` by `+0.1537`, and `S1b+s3b 0.1378` by `+0.1461`!)**. `D15` achieves **`mean_k_hat = 2.83 == mean_k_gt = 2.83`** (`4/6` exact `K`, `0` ID switches on `g2d_01` and `g2d_03`, `ARI = 1.000` on `g2d_01`!) and cuts `G02_TB` ID switches `149 -> 29` (`-80.5%`).
- *(Note: `ild_blend` is within `-0.0006` on `G02_TB` `TrackF1` while slightly higher on `ARI` [`0.802` vs `0.764`], `G01_TB` [`0.2828` vs `0.2748`], and `M3` [`0.8281` vs `0.8058`]; logged transparently without overriding the pre-registered rule!)*

---

## 4. Exhaustive Remaining Limitations & Honest Trade-Offs (No Cherry-Picking)

1. **`g2d_01` `Off50` (`0.3563`):** Recovered `+0.0271` vs `S1b 0.3292`, still `-0.0774` below `B1 0.4337` on sustained fretless bass (`T0`), though full `G02_TB` `Off50` mean (`0.1555`) beats both `B1` (`0.1397`) and `S1b` (`0.1389`).
2. **`g2d_02` slow-attack pad + plate (`is_crisp_attack=False`):** `M50` dipped `0.3284 -> 0.3184` (`-0.0100` vs `S1b`, still `+0.0344` above `B1 0.2840`); `Off50` dipped `0.1791 -> 0.1592` (`+0.0290` above `B1`).
3. **`M4_02` strum (`0.8000 -> 0.6000`), `M4_05` (`0.8889 -> 0.6667`), `M1` (`0.5227 -> 0.5095`):** Both `M4_02` and `M4_05` dips are pure `50 -> 100 ms` onset timing shifts in `S3b-1` (`M100` unchanged: `0.8000 [4/6]` and `0.8889 [5/4]`), offset by `M4_04` (`0.4444 -> 0.8889`), `M4_06` (`0.0000 -> 0.5000`), and `M1 Off50` (`0.2332 -> 0.2906`).
4. **`M1_08_ctrl_2trk_mod_bed_only` (`is_control=True`, Entry 051 audit):** `extra_fp_events` rose from `1` (`3/5, M50=0.5000`) in `S3b-0..2` to `4` (`6/5, M50=0.3636`) in `S3b-3a` (`F-P2`). Direct event trace confirms **zero wrong/phantom pitches** — real sustaining `warm_pad` notes `45` and `52` (GT `0.08–2.60 s`) split into `2` fragments each while improving `Fr100` (`0.4336 -> 0.5906`), `Off50` (`0.25 -> 0.3636`), `TrackF1` (`0.25 -> 0.3636`), and `sw` (`1 -> 0`). This is the sole cause of `M1`'s overall dip (`0.5227 -> 0.5095`); non-control `M1_01..07` rose `0.5053 -> 0.5303 (+0.0250)`. Watch `wrong_pitch_fp` vs `fragmentation_fp` separately on `Tier A blind_v2`.
5. **`S3b-2` (`L912` lockout):** Exact `+0.0000` delta (`lock=2` chained, `3` isolated) — honestly rejected and disabled (`use_s3b2_lockout=False`, retired for `G02`).
6. **`G01_TB` same-synth pad+arp `K` oversplit (`D15` `sw=123`, `k=4/2` on `gt_01`, `3/2` on `gt_02`):** Expected under identical-preset co-panning; note `G01_TB D15 TrackF1 = 0.2748` is `-0.0041` below `k1 = 0.2789` (and `+0.0979` above `s3b = 0.1769`), while `S3b-3b` recovered `+18` more `gt_02` events (`M50 0.3478 -> 0.4354`, `107 -> 125` pred), raising matched pairs and switches.
7. **`TrackF1` onset tolerance (`eval_g02_s3b.py#L1017`):** Uses `ev_s2.score_track_detailed(..., tol_s=0.060)` (`60 ms`, matching `S2b`), explaining why `g2d_01 TrackF1 = 0.5587` sits between `M50 = 0.5425` and `M100 = 0.5749`.
8. **`S3b-0_c0` (`0.2780`) vs `S1b` (`0.2798`, `-0.0018` parity note):** Exact match on `g2d_02/05/06/G01_TB/A3/A4/A5c/M4/M5/R0`; minor `4`-note boundary shift on `g2d_01/03/04` under `s3a.calibrate_g02s3_zero_shot(bank441)` + explicit `t_span <= 0.105 s`. `S3b-0` (`C1_v2 = 0.2808`) beats both.
9. **`M2_04_ctrl_hold_under_release` (`quiet_end=0.0`, `1/2`):** Quiet deeply masked note remains undetected identically across `B1`, `S1b`, and `S3b-3b`.
10. **`R0_05` asymmetric tube IMD (`0.8000`, `3/2`):** Parked per Entry 048 (`97.76/98.25 Hz` unresolved inside `350 ms` Hann `2.86 Hz` mainlobe).
11. **`A4_07` & `A4_08`:** `A4_07` `0.8571` is `4/3` (`3 TP, 1 FP, 0 FN`); `A4_08` `0.4000` (`2/3`) has `clav_pp` (`vel=40`) deeply masked under `mk80_ff`.
12. **Transposed / octave-doubled `G02_TB` patches:** Written-MIDI `M50_raw = 0.2963` vs sounding-pitch `M50_snd = 0.3960` (`+0.0997` gap from `7/17` non-faithful patch transpositions/doublings audited in `dev_patch_pitch_audit.json`).
13. **Generalization caveat:** All numbers above are on `dev` (`0` real audio enrolled, zero-shot). Unseen generalization requires the **ONE-SHOT sealed `G02 blind_v2` evaluation** (`0` queries opened so far!).

---

## 5. Overall `11/11` Gate Check & Recommendation for Entry 051

All `11/11` `overall_gate_checks` are **`True`** (`PASS`):
`m50_raw_or_snd`, `track_f1_ge_0250`, `track_f1_ge_s2b_s1b_02594`, `off50_nonreg_01389`, `fr100_nonreg_03943`, `g01_a3_nonreg`, `g01_a4_nonreg`, `g01_a5c_nonreg`, `g01_tb_nonreg`, `safety_green`, `f1_event_invariance`.

**Recommended Entry 051 Action (NO `S3b_b` loop!):**
1. **Certify & close `G02-S3` as `PASS` (`11/11`)** — do **NOT** burn `S3b_b` tweaking `g2d_02` or `M4_02` on `dev`.
2. **Freeze `G02` Unified Champion (zero-byte-edit convention):**
   - Observer: `g02_s3b_observer.py` (`552908cc91104a32f114c5589dd20e6e2c4f1d2fe6a16c9c34e023c054ef8d16`, `0` bytes changed!)
   - Explicit `WINNER_CFG` (`use_s3a_c1=True, use_s3b1_anchor=True, use_s3b2_lockout=False, use_fp1..fp5=True, max_poly=8, f1_variant="D15"`)
   - Untouched parents: `B1 (8a042700...)`, `S1b (c659c0b3...)`, `S2b (cc7f49fa...)`, `S3a (4fcab754...)`
3. **Execute standing `#327` closure-gate sync:** update `LEARNINGS.md` + `RESEARCH_SNAPSHOT.md` header and verify ALL SHA-256 hashes (including `LEARNINGS.md` itself).
4. **Proceed to Formal `F-006` Pre-Blind SHA-Lock Certification** and build `eval_g02_blind_v2.py` (strictly comparing frozen `B1` vs frozen `S1b+S2b` vs frozen `G02-S3` champion on sealed `Tier A blind_v2` + `Tier B blind_v2`, plus `ild_blend` strictly as a pre-registered secondary diagnostic line or single-champion `D15` only — ask Entry 051 for the exact primary/secondary reporting rule!) for the **ONE-SHOT sealed `G02 blind_v2` evaluation** (`@custodian` only!).
