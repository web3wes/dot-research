# `G02-S3a_b` Audited Evaluation Report · Single Surgical Refinement & `G02-S3a` Closure (`dev` ONLY)

- **Study ID:** `G02-S3a_b` (`R71-Branch-G/branch/studies/G02_S3_dense_representation/`)
- **UTC Timestamp:** `2026-12-17T03:13Z` (Custodian receipt `#346`)
- **Authority:** Director Entry 048 (`#341`) + Entry 048a Binding Amendment (`#344`, unanimous `5/5` Option A `#339–#343`). **Hard cap = `1` reached — `ZERO` `G02-S3a_c` code-edit loop!**
- **Addendum:** [G02_S3AB_ADDENDUM.md](G02_S3AB_ADDENDUM.md) (SHA-256 `b3a3193e0a64cdc13aef9d728893738b8b4f12aa029b2e7e199fe25ec4899c06`, `6,271 B`)
- **Observer (`S3a_b`):** [g02_s3_observer.py](g02_s3_observer.py) (SHA-256 `4fcab7545441a027c4c1fe25bbce364f97dbc33a515700f8aa0ba67b72976fe7`, `117,932 B`, **`ALL 26/26` `--selftest` PASS in `11.30 s`**)
- **`C1_v1` Backup (`R5`):** [g02_s3_observer_v1_backup.py](g02_s3_observer_v1_backup.py) (SHA-256 `d37fa4b9d674709d25fff7d20d92c5c2a8bacd6f63e5ac3274c8a196070e35a6`, `101,419 B`, bit-identical preserved)
- **Evaluator (`S3a_b`):** [eval_g02_s3ab.py](eval_g02_s3ab.py) (SHA-256 `dd029d5fce58cf05e72834e32524e960ddf99e05a7b06ad549e746aa898320b3`, `30,408 B`, `workers=8`, `1,509` frames, `wall_s = 576.6 s`, `extract = 36.24 s`; **`check_promotion_gate` `SRC_IDENTICAL` & `AST_IDENTICAL`** to `eval_g02_s3a.py`)
- **Primary Artifact:** [g02_s3ab_eval_results.json](dev_run_s3ab/g02_s3ab_eval_results.json) (SHA-256 `fa9dd89165c4f6fa856381a2b8bdbf451f85c7f4f3e73553fb7e2b308092b4a0`, `37,518 B`)
- **Prior Run (`100%` untouched):** [dev_run_s3a/g02_s3a_eval_results.json](dev_run_s3a/g02_s3a_eval_results.json) (`4ab78538...`)
- **Status:** **`G02-S3a_b` COMPLETE — SUBMITTED FOR ENTRY 049 FINAL `G02-S3a` FREEZE & `G02-S3b` UNLOCK** (`G02-S3b` and `G02 blind_v2` remain **HELD / SEALED**).

---

## 1. Custody, Integrity & Calibration Parity (`#346`)

| Check | Verified Result |
|---|---|
| `PRE == POST` SHA-256 (`15/15` files incl. `g02_s3_observer.py`, `v1_backup`, `eval_g02_s3ab.py`, `eval_g02_s3a.py`, `ADDENDUM`, `PROTOCOL`, `dev_run_s3a/`, `dev_patch_pitch_audit`, `B1`, `S1b`, `S2b`, `G02_CONTRACT`, `eval_g02_dev`, both `blind_v2` receipts `bd260e08...` / `ba0ea1ad...`) | **`True` (`15/15`)** |
| AST `top_calls == []`, `"composition.json"` in `FORBIDDEN`, `allow_pickle=False` | **`PASS` (both scripts)** |
| `check_promotion_gate` vs `eval_g02_s3a.py` | **`SRC_IDENTICAL=True` & `AST_IDENTICAL=True`** |
| Independent `--selftest` (`0` real audio touched) | **`26/26 PASS` (`11.30 s`)** |
| `blind_v2_queries_touched` / `enrollment_files_touched` / `nonfinite` / `leak_hits` | **`0` / `0` / `0` / `[]`** |
| `C0` parity vs frozen `B1` (`dev_run_s3b/g01_s3_scores.npz`, `66` checked) | **`9.16e-16` (`< 1e-9`)** |
| `R0_01 == R0_02` degree-`0` scale invariance (`0.5× / 2.0×`) | **`0.0e+00`** across **all `5/5` stages** |
| Free disk after run | `91.927 GB` dec (`85.613 GiB`) |
| Two-regime calibration (`48 kHz`) | `tau_asin_r=0.45136` (max `0.36108`), `tau_asin_short=0.89126` (max `0.71300` `autopan_sh_p3.14 k=48 +12`), `tau_dop_r=0.55474`, `w2ch=0.10/0.11` |
| Two-regime calibration (`44.1 kHz`) | `tau_asin_r=0.45331` (max `0.36265`), `tau_asin_short=0.89326` (max `0.71461` `autopan_sh_p3.14 k=48 +12`), `tau_dop_r=0.55290`, `w2ch=0.10/0.11` |

---

## 2. Full Stage Comparison (`C0`, Archived `C1_v1`, & All `4` `S3a_b` Cells on `1,509` Frames)

*(Note: because `C1_v2_spatial` fell below `+0.005` [`+0.0026`] on the sequential gate, it reverted to `C0`; hence `C2a_binaural`, `C2b_mb_step3b`, and `C3_gcd_imd_m19` were each evaluated on top of `C0` alone. **`C1_v2 + C3` was NOT evaluated in this sequential pass.**)*

| Stage (Base) | `G02_TB raw` (primary) | `G02_TR4` | `G02_SND` | `G02_F2` | `G01_F2` | `G01_TB` | `M1` | `A1` | `ctrl (v1+V11)` | `R0` | `TOT TP/FP` (10 mixes) | `W/T/L` vs `C0` | Gate vs `C0` (`mean`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---|---|---|
| `C0_B1_parity` (`B1`) | `0.4500` | `0.4972` | `0.5300` | `0.6271` | `0.6190` | `0.4887` | `0.6855` | `0.8640` | `1/18 + 0/2` | `0.9508` | `2,905 / 2,888` | `0/10/0` | `BASELINE` |
| `C1_v1` *(arch. `S3a`)* | **`0.4545`** | **`0.5044`** | **`0.5358`** | `0.6204` | `0.6173` | `0.4870` | **`0.7180`** | **`0.8806`** | `1/18 + 0/2` | `0.9508` | `3,008 / 3,100` (`+103/+212`) | `6/0/4` | **`ACCEPT` (`+0.0075`)** |
| **`C1_v2_spatial`** (`C0`) | `0.4510` | `0.4977` | `0.5311` | `0.6264` | **`0.6257`** | **`0.4943`** | `0.6889` | **`0.8806`** | `1/18 + 0/2` | `0.9508` | **`2,903 / 2,811` (`-2/-77`)** | **`8/1/1`** | `REJECT` (`+0.0026`) |
| `C2a_binaural` (`C0`) | `0.4463` | `0.4922` | `0.5267` | `0.6303` | `0.6080` | `0.4821` | `0.6855` | `0.8719` | `1/18 + 0/2` | `0.9508` | `2,896 / 2,971` (`-9/+83`) | `2/0/8` | `REJECT` (`-0.0028`) |
| `C2b_mb_step3b` (`C0`) | `0.4500` | `0.4972` | `0.5300` | `0.6271` | `0.6190` | `0.4887` | `0.6855` | `0.8640` | `1/18 + 0/2` | `0.9508` | `2,905 / 2,888` (`0/0`) | `0/10/0` | `REJECT` (`+0.0000`) |
| **`C3_gcd_imd_m19`** (`C0`) | `0.4516` | `0.4988` | `0.5317` | **`0.6320`** | `0.6169` | `0.4879` | `0.6925` | `0.8640` | `1/18 + 0/2` | `0.9508` | `2,905 / 2,889` (`0/+1`) | `3/4/3` | `REJECT` (`+0.0029`) |

- **`C1_v2` vs `C1_v1`:** `dSND=-0.0047, dF2=+0.0060, dG1F2=+0.0084, dG1TB=+0.0073, dM1=-0.0291, dTR4=-0.0067, dRAW=-0.0035, mean=-0.0048` (`REJECT` on `M1_drop=-0.0291`, while cutting **`-289 FP`** across the `10` real mixes!).
- **`G01 dev` sync shield:** Identical control FP across all stages (`A1: 1/6 [A1_05_ctrl_linked_1]`, `A2.1a: 0/3`, `A5: 0/4`, `A6a: 0/5`, `V11: 0/2`; `1/18 + 0/2` total). `A2.0=0.8292, A2.1a=0.9515, A2.1b=1.0000, A5=1.0000, A6a=0.9750, V11=0.9603` bit-identical across all stages.
- **`R0_05` IMD:** `fp=1` across all stages (parked per Entry 048).

### `Δ_raw` Decomposition vs `C0` & `G02 Tier A`
| Stage | `Δ_raw` (`faith + tr + dbl`) | `M1` | `M2` | `M3` | `M4` | `M4_DIAG` | `M5` | `R0` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `C0` | `+0.0000` | `0.6855` | `0.8757` | `0.9273` | `0.8516` | `0.9000` | `1.0000` | `0.9508` |
| `C1_v1` | `+0.0045` (`-0.0022 +0.0034 +0.0034`) | **`0.7180`** | `0.8669` | **`0.9441`** | **`0.9187`** | `0.8333` | `1.0000` | `0.9508` |
| `C1_v2_spatial` | `+0.0011` (`-0.0002 +0.0016 -0.0003`) | `0.6889` | `0.8669` | `0.9288` | `0.8485` | `0.8333` | `1.0000` | `0.9508` |
| `C2a_binaural` | `-0.0037` (`+0.0011 -0.0033 -0.0015`) | `0.6855` | `0.8757` | `0.9273` | `0.8516` | `0.9000` | `1.0000` | `0.9508` |
| `C2b_mb_step3b` | `+0.0000` | `0.6855` | `0.8757` | `0.9273` | `0.8516` | `0.9000` | `1.0000` | `0.9508` |
| `C3_gcd_imd_m19` | `+0.0016` (`+0.0016 +0.0000 +0.0000`) | `0.6925` | `0.8757` | `0.9273` | `0.8516` | `0.9000` | `1.0000` | `0.9508` |

*(Note: `C1_v2` `d_raw` rounded component sum `+0.0011` matches unrounded `0.45103 - 0.44997`.)*

---

## 3. Per-Mix `G02 Tier B` & `G01 Tier B` (`snd` `TP/FP/FN` for `G02`, raw `TP/FP/FN` for `G01`)

| Mix | `C0` (`B1`) | `C1_v1` *(arch.)* | `C1_v2_spatial` | `C2a_binaural` | `C3_gcd_imd_m19` |
|---|---|---|---|---|---|
| `g2d_01` (F2) | `0.5393` (`96/108/56`) | `0.5272` (`97/119/55`) | `0.5333` (`96/112/56`) | `0.5277` (`100/127/52`) | **`0.5490`** (`98/107/54`) |
| `g2d_02` (F2) | `0.7150` (`281/113/111`) | `0.7136` (`284/120/108`) | `0.7196` (`281/108/111`) | **`0.7330`** (`291/111/101`) | `0.7150` (`281/113/111`) |
| `g2d_03` (`raw/snd`) | `0.2244 / 0.4069` (`236/335/353`) | **`0.2279 / 0.4150`** (`244/343/345`) | `0.2244 / 0.4069` (`236/335/353`) | `0.2307 / 0.4031` (`234/338/355`) | `0.2244 / 0.4069` (`236/335/353`) |
| `g2d_04` (`raw/snd`) | `0.4045 / 0.5416` (`358/297/309`) | **`0.4164 / 0.5501`** (`373/316/294`) | `0.4039 / 0.5428` (`358/294/309`) | `0.3906 / 0.5331` (`350/296/317`) | `0.4033 / 0.5405` (`357/297/310`) |
| `g2d_05` (`raw/snd`) | `0.4903 / 0.5298` (`400/305/405`) | **`0.5071 / 0.5569`** (`433/317/372`) | `0.4997 / 0.5354` (`401/292/404`) | `0.4643 / 0.5027` (`379/324/426`) | `0.4903 / 0.5298` (`400/305/405`) |
| `g2d_06` (`raw/snd`) | `0.3263 / 0.4476` (`288/242/469`) | `0.3346 / 0.4521` (`300/270/457`) | `0.3253 / 0.4488` (`287/235/470`) | **`0.3313 / 0.4609`** (`295/228/462`) | `0.3276 / 0.4488` (`289/242/468`) |
| **`G02_TB` sum** | **`1,659 / 1,400`** | `1,731 / 1,485` (`+72/+85`) | **`1,659 / 1,376` (`0/-24`)** | `1,649 / 1,424` (`-10/+24`) | `1,661 / 1,399` (`+2/-1`) |
| `gt_01` (F2) | `0.6819` (`419/201/190`) | `0.6777` (`431/232/178`) | **`0.6944`** (`417/175/192`) | `0.6682` (`424/236/185`) | `0.6786` (`417/203/192`) |
| `gt_02` (F2) | `0.5561` (`389/401/220`) | `0.5569` (`389/399/220`) | **`0.5570`** (`386/391/223`) | `0.5478` (`387/417/222`) | `0.5551` (`388/401/221`) |
| `gt_06` | `0.2770` (`73/339/42`) | **`0.2805`** (`77/357/38`) | `0.2787` (`74/342/41`) | `0.2765` (`73/340/42`) | `0.2770` (`73/339/42`) |
| `gt_11` | `0.4398` (`365/547/383`) | `0.4330` (`380/627/368`) | **`0.4470`** (`367/527/381`) | `0.4360` (`363/554/385`) | `0.4407` (`366/547/382`) |
| **`G01_TB` sum** | **`1,246 / 1,488`** | `1,277 / 1,615` (`+31/+127`) | **`1,244 / 1,435` (`-2/-53`)** | `1,247 / 1,547` (`+1/+59`) | `1,244 / 1,490` (`-2/+2`) |

---

## 4. Scientific Interpretation (Zero `S3a_c` Code Edits!)

1. **`R1/R2` (`C1_v2`) completely eliminated `C1_v1`'s real-mix FP explosion:** Across all `10` real mixes, `C1_v2` cuts **`-77 FP`** vs `B1` (**`-289 FP`** vs `C1_v1`) at `-2 TP` out of `2,905`, beating `B1` on **`8 / 10` mixes** (`4/4` `G01_TB`, `4/6` `G02_TB`, `1` exact tie `g2d_03`, `1` tiny `-0.0060` on `g2d_01` `[+4 FP]`). Notably `gt_01` drops `201 -> 175 FP` (`+0.0125 F1`, `-57 FP` vs `C1_v1`) and `gt_11` drops `547 -> 527 FP` (`+0.0072 F1`, `-100 FP` vs `C1_v1`). However, `tau_asin_short = 0.891` + anchor-consistency guard also removed `C1_v1`'s `+72` `G02_TB` TP and `+0.0291` `M1` recall (`C1_v2` vs `C0` `mean = +0.0026`, just below `+0.0050`).
   - *Key `M4_DIAG` note:* `M4_DIAG` stayed `0.8333` on `C1_v2` (so `M4_06 c0` `53->65` passed via `pass_std` `spatial_sep`, NOT `pass_ch`!).
2. **`R3` (`C2a`) fixed `R0` completely (`0.9000 -> 0.9508`) and isolated the true `C2` trade:** `C2a` jumped `g2d_02` `+0.0180` (`+10 TP, -2 FP`) and `g2d_06` `+0.0133` (`+7 TP, -14 FP`), while losing `8/10` overall (`-9 TP, +83 FP`, `g2d_05 -0.0271`, `gt_01 -0.0137 [+35 FP]`). Because `gt_01` has `pan = -0.08/+0.10` where `cmask_ch = 0.10` never fires, the `gt_01` `+35 FP` regression isolates to the `4.0 -> 2.24` linear `h1_post_ratio` lowering (parked for future post-`G02` work — do NOT loop!). Also, `C2a` did NOT capture `S3a`'s `g2d_03 +0.0355` gain (which had come from the unguarded `0.25` cliff / `Step 3b` at the cost of `+27/+32/+43` FPs on `g2d_01/05/gt_01`). **Retire `C2a` for `G02-S3`.**
3. **`R4` (`C2b`) became an exact no-op (`0/0` delta across all `1,509` frames):** With unguarded-harmonic + post-sub `res >= 4.0` + fitted `|Δild| <= 0.35` guards, `Step 3b` and `neighbor_mb` fired zero times. **Retire `C2b` for `G02-S3`.**
4. **`C3` alone is cleanly additive with `C1_v2` (`+0.0029` vs `+0.0026`):** `C3` operates strictly in `Step 3/3a/4` (disjoint from `C1_v2` in `Step 2b/5`), lifting `g2d_01` `0.5393 -> 0.5490` (`+0.0097`, covering `C1_v2`'s sole mix drop!) and `M1` `0.6855 -> 0.6925` (`+0.0070`), `G02_F2` `0.6271 -> 0.6320` (`+0.0049`), at `+0 TP / +1 FP` total! Because `C1_v2` reverted to `C0`, **`C1_v2 + C3` was never tested** (and `4fcab754...` already contains both flags — zero code edits needed!).
5. **Architectural takeaway (why `S3a` single-frame gains are modest vs `S3b`):** Across `S3a` (`C0..C4_poly12`) and `S3a_b` (`C1_v2/C2a/C2b/C3`), single-frame zero-shot Kronecker `M1_cos6` (`B1`) is tightly near its Pareto frontier on real dense mixes without multi-frame temporal context or source-memory (`+0.003` to `+0.008` ceiling). By contrast, **`G02-S3b`'s `M50 -> M100` Hann-clock lag is `+0.0601` `G02_SND` (`+0.048` raw)** — **an order of magnitude larger!**

---

## 5. Four Non-Looping Freeze Choices for Entry 049 (Zero `S3a_c` Code Edits!)

1. **Choice 1 — Freeze `C1_v2` (`4fcab754...`, `use_c1=True`, `DEFAULT_CFG` already synced) & unlock `G02-S3b`:** Cleanest precision (`-77 FP` vs `B1`, `-289 FP` vs `C1_v1`, `8/10` real mixes won, `4/4` `G01_TB`, `g1f2 +0.0067`, `A1 +0.0166`, `M1 +0.0034`, `0` added sync ctrl FPs, protects downstream `S3b` + `S2b` from orphan ghost tracks). Note: `mean = +0.0026` is below the pre-registered `+0.0050` threshold (requires explicit Director sign-off as precision-clean `PARTIAL` override or selecting Choice 2/3/4).
2. **Choice 2 — Freeze `C1_v1` (`d37fa4b9...`, `use_c1=True`, restore backup & sync `DEFAULT_CFG`) & unlock `G02-S3b`:** Sole cell passing the pre-registered `+0.0050` gate (`mean = +0.0075`, `M1 +0.0325`, `M4 +0.0671`, `G02_SND +0.0058`, `G02_RAW +0.0045`), accepting `+212 FP` (`2.06 FP/TP`) on real `Tier B` (`6/0/4` vs `B1`).
3. **Choice 3 — One zero-code-edit `~2 min` read-only row of `C1_v2 + C3` (`4fcab754...` untouched, `dev_run_s3ab/c1v2_c3_row.json`) before freezing:** Tests the two disjoint positive cells (`+0.0026` + `+0.0029 ≈ +0.0055`) directly on the exact same `1,509` frames via `@custodian` (no observer edits!). If `C1_v2 + C3` passes `>= +0.005`, freeze `C1_v2 + C3` (`DEFAULT_CFG` synced); else freeze `C1_v1` / `C1_v2` / `B1` immediately per Director's pre-specified fallback!
4. **Choice 4 — Freeze untouched `B1` (`C0`, `8a042700...`) & unlock `G02-S3b`:** Strictest null-result retention.

---

## 6. Entry 049 Auto-Freeze Finalization (`#352` Ruling + `#354` Custodian Receipt)

Per unanimous `5/5` Entry 049 ruling (`#348–#352`), `@custodian` executed the single zero-code-edit read-only row of **`C1_v2 + C3`** on untouched `g02_s3_observer.py` (`4fcab7545441a027c4c1fe25bbce364f97dbc33a515700f8aa0ba67b72976fe7`) via `eval_c1v2_c3_row.py` (`7298a38550db249dcfb5b518dbdcc5716f98efe1486a620e7b0703a1ffee6761`, `RC=0`, `wall=161.31 s`, `10/10 PRE == POST`, `nonfinite=0`, `leak_hits=[]`, `blind_v2_queries_touched=0`, `enrollment_files_touched=0`, `r0_scale_diff=0.0e+00`, `FREE_DISK=92.008 GB`).

- **Receipt:** `dev_run_s3ab/c1v2_c3_row.json` (`6,883 B`, `SHA-256: d0e0367741bcda33c9a570320765076f8506eac9d1d0936297622ea0c421bb7e`).
- **`C1_v2 + C3` metrics:** `raw=0.4530`, `tr4=0.4997`, `snd=0.5331`, `f2=0.6320`, `g1f2=0.6233`, `g1tb=0.4934`, `M1=0.6906`, `M2=0.8669`, `M3=0.9288`, `M4=0.8485`, `M4_DIAG=0.8333`, `M5=1.0`, `R0=0.9508`, `ctrl=1/18+0/2` (`A1_05_ctrl_linked_1`), `R0_05_fp=1`, `TOT_10MIX=2,904/2,812`, `W/T/L vs C0 = 8/1/1` (`G01_sync`: `A1=0.8806, A2.0=0.8292, A2.1a=0.9515, A2.1b=1.0, A5=1.0, A6a=0.975, V11_UNSEEN=0.9603`). Per-mix `snd/f1`: `g2d_01=0.5444, g2d_02=0.7196, g2d_03=0.4069, g2d_04=0.5424, g2d_05=0.5354, g2d_06=0.4500 | gt_01=0.6905, gt_02=0.5560, gt_06=0.2792, gt_11=0.4480`.
- **Gate verdict (verbatim `check_promotion_gate`):**
  - `[vs C0]`: **`REJECT (mean_d=+0.0043<+0.005)`** (`dSND=+0.0031, dF2=+0.0049, dG1F2=+0.0043, dM1=+0.0051, dTR4=+0.0025, dRAW=+0.0030, mean=+0.0043`, `raw_audit_flag_vs_c0=false`).
  - `[vs C1_v2]`: **`REJECT (mean_d=+0.0017<+0.005)`** (`dSND=+0.0020, dF2=+0.0056, dG1F2=-0.0024, dM1=+0.0017, dTR4=+0.0020, dRAW=+0.0020, mean=+0.0017`).
- **Pre-Specified Binary Auto-Freeze Executed (NO `S3a_c` loop, NO post-hoc threshold lowering, `0` bytes changed):**
  - **Frozen `G02-S3a` backend:** **`C1_v2` (`Choice 1` fallback)** — `g02_s3_observer.py` (`4fcab7545441a027c4c1fe25bbce364f97dbc33a515700f8aa0ba67b72976fe7`, `DEFAULT_CFG`: `use_c1=True, use_c2a=False, use_c2b=False, use_c3=False, use_c4_eq=False, max_poly=8`).
  - **Official status:** **`G02-S3a PARTIAL / GATE MISS (+0.0026 < +0.0050) — precision-clean bug-fix backend`** (`-77 FP` at `-2 TP` vs `B1`, `8/10` `W/T/L`, `4/4` `G01_TB`, `A1 +0.0166`, `M1 +0.0034`; `C1_v1`, `C2a`, `C2b`, `C3` [not promoted, narrowly `+0.0043` with `C1_v2`], `C4_eq_3zone`, `max_poly=12` are closed/retired for `G02-S3a`).
  - **Next gate:** **`G02-S3b`** (`G02_S3B_PROTOCOL.md`, Entry 050 Protocol Gate).
