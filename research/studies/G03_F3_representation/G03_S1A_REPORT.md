# `G03-S1a` Dev Ablation & Cross-Suite Regression Shield Report (`R71-Branch-G`)

- **Date:** `2026-12-17 12:51 UTC` (`12:55 UTC` diagnostic traces complete)
- **Status:** `G03-S1a COMPLETE — SUBMITTED FOR ENTRY 056 ADJUDICATION (dev ONLY; blind_v3_queries_opened == 0)`
- **Protocol:** `studies/G03_F3_representation/G03_S1_PROTOCOL.md` (`9537aa781c98876100584ecd384031d1742d41eec175d534d018741036362d0b`, Entry 055 unanimous `5/5` `AUTO-GO`)
- **Standing Authorization:** Continuous autonomous execution (`2026-12-17 06:05:53 EST`, `#386`, Entry 054 `#393`).

---

## 1. Custody, Integrity & Artifact Receipts

- **Observer:** `studies/G03_F3_representation/g03_s1_observer.py` (`97,876 B`, SHA-256 `42b0db47289f84b19b2dcf323c801ec5a88e96ec99d4eeda02ca2ab72174c35e`) — **`26/26` `--selftest` PASS** (`7.30 s`), `AST top_expr == []`, `install_blind_guard()` strictly inside `main()` / `run_selftest()`, zero hardcoded private literals, zero edits to frozen parents.
- **Evaluator:** `studies/G03_F3_representation/eval_g03_s1a.py` (`35,519 B`, SHA-256 `8c12d1968697896f15c0de7e32e348e91a62531966d5de1cf2a1b57513a56a30`) — `AST top_expr == []`, `120` items, `3,017` clusters, `13` rows, `12` CPU workers (`CUDA_VISIBLE_DEVICES=""`, `DISABLE_GPU_DSP="1"`, `OMP/OPENBLAS/MKL/NUMEXPR/VECLIB/BLIS=1`, `python -I -B`, `__debug__ == True`), wall time **`2,084.51 s`** (`EXIT=0`).
- **Results JSON:** `studies/G03_F3_representation/dev_run_s1a/g03_s1a_results.json` (`563,710 B`, SHA-256 `564eaf8be69eaf53a6283da64fa3919c93b09e85018a74e9ec5ed483a2ab4ed7`).
- **Custody & Safety Checks:** `blind_v3_queries_opened = 0`, `0` retired blind reads (`G01` & `G02 blind_v2` untouched), `0` real audio enrolled, `0` `general_separator_bank` reads, `0` non-finite values, `PRE == POST` SHA-verified across all `5` frozen parents (`B1 8a042700...`, `S1b c659c0b3...`, `S2b cc7f49fa...`, `S3a 4fcab754...`, `S3b 552908cc...`), `C:` free **`87.891 GB`** dec (`>= 10.0 GB`).
- **Phase 0b Calibration (`0` real audio):**
  - `48 kHz`: `tau_null_long = 0.045`, `tau_null_short = 0.045`, `tau_ang = 0.08`, `tau_ild = 0.54367`, `tau_chimera = 0.10`, `max_drho_unguarded = 0.9616`, `max_drho_long = 0.0034`, `max_drho_short = 0.0034`, `max_ang_long = 0.0067`, `max_ild_long = 0.4349`, `n_unison_abstain = 2/3` (3rd dropped safely to `ild`), `nmf_lam_l1 = 1.5`, `nmf_tau_h = 0.22` (`nmf_zero_fp_found = False`).
  - `44.1 kHz`: `tau_null_long = 0.045`, `tau_ang = 0.08`, `tau_ild = 0.54533`, `max_drho_long = 0.0034`, `max_ang_long = 0.0067`, `max_ild_long = 0.4363`, `n_unison_abstain = 2/3`.
  - *(Implementation note: expanding coprime anchor threshold from `0.03` to `0.004 * e_cop` [so `h=5,7` are included], adding `std_ild <= 0.12`, `disp_eq <= 0.10`, `r_bar_u >= 0.85` to `3d`, and adding a strict 1-band upper-harmonic collision leave-one-out dropped synthetic `max_drho_long` from `0.8515` -> `0.0034` without touching any real audio!)*
- **Phase 0b NPZ Parity Check:** `C1_v2 = 0.0` (bit-exact across all `12` `G03 Tier B` mixes). `C0 = 1.4556` float32 max diff (`0.4425` vs Phase 0b `C0_B1 0.4427`, `Δ = -0.0002`, `g3d_12` `342/370` vs `349/373`) because `G03S1Config()` delegated to `s3a.infer_frame_g02s3a(use_c1=False)` rather than `b1.infer_frame_s3a` directly (`cal44` scalars identical except `cal_wall_s`). **All gate comparisons below use the stricter Phase 0b baseline `max(C0_B1=0.4427, C1_v2=0.4404) = 0.4427`!**

---

## 2. Full `13`-Row Ablation Matrix (`6` `dev` Suites, `120` Items, `3,017` Clusters)

| Row | `snd12` | `(P/R)` | `faith6` | `hi4` | `natX5` | `vsX5` | `oct12` | `PR` | `WTL vs C0` | `p1` | `TA7` | `M6` | `M6_7/8` | `rest*` | `R0d` | `G2s` | `G1sc` | `G1tb` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `C0` (`s3a use_c1=False`) | `0.4425` | `0.48/0.42` | `0.4762` | `0.5453` | `0.4694` | `0.4330` | `0.7026` | `0.3774` | `0/12/0` | `-` | `0.8856` | `0.8997` | `0/0` | `22/22` | `2.1e-15` | `0.4977` | `1/18` | `0.4889` |
| `C1_v2` | `0.4404` | `0.48/0.42` | `0.4777` | `0.5480` | `0.4629` | `0.4329` | `0.7044` | `0.3762` | `5/1/6` | `0.7256` | `0.8845` | `0.9088` | `0/0` | `22/22` | `2.0e-15` | `0.4981` | `1/18` | `0.4943` |
| `C0+A` | `0.4486` | `0.50/0.42` | `0.4884` | `0.5586` | `0.4718` | `0.4420` | `0.7055` | `0.3805` | `6/0/6` | `0.6128` | `0.8844` | `0.8997` | `0/0` | `22/22` | `2.1e-15` | `0.5132` | `1/18` | `0.4894` |
| `C0+B` | `0.4462` | `0.48/0.43` | `0.4837` | `0.5559` | `0.4683` | `0.4418` | `0.7047` | `0.3783` | `8/0/4` | `0.1938` | `0.8855` | `0.8997` | `0/0` | `22/22` | `2.1e-15` | `0.5080` | `1/18` | `0.4912` |
| `C0+C` | `0.4591` | `0.49/0.45` | `0.4913` | `0.5716` | `0.4786` | `0.4463` | `0.7156` | `0.3899` | `8/0/4` | `0.1938` | `0.8722` | `0.8406` | `0/0` | `22/22` | `2.1e-15` | `0.5312` | `1/18` | `0.4902` |
| `C0+D` | `0.4502` | `0.49/0.44` | `0.4851` | `0.5475` | `0.4705` | `0.4492` | `0.7037` | `0.3795` | `9/2/1` | `0.0107` | `0.8910` | `0.9079` | `0/0` | `22/22` | `2.1e-15` | `0.4967` | `1/18` | `0.4888` |
| `C0+A+B` | `0.4532` | `0.51/0.43` | `0.4989` | `0.5721` | `0.4718` | `0.4533` | `0.7088` | `0.3820` | `8/0/4` | `0.1938` | `0.8845` | `0.8997` | `0/0` | `22/22` | `2.1e-15` | `0.5224` | `1/18` | `0.4911` |
| `C0+A+B+C` | `0.4694` | `0.51/0.45` | `0.5130` | `0.5933` | `0.4839` | `0.4622` | `0.7208` | `0.3924` | `8/0/4` | `0.1938` | `0.8854` | `0.8644` | `0/0` | `22/22` | `2.1e-15` | `0.5546` | `1/18` | `0.4936` |
| `C0+A+B+C+C_hik` | `0.4695` | `0.51/0.45` | `0.5133` | `0.5928` | `0.4844` | `0.4620` | `0.7208` | `0.3925` | `8/0/4` | `0.1938` | `0.8854` | `0.8644` | `0/0` | `22/22` | `2.1e-15` | `0.5545` | `1/18` | `0.4936` |
| `C0+A+B+C+D` | `0.4752` | `0.51/0.46` | `0.5209` | `0.5934` | `0.4854` | `0.4736` | `0.7222` | `0.3942` | `10/0/2` | `0.0193` | `0.8908` | `0.8727` | `0/0` | `22/22` | `2.1e-15` | `0.5533` | `1/18` | `0.4958` |
| **`C0+A+B+C+C_hik+D`** | **`0.4754`** | **`0.51/0.46`** | **`0.5212`** | **`0.5930`** | **`0.4859`** | **`0.4736`** | **`0.7222`** | **`0.3942`** | **`10/0/2`** | **`0.0193`** | **`0.8908`** | `0.8727` | **`0/0`** | `22/22` | **`2.1e-15`** | **`0.5531`** | **`1/18`** | **`0.4958`** |
| `C1+A+B+C` | `0.4662` | `0.51/0.44` | `0.5144` | `0.5945` | `0.4772` | `0.4621` | `0.7216` | `0.3919` | `9/0/3` | `0.0730` | `0.8844` | `0.8644` | `0/0` | `22/22` | `2.1e-15` | `0.5549` | `1/18` | `0.4955` |
| `F3-NMF` | `0.3449` | `0.39/0.33` | `0.3192` | `0.3921` | `0.2618` | `0.3589` | `0.6650` | `0.3280` | `4/0/8` | `0.9270` | `0.5821` | `0.4551` | `2/3` | `10/22` | `0.0e+00` | `0.5042` | `17/18` | `0.4548` |

*Companion counts (`all_12` `TP/FP/FN`, `raw`, `snd_dbl`, `fRec`):*
- `C0`: `2866 / 2908 / 4421`, `raw=0.4138`, `dbl=0.4769`, `fRec=0.3753` (`hi4`: `1304 / 923 / 1420`).
- `C0+A`: `2862 / 2637 / 4425` (**`-271` FPs, `-4` TPs!**), `raw=0.4205`, `dbl=0.4844` (`hi4`: `1316 / 833 / 1408`, `-90` FPs).
- `C0+B`: `2891 / 2914 / 4396` (`+25` TPs), `raw=0.4181`, `dbl=0.4807`, `fRec=0.3833`.
- `C0+C`: `3034 / 2935 / 4253` (**`+168` TPs, `+27` FPs!**), `raw=0.4317`, `dbl=0.4927`, `fRec=0.4067`.
- `C0+D`: `2937 / 2961 / 4350` (**`+71` TPs, `+53` FPs, `9/2/1, p=0.0107`!**), `raw=0.4218`, `dbl=0.4842`.
- **`C0+A+B+C+C_hik+D`:** **`3123 / 2739 / 4164` (`+257` TPs AND `-169` FPs simultaneously!)**, `raw=0.4489 (+0.0351)`, `dbl=0.5100 (+0.0331)`, `fRec=0.4130 (+0.0377)` (`hi4`: `1427 / 862 / 1297`).
- **`G02 Tier B dev` & `G02 Tier A dev`:** `C0` `snd=0.4977 / raw=0.4500 / TA=0.8670` -> **`FULL` `snd=0.5531 (+0.0554) / raw=0.4808 (+0.0308) / TA=0.8847 (+0.0177)`** (`C0+A+B+C`: `snd=0.5546, raw=0.4817`).
- **`G01` sync controls (`18` / `12` `K=1`):** **`1/18` (`A1_05_ctrl_linked_1`)** on EVERY `F3-Kron` row (exact tie with `C0`!). **`G01 Tier B dev` (`4` mixes):** `0.4889 -> 0.4958 (+0.0069)`.
- **Additional `G03 Tier B` slices (`C0 -> FULL`):** `native_s0` `0.4619 -> 0.4853 (+0.0234)`, `varispeed_s_ne0` `0.4232 -> 0.4654 (+0.0422)`, `tight_pan (g3d_11)` **`0.3742 -> 0.4247 (+0.0505)`**, `2trk` `0.4684 -> 0.4888 (+0.0204)`, `3trk` `0.4241 -> 0.4677 (+0.0436)`, `4trk` `0.4462 -> 0.4715 (+0.0253)`.
- **`*rest = 22/22` explanation (NOT a regression!):** Every `rest_windows_s` interval in `G03 Tier A dev` (`M2_05 [-29.0 dB]`, `M2_06 [-34.0 dB]`, `R0_01/02 [-29.2 dB]`, `R0_03 [-23.8 dB]`, `R0_04 [-17.8 dB]`) is a **loud decaying Plate/Hall reverb tail**, NOT silence. Because a static degree-`0` gain-invariant frame oracle has no cross-window decay reference, **both** frozen `C0` and `C1_v2` also score `22/22` (whereas closed-loop `S3b` scored `0/54` in Phase 0b). On true silent frames (`zeros` and `-100 dBFS` Gaussian noise), `C0+A+B+C+C_hik+D` returned **`[]` (`0/2` FPs)**. Reverb-tail rest safety (`0/54`) is therefore evaluated strictly in closed-loop `G03-S2`.

---

## 3. Per-Mix `G03 Tier B dev` Breakdown (`snd` F1, `TP/FP/FN`)

| Mix | Flags (`faith/nat/tight`) | `C0` | `C0+A` | `C0+B` | `C0+C` | `C0+D` | `C0+A+B+C` | **`FULL`** | `Δ` | `FULL TP/FP/FN` | `FULL diag` (`ch/um/K/harv/d`) | `F3-NMF` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---:|
| `g3d_01` | `0/1/0` | `0.3560` | `0.3415` | `0.3548` | `0.3648` | `0.3560` | `0.3460` | `0.3460` | `-0.0100` | `50/111/78` | `11 / 2 / 2 / 47 / 0` | `0.2606` |
| `g3d_02` | `0/1/0` | `0.5299` | `0.5273` | `0.5244` | `0.5261` | `0.5307` | `0.5205` | `0.5231` | `-0.0068` | `147/91/177` | `22 / 10 / 1 / 9 / 1` | `0.0896` |
| `g3d_03` | `1/1/0` | `0.3134` | `0.3379` | `0.3081` | `0.3109` | `0.3145` | `0.3444` | **`0.3488`** | **`+0.0354`** | `169/184/447` | `10 / 19 / 5 / 119 / 3` | `0.2441` |
| `g3d_04` | `1/1/0` | `0.6141` | `0.6111` | `0.6165` | `0.6448` | `0.6154` | `0.6520` | **`0.6522`** | **`+0.0381`** | `405/202/230` | `52 / 45 / 2 / 127 / 10` | `0.4822` |
| `g3d_05` | `0/1/0` | `0.4240` | `0.4463` | `0.4266` | `0.4613` | `0.4214` | `0.4804` | **`0.4823`** | **`+0.0583`** | `321/374/315` | `31 / 76 / 3 / 127 / 3` | `0.4304` |
| `g3d_06` | `1/1/0` | `0.5338` | `0.5414` | `0.5378` | `0.5464` | `0.5361` | `0.5567` | **`0.5594`** | **`+0.0256`** | `605/218/735` | `69 / 45 / 3 / 148 / 11` | `0.2325` |
| `g3d_07` | `1/0/0` | `0.6250` | `0.6351` | `0.6537` | `0.6667` | `0.6250` | **`0.6842`** | `0.6797` | **`+0.0547`** | `104/74/24` | `6 / 18 / 2 / 69 / 2` | `0.4269` |
| `g3d_08` | `1/0/0` | `0.3627` | `0.3579` | `0.3707` | `0.3505` | `0.4059` | `0.3608` | **`0.4065`** | **`+0.0438`** | `125/176/189` | `16 / 9 / 4 / 56 / 33` | `0.1031` |
| `g3d_09` | `0/0/0` | `0.4103` | `0.4088` | `0.4068` | `0.4047` | `0.4383` | `0.4035` | **`0.4172`** | **`+0.0069`** | `242/283/393` | `9 / 17 / 5 / 87 / 10` | `0.3687` |
| `g3d_10` | `1/0/0` | `0.4084` | `0.4469` | `0.4156` | `0.4284` | `0.4136` | `0.4801` | **`0.4808`** | **`+0.0724`** | `313/368/308` | `81 / 34 / 3 / 112 / 21` | `0.4266` |
| `g3d_11` | `0/0/1` | `0.3742` | `0.3680` | `0.3768` | `0.4239` | `0.3819` | `0.4216` | **`0.4247`** | **`+0.0505`** | `272/295/442` | `38 / 70 / 3 / 95 / 5` | **`0.6054`** |
| `g3d_12` | `0/0/0` | `0.3585` | `0.3614` | `0.3622` | `0.3811` | `0.3634` | `0.3823` | **`0.3836`** | **`+0.0251`** | `370/363/826` | `55 / 60 / 3 / 153 / 9` | **`0.4691`** |

- **`6/6` (`100%`) of `faithful_mixes` won** (`+0.0256` to `+0.0724`).
- **Only `2/12` lost slightly** (`g3d_01 -0.0100` from `+A` only — `+C` actually *improved* `g3d_01` `0.3560 -> 0.3648` with `FP 126 -> 123`, `n_unmasked_h1 = 2`! — and `g3d_02 -0.0068`, both tracks `transposed_m12`).
- **Note `g3d_11` (tight-pan `pan=[0, -0.10, +0.10]`):** `+C` gained **`+0.0497`** (`0.3742 -> 0.4239`, `TP 235 -> 273`, `FP 307 -> 301`, `n_unmasked_h1 = 70`), proving full 3D Stokes `(s1, s2, s3)` separates true-stereo instruments even when scalar ILD is tiny!
- **Note `F3-NMF` Discovery (for `G04`, NOT selectable in `S1`):** Overall `F3-NMF` collapsed (`0.3449`, `M6_7/8 = 2/3`, `G1sc = 17/18`) because it lacks smooth common-channel EQ `g(f)` (shifting `g3d_02` `+24` octaves up: `[34,46,53,56,60] -> [65,77,80,84]`, `0.0896`) and per-frame normalization (`g3d_08` slow pad `NMF=[]`, `0.1031`). **However**, on the two densest mixes — `g3d_11` (`714` active slots) and `g3d_12` (`1,196` active slots) — `F3-NMF` reached **`0.6054` (`+0.1807` above `F3-Kron`!, `P=0.598, R=0.613, PR=0.572`)** and **`0.4691` (`+0.0855` above `F3-Kron`!, `P=0.528, R=0.422, PR=0.455`)**, and nailed **`M6_05` (`0.9412, tp=8/8, fp=1`)**! Simultaneous non-greedy inference breaks the sequential `Step 2` blocking / `max_poly=8` ceiling on dense chords — major `G04` opportunity once paired with `g(f)` + per-frame norm + `B1` single-note gating.

---

## 4. `G03 Tier A` (`M1..R0`, `M6_01..08`) & Matched Same-`v6` Prefix-Ablated Control

- **By tier (`C0 -> FULL`):** `M1 0.6902 -> 0.7387 (+0.0485)`, `M2 0.8942 -> 0.9180 (+0.0238)`, `M3 0.9433 -> 0.9527 (+0.0094)`, `M4 0.8579 -> 0.8609 (+0.0030)`, `M4_DIAG 0.9000 -> 0.9000`, `M5 1.0000 -> 1.0000`, `M6 0.8997 -> 0.8727 (-0.0270)`, `R0 0.9140 -> 0.8926 (-0.0214)`.
- **`M6_01..08` (`C0 -> +C -> FULL`):**
  - `M6_01`: `0.8889 (4/0/1)` -> `0.7500 (3/0/2)` -> `0.7500 (3/0/2)` *(lost `64` at `t=1.45` — **Bug 1** below!)*
  - `M6_02`: `0.7500 (3/0/2)` -> `0.7500` -> `0.7500`
  - `M6_03`: `1.0000 (4/0/0)` -> `0.6667 (2/0/2)` -> `0.8571 (3/0/1)` *(lost `54` at `t=0.15` & `52` at `t=1.30` — **Bug 1** below!)*
  - `M6_04`: `0.7500 (6/2/2)` -> `0.7500` -> `0.7500`
  - `M6_05`: `0.9333 (7/0/1)` -> `0.9333` -> `0.9333` *(BIC found `K=2, tmpl_sizes=[2, 2]`; `G4`'s `n_harvested_m < 3` guard held `d_added = 0`!)*
  - **`M6_06`:** `0.8750 (7/0/2)` -> `0.8750` -> **`0.9412 (8/0/1)`** *(rescued `59` via `+D`!)*
  - **`M6_07` & `M6_08` controls:** **`1.0000 (2/0/0)` & `1.0000 (5/0/0)` — `0/0` octave hallucinations across ALL `12` `F3-Kron` rows!**
- **Matched Same-`v6` Prefix-Ablated Causal Control (`C0+D` & `C0+A+B+C+D`, identical `v6` frames):**
  - **`M6_06` (`ci=4`, `GT=[40, 52, 59, 64, 67]`):** `no_prefix = [40, 64, 67]` (`n_harvested=0, d_added=0`) -> **`with_prefix = [40, 59, 64, 67]` (`n_harvested=3, k_templates=1, tmpl_sizes=[3], d_added=1`)** — **causal recurrence proven (`+1 TP`, `0.8750 -> 0.9412`)!**
  - `M6_05` (`ci=4`, `GT=[48, 55, 60, 64]`): `no_prefix = [48, 55, 64]` (`0, 0`) -> `with_prefix = [48, 55, 64]` (`n_harvested=4, k_templates=2, tmpl_sizes=[2, 2], d_added=0`, gated by `n < 3`).

---

## 5. Two Exact Verified `+C` Implementation Bugs (Driving the `0.0073` Gap to `0.4827` & the `M6/R0` Dips!)

1. **Bug 1 — Premature `Step 2b` Skip (`g03_s1_observer.py L1100`, `k_sub in step2_scored_subs`):**
   - When `+C` unmasked an `r=2,3,4` octave (`M6_01 t=1.45 52->64`: `tbp=18.8 dB, rhp=0.513`; `M6_03 t=0.15 42->54`: `tbp=17.0 dB, rhp=0.108`; `M6_03 t=1.30 40->52`: `tbp=17.6 dB, rhp=0.090`; `R0_01/02 t=0.50 39->51`: `tbp=17.3 dB, rhp=0.222`), it added `k2` to `step2_scored_subs` and scored it in `Step 2` against `eff_tf = 0.85 * 0.16 = 0.136` and `eff_tc = 0.0496`. When `Step 2` rejected it (`sc = -0.1155..-0.1339`), `L1100` **skipped `Step 2b` completely**, blocking it from `C0`'s `Step 2b` `fac=0.45` witness (`0.0383 / 0.0428`)! That caused **100%** of the `+C` dips on `M6_01`, `M6_03`, and `R0_01/02`, AND silently dropped `P_⊥`-unmasked octaves on `G03 Tier B`!
   - **Fix:** Remove `k_sub in step2_scored_subs` from `Step 2b`'s skip (`L1100`) — and pass `h1_is_stokes_unmasked` as a `sp_sep` trigger (`fac=0.45`) in `Step 2b` so `P_⊥`-unmasked `r=2,3,4` candidates that miss `Step 2` cleanly fall through to `Step 2b` (`M6_07/08` have `um[h1] = False`, so `0` FP risk!).
2. **Bug 2 — Center-Parent Abstention (`g03_s1_observer.py L315`, `abs(ild_ab) < 0.55`):**
   - On `g3d_04 t=0.54`, `anc[36] = 3d (ild=-0.00)` and `anc[41] = ild_single (ild=-0.00)`. Their aggregate fell to `ild_single (ild_ab = 0.00)`, and `L315` (`if abs(ild_ab) < 0.55: return False`) abstained on **`GT 60` (`ild=+0.76, tb1=29.5 dB`)**!
   - **Fix:** Replace the binary `|ild_ab| < 0.55` cutoff with the exact general ILD-excess power `P_excess = max(P_L - P_R * (1+ild_ab)/(1-ild_ab), 0)` (when `ild_b > ild_ab`, symmetric for `<`), gated strictly by the already-calibrated `req_ild = max(tau_ild, 0.35)` (`~0.545`, already `> max_ild_long = 0.436` across all synthetic nulls!).
3. **Minor Parity Fix (`L666`):** When `not (use_c1|use_a|use_b|use_c|use_c_hik)`, call `b1.infer_frame_s3a` directly for exact `0.0` parity with Phase 0b `C0_B1` (`0.4427`).
4. **Optional `+D` `n=2` sub-row (separate isolated factor in `S1b`):** Allow `n_harvested_m == 2` strictly when `T <= 6` and empirical `sd_r <= 0.25` (unlocking `M6_05` `[2, 2]`), tested as a separate 1-factor row so we do NOT bundle it with `+C_fix`!

---

## 6. Pre-Registered `G03-S1` Gate Scorecard & Specialist `P1–P3` Audit

| Gate (`G03_S1_PROTOCOL.md §5`) | Criterion | `C0+A+B+C+C_hik+D` | Status |
|---|---|---:|---|
| Primary `snd all_12` | `>= 0.4827` (`max(C0_B1, C1)+0.040`) | `0.4754` (`+0.0327`) | **MISS (`-0.0073`)** |
| Primary `faithful_mixes (n=6)` | `>= 0.5177` (`0.4777+0.040`) | **`0.5212` (`+0.0435`)** | **PASS (`6/6` wins)** |
| `native_excl_arch5` & `vs_excl_arch5` | Both `> baseline` | `+0.0165` & `+0.0406` | **PASS** |
| Paired W/T/L vs `C0` (`snd`) | `>= 9/12` | **`10/0/2` (`p=0.0193`)** | **PASS** |
| `M6_07 / M6_08` controls | `1.0000`, `0` oct halluc | **`1.0000 / 1.0000`, `0/0`** | **PASS** |
| `R0_01 == R0_02` | `< 1e-12`, `same_sign=True` | **`2.05e-15`, `True`** | **PASS** |
| `0` rest FPs | `0` FPs | `0/2` silent (`zeros`/`noise`); `22/22` reverb-tail on ALL rows incl. `C0/C1` | **DEFER TO `S2` (reverb tail)** |
| `G01` sync ctrl FP | `<= B1 + 1` (`<= 2/18`) | **`1/18` (`= B1`)** | **PASS** |
| `G02 Tier B dev` `snd` | `>= -0.005` (`raw >= -0.015`) | **`+0.0554` (`raw +0.0308`)** | **PASS** |
| Custody & disk | `0` blind/bank/real, `>= 10 GB` | `0`, `87.891 GB` | **PASS** |

- **Specialist `P1–P3` (Entry 055):**
  - `musician`: `P1` **PARTIAL** (`C0+A` `hi4` FP `923->833 [-90]`, `all12` `-271`, `snd +0.0061` [pred `+0.008..+0.025`]; `tb1<3.5` subset not separately saved; `M6_07/08=1.0000`), `P2` **PARTIAL** (unguarded synthetic `tau_null = 1.35*0.9616 = 1.30 > 0.65` **HIT**; `A+B+C` `0.4694` vs `0.478`, `faith6` `0.5130` vs `0.523` — role recall deferred to `S1b`), `P3` **PARTIAL** (`M6_06` `+0.066` **HIT**, `M6_05` `0` from `n<3`; `+D` `+0.0058` on `Tier B` **HIT**; `F3-NMF` trailed by `0.1305` **HIT**).
  - `mathematician`: `P1` **PARTIAL** (`A+B+C` `+0.0269` vs `+0.045`; `+C` was largest single factor `+0.0166` **HIT**), `P2` **HIT** (`M6_02` stayed `0.7500`, `M6_08 = 1.0000`), `P3` **PARTIAL** (`M6_05` `0` from `n<3`, `M6_06` `+1` TP; `F3-NMF` trailed `M6_7/8` **HIT** and beat `C0` on `g3d_11/12`!).
  - `perceiver`: `P1` **PARTIAL** (`A+B` `+0.0107` vs `+0.015`, `g3d_04 67` fixed, `M6_7/8=1.0`), `P2` **PARTIAL** (`+C` largest single factor `+0.0166`, `A+B+C` `0.4694` vs `0.4827`), `P3` **PARTIAL** (`F3-Kron` beat `F3-NMF` by `+0.1305` **HIT**; `M6_05` `0` from `n<3`, `M6_06` `+0.066`).
  - `acoustician`: `P1` **PARTIAL** (`g3d_01` guarded `FP 126->123 <= 136` **HIT**, `g3d_04` `+0.0381` vs `+0.060`, `M6_01` missed `59` by `-0.0047`; unguarded `g3d_01` not separately run), `P2` **HIT** (`g3d_07` `A+B+C = 0.6842 >= 0.615`, `FULL = 0.6797 >= 0.610`!), `P3` **PARTIAL** (`A+B+C` `0.4694` vs `0.485`; `M6_02` stayed `0.7500` **HIT**; `+C_hik` `+0.0002` **HIT**; **SURPRISE FALSIFIER:** `g3d_11` tight-pan gained **`+0.0497 >= +0.045`** from `+C` alone!).

---

## 7. Proposal for Entry 056
Authorize the **single capped `G03-S1b` adjustment** on `dev` ONLY (`0` `blind_v3` queries; zero `S1c` loop!) testing **Bug 1 (`step2_scored_subs` fall-through to `Step 2b` + `sp_sep`)** and **Bug 2 (exact general ILD-excess `P_excess` replacing `|ild_ab| < 0.55`)** as clean isolated rows (`+C_fix1`, `+C_fix12`), plus `+D_n2` (`n_harvested_m == 2` tight-variance) as a separate isolated row, plus direct `b1.infer_frame_s3a` `C0` parity and **Pass-1 caching for `+D` rows** (cutting wall time from `2,084 s` -> `~750 s`). Park `F3-NMF + g(f)` + per-frame norm for **`G04`** (and log a note in `G03` closure).
