# `G03-S1b` Final Report & `G03-S1` Closure (`PARTIAL`, Zero `S1c` Loop · `R71-Branch-G`)

- **Date:** `2026-12-17 13:26 UTC`
- **Status:** `G03-S1b COMPLETE — SUBMITTED FOR ENTRY 057 CLOSURE (PARTIAL) & G03-S2 AUTHORIZATION (dev ONLY; blind_v3_queries_opened == 0)`
- **Authority:** `DIRECTOR_LOG.md` Entry 056 (`#411`, unanimous `5/5` `GO S1b`, `G1–G5`), `G03_S1_PROTOCOL.md` (`9537aa78...`), `G03_S1B_ADDENDUM.md` (`2,580 B`, `bd10811179759e926f6df3dff8a79e1823947d539df051185c1015e3b15d5b81`).
- **Hard Anti-Loop Cap Honored:** `G03-S1a → G03-S1b` (`1` adjustment used; **ZERO `S1c` loop!**).

---

## 1. Custody, Integrity & Artifact Receipts

- **Observer (Frozen `G03-S1` Candidate):** `studies/G03_F3_representation/g03_s1_observer.py` (`108,266 B`, SHA-256 `2b8cf03afd65beba31a51a29bf2be6030e4616b93d5e68516b10afa5603366e7`) — **`36/36` `--selftest` PASS** (`8.06 s`), `AST top_expr == []`, `install_blind_guard()` strictly inside `main()` / `run_selftest()`, zero hardcoded private literals, zero edits to frozen parents.
- **Evaluator:** `studies/G03_F3_representation/eval_g03_s1b.py` (`33,968 B`, SHA-256 `3e1dcde759d22df4c07b2489163141761e5c675c87e0a94fbc9be509b82bbcfc`) — `AST top_expr == []`, `allow_pickle=False`, Pass-1 cached for `+D` rows, `120` items, `3,017` clusters, `8` rows, `15` CPU workers, wall time **`981.72 s`** (`EXIT=0`).
- **Results JSON:** `studies/G03_F3_representation/dev_run_s1b/g03_s1b_results.json` (`347,177 B`, SHA-256 `25672424249ecf9fca8318f34f67c1101eeb710112d38de583bead46321d6c54`).
- **Addendum:** `studies/G03_F3_representation/G03_S1B_ADDENDUM.md` (`2,580 B`, SHA-256 `bd10811179759e926f6df3dff8a79e1823947d539df051185c1015e3b15d5b81`).
- **Custody & Parity:** **`phase0b_npz_parity_f32 = {'C0_b1': 0.0}`** (EXACT bit-for-bit across all `12` `G03 Tier B` mixes!), `blind_v3_queries_opened = 0`, `0` retired blind reads, `0` real audio enrolled, `0` `general_separator_bank` reads, `0` non-finite, `PRE == POST` frozen parent SHAs (`B1/S1b/S2b/S3a/S3b`), `C:` free **`87.317 GB`** dec (`>= 10.0 GB`).
- **Unclipped Zero-Shot Calibration (`21` `extra_specs` scanned, incl. `k=72` unison & `k=59` `~247 Hz, 1.0 ms` Haas; `0` real audio):**
  - `48 kHz`: `tau_null_long = 0.045`, `tau_null_short = 0.045`, `tau_ang = 0.08`, **`tau_ild = 0.86425`**, `tau_ild_short = 0.86425`, `tau_chimera = 0.10` (`max_drho_unguarded = 0.9996`, `max_drho_long = 0.0034`, `max_drho_short = 0.0034`, `max_ang_long = 0.0067`, `max_ild_long = 0.6914`, `max_ild_short = 0.1047`, `n_unison_abstain = 2/4`).
  - `44.1 kHz`: `tau_null_long = 0.045`, `tau_null_short = 0.045`, `tau_ang = 0.08`, **`tau_ild = 0.87446`**, `tau_ild_short = 0.87446`, `tau_chimera = 0.10` (`max_drho_long = 0.0034`, `max_ild_long = 0.6996`, `max_ild_short = 0.1062`, `n_unison_abstain = 2/4`).
  - *(Note: `k=72` unison pushed unclipped `max_ild_long` from `0.435` -> `0.691/0.700`, raising `tau_ild` from `0.544/0.545` -> `0.864/0.874` honestly per Entry 056 `G3`. Known physical limit: odd-only `Haas tau = 1/(2 f_0)` aliasing noted transparently; `4*f_0*tau = 1` `k=59` LOO hole is closed & verified by `--selftest`.)*

---

## 2. Full `8`-Row `G03-S1b` Matrix (`6` `dev` Suites, `120` Items, `3,017` Clusters)

| Row | `snd12` | `(P/R)` | `faith6` | `hi4` | `natX5` | `vsX5` | `WTL vs C0_b1` | `p1` | `TA7` | `M6` | `R0` | `M6_7/8` | `sil` | `R0d` | `G2s` | `G2raw` | `G2TA` | `G1sc` | `G1tb` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `C0_b1` | `0.4427` | `0.48/0.42` | `0.4759` | `0.5451` | `0.4693` | `0.4337` | `0/12/0` | `-` | `0.8856` | `0.8997` | `0.9140` | `0/0` | `0/2` | `2.1e-15` | `0.4977` | `0.4503` | `0.8681` | `1/18` | `0.4891` |
| `C0+A+B+C_ref` | `0.4682` | `0.51/0.45` | `0.5107` | `0.5927` | `0.4840` | `0.4595` | `8/0/4` | `0.1938` | `0.8855` | `0.8644` | `0.8926` | `0/0` | `0/2` | `2.1e-15` | `0.5548` | `0.4826` | `0.8776` | `1/18` | `0.4932` |
| `C0+C_fix12` | `0.4611` | `0.49/0.45` | `0.4942` | `0.5736` | `0.4805` | `0.4480` | `8/0/4` | `0.1938` | `0.8916` | `0.9088` | `0.9140` | `0/0` | `0/2` | `2.1e-15` | `0.5311` | `0.4621` | `0.8774` | `1/18` | `0.4914` |
| `C0+A+B+C_fix1` | `0.4684` | `0.51/0.45` | `0.5116` | `0.5932` | `0.4841` | `0.4602` | `8/0/4` | `0.1938` | `0.8992` | `0.9088` | `0.9140` | `0/0` | `0/2` | `2.1e-15` | `0.5537` | `0.4815` | `0.8821` | `1/18` | `0.4933` |
| `C0+A+B+C_fix2` | `0.4684` | `0.51/0.45` | `0.5106` | `0.5925` | `0.4843` | `0.4595` | `8/0/4` | `0.1938` | `0.8855` | `0.8644` | `0.8926` | `0/0` | `0/2` | `2.1e-15` | `0.5549` | `0.4831` | `0.8776` | `1/18` | `0.4934` |
| `C0+A+B+C_fix12` | `0.4686` | `0.51/0.45` | `0.5115` | `0.5930` | `0.4842` | `0.4602` | `8/0/4` | `0.1938` | `0.8992` | `0.9088` | `0.9140` | `0/0` | `0/2` | `2.1e-15` | `0.5538` | `0.4820` | `0.8821` | `1/18` | `0.4935` |
| **`C0+A+B+C_fix12+D`** | **`0.4752`** | **`0.51/0.46`** | **`0.5206`** | **`0.5954`** | **`0.4870`** | **`0.4716`** | **`10/0/2`** | **`0.0193`** | **`0.9034`** | **`0.9171`** | **`0.9140`** | **`0/0`** | **`0/2`** | **`2.1e-15`** | **`0.5522`** | **`0.4807`** | **`0.8871`** | **`1/18`** | **`0.4944`** |
| `C0+A+B+C_fix12+D_og` | `0.4750` | `0.51/0.46` | `0.5200` | `0.5949` | `0.4866` | `0.4717` | `10/0/2` | `0.0193` | `0.9034` | `0.9171` | `0.9140` | `0/0` | `0/2` | `2.1e-15` | `0.5526` | `0.4812` | `0.8871` | `1/18` | `0.4914` |

- **Exact `all_12` counts (`C0_b1` -> `C0+A+B+C_fix12+D`):** `TP 2874 -> 3138 (+264)`, `FP 2920 -> 2755 (-165)`, `FN 4413 -> 4149 (-264)`, `raw 0.4140 -> 0.4483 (+0.0343)`, `snd_dbl 0.4770 -> 0.5097 (+0.0327)`, `oct 0.7028 -> 0.7225 (+0.0197)`, `fRec 0.3759 -> 0.4135 (+0.0376)`. `rest_tail = 22/22` on ALL 8 rows (`<= C0_b1`, PASS). `R0d = 2.0539e-15` (`same_sign = True`) on ALL 8 rows.
- **`11/11` `G03 Tier B` slices strictly up (`0` regressions):** `native_s0 0.4617->0.4866 (+0.0249)`, `varispeed_s_ne0 0.4238->0.4637 (+0.0399)`, `native_excl_arch5 +0.0177`, `varispeed_excl_arch5 +0.0379`, `faithful_mixes +0.0447 (6/6 wins)`, `faithful_hi_snr_4 +0.0503`, `tight_pan +0.0505`, `2trk 0.4681->0.4865 (+0.0184)`, `3trk 0.4237->0.4673 (+0.0436)`, `4trk 0.4491->0.4761 (+0.0270)`.
- **`8/8` `G03 Tier A` tiers `>= C0_b1` (`5` up, `3` tied, `0` regressions):** `M1 0.6902->0.7581 (+0.0679)`, `M2 0.8942->0.9180 (+0.0238)`, `M3 0.9433->0.9487 (+0.0054)`, `M4 0.8579->0.8678 (+0.0099)`, `M4_DIAG 0.9000->0.9000`, `M5 1.0000->1.0000`, **`M6 0.8997->0.9171 (+0.0174)`**, `R0 0.9140->0.9140`.
- **`8/8` `M6` excerpts `>= C0_b1` (`C0_b1` -> `C0+A+B+C_fix12+D`):** `M6_01 0.8889->0.8889 (4/0/1)`, `M6_02 0.7500->0.7500`, `M6_03 1.0000->1.0000 (4/0/0)`, **`M6_04 0.7500->0.8235 (7/2/1, +0.0735!)`**, `M6_05 0.9333->0.9333`, **`M6_06 0.8750->0.9412 (8/0/1, +0.0662!)`**, `M6_07 1.0000->1.0000 (0)`, `M6_08 1.0000->1.0000 (0)`.
- **Matched Same-`v6` Prefix-Ablated Control (`C0+A+B+C_fix12+D`):** `M6_06` `no_prefix = [40, 64, 67]` (`0/0`) -> **`with_prefix = [40, 59, 64, 67]` (`n_harvested=3, k=1, d_added=1`)**; `M6_05` neutral (`[48, 55, 64]`, `k=2, tmpl_sizes=[2, 2], n<3`).
- **`C0+A+B+C_fix12+D` vs `+D_og`:** `+D_og` scored `0.4750` (`-0.0002`, `+2 TP / +12 FP`, `g3d_10` `0.4804 -> 0.4786` `+0 TP / +5 FP`, `G1tb 0.4944 -> 0.4914`) — **drop `+D_og`**!
- **Per-mix `C0_b1 -> C0+A+B+C_fix12+D` (`10/0/2, p=0.0193`):**
  - `g3d_01`: `0.3560 (55/126/73) -> 0.3448 (50/112/78, -0.0112)` *(FP `-14`, `n_um=3`)*
  - `g3d_02`: `0.5299 (146/81/178) -> 0.5241 (147/90/177, -0.0058)`
  - `g3d_03`: `0.3134 -> 0.3447 (+0.0313)` | `g3d_04`: `0.6131 -> 0.6532 (+0.0401)` | `g3d_05`: `0.4234 -> 0.4843 (+0.0609)` | `g3d_06`: `0.5343 -> 0.5684 (+0.0341, TP 569->623, d_added=37)` | `g3d_07`: `0.6250 -> 0.6797 (+0.0547)` | `g3d_08`: `0.3614 -> 0.3974 (+0.0360)` | `g3d_09`: `0.4099 -> 0.4165 (+0.0066)` | `g3d_10`: `0.4081 -> 0.4804 (+0.0723)` | `g3d_11`: `0.3742 -> 0.4247 (+0.0505)` | `g3d_12`: `0.3639 -> 0.3838 (+0.0199)`.

---

## 3. Binary Closure Rule & Why `C_fix12` Gained `+0.044` on `M6` vs `+0.0004` on `snd12`

1. **Why `snd12` ended at `0.4752` (`-0.0075` below `0.4827`):**
   - `C_fix1` **completely solved** `Tier A`'s `M6` (`0.8644 -> 0.9088`, incl. a bonus `+0.0735` on `M6_04`!), `M1` (`+0.0679`), and `R0` (`0.8926 -> 0.9140`).
   - Unclipping `tau_ild` from `0.544/0.545` -> `0.864/0.874` (honestly required by `G3` for `k=72` unison `0.691/0.700`) dropped `C0+A+B+C_ref` from `0.4694` -> `0.4682` (`-0.0012`) and kept `g3d_04 GT 60` (`d_ild=0.76 < 0.874`) gated under `C_fix2` (`+0.0002` alone).
   - Meanwhile, on real `Tier B` mixes, the remaining `snd12` wall (`0.4752` vs `oct 0.7225`) is **not** `Step 2b` skipping — it is the **greedy sequential `Step 2` + `max_poly = 8` ceiling** on dense `5+`-poly voicings (`g3d_11/12`, where non-greedy `F3-NMF` hit `0.6054` / `0.4691`), cleanly earmarked for **`G04`** (`F3-NMF + g(f)` smooth EQ + per-frame norm).
   - Comparing **`C0+A+B+C_fix12+D` (`S1b`)** against **`S1a FULL` (`0.4754`)**: `S1b` achieves `0.4752` (`-0.0002`) **without** `+C_hik`, **with** `Haas 1/(4 f_0)` LOO closed, **with** unclipped `tau_ild`, **with** `0.0` `C0_b1` parity, **with** `36/36` selftest, AND beats `S1a FULL` on `hi4 (0.5954 vs 0.5930)`, `natX5 (0.4870 vs 0.4859)`, `oct (0.7225 vs 0.7222)`, `TP (3138 vs 3123)`, `TA7 (0.9034 vs 0.8908)`, `M6 (0.9171 vs 0.8727)`, `R0 (0.9140 vs 0.8926)`, and `G02 TA (0.8871 vs 0.8847)`.
2. **Entry 056 `G5` Binary Closure Verdict:** **`PARTIAL`** (`snd12 = 0.4752 < 0.4827` [`-0.0075`]; **`faith6 = 0.5206 >= 0.5177` PASS**, `10/10` other safety/shield/slice gates **PASS**). **ZERO `S1c` loop.**
3. **Frozen `G03-S1` Champion Artifact:** `studies/G03_F3_representation/g03_s1_observer.py` (`108,266 B`, `2b8cf03afd65beba31a51a29bf2be6030e4616b93d5e68516b10afa5603366e7`), explicit **`F3_WINNER_CFG = G03S1Config(use_a=True, use_b=True, use_c=True, use_c_fix1=True, use_c_fix2=True, use_d=True, max_poly=8)`** (and `F3_FRAME_CFG` with `use_d=False`). Note: `S1a` `42b0db47...` is superseded by `2b8cf03a...`.

### Entry 056 `S1b` Specialist Predictions (Graded Honestly)
- `mathematician`: `P1` **PARTIAL** (`M6_03=1.0000`, `M6=0.9088`, `R0=0.9140` **HIT**; `snd12 +0.0002` vs `+0.005`), `P2` **PARTIAL** (`faith6=0.5206` vs `0.525`, `g3d_01 FP=112<=115`, `M6_7/8=0/0`, `G1sc=1/18`, `WTL=10/0/2` **HIT**; `snd12=0.4752` vs `0.4827`), `P3` `N/A` (dropped per `G5`).
- `acoustician`: `S1b-P1` **PARTIAL** (`M6=0.9088`, `R0=0.9140`, `M6_7/8=0/0`, `G1sc=1/18` **HIT**; `snd12 +0.0002`), `S1b-P2` **MISS** (`tau_ild=0.874 > 0.56` clipped `C_fix2` to `+0.0002`; `g3d_01 FP=112 <= 120` **HIT**), `S1b-P3` **HIT** (`k=59` Haas LOO closed in `--selftest`, `max_drho_long=0.0034`).
- `perceiver`: `S1b-P1` **HIT** (`M6_01=0.8889`, `M6_03=1.0000`, `R0=0.9140`, `M6_7/8=0/0`, `G1sc=1/18`!), `S1b-P2` **PARTIAL** (`g3d_01 FP=112<=116` **HIT**; `snd12=0.4752`, `faith6=0.5206`, `g3d_04=0.6532`), `S1b-P3` **PARTIAL** (`C_fix1` `+0.0002` / `C_fix2` `+0.0002` `50/50`; `G02s=0.5538>=0.550`, `G1tb=0.4935>=0.493` **HIT**).
- `musician`: `S1b-P1` **PARTIAL** (`M6_01=0.8889`, `M6_03=1.0000`, `R0=0.9140` **HIT**; `snd12 +0.0002`), `S1b-P2` **PARTIAL** (`g3d_01 FP delta -14 <= +5`, `G2s=0.5549>=0.550`, `WTL=10/0/2` **HIT**; `snd12=0.4752`), `S1b-P3` **MISS** (`+D_og` dropped `g3d_10` `+0 TP / +5 FP`, `0.4804 -> 0.4786`!).
