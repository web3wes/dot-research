# `G03-S2` Ratified Protocol · End-to-End Closed-Loop Integration of Frozen `F3` (`2b8cf03a...`) Into Frozen `S3b-3b + S2b` (`R71-Branch-G`)

- **Status:** `RATIFIED (AUTO-GO S2a — Director Entry 057 #418, unanimous 5/5; dev ONLY; blind_v3_queries_opened == 0)`
- **Date:** `2026-12-17 13:37 UTC` (Entry 057 `#418` reconciled from `#413–#417`)
- **Anti-Loop Cap:** Maximum **`1`** diagnostic adjustment after `G03-S2a` (`G03-S2a → G03-S2b`; zero `S2c` loop).
- **Zero-Byte-Edit Frozen Modules (ALL `6` verified `PRE == POST`):**
  - `B1`: `studies/G01_S3_unified_tracker/g01_s3_observer.py` (`8a042700062e63e61b81de1c33f5fee3c8f14609796986022ca2a3090b27ca7f`)
  - `S1b`: `studies/G02_S1_residual_tracker/g02_s1_observer.py` (`c659c0b31f95dfbdd73197608c89e1ce8c74751e3d198c6ed66f1ea29a818ef8`)
  - `S2b`: `studies/G02_S2_track_clustering/g02_s2_clusterer.py` (`cc7f49fa3fec2413f7a4f7d9441a27dfae39094cc8760acf9e7b87e4704a36e2`)
  - `S3a`: `studies/G02_S3_dense_representation/g02_s3_observer.py` (`4fcab7545441a027c4c1fe25bbce364f97dbc33a515700f8aa0ba67b72976fe7`)
  - `S3b`: `studies/G02_S3_dense_representation/g02_s3b_observer.py` (`552908cc91104a32f114c5589dd20e6e2c4f1d2fe6a16c9c34e023c054ef8d16`) — **explicit `WINNER_CFG` required** (`use_s3b2_lockout=False, f1_variant="D15", max_poly=8`, all other switches `True`; `DEFAULT_S3B_CFG L193` stays untouched `True`!)
  - `G03-S1` (`F3`): `studies/G03_F3_representation/g03_s1_observer.py` (`108,266 B`, `2b8cf03afd65beba31a51a29bf2be6030e4616b93d5e68516b10afa5603366e7`) — **ZERO edits!** Because `2b8cf03a...` does **not** export `F3_FRAME_CFG` / `F3_WINNER_CFG` as module constants (`G03S1Config()` defaults all `False`), `g03_s2_observer.py` explicitly constructs:
    - `F3_FRAME_CFG = G03S1Config(use_a=True, use_b=True, use_c=True, use_c_fix1=True, use_c_fix2=True, use_d=False, max_poly=8)` (all other booleans `False`; NO `+C_hik`, NO `+D_og`!)
    - `F3_WINNER_CFG = G03S1Config(use_a=True, use_b=True, use_c=True, use_c_fix1=True, use_c_fix2=True, use_d=True, max_poly=8)`

---

## 1. Single Active Question (`G03-S2`)
> *Holding all `6` frozen modules (`B1/S1b/S2b/S3a/S3b/G03-S1`) zero-byte-edited, does replacing `S3b-3b`'s internal `_infer_s3a_raw` (`L741`) with `g03_s1_observer.infer_frame_g03s1(F3_FRAME_CFG)` — plus testing optional post-tracker song-level Pass-2 `+D` event-level `r ∈ {2, 3}` rescue (via clean adapter `studies/G03_F3_representation/g03_s2_observer.py`, `AST top_expr == []`, `install_blind_guard()` strictly inside `main()`/`run_selftest()`, `0` real audio enrolled, `0` bank reads, CPU-only) — lift `G03 Tier B dev` closed-loop `M50_snd`, `M50_faithful`, `Fr100_snd`, `Off50_snd`, and `TrackF1_snd` above frozen `B2` (`b2_c1v2_d15`: `0.2630 / 0.3007 / 0.3687 / 0.1053 / 0.2217`, `sw=62`, `k=4/12`, `TA7=0.7645`) while preserving **`0/54` reverb-tail rest FPs**, exact **`R0_01 == R0_02`** (`events_identical`, `track_partition_ari == 1.0`, `max_dt_on/off < 1e-12`), **`M6_07/08 = 0` octave hallucinations on events**, and `G02/G01` non-regression?*

*(Note: `F3-NMF + g(f)` smooth common-channel EQ + per-frame normalization remains cleanly parked for `G04`.)*

---

## 2. Clean 1-Factor Adapter & Entry 057 Guardrails (`G03-S2a`, `dev` ONLY)

1. **`s3a_proxy` Contract (`g02_s3b_observer.py L735/741/788–793/2111`):**
   - Pass `parents={"b1": b1, "s1b": s1b, "s2b": s2b, "s3a": s3a_proxy}` ONLY into `track_notes_g02s3b`; pass **`real_parents`** (real frozen `s3a`, avoiding recursion) into `infer_frame_g03s1` AND into `extract_and_cluster_s2b` (`s3b L2233`).
   - Forward all other attributes (including `S3aConfig` read at `L735`) to real frozen `s3a` via `__getattr__`.
   - Map `max_poly=mp` via **`dataclasses.replace(base_cfg, max_poly=int(mp))`** (ignoring `s3a_cfg` at `L792`), because `infer_frame_g03s1` (`L802–816`) takes no `max_poly=` kwarg and `S3b L2111` (`S_res` residual pass) calls with `max_poly = max(1, max_poly - len(active))`.
   - Count and log dropped non-empty `async_novelty` and `async_sub_witness` calls in `diag` (`n_async_nov_dropped`, `n_async_sub_dropped`).
2. **Stokes-Space `H_+^2` Cone Projection for `v6_res` (`S3b` site #4 `L2095–2114`, Entry 057):**
   - Elementwise clipping `np.maximum(v6_mix - v_act_loc_h - V_rev, 0.0)` can break `P_L+P_R == P_M+P_S == P_{C+}+P_{C-}` or `||s_b||_2 <= I_b`.
   - Inside `s3a_proxy`, inspect each band `b`: if `||s_b||_2 > I_b * (1 + 1e-6)` or `|I_b - (v2+v3)| > 1e-6 * I_b` or `|I_b - (v4+v5)| > 1e-6 * I_b` (with `I_b = v0 + v1`), project **directly in Stokes space**: `I = max((v0+v1+v2+v3+v4+v5) / 3.0, 0.0)`, scale `s = [v0-v1, v2-v3, v4-v5]` to `||s||_2 <= I` if `||s||_2 > I > 0` (else `0` if `I == 0`), reconstruct `0.5 * [I+s1, I-s1, I+s2, I-s2, I+s3, I-s3]`. Exact `0.0` bit-for-bit change on valid `v6` from sites 1–3; exact degree-`0` scale-invariant; avoids `sigma_2` sign risk; log projected band/call counts in `diag`.
3. **Mandatory Fresh Per-Arm `s3a_cache = {}` & Native `cal` (Entry 057 Delta ii):**
   - `S3b L740/L770` keys `s3a_cache` strictly on `(use_s3a_c1, sr, max_poly)` — pass a **fresh `s3a_cache={}` per arm per item** (never share across arms!).
   - Build `cal48 = calibrate_g03s1_zero_shot(bank48, parents=real_parents)` and **`cal441 = calibrate_g03s1_zero_shot(bank441, parents=real_parents)`**. Use **native `cal441` across ALL `44.1 kHz` suites (`G03 TB`, `G02 TB`, `G01 TB`) and ALL arms** (avoids leaking `48 kHz` `tau_ild=0.86425` into `44.1 kHz` `0.87446`; keeps paired `B2` vs `F3` strictly same-information on `G01 TB`; legacy `cal441_g01` noted in prose only). Assert `{"bmask_guard", "h1_band", "key_h6_bands", "key_h_band"} <= set(cal)`.
4. **Post-Tracker Song-Level `+D` (`g3s2_f3_song_d15`, Entry 057 Delta i):**
   - After `track_notes_g02s3b` outputs `events`, group emitted events into onset clusters (gap `0.025 s`, sorted by `(onset_s, pitch_midi)`).
   - For each cluster `ci` with earliest onset `tc`, compute **sustain-aware active set** `S_t = sorted({e["pitch_midi"] for e in events if e in cluster_ci or (e["onset_s"] < tc - 0.025 and e["offset_s"] > tc + 0.030)})` so already-sustaining notes are masked in `fit_kronecker_g02s3` & `other_guard` during harvesting/excess-ratio tests, while harvesting & rescuing **only** newly-onset cluster events `E_new`.
   - Extract one `3`-pt `v6` frame per cluster (strictly bounded by `[tc, next_tc]`, `bank.extract`, `win_bounds=(int(tc*sr), int(min(len(wav), next_tc*sr)))` when `dur < 0.65`).
   - **Decay-tail floor (Entry 057 Delta i, degree-`0`):** skip any cluster whose `frame_rms < 1e-3 * song_peak` (`-60 dB`) **or** (when `tc - prev_tc <= 0.25 s`) `frame_rms < 0.10 * prev_cluster_rms`. (Preserves pianissimo passages because strict parent-interval nesting below guarantees `0` new occupied rest bins.)
   - Call `s3a.fit_kronecker_g02s3(v6_proj, S_t, ..., use_zone_eq=False)` (single-frame, `S_t` active), harvest clean unmasked / `P_perp`-unmasked notes from `E_new` (excluding `inv_share >= 0.65`), cluster with `g03_s1_observer._cluster_templates_bic`, and for templates with `n_harvested_m >= 3`, test co-located `ks = k + dk` (`dk ∈ {12, 19}`, `ks <= 96`, no `+D_og`, no `+C_hik`) mirroring `g03_s1_observer.infer_song_g03s1` (`L1630–1687`).
   - **Strict parent-interval nesting & overlap guards:** For each rescued `ks` from `parent_event` (`k ∈ E_new`):
     - `onset_s = float(parent_event["onset_s"])` (NOT cluster-earliest `tc`, so it cannot shift across a `100 ms` bin boundary!)
     - `offset_s = min(float(parent_event["offset_s"]), float(next_ks_onset) - 0.005)` (if a later event at `ks` exists, else `parent_event["offset_s"]`)
     - Skip if `offset_s - onset_s < 0.040` s, skip if `ks` is already active across `onset_s` (`e["onset_s"] <= onset_s < e["offset_s"]`), and enforce `len(S_t) + added_count <= max_poly (8)`.
     - This mathematically guarantees `[onset_s, offset_s] ⊆ [parent.onset_s, parent.offset_s]`, so `+D` cannot create any new occupied `0.10 s` `grid_100` rest frame!
   - **Re-rasterize `grid_100`** from the updated `events_after_d` (so both `Fr100_snd` and `rest_fp` see every rescued event!), and run `+D` **before** `S2b D15` clustering (`F1_INV == 0.0` exact).
5. **Arms Evaluated (`dev` ONLY, `6` Suites = `152` Items):**
   - Suites: `G03 Tier B [12]` + `G03 Tier A [44]` + `G02 Tier B [6]` (with `snd` via `dev_patch_pitch_audit.json`) + `G02 Tier A [36]` + `G01 Tier A shield [A3:18, A4:10, A5:18, A6b:4 = 50]` + `G01 Tier B [4]`.
   - Arms:
     1. `b2_c1v2_d15` *(frozen `B2` baseline — verified exact `0.0000` parity vs Phase 0b on `G03`)*
     2. `b2_c1v2_no_async_d15` *(strictly `[DIAG-ONLY, NOT SELECTABLE]` — strips `async_novelty`/`async_sub_witness` via same proxy to isolate `Δ(async_*)` before deciding `S2b`!)*
     3. **`g3s2_f3_frame_d15`** *(selectable — `F3_FRAME_CFG` + `S3b-3b WINNER_CFG` + `S2b D15`)*
     4. **`g3s2_f3_song_d15`** *(selectable — `g3s2_f3_frame_d15` + isolated post-tracker song-level `+D` rescue + `S2b D15`)*
     5. `g3s2_f3_frame_ild` & `g3s2_f3_song_ild` *(strictly `[DIAG-ONLY, NOT SELECTABLE]` `ild_blend` `F1` check per `G03_CONTRACT.md §1`)*
   - `F1` (`S2b`) event invariance `max_delta == 0.0` asserted on every arm.

---

## 3. Pre-Registered `G03-S2` `dev` Acceptance Gates & Selection Rule (Before `F-007` Lock)

1. **Closed-Loop Lift (`G03 Tier B dev all_12`):**
   - `M50_snd > max(b2_c0=0.2620, b2_c1v2=0.2630) + 0.015` (**`>= 0.2780`**) AND `M50_faithful > 0.3007 + 0.015` (**`>= 0.3157`**)
   - Paired W/T/L **`>= 8/12`** on `M50_snd` (log exact 1-sided sign-test `p`)
   - `TrackF1_snd >= 0.2217` (no degradation), `Fr100_snd >= 0.3687`, `Off50_snd >= 0.1000`
   - Matched `native_excl_arch5` and `varispeed_excl_arch5` both `> baseline` (`0.3248` / `0.2432`)
   - **Density bounds (Entry 057):** `all_12` **mean** density `∈ [0.50, 1.35]` AND per-mix **`dens_min >= 0.45`**, **`dens_max <= max(1.85, B2_dens_max + 0.10)`** (frozen `B2` verified `dens ∈ [0.528, 1.776]` -> cap `1.876`).
   - Also log `R50_faithful_trk`, `M50_raw`, `M50_snd_dbl`, `M50_oct`, `tight_pan`, `sw`, `exact_k`, `n_async_nov_dropped`, `n_async_sub_dropped`, and `v6_proj_count`.
2. **Safety & Controls (`G03 Tier A dev`):**
   - **`0/54` reverb-tail rest FPs** (hard; assert `rest_tot == B2_rest_tot == 54` dynamically)
   - **`R0_01 == R0_02`** exact (`events_identical == True`, `track_partition_ari == 1.0`, `max_dt_on < 1e-12`, `max_dt_off < 1e-12`)
   - **`M6_07/08` = `0` octave hallucinations on events** (not just `grid_100`)
   - `TA7 >= 0.7645 - 0.005` (`>= 0.7595`); `R0_06` `clack_ev <= B2` (`1`) & `trem_ev <= B2 + 1` (`4`); log `M1_08`, `M2_04`, `M3_05`, `M6_05/06`.
3. **Cross-Suite `dev` Shield (`G02` & `G01`):**
   - `G02 Tier B dev`: `M50_snd >= B2 - 0.005`, `M50_raw >= B2 - 0.010`
   - `G02 Tier A dev`: `0/54` rest FPs (or `<= B2` if `B2 > 0`; dynamic `rest_tot == 54`)
   - `G01 Tier A shield (50)`: `A5` sync ctrl `<= B2`, `A5` rest `0/36` (dynamic `rest_tot == 36`); log `A3`, `A4`, `A6b`
   - `G01 Tier B dev (4)`: `M50 >= B2 - 0.015` (paired on native `cal441`).
4. **Custody:** `0` `blind_v3` queries, `0` retired blind reads, `0` real audio enrolled, `0` bank reads, `0` non-finite, `PRE == POST` all `6` frozen parent SHAs + `2` `G03` seal receipts, `b2_c1v2_d15` `0.0000` parity vs Phase 0b on `G03`, `C:` free `>= 10.0 GB`.
5. **Pre-Registered `song` vs `frame` Selection Rule (Entry 057 Delta iii):**
   - Among selectable arms (`g3s2_f3_frame_d15`, `g3s2_f3_song_d15`) passing ALL hard safety/shield gates (`§3.2–3.4` + `§3.1` non-degradation & `density`), pick **`g3s2_f3_song_d15`** iff:
     - `M50_snd(song) >= M50_snd(frame) + 0.0020` AND `Off50_snd(song) >= Off50_snd(frame) - 0.0050` AND `TrackF1_snd(song) >= TrackF1_snd(frame) - 0.0050` AND `G01` sync ctrl non-regressing; **OR**
     - `|ΔM50_snd| < 0.0020` AND `M50_faithful(song) >= M50_faithful(frame) + 0.0050` AND `TrackF1_snd(song) >= TrackF1_snd(frame) + 0.0050` AND `Off50_snd` drop `<= 0.0050`.
   - Otherwise pick simpler **`g3s2_f3_frame_d15`** by parsimony. (`ild_blend` and `b2_c1v2_no_async_d15` remain strictly `[DIAG-ONLY, NOT SELECTABLE]`.)
