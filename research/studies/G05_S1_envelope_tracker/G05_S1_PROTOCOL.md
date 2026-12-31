# `G05-S1` Protocol · Dual-Regime Envelope Tracker (`R71-Branch-G`, `dev` ONLY)

- **Status:** `v1.1 — ALL 5/5 SPECIALIST & CUSTODIAN BLOCKERS & NITS (#615–#619) FOLDED; SUBMITTED FOR INDEPENDENT ENTRY 075 GATE (NO G05 OBSERVER CODE WRITTEN UNTIL ENTRY 075 GO; 0 blind_v5 QUERIES)`
- **Date:** `2026-12-18 UTC`
- **Changelog `v1.0 -> v1.1`:** Folded `[P-B1..B2]`, `[Mu-B1..B2]`, `[M-B1..B2]`, `[A-B1..B2]` plus nits `[P-N1..N5]`, `[Mu-N1..N5]`, `[C-N1..N4]`, `[M-N1..N10]`, `[A-N1..N7]` from `#615–#619` (`A1b` active-restrike branch moved above `L286` `dt > 0.62`, `Optional[float] = None` fail-safe for `p_h1_post/pre`, `Step 5B` `t_pe/t_pl/diag_out=diag` wiring, `Step 7b/8` `or use_a1b_tail_veto` guard, resolved `h1_peak` note; `A1a` explicit `cd_h1_k` in unguarded `else:`, `max(p1_pre, floor_hom)`, dynamic `dt_mid`, `n_a1a_tail_blocked` counter; `A2a` dual fallback `s50_hit=False` at `g02_s3b:L470` & `L512`, `res_idx_sub_set`, fixed `if/else` `cand` clamp, exact Hann step floors; `A2b` `fl_p`/`sqrt(fl_p)` floors, `i_hard_right`, `_interp_cross`, `>= 0.0` clamp; `A3` `not (use_r3_swell and use_a3_vib_bridge)` guard, explicit `pk_pf/pk_h1`, `L <-> R` invariance/equivariance wording; `T1.1/T1.5` & `43+` `PRE == POST` & `--out-dir` custody hardening; `P10` `0.0280 -> 0.0278`, `PARTIAL` rubric clarity, `P11`/`P12`/`L131`/`L135`/`L41` precision, and `g5d_12` `Drums/Perc 3` `G06` hygiene note).
- **Authority:** `GOAL.md` v1.2.0, `RESEARCH_GOAL.md` v1.2.1, `EVIDENCE_PRESERVATION.md`, `CUSTODIAN_PROTOCOL.md`, `G05_CONTRACT.md` (`v1.1`, `35,782 B`, `74fc4e110aa17d5ee39bc4bc6e497e1f522aa940bdb25ee2cf2a0a272bc95368`), `G05_POOL_EXPANSION_PLAN.md` (`v1.1`, `25,326 B`, `e8c286e94167c4afb9a339712c83dd7c8bba0aaaa7d3acab7f46804e3974ea61`), Entry 073 (`#581`), Entry 074 (`#600`, `D-E074-3` requiring mandatory Entry 075 gate before writing any `G05` observer code), Entry 074b (`#609`, `d07cbb1a143800dbfa347961cbca812039476b93b70c3c05ca134635927d8967`), Custodian Seal (`#611`, `CUSTODY CLEAR`), `G05_PHASE0B_REPORT.md` (`27,325 B`, `595ec5fa31c975eaf6082cfcf7d8114d3cc59fd774b1b245d1ba1fbba40febda`), and **Standing Autonomous Authorization** (`#386` / Entry 054 `#393`).
- **Anti-Loop Cap:** Strictly **`1`** adjustment after `G05-S1a` (`G05-S1a -> G05-S1b`; **ZERO `S1c` loop**).
- **Incumbent Champion (`B3` — Zero-Byte-Edit):** `arm5_g04_s3b_b2_b1_d15` in `studies/G04_S3_integration/g04_s3_observer.py` (`90,470 B`, `1,704 L`, `18acc5dff05902c0078efe1f26f4da688c7478ae2b7024c557bde4119afd7683`).
- **All `10/10` Zero-Byte-Edit Frozen Observer Modules (NEVER EDIT — verified `PRE == POST`):**
  1. `B1`: `studies/G01_S3_unified_tracker/g01_s3_observer.py` (`8a042700062e63e61b81de1c33f5fee3c8f14609796986022ca2a3090b27ca7f`)
  2. `S1b`: `studies/G02_S1_residual_tracker/g02_s1_observer.py` (`c659c0b31f95dfbdd73197608c89e1ce8c74751e3d198c6ed66f1ea29a818ef8`)
  3. `S2b`: `studies/G02_S2_track_clustering/g02_s2_clusterer.py` (`cc7f49fa3fec2413f7a4f7d9441a27dfae39094cc8760acf9e7b87e4704a36e2`)
  4. `S3a`: `studies/G02_S3_dense_representation/g02_s3_observer.py` (`4fcab7545441a027c4c1fe25bbce364f97dbc33a515700f8aa0ba67b72976fe7`)
  5. `B2`: `studies/G02_S3_dense_representation/g02_s3b_observer.py` (`552908cc91104a32f114c5589dd20e6e2c4f1d2fe6a16c9c34e023c054ef8d16`)
  6. `G03_S1`: `studies/G03_F3_representation/g03_s1_observer.py` (`2b8cf03afd65beba31a51a29bf2be6030e4616b93d5e68516b10afa5603366e7`)
  7. `G03_S2`: `studies/G03_F3_representation/g03_s2_observer.py` (`cf905d6e3500aee690847aa878335b3ae88919eb60bcf79e2214e5e13e661154`)
  8. `G04_S1`: `studies/G04_S1_tracker_chassis/g04_s1_observer.py` (`d5ca22ddf017f5e40de896f02565492bf56a0d4c20d3f860ca282586c024c5c7`)
  9. `G04_S2`: `studies/G04_S2_representation/g04_s2_observer.py` (`0a5517d3266b8f571e697e57b73781ed83a30e0c53f8b68e5c1757973bf36eca`)
  10. `G04_S3` (`B3`): `studies/G04_S3_integration/g04_s3_observer.py` (`18acc5dff05902c0078efe1f26f4da688c7478ae2b7024c557bde4119afd7683`)
- **Mandatory Quintuple Caller Guard:** `WINNER_S3B_CFG` + `G04_S1_CORE_12` + `G04_S2_SKIRT` + `G04_S3_B2_B1` + explicit `G05S1Config` (reject `None` or mismatched flags), plus fresh `s3a_cache={}` per `(song, arm)` and `proxy_cache=None` structurally on blind.
- **New Files (created strictly AFTER Entry 075 `GO`, strictly inside `studies/G05_S1_envelope_tracker/`):**
  - `g05_s1_observer.py` (`AST top_expr == []`, `install_blind_guard()` strictly inside `main()` / `run_selftest()`, `0` private-directory literals, `allow_pickle=False`, CPU-only, `0` real audio enrolled, `0` bank reads, strictly degree-`0` gain-invariant, `L <-> R` equivariant, `proxy_cache=None` default on all entrypoints so blind callers cannot inadvertently enable it, `>= 24` deterministic `--selftest` unit tests).
  - `eval_g05_s1.py` (`dev` ONLY, `0` `blind_v5` queries, `--out-dir` restricted strictly inside `studies/G05_S1_envelope_tracker/` rejecting `blind` / private tokens, reuses `benchmarks/G05/eval_g05_dev.py` `78290505...` scoring & full `FORBIDDEN_DEV` audit hook, skips slow `min_run` oracle re-extraction using pre-verified saved Phase 0b baseline files [`05325453...`, `1ab1bbcb...`, `071c8a4b...`, JSON strict `parse_constant`, `.npz` `allow_pickle=False`], runs full `42`-mix cross-suite `dev` shield ON by default [`365` items], enables Tier 1 `dev`-only bit-identical `T1.1` `fe`/`fe10` sharing [read-only `writeable=False` or copied, strictly per-song in memory] & `T1.5` `proxy_cache` [strictly per-song in memory, never across songs or persisted to disk; exports top-level `n_proxy_cache_hits_by_arm` for all `8/8` arms], verifies `43+` `PRE == POST` SHAs [`38` `eval_g05_dev.py` entries + `eval_g05_s1.py` + `g05_s1_observer.py` + loaded Phase 0b files], and asserts fail-closed `tier_{a,b}_g05_blind_seal_receipt.json` [`ed1ddc58...`, `a792e522...`, default `-1`, `blind_v5_queries_opened == 0`, `permanently_retired is False`]).
- **Execution Environment & Custody:** `CUDA_VISIBLE_DEVICES=""`, `DISABLE_GPU_DSP="1"`, all `6` BLAS/OMP thread vars `"1"`, `python -I -B` (`assert __debug__`), `C:` free `>= 10.0 GB` (`84.59 GB` dec), `r71-branch-g @ 3775283`, `dot-workspace @ 2a975b4`, encrypted vault verified (`#613`), ALL `4` prior blind splits (`G01–G04`) + `G05 blind_v5` permanently blocked in `FORBIDDEN_DEV`.

---

## 1. Single Active Question (`G05-S1`)

> *Holding ALL `10/10` frozen observer modules zero-byte-edited, holding `F3-Kron skirt` (`G04-S2`) frame scoring and `S2b D15` clustering fixed, and starting from frozen incumbent `B3` (`G05 TB dev all_12 M50_snd = 0.2143`, `Fr100_snd = 0.3641`, `TF1_snd = 0.1696`, `idsw/tp60 = 0.1902`, `TA9 = 0.8300`, `sweep = 7/468`), do isolated, strictly degree-`0` gain-invariant, `L <-> R`-equivariant dual-regime envelope-tracker repairs inside `studies/G05_S1_envelope_tracker/g05_s1_observer.py` — `S1-A1a` (expected-decay log-power innovation onset-in-tail trigger), `S1-A1b` (`H1`-falling post-close/active tail-retrigger veto), `S1-A2a` (`P_tot H1` slow-rise backtracking strictly on `anchor_onset_10ms` fallback), `S1-A2b` (`fe10` first-local-peak `rt_20_80` slow-rise fallback), and `S1-A3` (trough-energy + `H1` `TBCR`-conditioned `5–140 ms` same- and cross-track vibrato gap bridge) — reduce `B3`'s `1.94×` slow-attack gap (`0.1458` vs `0.2828`), Mode B tail-masking/retrigger errors, and cross-track vibrato chatter (`M4_03` `0/4 -> 0/0`, `TB dev` `151` `gap <= 200 ms` pairs), lifting `G05 TB dev` `M50_snd` / `TF1_snd` / `TA9` without regressing `M7_06` (`6/6`), rest traps (`0/35`, `0/51`), `reverb_sweep` (`<= 7/468`), `R0_06` multi-shift (`max_trem_ev <= 3`), `M6_07/08/M7_08` (`0/0/0`), `M8_09` upper-octave recall (`4/4`), or the full `42`-mix cross-suite `dev` shield (`G05..G01`)?*

---

## 2. Primary Diagnostic Evidence (Verified Pre-Protocol on `G05 dev` ONLY)

Every figure below comes from executed read-only instrumentation of `G05 Phase 0b` (`g05_dev_baseline_events.json` `1ab1bbcb...`, `g05_dev_baseline_results.json` `05325453...`, `0` `blind_v5` reads):

1. **Mode B · Expected-decay innovation (`S1-A1a`) & `H1`-falling tail-retrigger veto (`S1-A1b`):**
   - *Missed GT onset funnel (`±40 ms` of `gt_on`, `B3` misses with `tb1 >= 6 dB` & `j_flat < 3 dB`):* rises from `4/84` (`4.8%`) on crisp-short `g5d_01` (`rel = 57.5 ms`) to `41/160` (`25.6%`) on `g5d_04`, `81/165` (`49.1%`) on `g5d_06`, and `106/187` (`56.7%`) on `g5d_12` (`rel = 377–400 ms`; note `g5d_12` contains `t2 surge:Drums/Perc 3`, an unpitched patch queued for `G06` `HAZARDOUS_SUBSTRS`, and `t1 ViolinEnsSusVib` with weak `H1`, `P(+12)-P(0) = +18.98 dB` — both kept frozen in `G05 dev` and logged for interpretation). On decaying bands (`5`-hop OLS slope `<= -0.25 dB/hop`, `134` notes across `g5d_03/04/06/10/12`), `innov_db >= 5.0 dB & cd_h1 >= 0.25` recovers **`45/134`** (`g5d_04: 5, g5d_06: 12, g5d_03: 4, g5d_10: 8, g5d_12: 16`) vs `7/558` (`1.25%`) raw rest frames on `R0_03/04/M7_09` *before* `is_disc`, `V_rev`, `dop1 >= 0.65`, `p1_post >= 0.95 * p1_pre`, and `_is_decaying_tail_blocked` filtering.
   - *`H1`-falling tail-retrigger FPs:* On `M8_03` (`10/10` GT found, `3` FPs) and `M8_04` (`12/12` GT found, `2` FPs), **all `5/5` FPs** re-fired `0–453 ms` after close when a different note entered, with **`h1_post / h1_pre <= 0.71`** and **`h1_post / h1_peak <= 0.063`** (`M8_03 p=34@0.89: 0.57 / 0.052`, `p=34@1.423: 0.61 / 0.027`, `p=63@1.637: 0.33 / 0.063`; `M8_04 p=47@1.93: 0.71 / 0.048`, `p=47@2.21: 0.59 / 0.052`), despite broadband `P_fast` jumps of `+3.4 to +10.4 dB` and `dop = 0.97–1.00`. Across all `12` `G05 TB dev` mixes, `h1_post < 0.85 * h1_pre & h1_post <= 0.12 * h1_peak & dt <= 0.62 s` removes **`18 FP` and `0 TP`** (`0.25` threshold: `27 FP / 1 TP`).
2. **Mode A · Slow-attack lag (`S1-A2a` vs `S1-A2b`):**
   - `crisp_atk_F` lags severely: `g5d_02` (`atk = 55.0 / 117.5 ms`) hits `Fr100 = 0.5700 > oracle 0.4836` yet `M50 = 0.0139` (`1/80` TP; `medSl = +138.6 ms` across `±350 ms` greedy matches vs JSON `lag250_sgn_p50_ms = +119.85 ms` across `±250 ms`); `g5d_07` (`atk = 69.3 / 88.2 ms`) hits `M50 = 0.0529` (`6/78` TP, `+50..100 ms = 15`, `medSl = +75.3 ms`). Across all `12` mixes: `346` in `±50 ms`, **`113`** in `(+50, +250] ms` (`50 + 30 + 33`).
   - *Code root cause (`g02_s3b_observer.py:L283–514`):* `anchor_onset_10ms` returns a fallback (`t_det`) at `L470` (`chosen_res is None`) or `L512` (`tau_50 is None`) whenever `amp` is still rising at `wpk_hi = t_det + 0.140` or `rt_20_80 > rt_max` (`0.030 s` `short`, `0.055 s` `mid`). Exact `48 kHz` Hann coherent-step rise floors (`g01_s3:L180–192`): `short (46 ms)`: `rt20_80 = 15.1 ms, t10 = -11.1 ms`; `mid (140 ms)`: `45.9 ms, t10 = -33.7 ms`; `low (350 ms)`: `114.6 ms, t10 = -84.4 ms`; `sub (600 ms)`: `196.5 ms, t10 = -144.6 ms`. On `M8_01/02`, `16/16` notes land on the raw `20 ms` grid; on `g5d_02`, `15/25`; on `g5d_07`, `20/25`.
   - *Negative-control probe lessons:* (a) Un-gated `fe10` `tau_10` hurt `g5d_01` (`51 -> 40`) because `mid (140 ms)` Hann pre-ringing shifts `tau_10` `-50 ms` early and `argmax(+280 ms)` jumps onto later notes; (b) un-gated `P_tot H1` jumped `g5d_02` `1 -> 9 (+8)` but over-pulled `g5d_06` (`53 -> 28`) and `M8_01` (`7 -> 3`) when overriding `s50`-snapped crisp notes; (c) strictly gating `P_tot H1` on `s50 is None` (`is_grid`), `rname != "sub"`, `sf_tot[t] < 0.25–0.35`, smooth monotonic rise (`span >= 8`, `ra >= 4.0`, `rb >= 3.0`, `max_hop_jump < 4.5 dB`), and modest `-4.0 dB` pullback (`<= 80 ms`) holds `g5d_01 (+0)`, `g5d_06 (+0)` while lifting `g5d_02 (+2)` and `M8 (+1)` across the full plateau `mp ∈ {0.06, 0.08, 0.12}`. Both `S1-A2a` (`P_tot H1`) and `S1-A2b` (`fe10` first-local-peak `rt_20_80`) are included as separate single-factor arms; note `sub` bass (`g5d_07` `MIDI 27–32`) is intentionally excluded from `S1-A2a` because its long STFT window masks sub-`100 ms` steps.
3. **Vibrato & early-blip hysteresis (`S1-A3`):**
   - `B3` runs with `G04_S1_CORE_12.use_r3_swell = False` (`g04_s1_observer.py:L76`, passed at `eval_g05_dev.py:L224`). Even with legacy `R3b` enabled (`g04_s1_observer.py:L181–244`), `R3b` stops at `60 ms` and requires `cd_max < 0.30` — which vibrato violates (`cd = 0.63–0.72` on `M4_03`).
   - *Measured gap-trough physics (`5–180 ms`, `110` `TB dev` gaps + `TA` probes):*
     - `M4_03` (`4` cross-track gaps `40/120/80/40 ms`): `sf = 0.07–0.14`, `cd = 0.63–0.72`, `pf/pk = 0.615–0.784`, `h1/pk = 0.617–0.867`, `tb1 = +14.3..+15.5 dB`.
     - `M7_05` (`1` gap `40 ms`): `sf = 0.15`, `cd = 0.20`, `pf/pk = 0.529`, `h1/pk = 0.555`, `tb1 = +21.9 dB`.
     - `M8_01` (`2` early-blip gaps `60/40 ms`): `sf = 0.15–0.30`, `pf/pk = 0.819–0.953`, `h1/pk = 1.000`, `tb1 = +10.2..+12.6 dB`.
     - `R0_06` (`1` tremolo gap `60 ms`): `sf = 0.48`, `pf/pk = 0.056`, `h1/pk = 0.356`, `tb1 = +10.8 dB`.
     - **`M7_06` (`1` silent restrike gap `24.4 ms`, protected):** **`sf = 0.90`, `cd = 1.02`, `pf/pk = 0.001`, `h1/pk = 0.097`, `tb1 = +3.2 dB`**.
     - `TB dev` medians (`n = 110`): `FRAG (51)`: `sf = 0.38, pf/pk = 0.483, h1/pk = 0.910, tb1 = +13.0 dB`; `FP (40)`: `sf = 0.49, pf/pk = 0.317, h1/pk = 0.977, tb1 = +6.4 dB`; `TRUE_ON (19)`: `sf = 0.60, pf/pk = 0.150, h1/pk = 0.103, tb1 = +2.8 dB`.
   - At `gap ∈ [0.005, 0.140] s`, `sf < 0.40`, `pf/pk >= 0.35`, `h1/pk >= 0.40`, `tb1 >= 8.0 dB`: **`16 FRAG + 4 FP = 20` merged on `TB dev` with `0` `TRUE_ON` lost**, plus **`4/4` `M4_03`**, **`1/1` `M7_05`**, **`2/2` `M8_01`**, while **`M7_06` fails all `4` checks (`6/6` preserved)** and `0.0 ms` restrike snaps are excluded by `gap >= 0.005`.

---

## 3. Isolated `G05-S1a` Arms (`8` Arms; Exact Pinned Specifications)

Compiled from inspected frozen `g04_s3_observer.py` (`_get_track_notes_g04s3`) / `g04_s1_observer.py` via verified single-match `_replace_once` patches (exact `0.0` parity when all `G05S1Config` flags are `False`). `G05S1Config` (frozen dataclass, all defaults `False`):
`use_a1a_innov`, `use_a1b_tail_veto`, `use_a2a_h1_bt`, `use_a2b_fe10_flp`, `use_a3_vib_bridge` (assert `not (use_a2a_h1_bt and use_a2b_fe10_flp)`, and in the quintuple caller guard assert `not (g4_cfg.use_r3_swell and s1_cfg.use_a3_vib_bridge)` so the two gap bridges cannot chain).

1. **`s1_0_b3_parity` (`S1-0`):** All `5` flags `False`. Exact `0.0` delta and identical events vs frozen `B3` (`Phase 0b`).
2. **`s1_a1a_innov` (`S1-A1a`, `use_a1a_innov=True`):** In `Step 5A` `async_nov_p1` **unguarded** `else:` branch only (`g04_s1_observer.py:L2270`, `not bool(s_active_guard[b1_k])`, `is_disc and t > first_act and t >= 5`, `k not in active`, when the baseline `L2271` condition did not already admit `k`):
   - **Explicitly compute `cd_h1_k = float(np.max(cd_norm[t:t_cd_p1, b1_k]))` for this candidate's `b1_k` inside the `elif` branch** (never reference a `cd_h1_k` bound in the guarded `if` branch `L2267`!).
   - Fit `5`-point OLS slope `sl` (dB/hop) to `ys = 10.0 * np.log10(P_fast[t-5:t, b1_k] + floor_hom)` on `xs = [-5, -4, -3, -2, -1]` (`sl = float(np.dot(xs + 3.0, ys - np.mean(ys))) / 10.0`). If `sl <= -0.25`, clamp `sl_c = max(-3.0, sl)` (`[-150, -12.5]` dB/s). Compute exact post-window midpoint horizon `dt_mid = (0.5 * (t_post_end - t) + 3.0) if (t + 1 < t_post_end) else 3.0` (`4.0 / 4.5 / 5.0` hops, matching `5.0` when `t_post_end = t + 4`), `y_exp = max(float(np.mean(ys)) + dt_mid * sl_c, 10.0 * math.log10(2.0 * floor_hom))`, and `innov_db = 10.0 * math.log10(p1_post + floor_hom) - y_exp`.
   - Check `cand_ok = (tb1_post >= 6.0) and (p1_post >= 0.002 * h1_post_max) and (p1_post >= 1.5 * float(V_rev[b1_k])) and (p1_post >= 0.95 * max(p1_pre, floor_hom)) and (innov_db >= 5.0) and (cd_h1_k >= 0.25) and (dop1 >= 0.65) and (t - last_key_close_f.get(k, -999) >= 3)`. If `cand_ok`: if `_is_decaying_tail_blocked(k, t, tb1_post)` is True, increment `diag["n_a1a_tail_blocked"]` and do not admit; else admit `k` into `async_nov_p1` and increment `diag["n_a1a_innov_admit"]`.
   - *(Strictly degree-`0` because `floor_hom`, `P_fast`, `p1_post`, `h1_post_max`, and `V_rev` all scale as `g^2`; bounded `3`-hop [`60 ms`] lookahead matching existing `Step 5A` `t_post_end`. Note `+0.665 dB` Jensen offset at `sl_c = -3.0` between arithmetic `p1_post` and geometric `mean(ys)`, and `P_fast` uses the `46 ms` `short` window vs narrowband `V_rev`, matching existing `Step 5A`.)*
3. **`s1_a1b_tail_veto` (`S1-A1b`, `use_a1b_tail_veto=True`):** Inside `_wallach_echo_veto_g05s1` (extending `_wallach_echo_veto_g04s1`), default **`p_h1_post: Optional[float] = None`** and **`p_h1_pre: Optional[float] = None`** (fail-safe: `A1b` fires ONLY when both are `is not None`, preventing a `0.0` default from vetoing valid candidates when `use_r1_plate=False`!). Also verified in frozen `g04_s1_observer.py`: `last_tap[k]["h1_peak"]` is initialized unconditionally at `L1574` / `L1787` and updated unconditionally on every active frame at `L1984–1985` regardless of `use_r3_swell`.
   - **Active-restrike branch (placed right after `L281` `if dt_on <= 0.05: return False`, BEFORE `if dt > 0.62: return False` at `L286`!):** Required because `_wallach_echo_veto_g04s1:L283` sets `dt = dt_on` on active restrikes, so `M8_04 p=47` (`1.0023 -> 1.9296`, `dt_on = 0.9273 s > 0.62 s`) would otherwise be skipped by `L286`. When `use_a1b_tail_veto and is_active_restrike and (p_h1_post is not None) and (p_h1_pre is not None)`: let `h1_pk_prev = float(prev.get("h1_peak", 0.0))`; if `(h1_pk_prev > floor_hom) and (p_h1_post < 0.85 * max(p_h1_pre, floor_hom)) and (p_h1_post <= 0.12 * h1_pk_prev)`, leave `prev` untouched (before `L321`), increment `diag_out["n_a1b_tail_veto_rs"]` (when `diag_out is not None`), and return `True`.
   - **Post-close branch (placed right after `R1b(ii)` `L319`, before `if dp < 0.45:` `L327`, keeping `R1b(ii)` priority and `dt <= 0.62 s`):** When `use_a1b_tail_veto and (not is_active_restrike) and (prev.get("t_off_s") is not None) and (p_h1_post is not None) and (p_h1_pre is not None)`: if `(h1_pk_prev > floor_hom) and (p_h1_post < 0.85 * max(p_h1_pre, floor_hom)) and (p_h1_post <= 0.12 * h1_pk_prev)`, update **`prev["t_off_s"] = t_s` ONLY** (never overwrite `prev["tot"]` or `prev["h1_peak"]`; note this chains the `0.62 s` window while `H1` remains falling `<= 0.12 * h1_peak`, needed for `M8_03 p=34@1.4226` `0.5326 s` after `0.89`), increment `diag_out["n_a1b_tail_veto_post"]`, and return `True`.
   - **Caller wiring (all `3` call sites in `g04_s1_observer.py`):** (a) `Step 5B` `_run_step5b_restrike` (`L1720–1723`): compute `t_pe = min(T, max(t + 2, min(t_post_r, t_next)))` (reusing existing `t_next` `L1642`, matching `L1798`) and `t_pl = max(0, t - 3)`, compute `ph1_post_r = mean(P_tot[t+1:t_pe, b1_k])` (else `P_tot[t, b1_k]`) and `ph1_pre_r = mean(P_tot[t_pl:t, b1_k])` (else `0.0`), and pass `p_h1_post=ph1_post_r`, `p_h1_pre=ph1_pre_r`, `use_a1b_tail_veto=s1_cfg.use_a1b_tail_veto`, and **`diag_out=diag`**; (b) `Step 7b` (`L2456–2459`) and (c) `Step 8` (`L2578–2581`): compute real `ph1_post/pre` whenever `g4.use_r1_plate or s1_cfg.use_a1b_tail_veto` (else pass `None`), and pass `use_a1b_tail_veto=s1_cfg.use_a1b_tail_veto`. *(Strictly degree-`0`.)*
4. **`s1_a2a_h1_backtrack` (`S1-A2a`, `use_a2a_h1_bt=True`):** Wrap `anchor_onset_10ms` in `g05_s1_observer.py` with `return_hit: bool = False` (leaving `Step 5B` `L1744` and frozen `g02_s3b` untouched), returning `s50_hit = False` on **both** `g02_s3b:L470` (`chosen_res is None or not chosen_bands`) **and** `L512` (`tau_50 is None`). Define `res_idx_sub_set = {int(x) for x in bank.res_idx["sub"]}` alongside `g04_s1:L1050–1051`. Strictly inside `_admit_note` when `c.use_s3b1_anchor` is True, `t > first_act`, `not is_restrike`, `s50_hit is False`, `b1_n not in res_idx_sub_set`, and `float(sf_tot[t]) < 0.30`: compute `db = 10.0 * np.log10(P_tot[:, b1_n] + floor_hom)`:
   - Walk forward `j ∈ [t+1..min(T-1, t+13)]`: while `db[j] >= pk - 0.5`, update `if db[j] > pk: pk = db[j]; ipk = j`; else break.
   - Walk backward `j ∈ [t-1..max(0, t-9)]`: while `db[j] <= mn - 0.4`, update `mn = db[j]; it0 = j`; else break. *(Note: halts on rises gentler than `20 dB/s`.)*
   - If `(pk - db[t]) >= 4.0` AND `(db[t] - mn) >= 3.0` AND `(ipk - it0) >= 8` (`160 ms`) AND `(t > it0)` AND `float(np.max(np.diff(db[it0:t+1]))) < 4.5`: set `cand = max(float(times[j]), 0.0)` for the highest `j ∈ [it0..t]` with `db[j] <= db[t] - 4.0`; if no such `j` exists, set `cand = max(float(times[it0]) + 0.020, 0.0)`. Set `on_s = min(t_det, max(t_det - 0.080, cand))`. Re-apply existing same-pitch monotonicity `on_s = max(on_s, prev_off + 0.010)` (and `>= 0.0`). **Keep `t_init_f = t_ref_f` immutable (`T2 #352`).** Log `diag["n_a2a_bt"]`. *(Strictly degree-`0`.)*
5. **`s1_a2b_fe10_flp` (`S1-A2b`, `use_a2b_fe10_flp=True`):** Alternative `S1-A2` arm — strictly inside `g05_s1_observer.py`'s `anchor_onset_10ms` wrapper when `tau_50 is None`, `not is_restrike`, `chosen_res in ("short", "mid")`, reusing the exact same exclusive `chosen_bands` and symmetric `L <-> R`-equivariant `amp = sqrt(p_curve)`:
   - Let `i_hard_right = max(0, min(len(times_10) - 1, int(np.searchsorted(times_10, hard_right, side="right")) - 1))` (`hard_right` from `g02_s3b:L498`) and `i_det = int(np.argmin(np.abs(times_10 - t_det)))`. Walk forward up to `min(i_hard_right, i_det + 28)` for first local peak `ipk` (stop on `amp[j] < 0.85 * a_pk`).
   - Walk backward from `i_det` up to `max(0, i_det - 18)` for local trough `i_base` (stop on `amp[j] > 1.15 * max(a_0, fl_a)` where `fl_a = math.sqrt(fl_p)`).
   - Require `fl_p > 0.0`, `(a_pk - a_0) > math.sqrt(10.0 * fl_p)`, `a_pk >= 1.50 * max(a_det, fl_a)`, `a_pk >= 2.00 * max(a_0, fl_a)`, `(t_pk - t_det) >= 0.040`, and `rt_20_80 = tau_80 - tau_20 >= (0.060 if chosen_res == "short" else 0.100)` (`4.0×`/`2.2×` above Hann step floors), where `tau_20`, `tau_80`, `tau_lvl` use `_interp_cross` linear interpolation (`g02_s3b:L341–366`) on `u = (amp[i_base:ipk+1] - a_0) / (a_pk - a_0)`.
   - Return `max(0.0, min(t_det, max(t_det - (0.120 if chosen_res == "short" else 0.100), tau_lvl)))` where `lvl = 0.20` (`short`) or `0.25` (`mid`). Re-apply same-pitch monotonicity in `_admit_note`. Keep `t_init_f = t_ref_f` immutable. Log `diag["n_a2b_flp"]`. *(Strictly degree-`0` down to `floor_10`'s `1e-30` clamp, `L <-> R` equivariant.)*
6. **`s1_a3_vib_bridge` (`S1-A3`, `use_a3_vib_bridge=True`):** Immediately after `Step 8` (at `g04_s1_observer.py:L2600`, **before** `assign_tracks_s3b` / `grid_100` / `cluster_events_s2b`), sort `finished_events` by `(pitch_midi, onset_s, offset_s)` (ignoring `track_id`, so both same-track and cross-track vibrato splits are bridged into a single event with unified duration-weighted re-normalized `_pol6` and `_aspec` before `D15` clustering!). For any event `ev`, define `pk_pf(ev) = max(sum(P_fast[ix][:, h6], axis=1))` and `pk_h1(ev) = max(P_tot[ix, b1_k])` over `ix = _overlap_idx(times, ev["onset_s"], ev["offset_s"])` (`g04_s1:L200–202`). Chain left-to-right *(note: non-associative, matching `R3b:L237`)*; merge `cur` and `nxt` iff same pitch AND **`0.005 <= nxt["onset_s"] - cur["offset_s"] <= 0.140`** (excludes `0.0 ms` restrike snaps!) AND:
   - `g_idx = _overlap_idx(times, cur["offset_s"], nxt["onset_s"])`
   - `gw_idx = _overlap_idx(times, cur["offset_s"] - 0.020, nxt["onset_s"] + 0.020)` *(spans `[off - 30 ms, on + 30 ms]` via `_overlap_idx`'s `±10 ms` widening)*
   - `max(sf_tot[gw_idx]) < 0.40`
   - `min(sum(P_fast[g_idx][:, h6], axis=1)) >= 0.35 * min(pk_pf_cur, pk_pf_nxt)`
   - `min(P_tot[g_idx, b1_k]) >= 0.40 * min(pk_h1_cur, pk_h1_nxt)`
   - `min(10.0 * log10((P_tot[g_idx, b1_k] + floor_hom) / (P_bg[g_idx, b1_k] + floor_hom))) >= 8.0`
   - On merge: `cur["offset_s"] = max(cur["offset_s"], nxt["offset_s"])`, duration-weighted re-normalized `_pol6` & `_aspec`, update `pk_pf_cur = max(pk_pf_cur, pk_pf_nxt)` and `pk_h1_cur = max(pk_h1_cur, pk_h1_nxt)`. Re-sort by `(onset_s, pitch_midi, offset_s)`. Log `diag["n_a3_vib_merges"]`. *(Strictly degree-`0`; merge decision is `L <-> R` invariant and merged `_pol6` is `L <-> R` equivariant.)*
7. **`s1_a1b_a3` (`A1b + A3`):** High-confidence precision + vibrato combo (`use_a1b_tail_veto=True, use_a3_vib_bridge=True`).
8. **`s1_all` (`A1a + A1b + A2a + A3`):** Full combined envelope-tracker arm (`use_a1a_innov=True, use_a1b_tail_veto=True, use_a2a_h1_bt=True, use_a3_vib_bridge=True`). *(If `A2b > A2a`, `S1b` swaps `A2a -> A2b`.)*

*(Causality note: `A1a`, `A1b`, and `A3` remain frame-local / bounded-lookahead [`<= 140 ms` gap + `60 ms` post-window]; `A2a` / `A2b` add bounded `260–280 ms` forward peak inspection for slow-attack onset backtracking ONLY — matching `anchor_onset_10ms`'s existing `+140 ms` lookahead, tagged `frame-local-f3kron+env-bt`.)*

---

## 4. Representation Survey (`AB-Lab/SOUND_REPRESENTATIONS.md`, All `32` Views + Beyond)

| # | Family / View | Status in `G05-S1` | Reason |
|---|---|---|---|
| 1 | Time · Sample clock | **Relevant (used)** | `44.1 / 48 kHz` native stereo input preserved unchanged. |
| 2 | Time · Time from a gesture | **Relevant (used)** | `anchor_onset_10ms`, `A2a/A2b` relative to `t_det`, `A1b` `dt_off`. |
| 3 | Time · Musical time | Excluded | Zero-shot, tempo-free tracker; no beat-grid snapping. |
| 4 | Time · Time scaled to note length | Excluded | Requires known offset; duration is estimated, not given. |
| 5 | Freq · Complex spectrum | **Relevant (used)** | Multi-resolution Parseval STFT (`short/mid/low/sub`) + phase (`cd_norm`, `V6`). |
| 6 | Freq · Log frequency | **Relevant (used)** | `88`-key MIDI band centers & cent offsets. |
| 7 | Freq · Harmonic coordinates | **Relevant (used)** | `key_h6 / key_h10` harmonic sums & `H1` isolation (`A1a/A1b/A2a/A3`). |
| 8 | Freq · Cepstrum | Excluded | Discards phase; redundant with existing `7`-atom `F3-Kron` basis here. |
| 9 | Phase · Complex plane | **Relevant (used)** | Full complex `zL, zR` before Bloch-6 projection. |
| 10 | Phase · Rotating reference | **Relevant (used)** | `cd_norm` phase-predicted deviation in `S1b` front-end. |
| 11 | Phase · Phase increments | **Relevant (used)** | `cd_norm` triggers `A1a` (`>= 0.25`); intentionally omitted in `A3` (vibrato). |
| 12 | Phase · Interference | Untested (`G05-S3`) | Deferred to beyond-`ℂ^2` representation (`S3-B`). |
| 13 | Space · Mid and side | **Relevant (used)** | Reversible via Bloch-6 `S0, S1` (`PL + PR`, `PL - PR`). |
| 14 | Space · Channel ratios | **Relevant (used)** | `_select_sym_channel_curve` (`|ILD| >= 0.40`) & `pol6`. |
| 15 | Space · Spatial covariance | **Relevant (used)** | `V6_tot` / `V6_ema`, `DoP`, `disp`, `V_rev`. |
| 16 | Space · Principal directions | **Relevant (used)** | `V6` Stokes-cone projection in `G04-S2/S3`. |
| 17 | Shape · Level and shape | **Relevant (used)** | Degree-`0` gain invariance via peak-frame `floor_hom` & relative ratios. |
| 18 | Shape · Envelope | **Relevant (PRIMARY)** | Core variable of `G05-S1` (`P_fast`, `P_tot`, `P10_sh/mid`, `env_hist`). |
| 19 | Shape · Modulation | **Relevant (used)** | `mod_band_db`, vibrato `A3` gap bridging; full modulation spectrum deferred to `S3`. |
| 20 | Shape · Multiple resolutions | **Relevant (used)** | `short/mid/low/sub` `20 ms` + `short/mid` `10 ms` `fe10`. |
| 21 | Context · Self-similarity | Untested | Deferred beyond `G05-S1` (local tracker stage). |
| 22 | Context · Pitch-aligned comparison | **Relevant (used)** | `aspec` 7-atom template in `D15` clustering. |
| 23 | Context · Co-movement | Deferred (`G05-S2`) | `b2_am_cd` / octave co-movement scheduled for `G05-S2`. |
| 24 | Context · Event graph | **Relevant (used)** | `A3` left-to-right chained same-pitch bridging + `D15` track graph. |
| 25 | Parts · Source and remainder | **Relevant (used)** | `Step 8` `v6_res` residual pass (held fixed). |
| 26 | Parts · Projection onto a sound | Evaluator-only | Requires isolated ground-truth solo. |
| 27 | Parts · Spectral templates | **Relevant (used)** | `F3-Kron` 7-atom + stiff-string basis (held fixed). |
| 28 | Parts · Control relationships | Evaluator-only / deferred | Linked stack `M3_05` vs `M8_09` tested in `G05-S2/S3`. |
| 29 | Evidence · Forward rendering | Evaluator-only | Used to synthesize `Tier A` / `Tier B` benchmarks. |
| 30 | Evidence · Alternative explanations | **Relevant (used)** | `A2a` vs `A2b` rival single-factor arms on identical `B3` events. |
| 31 | Evidence · Paired change | **Relevant (used)** | Exact `S1-0` parity + 1-factor paired `W/T/L`, `t`, Wilcoxon on `12` mixes. |
| 32 | Evidence · Uncertainty by property | **Relevant (used)** | Separate onset, offset, frame, track, lag-quantile, and control metrics. |

- **Beyond-Catalog Concrete Alternative (`A1a` — *Expected-Decay Log-Power Innovation*, new for this lab, NOT a claim of literature originality):**
  - *Definition:* For key `k` at frame `t >= 5`, let `y_i = 10 log10(P_fast[t + i, b1_k] + fl)` for `i ∈ {-5..-1}`, `ŝ = (1/10) Σ (i + 3)(y_i - ȳ)` dB/hop. Activated strictly when `ŝ <= -0.25` (canonical `§3` gate), with `ŝ_c = max(-3.0, ŝ)`, `dt_mid = 0.5 * (t_post_end - t) + 3.0` (if `t + 1 < t_post_end`, else `3.0`), `ŷ_exp = max(ȳ + dt_mid · ŝ_c, 10 log10(2 fl))`, and `I_k(t) = 10 log10(P_post(t, b1_k) + fl) - ŷ_exp`.
  - *Easier to distinguish:* A crisp quiet note arresting a steep `-20 dB/s` decaying tail (`j_flat ≈ 0 dB`, `I_k(t) >= +5 dB`) vs a flat steady drone (`I_k(t) ≈ 0 dB`).
  - *Still looks identical:* A resonant sparse plate-mode beating peak that flattens a decaying tail for `~60 ms` (`I_k(t) >= +5 dB`) — hence co-gated with `V_rev`, `dop1 >= 0.65`, `cd_h1 >= 0.25`, and `_is_decaying_tail_blocked`.
  - *Simplest baseline:* Flat `j_flat = 10 log10(P_post / P_pre)` (existing `B3` `Step 5A`).
  - *Falsifier:* `s1_a1a_innov` triggers `>= 1` dedicated/mixed rest-trap FP, raises `sweep >= 9/468` (also hard-rejected as advancing arm if `sweep > 7/468` per `§5`), or drops `atk_C_rel_L < 0.2820` (synced with `P9`).

---

## 5. Evaluation Suite (`dev` ONLY — `365` Items, Full `42`-Mix Shield)

- **Primary `G05` Suites (`149`):** `G05 TB dev` (`12`, `1,911` GT), `G05 TA dev` (`65` incl. `M8_01..09`), `G05` `tier_a_dev_reverb_sweep` (`72`, `468` rest frames).
- **Cross-Suite `dev` Shield (`216`, ON by default):** `G04 TB (8)` + `G04 TA (56)` + `G03 TB (12)` + `G03 TA (44)` + `G02 TB (6)` + `G02 TA (36)` + `G01 TB (4)` + `G01 TA (50)`. Total: **`42` `Tier B dev` mixes + `323` `Tier A`/sweep = `365` items**.
- **Pre-Registered Selection & Decision Rule:**
  1. `s1_0_b3_parity` MUST match `Phase 0b` `B3` bit-for-bit (`0.0` delta, identical events).
  2. Any candidate arm advancing to `S1b` / `G05-S2` MUST satisfy **all** hard safety controls: `0/35` dedicated + `0/51` mixed rest FPs, `G05 sweep <= 7/468`, `M7_06 >= 5/6` (target `6/6`), `R0_06` multi-shift `max_trem_ev <= 3`, `M6_07/08/M7_08 = 0/0/0`, `M8_09` `upper_oct_rec == 1.0`, `M3_05` `k_hat == 1`, `same_pitch_overlaps == 0`, `nonpos_dur == 0`, `r0_scale_inv_g05` `events_identical == True`, `F1_inv_delta == 0.0`, `nonfinite_count == 0`, and no shield `Tier B dev` suite `M50_snd` drop `> 0.0050` below `B3`.
  3. Among hard-safe arms, each individual arm (`A1a`, `A1b`, `A2a`, `A2b`, `A3`) is **kept** iff it improves `G05 TB dev M50_snd` (or holds within `-0.0010` while strictly improving `TA9` / `M4_03` / `M8_03/04` / `TF1_snd` / `idsw/tp60` without hurting the `42`-mix shield).
  4. **Stopping rule & effort limit:** Run `S1a` (`8` arms, est. `~12–20 min` on `14` workers with `T1.1 + T1.5` `dev`-only caching; hard `--worker-timeout-s 14400`). At most **one** follow-up `S1b` (combining the winning subset + at most one targeted physics repair if a single falsifier exposed a clean bug), then **STOP `G05-S1`** and proceed to Entry 076 & `G05-S2` (no `S1c`!).

---

## 6. Pre-Registered Predictions (`12` Predictions; Strict-Falsifier Rubric)

*(Stored `4`-dp scalars unless integer; graded strictly in `G05_S1A_REPORT.md §8` ONLY per `E6`! Strict-falsifier rubric: any triggered falsifier -> `FALSIFIED`; all clauses of Predicted hit with no falsifier -> `HIT`; outcomes strictly between Predicted and Falsifier -> `PARTIAL`. Also monitor `M5_03` / `M5_04` `m50 == 1.0` and `M8_02` explicitly in `G05_S1A_REPORT.md`.)*

| ID | Target | Arm vs `B3` | Predicted Outcome | Explicit Falsifier |
|---|---|---|---|---|
| `P1` | `G05 TB/TA/SW` | `s1_0` vs `B3` | Exact `0.0000` delta & identical events on all `149` items | Any nonzero delta or differing event |
| `P2` | `R0_01` vs `R0_02` | All `8` arms | `events_identical = True`, `max_dt_on = 0.0`, `ARI = 1.0` | Any arm `events_identical = False` |
| `P3` | `M8_03` & `M8_04` | `s1_a1b` | `M8_03` `n_pred` drops `13 -> 10` (`M50 = 1.0000`) AND `M8_04` `14 -> 12` (`M50 = 1.0000`) | Either excerpt stays `n_pred >= 12` (`M8_03`) or `>= 14` (`M8_04`) |
| `P4` | `G05 TB dev` `total_pred` | `s1_a1b` | Drops by `10..28` events with `M50_snd >= 0.2165` (`>= +0.0022`) | `M50_snd < 0.2143` or `total_tp_snd` drops `>= 3` |
| `P5` | `M4_03` `gap_cross` | `s1_a3` | `same_pitch_gaps_le_200ms_cross_trk` drops `4 -> 0` and `n_pred` drops `8 -> 4` | `gap_cross >= 2` or `n_pred >= 6` |
| `P6` | `M7_05` & `M8_01` | `s1_a3` | `M7_05` `n_pred <= 5` (`gap_same = 0`) AND `M8_01` `n_pred = 8` (`gap_same = 0`) | Either excerpt keeps `gap_same >= 1` |
| `P7` | `M7_06` | `s1_a3` | `m50_tp == 6` (`6/6`, zero merges) | `m50_tp < 5` or `same_pitch_ev < 5` |
| `P8` | `G05 TB dev` `gap200` | `s1_a3` | Total `gap <= 200 ms` drops by `>= 15` (`<= 136`) AND `M50_snd >= 0.2155` | `M50_snd < 0.2135` or `gap200` drops `< 8` |
| `P9` | `G05 TB dev` `atk_C_rel_L` & rest | `s1_a1a` | `rest = 0/35` & `0/51` AND `sweep <= 7/468` AND `atk_C_rel_L >= 0.2860` | Any rest FP `>= 1`, `sweep >= 9`, or `atk_C_rel_L < 0.2820` |
| `P10` | `G05 TB dev` `g5d_01/02` | `s1_a2a` | `g5d_02` `M50_snd >= 0.0278` (`>= 2` TP at `n_pred = 64`) AND `g5d_01` `M50_snd >= 0.3750` | `g5d_01` drops `> 0.0100` or `all_12 M50_snd < 0.2125` |
| `P11` | `M8_01` & `g5d_01` | `s1_a2b` | `M8_01` `M50 >= 0.8889` (`8/8` TP) AND `g5d_01` `M50_snd >= 0.3750` | `g5d_01` drops `> 0.0100` or `all_12 M50_snd < 0.2110` |
| `P12` | `G05 TB dev` & `42`-mix shield | `s1_a1b_a3` | `all_12 M50_snd >= 0.2190` (`>= +0.0047`), `TA9 >= 0.8400`, all `4` shield `TB` deltas vs `s1_0_b3_parity` `>= -0.0050` | `all_12 M50_snd <= 0.2143` or any hard safety control fails |
