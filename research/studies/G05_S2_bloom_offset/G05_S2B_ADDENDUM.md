# `G05-S2b` Addendum (`Option B`) · Post-`D15` `Hinge-Off` Placement-Only Isolation (`R71-Branch-G`, `dev` ONLY)

- **Status:** `v1.0 — SUBMITTED FOR MANDATORY INDEPENDENT ENTRY 078 GATE PRIOR TO ANY .py EDIT (Entry 077 Ruling 4); 0 .py FILES EDITED; 0 blind_v5 QUERIES`
- **Date:** `2026-12-18 UTC`
- **Anti-Loop Cap:** Strictly **`1/1`** adjustment inside `G05-S2` (`G05-S2a -> G05-S2b`; **ZERO `S2c` loop**).
- **Phase-1 / Phase-2 Read Split (for Independent Director Gate):**
  - `§1–§5` (`L1–133`): Primary `G05-S2b` specification, `post_d15` placement contract, `6`-arm menu, selection rule, and required `--selftest` additions (zero pre-registered `S2b` predictions, zero `S2a` provisional prediction labels/tallies, zero specialist review tallies or attribution).
  - `§6` (`L134–148`): Pre-registered `G05-S2b` predictions (`S2B-P1..S2B-P6`, Entry 063 strict-falsifier rubric) — **Phase 2 only**.
  - `§7` (`L149–164`): Exhaustive non-blocking errata log for byte-frozen `G05_S2A_REPORT.md` (`ff4c7710...`) reconciled from the `5/5` review round (`#663–#667`) — **Phase 2 only**.
- **Sole Official Branch Champion (NOT YET REPLACED — `D-E077-6`):** Frozen **`B3`** = `arm5_g04_s3b_b2_b1_d15` (`s3b_b2_b1__c12`) in `studies/G04_S3_integration/g04_s3_observer.py` (`90,470 B`, `1,704 L`, `18acc5dff05902c0078efe1f26f4da688c7478ae2b7024c557bde4119afd7683`). Promotion remains strictly contingent on one-shot `F-009` `G05 blind_v5` after `G05-S3`. Any `G05-S2` winner is strictly a `dev` chassis.
- **Byte-Frozen Base Artifacts (ZERO EDITS):**
  - All `11/11` frozen observer modules (`B1` `8a042700...`, `S1b` `c659c0b3...`, `S2b` `cc7f49fa...`, `S3a` `4fcab754...`, `B2` `552908cc...`, `G03_S1` `2b8cf03a...`, `G03_S2` `cf905d6e...`, `G04_S1` `d5ca22dd...`, `G04_S2` `0a5517d3...`, `G04_S3` `18acc5df...`, `G05_S1` `76ef8250...`).
  - `studies/G05_S2_bloom_offset/G05_S2_PROTOCOL.md` (`v1.1`, `56,393 B`, `245 L`, `cr=0`, `31dfd53d24e6aa0c9cfda2528fb9255adcc0163f770da6e0f6bdfd43483e2176`).
  - `studies/G05_S2_bloom_offset/G05_S2A_REPORT.md` (`62,094 B`, `380 L`, `cr=0`, `ff4c7710df2e9796b2b17f632bca76ba340edd2e66fc1f4abae028a8a3f482cf`).
  - `studies/G05_S2_bloom_offset/dev_run_s2a/g05_s2a_results.json` (`2,579,390 B`, `056f2db049617edad58fb3cc3d5eaef4511dcde14bd4444d867948ae4be45554`) and `g05_s2a_events.json` (`1,838,530 B`, `f275bef08320c2aaaf284fc704d0ea37e36e2b03bbea37957380835ceb310abb`).
  - `benchmarks/G05/tier_a_g05_blind_seal_receipt.json` (`ed1ddc58...`) and `tier_b_g05_blind_seal_receipt.json` (`a792e522...`), both sealed at `blind_v5_queries_opened = 0` (`int`), `permanently_retired = False`.
- **Files Authorized for Minimal Surgical Edit (STRICTLY AFTER Entry 078 `GO`):**
  1. `studies/G05_S2_bloom_offset/g05_s2_observer.py` (pre-edit anchor: `62,801 B`, `1,305 L`, `cr=0`, `a0f29f746197ec1e056e205c9f6bb30029fe929ec4daffec8f06a801d5364684`).
  2. `studies/G05_S2_bloom_offset/eval_g05_s2.py` (pre-edit anchor: `59,633 B`, `1,268 L`, `cr=0`, `352aabd7231f82ea05d30e5b6f85e422b7e7c27004ad43763f379ebb3a3955a0`).

---

## 1. Single Active Question & Motivation (`G05-S2b`)

> *Holding `100%` of `Hinge-Off`'s math, thresholds, and presets (`strict` & `mod`) unchanged (`0` threshold/parameter/formula edits, `0` frozen-observer edits), does moving `Hinge-Off` offset application strictly **after** frozen `S2b D15` clustering (`hinge_stage="post_d15"`, with default `"pre_d15"` preserving exact `S2a` parity) preserve `S2-A2`'s `Off50_snd` / `Off100_snd` / `reverb_sweep` gains across `G05`, `G04`, and `G03` while eliminating the `D15` `offset_s`-coupling perturbation (`TF1_snd`, `ARI_snd`, `idsw/tp60`, `k_hat`), and which `Rule 2 + Rule 3`–compliant combination of `{S2-A1a, S2-A2 strict/mod post_d15, S2-A3b}` yields the strongest `G05-S2` `dev` chassis?*

- **Primary Empirical Basis (`g05_s2a_results.json` `056f2db0...` & `g05_s2a_events.json` `f275bef0...`):**
  1. `S2-A1a` (`use_b2_am_cd=True`, `0` new lines): `29/29` hard gates, `n_rej = 1` (`G05`) / `8` (`ALL`), lifts `M8_08 0.8000 -> 1.0000`, `TA9 0.8443 -> 0.8468`, `G01 +0.0002`, `G02 0.0000`, `G03 +0.0001`, `G04 +0.0002`, `macro5 0.346680 -> 0.346780`, `w42 0.316448 -> 0.316533`. **Carried into `S2b`.**
  2. `S2-A1b` (`use_a1b_anov_am_cd=True`): Sole rejection across `365` items is genuine TP `(67, 0.13, 0.29)` on `G05_TA::M1_06` (`track 1` `warm_pad`, `m50 0.7059 -> 0.6250`, `TA9 0.8443 -> 0.8432`, `0` lift anywhere). **Dropped.**
  3. `S2-A3a` (`s2_a3a_d1_decoup`) and `S2-A3c` (`s2_a3c_d1d2_decoup`): Both `28/29`, failing hard gate `shield_g01_tb_nonreg_vs_s1b` (`G01_TB -0.0071` and `-0.0059`, both `< -0.0050`). **Dropped.**
  4. `S2-A2` (`Hinge-Off`, pre-`D15` in `S2a`): `29/29` hard gates, exact `max_abs_dt_on = 0.0`, lifts `G05 TB Off50_snd` `0.0503 -> 0.0613 (strict) -> 0.0722 (mod, +0.0219, +43.5%)`, `short_med_rel_F` `0.0230 -> 0.0418 -> 0.0574`, `G04 Off50_snd` `0.0944 -> 0.1093 -> 0.1269`, `G03 Off50_snd` `0.1330 -> 0.1534 -> 0.1700`, `TA9 Off50` `0.5228 -> 0.6464 -> 0.6938`, `M8_02` `0.1250 -> 0.6250 -> 1.0000`, `reverb_sweep` `7/468 -> 6/468 -> 5/468`, and `ALL` `348`-pair median offset error `+100.3 -> +65.0 -> +16.1 ms` (`joint Off50 TP 78 -> 95 -> 114`). However, because `g04_s2.cluster_events_s2b(..., variants=("D15",))` runs at `eval_g05_s2.py:L388` on `ev` returned by `run_g05s2_track` (`eval_g05_s2.py:L378`), pre-`D15` `Hinge-Off` perturbed `D15` clustering (`g02_s2_clusterer.py:L542, L764, L845, L1073, L1136, L1304`), dropping `G05 TB TF1_snd` to `0.1636` (`strict`) / `0.1677` (`mod`) — both below `Rule 3`'s `0.1710` threshold. On `g5d_09`, `D15` flipped `k_hat = 2 -> 3` by splitting the single `Wing Upright - Saloon` piano (`20 -> 10 + 10` / `8 + 13`, `TF1 0.3058 -> 0.2066 / 0.2314`, `idsw 9 -> 22 / 18`, NOT finding the pad); excluding `g5d_09`, `11`-mix `TF1_snd` is `0.160845` (`s2_0`) vs `0.159645` (`strict`, `-0.001200`) vs `0.161864` (`mod`, `+0.001018`). On `G05 TA`, pre-`D15` `Hinge-Off` collapsed `k_hat 2 -> 1` on `M8_05` (despite tightening `4/4` offsets to `1.91 s` vs GT `1.90 s`), `M7_01` (despite `off50 0.3333 -> 1.0000`), and `M4_05` (`mod`), and dropped `G02_TB TF1` `0.3261 -> 0.3110 / 0.3122` (while slightly lifting `G03_TB TF1` `+0.0023 / +0.0025` and `G01_TB TF1` `+0.0048 / +0.0043`). Note also `s2_a2b`'s `G05 TB ARI` jump `0.3112 -> 0.3723` is driven by `g5d_07` flipping `0.0000 -> 1.0000` on `6` `m50_snd_tp` notes (excluding `g5d_07`, `ARI` drops `0.3395 -> 0.3152`). **Both `strict` and `mod` carried into `S2b` under `hinge_stage="post_d15"`.**
  5. `S2-A3b` (`use_d2_s8_flank_rescue=True`): `29/29` hard gates, satisfies `Rule 3` `S2-A3` (`M50 = 0.2210 > 0.2196`, `M8_02 = 1.0000`, `macro5 = 0.347860 >= 0.346680`, `w42 = 0.317500 >= 0.316448`), **with explicit trade-offs**: `+3 TP / +17 Pred` (`17.6%` marginal precision), `G05 TB M50 W/T/L = 5/2/5` (`t = 0.9093, p1 = 0.1914`), `Off100 -0.0014` (`1/3/8`), `Fr100 -0.0013`, `TF1 0.1729 -> 0.1705 < 0.1710` (`g5d_01 k 2->3`, `-0.0601`), `idsw/tp60 0.1865 -> 0.2107`, and `TA9 0.8443 -> 0.8420 (-0.0023)` (`M1_04`, `M1_07`, `M7_10` FP `(54, 0.41, 0.49)`). **Included head-to-head in `S2b` to test interaction with `A1a` and `Hinge-Off post_d15` under a crisp selection rule.**
- **Why Placement-Only (No Waiver, No Threshold Nudge):** Changing `Hinge-Off` placement to `post_d15` leaves `fit_hinge_release_knot`, `refine_offsets_hinge_g05s2`, `strict`, and `mod` byte-identical in logic and constants (`0` new/nudged parameters), avoids waiving `Rule 3`'s `TF1_snd >= 0.1710` clause, keeps offset estimation scientifically decoupled from `D15` clustering, and keeps `G05-S3` focused strictly on `F1` clustering + beyond-`ℂ^2` representation.

---

## 2. Exact `post_d15` Placement Contract (`0` Threshold/Formula Edits)

### 2.1 `studies/G05_S2_bloom_offset/g05_s2_observer.py` (Minimal Surgical Diff)
1. **`G05S2Config`:** Add one frozen field:
   ```python
   hinge_stage: str = "pre_d15"  # "pre_d15" (S2a default) | "post_d15" (apply after D15 clustering)
   ```
   - `validate_sextuple_caller_guard`: assert `isinstance(s2_g05_cfg.hinge_stage, str)` and `s2_g05_cfg.hinge_stage in ("pre_d15", "post_d15")`; **reject** `s2_g05_cfg.use_a2_hinge_off == "none" and s2_g05_cfg.hinge_stage == "post_d15"` with `ValueError` (no meaningless duplicate configs).
   - `causality_tag(s1_cfg, s3_cfg)`: append `"+hinge-off"` when `use_a2_hinge_off != "none" and hinge_stage == "pre_d15"`, and `"+hinge-off-post-d15"` when `use_a2_hinge_off != "none" and hinge_stage == "post_d15"`.
2. **Compiled `track_notes_g05s2` (`_get_track_notes_g05s2`):**
   - When `_s2_a2_mode != "none"` and `_s2_hinge_stage == "post_d15"`:
     - Immediately at entry (and before building `grid_100`), if `return_frame_grid_100ms` is truthy, raise `ValueError("return_grid=True is unsupported for hinge_stage='post_d15'; compute grid after apply_post_d15_hinge_g05s2.")` — guaranteeing no stale pre-hinge `grid_100` is ever returned.
     - Capture `_h_segs` identically to `"pre_d15"`.
     - Immediately before `tracked = assign_tracks_s3b(finished_events)`, run `_refine_offsets_hinge_g05s2` on a **shallow copy** `_fe_copy = [dict(e) for e in finished_events]` (leaving `finished_events` completely unmodified so both `b1.assign_tracks_s3b` and downstream `g04_s2.cluster_events_s2b` see bit-identical pre-hinge `offset_s`!).
     - Record all standard `n_a2_hinge_*` counters and `a2_hinge_shift_ms` into `diag` identically to `"pre_d15"`.
     - Construct a transient FIFO multiset map `_p_map: Dict[Tuple[int, float, float], List[float]] = {}` pairing each `(e_orig, e_ref)` in `zip(finished_events, _fe_copy)`:
       ```python
       key = (int(e_orig["pitch_midi"]), float(e_orig["onset_s"]), float(e_orig["offset_s"]))
       _p_map.setdefault(key, []).append(float(e_ref["offset_s"]))
       ```
       Store `diag["_post_d15_hinge_map"] = _p_map` and `diag["_post_d15_pending"] = True`. *(Transient, strictly per-song in memory; never touches `_h_segs`/`fl2` outside the tracker; never written to `results.json` because `eval_g05_s2.py:L397–401` whitelists `S2_INT_DIAG_KEYS` only.)*
   - Note on `"pre_d15"` default: **100% unchanged control flow**; `diag["_post_d15_pending"]` is `False` (absent), so all `S2a` configs execute bit-for-bit identically.
   - Note on `run_g05s2_track`: also guard `if s2_g05_cfg.hinge_stage == "post_d15" and bool(return_grid): raise ValueError(...)` before calling `tr_fn`.
   - **Rounding / key-matching check:** Verify `g03_s2.strip_events` (`g05_s2_observer.py:L893`) and `g04_s2.cluster_events_s2b` (`g03_s2_observer.py:L876–887`) do NOT round or mutate `pitch_midi`, `onset_s`, or `offset_s` (`float` preserved bit-for-bit; `f1_inv_delta == 0.0`). Because keys are `(pitch_midi, onset_s, pre_offset_s)` — never `track_id` or list index — `apply_post_d15_hinge_g05s2` **commutes with arbitrary `D15` canonical sorting (`g02_s2_clusterer.py:L1136, L1411`) and track-label permutations**.
3. **Pure Helper `apply_post_d15_hinge_g05s2(events, diag) -> List[Dict[str, Any]]`:**
   - Accepts `events: Sequence[Dict[str, Any]]` and `diag: Dict[str, Any]` (the dict returned by `run_g05s2_track`, reading `tr = diag["tracker"]`).
   - If `not tr.get("_post_d15_pending", False)`: raise `ValueError` if `"_post_d15_hinge_map"` is present; if `diag.get("s2_g05_cfg", {}).get("hinge_stage") == "post_d15"`, raise `ValueError("apply_post_d15_hinge_g05s2 called twice on already-consumed diag!")`; otherwise return `[dict(e) for e in events]` (clean no-op for `"pre_d15"`).
   - Pop `p_map = tr.pop("_post_d15_hinge_map")` and set `tr["_post_d15_pending"] = False`.
   - Iterate `events` in **exact input order** (preserving `cl["D15"]` canonical order for `score_track_detailed` `eval_g02_s2.py:L141–200`!):
     - Look up `key = (int(e["pitch_midi"]), float(e["onset_s"]), float(e["offset_s"]))`; raise `ValueError` if `key` not in `p_map` or queue is empty.
     - Pop `new_off = p_map[key].pop(0)` (remove key if empty).
     - Assert `math.isfinite(new_off)` and `float(e["onset_s"]) + 0.040 - 1e-9 <= new_off <= float(e["offset_s"]) + 1e-12` (clamping strictly `min(new_off, float(e["offset_s"]))`).
     - Copy `ne = dict(e); ne["offset_s"] = float(new_off)` (leaving `track_id`, `pitch_midi`, `onset_s`, and all other fields untouched).
   - Assert `len(p_map) == 0` (exact 1:1 consumption — zero unconsumed keys!). Return `out`.
4. **Optional Non-Physics Hygiene Nits (`#655–#659`):** To keep the Entry 078 diff maximally small and auditable, **only** the `post_d15` contract above + required selftests are changed by default; `#655–#659` cosmetic nits (`[A-N1]` `60ms -> 80 ms` comment, `[C-N1..C-N4]`, `[M-N2]`, `[Mu-N3]`) remain deferred to `G05-S3` unless Entry 078 directs folding them in the same patch.

### 2.2 `studies/G05_S2_bloom_offset/eval_g05_s2.py` (Minimal Surgical Diff)
1. Keep `DEFAULT_S2A_ARMS` (`9` arms) and all `48` existing `ARM_SPECS` entries **100% unchanged** (`hinge_stage="pre_d15"` default).
2. Add pre-registered `s2b_*_postd15*` aliases (all valid `use_a2_hinge_off in ("strict", "mod")` combinations with `hinge_stage="post_d15"`, incl. `s2b_a1a_a2a_postd15`, `s2b_a1a_a2b_postd15`, `s2b_a1a_a2a_postd15_a3b`, `s2b_a1a_a2b_postd15_a3b`, `s2b_a2a_postd15`, `s2b_a2b_postd15`).
3. In `_worker_fn` (`eval_g05_s2.py:L387–393`):
   - `need_cluster=True`: run `cl, inv = g04_s2.cluster_events_s2b(wav, ev, bank, cal, cl_par, fe=fe, variants=("D15",))`, then `ev_final = obs_s2.apply_post_d15_hinge_g05s2(cl["D15"], dg)` -> `rec["events"][aid] = ev_g05._strip_events(ev_final)`.
   - `need_cluster=False` (`*_SW`): `ev_final = obs_s2.apply_post_d15_hinge_g05s2(ev, dg)` -> `rec["events"][aid] = ev_g05._strip_events(ev_final)` (so downstream `events_to_grid100` in `_score_arm_g05` preserves `reverb_sweep 7 -> 5`!).
   - Immediately after `if/else`: `assert not dg["tracker"].get("_post_d15_pending", False), f"Unconsumed post_d15 hinge map on {aid} {key}!"`.
   - Also apply the identical `apply_post_d15_hinge_g05s2` call inside `eval_g05_s2.py` selftest (`L935–952`).
4. Add `studies/G05_S2_bloom_offset/G05_S2B_ADDENDUM.md` to `_build_all_tracked_paths` (`54` `PRE == POST` SHAs when `include_shield=True, include_sweep=True`; `51` when `include_shield=False, include_sweep=True`; `50` if `include_sweep=False` — or keep existing `53`/`50`/`49` if Entry 078 prefers; specify `54/51/50` explicitly here).
5. **No `T1.5` `proxy_cache` change needed:** `proxy_cache_sig` remains `(extra_mode, causal_dict, forward_async_nov, hybrid_top_k, max_poly) = ("none", False, True, 12, 8)` (strictly per-song in memory, `del` after each song, `proxy_cache=None` default on all entrypoints).

---

## 3. Exact `G05-S2b` Arm Menu (`6` Arms, `365` Items, `dev` ONLY, `0` `blind_v5` Queries)

*All `6` arms inherit `WINNER_S3B_CFG`, `G04_S1_CORE_12`, `G04_S2_SKIRT`, `G05_S1_WINNER_CFG` (`s1b_a1b_a2a_a3`), `use_d1_res_fullmix=False`, `use_d1_decouple=False`, and `use_a1b_anov_am_cd=False`.*

| # | Arm ID | `use_b2_am_cd` | `use_d2_s8_flank_rescue` | `use_a2_hinge_off` | `hinge_stage` | Role |
|---:|---|---:|---:|---|---|---|
| 1 | `s2_0_s1_parity` | `False` | `False` | `"none"` | `"pre_d15"` | Mandatory parity anchor vs `s1b_a1b_a2a_a3` (also required for `paired_stats *_vs_s2_0` per `[Mu-N2]`) |
| 2 | `s2_a1a_b2_am_cd` | `True` | `False` | `"none"` | `"pre_d15"` | Pre-hinge `A1a` reference for `post_d15` `D15` invariance check (`TF1/ARI/idsw/k_hat`) |
| 3 | `s2b_a1a_a3b` | `True` | `True` | `"none"` | `"pre_d15"` | Pure-subset `A1a + D2` comparator & pre-hinge reference for arm 6 |
| 4 | `s2b_a1a_a2a_postd15` | `True` | `False` | `"strict"` | `"post_d15"` | `A1a + Hinge-Off strict` (`post_d15`) — conservative fallback |
| 5 | `s2b_a1a_a2b_postd15` | `True` | `False` | `"mod"` | `"post_d15"` | `A1a + Hinge-Off mod` (`post_d15`) — primary candidate |
| 6 | `s2b_a1a_a2b_postd15_a3b` | `True` | `True` | `"mod"` | `"post_d15"` | `A1a + Hinge-Off mod` (`post_d15`) + `D2` head-to-head |

- *Estimated budget:* `6` arms (`365` items, `14` workers, CPU-only, `1`-thread BLAS/OMP, `T1.1 + T1.5` `dev`-only): `~8–10 min` (`--out-dir studies/G05_S2_bloom_offset/dev_run_s2b --run-tag s2b --worker-timeout-s 14400`).

---

## 4. Pre-Registered `G05-S2b` Selection & Winner Rule (Zero Waivers)

1. **`Rule 1` (Parity):** `s2_0_s1_parity` matches `dev_run_s1b/` `s1b_a1b_a2a_a3` bit-for-bit (`0/77` raw event diffs, `max_abs_dt = 0.0`, `8/8` subdicts equal, `s1_diag_diffs = []`).
2. **`Rule 2` (Hard Safety, `29/29`):** Any eligible winner MUST pass all `29/29` hard safety gates (`22` vs `B3` + `7` `S2` gates), `nonfinite_count == 0`, `f1_max_inv_delta == 0.0`, `same_pitch_overlaps == 0/0`, `nonpos_dur == 0/0`, `short_lt_40ms == 0/0`, and `M7_06 = 6/6` soft target.
3. **`Rule 3` (`post_d15` Invariance):**
   - Both `s2b_a1a_a2a_postd15` and `s2b_a1a_a2b_postd15` MUST match `s2_a1a_b2_am_cd` bit-for-bit on `M50_snd`, `M100_snd`, `M250_snd`, `total_pred`, `TF1_snd` (`0.1729`), `ARI_snd`, `idsw/tp60`, `exact_k`, `G01–G04` `M50`/`TF1`, and `TA9` `M50`/`TF1` (note `gap200` and `Off50/Off100/Fr100/reverb_sweep` are expected to change because `offset_s` changes).
   - `s2b_a1a_a2b_postd15_a3b` MUST match `s2b_a1a_a3b` bit-for-bit on those same track/onset metrics.
   - All `post_d15` arms MUST match `pre_d15` `offset_s` (and `n_a2_hinge_fire`, `reverb_sweep`) bit-for-bit on identical underlying tracker outputs (`G05 TB` / `TA` vs `s2_a2a`/`s2_a2b` on `76/77` items unchanged by `A1a`, plus `M8_08`).
4. **`Rule 4` (Winner Selection & `strict` vs `mod` vs `A3b` Tie-Break):**
   - Restrict to `Rule 2`–passing arms satisfying `G05 TB all_12 TF1_snd >= 0.1710`, `G05 TB M50_snd >= 0.2196`, `G04_TB Off50_snd >= 0.0924`, `G03_TB Off50_snd >= 0.1310`, `macro5 >= 0.346680`, and `w42 >= 0.316448`. *(If `s2b_a1a_a2b_postd15_a3b` inherits `TF1_snd < 0.1710` from `A3b`, it is automatically excluded without waiver; if `s2b_a1a_a2b_postd15_a3b` somehow meets `TF1_snd >= 0.1710`, keep `A3b` only if it ALSO holds `TA9 >= 0.8443` and `G05 Off100_snd >= s2b_a1a_a2b_postd15 Off100_snd - 0.0020`.)*
   - Between `s2b_a1a_a2a_postd15` (`strict`) and `s2b_a1a_a2b_postd15` (`mod`): select **`mod`** iff `mod` lifts `G05 TB all_12 Off50_snd >= strict + 0.0050`, holds `G05 TB Fr100_snd >= 0.3550`, `g5d_08 Off50_snd >= 0.0250`, `M8_09 upper_oct_rec == 1.0`, `M7_06 == 6/6`, and `R0_06 max_trem_ev <= 3` (with `reverb_sweep <= 6/468`); otherwise select **`strict`**.
   - If neither `post_d15` arm beats `s2_a1a_b2_am_cd` on `Off50_snd` / `short_med_rel_F` / `G04` / `G03`, select `s2_a1a_b2_am_cd` (or `s2b_a1a_a3b` if `TA9 >= 0.8443` and `TF1_snd >= 0.1710`).
5. **`Rule 5` (Stop):** Report `G05_S2B_REPORT.md` (with strict `E6` isolation in `§8`, recording `R0_06` `fr100`, `M8_09` `ceil`-vs-midpoint note, `M5_02` `fr100`, `g5d_08`, and `M3_05` chord-release spreads), run `5/5` read-only review, summon independent **Entry 079** closure gate, and **STOP `G05-S2`** (**ZERO `S2c` loop!**).

---

## 5. Required `--selftest` Additions (Prior to `G05-S2b` Execution)

Before launching `G05-S2b`, after Entry 078 `GO` and implementing `§2`, run `python -I -B g05_s2_observer.py --selftest` (`>= 42` checks) and `python -I -B eval_g05_s2.py --selftest` (`>= 16` checks), covering:
1. `post_d15` rejected when `use_a2_hinge_off == "none"` (caller guard) and invalid `hinge_stage` rejected.
2. `post_d15` with `return_grid=True` raises `ValueError` (both `run_g05s2_track` and compiled `track_notes_g05s2`).
3. `apply_post_d15_hinge_g05s2` multiset FIFO mapping: arbitrary permutation of input `events` (and duplicate `(pitch, onset, pre_off)` triples) preserves exact `events` order and `track_id`s, consumes `100%` of keys, and raises on double-apply, missing key, or leftover key.
4. End-to-end `post_d15` `track_id` partition (and `D15` `cl["D15"]` output) bit-identical to `use_a2_hinge_off="none"` (while `pre_d15` may differ).
5. End-to-end `post_d15` `offset_s` (and `n_a2_hinge_fire` / `n_a2_hinge_skip_*`) bit-identical to `pre_d15`.
6. End-to-end `0.25×` vs `4.0×` scale invariance under `post_d15` (`max_dt = 0.0`, `ARI = 1.0`, `tracks_exact = True`).
7. End-to-end `L <-> R` swap invariance under `post_d15` (`max_dt = 0.0`, `ARI = 1.0`).
8. Unclustered (`need_cluster=False`, `*_SW`) apply path + unconsumed `_post_d15_pending` assertion + `pre_d15` default parity + `54/51/50` tracked-SHA count assertion + `causality_tag` (`+hinge-off-post-d15`).
9. Full `5/5` read-only code audit (including fresh custodian `83`-secret + `791` non-`dev` leak scan on `G05_S2B_ADDENDUM.md` and the edited `.py` files) + clean `dirty=0` git commit before launching `G05-S2b`.

---

## 6. Pre-Registered `G05-S2b` Predictions (`6` Predictions — Phase 2 Only; Entry 063 Rubric)

*(Stored `4`-dp scalars unless integer; graded strictly in `G05_S2B_REPORT.md §8` ONLY per `E6`. Do NOT read `§6` or `§7` during Phase 1 of an independent Director gate!)*

| ID | Target | Arm vs Anchor | Predicted Outcome | Explicit Falsifier |
|---|---|---|---|---|
| `S2B-P1` | Parity | `s2_0_s1_parity` vs `s1b_a1b_a2a_a3` | Exact `ok=True`, `0/77` ev diffs, `max_abs_dt=0.0`, `8/8` subdicts equal, `s1_diag_diffs=[]` | Any nonzero delta or differing event |
| `S2B-P2` | `D15` invariance (`A1a`) | `s2b_a1a_a2a_postd15` & `s2b_a1a_a2b_postd15` vs `s2_a1a_b2_am_cd` | Exact `0.0000` delta on `G05 TB` `M50 (0.2196)`, `TF1 (0.1729)`, `ARI (0.3112)`, `idsw/tp60 (0.1865)`, `exact_k (5/12)`, `G01–G04` `M50/TF1`, `TA9 M50 (0.8468)` & `TA9 TF1 (0.7473)` | Any nonzero delta on any listed onset/track metric |
| `S2B-P3` | Offset transfer (`mod`) | `s2b_a1a_a2b_postd15` | `G05 TB Off50_snd == 0.0722`, `short_med_rel_F Off50_snd == 0.0574`, `Off100_snd == 0.0940`, `Fr100_snd == 0.3605`, `g5d_08 Off50_snd == 0.0276`, `M8_02 Off50 == 1.0000`, `M3_05 Off50 == 0.8333`, `M8_08 m50 == 1.0000`, `reverb_sweep == 5/468 (2)` | `G05 TB Off50_snd < 0.0680`, `reverb_sweep >= 7/468`, or `M8_08 m50 < 1.0000` |
| `S2B-P4` | Cross-suite `Off50` (`mod`) | `s2b_a1a_a2b_postd15` | `G04_TB Off50_snd >= 0.1269` (`>= +0.0325` vs `s2_0`), `G03_TB Off50_snd >= 0.1700` (`>= +0.0370`), `TA9 Off50 >= 0.6960` (`0.6938 + 0.0025` from `M8_08`) | `G04_TB Off50_snd < 0.1200`, `G03_TB Off50_snd < 0.1600`, or `TA9 Off50 < 0.6800` |
| `S2B-P5` | `strict` vs `mod` (`post_d15`) | `s2b_a1a_a2a_postd15` vs `s2b_a1a_a2b_postd15` | `strict` holds `G05 TB Off50_snd == 0.0613`, `g5d_08 Off50_snd == 0.0414`, `reverb_sweep == 6/468 (3)`, `M7_06 fire == 0`; `mod` beats `strict` by `+0.0109` (`>= +0.0050`) on `G05 TB Off50_snd` | `strict` `Off50_snd != 0.0613`, `strict` `sweep != 6/468`, or `mod - strict < +0.0050` |
| `S2B-P6` | `A3b` combo & safety | `s2b_a1a_a2b_postd15_a3b` | Passes `29/29` hard gates (`M7_06=6/6`), `f1_max_inv_delta == 0.0`, `short_lt_40ms == 0/0`, `r0_scale_inv` `True/True`; inherits `G05 TB TF1_snd == 0.1705` (`< 0.1710`) and `TA9 <= 0.8445` from `s2b_a1a_a3b` | Any of the `29` hard gates fails, `TF1_snd != s2b_a1a_a3b TF1_snd`, or `f1_max_inv_delta > 0.0` |

---

## 7. Exhaustive Non-Blocking Errata for Byte-Frozen `G05_S2A_REPORT.md` (`ff4c7710...`) — Phase 2 Only

*(All `5/5` reviewers approved `G05_S2A_REPORT.md` `ff4c7710...` with `0` blockers and `0` table mismatches [`1,076/1,076` + `90/90` + `18/18` cells exact]; `ff4c7710...` stays byte-frozen and every unique non-blocking nit from `#663–#667` is logged here and carried into `G05_S2B_REPORT.md`.)*

1. **`[M-N1]` (`§2 L51`):** `G02 TA 0/54` and `G03 TA 0/54` are `total_raw_tot` (`0/28` dedicated + `0/26` mixed-reverb raw each), not dedicated-only (all `0`).
2. **`[Mu-N1]` (`§7.1 L318`, `§7.2 L327`):** `s2_a2b`'s `G05 TB ARI` jump (`0.3112 -> 0.3723`) is driven entirely by `g5d_07` flipping `0.0000 -> +1.0000` on `6` `m50_snd_tp` notes (`+1/12 = +0.0833`); excluding `g5d_07`, `G05 TB ARI` drops `0.3395 -> 0.3152` (`a2b`, `-0.0243`) and `0.3055` (`a2a`, `-0.0340`).
3. **`[Mu-N2]/[A-N1]/[M-N2]` (`§5.2 L227` `M8_09`):** Also includes `clavinet` (`track 1`) `(49, 2.2495, 2.89 -> 2.79)` (vs GT `2.80`, `+90 -> -10 ms`) in both `a2a` and `a2b` (accounting for `per_item_hinge_fire = 2` / `5`).
4. **`[A-N3]/[P-N1]` (`§5.1 L213`, `§5.2 L227` `M8_09` `fr100`):** `M8_09` `fr100` rises (`0.8250 -> 0.8312 -> 0.8493`) while `off50` drops (`0.6250 -> 0.5000 -> 0.3750`) due to `ceil`-vs-midpoint rasterization (`events_to_grid100:L427` vs `B1._score_frame_grid_100ms:L2813–2814` on half-frame GT offsets `0.65/1.35/2.05`); `mod` drops `tp 33 -> 31` (`ceil`-vs-`ceil` F1 `0.8372 -> 0.7848`), and `p=40` (`1.25` vs `1.35`) stays matched only via `+1e-9` (`eval_g02_dev.py:L119`).
5. **`[A-N2]/[P-N2]` (`§5.4 L246` `R0_06` & `M5_02`):** On `R0_06`, `strict` (`2` fires) lifts `fr100 0.8444 -> 0.8837`, while `mod` (`3` fires) trims the first split fragment of the `14.13 dB` tremolo note `(56, 1.1517, 1.87 -> 1.57, -300 ms)`, dropping `fr100 0.8837 -> 0.8000` (masked in `off50=0.3333` because `1.87` was already `-480 ms` early) — real-audio confirmation of Entry 077 `§2(g)`. On `M5_02` (GT `0.50`), `mod` pulls `0.91 -> 0.35 (-150 ms)`, `off50` stays `0.0000`, `fr100 0.6154 -> 0.8571`.
6. **`[A-N4]` (`§5.4 L245` `M1_06`):** Dropped TP `(67, 0.13, 0.29)` is on `track 1` (`warm_pad`, slow-attack `55/62/67` chord at `0.08..2.60`, not `mk80_ep` `track 2`); `off50` (`0.1176 -> 0.1250`) and `tf1` (`0.4706 -> 0.5000`) rise strictly from `n_pred 8 -> 7` denominator shrinkage.
7. **`[A-N5]/[M-N4]` (`§6.1 L257–266, L276`):** `d1_fm/prev_s/rem_res` and `d2_res/skip_7b` columns show `(ALL)` counts (`G05`: `d1_fm = 476/472`, `prev_s = 464/461`, `d2_res = 46/33`, `skip_7b = 0/0`); `a3c` `d1_fm - prev_s` gap is `+11` (`G05`) / `+19` (`ALL`); `n_a3_vib_merges` `G05: 31 -> 22 (a3a) / 29 (a3b) / 20 (a3c)`.
8. **`[A-N6]/[P-N7]` (`§3.3 L106` `g5d_08`):** All `3` matched `a2b` shifts belong to `track 1` (`Wing Tack Piano - Bright`, `rel = 325 ms`); `p=69` exact `tol = 204.46 ms` (`-190.7 -> -270.7 ms`).
9. **`[A-N7]/[M-N6]/[P-N7]` (`§3.3 L107` rounding & track diffs):** `g5d_09` `16/24` (`33/48` total) is raw `track_id` string inequality (optimal Hungarian relabeling: `16/23`, `33/47`). `89%` (`88.9%`) uses rounded `-0.0093` (`0.1636 - 0.1729`) vs unrounded `-0.009367` (`88.3%`) / `paired_stats` `-0.0094` (`87.9%`); `11`-mix `+0.0010` matches unrounded `+0.001018` (`0.161864 - 0.160845`) vs `4`-dp `0.1619 - 0.1608 = +0.0011`.
10. **`[Mu-N3]` (`§4 L190`, `§5.3 L240`):** `s2_a1_a2a` reaches `G04_TB Off50 = 0.1104` (`+0.0011` above `s2_a2a 0.1093`, vs `a1a +0.0001` alone); `M3_05` chord release spreads `|off_hi - off_lo|` shift `20/60/40 ms -> 0/60/260 ms` (flag chord-release consensus for `G05-S3`).
11. **`[P-N3]/[M-N3]/[A-N7]` (`§5.4 L247–249` `S2-A3` `TA` diffs):** `1/3/3` count `m50/off50/off100/tf1` diffs; incl. `fr100`: `3/3/5` (adding `M8_01`, `M8_06`); raw event diffs: `7/4/10` (adding `M8_02` `p=61` `1.27->1.23 s`). Under `a3b`, `M1_04` adds `40 ms` FP `(61, 0.79, 0.83)`, `M1_07` shifts `p=53` `1.6387 -> 1.51`, `M7_10` also shifts `p=63` `0.6062 -> 0.5958` alongside FP `(54, 0.41, 0.49)`.
12. **`[P-N4]/[P-N5]/[M-N5]/[M-N7]/[M-N8]/[M-N9]/[Mu-N4]`:** `s2_a2a` `TA` `tf1` diffs (`5/65`, incl. `M3_03 0.4348 -> 0.6087 k 2->3`); `TA` `fr100` `W/T/L` `56/8/1` (`strict`, `TA9_fr100 0.7697 -> 0.8032`) vs `58/4/3` (`mod`, `0.8144`); `L246` triples are `m50/off50/tf1`; `s2_a1_a2a` pullback quantiles `ALL 40/100/240/700.0`, `G05 40/120/252/659.6`, `G05 TB 40/120/280/420.0`; `§3.5` prints `3/6` metrics for `a3c vs a3a` (omitting `m100 -0.0001`, `off100 -0.0007`, `fr100 -0.0016`) and `a2*` `m50/m100` (`0/12/0`), with JSON IEEE `-0.0` at `L167–168`; `s2_a2a` shield `ARI` `G04 0.4489 (-0.0025)`, `G03 0.5522 (+0.0056)`; `M8_01..03` error arrays are `don`-matched GT-index-ordered multisets; `s2_a3a` `TA8 = 0.8410` matches stored `0.841` verbatim.
