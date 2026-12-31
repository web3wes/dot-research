# `G02-S1b` Addendum · Single Bounded Surgical Refinement (`Entry 042`, Hard Cap = 1)

- **Date:** `2026-12-17 00:02 UTC`
- **Authority:** Director Entry 042 (`#285`, `CONDITIONAL GO`), specialist audits (`@mathematician #286`, `@acoustician #287`, `@musician #288`, `@perceiver #289`), `@custodian` receipt (`#283`), `G02_S1_REPORT.md`.
- **Preservation:** `dev_run_s1/` (`g02_s1_dev_results.json 116591c4...`, `g01_shield_results.json bd432f8e...`) is preserved untouched. `G02-S1b` writes strictly to **`dev_run_s1b/`**. Frozen `B1` (`g01_s3_observer.py 8a042700...`, `S3a` + `assign_tracks_s3b`) remains untouched (`0.000e+00`). `blind_v2_queries_opened == 0`; `0` real audio enrolled. **Zero `G02-S1c` loop permitted.**

## Consolidated `F01–F22` Changes (All `6/6` Voices Integrated)
1. **Front-end & Helpers:**
   - **F01 (`#283`):** Moved `install_blind_guard()` out of import into `run_selftest()` / `main()` (matching `B1`).
   - **F02 (`#288` #5):** Added explicit `500 ms` causal `env_hist_500_tot` (`hist_500 = 25`) to `extract_bloch6_temporal_front_end`.
   - **F03 (`#286` #1, `#289` #1):** Fixed `_detect_am_periodic` `if/elif` dead-code bug (check rebound before dip), lowered `len(win) < 6`, and added crisp `46 ms` `p_fast_hist_db` ring (`is_am = AM(h_hist_db) or AM(p_fast_hist_db)`) to bypass `350 ms` Hann AM washout on low-register tremolo (`MIDI 54` `R0_06`).
   - **F04 (`#288` #2):** Recorded `last_tap[k]["t_off_s"]` in `_close_note`; inactive re-entries use `dt = min(t_s - t_on, max(0, t_s - t_off))`, and same-pan vetoes advance `t_off_s = t_s, tot = post_tot` for multi-tap feedback (`A5_03/13/14`).
2. **Active-Bed Prediction & Residual Innovation (Steps 2–3):**
   - **F05 (`#286` #2, `#287` #3):** Added immutable `admit_f` (never backtracked) and `from_res`. Set `H_k^pred = H_k^inst` during initial multi-res Hann attack (`<= 4` hops for `k < 60`, `<= 2` for `k >= 60`).
   - **F06 (`#286` #4b):** One-shot `h = 2..12` pickup-comb `w_h` adaptation at `age_admit >= 3/2` when `shares >= 0.60` & `cd_k < 0.15`.
   - **F07 (`#288` #1):** Trace-rescaled `V6_ema[t]` to instantaneous `V6_tot[t]` power on `diff_mask` (`V6_ema * (I_tot / I_ema)`) — smoothed direction with zero `61 ms` energy overhang.
   - **F08 (`#287` #4):** Added `8`-frame residual `dV_ring`; `use_res_snap` searches `[t-5..t+2]` (`-100..+40 ms`) with `c_min = np.min(curve)` and `P_fast` fallback for dark plucks (`< 950 Hz`).
   - **F09 (`#287` #2):** Anchored `p_mix_peak` with `0.02 * env_hist_500_tot` peak.
   - **F10 (`#285` E4):** Required `len(b_excl) >= 2` (or `b1_k in b_excl` with `p_res_h1 >= 0.004 * p_mix_peak`) for `rho_ex` override.
   - **F11 (`#289` #5):** Power-weighted `dop_k` (matching `_key_stats`).
   - **F12 (`#289` #2):** Replaced `1`-hop `1.8×` rise with `3`-hop `r3 = p_res_tot / min(p_res_hist[-3:]) >= 1.8` and `streak_start_rho < 0.75 * tau_req`.
   - **F13 (`#286` #6b, `#287` #2/#5c, `#289` #4):** Filtered `res_cand` BEFORE `async_nov` using `DoP`-independent decaying-tail veto (`P_tot_k < 0.50 * env_hist_500_tot_k` unless `+3 dB` `P_fast` jump + `cd_h1 >= 0.25` + `tb1_res >= 10 dB`), scoped `just_closed` clack filter (preserving legato handovers), and candidate-local `t+1` survival (`p_h1_nxt >= 0.50 * p_h1_now`, `tb1_nxt >= 6.0`).
   - **F14 (`#286` #2/#4a, `#287` #1/#3):** Shared `_harm_guard_allows` on `bmask_guard` & `r=2,3,4`: immutable `admit_f` lockout (`6` hops `ka < 60`, `4` hops `ka >= 60`, bypassed only by hard opposite-ear `cosLR >= 0.50`), otherwise requiring either intensity-only `(L, R)` pan (`cosLR >= 0.35`, `disp_ka < 0.22`, `p_res_h1 >= 2.5 * pre3`) OR differential CDOD (`cd_h1 >= 0.25`, `cd_par <= 0.08`, `>= 3.5× cd_par`, `>= 2.5× pre3`, plus `>= 4.0×` & `r3 >= 2.5` for `h >= 3` under `dop_ka < 0.80`).
   - **F15 (`#286` #6a):** `2`-hop (`40 ms`) cooldown for non-harmonic extra triggers (preserving `10 nps` `M4_01` & `Tier B`).
   - **F16 (`#288` #5, `#289` #3):** Cross-frame harmonic-lead-time deferral of `k_r` when lower `k_sub` has `streak >= 1` or is pending, plus retroactive pop (no stub) of residual-only (`from_res=True`) co-located upper harmonics admitted `<= 2` hops before `k_lo`.
3. **Offsets, Restrike & `S3a` Gates (Steps 4–8):**
   - **F17 (`#287` #5a):** Fast `>= 950 Hz` assist sums strictly over `free_sh` (not all `b_sh`).
   - **F18 (`#284` #2, `#287` #5b, `#288` #4, `#26a`):** Moved `is_disc` Pass 1 `async_nov_p1` BEFORE Step 5 restrike; included recently admitted `t - admit_f <= 2` active notes + `key_h10` + full-spectrum `46 ms` Hann main-lobe `max(45 Hz, 0.025*f)` exclusion around `entering_h14`; deferred Step 5 `not is_disc` when `(t±1) in cand_set`; gated Step 5 by `(is_disc and sf_tot >= 0.22)` or strict band-local peak (`sf_k >= 0.45, j16 >= 2.0, cd_hi >= 0.45, >= 4× base, dop >= 0.65, not is_am`).
   - **F19 (`#285` E2, `#286` #5):** Restrike `H` / `H_max` initialized from separated KL-MM share / `dv_inc` (not raw overlapped `tot_r`).
   - **F20 (`#285` E1/E3/E4, `#286` #3, `#288` #3, `#289` #4):** Strict `async_sub_set = set(stag_found)` on full-mix & `None` on residual `S3a`; removed dead code at `L1274`; stripped `bmask_guard(S_solved)` from `rem_res` (unless `cosLR >= 0.50`); gated Step 8 entry on falling `cd`-only (`sf_tot < 0.12`) and all-decaying frames unless `+3 dB` & `tb1_res >= 12 dB`; sorted `S_res` ascending against `active | S_solved | accepted_res`; marked `last_key_trig_f[k] = t` for all evaluated `rem_res`.
4. **Harness & Selftests (`26/26`):**
   - **F21 (`#288` #5, `#289` #5):** Fixed `eval_g01_shield.py#L122` to `eid.endswith("_rest")`.
   - **F22 (`#284` #3, `#288` #5):** Added `#25` (decaying AM + bright `E2` saw `1/1` + stereo phaser `F#2` `1/1`) and `#26` (zero companion-note splits + `0.80 s` long-note `t_off_s` Wallach veto).
