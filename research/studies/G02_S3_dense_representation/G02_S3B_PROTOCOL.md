# `G02-S3b` Pre-Code Protocol — Dual-Clock `10 ms` Onset Anchor, Rolled-Chord Release, Parked `S1b` Fixes & Frozen `S2b` Integration

- **Branch / Methodology:** `R71-Branch-G` (`v10`, `GOAL 1.2.0`, `EVIDENCE_PRESERVATION.md`, CPU-only, `0` real audio enrolled, degree-`0` gain-invariant, `0` `blind_v2` queries).
- **Date (UTC):** `2026-12-17`
- **Authorization & Parent Decisions:** Entry 039 (`#260`), Entry 043 (`G02-S1` close), Entry 046 (`G02-S2` close), Entry 049 (`#352` unanimous `5/5`, `Choice 3` -> binary auto-freeze -> `T1–T4`), `#354` Custodian receipt (`c1v2_c3_row.json`).
- **Frozen `G02-S3a` Backend (Entry 049 Auto-Freeze, `0` bytes changed):**
  - `studies/G02_S3_dense_representation/g02_s3_observer.py` — `117,932 B`, `SHA-256: 4fcab7545441a027c4c1fe25bbce364f97dbc33a515700f8aa0ba67b72976fe7` (`26/26` selftest).
  - `C1_v2 + C3` row receipt: `dev_run_s3ab/c1v2_c3_row.json` (`6,883 B`, `SHA-256: d0e0367741bcda33c9a570320765076f8506eac9d1d0936297622ea0c421bb7e`, `10/10 PRE == POST`, `wall=161.31 s`, `r0_scale_diff=0.0e+00`, `blind_v2_queries_touched=0`). Result: `raw=0.4530, tr4=0.4997, snd=0.5331, f2=0.6320, g1f2=0.6233, g1tb=0.4934, M1=0.6906, TOT=2,904/2,812, W/T/L=8/1/1`, **`[vs C0] REJECT (mean_d=+0.0043 < +0.0050)`**.
  - **Auto-frozen status:** **`C1_v2` (`Choice 1` fallback, `DEFAULT_CFG`: `use_c1=True, use_c2a=False, use_c2b=False, use_c3=False, use_c4_eq=False, max_poly=8`)** — **`G02-S3a PARTIAL / GATE MISS (+0.0026 < +0.0050) — precision-clean bug-fix backend`** (`-77 FP` at `-2 TP` vs `B1`, `8/10` `W/T/L`, `4/4` `G01_TB`, `A1 +0.0166`, `M1 +0.0034`).
  - **Permanently untouched parent references (verified at runtime & `PRE == POST`):**
    - `B1`: `studies/G01_S3_unified_tracker/g01_s3_observer.py` (`8a042700062e63e61b81de1c33f5fee3c8f14609796986022ca2a3090b27ca7f`)
    - `S1b`: `studies/G02_S1_residual_tracker/g02_s1_observer.py` (`c659c0b31f95dfbdd73197608c89e1ce8c74751e3d198c6ed66f1ea29a818ef8`)
    - `S2b`: `studies/G02_S2_track_clustering/g02_s2_clusterer.py` (`cc7f49fa3fec2413f7a4f7d9441a27dfae39094cc8760acf9e7b87e4704a36e2`)
    - `S3a`: `studies/G02_S3_dense_representation/g02_s3_observer.py` (`4fcab7545441a027c4c1fe25bbce364f97dbc33a515700f8aa0ba67b72976fe7`)
- **Hard Refinement Cap:** `1` initial dev run (`G02-S3b`, `dev_run_s3b/`) + **at most `1` targeted refinement (`G02-S3b_b`)** if a concrete, line-verified bug blocks promotion. **ZERO `G02-S3b_c` loop.**
- **Blind Partition Status:** `G02 blind_v2` (`Tier A` `bd260e08...`, `Tier B` `ba0ea1ad...`) remains **100% SEALED (`blind_v2_queries_opened = 0`)**.

---

## 1. Single Active Research Question & Primary-Evidence Root Causes

**Active Question:** Starting from frozen `S1b` (`c659c0b3...`) + frozen `G02-S3a` (`C1_v2`, `4fcab754...`), does closing the `M50 -> M100` onset-timing gap (`+0.0482` raw / `+0.0601` `SND`), releasing the `120 ms` rolled-chord harmonic lockout on crisp `>= 950 Hz` evidence, repairing the five line-verified `S1b` tracker defects, and integrating untouched frozen `S2b` (`cc7f49fa...`) produce a material, general, regression-safe gain on `G02 dev` (`Tier B` + `Tier A`) and the `G01 dev` shield (`A3/A4/A5/A6b/gt_01..11`)?

### 1.1 Exact Primary-File Baselines (`g02_b1_dev_baseline.json`, `g02_s1b_dev_results.json`, `g01_shield_results.json`)

| Slice | `B1` (`8a042700...`) | `S1b` (`c659c0b3...`) | Gap / Target |
|---|---:|---:|---|
| `G02_TB` `M50` raw (`mean`) | `0.2691` | `0.2798` (`0.3797` `SND`) | Primary headline; `+0.0482` raw / `+0.0601` `SND` lag to `M100` |
| `G02_TB` `M100` raw (`mean`) | `0.2996` | `0.3280` (`0.4398` `SND`) | Ceiling reference for `10 ms` onset anchor |
| `G02_TB` `Off50` raw (`mean`) | `0.1397` (`0.1416` crisp) | `0.1389` (`0.1308` crisp) | `g2d_01` regressed `0.4337 -> 0.3292` (`-0.1045`) |
| `G02_TB` `Fr100` raw (`mean`) | `0.3294` | `0.4043` | Must not collapse |
| `G02_TB` `TrkF1` (`s3b` / `S2b`) | `0.1302` (`sw=126`) | `0.1378` (`sw=149`) | `S2b` replaces `s3b` in Stage `F1` |
| `G02_TA` `M4` `M50` / `M100` | `0.6024` / `0.6479` | `0.6024` / `0.6479` | `M4_02` strum `61` `-75 ms` early, `66` locked out |
| `G02_TA` `M5` `M50` (`np/ng`) | `0.9500` (`7/8`) | `0.9000` (`6/8`) | `M5_01/02=1.0`, `M5_03/04=0.80` (`2/3`, 3rd strike missed) |
| `G02_TA` `R0` `M50` / `rest` | `0.7286` / `2/42` | `0.7905` / `2/42` | `R0_04 rest=2/14`, `R0_06 m50=0.80` (`tremolo_ev=2`) |
| `G01` `A3/A4/A5c` `M50` | — | `0.6199 / 0.6948 / 0.9697` | `A5 rest=0/36`, `A4_07=0.40`, `A4_08=0.40`, `A5_18=0.6667` |
| `G01_TB` `gt_01/02/06/11` `M50` | — | `0.6141 / 0.3478 / 0.2545 / 0.2463` | Mean `0.3657` (`gt_01/02` high-leverage `pad+arp`) |

### 1.2 Pre-`S3b` Line-Verified Read-Only Root-Cause Probe Findings (`g02_s2_event_cache.json` + live traces on `dev` WAVs, `0` edits)

1. **`S1b` `early50` errors (`17` raw / `24` `SND` vs `31` raw / `41` `SND` `late50`) are overwhelmingly low-register pre-ring / `L806` back-snap:**
   - `g2d_01`: `('0', 41, -52 ms)`, `('0', 41, -58 ms)`, `('0', 37, -67 ms)` — all `k <= 41`.
   - `g2d_04`: `('0', 29, -119 ms)`, `('0', 39, -73 ms)` — all `k <= 39`.
   - `g2d_05`: `('0', 36, -56 ms)`, `('0', 36, -119 ms)` — bass `k = 36` (plus two `k=56/67` at `-52 ms`).
   - `g2d_06`: `('1', 46, -63 ms)`, `('0', 32, -117 ms)`.
   - Cause: `L837–842` snaps `P_fast[:, b1_n]` up to `-3` hops (`-60 ms`) back on `k <= 46` where the `46 ms` Hann mainlobe (`±22 Hz`) bleeds across adjacent semitones, and `L806` scans `t - 5` (`-100 ms`) on `use_res_snap`. Therefore, `S3b-1` MUST replace `L830–842` `< 950 Hz` `P_fast[:, b1_n]` snapping and search **strictly around immutable `times[t]`** in both directions (backward and slightly forward).
2. **`M4_02_param_acoustic_guitar_strum` (`25 ms` stagger: `42@0.15, 49@0.25, 54@0.275, 58@0.30, 61@0.325, 66@0.35`):**
   - `S1b` emitted `61@0.25` (`-75 ms` early — pulled onto `42/49` because `61 = 3 * f42`!) and missed `66@0.35` (`+75 ms` after `54`, locked out by `L912` `lock_hops = 6 = 120 ms` for `ka = 54 < 60`!).
3. **`g2d_01 T0` (`Fretless - Trilogy Double Wide`) `18/18` late offsets (`med = +343 ms` vs `B1 +53 ms`):**
   - `S1b` `L1213` fast offset assist requires `key_h_short` (`f >= 950 Hz`), which is **empty for `k <= 42`**, leaving bass notes entirely on `350 ms` Hann `H_k` (`V6_tot`)!
   - Live trace of `g2d_01` `k=39` (`0.402–0.589 s`): `P_fast` drops `-3.4 -> -15.1 -> -18.8 dB` (`0.57 -> 0.61 -> 0.65 s`, **`-11.7 dB` in `40 ms`**), while `P_tot` (`350 ms` Hann) only drops `-1.6 -> -5.2 -> -10.7 dB` (closed late at `0.69 s`, `+101 ms`).
   - Live trace of `g2d_01` `k=32` (`0.0–0.348 s`): `P_fast` drops `-16.9 -> -20.7 dB` (`0.61 -> 0.65 s`), while `P_tot` stalls at `-15.8 / -16.5 dB` (`> -19 dB`), bridging straight into the next `32` at `0.804 s` (closed at `1.15 s`, `+802 ms`)!
4. **`R0_04_trap_hall_rest` (`rest = 2/14`, `43` closed `0.83 s`, `50` closed `1.15 s`, rest window `[0.95, 2.45]`):**
   - Live trace showed **`am_hits = [41..57]` (`0.83..1.15 s`)** on `R0_04` even though `50`'s fixed-`b6` `P_fast` curve has **`max_reb_pf = 0`**!
   - Cause: `L1185–1192` sums `P_fast[t, am_b]` over a **time-varying** `free_b` subset without per-band peak normalization. When partner `43` closes at `f=41` (`0.83 s`), `50`'s `free_b` suddenly expands, producing a fake upward step in `p_fast_hist_db` that latches `is_am = True` for `17` frames, disabling `(b)` steep close (`L1226`), `(d)` dispersion reverb close (`L1259`), and raising `(c)` `low_cnt` to `3`. Also `50`'s `dop_now` drops to `0.64` at `f=47` (`0.95 s`, `h_rel = -13.6 dB`), just missing `0.65 * dop_on` (`0.6305` for `0.97` vs `0.65 * 0.99 = 0.6435`), and `S1b` omitted `B1`'s diffuse-subtracted `dir_ratio <= 0.03` close (`B1 L2068`).
5. **`R0_06_trap_clack_and_tremolo` (`m50 = 0.80`, extra `66 @ 1.59–1.63 s`):**
   - Live trace: `[R0_06 S3a] S=[54, 66] async_nov={66} sub={66}`. The `40 ms` ghost `66 = 54 + 12` was emitted directly by `_check_octave_stagger` (`L751–786`) during `54`'s active tremolo (`is_am_map[54] = True`, `am_hits = [64..123]`), because `_check_octave_stagger` never checks `is_am_map.get(ka, False)`!
6. **`A5_18_trap_delay_s` (`180 ms` mono slapback, `-6 dB`, `m50 = 0.6667`, false split `42 @ 0.19 s`):**
   - Live trace: `[W] k=42 t=0.190 rs=True dt=0.190 ratio=1.565 cd_k=0.107 dp=0.001 -> False`. Because `42` is **still sustaining** (`0.0–0.75 s`) when the `-6 dB` delayed copy arrives at `0.19 s`, `post_tot` adds coherently on top of `pre_tot` (`1.565 * peak_tot > 0.80 * peak_tot`), while the **incremental** energy `(post_tot - pre_tot) / peak_tot` is `~0.48 <= 0.80` with tiny phase disruption `cd_k = 0.107` and identical polarization `dp = 0.001`!
7. **`M5_03` (`2/3`), `M5_04` (`2/3`), `A4_07` (`2/3`), `A4_08` (`2/3`):**
   - Live trace of `M5_04` `t=57 (1.15 s)`: **`[RS_EMPTY] k=53 t=57 (1.15) ent=[48, 49, 50, 51, 55, 56, 57, 62, 63, 67...] len_eh=362`!** Raw unverified `async_nov_p1` captured broadband onset splatter from `53`'s own restrike, expanded `key_h10` + `±max(45 Hz, 0.025*f)` to **`362` bands**, and erased `53`'s own `b_excl_hi` & `b_excl_16` (`L1365`)!
   - Same mechanism hit `A4_07` `t=17 (0.35 s)` (`ent=[56, 57, 58, 62, 63, 65]` dragged `j16` from `+2.14 dB` down to `-0.19 dB`, `cd_hi` from `0.693` to `0.184`) and `t=30 (0.61 s)` (`ent=[69, 102]` dragged `j16` from `+0.56 dB` to `+0.11 dB` despite `cd_hi = 0.811`, `17.6x` base!).
   - `M5_03` `t=34 (0.69 s)`: `ent=[]`, `cd_hi = 0.307` (`base = 0.001`, **`307x`**!), `j16 = +1.83 dB`, `cd_k = 0.243` — missed strictly because `0.307 < 0.35` (`L1378`).
   - `A4_08` (`mk80_ff -> clav_pp -> clav_pp`): `0.60 s` is deeply masked under `mk80_ff` (`sf=0.030`); `1.10 s` (`sf=0.291, cd_hi=0.559`) was delayed to `1.35 s` — recorded honestly without any `A4_08`-specific hack.

---

## 2. Exact Architecture & Modular 1-Factor Specifications (`T1–T4`)

New file: **`studies/G02_S3_dense_representation/g02_s3b_observer.py`** (self-contained tracker module importing untouched `B1`, `S1b`, `S2b`, `S3a` via `importlib` with explicit runtime SHA-256 verification; `install_blind_guard()` strictly inside `run_selftest()` and `main()`, `AST top_calls == []`, `"composition.json"` in `FORBIDDEN`, `allow_pickle=False`).

### Stage `S3b-0` — Honest `S3a` Backend Wiring (`T1`, `0` tracker-logic changes)
- Keep `S1b`'s `20 ms` tracker logic & `_extract_causal_s3a` (`L608` `0.12 s` cap) **100% unchanged**.
- Calibrate with **`calibrate_g02s3_zero_shot(bank48)`** (and `calibrate_g02s3_zero_shot(bank441)` for `G02 Tier B 44.1 kHz`, `{**cal48, **build_parametric_88key_basis_s3(bank441)}` for `G01` `44.1 kHz` matching `eval_g02_s3ab.py`!).
- Compute exact `(n_frames_ex, t_span_ex)` from `ex["centers_samp"]` (returning `c_pts` in `_extract_causal_s3a`):
  $$n_{\text{frames}} = \max(1, |\text{c\_pts}|), \qquad t_{\text{span}} = \begin{cases} \frac{\max(\text{c\_pts}) - \min(\text{c\_pts})}{f_s}, & |\text{c\_pts}| \ge 2, \\ 0.0, & |\text{c\_pts}| = 1. \end{cases}$$
- Pass explicit **`n_frames=n_frames_ex, t_span=t_span_ex, cfg=FROZEN_S3A_CFG`** at **all 3** `infer_frame_s3a` call sites (`L1438` checkpoint, `L1486` full-mix, `L1579` residual), where `FROZEN_S3A_CFG = S3aConfig(use_c1=True, use_c2a=False, use_c2b=False, use_c3=False, use_c4_eq=False, max_poly=8)`.
- **Benchmark & fallback rule (`T4`):** Compare `S3b-0` (`C1_v2`) against `S1b` (`B1` `C0`). Also verify `L1438` `need_checkpoint` close count doesn't spike prematurely on quiet sustained notes (`#351`). If `S3b-0` degrades **`G02_TB M50_raw` by `> 0.0040` AND `G02_TB M50_snd` by `> 0.0040`**, OR degrades **`G01_TB M50_mean` by `> 0.0050`**, OR breaks any Tier-A control, **revert backend to `S3aConfig(use_c1=False, ...)` (`C0` = `B1` bit-exact)** before running `S3b-1..3`!
- *(Also run a `S3b-0_c0` parity smoke on `G02 Tier A R0_01` verifying bit-exact match with `S1b` `c659c0b3...`.)*

### Stage `S3b-1` — Auxiliary `10 ms`-Hop Dual-Clock Stereo `s50` Onset Anchor (`T2`)
- **Main tracker clock stays `20 ms` (`lam = 0.72`, `alpha_rev`, `lock_hops`, `KL-MM` completely untouched).**
- **Auxiliary `10 ms`-hop stereo STFT (`short = 46 ms` AND `mid = 140 ms`; `sub/low` stay `20 ms`):**
  - `hop_10 = max(1, int(round(0.010 * bank.sr)))`, `n_10 = max(1, int(math.floor(len(wav) / hop_10)))`, `centers_10 = min(arange(n_10) * hop_10 + hop_10 // 2, len(wav) - 1)`, `times_10 = centers_10 / bank.sr`.
  - Compute per-channel Parseval power `P10_sh_L, P10_sh_R` on `bank.res_idx["short"]` (`Mh["short"]`) and `P10_mid_L, P10_mid_R` on `bank.res_idx["mid"]` (`Mh["mid"]`), using the exact same `bank._frame_stft_batch` and `_bloch6_from_z` scaling. Also store `floor_10 = 1e-6 * max(mean(0.5*(P10_sh_L+P10_sh_R)), 1e-30)` (degree-`0` homogeneous!).
  - **Symmetry:** Use `P10_sh = 0.5*(P10_sh_L + P10_sh_R)` and `P10_mid = 0.5*(P10_mid_L + P10_mid_R)` by default; if candidate `pol_unit` (or `dV_pos_t`) satisfies `|ILD| = |PL - PR| / (PL + PR + fl2) >= 0.40` (with exact tie `|PL - PR| <= 1e-12 * (PL + PR)` falling back to `L+R`), use the dominant ear's `P10_*_c` — strictly `L <-> R` equivariant and degree-`0` scale invariant!
- **Per-note band selection (excluding pre-existing notes active AT `tau`):**
  - For candidate pitch `k_new` detected at **immutable `t_det = float(times[t])`**:
    - `prev_active_at(tau)`: all notes `ka != k_new` currently in `active` with `float(active[ka]["onset_s"]) < t_det - 0.040` **PLUS** recently closed notes in `finished_events` with `ka != k_new`, `offset_s >= t_det - 0.120`, and `onset_s < t_det - 0.040`, that overlap `[tau - 0.020, tau + 0.020]`. (Simultaneous co-onset chord partners entering within `[t_det - 0.040, t_det]` are **NOT** excluded!)
    - For `res` in `("short", "mid")`: define `B_k_res` = bands of `key_h10[k_new]` in `bank.res_idx[res]`. Exclude `bmask_guard[ka]` for `ka in prev_active_at(tau)` at each `tau` (more strictly, to keep a monotonic comparison curve without subset-jump artifacts, take the **intersection** `B_excl_res = B_k_res \ union_{ka in occ_window} bmask_guard[ka]` where `occ_window` are notes active in `[t_det - 0.060, t_det + 0.020]` with `onset_s < t_det - 0.040`; if empty, try `mid`; if both empty, keep un-snapped `t_det`!).
    - **Wait — verify no `L <-> R` or low-pitch blind spot:** `k <= 39` has `B_k_short == empty`, so it automatically selects `mid` (`140 ms`, `f >= ~290 Hz` i.e. `h >= 5..6` for `k=32` `52 Hz`). Prefer `short` whenever `len(B_excl_short) >= 2` (or `>= 1` if `sum(w_h[B_excl_short]) >= 0.10 * sum(w_h)`), else `mid` whenever `len(B_excl_mid) >= 1`.
- **Replace `L830–842` `< 950 Hz` `P_fast[:, b1_n]` snap (and avoid double-backtrack!):**
  - Search window around **immutable `t_det = float(times[t])`** (NOT already-snapped `L803–842` `on_s`!):
    - If `use_res_snap`: `W = [max(0.0, t_det - 0.100), min(dur_s, t_det + 0.040)]` (no longer using coarse `20 ms` `L806`!).
    - Else (standard admission): `W = [max(0.0, t_det - 0.080), min(dur_s, t_det + 0.040)]` (note: if `t == 0`, return `0.0` directly).
    - Also inspect `L827–836` forward snap ONLY when `S_len >= 2` and `t_det` sits inside pre-onset silence (`s50` in `W` naturally finds `+10..+40 ms` when the true attack rises just after `t_det`!).
- **Baseline-subtracted amplitude `s50` (`sqrt(P)` 50% crossing) & `rt20-80` crisp-vs-swell gate:**
  - Let $P(\tau) = \sum_{b \in B_{\text{excl,res}}} P_{10,\text{res}}(\tau, b)$ for $\tau \in W$, and amplitude $a(\tau) = \sqrt{\max(P(\tau), 0)}$.
  - Baseline $a_0 = \min_{\tau \in W_0} a(\tau)$ where $W_0 = [\max(0, t_{\text{det}} - 0.120), \min(t_{\text{pk}}, t_{\text{det}})]$, peak $a_{\text{pk}} = \max_{\tau \in W} a(\tau)$ at $\tau_{\text{pk}} = \arg\max_{\tau \in W} a(\tau)$.
  - Require contrast $(a_{\text{pk}} - a_0) > \sqrt{10 \cdot \text{floor}_{10}}$ and $a_{\text{pk}} \ge 1.50 \cdot \max(a_0, 10^{-30})$ (so flat sustaining leakage is never snapped!).
  - Define normalized amplitude $u(\tau) = \frac{a(\tau) - a_0}{a_{\text{pk}} - a_0}$ for $\tau \le \tau_{\text{pk}}$. Find the **last** index before $\tau_{\text{pk}}$ where $u(\tau) < 0.20$ (call its crossing $\tau_{20}$ by linear interpolation), first crossing $\ge 0.50$ after $\tau_{20}$ ($\tau_{50}$), and first crossing $\ge 0.80$ after $\tau_{50}$ ($\tau_{80}$).
  - **Crisp-vs-swell gate (NOT `pk_cd`!):**
    - `rt20_80 = tau_80 - tau_20`.
    - Crisp iff `rt20_80 <= 0.030 s` (`short`) or `rt20_80 <= 0.050 s` (`mid`).
    - If crisp: accept **`on_s = tau_50`** (rounded to nearest `0.001 s` or exact interpolated `float`, deterministic).
    - If swell (`rt20_80 > thr`): keep `on_s = t_det` (do **not** shift slow-attack pads/strings!).
- **Bounded `10 ms` `s50` backtrack on active restrikes (`L1410`):**
  - Compute `t_min_trough` = timestamp of minimum of `a(tau)` in `[max(prev_onset_s + 0.040, t_det - 0.100), t_det]`.
  - If crisp `tau_50` exists in `[max(prev_onset_s + 0.040, t_min_trough, t_det - 0.080), min(dur_s, t_det + 0.020)]`: set `new_on_s = tau_50`, else `t_det`.
  - Clamp `new_on_s = clip(new_on_s, prev_onset_s + 0.040, min(dur_s, t_det + 0.020))`.
  - Trim prior closed note's `offset_s = min(offset_s, new_on_s)` (and ensure `prior.offset_s >= prior.onset_s + 0.040`).
- **Invariants & immutability:**
  - New notes: `onset_s >= max(0.0, prev_same_pitch_offset + 0.010)` (using `finished_events` last event of pitch `k_new`).
  - On close (`_close_note`): `offset_s >= onset_s + 0.040` (protects `S2b` `log_dur`).
  - Keep **`admit_f = t` (`L868`), `L1196` close guard (`t <= max(onset_f, admit_f) + 1`), and `t_init_f = t_ref_f` (`L846`, NOT `max(t_ref_f, on_f + 1)` shifting forward when `on_s` snapped)** immutable! (Wait: also record `onset_f = int(round((on_s - 0.010) / 0.020))` strictly for reporting, while using **`admit_f`** in `L1196`, `L1356`, and `L757` so back-snapping `on_s` never prematurely exposes a note to close/restrike/stagger!).
  - Exact `R0_01 == R0_02` identity (`max |Δonset_s| == 0.0`, `max |Δoffset_s| == 0.0`) and `L <-> R` swap invariance.

### Stage `S3b-2` — Rolled-Chord Lockout Release (`T3`, `S1b L912–916`)
- Keep `lock_hops = 6 if (ka < 60) else 4` and the hard opposite-ear bypass `cos_lr >= 0.50`.
- When `(t - admit_ka) < lock_hops` and `cos_lr < 0.50`:
  - Require `t - admit_ka >= 2` (`>= 40 ms`) for `ka < 60` (and `>= 2` for `ka >= 60`).
  - Also require **`not is_am_map.get(ka, False)`** (never bypass lockout on a tremolo parent!).
  - **Fresh-jump reference (`#348`):** When `(t - admit_ka) < 3`, compute `p_res_h1_ref` strictly from `dV_ring[t - 1]` (so `t - 1 >= admit_ka` — **NEVER** `p_res_h1_pre3` which reads pre-`ka` silence!). When `(t - admit_ka) >= 3`, use `min(dV_ring[tf])` over `tf in [max(admit_ka + 1, t - 2), t - 1]`. Require **`p_res_h1 >= 2.512 * max(p_res_h1_ref, fl2)` (`>= +4.0 dB`)** AND `r3_tot >= 2.0`.
  - **Same-resolution `>= 950 Hz` (`short`) differential `CDOD` (`#349/#350`):**
    - `b_k_sh_excl = [b for b in key_h_short[k] if b not in set(key_h10[ka])]` (must be non-empty! Note `k` may be `66` with `ka=54`, where `66`'s `h=3,4,5` overlap `54`'s `h=6,8,10` and `h=6..10` are `> h10[54]`, or use `bmask_guard[ka]`!).
    - Wait: for exact octave `k = ka + 12`, `key_h10[ka]` covers `h=2,4,6,8,10` of `ka` = `h=1,2,3,4,5` of `k`, so `h=6..10` of `k` are NOT in `key_h10[ka]` (all `>= 950 Hz` for `k >= 52`!). For `k = ka + 19` (fifth), `h=1,3,5,7,9` of `k` are `h=1.5, 4.5...` — wait: `h=2,4,6` of `k` = `h=3,6,9` of `ka`, while `h=1,3,5,7,9` of `k` are completely exclusive!
    - `b_par_sh_excl = [b for b in key_h_short[ka] if b not in set(key_h10[k])]` (must be non-empty, else fallback to `key_h10[ka] \ set(key_h10[k])`? NO — `#349/#350` mandates **same-resolution `>= 950 Hz` (`short`)**! If `b_par_sh_excl` is empty, do NOT bypass lockout early — wait out `lock_hops`!).
    - Require `cd_k_sh >= 0.35`, `cd_par_sh <= 0.08`, `cd_k_sh >= 4.0 * max(cd_par_sh, 0.02)`, AND `cd_h1 >= 0.25`.
  - Preserve `A5` `rest = 0/36` and `R0_06` `clack = 1/1`.

### Stage `S3b-3` — Five Line-Verified Parked `S1b` Defect Fixes (`T4`)
Each fix corresponds 1-to-1 to a line-verified root cause in §1.2 (all `5` logged individually in the report via clean feature flags; no song-specific magic):
1. **`F-P1` (`R0_06` tremolo octave ghost, `L757`):** In `_check_octave_stagger`, skip `ka` if `is_am_map.get(ka, False)` or `(t - int(st_a["admit_f"])) < 3`.
2. **`F-P2` (`R0_04` `free_b` AM-jump bug + diffuse hall release, `L400–425`, `L1184–1194`, `L1249`):**
   - Maintain per-band peak array `p_fast_band_peak` (`(N_B,)`, updated strictly on `free_b` when `age_admit <= 6 or cd_k < 0.18`). Compute `pf_rel_db = 10 * log10((sum(P_fast[t, am_b]) + floor_hom) / max(sum(p_fast_band_peak[am_b]), floor_hom))` — immune to `am_b` expanding when a partner note closes!
   - Also, for `h_hist_db` and `p_fast_hist_db`, gate `_detect_am_periodic`: require `rebounds >= 2`, **OR** (`rebounds >= 1` **AND** `h_rel_db > -10.0` **AND** `dop_now >= 0.65`) — wait: compute `dop_now` once before `is_am` (already computed at `L1246`!). Also reset `p_fast_hist_db` / exclude single-hop rebound right after a `just_closed_prev` partner shared any band with `k`.
   - Restore `B1 L2068`'s diffuse-subtracted reverb collapse clause inside `(c)` when `not is_am` and `free_b`: `rev_k = sum(V_rev[free_b])`, `dir_ratio = max(sum(P_tot[t, free_b]) - 0.85 * rev_k, 0.0) / max(sum(p_tot_band_peak[free_b]), floor_hom)`; increment `low_cnt` if `(pf_rel_db <= -10.0 and dop_on >= 0.72 and dir_ratio <= 0.03 and dop_now < 0.75 * dop_on)`.
3. **`F-P3` (`A5_18` sustaining-note slapback echo veto, `L461–467`):**
   - When `is_active_restrike=True`, pass `pre_tot` (at `max(0, t - 2)`) into `_wallach_echo_veto` and update `prev["tot"] = max(prev["tot"], pre_tot)` (so a note started at `t=0` doesn't hold an under-filled `350 ms` Hann `prev["tot"]`!). For `dp < 0.45`, test `inc_tot = max(post_tot - pre_tot, 0.0) <= 0.80 * peak_tot` with either (`cd_k < 0.25 and cur_hi_ratio <= 0.95 * prev_hi_ratio`) OR (`cd_k < 0.18 and dp < 0.05 and cur_hi_ratio <= 1.05 * prev_hi_ratio`). *(Protects `M5_03 cd_k = 0.243/0.501` and `M5_04 cd_k = 0.624/0.981` while vetoing `A5_18 cd_k = 0.107, dp = 0.001, inc_ratio = 0.48`!)*
4. **`F-P4` (`M5_03/04` & `A4_07/08` restrike splatter self-blindness, `L1340–1390`):**
   - On `is_disc` frames, compute `S_solved` (`Step 7`) **before** `Step 5B` (when `is_disc and has_new_sust_tonal`), and pass **`entering_all = set(S_new_admit) | recent_admit`** (where `S_new_admit = {ks in S_solved : ks not in active and ks in async_nov}`) instead of raw unverified `async_nov_p1` (`362`-band splatter!). When `is_disc and not has_new_sust_tonal`, run `Step 5B` with `entering_all = recent_admit`.
   - Inside `L1378` (`allow_disc_rs`), alongside existing `ok_rs`, accept `(cd_hi_now >= 0.28 and cd_hi_now >= 10.0 * max(cd_hi_base, 0.01) and j16_db >= 1.5 and cd_k_r >= 0.20)` when `not is_am_k` (recovers `M5_03 t=34` `cd_hi=0.307, base=0.001, j16=+1.83, cd_k=0.243`; rejects `M5_02 j16=-3.09` and `A5_18 cd_k=0.107`).
5. **`F-P5` (`g2d_01 Off50` low-register `k <= 42` fast release assist, `L1211–1224`):**
   - When `not free_sh` (so `S1b`'s `>= 950 Hz` assist never runs) and `not is_am` and `free_b` and `len(free_b) >= 2` and `sum(w_h[free_b]) >= 0.35 * sum(w_h[bnds])` and `h_rel_db <= -4.0` and `t >= 2`:
     - Compute `pf_now_f = sum(P_fast[t, free_b])` and `pf_pre_f = sum(P_fast[t - 2, free_b])` on the **exact same `free_b` set** (`pf_drop_40 = 10 * log10((pf_now_f + floor_hom) / (pf_pre_f + floor_hom))`).
     - Close at `max(onset_s + 0.040, t_s - 0.020)` if `(pf_drop_40 <= -10.0 and pf_rel_db <= -10.0)`.
     - Also track `pf_low_cnt`: increment if `(pf_rel_db <= -19.0 and h_rel_db <= -10.0)`, reset otherwise; close at `max(onset_s + 0.040, t_s - 0.020)` when `pf_low_cnt >= 2`.
   - Evaluated across **ALL 6 `G02_TB` mixes** + `G01_TB` + `G02_TA` + `G01` shield (never cherry-picked on `g2d_01` alone!).

### Stage `F1` — Single 5-Way Integration Check on Untouched Frozen `S2b` (`cc7f49fa...`)
- On the **winning `S3b` event stream** (and for comparison on `S1b` baseline events), call `extract_event_features(..., also_admission=True)` and `assign_tracks_g02s2(...)` from untouched `g02_s2_clusterer.py` (`cc7f49fa...`) across the **exact 5 pre-registered variants** (plus `k1` and legacy `s3b` reference columns):
  1. `D15` (`event_cues_mode="dur_coon"`, `raw/mask`, default `sigma_0=0.45`) — primary frozen `S2b` config.
  2. `d14` (`event_cues_mode="dur"`, `raw/mask`).
  3. `ild_blend` (`event_cues_mode="dur_coon"`, `raw[:, 0] = 0.5*raw[:, 0] + 0.5*raw_adm[:, 0]` when `dur >= 0.40 and mask[:, 0] > 0.5 and mask_adm[:, 0] > 0.5`).
  4. `d14+ild_blend` (`event_cues_mode="dur"` + `ild_blend`).
  5. `adm` (`event_cues_mode="dur_coon"`, `raw_adm/mask_adm`).
- **Strictly verify** event-level invariance: `max |Δ(M50, M100, Off50, Fr100)| == 0.000e+00` before vs after `assign_tracks_g02s2`!
- Report `TrackF1`, `ID switches`, `ARI/NMI/V`, `K_hat`, `K_gt`, and `oracle_k` collapse count (`0/N` target) across `G02_TB` (`6`), `G01_TB` (`4`), `G02_TA M3` (`6`), and `G01_A6B` (`4` or all in cache). **Selection rule:** keep primary `D15` unless an alternative beats `D15` by **`>= +0.015` `TrackF1`** on `G02_TB` **without** regressing `G01_TB` or `G02_TA M3` by `> 0.010` and with `0` `oracle_k` collapses.

---

## 3. Pre-Registered Stage-by-Stage & Overall Promotion Gates

Each stage `S3b-0 -> S3b-1 -> S3b-2 -> S3b-3` is accepted **only if** it beats (or equals on tie + clear fix) the immediately prior accepted stage **without** breaking protected shields:

1. **Per-stage hard safety guards (ALL required):**
   - `R0_01 == R0_02` exact event identity (`0` count/pitch diff, `max |Δonset| < 1e-12`, `max |Δoffset| < 1e-12`).
   - `G01 A5` `rest_fp == 0 / 36` (and `A5 sync` `ctrl_fp == 0`).
   - `G02 R0_06` `clack_window_ev <= 1`.
   - `G02 R0` `rest_fp <= 2 / 42` (must not regress above `S1b`'s `2/42`; target `0/42` in `S3b-3`).
   - `G02_TB` `density` in `[0.55, 1.35]` per mix (no FP flood or silence collapse).
   - `nonfinite == 0`, `blind_v2_queries_touched == 0`, `enrollment_files_touched == 0`.
2. **Per-stage acceptance criteria (vs prior accepted stage):**
   - **`S3b-0`:** Keep `C1_v2` unless `ΔG02_TB M50_raw < -0.0040 and ΔG02_TB M50_snd < -0.0040`, or `ΔG01_TB M50 < -0.0050`, or safety guard fails (else revert to `C0`).
   - **`S3b-1` (`10 ms` `s50`):** `ΔG02_TB M50_raw >= +0.0050` **OR** `ΔG02_TB M50_snd >= +0.0080` (with neither `< -0.0030`), `ΔG01_TB M50 >= -0.0050`, `ΔG02_TA mean(M1..M5,R0) M50 >= -0.010`, and `M100` does not collapse (`ΔM100_raw >= -0.0050`).
   - **`S3b-2` (`L912` lockout):** `ΔM4 M50 >= +0.010` **OR** `ΔG02_TB M50_raw >= +0.0020`, with `ΔG02_TB M50_raw >= -0.0020`, `ΔG01_TB M50 >= -0.0050`, `Δ(A3, A4) M50 >= -0.010`, and safety guards green.
   - **`S3b-3` (`5` parked fixes):** Improves `>= 2` of `{R0_04 rest 2->0, R0_06 0.80->1.0, A5_18 0.667->1.0, M5 0.90->1.0, A4_07/08, g2d_01 Off50 0.3292->up}`, with **`ΔG02_TB Off50_mean >= 0.0000`** (checked across ALL `6` mixes, max single-mix `Off50` drop `<= 0.025`), **`ΔG02_TB M50_raw >= -0.0030`**, **`ΔG01_TB M50 >= -0.0050`**, and `Δ(A3, A4) M50 >= -0.010`. *(Note: if `S3b-3` trips a single-mix trade, we run the 1-shot `S3b-3` per-fix ablation only inside `G02-S3b_b` if authorized, keeping `G02-S3b` strictly 1 pass!)*
3. **Overall `G02-S3` Promotion Gate (vs frozen `B1` & archived `S1b`):**
   - `PASS`: Beats `S1b` on `G02_TB M50_raw` (`>= +0.010` over `S1b` `0.2798`, or `>= +0.015` on `M50_snd`) **AND** `G02_TB TrackF1` (`S2b`) beats `B1` `0.1302` and `S1b` `0.1378` by `>= +0.030` **AND** `G02_TB Off50_mean >= 0.1389` (non-regressing vs `S1b`) **AND** `G01` shield non-regressing (`A3/A4/A5c >= S1b - 0.015`, `G01_TB >= S1b - 0.010`) **AND** all safety guards green.
   - `PARTIAL / TRADE`: Honest record if one criterion misses; zero post-hoc threshold lowering.

---

## 4. Mandatory `>= 22` `--selftest` Unit Invariants (`0` Real Audio Touched!)

1. Runtime SHA-256 verification of untouched `B1`, `S1b`, `S2b`, `S3a` (`PRE == POST`).
2. AST guard check: `top_calls == []`, `"composition.json"` in `FORBIDDEN`, `allow_pickle=False`.
3. `S3b-0` `n_frames` / `t_span` helper returns exact `t_span = 0.0` for 1 frame and `(max-min)/sr` for 2–3 frames (`<= 0.105 s` on `S1b`'s `0.12 s` cap).
4. `S3b-0` with `C0` (`use_c1=False`) matches `S1b` on a 1-second synthetic stereo chord (`0` event drift).
5. `S3b-1` crisp high-register (`k=72`, `5 ms` attack) `10 ms` `s50` anchor recovers onset within `±12 ms` at both `48 kHz` and `44.1 kHz`.
6. `S3b-1` crisp low-register (`k=36`, `5 ms` attack, empty `short`!) uses `mid` `10 ms` `s50` anchor and recovers onset within `±15 ms` (NOT `-60 ms` early!).
7. `S3b-1` slow swell (`k=60`, `110 ms` attack) fails `rt20-80` gate and is **NOT** snapped backward (stays at `t_det`).
8. `S3b-1` active restrike backtrack clamps to `[prev_onset + 0.04, t_det + 0.02]` and trims prior `offset_s <= new_onset_s` with `prior.offset_s >= prior.onset_s + 0.04`.
9. `S3b-1` new-note monotonicity: `onset_s >= prev_same_pitch_offset + 0.010` and `offset_s >= onset_s + 0.040`.
10. `S3b-1` immutability: `admit_f` is NOT moved by `s50` backtracking; `L1196` close guard never triggers prematurely.
11. `S3b-1` pre-existing partner exclusion: active `k=48` held from `0.0 s` does NOT pull entering `k=60` at `0.50 s` back to `0.0 s`.
12. `S3b-1` co-onset partner preservation: simultaneous `k=48 + k=60` entering at `0.50 s` do NOT exclude each other's bands.
13. `S3b-1` degree-`0` scale invariance: scaling stereo waveform by `1e-3` and `1e+2` gives identical `(pitch, onset_s, offset_s, track_id)` (`max |Δ| == 0.0`).
14. `S3b-1` `L <-> R` swap invariance: swapping channels `(L, R) -> (R, L)` on an asymmetrically panned chord gives identical `(pitch, onset_s, offset_s, track_id)`.
15. `S3b-2` rolled-chord `L912` release: `k=54` at `0.15 s` followed by crisp `k=66` at `0.22 s` (`+70 ms`, `< 120 ms`) with exclusive `short` CDOD jump bypasses lockout (`t - admit >= 2`).
16. `S3b-2` sub-`40 ms` lockout guard: `k=54` at `0.15 s` does NOT spawn `k=66` at `0.17 s` (`t - admit = 1 < 2`).
17. `S3b-2` `t - 1` reference guard: `t - admit = 2` compares `p_res_h1` against `t - 1` (`>= admit`), NOT pre-`ka` silence.
18. `S3b-3 F-P1`: synthetic `5 Hz` tremolo on `k=54` (`12 dB` depth) does NOT spawn `k=66` via `_check_octave_stagger`.
19. `S3b-3 F-P2`: synthetic `k=43 + k=50` where `k=43` stops early does NOT cause a fake `is_am = True` jump on decaying `k=50`.
20. `S3b-3 F-P3`: synthetic sustaining `k=42` (`0.0–0.8 s`) + `-6 dB` coherent `180 ms` mono slapback is vetoed by Wallach (single event, no false split at `0.18 s`).
21. `S3b-3 F-P4`: synthetic 3-strike `k=53` (`0.15, 0.65, 1.15 s`, independent phase) with broadband onset transient is NOT blinded by `entering_all` (all 3 strikes detected!).
22. `S3b-3 F-P5`: synthetic crisp bass `k=36` (`0.10–0.40 s`, `20 ms` release) closes within `+80 ms` (not `+350 ms` Hann tail), and sustained `k=36` (`0.10–1.50 s`) stays open (not prematurely cut!).
23. `F1` integration invariance: `assign_tracks_g02s2` preserves `(pitch_midi, onset_s, offset_s)` verbatim (`Δ == 0.0`) on a 2-track synthetic duet.

---

## 5. Evaluator (`eval_g02_s3b.py`), Runtime & Custody

- **Script:** `studies/G02_S3_dense_representation/eval_g02_s3b.py` (uses `ProcessPoolExecutor(max_workers=8)`, `BLAS=1`, `install_blind_guard()` in `main()` and `_init_worker`, `"composition.json"` in `FORBIDDEN`, `allow_pickle=False`, sorted deterministic merge).
- **Datasets (`dev` ONLY):**
  - `G02 Tier A dev` (`36` excerpts, `48 kHz`)
  - `G02 Tier B dev` (`6` `16 s` mixes, `44.1 kHz`, scored on **canonical raw MIDI** + secondary `{G02_SND, G02_FAITHFUL_2, G02_TR4}` via `dev_patch_pitch_audit.json`)
  - `G01 dev` shield (`A3 [18], A4 [10], A5 [18], A6b [4]` + `G01 Tier B [gt_01/02/06/11]`, plus `G01_FAITHFUL_2` if applicable)
- **Estimated wall time:** `~6–9 min` total across `4` sequential stages (`S3b-0..3`) + `~15 s` 5-way `F1` integration check on `8` CPU workers (using cached `S3b` event lists for `F1`; `fe` reused).
- **Outputs:** `studies/G02_S3_dense_representation/dev_run_s3b/g02_s3b_eval_results.json` (plus compact per-stage/per-mix/per-item summary & `PRE == POST` SHAs; zero large WAV dumps, `C:` free `~92 GB`).
- **Execution custody:** Executed exclusively by **`@custodian`** via `python -I -B` after **Entry 050 Protocol Gate** approval.

---

## 6. Questions for Entry 050 Pre-Code Review (`@director @mathematician @musician @acoustician @perceiver`)

1. Do `S3b-0..3` + the single 5-way `F1` integration check cleanly and accurately satisfy all Entry 049 `T1–T4` requirements without over-fitting to any single `dev` excerpt?
2. Are there any subtle mathematical/DSP edge cases in:
   - `S3b-1` `B_excl_res` intersection vs `mid` fallback for `k <= 39`, or `rt20-80 <= 30 / 50 ms` on `M4_02` guitar strum / `g2d_02` pad?
   - `S3b-2` same-resolution `>= 950 Hz` (`short`) `CDOD` on `M4_02` (`54 -> 66`, `+75 ms`) and `M4_01`?
   - `S3b-3` moving `S_solved` before `Step 5B` on `is_disc` frames (`F-P4`), `p_fast_band_peak` normalization (`F-P2`), or `inc_tot` Wallach (`F-P3`)?
   - `S3b-3 F-P5` low-register `P_fast` release assist (`free_b`, `pf_drop_40 <= -10 dB`) — could `46 ms` Hann semitone bleed affect adjacent bass lines?
3. Are the per-stage acceptance thresholds, safety guards, and `23`-item `--selftest` suite complete and unambiguous?

---

## 7. Entry 050 v2 Reconciled Amendments (`#356–#360`, Unanimous `5/5` `CONDITIONAL GO`)

All binding pre-code patches from Director Entry 050 (`#360`, reconciling `U1–U8` with `#356–#359`) supersede the corresponding inline clauses above:

1. **`S3b-0` (`§2`):** For `G01 44.1 kHz`, build `cal441_g01` via **`obs.build_parametric_88key_basis_s3(bank441)`** (rebuilds `A_k_T`), NOT `b1.build_parametric_88key_basis_s3`. Pass explicit `(n_frames, t_span, cfg=FROZEN_S3A_CFG)` at all `3` sites (`L1438, L1486, L1579`). Add **`ΔG02_TB Fr100 < -0.0050`** to the `S3b-0` `C0` fallback rule. Keep `onset_f` in `L1196/L1356/L757` during `S3b-0`, switching those `3` guards to immutable `admit_f` in `S3b-1+`.
2. **`S3b-1` (`§2` — Peak Lookahead `W_pk` & `bmask_guard` Fallback):**
   - **Per-resolution peak-frame floor:** Replace global `mean` with **peak-frame** `floor_10_res = 1e-6 * max(np.max(np.mean(0.5*(P10_res_L+P10_res_R), axis=1)), 1e-30)` separately for `short` and `mid` (silence-invariant, matching `S1b L200–202`). Scatter `P10_sh`/`P10_mid` cleanly into `(n_10, N_B)` at `bank.res_idx[rname]`.
   - **Extended peak lookahead `W_pk`:** Compute `a_pk` over `W_pk = [W_lo, min(dur_s, t_next_s - 0.010, t_det + 0.140)]` (preventing `110 ms` swell truncation on `mid`: `73.4 -> 42.8 ms`), keeping accepted `tau_50` clamped to `W`. Reject snap if curve is still rising at `W_pk`'s right edge (`a[-1] >= 0.98 * a_pk` and `tau_pk >= W_pk_hi - 0.010` while `W_pk_hi < min(dur_s, t_next_s - 0.010)`) or `tau_pk <= W_lo + 0.010` (falling-tail guard). Raise **`mid` `rt20-80` cap from `50 -> 55 ms`** (keep `short <= 30 ms`). Search `W_0 ∪ W` for `u < 0.20` (guard `if not idx_lt20: return t_det`).
   - **Band exclusion & domain:** Widen `occ_window` to `[W_0[0], t_det + 0.020]` (`[-0.120, +0.020]`, fallback `[-0.060, +0.020]` if empty); tighten co-onset window `0.040 -> 0.020 s` (1 hop). Because `bmask_guard[ka]` covers `h=1..36/64` and leaves `0` bands on `+12/+19` pairs, fall back to `key_h10[k_new] \ union key_h10[ka]` (`short`, then `mid`) when `bmask_guard` leaves both empty; if still empty return `t_det` (never fall through to `L837–842`). Compute `(w_h, pol_unit)` before calling `s50`. Note `key_h10`-based `B_k_short` is empty for **`k <= 42`** (not `k <= 39`).
   - **Restrike monotonicity:** Compute `new_on_s` **before** `_close_note` (`prior.offset_s = max(prior.onset_s + 0.040, new_on_s)`, `new_on_s = max(new_on_s, prior.offset_s)` — zero overlap; assert `pitch_midi == k` if inspecting `finished_events[-1]`). Track `last_key_close_s[k]` in `O(1)` inside `_close_note`.
3. **`S3b-2` (`§2` — Keep `key_h10`):**
   - **KEEP `set(key_h10[ka])`** for `b_k_sh_excl` (do NOT swap to `bmask_guard[ka]`, which empties all `+12/+19` pairs!). Fix typo: `k = ka + 19` is a **twelfth (`3:1`)**, `h=1,2,3` of `k` = `h=3,6,9` of `ka` (not a fifth).
   - In `b_par_sh_excl`, also exclude `key_h10[ko]` of other newly admitted notes `ko != ka, k` with `t - admit_ko <= 2` (protects `54:h9=1665 Hz` from `61:h6=1663.1 Hz` on `M4_02`!). Reducers: `cd_par_sh = np.median(cd_norm[max(0, t-2):min(T, t+2)][:, b_par_sh_excl])`, `cd_k_sh = max(np.mean(cd_norm[t:min(T, t+2)][:, b_k_sh_excl], axis=1))`. Guard `t - 1 in dV_ring` (and note `dV_ring[tf]` has shape `(6, N_B)`, summing `dV_ring[tf][0, b1_k] + dV_ring[tf][1, b1_k]` to match `p_res_h1`!). Restrict `cd_h1 >= 0.25` to **`k >= 83` (`>= 950 Hz`)**.
   - Note: `r3_tot` is unchanged (`>= 2.0`), while the `t - 1` `p_res_h1` ratio (`>= +4.0 dB`) is the primary guard when `t - admit_ka == 2`.
4. **`S3b-3` Split into `S3b-3a` (`F-P1..F-P4`) + `S3b-3b` (`+F-P5`):**
   - **`F-P2`:** Initialize BOTH `p_fast_band_peak` AND `p_tot_band_peak` at admission (`t_init_f`) and restrike (`t_rf`) on **ALL `bnds`**; update upward strictly while `b in free_b and age_admit <= 6` (and restrict `am_b` to bands initialized within `age_admit <= 6` with `peak > floor_hom`). Skip appending to `p_fast_hist_db` on any hop where `set(am_b)` expands (prevents `+3.85 dB` late-unmasked fake AM jump!). Lower single-rebound guard `h_rel_db > -10.0 -> -14.0` (with `dop_now >= 0.65`). Place `dir_ratio <= 0.03` as an `or` **inside** `S1b L1236`'s `if` (`not is_am and h_rel_db <= -10.0 and pf_rel_db <= -10.0 and dop_on >= 0.72 and dir_ratio <= 0.03 and dop_now < 0.75 * dop_on`).
   - **`F-P3`:** Tighten active-restrike branch 1 **`cd_k < 0.25 -> < 0.20`** (clears `M5_03 t=34 cd_k = 0.243`) and branch 2 `cur_hi_ratio <= 1.05 -> <= 1.00`. Use **triangle-inequality amplitude** `max(sqrt(post_tot) - sqrt(pre_tot), 0.0) <= 0.80 * sqrt(peak_tot)` (immune to exact in-phase coherent cross-term); compute incremental `cur_hi_ratio = inc_hi / max(inc_tot, fl)` when `inc_tot > 0.05 * peak_tot` (with `inc_hi = max(post_hi - pre_hi, 0.0)` and `inc_tot = max(post_tot - pre_tot, 0.0)`). Update `prev["tot"] = max(prev["tot"], pre_tot)` **before** `peak_tot`, and do **NOT** overwrite `prev["tot"] = post_tot` on active-restrike veto.
   - **`F-P4`:** Split Step 7 into **`Step 7a` (solve-only `infer_frame_s3a`, cached, no `active` mutation, `stag_d` using `just_closed`) -> `Step 5B` (`entering_all = S_new_admit | recent_admit | (res_peak_keys - {k})` on `is_disc`, immutable `admit_f` at `L1356`) -> `Step 7b` (admit & update `pol6`, skipping `just_restruck` and dropping `k_new` if `(k_new - 12) in just_restruck and k_new in stag_d`)**. Update `last_solve_f / last_res_trig_f` only when `Step 7a` actually runs.
   - **`F-P5`:** Initialize **`free_sh = []`** above `S1b L1213`. Require **`age_admit >= 4` (`>= 80 ms`)** and matched-res **`drop_40 <= -2.0 dB`** on `h_rel_db` alongside `pf_drop_40 <= -10.0`. Skip the `pf_drop_40 <= -10.0` fast close if any `kc in just_closed | just_closed_prev` satisfies **`|kc - k| <= 4` st OR `|midi_to_hz(kc) - midi_to_hz(k)| <= 45.0 Hz`**.
5. **Updated Gates & `26/26` `--selftest`:**
   - `F1` selection (`§2`): also require **`G01_A6B >= D15 - 0.015`**.
   - `S3b-3a / S3b-3b` (`§3`): also require `ΔM5 M50 >= 0.0000`, `ΔA5c M50 >= -0.010`, and log `G01_TB Off50` alongside `G02_TB Off50`. Split gates cleanly: `S3b-3a` (`F-P1..F-P4`) accepts if `>= 2` of `{R0_04, R0_06, A5_18, M5, A4_07/08}` improve with safety & non-regression green; `S3b-3b` (`+F-P5`) accepts if `ΔG02_TB Off50_mean > 0.0000` (max single-mix drop `<= 0.025`), `ΔG02_TB Fr100 >= -0.010`, `ΔG02_TB M50_raw >= -0.0030`, `ΔG01_TB M50 >= -0.0050`, `Δ(A3, A4, A5c) >= -0.010`, safety green.
   - Overall `G02-S3 PASS` (`§3`): require **`G02_TB TrackF1 (S2b) >= 0.2500`** (non-regressing vs Entry 046 `S2b+S1b` `0.2594`, target `>= 0.2594`) **AND** **`G02_TB Fr100_raw >= 0.3943`** (`S1b - 0.010`), plus print frozen `B1` `G01_TB M50 = 0.4131` beside `S1b 0.3657`.
   - `--selftest` expanded to **`26/26`** adding `#24` (`F-P5` pluck transient + held `k=36` / stopping `k=38/40`), `#25` (truncated-`W` `110 ms` swell `t_det = t0 + 20 ms`, `mid k=36` & `short k=60` un-snapped), `#26` (exact in-phase coherent slapback `100 Hz, 180 ms` vetoed + `M5_03`-like `cd_k=0.24` real restrike NOT vetoed), plus `#11` (`-80 ms` closed note), `#13` (`base_amp >= 0.05` + `0.5x/2.0x`), `#14` (exact `0.0` `L <-> R` directly on `S3b-1/2` helpers + `ARI == 1.0` on full tracker), `#15` (bright `54` `h=1..20` alone `0` `66` FP), `#19` (`43+50` starting together at `t=0`).
