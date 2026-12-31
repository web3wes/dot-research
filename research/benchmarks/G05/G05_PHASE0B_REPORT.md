# `G05` Phase 0b Dev Baseline & Oracle Report (`R71-Branch-G`, `dev` ONLY)

- **Status:** `COMPLETE — SUBMITTED FOR 5/5 G05-S1 REVIEW & ENTRY 075 AUTHORIZATION (0 blind_v5 QUERIES)`
- **Date:** `2026-12-18 UTC` (`2026-12-18T07:28:53Z`)
- **Authority:** `GOAL.md` v1.2.0, `RESEARCH_GOAL.md` v1.2.1, `EVIDENCE_PRESERVATION.md`, `CUSTODIAN_PROTOCOL.md`, `G05_POOL_EXPANSION_PLAN.md` (`v1.1`, `25,326 B`, `e8c286e94167c4afb9a339712c83dd7c8bba0aaaa7d3acab7f46804e3974ea61`), `G05_CONTRACT.md` (`v1.1`, `35,782 B`, `74fc4e110aa17d5ee39bc4bc6e497e1f522aa940bdb25ee2cf2a0a272bc95368`), Director Entry 073 (`#581`, `DIRECTOR_LOG.md:L4777–4892`), Entry 074 (`#600`, `DIRECTOR_LOG.md:L4897–4985`, `D-E074-1..5`), Entry 074b (`#609`, `DIRECTOR_LOG.md:L4990–5005`, `Option A`, `d07cbb1a143800dbfa347961cbca812039476b93b70c3c05ca134635927d8967`), Custodian Phase 0a-2 Seal & `eval_g05_dev.py` delta audit (`#611`, `CUSTODY CLEAR`), and `5/5` evaluator audit (`#603–#607`).
- **Report Independence Rule (`E6`, Entry 072):** No provisional prediction tallies appear anywhere in this banner or `§1–§6` (Phase 0b is a pure baseline measurement with no preregistered prediction table; any future prediction tally appears strictly inside `§8`).
- **Custody & Integrity Receipts (`python -I -B`, `__debug__ == True`, CPU-only, `14` workers, 1-thread BLAS):**
  - `benchmarks/G05/eval_g05_dev.py`: `98,540 B`, `1,906 L`, `cr=0`, `78290505efb87551ed37f9c0862bb1df414b1c689a238d25469c6b8507a1d62f` (`5/5` audited, `--selftest` `rc=0`, `32/32` `EXPECTED_SHAS`, IEEE-754 Wilcoxon `12`-dp tie rounding, fail-closed `queries_opened` default `-1`, `permanently_retired is False` asserted).
  - `benchmarks/G05/phase0b_baseline/g05_dev_baseline_results.json`: `1,295,802 B`, `053254535e341c15f33b5894d00ed97dc34d64d035f2a0ab5b95fd9ae0613ee1`.
  - `benchmarks/G05/phase0b_baseline/g05_dev_baseline_events.json`: `924,256 B`, `1ab1bbcbb3cb3d8eea3b9e273f3a13edb2f8bc4704b0360c5be874fc00e7139c`.
  - `benchmarks/G05/phase0b_baseline/g05_dev_oracle_scores.npz`: `521,163 B`, `071c8a4b6ee4b3ca4a3577ca2307af8e1b0eaad299b88218f8a0579ca417d328`.
  - `PRE == POST` SHAs: **`38/38`** (`sha_pre_eq_post = True`; `32` pinned scripts/observers/prior seals/retirements + `2` new `G05` public blind seal receipts + `3` `G05 dev` manifests + `eval_g05_dev.py`).
  - `n_proxy_cache_hits_by_arm`: **`0` across all `5/5` arms** (`arm1_b1`, `arm2_b2_c1v2_d15`, `arm2_b2_no_async_d15`, `arm3_g3s2_f3_frame_d15`, `arm5_g04_s3b_b2_b1_d15`).
  - Degree-`0` gain invariance (`R0_01` `0.5×` vs `R0_02` `2.0×`): Oracle max delta `{'C0_B1': 9.60e-15, 'C1_v2': 1.67e-15, 'F3_FRAME': 9.60e-15, 'F3_SKIRT': 9.60e-15}`; closed-loop `events_identical = True`, `max_dt_on = 0.0`, `max_dt_off = 0.0`, `tracks_exact = True`, `ARI = 1.0` on **all `5/5` arms**.
  - `F1` invariance delta: **`0.0`**; `nonfinite_count`: **`0`**; `blind_v5_queries_opened`: **`0`**; `retired_blind_queries`: **`0`**; `enrollment_files_touched`: **`0`**; `bank_files_touched`: **`0`**.
  - Wall time: `2,957.13 s` total (`35.42 s` zero-shot calibration; worker-done elapsed `2,955.59 s` measured cumulatively from `t_all` incl. calibration, `init max = 0.6 s`, `worker min/max = 920.45 / 2,911.23 s`, `14` workers, `include_shield = False`, `include_sweep = True`, `include_minrun = True`, `n_items = 149`). As in `G04`, `~80%` of straggler wall time (`2,211–2,364 s` on `g5d_04/06`) came from unbatched per-frame `min_run >= 2` oracle `bank.extract` calls; closed-loop `B3` tracking took `51.0–114.1 s` per `Tier B` mix.
  - `C:` free: `84.310 GB` pre -> `84.592 GB` post (`>= 10.0 GB` hard floor).
  - Pre-Phase-0b commit & backup: `r71-branch-g @ 3775283`, `dot-workspace @ 2a975b4` (`dirty = 0`, `[GUARD] violations = 0`); encrypted vault backup completed & verified (`#613`, `rc = 0`, `6/6` archives, `11,682` files, `9.252 GB` raw / `9.273 GB` tar, `0` errors).

---

## 1. Phase 0a Sealed Benchmark Summary (`#598`, `#611`, `0` Blind Opens)

- **Phase 0a-1 Expansion Bank (frozen read-only at `D-E074-1`):** `470/480` patches (`97.9%`; `457` VST3 + `13` SFZ; `336` true-stereo + `134` dual-mono; `59 keyscape, 13 sfz, 310 surge, 88 trilian`), including the single authorized `80`-patch append-only top-up (`gt80__gt555`: `56` non-bass + `24` bass; `topup_used = 80/80` cap exhausted). Qualified pool: `459` (`407 ok_all_s`), exact `1:2` `b0 = 153` (`dev`) / `b1 = 306` (`blind_v5`), `(Sl, L) ok_all_s` doubled `11 -> 23` (`24` all). Size: `838,348,070 B` (`0.838 GB <= 0.950 GB`), `1,410/1,410` disk SHAs verified, `0` collisions/leaks.
- **`Tier A dev` (`65`, `seed = 20260501`):** `ALL_PASS = True` (`54/54` incl. sweep), `141.50 MB`, manifest `2b1baad3b2cc3e916735d52ebbe092ead7df4ed2903d2624e4b238917c3014f8`, physics `be1af9599e9bdf2058d685f08f5c289d6839a47cb3419f72d5d6ce6c3aede6d5`.
- **`tier_a_dev_reverb_sweep` (`72`):** `141.17 MB`, manifest `027862ccc51cac6ca46722208001f65e3a5f67eb788e4de22be8f35cd49257e5`.
- **`Tier A blind_v5` (`65`, private seed):** `ALL_PASS = True` (`50/50`) on Entry 074b `Option A` retry `1/3` (`n_rejected_physics_seeds = 1`, initial draw hit `+0.523 dBFS` on inherited unnormalized `R0_06_trap_clack_and_tremolo` in `float64`, `0` observer reads, `0` seals written), `141.50 MB`, manifest `413b4e544afefb0174118b4a6ff3e8a0b339ef4195f61b680fbe7582013e97b9`, public seal `tier_a_g05_blind_seal_receipt.json` (`7,403 B`, `ed1ddc58e891fb51b85c2e0f5aabece768036c3e7e869b7919dbe903d1119052`), `blind_v5_queries_opened = 0`, `permanently_retired = false`.
- **`Tier B dev` (`12` mixes, `36` tracks, `1,911` GT notes, `seed = 20260502`):** `ALL_PASS = True`, `68.86 MB`, manifest `60a1487857bd0f5c47d82cdcafa937e6fd6ca156c3cdb5c6655d7ad46e6db653`, physics `4ee90822db03c4a76eaec61de0b0ece3882336ad0dc0584d85ae00212205a979`, **`attempt = 0, fallback_tier_used = 0`**, `crisp80 = [1, 2]`, `faithful = [4, 3]`, `transposed = [3, 2]`, **`oct_dbl = [0, 5]`** *(transparent Entry 074 note: all `5` octave-doubled tracks on `dev` land in the varispeed half `g5d_07/11/12`, within `§4.5` contract)*, `n_bass_fallback_tracks = 0`, `n_sfz_tracks = 1`, `max_relax = 4`, `relax_sum = 16`.
- **`Tier B blind_v5` (`24` mixes, `72` tracks, `3,350` GT notes, private seed):** `ALL_PASS = True`, `137.59 MB`, manifest `f09addf9029f10f9614973dc11ecf11333211b208e2990f6c3b5a89cfcff54f3`, public seal `tier_b_g05_blind_seal_receipt.json` (`5,764 B`, `a792e522dd80ba4bb87183653a1a03e40e109c4d1a9471ef2f9588db1c7c2cad`), **`attempt = 0, fallback_tier_used = 0`**, `crisp80 = [3, 4]`, `faithful = [7, 7]` (`53` tracks), `transposed = [4, 6]`, `oct_dbl = [5, 4]`, `n_bass_fallback_tracks = 0`, `n_sfz_tracks = 3`, `blind_v5_queries_opened = 0`, `permanently_retired = false`.
- **Disjointness & Footprint:** `28/28` pairwise `Tier A` overlaps = `0`, sweep overlap = `0`, `10`-way `4`-key `Tier B` overlaps = `0`, `0` retired blind splits opened. Combined `G05` footprint: **`1.469 GB <= 1.75 GB`**.

---

## 2. Open-Loop Frame Oracles (`G05 Tier B dev`, `n = 12`, `1,911` GT)

| Oracle | `snd_f1` (`P / R`) | `snd_dbl_f1` | `raw_f1` | `oct_f1` | `min_run >= 2` `snd_f1` (`P / R`) | `CS / CL / SlS / SlL` (`snd_f1`) | `TA M8 f1` |
|---|---:|---:|---:|---:|---:|---|---:|
| `C0_B1` | `0.3771` (`0.5097 / 0.3114`) | `0.3866` | `0.3476` | `0.6651` | `0.3547` (`0.5319 / 0.2797`) | `0.3929 / 0.4094 / 0.3811 / 0.3250` | `0.7914` |
| `C1_v2` | `0.3749` (`0.5149 / 0.3066`) | `0.3846` | `0.3447` | `0.6650` | `0.3488` (`0.5353 / 0.2718`) | `0.3954 / 0.4035 / 0.3765 / 0.3241` | `0.7876` |
| `F3_FRAME` | `0.3885` (`0.5288 / 0.3189`) | `0.3987` | `0.3579` | `0.6676` | `0.3596` (`0.5438 / 0.2807`) | `0.4113 / 0.4126 / 0.4008 / 0.3291` | `0.8134` |
| `F3_SKIRT` | **`0.3917`** (`0.5278 / 0.3239`) | **`0.4015`** | **`0.3603`** | **`0.6726`** | **`0.3657`** (`0.5465 / 0.2874`) | `0.4193 / 0.4124 / 0.4018 / 0.3335` | **`0.8134`** |

- *(Caveat per `[P-N3]` / `[A-N2]`:)* `_eval_minrun_oracle_mats_4` samples `tc + [20, 40, 60, 80] ms` (`G04` parity), which ends before slow attacks (`atk > 40 ms`) peak. On `atk_Sl_rel_S`, `F3_SKIRT` drops from `0.4018` to `0.3390` (`−0.0628`), vs `−0.0288` on `atk_C_rel_S`.

---

## 3. Closed-Loop Baseline Arms (`G05 TB dev` `n = 12`, `TA dev` `n = 65`, `Sweep` `n = 72`)

| Arm | `M50_snd` | `M100` | `M250` | `snd_dbl` | `faith_7` | `Off50 / 100` | `Fr100` | `TF1_snd` (`idsw/60`, `ek`) | `d_mi (min/max)` | `gap200 (S/X)` | `capO / capM` | `TA9 (TA8)` | `rest (ded/mix)` | `sweep (72)` | `maxTrem` |
|---|---:|---:|---:|---:|---:|---|---:|---|---:|---|---:|---:|---:|---:|---:|
| `arm1_b1` | `0.1797` | `0.2344` | `0.2751` | `0.1850` | `0.2226` | `0.0424 / 0.0682` | `0.2580` | `0.0744` (`0.6326`, `0/12`) | `0.3783 (0.146/1.282)` | `21 / 10` | `0.4765 / 0.5066` | `0.7361 (0.7514)` | `2/35` / `0/51` | `30/468 (19)` | `4` |
| `arm2_b2_c1v2_d15` | `0.1883` | `0.2355` | `0.2915` | `0.2059` | `0.2221` | `0.0421 / 0.0619` | `0.3374` | `0.1459` (`0.2406`, `4/12`) | `0.6306 (0.286/1.731)` | `101 / 26` | `0.5023 / 0.5398` | `0.8104 (0.8104)` | `0/35` / `0/51` | `11/468 (6)` | `3` |
| `arm2_b2_no_async_d15` | `0.1876` | `0.2328` | `0.2868` | `0.2071` | `0.2297` | `0.0441 / 0.0656` | `0.3249` | `0.1429` (`0.2401`, `3/12`) | `0.5699 (0.268/1.615)` | `85 / 26` | `0.5004 / 0.5378` | `0.8041 (0.8013)` | `0/35` / `0/51` | `10/468 (5)` | `3` |
| `arm3_g3s2_f3_frame_d15` | `0.1945` | `0.2382` | `0.2912` | `0.2113` | `0.2320` | `0.0469 / 0.0674` | `0.3383` | `0.1521` (`0.2038`, `3/12`) | `0.5720 (0.296/1.577)` | `94 / 22` | `0.5007 / 0.5408` | `0.8099 (0.8099)` | `0/35` / `0/51` | `10/468 (5)` | `3` |
| **`arm5_g04_s3b_b2_b1_d15` (`B3`)** | **`0.2143`** | **`0.2589`** | **`0.3123`** | **`0.2308`** | **`0.2530`** | `0.0463 / 0.0654` | **`0.3641`** | **`0.1696` (`0.1902`, `6/12`)** | `0.6604 (0.333/1.910)` | `104 / 47` | **`0.5471 / 0.5859`** | **`0.8300 (0.8315)`** | **`0/35` / `0/51`** | **`7/468 (4)`** | `3` |

- Structural hygiene: `same_pitch_overlaps = 0` and `nonpos_dur = 0` on all `5/5` arms; `short_lt_40ms = 0` on `B1, NA, F3, B3` (`1` on `B2`). `B3` `M50_snd` LOO range: `min = 0.1993`, `med = 0.2138`, `max = 0.2325`. `B3` canonical `all_12` `r4_s7b_admit`: `100 / 1,397` (`0.071582`; top-level pooled `TB + TA + SW`: `122 / 2,166 = 0.056325`). `B3` `M150 = 0.2854`, `M200 = 0.2988`.

### Paired Statistics (`n = 12`, stored `4`-dp diffs, exploratory / unadjusted)

| Contrast & Metric | `mean_diff_4dp` | Sign `W/T/L` (`p₁`) | Paired-`t` (`d_z`, `p₁`, `95%` CI) | Wilcoxon `p₁` (`method`) | Boot `95%` CI (`B=10k`) |
|---|---:|---:|---:|---:|---:|
| `B3 vs B2` · `M50_snd` | **`+0.0260`** | `11/0/1` (`0.0032`) | `+3.982` (`+1.150`, `0.00108`, `[+0.0116, +0.0404]`) | `0.00073` (`exact`) | `[+0.0139, +0.0385]` |
| `B3 vs B2` · `Fr100_snd` | **`+0.0267`** | `11/0/1` (`0.0032`) | `+6.459` (`+1.865`, `0.00002`, `[+0.0176, +0.0357]`) | `0.00049` (`exact`) | `[+0.0186, +0.0344]` |
| `B3 vs B2` · `TF1_snd` | **`+0.0237`** | `9/0/3` (`0.0730`) | `+2.551` (`+0.736`, `0.01348`, `[+0.0033, +0.0442]`) | `0.00806` (`exact`) | `[+0.0078, +0.0426]` |
| `B3 vs B2` · `Off50_snd` | `+0.0042` | `6/1/5` (`0.5000`) | `+0.914` (`+0.264`, `0.19027`, `[-0.0059, +0.0143]`) | `0.23242` (`exact`) | `[-0.0042, +0.0130]` |
| `B3 vs F3` · `M50_snd` | **`+0.0198`** | `10/0/2` (`0.0193`) | `+4.317` (`+1.246`, `0.00061`, `[+0.0097, +0.0299]`) | `0.00171` (`exact`) | `[+0.0111, +0.0285]` |
| `B3 vs F3` · `Fr100_snd` | **`+0.0258`** | `12/0/0` (`0.0002`) | `+6.233` (`+1.799`, `0.00003`, `[+0.0167, +0.0349]`) | `0.00024` (`exact`) | `[+0.0183, +0.0338]` |
| `B3 vs F3` · `TF1_snd` | **`+0.0175`** | `9/0/3` (`0.0730`) | `+2.543` (`+0.734`, `0.01367`, `[+0.0024, +0.0326]`) | `0.02124` (`exact`) | `[+0.0045, +0.0304]` |
| `B3 vs F3` · `Off50_snd` | `-0.0006` | `4/1/7` (`0.8867`) | `-0.164` (`-0.047`, `0.56356`, `[-0.0088, +0.0076]`) | `0.71143` (`exact`) | `[-0.0070, +0.0069]` |
| `B3 vs B1` · `M50_snd` | **`+0.0347`** | `10/0/2` (`0.0193`) | `+5.054` (`+1.459`, `0.00018`, `[+0.0196, +0.0498]`) | `0.00122` (`exact`) | `[+0.0216, +0.0470]` |
| `B2_no_async vs B2` · `M50_snd` | `-0.0007` | `5/0/7` (`0.8062`) | `d_z = -0.044`, `p₁ = 0.55937` | `0.66138` (`exact`) | *(see JSON)* |
| `F3 vs B2` · `M50_snd` | `+0.0063` | `8/0/4` (`0.1938`) | `d_z = +0.513`, `p₁ = 0.05162` | `0.05383` (`approx`) | *(see JSON)* |

---

## 4. De-Confounded `2 × 2` (`attack × release`) Discovery & All `35` Slices

In `G04`, `slow_attack` was confounded with `short_med_rel_F` and `2trk`. On the de-confounded `G05 dev` full `2 × 2 × 3` factorial, **slow attack — not long release — drives the `M50_snd` gap**, whereas **long release drives the `Off50_snd` gap**:

- **`crisp_atk_T` (`n = 6`):** `B3 M50 = 0.2828` (`capO = 0.6801`, `M100 = 0.3134`, `M250 = 0.3643`, `Fr100 = 0.4012`, `Off50 = 0.0721`).
- **`crisp_atk_F` (`n = 6`):** `B3 M50 = 0.1458` (**`1.94×` lower**, `capO = 0.3966`, `M100 = 0.2044 [+0.0586]`, `M250 = 0.2603 [+0.1145]`, `Fr100 = 0.3269`, `Off50 = 0.0205`).
- **`short_med_rel_T` (`n = 6`):** `B3 M50 = 0.1939` (`Off50 = 0.0723`) vs **`short_med_rel_F` (`n = 6`):** `B3 M50 = 0.2348` (**`Off50 = 0.0203`, `3.56×` lower**).
- **`4` Quadrants (`B3`):** `atk_C_rel_S = 0.2797` (`capO 0.6671`), `atk_C_rel_L = 0.2860` (`capO 0.6934`), **`atk_Sl_rel_S = 0.1080` (`capO 0.2688`, `M250 = 0.2336 [+0.1256]`, `Fr100 = 0.3743`)**, **`atk_Sl_rel_L = 0.1835` (`capO 0.5503`, `M250 = 0.2869 [+0.1034]`)**.

*(Slice `lag100/250_sgn_p*` are medians of per-item quantiles, not note-pooled.)*

| Slice | `n` | `B1` | `B2` | `NA` | `F3` | `B3` | `B3 M100` | `B3 M250` | `B3 Fr100` | `B3 Off50` | `B3 TF1` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `all_12` | `12` | `0.1797` | `0.1883` | `0.1876` | `0.1945` | `0.2143` | `0.2589` | `0.3123` | `0.3641` | `0.0463` | `0.1696` |
| `2trk` | `4` | `0.1576` | `0.1538` | `0.1656` | `0.1667` | `0.1777` | `0.2485` | `0.3161` | `0.3996` | `0.0568` | `0.1611` |
| `3trk` | `4` | `0.2403` | `0.2513` | `0.2535` | `0.2542` | `0.2782` | `0.3113` | `0.3582` | `0.4048` | `0.0628` | `0.2225` |
| `4trk` | `4` | `0.1410` | `0.1597` | `0.1436` | `0.1627` | `0.1870` | `0.2167` | `0.2625` | `0.2878` | `0.0193` | `0.1252` |
| `arch_1` | `2` | `0.1720` | `0.1903` | `0.2069` | `0.2058` | `0.2160` | `0.2895` | `0.3146` | `0.3059` | `0.1003` | `0.2026` |
| `arch_2` | `2` | `0.1432` | `0.1173` | `0.1244` | `0.1277` | `0.1394` | `0.2076` | `0.3177` | `0.4933` | `0.0132` | `0.1196` |
| `arch_3` | `2` | `0.2954` | `0.3203` | `0.3284` | `0.3247` | `0.3418` | `0.3843` | `0.4333` | `0.4549` | `0.0859` | `0.3122` |
| `arch_4` | `2` | `0.1853` | `0.1824` | `0.1787` | `0.1836` | `0.2147` | `0.2383` | `0.2833` | `0.3548` | `0.0396` | `0.1328` |
| `arch_5` | `2` | `0.0973` | `0.1111` | `0.0930` | `0.1093` | `0.1331` | `0.1677` | `0.2198` | `0.2837` | `0.0328` | `0.1086` |
| `arch_6` | `2` | `0.1847` | `0.2083` | `0.1943` | `0.2161` | `0.2408` | `0.2657` | `0.3051` | `0.2919` | `0.0057` | `0.1419` |
| `arch_1345` | `8` | `0.1875` | `0.2010` | `0.2017` | `0.2059` | `0.2264` | `0.2700` | `0.3127` | `0.3498` | `0.0647` | `0.1890` |
| `arch_1345_no_sfz` | `8` | `0.1875` | `0.2010` | `0.2017` | `0.2059` | `0.2264` | `0.2700` | `0.3127` | `0.3498` | `0.0647` | `0.1890` |
| `arch_26` | `4` | `0.1640` | `0.1628` | `0.1593` | `0.1719` | `0.1901` | `0.2367` | `0.3114` | `0.3926` | `0.0095` | `0.1307` |
| `atk_C_rel_S` | `3` | `0.2370` | `0.2392` | `0.2411` | `0.2503` | `0.2797` | `0.3072` | `0.3538` | `0.3947` | `0.1169` | `0.2443` |
| `atk_C_rel_L` | `3` | `0.2566` | `0.2510` | `0.2510` | `0.2591` | `0.2860` | `0.3195` | `0.3748` | `0.4077` | `0.0272` | `0.1875` |
| `atk_Sl_rel_S` | `3` | `0.0844` | `0.0969` | `0.0921` | `0.0970` | `0.1080` | `0.1540` | `0.2336` | `0.3743` | `0.0276` | `0.0745` |
| `atk_Sl_rel_L` | `3` | `0.1406` | `0.1661` | `0.1662` | `0.1716` | `0.1835` | `0.2547` | `0.2869` | `0.2796` | `0.0134` | `0.1720` |
| `crisp_atk_T` | `6` | `0.2468` | `0.2451` | `0.2460` | `0.2547` | `0.2828` | `0.3134` | `0.3643` | `0.4012` | `0.0721` | `0.2159` |
| `crisp_atk_F` | `6` | `0.1125` | `0.1315` | `0.1291` | `0.1343` | `0.1458` | `0.2044` | `0.2603` | `0.3269` | `0.0205` | `0.1232` |
| `crisp_rel80_T` | `3` | `0.2370` | `0.2392` | `0.2411` | `0.2503` | `0.2797` | `0.3072` | `0.3538` | `0.3947` | `0.1169` | `0.2443` |
| `crisp_rel80_F` | `9` | `0.1605` | `0.1713` | `0.1698` | `0.1759` | `0.1925` | `0.2427` | `0.2985` | `0.3539` | `0.0228` | `0.1447` |
| `short_med_rel_T` | `6` | `0.1607` | `0.1680` | `0.1666` | `0.1737` | `0.1939` | `0.2306` | `0.2937` | `0.3845` | `0.0723` | `0.1594` |
| `short_med_rel_F` | `6` | `0.1986` | `0.2085` | `0.2086` | `0.2154` | `0.2348` | `0.2871` | `0.3309` | `0.3437` | `0.0203` | `0.1797` |
| `faithful_mixes` | `7` | `0.2226` | `0.2221` | `0.2297` | `0.2320` | `0.2530` | `0.2935` | `0.3539` | `0.4269` | `0.0683` | `0.2091` |
| `native_s0` | `6` | `0.2029` | `0.2202` | `0.2238` | `0.2286` | `0.2460` | `0.2848` | `0.3512` | `0.4058` | `0.0573` | `0.1882` |
| `varispeed_s_ne0` | `6` | `0.1564` | `0.1563` | `0.1514` | `0.1605` | `0.1826` | `0.2330` | `0.2733` | `0.3223` | `0.0353` | `0.1510` |
| `nat_x_short_T` | `3` | `0.1498` | `0.1602` | `0.1659` | `0.1725` | `0.1872` | `0.2287` | `0.3061` | `0.3948` | `0.0827` | `0.1600` |
| `nat_x_short_F` | `3` | `0.2561` | `0.2802` | `0.2816` | `0.2846` | `0.3049` | `0.3408` | `0.3963` | `0.4167` | `0.0318` | `0.2163` |
| `vs_x_short_T` | `3` | `0.1716` | `0.1758` | `0.1672` | `0.1748` | `0.2006` | `0.2326` | `0.2813` | `0.3741` | `0.0618` | `0.1588` |
| `vs_x_short_F` | `3` | `0.1411` | `0.1368` | `0.1356` | `0.1462` | `0.1646` | `0.2334` | `0.2654` | `0.2706` | `0.0088` | `0.1432` |
| `vs_neg` | `3` | `0.0743` | `0.0871` | `0.0799` | `0.0841` | `0.0975` | `0.1653` | `0.2066` | `0.2952` | `0.0179` | `0.0780` |
| `vs_pos` | `3` | `0.2384` | `0.2256` | `0.2229` | `0.2369` | `0.2677` | `0.3006` | `0.3401` | `0.3495` | `0.0527` | `0.2239` |
| `tight_pan` | `2` | `0.1853` | `0.1824` | `0.1787` | `0.1836` | `0.2147` | `0.2383` | `0.2833` | `0.3548` | `0.0396` | `0.1328` |
| `tight_pan_nat` | `1` | `0.2566` | `0.2397` | `0.2338` | `0.2418` | `0.2875` | `0.3063` | `0.3750` | `0.3886` | `0.0437` | `0.1875` |
| `tight_pan_vs` | `1` | `0.1140` | `0.1250` | `0.1236` | `0.1255` | `0.1418` | `0.1702` | `0.1915` | `0.3209` | `0.0355` | `0.0780` |

- *(Why `vs_neg = 0.0975 < vs_pos = 0.2677` on `dev`:)* Per `G05_CONTRACT.md §4.4`, `vs_neg` holds `2` of the `3` slow-attack varispeed mixes (`g5d_07 [-4, Sl]`, `g5d_10 [-2, Sl]`) plus `3` of the `5` `oct_dbl` tracks (`g5d_07`, `g5d_11`), and downward varispeed (`r_speed < 1`) stretches physical attack time by `1 / r_speed`. On `g5d_07/11/12`, `B3 M50_snd_dbl` rises substantially (`0.0529 -> 0.1481`, `0.0979 -> 0.1126`, `0.1761 -> 0.2640`).

### Per-Item `G05 TB dev` (`12` Mixes, `B3` vs `B1/B2/F3` & `F3_SKIRT` Oracle)

| Mix | Arch / `sh` | `atk / rel` (ms) | `B1 / B2 / F3 / B3` (`M50_snd`) | `B3 M100 / M250` | `Fr100 / Ora` | `tp / gt (pr)` | `lag250` `(p10, p50, p90)` ms | `gap200 (S/X)` | `k̂/k`, `s7b` |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| `g5d_01` | `A1 2t +0` | `17.5 / 57.5` | `0.3103 / 0.3150 / 0.3520 / 0.3792` | `0.3941 / 0.4089` | `0.3826 / 0.3987` | `51 / 135 (134)` | `(-1.2, +8.8, +28.9)` | `18 / 2` | `2/2`, `10` |
| `g5d_02` | `A2 2t +0` | `86.2 / 171.2` | `0.0198 / 0.0138 / 0.0142 / 0.0139` | `0.0972 / 0.2778` | **`0.5700 / 0.4836`** | `1 / 80 (64)` | **`(+62.1, +119.9, +211.8)`** | `5 / 4` | `2/2`, `5` |
| `g5d_03` | `A3 3t +0` | `45.0 / 400.0` | `0.2651 / 0.3085 / 0.3175 / 0.3216` | `0.3819 / 0.4221` | `0.4438 / 0.4627` | `32 / 113 (86)` | `(-27.3, +11.4, +81.8)` | `5 / 2` | `3/3`, `5` |
| `g5d_04` | `A4 3t +0` | `0.0 / 400.0` | `0.2566 / 0.2397 / 0.2418 / 0.2875` | `0.3063 / 0.3750` | `0.3886 / 0.4297` | `46 / 206 (114)` | `(-34.8, +5.4, +108.0)` | `14 / 5` | `2/3`, `8` |
| `g5d_05` | `A5 4t +0` | `43.8 / 135.0` | `0.1194 / 0.1518 / 0.1514 / 0.1684` | `0.1947 / 0.2316` | `0.2319 / 0.2960` | `32 / 258 (122)` | `(-43.7, +4.5, +75.6)` | `1 / 0` | `2/4`, `4` |
| `g5d_06` | `A6 4t +0` | `0.0 / 400.0` | `0.2465 / 0.2925 / 0.2945 / 0.3055` | `0.3343 / 0.3919` | `0.4178 / 0.4925` | `53 / 218 (129)` | `(-20.9, +5.9, +119.6)` | `11 / 6` | `2/4`, `10` |
| `g5d_07` | `A1 2t -4` | `78.7 / 291.4` | `0.0337 / 0.0657 / 0.0597 / 0.0529` | `0.1850 / 0.2203` | `0.2291 / 0.2326` | `6 / 78 (149)` | **`(-15.9, +75.3, +109.0)`** | `11 / 6` | `2/2`, `15` |
| `g5d_08` | `A2 2t +4` | `8.9 / 287.7` | `0.2667 / 0.2207 / 0.2411 / 0.2649` | `0.3179 / 0.3576` | `0.4166 / 0.3151` | `20 / 80 (71)` | `(-84.3, +2.1, +51.3)` | `6 / 4` | `2/2`, `7` |
| `g5d_09` | `A3 3t +2` | `4.5 / 57.9` | `0.3256 / 0.3320 / 0.3319 / 0.3621` | `0.3868 / 0.4444` | `0.4660 / 0.4599` | `44 / 155 (88)` | `(-11.9, +12.4, +110.6)` | `9 / 4` | `2/3`, `6` |
| `g5d_10` | `A4 3t -2` | `61.7 / 81.4` | `0.1140 / 0.1250 / 0.1255 / 0.1418` | `0.1702 / 0.1915` | `0.3209 / 0.4257` | `20 / 177 (105)` | `(-34.0, +7.0, +79.5)` | `8 / 7` | `3/3`, `5` |
| `g5d_11` | `A5 4t -1` | `11.9 / 34.4` | `0.0752 / 0.0705 / 0.0671 / 0.0979` | `0.1407 / 0.2080` | `0.3355 / 0.3992` | `16 / 198 (129)` | **`(-16.1, +53.9, +222.3)`** | `8 / 7` | `3/4`, `19` |
| `g5d_12` | `A6 4t +1` | `53.1 / 377.6` | `0.1230 / 0.1241 / 0.1377 / 0.1761` | `0.1972 / 0.2183` | `0.1660 / 0.3051` | `25 / 213 (71)` | `(-18.6, +17.6, +65.1)` | `8 / 0` | `2/4`, `6` |

- **`sounding_class` recall (`B3` vs `B2`):** `faithful_0` (`1,437`): `279 (19.42%)` vs `244 (16.98%)`; `octave_doubled_0_m12` (`132`): `31 (23.48%)` vs `23 (17.42%)`; `octave_doubled_0_p12` (`38`, single `SFZ` track `vsco2-ce-strings/ViolinEnsSusVib` in `g5d_12`): `0/38 (0.0%)` across all `5` arms *(reflects natural bowed-string weak-fundamental physics on the violin G-string: `P(+12) - P(0) = +18.98 dB`, `P(+19) = +11.24 dB`, `P(+24) = +13.61 dB`, plus masking by `t3`/`t2`; `g5d_12`'s `M50_snd_dbl` jump `0.1761 -> 0.2640` is driven by `t0 TR-Resotranze` [`octave_doubled_0_m12`], not `t1`)*; `transposed_m12` (`213`): `21 (9.86%)` vs `18 (8.45%)`; `transposed_p12` (`91`): `15 (16.48%)` vs `15 (16.48%)`. *(Hygiene note: `g5d_12 t2` `surge:Drums/Perc 3` [sole `n_rel_obs = 0` track in `36` `dev` tracks] slipped past `g02_tb.HAZARDOUS_SUBSTRS` because it checks `"percuss"`/`"cowbell"`, not `"drum"`/`\bperc\b`; `G05 dev` stays frozen and `"drum"`, `\bperc\b`, `"kick"`, `"snare"`, `"hihat"` are queued for `G06` `HAZARDOUS_SUBSTRS`.)*

---

## 5. `Tier A-G05` By Tier, New `M8_01..09`, Key Controls & `72`-Excerpt Sweep

| Tier | `n` | `B1` | `B2` | `NA` | `F3` | `B3` | `B3 Off50` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `M1` | `8` | `0.5014` | `0.5458` | `0.5802` | `0.6352` | **`0.6606`** | `0.3400` |
| `M2` | `6` | `0.7085` | `0.8783` | `0.8783` | `0.9021` | **`0.9259`** | `0.7222` |
| `M3` | `6` | `0.8394` | `0.8409` | `0.8492` | `0.8473` | **`0.8624`** | `0.5233` |
| `M4` | `4` | `0.6189` | **`0.7200`** | `0.6300` | `0.6483` | `0.7069` | `0.5546` |
| `M4_DIAG` *(excl.)* | `2` | `0.4445` | `0.5750` | `0.6250` | `0.5750` | `0.5416` | `0.5416` |
| `M5` | `4` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `0.4167` |
| `M6` | `8` | `0.8311` | `0.8871` | `0.8615` | `0.8510` | **`0.8871`** | `0.7966` |
| `M7` | `12` | `0.8231` | `0.8431` | `0.8431` | `0.8273` | `0.8410` | `0.5421` |
| `M8` | `9` | `0.6139` | `0.8105` | `0.8268` | `0.8093` | `0.8177` | `0.3876` |
| `R0` | `6` | `0.6889` | `0.7682` | `0.7682` | `0.7682` | `0.7682` | `0.3722` |
| **`TA9` (excl. `M4_DIAG`)** | `63` | `0.7361` | `0.8104` | `0.8041` | `0.8099` | **`0.8300`** | — |
| **`TA8` (compat)** | `54` | `0.7514` | `0.8104` | `0.8013` | `0.8099` | **`0.8315`** | — |

- **New `M8_01..09` (`B3` unless noted):**
  - `M8_01_slow_atk_2trk_60ms`: `0.7778` (`10/8`, `m100 = 0.8889`, `lag250 = (-36, +10, +48) ms`, `gap = 2/0` — `2` early-close `40 ms` blips on `p=54/56` + `+90 ms` lag on `p=68`).
  - `M8_02_slow_atk_2trk_120ms_plate`: `0.8750` (`8/8`, `m100 = 1.0000`, `lag250 = (-2, +30, +56) ms`, `gap = 0/0` — `p=61` `+70 ms` late).
  - `M8_03_long_rel_onset_in_tail_400ms`: `0.8696` (`13/10`, `Off50 = 0.000`, `k = 3/2` — `10/10` GT found; `3` extra FPs are `H1`-falling post-close tail retriggers on `p=34, 63`).
  - `M8_04_long_rel_tightpan_3trk`: `0.9231` (`14/12`, `Off50 = 0.077`, `k = 2/3` — `12/12` GT found; `2` extra FPs are `H1`-falling tail retriggers on `p=47`).
  - `M8_05_ctrl_vibrato_no_chatter_cross`: `0.7500` (`4/4`, `k = 2/2`, `gap = 0/0`).
  - `M8_06_ctrl_dry_fm_harm_bloom_no_oct`: **`0.3636` (`8/3`, `tp = 2`, `oct_halluc_ev = 3`, `twelfth_halluc_ev = 3`, `dbl_oct = 0`)** — identical across `B2/NA/F3/B3` (bookmark for `G05-S2`).
  - `R0_06 / M8_07 (+1) / M8_08 (-2)` multi-shift: `B3` `trem_ev = 3 / 1 / 2` (`max_trem_ev = 3`, `clack_ev = 1` on all `3`; `B2/NA/F3`: `3 / 1 / 1`, `B1`: `3 / 2 / 4`).
  - `M8_09_ctrl_2trk_simul_oct_double`: **`1.0000` (`8/8`, `upper_oct_rec = 1.0`, `lower_tp = 4/4`)**, **`k_hat = 1/2` (`k_hat_eq_2 = False`)** (bookmark for `G05-S3` `F1` clustering).
- **Other Key Controls (`B3`):** `M4_03_param_orch_brass_strings = 0.500` (`8/4`, **`gap = 0/4` cross-track vibrato ping-pong** on `p=71`: gaps `40, 120, 80, 40 ms` vs `B2 0.857 [3/4]`); `M7_05_swell_vib_chorale = 0.400` (`6/4`, `gap = 1/0` [`40 ms`] + `400 ms` dropout on `p=62`); `M7_06_ctrl_staccato_restrike_no_merge = 1.000` (`6/6`, `4` restrike `0.0 ms` snaps + `1` `24.4 ms` silent gap, vs `B2 4/6`); `M6_07 / M6_08 / M7_08 = 0 / 0 / 0` octave hallucinations; `M3_05 = 1.000 (6/6, k=1/1)`; `M7_09/R0_03/R0_04 = 0/35` dedicated rest FPs.
- **`72`-Excerpt Reverb Sweep (`468` rest frames):** `B1 = 30/468 (19/72)`, `B2 = 11/468 (6/72)`, `NA = 10/468 (5/72)`, `F3 = 10/468 (5/72)`, **`B3 = 7/468 (4/72)`** — **all `7` at `@-5 dB`** (`0/156` at `@-12 dB`, `0/156` at `@-8 dB`): `SW_m206_st07_w05 (4/6)`, `SW_r001_st01_w05 (1/7)`, `SW_r001_st05_w05 (1/7)`, `SW_r001_st11_w05 (1/7)`.

---

## 6. Key Implication for `G05-S1`

1. **`B3` is strongly validated on fresh `G05 dev` (`+0.0260` vs `B2`, `11/0/1`, `p₁ = 0.00108`; `+0.0198` vs `F3`, `10/0/2`, `p₁ = 0.00061`).**
2. **Three distinct envelope mechanisms dominate `B3`'s remaining `M50_snd` / `TF1_snd` gaps** (detailed with read-only acoustic probes in `studies/G05_S1_envelope_tracker/G05_S1_PROTOCOL.md §2`):
   - `S1-A1` (Mode B): Expected-decay log-power innovation (`low_j < 3 dB` jumps from `4.8%` on `g5d_01` to `49.1% / 56.7%` on `g5d_06 / g5d_12`) **plus** `H1`-falling post-close tail-retrigger veto (`5/5` `M8_03/04` FPs have `h1_post/pre <= 0.71` & `h1_post/pk <= 0.063`; cuts `18 FP / 0 TP` on `TB dev`).
   - `S1-A2` (Mode A): Slow-attack rise-foot backtracking (`crisp_atk_F = 0.1458` vs `crisp_atk_T = 0.2828`; `g5d_02` `Fr100 = 0.5700 > oracle 0.4836` yet `M50 = 0.0139` because `anchor_onset_10ms` rejects `rt_20_80 > 30/55 ms`).
   - `S1-A3` (Vibrato hysteresis): `B3` runs with `use_r3_swell = False`, leaving `151` `gap <= 200 ms` pairs (`104` same + `47` cross) plus `M4_03`'s `4/4` cross-track splits (`40–120 ms`). Even if legacy `R3b` were turned on, its `cd_norm < 0.30` choke blocks vibrato (`cd = 0.63–0.72`) and its `60 ms` cap misses `80–120 ms` gaps. Trough-energy + fundamental `TBCR` continuity separates `M4_03/M7_05/M8_01/FRAG` from silent `M7_06` (`pf/pk = 0.001, tb = +3.2 dB`) with `0` true onsets lost on `TB dev`.
