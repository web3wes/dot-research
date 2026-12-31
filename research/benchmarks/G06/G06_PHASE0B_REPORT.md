# `G06` Phase 0b Pool Expansion, Build & Seal Report (`R71-Branch-G`, `dev` + Sealed `blind_v6`)

- **Status:** `v1.0 — COMPLETE & SEALED · SUBMITTED FOR CUSTODY AUDIT & ENTRY 086 CERTIFICATION (0 blind_v6 OPENS; 0 eval_g06_dev.py / G06-S1..S4 RUNS)`
- **Date:** `2026-12-18 UTC` (`expansion_bank_v2` `20:16:54Z`, `Tier A` `20:23:19Z`, `Tier B` `20:39:33Z`)
- **Authority:** `benchmarks/G06/G06_CONTRACT.md v1.2` (`cd8b638b01876ddd578122c2fed7420403b7b27cfca2ac6aa470d1d51b06198d`, byte-frozen), `benchmarks/G06/G06_POOL_EXPANSION_PLAN.md v1.1` (`37c9c8c702e389a49f2020a436978cd1c2737d0c7f675d9af698ddb809642ee5`, byte-frozen), `METHODOLOGY_PERCEPTUAL_SYNTHESIS.md v1.0` (`be51cd4fe2d80a501b387e8d812a1bbb3ab72d9bd0d82ff70e3b60f13675aab0`), `METHODOLOGY_PERCEPTUAL_SYNTHESIS_P8.md v1.1` (`b4cbf865d65c074cca589d518df64ccba294a5b1e71f51090cae4f1c7554254c`), `DIRECTOR_LOG.md` Entry 085 (`L6462-L6618`, prior anchor `62e71500...`), Entry 085b (`L6622-L6647`, prior anchor `b6058f5d...`), and Entry 085c (`L6651-L6678`, `504876d728f44379b7007876fd020cf5c094a128a6b570e976d3574b459a3eea`), `D-E085-2..D-E085-5`.
- **Execution Discipline (`E6` & Custody):** Strictly factual build-and-seal report (zero pre-registered prediction tallies, zero vendor/engine/patch/preset names, zero private seeds or private-directory paths, zero literal at-signs). All Phase 0b builds ran CPU-only (`python.exe -u -I -B`, `6` BLAS/OMP `"1"`, `PYTHONOPTIMIZE` stripped, `__debug__ == True`). **All Entry 085 holds remain active:** zero `eval_g06_dev.py` runs, zero `G06-S1..S4` experiments, zero `blind_v6` opens (`opened = 0`, `permanently_retired = False`, `retries = 0`), and `5/5` retired blind splits (`G01-G05`) remain untouched.
- **Note on Phase Naming:** Unlike `G05` (where Phase 0b held the baseline evaluation), `G06` separates Phase 0a (`G06-S0` diagnostic funnel, certified in Entry 085), **Phase 0b** (pool expansion + `Tier A/B-G06` build & seal, reported here), and **Phase 0c** (`eval_g06_dev.py` baseline & oracle evaluation, held until Entry 086).

---

## 1. Builder Scripts & Two-SHA Provenance Lineages

| Script | Status | Prior SHA-256 (Bytes / Lines) | Final SHA-256 (Bytes / Lines) | Authorized Scope |
|---|---|---|---|---|
| `benchmarks/G06/build_g06_expansion.py` | Amended (Entry 085b) -> re-frozen | `48cef16585c5e7d56e4c6e8b57638735af84565f6c91cfd6bc9fd1f001223cc7` (`28,544 B / 583 L`; first `374` ok + `2` rej) | `1af8946c0588cb76b525d0b394fae9bc89dc2d6439ca5456bae67f7ae31fc429` (`28,581 B / 583 L`; final `102` primary) | Strictly `L49` & `L533`: `MAX_EXPANSION_BYTES` `0.95 -> 1.30 GB` dec (`topup_used = 0` held; `git diff 7d299ca..84f8e96`, `--selftest` PASS) |
| `benchmarks/G06/build_g06_tier_a.py` | Byte-frozen | `10e71c272cbd7ef8174a7ca93864166aa1b915f1659c44d6eb71ce129c86fce1` (`40,828 B / 690 L`) | *(unchanged)* | `0` edits (`--selftest` PASS) |
| `benchmarks/G06/build_g06_tier_b.py` | Amended (Entry 085c) -> re-frozen | `fed453969a1202c902480ecd91566af248205afb8a796e54192b7ec8a7662493` (`60,757 B / 936 L`) | `e4758e29f4c70c149c7c0abec08bebda06dd9727b5c6a9836276fc4cf5aec9e9` (`60,892 B / 937 L`) | Strictly `L290` insert + `L307` replace: alternating `attempt & 1` `pick_order` / `pick_order_mcf` (`-n_tracks`), zero constraint/spec/seed/RNG changes (`git diff 84f8e96..0cf0687`, `--selftest` PASS) |

- **Pre-Render `D-E085-2` Gate:** `5/5` revised `f6c63cf` file SHAs exact; `3/3` builder `--selftest` PASS (`0.28 / 11.81 / 1.48 s`); expanded dynamic leak scan (`4,913` dyn + `471` PNM + `8` seeds) = `0` confirmed leaks; `--dry-run-select` = `rc = 0` (`478`, `pool_kept = 2,516`, `0` stdout leaks); `[C-N5]` fail-closed missing-`G05` check = `rc = 1`; private `exclude_hashes_g06.json` written (`339/328/325/745`, SHA-256 `ce0ee7c834dd4e18f81f6e5fcb90c670b8a5b4876221b2ee23a62b4f313c5b6d`).
- **Two-Pass Step 1 Resume:** The initial pass cleanly checkpointed `374` ok + `2` rejected (`376/478`, `47/52` batches, `592.04 s`) at `958,547,708 B` (`> 950,000,000 B` original cap) because `370/374` rendered patches were `gt80__gt555` sustained stereo sounds averaging `2.572 MB/patch` in lossless `PCM_24` FLAC (`1.33x` `G05`'s `1.934 MB/patch`). After Entry 085b raised the expansion cap to `1.30 GB` (combined `G06` cap `2.30 GB`, `topup_used = 0` held), resuming the final `102` primary patches completed in `309.19 s`.

---

## 2. Step 1 — `expansion_bank_v2/` (Anonymized Summary)

- **Source:** `benchmarks/G06/g06_expansion_summary_public.json` (`2,284 B`, `85 L`, SHA-256 `74dd18ec67af4a8d8f1c71e62eb27424a83c9ba37b0f9d63ec9b62b611904c57`); private `expansion_manifest_sha256` `9295f8b7e6dcde0e785d2ac4d2546e20395becb6121331ad724744d63140a100`.
- **Yield & Format:** `selection_seed = 20260600` (`[C-N1]`), **`topup_used = 0`**, `478` attempted -> **`473` succeeded (`99.0%`) + `5` rejected** (`clipped: 1, render_exception: 1, silent_full: 3`). `436` true-stereo / `37` dual-mono; `PCM_24`, `473` `soxr`-resampled, VST3 `2`-stage filter (`25.0 Hz` HPF / `19,500.0 Hz` LPF), `34` slow-attack role reroutes, `119` pre-B bleed flagged, `0` post-render collisions, `ref_shas_verified_pre_post = True`.
- **Anonymized Distributions (`n = 473`):**
  - By engine slot: `eng_00: 14`, `eng_01: 45`, `eng_02: 414`.
  - By role: `bass_groove: 47`, `brass_stabs: 31`, `keys_comp: 59`, `melodic_lead: 96`, `pad_chords: 218`, `pluck_riff: 22`.
  - By envelope cell: `gt80__gt555: 412`, `gt80__le178: 3`, `gt80__178_555: 2`, `le80__le178: 28`, `le80__gt555: 15`, `le80__178_555: 13`.
  - Rejections by `(role, engine slot)`: `bass_groove__eng_01: 1`, `keys_comp__eng_00: 2`, `melodic_lead__eng_02: 1`, `pad_chords__eng_02: 1`.
  - Catalog pool filtering: `pool_kept = 2,516` (`pool_anon_engine_spread_desc = [1553, 750, 213]`, `gt80_gt555_keys_comp_included = 30`; skipped: `skip_bank = 527`, `skip_g05_exp_or_done = 472`, `skip_g02_hazard = 810`, `skip_g06_drum_perc_hazard = 111`, `skip_extra_artic = 21`).
- **Size:** `1,124,709,063 B` pre-receipt (`1,124,713,012 B` post-receipt / `1,124.71 MB` dec across `1,422` files, `<= 1.30 GB` cap).

---

## 3. Step 2 — `Tier A-G06` (`77 dev` + `72 sweep` + `77 blind_v6`)

- **Public Seal Receipt:** `benchmarks/G06/tier_a_g06_blind_seal_receipt.json` (`9,037 B`, `175 L`, SHA-256 `63acf27fdf97c07f73c56fc1e644aacb5d969656e51c7f9f1f4251484ad9f945`).
- **Tier Counts (identical `77` in `dev` and `blind_v6`):** `M1: 8, M2: 6, M3: 6, M4: 4, M4_DIAG: 2, M5: 4, M6: 8, M7: 12, M8: 9, M9: 12, R0: 6`.
- **`Tier A dev` (`77`, `seed = 20260601`, `14.11 s`):** `173,078,475 B` (`173.08 MB`, `79` files), `76/76` physics checks PASS (`ALL_PASS = True`), `exclude_total_checked_dev = 1,415` (`670` prior `Tier A` + `745` `Tier B` `excl10`). Manifest `d555a850...`, physics receipt `34e5b1f3...`.
- **`tier_a_dev_reverb_sweep` (`72`):** `141,171,457 B` (`141.17 MB`, `73` files), `reverb_sweep_vs_blind_v6_overlap = 0`. Manifest `11c179f4...`.
- **`Tier A blind_v6` (`77`, fresh private seed, `8.35 s` accepted attempt):** `173,078,343 B` (`173.08 MB`, `79` files), `71/71` physics checks PASS (`ALL_PASS = True`), `n_rejected_physics_seeds = 1` (`zero_unintended_clips` on attempt 1, logged strictly inside private seal), `exclude_total_checked_blind = 1,564` (`+77 dev + 72 sweep`). Private `manifest_sha256` `7ffab07d5e60edd472798418389de3cb88b03ad7e10bdda51e5526b8ff2c5574`, `physics_verify_receipt_sha256` `4750cb49c443efd7656f8623fb123e0a22d0128fc1207cb5cc1557f43d11399e`, `private_seal_sha256` `9c400202414a6cb460d56aa0d680fd991cf6c5f85ee368b316aa83e3cd31bcea`.
- **Disjointness:** `45/45` core `G02-G06` `dev+blind` pairwise audio SHA-256 overlaps = `0`; `g01_dev_v11_vs_blind_v6_overlap = 0`; `reverb_sweep_vs_blind_v6_overlap = 0`; `tb_excl10_vs_blind_v6_overlap = 0`.

---

## 4. Step 3 — `Tier B-G06` (`18 dev` + `36 blind_v6`, `matrix_tier = 0`, `search_tier = 0`)

- **Combined Qualified Pool (`473/473` `[C-N4]` per-clip SHA parity, `0` `excl10`, `0` `dedup`, `0` `haz`):**
  - `n_raw_clean = 916`, **`n_qualified = 746`** (`n_b0 = 251`, `n_b1 = 495`), **`n_ok_all_s = 690`**, `n_rel_obs_0 = {}`.
  - `quad_ok_all_s = {C_L: 307, C_S: 273, Sl_L: 80, Sl_S: 30}` -> **`Sl_L = 80` (`b0 = 27 >= 14`, `b1 = 53 >= 28` -> `matrix_tier = 0`, clearing the `46` guard by `+34` with `topup_used = 0`)**.
  - `role_ok_all_s = {bass_groove: 137, brass_stabs: 34, high_chime: 13, keys_comp: 89, melodic_lead: 128, pad_chords: 261, pluck_riff: 28}`; `qualified_anon_engine_spread_desc = [526, 110, 80, 12, 9, 9]`.
- **Pre-Build `--dry-run-plan` (`0` writes, `0` stdout leaks):** `dev` `rc = 0` (`89.77 s`, `matrix_tier = 0, search_tier = 0, attempt = 51, attempt & 1 = 1` [`pick_order_mcf`]); `blind_v6` (dummy seed) `rc = 0` (`80.28 s`, `matrix_tier = 0, search_tier = 0, attempt = 6, attempt & 1 = 0` [`abba`]).
- **Split-Level Build Summary (`21/21` physics PASS on both splits):**

| Metric | `Tier B dev` (`seed = 20260602`) | `Tier B blind_v6` (fresh private seed) |
|---|---:|---:|
| Build wall time | `88.88 s` | `95.57 s` |
| `matrix_tier` / `search_tier` / `fallback_tier_used` | `0 / 0 / 0` | `0 / 0 / 0` |
| `plan_attempt` (`attempt & 1` ordering) | `51` (`1`, `pick_order_mcf`) | `20` (`0`, `abba`) |
| Arrangements / Tracks / Total GT Notes | `18 / 54 / 2,996` | `36 / 108 / 5,913` |
| `n_crisp_attack` / `n_crisp_release` / `n_short_med_release` | `12 / 6 / 6` | `24 / 8 / 12` |
| `n_native_s0` / `n_varispeed` / `n_tight_pan` | `9 / 9 / 6` | `18 / 18 / 12` |
| `crisp80_nat_vs` | `[3, 3]` | `[4, 4]` |
| `faithful_mix_nat_vs` (total faithful tracks) | `[4, 6]` (`10/18` mixes; `42/54`) | `[11, 13]` (`24/36` mixes; `87/108`) |
| `transposed_trk_nat_vs` / `oct_dbl_trk_nat_vs` | `[4, 3]` (`7`) / `[3, 2]` (`5`) | `[4, 3]` (`7`) / `[8, 6]` (`14`) |
| `sfz_trk_nat_vs` | `[0, 0]` (`0`) | `[0, 1]` (`1`) |
| `sounding_class` counts | `faithful_0: 42, octave_doubled_0_m12: 5, transposed_m12: 7` | `faithful_0: 87, octave_doubled_0_m12: 12, octave_doubled_0_p12: 2, transposed_m12: 5, transposed_p12: 2` |
| `sub_a0_doubled_notes` / `super_c8_doubled_notes` | `13 / 0` | `41 / 0` (`3` tracks) |
| `vs_gt_pos_neg` / `vs_gt_imbalance`* | `[679, 788]` / `0.1383`* | `[1388, 1493]` / `0.0703` |
| `max_relax` / `total_relax` | `4 / 31` | `4 / 41` |
| Physics verify (`ALL_PASS`) | `21/21` (`True`) | `21/21` (`True`) |
| Directory bytes (files; audio MB) | `104,333,008 B` (`38`; `103.19 MB`) | `206,661,079 B` (`74`; `204.41 MB`) |

*\*Transparent note on `vs_gt_imbalance`: `build_g06_tier_b.py:L409-L410` (untouched from certified `f6c63cf`) defines `vs_imb = abs(gt_vp - gt_vn) / max(gt_vp, gt_vn, 1)` and enforces `vs_imb <= vs_gt_cap` (`0.12` at `search_tier = 0`) strictly on `blind_v6` (`0.0703 <= 0.12`), leaving `dev` unconstrained (`0.1383`; note `|679 - 788| / (679 + 788) = 0.0743`).*

- **Private `Tier B blind_v6` Seal References (from public receipt `b2075a28...`):** `manifest_sha256` `fb26743fea82da436182d484abf8316aa44b95372b2a4577598fde27581ded18`, `physics_verify_receipt_sha256` `ffb99b5e1ba35968dd47d7fec80754a69a92a67be6f7773bdd95d73eaf28b692`, `private_seal_sha256` `0a822bf7cca0d7cdab7e8efc08e084b6b85a7d0d22bceca8926efef62cfddd9a`.
- **`blind_v6` Sounding-Class Half-Split Balance:** `native_s0`: `{faithful_0: 42, octave_doubled_0_m12: 7, octave_doubled_0_p12: 1, transposed_m12: 3, transposed_p12: 1}`; `varispeed`: `{faithful_0: 45, octave_doubled_0_m12: 5, octave_doubled_0_p12: 1, transposed_m12: 2, transposed_p12: 1}`.
- **`12`-Way `4`-Key Disjointness (via `exclude_hashes_g06.json` `10`-split union):** `g06_dev vs prior10 = 0/0/0/0`; `g06_blind_v6 vs prior10 = 0/0/0/0`; `g06_dev vs g06_blind_v6 = 0/0/0/0`; `g06_dev_vs_blind_mix_audio_overlap = 0`; `retired_blind_splits_opened = 0`.

---

## 5. Exact Public Artifact Manifest (`8/8` Verified, `cr = 0`, `at = 0`)

| Path (relative to `R71-Branch-G/branch/`) | Bytes | Lines | Dynamic Leak Scan (`dyn=7,945, pnm=947, seeds=11`) | SHA-256 |
|---|---:|---:|---|---|
| `benchmarks/G06/g06_expansion_summary_public.json` | `2,284` | `85` | `0` all | `74dd18ec67af4a8d8f1c71e62eb27424a83c9ba37b0f9d63ec9b62b611904c57` |
| `benchmarks/G06/tier_a_g06_blind_seal_receipt.json` | `9,037` | `175` | `0` all | `63acf27fdf97c07f73c56fc1e644aacb5d969656e51c7f9f1f4251484ad9f945` |
| `benchmarks/G06/tier_b_g06_blind_seal_receipt.json` | `7,499` | `203` | `0` all | `b2075a284f9dca97a9e6ea0b57cf40f56dc5102e87411da23db883a83e28b6a8` |
| `benchmarks/G06/tier_a_dev/manifest.json` | `220,350` | `8,631` | `0` all | `d555a850dea516883d74e01efd54999cd626952d0c5fa23733eed959e9667e3c` |
| `benchmarks/G06/tier_a_dev/physics_verify_receipt.json` | `9,885` | `523` | `0` all | `34e5b1f331a6cad8301f1dd34c9950c46b5c7333fc05566e7a434050facb2006` |
| `benchmarks/G06/tier_a_dev_reverb_sweep/manifest.json` | `157,441` | `6,417` | `0` all | `11c179f43d6432c93f122317b939e215fd2cc2996492765070717024652c8db5` |
| `benchmarks/G06/tier_b_dev/physics_verify_receipt.json` | `3,183` | `176` | `0` all | `49033886c660efa964be75351cbaad550415f7815757eba2226e23371eef73eb` |
| `benchmarks/G06/tier_b_dev/manifest.json` | `207,036` | `6,636` | `0` blind/seed/path* | `153fa6e665dff01d3e6f3c22a9be105880b9278c6ecd580bf7d016eaac1fb5cc` |

*\*`tier_b_dev/manifest.json` and `18/18` `tier_b_dev/arrangements/*/arrangement_meta.json` carry public `dev`-split track metadata matching the `G05` `tier_b_dev/manifest.json` schema by design; verified `0` `G05`/`G06` blind-track tokens/names/IDs, `0` private seeds, `0` private-dir/stat tokens, `0` absolute paths, `at = 0`, `cr = 0`, `tlf = True`.*

---

## 6. Footprint, Integrity Invariants & `D-E085-5` Backup Status

- **Exact `G06` Footprint (under BOTH original `1.95 GB` and amended `2.30 GB` cap):**
  - `expansion_bank_v2/`: `1,422` files, `1,124,713,012 B` (`1,124.71 MB` dec `<= 1.30 GB` cap)
  - `tier_a_dev/`: `79` files, `173,078,475 B` (`173.08 MB` dec)
  - `tier_a_dev_reverb_sweep/`: `73` files, `141,171,457 B` (`141.17 MB` dec)
  - `tier_a_blind_v6/`: `79` files, `173,078,343 B` (`173.08 MB` dec)
  - `tier_b_dev/`: `38` files, `104,333,008 B` (`104.33 MB` dec)
  - `tier_b_blind_v6/`: `74` files, `206,661,079 B` (`206.66 MB` dec)
  - **Combined `6` `G06` directories:** **`1,923,035,374 B` (`1,923.04 MB` / `1.9230 GB` dec `<= 2.30 GB` cap)** *(including private logs/seals/excludes + `3` public receipts: `1,923,336,247 B` / `1.9233 GB` dec)*.
  - **Private `G06/` directory (all files incl. logs/seals/excludes):** `1,585` files, `1,504,734,487 B` (`1,504.73 MB` dec); JSON metadata only: `3,728,690 B` (`3.73 MB` dec).
  - **`C:` free post-seal:** **`81.886 GB` dec / `76.263 GiB` bin** (`>= 10.0 GB` hard floor).
- **Seal & Untouched-Set Invariants:**
  - `4/4` `G06` seals (`2` Tier A + `2` Tier B): `blind_v6_queries_opened = 0` (`int`), `permanently_retired = False` (`bool`), `retries = 0` (`int`), `physics_all_pass = True`.
  - `8/8` pinned upstream refs, `47/47` `EXPECTED_PUBLIC_SHAS` (incl. `13/13` observers), `5/5` `blind_eval_g05_v5/` JSONs, `4/4` `G05` seals, `G05` `expansion_bank/` (`1,413` files, `838,348,070 B`), `general_separator_bank/` (`3,586` files, `3,586,586,298 B`), `8/8` `G01-G04` + `3/3` `G05` private subdir `mtime_ns`, `immutable_export/`, and `AB-Lab/` all verified unchanged.
  - `0` `__pycache__` in `benchmarks/G06/`; `coordination/board.json` restored to exact SHA-12 `a05f88a21c9b` (`active = {}`); temporary render host `8787` stopped (ear-test port `8792` untouched).
- **`D-E085-5` Encrypted Vault Backup Status:** **`DEFERRED`** (awaiting explicit sync scheduling / Entry 086 tracking; private `G06/` raw size = `1,504,734,487 B`, JSON-only = `3,728,690 B`; documented client-side encrypted archive command: `scripts/sync_drive_assets.py --tiers vault --custodian-mode` per `DRIVE_BACKUP_PROTOCOL.md:L64`).
