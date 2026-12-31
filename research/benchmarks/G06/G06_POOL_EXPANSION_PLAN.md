# `G06` Pre-Benchmark Strictly-Disjoint Pool Expansion Plan (`v1.1`)

> **STATUS:** `v1.1 — AUTHORED UNDER ENTRY 084 (D-E084-4); CUSTODIAN --dry-run-select & --dry-run-plan VERIFIED; PENDING ENTRY 085 PRE-RENDER SIGN-OFF (ZERO expansion_bank_v2/ VST3 RENDERS OR G06 SEALS UNTIL RATIFIED!)`
> - **Date:** `2026-12-18 UTC`
> - **Authority:** `benchmarks/G06/G06_CONTRACT.md v1.2` (`cd8b638b01876ddd578122c2fed7420403b7b27cfca2ac6aa470d1d51b06198d`, `§5`, `§7`, `§9`), Entry 084 (`DIRECTOR_LOG.md:L6330–6458`, `D-E084-4`, `D-E084-6`), Custodian Read-Only Remaining-Source Inventory (`#764`), `EVIDENCE_PRESERVATION.md`, `CUSTODIAN_PROTOCOL.md`, `WORKSPACE_ISOLATION.md`.
> - **Purpose:** Provide a deterministic, auditable, strictly-disjoint (`0` overlap with `G01–G05` `10` splits, `0` mutation to `general_separator_bank/` or `G05` `expansion_bank/`) expansion of real multi-VST paired audio+MIDI inside a **fresh `G06` `expansion_bank_v2/`** directory so `G06 Tier B` (`18 dev + 36 blind_v6 = 54` mixes, `162` disjoint tracks, `3`-regime `{C_S, C_L, Sl_L}` full factorial) satisfies its strict-majority `Sl_L` (`42` tracks needed: `14 dev + 28 blind_v6`) and `keys_comp`/`pluck_riff` headroom requirements.
> - **Zero-Leak Notice:** Strictly anonymized aggregate counts and public schema/renderer references only — zero blind filenames, zero patch names, zero private seeds, zero literal at-sign handles, and zero secret hex suffixes.

---

## 1. Verified Remaining Supply After `G01–G05` (`#764`)

After `G01–G05` consumed **`10` splits** (`4`-key union: **`339`** `patch_id`, **`328`** `engine::name`, **`325`** `midi_sha256`, **`745`** stem `audio_sha256` [`781` incl. `36` `G05` mix hashes]; `G05` consumed `108` tracks: `36 dev` + `72 blind_v5`):

- **Qualified disjoint pool (`build_g05_tier_b.py` parity):** **`351`** (`57` `general_separator_bank` + `294` `G05` `expansion_bank`).
- **Mandatory `G06` drum/perc hazard filter (`r"drum|\bperc\b|kick|snare|hihat|hi-hat"`):** drops **`9`** rows (all from `G05` expansion, strictly containing all `3/3` `n_rel_obs == 0` rows) -> **`342` clean** (`298` `ok_s0`, **`293` `ok_all_s`**, `228` true-stereo / `114` dual-mono).
- **Clean `ok_all_s` counts (`293` total):**
  - By quadrant: `C_S = 180` (`115 C_c80 + 65 C_m250`), `C_L = 98`, `Sl_S = 9` (`5 Sl_c80 + 4 Sl_m250`), **`Sl_L = 6`**, `crisp_rel80 = 120`.
  - By role: `bass_groove = 100` (`0` `Sl` `ok_s0`), `pad_chords = 74` (`11` `Sl`), `melodic_lead = 50` (`4` `Sl`), `keys_comp = 34`, `high_chime = 13`, `pluck_riff = 12`, `brass_stabs = 10`.
  - Anonymous engine-count spread (`6` engines incl. `.sfz`, desc): `[182, 73, 66, 12, 9, 9]` raw / `[174, 72, 66, 12, 9, 9]` clean.
  - Remaining CC0 melodic `.sfz`: **`9/13`** (`0/9` in `atk > 40 ms`; **`0`** unrendered clean melodic `.sfz` files remain).
- **Acute bottleneck:** `G05` consumed `41/61` (`67.2%`) of `Sl`, leaving only **`6` `Sl_L` `ok_all_s`** vs **`42`** strict-majority tracks needed (`14 dev + 28 blind_v6`). In the `4,518`-entry `master_catalog.json` (`2,516` strictly novel no-hazard across `3` VST3 engines), `gt80__le178` and `gt80__178_555` non-bass are **`0/0` (EXHAUSTED)**, whereas **`gt80__gt555`** holds **`396` non-bass** (`321 > 120 ms`, `236 > 200 ms`, `150 > 300 ms`) + **`43` bass** (`28 > 120 ms`, `18 > 200 ms`), plus `419` `keys_comp`/`pluck_riff`, and **`221` clean no-hazard MIDI-less `general_separator_bank` rows** (`43 gt80__gt555` non-bass, `5` bass, `15 keys`, `37 pluck`, `7 gt80` slow-short non-bass).
- **`Slakh2100`:** Absent on local disk (`~95–105 GB` exceeds headroom) — **NOT downloaded in `G06`**.

---

## 2. Targeted `G06` Expansion Render Budget (`<= 480` Raw Primary + `<= 80` Single Top-Up Reserve)

Apply `build_g02_tier_b.is_hazardous` (`category+name+id`) + `G05` `EXTRA_ARTIC` (`id+name+category+tags`) + **mandatory `G06` drum/perc hazard regex** `r"drum|\bperc\b|kick|snare|hihat|hi-hat"` (`re.IGNORECASE`, over `id+name+category+tags`). Normalize engine names **before** hashing and **before** role inference (`random.Random(seed32(f"G06_EXP_MIDI::{pid}"))`; slow-attack role rerouting delegates to frozen `build_g05_expansion.protect_slow_attack_role`, while phrase-A/B MIDI seeds derive from `G06_EXP_MIDI::{pid}::{A,B}`). Use calibrated `chord == False` single-note probes (`attack_s > 80 ms` slow; `tail_s > 555 ms` or all-`tail_censored` -> `gt555`). Selection seed: **`20260600`** (`sha256(f"G06_EXP_SEL::20260600::{engine}::{name}")`).

| Stratum (`build_g06_expansion.py`) | Supply (Catalog / MIDI-less Bank Reserve) | Primary Target (Raw VST3) | Priority & Rationale |
|---|---:|---:|---|
| `gt80__gt555` non-bass | `396` / `43` | **`372`** | Priority tiers: `atk > 300 ms` -> `> 200 ms` -> `> 120 ms` -> `> 80 ms`, engine round-robin; expected `~45–90` new `Sl_L` `ok_all_s` (`G05` realized `12.2%` -> `~45` + `6` = `~51` vs `42` needed). |
| `gt80__gt555` (+ `gt80`) bass | `43` `gt555` + `gt80` / `5` reserve | **`48`** (`43 + 5`) | `atk > 200 ms` -> `> 120 ms` -> `> 80 ms`; draws `43` `gt80__gt555` + `5` remaining `gt80` slow bass (`178_555`/`le178`) strictly from `master_catalog.json`. Supports `A1 Sl_L` `2trk` bass (`>= 3` needed post-`1:2` partition [`1 dev + 2 blind_v6`] for strict `relax < 4`, else `relax == 4` `1/2` hybrid). Raised MIDI phrase octave floor (`>= MIDI 29`) on new slow bass (`atk > 40 ms`) to minimize `s_lo` loss across `s in [-4..+4]`. |
| `keys_comp` / `pluck_riff` (`le80`) | `374` `le80` post-reroute (`419` raw) / `52` | **`60` cap (`58` realized)** | Crisp `atk <= 40 ms` prioritized; `30` `le80__le178` (`28` available in dry-run) + `15` `le80__178_555` (`52` avail) + `15` `le80__gt555` (`294` avail) (plus `30` `keys_comp` routed into `gt80__gt555__nonbass`). |
| New CC0 `.sfz` | `0` | **`0`** | `0` unrendered clean melodic `.sfz` files remain (`9/13` already rendered in `G05` `expansion_bank/` remain eligible via `10`-split union). |
| **Total Primary Raw Rendered** | — | **`<= 480` (`478` dry-run realized)** | Hard cap **`480`** raw VST3 patches (`478` selected on verified `--dry-run-select`: `372 + 43 + 5 + 28 + 15 + 15`, anonymized engine spread `[416, 46, 16]`; `<= 960` `8.0 s` `PCM_24` FLACs + `<= 480` `.mid`). |

- **Primary source vs reserve:** All `478` primary renders (`<= 480` cap) draw deterministically from `master_catalog.json` (`pool_kept = 2,516`; `396` `gt80__gt555` non-bass, `43` `gt80__gt555` bass + remaining `gt80` slow bass, `374` post-reroute `le80` `keys_comp`/`pluck_riff` [`28 + 52 + 294`; `419` raw pre-reroute] plus `30` `gt80__gt555` `keys_comp`). The `221` clean MIDI-less `general_separator_bank` rows serve as a documented reserve (requiring an explicit top-up amendment/flag only if `master_catalog.json` supply falls short).
- **Single bounded top-up cap (`<= 80` append-only):** If post-render `measure_stem_quality` leaves total `Sl_L` `ok_all_s < 46` (required for `matrix_tier = 0` [`42` strict-majority tracks: `14 dev + 28 blind_v6`]; `40–45` triggers `matrix_tier = 1`, `G06_CONTRACT.md:L263`) or `keys_comp + pluck_riff` below packing needs, **one** bounded append-only top-up pass of up to **`<= 80` raw patches** (from remaining clean `gt80__gt555` / `40_80__gt555` catalog entries, without replacing any prior rendered file) is permitted strictly prior to running `build_g06_tier_b.py --dry-run-plan`.
- **Varispeed shrinkage note:** `atk_eff = atk / r_speed`, `rel_eff = rel / r_speed`. At `s = +4` (`r_speed = 1.2599`), staying `Sl_L` requires native `atk > 50.4 ms` and `rel > 315.0 ms`.
- **Slow-attack phrase protection:** Never assign `pluck_riff` or `high_chime` to probe-slow (`atk_m > 0.04 s`) non-bass patches; route deterministically to `pad_chords`, `melodic_lead`, `keys_comp`, or `brass_stabs`. Derive two distinct phrase seeds (`::A` and `::B`).

---

## 3. Isolation, Disjointness & Rendering Protocol

1. **Strict `10`-Split `4`-Key Disjointness (`exclude_hashes_g06.json`):** Custodian generates `exclude_hashes_g06.json` (SHA-256 digests only — zero plaintext strings) covering `G01–G05` (`10` splits) plus skips all `G05` `expansion_bank` rendered/rejected patch IDs when selecting new `G06` catalog renders. Note: `G05` `expansion_bank/` itself remains **100% read-only** (never overwritten); `build_g06_tier_b.py` reads `general_separator_bank/` + unused `G05` `expansion_bank/` + new `G06` `expansion_bank_v2/` together.
2. **Hermetic Output Location:** Written strictly inside the fresh private `G06/expansion_bank_v2/` directory (`clips/*__A.flac`, `clips/*__B.flac`, `midis/*.mid`, `expansion_manifest.json`, `expansion_seal_receipt.json`). Added to `FORBIDDEN_MAIN` of every `G06` evaluator.
3. **Public Summary:** Anonymized aggregate counts only — `build_g06_expansion.py` stages `expansion_bank_v2/g06_expansion_summary_staged.json` for zero-leak scan before promotion to `benchmarks/G06/g06_expansion_summary_public.json` (zero patch names, zero engine-to-ID pairs, zero seeds; render-stage rejections by `(role, anon_engine)`). Post-render screening metrics (`sounding_class`, `n_rel_obs == 0` raw/qualified, and `min_hit < 0.90` / `comb_snr < 8 dB` rejections by `(role, anon_engine)`) are emitted by `build_g06_tier_b.py` (`--dry-run-plan` / `manifest.json` / `physics_verify_receipt.json`). Keep raw `blind_v6` `physics_verify_receipt.json` strictly inside the private `blind_v6` directory.
4. **Isolated Renderer & Format:** Temporary read-only `stem-desk-host.exe` on `http://127.0.0.1:8787` (with transient `coordination/board.json` reservation restored to exact bytes on exit). `44,100 Hz` stereo, `18.0 s` rendered, `phrase_a` `[0.0, 8.0) s` & `phrase_b` `[9.0, 17.0) s` written as **`PCM_24` FLAC** (`-3 dBFS = 0.708 / pk`) with exact float `raw_peak_a`, `raw_peak_b`, `raw_rms_db_a`, `raw_rms_db_b`, `pre_b_rms_db`, `filter_stages = 2` (`25.0 / 19500.0 Hz`), and pre-normalization raw sanity checks (`NaN/Inf`, `len >= 17.0 s`, `>= 3` consecutive clip, `-60 / -46 dBFS` silence).
5. **Disk & Runtime Budget:**
   - `expansion_bank_v2/` (incl. top-up): **`<= 0.95 GB`** hard cap (`~0.55–0.85 GB` expected).
   - Combined `G06` (`expansion_bank_v2` + `Tier A` `77+77+72` `~0.48 GB` + `Tier B` `18+36` `~0.32 GB`): **`<= 1.95 GB`** hard cap (`~1.55–1.75 GB` expected).
   - Hard `C:` free floor: **`>= 10.0 GB`**.
   - Estimated render wall-time: `~30–45 min` (checkpointed per batch: `8` / `4` / `4`).

---

## 4. Pinned Read-Only Reference SHAs (Asserted Unchanged Pre/Post)

- `master_catalog.json` (`37,887,535 B`): `e4b962ee2381edf25649a765dac94082a66cea84220cf3696a0ad4e6f6a8a5eb`
- `bank_manifest.json` (`993,253 B`): `5914f562483c5e64caac9f7d81ffd1e8c3813cff85d36ce44ddb62aef68e4cf5`
- `build_synth_bank.py` (`50,264 B`): `80b8396fe9aad2ee8d801bb93b5331adf6a40e7b881308c6331c6b7f984130a9`
- `sfz_melodic_engine.py` (`17,652 B`): `5118ae8cb2b7bc3c8485996bf4b3980bf9fe1189159c13c71e82de5fe7aedf71`
- `vst_host.py` (`90,967 B`): `4d4d44f23f61da1b1be5333e9a7370be5d5a2141488c5653c815456bae9fd87c`
- `stem-desk-host.exe` (`2,177,024 B`): `97924330a8fd9f860db99ee385c2106fde6de0bafdce49d45c438ffb5be29139`
- `audit_g02_dev_patch_octaves.py` (`24,510 B`): `e4ffc12b0767977496ae4e0f0081a83ea3b07376e15ec9288feb022429d3215d`
- `benchmarks/G05/build_g05_expansion.py` (`63,415 B`): `c2585cf04f5598218d43c8e43fe84f58fd934b1fb81b09afeadc99861e7c64b1`
