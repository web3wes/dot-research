# `G05` Pre-Benchmark Strictly-Disjoint Pool Expansion Plan (`v1.1`)

> **STATUS:** `v1.1 — ALL 5/5 SPECIALIST BLOCKERS & NITS (#571–#575) FOLDED; PENDING CUSTODIAN QUICK RE-CHECK & ENTRY 073 CERTIFICATION (NO EXPANSION RENDER OR blind_v5 BUILD UNTIL RATIFIED!)`
> - **Date:** `2026-12-18 UTC`
> - **Changelog `v1.0 -> v1.1`:** Folded `[C-B1..C-B4]`, `[C-N1..C-N4]` (`#571`), `[M-N7]` (`#572`), `[Mu-B4]`, `[Mu-N3]` (`#573`), `[A-B1..A-B3]`, `[A-N1..A-N2]` (`#574`), and `[P-B1..P-B3]`, `[P-N1..P-N3]` (`#575`):
>   - Fixed `vst_host.py` SHA-256 2-char transposition (`9a3670 -> 9a7370`) and added `bank_manifest.json` byte size (`993,253 B`).
>   - Corrected normalized `master_catalog.json` counts (`3,935` novel allowed-5; `3,120` `G02`-clean = `1,990 surge + 845 trilian + 285 keyscape + 0 dexed + 0 tal`; `3,099` after `21` articulation-hazard drops), dropped the `tags+name+id` first-draw (which wiped out `Keyscape` `0/285` via its generic `'chord'` tag), and pinned `Source 1` strictly to the `3` catalog engines (`surge`, `trilian`, `keyscape`).
>   - Excluded `7` broken/composite `VSCO2-CE` SFZs (`4` `*Stac.sfz` with simultaneous RR stacking + forced `[34%, 78%]` sustain loop, `Tuba-KS.sfz`, `VSCO2_Soul_Brass_Section.sfz`, `VSCO2_Soul_Strings_Ensemble.sfz`), leaving `13` clean sustained `max_stack=1` SFZs (`12–13` disjoint after `exclude_hashes_g05.json`), moved SFZ yield expectation to `(Sl, L)` (`rel > 250 ms`), and scoped the `+ 665 bank_manifest.json` filter strictly to `Source 1` while the `8`-split `G01–G04` union applies to **all** sources.
>   - Re-calibrated the `§3` `2 × 3` probe grid for the exact `sound_search.py` vs `measure_stem_quality` scale mismatch (`attack_s` `10%->90%` vs `t_on -> peak - 6 dB` [`3.16×` exp / `1.60×` lin]; `tail_s` `-40 dB` vs `-18 dB` RMS [`2.222×` exp]), using `chord=False` single-note medians and mapping `tail_censored == True` to `> 555 ms`.
>   - Fixed `_infer_role_from_patch` pre-normalization + `random.Random(pid_seed)`, dual `::A`/`::B` MIDI seeds, slow-attack phrase protection (no `pluck_riff`/`high_chime` on `attack_s > 0.04 s`), explicit SFZ role/range routing + `tuba`/`contrabass` mapping, and pre-normalization `y_full` sanity checks (`NaN/Inf`, consecutive clip, `len >= 17.0 s`, `-60 / -46 dBFS` reconciled, exact float `raw_peak_a/b`, full-precision `raw_rms_db_a/b`, `pre_b_rms_db`, `PCM_24` FLAC, `hpf/lpf/filter_stages` provenance).
> - **Authority:** Entry 072 (`DIRECTOR_LOG.md:L4594–4772`, `D-E072-4(b)`), Custodian Read-Only Unused Pool Inventory (`#569`) & `#571` self-correction, `WORKSPACE_ISOLATION.md`, `EVIDENCE_PRESERVATION.md`, `CUSTODIAN_PROTOCOL.md`.
> - **Purpose:** Provide a deterministic, auditable, strictly-disjoint (`0` overlap with `G01–G04`) expansion of the real multi-VST paired audio+MIDI pool inside `custodian_private/G05/expansion_bank/` so `G05 Tier B` (`12 dev + 24 blind_v5 = 36` mixes, `108` disjoint tracks, orthogonalized `attack × release × n_tracks`, `crisp_rel80 >= 4/24`) achieves `~2.5–3.4×` orthogonal-packing headroom without ever modifying `soul-midi-pipeline/models/general_separator_bank/bank_manifest.json` (`993,253 B`, `5914f562483c5e64caac9f7d81ffd1e8c3813cff85d36ce44ddb62aef68e4cf5`).
> - **Privacy / Zero-Leak Notice:** This plan contains strictly anonymized aggregate counts and public schema/renderer/CC0-SFZ references — zero blind-only filenames, zero retired blind-only patch names, zero private seeds, and zero secret hex suffixes (naming only the public repository folder template `custodian_private/G05/expansion_bank/`).

---

## 1. Verified Remaining Supply & Why Expansion Is Mandatory (`#569`)

After `G01–G04` consumed **`193`** of the `305` allowed-5, MIDI-backed, non-hazardous patches in `general_separator_bank/` (`133` `G01–G03` + `24` `G04 dev` + `36` `G04 blind_v4`; `4`-key exclusion union: `231` `patch_id`, `220` `engine::name`, `217` `midi_sha256`, `509` `audio_sha256`), **`112`** raw patches remain (`41` previously rejected in the `172` post-`G03` pool: `32` `multi_pitch_chord`, `9` stem-quality), leaving **`71` qualified disjoint patches** (`49` strict `ok_all_s` under written + sounding `[21, 108]` across `s ∈ [-4..+4]`; `6` `ok_s0_only` [all `high_chime`]; `16` out-of-range at `s = 0` [`8` `bass_groove` + `8` `high_chime`]).

### 1.1 Existing Qualified Breakdown (`71` All / `49` Strict `ok_all_s`)

- **By `role` (`all / ok_all_s`):** `high_chime` `25 / 11`, `pad_chords` `19 / 19`, `bass_groove` `13 / 5`, `keys_comp` `7 / 7`, `melodic_lead` `4 / 4`, `pluck_riff` `2 / 2`, `brass_stabs` `1 / 1`.
- **By `2 × 3` `attack × release` (`all / ok_all_s / bass / non-bass`; ms):**
  - `atk <= 40, rel <= 80`: `9 / 5 / 6 / 3`
  - `atk <= 40, rel (80, 250]`: `16 / 8 / 4 / 12`
  - `atk <= 40, rel > 250`: `42 / 33 / 1 / 41` *(note `34 / 42 = 81.0%` are `pad_chords` or `high_chime`)*
  - `atk > 40, rel <= 80`: `1 / 1 / 1 / 0`
  - `atk > 40, rel (80, 250]`: `2 / 1 / 1 / 1`
  - `atk > 40, rel > 250`: `1 / 1 / 0 / 1`
- **Stereo vs. dual-mono:** `44` true-stereo, `27` dual-mono, `0` mono (`0` cloud-only placeholders).
- **`sounding_class` (`all 71`):** `faithful_0: 28`, `transposed_m12: 16`, `transposed_p12: 15`, `octave_doubled_0_m12: 7`, `transposed_p24: 3`, `octave_doubled_0_p12: 2`.
- **Acute shortfalls against `G05` (`12 dev + 24 blind_v5 = 36` mixes / `108` tracks, `0` reuse):**
  - Total tracks: **`-37` (`vs 71`) / `-59` (`vs 49`)**.
  - `atk > 40 ms` (`>= 42` tracks = `6×2 + 6×2 + 6×3` strict-majority medians across `18/36` slow-attack mixes): **`4 / 3` available -> `-38 / -39`**.
  - `bass_groove` (`24` needed: `8 dev + 16 blind_v5`): **`13 / 5` available -> `-11 / -19`**.
  - `rel <= 80 ms` (`~12–18` needed for `crisp_rel80 >= 4/24` + `>= 2/12`): **`10 / 6` available (only `3` non-bass) -> `-2..-8 / -6..-12`**.
  - `rel <= 250 ms` (`>= 42` needed): **`28 / 15` available -> `-14 / -27`**.
  - `keys_comp / pluck_riff / melodic_lead / brass_stabs` combined (`~24–48` needed): **`14 / 14` available -> `-10..-34`**.

---

## 2. Candidate Sources Evaluated & Selection Decision

| Source | Verified Status (`#569` + `#571` normalized) | Decision for `G05` | Rationale |
|---|---|---|---|
| **1. `agent-sound-search/master_catalog.json` novel patches** (`e4b962ee...`, `37,887,535 B`, `4,518` total) | **`3,935` strictly novel** allowed-5 vs `bank ∪ G01–G04` (after normalizing `'surge xt' -> 'surge'`, catching `3` extra duplicates: `2,676 surge + 919 trilian + 335 keyscape + 4 tal + 1 dexed`); **`3,120`** `G02`-clean (`category+name+id`: **`1,990 surge + 845 trilian + 285 keyscape + 0 dexed + 0 tal`** — all `5` novel `tal`/`dexed` entries are flagged `arp`); **`3,099`** after `21` articulation-hazard drops (`1,979 surge + 841 trilian + 279 keyscape`); **`3,099/3,099`** carry `chord=False` `attack_s` & `tail_s` probes (`0` missing; `846` all-censored tails in `3,120`); `Kontakt 8` (`1`) excluded. | **PRIMARY (`387` raw rendered; `388` if only `12` SFZs remain)** | Massive orthogonal headroom across the **`3` catalog engines (`surge`, `trilian`, `keyscape`)**, all rendered uniformly via `stem-desk-host.exe` on `127.0.0.1:8787` with calibrated pre-render probes. `dexed` & `tal` remain represented via the `71` existing bank patches (and optional `222` MIDI-less bank reserve). **Do NOT apply `tags+name+id` filtering** (`285/285` novel `Keyscape` patches carry the generic tag `'chord'`, which would wipe out `Keyscape` `0/285`). |
| **2. `soul-midi-pipeline/soundfonts/` melodic CC0 `VSCO2-CE` SFZs** | `20` total in `bank_manifest.json` (`15` brass, `5` strings). Exclude **`7`** broken/composite SFZs (see `§2.1`), leaving **`13` clean sustained `max_stack=1` SFZs** (`9` brass + `4` strings, `8.8–15.5 s` stereo WAVs, `0` shared WAVs, `0` cloud-only). `1` of the `20` bank SFZs overlaps `exclude_hashes_g04.json` -> **`12` or `13` strictly disjoint** clean SFZs. | **SECONDARY (`13` raw; `12` if the `1` `G01–G04` overlap is inside the kept `13`)** | Adds genuine acoustic/orchestral brass & string sustained timbres (`rel > 250 ms`) independent of the `5` synth/key VST3 engines. Directly tests `M4_03`-like timbres. Note `build_g05_tier_b.py` must define `G05_ALLOWED_ENGINES = g02_tb.ALLOWED_ENGINES \| {"sfz"}` and use word-boundary `\bmpe\b` on `engine == "sfz"` inside `is_hazardous_g05` (otherwise `G02`'s substring `"mpe"` false-positives on `"truMPEt"`, dropping `4` clean trumpets!). |
| **3. `313` MIDI-less `general_separator_bank` patches** | **`236` clean strictly disjoint** from `G01–G04 ∪ a305` (**`222` allowed-5 + `14` `sfz`**; pre-overlap was `233 + 15 = 248`). | **RESERVE (`<= 80` shared top-up cap only if needed)** | Cannot reuse existing FLACs directly (`build_synth_bank.py:L799/849/904` order-dependent seed). Cleanly re-renderable from known persisted MIDI into `expansion_bank/` only if any quadrant falls short after Sources `1 + 2`. |
| **4. `Slakh2100`** | **ABSENT** on local disk and in `DRIVE_MANIFEST.json`. | **DEFERRED (`G06+`)** | Zero local download needed when `3,099` local VST3 patches + `12–13` SFZs already provide `~10×` surplus. |
| **5. `bank/unison_patches`, `genre_corpus`, `vocal_clips`, `AB-Lab/bank`, `gt_benchmark`, external unprobed `.noisemakerpreset`/Dexed** | `0` novel clean MIDI-paired timbres (or real audio / `G01` overlap / unprobed). | **EXCLUDED** | Violates `0`-overlap disjointness, lacks exact note-level MIDI GT, or lacks pre-render probes. |

### 2.1 Explicit `VSCO2-CE` SFZ Allowlist (`13`) & Blocklist (`7`) (`[A-B1]`, `[P-B1]`, `[P-B2]`)

Because `sfz_melodic_engine.py` (`5118ae8c...`, read-only) ignores `sw_lokey/sw_hikey/sw_last`, `seq_length/seq_position`, `lorand/hirand`, and `loop_mode`, and forces a `[34%, 78%]` crossfade sustain loop whenever `note_dur_s + eff_rel >= n_wav`:
- **Excluded (`7`):**
  1. `FHornStac.sfz`, `TromboneStac.sfz`, `TubaStac.sfz`, `TrumpetStac.sfz` (`ampeg_release = 2–3 s` over `~1.0–1.3 s` WAVs -> forced `2–3 s` buzzing sustain loops + simultaneous `max_stack = 2..4` round-robin comb-filtering).
  2. `Tuba-KS.sfz` (duplicate `default_path` drops `64/87` staccato WAVs; remaining `23/23` duplicate `TubaSus.sfz`; keyswitches ignored -> stacks all groups).
  3. `VSCO2_Soul_Brass_Section.sfz` (`80/80` WAVs shared with `FHornSus/TromboneSus/TrumpetSus`) and `VSCO2_Soul_Strings_Ensemble.sfz` (`63/63` WAVs shared with `CelloEnsSusVib/SViolinVib/ViolaEnsSusVib/ViolinEnsSusVib`) — prevents raw studio-WAV sample leakage across `dev`/`blind_v5`.
- **Kept (`13` clean sustained `max_stack = 1`, `0` shared WAVs, all verified on disk):**
  - *Brass (`9`):* `FHornMute.sfz`, `FHornSus.sfz`, `TromboneSus.sfz`, `TromboneVib.sfz`, `TrumpetHarmonMuteSus.sfz`, `TrumpetStraightMuteSus.sfz`, `TrumpetSus.sfz`, `TrumpetSusVib.sfz`, `TubaSus.sfz`.
  - *Strings (`4`):* `CelloEnsSusVib.sfz`, `SViolinVib.sfz`, `ViolaEnsSusVib.sfz`, `ViolinEnsSusVib.sfz`.
  - *(All `13` carry `ampeg_release ∈ [0.5, 1.0] s`; `sfz_melodic_engine.py:L334`'s cosine release hits `-18 dB` at `0.7691 × rel = 385–769 ms`, so **`0/13`** are expected in `rel <= 250 ms` — all `12–13` target `(Sl, L)`.)*

---

## 3. Calibrated Target Expansion Render Budget (`400` Raw New Patches -> `~240–300` Qualified)

### 3.1 Probe-to-Quality Scale Calibration (`[A-B2]`, `[P-N1]`)
`master_catalog.json` single-note probes (`sound_search.py:L196–219`) and `build_g02_tier_b.measure_stem_quality` (`L178, L225–262`) use **different physical definitions**:
- **Attack:** `sound_search.py` measures `1 ms` stereo-power `10% -> 90%` (`t90 - t10`, `2.197 τ` exp / `0.80` lin) vs `measure_stem_quality` `5 ms` mono-sum `t_on -> peak - 6 dB` (`0.696 τ` exp / `0.501` lin) — **`3.16×` shorter (exp) / `1.60×` shorter (lin)**. Threshold **`attack_s = 80 ms`** separates slow (`> 80 ms`, prioritizing `> 120 ms` first inside `bass` and `(Sl, L)`!) from crisp (`<= 80 ms`, prioritizing `<= 40 ms` first!).
- **Release:** `sound_search.py` measures `-40 dB` power (`4.605 τ`) vs `measure_stem_quality` `-18 dB` RMS (`2.072 τ`) — **`40 / 18 = 2.222×` shorter (exp)**. Thus `rel = 80 ms` maps to **`tail_s ≈ 177.8 ms` (`178 ms`)** and `rel = 250 ms` maps to **`tail_s ≈ 555.6 ms` (`555 ms`)**.
- **Exact probe aggregation:** Aggregate strictly over **`chord == False`** probes (`Keyscape`/`Trilian` include `chord == True` probes). `atk_m = median(attack_s)`. Exclude probes with `tail_censored == True` when computing `tail_m = median(tail_s)`; if **all** single-note probes have `tail_censored == True`, classify directly into **`tail_s > 555 ms`** (`censored`). Every rendered patch is independently re-measured post-render with `measure_stem_quality` + `classify_track_g03` (`audit_g02_dev_patch_octaves.py` `e4ffc12b...`) before entering the qualified pool.

### 3.2 Articulation Filter & Exact `2 × 3` Budget (`3,099` Clean Catalog Pool)
Apply `build_g02_tier_b.is_hazardous` (`category+name+id`) **plus** `EXTRA_ARTIC = ("tremolo", "trill", "pizz", "fall", "doit", "reverse", "riser", "sfx")` over `id + name + category + tags` (`21` drops from `3,120` -> **`3,099`**: `1,979 surge + 841 trilian + 279 keyscape`). Classify `is_bass` using `build_synth_bank._infer_role_from_patch(entry_norm, random.Random(pid_seed)) == "bass_groove"` *after* engine normalization. Within each `(cell, is_bass)` stratum, draw via **engine round-robin** (`keyscape`, `surge`, `trilian` — preventing `Keyscape` starvation!) ordered deterministically by `(priority_tier, sha256(f"G05_EXP_SEL::20260500::{engine}::{name}"))` (pinning selection seed `20260500` in `expansion_seal_receipt.json`):

| Calibrated Probe Cell (`attack_s` / `tail_s`, ms) | `3,099` Supply (`bass / non-bass`) [`S/T/K`] | New VST3 Target (`bass / non-bass`) | New SFZ Target | Priority Tier & Purpose |
|---|---:|---:|---:|---|
| `atk > 80, tail <= 178` | `118` (`93 / 25`) [`62/56/0`] | **`60`** (`35 / 25` — *all `25` non-bass*) | `—` | `atk > 120` first; `(Sl, S)` & slow-crisp-tail |
| `atk > 80, tail (178, 555]` | `67` (`29 / 38`) [`46/17/4`] | **`65`** (`27 / 38` — *all `38` non-bass*) | `—` | `atk > 120` first; `(Sl, S)` core (`125` total `(Sl, S)` raw!) |
| `atk > 80, tail > 555` | `611` (`97 / 514`) [`514/73/24`] | **`90`** (`30 / 60`) | **`13`** *(`12` if `1` overlaps `G01–G04`)* | `atk > 120` first + `keyscape` balance; `(Sl, L)` Mode A |
| `atk <= 80, tail <= 178` | `845` (`602 / 243`) [`409/431/5`] | **`92`** (`36 / 56`) | `—` | `atk <= 40` first; guarantees `crisp_rel80 >= 4/24` & `>= 2/12` |
| `atk <= 80, tail (178, 555]` | `346` (`174 / 172`) [`190/91/65`] | **`50`** (`20 / 30`) | `—` | `atk <= 40` first + `keyscape` balance; `(C, S)` |
| `atk <= 80, tail > 555` | `1,112` (`260 / 852`) [`758/173/181`] | **`30`** (`10 / 20`) | `—` | `keys/pluck/lead/brass` & `keyscape` first (existing `42` are `81.0%` pad/chime); `(C, L)` |
| **Total Raw Rendered** | **`3,099`** (`1,255 / 1,844`) | **`387` VST3** (`158` bass / `229` non-bass) | **`13` SFZ** | **`400` total raw** (`800` `8.0 s` FLACs + `400` `.mid`) |

- **Exact `400`-patch SFZ-overlap rule:** If `@custodian`'s `exclude_hashes_g05.json` drops `1` of the `13` kept SFZs (leaving `12` SFZs), deterministically add **`+1` non-bass VST3 slot** to `(atk > 80, tail > 555)` -> `388` VST3 (`158` bass / `230` non-bass) + `12` SFZ = **`400` exact** (similarly if any `G01–G04` hash matches `master_catalog.json` outside `bank_manifest.json`, fill from the next candidate in the same cell).
- **Engine normalization (strict parity with `build_g02_tier_b.py`):** `Surge XT -> surge`, `Trilian -> trilian`, `Keyscape -> keyscape`, `TAL-NoiseMaker -> tal`, `Dexed -> dexed`, `VSCO2-CE -> sfz` (`Kontakt 8` excluded). Normalize **before** computing `engine::name` exclusion hashes **and** **before** calling `_infer_role_from_patch` (`build_synth_bank.py:L310` checks lowercase `"trilian"`!).
- **Single bounded top-up cap (`<= 80` append-only):** If post-render `measure_stem_quality` leaves any of the `4` `(atk, rel)` quadrants below `35` qualified `ok_all_s` patches (or `(atk > 40, rel <= 250)` below `24`), **one** bounded append-only top-up pass of up to **`<= 80` raw patches** (from remaining `3,099` catalog entries — incl. the `atk (40, 80], tail <= 555` strip [`42` non-bass] — or the `222` allowed-5 disjoint MIDI-less bank patches, without replacing any prior rendered file) is authorized strictly prior to running `build_g05_tier_b.py --dry-run-plan`. No iterative trial-and-error after sealing.
- **Role, MIDI-seed & slow-attack phrase rules (`[C-N1]`, `[Mu-B4]`, `[A-N2]`, `[P-N3]`):**
  1. Derive `pid_seed = int(sha256(f"G05_EXP_MIDI::{pid}")[:8], 16)` and pass `random.Random(pid_seed)` into `_infer_role_from_patch(entry_norm, rng)` (order-invariant!).
  2. Derive **two distinct** phrase seeds: `seed_a = int(sha256(f"G05_EXP_MIDI::{pid}::A")[:8], 16)` and `seed_b = int(sha256(f"G05_EXP_MIDI::{pid}::B")[:8], 16)` so `phrase_a` and `phrase_b` are never seeded identically.
  3. **Slow-attack phrase protection:** At `BPM = 112.0` (`BEAT_S = 0.5357 s`), `pluck_riff` 16th notes are only `40–87 ms` long. Never assign `pluck_riff` or `high_chime` to probe-slow (`atk_m > 0.04 s`) non-bass patches; route them deterministically (via `random.Random(pid_seed)`) to `pad_chords`, `melodic_lead`, `keys_comp`, or `brass_stabs`.
  4. **Explicit SFZ role & range routing:** Map `tuba` / `contrabass` / `double bass` -> `bass_groove` (since `_infer_role_from_patch` omits `"tuba"`); solo brass (`FHorn*`, `Trombone*`, `Trumpet*`) -> monophonic range-checked **`melodic_lead`** (NOT `brass_stabs`, which emits 4-note `p + 12` chords!); ensemble strings (`CelloEnsSusVib`, `ViolaEnsSusVib`, `ViolinEnsSusVib`) -> `pad_chords` (range-checked; clamp `CelloEnsSusVib >= MIDI 36` to avoid un-antialiased downward linear interpolation); solo `SViolinVib` -> `melodic_lead`.
  5. **Catalog adapter provenance:** `master_catalog.json` omits a `layer` key (uses `surge_fxp`, `trilian_db/trilian_patch/transpose_st`, `keyscape_db/keyscape_patch/transpose_st`); `build_g05_expansion.py` constructs the request payload via an explicit adapter and records `transpose_st` in `expansion_manifest.json` (plus `split = "train"` for `G02` loader compatibility).

---

## 4. Isolation, Disjointness & Rendering Protocol

1. **Strict `8`-Split, `4`-Key Disjointness (`exclude_hashes_g05.json`):**
   - `@custodian` generates `exclude_hashes_g05.json` (SHA-256 digests only — zero plaintext blind strings) covering the union of all `8` prior splits: `G01 dev`, `G01 blind`, `G02 dev`, `G02 blind_v2`, `G03 dev`, `G03 blind_v3`, `G04 dev`, `G04 blind_v4` (`231` `patch_id`, `220` `engine::name`, `217` `midi_sha256`, `509` `audio_sha256`). **This `8`-split `4`-key union applies to ALL sources (`Source 1`, `Source 2`, and `Source 3` reserve).**
   - The additional **`+ 665 bank_manifest.json` `engine::name` & `patch_id` filter applies strictly to `Source 1` (`master_catalog.json`)** — NOT to `Source 2` (`SFZ`) or `Source 3` (`222` MIDI-less bank reserve), since those rows intentionally originate from `bank_manifest.json` (as MIDI-less rows).
   - **Zero retired blind reads for modeling:** `G04 blind_v4`'s `36` patches are hashed strictly by `@custodian` from existing manifest/seal exclusion records without exposing retired audio/labels to any modeling worker.
2. **Hermetic Storage & Immutability:**
   - All newly rendered expansion audio+MIDI (`clips/*__A.flac`, `clips/*__B.flac`, `midis/*.mid`, `expansion_manifest.json`, `expansion_seal_receipt.json`) are written **strictly inside `custodian_private/G05/expansion_bank/`** by `@custodian` — keeping `blind_v5` candidate patches sealed from the moment of rendering.
   - `soul-midi-pipeline/models/general_separator_bank/bank_manifest.json` (`993,253 B`, `5914f562...`) is **strictly read-only** (asserted unchanged pre/post).
   - `custodian_private/G05/expansion_bank/` (alongside all `4` retired blind splits) MUST be added to `FORBIDDEN_MAIN` and `FORBIDDEN_WORKER_PHASE_A` in every `G05` evaluator — only `build_g05_tier_b.py` reads it.
   - Public summary emitted to `benchmarks/G05/g05_expansion_summary_public.json` contains **strictly anonymized aggregate counts** (counts by `(atk, rel, role, ok_all_s, stereo/dual-mono, sounding_class)`, rejections by `(role, engine)` incl. `min_hit < 0.90` and `n_rel_obs == 0`, `expansion_manifest.json` SHA-256, `0` patch names, `0` engine names paired to IDs, `0` seeds).
3. **Dedicated Isolated Renderer & Port (`WORKSPACE_ISOLATION.md`):**
   - **Primary `387–388` VST3 (`surge`, `trilian`, `keyscape`):** rendered via a dedicated temporary instance of read-only `stem-desk-host/target/release/stem-desk-host.exe` (`2,177,024 B`, `97924330...`) launched with `--serve --host 127.0.0.1 --port 8787` (strictly disjoint from Session A `8765–8770`, Session B `8775–8778`, and telemetry UI `8791`). Log `hpf_hz`, `lpf_hz`, and `filter_stages` (`25.0 / 19500.0`, `filter_stages=2` matching `build_synth_bank.py:L912–919` for parity with existing `71` bank clips, or `filter_stages=1` documented verbatim) plus `soxr` resample flag in `expansion_manifest.json`.
   - **Reserve-only `tal`, `dexed` (only if pulled during the `<= 80` top-up):** rendered via `agent-sound-search/vst_host.py` (`4d4d44f2...`) + `pedalboard` (`reset=True`, `44,100 Hz`, `2 ch`, `buffer_size=512`, `0.15 s` preroll, `18.3 s` rendered -> `18.0 s` trimmed).
   - **Secondary `12–13` `VSCO2-CE` SFZ:** rendered via `agent-sound-search/sfz_melodic_engine.py` (`5118ae8c...`, `44,100 Hz`, `2 ch`, `18.0 s` exact). *(Documented SFZ engine semantics: ignores `CC74`, evaluates `pitchwheel` only at `start_s + 0.02`, trims leading silence `> 5e-4` [`-66 dB`].)*
   - Before starting the Rust host, check `coordination/board.json` (`active == {}`) and post a temporary `r71_g05_expansion` reservation on port `8787`; terminate `stem-desk-host.exe` and clear the reservation immediately upon completion.
   - **Incremental checkpointing & provenance (`EVIDENCE_PRESERVATION.md`):** Checkpoint `expansion_manifest.json` per batch (`batch_size = 8` `surge`, `4` `trilian`/`keyscape`). Write `phrase_a` (`[0.0, 8.0) s`) and `phrase_b` (`[9.0, 17.0) s`) as **`PCM_24` FLAC** (`-3 dBFS` = `0.708 / pk`, preserving faint tails far better than `PCM_16`; `soundfile.read(..., dtype="float32")` decodes identically). Record **full-precision float `raw_peak_a`, `raw_peak_b`, `raw_rms_db_a`, `raw_rms_db_b`, `pre_b_rms_db` (`[8.8, 9.0) s` tail bleed probe), `subtype="PCM_24"`, and `norm_target_peak=0.708`** in `expansion_manifest.json` so exact unnormalized `float32` levels and relative `A/B` gain are reversible.
   - **Pre-normalization raw sanity checks (`[Mu-B4.4]`, `[A-B3]`, `[P-B3]`):** Execute ALL checks on **raw, pre-normalized `y_full` BEFORE calling any normalization or FLAC writer** (do **not** let `build_synth_bank._save_normalized_flac:L692`'s `np.nan_to_num` mask NaN/Inf!):
     1. Reject any `NaN` or `Inf` sample.
     2. Reject `len(y_full) < int(17.0 * 44100)` (`17.0 s` exact — NOT `16.8 s`, preventing zero-padding truncation of `phrase_b` `[9.0, 17.0) s`!).
     3. Reject consecutive clipping (`|y| >= 0.9999` for `>= 3` consecutive samples on either channel).
     4. Reject silence on `y_full` (`raw_rms_db < -60.0 dBFS`) **and** per-phrase silence (`raw_rms_db_a < -46.0 dBFS` or `raw_rms_db_b < -46.0 dBFS`, matching `build_synth_bank.py:L695` — logged explicitly as `reject_reason = "silent_full"` vs `"silent_phrase"`).
     5. Run `build_g05_expansion.py --selftest` (synthetic SFZ/pedalboard-free mock verifying hash-exclusion, engine normalization before role inference, dual `::A/::B` MIDI seeds, slow-attack phrase rerouting, NaN/clip/length/silence guards, and `raw_peak` round-trip inverse) before live rendering.
4. **Disk & Runtime Budget:**
   - Expansion raw audio+MIDI (`400` patches = `800` `8.0 s` `PCM_24` FLACs + `400` `.mid`): **`~0.48–0.65 GB`** (hard cap **`<= 0.95 GB`** incl. any `<= 80`-patch top-up).
   - Combined with `G05 Tier A` (`65 dev + 65 blind_v5` `~0.29 GB` + `72`-excerpt `dev` reverb sweep `~0.14 GB`) + `G05 Tier B` (`36` mixes, `~0.21 GB`) = **`~1.1–1.3 GB`** total (`< 1.8%` of `76.3 GB` headroom above the `10.0 GB` hard floor at live `C:` free `86.277 GB` dec / `80.352 GiB` bin, `2026-12-18T05:12Z` post-Tier-3 Drive completion).
   - Estimated one-time render wall time: **`~25–40 min`** (checkpointed per batch).
5. **Pinned Read-Only Reference SHAs (Asserted Unchanged Pre/Post):**
   - `master_catalog.json` (`37,887,535 B`): `e4b962ee2381edf25649a765dac94082a66cea84220cf3696a0ad4e6f6a8a5eb`
   - `bank_manifest.json` (`993,253 B`): `5914f562483c5e64caac9f7d81ffd1e8c3813cff85d36ce44ddb62aef68e4cf5`
   - `build_synth_bank.py` (`50,264 B`): `80b8396fe9aad2ee8d801bb93b5331adf6a40e7b881308c6331c6b7f984130a9`
   - `sfz_melodic_engine.py` (`17,652 B`): `5118ae8cb2b7bc3c8485996bf4b3980bf9fe1189159c13c71e82de5fe7aedf71`
   - `vst_host.py` (`90,967 B`): `4d4d44f23f61da1b1be5333e9a7370be5d5a2141488c5653c815456bae9fd87c`
   - `stem-desk-host.exe` (`2,177,024 B`): `97924330a8fd9f860db99ee385c2106fde6de0bafdce49d45c438ffb5be29139`
   - `audit_g02_dev_patch_octaves.py` (`24,510 B`): `e4ffc12b0767977496ae4e0f0081a83ea3b07376e15ec9288feb022429d3215d`
