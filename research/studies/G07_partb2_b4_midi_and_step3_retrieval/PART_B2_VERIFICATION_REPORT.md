# Part B-2 Factorial Verification Report (`Director Entry 135`, `CONDITIONAL GO`)

- **Study Directory:** `R71-Branch-G/branch/studies/G07_partb2_b4_midi_and_step3_retrieval/`
- **Authorization:** Director Entry 135 (`DIRECTOR_LOG.md:L11220-L11300`, `D-E135-1..D-E135-7`, `D-PB2-P1..P3`)
- **Primary Verification Receipt:** `partb2_verification_results.json` (`schema = part_b2_factorial_verification_v1.0`, `nonfinite_values = 0`, all contract logs, simulation logs, and canonical `Arm 0/1/2/3` JSONs parsed directly from disk with zero hardcoded summary literals)
- **Production Integration Scope:** Strictly additive, 1-factor atomic commits inside `agent-sound-search/` ONLY (`git HEAD == origin/main == 0b4e4004b53b9c4a3f414c8a3e6a1fd71f425256`, `dirty = 0`, `10` files changed vs. `Arm 0` `298b3556...`, net cumulative diff `+4,224 / -242` across `3` factorial arm commits + `1` post-audit hotfix commit) evaluated strictly on `not_fair_real` & `ordinary_toro` ONLY (scaling freeze to `5-10` Loop 1 commercial masters strictly respected).
- **Custody & Immutability Status:** All `18/18` frozen `R71-Branch-G` cryptographic anchors (`15/15` prior + `3/3` `Part B-1`) verified `PRE == POST = True`; unmodified `offline_guard_v126(allow_subprocess=False)` enforced inside the process-isolated neural worker subprocess with fail-closed `RuntimeError` handshake; `0` training/checkpoint edits in `R71-Branch-G`; `0` edits to `AB-Lab`, `immutable_export`, retired blinds `G01..G07`, `soul-midi-pipeline/`, `stem-desk-host/`, or any prior frozen `R71-Branch-G` study; `0` canonical bypass flags (`--allow-failing-stems`, `--no-refine`, `--skip-*`, `--no-auto-split`) used anywhere; `0` `__pycache__` directories under `R71-Branch-G/branch/studies/` & sibling branch trees; `coordination/board.json` verbatim `a05f88a21c9b7a3139a215a16d213e6ceb234b707e1f44425fa9fb869455312f` (`active = {}`).

---

## 0. Factorial Design, Complete Artifact Manifest & Frozen Anchor Receipts

### 0.1 Unconfounded 1-Factor Arm Structure (`D-E135-2`)
1. **`Arm 0` (`Part B-1` Immutable Control, `agent-sound-search 298b3556384fd509851d0681e71bbe3ca8e88c82`):** Certified `Part B-1` (`hybrid_b4_step3_bridge.py`, `hybrid_b4_step3_worker.py`, `arm_c1_3` guard-only overdrive suppression, `K >= 2` bus-comp sidecar); legacy BasicPitch melodic MIDI driving played DAW tracks.
2. **`Arm 1` (`Part B-2A-1` — Isolated `B4` Melodic MIDI Cutover, `agent-sound-search 15b3713607aa56994e60502aee8186a44b7ad14e`):** Cuts over played melodic DAW MIDI tracks (`MIDI 21..108`) from legacy BasicPitch to byte-frozen `B4` (`H1_V74_MERGED`, `eb40b75e...`) + `Step 3` `vel_rel_preds` gated by `decide_velocity_abstention`, with canonical `16384`-pt Layer-4 `< MIDI 29` bass delegation preserved, universal `A4` varispeed centering (`varispeed_center_audio_to_a440`) & non-440 `H1/CQT` observer, pure-acoustic ghost pruner, `--sim-bounce-vst` `sfz_layers` `1:1` parity fix, and all `7/7` Entry 135 Phase 2 hardening lock-ins (`D-E135-3`), while holding dry patches and non-melodic stems `100%` identical to `Arm 0`.
3. **`Arm 2` (`Part B-2A-2` — Read-Only `Step 3 e_timbre_dry_64` Dry-Patch Retrieval, `agent-sound-search 638174a18ad4c4a1d752ef5032e5c86c87a3620b`):** Strictly atop fixed `Arm 1` `B4` MIDI, adds `hybrid_step3_patch_retriever.py` running read-only byte-frozen `H1_V8_STEP3_FACTORIZED` (`ab4881f1...`) `e_timbre_dry_64` over `<= 6.0 s` exact single-pass parity windows with section-span grouping (preserving `sfz_layers`), explicit catalog-distance abstention (`abstain_out_of_catalog` / `keep_incumbent_within_margin` / `rollback_acoustic_guard` / `adopted_step3_patch`), and dry-acoustic non-regression guarding (`DryH1` + 24-band Bark L1 + `arm_c1_3 drive_guard_status` + unwrapped tuning; honest disclosure: the scalar `abs_dodd_db` check was dead-keyed `0/81` in archived `Arm 2`/`Arm 3` renders via `delta_odd_db` vs. `delta_tilt_odd_db` and was fixed post-audit in commit `0b4e4004...` with zero outcome flip), holding non-melodic stems identical to `Arm 1`.
4. **`Arm 3` (`Part B-2B` — Separately Attributed Non-Melodic Hygiene, `agent-sound-search b5d88a789a5ef91d7079e1897d428af87f5eed47`):** Strictly atop `Arm 2`, adds `3` general non-melodic fixes: (a) `mix_audit.py` `Cat 12` vocal-sync peak-reliability (`>= 12` peaks matching consensus tuning) + unwrapped-sign agreement guard; (b) `songs/recipes/ordinary_toro.json` manifest-complete `"audio_passthrough"` entry for omitted `07_other_aux_percussion`; and (c) `audio_midi_pro.py` + `render_handoff.py` quiet-section `03_toms` recall (`allow_quiet_sections=True`, `-48.0 dB` absolute floor, `vel_gamma=0.80, vel_floor=20.0`), non-mutating `work_dir/retranscribed_drums/` storage, and drum `--sim-bounce-vst --retranscribe-drums` simulation support.

### 0.2 Verification Packet Manifest (`R71-Branch-G/branch/studies/G07_partb2_b4_midi_and_step3_retrieval/`)

| Artifact | Bytes | Lines | SHA-256 | Role |
|---|---:|---:|---|---|
| `collect_partb2_verification.py` | `52,909` | `1,061` | `7721e06447772214e708947e49bc2800e7ad02d591db75c80337d83efb88d62a` | Read-only collector (`18/18` frozen pins, `board.json`, `0` `__pycache__`, `Arm 0/1/2/3` + hotfix git manifest, direct `4`-contract-log & `38`-sim-log parser, canonical `Arm 0..3` JSON/PNG/Split-Ear aggregator, `NF == 0`, `cr = 0`, `tlf = True`, `at = 0`) |
| `partb2_verification_results.json` | `599,109` | `15,494` | `653bd8c95938625a66728742aeeaa70a9c4ffcaaa2ddd72168f9f963f621bd68` | Complete machine-readable primary evidence (`schema = part_b2_factorial_verification_v1.0`, `nonfinite_values = 0`, `cr = 0`, `tlf = True`, `at = 0`) |
| `PART_B2_VERIFICATION_REPORT.md` | *(self)* | *(self)* | *(computed post-write / pinned in commit)* | Primary scientific & factorial verification report (`E6`-compliant) |

### 0.3 Atomic Production Commit & File Manifest (`agent-sound-search/`, `HEAD == origin/main == 0b4e4004b53b9c4a3f414c8a3e6a1fd71f425256`, `dirty = 0`)

| Arm | Commit SHA | Diff Stat | Scope |
|---|---|---|---|
| `Arm 0` (`Part B-1`) | `298b3556384fd509851d0681e71bbe3ca8e88c82` | `6 files, +1,858 / -9` | Immutable `Part B-1` control (`Entry 134` / `Entry 135`) |
| `Arm 1` (`Part B-2A-1`) | `15b3713607aa56994e60502aee8186a44b7ad14e` | `7 files, +2,506 / -217` | `B4` melodic MIDI cutover, `7/7` Phase-2 lock-ins, universal `A4` varispeed/observer, pure-acoustic pruner |
| `Arm 2` (`Part B-2A-2`) | `638174a18ad4c4a1d752ef5032e5c86c87a3620b` | `3 files, +1,521 / -28` | Read-only `Step 3 e_timbre_dry_64` dry-patch retrieval, abstention & acoustic non-regression guard |
| `Arm 3` (`Part B-2B`) | `b5d88a789a5ef91d7079e1897d428af87f5eed47` | `5 files, +169 / -10` | `Cat 12` peak-reliability & sign guard, `ordinary_toro 07_other_aux_percussion` passthrough, quiet-section `03_toms` physics |
| `Post-Audit Hotfix` | `0b4e4004b53b9c4a3f414c8a3e6a1fd71f425256` | `2 files, +43 / -2` | Fix `delta_tilt_odd_db` key in `hybrid_step3_patch_retriever.py:L760-761` + real `_score_candidate_windows` `abs_dodd_db` check in `Contract 41` |

| File (`agent-sound-search/`) | Bytes | Lines | SHA-256 (at `HEAD = 0b4e4004...`) |
|---|---:|---:|---|
| `audio_diagnostics_pro.py` | `243,359` | `4,859` | `83cdb8a8c57906f8807e062ee0f1eb5266b7a10710a98a6afcdd50d48678066f` |
| `audio_midi_pro.py` | `516,403` | `9,915` | `d1a39f5c6662c3ee5ddb28ec81b17b682c48da2241a6d1e16a32c914078efa68` |
| `hybrid_b4_step3_bridge.py` | `82,591` | `1,782` | `4029ebc8adee948b3fbe397ba538ae61386a400257d28a43311998932afccc01` |
| `hybrid_b4_step3_worker.py` | `23,923` | `558` | `39918f5e698a30c1886fabb62b701b35c251e60b7a00d5a1b1ab4eaf4b435fba` |
| `hybrid_step3_patch_retriever.py` | `53,287` | `1,261` | `f0889a34d9ec53bbff468d261363b5abe81f02f965f7ca95751fe76503a37c0c` |
| `live_post_fx_workers.py` | `81,161` | `1,510` | `495926a6ce915819552fd9f752f4ec0f1f8deb5c933bacfd02aa01a5a75f1fed` |
| `mix_audit.py` | `122,694` | `2,308` | `813631f8ac6e628aacfc8b9f5508052d3b87a2e0a629f02445e0c45e49f37217` |
| `render_handoff.py` | `648,786` | `10,650` | `18bc2170d7297f68d217a87bd6a28d16fbee32969631450c2bd5d7d34a3715e6` |
| `songs/recipes/ordinary_toro.json` | `10,127` | `373` | `a90af696c82b2a0288c31cec206063597f3bd96f0142c5832f59b5d9955c9ba4` |
| `tests/test_pipeline_contracts.py` | `214,427` | `3,535` | `4c329b4e8f35e57797049e65573cca6b5cee68017abaf5ac284363fd375293e7` |

### 0.4 Frozen `R71-Branch-G` Integrity Pins (`18/18` Verified `PRE == POST = True`)

All `15/15` Entry-134/135 anchors plus the `3/3` Entry-135 byte-frozen `G07_partb1_canonical_integration/` pins matched `100%` on disk before and after every arm and during verification collection (`partb2_verification_results.json["custody_and_immutability"]["frozen_pins"]`):
- `core_h1_v8b_adj_best.pt`: `88ed40aee04b65706ef34787e5089c0af06f046407d8a852c95b8fcfbfcebdad` (`44,413,425 B`)
- `step3_v10_full_best.pt`: `8e5db1fbb7eed4d04390d27dd83a50841fc11d718d8c77a5dfa30a6d78387e51` (`6,719,575 B`)
- `step3_adj_best.pt`: `f3aa7ac1348dcc7d0aa2de16e8b1f6ccc7e1f1c16b0a8e1e3d686ee338ce3ac7` (`7,036,630 B`)
- `b4_h1_v7_model.py`: `41ab21a387f713b8d1b0e8af0efbb0378692ee8887dcc31054ecee480fba2c41` (`17,768 B`)
- `b4_h1_v74_decoder.py`: `a7dfc73d0fbdfa6356b0c090c105f37d99f2ece0a6c6d7fba142220bfd4c2cfa` (`10,407 B`)
- `b4_h1_v74_d256_best.pt`: `eb40b75efcb56b5a6c53607136915a3584009090ba766412e9ab1bb37147a141` (`41,520,611 B`)
- `h1_v8_step3_factorized.py`: `ab4881f1b0d0eaa4a3b3944fa04b55b508569c306b4f4e2147bad1d3c40d0dd7` (`28,176 B`)
- `stage34a_b4_step3_bridge.py`: `4bcc0e5f9b258b54428ca6ec0a44c517f86fa2d9d0477d409642bc288025a87d` (`41,790 B`)
- `stage34a_eval_stage3_4a_compat.py`: `012dc04feebc0a4df62defa5abaefb93755453fc761491a0b490e77ad6e0865d` (`122,304 B`)
- `stage34a_results.json`: `ac0533dcb98c91a5c6a3067cb874752a6a9c9d67851dc49998b22e35ae399f76` (`51,439 B`)
- `stage34a_report.md`: `e5258bc30efa400d286e8a80853090c211a9fd33b27d48a2d377d8fc376d1883` (`40,500 B`)
- `stage34b_partb_guards_v34b.py`: `49ae7ba6d2e089e566ed703b52fda73a28b7e71e292ca54e355027b5586b4f51` (`25,402 B`)
- `stage34b_eval_stage3_4b_signflip_and_guards.py`: `d2374b96500f3fac2c43c303147bf9c01676494bc4355a37c304c01ca7ec10bc` (`113,508 B`)
- `stage34b_results.json`: `3a94195c38b83bb78097468005bf2111028eafee695e494bc3894dd6cb5b34f7` (`86,067 B`)
- `stage34b_report.md`: `2bb895d17466137a22597290fcb43170c35e8fb1c27b5468cce10199372e6303` (`33,876 B`)
- `partb1_collect_partb1_verification.py`: `5e71d47eba4649292596ca0b28bc663fd2025ee8c155e5735176710f846c2167` (`27,159 B`)
- `partb1_verification_results.json`: `37ce4a3b052ea276e7edfbbf1a1ff8154dbb17adedd2d366e4e226c58660c2dc` (`102,865 B`)
- `partb1_integration_report.md`: `ac76839bc6f887a986d9a756a9ef53608769a803432b19fc28667a2f12f7d188` (`37,651 B`)
- `coordination/board.json`: `a05f88a21c9b7a3139a215a16d213e6ceb234b707e1f44425fa9fb869455312f` (`active = {}`)

---

## 1. Entry 135 Phase 2 Lock-Ins (`7/7`) & Unit Contract Progression (`40/40 -> 41/41 -> 42/42`)

All `7/7` specialist hardening lock-ins required by `D-E135-3` were implemented in `Arm 1` and verified directly by parsed contract logs (`auditions_partb2_sim_logs/contracts_{arm1,arm2,arm3,post_audit}.log`, zero hardcoded literals):

| Contract Log | Result | Elapsed | SHA-256 | New Contracts Verified |
|---|---|---:|---|---|
| `contracts_arm1.log` | **`40/40 PASSED`** | `70.29 s` | `fe293ae82c236271...` | `Contract 39` (all `7/7` Phase 2 lock-ins: `3.0 s` overlapped macro-window note stitching `stitch=4`, fail-closed `og126` handshake `RuntimeError`, stereo-power sub-F1 share `antiPhaseSub=1.000`, clip-RMS-relative `1e-4` `c^0` velocity floor `velRangeC0=13.38 dB` + single-note catalog `vel_range_db`, sounding-pitch vs. patch-offset `transpose_st` separation, `not abstain_pitch_mismatch` solo bus-comp gate, active/chorus `16 s` windowed `K >= 2` bus-comp `active16s=[24.0, 40.0]`) + `Contract 40` (universal `A4` varispeed centering `+42 ct -> [60, 64, 67], pb=+42.0 ct`, non-440 `H1/CQT` observer `a4=450.8 Hz`, coverage audit, `4`-way `DryH1` triage) |
| `contracts_arm2.log` | **`41/41 PASSED`** | `70.15 s` | `a98c0464a0d75570...` | `Contract 41` (`Step 3 e_timbre_dry_64` dry-patch retrieval: `18/18` pins `PRE == POST`, `4/4` policy branches `abstain_out_of_catalog` / `keep_incumbent_within_margin` / `rollback_acoustic_guard` / `adopted_step3_patch`, live `cos_same = 0.9997 > cos_diff = 0.2329`, `VRAM = 1.46 GB`, `NF = 0`) |
| `contracts_arm3.log` | **`42/42 PASSED`** | `76.60 s` | `f6ff3e47d446b88d...` | `Contract 42` (`Part B-2B` non-melodic hygiene: `Cat 12` low-peak `< 12` sub-bass `PASS` & real `+25 ct` harmonic drift `FAIL`, quiet-section drum fill recall `0 -> 5/5`, `ordinary_toro 07_other_aux_percussion` manifest passthrough completeness) |
| `contracts_post_audit.log` | **`42/42 PASSED`** | `65.21 s` | `855edac62cc53265...` | `Contract 41` expanded with end-to-end `_score_candidate_windows -> evaluate_drive_guard_v34b` real finite `abs_dodd_db` assertion (`abs_dodd = 0.35 < 16.53 dB`, `VRAM = 1.46 GB`, `NF = 0`) atop `0b4e4004...` |

Live verification of Lock-In #6 (`not abstain_pitch_mismatch` solo bus-comp gate) and Lock-In #7 (active/chorus `16 s` `K >= 2` bus-comp windowing) in canonical Arm 3 JSONs:
- On `ordinary_toro / 06_piano_acoustic_keys`, `solo_bus_comp_telemetry` live-triggered `abstained_due_to_pitch_mismatch = True`, nulling `atk_or_clip_fusion_flag = None` while preserving `raw_atk_or_clip_fusion_flag = True` (`EVIDENCE_PRESERVATION.md`).
- On `not_fair_real`, `mix_bus_comp_premaster_k2["active_chorus_16s"]` selected `[88.0, 104.0 s]` (`orig PLR = 8.1828 dB`, `rend PLR = 11.8844 dB`; full-song `orig PLR = 9.6299 dB`, `PSR = 5.4210 dB`, `caution = False`). On `ordinary_toro`, `active_chorus_16s` selected `[88.0, 104.0 s]` (`orig PLR = 9.4397 dB`, `rend PLR = 13.4578 dB`; full-song `orig PLR = 9.9768 dB`, `PSR = 6.5449 dB`, `caution = False`).
- Note on Lock-In #1 macro-window cap: `hybrid_b4_step3_worker.py:L219` clamps long-song macro-windows to `eff_macro_s = min(macro_window_s, 36.0)` with `3.0 s` overlap to guarantee peak CUDA VRAM `<= 4.08 GB <= 4.5 GB` (`b4_midi_cutover[sk]["macro_window_s"]` reports `36.0 s`, while `PART_B1_PRODUCTION_CONTRACT["long_song_macro_window_s"]` retains the legacy `48.0 s` cap).

---

## 2. Unconfounded Factorial Progression (`Arm 0 -> Arm 1 -> Arm 2 -> Arm 3`, `0` Bypass Flags)

Every arm executed full canonical `render_handoff.py --live-host http://127.0.0.1:8767 --live-rust-bounce` with **`allow_failing_stems_override = False` (`0` bypass flags)**, **`100%` full-song PNGs (`tEXt is_full_song=true`)**, **`0` non-finite values**, **`peak_cuda_vram_gb <= 4.0786 GB <= 4.5 GB`**, and **`18/18` frozen pins `PRE == POST = True`** (`15/15` in pre-freeze `Arm 0`).

### 2.1 Combined & Per-Song Blocker Disaggregation (Directly Computed from Canonical `stem_gate_audit.json`)

*(Reconciling Entry 135 `D-PB2-P1` counts with exact JSON buckets: `Arm 0` combined `pure_melodic` [`05..08` stems only] is `33 + 22 = 55`; adding `cross_stem_band Cat 12` [`3 + 2 = 5`] gives `36 + 24 = 60`, matching Entry 135's `not_fair_real (36)` and `ordinary_toro (22 + 2 = 24)` totals verbatim.)*

| Arm | Song | Total Blockers | Pure Melodic (`05..08`) | `Cat 12` Cross-Stem | Pure Melodic + `Cat 12` | Drums / Recipe | Premaster Downstream | `DG_B4` Abstain | Peak VRAM | Full-Song PNGs | `23/23` Master QA (`0` Bypass) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Arm 0`** (`Part B-1`) | `not_fair_real` | `42` | `33` | `3` | `36` | `4` (`03_toms`) | `2` | `0/4` | `2.83 GB` | `44/44` | `0` (`hard-stop`) |
| **`Arm 0`** (`Part B-1`) | `ordinary_toro` | `34` | `22` | `2` | `24` | `1` (`recipe`) | `9` | `2/3` | `2.81 GB` | `39/39` | `0` (`hard-stop`) |
| **`Arm 0` Combined** | **Both (`2` songs)** | **`76`** | **`55`** | **`5`** | **`60`** | **`5`** | **`11`** | **`2/7 (28.57%)`** | **`2.83 GB`** | **`83/83`** | **`0/2`** |
| **`Arm 1`** (`+ B4 MIDI`) | `not_fair_real` | **`39`** (`-3`) | **`32`** (`-1`) | **`0`** (`-3`) | **`32`** (`-4`) | `4` (`03_toms`) | `3` (`+1`) | `0/4` | `2.79 GB` | `44/44` | `0` (`hard-stop`) |
| **`Arm 1`** (`+ B4 MIDI`) | `ordinary_toro` | `43` (`+9`) | `33` (`+11`) | **`1`** (`-1`) | `34` (`+10`) | `1` (`recipe`) | **`8`** (`-1`) | **`1/3`** (`-1`) | `4.08 GB` | `39/39` | `0` (`hard-stop`) |
| **`Arm 1` Combined** | **Both (`2` songs)** | **`82`** (`+6`) | **`65`** (`+10`) | **`1`** (`-4`) | **`66`** (`+6`) | **`5`** | **`11`** | **`1/7 (14.29%)`** | **`4.08 GB`** | **`83/83`** | **`0/2`** |
| **`Arm 2`** (`+ Step3 Ret`) | `not_fair_real` | **`37`** (`-2`) | `32` (`0`) | `0` | `32` | `4` (`03_toms`) | **`1`** (`-2`) | `0/4` | `2.85 GB` | `44/44` | `0` (`hard-stop`) |
| **`Arm 2`** (`+ Step3 Ret`) | `ordinary_toro` | **`42`** (`-1`) | `33` (`0`) | `1` | `34` | `1` (`recipe`) | **`7`** (`-1`) | `1/3` | `4.08 GB` | `39/39` | `0` (`hard-stop`) |
| **`Arm 2` Combined** | **Both (`2` songs)** | **`79`** (`-3`) | **`65`** | **`1`** | **`66`** | **`5`** | **`8`** (`-3`) | **`1/7 (14.29%)`** | **`4.08 GB`** | **`83/83`** | **`0/2`** |
| **`Arm 3`** (`+ Part B-2B`) | `not_fair_real` | `37` (`0`) | **`31`** (`-1`) | `0` | **`31`** | `4` (`03_toms`*) | `2` (`+1`) | `0/4` | `2.85 GB` | `44/44` | `0` (`hard-stop`) |
| **`Arm 3`** (`+ Part B-2B`) | `ordinary_toro` | **`37`** (`-5`) | `33` (`0`) | **`0`** (`-1`) | **`33`** (`-1`) | **`0`** (`-1`) | **`4`** (`-3`) | `1/3` | `4.08 GB` | **`44/44`** | `0` (`hard-stop`) |
| **`Arm 3` Combined** | **Both (`2` songs)** | **`74`** (`-5`) | **`64`** | **`0`** (`-1`) | **`64`** | **`4`** | **`6`** (`-2`) | **`1/7 (14.29%)`** | **`4.08 GB`** | **`88/88`** | **`0/2`** |

*\*On `not_fair_real / 03_toms`, `Arm 3` cleared `Gate 16` (`1 -> 0`) and `Cat 9 Max Section RMS Drift` (`1 -> 0`) while surfacing `2` new `Cat 9` flags (`Mix-Level -2.61 dB` vs. `+-2.50 dB` and `Onset Corr 0.365` vs. `>= 0.450`) alongside `[60-64s / 62-66s]` rolling-4s (`+6.8 / +6.5 dB`). Note also `+-1..2` boundary-tile run-to-run FX/Stage-5 optimizer stochasticity on zero-swap stems: in `Arm 2` (`0` swaps on `ordinary_toro`, `1` swap on `not_fair_real / 05_bass`), `ordinary_toro` `premaster` moved `8 -> 7` across `11.5%` `MIDRANGE_MISSING` while `not_fair_real / 05_bass`'s real `-2` win (`3 -> 1`) was masked in `pure_melodic` (`32 -> 32`) by `+2` zero-swap boundary-tile flips (`06_guitar` `Gate 12` `1 -> 2 -> 1` in `Arm 3`; `07_piano` `16-32 s` `G7 Prec = 0.633` `6 -> 7`), and unchanged `08_other_synth_pad` drifted `G12 7 -> 8 / G7 6 -> 5` in `Arm 3`.*

### 2.2 Per-Stem Gate Transition Ledger (`Arm 0 -> Arm 1 -> Arm 2 -> Arm 3`)

| Song | Stem / Audit Category | Gate | `Arm 0` | `Arm 1` | `Arm 2` | `Arm 3` | Causal Attribution |
|---|---|---|---:|---:|---:|---:|---|
| `not_fair_real` | `cross_stem_band` | `Category 12 Cross-Instrument Collision / Tuning` | `3` | **`0`** | **`0`** | **`0`** | **`Arm 1` win:** `A4 = 450.7 Hz` varispeed centering + `B4` eliminated all cross-stem clashes |
| `not_fair_real` | `05_bass` | `Anti-Goodhart Dry-VST Gate H1` | `1` | `1` | **`0`** | **`0`** | **`Arm 2` win:** `Step 3 e_timbre_dry_64` adopted `trilian:TR-Deep Under Lake Hamano` on `[0.0-13.4 s]` |
| `not_fair_real` | `05_bass` | `Gate 12 CQT Voicing` | `2` | `2` | **`1`** | **`1`** | **`Arm 2` win:** Cleared `[0-16 s]` intro CQT failure |
| `not_fair_real` | `06_guitar_clean_electric` | `Gate 12` / `Gate 14` / `G7 Pitch Prec` | `2 / 7 / 0` | **`1 / 3 / 1`** | `2 / 3 / 1` | `1 / 3 / 1` | **`Arm 1` net `-4`:** Halved `Gate 14` m2 clashes (`7 -> 3`); `+1` `G7` extra octave tile |
| `not_fair_real` | `07_piano_rhodes_ep` | `DryH1` / `Gate 12` / `G7` / `Roll4s` | `1 / 7 / 3 / 0` | **`0 / 3 / 6 / 1`** | `0 / 3 / 7 / 1` | `0 / 3 / 7 / 1` | **`Arm 1` mixed:** Cleared `DryH1` (`1 -> 0`) & cut `Gate 12` (`7 -> 3`), but `+3` `G7` octave precision fails |
| `not_fair_real` | `08_other_synth_pad` | `DryH1` / `Gate 12` / `Gate 14` / `G7` | `1 / 6 / 3 / 0` | `1 / 7 / 0 / 6` | `1 / 7 / 0 / 6` | `1 / 8 / 0 / 5` | **`Arm 1` mixed:** Cleared `Gate 14` (`3 -> 0`), but `+6` `G7` extra-octave tiles on resonant pad |
| `not_fair_real` | `03_toms` | `Gate 16` / `Cat9 RMSDrift` / `Roll4s` / `MixLvl` / `Onset` | `1 / 1 / 2 / 0 / 0` | `1 / 1 / 2 / 0 / 0` | `1 / 1 / 2 / 0 / 0` | **`0 / 0 / 2 / 1 / 1`** | **`Arm 3`:** Cleared `Gate 16` & `RMSDrift` (`24` multi-pitch toms `{41,45,48}`); `-2.61 dB` level / `0.365` onset remain |
| `not_fair_real` | `premaster_mix` | `Gate H1` / `Rolling 4s` / `Missing-Inst` | `1 / 0 / 1` | `1 / 1 / 1` | **`1 / 0 / 0`** | `1 / 1 / 0` | **`Arm 2` win:** Cleared `Missing-Inst` & `Rolling 4s` after `[0-13.4 s]` bass upgrade |
| `ordinary_toro` | `05_bass` | *(All gates)* | **`0`** | **`0`** | **`0`** | **`0`** | **100% PASS across all 4 arms** (`< MIDI 29` delegation + `abstain_flat_instrument` preserved) |
| `ordinary_toro` | `06_piano_acoustic_keys` | `DryH1` / `Gate 12` / `Gate 14` / `Gate H3` | `0 / 0 / 1 / 0` | `1 / 1 / 0 / 1` | `1 / 1 / 0 / 1` | `1 / 1 / 0 / 1` | **`Arm 1` regression:** Cleared `Gate 14` (`1 -> 0`), but `B4` dark-LPF (`1600 Hz`) under-detection triggered `Gate H3` (`-22.7%`), `DryH1`, `Gate 12` |
| `ordinary_toro` | `08_other_synth_pad` | `DryH1` / `G12` / `G14` / `G7` / `Env` / `H3` / `FX` / `R4s` | `1/11/8/0/1/0/0/0` | `1/11/0/7/6/1/1/3` | `1/11/0/7/6/1/1/3` | `1/11/0/7/6/1/1/3` | **`Arm 1` regression:** Cleared `Gate 14` (`8 -> 0`), but `B4` missed `7-25 s` breathy intro + kick-sidechained pad (`Gate H3 -25.1%`) |
| `ordinary_toro` | `cross_stem_band` | `Category 12 Cross-Instrument Collision / Tuning` | `2` | `1` | `1` | **`0`** | **`Arm 1` (`2 -> 1`) + `Arm 3` (`1 -> 0`):** Peak-reliability (`>= 12`) + sign guard fixed `05_bass` `n_peaks = 3` false vocal-sync flag |
| `ordinary_toro` | `recipe_inventory` | `Manifest Wet-Stem Completeness` | `1` | `1` | `1` | **`0`** | **`Arm 3` win:** Restored omitted `07_other_aux_percussion` passthrough (`0.0 dB` full-song diff) |
| `ordinary_toro` | `premaster_mix` | `Dropouts` / `H1` / `Roll4s` / `Missing-Inst` | `1 / 1 / 3 / 4` | `1 / 1 / 2 / 4` | `1 / 1 / 2 / 3` | **`1 / 1 / 1 / 1`** | **`Arm 3` win (`7 -> 4`):** Restored `07_other_aux_percussion` cleared `3` premaster gaps |

---

## 3. Detailed `Arm 1` (`B4` MIDI) & `Arm 2` (`Step 3 e_timbre_dry_64` Retrieval) Primary Telemetry

### 3.1 `Arm 1` `B4` Melodic MIDI Cutover & `DriveGuard` Telemetry Across All `7/7` Melodic Stems

| Song / Stem | `B4` Raw -> Out Notes (`pre_tune`) | `<29` Deleg (`n_lt29`) | Coverage Dropouts | `Step 3` Vel Range (`std`) | `DG_B4` Status (`dOdd`, `aln`) | `FX-Invert` Guard Action (`od_mix`) | `B4` Cutover Wall / VRAM |
|---|---:|---:|---:|---:|---|---|---:|
| `not_fair_real / 05_bass` | `256 -> 246` (`+41.6 ct`) | `True` (`2`) | `0/39` | `52..120` (`11.47`) | `overdrive_detected` (`-0.29 dB`, `0.977`) | *(canonical bass skip)* | `22.96 s` / `2.79 GB` |
| `not_fair_real / 06_guitar` | `982 -> 940` (`+41.6 ct`) | `False` (`0`) | `0/38` | `36..122` (`20.67`) | `overdrive_detected` (`+5.99 dB`, `0.662`) | `confirmed_physical_overdrive` (`0.030`) | `113.07 s` / `2.79 GB` |
| `not_fair_real / 07_piano` | `462 -> 371` (`+41.6 ct`) | `False` (`0`) | `0/30` | `42..122` (`22.02`) | `overdrive_detected` (`+2.13 dB`, `0.611`) | `observed_harmonic_tilt_excess_canonical_clean_kept` (`0.000`) | `27.34 s` / `2.79 GB` |
| `not_fair_real / 08_synth_pad` | `532 -> 405` (`+41.6 ct`) | `False` (`0`) | `0/29` | `38..122` (`23.96`) | `overdrive_detected` (`+5.20 dB`, `0.513`) | `confirmed_physical_overdrive` (`0.224`) | `31.61 s` / `2.79 GB` |
| `ordinary_toro / 05_bass` | `544 -> 471` (`+0.0 ct`) | `True` (`0`) | `0/39` | `52..124` (`12.63`) | `overdrive_detected` (`+8.18 dB`, `0.952`) | *(canonical bass skip)* | `37.14 s` / `4.08 GB` |
| `ordinary_toro / 06_piano` | `216 -> 211` (`+0.0 ct`) | `False` (`0`) | `0/27` | `96..96` (`0.00`, *abstain*) | **`abstain_pitch_mismatch`** (`+10.71 dB`, `0.389`) | **`abstain_defer_canonical`** (`0.358`*) | `19.14 s` / `2.79 GB` |
| `ordinary_toro / 08_synth_pad` | `488 -> 466` (`+0.0 ct`) | `False` (`0`) | `1/34` | `41..122` (`14.89`) | `overdrive_detected` (`-0.17 dB`, `0.511`) | `observed_harmonic_tilt_excess_canonical_clean_kept` (`0.000`) | `30.58 s` / `4.08 GB` |

*\*Honest causal note on `ordinary_toro / 06_piano_acoustic_keys` (`od_mix = 0.358`): `arm_c1_3` properly abstained (`abstain_pitch_mismatch -> abstain_defer_canonical`) and did NOT unlock overdrive; rather, under `Arm 1` sparse `B4` MIDI, `AutoSFZ` retained dark `surge:Pedal Steel`, causing legacy canonical `FX-Invert` itself to fit `od_mix = 0.358` to compensate for dark-LPF spectral roll-off. On clean `not_fair_real / 07_piano` (`od = 0.000`) and `ordinary_toro / 08_synth_pad` (`od = 0.000`), zero false overdrive occurred.*

### 3.2 `Arm 2` Read-Only `Step 3 e_timbre_dry_64` Dry-Patch Retrieval Across All `9` Section Spans (`7/7` Stems)

| Song / Stem | Span (`s`) | Incumbent Patch (`rank_cos` / `Bark L1` / `DryH1 fail`) | Top Tuning-Valid Candidate (`rank_cos` / `delta_cos` / `Bark L1` / `DryH1 fail`; raw `#1` if tuning-blocked) | `Step 3` Decision & Logged Reason | Wall / Peak VRAM |
|---|---|---|---|---|---:|
| `not_fair_real / 05_bass` | `[0.0-13.4]` | `surge:Sub 1` (`0.7886` / `10.87 dB` / `11`, `w=12`, `P05=0.296`) | **`trilian:TR-Deep Under Lake Hamano`** (**`0.8996`** / **`+0.1111`** / **`1.18 dB`** / **`0`, `w=0`, `P05=0.890`**) | **`adopted_step3_patch`** (`DRY_H1_FAIL_TO_PASS`, `11->0`, `Bark 10.87->1.18 dB`) | `49.24 s` / `2.85 GB` |
| `not_fair_real / 05_bass` | `[13.4-210.0]` | `trilian:Fingered - Marcus All Fingers` (`0.8127` / `5.62 dB` / `0`) | `trilian:Fingered - Trilogy Six String` (`0.6558` / `-0.1569` / `1.22 dB` / `0`, `-4 ct`; raw `#1`: `surge:Basses/Open Up` `0.7142`, `+26 ct`) | `abstain_out_of_catalog` (`0.6558 < 0.7200`) | *(shared above)* |
| `not_fair_real / 06_guitar` | `[0.0-197.54]` | `keyscape:Rhodes LA Custom Warm + surge` (`0.1447` / `4.10 dB` / `0`) | `keyscape:Duo - Pianet Vibrabell` (`0.5729` / `+0.4282` / `3.56 dB` / `1`, `+2 ct`) | `abstain_out_of_catalog` (`0.5729 < 0.7200`) | `36.64 s` / `2.85 GB` |
| `not_fair_real / 07_piano` | `[0.0-197.54]` | `keyscape:LA Custom C7 - Mellow` (`0.4812` / `3.22 dB` / `4`) | `surge:Polysynths/Anthemish 3` (`0.5771` / `+0.0959` / `6.44 dB` / `2`, `-12 ct`; raw `#1`: `surge:Pads/Cathedral Bell Pad` `0.7281`, `-200 ct`) | `abstain_out_of_catalog` (`0.5771 < 0.7200`) | `35.25 s` / `2.85 GB` |
| `not_fair_real / 08_synth_pad` | `[13.5-174.0]` | `surge:Soft Suitcase + surge:Chowning` (`0.7252` / `7.30 dB` / `0`) | `sfz:vsco2-ce-brass/TromboneSus` (`0.4688` / `-0.2564` / `5.29 dB` / `1`, `-6 ct`) | `abstain_out_of_catalog` (`0.4688 < 0.7200`) | `31.81 s` / `2.85 GB` |
| `ordinary_toro / 05_bass` | `[0.0-188.91]` | `trilian:Fingered - Studio Bass Warm` (`0.6582` / `7.37 dB` / `0`) | `surge:Basses/Happy Bass 1` (`0.1817` / `-0.4765` / `5.03 dB` / `0`, low-`r` `-650 ct`; raw `#1`: `trilian:Acoustic - Patitucci Upright` `0.6740`, `-108 ct`) | `abstain_out_of_catalog` (`0.1817 < 0.7200`) | `33.88 s` / `2.79 GB` |
| `ordinary_toro / 06_piano` | `[0.0-188.91]` | `surge:Pedal Steel` (`0.2764` / `9.73 dB` / `7`) | `sfz:vsco2-ce-brass/TrumpetSus` (`0.6437` / `+0.3673` / `5.05 dB` / `9`, `-302 ct`) | `abstain_out_of_catalog` (`no_tuning_valid_catalog_candidate`) | `28.56 s` / `2.79 GB` |
| `ordinary_toro / 08_synth_pad` | `[0.0-96.0]` | `surge:Clarinet` (`0.6242` / `6.42 dB` / `9`) | `sfz:vsco2-ce-brass/FHornStac` (`0.6244` / `+0.0001` / `9.76 dB` / `10`, `+2 ct`; raw `#1`: `sfz:vsco2-ce-brass/TromboneStac` `0.6490`, `+34 ct`) | `abstain_out_of_catalog` (`0.6244 < 0.7200`) | `65.13 s` / `2.79 GB` |
| `ordinary_toro / 08_synth_pad` | `[96.0-240.0]` | `surge:Ocarina` (`0.5243` / `15.22 dB` / `9`) | `sfz:vsco2-ce-brass/FHornStac` (`0.5261` / `+0.0018` / `10.55 dB` / `9`, `0 ct`) | `abstain_out_of_catalog` (`0.5261 < 0.7200`) | *(shared above)* |

### 3.3 Pre-Render Real-Signal Simulation Summary (`38` Parsed Logs in `partb2_verification_results.json`)
- **`Arm 1` Raw vs. Post-Hygiene (`D-E135-2`):** On `not_fair_real / 07_piano`, `arm1_b4_hygiene` slashed `DryH1` `35 -> 13` fails (`wrong 16 -> 10`), `G12_CQT` `12/12 -> 3/12`, and flipped `Cat11 FX FAIL -> PASS` vs. `arm1_b4_raw`; across `7/7` `arm1_v2` full-song sims, `not_fair_real / 05_bass` (`IMPROVED`), `not_fair_real / 06_guitar` (`IMPROVED`, `DryH1 PASS`, `G12 PASS 0/10`), and `ordinary_toro / 05_bass` (`NEUTRAL`, `100% PASS`) passed while `07_piano`, `08_synth_pad`, and `ordinary_toro / 06_piano & 08_synth_pad` honestly signaled `REGRESSION_BLOCK` prior to full render.
- **`Arm 2` `Step 3` Retrieval (`7/7` Melodic Stems + Post-Audit Live `abs_dodd_db` Check):** On `not_fair_real / 05_bass` (`arm2_not_fair_real__05_bass.log`), adopting `trilian:TR-Deep Under Lake Hamano` flipped full-song simulated `DryH1 FAIL(17, wrong=9) -> PASS(2, wrong=0)` and `G12_CQT FAIL(1/10) -> PASS(0/10)` (`SIM-VERDICT: IMPROVED, passed=True`). Re-running `not_fair_real / 05_bass` atop post-audit hotfix `0b4e4004...` (`arm2_post_audit_dodd_not_fair_real__05_bass.log`) verified live non-null `abs_dodd_db` firing (`ABS_DODD(30.08->9.31dB)`, `-20.77 dB` real `|dOdd|` reduction, `BARK_L1(11.31->1.18dB)`, `DRY_H1_NFAIL(11->0)`, `VRAM = 2.85 GB`, `NF = 0`) with zero outcome flip (`SIM-VERDICT: NEUTRAL vs Arm 2, passed=True`). All remaining `6/7` stems logged explicit `abstain_out_of_catalog` (`0` swaps, `0` regressions on passing stems; `ordinary_toro / 05_bass` remained `100% PASS`). For completeness, `2/7` zero-swap `ordinary_toro` sim logs emitted `SIM-VERDICT: REGRESSION_BLOCK (passed=False)` strictly from pre-existing `Arm 1` / legacy behavior rather than `Step 3` retrieval (`arm2_ordinary_toro__06_piano_acoustic_keys`: `DRIVEGUARD_FALSE_OD_INJECTED(mix 0.0->0.360)` from legacy canonical `FX-Invert` after `abstain_defer_canonical` on dark `surge:Pedal Steel`; `arm2_ordinary_toro__08_other_synth_pad`: `TUNING_REGRESSION(glob=+12.0ct)` inherited unchanged from `Arm 1`).
- **`Arm 3` Drum Physics (`03_toms`):** On `not_fair_real / 03_toms` (`arm3_not_fair_real__03_toms.log` vs. `arm2_base_not_fair_real__03_toms.log`), quiet-section recall + velocity physics (`allow_quiet_sections=True`, `-48.0 dB` floor, `vel_gamma=0.80, vel_floor=20.0`) recovered `24` multi-pitch toms (`{41:13, 45:3, 48:8}` vs. `13` pitch-41-only hits), flipping `Step3B-G16` & `Cat11 FX` **`FAIL -> PASS`** while protected control `ordinary_toro / 03_toms` (`arm3_ordinary_toro__03_toms.log`) remained `100% PASS` (`518` toms).

---

## 4. Direct 24-Modality Visual & Solo / Premaster Split-Ear Audit Receipts (`D-E135-5`)

- **100% Full-Song Visual Assertions (`tEXt is_full_song=true`):**
  - `Arm 1`: `not_fair_real` `44/44`, `ordinary_toro` `39/39` (`83/83` PASS, `0` violations).
  - `Arm 2`: `not_fair_real` `44/44`, `ordinary_toro` `39/39` (`83/83` PASS, `0` violations).
  - `Arm 3`: `not_fair_real` `44/44`, `ordinary_toro` **`44/44`** (`+5` PNGs for restored `07_other_aux_percussion`; **`88/88` PASS**, `0` violations).
- **Direct Spectrogram Inspection (`13` Full-Song 4-Panel PNGs Inspected Across `Arm 1/2/3`):**
  - `Arm 1`: `not_fair_real` (`05_bass`, `06_guitar`, `07_piano`, `08_synth_pad`, `premaster`) & `ordinary_toro` (`06_piano`, `08_synth_pad`) — visually verified `07_piano` clean harmonics & tighter chord alignment, `06_guitar` cleaner chord voicings, and directly localized `ordinary_toro / 08_synth_pad`'s missed `7-25 s` breathy intro swell (`C4-G5` blue deficit band) and `06_piano`'s dark-LPF under-detection.
  - `Arm 2`: `not_fair_real` (`05_bass`, `premaster`) & `ordinary_toro` (`premaster`) — visually verified `05_bass` `[0.0-13.4 s]` sub-F1 intro switching from smeared high-harmonic `Sub 1` mismatch to tight `TR-Deep Under Lake Hamano` low-end match.
  - `Arm 3`: `not_fair_real` (`03_toms`) & `ordinary_toro` (`07_other_aux_percussion`, `premaster`) — visually verified pure-white `0.0 dB` full-song residual on restored `07_other_aux_percussion` (`0.0-188.9 s`) and recovered mid-song multi-pitch toms on `03_toms`.
- **Direct Ear Audition (`13` Canonical `32 s` `solo_review/sections/*_split_ear.wav` Clips Auditioned):**
  - `Arm 1`: `not_fair_real` (`05_bass 0-32 s`, `06_guitar 32-64 s`, `07_piano 64-96 s`, `08_synth_pad 32-64 s`, `premaster 64-96 s`) & `ordinary_toro` (`05_bass 32-64 s`, `06_piano 32-64 s`, `08_synth_pad 0-32 s`, `premaster 32-64 s`) — heard much cleaner `Gate 14` clash-free `not_fair_real` piano & Rhodes voicings, locked `ordinary_toro` bass groove, and confirmed by ear the exact `ordinary_toro / 08_synth_pad` intro swell deficit and `06_piano` missed soft chords.
  - `Arm 2`: `not_fair_real` (`05_bass 0-32 s`, `premaster 0-32 s`) — directly heard `trilian:TR-Deep Under Lake Hamano` transform the `0-13.4 s` intro from hollow pitch-clashing `Sub 1` into a deep, clean, pitch-locked sub matching the Left-ear reference!
  - `Arm 3`: `not_fair_real` (`03_toms 32-64 s`) & `ordinary_toro` (`premaster 0-32 s`) — directly heard the restored percolating `07_other_aux_percussion` groove locked in both ears from `5-21 s` on `ordinary_toro` and recovered multi-pitch tom fills on `not_fair_real`.

---

## 5. Neutral Informational Cross-Check Against Entry 135 Predictions (`D-PB2-P1..P3`)

*(Informational cross-check only; formal mechanical grading of `D-PB2-P1..P3` and post-`Part B-2` authorization belong strictly to Director Entry 136.)*

| Entry 135 Prediction | Verbatim Target / Falsifier (`DIRECTOR_LOG.md:L11278-L11286`) | Observed Primary Evidence (`partb2_verification_results.json`) | Informational Alignment |
|---|---|---|---|
| **`D-PB2-P1`** (`Arm 1` Isolated `B4` Melodic MIDI Cutover) | *Hit:* Combined pure BasicPitch melodic blockers drop `>= 50%` (`<= 29/58` or `<= 30/60`), `0` new `PASS -> FAIL` regressions on passing melodic gates, `DG_B4 abstain < 2/7`, `0` false OD, `>= 39/39` contracts, `0` NF, `<= 4.5 GB` VRAM, `18/18` pins. *Falsifier:* `< 25%` drop (`>= 44/58`) OR increase on either song OR `>= 2` new `PASS -> FAIL` regressions on passing melodic stems. | **Safety/contract/hygiene/abstention cleared:** `40/40` contracts, `18/18` pins `PRE == POST`, `VRAM = 4.08 GB <= 4.5 GB`, `NF = 0`, `DG_B4 abstain` cut `2/7 -> 1/7`, `Gate 14` clashes cut `19 -> 3 (-84.2%)`, `Cat 12` cut `5 -> 1 (-80%)`, `not_fair_real` melodic+Cat12 dropped `36 -> 32`. **Primary blocker falsifier triggered:** combined pure melodic rose **`55 -> 65` (`+18.2%`; `60 -> 66` incl. `Cat 12`)** because `ordinary_toro` rose **`22 -> 33`** (`06_piano 1 -> 3`, `08_synth_pad 21 -> 30`) and `not_fair_real` added octave-aware `G7` extra-note fails (`06_guitar 0 -> 1`, `07_piano 3 -> 6`, `08_synth_pad 0 -> 6`). | **Falsifier triggered** on combined melodic blocker count & `ordinary_toro` increase (honest negative finding: `B4` domain shift on BS-RoFormer dark-LPF / sidechained stems + unpruned upper octaves). |
| **`D-PB2-P2`** (`Arm 2` Isolated `Step 3 e_timbre_dry_64` Dry-Patch Retrieval) | *Hit:* Strictly atop `Arm 1`, improves dry-stem acoustic fidelity (`DryH1` / Bark / `|dOdd|`) on `>= 1/7` melodic stems in `--simulate-stem` with `0` regressions on passing stems, and logs explicit catalog-distance abstention whenever no patch clears threshold. *Falsifier:* Degrades dry-stem fidelity on `>= 1` stem without rollback, OR triggers `>= 1` false OD, OR improves `0/7` while suppressing abstention. | **All clauses cleared cleanly:** On `not_fair_real / 05_bass [0.0-13.4 s]`, `e_timbre_dry_64` ranked `trilian:TR-Deep Under Lake Hamano` `#1` (`cos = 0.8996` vs. `0.7886`, `Bark L1 10.87 -> 1.18 dB`, window `DryH1 11 -> 0` fails, `wrong 12 -> 0`, `P05 0.296 -> 0.890`), flipping full-song `--simulate-stem` `DryH1 FAIL(17) -> PASS(2, w=0)` & `G12 FAIL(1/10) -> PASS(0/10)` (`IMPROVED`), and cutting full canonical `not_fair_real` `05_bass 3 -> 1` & `premaster_mix 3 -> 1` (`39 -> 37`). All remaining `8/9` spans (`6/7` stems) logged explicit `abstain_out_of_catalog` with `0` patch swaps, `0` regressions on passing stems (`ordinary_toro / 05_bass 0 -> 0`), `0` false OD triggered, `41/41` contracts, `VRAM = 2.79-2.85 GB <= 4.5 GB`, `NF = 0`. | **All Hit criteria empirically met (`0` falsifiers).** |
| **`D-PB2-P3`** (End-to-End `0`-Bypass Live `23/23` Master QA & `K >= 2` Alignment) | *Hit:* `>= 1/2` songs clears ALL stem gates with `0` bypass flags -> `auto_master.py` `23/23` Master QA `[PASS]` + non-null `master_gate_audit["hybrid_mix_bus_comp_k2"]` (`|delta_PLR| <= 1.0 dB`) + `100%` full-song visuals + Solo & Master Split-Ear. *Falsifier:* `0/2` songs reach `23/23` Master QA without bypass flags even after `Part B-2A + B-2B`. | **`Arm 3` cleared key non-melodic blockers** (`ordinary_toro` `recipe_inventory 1 -> 0`, `Cat 12 1 -> 0` [`0` combined across both songs], `premaster 7 -> 4`, total `42 -> 37`; `not_fair_real / 03_toms` cleared `Gate 16` & `RMSDrift`; `88/88` full-song PNGs; `42/42` contracts; `0` bypass flags enforced), **but `0/2` songs cleared all stem gates without bypass flags** (`37` & `37` blockers remaining -> clean hard-stop before `auto_master.py`, `master_gate_audit = null`, `arm_master_qa = null`). | **Falsifier triggered (`0/2` songs reached `0`-bypass `23/23` Master QA).** |

---

## 6. Scientific Root-Cause Diagnosis & Evidence-Ranked Recommendations for Entry 136

Running `Part B-2` as a strictly unconfounded `4`-arm factorial experiment with `0` bypass flags proved **three sharp, actionable scientific conclusions**:

1. **`Step 3` `e_timbre_dry_64` Zero-Shot Retrieval Works Cleanly on Covered Monophonic Sub-Bass (`D-PB2-P2`), While the `8/9` Abstentions Conflate Three Distinct Bottlenecks:**
   - When the real timbre was well-represented in the shortlisted dry catalog (`not_fair_real / 05_bass [0.0-13.4 s]`), byte-frozen `H1_V8_STEP3_FACTORIZED` (`ab4881f1...`) ranked `trilian:TR-Deep Under Lake Hamano` `#1` (`cos = 0.8996` vs. `0.7886`) with zero word-matching, cutting `Bark L1` by `9.69 dB` (`10.87 -> 1.18 dB`) and eliminating `11/11` `DryH1` failures.
   - Across the other `8/9` spans (`6/7` stems), primary disk evidence proves the abstentions (`best_catalog_cos = 0.1817-0.6558 < 0.72` or tuning-blocked) conflate **three distinct mechanisms** rather than catalog coverage alone:
     - **(a) `e_timbre_dry_64` Separation/UVR-Dry & Polyphonic-Stem Domain Shift:** On `not_fair_real / 07_piano` (real acoustic grand), the actual `keyscape:LA Custom C7 - Mellow` (`Bark L1 = 3.22 dB`, `clean_dry`) scored only `cos = 0.4812` (below tuning-blocked `Cathedral Bell Pad` `0.7281`); on `not_fair_real / 06_guitar` (real Rhodes + pad stack, `Bark L1 = 4.10 dB`, `DryH1 = 0`), the incumbent scored only `cos = 0.1447`; on `not_fair_real / 05_bass [13.4-210.0 s]`, `trilian:Fingered - Trilogy Six String` achieved `Bark L1 = 1.22 dB, DryH1 = 0, tun = -4.0 ct` yet scored `cos = 0.6558 < 0.72`. Furthermore, all `9/9` spans queried **UVR-dried `ref_dry`** rather than `ref_wet` (even though `Step 3` was trained for wet-to-dry invariance).
     - **(b) Legacy `<= 8`-Candidate Pre-Filter Shortlist Bottleneck (`hybrid_step3_patch_retriever.py:L506-513`):** `_build_catalog_candidates_for_span` pre-filtered strictly through `<= 8` candidates from legacy `patch_embedding_index.query_patch_index`, causing brass/wind patches (`TromboneSus`, `TrumpetSus`, `FHornStac`) to dominate keyboard/pad shortlists.
     - **(c) Genuine Dry-Catalog Coverage Gaps:** Dark-LPF vintage keys (`ordinary_toro / 06_piano`), breathy woodwind-synth pads (`ordinary_toro / 08_synth_pad`), and multi-layer stacks still lack close dry-catalog equivalents.
   - **Honest Audit Disclosures (`Arm 2/3` Telemetry & Stage C Plumbing):**
     - **Dead-Key `abs_dodd_db` Bug During Archived `Arm 2` & `Arm 3` Renders (Fixed in Post-Audit Hotfix `0b4e4004...`):** During archived `Arm 2` (`638174a1...`) & `Arm 3` (`b5d88a78...`) renders, `hybrid_step3_patch_retriever.py:L760-761` read `dg.get("delta_odd_db")` instead of `partb_guards_v34b`'s actual key `"delta_tilt_odd_db"`, leaving `abs_dodd_db = None` on `81/81` (`0%`) `Arm 2` & `81/81` `Arm 3` scored entries (`drive_guard_status` guarding `clean_dry -> overdrive_detected` WAS active, and all `9/9` span decisions remain unchanged because `8/9` abstained on cosine/tuning and `not_fair_real / 05_bass` reduced `|dOdd|` sharply). Fixed surgically in commit `0b4e4004...` (`delta_tilt_odd_db` + real `_score_candidate_windows` assertion in `Contract 41`, verified `42/42 PASSED` in `contracts_post_audit.log` `65.21 s` + live `arm2_post_audit_dodd_not_fair_real__05_bass.log` showing `ABS_DODD(30.08->9.31dB)` with zero outcome flip).
     - **Stage C Stale Legacy-MIDI Handoff (`render_handoff.py:L5200-5213` -> `live_post_fx_workers.py:L662-663`):** `melodic_tasks[tk]` omitted `calibrated_midi_map[tk]`, so Stage C post-FX workers loaded legacy `handoff / tr["midi"]` while auditing `B4`-rendered dry audio (explaining `catalog_vel_range_db = 0.0 dB` on `ordinary_toro / 06_piano` in `Arm 1..3`); logged as a Day-1 Entry 136 fix alongside worker effective macro-window `36.0 s` telemetry alignment (`hybrid_b4_step3_worker.py:L219`) and stereo-power `0.5*(P_L+P_R)` Bark L1 (`hybrid_step3_patch_retriever.py:L85-88`).
2. **`B4` (`H1_V74_MERGED`) Clean-Synth -> BS-RoFormer Commercial-Stem Domain Shift Is Now Exactly Quantified (`D-PB2-P1`):**
   - `B4` slashed MIDI minor-2nd clashes by **`84.2%` (`19 -> 3`)** and cross-stem tuning/harmony collisions by **`80.0%` (`5 -> 1` -> `0` in `Arm 3`)**, and cleared `not_fair_real / 07_piano` `DryH1`.
   - Yet two orthogonal physical gaps prevented `B4` from clearing `Gate 12` / `G7` / `Gate H3` on commercial separated stems:
     - **(a) Dark-LPF & Sidechained/Breathy Recall Loss (`ordinary_toro / 06_piano`, `08_synth_pad`):** `B4` was trained on clean dry synthetic renders without BS-RoFormer separation artifacts, heavy `1600 Hz` low-pass roll-off, or `1/4`-note kick sidechain pumping, causing `-22.7%` to `-25.1%` chord recall drops on those two stems.
     - **(b) Unpruned Resonant Upper-Octave Harmonics (`not_fair_real / 06_guitar`, `07_piano`, `08_synth_pad`):** `B4` emitted extra upper-octave harmonics on rich piano/Rhodes/pad chords that passed chroma-folded `DryH1` (`07_piano` `1 -> 0`) but triggered octave-aware `G7 Pitch Precision` (`+10` new fails across the `3` stems).
3. **Recommended Next Authorized Research Directions for Director Entry 136 (Hold Loop-1 `5-10` Song Scaling Freeze Until `>= 1/2` Songs Clear `0`-Bypass Mastering):**
   - **Priority 1 (Zero-Retraining Diagnostics, Surgical Plumbing & Direct Catalog Indexing — Highest Decision Value):** (a) Fix Stage C `calibrated_midi_map[tk]` handoff into `live_post_fx_workers.py` + stereo-power Bark L1 + reliable-tuning adoption check (`tun_r >= 0.40`) + deterministic `FX-Invert` seeding; (b) add an **octave-aware onset/decay fundamental-vs-overtone verifier** for `B4` MIDI (resolving `not_fair_real`'s `+10` `G7 Pitch Precision` extra-octave fails while preserving real doubled octaves/5ths per `UNIVERSAL_MUSICAL_PRIORS.md` Layer 2); and (c) run a controlled **`ref_wet` vs. UVR `ref_dry` query ablation** for `Step 3 e_timbre_dry_64` and build a **direct `e_timbre_dry_64`-indexed expanded dry VST/SFZ catalog** (removing the legacy `<= 8` shortlist bottleneck).
   - **Priority 2 (Controlled `B4` Domain-Adaptation Track Inside `R71-Branch-G`):** Train a clean, separately versioned `B4` domain-adaptation candidate (`B4-DA` / `B5`) with realistic **BS-RoFormer separation bleed + `1.2-2.5 kHz` LPF darkening + rhythmic sidechain pumping + breathy low-SNR swell augmentations** (strictly preserving byte-frozen `B4` `eb40b75e...` untouched and verifying zero regression on clean held-out splits before re-testing on `not_fair_real` & `ordinary_toro`).
   - **Priority 3 (Non-Melodic Percussion Calibration):** Resolve the remaining `4` `not_fair_real / 03_toms` residual flags (`-2.61 dB` vs. `+-2.50 dB` mix-level, `0.365` onset corr, `[60-66 s]` rolling-4s, low-mid body vs. upper click + soft interstitial ghost hits) via general drum-stem level/body/transient calibration in `audio_midi_pro.py` / `render_handoff.py` while keeping protected control `ordinary_toro / 03_toms` `100% PASS`.

<!-- E6_PHASE2_BOUNDARY -->

---

## Phase 2 — Independent 5/5 Specialist Audit Sign-Off

Unanimous `5/5` Round-2 independent read-only clearance on `Part B-2` Factorial Verification (`3/3` study verification files + `10/10` `agent-sound-search/` files at `HEAD == origin/main == 0b4e4004b53b9c4a3f414c8a3e6a1fd71f425256`, `dirty = 0`, `0` open blockers, `0` `__pycache__`, `0` custody/bypass violations, `18/18` frozen pins `PRE == POST = True`):

| Role | Round-1 Seq | Round-2 Verdict | Round-2 Seq | Summary |
|---|---:|---|---:|---|
| Musician | `#1270` (`APPROVE`) | **`APPROVE`** | `#1273` | Firsthand Split-Ear (`5` WAVs) + spectrogram (`2` PNGs) verification; verified `42/42` contracts, post-audit hotfix `0b4e4004...` & live `05_bass` `abs_dodd_db` check, `3`-mechanism `Step 3` analysis, and `[Mu-PB2-N1..N4]` capture (`Stage C` calibrated-MIDI handoff, octave overtone verifier, `B4-DA`, `03_toms` body/ghost calibration). |
| Custodian | `#1267` (`BLOCK: [C-PB2-B1]`) | **`APPROVE · CUSTODY CLEAR`** | `#1274` | Verified `[C-PB2-B1]` closed (`L70` exact SHA, `31/31` embedded 64-hex & `5/5` commit SHAs exact), `3/3` study + `10/10` production SHAs, `18/18` frozen pins `PRE == POST`, unmodified `og126(allow_subprocess=False)` worker isolation (`9/9` live `PermissionError` blocks) + fail-closed handshake, `0` bypass flags across all `8/8` runs & `48` logs, `0` `git_guard.py` / static / dynamic leaks, `E6` (`L228`), `0` `__pycache__`, `board.json == a05f88a2...`; formally abstains on scientific path (`E100-G1`). |
| Acoustician | `#1271` (`BLOCK: [A-PB2-B1..B2]`) | **`APPROVE`** | `#1275` | Verified `[A-PB2-B1]` (`delta_tilt_odd_db` hotfix `0b4e4004...`, `Contract 41` `abs_dodd = 0.35 < 16.53 dB`, live `05_bass` `ABS_DODD(30.08->9.31dB)` with `0` flip, honest `0/81` archived disclosure) and `[A-PB2-B2]` (`4/9` Table 3.2 rows fixed + tuning-blocked raw `#1` separated), `7/7` Phase-2 lock-ins, `05_bass` spectrogram verification, and Entry 136 priorities (`[A-PB2-N1..N3]`). |
| Mathematician | `#1269` (`BLOCK: [M-PB2-B1..B2]`) | **`APPROVE`** | `#1276` | Verified `[M-PB2-B1]` (`L70`), `[M-PB2-B2]` (`0b4e4004...`), live-executed `Contracts 39..42` + updated `Contract 41` (`PASS in 13.70 s`, `abs_dodd = 0.35 < 16.53 dB`), `100%` Report-to-JSON-to-raw parity (`NF = 0`, `32/32` 64-hex & `11/11` 40-hex SHAs), and all `[M-PB2-N1..N4]` precision disclosures (`+-1..2` stochasticity, zero-swap sim verdicts, `36.0 s` cap, net cumulative diff). |
| Perceiver | `#1268` (`BLOCK: [P-PB2-B1..B3]`) | **`APPROVE`** | `#1277` | Verified `[P-PB2-B1..B3]` closed (`4/9` Table 3.2 rows fixed, `0b4e4004...` + `42/42` + live `05_bass` sim, honest `3`-mechanism `§6.1` `e_timbre_dry_64` abstention diagnosis incl. `ref_wet` vs `ref_dry` query domain shift), firsthand visual + Split-Ear audit (`3` PNGs + `3` WAVs), and `[P-PB2-N1..N4]` capture (`36.0 s` cap, stereo-power Bark L1, `tun_r >= 0.40`). |

### Unanimous `4/4` Scientific Specialist Consensus for Entry 136 (`#1268..#1277`)
- **Hold Loop-1 `5-10` Commercial Master Scaling Freeze** strictly until `>= 1/2` validation songs (`not_fair_real`, `ordinary_toro`) clear `0`-bypass `23/23` Master QA.
- **Priority 1 (Zero-Retraining Diagnostics, Surgical Plumbing & Direct Catalog Indexing):** (a) Patch Stage C `calibrated_midi_map[tk]` handoff into `live_post_fx_workers.py` (`[Mu-PB2-N1]`), stereo-power `0.5*(P_L+P_R)` Bark L1 (`[P-PB2-N2]/[A-PB2-N1]`), reliable-tuning adoption gate (`tun_r >= 0.40`, `[P-PB2-N3]`), and deterministic `FX-Invert` seeding (`[M-PB2-N1]`); (b) add an octave-aware onset/decay fundamental-vs-overtone verifier for `B4` MIDI (`UNIVERSAL_MUSICAL_PRIORS.md` Layer 2) targeting `not_fair_real`'s `+10` `G7` extra-octave fails; and (c) run a controlled `ref_wet` vs. UVR `ref_dry` query ablation for `Step 3 e_timbre_dry_64` and build a direct `e_timbre_dry_64`-indexed expanded dry VST/SFZ catalog (removing the legacy `<= 8` shortlist bottleneck `[A-PB2-N2]`).
- **Priority 2 (Controlled `B4` Commercial-Stem Domain Adaptation in `R71-Branch-G`):** Train a separately versioned `B4-DA` / `B5` candidate (preserving byte-frozen `B4` `eb40b75e...` untouched) with BS-RoFormer separation bleed + `1.2-2.5 kHz` dark-LPF + rhythmic sidechain pumping + breathy low-SNR swell augmentations, gated by zero clean held-out regression before re-testing `ordinary_toro / 06_piano` & `08_synth_pad`.
- **Priority 3 (General Non-Melodic Drum Calibration):** Close `not_fair_real / 03_toms`'s remaining `4` flags (`-2.61 dB` mix-level, `0.365` onset corr, `[60-66 s]` rolling-4s, low-mid body vs. upper click + soft interstitial ghost hits) while keeping protected control `ordinary_toro / 03_toms` `100% PASS`.

