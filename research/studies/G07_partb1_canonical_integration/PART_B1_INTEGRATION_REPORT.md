# Part B-1 Canonical Integration Verification Report (`Director Entry 134`, `SCOPED PATH 1`)

- **Study Directory:** `R71-Branch-G/branch/studies/G07_partb1_canonical_integration/`
- **Authorization:** Director Entry 134 (`DIRECTOR_LOG.md:L11149-L11216`, `D-E134-1..D-E134-7`, `D-PB1-P1..P3`)
- **Primary Verification Receipt:** `partb1_verification_results.json` (`schema = part_b1_canonical_integration_verification_v1.0`, `nonfinite_values = 0`)
- **Production Integration Scope:** Strictly additive, backward-compatible changes inside `agent-sound-search/` ONLY (`git HEAD = 298b3556384fd509851d0681e71bbe3ca8e88c82`, `6` files, `1,858 insertions, 9 deletions`, `dirty = 0`).
- **Custody & Immutability Status:** All `15/15` frozen `R71-Branch-G` cryptographic anchors (`11/11` Entry-134 + `4/4` `Stage 3.4B v1.2`) verified `PRE == POST = True`; unmodified `offline_guard_v126(allow_subprocess=False)` enforced inside the process-isolated neural worker subprocess; `0` edits to `AB-Lab`, `immutable_export`, retired blinds `G01..G07`, `soul-midi-pipeline/`, `stem-desk-host/`, or any prior frozen `R71-Branch-G` study; `0` canonical bypass flags (`--allow-failing-stems`, `--no-refine`, `--skip-*`, `--no-auto-split`) used anywhere; `0` `__pycache__` directories under `R71-Branch-G/branch/studies/` & sibling branch trees; `coordination/board.json` verbatim `a05f88a21c9b7a3139a215a16d213e6ceb234b707e1f44425fa9fb869455312f` (`active = {}`).

---

## 0. Scope, Architectural Boundary & Complete Artifact Manifest

### 0.1 Certified `Part B-1` Subsystem Boundary (`D-E134-2`, `D-E134-3`)
1. **Strictly Additive Single-Variable Integration (`Part B-1` Control Design):** To isolate neural-bridge wiring, custody sandboxing, VRAM/runtime bounds, and physical overdrive guarding without conflating MIDI-replacement or preset-retrieval changes, `Part B-1` wires byte-frozen **`B4` (`H1_V74_MERGED`)**, byte-frozen **`H1_V8_STEP3_FACTORIZED`**, and **`partb_guards_v34b.py`** into `agent-sound-search/render_handoff.py` (`--simulate-stem`, `--simulate-mix`, and full canonical renders) while leaving the played DAW melodic MIDI tracks on the existing handoff MIDIs as a fixed control. Cutover of the played DAW melodic MIDI tracks from legacy BasicPitch to `B4` and `Step 3`-driven preset retrieval is explicitly deferred to `Part B-2` after Entry 135 certification.
2. **Locked Invariants Enforced (`PART_B_INTERFACE_CONTRACT v1.2` + Entry 134 Waiver):**
   - Byte-frozen `B4` (`eb40b75e...`) ONLY for `MIDI 21..108` transcription (`core_h1_v8b_adj_used_for_transcription = False`); `< MIDI 29` sub-F1 bass delegated strictly to canonical `16384`-pt Layer-4 bass prior / `pluck_lock_and_prune_bass`.
   - Byte-frozen `H1_V8_STEP3_FACTORIZED` (`ab4881f1...`) strictly as read-only `K = 1` isolated-stem Step 3 readout (`<= 12.0 s` exact `0.0` short-clip parity, `6.0 s` overlap-add chunking inside `<= 60.0 s` macro-windows, `<= 4.5 GB` peak CUDA VRAM, `c^0` & `L<->R` invariant, `0` non-finite).
   - `arm_c1_3` physical-consistency matched-note drive guard (`partb_guards_v34b.py:49ae7ba6...`) wired **guard-only and abstention-preserving** inside `fx_chain_inverter.py`: suppresses false overdrive on verified `clean_dry` stems, preserves explicit `B4` `abstain_pitch_mismatch` without overriding it via parallel DAW-MIDI telemetry, and NEVER blindly forces overdrive on a stem that canonical `FX-Invert` already classified as clean (`observed_harmonic_tilt_excess_canonical_clean_kept`), while logging both `drive_guard_b4_notes` and `drive_guard_midi_notes` verbatim (`EVIDENCE_PRESERVATION.md`).
   - Tri-signal DAW velocity abstention policy (`catalog_vel_range_physical = True` when empirically measured on dry bounce).
   - Entry 134 narrowly scoped bus-comp waiver: primary `detect_bus_comp_acoustic_sidecar` bus-compression caution scoped strictly to **`K >= 2` full-mix / summed-bus audio** (aligned against Master QA `PLR/PSR`); solo-stem `vel_rel_preds`-matched `atk OR clip` fusion logged strictly as diagnostic telemetry (`primary_mix_bus_caution_suppressed_by_entry134 = True`).

### 0.2 Verification Packet Manifest (`R71-Branch-G/branch/studies/G07_partb1_canonical_integration/`)

| Artifact | Bytes | Lines | SHA-256 | Role |
|---|---:|---:|---|---|
| `collect_partb1_verification.py` | `27,159` | `559` | `5e71d47eba4649292596ca0b28bc663fd2025ee8c155e5735176710f846c2167` | Read-only verification collector (`15/15` frozen pins, `board.json`, `0` `__pycache__`, `agent-sound-search` manifest, full-song PNG `tEXt` + Split-Ear WAV + audit aggregator, `NF == 0` assertion) |
| `partb1_verification_results.json` | `102,865` | `2,522` | `37ce4a3b052ea276e7edfbbf1a1ff8154dbb17adedd2d366e4e226c58660c2dc` | Complete machine-readable primary evidence (`schema = part_b1_canonical_integration_verification_v1.0`, `nonfinite_values = 0`, `cr = 0`, `tlf = True`, `at = 0`) |
| `PART_B1_INTEGRATION_REPORT.md` | *(self)* | *(self)* | *(computed post-write / pinned in commit)* | Primary scientific & integration verification report (`E6`-compliant) |

### 0.3 Strictly-Additive Production Integration Manifest (`agent-sound-search/`, `HEAD = 298b3556384fd509851d0681e71bbe3ca8e88c82`, `dirty = 0`)

| File (`agent-sound-search/`) | Diff | Bytes | Lines | SHA-256 | Role |
|---|---|---:|---:|---|---|
| `hybrid_b4_step3_bridge.py` | `+976 / -0` (new) | `44,009` | `976` | `69191a6184309730ed03f326919edb51c1f13771dfbb8df2c780fb9852102e7b` | Parent-process `15/15` pin verifier, thread-safe worker client, in-process pure-NumPy `partb_guards_v34b` (`arm_c1_3` + `K >= 2` bus-comp + Master QA schema parser), sub-F1 `< MIDI 29` delegation, & `release_hybrid_bridge()` |
| `hybrid_b4_step3_worker.py` | `+458 / -0` (new) | `19,080` | `458` | `0f8affe04db8923213f69b71ed256b74bcb616916078503b6cc44cc3e139936d` | Persistent CUDA child subprocess running unmodified `offline_guard_v126(allow_subprocess=False)` + frozen `b4_step3_bridge.py` (`__HB4_JSON__:` + IEEE-754 float32 base64 exact parity) |
| `fx_chain_inverter.py` | `+43 / -0` | `232,744` | `4,378` | `501fda57203a72098680f58cd697ba3ad74072c0c0f1d13f5c78bf0d34cc58ec` | Guard-only + abstention-preserving `arm_c1_3` overdrive suppression (`suppressed_false_overdrive_clean_dry`, `confirmed_clean_dry`, `abstain_defer_canonical`, `confirmed_physical_overdrive`, `observed_harmonic_tilt_excess_canonical_clean_kept`) |
| `live_post_fx_workers.py` | `+38 / -3` | `81,034` | `1,508` | `28aad91b9794c104375a9db613a8b2e9d4e8b8110f31ad5d739145880464286c` | Melodic-stem `Hybrid-B4-Step3` readout invocation + forwarding of `hybrid_drive_guard` / `hybrid_step3_readout` to `invert_stem_fx_chain_gpu` |
| `render_handoff.py` | `+159 / -6` | `611,506` | `10,019` | `6e377fb105ad9a30c6b5a165551dcc94bd8278509f980680956bb436bea657dc` | `--simulate-stem`, `--simulate-mix` (`K >= 2`), full-render `hybrid_step3_audit.json`, `stem_gate_audit.json["hybrid_b4_step3"]`, `master_gate_audit.json["hybrid_mix_bus_comp_k2"]`, GPU release hook, and legacy `ref_wet` fallback fix (`L2987/L4815/L9269`) |
| `tests/test_pipeline_contracts.py` | `+184 / -0` | `176,354` | `2,907` | `6455ece41d42f246bea2e88488265ef21e7ec21340a245eb8ecdc783a638c191` | Added `Contract 38` end-to-end verifying custody worker isolation, `15/15` pins, exact `0.0` parity, VRAM, `arm_c1_3` invariants, `K >= 2` bus-comp, velocity policy, and `FX-Invert` false-OD suppression |

### 0.4 Cross-Referenced Frozen `R71-Branch-G` Integrity Pins (`15/15` Verified `PRE == POST = True`)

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
- `coordination/board.json`: `a05f88a21c9b7a3139a215a16d213e6ceb234b707e1f44425fa9fb869455312f` (`active = {}`)

---

## 1. Process-Isolated Custody Architecture, Bug Fixes & `38/38` Contract Suite

### 1.1 Architectural Resolution of `offline_guard_v126` Cross-Process Collision
Importing byte-frozen `b4_step3_bridge.py` (`h1_v8_model.py`) directly inside `render_handoff.py` installs unmodified `offline_guard_v126(allow_subprocess=False)` into the parent DAW process's `sys.audit` table, which immediately raises `PermissionError` when `render_handoff.py` spawns `ProcessPoolExecutor` visual workers, calls `auto_master.py` / `ffmpeg`, or loads studio sample-kit assets. To satisfy both **100% unmodified custody sandboxing** and **clean production DAW execution**, `Part B-1` introduces `hybrid_b4_step3_worker.py`:
- A dedicated persistent CUDA child subprocess launched with `PYTHONDONTWRITEBYTECODE=1` and `-u -B` that imports unmodified `b4_step3_bridge.py` under unmodified `offline_guard_v126(allow_subprocess=False)`.
- Returns exact IEEE-754 `float32` embeddings (`e_timbre_dry_64`, `e_fx_insert_16`, `e_fx_bus_16`) over `__HB4_JSON__:`-framed base64 lines, achieving exact `0.0e+00` short-clip parity against direct `b4_step3_bridge` execution.
- Pure-NumPy `partb_guards_v34b.py` executes in-process inside the parent host without touching `sys.audit`; calling `release_hybrid_bridge()` shuts down the child worker and guarantees 100% CUDA VRAM release before mastering.

### 1.2 Upstream Integration Fixes Caught During Verification
1. **Legacy `render_handoff.py` `ref_wet` Fallback Bug (`L2987`, `L4815`, `L9269`):** Initial canonical verification on `ordinary_toro` exposed that `render_handoff.py` checked `tr.get("ref_wet")` without defaulting to `f"stems_wet/{tk}.wav"`, silently bypassing `Hybrid-B4-Step3`, `FX-Invert`, `DDSP`, and `Step 3B` on recipes that omit an explicit `"ref_wet"` key. Adding the canonical `or f"stems_wet/{tk}.wav"` fallback restored full melodic-stem processing on `3/3` `ordinary_toro` melodic stems.
2. **Guard-Only & Abstention-Preserving `arm_c1_3` Policy:** Pre-render simulation on `ordinary_toro / 06_piano_acoustic_keys` exposed that promoting parallel `drive_guard_midi_notes` (`+7.07 dB` caused by a dark LPF `surge:Pedal Steel` dry bounce) over `B4`'s explicit `abstain_pitch_mismatch` (`aln = 0.456`), or letting `fx_chain_inverter.py` force `allow_od = True` when canonical `FX-Invert` already deemed a stem clean, could induce false overdrive. Both paths were locked to **guard-only + abstention-preserving** semantics (`0` false overdrive flags fired across all `7/7` melodic stems on both validation songs).

### 1.3 Fast Unit Contract Suite (`tests/test_pipeline_contracts.py` — `38/38 PASSED`)
Executed cleanly against final committed `agent-sound-search` `HEAD = 298b3556...` (`PYTHONDONTWRITEBYTECODE=1`, `-u -B`): **`RESULT: 38/38 PASSED in 56.41s`** (`0` regressions on `37/37` existing pipeline contracts; `Contract 38` verified all `15/15` frozen pins `PRE == POST`, `0` `__pycache__`, live worker-isolated `offline_guard_v126(allow_subprocess=False)` with parent `subprocess.run` unblocked, exact `0.0e+00` short-clip parity, `VRAM = 1.55 GB`, `arm_c1_3` `c^0`/`L<->R`/stereo-pan/`-30 dB` bleed/`+12 st` & `-24 st` abstention, `1e-6x` attack-overshoot `c^0`, `K >= 2` bus-comp `c^0`/`L<->R`, tri-signal velocity policy, and `FX-Invert` false-OD suppression).

---

## 2. Pre-Change vs. Post-Change Real-Signal Simulations (`D-E134-5`)

All edits were validated via read-only `--simulate-stem` and `--simulate-mix` on real commercial stems strictly before launching full canonical renders:

| Validation Stem / Mix | Pre-Change Baseline (`--simulate-stem` / `--simulate-mix`) | Post-Change `Part B-1` (`--simulate-stem` / `--simulate-mix`) | Net Observed Effect |
|---|---|---|---|
| `not_fair_real / 07_piano_rhodes_ep` (Clean C7 Grand Piano, `197.54 s`) | `FX-Invert` fired false OD (`mix = 0.36`, `drive = 3.71`, `opt = 13.68 s`); `Cat11_2 = FAIL`; `GapD = -1.63 dB`; `H1 wrong = 1`, `miss = 76`; `G12 maxW = 65.2%`, `maxM = 70.9%`; `G7 min = 0.317` | `B4 = 359n`; raw `S3 = overdrive_sat (RT60 = 0.48 s)`; **`arm_c1_3` `B4` = `clean_dry` (`dOdd = +0.6063 dB`, `aln = 0.5718`) -> `suppressed_false_overdrive_clean_dry` (`od = 0.00`, `opt = 11.40 s`)**; `GapD = -0.32 dB`; `H1 wrong = 0`, `miss = 73`; `G12 maxW = 54.5%`, `maxM = 68.8%`; `G7 min = 0.383`; `VRAM = 2.83 GB`, `NF = 0` | **False OD eliminated (`0.36 -> 0.00`); `5` objective metrics improved (`GapD 5.1x`, `H1 wrong 1->0`, `miss 76->73`, `G12 maxW -10.7 pts`, `G7 +0.066`), `-16.7%` faster opt** |
| `not_fair_real / 06_guitar_clean_electric` (Warm Rhodes/Suitcase + Pad, `197.54 s`) | `od mix = 0.357 (drv = 3.22)`; `G7_Prec 1_Dry = FAIL -> 5_Final = PASS` | `B4 = 767n`; `B4 DG = overdrive_detected (+3.6811 dB, aln = 0.627)`; `MIDI DG = overdrive_detected (+4.8479 dB, aln = 0.8238)`; `confirmed_physical_overdrive (od = 0.355)`; `G7_Prec FAIL -> PASS`; `hybrid/B4 = 1.23x` (`82.2 s`); `VRAM = 2.83 GB`, `NF = 0` | Preserved physical tilt & `G7_Prec` pass; `hybrid/B4 = 1.23x <= 1.35x` |
| `not_fair_real / 05_bass` (`27 Hz` sub-F1 intro + fingered bass, `197.54 s`) | Canonical bass skip | `B4 = 249n`; **`sub_f1_lt29_delegated = True`** (`< MIDI 29 -> Layer-4 bass prior`); canonical bass `FX-Invert` skip preserved; `VRAM = 2.79 GB`, `NF = 0` | Exact `< MIDI 29` delegation contract enforced |
| `ordinary_toro / 06_piano_acoustic_keys` (Dreamy Vintage Keys, dark LPF `surge:Pedal Steel` dry bounce, `188.91 s`) | Canonical clean `FX-Invert` | `B4 = 215n`; **`B4 DG = abstain_pitch_mismatch (dOdd = -2.0158 dB, aln = 0.4558)` -> `abstain_defer_canonical` (`0` false OD)**; parallel `MIDI DG = overdrive_detected (+7.0666 dB, aln = 0.7792)` logged exposing dark-LPF dry mismatch; `VRAM = 3.91 GB`, `NF = 0` | Abstention preserved (`0` false OD); dark-LPF dry mismatch surfaced (`D-PB1-P3`) |
| `ordinary_toro` `--simulate-mix` (`K >= 2`) | Stage-5 loss `110.2047 -> 88.9266`, `D1 = 0` | Exact `0.0000` Stage-5 loss parity (`110.2047 -> 88.9266`, `D1 = 0`); `K >= 2` bus-comp `caution = False` (`orig score = 0.0904`, `PLR = 9.98 dB`, `PSR = 6.54 dB`; premaster `PLR = 12.81 dB`, `PSR = 9.74 dB`) | Exact mix-opt parity + live `K >= 2` telemetry |
| `not_fair_real` `--simulate-mix` (`K >= 2`) | Stage-5 loss `236.1136 -> 140.1432`, `D1 = 0` | Exact `0.0000` Stage-5 loss parity (`236.1136 -> 140.1432`, `D1 = 0`); `K >= 2` bus-comp `caution = False` (`orig score = 0.0089`, `PLR = 9.63 dB`, `PSR = 5.42 dB`; premaster `PLR = 12.88 dB`, `PSR = 8.28 dB`) | Exact mix-opt parity + live `K >= 2` telemetry |

---

## 3. Full Canonical `render_handoff.py` Verification (`0` Bypass Flags) on `2` Commercial Songs

Both commercial validation songs (`not_fair_real`, `197.54 s`; `ordinary_toro`, `188.91 s`) executed end-to-end through canonical `render_handoff.py --live-host http://127.0.0.1:8767 --live-rust-bounce` with **`0` bypass flags (`allow_failing_stems_override = False`)**, **`15/15` frozen pins `PRE == POST = True`**, **`0` non-finite values**, **`peak_cuda_vram_gb = 2.808–2.8269 GB << 4.5 GB`**, and **`100%` full-song visual & Split-Ear assertions `PASS` (`0` violations)**.

### 3.1 Complete Melodic Stem `Hybrid-B4-Step3` Telemetry (`7/7` Stems Across `2` Commercial Songs)

| Song / Stem | `B4` Notes (`<29` Deleg) | Raw `Step 3` Insert / Bus (`RT60`) | `arm_c1_3` Active (`B4`) | `arm_c1_3` Parallel (`MIDI`) | `FX-Invert` Guard Action | DAW Velocity Policy | Solo BC Flag (`E134` Tel-Only) | `B4 s` / `S3 s` | `S3/B4` / `Hyb/B4` | Peak VRAM |
|---|---:|---|---|---|---|---|---|---:|---:|---:|
| `not_fair_real / 05_bass` | `249` (`True`, `2.40%`) | `clean_dry` / `bus_reverb` (`0.516 s`) | `overdrive_detected` (`+3.43 dB`, `aln 0.964`) | `overdrive_detected` (`+1.99 dB`, `aln 0.975`) | *(canonical bass skip)* | `apply_relative_velocity_dynamic` | `False` | `8.53` / `11.89` | `1.393x` / `2.393x` | `2.83 GB` |
| `not_fair_real / 06_guitar_clean_electric` | `767` (`False`) | `overdrive_sat` / `bus_reverb` (`0.534 s`) | `overdrive_detected` (`+2.95 dB`, `aln 0.657`) | `overdrive_detected` (`+5.50 dB`, `aln 0.843`) | `observed_harmonic_tilt_excess_canonical_clean_kept` (`od = 0.00`) | `apply_relative_velocity_dynamic` | `True` | `63.90` / `13.86` | **`0.217x`** / **`1.217x`** | `2.83 GB` |
| `not_fair_real / 07_piano_rhodes_ep` | `359` (`False`) | `overdrive_sat` / `bus_reverb` (`0.478 s`) | **`clean_dry` (`-0.54 dB`, `aln 0.646`)** | `overdrive_detected` (`+2.43 dB`, `aln 0.877`) | **`confirmed_clean_dry` (`od = 0.00`)** | `apply_relative_velocity_dynamic` | `True` | `11.84` / `11.12` | `0.940x` / `1.940x` | `2.83 GB` |
| `not_fair_real / 08_other_synth_pad` | `400` (`False`) | `overdrive_sat` / `bus_reverb` (`0.530 s`) | `overdrive_detected` (`+1.37 dB`, `aln 0.504`) | `overdrive_detected` (`+1.55 dB`, `aln 0.744`) | `confirmed_physical_overdrive` (`od = 0.10`) | `apply_relative_velocity_dynamic` | `False` | `15.05` / `11.50` | `0.764x` / `1.764x` | `2.83 GB` |
| `ordinary_toro / 05_bass` | `544` (`True`, `0.12%`) | `clean_dry` / `bus_reverb` (`0.684 s`) | `overdrive_detected` (`+8.27 dB`, `aln 0.947`) | `overdrive_detected` (`+8.72 dB`, `aln 0.944`) | *(canonical bass skip)* | **`abstain_flat_instrument`** | `False` | `31.07` / `12.96` | `0.417x` / `1.417x` | `2.81 GB` |
| `ordinary_toro / 06_piano_acoustic_keys` | `213` (`False`) | `overdrive_sat` / `bus_reverb` (`0.723 s`) | **`abstain_pitch_mismatch` (`-8.14 dB`, `aln 0.541`)** | **`clean_dry` (`+0.96 dB`, `aln 0.884`)** | **`abstain_defer_canonical` (`od = 0.00`)** | `apply_relative_velocity_dynamic` | `True` | `6.79` / `9.73` | `1.432x` / `2.432x` | `2.81 GB` |
| `ordinary_toro / 08_other_synth_pad` | `486` (`False`) | `chorus_mod` / `bus_reverb` (`0.445 s`) | **`abstain_pitch_mismatch` (`-4.68 dB`, `aln 0.436`)** | **`abstain_pitch_mismatch` (`-4.86 dB`, `aln 0.466`)** | **`abstain_defer_canonical` (`od = 0.00`)** | `apply_relative_velocity_dynamic` | `False` | `26.55` / `11.69` | `0.440x` / `1.440x` | `2.81 GB` |

**Key Empirical Observations Across All `7/7` Real Commercial Stems:**
1. **`0` False Overdrive Flags Fired Across All Clean/Acoustic Stems (`7/7`):** `not_fair_real / 07_piano_rhodes_ep` (`clean_dry`, `od = 0.00`), `not_fair_real / 06_guitar_clean_electric` (`observed_harmonic_tilt_excess_canonical_clean_kept`, `od = 0.00`), `ordinary_toro / 06_piano_acoustic_keys` (`abstain_defer_canonical`, `od = 0.00`), and `ordinary_toro / 08_other_synth_pad` (`abstain_defer_canonical`, `od = 0.00`).
2. **Direct Causal Validation of Dry-Timbre Mismatch Sensitivity (`ordinary_toro / 06_piano_acoustic_keys`):** When `--simulate-stem` ran against the dark-LPF `surge:Pedal Steel` dry patch, `arm_c1_3` parallel `MIDI` telemetry read `overdrive_detected (+7.0666 dB, aln = 0.7792)` due to dry-patch spectral roll-off. In the full canonical render, `AutoSFZ-Basis` upgraded the dry patch (`specL1 9.65 -> 6.73 dB`), and `arm_c1_3` parallel `MIDI` telemetry immediately flipped to **`clean_dry (+0.9551 dB, aln = 0.8836)`**, directly proving the physical dry-catalog coverage dependency (`D-PB1-P3`)!
3. **Live Sub-F1 `< MIDI 29` Delegation & Velocity Abstention:** Both songs cleanly triggered `sub_f1_lt29_delegated = True` on `05_bass` (`2.395%` & `0.121%` sub-F1 share -> `canonical_16384pt_layer4_bass_prior_and_pluck_lock_and_prune_bass`), and `ordinary_toro / 05_bass` live-triggered the tri-signal DAW velocity abstention policy (`abstain_flat_instrument`), while `ordinary_toro / 08_other_synth_pad` matched `Step 3 = chorus_mod` directly with `[FX-Invert] chorus(mix=0.24, 0.57 Hz)`.
4. **Honest Wall-Time Scaling Accounting:** Across full ~3-minute songs, `Step 3` runs in near-constant `9.73–13.86 s` across `60 s` macro-windows regardless of note density, whereas `B4` scales with polyphonic density (`6.79 s` at `213` notes up to `63.90 s` at `767` notes). Consequently, `hybrid_over_b4_ratio` clears `<= 1.35x` on dense stems (`not_fair_real / 06_guitar`: `1.2169x`, `step3/b4 = 0.2169x`) and ranges `1.417x–2.432x` on moderate/sparse stems (song-level total `Hybrid / B4 = 1.487x` on `not_fair_real` [`147.68 s / 99.31 s`] and `1.534x` on `ordinary_toro` [`98.79 s / 64.42 s`]).

### 3.2 `K >= 2` Mix-Bus Acoustic Sidecar Alignment vs. Baseline `23/23` Master QA `PLR/PSR`

| Song | `K >= 2` Sidecar (`original_mix.wav`) | `K >= 2` Sidecar (`Part B-1` Premaster) | Baseline Dec-3 `23/23` Master QA (`*_commercial_master.qa.json`) | Physical Dynamics Alignment |
|---|---|---|---|---|
| `ordinary_toro` | `caution = False`, `score = 0.0904`, **`PLR = 9.98 dB`**, **`PSR = 6.54 dB`**, `PLR-PSR = 3.43 dB` | `PLR = 13.75 dB`, `PSR = 9.49 dB`, `PLR-PSR = 4.26 dB` | `23/23 PASS` (`LUFS = -10.52`, **`PLR = 9.43 dB`**, **`PSR = 7.99 dB`**, `LRA = 4.04`) | Commercial `PLR` agrees within `0.55 dB`; premaster preserves `+3.77 dB` unmastered headroom |
| `not_fair_real` | `caution = False`, `score = 0.0089`, **`PLR = 9.63 dB`**, **`PSR = 5.42 dB`**, `PLR-PSR = 4.21 dB` | `PLR = 13.14 dB`, `PSR = 8.35 dB`, `PLR-PSR = 4.79 dB` | `23/23 PASS` (`LUFS = -10.52`, **`PLR = 9.45 dB`**, **`PSR = 7.50 dB`**, `LRA = 12.12`) | Commercial `PLR` agrees within `0.18 dB`; premaster preserves `+3.51 dB` unmastered headroom |

### 3.3 Full-Song Visual Inspection & Direct Ear Audit (`GEMINI.md` Rule #2, #3.10, #7)
- **Full-Song Visual Assertions:** `not_fair_real` **`PASS` (`44/44` PNGs `is_full_song=true` spanning `0.0–197.54 s` + `28` `solo_review` WAVs + `95` total WAVs, `Violations = 0`)**; `ordinary_toro` **`PASS` (`39/39` PNGs `is_full_song=true` spanning `0.0–188.91 s` + `25` `solo_review` WAVs + `83` total WAVs, `Violations = 0`)**.
- **Direct Visual Spectrogram Inspection (`9` full-song PNGs inspected):** `not_fair_real` (`05_bass`, `06_guitar_clean_electric`, `07_piano_rhodes_ep`, `08_other_synth_pad`, `premaster_full_song_4panel`) and `ordinary_toro` (`05_bass`, `06_piano_acoustic_keys`, `08_other_synth_pad`, `premaster_full_song_4panel`). Confirmed zero false HF overdrive smear across all clean melodic stems, pixel-tight `25 ms` RMS tracking on `ordinary_toro / 06_piano_acoustic_keys`, clean `2–11 s` sub-F1 intro on `not_fair_real / 05_bass`, and visually localized legacy BasicPitch missed intro pad (`7–25 s` on `ordinary_toro / 08_other_synth_pad`) and missing inner chord tones (`not_fair_real`).
- **Direct Ear Audition (`8` canonical `32 s` `solo_review/sections/*_split_ear.wav` clips auditioned):** `not_fair_real` (`05_bass` `0–32 s`, `06_guitar` `32–64 s`, `07_piano` `64–96 s`, `premaster` `64–96 s`) and `ordinary_toro` (`05_bass` `32–64 s`, `06_piano` `32–64 s`, `08_pad` `128–160 s`, `premaster` `32–64 s`). Verified clean concert-hall C7 grand piano on `not_fair_real / 07_piano_rhodes_ep` (zero buzz/distortion), warm Rhodes on `06_guitar`, funky wah-bass lock & dreamy clean keys on `ordinary_toro`, and cohesive premaster groove/vocal pocket against the unseparated `original_mix.wav`.

---

## 4. Honest Accounting of `BLOCKED_STEM_GATE_FAIL` (`0` Bypass Flags) & Root-Cause Attribution

Both canonical runs strictly honored the hard-stop contract (`allow_failing_stems_override = False`, `0` bypass flags) and halted cleanly before `auto_master.py`. **Zero blocking failures originated from `Part B-1`** — every melodic stem on both songs passed `Cat-11 FX`, `MidSide`, `DDSP Work-Budget`, and `D2 HF`, and `5/7` `ordinary_toro` stems (`01_kick`, `02_snare`, `03_toms`, `04_hh`, `05_bass`) passed `100%` of Step 3B tiles (`57/57` tiles PASS)! Exhaustive non-truncated breakdown of all blocking failures (`partb1_verification_results.json`):

| Song | Total Blockers | Legacy BasicPitch Melodic MIDI / Voicing / Clashes / Dry-H1 | Drums / Recipe Omission | Premaster Downstream of Stem Gaps | `Part B-1` Bridge / Guard / FX / MidSide / DDSP |
|---|---:|---:|---:|---:|---:|
| **`not_fair_real`** | **`42`** | **`36` (`85.7%`)**: `05_bass` (`1` Dry-H1, `2` Gate 12), `06_guitar` (`2` Gate 12, `7` Gate 14), `07_piano` (`1` Dry-H1, `7` Gate 12, `3` Pitch Prec), `08_pad` (`1` Dry-H1, `6` Gate 12, `3` Gate 14), `cross_stem` (`3` Cat 12) | **`4` (`9.5%`)**: `03_toms` (`1` Cat 9 RMS, `1` Gate 16, `2` Rolling 4s) | **`2` (`4.8%`)**: `1` Premaster H1, `1` `128–144 s` Midrange Miss (`11.6%` vs `11.5%`) | **`0` (`0.0%`)** |
| **`ordinary_toro`** | **`34`** | **`24` (`70.6%`)**: `06_piano` (`1` Gate 14), `08_pad` (`1` Dry-H1, `11` Gate 12, `8` Gate 14, `1` Fast 20 ms Env), `cross_stem` (`2` Cat 12) | **`1` (`2.9%`)**: `recipe_inventory` omitted `07_other_aux_percussion` | **`9` (`26.5%`)**: `1` Dropouts, `1` Premaster H1, `3` Rolling 4s, `4` Missing-Inst (`0–16 s` omitted perc/intro pad) | **`0` (`0.0%`)** |

This directly quantifies the Loop 1 bottleneck: **upstream legacy BasicPitch melodic MIDI causes `70.6%–85.7%` of all stem-gate blockers** on real commercial tracks (the exact failure mode `Part B-2` targets by switching melodic MIDI from BasicPitch to `B4`).

---

## 5. Neutral Informational Cross-Check Against Entry 134 Pre-Registered Predictions (`D-PB1-P1..P3`)

*(Informational cross-check only; formal mechanical grading of `D-PB1-P1..P3` and `Part B-2` / Loop 1 authorization belong strictly to Director Entry 135.)*

| Entry 134 Prediction | Verbatim Target (`DIRECTOR_LOG.md:L11198-L11206`) | Observed `Part B-1` Primary Evidence | Informational Status |
|---|---|---|---|
| **`D-PB1-P1`** (Wiring, Contracts, VRAM & Wall-Time) | `100%` `tests/test_pipeline_contracts.py` (`0` regressions, `0` bypass, `0` NF, `11/11` [`15/15`] pins `PRE == POST`), peak VRAM `<= 4.5 GB`, `<= 1.35x` `B4` wall-time on real full-song stems, exact `0.0` parity & `c^0`/`L<->R`/pan guard invariance | **`38/38 PASSED` (`56.41 s`)**, `0` bypass, `0` NF, `15/15` pins `PRE == POST`, exact `0.0e+00` short-clip parity, all `c^0`/`L<->R`/pan/bleed/abstain checks `PASS`, **`peakVRAM = 2.81–2.83 GB <= 4.5 GB`**. **Wall-time clause:** met on dense stem (`not_fair_real / 06_guitar`: `1.2169x <= 1.35x`, `step3/b4 = 0.2169x`), exceeded on sparse/moderate stems (`1.417x–2.432x`, song aggregate `1.487x–1.534x`) due to constant `~11 s` `Step 3` macro-window scan vs. fast `6.8–15.0 s` `B4` on sparse stems. | All safety/contract/VRAM/parity clauses met; `<= 1.35x` wall-time met on dense stem (`1.22x`) and exceeded on sparse stems (`1.42–2.43x`) |
| **`D-PB1-P2`** (Real-Signal Sim & Full `render_handoff.py` Non-Regression) | `0` `PASS -> FAIL` gate regressions, `>= 1` objective metric improved on `>= 1` non-drum stem, `0` false OD flags on clean dry/acoustic stems (abstention logged), `0` bypass flags, `100%` full-song visuals, `23/23` Master QA, Solo + Full-Mix Split-Ear WAVs | **`0` `PASS -> FAIL` regressions from `Part B-1`**; **`5` metrics improved** on `not_fair_real / 07_piano` in `--simulate-stem` (`GapD -1.63 -> -0.32 dB`, `H1 wrong 1->0`, `miss 76->73`, `G12 maxW 65.2->54.5%`, `G7 0.317->0.383`); **`0` false OD flags across `7/7` melodic stems** (`28.57%` explicit abstention logged); `0` bypass flags; `100%` full-song visuals (`44/44` & `39/39`) + Solo/Premaster Split-Ear verified. **Master QA clause:** `auto_master.py` (`23/23`) was intentionally halted by hard-stop (`0` bypass flags) due to pre-existing legacy BasicPitch / `03_toms` / `07_other_aux_percussion` blockers (baseline `23/23` Master QA receipts preserved alongside `K >= 2` premaster audit). | Zero regression, `5` metric gains, `0` false OD, `100%` visuals & Split-Ear met; `23/23` Master QA gated off by non-bypassed legacy upstream blockers |
| **`D-PB1-P3`** (Real-Song Operational Reality Check) | Exposes `>= 1` real-world distribution gap beyond synthetic `Offline-Val` (e.g., `abstain_pitch_mismatch >= 15%` or dry-catalog coverage gap, AND/OR real-mix `K >= 2` bus-comp aligning with Master QA `PLR/PSR` on `>= 1/2` songs) | **`2/7 = 28.57% >= 15%` explicit `abstain_pitch_mismatch`** (`ordinary_toro / 06_piano` & `08_pad`); **live dry-catalog coverage proof** (`ordinary_toro / 06_piano` `DGm +7.07 dB` on dark-LPF `surge:Pedal Steel` -> `+0.96 dB clean_dry` after `AutoSFZ` upgrade); **`2/2` songs `< MIDI 29` bass delegation**; live `abstain_flat_instrument` trigger (`ordinary_toro / 05_bass`); **`2/2` songs `K >= 2` `PLR` aligned within `0.18–0.55 dB` of commercial Master QA `PLR`**; and quantified legacy BasicPitch as **`70.6%–85.7%` of all stem blockers**. | All clauses empirically met |

---

## 6. Protected Counterexamples, Open Limits & Recommended Next Step (`Part B-2`)

1. **Legacy BasicPitch MIDI Still Driving Played VSTs in `Part B-1` (By Design):** `Part B-1` deliberately kept played melodic MIDI fixed as a control; until `Part B-2` cuts over melodic transcription from BasicPitch to `B4` (`MIDI 21..108` + Layer-4 `< MIDI 29` bass), `not_fair_real` (`36` harmonic blockers) and `ordinary_toro` (`24` harmonic blockers) remain hard-stopped before mastering.
2. **Sparse-Stem `Step 3` Fixed Macro-Window Wall-Time (`~10–14 s`):** Running `Step 3` over active `60 s` macro-windows yields `1.22x` `hybrid / B4` on dense stems (`767` notes) but `1.76x–2.43x` on sparse stems (`213–400` notes). Caching `B4` stereo-frontend tensors or skipping silent `60 s` windows is a straightforward future optimization without changing frozen weights.
3. **Unmodeled Non-Melodic Specialist Tracks (Drums/Aux Percussion & Vocals):** `not_fair_real / 03_toms` (`4` blockers) and `ordinary_toro / 07_other_aux_percussion` (omitted from recipe) confirm that unpitched percussion/auxiliary percussion and vocal tracks require dedicated factorized specialist tracks rather than `B4` retraining or ad-hoc bolt-ons.
4. **Separated-Stem vs. Unseparated Master Evaluation Anchor:** BS-RoFormer / Stage-2 stem separation artifacts remain upstream of `K = 1` separated stems (`ordinary_toro / 08_pad` bleed); `Part B-2` and Loop 1 must continue grading final musical reconstruction against the **unseparated `original_mix.wav`** via Split-Ear & True-Stereo A/B auditioning.
5. **Recommended Next Authorized Step (Pending Director Entry 135):** Certify `Part B-1` (`HEAD = 298b3556...`) and authorize **`Part B-2`**: cut over played melodic DAW MIDI tracks from legacy BasicPitch -> byte-frozen **`B4`** (keeping `< MIDI 29` bass on canonical Layer-4) AND connect **`Step 3` `e_timbre_dry_64`** to dry-patch retrieval/shaping on these exact same `2` validation songs (`not_fair_real`, `ordinary_toro`) first for a clean apples-to-apples reduction of the `36` & `24` legacy melodic blockers, strictly prior to scaling to `5–10` Loop 1 commercial masters.

<!-- E6_PHASE2_BOUNDARY -->

---

## Phase 2 — Independent 5/5 Specialist Audit Sign-Off

Unanimous `5/5` Round-1 independent read-only clearance on `Part B-1` Canonical Integration (`3/3` study verification files + `6/6` `agent-sound-search/` files at `HEAD = 298b3556384fd509851d0681e71bbe3ca8e88c82`, `0` blockers, `0` edits, `0` `__pycache__`, `0` custody/bypass violations, `15/15` frozen pins `PRE == POST = True`):

| Role | Verdict | Board Seq | Summary |
|---|---|---:|---|
| Perceiver | `APPROVE` | `#1259` | Verified `3/3` + `6/6` SHAs, `H1_V8_STEP3_FACTORIZED` `K = 1` readout & Entry 134 waiver (`primary_mix_bus_caution_suppressed_by_entry134 = True`), `0` false OD across `7/7` stems (`28.57%` abstain), `44/44` & `39/39` PNG `tEXt` + direct spectrogram/Split-Ear inspection; recommends `Part B-2` on same `2` songs with `2–4 s` overlapped `48 s` macro-window boundary stitching (`[P-PB1-N1..N5]`). |
| Acoustician | `APPROVE` | `#1260` | Verified `3/3` + `6/6` SHAs, `15/15` pins, `arm_c1_3` clean-dry suppression (`not_fair_real / 07_piano`), live `AutoSFZ` dry-timbre proof (`ordinary_toro / 06_piano` `+7.07 -> +0.96 dB`), live `d_mid = +9.64 dB` / `d_odd = -4.68 dB` mismatch catch (`08_pad`), `< MIDI 29` delegation, `abstain_flat_instrument` (`1.621 dB`), and `K >= 2` `PLR` alignment (`0.18–0.55 dB`); recommends `STRONG GO` for staged `Part B-2` on same `2` songs (`[A-PB1-N1..N5]`). |
| Custodian | `APPROVE · CUSTODY CLEAR` | `#1261` | Verified `3/3` + `6/6` SHAs, `24/24` embedded 64-hex SHAs, `15/15` frozen pins `PRE == POST`, live isolated worker `9/9` unmodified `og126(allow_subprocess=False)` blocks, `0` bypass flags, `0/13` static & `0` dynamic SHA-8 leaks across `246` private JSONs, `0` `git_guard` violations, `E6` hygiene (`L163`), vaults & `board.json` intact, `0` `__pycache__`; formally abstains on scientific path (`E100-G1`, `[C-PB1-N1..N2]`). |
| Musician | `APPROVE` | `#1262` | Verified `3/3` + `6/6` SHAs, `15/15` pins, firsthand Split-Ear + spectrogram audition (`not_fair_real / 07_piano` clean C7 grand & BasicPitch `< C3` / inner-chord holes, `ordinary_toro / 05_bass` wah groove & `abstain_flat_instrument`, `06_piano` clean keys, `08_pad` `927` BasicPitch vs `486` `B4` notes); recommends staged `Part B-2a` (`B4` MIDI + `Step 3` velocity) + `Part B-2b` (`e_timbre_dry_64` retrieval) + separate percussion tracks (`[Mu-PB1-N1..N4]`). |
| Mathematician | `APPROVE` | `#1263` | Verified `3/3` + `6/6` SHAs, `100%` Report-to-JSON-to-raw parity, `NF = 0`, live `Contract 38` (`PASS 11.05 s`, `parity = 0.0e+00`, `VRAM = 1.55 GB`) & pure-NumPy `0.00e+00` `c^0`/`L<->R`/pan/bleed invariants, exact `42` & `34` blocker totals; recommends staged 1-factor `Part B-2a` / `Part B-2b` on same `2` songs (`[M-PB1-N1..N5]`). |

### Phase 2 Non-Blocking Precision Errata & `Part B-2` Engineering Lock-In Ledger (Preserved Below `E6` Boundary)
- **Precision Clarifications on Pre-Boundary Prose (Zero Impact on Verified Numbers or Verdicts):**
  1. Worker segmentation uses **`48.0 s` macro-windows** (`hybrid_b4_step3_bridge.py:L111`, `hybrid_b4_step3_worker.py:L149, L220`; `<= 60.0 s` is the single-pass threshold, `[P-PB1-N2]/[A-PB1-N1]/[M-PB1-N1]`).
  2. Third `ref_wet` fallback in committed `agent-sound-search HEAD = 298b3556...` sits at `render_handoff.py:L9271` (`L2987` & `L4815` exact, `[M-PB1-N1]`).
  3. Solo bus-comp diagnostic telemetry (`hybrid_b4_step3_bridge.py:L896-L902`, `primary_mix_bus_caution_suppressed_by_entry134 = True`) evaluates `atk OR clip` on `ref_w` vs. canonical DAW-MIDI `dry_w` rather than `vel_rel_preds_full` (`[P-PB1-N1]/[A-PB1-N1]/[M-PB1-N1]`).
  4. On `ordinary_toro`, raw `blocking_failures` disaggregates the `24/34 (70.6%)` melodic/tuning blockers into **`22/34 (64.7%)` pure legacy BasicPitch MIDI/H1/env** + **`2/34 (5.9%)` `05_bass` tuning/vocal-sync drift** (`Cat 12`), while premaster `Missing-Inst` spans `[0-16s, 128-144s, 160-176s, 176-189s]`, and `95`/`83` are `full_song_assertions.checked_wav_count` (`162`/`141` total `.wav` incl. `32 s` sections, `[M-PB1-N2]`).
  5. End-to-end bridge `total_wall_s / b4_wall_s` (including `.npy` I/O, `arm_c1_3` x2, `vel_policy`, `solo_bus_comp`) is `1.2571x` (`not_fair_real / 06_guitar`) to `3.0566x` (`not_fair_real / 05_bass`; song sums `1.6754x` & `1.7216x`), alongside neural `(b4 + step3) / b4` sums `1.4870x` & `1.5336x` (`[M-PB1-N3]`); `collect_partb1_verification.py:L224` logged `velocity_reason: null` (`catalog_vel_range_db = 1.621 dB` preserved in raw `hybrid_step3_audit.json`, `[M-PB1-N4]`).
- **Unanimous `4/4` Specialist `Part B-2` Carry-Forward Requirements (`[P/A/Mu/M-PB1]` + `[C-PB1-N2]`):**
  1. Add `2–4 s` overlapped `48 s` macro-window boundary note stitching in `hybrid_b4_step3_worker.py` BEFORE `B4` drives played DAW MIDI (`[P-PB1-N2]`).
  2. Stage `Part B-2` strictly on `not_fair_real` & `ordinary_toro` first as 1-factor **`Part B-2a` (`B4` `MIDI 21..108` + `Step 3` `vel_rel_preds` gated by `decide_velocity_abstention`, keeping `< MIDI 29` Layer-4 bass)** then **`Part B-2b` (`e_timbre_dry_64` dry-patch retrieval)**, alongside separate non-`B4` fixes for `03_toms`, `07_other_aux_percussion`, and `05_bass` tuning so both songs clear `0` blockers & live `23/23` Master QA (`0` bypass flags) before scaling to `5–10` Loop 1 masters.
  3. Harden `hybrid_b4_step3_bridge.py`: fail-closed worker `og126` handshake check (`[C-PB1-N2]`), stereo-power `0.5*(P_L + P_R)` sub-F1 share (`[A-PB1-N4]/[M-PB1-N5]`), clip-RMS-relative `measure_dry_bounce_vel_range_db` `c^0` floor (`[M-PB1-N5]`) + single-note catalog `vel_range_db` preference (`[Mu-PB1-N2]`), explicit sounding-pitch vs. patch-offset `transpose_st` separation (`[P-PB1-N3]/[M-PB1-N5]`), `not abstain_pitch_mismatch` gate on solo bus-comp telemetry (`[P-PB1-N1]`), and active/chorus windowed `K >= 2` bus-comp scoring (`[A-PB1-N3]`).
