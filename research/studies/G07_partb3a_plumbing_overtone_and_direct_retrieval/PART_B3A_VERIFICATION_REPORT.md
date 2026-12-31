# Part B-3A Zero-Training Verification Report (`Director Entry 136`, `CONDITIONAL GO`)

- **Study Directory:** `R71-Branch-G/branch/studies/G07_partb3a_plumbing_overtone_and_direct_retrieval/`
- **Authorization:** Director Entry 136 (`DIRECTOR_LOG.md:L11304-L11378`, `D-E136-1..D-E136-7`, `D-PB3A-P1..P3`)
- **Primary Verification Receipt:** `partb3a_verification_results.json` (`schema = part_b3a_verification_v1.0`, `nonfinite_values = 0`, all `4` unit-contract logs, `15` pre/post real-signal `--simulate-stem` logs, `Block 2A/3A/3B` JSONs, `334`-patch index manifest, `41` audited visual/audio files, and canonical `Arm 3 -> Part B-3A` full-song runs parsed directly from disk with zero hardcoded summary literals)
- **Production Integration Scope:** Strictly zero-retraining, additive `6`-commit chain inside `agent-sound-search/` ONLY (`git HEAD == origin/main == f8a13d5c1d2b3109101c0ef58630a6986d7b7fae`, `dirty = 0`, `16` files changed vs. immutable `Part B-2` baseline `0b4e4004b53b9c4a3f414c8a3e6a1fd71f425256`, net cumulative diff `16 files changed, 11296 insertions(+), 92 deletions(-)`) evaluated strictly on `not_fair_real` & `ordinary_toro` ONLY (Loop-1 `5-10` commercial master scaling freeze and `Stage 4` training hold strictly respected).
- **Custody, Immutability & Disk Hygiene Status:** All `21/21` frozen `R71-Branch-G` cryptographic anchors (`18/18` prior + `3/3` `Part B-2`) verified `PRE == POST = True`; unmodified `offline_guard_v126(allow_subprocess=False)` enforced inside the process-isolated neural worker subprocess with fail-closed `RuntimeError` handshake; `0` training/checkpoint edits in `R71-Branch-G`; `0` edits to `AB-Lab`, `immutable_export`, retired blinds `G01..G07`, `soul-midi-pipeline/`, `stem-desk-host/`, or any prior frozen `R71-Branch-G` study; `0` canonical bypass flags (`--allow-failing-stems`, `--no-refine`, `--skip-*`, `--no-auto-split`) used anywhere; `max_peak_cuda_vram_gb = 4.0786 GB <= 4.5 GB`; `nonfinite_total_all_runs = 0`; `0` `__pycache__` directories under `R71-Branch-G/branch/studies/` & sibling branch trees; `C:` free space **`22.42 GB >= 12.0 GB`** (after pruning superseded unpinned legacy intermediate `.wav` dumps under `auditions_{rose_quartz,ordinary_toro,venom_symphony}_unified/`, `0` pinned receipts touched); `coordination/board.json` verbatim `a05f88a21c9b7a3139a215a16d213e6ceb234b707e1f44425fa9fb869455312f` (`active = {}`).

---

## 0. Four-Block Zero-Training Architecture, Complete Artifact Manifest & Frozen Anchor Receipts

### 0.1 Cleanly Attributed `Part B-3A` Blocks (`D-E136-2`)
1. **Block 1 (`8caf65e3e41acd16e78e41744715d455d16d6ace` — Day-1 Plumbing & Determinism):** Wired `calibrated_midi_map[tk]` into `melodic_tasks[tk]` in `render_handoff.py` reaching BOTH `live_post_fx_workers.py` stale-MIDI sites; upgraded `compute_bark_l1_db` & `discover_active_eval_windows` in `hybrid_step3_patch_retriever.py` to anti-phase-immune stereo power `0.5*(P_L+P_R)`; enforced `tun_r >= 0.40` in Step 3 adoption guard; added deterministic `FX-Invert` seeding (`fx_chain_inverter.py`); expanded frozen-pin verification to `21/21` (`hybrid_b4_step3_bridge.py`); aligned `effective_long_song_macro_window_s = 36.0` metadata; added `Contract 43` (`43/43 PASSED`).
2. **Block 2 (`2ca1debca729a90ca3902260c34516bc9cb7195c` — `B4` Root-Cause Separation):**
   - **(2A) Raw `B4` Logit-Collapse Diagnostic (`partb3a_diagnostics.py`):** Directly swept unmodified byte-frozen `B4` (`eb40b75e...`) raw frame/onset probabilities across `[0.05..0.50]` on `ordinary_toro / 06_piano_acoustic_keys` & `08_other_synth_pad` missed windows (binary Entry 137 trigger for `Stage 4` training).
   - **(2B) General Physics Fundamental-vs-Overtone/Subharmonic Verifier (`audio_midi_pro.py`):** Added stereo-power partial-support verification (`verify_fundamental_subharmonic_and_overtones`) protecting real doubled octaves, staggered chords, justified jazz minor-2nds, and `H2 > H1` timbres (`UNIVERSAL_MUSICAL_PRIORS.md` Layer 2) while pruning unsupported subharmonic/overtone/m2 ghosts; added `Contract 44`.
3. **Block 3 (`2b048a8e44e8dc542ec1026fe1c7745ea372d89d` + `a3fdd0c1...` + `f8a13d5c...` — `Step 3 e_timbre_dry_64` `ref_wet` Ablation & Direct `334`-Patch Index):** Built read-only `step3_timbre_index.py` & `data/step3_timbre_index_v1.{npz,meta.json}` indexing `334` dry patches across `4` engines (`226` Surge, `45` Trilian, `43` Keyscape, `20` SFZ) directly in frozen `e_timbre_dry_64` space; ran 1-factor `ref_wet` vs. UVR `ref_dry` ablation (`Block 3A`) and direct full-catalog retrieval (`Block 3B`); switched default query to `ref_wet` with `G7_OCTAVE_PREC_REGRESSION` guard (scoped to `< 0.72` or `inc_h1_pass` in `a3fdd0c1...`), `max_candidates_per_span = 10` (`f8a13d5c...`), and active `delta_tilt_odd_db` + `tun_r >= 0.40` + stereo-power `Bark L1`; added `Contract 45`.
4. **Scientific Perception & Blind-Spot Visualizer Suite (`45196e9a40d15ff7c57f8ac5005b1ef7ac8c0188`):** Built `perception_visualizers_pro.py` generating `9` full-song scientific views (`V1..V9`, every PNG embedded with `tEXt is_full_song=true`) + zero-CDN interactive `diagnostics/perception_explorer.html` wired into canonical `render_handoff.py`; added `Contract 46`.
5. **Block 4 (`a3fdd0c17dc953bd5d6116d37f05ae582b3cb525` + `f8a13d5c1d2b3109101c0ef58630a6986d7b7fae` — General `03_toms` Physics & Canonical `0`-Bypass Verification):** Added adaptive `< 120 Hz` floor-tom HPF + warm LPF candidates (`drum_matcher_pro.py`), sharp-onset quiet interstitial tom preservation with `vel_gamma=1.0, vel_floor=14` (`audio_midi_pro.py`), `03_toms` velocity calibration (`dynamic_instrument_pro.py`), default tom `auto_lag_align 35 ms` (`live_post_fx_workers.py`), `songs/recipes/not_fair_real.json` `hpf=42 / lpf=2600 / vel_exp=1.0`, exact `[SIM-Cat9-Drum]` 7-gate parity (`render_handoff.py`), `3x 2.5 s` Rust host probe retry (`f8a13d5c...`), and `Contract 47` (`47/47 PASSED`).

### 0.2 Verification Packet Manifest (`R71-Branch-G/branch/studies/G07_partb3a_plumbing_overtone_and_direct_retrieval/`)

| Artifact | Bytes | Lines | SHA-256 | Role |
|---|---:|---:|---|---|
| `collect_partb3a_verification.py` | `52,832` | `1,033` | `1d531b74a2dbbb34382f216511b450d83012ec81a5d798b0e8503210782d7bef` | Read-only collector (`21/21` frozen pins, `board.json`, `0` `__pycache__`, `C:` free GB, `6`-commit + `16`-file manifest, direct parser of `4` contract logs, `15` sim logs, `Block 2A/3A/3B` JSONs, `41` visual/ear audit files, and canonical `Arm 3 -> Part B-3A` runs; `NF == 0`, `cr = 0`, `tlf = True`, `at = 0`) |
| `partb3a_verification_results.json` | `287,993` | `7,523` | `3367bbbaf66e3582dcd4bbe9dcdb63498406c454d15bc4c2a72939bba8300599` | Complete machine-readable primary evidence (`schema = part_b3a_verification_v1.0`, `nonfinite_values = 0`, `cr = 0`, `tlf = True`, `at = 0`) |
| `PART_B3A_VERIFICATION_REPORT.md` | *(self)* | *(self)* | *(computed post-write / pinned in commit)* | Primary scientific & verification report (`E6`-compliant, unique Phase 2 boundary marker) |

### 0.3 Atomic Production Commit & File Manifest (`agent-sound-search/`, `HEAD == origin/main == f8a13d5c1d2b3109101c0ef58630a6986d7b7fae`, `dirty = 0`)

| Stage / Block | Commit SHA | Diff Stat | Scope |
|---|---|---|---|
| `Part B-2 Baseline` | `0b4e4004b53b9c4a3f414c8a3e6a1fd71f425256` | `2 files changed, 43 insertions(+), 2 deletions(-)` | Immutable `Part B-2` control (`Entry 136`) |
| `Block 1` | `8caf65e3e41acd16e78e41744715d455d16d6ace` | `7 files changed, 179 insertions(+), 51 deletions(-)` | Stage C calibrated MIDI `2/2` sites, stereo-power Bark/windows, `tun_r >= 0.40`, deterministic `FX-Invert`, `21/21` pins, `36.0 s` macro metadata, `Contract 43` |
| `Block 2` | `2ca1debca729a90ca3902260c34516bc9cb7195c` | `4 files changed, 1803 insertions(+), 1 deletion(-)` | `partb3a_diagnostics.py` Block 2A raw `B4` probability sweep + Block 2B physics subharmonic/overtone/m2 verifier, `Contract 44` |
| `Block 3` | `2b048a8e44e8dc542ec1026fe1c7745ea372d89d` | `4 files changed, 6314 insertions(+), 14 deletions(-)` | Direct `334`-patch `e_timbre_dry_64` index (`step3_timbre_index.py`, `data/step3_timbre_index_v1.*`), `ref_wet` default, `G7_Prec` guard, `Contract 45` |
| `Visualizers` | `45196e9a40d15ff7c57f8ac5005b1ef7ac8c0188` | `3 files changed, 2825 insertions(+), 3 deletions(-)` | `perception_visualizers_pro.py` (`V1..V9` full-song blind-spot PNGs + zero-CDN HTML Explorer), `Contract 46` |
| `Block 4 + 3B Floor` | `a3fdd0c17dc953bd5d6116d37f05ae582b3cb525` | `8 files changed, 167 insertions(+), 19 deletions(-)` | General `03_toms` physics, scoped `G7_Prec 0.72` floor, `[SIM-Cat9-Drum]` 7-gate parity, `Contract 47` |
| `Part B-3A Hotfix` | `f8a13d5c1d2b3109101c0ef58630a6986d7b7fae` | `2 files changed, 11 insertions(+), 7 deletions(-)` | Default `Step 3 max_candidates_per_span = 10` & `3x 2.5 s` Rust host probe retry |

| File (`agent-sound-search/`) | Bytes | Lines | SHA-256 (at `HEAD = f8a13d5c...`) |
|---|---:|---:|---|
| `audio_midi_pro.py` | `539,863` | `10,430` | `958cf6658c22797ada0611bc5f1ea86b18e69ad6daa79b4d8641b867d41eaf3d` |
| `data/step3_timbre_index_v1.npz` | `80,185` | *(binary)* | `f7ffff4818547e96be9abb23c270aea7e39c4eab440e3581eb2c4c40f6d814d6` |
| `data/step3_timbre_index_v1_meta.json` | `159,857` | `5,470` | `9812d2e70dc4665a99657eea4b07e83d60f547dbad772f7e304bba025bab4312` |
| `drum_matcher_pro.py` | `109,545` | `2,467` | `d692d43700e3d60afb9cca32b23ad22accfd544f96e83ea7a146df7b354de8dc` |
| `dynamic_instrument_pro.py` | `89,817` | `1,779` | `1134b2862e4ee6ef38938d84bb5f918ea0df286b185285904926250dde373c1c` |
| `fx_chain_inverter.py` | `233,174` | `4,386` | `3f45c6deb87d41af03f01f1e41a6925bf6ba2dc13908fb22ac2f1d81fbbf0516` |
| `hybrid_b4_step3_bridge.py` | `84,666` | `1,834` | `2ae48151a73f71d4028216f97513ff59a9068bd590a4e1a2675028edc1b525d5` |
| `hybrid_b4_step3_worker.py` | `41,885` | `982` | `f57fa685c35fbe84dc079a14627266b3a5ad9c1d24d426310f1c9b3fd3e031f3` |
| `hybrid_step3_patch_retriever.py` | `63,046` | `1,413` | `81fbd50228bf1dcfab498dc8a1ccfbfd49f5ff442f08552b25f6c867c632d06a` |
| `live_post_fx_workers.py` | `81,660` | `1,518` | `656b51ef632251d66d342ed84077f002c3135169d9324c8407807deae84dee9a` |
| `partb3a_diagnostics.py` | `41,707` | `837` | `51df4c7994b8fcc3761fae848ddbbdb954d294b12c630553f1a7af293b675196` |
| `perception_visualizers_pro.py` | `123,474` | `2,509` | `b7ea5bb52378765de55b13fee740b357885a3f300a4ff84ee611e93464f8cf5a` |
| `render_handoff.py` | `653,312` | `10,718` | `f6a148d3388ea3be8e2980369edb7fcefaf787823bb11ec81a38496c6f8c9926` |
| `songs/recipes/not_fair_real.json` | `22,158` | `785` | `57481daf77331e8773a7ae60ac3b41d6d8ebb37239ab0571df4a633a541acaf0` |
| `step3_timbre_index.py` | `30,231` | `688` | `83c976b05c809ef5654ef1ca76a3fc5e82582c908b95ccd707d4d10e058dcc7d` |
| `tests/test_pipeline_contracts.py` | `242,643` | `4,000` | `a12bc12c38048b00de0b99a5b1b241195b6eec7d4e5b18327d0ca5fdc2b5b3f5` |

### 0.4 Frozen `R71-Branch-G` Integrity Pins (`21/21` Verified `PRE == POST = True`)

All `18/18` prior anchors plus the `3/3` Entry-136 byte-frozen `G07_partb2_b4_midi_and_step3_retrieval/` pins matched `100%` on disk before and after every diagnostic run, contract suite, canonical render, and verification collection (`partb3a_verification_results.json["custody_and_immutability"]["frozen_pins"]`):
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
- `partb2_collect_partb2_verification.py`: `7721e06447772214e708947e49bc2800e7ad02d591db75c80337d83efb88d62a` (`52,909 B`)
- `partb2_verification_results.json`: `653bd8c95938625a66728742aeeaa70a9c4ffcaaa2ddd72168f9f963f621bd68` (`599,109 B`)
- `partb2_verification_report.md`: `6f38c0ffa89e63e767246c8a3017f3a66e3d24551513e62fffda953910d1dfc8` (`48,904 B`)
- `coordination/board.json`: `a05f88a21c9b7a3139a215a16d213e6ceb234b707e1f44425fa9fb869455312f` (`active = {}`)

---

## 1. Unit Contract Progression (`43/43 -> 46/46 -> 47/47`) & Block 1 Plumbing Proof

All `5` new `Part B-3A` unit contracts (`Contracts 43..47`, exceeding the `>= 44/44` Entry 136 floor) were verified cleanly on disk (`auditions_partb3a_sim_logs/contracts_*.log`):

| Contract Log | Result | Elapsed | SHA-256 | New Contracts Verified |
|---|---|---:|---|---|
| `contracts_block1.log` | **`43/43 PASSED`** | `70.32 s` | `0f4c7b85c2d54277...` | `Contract 43` (Block 1: `21/21` pins `PRE == POST`, Stage C `calMIDI` `2/2` sites, anti-phase stereo-power `Bark = 0.0000 dB`, `wins = 2`, `tun_r < 0.40` blocked, deterministic `FX-Invert max_diff = 0.0e+00`, `macro = 36.0 s`) |
| `contracts_46_verified.log` | **`46/46 PASSED`** | `70.80 s` | `e1821c595bd52a85...` | `Contract 44` (Block 2B: `subPrune=1, subProm=1, ovPrune=2, m2Prune=1`, `dblOct/stag12/jazzM2/H2>H1/antiPhase 100%` preserved), `Contract 45` (Block 3 direct index: `polyTop1=keyscape:Warm EP`, `bassTop1=trilian:Sub Bass`, mono/register/G7 guards OK), `Contract 46` (`PerceptionPro`: anti-phase `S2=-1.000`, `mono_blind=100.0%`, `subharm_detected=1`, full-song `tEXt` & zero-CDN HTML) |
| `contracts_partb3a_final.log` | **`47/47 PASSED`** | `73.02 s` | `e444b667fae0653c...` | `Contract 47` (Block 4: `quiet_toms_kept = 4/4`, `flat_bleed_pruned = 22.5 s`, floor-tom HPF + warm LPF + VelCal + LagAlign OK, `21/21` pins `PRE == POST`; run directly atop `f8a13d5c...`) |

*(The `4`th parsed contract log in `partb3a_verification_results.json`, `contracts_46_pre_block4.log` [`4357b68b...`, `45/46`], was the intermediate pre-fix run capturing a benign `Contract 40` m2-counter expectation update immediately resolved in `contracts_46_verified.log` [`46/46 PASSED`].)*

**Live Stage C `calibrated_midi_map[tk]` Plumbing Proof on Commercial Stems:** After wiring `calibrated_midi_map[tk]` into BOTH `live_post_fx_workers.py` sites, live `velocity_catalog_vel_range_db` in `hybrid_step3_audit.json` expanded cleanly on `not_fair_real` (`06_guitar`: `4.865 -> 7.520 dB`, `07_piano`: `5.800 -> 13.568 dB`, `08_synth_pad`: `4.790 -> 13.382 dB`) and `ordinary_toro / 08_synth_pad` (`4.009 dB`), while `DG_B4 abstain` fell `1/7 -> 0/7` (`ordinary_toro / 06_piano` moved from `abstain_pitch_mismatch` to `overdrive_detected` with `od_mix = 0.360`, matching legacy `0.358` on dark `surge:Pedal Steel` and honestly confirming zero hidden suppression).

---

## 2. Block 2A Raw `B4` Logit-Collapse Diagnostic (`ordinary_toro`, Binary `Stage 4` Gate)

Directly evaluated unmodified byte-frozen `B4` (`eb40b75e...`, zero retraining, `peak_vram_gb = 2.7702 GB <= 4.5 GB`, `nonfinite_count = 0`, `21/21` pins `PRE == POST = True`) across `[0.05..0.50]` on both `ordinary_toro` regression stems (`block2a_b4_prob_sweep.json`, SHA-256 `c0405b41a83797d8cc77a08d78372c103d087000c42491eda3ed04a407d61bfd`):

### 2.1 Raw `B4` Probability Distribution Directly on Missed Notes & Focus CQT Windows

| Stem | Missed / Total Legacy Notes (`21..108`) | Missed `max_p_on` `p50` (`mean`) | Missed `max_p_on < 0.05` | Missed `max_p_fr` `p50` | Missed `body_snr` `p50` | Recovers `>= 50%` at `< 35%` `cqt_wrong_f0`? |
|---|---:|---:|---:|---:|---:|---|
| `ordinary_toro / 06_piano_acoustic_keys` | `162 / 345` | **`0.02909`** (`0.09031`) | **`59.88%`** (`80.25% < 0.20`) | `0.08730` | **`+24.58 dB`** | **`False`** (`0/10` thresholds reach `< 35%` `cqt_wrong_f0`) |
| `ordinary_toro / 08_other_synth_pad` | `198 / 479` | `0.27358` (`0.27785`) | `11.11%` | `0.43151` | **`+29.35 dB`** | **`True` (degenerate)** (`thr_0.20`: `88.38%` rec at `33.81%` `f0`, BUT `1,323` notes, `57.29%` note-FP, `67.61%` H1-3 wrong, `60.92%` CQT missed; focus `[7-25 s]` has `0/0` legacy notes & `17` CQT segments `p_on p50 = 0.22625` exploding `21 -> 846` notes at `thr_0.05`) |
| **Combined `D-PB3A-P2` Falsifier Check** | — | — | — | — | — | **`both_stems_recovered_by_threshold_sweep = False`** |

### 2.2 Selected Threshold Sweep Trajectory (`block2a_b4_prob_sweep.json`)

| Stem | Threshold Config | Notes Out | Missed Legacy Rec % | CQT Missed Bins Rec % | CQT Total Missed % | CQT Wrong `f0` % | CQT Wrong `H1-3` % | Note FP vs. Legacy % |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `06_piano_acoustic_keys` | `default_0.55_0.38` | `214` | `0.00%` | `0.00%` | `73.12%` | `38.25%` | `21.17%` | `18.69%` |
| `06_piano_acoustic_keys` | `thr_0.30` | `353` | `20.37%` | `7.77%` | `67.44%` | `38.81%` | `22.69%` | `40.23%` |
| `06_piano_acoustic_keys` | `thr_0.20` | `454` | `34.57%` | `16.02%` | `61.41%` | `39.29%` | `23.72%` | `46.70%` |
| `06_piano_acoustic_keys` | `thr_0.10` | `721` | `43.83%` | `26.36%` | `53.85%` | `41.07%` | `26.97%` | `58.53%` |
| `06_piano_acoustic_keys` | `thr_0.05` | `1,079` | `54.32%` | `36.60%` | `46.38%` | **`42.41%`** (`>= 35%`) | `30.55%` | **`66.64%`** |
| `08_other_synth_pad` | `default_0.55_0.38` | `488` | `0.00%` | `0.00%` | `76.02%` | `30.16%` | `61.46%` | `39.14%` |
| `08_other_synth_pad` | `thr_0.30` | `945` | `69.19%` | `11.81%` | `67.13%` | `27.52%` | `63.24%` | `47.94%` |
| `08_other_synth_pad` | `thr_0.20` | `1,323` | `88.38%` | `19.89%` | `60.92%` | `33.81%` | **`67.61%`** | **`57.29%`** |
| `08_other_synth_pad` | `thr_0.05` | `3,011` | `96.97%` | `41.78%` | `44.32%` | **`48.38%`** | **`75.27%`** | **`77.32%`** |

**Causal Conclusion (`Block 2A`):** Reveals a clean **two-regime domain shift** inside byte-frozen `B4` (`eb40b75e...`): (1) **deep logit collapse** on dark-LPF vintage keys (`06_piano`, `59.88%` of missed notes at `max_p_on < 0.05` despite `+24.58 dB` SNR, and `64.68%` of active `[16-48 s]` CQT segments at `max_p_on < 0.05`, `p50 = 0.01374`), where **no threshold** clears `< 35%` `cqt_wrong_f0`; and (2) **partial logit attenuation + breathy-pad blindness** on `08_synth_pad`, where lowering the threshold to `0.20` explodes note false positives (`57.29%`), `H1-3` pitch error (`67.61%`), and still leaves `60.92%` of CQT energy unexplained (while `[7-25 s]` has `0/0` legacy notes and `17` active CQT segments with `max_p_on p50 = 0.22625` exploding `21 -> 846` notes at `thr_0.05`). Threshold calibration is conclusively ruled out; controlled `Stage 4` training is empirically required.

---

## 3. Block 3 Controlled `Step 3 e_timbre_dry_64` Retrieval Ablation (`9/9` Spans)

### 3.1 Block 3A (`ref_wet` vs. UVR `ref_dry` 1-Factor Query Ablation, Fixed Legacy Candidates)

Parsed directly from `block3a_wet_vs_dry_ablation.json` (`2.8536 GB` VRAM, `NF = 0`, `21/21` pins `PRE == POST`, SHA-256 `ce64e949e350e6f03f3a7b54b020f3e9f2e75faea1b43546b55726746fe2eb98`):
- Across the `6` non-bass melodic spans (where UVR drying differs from `ref_wet`; the `3` bass spans share identical dry/wet audio, `delta = 0.0`), querying **`ref_wet` outperformed UVR `ref_dry` on `4/6` incumbents** (`not_fair_real / 06_guitar +0.32143`, `08_synth_pad +0.02338`, `ordinary_toro / 08_synth_pad [0-96 s] +0.08015`, `[96-240 s] +0.00731`) **and on `5/6` best catalog candidates** (`+0.02315`, `+0.01120`, `+0.01494`, `+0.00429`, `+0.02063`, sole `-0.00531` on `ordinary_toro / 08_synth_pad [96-240 s]`).

### 3.2 Block 3B Direct `334`-Patch `e_timbre_dry_64` Catalog Index (`block3b_direct_index_eval_final.json`) & Live Canonical `Part B-3A` Retrieval

Read-only `data/step3_timbre_index_v1.npz` (`80,185 B`, SHA-256 `f7ffff48...`) + `step3_timbre_index_v1_meta.json` (`159,857 B`, SHA-256 `9812d2e7...`) covers **`334` patches** (`226` Surge, `45` Trilian, `43` Keyscape, `20` SFZ). In `block3b_direct_index_eval_final.json` (`2.8536 GB` VRAM, `NF = 0`, `21/21` pins, `n = 10` candidates/span, SHA-256 `1059dd235d429e8c21ebfa3ffb9223a08776868aaa942234db25f81f60bb0483`):
- Best catalog `e_timbre_dry_64` cosine increased by **`>= +0.05` on `7/9` spans** vs. Block 3A legacy shortlists.
- Brass-polluted `#1` mismatches were eliminated on **`3/4` keyboard/pad spans** (`not_fair_real / 08_synth_pad`, `ordinary_toro / 06_piano`, `ordinary_toro / 08_synth_pad [96-240 s]`; only `ordinary_toro / 08_synth_pad [0-96 s]` retained `FHornSus` in standalone eval before live canonical `Part B-3A` adopted `surge:Pads/Gliss Movement`).
- **`2/9` valid guarded adoptions** in `block3b_direct_index_eval_final.json` AND **`2/9` live canonical `Part B-3A` adoptions** (with `0` passing-stem regressions and `0` false OD flags in both!):

| Song / Stem | Span (`s`) | Block 3A Best (`cos`) | Block 3B Direct-Index Eval (`inc -> best`, `Bark` / `|dOdd|` / `tun_r`, Decision) | Canonical `Part B-3A` Live (`f8a13d5c...`, `inc -> best`, Decision) |
|---|---|---|---|---|
| `not_fair_real / 05_bass` | `[0.0-13.4]` | `TR-Deep Under Lake Hamano` (`0.8997`) | `0.7892 -> 0.8997` `trilian:TR-Deep Under Lake Hamano` (`1.18 dB` / `9.31 dB` / `0.920`) -> **`adopted_step3_patch`** | `0.7657 -> 0.8997` **`trilian:TR-Deep Under Lake Hamano`** (`1.18 dB` / `9.31 dB` / `0.920`, `DryH1 11->0`) -> **`adopted_step3_patch`** |
| `not_fair_real / 05_bass` | `[13.4-210.0]` | `Trilogy Six String` (`0.6558`) | `0.8127 -> 0.8948` `surge:05 The Envelope...` (`14.16 dB` / `29.86 dB` / `0.674`) -> `rollback_acoustic_guard` | `0.8127 -> 0.8936` `surge:05 The Envelope...` (`14.14 dB` / `29.84 dB` / `0.674`) -> `rollback_acoustic_guard` |
| `not_fair_real / 06_guitar` | `[0.0-197.54]` | `Pianet Vibrabell` (`0.6333`) | `0.4903 -> 0.6067` `surge:Sine Saw` (`8.16 dB` / `12.64 dB` / `0.823`) -> `abstain_out_of_catalog` | `0.5717 -> 0.7612` `surge:Sine Saw 7` (`9.97 dB` / `18.13 dB` / `0.780`) -> `rollback_acoustic_guard` |
| `not_fair_real / 07_piano` | `[0.0-197.54]` | `Anthemish 3` (`0.5877`) | `0.4306 -> 0.7475` `surge:Quantization Choice` (`6.73 dB` / `None` / `0.831`) -> `rollback_acoustic_guard` | `0.5326 -> 0.8944` `surge:Sine Saw 7` (`9.56 dB` / `18.81 dB` / `0.643`) -> `rollback_acoustic_guard` |
| `not_fair_real / 08_synth_pad` | `[13.5-174.0]` | `sfz:TromboneSus` (`0.4688`) | `0.7494 -> 0.8397` `surge:Pad Plink 'n' Move` (`5.33 dB` / `2.08 dB` / `0.816`) -> `rollback_acoustic_guard` | `0.7868 -> 0.8630` `surge:Pad Plink 'n' Move` (`5.13 dB` / `1.17 dB` / `0.835`) -> `rollback_acoustic_guard` (`G7 0.633->0.437`) |
| `ordinary_toro / 05_bass` | `[0.0-188.91]` | `Intrication 2` (`0.1707`) | `0.6582 -> 0.9289` `surge:Keys/Organ 1` (`12.37 dB` / `2.79 dB` / `0.918`) -> `rollback_acoustic_guard` | `0.6582 -> 0.9289` `surge:Keys/Organ 1` (`12.37 dB` / `2.79 dB` / `0.918`) -> `rollback_acoustic_guard` |
| `ordinary_toro / 06_piano` | `[0.0-188.91]` | `sfz:TrumpetSus` (`0.6437`) | `0.2773 -> 0.8253` **`surge:Pads/Winter Warmer`** (`6.51 dB` / `0.28 dB` / `0.465`) -> **`adopted_step3_patch`** | `0.3242 -> 0.7478` `surge:Gliss Movement` (`7.29 dB` / `13.28 dB` / `0.636`) -> `rollback_acoustic_guard`* |
| `ordinary_toro / 08_synth_pad` | `[0.0-96.0]` | `sfz:FHornStac` (`0.6244`) | `0.6969 -> 0.8543` `sfz:FHornSus` (`12.76 dB` / `4.44 dB` / `0.441`) -> `abstain_out_of_catalog` | `0.7000 -> 0.7865` **`surge:Pads/Gliss Movement`** (`6.92 dB` / `None`** / `0.533`, `DryH1 9->8`, `P05 0.353->0.602`) -> **`adopted_step3_patch`** |
| `ordinary_toro / 08_synth_pad` | `[96.0-240.0]` | `sfz:FHornStac` (`0.5261`) | `0.5188 -> 0.8222` `surge:Pads/Pad 1` (`13.46 dB` / `0.77 dB` / `0.715`) -> `rollback_acoustic_guard` | `0.5239 -> 0.8329` `surge:Pads/Pad 1` (`12.98 dB` / `1.56 dB` / `0.743`) -> `rollback_acoustic_guard` |

*\*Honest attribution note: `block3b_direct_index_eval_final.json` evaluated atop fixed `Arm 3` MIDI (`ordinary_toro / 06_piano` adopted `surge:Pads/Winter Warmer`), whereas canonical `Part B-3A` ran atop updated Block 2B `b4_hygiene` MIDI (`subP=15, subU=24` on `06_piano`; `subP=4, subU=1, ov=1` on `08_synth_pad`), where `06_piano` rolled back and `08_synth_pad [0.0-96.0 s]` adopted `surge:Pads/Gliss Movement` cleanly. \*\*On `ordinary_toro / 08_synth_pad [0.0-96.0 s]`, `abs_dodd_db = None` solely because `arm_c1_3` properly logged `drive_guard_status = abstain_pitch_mismatch` on sparse `B4` notes (`0` dead-key regressions; active `delta_tilt_odd_db` fired on all non-abstained candidates).*

---

## 4. Block 4 `03_toms` Physics, Pre/Post Simulations (`15` Logs) & Canonical `Arm 3 -> Part B-3A` Results

### 4.1 Real-Signal `--simulate-stem` Before/After Proof (`15` Parsed Logs)
- **Block 2B Overtone/Subharmonic Verifier:** On `not_fair_real / 06_guitar` (`block2b_v2_sim_nfr_06_guitar_clean_electric.log`), `G7` cleared to `0` fails (`DryH1 PASS`); on `07_piano` (`block2b_v3_sim_nfr_07_piano_rhodes_ep.log`), final `G7` fell to `3` fails (`DryH1 PASS`, `DDSP 5099 -> 384.6`); on `08_synth_pad` (`block2b_v2_sim_nfr_08_other_synth_pad.log`), final `G7` fell to `2` fails (`DryH1 PASS`).
- **Block 4 General `03_toms` Physics + Rejected Control:**
  - `not_fair_real / 03_toms` (`block4_before_sim_nfr_03_toms.log` -> `block4_after_sim_nfr_03_toms.log`, `lpf = 2600 Hz`): recovered `24 -> 31` multi-pitch hits (`{41:15, 45:6, 48:10}`), cut DDSP start loss `145,468.77 -> 11,130.70`, flipped `1_DryVST D2` **`FAIL (+71.7 dB) -> PASS (+0.0 dB)`**, cleared `RMS_bias` (`-0.44 dB PASS`), `secDrift` (`1.74 dB PASS`), `phantom` (`0.0% PASS`), and `rolling4s_fails = 0 PASS`, leaving sole residual `onset = 0.330` (from `-55 dB` MDX23C kick/snare bleed in `ref`, verified on `V6` median missed `-54.5 dBFS` & `V7` median lag `-1.3 ms`).
  - Rejected alternative control `lpf = 4200 Hz` (`block4_after_sim_nfr_03_toms_lpf4200.log`): regressed `1_DryVST D2` (`FAIL +54.2 dB`), `RMS_bias` (`-1.08 dB`), `secDrift` (`2.67 dB`), `lsd` (`13.5 vs 12.8 dB`), and `match` (`45.4% vs 48.5%`) -> cleanly rejected before canonical render.
  - Protected control `ordinary_toro / 03_toms` (`block4_after_sim_toro_03_toms.log`): **`100% Cat9-Drum PASS`** (`onset = 0.649`, `lag = 0.0 ms`, `RMS_bias = -0.35 dB`, `secDrift = 1.12 dB`, `phantom = 2.4%`, `rolling4s_fails = 0`).

### 4.2 Canonical `0`-Bypass `Arm 3 -> Part B-3A` Full-Song Progression (`f8a13d5c...`)

| Song | Arm | Total Blockers | Pure Melodic (`05..08`) | `G7` Pitch Prec | `DryH1` | `G12` CQT | `G14` Harm | `Cat 12` | `03_toms` | Premaster | Peak VRAM | Full-Song PNGs | `23/23` Master QA (`0` Bypass) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `not_fair_real` | `Arm 3` (`Part B-2`) | `37` | `31` | `13` | `1` | `13` | `3` | `0` | `4` | `2` | `2.85 GB` | `83/83` | `0` (`hard-stop`) |
| `not_fair_real` | **`Part B-3A`** | **`30`** (`-7`, `-18.92%`) | **`28`** (`-3`) | **`9`** (`-4`, **`-30.77%`**) | **`0`** (`-1`, **ALL PASS**) | `14` (`+1`*) | `3` (`0`) | **`0`** | **`1`** (`-3`, **`-75%`**) | **`1`** (`-1`, **`-50%`**) | `2.85 GB` | **`83/83`** (`39` V1-V9) | `0` (`hard-stop`) |
| `ordinary_toro` | `Arm 3` (`Part B-2`) | `37` | `33` | `7` | `2` | `12` | `0` | `0` | `0` | `4` | `4.08 GB` | `81/81` | `0` (`hard-stop`) |
| `ordinary_toro` | **`Part B-3A`** | `37` (`0`) | `33` (`0`) | **`6`** (`-1`) | `2` (`0`) | `12` (`0`) | `1` (`+1`**) | **`0`** | **`0`** (`100% PASS`) | `4` (`0`) | `4.08 GB` | **`81/81`** (`37` V1-V9) | `0` (`hard-stop`) |
| **Combined (`2` songs)** | **`Arm 3 -> Part B-3A`** | **`74 -> 67` (`-7`)** | **`64 -> 61`** | **`20 -> 15` (`-25.0%`)** | **`3 -> 2`** | `25 -> 26` | `3 -> 4` | **`0 -> 0`** | **`4 -> 1`** | **`6 -> 5`** | **`4.08 GB`** | **`164/164`** | **`0/2`** |

*\*On `not_fair_real / 07_piano_rhodes_ep`: `G7` fell `7 -> 5`, while boundary tile `[16-32 s]` moved `Gate 12` `3 -> 4` (`missed = 37.1%` vs. `36.0%`) and `Cat 9 Max Section RMS Drift` ticked `4.09 dB` vs. `<= 4.0 dB`; on `08_other_synth_pad`, `DryH1` cleared `1 -> 0` (ALL `4/4` melodic stems `DryH1 PASS`!) and `G7` fell `5 -> 3` (`14 -> 11` total). \*\*On `ordinary_toro / 08_other_synth_pad`: `G7` fell `7 -> 6` and `Missing Audible Reference FX` cleared `1 -> 0`, while `Env` moved `6 -> 7` and `Gate 14` moved `0 -> 1` strictly on `[128-144 s]` (`m2 = 0u/0t, tun = +208.0 ct` in unchanged `surge:Ocarina` span `[96-240 s]`); `premaster_mix` cleared `Mixing 9-Dropouts` `1 -> 0` while `Rolling 4s` moved `1 -> 2`. Note that `arm3_partb2` folders also hold `39`/`37` non-destructive `PerceptionPro` PNGs generated during `45196e9a...` validation alongside their original `44`/`44` canonical PNGs (`0` pins touched).*

---

## 5. Direct `100%` Full-Song Visuals (`V1..V9` + Spectrograms) & Split-Ear Audit Receipts (`D-E136-5`)

All **`41`** directly inspected PNGs and WAVs are cryptographically SHA-256-hashed on disk inside `partb3a_verification_results.json["direct_visual_and_ear_audit_receipts"]`, and **`164/164`** PNGs across both `Part B-3A` renders (`83/83` `not_fair_real` + `81/81` `ordinary_toro`) passed hard `tEXt is_full_song=true` verification (`0` violations):
- **`ordinary_toro` (`4` Full-Song Spectrograms + `10` `PerceptionPro` `V1..V9` PNGs + `7` Split-Ear + `1` Solo Rendered WAV):**
  - Visuals directly localized `06_piano` (`V1`: `67.9%` unexplained CQT energy, `V2`: `175` verified fundamentals, median `dOdd = +1.25 dB`), `08_synth_pad` (`V1`: `75.5%` unexplained CQT, `V3` Stokes: `0.0%` ref anti-phase blind spot with deep-blue `S0` deficits in `[7-25 s]` & `[105-189 s]`), `03_toms` (`V6/V7`: `498` hits, `+2.7 ms` latency, `7.0 ms` IQR), `V5` causal waterfall, `V8` ownership (`64.3%` agreement), and `V9` unwrapped tuning (`-7.5 ct`, `A4 = 438.09 Hz`).
  - Direct ear audition (`03_toms`, `05_bass`, `06_piano`, `08_synth_pad` `sec01/04/05`, `premaster sec02`, solo `08_synth_pad__03_wet_fx__rend.wav`) confirmed locked drums+bass (`0` blockers), sparse lower-only `06_piano` chords, breathy `[7-25 s]` & `[128-144 s]` synth deficits, and clean clash-free solo synth timbre.
- **`not_fair_real` (`6` Full-Song Spectrograms + `6` `PerceptionPro` PNGs + `6` Split-Ear + `1` Solo Rendered WAV):**
  - Visuals confirmed `03_toms` `31` multi-pitch hits locked at `-1.3 ms` systematic latency (`V7`, `IQR = 12.0 ms`) while all `48` "missed" ref hits cluster at `-54.5 dBFS` MDX23C bleed (`V6`); `05_bass` locked `[0-13.4 s]` intro sub (`TR-Deep Under Lake Hamano`, `MERT 0.921, MFCC 0.984, LSD 2.3 dB`); `V5` causal waterfall (`05_bass` `|dOdd| < 3.5 dB` across all stages); `V8` ownership (**`71.9%`** full-mix agreement); `V9` unwrapped tuning (`+41.8 ct`, `A4 = 450.74 Hz`, rendered-minus-ref medians `+0.0 ct` on piano/pad/vocals, `+0.3 ct` on guitar, `-2.0 ct` on bass); and near-white `premaster_full_song_4panel.png` residual (`25 ms` RMS green/blue overlaid 1:1). *(Honest telemetry ordering disclosure: `PerceptionPro` currently executes just before `hybrid_step3_audit.json` is flushed, so `mix_v4_step3_timbre_space.png` read the prior audit file rather than the in-memory spans; logged as a minor post-Entry-137 cleanup item.)*
  - Direct ear audition (`03_toms sec02`, `05_bass sec01`, `06_guitar sec02`, `07_piano sec03`, `08_synth_pad sec02`, `premaster sec01`, solo `05_bass__03_wet_fx__rend.wav`) confirmed pitch-locked warm intro sub (`0-13.4 s`) & fingered groove (`13.4-32 s`), balanced multi-pitch toms (hearing MDX23C's `-55 dB` kick/snare bleed floor directly in Left ear), clash-free grand piano/Rhodes/pad chords, and a remarkably cohesive `0-32 s` full-mix Split-Ear stereo image.

---

## 6. Neutral Informational Cross-Check Against Entry 136 Predictions (`D-PB3A-P1..P3`)

*(Informational cross-check only; formal mechanical grading of `D-PB3A-P1..P3` and `Stage 4` authorization belong strictly to Director Entry 137.)*

| Entry 136 Prediction | Verbatim Target / Falsifier (`DIRECTOR_LOG.md:L11356-L11364`) | Observed Primary Evidence (`partb3a_verification_results.json`) | Informational Alignment |
|---|---|---|---|
| **`D-PB3A-P1`** (`not_fair_real` Blocker Collapse) | *Hit:* `not_fair_real` `G7` cut `>= 60%` (`13 -> <= 5`) with `0` `DryH1`/`G14`/`Cat 12` regressions; total cut `>= 50%` (`37 -> <= 18`); `03_toms` `4 -> <= 1` while `ordinary_toro / 03_toms` stays `0`; `>= 44/44` contracts, `0` NF, `<= 4.5 GB` VRAM, `0` bypass, `21/21` pins. *Falsifier:* `G7` drops `< 25%` (`>= 10/13` left), OR `>= 2` new `DryH1`/`G12` missing-note regressions on either song, OR `ordinary_toro / 03_toms` regresses, OR pin/bypass/NF breach. | **All safety, contract, pin, `03_toms` & falsifier checks cleared:** `47/47` contracts, `21/21` pins `PRE == POST`, `VRAM = 4.08 GB <= 4.5 GB`, `NF = 0`, `0` bypass, `C:` `22.42 GB >= 12 GB`; `not_fair_real 03_toms 4 -> 1` (`-75%`) & `ordinary_toro 03_toms 0 -> 0`; `not_fair_real DryH1 1 -> 0`, `Cat 12 = 0`, `G14 3 -> 3`; `G7` cut **`13 -> 9 (-30.77%`, clears `< 25%` falsifier!)**; `G12` `+1` (`13 -> 14`, `< 2` falsifier); total cut **`37 -> 30 (-18.92%)`** (`premaster 2 -> 1`). **Short of Hit magnitude targets** (`G7 <= 5`, `total <= 18`). | **Partial alignment (`0` explicit falsifiers triggered; cleared `-30.77%` G7, `03_toms 4->1`, `DryH1 1->0`, `47/47` contracts, but short of `>= 60%` G7 & `>= 50%` total Hit targets).** |
| **`D-PB3A-P2`** (Block 2A `B4` Logit-Collapse Gate) | *Hit:* Raw `B4` prob sweep `[0.05..0.50]` on `ordinary_toro / 06_piano` & `08_synth_pad` confirms logit collapse (cannot recover `>= 50%` missed at `< 35%` `Gate 12` wrong-pitch rate). *Falsifier:* Recovers `>= 50%` at `< 35%` wrong-pitch on BOTH stems, OR raw probs not measured. | Raw `B4` probs directly measured (`VRAM = 2.7702 GB`, `NF = 0`, `21/21` pins): `06_piano` `max_p_on p50 = 0.02909`, `59.88% < 0.05` despite `+24.58 dB` SNR, **`0/10` thresholds** reach `< 35%` `cqt_wrong_f0` (`False`); `08_synth_pad` `thr_0.20` recovers `88.38%` at `33.81%` `f0` ONLY via `1,323` notes / `57.29%` note-FP / `67.61%` H1-3 wrong / `60.92%` CQT missed (focus `[7-25 s]` `0/0` legacy notes, `17` CQT segments `p_on p50 = 0.22625` exploding `21 -> 846` at `thr_0.05`; `both_stems = False`). | **All Hit criteria empirically met (`0` falsifiers; decisive binary trigger for `Stage 4`).** |
| **`D-PB3A-P3`** (Block 3 `ref_wet` + Direct Index) | *Hit:* `ref_wet` vs `ref_dry` + direct index improves cosine `>= +0.05` on `>= 2/9` spans OR removes brass `#1` on `>= 2/4` kb/pad spans, yields `>= 2/9` valid guarded adoptions (or establishes ceilings) with `0` passing-stem regressions & `0` false OD (active `delta_tilt_odd_db` + `tun_r >= 0.40` + stereo-power Bark). *Falsifier:* `0/9` cosine gains AND brass `#1` retained on all kb/pad, OR `>= 1` adoption regression / false OD. | **Every Hit clause cleared:** Block 3A `ref_wet > ref_dry` on `4/6` non-bass incumbents & `5/6` best candidates; Block 3B direct `334`-patch index gained `>= +0.05` cos on **`7/9` spans**, eliminated brass `#1` on **`3/4` kb/pad spans**, and achieved **`2/9` valid guarded adoptions** in Block 3B eval AND **`2/9` live canonical adoptions** (`TR-Deep Under Lake Hamano` + `Gliss Movement`) with **`0` passing-stem regressions** & **`0` false OD**. | **All Hit criteria empirically met (`0` falsifiers).** |

---

## 7. Scientific Synthesis & User-Authorized Entry 137 Proposal (`Stage 4 — Path C` + 3-Tier FX Plan)

Zero-retraining `Part B-3A` cleanly exhausted every plumbing, physics-verification, direct-retrieval, and drum-calibration lever (`47/47` contracts, `not_fair_real 37 -> 30`, `DryH1 -> 0`, `03_toms 4 -> 1`, `premaster 2 -> 1`, `2/9` live Step 3 adoptions) while proving decisively via Block 2A (`06_piano 59.88% < 0.05` at `+24.58 dB` SNR; `08_synth_pad` `60.92%` CQT missed & `57.29%` FP at `thr_0.20`) and `03_toms` (`-55 dB` MDX23C bleed floor) that **both remaining barriers to `0`-bypass `23/23` Master QA are upstream**:
1. **Commercial-Production Domain Shift in Byte-Frozen `B4` (`eb40b75e...`)** on dark-LPF keys, kick-sidechained/breathy pads, and dense resonant multi-instrument polyphony.
2. **Over-Reliance on Imperfect Separator Stems (BS-RoFormer / MDX23C) & Limited FX Physics Vocabulary** (current `fx_chain_inverter.py` covers core EQ/comp/reverb/chorus/wah/OD but lacks `20` commercial FX families — sidechain ducking, transient shaper, multiband comp, tape/tube/amp/cab, phaser/flanger/rotary/tremolo/auto-pan, ping-pong/tape/BPM delay, gated/shimmer/spring/plate/hall/conv reverb, formant/comb/envelope filters, stereo Haas/M-S widening, pitch-shift/octaver — and user VST3 FX plugins on disk are not yet indexed).

### User-Authorized Strategic Direction for Director Entry 137 (`Stage 4 — Path C` + 3-Tier FX Plan)
During `Part B-3A` review, the user explicitly authorized **Path C (`Production-Realism Multi-Track Bridge + True-Mix Residual`)** together with the **3-Tier FX Expansion & BYO-FX Plan**, while holding the Loop-1 `5-10` commercial master scaling freeze strictly until `>= 1/2` validation songs pass `0`-bypass `23/23` Master QA:

1. **Stage 4A (Inside `R71-Branch-G` — Path C Production-Realism Multi-Track Data Lab & `B4-DA / B5` Training):**
   - Preserve byte-frozen `B4` (`eb40b75e...`) & all `24/24` frozen pins (`21/21` prior + `3/3` `Part B-3A`) `100%` untouched.
   - Train a separately versioned `B4-DA / B5` perception model on **true multi-track commercial production realism** (`1.2-2.5 kHz` dark LPF keys/pads, `1/4`-note kick-keyed/tempo-synced sidechain pumping, breathy low-SNR atmospheric swells, bus/master compression & limiting, expanded commercial stereo FX, and multi-instrument overlap/bleed) — **strictly avoiding overfitting to BS-RoFormer-specific quirks** so every gain transfers `1:1` to separator-free mix-direct inference!
   - Gate promotion strictly on zero regression across clean held-out splits (plus unseen synthetic production-realism controls) before any `agent-sound-search/` cutover.
2. **Stage 4B (True-Mix Residual Verification Bridge & 3-Tier Expanded FX + BYO-FX Architecture):**
   - Shift binding verification and iterative render-and-subtract refinement away from treating dirty BS-RoFormer/MDX23C stems as ground truth onto the **untouched `orig_mix.wav` stereo residual** (staging melodic separator retirement cleanly, then drums/aux-percussion and non-phoneme voice-as-an-instrument).
   - Implement the **3-Tier FX Architecture**: (Tier 1) **BYO-FX VST3 Indexer** with an automated **live non-silence license probe** (skipping unlicensed/demo/silent plugins cleanly); (Tier 2) **Built-in Differentiable Open-DSP Physics Twins** covering the expanded commercial FX families so any effect is faithfully matched even when a user does not own a matching VST; (Tier 3) **Optional Advisory** when a signature commercial FX is absent from the user's catalog.
   - Expand the `334`-patch direct `e_timbre_dry_64` dry-instrument catalog (closing dark vintage keys / breathy pad gaps and enabling multi-VST layer retrieval) and fix the `PerceptionPro` `V4` write-order timing so `V4` reads the current run's `hybrid_step3_audit.json`.

<!-- E6_PHASE2_BOUNDARY -->

---

## Phase 2 — Independent 5/5 Specialist Audit Sign-Off

Unanimous `5/5` Round-2 independent read-only clearance on `Part B-3A` Zero-Training Verification (`3/3` study verification files + `16/16` `agent-sound-search/` files at `HEAD == origin/main == f8a13d5c1d2b3109101c0ef58630a6986d7b7fae`, `dirty = 0`, `0` open blockers, `0/13` `scan_text_zero_leaks`, `0` `git_guard.py` violations, `0` `__pycache__`, `21/21` frozen pins `PRE == POST = True`, `C:` free `>= 22.1 GB >= 12.0 GB`):

| Role | Round-1 Seq | Round-2 Verdict | Round-2 Seq | Summary |
|---|---:|---|---:|---|
| Perceiver | `#1285` (`APPROVE`) | **`APPROVE`** | `#1287` | Independently parsed all `164/164` PNG `tEXt` chunks (`0` violations) & zero-CDN HTML, cell-by-cell verified Table `§3.2` (`0` splicing, `bad_dodd = 0`), firsthand visual (`5` PNGs) + Split-Ear (`3` WAVs) audit, verified `e6407ca3...` (`[C-PB3A-B1]` closed, `L114/L131` polishes), and logged `[P-PB3A-N1..N4]` (`e_timbre_dry_64` hubness + `f0`-glissando guard, `audio_midi_pro.py:L10179` bare except, `V4` flush order). |
| Acoustician | `#1284` (`APPROVE`) | **`APPROVE`** | `#1288` | Verified `6`-commit chain, `16/16` files, `334`-patch L2-normed `npz`, `21/21` pins live, `47/47` contracts, zero row splicing across `9/9` spans, firsthand `03_toms` & `08_synth_pad` spectrogram audit, `e6407ca3...` (`[C-PB3A-B1]` & `[A-PB3A-N2]` closed), and logged `[A-PB3A-N1..N3]` (`e_timbre_dry_64` hubness, single-note catalog velocity probe). |
| Custodian | `#1281` (`BLOCK: [C-PB3A-B1]`) | **`APPROVE · CUSTODY CLEAR`** | `#1289` | Verified `[C-PB3A-B1]` closed (`0/13` `scan_text_zero_leaks`, `0` `git_guard.py` violations, `0` dynamic SHA-8 hits across `246` private JSONs), `3/3` study + `16/16` production + `43/43` 64-hex + `7/7` commit SHAs exact, `21/21` frozen pins live `PRE == POST`, unmodified `og126(allow_subprocess=False)` (`9/9` live `PermissionError` blocks), `0` bypass flags, `E6` (`L230`), `0` `__pycache__`, `C:` `22.31 GB >= 12.0 GB`, `board.json == a05f88a2...`; formally abstains on scientific path (`E100-G1`). |
| Musician | `#1282` (`APPROVE`) | **`APPROVE`** | `#1290` | Verified `[Mu-PB2-N1]` Stage C MIDI plumbing closed across `7/7` melodic stems, Block 2A two-regime logit collapse, `2/9` live guarded Step 3 adoptions, firsthand Split-Ear (`3` WAVs) + spectrogram (`2` PNGs) audit (`03_toms` night-and-day body/click fix + audible `-55 dB` MDX23C bleed), `e6407ca3...`, and logged `[Mu-PB3A-N1..N3]` (`Pass 2` `H4` protection over-triggering, low-register `C2-B2` piano `H2 > H1` root promotion, articulation-family cue for `Step 3`). |
| Mathematician | `#1283` (`APPROVE`) | **`APPROVE`** | `#1291` | Live-executed all `5/5` new contracts (`Contracts 43..47` `PASS`), verified `100%` Report-to-JSON-to-raw parity (`NF = 0`, `41/41` audited PNG/WAV SHAs, `60/99` live `delta_tilt_odd_db` + `39` abstentions `0` unexplained nulls), verified `e6407ca3...` (`[C-PB3A-B1]` & `[M-PB3A-N1..N2]` closed), and logged `[M-PB3A-N3..N4]` (`64-D` OOD cosine hubness, CUDA backward determinism). |

### Unanimous `4/4` Scientific Specialist Consensus for Entry 137 (`#1282..#1291`)
- **Hold Loop-1 `5-10` Commercial Master Scaling Freeze** strictly until `>= 1/2` validation songs (`not_fair_real`, `ordinary_toro`) clear `0`-bypass `23/23` Master QA.
- **Unanimous Endorsement of User-Authorized `Path C` (`Stage 4A` -> `Stage 4B`) + 3-Tier FX & BYO-FX Plan, With Locked Engineering Invariants:**
  1. **`Stage 4A` (`R71-Branch-G` ONLY; `24/24` Frozen Pins & Byte-Frozen `B4 eb40b75e...` / `Step 3 ab4881f1...` Preserved Untouched; Zero `agent-sound-search/` Cutover Until Certified):**
     - **1-Factor Decoupling:** Keep `Stage 4A-1` (`B4-DA / B5` transcription domain adaptation) cleanly separated from `Stage 4A-2` (`e_timbre_dry_64` hubness / multi-register-velocity probing & articulation-family cues `[A-PB3A-N1 / M-PB3A-N3 / P-PB3A-N1 / Mu-PB3A-N3]`).
     - **Separator-Agnostic Physical Production-Realism Data Lab (Zero BS-RoFormer Overfitting):** Train `B4-DA / B5` on `1.0-3.0 kHz` dark LPF keys/mic darkening, low-register `C2-B2` `H2 > H1` piano roots, tempo-synced/kick-keyed `1/4` & `1/8` sidechain ducking (without false chord re-onsets), `150-800 ms` breathy low-SNR atmospheric swells, bus compression/limiting, decorrelated stereo FX, `+-50 ct` varispeed, and realistic `K = 2..5` multi-instrument polyphonic overlap — pairing focal/asymmetric onset-frame calibration with explicit `+-12 / +-19 st` harmonic-octave contrastive regularization (`G7`).
     - **Zero-Leakage Promotion Gates:** Gate strictly on (a) zero regression across clean held-out splits & protected musical voicing counterexamples (doubled octaves, `15-95 ms` rolled chords, grace notes, `6-10`-voice sustain voicings, jazz minor-2nds, `Offline_Single_2Hand_6`), and (b) pre-registered recall gains at capped `< 35%` `cqt_wrong_f0` & capped `wrong_h123` on an unseen synthetic production-realism benchmark (`0` early-stopping/tuning on `not_fair_real` / `ordinary_toro`).
  2. **`Stage 4B` (True-Mix Residual Bridge + 3-Tier FX & BYO-FX — Post-`4A` Gate, 1-Factor Rollout):**
     - **True-Mix Residual (`orig_mix.wav`) Identifiability:** Never gate on unaligned waveform `L2` null alone; combine phase-locked residual (passthrough stems) with **stereo-power `0.5*(P_L+P_R)` Stokes `S0-S3` + 24-band Zwicker Bark + non-folded CQT + `1-25 Hz` 2D modulation spectrogram + leave-one-stem-out counterfactual attribution** plus solo-rendered musical sanity bounds so opposing stem errors cannot mask each other. Stage separator retirement in ascending ambiguity: **(1) drum/percussion bleed (`03_toms`) -> (2) melodic stems -> (3) non-phoneme voice-as-an-instrument**.
     - **Tier-1 BYO-FX VST3 Live Sandbox Probe:** Require a `>= 35 s` continuous sandbox pass verifying non-silence (`> -60 dBFS`), wet `!=` dry delta (rejecting unlicensed dry-bypass demos), zero periodic demo noise bursts/dropouts, exact `PDC` latency measurement/compensation, `c^0` gain invariance, and `Gate 14` detune screening.
     - **Tier-2 Differentiable Open-DSP Physics Twins (Staged in 3 Orthogonal Waves, Not All `20` Coupled at Once):** *Wave 2A* (kick-keyed/tempo-synced sidechain ducking, transient shaper, multiband comp, BPM/ping-pong/tape delay, plate/hall/spring/gated reverb); *Wave 2B* (tape/tube/amp+cab strictly gated by `arm_c1_3` `delta_tilt_odd_db`, M/S & Haas gated by 6-band phase/mono-fold, phaser/flanger/rotary/tremolo/auto-pan gated by `1-25 Hz` modulation spectrogram); *Wave 2C* (formant/comb/envelope filters & pitch-shift/octaver gated against `G7`/`Gate 14`) — each wave gated by deterministic seeding, `0` false activation on clean dry controls, and causal bypass ablation.
     - **Plumbing & Catalog Cleanup:** Fix `PerceptionPro V4` audit flush order (`[P-PB3A-N4]`), replace bare `except` at `audio_midi_pro.py:L10179` (`[P-PB3A-N2]`), refine `Pass 2` `H4` & low-register `C2-B2` `H3` guards (`[Mu-PB3A-N1..N2]`), and add `f0`-glissando stability guarding (`[P-PB3A-N1]`) alongside multi-register/multi-velocity dry-catalog indexing.
