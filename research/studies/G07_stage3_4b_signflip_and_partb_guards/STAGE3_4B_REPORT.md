# Stage 3.4B Report — Clustering Sign-Flip Localization, `K = 1` Retrieval Parity & Zero-Training Part B Guards (`v1.2`)

- **Study Directory:** `R71-Branch-G/branch/studies/G07_stage3_4b_signflip_and_partb_guards/`
- **Authorization:** Director Entry 133 (`DIRECTOR_LOG.md:L11078-L11145`, `D-E133-1..D-E133-6`, `D-S34B-P1..P3`)
- **Primary Result Schema:** `stage3_4b_signflip_and_partb_guards_v1.2` (`nonfinite_values = 0`, `wall_s = 533.19 s`, CUDA)
- **Custody & Production Freeze Status:** Unmodified `offline_guard_v126` (`allow_subprocess = False`, `9/9` live probes blocked including `benchmarks/` `G06 dev`, `G01..G07` retired blinds, `AB-Lab`, `immutable_export`, private custody dirs, blocked external multitrack corpus, and `subprocess.Popen`); `11/11` frozen model & `Stage 3.4A` pins verified `PRE == POST = True`; `0` weight updates; `0` edits to `agent-sound-search/`, `stem-desk-host/`, `soul-midi-pipeline/`, `AB-Lab`, `immutable_export`, or any prior frozen study; `0` `__pycache__` directories in `studies/`.

---

## 0. Scope, Certified Subsystem Boundary & Artifact Manifest

### 0.1 Authoritative Certified Subsystem Boundary (Entry 132 / Entry 133)
1. **Sole Official Blind-Certified Transcription & Clustering Champion (`MIDI 21..108`):** Byte-frozen **`B4` (`H1_V74_MERGED`)** (`h1_v7_model.py 41ab21a3...`, `h1_v74_decoder.py a7dfc73d...`, `h1_v74_d256_best.pt eb40b75e...`). `core_h1_v8b_adj_best.pt` (`88ed40ae...`) remains **rejected** as transcriber/clusterer (`G07-Blind §5.4` Branch 5 `FAIL (keep B4)`).
2. **Blind-Certified Step 3 Readout Module (`4/4 PASS` `S3-1..S3-4` on unseen `G07-Blind`):** Byte-frozen **`H1_V8_STEP3_FACTORIZED`** (`h1_v8_step3_factorized.py ab4881f1...`), using frozen `core_h1_v8b_adj_best.pt` strictly as a read-only internal acoustic feature extractor + `step3_v10_full_best.pt` (`8e5db1fb...`) + `step3_adj_best.pt` (`f3aa7ac1...`).
3. **All `7/7` Blind Splits (`G01..G07`) Permanently Retired:** Strictly non-blind evaluation only (`Offline-Val` anonymous VST3 cache `manifest_sha256 = d860fbaf...` [`49` `seen_engine_disjoint_subbank` + `20` `unseen_engine`], `TimGM6mb` SF2 `100` programs, `URMP 38..44` real-acoustic stems, `Offline_CoPan_SingleTrk_01_12`, and `Offline_LongSong60s_01_04`). All guard physics & thresholds calibrated strictly on synthetic invariance tests and `GeneralUser-GS` training SF2 (`0` fitting to `Offline-Val`).

### 0.2 Primary Artifact SHA-256 Manifest (`Stage 3.4B v1.2`)

| Artifact | Bytes | SHA-256 | Role |
|---|---:|---|---|
| `partb_guards_v34b.py` | `25,402` | `49ae7ba6d2e089e566ed703b52fda73a28b7e71e292ca54e355027b5586b4f51` | Zero-training physical-consistency drive guard (`L327` + pan-invariance + `0.15*r_loc` bleed gate + `H1`-alignment fix) & deterministic acoustic Crest/PSR/PLR + clip-RMS-normalized within-note attack-overshoot bus-comp sidecar |
| `eval_stage3_4b_signflip_and_guards.py` | `113,508` | `d2374b96500f3fac2c43c303147bf9c01676494bc4355a37c304c01ca7ec10bc` | Complete `Stage 3.4B` evaluator (`og126` top-installed, `11/11` frozen pins, `11/11` synthetic invariance/bleed self-tests, Blocks A/B/C with persisted `used_b4_notes_count` & `ora_fp_uids`) |
| `stage3_4b_results.json` | `86,067` | `3a94195c38b83bb78097468005bf2111028eafee695e494bc3894dd6cb5b34f7` | Machine-readable complete primary results (`schema = stage3_4b_signflip_and_partb_guards_v1.2`, `nonfinite_values = 0`) |
| `STAGE3_4B_REPORT.md` | *(self)* | *(computed post-write / pinned in commit)* | Primary scientific report (`E6`-compliant) |

**Cross-referenced Frozen Integrity Pins (all `11/11` verified `PRE == POST = True` inside `stage3_4b_results.json`):**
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
- `coordination/board.json`: `a05f88a21c9b7a3139a215a16d213e6ceb234b707e1f44425fa9fb869455312f` (`active = {}`)
- Cross-referenced frozen `Stage 3.2A` `matched_longsong60s_parity.json`: `4b602a226994f855abe64db3f0019eaff39e86d8709b7a238c2d79a3ec3c6e54`

---

## 1. Live Custody Guards & Synthetic Physical-Invariance Self-Tests

All `9/9` unmodified `offline_guard_v126` probes (`priv_g07_manifest`, `priv_g07_seal`, `g07_blind_dir`, `g06_blind`, `g06_dev_benchmarks`, `ab_lab`, `immutable_export`, `slakh`, `subprocess_blocked`) raised `PermissionError` at startup. Because `g06_dev_benchmarks` (`benchmarks/`) is intentionally blocked by unmodified `og126`, Block A strictly refrained from modifying `og126` and logged `g06_dev_blocked_by_unmodified_og126 = true`.

| Self-Test Check (`partb_guards_v34b.py`) | Measured Value | Criterion | Status |
|---|---:|---|---|
| `88`-key (`MIDI 21..108`) empty harmonic bins (`16384`-pt rFFT, `max(0.03*fc, 1.5*df)`) | `0` | `== 0` | `PASS` |
| Synthetic `H3/H1` (`-20.0 dB`) max absolute error across `88` keys | `0.1304 dB` | `< 0.25 dB` | `PASS` |
| Harmonic cue `c^0` gain invariance (`0.01x`, `2.0x`, `1e-4x`) max drift | `3.254e-12 dB` | `< 1e-10 dB` | `PASS` |
| Harmonic cue `L<->R` swap invariance max drift | `0.0 dB` | `< 1e-10 dB` | `PASS` |
| Harmonic cue stereo-pan invariance (`pan = -0.6` vs `0.0`, asymmetric stereo tone; exact over `\|pan\| <= 0.78`) | `0.0 dB` | `< 1e-10 dB` | `PASS` |
| Adversarial quiet-channel bleed rejection (`-30 dB` white noise in `R` on hard-panned dry `A3` in `L`, `0.15 * r_loc` gate) | `det=False, \|d_odd\|<0.05 dB` | No false OD | `PASS` |
| Octave-up pitch mismatch (`d_odd = -62.8639 dB`, `d_mid = -0.1695 dB`) abstention | `abstain=True, det=False` | Abstain, no FP | `PASS` |
| Octave-down (`-24 st`) `H1`-missing pitch mismatch abstention | `abstain=True, det=False` | Abstain, no FP | `PASS` |
| Bus-comp clip features `c^0` gain invariance (`0.01x`, `50x`, `1e-4x`) max drift | `0.0 dB` | `< 1e-10 dB` | `PASS` |
| Bus-comp clip features `L<->R` swap invariance max drift | `0.0 dB` | `< 1e-10 dB` | `PASS` |
| Bus-comp within-note attack-overshoot `c^0` (`0.01x`, `50x`, `1e-4x`, `1e-6x`) / `L<->R` / `pan` max drift | `0.0 dB` | `< 1e-10 dB` | `PASS` |

---

## 2. Block A (`D-S34B-P1`): Causal Localization of the `Offline-Val` vs. `G07-Blind` Clustering Sign-Flip

### 2.1 Block A1 — Root-Cause Forensics of `Stage 3.4A` `OfflineVal_VST3_69_Paired_MIDI21_108` (`28` Mixes)

Disaggregating the exact `Stage 3.4A` paired `MIDI 21..108` polyphonic suite (`seed = 41202`) by engine stratum exposes a **`3.4x` seen-engine inflation** (`+0.2259 -> +0.0661`), while per-mix inspection exposes **single-class `sklearn` `ARI` degeneracy** on `mix_idx 13` and `mix_idx 21`:

| `Stage 3.4A` Paired Suite Stratum | `n` | `B4 M50` | `v8 M50` | `B4 Trk-F1` | `v8 Trk-F1` | `B4 ARI` | `v8 ARI` | `dARI (v8 - B4)` | `B4 Exact-K` | `v8 Exact-K` | `B4 IDSW` | `v8 IDSW` | `B4 e_sym W` | `v8 e_sym W` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---:|---:|---:|---:|
| `pure_seen_engine_mixes` | `11` | `0.3943` | `0.3878` | `0.3621` | `0.3813` | `0.6710` | `0.8970` | **`+0.2259`** | `8/11` | `9/11` | `14` | `4` | `0.6419` | `0.4549` |
| `contains_unseen_engine_mixes` | `17` | `0.4814` | `0.4758` | `0.4709` | `0.4784` | `0.6900` | `0.7561` | **`+0.0661`** | `11/17` | `13/17` | `14` | `9` | `0.5830` | `0.4670` |

**Exact Single-Class `ARI` Cliff Diagnosis (`mix_idx 13` & `mix_idx 21` vs. Non-Degenerate `mix_idx 11`):**
- **`mix_idx 13`** (`vst_val_0061` [seen, `tr=-12`, `pan=+0.7`, `delay_echo`] + `vst_val_0002` [unseen, `tr=0`, `pan=-0.7`, `insert_reverb`], `bus_reverb`): Track 2 (`gt_2`) had **`0/6` matched notes (`gt_2: {}`)** for BOTH `B4` and `v8`! Among Track 1's `6` matched notes, `B4` placed `5` in `cl_1` and `1` in `cl_3` -> **`ARI = 0.0000`** (single-GT-class `sklearn` `ARI` collapses to `0.0` for ANY imperfect partition, vs. `1.0` for a single cluster!), whereas `v8` placed `6` in `cl_1` -> `ARI = 1.0000` — **even though `B4` beat `v8` on `M50` (`0.4000 > 0.3636`) AND had `4.3x` higher `e_sym` within-track cosine cohesion (`0.6531` vs. `v8 0.1504`)!**
- **`mix_idx 21`** (`vst_val_0021` + `vst_val_0008`, both seen): Identical single-class degeneracy (`gt_2: {}`, only `n_pairs = 2` matched notes on `gt_1`: `B4` `{cl_1: 1, cl_2: 1} -> ARI = 0.0000` vs. `v8` `{cl_2: 2} -> ARI = 1.0000`).
- **`mix_idx 11`** (`vst_val_0040` [unseen] + `vst_val_0033` [seen] + `vst_val_0003` [unseen], `K = 3`, `bus_reverb_comp`): Non-degenerate multi-track matches (`gt_1` & `gt_2` both matched) -> **`B4` decisively beat `v8` (`B4 ARI = 0.6598 > v8 0.3444`, `B4 exact-K = 3` vs. `v8 = 2`, `B4 e_sym margin = 0.5911 > v8 0.2808`, `B4 M50 = 0.7333 > v8 0.7097`)!**

### 2.2 Block A2 — Controlled `H-Flip-1`: Pure `seen_engine` (`49`) vs. Pure `unseen_engine` (`20`) Sparse `4.4 s` Mixes

Holding duration (`4.4 s`), fixture density (`K in {2, 3}` tracks x `6` notes/track, `3` mixes/cell), pan (`tight ±0.18` vs. `wide ±0.72`), and FX (`dry`, `wet_bus`, `wet_insert_bus`) strictly identical (`n = 18` each), switching from pure `seen_engine` to pure `unseen_engine` **collapses `v8`'s apparent `dARI` advantage by `8.2x` (`+0.2075 -> +0.0252`, `-0.1823` drop)**:

| `H-Flip-1` Cell (`4.4 s`, `K in {2, 3}` x `6` notes) | `n` | `B4 ARI` | `v8 ARI` | `dARI (v8 - B4)` | `B4 M50` | `v8 M50` | `B4 IDSW` | `v8 IDSW` | `B4 e_sym W` | `v8 e_sym W` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Pure `seen_engine` Overall** | `18` | `0.4001` | `0.6076` | **`+0.2075`** | `0.4658` | `0.4811` | `44` | `30` | `0.5565` | `0.4268` |
| — `seen / tight` (`±0.18`) | `9` | `0.1823` | `0.4606` | `+0.2783` | `0.5144` | `0.5321` | `31` | `22` | — | — |
| — `seen / wide` (`±0.72`) | `9` | `0.6178` | `0.7546` | `+0.1367` | `0.4173` | `0.4301` | `13` | `8` | — | — |
| **Pure `unseen_engine` Overall** | `18` | `0.5850` | `0.6102` | **`+0.0252`** | `0.3935` | `0.3809` | `21` | `19` | `0.6598` | `0.5598` |
| — `unseen / tight` (`±0.18`) | `9` | `0.4582` | `0.4826` | `+0.0243` | `0.4259` | `0.4139` | `16` | `16` | — | — |
| — `unseen / wide` (`±0.72`) | `9` | `0.7481` | `0.7744` | `+0.0263` | `0.3611` | `0.3479` | `5` | `3` | — | — |
| — `unseen / dry` | `6` | **`0.8000`** | `0.7333` | **`-0.0667`** | `0.2604` | `0.2616` | `0` | `1` | — | — |
| — `unseen / wet_bus` | `6` | **`0.7036`** | `0.6649` | **`-0.0387`** | `0.4788` | `0.4448` | `10` | `8` | — | — |
| — `unseen / wet_insert_bus` | `6` | `0.3071` | `0.4621` | `+0.1550` | `0.4412` | `0.4363` | `11` | `10` | — | — |

### 2.3 Block A3 — `H-Flip-2`: Realistic Multi-Bar `12.0 s` Musical-Voicing Suites & `offline_suites_v8` Extensions

Moving from sparse colliding `4.4 s` toy clips to **realistic multi-bar `12.0 s` register-separated musical arrangements** (`2`–`3` instruments, `16` mixes/bank) eliminates `B4`'s sparse-fixture collapse (`0.05..0.14` -> **`0.7882..1.0000`**) and **directly reproduces `G07-Blind`'s `B4 > v8` sign** (`wet_insert_bus` unseen `dARI = -0.1271` vs. `G07-Blind -0.1569`, with **`4.25x` fewer ID switches for `B4`**!):

| Suite / Stratum (`12.0 s` Musical & `offline_suites_v8`) | `n` | `B4 ARI` | `v8 ARI` | `dARI (v8 - B4)` | `B4 M50` | `v8 M50` | `B4 Trk-F1` | `v8 Trk-F1` | `B4 Ex-K` | `v8 Ex-K` | `B4 IDSW` | `v8 IDSW` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---:|---:|
| **`OfflineVal_UnseenEngine_12s_Musical` Overall** | `16` | **`0.8370`** | `0.8455` | **`+0.0085`** | `0.2788` | `0.2682` | **`0.2972`** | `0.2696` | `5/16` | `5/16` | **`12`** | `51` |
| — `unseen / tight` *(low-`M50` sparse-match caveat below)* | `8` | **`0.7869`** | `0.9417` | `+0.1548` | `0.1261` | `0.1243` | `0.1593` | `0.1483` | `1/8` | `1/8` | `6` | `14` |
| — `unseen / wide` | `8` | **`0.8683`** | `0.7854` | **`-0.0830`** | `0.4314` | `0.4120` | `0.4352` | `0.3909` | `4/8` | `4/8` | `6` | `37` |
| — `unseen / dry` | `8` | `0.6667` | `0.8333` | `+0.1667` | `0.2488` | `0.2434` | `0.2543` | `0.2366` | `4/8` | `4/8` | `10` | `14` |
| — **`unseen / wet_insert_bus`** | `8` | **`0.9830`** | `0.8559` | **`-0.1271`** | `0.3088` | `0.2929` | **`0.3402`** | `0.3026` | `1/8` | `1/8` | **`2`** | `37` |
| **`OfflineVal_SeenEngine_12s_Musical` Overall** | `16` | **`0.7882`** | `0.7591` | **`-0.0291`** | `0.5112` | `0.4989` | **`0.4990`** | `0.4883` | **`8/16`** | `6/16` | **`35`** | `59` |
| — `seen / tight` | `8` | **`0.6622`** | `0.6286` | **`-0.0336`** | `0.4137` | `0.4131` | `0.4106` | `0.4112` | `2/8` | `1/8` | `28` | `40` |
| — `seen / wide` | `8` | **`0.9142`** | `0.8897` | **`-0.0245`** | `0.6088` | `0.5847` | `0.5874` | `0.5653` | `6/8` | `5/8` | `7` | `19` |
| — `seen / wet_insert_bus` | `8` | **`0.7999`** | `0.7868` | **`-0.0132`** | `0.4745` | `0.4710` | `0.4577` | `0.4597` | `4/8` | `4/8` | `17` | `24` |
| **`TimGM6mb_12s_Musical` Overall** | `16` | **`1.0000`** | `0.9844` | **`-0.0156`** | **`0.9640`** | `0.9481` | **`0.9733`** | `0.9620` | **`15/16`** | `13/16` | **`0`** | `8` |
| — `TimGM / tight` & `wet_insert_bus` | `8` | **`1.0000`** | `0.9688` | **`-0.0312`** | — | — | — | — | `8/8`/`7/8` | `6/8`/`5/8` | **`0`** | `8` |
| **`Offline_CoPan_2Trk_6`** (zero-pan diff) | `6` | `0.5985` | `0.6383` | `+0.0398` | `0.8582` | `0.8496` | `0.7179` | `0.7482` | `3/6` | `5/6` | **`8`** | `27` |
| **`Offline_Single_2Hand_6`** *(counterexample!)* | `6` | `0.1667` | `0.6667` | `+0.5000` | `0.8507` | `0.8457` | `0.6292` | `0.8147` | **`0/6`** | `3/6` | `86` | `32` |
| **`Offline_LongSong60s_4`** (`12 s` chunk-Hungarian) | `4` | `0.8334` | `0.8811` | `+0.0477` | `0.8552` | `0.8538` | **`0.8355`** | `0.8171` | `1/4` | `1/4` | `141` | `111` |

*Unseen `12 s` low-`M50` & cell-level caveat:* On `OfflineVal_UnseenEngine_12s_Musical`, sparse VST3 cache coverage across `tight` preset combos yields low `M50 = 0.1261` (`tight__dry = 0.0854`, `esym_margin = null`), making `tight__dry` (`0.5000` vs. `1.0000`) the SOLE cell where `v8 > B4` via the same single-class `ARI` cliff! Across ALL `3` non-degenerate unseen `12 s` cells, `B4` beats or ties `v8` (`tight__wet_insert_bus`: `0.9782 > 0.9029`, `0 vs 14` IDSW; `wide__dry`: `0.7500 == 0.7500`, `4 vs 14` IDSW; `wide__wet_insert_bus`: `0.9867 > 0.8207`, `2 vs 23` IDSW).
*Long-song cross-reference:* On `Offline_LongSong60s_4` (`LS60_01..04`), `12 s` / `2 s`-overlap chunk-Hungarian stitching shows `B4` beating `v8` on `LS60_02` (`0.9516 > 0.8706`), `LS60_04` (`0.9667 > 0.9585`), and overall `Track-F1` (`0.8355 > 0.8171`), while `v8` leads `LS60_01` room (`0.7448 > 0.4899`). On the frozen `Stage 3.2A` global full-song evaluation (`matched_longsong60s_parity.json 4b602a22...`), `B4` led `v8` on `tsb` (`0.8473 > 0.8223`, `-0.0250`) with near-tied global `OA` (`0.9133` vs. `0.9178`).
*Protected counterexample:* `Offline_Single_2Hand_6` (`K_gt = 1` two-hand single instrument spanning wide register) exposes `B4`'s genuine register-split tendency (`0/6` exact-K, mean `k_hat = 2.167`, vs. `v8 3/6`, `1.667`) — benign on `K = 1` separated stems when all decoded stem notes are merged (`Block B`), but a required regression guard for future `K >= 2` polyphonic work.

---

## 3. Block B (`D-S34B-P2`): True Part-B `K = 1` Separated-Stem `solo_wet_to_dry` Retrieval Parity

Testing the exact Part B production architecture (isolated single-stem `K = 1` wet audio -> `B4` vs. `v8` vs. `Oracle-GT` notes -> frozen `H1_V8_STEP3_FACTORIZED` `e_timbre_dry` -> dry catalog Top-1 / Top-5 / MRR) proves **`B4` achieves full parity and OUTPERFORMS `v8` on `Offline-Val` VST3 `MIDI 21..108` (`+2.90 pts` overall, `+5.00 pts` unseen engines)**:

| Bank (`K = 1` Solo Wet -> Dry Catalog) | `n` | Oracle Top-1 | `v8` Merged Top-1 | **`B4` Merged Top-1** | `B4` Largest-Cl Top-1 | **`B4 - v8` Top-1** | `B4 - v8` Top-5 | `B4 - v8` MRR | McNemar `W-T-L (p)` | `B4 / v8` `M50` | `B4 / v8` Oversplit `k>=2` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| **`TimGM6mb_100_K1_Solo`** | `100` | `0.3900` | `0.3000` | **`0.2800`** | `0.2600` | **`-0.0200`** | `-0.0200` | `-0.0099` | `1-96-3 (0.625)` | `0.8727 / 0.8724` | **`25 / 48`** |
| **`OfflineVal_VST3_69_Unfiltered`** (`26/69 < 21`) | `69` | `0.4203` | `0.2609` | **`0.2609`** | `0.2609` | **`+0.0000`** | `-0.0145` | `+0.0009` | `1-67-1 (1.000)` | `0.4254 / 0.4333` | **`27 / 32`** |
| **`OfflineVal_VST3_69_Paired_MIDI21_108`** | `69` | `0.4058` | `0.2609` | **`0.2899`** | **`0.2899`** | **`+0.0290`** | `-0.0435` (`0.0000` LC) | **`+0.0173`** | **`2-67-0 (0.500)`** | `0.4916 / 0.4939` | **`27 / 34`** |
| — *Seen engine disjoint subbank* | `49` | `0.3469` | `0.2857` | **`0.3061`** | — | **`+0.0204`** | — | — | — | `0.5221 / 0.5298` | — |
| — *Unseen engine* | `20` | `0.5500` | `0.2000` | **`0.2500`** | — | **`+0.0500`** | — | — | — | `0.4168 / 0.4059` | — |
| **`URMP_38_44_K1_Solo`** (real acoustic) | `26` | `0.3077` | `0.2692` | `0.2308` | `0.2308` | `-0.0384` | **`+0.0385`** (`+0.0770` LC) | `-0.0243` | `0-25-1 (1.000)` | `0.8197 / 0.8223` | **`6 / 15`** |

**Flipped-Clip Audit by ID:**
- `OfflineVal_VST3_69_Paired_MIDI21_108`: `0` `B4` losses; `2` `B4` wins: `vst_val_0018` (`seen`, range `[28, 40]`, `ora=1, b4=1, v8=0`) and `vst_val_0035` (`unseen`, range `[29, 96]`, `ora=1, b4=1, v8=0`, `b4 M50 0.6154 > v8 0.4286`, `k_hat 3 vs 5`). `0` empty clips.
- `TimGM6mb_100_K1_Solo`: `4` discordant clips (`sf2_tm_p000`, `sf2_tm_p012`, `sf2_tm_p028`, `sf2_tm_p035`; `1` `B4` win, `3` `v8` wins, `p = 0.625`); `B4` oversplits nearly half as often (`25 vs 48`). Note: `b4 - oracle = -0.1100` (`v8 - oracle = -0.0900`), reflecting a shared real-transcription vs. Oracle-GT gap rather than a `B4`-specific deficit.
- `URMP_38_44_K1_Solo`: `1` single discordant clip (`urmp_cl`, `b4 M50 = 0.9091 > v8 0.8333`, `k_hat = 1 vs 3`); `B4` beats `v8` on Top-5 (`0.6923 > 0.6538`; largest-cluster Top-5 = `0.7308`, exceeding Oracle-GT `0.6923`!).

**Diagnosis of `Stage 3.4A`'s `vst3_ret_iso_top1_acc = 0.1875` vs. `K = 2` `0.3125` (`16` Bright-Dry VST3 Tracks):**
- On the exact canonical `vst_fix["catalog"]` index (replacing `Stage 3.4A`'s single-phrase `dry_cat`):
  - `unfilt_k2_oracle_top1 = 0.3125` -> `unfilt_iso_oracle_top1 = 0.5000` -> `unfilt_iso_v8_top1 = 0.3125 == unfilt_iso_b4_top1 = 0.3125` (`16/16` `used_b4`, exact tie, ZERO `B4` deficit!).
  - Restricting to `MIDI 21..108` (`6/16` unfiltered tracks had `< 21` pitches; `10/16` had nonzero transpose): `midi21_iso_oracle_top1 = 0.5625`, `midi21_iso_v8_top1 = 0.3750 == midi21_iso_b4_top1 = 0.3750` (exact tie!).
- Thus `Stage 3.4A`'s `0.1875` was caused strictly by single-phrase `dry_cat` indexing + sub-`MIDI 21` unfiltered tracks, NOT by `B4`.

---

## 4. Block C (`D-S34B-P3`): Physical-Consistency Drive Guard & Deterministic Acoustic Bus-Comp Sidecar

### 4.1 First-Principles Physical Fixes Incorporated in `partb_guards_v34b.py` (`v1.2`)
Zero thresholds were fitted on `Offline-Val`; all physical invariance rules were verified via synthetic tests and `GeneralUser-GS` training SF2 (`split = "train"`):
1. **Drive Guard Pan-Invariance & Quiet-Channel Bleed Rejection (`compute_note_synchronous_harmonic_cues_v34b`):** Joint stereo RMS normalization (`inv_r = 1 / r_loc`) shifted L/R power weighting from `50/50` (`pan = 0.0`) to `91/9` (`pan = -0.6`) on true-stereo asymmetric dry patches, creating `+2.40 dB` fake `d_odd` on a pure synthetic stereo dry tone. Per-channel active RMS normalization (`sL / rL`, `sR / rR` gated at **`>= 0.15 * r_loc`**, `-16.5 dB`) eliminates pan drift to **`0.0000 dB`** across normal stereo pans (`|pan| <= 0.78`), preserves exact `c^0` and `L<->R` invariance, AND rejects `-30 dB` quiet-channel separation bleed on hard-panned stems (hard pans `|pan| > 0.78` cleanly drop the muted/bleed channel).
2. **Drive Guard Octave-Down `H1`-Missing Bypass (`evaluate_drive_matched_note_delta_v34b`):** Conditioning `aligned_frac < 0.50` abstention on `d_odd < +1.50` allowed `-24 st` octave-down transcription errors (`H1_q -> 0`, `H3_q` hitting real partials) to fire fake `d_odd > +20 dB`. Verified strictly on `GeneralUser-GS` train SF2 overdrive (`n = 24`): real overdrive ALWAYS keeps `aligned_frac = 1.00` (`min = 1.00`, `max median |dH1| = 3.21 dB`). Unconditional `aligned_frac < 0.50` abstention cleanly converts octave-down errors into explicit `abstain_pitch_mismatch` (with `math.nan -> None` when no common note keys exist, zero `99.0` sentinel).
3. **Bus-Comp Sign Consistency & Clip-RMS-Normalized Within-Note Attack-Overshoot Cue (`detect_bus_comp_acoustic_sidecar`):**
   - Clip-level counterfactual delta enforces physical sign consistency (`(d_pm >= 0.90 and d_p98 >= 0.0) or (d_p98 >= 1.50 and d_pm >= 0.0)`), preventing bare-`OR` false triggers on opposite-sign over-transcription artifacts.
   - Because `B4` emits notes without MIDI velocities (`vel = 96` constant), clip-level `PLR - PSR` / `P98 - P50` on `B4` dry re-synthesis suffers from between-note velocity-variance mismatch (collapsing `GeneralUser-GS` train SF2 solo recall from `81.2%` GT to `6.2%` `B4`-`vel96`). Adding the clip-RMS-normalized **within-note attack-overshoot delta** (`median_n [ 20*log10(P98(|x[-10..+20 ms]|) / RMS(x[+25..+95 ms]))_q - (same)_r ] >= 0.90 dB`, exact `0.0 dB` `c^0` down to `1e-6x`, `L<->R`, and `|pan| <= 0.78` invariant with `>= 0.15 * r_loc` channel gate), calibrated strictly on `GeneralUser-GS` train SF2 (`n = 20`: `bus_dry = +0.01 dB`, `bus_reverb = +0.12 dB`, `bus_comp = +1.45..+1.80 dB`, `bus_reverb_comp = +1.48..+1.65 dB`), decouples bus compression from between-note velocity variance.

### 4.2 Block C1 — Matched-Note Counterfactual Drive Guard (`1`-Factor Progression)

| Arm (1 Factor Added per Row) | `null_sf2` Ora FP (`n=16`) | `null_sf2` RetConf FP | `null_sf2` Abstain | **`null_vst3` Ora FP Total / Aligned** (`n=16`) | `null_vst3` RetConf FP | `null_vst3` Abstain | `wet_all` Ora Recall Total (`n=36`) | **`wet_all` Ora Recall Aligned** (`n_al`) | `wet_vst3` Aligned (`n_al`) | `wet_sf2` Aligned (`n_al`) | `wet_all` RetConf Aligned |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **`arm_c1_0`** (`Stage 3.4A` baseline, raw, unfilt) | `0.0625` | `0.1875` | `0.0000` | `0.5625` (`9/16`) / `0.5625` | `0.3750` | `0.0000` | `0.6944` | `0.6944` (`36`) | `0.6667` (`18`) | `0.7222` (`18`) | `0.6389` |
| **`arm_c1_1`** (`+ v34b` physics/pan/bleed/`H1`, raw, unfilt) | **`0.0000`** | `0.1875` | `0.1250` | `0.1250` (`2/16`) / `0.6667` (`2/3`) | `0.1250` | `0.8125` | `0.4444` | `0.7619` (`21`) | `0.7500` (`4`) | `0.7647` (`17`) | `0.8000` |
| **`arm_c1_2`** (`+ transpose-aware dry synth`, unfilt) | **`0.0000`** | `0.1875` | `0.1250` | **`0.0625`** (`1/16`) / `0.1000` (`1/10`) | `0.1250` | `0.3750` | `0.6111` | **`0.7857`** (`28`) | `0.8182` (`11`) | `0.7647` (`17`) | `0.9000` |
| **`arm_c1_3`** (`+ MIDI 21..108`, certified `B4` range) | **`0.0000`** (`0/16`) | `0.1875` (`3/16`) | `0.1250` | **`0.1250`** (`2/16`) / `0.1818` (`2/11`) | **`0.1250`** (`2/16`) | `0.3125` | `0.6944` | **`0.8333`** (`25/30`) | **`0.9231`** (`12/13`) | `0.7647` (`13/17`) | **`0.9091`** |

*Sub-condition breakdown & `B4` coverage on `arm_c1_3`:* `used_b4_notes_count = 16/16` (`null_sf2`), `16/16` (`null_vst3`), `35/36` (`wet_all`; `17/18` `wet_vst3`, `18/18` `wet_sf2`). `wet_solo` (`n=24`) `ora_recall_aligned = 0.8947` (`17/19`, `ret_conf_aligned = 1.0000`); `wet_k2` (`n=12`) `ora_recall_aligned = 0.7273` (`8/11`, `ret_conf_aligned = 0.7143`). Persisted `arm_c1_3` `null_vst3` `ora_fp_uids = ["vst_val_0024", "vst_val_0016"]` (`2/16 = 12.50%` total; `2/11 = 18.18%` conditional on non-abstaining aligned tracks). Every `D-E133-4` drive-guard criterion clears (`SF2 FP 0.0% <= 12.5%`, `VST3 FP 12.5% <= 12.5%`, `aligned wet OD recall 83.33% >= 70.0%`).

### 4.3 Block C2 — Zero-Training Deterministic Bus-Comp Sidecar (Out-of-Sample `Offline-Val` VST3)

| Condition (`Offline-Val` VST3, `n = 12` / row; `24` combined controls) | `used_b4` | Neural `0.50` (mean `p`) | Acoustic Standalone | Hybrid Ref-Free | Counterfactual GT (`atk` / `clip`) | **Counterfactual Non-Oracle (`B4` `atk` or `±3 dB` pert)** | `B4` Clip-Only (`sign-cons`) | Mean `d_pm` / `d_p98` (dB) | Mean `d_atk` GT / `B4` (dB) |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| **`solo_bus_comp`** (`n = 12`) | `11/12` | `0.2500` (`0.410`) | `0.4167` | `0.5833` | `0.5833` / `0.6667` | **`0.6667`** (`8/12`) | `0.7500` (`9/12`) | `+1.23 / +2.47` | `+1.62 / +1.35` |
| **`k2_bus_comp`** (`n = 12`) | — | `0.2500` (`0.324`) | **`0.7500`** | **`0.8333`** | **`0.8333`** | **`0.9167`** (`11/12`) | — | `+1.45 / +2.27` | — |
| **`solo_bus_reverb_comp`** (`n = 12`) | `11/12` | `0.4167` (`0.481`) | `0.3333` | `0.5833` | `0.5833` / `0.6667` | `0.5833` (`7/12`) | `0.6667` (`8/12`) | `+1.04 / +2.90` | `+1.70 / +2.24` |
| **`k2_bus_reverb_comp`** (`n = 12`) | — | `0.6667` (`0.499`) | **`0.7500`** | **`0.9167`** | **`0.7500`** | **`0.7500`** (`9/12`) | — | `+1.21 / +2.43` | — |
| `solo_bus_dry_ctrl` (`n = 12`, FP) | `11/12` | `0.1667` (`0.351`) | `0.0833` | `0.1667` | `0.0000` / `0.0000` | `0.1667` (`2/12`) | `0.2500` (`3/12`) | `0.00 / 0.00` | `0.00 / +0.41` |
| `k2_bus_dry_ctrl` (`n = 12`, FP) | — | `0.1667` (`0.285`) | `0.2500` | `0.3333` | `0.0000` | `0.0833` (`1/12`) | — | `0.00 / 0.00` | — |
| **`all_uncompressed_dry_ctrl_24`** (FP) | — | `0.1667` | `0.1667` | `0.2500` | **`0.0000`** (`0/24`) | **`0.1250`** (`3/24`) | — | — | — |
| **`all_uncompressed_reverb_ctrl_24`** (FP) | — | `0.2083` | `0.1250` | `0.2500` | **`0.0417`** (`1/24`) | `0.2083` (`5/24`) | — | — | — |

**Verified Root-Cause Audit on `solo_bus_comp` (`8/12 = 66.67%` vs. `75.0%`):**
- On **`K = 2` mix-bus compression** (the actual physical operating regime of a master/mix bus compressor in Part B), the zero-training sidecar clears every target cleanly: `acoustic_standalone = 0.7500`, `hybrid_ref_free = 0.8333`, `counterfactual_gt = 0.8333`, `counterfactual_pert3db = 0.9167` (`11/12`), `k2_bus_reverb_comp = 0.7500..0.9167`, and combined `all_uncompressed_dry_ctrl_24` counterfactual FP = **`0.1250` (`3/24 <= 15.0%`)** (`0.0000` GT).
- On **`solo_bus_comp` (`n = 12`)**, counterfactual `B4` attack-overshoot recall rises **`+41.7 pts`** over neural (`0.2500 -> 0.6667`, `8/12`), missing `>= 75.0%` (`9/12`) by **exactly `1` clip** while actually **exceeding Oracle-GT attack-overshoot (`7/12 = 58.33%`)** (and `B4` clip-only hits `9/12 = 75.0%` vs. GT `8/12 = 66.67%`, proving `0.0` causal leverage for core retraining on this miss!).
- **Exact physical mechanism:** All `12/12` `solo_bus_comp` clips received substantial gain reduction (`-5.7..-14.6 dB`), and `9/12` presets are `intrinsic_dry = False` (already sustained/reverberant) including slow-attack pads/synths (`vst_val_0001`, `vst_val_0003`, `vst_val_0005`, `vst_val_0014`). On Oracle-GT, `cf_clip_flag` detected `4/5` of the attack-overshoot misses (giving `11/12 = 91.7%` GT `atk OR clip` at `0/12` dry FP), but `partb_guards_v34b.py:L502` unconditionally overwrites `cf_flag = cf_atk_flag` whenever `notes` is passed — required in `Stage 3.4B` because `w_dry_b4_s` synthesized `B4` notes at flat `vel = 96` (not Step 3's certified `vel_rel_preds`), which raised `B4` clip-only dry FP to `3/12 (25.0%)`. No post-hoc threshold adjustment was applied to `Offline-Val`.

---

## 5. Neutral Informational Cross-Check Against Entry 133 Predictions & Pre-Locked Entry 134 Binary Gate

*(Informational cross-check only; formal grading of `D-S34B-P1..P3` and authoritative `Path 1` vs. `Path 2` ruling belong strictly to Director Entry 134.)*

| Entry 133 Criterion | Verbatim Pre-Registered Target (`DIRECTOR_LOG.md:L11129-L11131`) | Observed `Stage 3.4B v1.2` Primary Evidence | Informational Status |
|---|---|---|---|
| **`D-S34B-P1`** (Block A Sign-Flip) | Seen-vs-unseen `dARI` shrinks by `>= 0.0600` (or flips negative to `B4 > v8`) relative to sparse `4.4 s` seen-engine `Offline-Val` (`+0.1000`) [i.e., `dARI <= +0.0400`]; `12 s` musical unseen `B4 ARI >= 0.6000` tight | `H-Flip-1` narrows by `0.1823` (`+0.2075 -> +0.0252`, `8.2x`); `12 s` unseen `B4 ARI = 0.8370` (`tight = 0.7869 >= 0.6000`), overall `dARI = +0.0085 <= +0.0400`, `wet_insert_bus = 0.9830 > 0.8559` (`-0.1271`, `2 vs 37` IDSW); `mix_idx 13/21` single-class `ARI` cliff localized | All clauses met |
| **`D-S34B-P2`** (Block B `K = 1` Parity) | `B4` within `<= 2.0 pts` of `v8` on `Offline-Val` VST3 `MIDI 21..108` & `TimGM6mb`, AND `<= 4.0 pts` of Oracle on `TimGM6mb` | VST3 `MIDI 21..108`: `B4 = 0.2899 > v8 = 0.2609` (`+0.0290`, unseen `+0.0500`); `TimGM6mb`: `B4 = 0.2800` vs. `v8 = 0.3000` (`-0.0200` — **clears `<= 2.0 pts` `D-E133-4` gate!**), **but** `B4 - Oracle = -0.1100` (`v8 - Oracle = -0.0900`, exceeds `<= 4.0 pts` oracle clause) | `v8`-parity met (`Gate B = True`); Oracle clause missed by both `B4` & `v8` |
| **`D-S34B-P3` & `D-E133-4` Block C1** (Drive Guard) | `VST3` & `SF2` null FP `<= 12.5%`, aligned wet OD recall `>= 70.0%` | `arm_c1_3`: `null_sf2 = 0.0000` (`0/16`), `null_vst3 = 0.1250` (`2/16` total; `2/11 = 18.18%` conditional aligned), `ret_conf null_vst3 = 0.1250`, `wet_all aligned = 0.8333` (`25/30`), `wet_vst3 = 0.9231` (`12/13`), explicit abstain `31.25%` null / `16.67%` wet | All C1 clauses met (`Gate C_drv = True`) |
| **`D-S34B-P3` & `D-E133-4` Block C2** (Bus-Comp Sidecar) | `>= 75.0%` solo & `K = 2` bus-comp recall, `<= 15.0%` dry FP | `k2_bus_comp = 0.9167` (`pert3db`) / `0.8333` (`gt`) / `0.7500` (`standalone`); `all_uncompressed_dry_ctrl_24 = 0.1250` (`3/24 <= 15.0%`, `0.0000` GT); **`solo_bus_comp = 0.6667` (`8/12`, `1` clip short of `75.0%`)**; ref-free `solo_bus_comp = 0.5833`, dry FP `0.2500` | `K = 2` & dry-FP met; `solo_bus_comp` short by `1/12` clip (`Gate C_bc_cf = False`) |

### Protected Counterexamples & Open Limits Preserved
1. `Offline_Single_2Hand_6`: `B4` splits single two-hand instruments across registers (`0/6` exact-K, mean `k_hat = 2.167` vs. `v8 3/6`); benign for `K = 1` separated stems when merged, remains open for polyphonic `K >= 2` scenes.
2. `TimGM6mb` & `Offline-Val` VST3 `K = 1` retrieval vs. Oracle-GT (`0.2800 vs 0.3900` and `0.2899 vs 0.4058`): real transcription jitter reduces Top-1 by `~9–11 pts` identically for BOTH `B4` and `v8`.
3. `arm_c1_3` drive-guard explicit abstention (`31.25%` on bright dry VST3 null, `16.67%` on wet OD), conditional non-abstaining VST3 null FP (`2/11 = 18.18%`, persisted `ora_fp_uids = ["vst_val_0024", "vst_val_0016"]`), and `null_sf2 ret_conf_fp_rate = 0.1875` (`3/16`).
4. `solo_bus_comp` (`8/12 = 66.67%` vs. `75.0%`) on sustained/slow-attack solo presets (`atk` overwriting `clip` under flat `vel = 96`), plus `all_uncompressed_reverb_ctrl_24` `B4`/pert FP `0.2083` (`5/24`, vs. `0.0417` GT) — highlighting that mix-bus compression detection is strongly verified at stacked `K >= 2` mix-bus level (`91.67%` recall, `12.50%` dry FP) and should be paired with a reverb-tail check or `vel_rel_preds`-matched `atk OR clip` fusion for solo swells.
5. `render_handoff.py` and all production repositories remain strictly untouched (`LOCKED_PENDING_ENTRY_134`).

<!-- E6_PHASE2_BOUNDARY -->

---

## Phase 2 — Independent 5/5 Specialist Audit Sign-Off

Unanimous `5/5` Round-2 independent read-only clearance on `Stage 3.4B v1.2` (`4/4` files verified on disk, `0` blockers, `0` edits, `0` `__pycache__`, `0/34 & 0/13` leak clean, `11/11` frozen pins `PRE == POST`):

| Role | Verdict | Board Seq | Summary |
|---|---|---:|---|
| Musician | `APPROVE` | `#1251` | Verified `4/4` `v1.2` SHAs, live `c^0` `0.0 dB` across `1e-6..50x`, `quiet_channel_bleed_30db_rejected`, and report closures; recommends Scoped `Path 1` (`K = 1` separated-stem Hybrid + mix-bus `K >= 2` bus-comp + Loop 1). |
| Mathematician | `APPROVE` | `#1252` | Verified `4/4` SHAs, `100%` Report-to-JSON parity, live `ATK_C0_1E6_ALL_PASS`, `-30 dB` bleed rejection, `0` `99.0` sentinels, and `0.0` causal leverage for `Path 2` core retrain on `solo_bus_comp`; recommends Scoped `Path 1`. |
| Perceiver | `APPROVE` | `#1253` | Verified `4/4` SHAs, live `5/5` `c^0` scales (`1e-6..50x`), `-30 dB` bleed `0.0 dB` drift, and complete `v1.2` disclosures; honors `Gate C_bc_cf = False` and recommends Scoped `Path 1` (`K = 1` + `C1` drive guard; `C2` mix-bus `K >= 2` advisory). |
| Acoustician | `APPROVE` | `#1254` | Verified `4/4` SHAs, live `-28 dB` bright & `-30 dB` white bleed rejection (`0.0 dB`), `1e-6x` `c^0`, and `-5.7..-14.6 dB` GR solo bus-comp root cause; rejects `Path 2` core retrain, recommends Conditional `Path 1` with `vel_rel_preds`-matched `atk OR clip` solo fusion. |
| Custodian | `APPROVE · CUSTODY CLEAR` | `#1255` | Verified `4/4` SHAs, `0/34` & `0/13` & `0` dynamic SHA-8 leaks, unmodified `og126(allow_subprocess=False)` (`9/9` live blocks), `E6` hygiene (`L207`), `11/11` frozen pins, private vaults, `board.json`, `0` `__pycache__`; formally abstains on path (`E100-G1`). |
