# Stage 3.4A Verification Report — Zero-Training Hybrid `B4 -> H1_V8_STEP3_FACTORIZED` Compatibility, `e_sym` Clustering Forensics & Counterfactual Drive-Guard Calibration (`v1.2`)

- **Study Directory:** `R71-Branch-G/branch/studies/G07_stage3_4a_b4_step3_compat/`
- **Authority & Active Gate:** Director Entry 132 `D-E132-1..D-E132-7` (`DIRECTOR_LOG.md:L10992-L11077`), pre-registered checks `D-S34A-P1..P3` (`L11059-L11067`), and automatic reversal check `D-E132-4` (`L11074`).
- **Execution Mode:** Strictly zero-training, zero weight modification, zero `G07-Blind` access, zero retired-blind (`G01..G07`) access, zero edits to frozen anchors or production repositories (`agent-sound-search/`, `stem-desk-host/`, `soul-midi-pipeline/`). Executed on CUDA under unmodified `offline_guard_v126.install_guard_v126(allow_subprocess=False)` and `coordination/board.py run gemini gpu "Stage3.4A_B4_Step3_Compat_v1.2"`.
- **Single-Run Timing & Integrity:** `schema = stage3_4a_b4_step3_compat_v1.2`, `wall_s = 404.56 s` (`rc = 0`, `nonfinite_values = 0`, `frozen_pins_pre_eq_post = true`, `8/8` live `og126` custody/subprocess blocks verified, `coordination/board.json` verbatim `a05f88a21c9b7a3139a215a16d213e6ceb234b707e1f44425fa9fb869455312f`, `0` `__pycache__` directories under `studies/`).

---

## 1. Artifact SHA-256 Manifest & Custody Verification

### 1.1 Study Artifacts (`studies/G07_stage3_4a_b4_step3_compat/`)

| Artifact | Bytes | Lines | `CR` | Trailing `LF` | Leak Scan | Full SHA-256 |
|---|---:|---:|---:|:---:|:---:|---|
| `b4_step3_bridge.py` | 41,790 | 856 | 0 | `True` | `0` | `4bcc0e5f9b258b54428ca6ec0a44c517f86fa2d9d0477d409642bc288025a87d` |
| `eval_stage3_4a_compat.py` | 122,304 | 2,096 | 0 | `True` | `0` | `012dc04feebc0a4df62defa5abaefb93755453fc761491a0b490e77ad6e0865d` |
| `stage3_4a_results.json` | 51,439 | 1,746 | 0 | `True` | `0` | `ac0533dcb98c91a5c6a3067cb874752a6a9c9d67851dc49998b22e35ae399f76` |

### 1.2 Frozen Model & Code Pins (`PRE == POST = True`, `7/7` Exact Match)

| Frozen Anchor | Bytes | Verified SHA-256 | Status |
|---|---:|---|:---:|
| `b4_h1_v7_model.py` | 17,768 | `41ab21a387f713b8d1b0e8af0efbb0378692ee8887dcc31054ecee480fba2c41` | `EXACT` |
| `b4_h1_v74_decoder.py` | 10,407 | `a7dfc73d0fbdfa6356b0c090c105f37d99f2ece0a6c6d7fba142220bfd4c2cfa` | `EXACT` |
| `b4_h1_v74_d256_best.pt` | 41,520,611 | `eb40b75efcb56b5a6c53607136915a3584009090ba766412e9ab1bb37147a141` | `EXACT` |
| `h1_v8_step3_factorized.py` | 28,176 | `ab4881f1b0d0eaa4a3b3944fa04b55b508569c306b4f4e2147bad1d3c40d0dd7` | `EXACT` |
| `core_h1_v8b_adj_best.pt` (read-only internal encoder only) | 44,413,425 | `88ed40aee04b65706ef34787e5089c0af06f046407d8a852c95b8fcfbfcebdad` | `EXACT` |
| `step3_v10_full_best.pt` | 6,719,575 | `8e5db1fbb7eed4d04390d27dd83a50841fc11d718d8c77a5dfa30a6d78387e51` | `EXACT` |
| `step3_adj_best.pt` | 7,036,630 | `f3aa7ac1348dcc7d0aa2de16e8b1f6ccc7e1f1c16b0a8e1e3d686ee338ce3ac7` | `EXACT` |

- **Non-Blind `Offline-Val` Manifest Pin:** `offline_val_manifest_sha256 = d860fbaff6e0cb39e76eca7b9bfd0e38a308388d39227fb3a656ecd771df4239` (strictly non-blind `Offline-Val` `69` VST3 + `100` `TimGM6mb` + `URMP 38..44`).
- **Live `offline_guard_v126` Blocks (`8/8 True`):** `priv_g07_manifest=True`, `priv_g07_seal=True`, `g07_blind_dir=True`, `g06_blind=True`, `ab_lab=True`, `immutable_export=True`, `slakh=True`, `subprocess_blocked=True` (`og126_installed=True`, `og126_allow_subprocess=False`).

---

## 2. Block 1 (`D-S34A-P1`): `B4 -> H1_V8_STEP3_FACTORIZED` Compatibility, Tail-Pooling, Paired Velocity, Edge Cases & `60 s` CUDA Profile

### 2.1 Polyphonic Wet-to-Dry Retrieval (`Oracle-GT` vs. `pred_v8` vs. `pred_b4`)

All queries pass through byte-frozen `H1V8Step3Factorized` (`extract_frozen_core_frame_bundle -> forward_step3_on_tracks`), varying ONLY the external decoded tracks supplied (`Oracle-GT`, `core_h1_v8b_adj` decoded tracks `pred_v8`, or official champion `B4` decoded tracks `pred_b4`). In `v1.2`, `OfflineVal_VST3_69_Paired_MIDI21_108` is constructed as a **true 1-factor paired ablation** of canonical `seed=41202` (`paired_mix_preset_identity = 28/28`, identical preset picks, shuffled pans, `-4..+3 dB` track gain jitter, `intrinsic_dry` insert-FX gating, and bus FX, changing ONLY the candidate pitch pool to sounding `MIDI 21..108`).

| Fixture (`n_tracks`, `n_catalog`) | Arm | Top-1 | Top-5 | MRR | `b4 - v8` Top-1 | `b4 - v8` Top-5 | `b4 - v8` MRR | McNemar `W-T-L` (`p_2s`) | Mix `M50` (`v8` / `b4`) | Mix `ARI` (`v8` / `b4`) | Med `off_abs_ms` (`v8` / `b4`) |
|---|---|---:|---:|---:|---:|---:|---:|:---:|---:|---:|---:|
| **`TimGM6mb_100`** (`70`, `100`, `MIDI 21..108`) | `poly_oracle_gt` | `0.2429` | `0.6286` | `0.4311` | — | — | — | — | — | — | — |
| `TimGM6mb_100` (`70`, `100`) | `poly_pred_v8` | `0.1714` | `0.6143` | `0.3764` | — | — | — | — | `0.8473` | `0.9190` | `14.48` |
| `TimGM6mb_100` (`70`, `100`) | **`poly_pred_b4`** | **`0.1857`** | `0.5857` | `0.3648` | **`+0.0143`** | `-0.0286` | `-0.0116` | `5W-61T-4L` (`1.0000`) | **`0.8617`** | `0.9171` | `21.50` |
| **`OfflineVal_VST3_69` UNFILTERED** (`65`, `69`; `31/65 < 21`, `53/65 < 29`, `22/28` mixes `< 21`, `28/28 < 29`) | `poly_oracle_gt` | `0.3692` | `0.7385` | `0.5092` | — | — | — | — | — | — | — |
| `OfflineVal_VST3_69` UNFILTERED | `poly_pred_v8` | `0.1692` | `0.4615` | `0.2992` | — | — | — | — | `0.4057` | `0.8501` | `100.80` |
| `OfflineVal_VST3_69` UNFILTERED | **`poly_pred_b4`** | **`0.1231`** | `0.4462` | `0.2626` | **`-0.0461`** | `-0.0153` | `-0.0366` | `0W-62T-3L` (`0.2500`) | `0.3861` | `0.7339` | `88.90` |
| **`OfflineVal_VST3_69_Paired_MIDI21_108`** (`65`, `69`; `28/28` preset identity, `0/65 < 21`, `43/65 < 29`) | `poly_oracle_gt` | `0.3538` | `0.6923` | `0.4991` | — | — | — | — | — | — | — |
| `OfflineVal_VST3_69_Paired_MIDI21_108` | `poly_pred_v8` | `0.2308` | `0.4615` | `0.3390` | — | — | — | — | `0.4412` | `0.8031` | `100.80` |
| `OfflineVal_VST3_69_Paired_MIDI21_108` | **`poly_pred_b4`** | **`0.1692`** | **`0.3692`** | **`0.2753`** | **`-0.0616`** | **`-0.0923`** | **`-0.0637`** | `0W-61T-4L` (`0.1250`) | **`0.4472`** | **`0.6832`** | `95.45` |

- **Zero Empty Tracks:** `b4_empty_tracks = 0` and `v8_empty_tracks = 0` across all `3` polyphonic fixtures (`200` total tracks).
- **`URMP 38..44` Solo Wet Anchor Parity (`n = 26`):** `top1 = 0.3077`, `top5 = 0.6923`, `mrr = 0.4686`.
- **Exact Flipped-Track Ledger (`flipped_tracks_b4_vs_v8`, persisted verbatim in `stage3_4a_results.json`):**

| Fixture | `mix_idx` / `track_idx` | `uid` | Target Pitch Range | Companion Pitch Ranges | `ora` / `v8` / `b4` Top-1 | `f50_v8` / `f50_b4` | `mix_v8_ari` / `mix_b4_ari` |
|---|---|---|---|---|:---:|---:|---:|
| Unfiltered `VST3` | `1` / `0` | `vst_val_0030` | `[36, 96]` | `[28, 72]` | `1 / 1 / 0` | `0.7692` / `0.7500` | `1.0000` / `1.0000` |
| Unfiltered `VST3` | `13` / `0` | `vst_val_0061` | `[40, 72]` | `[20, 84]` | `0 / 1 / 0` | `0.6667` / `0.7143` | `1.0000` / `0.0000` |
| Unfiltered `VST3` | `21` / `0` | `vst_val_0021` | `[28, 69]` | `[20, 81]` | `0 / 1 / 0` | `0.2857` / `0.0000` | `1.0000` / `null` |
| Paired `MIDI 21..108` | `1` / `0` | `vst_val_0030` | `[36, 96]` | `[28, 72]` | `1 / 1 / 0` | `0.7692` / `0.7500` | `1.0000` / `1.0000` |
| Paired `MIDI 21..108` | `11` / `0` | `vst_val_0040` | `[40, 84]` | `[24, 84]`, `[24, 64]` | `1 / 1 / 0` | `0.8000` / `0.6667` | `0.3444` / `0.6598` |
| Paired `MIDI 21..108` | `13` / `0` | `vst_val_0061` | `[40, 72]` | `[40, 84]` | `0 / 1 / 0` | `0.6316` / `0.6667` | `1.0000` / **`0.0000`** |
| Paired `MIDI 21..108` | `21` / `0` | `vst_val_0021` | `[28, 69]` | `[40, 84]` | `0 / 1 / 0` | `0.3333` / `0.1538` | `1.0000` / **`0.0000`** |

- **Critical True Paired Ablation Finding (`d_e132_4_automatic_reversal_to_option2_triggered_unfiltered = True` AND `d_e132_4_automatic_reversal_to_option2_triggered_midi21_108 = True`):**
  - Removing the `v1.0` unpaired fixture confounds (`double-wetting 40/69 presets` + `seed=41299` vs `seed=41202`) **reverses the `v1.0` `MIDI 21..108` sign**: on the true 1-factor paired `seed=41202` `MIDI 21..108` fixture (`0/65 < MIDI 21`, `43/65 < MIDI 29`), **`poly_pred_b4` (`0.1692`, `11/65`) trails `poly_pred_v8` (`0.2308`, `15/65`) by `-0.0616` Top-1 (`-0.0923` Top-5, `-0.0637` MRR; McNemar `0W-61T-4L`, `p = 0.1250`)**, triggering **`d_e132_4_automatic_reversal_to_option2_triggered_midi21_108 = True`** alongside `unfiltered = True` (`-0.0461`, `0W-62T-3L`, `p = 0.2500`).
  - Dissecting the mechanism: on `OfflineVal_VST3_69_Paired_MIDI21_108`, `B4` **outperforms `v8` on note transcription (`b4_m50 = 0.4472 > v8_m50 = 0.4412`)**, yet trails `v8` on clustering **`ARI` by `-11.99 pts` (`b4_ari = 0.6832` vs. `v8_ari = 0.8031`)** — the exact same sparse-`Offline-Val` clustering sign-flip observed in Block 2 (`v8` `+0.1000 ARI > B4`, opposite to `G07-Blind` where `B4` beat `v8` by `+0.0768 ARI`). On `mix_idx 13` (`vst_val_0061` `[40, 72]` + companion `[40, 84]`, **zero notes `< MIDI 40`**), `B4` had higher `f50` (`0.6667` vs. `0.6316`) yet `mix_b4_ari = 0.0000` vs. `mix_v8_ari = 1.0000`; on `mix_idx 21` (`[28, 69] + [40, 84]`), `mix_b4_ari = 0.0000` vs. `1.0000` and `f50` dropped (`0.1538` vs. `0.3333`); `mix_idx 11` (`vst_val_0040` `[40, 84]`) had two companion tracks reaching `MIDI 24 < 29` (`f50 0.6667` vs. `0.8000`); and `mix_idx 1` (`vst_val_0030`) had companion reaching `MIDI 28 < 29`.
  - Meanwhile, on `TimGM6mb_100` (`n = 70`, `MIDI 21..108`), `poly_pred_b4` beats `poly_pred_v8` on Top-1 (`0.1857` vs. `0.1714`, `+0.0143`, `5W-61T-4L, p = 1.0000`, `b4_m50 0.8617 > v8 0.8473`, `b4_ari 0.9171 vs. 0.9190`). Both fixtures and all `4` flipped tracks are logged transparently for Entry 133 adjudication under `D-E132-4`.

### 2.2 `K = 2` FX Disentanglement & `off_abs_ms` Tail-Pooling Sensitivity (`n = 72` Tracks / `36` Mixes)

| Arm | `bus_same` | `bus_diff` | **`bus_axis`** | `ins_same_dm` | `ins_diff_sm` | **`ins_axis`** | `insert_fam` | `bus_fam` | **`rt60_r`** | `drive_r` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `oracle_gt` | `0.9486` | `0.3269` | `+0.6217` | `0.5934` | `0.1713` | `+0.4221` | `0.6389` | `0.5139` | `0.7871` | `0.6366` |
| `pred_v8` | `0.9464` | `0.3245` | `+0.6219` | `0.5805` | `0.1712` | `+0.4094` | `0.6389` | `0.5139` | `0.8071` | `0.5968` |
| **`pred_b4`** | **`0.9312`** | **`0.3199`** | **`+0.6113`** | **`0.5729`** | **`0.2062`** | **`+0.3667`** | `0.5972` | **`0.5417`** | **`0.7875`** | `0.5372` |
| `pred_b4_tail_capped` (`<= 0.55 s`) | `0.9312` | `0.3169` | `+0.6143` | `0.5718` | `0.2070` | `+0.3648` | `0.5972` | `0.5556` | `0.7858` | `0.5341` |

- **Tail-Pooling Sensitivity Verdict:** Despite looser median offset error (`b4_med_off_abs_ms = 39.45 ms` vs. `v8_med_off_abs_ms = 26.18 ms`), `pred_b4` clears all `3/3` `D-S34A-P1(b)` FX gates (`ins_axis = +0.3667 >= +0.3500`, `bus_axis = +0.6113 >= +0.5200`, `rt60_r = 0.7875 >= 0.7200`, `bus_fam_acc = 0.5417 > Oracle 0.5139`). Capping `B4` durations at `<= 0.55 s` changes `ins_axis` by `-0.0019`, `bus_axis` by `+0.0030`, and `rt60_r` by `-0.0017`; offset error correlates weakly with `rt60` error (`r = +0.1644`) and `bus_same` cosine (`r = +0.1335`).

### 2.3 Unbiased Paired Matched-Note Velocity Parity, Edge Cases, Exact Synthetic `c^0` Verification & `60.0 s` Stereo CUDA Profile

In `v1.2`, VST3 velocity clips are drawn from stratified `resp_vids` strictly on verified multi-velocity `vel_map` pitches (`>= MIDI 21`), disaggregated by `SF2` vs. `VST3`, and scored on the exact paired common-clip intersection (`oracle_gt` vs. `pred_v8` vs. `pred_b4`) alongside full unpaired coverage:

| Subset (`n_clips`) | `oracle_gt` `r` / `MAE_rel` | `pred_v8` `r` / `MAE_rel` | **`pred_b4` `r` / `MAE_rel`** | `b4 - v8` `r` |
|---|---:|---:|---:|---:|
| **All Paired Common (`22`)** | `0.9049` / `7.191` | `0.8983` / `6.665` | **`0.8996` / `7.097`** | **`+0.0013`** |
| **SF2 Paired Common (`15`)** | `0.9328` / `5.258` | `0.9309` / `5.055` | **`0.9269` / `5.195`** | `-0.0040` |
| **VST3 Paired Common (`7`)** | `0.8450` / `11.333` | `0.8282` / `10.113` | **`0.8410` / `11.172`** | **`+0.0128`** |
| All Unpaired Coverage (`32` / `22` / `22`) | `0.7681` / `8.083` | `0.8983` / `6.665` | `0.8996` / `7.097` | — |
| SF2 Unpaired Coverage (`16` / `15` / `15`) | `0.9350` / `5.183` | `0.9309` / `5.055` | `0.9269` / `5.195` | — |
| VST3 Unpaired Coverage (`16` / `7` / `7`) | `0.6013` / `10.984` | `0.8282` / `10.113` | `0.8410` / `11.172` | — |

- **Velocity Parity Verdict:** On exact paired common clips (`vel_map >= MIDI 21`), `pred_b4` matches `oracle_gt` within `0.0053 r` overall (`0.8996` vs. `0.9049`), beats `pred_v8` by **`+0.0128 r` on VST3 (`0.8410` vs. `0.8282`, matching `oracle_gt 0.8450` within `0.0040 r`)**, and stays within `0.0040 r` of `pred_v8` on SF2 (`0.9269` vs. `0.9309`). Unpaired VST3 coverage (`7/16` matched `>= 4` notes for both `v8` and `b4`, identical recall) is disclosed explicitly.
- **Edge-Case Robustness, Exact Parity & Synthetic `16384`-pt `c^0` Harmonic Proof (`all_edge_cases_clean = True`, `0` NaN/Inf/Crash):**
  - `digital_silence`: `status = silent_or_short`; `empty_track_list`: `status = no_active_tracks`; `mixed_empty_active`: `status = ok, nonfinite = 0`; `single_note`: `status = ok, nonfinite = 0`; `dense_k4_to_6`: `6/6 ok, nonfinite = 0, k_hats = [4, 4, 5, 5, 4, 4]`.
  - **Exact Short-Clip Parity (`<= 12.0 s`):** `short_clip_exact_parity_max_diff = 0.0`; `b4_single_arm_exact_parity = True`.
  - **Long-Song `6.0 s` OA vs. `12.0 s` Direct Parity (`11.5 s` clip):** `e_timbre_dry` cosine = `0.99576`, `e_fx_insert` cosine = `0.99998`, `e_fx_bus` cosine = `1.00000`.
  - **Live Synthetic Harmonic & `c^0` Assertion (`E1 41.2 Hz`, `E2 82.4 Hz`, `B2 123.5 Hz`, `A3 220.0 Hz`; true `H3/H1 = -20.0 dB`, tested across `gain in {0.5, 2.0, 1e-4}` vs. `1.0`):** `harmonic_cues_synthetic_h3_max_err_db = 0.0839 dB`, `harmonic_cues_synthetic_c0_max_drift_db = 2.956e-12 dB` (`0/88` empty bins across `MIDI 21..108`, local-RMS normalized, `win_len <= 4096` clamped to `[onset, offset]`, zero-padded `nfft = 16384`, `np.max` peak power in `max(0.03*fc, 1.5*df)`, `m_tot` spanning `25..18000 Hz`).
- **`60.0 s` Stereo CUDA Peak VRAM & Wall-Time Latency Profile (`long_chunk_s = 6.0 s`, CPU-staged accumulators):**

| Pipeline | `dur_s` | `wall_s` | Wall Ratio vs. `B4` | Peak CUDA VRAM (`GB`) | Events / `k_hat` | Non-Finite |
|---|---:|---:|---:|---:|---:|---:|
| `B4`-only (single-arm official decoder) | `60.0` | `64.018` | `1.000x` | `3.4133` | `327` / `4` | `0` |
| **Sequential Hybrid (`B4` -> `H1_V8_STEP3_FACTORIZED`)** | **`60.0`** | **`69.783`** | **`1.090x`** | **`3.4133`** | `327` / `4` | **`0`** |

  - Sequential Step 3 readout adds **`+5.765 s` (`+9.0%`, `1.090x <= 3.5x`)** and **`+0.0000 GB` peak VRAM (`3.4133 GB <= 4.0 GB`)** over `B4`-only on `60.0 s` stereo `44.1 kHz` audio.

---

## 3. Block 2 (`D-S34A-P2`): Zero-Training Read-Only `e_sym` Clustering Forensics (`B4` vs. `core_h1_v8b_adj`)

### 3.1 Non-Blind `Offline-Val` `2 x 3` `pan x fx` Matrix (`36` Mixes, `dur = 4.4 s`, `K in {2, 3, 4}`, `6` Notes/Track Pre-Filtered to Sounding `MIDI 21..108`)

| Slice (`n`) | `B4` `ARI` | `v8` `ARI` | `dARI (v8-B4)` | `B4` `TrkF1` | `v8` `TrkF1` | `B4` `k_hat` | `v8` `k_hat` | `B4` `idsw` | `v8` `idsw` | `B4` `esym_w` | `v8` `esym_w` | `d_esym_w` | `B4` `esym_m` | `v8` `esym_m` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Overall (`36`)** | `0.5693` | `0.6693` | **`+0.1000`** | `0.4825` | `0.5175` | `3.167` | `2.889` | `99` | `76` | `0.5565` | `0.5607` | `+0.0042` | `0.2671` | `0.2816` |
| `tight` OR `wet_insert_bus` (`24`) | `0.4969` | `0.5528` | `+0.0559` | `0.4526` | `0.4809` | `3.167` | `2.917` | `76` | `67` | `0.5319` | `0.5625` | `+0.0306` | `0.2253` | `0.2329` |
| `pan = tight` (`18`) | `0.4139` | `0.4855` | `+0.0716` | `0.4158` | `0.4411` | `3.056` | `2.889` | `63` | `55` | `0.5218` | `0.5807` | `+0.0589` | `0.2242` | `0.2200` |
| `pan = wide` (`18`) | `0.7074` | `0.8327` | `+0.1253` | `0.5493` | `0.5939` | `3.278` | `2.889` | `36` | `21` | `0.5912` | `0.5407` | **`-0.0504`** | `0.3099` | `0.3432` |
| `fx = dry` (`12`) | `0.5419` | `0.6715` | `+0.1296` | `0.4925` | `0.5262` | `3.000` | `2.917` | `25` | `19` | `0.5387` | `0.5414` | `+0.0027` | `0.2534` | `0.2993` |
| `fx = wet_bus` (`12`) | `0.5831` | `0.7344` | `+0.1513` | `0.4859` | `0.5293` | `3.167` | `2.833` | `42` | `25` | `0.5558` | `0.5841` | `+0.0284` | `0.2963` | `0.2850` |
| `fx = wet_insert_bus` (`12`) | `0.5814` | `0.5961` | `+0.0146` | `0.4692` | `0.4970` | `3.333` | `2.917` | `32` | `32` | `0.5750` | `0.5565` | **`-0.0184`** | `0.2516` | `0.2605` |
| Cell `tight__dry` (`6`) | `0.3307` | `0.3763` | `+0.0457` | `0.3438` | `0.3649` | `3.000` | `2.833` | `17` | `17` | `0.4669` | `0.5517` | `+0.0848` | `0.1853` | `0.2208` |
| Cell `tight__wet_bus` (`6`) | `0.4804` | `0.6207` | `+0.1403` | `0.5281` | `0.5645` | `3.000` | `3.000` | `27` | `18` | `0.5107` | `0.5852` | `+0.0745` | `0.2128` | `0.1900` |
| Cell `tight__wet_insert_bus` (`6`) | `0.4172` | `0.4325` | `+0.0153` | `0.3755` | `0.3937` | `3.167` | `2.833` | `19` | `20` | `0.5877` | `0.6051` | `+0.0173` | `0.2746` | `0.2492` |
| Cell `wide__dry` (`6`) | `0.7180` | `0.9175` | `+0.1995` | `0.6413` | `0.6875` | `3.000` | `3.000` | `8` | `2` | `0.6105` | `0.5312` | **`-0.0793`** | `0.3216` | `0.3778` |
| Cell `wide__wet_bus` (`6`) | `0.6859` | `0.8481` | `+0.1623` | `0.4437` | `0.4940` | `3.333` | `2.667` | `15` | `7` | `0.6008` | `0.5830` | **`-0.0178`** | `0.3797` | `0.3799` |
| Cell `wide__wet_insert_bus` (`6`) | `0.7183` | `0.7324` | `+0.0141` | `0.5630` | `0.6003` | `3.500` | `3.000` | `13` | `12` | `0.5622` | `0.5080` | **`-0.0542`** | `0.2285` | `0.2718` |

### 3.2 `12.0 s` Multi-Bar Follow-Up (`16` Mixes, `~20-30` Notes/Track) & Chromatic `K = 1` Single-Stream Controls (`20` Clips)

| `12.0 s` Multi-Bar Cell (`n = 4`) | `B4` `ARI` | `v8` `ARI` | `dARI` | `B4` `k_ex` | `v8` `k_ex` | `B4` `idsw` | `v8` `idsw` | `B4` `esym_w` | `v8` `esym_w` | `d_esym_w` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `tight__dry` | `0.1450` | `0.2296` | `+0.0846` | `+2.00` | **`+2.50`** | `81` | `75` | `0.4457` | `0.5733` | `+0.1276` |
| **`tight__wet_insert_bus`** | **`0.0501`** | `0.0219` | **`-0.0282`** | `+2.00` | `+1.25` | **`46`** | `52` | `0.4164` | `0.5234` | `+0.1070` |
| `wide__dry` | `0.6718` | `0.7513` | `+0.0795` | `+1.00` | `+0.75` | `51` | `32` | `0.4823` | `0.3161` | **`-0.1661`** |
| `wide__wet_insert_bus` | `0.7613` | `0.8445` | `+0.0832` | `+1.00` | `+0.50` | `32` | `22` | `0.5065` | `0.4481` | **`-0.0584`** |

In `v1.2`, all `8/8` `low_3rd_dyads` clips render genuine chromatic bass/low-keys minor/major 3rd dyads (`TimGM6mb`, zero uncached unison fallbacks) and emit explicit `(n_k0, n_k1, n_kge2)` distributions:

| `K = 1` Single-Stream Control (`n`) | `B4` `exact_k1` (`k0/k1/k>=2`) | `v8` `exact_k1` (`k0/k1/k>=2`) | `B4` `esym_within_cos` | `v8` `esym_within_cos` | `d_esym_w (v8-B4)` |
|---|---:|---:|---:|---:|---:|
| `low_3rd_dyads` (`8`, chromatic `TimGM6mb`) | `8/8` (`0/8/0`) | `8/8` (`0/8/0`) | `0.9533` | `0.9662` | `+0.0129` |
| `m904b_null` (`4`) | `4/4` (`0/4/0`) | `4/4` (`0/4/0`) | `0.9883` | `0.9544` | `-0.0339` |
| `m305_linked` (`4`) | `4/4` (`0/4/0`) | `4/4` (`0/4/0`) | `0.9742` | `0.9110` | **`-0.0632`** |
| `m906_rolled` (`4`) | `4/4` (`0/4/0`) | `4/4` (`0/4/0`) | `0.9496` | `0.9346` | `-0.0150` |

### 3.3 Guarded Scalar Threshold Sweep on `core_h1_v8b_adj` (`1D` `dist_thr` & `2D` `dist_thr x merge_cos_thr`)

| `dist_thr` (`merge_cos_thr = 0.72`) | `v8_ari` | `delta_ari_vs_default` | `v8_track_f1` | `v8_exact_k` | `v8_mean_k_hat` | `v8_idsw` | `k1_exact_k1` | `ari_gap_recovered_frac` |
|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `0.30` | `0.6636` | `-0.0057` | `0.5163` | `21/36` | `2.861` | `77` | `20/20` | `null` |
| `0.35` / `0.40` | `0.6636` | `-0.0057` | `0.5163` | `20/36` | `2.889` | `77` | `20/20` | `null` |
| **`0.45` (default, 1D peak)** | **`0.6693`** | **`0.0000`** | `0.5175` | `20/36` | `2.889` | `76` | `20/20` | `null` |
| `0.50` | `0.6693` | `0.0000` | `0.5175` | `20/36` | `2.833` | `76` | `20/20` | `null` |
| `0.55` | `0.6631` | `-0.0062` | `0.5220` | `24/36` | `2.806` | `74` | `20/20` | `null` |
| `0.60` | `0.6626` | `-0.0067` | `0.5221` | `27/36` | `2.778` | `74` | `20/20` | `null` |
| `0.65` | `0.6450` | `-0.0243` | `0.5183` | `26/36` | `2.694` | `75` | `20/20` | `null` |
| `0.75` | `0.6135` | `-0.0558` | `0.4977` | `21/36` | `2.472` | `58` | `20/20` | `null` |
| `1.05` | `0.4152` | `-0.2541` | `0.4125` | `8/36` | `1.611` | `9` | `20/20` | `null` |
| **2D Best (`dist_thr=0.45, merge_cos_thr=0.80`)** | **`0.6693`** | **`0.0000`** | — | — | — | — | — | `null` |

- **Key Forensic Finding (Domain Dissociation Confirmed After Pre-Filtering `MIDI 21..108`):**
  - Even after pre-filtering VST3 candidate pools to sounding `MIDI 21..108`, sparse `4.4 s` `Offline-Val` mixes (`6` notes/track) show `v8 ARI = 0.6693 > B4 ARI = 0.5693` (`dARI = +0.1000`, `b4_vs_v8_ari_gap = -0.1000`, `v8_minus_b4_mean_k_hat = -0.278`, `idsw 76 vs 99`) — the **exact opposite sign** of `G07-Blind` (`B4 0.7755 > v8 0.6987`, `-0.0768`). `D-S34A-P2`'s directional ARI/oversplit/tight-cohesion predictions on `Offline-Val` remain **falsified**.
  - Simultaneously, `v8` consistently exhibits lower within-track `e_sym` cosine cohesion on `pan = wide` (`-0.0504` on `4.4 s`; `-0.1661` dry / `-0.0584` wet on `12.0 s`), `wet_insert_bus` (`-0.0184`), `3/4` `K = 1` controls (`m904b_null -0.0339`, `m305_linked -0.0632`, `m906_rolled -0.0150`), and reverses ARI on `12.0 s tight__wet_insert_bus` (`0.0219 < 0.0501`, `idsw 52 > 46`), while `1D` and `2D` sweeps both peak at default `dist_thr = 0.45` (`delta_ari_vs_default = 0.0000`, `ari_gap_recovered_frac = null` cleanly guarded).

---

## 4. Block 3 (`D-S34A-P3`): Unbiased `16384`-pt Exact-`c^0` Counterfactual Drive Guard & Tri-Signal Velocity Abstention

### 4.1 Dry-Catalog & Counterfactual Harmonic-Delta Overdrive Guard (`clean_dry_bright_null` `16` SF2 + `16` VST3 vs. `36` Wet-Overdrive Tracks)

In `v1.2`, `compute_note_synchronous_harmonic_cues` fixes all low-register bin dropouts (`nfft = 16384`, `25..18000 Hz`, local-RMS `c^0` invariance verified `<= 2.96e-12 dB`), `null_clips` matches exact per-track normalization with `_render_dry_mix_for_uids` (`0.0000 dB` dry-vs-dry oracle mean), and Block 3 reports BOTH non-tautological `+-3 dB` balance-perturbed `K = 2` oracle mixes AND end-to-end Part B isolated-stem re-synthesis on `B4`-decoded notes (`partb_iso_b4_*`):

| Detector / Mode | `SF2` Null FP (`n=16`) | **`VST3` Null FP (`n=16`)** | **`All` Wet OD Recall (`n=36`)** | `VST3` Wet (`n=18`) | `SF2` Wet (`n=18`) | `Solo` Wet (`n=24`) | `K=2` Wet (`n=12`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Raw Neural Single-Clip (`argmax == 1`) | `0.0000` (`0/16`) | `0.3125` (`5/16`) | `0.3889` (`14/36`) | `0.3889` | `0.3889` | — | — |
| Static Dry-Catalog Guard (Oracle Preset, Unmatched Phrase) | `0.0000` (`0/16`) | `0.0625` (`1/16`) | `0.1389` (`5/36`) | — | — | — | — |
| Static Dry-Catalog Guard (Top-1 Retrieved, Unmatched Phrase) | `0.0000` (`0/16`) | `0.0000` (`0/16`) | `0.1667` (`6/36`) | — | — | — | — |
| Matched-Note `K=2` Level-Matched Oracle (Sanity Baseline) | `0.0000` (`0/16`) | `0.0000` (`0/16`) | **`0.8333` (`30/36`)** | `0.8333` | `0.8333` | `0.8750` | `0.7500` |
| **Matched-Note `K=2` Oracle + `+-3 dB` Balance & `pan=0` Perturbation (Non-Tautological)** | **`0.0625` (`1/16`)** | **`0.0625` (`1/16`)** | **`0.8333` (`30/36`)** | — | — | — | **`0.7500`** |
| Matched-Note `K=2` Top-1 Retrieved (Unfiltered `ret_k2_top1 = 0.3125`) | `0.2500` (`4/16`) | `0.5625` (`9/16`) | `0.7500` (`27/36`) | — | — | — | — |
| **Part B Isolated Stem + `B4`-Decoded Notes (`Oracle` Dry Preset)** | **`0.0625` (`1/16`)** | **`0.5625` (`9/16`)*** | **`0.8611` (`31/36`)** | **`0.9444`** | `0.7778` | **`0.9167`** | **`0.7500`** |
| Part B Isolated Stem + `B4`-Decoded Notes (`Top-1 Retrieved`, Unfiltered) | `0.1875` (`3/16`) | `0.6875` (`11/16`) | `0.8056` (`29/36`) | — | — | — | — |
| Part B Isolated Stem + `B4`-Decoded Notes (`Top-1 Retrieved`, Conf-Gated `cos>=0.70 OR raw`) | **`0.0625` (`1/16`)** | **`0.5625` (`9/16`)*** | **`0.8056` (`29/36`)** | `0.7778` | **`0.8333`** | — | — |

- **Verified Separation & Complete Failure-Mode Disclosures (Zero Spin):**
  - **Unbiased `16384`-pt Harmonic Separation (Oracle GT Notes):** Exact level-matched oracle dry-vs-dry shows `mean_mn_ora_delta_odd_db_null_vst3 = 0.0000 dB`, `mean_mn_ora_delta_mid_db_null_vst3 = 0.0000 dB`, and **`0/16 (0.0000)`** FP on BOTH SF2 and VST3. Under non-tautological `+-3 dB` track-balance & `pan=0` perturbation (`pert3db`), false-drive rate stays **`6.25% (1/16 <= 12.5%)`** on BOTH SF2 and VST3 while wet OD recall reaches **`83.33% (30/36 >= 75.0%)`** (`+4.1055 dB` mean odd-harmonic excess, `+1.9725 dB` mean mid-band excess; `solo 87.50%`, `K=2 75.00%`).
  - **(*) Critical End-to-End `B4`-Note Disclosure (`vst3_partb_iso_b4_ora_false_drive_rate = 0.5625 [9/16]` vs. `sf2_partb_iso_b4_ora = 0.0625 [1/16]`):**
    - On clean `SF2` stems (`MIDI 21..108`, where `B4` transcribes accurately), end-to-end Part B isolated-stem counterfactual re-synthesis achieves **`6.25% (1/16)` null FP** (both Oracle and confidence-gated Top-1 Retrieved!) and **`83.33% (15/18)` confidence-gated wet OD recall**.
    - Conversely, on bright dry `Offline-Val` VST3 stems (`null_vst`, where `B4` has high note/octave error and misses `< MIDI 21/29` notes), synthesizing `w_iso_dry_ora` on `B4`'s mis-transcribed pitches (`notes_iso`) breaks spectral parity against `w_iso`: `mean_partb_iso_ora_delta_odd_db_null_vst3 = -2.4061 dB` (individual raw-FP tracks show `-7.9192` to `-21.3537 dB` in `vst3_raw_fp_details`), triggering `delta_mid_db >= 1.5 dB` false positives on **`9/16 (56.25%)` VST3 nulls** even with the Oracle dry preset!
    - Simultaneously, unfiltered Top-1 retrieval error (`vst3_ret_k2_top1_acc = 0.3125`, `vst3_ret_iso_top1_acc = 0.1875`, `all_ret_k2_top1_acc = 0.5556`, `all_ret_iso_top1_acc = 0.3611`) elevates `matched_note_k2_ret` VST3 null FP to `0.5625 (9/16)` and `partb_iso_b4_ret` to `0.6875 (11/16)`. Thus, in Part B, matched-note drive detection requires BOTH verified preset retrieval confidence AND verified note/pitch alignment on the isolated stem before engaging `delta_mid_db` overdrive flagging.

### 4.2 Tri-Signal DAW Velocity Abstention Audit (`decide_velocity_abstention`, Aligned to `eval_g07_blind.py`)

| Regime (`n`) | Metric | Neural-Only (`v1.0` `vel_flat_prior`) | Tri-Signal (`v1.2`) | Persisted Diagnostics (`stage3_4a_results.json`) |
|---|---|---:|---:|---|
| `offline_val_flat_vst3` (`35`) | Flat-instrument abstention recall | `0.3143` (`11/35`) | **`1.0000` (`35/35`)** | Physical `vel_range_db < 2.5 dB` catches `100%` of flat VST3s |
| `timgm_organ_harpsi` (`24`, `flat_vel_override=80`) | Flat-instrument abstention recall | `0.5000` (`12/24`) | **`0.5000` (`12/24`)** | Aligned `is_organ_harpsi` filter (includes `p=6` Harpsichord) |
| `const_vel96_piano` (`21`, `0..7` vel-id, excl. `p=6`) | Non-abstention precision | `1.0000` (`21/21`) | **`1.0000` (`21/21`)** | `0/21` false abstentions; `hold_const_rate = 0.5714 (12/21)` |
| `dynamic_vst3` (`20`) | `apply_relative_vel` rate | — | **`0.6000` (`12/20`)** (`catalog_vel_range_physical=True`) vs. `0.4000` (`8/20`) without override | Verified physical VST3 `vel_range_db >= 2.5 dB` eliminates neural flat-prior false silences (`+20.0 pp`) while keeping SF2 organ safety intact |
| `solo_bus_comp` (`12` solo VST3) | `bus_comp_caution` recall (`>= 0.50`) | — | `0.2500` (`3/12`) | `mean_prob = 0.4018`, `max_prob = 0.7147` |
| `k2_bus_comp` (`12` `K=2` tracks) | `bus_comp_caution` recall (`>= 0.50`) | — | `0.0833` (`1/12`) | `min_prob = 0.1936`, `mean_prob = 0.2472`, `max_prob = 0.5641` — confirms deterministic acoustic crest/PLR sidecar is mandatory |

---

## 5. Part B Integration Interface Contract (`hybrid_b4_step3_partb_v1.2` — `LOCKED_PENDING_ENTRY_133`)

- **Transcription & Clustering Front-End:** Byte-frozen `B4` (`H1_V74_MERGED`: `41ab21a3...`, `a7dfc73d...`, `eb40b75e...`), strictly `MIDI 21..108`, `sub_a0_lt21_supported = False`, explicit `< MIDI 29` bass delegation to canonical `16384`-pt Layer-4 bass prior / `pluck_lock_and_prune_bass` in `render_handoff.py`, `core_h1_v8b_adj_used_for_transcription = False`.
- **Step 3 Readout Module:** Byte-frozen `H1_V8_STEP3_FACTORIZED` (`ab4881f1...`) atop frozen `core_h1_v8b_adj_best.pt` (`88ed40ae...`, strictly read-only internal acoustic encoder), `step3_v10_full_best.pt` (`8e5db1fb...`), and `step3_adj_best.pt` (`f3aa7ac1...`).
- **Chunking & Memory Contract:** Exact `0.0` short-clip parity for `<= 12.0 s`; CPU-staged `long_chunk_s = 6.0 s` (`overlap_s = 1.2 s`) OA for `> 12.0 s` (`60.0 s` stereo peak CUDA VRAM `3.4133 GB <= 4.0 GB`, `1.090x` wall-time vs. `B4`-only, `0.99576 / 0.99998 / 1.00000` embedding cosine parity).
- **Locked Physical Guards & Invariants (`PART_B_INTERFACE_CONTRACT` `v1.2`):**
  1. `c0_scale_invariant_neural = True`, `c0_scale_invariant_matched_note_drive_guard = True` (`matched_note_fft_nfft = 16384`, `matched_note_band_hz = [25.0, 18000.0]`, verified `2.956e-12 dB` drift), `lr_swap_invariant_step3 = True`, `native_dbfs_sidecar_rms_ref = 1.0`.
  2. `bright_synth_overdrive_requires_verified_matched_note_dry_delta = True`: `drive_guard_matched_note` MUST be gated on verified isolated-stem preset match confidence AND verified pitch alignment (disclosing `56.25%` VST3 null FP when `B4` pitch errors distort `w_iso_dry_ora`).
  3. `physical_vst3_vel_range_overrides_neural_flat_prior = True`: `decide_velocity_abstention(..., catalog_vel_range_physical=True)` honors verified physical VST3 `vel_range_db >= 2.5 dB` while preserving SF2 synthetic-CC7 organ/harpsi abstention.
  4. `bus_comp_requires_acoustic_crest_plr_sidecar = True`: `bus_comp_prob` (`25.0%` solo / `8.3%` `K=2` recall at `0.50`) MUST pair with a deterministic acoustic crest/PSR/PLR sidecar.
- **Wiring Lock (`D-E132-4`):** `render_handoff_wiring_status = LOCKED_PENDING_ENTRY_133` (`0` edits made to `agent-sound-search/`, `stem-desk-host/`, or `soul-midi-pipeline/`).

---

## 6. Informational Cross-Check of Pre-Registered `Stage 3.4A` Predictions (`D-S34A-P1..P3` & `D-E132-4`)

*Note: Neutral factual comparison against `DIRECTOR_LOG.md:L11059-L11074`. Official grading and Part B vs. `Option 2` ruling are strictly reserved for Director Entry 133.*

| Check ID | Scope / Criterion | Observed Value (`stage3_4a_results.json`, `v1.2`) | Clause Status (Informational) |
|---|---|---|---|
| `D-S34A-P1(a)` | `poly_pred_b4 >= v8 - 0.0200` on BOTH `TimGM6mb` & `Offline-Val` VST3 | `TimGM6mb`: **`+0.0143`** (`5W-61T-4L, p=1.0`, `PASS`); `VST3` **unfiltered**: **`-0.0461`** (`0W-62T-3L, p=0.25`, `FAIL < -0.0400`); `VST3` **true 1-factor paired `MIDI 21..108`**: **`-0.0616`** (`0W-61T-4L, p=0.125`, `FAIL < -0.0400`, driven by `b4_ari 0.6832 < v8 0.8031` despite `b4_m50 0.4472 > v8 0.4412`) | **`FAIL` on `Offline-Val` VST3 (both unfiltered AND paired `MIDI 21..108`) / `PASS` on `TimGM6mb`** |
| `D-S34A-P1(b)` | `K=2` Pred `ins_axis >= +0.35`, `bus_axis >= +0.52`, `rt60_r >= 0.72` | `ins_axis = +0.3667`, `bus_axis = +0.6113`, `rt60_r = 0.7875` (`<= 0.0030` tail-cap shift) | **`3/3 PASS`** |
| `D-S34A-P1(c)` | `0` NaN/crash across empty, 1-note, dense `K=4..6` | `all_edge_cases_clean = True`, `0` non-finite, synthetic `H3/H1 <= 0.0839 dB`, `c^0 <= 2.96e-12 dB` | **`PASS`** |
| `D-S34A-P1(d)` | `60 s` peak CUDA VRAM `<= 4.0 GB` & wall-time `<= 3.5x B4` | `3.4133 GB` (`+0.0000 GB` over `B4`), `1.090x` (`69.783 s / 64.018 s`) | **`PASS`** |
| `D-E132-4` | Automatic reversal if `poly_pred < -0.03` OR `ins_axis < +0.20` OR `bus_axis < +0.45` | **`d_e132_4_automatic_reversal_to_option2_triggered_unfiltered = True`** (`-0.0461`) **AND `d_e132_4_automatic_reversal_to_option2_triggered_midi21_108 = True`** (`-0.0616`); `ins_axis` & `bus_axis` both `PASS` | **`TRIGGERED` (BOTH unfiltered AND paired `MIDI 21..108`) — Entry 133 ruling required** |
| `D-S34A-P2` | `v8` `e_sym` cohesion `>= 0.04` lower on `tight`/insert AND `mean_k_hat >= +0.25` AND scalar sweep `< 95%` | Sparse `4.4 s` `Offline-Val` (`MIDI 21..108`): `v8 ARI +0.1000 > B4` (`mean_k_hat -0.278`), `tight esym_w +0.0589`; though `wide esym_w -0.0504` (`-0.1661/-0.0584` at `12 s`), `wet_insert_bus -0.0184`, `3/4 K=1` lower (`20/20 exact k1`), `12 s tight__wet_insert_bus ARI -0.0282`, and `1D/2D` sweep peaks at default `0.45` (`ari_gap_recovered_frac = null`) | **Falsified / Mixed on sparse `Offline-Val`** (opposite ARI sign to `G07-Blind`) |
| `D-S34A-P3` | Cut `Offline-Val` VST3 `false_drive_rate` to `<= 12.5%` while keeping `>= 75.0%` wet OD recall | Level-matched `K=2` Oracle: `0.00%` FP & `83.33%` recall; Non-tautological `+-3 dB` perturbed Oracle: **`6.25% (1/16)` FP & `83.33% (30/36)` recall (`PASS`)**; End-to-end Part B isolated `B4`-note: `SF2 6.25%` FP & `83.33%` conf-gated recall, **`VST3 56.25% (9/16)` FP** under `B4` pitch error (`FAIL`); Static guard `13.89%/16.67%` recall (`FAIL`) | **`PASS` (unbiased Oracle / `+-3 dB` perturbed Oracle & SF2 end-to-end) / `FAIL` (VST3 end-to-end under `B4` pitch error & unfiltered Top-1 retrieval)** |

---

<!-- E6_PHASE2_BOUNDARY -->

## 7. Phase 2 — Independent Peer & Custodian Audit Ledger (Post-Boundary Only)

### 7.1 Round-1 Audit Remediation Ledger (`v1.0` -> `v1.2`, Board `#1231..#1235` — `100%` Closed)

| Blocker / Nit IDs | Round-1 Source (`#1231..#1235`) | Exact `v1.2` Surgical Remediation & Verification |
|---|---|---|
| `[C-S34A-B1]` | `custodian #1232` (`b4_step3_bridge.py:L410`) | Replaced 1-word docstring token (`1/34` `LEAK_STATIC_TOKENS`) with `"SF2 banks"` -> `0/34 LEAK_STATIC_TOKENS`, `0/34 _FORB_SUBSTRS`, `0/13 scan_text_zero_leaks` across all `4/4` files. |
| `[P-S34A-B1]`, `[A-S34A-B2]`, `[M-S34A-B1]`, `[Mu-S34A-N1]` | `perceiver #1231`, `acoustician #1233`, `mathematician #1234`, `musician #1235` (`b4_step3_bridge.py:L801`) | Fixed stale loop variable `torch.isfinite(item)` -> `torch.isfinite(v)` in `analyze_waveform_hybrid`. |
| `[A-S34A-B1]`, `[M-S34A-B1]`, `[Mu-S34A-B1]` | `acoustician #1233`, `mathematician #1234`, `musician #1235` (`b4_step3_bridge.py:L212-259`) | Rewrote `compute_note_synchronous_harmonic_cues`: local-RMS normalization (`c^0` exact), `win_len <= 4096` clamped to `[onset, offset]`, zero-padded `nfft = 16384`, `np.max` peak power in `max(0.03*fc, 1.5*df)`, `25..18000 Hz` `m_tot` -> live synthetic assert verified `H3/H1 max_err = 0.0839 dB`, `c^0 max_drift = 2.956e-12 dB`, `0/88` empty bins. |
| `[M-S34A-B2]`, `[P-S34A-N3]`, `[Mu-S34A-B3]` | `mathematician #1234`, `perceiver #1231`, `musician #1235` (`eval_stage3_4a_compat.py:L386-424`) | Replaced unpaired `seed=41299` fixture with true 1-factor paired `seed=41202` `MIDI 21..108` ablation (`28/28` preset identity, identical pans, gain jitter, `intrinsic_dry` insert-FX gate, bus FX) + persisted `flipped_tracks_b4_vs_v8` and exact 2-sided McNemar `W-T-L/p` in JSON. |
| `[P-S34A-B2]`, `[M-S34A-B4]`, `[Mu-S34A-B2]` | `perceiver #1231`, `mathematician #1234`, `musician #1235` (`eval_stage3_4a_compat.py:L647-685`) | Replaced `sus_p[:3]` with stratified `resp_vids` on `vel_map >= 21` + disaggregated `SF2` vs. `VST3` + paired common-clip `oracle_gt / pred_v8 / pred_b4` scoring. |
| `[M-S34A-B3]`, `[P-S34A-N2]`, `[Mu-S34A-B2]` | `mathematician #1234`, `perceiver #1231`, `musician #1235` (`eval_stage3_4a_compat.py:L1018-1034`) | Replaced uncached VST3 unison `low_3rd_dyads` with `8/8` genuine chromatic `TimGM6mb` low 3rd dyads + emitted explicit `(n_k0, n_k1, n_kge2)` counts (`20/20` exact `k_hat = 1`). |
| `[P-S34A-B3]`, `[A-S34A-B3]`, `[M-S34A-B4]` | `perceiver #1231`, `acoustician #1233`, `mathematician #1234` (`eval_stage3_4a_compat.py:L1464-1572`) | Matched exact per-track normalization between `null_clips` and `_render_dry_mix_for_uids` (`0.0000 dB` dry-vs-dry sanity) + added non-tautological `+-3 dB` balance/pan perturbation (`pert3db`) AND Part B isolated-stem `B4`-decoded-note counterfactuals (`partb_iso_b4_*`). |
| `[P-S34A-N1]`, `[M-S34A-N1]`, `[Mu-S34A-N3]` | `perceiver #1231`, `mathematician #1234`, `musician #1235` | Guarded `ari_gap_recovered_frac = None` when `ari_gap <= 1e-6` + logged `delta_ari_vs_default`. |
| `[P-S34A-N4]`, `[A-S34A-N2]`, `[M-S34A-N3]`, `[Mu-S34A-B3]`, `[Mu-S34A-N2]` | `perceiver #1231`, `acoustician #1233`, `mathematician #1234`, `musician #1235` | Added `catalog_vel_range_physical: bool` to `decide_velocity_abstention` (`dynamic_vst3` `0.40 -> 0.60`) + locked all `3` Part B production guards into `PART_B_INTERFACE_CONTRACT` (`v1.2`). |
| `[A-S34A-N1]`, `[A-S34A-N3]`, `[M-S34A-N2]`, `[M-S34A-N4]` | `acoustician #1233`, `mathematician #1234` | Aligned `piano_progs` (`0..7` vel-id, excl. `p=6`) & `organ_progs` (`is_organ_harpsi`, `flat_vel_override=80`), replaced `2` matmul ops with `np.matmul` (`at = 0` across all `4/4` files), pre-filtered `Block 2` `sus_p` to `MIDI 21..108`, and persisted every cited diagnostic (`k2_bus_comp`, `flipped_tracks_b4_vs_v8`, etc.) in JSON. |

### 7.2 Round-2 Independent Sign-Off Ledger (`v1.2`, Board `#1237..#1241` — `5/5` UNANIMOUS `APPROVE` / `APPROVE · CUSTODY CLEAR`)

| Auditor | Board Seq | Independent Status | Key Verified Findings & Independent Entry 133 Recommendation |
|---|---:|:---:|---|
| `custodian` | `#1237` | **`APPROVE · CUSTODY CLEAR`** | `[C-S34A-B1]` closed; `4/4` exact bytes/lines/SHAs (`cr=0, tlf=True, at=0`); `0/34 LEAK_STATIC_TOKENS`, `0/34 _FORB_SUBSTRS`, `0/13 scan_text_zero_leaks`, `0` dynamic SHA-8 hits; live `og126` `8/8` blocks; `7/7` frozen pins `PRE==POST`; `0` `__pycache__`; `board.json == a05f88a2...`; `dot` clean (`0` production edits). Abstains from scientific/architectural recommendations per `E100-G1`. |
| `perceiver` | `#1238` | **`APPROVE`** | All `3/3` blockers (`[P-S34A-B1..B3]`) & `4/4` nits closed; `100%` Report-vs-JSON parity. Honors `#1231` pre-registered reversal criteria (`rev_m21 = True` `-0.0616` incl. `mix_idx 13` `0` notes `< 40` + `partb_iso_b4_ora` VST3 `56.25%` FP): recommends holding unrestricted Part B wiring per `D-E132-4` and running bounded zero-training Proxy-Alignment Forensics BEFORE any `Option 2` `H1 v8.1` GPU retraining. |
| `mathematician` | `#1239` | **`APPROVE`** | All `4/4` blockers (`[M-S34A-B1..B4]`) & `4/4` nits closed; live `69`-key sweep (`MIDI 21..89`) verified `max_h3_err = 0.0944 dB`, `0` empty bins (notes non-blocking docstring typo at `b4_step3_bridge.py:L214`). Honors `#1234` Reversal Rule #1 (`-0.0616 < -0.0300`, `p=0.125`): ranks `#1` bounded zero-training `Stage 3.4B` Proxy-Alignment & `K=1` Drive-Guard Gate (`delta_odd_db >= 0` / pitch-alignment gate) BEFORE any `H1 v8.1` GPU training (`#2` literal `Option 2` gated on `#1a`; `#3` scoped `K=1` shadow readout only under explicit Entry 133 waiver). |
| `musician` | `#1240` | **`APPROVE`** | All `3/3` blockers (`[Mu-S34A-B1..B3]`) & `3/3` nits closed; live `MIDI 21..96` check confirmed `max_c0_drift = 0.00e+00 dB`, `max_H3/H1_err = 0.0461 dB`. Honors `#1235` reversal rule (`-6.16 pp > 3 pp`): pause production Part B wiring per `D-E132-4`, do NOT launch blind `Option 2` GPU training on a sign-flipped `4.2 s` offline proxy; ranks `#1` zero-training multi-bar musical proxy study (`8-12 s` + root-causing `mix_idx 13` & cache-snap vs real bright-VST3 errors), `#2` read-only Loop 1 audition only under waiver, `#3` immediate blind GPU training last. |
| `acoustician` | `#1241` | **`APPROVE`** | All `6/6` items (`[A-S34A-B1..B3, N1..N3]`) closed; live `MIDI 21..108` check verified `0/88` empty bins, `|err| <= 0.0993 dB`, `f64` `c^0` drift `0.000e+00 dB` (`<= 5.68e-13 dB` mid/hf), `L<->R` swap `0.00e+00 dB`; micro-nit `[A-S34A-R2-N1]` (`L103` pitch/gain list) fixed above. Root-causes `partb_iso_b4_ora` `56.25%` FP to `d_mid >= 1.50` firing while `d_odd = -7.9..-21.4 dB` (pitch-mismatch signature). Recommends holding `render_handoff.py` wiring for a fast zero-training `Stage 3.4B` micro-gate (`d_odd >= -0.5 dB` / pitch-aligned `MIDI 21..108` isolated-stem test + read-only Loop 1 shadow readout) before either conditional Part B wiring or `Option 2` `H1 v8.1` retrain on a non-sign-flipped benchmark. |
