# Stage 5 Verification Report — Zero-Training `Arm 1 (5A)` -> `Arm 2 (5B)` -> `Arm 3 (5C)` (`Entry 141` -> `Entry 142`)

- **Authority:** `Director Entry 141` (`DIRECTOR_LOG.md:L11706-L11784`, `D-E141-1..D-E141-7`, pre-registered `D-S5-P1..P3`).
- **Primary Data Artifact:** `stage5_verification_results.json` (SHA-256 `03a16ec68eef57e1914cfa22203276a92ad470bbaf7529c5239895c2f789a854`, `0` non-finite values).
- **Immutability & Custody Receipt:** `51/51` frozen `R71-Branch-G` pins `PRE == POST = True` (`verify_frozen_r71_pins()` default `True`); `0` `__pycache__` under `R71-Branch-G/branch/studies/`; `coordination/board.json` SHA-256 `a05f88a21c9b7a3139a215a16d213e6ceb234b707e1f44425fa9fb869455312f` (`match = True`); `C:` free `26.679 GB >= 12.0 GB`.
- **Pinned Code State (`dirty = 0`, `HEAD == origin/main` across all `3` pipeline repos):** `stem-desk-host` `8ba8ff1420f9e4df0e6ebc9881c5858d90cc61c2` (`dirty = 0`); `agent-sound-search` `37e0540ce69e9d457c023e72db86e56e4a8f8f29` (`c850f3c -> 1ec59ee -> 9501a1e -> b15c0e3 -> 37e0540` atop `Stage 4B-3b 0c9c96d`, `dirty = 0`); `soul-midi-pipeline` `c574c7e32c30b7b4fa902730ee62091958c7c850` (`7597ce6 -> c574c7e` atop `Stage 4B-3b aa2b126`, `dirty = 0`).
- **Unit Contracts Progression (`D-E141-3`):** `Arm 1` `69/69` (`97.19s`) -> `Arm 2` `70/70` (`114.86s`) -> `Arm 3c` **`71/71`** in `121.81s` (`0` failures; SHA-256 `150603ce8a346cdd37fe7074f7e5ad7c7662dd394ff0038a17675fb40fcf9260`).
- **`CORPUS_TRAINING_HOLD.json` Governance Disclosure:** Updated on user explicit instruction during Stage 5 (`81969bbc...` -> `2dcb101916936384c56c05e0599c1d22a23758c2d3a1d46d62983a1553fcefa4`, `status = GO_48_CLEAN_SONGS_4_PENDING_CLEAN_REINGEST`, `48` verified clean true-stereo WAVs after user replaced the `4` quarantined tracks via `Restored.zip`). **Zero (`0`) real-song model training and zero (`0`) bulk corpus extraction ran in Stage 5** (`Option A` order held; `Loop-1` scaling freeze held with `0/5` songs at `23/23` Master QA).

## 1. Strictly `1`-Factor `3`-Arm Execution Summary (`Arm 1 -> Arm 2 -> Arm 3`)

1. **`Arm 1 (5A, agent-sound-search c850f3c)` — Multi-Tile `Step 3` Tuning/Beating Guard, Decoupled Drum/Sub Stereo Policy, Electri6ity `SMO` States & Cross-Stem `m2` Pruning (`69/69` Contracts):**
   - Implemented full-span multi-tile `Step 3` tuning/beating verification (`P90(|ct|) <= 14 ct`, bounded FWHM, atomic `--lock-patches` A/B control), decoupled `112-180 Hz` vs `>= 180 Hz` drum Side caps (`<= 52%`) with `180-250 Hz` crossover taper and ref-adaptive `< 100 Hz` stereo-sub policy (`ref_corr_sub100 < 0.75` vs `>= 0.90`), indexed `897` Step-3 catalog patches (`32` Kontakt including `16` Electri6ity `SMO` states, `omnisphere = 0`), and added cross-stem half-step (`m2`) clash pruning plus `Lady / 06_piano` neo-soul cluster auditing.
2. **`Arm 2 (5B, soul-midi-pipeline 7597ce6 + agent-sound-search 1ec59ee)` — Zero-Training `44.1 kHz` `H1_V8_STEP3_FACTORIZED` + `B4-DA v3` Stage-2 Clustering (`70/70` Contracts):**
   - Added flag-selectable `--stage2-cluster-backend {legacy_clap,r71_h1_v8}` using frozen read-only `H1_V8_STEP3_FACTORIZED` (`extract_step3_window_timbre`, `torch.no_grad()`, `chunk_s = 6.0`, `VRAM <= 2.8 GB`, `51/51` pins `PRE == POST = True`, `0` HF calls, `float64` conservation) and measured isolated `Arm 1 -> Arm 2` across all `5` songs (`Conservation SNR = 27.34..34.04 dB`, `0` ghost crashes). Because `r71_h1_v8` regressed the two mono controls (`not_fair_real 23 -> 39`, `ordinary_toro 30 -> 36`) despite reducing blockers on `the_internet_girl` (`258 -> 214`, `-17.1%`) and `d_angelo_lady` (`117 -> 65`, `-44.4%`), `Arm 3` ran atop the `Arm 1` (`legacy_clap`) baseline per `D-E141-2`.
3. **`Arm 3 (5C, soul-midi-pipeline c574c7e + agent-sound-search 9501a1e -> b15c0e3 -> 37e0540)` — Unsplit `drums.wav` Bleed-Aware Overhaul, `05_ride`, `02_snare` `4-12 kHz` Snap, Electronic/Hybrid SFZ Kits & Host Resilience (`71/71` Contracts):**
   - Exported `drums_unsplit.wav`, built electronic/hybrid 5-velocity SFZ kits, added bleed-aware unsplit drum transcription + `05_ride` detection + `02_snare` `4-12 kHz` air/snap physics + `M`-invariant stereo drum reverb parity (`<= 49.2%` Side), classified `05_ride` across all `6` QA/MixOpt/visual modules (`b15c0e3`), and added preventive post-`PatchResolve` local host recycle + `_rust_render_clip_resilient` crash recovery (`37e0540`) after Windows Event Viewer localized a `Trilian` v1.6.6.0 `0xc0000005` fault at `4.80-5.28 GB` heap bloat on `the_internet_girl / 06_bass`.

## 2. Stage-2 `r71_h1_v8` Conservation & Pre/Post Real-Signal Simulations (`D-E141-3`)

| Song (`Arm 2 --stage2-cluster-backend r71_h1_v8`) | Backend Flag | Active Stems | Handoff Tracks | `Conservation SNR (dB)` | Log SHA-256 (`16`) |
| --- | --- | ---: | ---: | ---: | --- |
| `not_fair_real` | `r71_h1_v8=True` | `12` | `9` | `27.34` | `0203df74fdb617a1` |
| `ordinary_toro` | `r71_h1_v8=True` | `11` | `8` | `30.97` | `f5df47614b474afb` |
| `the_internet_girl` | `r71_h1_v8=True` | `12` | `8` | `30.78` | `4e6497d23d7b600d` |
| `toro_y_moi_still_sound` | `r71_h1_v8=True` | `15` | `11` | `32.11` | `cc6abe630062a998` |
| `d_angelo_lady` | `r71_h1_v8=True` | `10` | `7` | `34.04` | `de612808333b8d4c` |

- **Pre/Post Real-Signal Simulations Logged:** `18` canonical `--simulate-stem` / `--simulate-mix` logs hashed in `stage5_verification_results.json` covering `Arm 1` (`not_fair_real / 06_guitar`, `the_internet_girl / 01_kick, 04_hh, 06_bass`, `d_angelo_lady / 06_piano, 08_guitar`) and `Arm 3` (`not_fair_real / 03_toms`, `the_internet_girl / 02_snare, 05_ride, mix`, `Still Sound / 02_snare, 04_hh`, `Lady / 02_snare`).

## 3. Canonical `0`-Bypass Results — Mono Controls (`not_fair_real` & `ordinary_toro`)

| Run (`allow_failing_stems_override = False`) | Total | `Drums` | `03_toms` | `Bass*` | `Gtr / Pno*` | `Other/Pad*` | `XStem` | `Premaster` | `Side dBFS (nfr)` | `BarkL1 / CQT60 / ModMAE` | `PNGs / V4_dt / SGA_dt / VRAM / NF` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `not_fair_real` `Stage 4B-3b Base` | `21` | `0` | `0` | `0` | `12` | `8` | `0` | `1` | `-300.00` | `0.486 / 3.956 / 0.0606` | `83/83 / +63.6s / +68.1s / 2.8536GB / NF=0` |
| `not_fair_real` `Arm 1 (c850f3c)` | `23` | `0` | `0` | `0` | `12` | `9` | `0` | `2` | `-300.00` | `0.491 / 3.980 / 0.0625` | `83/83 / +61.3s / +67.4s / 2.8536GB / NF=0` |
| `not_fair_real` `Arm 2 (7597ce6+1ec59ee)` | `39` | `0` | `0` | `20` | `9` | `5` | `1` | `4` | `-300.00` | `0.754 / 4.275 / 0.0477` | `103/103 / +80.7s / +89.3s / 2.8536GB / NF=0` |
| `not_fair_real` `Arm 3 (c574c7e+37e0540)` | `24` | `0` | `0` | `0` | `14` | `8` | `0` | `2` | `-300.00` | `0.530 / 3.973 / 0.0586` | `83/83 / +61.2s / +67.0s / 2.8536GB / NF=0` |
| `ordinary_toro` `Stage 4B-3b Base` | `30` | `0` | `0` | `0` | `4` | `22` | `0` | `4` | `n/a` | `0.680 / 4.244 / 0.0925` | `81/81 / +62.0s / +60.0s / 4.0786GB / NF=0` |
| `ordinary_toro` `Arm 1 (c850f3c)` | `30` | `0` | `0` | `0` | `4` | `23` | `0` | `3` | `n/a` | `0.672 / 4.258 / 0.0899` | `81/81 / +61.3s / +60.0s / 4.0786GB / NF=0` |
| `ordinary_toro` `Arm 2 (7597ce6+1ec59ee)` | `36` | `0` | `0` | `0` | `7` | `23` | `1` | `5` | `n/a` | `0.669 / 4.290 / 0.1159` | `91/91 / +68.2s / +70.9s / 4.0786GB / NF=0` |
| `ordinary_toro` `Arm 3 (c574c7e+37e0540)` | `35` | `0` | `0` | `0` | `6` | `23` | `0` | `6` | `n/a` | `0.651 / 4.327 / 0.1046` | `81/81 / +61.8s / +60.5s / 4.0786GB / NF=0` |

*Note (`Arm 2` slot renumbering): `r71_h1_v8` split `not_fair_real` bass into `07_bass_electric_mid` (`10`) + `08_bass_sub_synth` (`10`), with `05_guitar` (`2`), `06_piano` (`7`), `09_pad` (`3`), `10_pad_swell` (`2`); on `ordinary_toro` it emitted `06_piano_rhodes_ep` (`7`), `07_other_synth_pluck_riff` (`14`), `09_other_brass_horns` (`9`). Exact per-stem maps are preserved in `stage5_verification_results.json`.

## 4. Canonical `0`-Bypass Results — True-Stereo Songs (`the_internet_girl`, `toro_y_moi_still_sound`, `d_angelo_lady`)

| Run (`allow_failing_stems_override = False`) | Total | `Drums` | `02_snare` (`HF_AIR`) | `04_hh` | `05_ride` | `Bass` | `Premaster` | `Side% (Ref->Rend)` | `L/R / Low<250` | `PanC100` | `BarkL1 / CQT60 / ModMAE` | `Cancel (G/S16, SnG)` | `PNGs / V4_dt / SGA_dt / VRAM / NF` |
| --- | ---: | ---: | --- | ---: | --- | ---: | ---: | --- | --- | ---: | --- | --- | --- |
| `the_internet_girl` `Stage 4B-3b Base` | `292` | `12` | `4 (Y)` | `2` | `n/a` | `40` | `14` | `25.24%->12.95%` | `-0.03 / -0.03` | `0.616` | `1.838 / 6.128 / 0.0436` | `10/20 (sn=6)` | `105/105 / +144.0s / +187.5s / 2.7925GB / NF=0` |
| `the_internet_girl` `Arm 1 (c850f3c)` | `258` | `4` | `2 (Y)` | `0` | `n/a` | `17` | `16` | `25.24%->24.48%` | `0.0 / 0.0` | `0.645` | `1.443 / 5.695 / 0.0360` | `4/20 (sn=3)` | `105/105 / +143.9s / +181.7s / 2.7925GB / NF=0` |
| `the_internet_girl` `Arm 1 --lock-patches` | `261` | `4` | `1 (Y)` | `0` | `n/a` | `22` | `15` | `25.24%->25.4%` | `-0.0 / -0.01` | `0.637` | `1.383 / 5.600 / 0.0375` | `2/19 (sn=2)` | `105/105 / +141.7s / +186.1s / 2.7925GB / NF=0` |
| `the_internet_girl` `Arm 2 (7597ce6+1ec59ee)` | `214` | `8` | `4 (Y)` | `1` | `n/a` | `18` | `15` | `25.24%->24.15%` | `-0.02 / -0.05` | `0.632` | `1.604 / 5.425 / 0.0329` | `3/19 (sn=3)` | `93/93 / +121.7s / +163.0s / 2.7925GB / NF=0` |
| `the_internet_girl` `Arm 3 (c574c7e+37e0540)` | `275` | `2` | `1 (N)` | `0` | `0` | `18` | `16` | `25.24%->24.98%` | `-0.03 / -0.0` | `0.641` | `1.266 / 5.658 / 0.0307` | `0/21 (sn=0)` | `113/113 / +160.5s / +197.7s / 2.7925GB / NF=0` |
| `toro_y_moi_still_sound` `Stage 4B-3b Base` | `75` | `2` | `1 (N)` | `1` | `n/a` | `2` | `9` | `3.25%->3.28%` | `0.06 / -0.51` | `0.779` | `0.908 / 4.066 / 0.0981` | `3/13 (sn=1)` | `93/93 / +86.8s / +108.2s / 2.7925GB / NF=0` |
| `toro_y_moi_still_sound` `Arm 1 (c850f3c)` | `75` | `7` | `1 (N)` | `6` | `n/a` | `2` | `9` | `3.25%->3.28%` | `0.0 / -0.51` | `0.781` | `0.751 / 4.112 / 0.0969` | `1/13 (sn=1)` | `93/93 / +92.1s / +106.3s / 2.7925GB / NF=0` |
| `toro_y_moi_still_sound` `Arm 2 (7597ce6+1ec59ee)` | `83` | `2` | `1 (N)` | `1` | `n/a` | `2` | `9` | `3.25%->3.24%` | `0.05 / -0.53` | `0.764` | `0.904 / 4.331 / 0.1068` | `3/20 (sn=1)` | `123/123 / +113.7s / +137.7s / 2.7925GB / NF=0` |
| `toro_y_moi_still_sound` `Arm 3 (c574c7e+37e0540)` | `79` | `4` | `0 (N)` | `2` | `2` | `2` | `14` | `3.25%->3.28%` | `0.02 / -0.58` | `0.784` | `0.954 / 4.134 / 0.0791` | `1/13 (sn=0)` | `101/101 / +104.7s / +136.8s / 2.7925GB / NF=0` |
| `d_angelo_lady` `Stage 4B-3b Base` | `122` | `1` | `1 (N)` | `0` | `n/a` | `1` | `2` | `6.9%->6.84%` | `0.4 / 0.05` | `0.743` | `0.756 / 4.003 / 0.0530` | `1/9 (sn=0)` | `95/95 / +118.4s / +133.2s / 2.7925GB / NF=0` |
| `d_angelo_lady` `Arm 1 (c850f3c)` | `117` | `1` | `1 (N)` | `0` | `n/a` | `1` | `2` | `6.9%->6.62%` | `0.4 / 0.06` | `0.723` | `0.738 / 4.050 / 0.0535` | `0/11 (sn=0)` | `95/95 / +109.6s / +143.0s / 2.7925GB / NF=0` |
| `d_angelo_lady` `Arm 2 (7597ce6+1ec59ee)` | `65` | `1` | `1 (N)` | `0` | `n/a` | `1` | `2` | `6.9%->6.7%` | `0.4 / 0.04` | `0.71` | `0.721 / 4.030 / 0.0571` | `0/5 (sn=0)` | `83/83 / +94.9s / +121.6s / 2.7925GB / NF=0` |
| `d_angelo_lady` `Arm 3 (c574c7e+37e0540)` | `117` | `0` | `0 (N)` | `0` | `n/a` | `2` | `4` | `6.9%->6.78%` | `0.4 / 0.04` | `0.712` | `0.843 / 4.117 / 0.0491` | `0/13 (sn=0)` | `95/95 / +112.6s / +144.1s / 2.7925GB / NF=0` |

## 5. Candid Diagnostic & Causal Disclosures (Stage 6 Priorities)

1. **Cumulative Drum Progression (`Arm 3`):** Across all `5` songs, total drum blockers moved `15 -> 6` (`-60.0%` vs `Stage 4B-3b`) and `12 -> 6` (`-50.0%` vs `Arm 1`): `not_fair_real 0 -> 0` (`03_toms = 0`), `ordinary_toro 0 -> 0` (`03_toms = 0`), `the_internet_girl 4 -> 2` (`02_snare 2 -> 1`, `CAT9_HF_AIR_COLLAPSE` cleared, `02_snare` global `CancelPairs 6/3 -> 0`, `05_ride = 0` recovered `31` hits), `Still Sound 7 -> 4` (`02_snare 1 -> 0`, `04_hh 6 -> 2`, `05_ride = 2` recovered), and `Lady 1 -> 0` (`02_snare 1 -> 0`, all `4` drum stems at `0`).
2. **Upstream `CLAPSep` Wall & Non-Deterministic `PatchResolve` Variance (`the_internet_girl / 07..11`):** In `Arm 3`, `230 / 275` (`83.6%`) of `the_internet_girl`'s remaining blockers sit in the `5` `CLAPSep`-peeled synth tracks (`07..11`), where `Step 3` abstained/rolled back and stock `Surge` fallback varied by `+17` blockers vs `Arm 1` (`213 -> 230`).
3. **`Electri6ity` Domain-Shift Rank & `PatchResolve` Kontakt Coverage Gap (`Lady / 08_guitar` & `09_guitar`):** Even with `32` Kontakt patches (`16` `SMO`) in the `897`-patch Step-3 index, frozen `H1_V8_STEP3_FACTORIZED` (trained with `0` real guitars) ranked `kontakt:Electri6Ity L4 Amped (SO)` at `rank 54/897` (`cos = +0.597`) and `L4 DI (SMO) [Palm Mute]` at `rank 355/897` (`+0.161`) outside the Top-`12` cutoff, while legacy `PatchResolve` (`patch_embeddings_v2_meta.json`, `4,538` patches) holds only `1` Kontakt entry (`0` `SMO` states). Result: `Lady / 08_guitar_staccato_pluck` stayed at `42` (`Arm 1`) / `45` (`Arm 3`).
4. **Drum Open-to-Choke Articulation Defect & `15`-Loophole QA Harness Blind Spot (Directly Audited on `the_internet_girl / 04_hh_sec02_032_064s_split_ear.wav`):** Direct ear & waveform audit of `song 62.80-63.20 s` proved that `04_hh` transcribed one continuous `350 ms` open-to-choke hi-hat as a closed `GM 42` (`62.824 s`) -> `-57.6 dB` dead gap (`63.05 s`) -> spurious second `GM 42` (`63.107 s`) on the tail ripple (plus `83-89 ms` outro double-triggers), yet logged `0` hard blockers because `5` per-event gates (`Gates 1, 5, 6, 8, 9`, `audio_diagnostics_pro.py:L3537-3545`) default to `is_hard=False`, `Gate 6` (`L3624`, `L722`, `L740`) uses `75-5000 Hz` and `80 ms` refractory skipping `5-18 kHz` hi-hats & tail re-triggers, and `6` gates (`Gates 2, 3, 4, 5b, 10/11, 17`) explicitly exempt drums (`if not is_drum_prefix`). Tightening these drum QA gates first with zero-magic-number physics (onset coincidence + continuous-envelope vs re-attack + Zwicker Bark masking) is queued as Item 1 of Stage 6.

## 6. Direct Visual & Ear Audit Receipts (`D-E141-5`, `44` Hashed Files Across All `5` Songs)

- **100% Full-Song PNGs & Ordering (`v4_after_hba_dt_s > 0` AND `sga_after_v4_dt_s > 0` across all `5/5` Arm 3 runs):** `not_fair_real` `83/83` (`V4 +61.2s`, `SGA +67.0s`), `ordinary_toro` `81/81` (`+61.8s`, `+60.5s`), `the_internet_girl` `113/113` (`+160.5s`, `+197.7s`), `Still Sound` `101/101` (`+104.7s`, `+136.8s`), `Lady` `95/95` (`+112.6s`, `+144.1s`).
- **Direct Ear & Visual Findings Across All `5` Songs (`Arm 3`):**
  1. `not_fair_real` & `ordinary_toro`: Mono premaster (`-300.0 dBFS` Side on `not_fair_real`), `0` drum blockers (`03_toms = 0`), clean full-song solo harmonic bus with `0` phantom `m2` clashes.
  2. `the_internet_girl`: Balanced stereo premaster (`Side 24.98%` vs `25.24%`), crisp `02_snare` (`CAT9_HF_AIR_COLLAPSE` cleared, `CancelPairs = 0`), clean `06_bass` (`TR-Moog Generations`, `40 -> 18`), recovered `05_ride` (`31` hits); `04_hh` Solo Split-Ear exposed the `62.82/63.11 s` open-to-choke re-trigger defect documented above.
  3. `toro_y_moi_still_sound`: `02_snare` cleared (`1 -> 0`), `04_hh` cut (`6 -> 2`), `05_ride` recovered (`2` flags), locked `Side 3.28%` vs `3.25%`; `07_guitar_clean_electric` Solo Split-Ear retains upper-mid synth brightness matching its `21` flags.
  4. `d_angelo_lady`: All `4` drums at `0` blockers (`02_snare 1 -> 0`, `Side 10.4% -> 9.9%`, locked pocket by ear on `02_snare_sec02`), full `0-347.4 s` premaster and outro fade verified (`0` truncation); `08_guitar_staccato_pluck` Solo Split-Ear & spectrogram confirm broad `Surge` sustain excess (`C3-G5`) vs muted jazz hollowbody.

## 7. Measured Evidence Against Pre-Registered Criteria (`D-S5-P1..P3`, Independent Oversight Deferred)

1. **`D-S5-P1` (`Arm 1: 5A`):**
   - *Measured values:* `the_internet_girl / 06_bass` `40 -> 17` (`--lock-patches = 22`, `0` detuned dual-oscillator adoptions across all `5` songs); `04_hh` `2 -> 0`; `the_internet_girl` `Side%` `12.95% -> 24.48%` (`L/R = 0.0 dB`, `Low<250 = 0.0 dB`, `PanC100 = 0.645`); `Lady / 08_guitar_staccato_pluck` `43 -> 42`; `Lady premaster_mix` `2 -> 2`; `not_fair_real` `21 -> 23` (`Side = -300.0 dBFS`); `ordinary_toro` `30 -> 30`; `69/69` contracts, `51/51` pins, `0` `false_od`, `0` `od_abstain`, `0` NF, `0` bypass.
2. **`D-S5-P2` (`Arm 2: 5B`):**
   - *Measured values:* `r71_h1_v8` achieved `>= 10%` net total blocker reduction on `2/3` true-stereo songs (`the_internet_girl 258 -> 214` `[-17.1%]`, `d_angelo_lady 117 -> 65` `[-44.4%]`; `Still Sound 75 -> 83` `[+10.7%]`), `0` ghost crashes, `0` HF calls; `True-Mix Bark L1 Total` moved `1.443 -> 1.604` (`+0.161`), `0.751 -> 0.904` (`+0.153`), `0.738 -> 0.721` (`-0.017`) and `CQT60 L1` moved `5.695 -> 5.425` (`-0.270`), `4.112 -> 4.331` (`+0.219`), `4.050 -> 4.030` (`-0.020`) across the `3` stereo songs; mono controls moved `not_fair_real 23 -> 39` (`+16`) and `ordinary_toro 30 -> 36` (`+6`); `70/70` contracts, `51/51` pins, `0` NF, `0` bypass.
3. **`D-S5-P3` (`Arm 3: 5C`):**
   - *Measured values:* `the_internet_girl / 02_snare` `CAT9_HF_AIR_COLLAPSE = False` (`02_snare = 1 <= 2`, global `02_snare CancelPairs 6 / 3 -> 0` `[-100%]`); `02_snare` = `0` on `Still Sound` and `0` on `Lady`; cumulative drum blockers `15 -> 6` (`-60.0%` vs `4B-3b`) and `12 -> 6` (`-50.0%` vs `Arm 1`); protected `not_fair_real / 03_toms = 0` and `ordinary_toro / 03_toms = 0`; `True-Mix Bark L1 Total` vs `Arm 1` improved on `2/5` songs (`ordinary_toro 0.672 -> 0.651`, `the_internet_girl 1.443 -> 1.266`) and increased on `3/5` (`not_fair_real 0.491 -> 0.530`, `Still Sound 0.751 -> 0.954`, `Lady 0.738 -> 0.843`); `71/71` contracts, `51/51` pins, `0` `false_od`, `0` `od_abstain`, `0` NF, `0` bypass.

## 8. Open Technical Scope & Candidate Stage 6 Agenda (`Entry 142`)

1. **Item 1 — Close All `15` Drum QA Harness Loopholes First (Zero-Magic-Number Physics):** Promote per-event drum gates (`Gates 1, 5, 6, 8, 9`) from `INFO` to hard blockers, extend onset-flux band to `75 Hz-18 kHz`, replace fixed thresholds with onset-coincidence + continuous-envelope-vs-re-attack ratio + Zwicker Bark masking audibility, and add Situation A (true double) vs Situation B (continuous open-to-choke decay) contract tests.
2. **Item 2 — Drum Open-to-Choke Articulation & Legacy Anti-Averaging Sweep:** Fix `04_hh` open-to-choke tail re-triggering & `drums_unsplit` bleed floor, plus audit legacy sidechain/modulation/envelope reductions across `true_mix_residual_bridge.py`, `audio_patch_matcher.py`, and `fx_chains.py`.
3. **Item 3 — Authorized `48`-Song Clean Corpus Training (`Stage 6B`):** Re-ingest the `4` user-restored clean replacement WAVs (`Restored.zip`), train separator-free multi-instrument harmonic perception (attacking the `83.6%` `CLAPSep` wall on `the_internet_girl / 07..11`), and train real-guitar `Step 3` embeddings + OS-isolated Kontakt `PatchResolve` indexing (unlocking `Electri6ity L4` on `Lady / 08_guitar`).
4. **Item 4 — Headless Null-Audio Render Flag (`stem-desk-host`):** Add `--headless` null-audio render mode to `stem-desk-host` (once unfrozen) so OS headset connect/disconnect events never interrupt `:8767` offline renders.

<!-- E6_PHASE2_BOUNDARY -->
## 9. Phase 2 Peer & Custodian Audit Ledger (`#1338..#1349`, Unanimous `5/5` Round-2 Clearance)

- **Round 1 (`#1338..#1343`, commit `a89c5a67851328ebe58ff7399f8ec71d4e17956e`):**
  - `mathematician #1339`: `APPROVE` (`0` blockers; live CPU FFT proof `max|Re(H)| = 5.013e-16`; `21/21` disk parity; non-blocking `[M-S5-N1..N5]`).
  - `custodian #1340`: `APPROVE · CUSTODY CLEAR` (`0` blockers; `51/51` pins, `1,985/1,985` full-song PNGs, `108/108` non-null `best_catalog_label` & `15` `adopted_label` spans closing `[C-S4B3B-N2]`, `9/9` live `og126` blocks, `0` Stage-5 training, `0` leaks, `e6_check.py ok=true`; non-blocking `[C-S5-N1]`; formal scientific abstention per `E100-G1`).
  - `acoustician #1341`: `BLOCK` on `1` collector-only factual fix `[A-S5-B1]` (`kontakt_smo_count` substring matched `5` non-Kontakt synths, reporting `21` vs exact `16` Kontakt `(SMO)` states; `0` pipeline/DSP/custody defects; non-blocking `[A-S5-N1..N4]`).
  - `musician #1342`: `APPROVE` (`0` blockers; `8` Split-Ear WAVs + spectrogram verified firsthand; non-blocking `[Mu-S5-N1..N5]`).
  - `perceiver #1343`: `APPROVE` (`0` blockers; `4` full-song PNGs + `5` Split-Ear WAVs verified firsthand; non-blocking `[P-S5-N1..N5]`, identifying `Gate D3` anti-phase mono-fold false-dropout bug `[P-S5-N2]` and `Still Sound` `09_other_synth_pad` `+9.18 dB` dry-VST variance `[P-S5-N4]`).
- **Round 2 (`#1344..#1349`, commit `2b1b363fbb795297b2f2613a407a8fc6b761a942` — `[A-S5-B1]` closed strictly on CPU, `0` pipeline edits, `0` re-renders):**
  - `mathematician #1345`: `APPROVE` (`kontakt_smo_count = 16` verified exact on disk).
  - `custodian #1346`: `APPROVE · CUSTODY CLEAR` (`3/3` refreshed SHAs, `e6_check.py ok=true`, `51/51` pins, `0` leaks; abstains per `E100-G1`).
  - `perceiver #1347`: `APPROVE` (`[A-S5-B1]` closed, `0` pipeline drift).
  - `acoustician #1348`: `APPROVE` (`[A-S5-B1]` closed, `kontakt_smo_count = 16` verified in JSON & report `L13`/`L68`).
  - `musician #1349`: `APPROVE` (`[A-S5-B1]` closed, `0` pipeline drift).
- **Stage 6 Specialist Carry-Ins Collected for Independent Oversight (`Entry 142`):**
  1. Close all `15` drum QA loopholes + `16th` `Gate D3` anti-phase mono-fold bug (`mix_audit.py:L603-615`, `[A-S5-N2]`, `[P-S5-N2]`, `[M-S5-N4]`, `[P-S5-N5]`, `[Mu-S5-N1]`).
  2. Fix `04_hh` open-to-choke articulation & `< 180 Hz` static `S3/S0` quadrature phase wall (`fx_chains.py:L461-489`, `[A-S5-N1]`, `[P-S5-N1]`), plus log Stage-2 parent-vs-children `max_abs_split_residual` separately from Stage 1+2+3 `Conservation SNR` (`[M-S5-N2]`, `[A-S5-N4]`, `[P-S5-N3]`).
  3. Enforce deterministic `PatchResolve` seeding + `--lock-patches` for A/B runs (`[M-S5-N3]`, `[P-S5-N4]`, `[Mu-S5-N5]`) and rebalance MixOpt drum-bus HF/presence (`[A-S5-N3]`) + `poly <= 12` on verified clash-free keyboard voicings (`[Mu-S5-N4]`).
  4. Add Bregman temporal-disjointness / intro-tail guard + pitch-register invariance & real-guitar pairs in authorized `48`-song `Stage 6B` corpus training (`[M-S5-N5]`, `[P-S5-N3]`, `[Mu-S5-N2..N3]`).

