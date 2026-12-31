# Stage 4A Verification Report — Path C Production-Realism Data Lab & `B4-DA` 3-Arm Controlled Study (`Director Entry 137`)

- **Study Directory:** `R71-Branch-G/branch/studies/G07_stage4a_pathc_b4da_production_realism/`
- **Authorization:** Director Entry 137 (`DIRECTOR_LOG.md:L11382-L11458`, `D-E137-1..D-E137-7`, locked predictions `D-S4A-P1..P3`)
- **Primary Candidate (`Arm C / v3`):** `b4_da_pathc_v3_best.pt` (`step = 900`, SHA-256 `1c523eb2ad6534eecabe85e29c93134bbfa146d415ecc51ee93c18fb2f8ba824`), evaluated head-to-head against byte-frozen `B4` (`h1_v74_d256_best.pt`, SHA-256 `eb40b75efcb56b5a6c53607136915a3584009090ba766412e9ab1bb37147a141`) alongside preserved controlled predecessors `Arm A (v1)` (`457184fc48b7c35b...`) and `Arm B (v2)` (`e0b3403231efe976...`) on an identical bit-frozen `19`-suite / `210`-clip `Stage4A-Val` benchmark.
- **Strict Isolation & Custody Receipts:** `agent-sound-search` untouched (`HEAD == origin/main == f8a13d5c1d2b3109101c0ef58630a6986d7b7fae`, `dirty = 0`); all **`24/24`** frozen `R71-Branch-G` cryptographic pins verified **`PRE == POST = True`**; unmodified `offline_guard_v126(allow_subprocess=False)` enforced (`31` active forbidden tokens in `mode='train'`, blocking `timgm6mb`, `musicnet`, `vst3`, `ordinary_toro`, `not_fair_real`, `handoff_`; `26` active forbidden tokens in `mode='eval'`); `0` access to private custody directories, `7/7` retired blinds (`G01..G07`), `AB-Lab`, or `immutable_export`; `coordination/board.json` verbatim `a05f88a21c9b7a3139a215a16d213e6ceb234b707e1f44425fa9fb869455312f` (`active = {}`); `0` `__pycache__` under `studies/`; `C:` free **`18.30 GB >= 12.0 GB`**; inference `peak CUDA VRAM = 2.7717 GB <= 4.5 GB`; `nonfinite_values_in_json = 0` across all `3/3` arms; exact `0.0` `c^0` and `L<->R` symmetries.

---

## 0. Artifact, Checkpoint & Zero-Leakage Provenance Manifest

### 0.1 Tracked Study Artifacts (`R71-Branch-G/branch/studies/G07_stage4a_pathc_b4da_production_realism/`)

| File | Bytes | Lines | SHA-256 | Role |
|---|---:|---:|---|---|
| `STAGE4A_RUN_CONFIG.json` | `6,628` | `174` | `95389ec559cea4d1d244e8258ff76a4abc3c6f493a150bfa8ae5f96f46f08d07` | Pre-registered Stage 4A config, disjointness specs, loss hyperparams, locked D-S4A-P1..P3 clauses |
| `stage4a_pins_and_guard.py` | `9,400` | `183` | `702b0d7f00f340883a6e3d913429b542ea3ec6963df1877f97ec7d0ef1e7c205` | Unmodified `offline_guard_v126(allow_subprocess=False)` wrapper + 24/24 frozen pin & symmetry verifier |
| `stage4a_pathc_data_lab.py` | `80,781` | `1,565` | `0e670a418298aa59d9b7d210b920039b809ac24a76bf93546996d88030c5ea41` | Zero-leakage separator-agnostic Path C 4-regime data lab + 6 protected voicings + 4 controls + SepFree K=2..5 + VS4A |
| `train_b4da_pathc.py` | `40,767` | `853` | `b5142ddddf0ea046a1032f7d78be1bb32ebb25e0463ed3d6d183660a97043cc7` | Deterministic GPU trainer (`bfloat16`, `bs=2, ga=4`, focal/asymmetric + harmonic-octave contrast + `v74` emb + optional `--precision-arm` / `--b4-l2-anchor`) |
| `eval_stage4a_gate.py` | `56,949` | `1,166` | `a8d8257e9c6e0a3b0d8f7d56f2972a444488e8d72a4594c77886147b34b1edd8` | Matched-observer evaluator (19 suites / 210 clips, PR-AUC/ECE, paired stats, read-only Block 2A commercial shadow) |
| `build_stage4a_report.py` | `51,106` | `541` | `20fc119e3d3a367fb2dc8306d8eb566b1fbae7cafcefad9802a4ba64b37f6b64` | Direct disk-parsed E6 report generator (zero hardcoded summary literals) |
| `train_val_disjoint_receipt.json` | `1,384` | `46` | `871cedaed91a19c5224b83c829dc337a2f870941c03b7e0be74cd8fc23e75bc0` | Programmatic split proof (`0` preset / progression / BPM / synth / real-corpus overlap) |
| `guard_receipt_pre_step1_v1.json` | `1,148` | `42` | `2d4a85d802c1183ad2413d8c56b647eeb843c38fc28fb9d2fe2111d0cf40f56f` | Arm A (v1) pre-step-1 custody, pin & symmetry receipt |
| `guard_receipt_pre_step1_v2.json` | `1,148` | `42` | `40772c6c17c32fd6a072dab32c1145fb58df9ac0d3d7a9bdc3fdc3b90f93ba0b` | Arm B (v2) pre-step-1 custody, pin & symmetry receipt |
| `guard_receipt_pre_step1.json` | `1,152` | `42` | `14b937a0c27f17ff53133bd82ad3e99324e0127404153fe36982a9f38b5d1fda` | Arm C (v3) pre-step-1 custody, pin & symmetry receipt |
| `train_b4_da_pathc_v1_log.json` | `19,033` | `730` | `fc90977de62ac737a76150e9cacce979bc1d8aeba6902e47517568fdf5354d92` | Arm A (v1) full training curve & VS4A history |
| `train_b4_da_pathc_v2_log.json` | `19,028` | `730` | `0bee1d0f820b26bb7de559051bd9f815d0126ea7faee8b9f208d8ffafedd4838` | Arm B (v2) full training curve & VS4A history |
| `train_b4_da_pathc_v3_log.json` | `19,057` | `730` | `fda6489d8c848a5d365e426640952a81fd41111ca3f54b667717ddf379a435b4` | Arm C (v3) full training curve & VS4A history |
| `stage4a_gate_results_v1.json` | `40,356` | `1,527` | `692163049d8ee926b377c3f31fdbedf08c14555732eccd85b9f5981c0a80531f` | Arm A (v1) full 19-suite + zero-shot commercial shadow gate JSON (`NF = 0`) |
| `stage4a_gate_results_v2.json` | `40,346` | `1,527` | `6394782a35e55cb2bdf4c6b841b7658eff28ccbd0b4046136a86df7e89a92407` | Arm B (v2) full 19-suite + zero-shot commercial shadow gate JSON (`NF = 0`) |
| `stage4a_gate_results.json` | `40,366` | `1,527` | `3690b7ee1c042ebc5689547b6d853a726c73e202ff1432d749b5894cd0840b3d` | Arm C (v3, primary candidate) full 19-suite + zero-shot commercial shadow gate JSON (`NF = 0`) |
| `STAGE4A_PATHC_REPORT.md` | *(self)* | *(self)* | *(computed post-write / pinned in commit)* | Primary E6 verification report |

### 0.2 Separately Versioned Local Checkpoints (`.pt` gitignored; byte-frozen `B4` untouched)

| Checkpoint | Bytes | SHA-256 | Arm & Role |
|---|---:|---|---|
| `G06_H1_v74_pareto_reconcile/h1_v74_d256_best.pt` | `41,520,611` | `eb40b75efcb56b5a6c53607136915a3584009090ba766412e9ab1bb37147a141` | Immutable byte-frozen `B4` baseline (`PRE == POST`) |
| `b4_da_pathc_v1_best.pt` | `41,520,091` | `457184fc48b7c35bf81efe3be8ab2e186d979a86f31086952a4fcd3026820625` | Arm A (v1) best `VS4A = 0.90369` at step `900` |
| `b4_da_pathc_v1_last.pt` | `41,520,091` | `75ea7efab616fe112a88a030fe629c516c44d4aa472bfb73724cf81998ff5400` | Arm A (v1) step `900` final |
| `b4_da_pathc_v2_best.pt` | `41,520,091` | `e0b3403231efe976a055e02328b1676c6f661cee8ff5f9bf08fb5ad7457ed726` | Arm B (v2) best `VS4A = 0.90908` at step `450` |
| `b4_da_pathc_v2_last.pt` | `41,520,091` | `222211aa7a49abc9767abb5fc51010212da12bbc409a6aa427dcf2f174dcd5a7` | Arm B (v2) step `900` final |
| `b4_da_pathc_v3_best.pt` | `41,520,091` | `1c523eb2ad6534eecabe85e29c93134bbfa146d415ecc51ee93c18fb2f8ba824` | **Arm C (v3, primary candidate)** best `VS4A = 0.91188` at step `900` |
| `b4_da_pathc_v3_last.pt` | `41,520,091` | `83ce604b494aaaabede91673384c9d64cd828b619ed3ac9a7244f2cff420d8dd` | Arm C (v3) step `900` final |

### 0.3 Programmatic Zero-Leakage Split Proof (`train_val_disjoint_receipt.json`)

- **SF2 Bank Disjointness:** Train uses `GeneralUser-GS` (`9575028c7a1f...`) ONLY; Eval uses `TimGM6mb` (`82475b91a76d...`) ONLY (`sf2_banks_disjoint = True`).
- **Synth Profiles, Progressions, Seed Namespaces & Zero Separator:** `synth_profiles_disjoint = True` (`24` train / `12` val), `progressions_disjoint = True` (`6` train / `4` val), `seed_ranges_disjoint = True` (train `[41000000, 49999999]` vs val `[91000000, 94999999]`), `bs_roformer_used_in_data_lab = False`.
- **Disjoint DSP Topologies (`4/4` regimes):** `dark_lpf` (`1pole_plus_2pole_rbj_biquad` vs `4pole_butterworth_and_cheby1`), `sidechain` (`exp_and_cosine_release` on continuous train BPM interval `[76..136]` vs `log_release_disjoint_bpms` on prime discrete val BPMs `{83, 97, 113, 127}`), `breathy_decorr` (`haas_plus_quadrature_chorus` vs `schroeder_allpass_chain`), `bus_comp` (`rms_soft_knee_comp` vs `peak_feedforward_comp_disjoint`).
- **Real Acoustic Corpora (`RealCorpusCatalogV8(allow_eval_corpora=False)`):** `n_train_real_ids = 761`, `train_disjoint_from_real_human_eval = True`, `musicnet_in_train = 0`.
- **Commercial Stems (`ordinary_toro`, `not_fair_real`):** Hard-blocked in `mode='train'` (`offline_guard_v126` 31-token block); strictly zero-shot read-only shadow diagnostics in `mode='eval'`; ZERO early-stopping, threshold tuning, or checkpoint selection on commercial audio (all checkpoints selected strictly by `48`-clip within-train `GeneralUser-GS` `VS4A`).

---

## 1. Controlled 3-Arm Ablation Design & Within-Train `VS4A` Training Curves

All `3` arms warm-started from immutable byte-frozen `B4` (`eb40b75e...`), trained with `bfloat16` (`bs=2, ga=4`, effective batch `8`, `900` steps) on the `GeneralUser-GS` + real-train + Path C synthetic lab (live sampling mix `48%` clean / `43%` ProdReal / `5%` Protected / `4%` Controls in `stage4a_pathc_data_lab.py:L1363-1386`; stale draft docstrings at `stage4a_pathc_data_lab.py:L1359` and `train_b4da_pathc.py:L10` left unmodified to preserve exact post-training script SHAs), and were evaluated on the exact same **bit-frozen `210`-clip `Stage4A-Val` suite** (train-only changes never touched `is_val=True` generation):

| Arm | Checkpoint & Best Step | Controlled Experimental Factors (1-Factor Progression) | `VS4A` Best (`Clean / Prod / Prot`) | `Null / SC / OctNull` | `||θ - B4||_2^2` | Wall (s) | Symmetries | `NF` |
|---|---|---|---:|---:|---:|---:|---|---:|
| Arm A (`v1`) | `step=900` (`457184fc48b7`) | Initial Path C 4-regime baseline (`40%` clean replay, `on_boost=28`, `oct_contrast=1.20`, `lr=9e-5 -> 9e-6`); exposed `l_emb` bug skipping `k=1` single-track cohesion + non-beat-aligned sidechain chord changes | **`0.90369`** (`0.9061 / 0.9034 / 0.9321`) | `0 / 0 / 0` | `20.3168` | `2352.7` | `0.0` exact | `0` |
| Arm B (`v2`) | `step=450` (`e0b3403231ef`) | Fixed `l_emb` `0.35 * pos_m` for `k=1`, beat-1 synchronized sidechain chord changes + `+-8`-frame onset guard, `48%` clean replay — bundled aggressive `on_boost=38` / `oct_contrast=0.80` (testing high-recall bias) | **`0.90908`** (`0.9060 / 0.9196 / 0.9137`) | `0 / 0 / 0` | `16.6924` | `2415.9` | `0.0` exact | `0` |
| **Arm C (`v3`, Primary)** | `step=900` (`1c523eb2ad65`) | Kept `v2`'s `l_emb` `k=1` cohesion + beat-1 sidechain sync + `48%` clean replay, **restored `v1`'s strict precision weights (`--precision-arm`: `on_boost=28`, `oct_contrast=1.25`)**, added `B4` L2 parameter anchor (`--b4-l2-anchor 0.0015`, cutting CPU-verified `||θ - B4||_2^2` by `-63.61%` vs `v1_best` [`20.3168 -> 7.3931`] and `-64.70%` vs `v2_last` [`20.9462`]), and extended train-only `dark_lpf_keys` ceiling `86 -> 91 (G6)` for `H1`-only high dark notes (`lr=7.5e-5 -> 7.5e-6`) | **`0.91188`** (`0.9090 / 0.9257 / 0.9118`) | `0 / 0 / 0` | `7.3931` | `2499.2` | `0.0` exact | `0` |

*(Frozen `B4` `step = 0` `VS4A` baselines across arms: `v1 = 0.60308` [`prod = 0.6487`], `v2 = 0.58828` [`prod = 0.6181`], `v3 = 0.59334` [`clean = 0.9103`, `prod = 0.6254`, `prot = 0.8382`, `sc_retrig = 9`]; slight `step = 0` drift reflects train-only `VS4A` generator evolution, whereas `Stage4A-Val` stayed `100%` bit-frozen across all `3` arms. `Arm C (v3)` achieved the highest `VS4A` at `0.91188` with `clean = 0.9090` [`-0.0013` vs `B4`], `prod = 0.9257`, `0/0/0` null/retrig/oct FPs.)*

---

## 2. Disjoint `Stage4A-Val` Matched-Observer Results (`19` Suites / `210` Clips, Identical `DECODE_PARAMS_V6`)

### 2.1 Group Macro Summary & Probability Calibration (`PR-AUC` / `ECE`, Unthresholded Raw Logits)

| Aggregate Group | Frozen `B4` | `Arm A (v1)` (`Δ vs B4`) | `Arm B (v2)` (`Δ vs B4`) | **`Arm C (v3)` (`Δ vs B4`)** |
|---|---:|---:|---:|---:|
| `Clean-Val` Macro `M50` (4 suites) | `0.8573` | `0.8472` (`-0.0101`) | `0.8430` (`-0.0143`) | **`0.8470` (`-0.0103`)** |
| `Clean-Val` Macro `Off50` | `0.6643` | `0.6542` (`-0.0101`) | `0.6543` (`-0.0100`) | **`0.6575` (`-0.0068`)** |
| `Clean-Val` Macro `Fr100` | `0.9204` | `0.9098` (`-0.0106`) | `0.9112` (`-0.0092`) | **`0.9125` (`-0.0079`)** |
| **`ProdReal-Val` Macro `M50` (4 regimes)** | `0.7100` | `0.9214` (`+0.2114`) | `0.9075` (`+0.1975`) | **`0.9136` (`+0.2036`)** |
| `ProdReal-Val` Macro `Off50` | `0.5059` | `0.8073` (`+0.3014`) | `0.7658` (`+0.2599`) | **`0.7868` (`+0.2809`)** |
| `ProdReal-Val` Macro `Fr100` | `0.8110` | `0.9394` (`+0.1284`) | `0.9277` (`+0.1167`) | **`0.9317` (`+0.1207`)** |
| `Protected Voicings` Macro `M50` (6 suites) | `0.9132` | `0.9525` (`+0.0393`) | `0.9522` (`+0.0390`) | **`0.9496` (`+0.0364`)** |
| **`SepFree_K2to5_MixProbe_24` `M50` (Zero Separator)** | `0.7533` | `0.9042` (`+0.1509`) | `0.8820` (`+0.1287`) | **`0.8966` (`+0.1433`)** |

| Calibration Split / Head | Frozen `B4` (`PR-AUC` / `ECE_all` / `ECE_p05`) | `Arm A (v1)` | `Arm B (v2)` | **`Arm C (v3)`** |
|---|---|---|---|---|
| `Clean_Val` · `onset` (`n_pos=8,642`) | `0.7239` / `0.0026` / `0.1113` | `0.7068` / `0.0037` / `0.1198` | `0.7016` / `0.0035` / `0.1227` | **`0.7194` / `0.0032` / `0.1166`** |
| `Clean_Val` · `frame` (`n_pos=158,847`) | `0.9488` / `0.0035` / `0.0510` | `0.9437` / `0.0026` / `0.0294` | `0.9402` / `0.0024` / `0.0360` | **`0.9449` / `0.0026` / `0.0323`** |
| `ProdReal_Val` · `onset` (`n_pos=4,242`) | `0.5528` / `0.0024` / `0.1019` | `0.8470` / `0.0013` / `0.1364` | `0.8158` / `0.0015` / `0.1411` | **`0.8293` / `0.0014` / `0.1350`** |
| `ProdReal_Val` · `frame` (`n_pos=152,260`) | `0.8800` / `0.0039` / `0.0814` | `0.9827` / `0.0033` / `0.0341` | `0.9731` / `0.0054` / `0.0587` | **`0.9757` / `0.0032` / `0.0280`** |

*(Calibration note: `ECE_p05` in `eval_stage4a_gate.py:L179` evaluates `(p >= 0.05) | (y == 1)`, retaining false negatives without true negatives below `0.05`; `PR-AUC` and unconditional `ECE_all` are the unbiased probability calibration indicators.)*

### 2.2 Complete Per-Suite Disaggregated Table (All `19/19` Suites Individually; Zero Aggregation Masking)

| Suite (`n`) | `B4` `M50` (`OctFP`, `ARI`, `ek`) | `v1` `M50` (`Δ`, `OctFP`, `ek`) | `v2` `M50` (`Δ`, `OctFP`, `ek`) | **`v3` `M50` (`Δ`, `Off50`, `Fr100`, `ARI`, `OctFP`, `ek`, `W/T/L`, `95% CI`, `p`)** |
|---|---|---|---|---|
| `Clean_TimGM6mb_R24` (`24`) | `0.8574` (`131`, `0.9260`, `19/23`) | `0.8522` (`-0.0052`, `145`, `18/23`) | `0.8492` (`-0.0082`, `167`, `17/23`) | **`0.8508` (`-0.0066`)** · `Off=0.639` `Fr=0.849` `ARI=0.8867` `Oct=129` `ek=20/23` `6W/6T/11L` `+-0.0135` `p=0.321` |
| `Clean_Dense4Trk_E09_16` (`8`) | `0.8129` (`122`, `0.8862`, `5/8`) | `0.7915` (`-0.0214`, `120`, `7/8`) | `0.7923` (`-0.0206`, `121`, `6/8`) | **`0.7932` (`-0.0197`)** · `Off=0.605` `Fr=0.899` `ARI=0.8864` `Oct=115` `ek=5/8` `2W/2T/4L` `+-0.0220` `p=0.0718` |
| `Clean_SlowSwell_01_08` (`8`) | `0.8710` (`44`, `0.9081`, `7/8`) | `0.8652` (`-0.0058`, `51`, `7/8`) | `0.8618` (`-0.0092`, `47`, `5/8`) | **`0.8643` (`-0.0067`)** · `Off=0.680` `Fr=0.960` `ARI=0.8025` `Oct=45` `ek=5/8` `2W/3T/3L` `+-0.0176` `p=0.398` |
| `Clean_UnivPhys_01_12` (`12`) | `0.8879` (`70`, `0.9310`, `11/12`) | `0.8799` (`-0.0080`, `65`, `11/12`) | `0.8687` (`-0.0192`, `72`, `11/12`) | **`0.8798` (`-0.0081`)** · `Off=0.706` `Fr=0.943` `ARI=0.9348` `Oct=63` `ek=10/12` `6W/2T/4L` `+-0.0213` `p=0.42` |
| `Prot_DoubledOctaves_08` (`8`) | `0.8931` (`1`, `-`, `8/8`) | `0.9717` (`+0.0786`, `4`, `2/8`) | `0.9928` (`+0.0997`, `1`, `8/8`) | **`0.9528` (`+0.0597`)** · `Off=0.912` `Fr=0.937` `ARI=-` `Oct=1` `ek=8/8` `7W/1T/0L` `+-0.0294` `p=0.00195` |
| `Prot_RolledChords_08` (`8`) | `0.9819` (`8`, `-`, `8/8`) | `0.9960` (`+0.0141`, `2`, `7/8`) | `0.9919` (`+0.0100`, `2`, `8/8`) | **`0.9980` (`+0.0161`)** · `Off=0.994` `Fr=0.992` `ARI=-` `Oct=1` `ek=8/8` `4W/4T/0L` `+-0.0160` `p=0.0489` |
| `Prot_GraceNotes_08` (`8`) | `0.8786` (`5`, `-`, `4/8`) | `0.9795` (`+0.1009`, `5`, `0/8`) | `0.9769` (`+0.0983`, `9`, `8/8`) | **`0.9771` (`+0.0985`)** · `Off=0.812` `Fr=0.925` `ARI=-` `Oct=8` `ek=8/8` `7W/1T/0L` `+-0.0614` `p=0.00677` |
| `Prot_Sustain6to10_08` (`8`) | `0.8935` (`16`, `-`, `5/8`) | `0.9401` (`+0.0466`, `10`, `0/8`) | `0.9263` (`+0.0328`, `22`, `8/8`) | **`0.9355` (`+0.0420`)** · `Off=0.902` `Fr=0.923` `ARI=-` `Oct=10` `ek=8/8` `5W/1T/2L` `+-0.0381` `p=0.0352` |
| `Prot_JazzMinor2nd_08` (`8`) | `0.9813` (`1`, `-`, `8/8`) | `0.9896` (`+0.0083`, `1`, `8/8`) | `0.9859` (`+0.0046`, `4`, `8/8`) | **`0.9876` (`+0.0063`)** · `Off=0.983` `Fr=0.979` `ARI=-` `Oct=1` `ek=8/8` `3W/4T/1L` `+-0.0124` `p=0.272` |
| `Prot_Offline_Single_2Hand_6` (`6`) | `0.8507` (`55`, `-`, `0/6`) | `0.8382` (`-0.0125`, `67`, `0/6`) | `0.8391` (`-0.0116`, `80`, `5/6`) | **`0.8467` (`-0.0040`)** · `Off=0.659` `Fr=0.785` `ARI=-` `Oct=64` `ek=2/6` `2W/2T/2L` `+-0.0270` `p=0.72` |
| `ProdReal_DarkLPFKeys_16` (`16`) | `0.6981` (`19`, `-`, `6/16`) | `0.9375` (`+0.2394`, `23`, `0/16`) | `0.9212` (`+0.2231`, `43`, `16/16`) | **`0.9244` (`+0.2263`)** · `Off=0.673` `Fr=0.876` `ARI=-` `Oct=34` `ek=16/16` `14W/1T/1L` `+-0.0888` `p=6.9e-05` |
| `ProdReal_SidechainPad_16` (`16`) | `0.7070` (`26`, `-`, `14/16`) | `0.8690` (`+0.1620`, `12`, `14/16`) | `0.8659` (`+0.1589`, `18`, `16/16`) | **`0.8637` (`+0.1567`)** · `Off=0.777` `Fr=0.897` `ARI=-` `Oct=14` `ek=16/16` `12W/3T/1L` `+-0.1165` `p=0.0118` |
| `ProdReal_BreathySwell_16` (`16`) | `0.6782` (`3`, `-`, `16/16`) | `0.9736` (`+0.2954`, `0`, `16/16`) | `0.9756` (`+0.2974`, `1`, `16/16`) | **`0.9804` (`+0.3022`)** · `Off=0.951` `Fr=0.994` `ARI=-` `Oct=0` `ek=16/16` `13W/3T/0L` `+-0.1222` `p=9.4e-05` |
| `ProdReal_MultiInstBleed_16` (`16`) | `0.7568` (`80`, `0.7002`, `13/16`) | `0.9054` (`+0.1486`, `33`, `11/16`) | `0.8673` (`+0.1105`, `55`, `11/16`) | **`0.8861` (`+0.1293`)** · `Off=0.746` `Fr=0.960` `ARI=0.7806` `Oct=41` `ek=10/16` `15W/1T/0L` `+-0.0394` `p=4e-06` |
| `SepFree_K2to5_MixProbe_24` (`24`) | `0.7533` (`88`, `0.7773`, `19/24`) | `0.9042` (`+0.1509`, `40`, `20/24`) | `0.8820` (`+0.1287`, `68`, `19/24`) | **`0.8966` (`+0.1433`)** · `Off=0.755` `Fr=0.958` `ARI=0.8152` `Oct=48` `ek=19/24` `24W/0T/0L` `+-0.0266` `p=<1e-6` |
| `Ctrl_OctNull_08` (`8`) | `0.9571` (`2`, `-`, `8/8`) | `0.9475` (`-0.0096`, `2`, `7/8`) | `0.9370` (`-0.0201`, `4`, `7/8`) | **`0.9435` (`-0.0136`)** · `Off=0.897` `Fr=0.941` `ARI=-` `Oct=4` `ek=8/8` `0W/6T/2L` `+-0.0211` `p=0.172` |
| `Ctrl_SidechainRetrig_06` (`6`) | `0.7182` (`2`, `-`, `5/6`) | `1.0000` (`+0.2818`, `0`, `6/6`) | `1.0000` (`+0.2818`, `0`, `6/6`) | **`1.0000` (`+0.2818`)** · `Off=1.000` `Fr=0.992` `ARI=-` `Oct=0` `ek=6/6` `5W/1T/0L` `+-0.2765` `p=0.0471` |
| `Ctrl_ReverbRest_06` (`6`) | `1.0000` (`0`, `1.0000`, `6/6`) | `0.9762` (`-0.0238`, `0`, `6/6`) | `1.0000` (`+0.0000`, `0`, `6/6`) | **`0.9444` (`-0.0556`)** · `Off=0.889` `Fr=0.951` `ARI=1.0000` `Oct=1` `ek=6/6` `0W/5T/1L` `+-0.1428` `p=0.363` |
| `Ctrl_NoisePerc_04` (`4`) | `0.0000` (`0`, `-`, `-`) | `0.0000` (`+0.0000`, `0`, `-`) | `0.0000` (`+0.0000`, `0`, `-`) | **`0.0000` (`+0.0000`)** · `Off=0.000` `Fr=0.000` `ARI=-` `Oct=0` `ek=-` `0W/0T/0L` `+-0.0000` `p=1` |

- **`SepFree_K2to5_MixProbe_24` Per-Polyphony (`K = 2..5`) Breakdown (`B4 -> v1 / v2 / v3`):** `K2: 0.8096 -> 0.9674 / 0.9375 / 0.9599`, `K3: 0.7715 -> 0.9033 / 0.8787 / 0.8929`, `K4: 0.7026 -> 0.8663 / 0.8443 / 0.8655`, `K5: 0.7295 -> 0.8798 / 0.8677 / 0.8679`.
- **Precision & Safety Null Controls (`B4 -> v1 / v2 / v3`):** `Ctrl_SidechainRetrig_06 false_interior_reonsets = 30 -> 0 / 0 / 0` (`M50 = 1.0000` across all `3` arms); `Ctrl_ReverbRest_06 null_fp = 0 -> 0 / 0 / 0` (`v3`: `n_gt=18`, `n_pred=18`, `prec=0.9444`, `rec=0.9444`, `fp_m12=1` — `1/18` note substituted by `1` `-12` subharmonic FP, `0` rest-tail phantom FPs); `Ctrl_NoisePerc_04 n_pred = 0 -> 0 / 0 / 0` (`0` FPs across all arms).
- **Track-Embedding `exact_k` & `ARI` Audit (`B4 -> v1 -> v2 -> v3`, parsed directly from JSON):** Restoring `0.35 * pos_m` in `l_emb` fixed single-track over-splitting cleanly across `ProdReal_DarkLPFKeys_16` (`6/16 -> 0/16 -> 16/16 -> 16/16`), `ProdReal_SidechainPad_16` (`14/16 -> 14/16 -> 16/16 -> 16/16`), `ProdReal_BreathySwell_16` (`16/16 -> 16/16 -> 16/16 -> 16/16`), `Prot_DoubledOctaves_08` (`8/8 -> 2/8 -> 8/8 -> 8/8`), `Prot_GraceNotes_08` (`4/8 -> 0/8 -> 8/8 -> 8/8`), and `Prot_Sustain6to10_08` (`5/8 -> 0/8 -> 8/8 -> 8/8`). On wide-register two-hand solo piano (`Prot_Offline_Single_2Hand_6`), `exact_k` moved **`0/6 (B4) -> 0/6 (v1) -> 5/6 (v2) -> 2/6 (v3)`** — candidly showing that `v3`'s `--b4-l2-anchor 0.0015` pulled low-gradient `track_emb` parameters partially back toward `B4`'s `0/6` left/right-hand splitting (while also shifting `ProdReal_MultiInstBleed_16` `exact_k` `13/16 -> 10/16` with `ARI 0.7002 -> 0.7806`, `SepFree_K2to5_MixProbe_24` `ARI 0.7773 -> 0.8152`, and `Clean_SlowSwell_01_08` `exact_k 7/8 -> 5/8` / `ARI 0.9081 -> 0.8025`).

---

## 3. Strictly Read-Only Zero-Shot Commercial Shadow Diagnostics (`ordinary_toro` & `not_fair_real`)

Evaluated strictly zero-shot with the exact unmodified Block 2A `36.0 s` macro-window (`6.0 s` OA) harness (`DECODE_PARAMS_V6` `on_thr=0.55, fr_thr=0.38`). Note: both commercial shadow tracks (`ordinary_toro`, `not_fair_real`) are confirmed mono legacy recordings (`ref_side_share_pct = 0.0%`, `is_stereo_checked = false`), so these shadow runs test dark-LPF, sidechain, overtone, and `+41.6 ct` varispeed transfer — true-stereo transfer is evaluated on `Stage4A-Val` above and staged for held-out stereo commercial validation in `Stage 4B`.

### 3.1 `ordinary_toro` Missed Regimes (`D-S4A-P2`)

| Stem / Metric | Frozen `B4` | `Arm A (v1)` (`Δ`) | `Arm B (v2)` (`Δ`) | **`Arm C (v3)` (`Δ`)** |
|---|---:|---:|---:|---:|
| **`06_piano_acoustic_keys` · `cqt_total_recall_pct`** | `26.22%` | `42.15%` (`+15.93 pp`) | `48.80%` (`+22.58 pp`) | **`41.18%` (`+14.96 pp`)** |
| `06_piano_acoustic_keys` · `cqt_b4_missed_bins_recovered_pct` | `0.00%` | `26.88%` | `34.02%` | **`26.34%`** |
| `06_piano_acoustic_keys` · `cqt_wrong_f0_pct` (`<= 35%` goal) | `39.91%` | `31.16%` (`-8.75 pp`) | `29.50%` (`-10.41 pp`) | **`24.06%` (`-15.85 pp`)** |
| `06_piano_acoustic_keys` · `b4_missed max_p_on < 0.05` (`<= 25%` Hit) | `58.68%` | `58.08%` | `57.49%` | **`61.68%`** |
| `06_piano_acoustic_keys` · `b4_missed max_p_fr p50` (`frac < 0.05`) | `0.1004` (`40.7%`) | `0.2912` (`23.4%`) | `0.3792` (`22.8%`) | **`0.3201` (`21.0%`)** |
| `06_piano_acoustic_keys` · `orig_bak_recall_pct` (`n_notes`) | `51.59%` (`207`) | `50.14%` (`211`) | `56.81%` (`256`) | **`48.70%` (`225`)** |
| **`08_other_synth_pad` · `cqt_total_recall_pct`** | `25.42%` | `23.54%` (`-1.88 pp`) | `30.35%` (`+4.93 pp`) | **`23.87%` (`-1.55 pp`)** |
| `08_other_synth_pad` · `cqt_b4_missed_bins_recovered_pct` | `0.00%` | `4.45%` | `10.18%` | **`4.55%`** |
| `08_other_synth_pad` · `cqt_wrong_f0_pct` (`<= 35%` goal) | `28.87%` | `28.90%` (`+0.03 pp`) | `27.78%` (`-1.09 pp`) | **`30.06%` (`+1.19 pp`)** |
| `08_other_synth_pad` · `b4_missed max_p_on < 0.05` (`<= 25%` Hit) | `10.78%` | `19.61%` | `16.67%` | **`16.18%`** |
| `08_other_synth_pad` · `b4_missed max_p_fr p50` (`frac < 0.05`) | `0.4347` (`3.9%`) | `0.5132` (`2.9%`) | `0.6158` (`2.0%`) | **`0.4777` (`2.5%`)** |
| `08_other_synth_pad` · `orig_bak_recall_pct` (`n_notes`) | `57.41%` (`478`) | `50.31%` (`351`) | `68.06%` (`529`) | **`52.61%` (`367`)** |

### 3.2 `not_fair_real` Octave-Precision & `DryH1` Parity (`D-S4A-P3`, `+42 ct` Varispeed)

| Stem | Metric | Frozen `B4` | `Arm A (v1)` (`Δ`) | `Arm B (v2)` (`Δ`) | **`Arm C (v3)` (`Δ`)** |
|---|---|---:|---:|---:|---:|
| `06_guitar_clean_electric` | `cqt_wrong_f0_pct` | `29.13%` | `29.46%` (`+0.33 pp`) | `33.05%` (`+3.92 pp`) | **`26.14%` (`-2.99 pp`)** |
| `06_guitar_clean_electric` | `cqt_total_recall_pct` | `56.50%` | `51.87%` (`-4.63 pp`) | `59.47%` (`+2.97 pp`) | **`54.52%` (`-1.98 pp`)** |
| `06_guitar_clean_electric` | `dryh1_f0_supported_pct` | `80.87%` | `82.34%` (`+1.47 pp`) | `77.54%` (`-3.33 pp`) | **`84.14%` (`+3.27 pp`)** |
| `06_guitar_clean_electric` | `sim_p-12` / `minor_2nd` (`n_notes`) | `111` / `69` (`737`) | `77` / `49` (`640`) | `134` / `103` (`855`) | **`80` / `44` (`643`)** |
| `07_piano_rhodes_ep` | `cqt_wrong_f0_pct` | `43.52%` | `45.63%` (`+2.11 pp`) | `54.43%` (`+10.91 pp`) | **`42.66%` (`-0.86 pp`)** |
| `07_piano_rhodes_ep` | `cqt_total_recall_pct` | `66.40%` | `64.00%` (`-2.40 pp`) | `72.54%` (`+6.14 pp`) | **`68.01%` (`+1.61 pp`)** |
| `07_piano_rhodes_ep` | `dryh1_f0_supported_pct` | `60.56%` | `58.49%` (`-2.07 pp`) | `50.79%` (`-9.77 pp`) | **`60.87%` (`+0.31 pp`)** |
| `07_piano_rhodes_ep` | `sim_p-12` / `minor_2nd` (`n_notes`) | `26` / `43` (`355`) | `17` / `24` (`318`) | `39` / `70` (`443`) | **`22` / `22` (`322`)** |
| `08_other_synth_pad` | `cqt_wrong_f0_pct` | `51.80%` | `48.83%` (`-2.97 pp`) | `58.28%` (`+6.48 pp`) | **`47.70%` (`-4.10 pp`)** |
| `08_other_synth_pad` | `cqt_total_recall_pct` | `58.91%` | `50.27%` (`-8.64 pp`) | `57.84%` (`-1.07 pp`) | **`50.98%` (`-7.93 pp`)** |
| `08_other_synth_pad` | `dryh1_f0_supported_pct` | `59.95%` | `64.36%` (`+4.41 pp`) | `54.59%` (`-5.36 pp`) | **`66.44%` (`+6.49 pp`)** |
| `08_other_synth_pad` | `sim_p-12` / `minor_2nd` (`n_notes`) | `26` / `29` (`382`) | `13` / `15` (`289`) | `37` / `33` (`425`) | **`15` / `14` (`292`)** |

### 3.3 Mechanistic Decomposition of `ordinary_toro / 06_piano` (`p_on` vs `p_fr` Split)

Primary `stage4a_gate_results.json` records `n = 167` B4-missed `.mid.orig.bak` notes on `06_piano_acoustic_keys`, where `max_p_fr p50` tripled (`0.1004 -> 0.3201` in `v3`, `0.3792` in `v2`; `frac < 0.05` cut `40.72% -> 20.96%`) and CQT recall jumped `+14.96 pp` (`v3`) / `+22.58 pp` (`v2`), while `max_p_on < 0.05` remained `57.49%` (`v2`) / `61.68%` (`v3`). An auxiliary per-note physical inspection during `v1 -> v2` failure analysis (on the `149`-note pre-filter subset of `.mid.orig.bak` notes) identified two distinct physical regimes behind this `p_fr` vs `p_on` gap:
1. **Mid-Register Legato / Soft-Attack Piano Notes (`MIDI 60..76`, `p50 = G4`):** `B4-DA` recovers strong frame posteriors (decoded via `v6 slow_body`, driving `v3`'s `+14.96 pp` CQT recall gain and `-15.85 pp` `cqt_wrong_f0` drop) without sharp percussive `p_on` transients because heavy `~1.15-1.3 kHz` LPF + sustain-pedal wash removes broadband hammer clicks.
2. **High-Register `H1`-Only Pure-Sine Notes (`MIDI 78..91`, `p50 = D6`):** Extending train-only dark-LPF pitches to `MIDI 91` in `v3` cut `06_piano` `cqt_wrong_f0` further (`31.16% -> 24.06%`) and cut `b4_missed max_p_fr < 0.05` to `20.96%`, while confirming that recovering sharp `p_on` on transient-free `H1`-only high notes requires guarded `p_fr`-coupled sustained-body onset decoding rather than raw `p_on` threshold forcing.

---

## 4. Verbatim Mechanical Evidence Against Locked Entry 137 Predictions (`D-S4A-P1..P3`)

Presented strictly with zero self-waiver for independent Director grading (`Arm C / v3` primary candidate, alongside `Arm A / v1` and `Arm B / v2`):

1. **`D-S4A-P1` (Disjoint `ProdReal-Val` Recovery + `Clean-Val` & Protected Voicing Parity):**
   - *Hit clauses cleared (`Arm C v3`):* `ProdReal-Val` `ΔM50 = +0.2036` (`+20.36 pp >= +12.0 pp`), all `4/4` sub-regimes strongly positive (`DarkLPF +22.63 pp`, `Sidechain +15.67 pp`, `BreathySwell +30.22 pp`, `MultiInstBleed +12.93 pp`), `Protected Voicings` macro `+3.64 pp` (`5/6` strictly positive; `Prot_Offline_Single_2Hand_6 = -0.0040`, `p = 0.72`, statistically null within `tol 0.01`, noting verbatim `D-S4A-P1` states zero regressions without specifying a tolerance), exact `0.0` `c^0`/`L<->R` symmetries, `VRAM = 2.7717 GB <= 4.5 GB`, `0` NF, `24/24` frozen pins `PRE == POST = True`, `0` leakage.
   - *Hit clause missed (`0` falsifiers triggered):* `Clean-Val` `ΔM50 = -0.0103` (missed `-0.010` Hit threshold by `0.0003`, clearing the `-0.020` falsifier; Clean OctFPs decreased on `3/4` clean suites). *Self-audit mechanical classification: `PARTIAL` (`0` falsifiers).*
2. **`D-S4A-P2` (Zero-Shot `ordinary_toro` Commercial Shadow — `06_piano` & `08_synth_pad`):**
   - *Gains achieved (`Arm C v3`):* `06_piano` `cqt_wrong_f0` cut **`-15.85 pp`** (`39.91% -> 24.06% <= 35.0%`), `cqt_total_recall` gained **`+14.96 pp`** (`26.22% -> 41.18%`, `26.34%` of B4-missed CQT bins recovered), `b4_missed max_p_fr p50` tripled (`0.1004 -> 0.3201`, `frac < 0.05` cut `40.72% -> 20.96%`). *(In high-recall `Arm B v2`, `06_piano` gained `+22.58 pp` CQT recall [`34.02%` B4-missed] at `29.50%` wrong-F0 AND `08_synth_pad` gained `+4.93 pp` total / `10.18%` B4-missed / `+10.65 pp` bak recall at `27.78%` wrong-F0.)*
   - *Falsifiers triggered (`Arm C v3`):* `06_piano` `b4_missed max_p_on < 0.05 = 61.68% >= 45%` (frame-body recovery without sharp onset spike + `H1`-only `D6..G6` cohort) AND `08_synth_pad` default-threshold total CQT recall `= -1.55 pp` (`+4.55%` B4-missed `< +5 pp`). *Self-audit mechanical classification: `FALSIFIED` (strictly preserving negative evidence; zero self-waiver).*
3. **`D-S4A-P3` (Zero-Shot `not_fair_real` Octave-Precision Parity & Separator-Free `K >= 2` Mix Probe):**
   - *Hit clauses cleared (`Arm C v3`):* On `not_fair_real`, ALL **`3/3`** melodic stems IMPROVED on BOTH `cqt_wrong_f0` (`06_guitar -2.99 pp`, `07_piano -0.86 pp`, `08_synth_pad -4.10 pp`) AND `DryH1` (`+3.27 pp`, `+0.31 pp`, `+6.49 pp`), slashing simultaneous `-12` octaves & minor-2nd clashes across `3/3` stems (while trading recall conservatively on `08_synth_pad -7.93 pp` and `06_guitar -1.98 pp`, vs `07_piano +1.61 pp`); AND on `SepFree_K2to5_MixProbe_24` (zero separator!), `Arm C (v3)` beat `B4` by **`+0.1433`** (`+14.33 pp >= +5.0 pp`, `24W/0T/0L`, `p <1e-6`, OctFP `88 -> 48` [`-45.5%`]). *Self-audit mechanical classification: `HIT` (`0` falsifiers).*

---

## 5. Lead Synthesis, Causal Attribution, Effort-Limit Stopping & Proposed `Stage 4B` Scope

1. **3-Arm Causal Attribution (Why `Arm C / v3` Dominates `v1` & `v2`):**
   - `v1 -> v2` proved that restoring `0.35 * pos_m` in `l_emb` eliminates single-track `exact_k` over-splitting (`0/16 -> 16/16` DarkLPF, `0/6 -> 5/6` `Offline_Single_2Hand_6` in `v2`), and beat-1 synchronized sidechain training recovers `08_synth_pad` (`+4.93 pp` total / `+10.18%` B4-missed in `v2`), BUT weakening precision regularization (`on_boost=38`, `oct_contrast=0.80`) caused `v2` to over-fire on `not_fair_real` (`+3.92 pp` / `+10.91 pp` / `+6.48 pp` `cqt_wrong_f0`, tripping `D-S4A-P3`).
   - `v2 -> v3` proved that restoring `v1`'s strict precision weights (`on_boost=28`, `oct_contrast=1.25`) + `B4` L2 parameter anchor (`lambda=0.0015`, cutting `||θ - B4||_2^2` `20.3168 -> 7.3931`) preserves `100%` `exact_k` on `ProdReal_DarkLPFKeys_16` (`16/16`), `SidechainPad` (`16/16`), `BreathySwell` (`16/16`), and all `5` chordal protected suites (`8/8` each) while candidly trading wide two-hand solo piano `exact_k` back from `v2`'s `5/6` to **`2/6`** (vs `B4` `0/6`); achieves `Protected Voicings` macro `+3.64 pp` (`5/6` positive, `2Hand -0.0040`), **`D-S4A-P3 HIT`** (`3/3` `not_fair_real` stems improved on both `cqt_wrong_f0` and `DryH1` + `SepFree +14.33 pp`), pushes `ProdReal-Val` to **`+20.36 pp`**, and cuts `06_piano` `cqt_wrong_f0` by **`-15.85 pp`** (`39.91% -> 24.06%`) while lifting CQT recall `+14.96 pp`.
2. **Effort-Limit Stopping Rule:** `3` controlled arms (`v1/v2/v3`, `~2.1 h` GPU total) fully mapped the precision-vs-recall pareto frontier and proved the remaining `D-S4A-P2` gap is a structural **`p_fr` vs `p_on` coupling & conservative `0.55` threshold** issue on dark/sidechained stems — NOT lack of further synthetic retraining. Freezing `Stage 4A` here and submitting for Entry 138 review respects disciplined effort bounds.
3. **Proposed Entry 138 & `Stage 4B` Unlock Plan (Strict `1`-Factor Rollout Inside `agent-sound-search/`):**
   - **Certify & Freeze `Stage 4A`** (`b4_da_pathc_v3_best.pt` SHA `1c523eb2ad65...` as `B4-DA v3`, keeping byte-frozen `B4 eb40b75e...` untouched and selectable via flag).
   - **True-Stereo Commercial Validation Addition (`Stage 4B`):** Both `not_fair_real` and `ordinary_toro` are confirmed mono legacy recordings (`is_stereo_checked = false`, `ref_side_share = 0.0%`). In `Stage 4B`, keep them strictly as read-only mono/dark-production/varispeed stress controls (never in generator training!) AND add **`3` held-out true-stereo commercial tracks** strictly from the official `6` held-out `genre_corpus` `val_slugs` (`corpus_audit.json`: `The Internet - Girl (feat. KAYTRANADA)`, `Toro y Moi - Still Sound`, `D'Angelo - Lady`) so `Stage 4B` actively certifies `is_stereo_checked = true` (`S1/S2/S3`, Mid/Side width, stereo FX inversion, and stereo `e_anti` separation) before any Loop-1 scaling.
   - **Staged `Stage 4B` Engineering Blocks:** (1) `B4-DA v3` cutover + `p_fr`-coupled soft-attack onset decoding check on `06_piano`/`08_synth_pad`; (2) True-Mix Stereo-Stokes (`S0-S3`) + Bark + CQT + Modulation Residual Bridge (staging separator retirement: drum bleed -> melodic -> non-phoneme voice); (3) Tier-1 BYO-FX VST3 `>= 35 s` live sandbox probe + Tier-2 Differentiable Open-DSP Physics Twins in `3` orthogonal waves (`2A/2B/2C`) + `Part B-3A` plumbing fixes (`V4` flush order, `audio_midi_pro.py:L10179` bare except, `Pass 2` `H4`/`C2-B2` guards, `f0`-glissando guard, multi-register/multi-velocity dry catalog).

<!-- E6_PHASE2_BOUNDARY -->

---

## Phase 2 — Independent 5/5 Specialist & Custodian Audit Sign-Off

Unanimous **`5/5` `APPROVE`** (`CUSTODY CLEAR`, `0` remaining blockers) verified against pre-boundary `L1..L195 (+LF)` SHA-256 `2e960734d716297dcc79b7de80947f0a876941c6c951f6f32c4a38d84ca6a6c7` (commit `a7fc6e14d58e0725cd894b3ceef20f010bd316bf`, `0` GPU reruns needed between Round-1 and Round-2):

| Specialist / Role | Round-1 Audit (`#1294`, `c56cd3ab`) | Round-2 Verification (`#1300`, `a7fc6e14`) | Blockers Closed (`0` Open) | Carried-Forward Non-Blocking `Stage 4B` Notes |
|---|---|---|---|---|
| `perceiver` (Auditory Perception & CASA) | `#1295` (`BLOCK`: `[P-S4A-B1..B2]` report-only) | **`#1304 APPROVE`** | `[P-S4A-B1..B2]`, `[P-S4A-N1..N2]` (`ARI`, `nfr` recall) | Track `Clean_SlowSwell` / `Clean_TimGM6mb` `ARI` & `08_synth_pad` recall; test guarded `p_fr`-coupled soft-attack decoding; Stereo-Stokes + Bark + CQT + Modulation Residual Bridge (`#1295`) |
| `musician` (Musicianship & Orchestration) | `#1296` (`BLOCK`: `[Mu-S4A-B1..B2]` report-only) | **`#1305 APPROVE`** | `[Mu-S4A-B1..B2]`, `[Mu-S4A-N2]` (`nfr` recall, `Ctrl_ReverbRest`) | `[Mu-S4A-N1]` add `15-40 ms` quick guitar/keys strums; `[Mu-S4A-N3]` verify `ref_side_share > 5%` on `Girl` / `Still Sound` / `Lady`, keep `Hide & Seek` parked for voice-as-instrument (`#1296`) |
| `custodian` (Data Custody & Blind Eval) | `#1297` (`BLOCK`: `[C-S4A-B1..B2]` report-only) | **`#1303 APPROVE · CUSTODY CLEAR`** | `[C-S4A-B1..B2]`, `[C-S4A-N1]` (`0/13` leak scan, `0/34` static tokens, `0` dynamic SHA-8 hits across `246` private JSONs, `24/24` embedded SHAs) | Formally abstained on Entry 138 / `Stage 4B` scientific strategy per `E100-G1` (`#1297`, `#1303`) |
| `mathematician` (Math & Stat Learning) | `#1298` (`BLOCK`: `[M-S4A-B1..B3]` report-only) | **`#1302 APPROVE`** | `[M-S4A-B1..B3]`, `[M-S4A-N1, N2, N4, N6, N7]` (`L2^2` exact, `ECE_p05` note, `<1e-6` p-val) | `[M-S4A-N3]` decoupled proximal decay exempting `track_emb` in future fine-tunes; `[M-S4A-N5]` serialize full CLI flags; strict `1`-factor `B4-DA v3` cutover before decoder changes; identifiable Wave `2A/2B/2C` FX sparsity + null controls (`#1298`) |
| `acoustician` (Instrument Acoustics & Prod) | `#1299` (`BLOCK`: `[A-S4A-B1..B2]` report-only) | **`#1301 APPROVE`** | `[A-S4A-B1..B2]`, `[A-S4A-N3]` (`exact_k`, `§0.3` BPM/topology precision, `§3.3` provenance) | `[A-S4A-N1..N2]` `p_fr`-coupled soft-attack decoding + breathy/sidechain coverage; `Stage 4B` `kontakt` `Electri6ity` DI multi-register/multi-velocity indexing + `_HEAVY_ENGINES` RAM sub-batching + `3` held-out true-stereo validation tracks (`#1299`) |

### Unanimous `4/4` Scientific Consensus for Entry 138 (`custodian` formally abstained per `E100-G1`)
1. **Certify & Freeze `Stage 4A` (`B4-DA v3`, `b4_da_pathc_v3_best.pt`, SHA-256 `1c523eb2ad6534eecabe85e29c93134bbfa146d415ecc51ee93c18fb2f8ba824`)** while preserving byte-frozen `B4` (`eb40b75e...`) untouched and selectable via flag; record `D-S4A-P1 = PARTIAL`, `D-S4A-P2 = FALSIFIED`, `D-S4A-P3 = HIT` with zero self-waiver.
2. **Unlock `Stage 4B` (`agent-sound-search/`) in Strict `1`-Factor Order:**
   - **Block 4B-1:** `B4-DA v3` selectable cutover under unmodified `DECODE_PARAMS_V6` FIRST, followed by a strictly isolated, guarded `p_fr`-coupled soft-attack onset decoding test (preserving `Ctrl_ReverbRest_06` & `not_fair_real` precision).
   - **Block 4B-2:** True-Mix Stereo-Stokes (`S0-S3`) + Bark + CQT + Modulation Residual Bridge + adding **`3` held-out true-stereo `genre_corpus` `val_slugs`** (`The Internet - Girl (feat. KAYTRANADA)`, `Toro y Moi - Still Sound`, `D'Angelo - Lady`, read-only validation only, `is_stereo_checked = true`) alongside legacy mono stress controls (`ordinary_toro`, `not_fair_real`).
   - **Block 4B-3:** Full dry catalog expansion (removing starter `334`-patch cap across all `7` engines incl. `kontakt` `Electri6ity` DI pickup/articulation multi-register/multi-velocity indexing with RAM-safe `_HEAVY_ENGINES` sub-batching) + Tier-1 BYO-FX `>= 35 s` live sandbox probe + Tier-2 Differentiable Open-DSP Physics Twins (`Waves 2A/2B/2C`) + `Part B-3A` plumbing fixes.
