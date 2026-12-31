# `G06-S3a` Protocol Addendum — `AXIS_REPRESENTATION` Front-End Arms, Charter `G06-Clust` & Bounded `G01_SC` Frontier (`v1.1`)

- **Branch, Authority & Revision Lineage:** `R71-Branch-G/branch` (strictly isolated; zero writes outside `studies/G06_S3_attribution_clustering/`). Authored under **Entry 097 Ruling 5 & `D-E097-3`** (`DIRECTOR_LOG.md:L8177-L8287`, SHA-256 `5112878c0300e7ca3c2af7b609158a3042aecc25122b1b931654349567803ee2`; checkpoint `r71-branch-g` `e487a0b1ef86689f1d0de20b819532644c2d1cb1` / `dot-workspace` `980e34936b75742e019893f516f4e0f400c1c285`), extending byte-frozen `G06_S3_PROTOCOL.md v1.2` (`b8b8730ca2aa26c5caa916e55d55f3f4afd249a682c8784b2778148e88971bed`) after Stage `S3-0` certified and confirmed **`AXIS_REPRESENTATION`** (`run_s3_0/g06_s3_0_results.json` `c89264bbf1d1c5e02e2644fbf82ce6a8657015b6b759d2a5791d9475d796199d`, `G06_S3_0_REPORT.md v1.0` `a37a1984fa6d3e8c88707c1ccf320e911ba8bd447955d7dd58c72b2a00fe481b`). Revision lineage: `v1.0` (`de6fb482133db78980032c4b104e7bf6828327a1ddb0acc718879341133e4f7d`) -> `v1.1` (closes all Round 1 deduplicated blockers across Step 7/7b wiring, `S3a-R1` collinearity/isotropy/`v6_perp`, `S3a-R2` convex PSD `C_pre` & `off == 24`/`*_innov`, `S3a-R3` causal `N_B`-band MVDR peeling, `S3a-R4` `t >= 10` clamp & additive swell path, `S3-C1` unit-weighted pooled EB variance + BIC DOF, `S3-C2` true residual Bloch-6 stereo unmixing, `S3-C3` single-factor purity + exact `4`-cue & RMS GLRT formulas, `S3-G2` `roe_valid`, `S3-G3` `max(P, eps_p)` + `ki = k - 12` + spatial guard, complete `§5` leaf-key schema table & custody pins, and verbatim Phase 2 panel predictions strictly behind the unique `E6` boundary).
- **Execution Gate & Charter Cap (`S3a -> S3b`, Zero `S3c`, Zero Retries, Zero Waivers):** **Zero `S3a` runner authoring or execution is authorized prior to Entry 098 ratification.** Upon Entry 098 ratification of `v1.1`, runner authoring + `--selftest` (`ST-1..ST-8`) proceeds for Entry 099 SHA-lock, followed by strictly `1` CPU-only `S3a` `dev` run. Stage `S3b` is allowed strictly if `S3a` clears a pre-registered advancement rule (`§6.3`), and **`S3c` is permanently forbidden** (`G06_CONTRACT.md:L86`).
- **Scope & Champion Lock (`dev`-ONLY, `0` Generalization Claim):** Strictly exposed `dev` panels (`all_60` `TB` mixes = `60` mixes / `9,703` in-range `MIDI [21, 108]` GT notes; `209` Track A `dev` items + `4` digital-silence probes; `227` scheduled `dev` items + `24` digital-silence probes for Track `S3a-SC`; `G06_TA` clustering controls `M3_05`, `M8_09`, `M9_01..09`). Sole official champion remains frozen **`B3`** (`arm5_g04_s3b_b2_b1_d15`, `g04_s3_observer.py` `18acc5dff05902c0078efe1f26f4da688c7478ae2b7024c557bde4119afd7683`). Zero Principle-8 arms (`n_principle8_arms = 0`; `E89-G10` `M = 10` adaptive tie-preserving `ece_tie` remains mandatory if any Principle-8 arm is ever added in `S3b`). All holds remain intact (`G06-S4` / `F-010`, External `J`, `blind_v6` `0 / False / 0`, `5/5` retired splits, `topup_used = 0`, `D-E086-5` encrypted vault sync `DEFERRED` hard gate).

---

## 1. Single Active Research Questions & Binding `E97-G1` / `E97-G3` Pre-Lock Evidence

### 1.1 Three Strictly Decoupled, Non-Cross-Gating `G06-S3a` Questions

Per `G06_S3_PROTOCOL.md v1.2 §4` and Entry 097 Ruling 5, Stage `S3a` executes three independent, strictly non-cross-gating experimental tracks inside one shared-front-end CPU pass:

1. **Track `S3a-Det` (Routed `AXIS_REPRESENTATION` Detection Axis):** On exposed `dev` (`all_60 = 60` mixes / `9,703` GT notes, `209` Track A items), can a strictly single-factor causal front-end representation view (`S3a-R1..R4`, preserving the unaltered `B3` stereo `MultiResParsevalBankS3` path alongside each derived view) recover closed-loop `representation`-class misses and lift `all_60 M50_snd` by `>= +0.0250` (`p1_t < 0.05`, `g06_18 > 0`, `all_60 total_tp50_delta > 0`) while passing all `16` Track A safety and invariance gates?
2. **Track `S3a-Clust` (Charter `G06-Clust` Persistent Instrument Clustering Axis, `D-E085-4(f)`):** Holding frozen `B3` detected events bit-identical (`delta M50 == delta Off50 == delta Fr100 == 0.0`), can unit-weighted pooled empirical-Bayes diagonal variance + uncapped Step 3 BIC (`S3-C1`), residual Bloch-6 stereo unmixing + Wiener dominance for `iso == 0` (`S3-C2`), non-pan physical/CASA common-fate cues + GLRT-guarded linked-stack merging (`S3-C3`), or their exact union (`S3-C4`) lift primary `4c_b3` `all_60` `ARI_snd` by `>= +0.0500` (`p1_t < 0.05`) and `TrackF1_snd > 0` while preserving `M3_05 == M9_05 == M9_06 == 1`, `0` `oracle_k` collapses, and exact `R0` / `L <-> R` partition invariance?
3. **Track `S3a-SC` (Bounded `G01_SC` Open-Loop Frontier):** Built strictly on frozen `S2-RC2` (`0.498257` `all_60`, `0.481376` `g06_18`, `G01_SC = 6/18`), can strictly single-factor physics gates `S3-G1` (`h = 7..9` faint overtone veto), `S3-G2` (`off == 12` phase-decorrelation-invariant `d_ild_matched` + valid `roe <= 0`), or `S3-G3` (spatially consistent multi-fundamental additive-overtone accounting) eliminate the remaining non-inherited `G01_SC` false positives without eroding `all_60`, upper-register (`high_84_108` / `mid_72_83`), or `mid_36_71` chord-tone recall?

### 1.2 Binding `E97-G1` + `[M-S3-0-N1]` Pre-Lock Octave Base-Rate Check (Strictly Zero-Audio, `dev`-Only)

Executed strictly read-only on frozen `g06_s2_predictions.json` (`dddc3e09605f51b3cd6bda127dadb4d69586f3f3abe7cfb8114eeb6015169139`) and public `dev` manifests under `eval_g06_s3_0`'s `install_audit_guard(..., block_audio_opens=True)` (`audio_attempted = 0`, `blocked = 0`, `0` writes to `branch/`, `100%` exact parity with frozen `g06_s3_0_results.json`: `2,524` matched / `753` timing / `2,318` admission / `4,108` representation; `rep_wrong_octave_ol = 2,170`, `rep_wrong_octave_s2_0 = 1,484`, `late_gt250 = 504`, `already_open = 156`, `fr100_active = 689`; independently reproduced in Round 1 audit).

Every note's octave flag (`oct_set = {k - 24, k - 12, k + 12, k + 24} - T(g)`) was split into two mutually exclusive buckets:
- **`GT_backed`:** at least one detected octave pitch `q in oct_set` is an **active other GT note** (`h != g`): for `OL`, using Track B's active rule `h.onset_s <= tc + 0.015` and `h.offset_s > tc + 0.030`; for `S2-0`, using the `+-250 ms` span overlap `h.onset_s <= g.onset_s + 0.250` and `h.offset_s >= g.onset_s - 0.250` (note: restricting `S2-0` to onset-only `|h.onset_s - g.onset_s| <= 0.250` shifts `representation` `929 / 555` to `720 / 764`, preserving the identical enrichment conclusion);
- **`UNM_shadow`:** `det_oct` is non-empty and **zero** detected octave pitches are active GT notes (pure unmatched octave misattribution).

| Class (`all_60`) | `n` | Active GT `+-12/24` | `OL` `oct` (`%`) | `OL` `GT_backed` (`%`) | `OL` `UNM_shadow` (`%`) | `S2-0` `oct` (`%`) | `S2-0` `GT_backed` (`%`) | `S2-0` `UNM_shadow` (`%`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `matched` *(base rate)* | `2,524` | `880` (`34.87%`) | `969` (`38.39%`) | `445` (`17.63%`) | `524` (`20.76%`) | `712` (`28.21%`) | `375` (`14.86%`) | `337` (`13.35%`) |
| `timing` | `753` | `299` (`39.71%`) | `296` (`39.31%`) | `125` (`16.60%`) | `171` (`22.71%`) | `215` (`28.55%`) | `127` (`16.87%`) | `88` (`11.69%`) |
| `admission` | `2,318` | `1,072` (`46.25%`) | `1,143` (`49.31%`) | `613` (`26.45%`) | `530` (`22.86%`) | `745` (`32.14%`) | `470` (`20.28%`) | `275` (`11.86%`) |
| `representation` | `4,108` | `2,058` (`50.10%`) | `2,170` (`52.82%`) | `1,111` (`27.04%`) | `1,059` (`25.78%`) | `1,484` (`36.12%`) | `929` (`22.61%`) | `555` (`13.51%`) |
| **`rep - matched` Enrichment** | — | **`+15.23 pp`** | **`+14.43 pp`** | **`+9.41 pp`** | **`+5.02 pp`** | **`+7.91 pp`** | **`+7.75 pp`** | **`+0.16 pp`** |

**Register-Level `matched` vs `representation` Split (`b = below k-12/k-24`, `a = above k+12/k+24`):**

| Register | Class | `n` | `OL` `GT_backed` (`b / a`) | `OL` `UNM_shadow` (`b / a`) | `S2-0` `GT_backed` (`%`) | `S2-0` `UNM_shadow` (`%`) |
|---|---|---:|---:|---:|---:|---:|
| `sub_low` | `matched` | `326` | `45` (`13.80%`; `0 / 45`) | `87` (`26.69%`; `21 / 69`) | `43` (`13.19%`) | `63` (`19.33%`) |
| `sub_low` | `representation` | `179` | `27` (`15.08%`; `0 / 27`) | `74` (`41.34%`; `28 / 47`) | `36` (`20.11%`) | `57` (`31.84%`) |
| `mid_36_71` | `matched` | `1,660` | `308` (`18.55%`; `139 / 173`) | `327` (`19.70%`; `140 / 199`) | `255` (`15.36%`) | `211` (`12.71%`) |
| `mid_36_71` | `representation` | `2,947` | `759` (`25.76%`; `542 / 243`) | `780` (`26.47%`; `438 / 396`) | `689` (`23.38%`) | `423` (`14.35%`) |
| `mid_72_83` | `matched` | `402` | `57` (`14.18%`; `49 / 9`) | `91` (`22.64%`; `45 / 49`) | `45` (`11.19%`) | `57` (`14.18%`) |
| `mid_72_83` | `representation` | `777` | `260` (`33.46%`; `251 / 12`) | `167` (`21.49%`; `109 / 83`) | `160` (`20.59%`) | `65` (`8.37%`) |
| `high_84_108` | `matched` | `136` | `35` (`25.74%`; `33 / 2`) | `19` (`13.97%`; `12 / 9`) | `32` (`23.53%`) | `6` (`4.41%`) |
| `high_84_108` | `representation` | `205` | `65` (`31.71%`; `65 / 0`) | `38` (`18.54%`; `29 / 10`) | `44` (`21.46%`) | `10` (`4.88%`) |

**Key `E97-G1` Consequence:** Pure unmatched ghost-octave misattribution (`UNM_shadow`) is only `+5.02 pp` above `matched` in `OL` (`25.78%` vs `20.76%`) and essentially **zero (`+0.16 pp`)** in closed-loop `S2-0` (`13.51%` vs `13.35%`). Instead, **`GT_backed` co-occurring lower-octave masking** (`+9.41 pp` in `OL`, `+7.75 pp` in `S2-0`, overwhelmingly `below`: `b = 542` vs `a = 243` in `mid_36_71`, `251` vs `12` in `mid_72_83`, `65` vs `0` in `high_84_108`) dominates the octave signal — proving `S3a-Det` must target **general dense lower-voice / polyphonic harmonic masking**, NOT a narrow pure-octave swap heuristic.

### 1.3 Binding `E97-G3` Disjoint Decomposition of ALL `4,108` `representation` Misses (Incl. the `1,660` Residual Class)

Of `4,108` `representation` misses, `2,170` carry `oct_ol`, `504` carry `late_gt250_onset`, `226` carry both, leaving **`1,660` (`40.41%`)** carrying neither `oct_ol` nor `late_gt250_onset` (`1,580` [`38.46%`] carrying none of `oct_ol`, `late_gt250_onset`, `already_open`, or `fr100_active`).

**Prioritized Mutually Exclusive Partition (`sum == 4,108`, Exact):**

| Priority Bucket | `n` (`%` of `4,108`) | `OL_empty` (`0` OL det at `tc`) | `S2_empty` (`0` S2 act at `tc`) | Prior Sustain Bed (`%`) | `mid_36_71` (`%`) | `dur > 250 ms` (`%`) |
|---|---:|---:|---:|---:|---:|---:|
| `1_sustain_glue_open` (`already_open`) | `156` (`3.80%`) | `11` (`7.1%`) | `0` (`0.0%`) | `155` (`99.4%`) | `82.1%` | `78.2%` |
| `2_late_gt250_swell` (`late_gt250`, not open) | `496` (`12.07%`) | `31` (`6.2%`) | `13` (`2.6%`) | `465` (`93.8%`) | `90.7%` | `100.0%` |
| `3_fr100_midnote_other` (`fr100`, not 1–2) | `52` (`1.27%`) | `6` (`11.5%`) | `0` (`0.0%`) | `49` (`94.2%`) | `78.8%` | `92.3%` |
| `4_unmatched_oct_shadow` (`OL_UNM`, not 1–3) | `887` (`21.59%`) | `0` (`0.0%`) | `8` (`0.9%`) | `865` (`97.5%`) | `71.0%` | `74.1%` |
| `5_gt_backed_oct_mask` (`OL_GT`, not 1–4) | `937` (`22.81%`) | `0` (`0.0%`) | `5` (`0.5%`) | `918` (`98.0%`) | `64.9%` | `82.6%` |
| `6_non_oct_harm_below` (`+19/+28/+31/+34/+36` GT, not 1–5) | `657` (`15.99%`) | `38` (`5.8%`) | `15` (`2.3%`) | `637` (`97.0%`) | `61.2%` | `86.6%` |
| `7a_poly_plus_prior_bed` (other GT active + prior bed, not 1–6) | `850` (`20.69%`) | `98` (`11.5%`) | `24` (`2.8%`) | `850` (`100.0%`) | `75.3%` | `84.1%` |
| `7b_poly_fresh_chord` (other GT active, no prior bed) | `44` (`1.07%`) | `13` (`29.5%`) | `10` (`22.7%`) | `0` (`0.0%`) | `70.5%` | `86.4%` |
| `7c_solo_over_prior_bed` (mono at `tc`, over prior bed) | `29` (`0.71%`) | `10` (`34.5%`) | `5` (`17.2%`) | `29` (`100.0%`) | `58.6%` | `41.4%` |
| `8_true_isolated_solo` (no other GT, no prior bed) | **`0` (`0.00%`)** | `0` | `0` | `0` | — | — |

**Marginal Physical Enrichments Separating `representation` (`4,108`) & `residual` (`1,660`) From `matched` (`2,524`):**

| Physical Exposure at Onset Cluster `tc` | `matched` (`2,524`) | `representation` (`4,108`) | `rep - mat` | `residual` (`1,660`) |
|---|---:|---:|---:|---:|
| Lower GT pitch active at `tc` (`gt_lower_present`) | `1,626` (`64.42%`) | **`3,699` (`90.04%`)** | **`+25.62 pp`** | **`1,543` (`92.95%`)** |
| Non-octave harmonic of active lower GT (`+19/+28/+31/+34/+36`) | `392` (`15.53%`) | **`1,530` (`37.24%`)** | **`+21.71 pp`** | **`677` (`40.78%`)** |
| Octave of active lower GT (`+12/+24`) | `421` (`16.68%`) | **`1,537` (`37.41%`)** | **`+20.73 pp`** | `440` (`26.51%`) |
| Dense `>= 4` simultaneously active GT notes (`gt_act_other_n >= 3`) | `1,749` (`69.29%`) | **`3,580` (`87.15%`)** | **`+17.85 pp`** | **`1,436` (`86.51%`)** |
| Earlier lower-pitch GT note still sustaining/ended `<= 250 ms` | `1,987` (`78.72%`) | **`3,737` (`90.97%`)** | **`+12.24 pp`** | **`1,517` (`91.39%`)** |
| Adjacent `+-1/+-2` semitone active GT note (`gt_close_st`) | `424` (`16.80%`) | **`1,157` (`28.16%`)** | **`+11.37 pp`** | **`505` (`30.42%`)** |
| Co-active polyphony (`gt_act_other_n >= 1`) | `2,299` (`91.09%`) | **`4,048` (`98.54%`)** | **`+7.45 pp`** | **`1,631` (`98.25%`)** |
| `OL` total blackout (`0` `OL` pitches detected at `tc`) | `26` (`1.03%`) | `207` (`5.04%`) | `+4.01 pp` | `175` (`10.54%`) |
| `OL` non-empty (other pitch(es) already detected at `tc`) | `2,498` (`98.97%`) | **`3,901` (`94.96%`)** | `-4.01 pp` | **`1,485` (`89.46%`)** |

**Exact Mapping From `E97-G1`/`E97-G3` Evidence to Our `4` Orthogonal `S3a-Det` Arms (and Two Dropped Ideas):**
- **`0 / 4,108` (`0.00%`)** of `representation` misses are isolated solo notes; **`94.96%` (`3,901`)** occur where the front end is ALREADY detecting louder co-active lower/chord maskers (`90.04%` have a lower GT pitch active, `87.15%` sit inside `>= 4`-note polyphony, `90.97%` sit atop a sustaining lower-pitch bed). **`90.65%` (`3,724/4,108`)** lie in `MIDI 36-83` and **`83.52%` (`3,431/4,108`)** have duration `> 250 ms` (`le_100` is `5.82%`). Per Entry 097 Ruling 5:
  1. **Dropped:** Tentative `32-46 ms` short-aperture comb arm (`<= 5.8%` ceiling).
  2. **Not re-run in `S3a-Det`:** Frozen `S2-T6` (`Hinge-Off mod`; already certified at `0` `M50` drift & `+0.0389` `Off50`; reserved strictly for `S3b` integration if `S3a-Det` clears advancement).
  3. **Selected `4` Strictly Single-Factor Orthogonal Front-End Arms (`S3a-R1..R4`, strictly outside retired `PACSWBank n_cyc = 10`, standalone `F_1mb2`, `S2-RC1`, and `S2-T4` `H1` backtracking):** `S3a-R1` (collinear-guarded stereo-SCM orthogonal null-space residual `P_perp`), `S3a-R2` (convex-mean PSD pre-onset stereo positive innovation `Delta_+ C_LR`), `S3a-R3` (causal `N_B`-band `2x2` MVDR harmonic peeling + uncollided-partial residual comb), and `S3a-R4` (strictly causal `t >= 10` multi-frame `>= 260 Hz` positive log-power swell emergence `d/dt log P > 0`).

---

## 2. Track `S3a-Det` — Exact Specification of `S3a-0` & `S3a-R1..R4` (`AXIS_REPRESENTATION`)

### 2.1 Shared Backbone, Bloch-6 Algebra, Guarded `S3aProxyG06S3a` & Step 7 / Step 7b Tracker Wiring

- **Exact Bloch-6 <-> `2x2` Hermitian SCM Algebra (`g03_s2_observer.py:L275-L281`, `g06_s1r_frontend.py:L39-L56`):** For `v6 = [PL, PR, PM, PS, PCp, PCm]` along axis `0`:
  - `bloch6_to_cov(v6)`: `c_ll = v6[0]`, `c_rr = v6[1]`, `c_lr = 0.5 * (v6[2] - v6[3]) + 1j * 0.5 * (v6[4] - v6[5])`.
  - `cov_to_bloch6(c_ll, c_rr, c_lr)`: `pm = 0.5 * (c_ll + c_rr + 2 * Re(c_lr))`, `ps = 0.5 * (c_ll + c_rr - 2 * Re(c_lr))`, `pcp = 0.5 * (c_ll + c_rr + 2 * Im(c_lr))`, `pcm = 0.5 * (c_ll + c_rr - 2 * Im(c_lr))`, returning `[c_ll, c_rr, pm, ps, pcp, pcm]`.
  - Exact closed-form `2x2` Hermitian PSD projection `proj_psd_2x2(c_ll, c_rr, c_lr)`: clamp `c_ll = max(c_ll, 0.0)`, `c_rr = max(c_rr, 0.0)`, `r_max = sqrt(c_ll * c_rr)`, and if `|c_lr| > r_max` rescale `c_lr *= r_max / |c_lr|` (equivalent to Stokes-cone projection `g03_s2.project_v6_stokes_cone`, strictly `c^0` and `L <-> R` symmetric).
- **Unaltered Path & Unified Guarded Residual KL-MM Step (`S3aProxyG06S3a`):**
  1. Every arm `S3a-R1..R4` preserves frozen `B3`'s `MultiResParsevalBankS3` (`fe`, `fe10`, `v6`, `p_raw_db`, `tbcr_db`, `f_peak_h1`) and frozen `S3aProxyG04S3.infer_frame_s3a` **100% unaltered** to produce primary `(S_base, sc_base, fit_base)` (`fit_base` never mutated).
  2. Each arm computes strictly **ONE** derived `N_B`-band front-end view `V_view` (`(6, N_B)` signal block) + ranked candidate list `extra_cands_rep` (sorted by deterministic tie-break `(-score, k)`, capped at top `3` for `R1..R3` / top `2` for `R4`, strictly respecting `len(S_out) < max_poly = 8` and `k not in S_base`).
  3. **Exact Guarded Residual KL-MM Admission (Identical Across `R1..R4`):** If `S_base` is empty and `extra_cands_rep` is non-empty (only possible on `S3a-R4` swell frames), initialize `V_hat_base = V_bg_view + eps` (background floor); otherwise form `V_hat_base` from `S_base`'s frozen templates `M_base[i] = pol6_base[i][:, None] * w_h_base[i][None, :]` and amplitudes `H_base` held **strictly fixed** (`V_hat_base = sum_i H_base[i] M_base[i] + V_bg_view + eps`, zero drop or modification of any `S_base` key!). For each `k in extra_cands_rep` sequentially (`len(S_out) < max_poly = 8`), form candidate template `M_k = pol6_k[:, None] * w_h_k[None, :]` (where `w_h_k` is the `L1`-normalized positive power profile across `k`'s valid `h = 1..6` bands in `V_view`, and `pol6_k` is the arm's derived unit `6`-ch polarization vector), run `12`-step scalar KL-MM update `h_k <- h_k * sum(V_view * M_k / (V_hat_cur + h_k * M_k + eps)) / max(sum(M_k), eps)` starting from `h_k = 0.25 * sum(V_view[:, b_k]) / max(sum(M_k[:, b_k]), eps)` over `k`'s `h = 1..6` bands `b_k`, and **accept `k`** into `S_out` AND `fit_out["rep_admitted"]` (recording `fit_out["pol6_override"][k] = pol6_k` and `fit_out["w_h_override"][k] = w_h_k` for `_build_note_template`) iff:
     - `share_k = (h_k * sum(M_k[:, b_k])) / (sum(V_hat_cur[:, b_k] + h_k * M_k[:, b_k]) + eps) >= 0.04`, AND
     - `delta_J = J_KL(V_view[:, b_k], V_hat_cur[:, b_k] + h_k * M_k[:, b_k]) - J_KL(V_view[:, b_k], V_hat_cur[:, b_k]) < -1e-6 * sum(V_view[:, b_k])` (where `J_KL(V, V_hat) = sum(V * log((V + eps)/(V_hat + eps)) - V + V_hat)`).
     - Upon acceptance, update `V_hat_cur = V_hat_cur + h_k * M_k` before testing the next candidate in `extra_cands_rep`.
- **Mandatory Step 7 & Step 7b Closed-Loop Tracker Wiring (Prevents Silent Drop at `g04_s1_observer.py:L2368-L2444`):**
  1. **Step 7 (`S3a-R4` Additive Swell-Only Path):** When `S3a-R4` detects non-empty `swell_keys(t)` on a frame `t >= 10` where `is_disc == False`, `stag_found` is empty, and `has_res_trig == False`, invoke `_call_s3a(..., extra_cands_rep=swell_keys(t), swell_only=True)` and admit strictly the accepted `fit_out["rep_admitted"]` keys via `_admit_note` (`t_init_f = t`, zero backtracking!) **without** executing `_d1_trig` side effects (already-active notes are neither closed nor mutated!).
  2. **Step 7b (`rep_eligible` Guarded Pass-Through for `S3a-R1..R4`):** At `g04_s1_observer.py:L2427-L2443` / `g04_s3_observer.py:L1101-L1116`, any key `k_new` in `fit_out.get("rep_admitted", ())` is marked `rep_eligible = True` so it bypasses the `b2_eligible` scalar `p1_post >= 1.58 * p1_pre` drop gate, while remaining **strictly subject** to ALL safety guards: `k_new not in active`, `k_new not in just_closed`, `len(active) < max_poly (8)`, `R1_v2` plate-tail / Wallach echo veto, `R2a` restrike saturation guard, and `is_step8` exclusion!
  3. **Cache Integrity (`s3a_cache` & `proxy_cache`):** Both caches MUST hash `(arm_id, frame_idx_if_R2, v6_pre_bytes_if_R2, tuple(sorted(extra_cands_rep)), bool(swell_only))` alongside `v6_p`, `p_raw_db`, `tbcr_db`, `f_peak_h1`, `h1_is_peak`, `mod_band_db`, `async_novelty`.
- **Exact `E94-G3` Causality Table (Programmatically Cross-Checked Against `g06_s3a_det_arms.py`):**

| Arm ID | Single Active Representation Factor | Causality Tag (`E94-G3`) | Added Lookahead | Scale Inv (`0.5x/2.0x`) | `L <-> R` Swap Inv |
|---|---|---|---:|---|---|
| `S3a-0` | Frozen `B3` (`g04_s3.run_g04s3_track`, exact parity vs `S2-0`) | `causal-tracker-d15` | `0 ms` | Exact (`0.0`) | Exact (`1.0`) |
| `S3a-R1` | Collinear-guarded `2x2` stereo-SCM orthogonal null-space residual `P_perp` | `causal-tracker-d15` | `0 ms` | Exact (`c^0`) | Exact (`L <-> R`) |
| `S3a-R2` | Convex-mean PSD pre-onset stereo positive innovation `Delta_+ C_LR` | `causal-tracker-d15` | `0 ms` | Exact (`c^0`) | Exact (`L <-> R`) |
| `S3a-R3` | Causal `N_B`-band `2x2` MVDR peeling + uncollided-partial residual comb | `causal-tracker-d15` | `0 ms` | Exact (`c^0`) | Exact (`L <-> R`) |
| `S3a-R4` | Strictly causal (`t >= 10`) `120 ms` `>= 260 Hz` swell emergence (`d/dt log P > 0`) | `causal-tracker-d15` | `0 ms` | Exact (`c^0`) | Exact (`L <-> R`) |

### 2.2 Exact Code-Level Mathematical Formulas (`S3a-R1..R4`, Strictly `N_B`-Band Causal Coordinates)

Notation (`ki = k - 21` for `k in [21, 108]`, `b1 = key_h_band[ki, 0]`): let `c_ll, c_rr, c_lr = bloch6_to_cov(v6_p[:, :N_B])` and `b_ll, b_rr, b_lr = bloch6_to_cov(v6_p[:, N_B:])`, `P_h(b) = c_ll(b) + c_rr(b)`, `P_b(b) = b_ll(b) + b_rr(b)`, `p_ref = max(float(np.mean(P_h)), 1e-30)`, `eps = 1e-12 * p_ref`, and `ild(C) = (C_LL - C_RR) / (C_LL + C_RR + eps)`.

#### Arm `S3a-R1`: Collinear-Guarded `2x2` Stereo-SCM Orthogonal Null-Space Residual Front-End
1. **Active Masker Steering Vector & Isotropy Guard:** For each `k_d in sorted(S_base)`, collect `k_d`'s uncollided `h = 1..6` bands (fallback: all valid `h = 1..6` if `< 2`), pool `C_dom(k_d) = sum_{b} C(b)`, and compute eigenvalues `lam_1 >= lam_2 >= 0`. If `(lam_1 - lam_2) <= 1e-6 * (lam_1 + lam_2 + eps)`, mark `k_d` unpolarized (`u_dom(k_d) = None`, guaranteeing exact `L <-> R` swap invariance!). Otherwise extract unit principal eigenvector `u_dom(k_d) = [u_0, u_1]^T` and exact orthogonal complement `u_perp(k_d) = [-conj(u_1), conj(u_0)]^T`.
2. **Exact `C^2` Multi-Masker Collinearity Guard & `v6_perp` Construction:** For each band `b in [0..N_B-1]`, let `M_b = [k_d in sorted(S_base) claiming b via h = 1..9]`:
   - If `len(M_b) == 0` (unclaimed): `P_perp(b) = P_h(b)`, `B_perp(b) = max(P_b(b), eps)`, `C_perp(b) = C(b)`.
   - If `len(M_b) >= 1` AND every `k_d in M_b` has `u_dom(k_d) is not None` AND every pair `(k_i, k_j)` in `M_b` satisfies `|u_dom(k_i)^H u_dom(k_j)|^2 >= 0.90` (single masker or collinear maskers): pool `C_dom_b = sum_{k_d in M_b} C_dom(k_d)` (verify `(lam_1 - lam_2) > 1e-6 * (lam_1 + lam_2 + eps)`), extract single unit `u_perp_b`, and compute **BOTH** `P_perp(b) = max(0.0, Re(u_perp_b^H C(b) u_perp_b))` AND `B_perp(b) = max(eps, Re(u_perp_b^H B(b) u_perp_b))` using that **SAME** `u_perp_b`, reconstructing rank-1 residual SCM `C_perp(b) = P_perp(b) * (u_perp_b u_perp_b^H)`.
   - Otherwise (`>= 2` non-collinear maskers spanning `C^2`, or any unpolarized masker): **abstain** on band `b` (`P_perp(b) = 0.0`, `B_perp(b) = max(P_b(b), eps)`, `C_perp(b) = 0`).
   - Reconstruct `V_view = cov_to_bloch6(C_perp)` (`(6, N_B)`), `rho_perp(b) = P_perp(b) / (P_h(b) + eps)`, `snr_perp_db(b) = 10 * log10((P_perp(b) + eps) / (B_perp(b) + eps))`.
3. **Rank-1, Scale & `L <-> R` Proofs:** Single rank-1 source `C(b) = p(b) u u^H` -> `P_perp(b) == 0` identically; `>= 2` non-collinear maskers -> abstain `P_perp == 0` (zero `diag(1, 1)` leak!); `wav -> c * wav` scales `C, B, eps` by `c^2` (`c^0` exact); `L <-> R` swap maps `C -> J C J`, preserving `u_perp^H C u_perp` and `C_perp -> J C_perp J` identically (guarded against isotropic tie!).
4. **Candidate Proposal:** For each `k not in S_base` (`21 <= k <= 108`, `b1 >= 0`) having `>= 1` band in `h = 1..3` claimed by `S_base`: a valid harmonic `h in 1..6` (`b = key_h_band[ki, h-1]`) is a hit iff (if `len(M_b) >= 1`: `snr_perp_db(b) >= 8.0 and rho_perp(b) >= 0.12`; else: `snr_perp_db(b) >= 8.0` AND (if `h == 1`: `bool(h1_is_peak[ki])`)). Admit `k` into `extra_cands_rep` (ranked by `(-sum_{hit} snr_perp_db, k)`, top `3`) iff: (i) `n_hit >= 2`, (ii) `h = 1` (`b1`) is a hit with `10 * log10((P_perp(b1) + eps) / max(P_h)) >= -34.0 dB`, (iii) `not _is_fifth_imd_ghost(k, S_base)`, (iv) `_c5_suboct_allows(...)` passes (guards `ka - {12, 19}` per `g04_s3_observer.py:L117`). Set `pol6_k` = normalized `sum_{hit} V_view[:, b]`.

#### Arm `S3a-R2`: Convex-Mean PSD Pre-Onset Stereo Positive Innovation Front-End (`Delta_+ C_LR`)
1. **Causal Frame Context & Guaranteed-PSD Pre-Onset Bed:** Plumb `(frame_idx = t, V6_tot)` read-only from `fe` into `S3aProxyG06S3a.set_frame_context(t, V6_tot)` (verified identical `MultiResParsevalBankS3` `V_mr` unit scale as `v6_p` in `ST-2`). If `t < 2`, `extra_cands_rep = []`. For `t >= 2`, let `pre_slice = range(max(0, t - 4), max(1, t - 1))` (`80..40 ms` strictly pre-onset, `0 ms` lookahead):
   - Project each pre-frame `u in pre_slice` onto the PSD cone `C_tot(u, b) = proj_psd_2x2(bloch6_to_cov(V6_tot[u, :, b]))` and take the **convex arithmetic mean** `C_pre(b) = (1 / len(pre_slice)) * sum_{u in pre_slice} C_tot(u, b)`. By convexity of the Hermitian PSD cone `H_+^2`, **`C_pre(b)` is mathematically guaranteed PSD (`det(C_pre) >= 0`, `lambda_min >= 0`)** on `100%` of inputs!
2. **Closed-Form `2x2` Positive Innovation & Decay-Tail Proof:** Form `D(b) = C_post(b) - 0.85 * C_pre(b)`, compute exact `2x2` Hermitian eigendecomposition `D(b) = lam_1 v_1 v_1^H + lam_2 v_2 v_2^H`, clip `lam_i^+ = max(lam_i, 0.0)`, and reconstruct `Delta_+ C(b) = lam_1^+ v_1 v_1^H + lam_2^+ v_2 v_2^H`, `Delta_+ P(b) = lam_1^+ + lam_2^+`, `V_view = cov_to_bloch6(Delta_+ C)`. On any decaying tail `C_post = gamma * C_pre` (`gamma <= 0.85`), `D(b) = (gamma - 0.85) C_pre <= 0` -> **`Delta_+ C(b) == 0` identically**. Strictly `c^0` and `L <-> R` symmetric.
3. **Exact `N_B`-Band Innovation Metrics & Candidate Proposal:** Let `P_pre(b) = C_pre_LL(b) + C_pre_RR(b)`, `B_innov(b) = max(P_b(b), 0.10 * P_pre(b), eps)`, `tbcr_innov_db(b) = 10 * log10((Delta_+ P(b) + eps) / (B_innov(b) + eps))`, `g_innov(b) = Delta_+ P(b) / (P_pre(b) + eps)`. Define exact `N_B`-band harmonic-guard helpers for `lo_k in S_base`:
   - `d_ild_innov(lo_k, k) = 0.5 * |ild(sum_{h=1..4 valid} C_post(lo_k, h)) - ild(sum_{h=1..4 valid} Delta_+ C(k, h))|`;
   - `r_oe_innov(lo_k)`: let `ev_p = [Delta_+ P(lo_k, h) for h in (2, 4, 6) if valid]` and `od_p = [Delta_+ P(lo_k, h) for h in (1, 3, 5) if valid]`; if `len(ev_p) >= 2 and len(od_p) >= 2`, `r_oe_innov = ln((mean(ev_p) + eps) / (mean(od_p) + eps))`, else `0.0`;
   - `r_19_innov(lo_k) = ln((Delta_+ P(lo_k, 3) + eps) / (sqrt(Delta_+ P(lo_k, 1) * Delta_+ P(lo_k, 5)) + eps))` if `h = 1, 3, 5` valid, else `0.0`.
   - Admit `k not in S_base` (ranked by `(-sum_{hit} tbcr_innov_db, k)`, top `3`) iff: (i) `>= 2` valid harmonics in `h = 1..6` satisfy `tbcr_innov_db(b) >= 6.0 and g_innov(b) >= 0.35`, (ii) `h = 1` (`b1`) satisfies `tbcr_innov_db(b1) >= 6.0`, `g_innov(b1) >= 0.35`, and `10 * log10((Delta_+ P(b1) + eps) / max(P_h)) >= -34.0 dB`, (iii) for every `lo_k in S_base` with `off = k - lo_k in {12, 19, 24}`, require `d_ild_innov(lo_k, k) >= 0.14` OR (`off == 12` and `r_oe_innov(lo_k) > 0.65`) OR (`off == 19` and `r_19_innov(lo_k) > 0.65`) OR (`off == 24` and `Delta_+ P(b1) >= 0.25 * Delta_+ P(b1_lo)` and `r_oe_innov(lo_k) > 0.65`), (iv) `not _is_fifth_imd_ghost(k, S_base)` and `_c5_suboct_allows(...)` pass. Set `pol6_k` = normalized `sum_{hit} V_view[:, b]`.

#### Arm `S3a-R3`: Causal `N_B`-Band `2x2` MVDR Peeling + Uncollided-Partial Residual Comb Front-End
1. **Self-Contained Causal `N_B`-Band `2x2` MVDR Peeling (Zero Call to `(97, 9)` `build_s1r0_mvdr_base` or Centered `S3SCMMatchedBank`; Strictly `0 ms` Lookahead):**
   - Start from `R_LL, R_RR, R_LR = c_ll.copy(), c_rr.copy(), c_lr.copy()` (`(N_B,)`).
   - For each `k_d in sorted(S_base)` (deterministic order): estimate rank-1 unit Hermitian projector `P_d = u_d u_d^H` (`r00, r11, r01`) from `k_d`'s uncollided `h = 1..6` bands in `(R_LL, R_RR, R_LR)` (fallback: all valid `h = 1..6`; if isotropic `(lam_1 - lam_2) <= 1e-6 * (lam_1 + lam_2 + eps)`, skip peeling `k_d` to preserve exact `L <-> R` symmetry!). On every valid `h = 1..9` band `b` of `k_d`, compute exact `2x2` MVDR power `w_h(b) = 1.0 / max(Re(u_d^H (R(b) + eps I)^{-1} u_d), eps)` (`sv._mvdr_power_2x2` scalar formula, capped at `<= R_LL(b) + R_RR(b)`), subtract `w_h(b) * (r00, r11, r01)` from `(R_LL[b], R_RR[b], R_LR[b])`, and project back via `proj_psd_2x2`!
   - Define `res_P(b) = R_LL(b) + R_RR(b)`, `V_view = cov_to_bloch6(R_LL, R_RR, R_LR)`, and explicit collision mask `coll_mask[b] = True` iff `|12 * log2(S3_CENTERS[b] / (h * f0(k_d)))| <= 0.50` for any `k_d in S_base` and `h in 1..12`.
2. **Uncollided-Partial Comb Scoring (`N_B`-Band Coordinates, Strictly `c^0` & `L <-> R` Symmetric):**
   - For each `k not in S_base` (`21 <= k <= 108`), let `U_k = [h in 1..9 : key_h_band[ki, h-1] >= 0 and not coll_mask[key_h_band[ki, h-1]]]`, and define band residual SNR `snr_res_db(b) = 10 * log10((res_P(b) + eps) / (P_b(b) + eps))`.
   - Define `is_tonal_uncoll(h, b)` = `(snr_res_db(b) >= 10.0) and (res_P(b) >= 0.25 * P_h(b))` AND (if `h == 1`: `bool(h1_is_peak[ki])`, else `True`). Count `n_uncoll_hit = sum_{h in U_k} is_tonal_uncoll(h, b)`.
   - Define `r_oe_nb(lo_k)` on `P_h` (`h in (2,4,6)` vs `h in (1,3,5)`, `>= 2` each else `0.0`) and `d_ild_nb(lo_k, k) = 0.5 * |ild(C_dom(lo_k)) - ild(sum_{h in U_k} R(b))|`.
   - **Harmonic-Relation Protection:** If `k` is a harmonic (`off in {12, 19, 24, 28, 31}`) of ANY `lo_k in S_base`, require: (a) `>= 2` uncollided odd partials `h in {1, 3, 5, 7} cap U_k` passing `is_tonal_uncoll`, (b) `r_uncoll(k) = ln((mean_{h in odd cap U_k} res_P(b) + eps) / (mean_{h in odd cap U_k} P_b(b) + eps)) >= 2.30` (`>= +10 dB`), (c) `P_h(b1) >= 0.01 * max(P_h)`, and (d) for every `lo_k` with `k - lo_k == 12`, `r_oe_nb(lo_k) > 0.65 or d_ild_nb(lo_k, k) >= 0.14`.
   - **Non-Harmonic Case:** Require `n_uncoll_hit >= 2`, `10 * log10((max_{h in U_k} res_P(b) + eps) / max(P_h)) >= -32.0 dB`, and if `k - 1` or `k + 1` in `S_base`, require `bool(h1_is_peak[ki]) and snr_res_db(b1) >= 10.0 and res_P(b1) >= 0.25 * P_h(b1)`.
   - Also require `not _is_fifth_imd_ghost(k, S_base)` and `_c5_suboct_allows(...)`; rank by `(-sum_{hit} snr_res_db, k)` top `3`; set `pol6_k` = normalized `sum_{h in U_k cap hits} V_view[:, b]`.

#### Arm `S3a-R4`: Strictly Causal (`t >= 10`) Multi-Frame `>= 260 Hz` Swell-Emergence Front-End (`d/dt log P > 0`)
1. **Strictly Causal Multi-Harmonic Growth Trigger (Zero Negative Indexing, Zero Lookahead, Zero Backtracking):**
   - Uses strictly already-computed `20 ms` `fe` arrays (`P_tot`, `P_bg`, `V6_tot`, `frame_db`, `floor_hom`) and `p_frame_pk_max` (`g04_s1_observer.py:L1174`) + `S3_CENTERS` (`L1046`).
   - For each `k in [21, 108]`, define native `>= 260 Hz` swell probe bands `H_sw(k) = [b for b in key_h_band[ki, (1:6 if k < 60 else 0:5)] if b >= 0 and S3_CENTERS[b] >= 260.0]`.
   - Evaluate strictly for **`t >= 10`** (never negative indices!; defensively clamp `u_lo = max(0, t - 10)` in code) with `frame_db[t] >= -34.0`, on keys `k not in active` and not triggered by `S3a-R4` within the past `4` hops (`80 ms`):
     - Band `b in H_sw(k)` is a **rising swell witness** iff: (a) `gain_db(t, b) = 10 * log10((P_tot[t, b] + floor_hom) / (P_tot[t - 5, b] + floor_hom)) >= 4.5`, (b) monotone steps `sum_{j=0..4} 1[P_tot[t - j, b] >= 0.98 * P_tot[t - j - 1, b]] >= 4`, (c) `10 * log10((P_tot[t, b] + floor_hom) / (P_bg[t, b] + floor_hom)) >= 8.0`, and (d) AM-tremolo guard `P_tot[t, b] > 1.15 * max_{u in range(max(0, t - 10), t - 4)} P_tot[u, b]`.
     - Key `k` fires `swell_trig(t, k)` iff: (i) `>= 2` bands in `H_sw(k)` are rising swell witnesses, (ii) `sum_{b in H_sw(k)} P_tot[t, b] >= 0.004 * max(p_frame_pk_max[t], floor_hom)`, and (iii) for every `ka in active` with `k - ka in {12, 19, 24}`, `median_gain_db(ka) < 3.0` (where `median_gain_db(ka) = float(np.median([gain_db(t, b) for b in H_sw(ka)]))` if `len(H_sw(ka)) > 0` else `0.0`, guarding FM blooms `M8_06 / M9_10 / M9_12`!).
2. **Additive Causal Admission (`V_view = v6_p[:, :N_B]`):** Rank triggered keys by `(-mean_witness_gain_db, k)` top `2`; set `pol6_k` = normalized `sum_{b in witness_bands(k)} V6_tot[t, :, b]`; run through `S3aProxyG06S3a`'s unified guarded KL-MM step (with `swell_only=True` when `t` is not an onset frame -> zero `_d1_trig` side effects on existing `active` notes, onset stamped strictly at `t_init_f = t`!). Decaying reverb tails strictly yield `gain_db < 0` -> `0` triggers.

### 2.3 Exact Track `S3a-Det` Promotion Gate (`16` Clauses, Scored Strictly Separately)

An arm `a in {"S3a-R1", "S3a-R2", "S3a-R3", "S3a-R4"}` achieves **`all_pass == True`** iff ALL `16` clauses hold (`safety_pass == safety_invariance_all_pass == AND(clauses 5..16)`):
1. `all_60` macro `M50_snd` lift vs `S3a-0` `>= +0.0250` (unrounded `float64`);
2. One-sided paired `t`-test on `all_60` (`n = 60`) `p1_t < 0.05` (with Holm-Bonferroni `m = 4` `p1_holm_m4` reported alongside);
3. `g06_18` macro `M50_snd` lift vs `S3a-0` `> 0.0000`;
4. `all_60` `total_tp50_delta > 0`;
5. `digital_silence_ev == 0` (`4/4` probes);
6. `rest_dedicated_fp == 0`;
7. `rest_mixed_dedup_fp == 0`;
8. `sweep_rest_fp <= 2` (exact frozen `G06-S2` `reverb_sweep` rest-FP semantics, `B3 = 1/468`);
9. `m7_06_tp == 6`;
10. `oct_ctrl_3_fp_ev == 0`;
11. `r0_06_max_clack_ev <= 1`;
12. `r0_06_max_trem_ev <= 5`;
13. `bloom_max <= 6` (`max(M8_06, M9_12)`) AND `bloom_m9_10 <= 6`;
14. Exact `R0_01 == R0_02` scale invariance (`r0_scale_max_diff == 0.0`) AND `L <-> R` swap invariance (`lr_swap_max_diff == 0.0`);
15. `nonpos_dur == 0`, `same_pitch_overlaps == 0`, `short_lt_40ms == 0` (`g06/g04` scope matching `eval_g06_s2.py`), `nonfinite_count == 0`;
16. Exact `E94-G3` `causality_crosscheck.exact == True`.

---

## 3. Track `S3a-Clust` — Charter `G06-Clust` Persistent Instrument Clustering (`D-E085-4(f)`, Scored Strictly Separately)

### 3.1 Dual Regimes, Frozen Baselines & Zero Detection Drift

Evaluated on all **`60` `TB` mixes** (`prior_42` + `g06_18`) plus the **`11` `G06_TA` clustering controls** (`M3_05`, `M8_09`, `M9_01..09`), reusing the single-pass `MultiResParsevalBankS3` `fe` arrays already extracted per item:
- **Regime `4a_gt` (Diagnostic):** Exact GT note events (`0` `B3` detection noise; `G06-S0` `prior_42`: `ARI 0.4587`, `TrackF1 0.7336`, `exact_k 26/42`).
- **Regime `4c_b3` (Primary Promotion Regime):** Frozen `B3` (`S3a-0`) detected events, asserting **`max_event_metric_delta == 0.0`** (`delta M50 == delta Off50 == delta Fr100 == 0.0`).
- **Live-Verified Frozen `S3-C0` (`D15`, `g02_s2_clusterer.py` `cc7f49fa3fec2413f7a4f7d9441a27dfae39094cc8760acf9e7b87e4704a36e2`) `4c_b3` Baselines:**
  - `all_60`: `ARI_snd = 0.391550`, `TrackF1_snd = 0.236200`, `exact_k = 22/60`;
  - `prior_42`: `ARI_snd = 0.427295`, `TrackF1_snd = 0.253400`, `exact_k = 16/42`;
  - `g06_18`: `ARI_snd = 0.308144`, `TrackF1_snd = 0.196039`, `exact_k = 6/18`, `tight_pan = 0.039700 (0/6)`, `4trk = 0.223700 (1/6)`, `idsw = 110`;
  - `G06_TA` `k_hat` (`k_gt`): `M3_05 = 1 (1)`, `M8_09 = 1 (2)`, `M9_01 = 3 (4)`, `M9_02 = 1 (4)`, `M9_03 = 1 (2)`, `M9_04 = 1 (2)`, `M9_05 = 1 (1)`, `M9_06 = 1 (1)`, `M9_07 = 1 (2)`, `M9_08 = 1 (2)`, `M9_09 = 1 (2)`.

### 3.2 Exact `5`-Arm Matrix (`S3-C0..S3-C4`, Strictly Single-Factor Purity, `c^0` Gain & `L <-> R` Swap Invariant)

1. **`S3-C0` (Frozen `D15` Parity Baseline):** Calls frozen `g02_s2_clusterer.assign_tracks_g02s2` verbatim (`0.0` exact parity vs Phase 0c & `G06-S0`).
2. **`S3-C1` (Unit-Weighted Pooled Empirical-Bayes Diagonal Variance & Uncapped Step 3 BIC Geometry Fix):**
   - **Unit Feature Scaling (Eliminates `14.44x` `ILD^2` & `b_mono` Distortion):** Drops `DEFAULT_WEIGHTS_D13` (`w_ild = 1.90`, `w_timbre = 0.50`) and `b_mono` entirely, fitting directly on **unit-weighted native `raw_s`** (`w_d = 1.0` for all `D = 15` dims).
   - **Native Spread Activity Gate & True Active-Variance `d_eff`:** Computes weighted empirical spread `sd_d` directly on native un-standardized `raw_s[:, d]` (`mask > 0.1`, mirroring `g02_s2_clusterer.py:L1206-L1210` without `w_d^2 / w_ref^2`), sets activity weight `g_d = clip(sd_d / 0.05, 0.0, 1.0)`, applies effective feature mask `M_eff[:, d] = M_m[:, d] * (g_d * g_d)` (cleanly dropping near-zero-variance `ILD` on `tight_pan`!), and defines **`d_eff = max(1.0, sum_d (g_d * g_d))`**.
   - **Pooled Across-Cluster Diagonal Empirical-Bayes Variance (Zero Tight-Pan Variance-Inversion & Zero Unpenalized Per-Cluster BIC DOF!):** In the M-step of GMM fitting for trial `k`, compute the single pooled within-cluster weighted residual variance vector `s_pool_d^2` across all `k` clusters and shrink against `sigma_0^2 = 0.45^2 = 0.2025` with **hard floor `sigma_0^2` (NEVER below `sigma_0^2`!)**:
     - `sigma_d^2 = max(sigma_0^2, (1 - 0.35) * s_pool_d^2 + 0.35 * sigma_0^2)`.
     - Evaluate diagonal Gaussian log-likelihood `-0.5 * sum_d M_eff[i, d] * ((x[i, d] - mu[c, d])^2 / sigma_d^2 + log(2 * pi * sigma_d^2))`. Because `sigma_d^2` is pooled across clusters (`0` extra per-cluster `k`-dependent parameters), BIC uses exact `(k_act * (d_eff + 1.0) - 1.0) * log_m`, eliminating both tight-pan `1/0.09` noise amplification and unpenalized variance-DOF over-splitting on `M3_05 / M9_05 / M9_06`!
   - **Smooth Uncapped Mass, `max_k = 8`, & Neutral-Abstain RMS Mahalanobis Distance:** `C_m[mi] = c_sum / (1.0 + 0.15 * max(0.0, c_sum - 2.5))` (retaining frozen `cm_rescale_cap = 2.0` for sparse mixes), `max_k = 8`. Replace `_joint_l2` with `_joint_mahalanobis_rms(u, v) = sqrt((1 / |jv|) * sum_{d in jv} ((mu_u[d] - mu_v[d])^2 / sigma_d^2))` over jointly covered active dims `jv = (cov_u >= 0.15) & (cov_v >= 0.15) & (g_d > 0.1)`, returning **`None` (abstain, NEVER `0.0`!)** when `|jv| == 0`, with matching unitless RMS merge thresholds `tau_sep_rms = 0.85` (Steps 4–5) and `singleton_z_rms = 2.40`.
3. **`S3-C2` (True Residual Bloch-6 Stereo Unmixing + Soft Wiener Dominance for `iso == 0`):**
   - Fixes `g02_s2_clusterer.py:L203-L207, L243` (`32.5%` overall / `47.5%` `4trk` / `54.6%` `tight_pan` / `100%` `M8_09` upper `iso == 0` blindness) via a two-pass residual stereo unmixer (keeping exact frozen `D15` clustering solver & weights unchanged!):
     - **Pass 1 (Uncollided Source Templates):** For each event `j` possessing `>= 1` uncollided harmonic band (`ex_row[b] == True`) across its frames, pool its uncollided `V6_tot` to obtain unit polarization `pol6_hat_j` (`(6,)`, normalized so `pol6[0] + pol6[1] == 1.0`) and its uncollided per-harmonic power profile `P_uncoll_j(h)` (`h in 1..9`). Interpolate `P_hat_j(t, b)` onto `j`'s collided harmonic bands via log-linear interpolation of `j`'s nearest flanking uncollided harmonics (non-increasing cap above max uncollided harmonic, `max(P, fl2)` floor, scaled per frame by `j`'s instantaneous uncollided-band ratio `P_tot[t, b_u] / mean_t(P_tot[:, b_u])` — strictly `c^0` gain-invariant!).
     - **Pass 2 (Residual Bloch-6 Unmixing & Soft Wiener Pooling — Never Drops `iso == 0` Frames!):** On any uncollided band `b` (`ex_row[b] == True`), keep raw `V6_tot[t, :, b]` at weight `1.0`. On any collided band `b` (`ex_row[b] == False`, including `100%` of `M8_09` upper voice `k + 12` where lower voice `k` has uncollided odd harmonics `h = 1, 3, 5, 7, 9` providing exact `pol6_hat_lo`!), subtract every co-active uncollided masker's predicted stereo Bloch-6 contribution and project back onto the Stokes cone:
       - `v6_unmix(i, t, b) = project_v6_stokes_cone(V6_tot[t, :, b] - sum_{j != i, has_uncoll(j)} min(0.95 * P_tot[t, b], P_hat_j(t, b)) * pol6_hat_j)`
       - `w_wiener(i, t, b) = clip((v6_unmix[0] + v6_unmix[1]) / (P_tot[t, b] + fl2), 0.05, 1.0)`.
     - Pool `v6_unmix` weighted by `w_wiener` across all event frames (retaining `iso == 0` frames!). Strictly `c^0` gain-invariant and `L <-> R` swap-invariant!
4. **`S3-C3` (Standalone Single-Factor Non-Pan Physical/CASA Cues + GLRT-Guarded `P2/P6` Linked-Stack Gate):**
   - **Strict Single-Factor Separation:** Standalone `S3-C3` computes its `4` new cues strictly on frozen `D15`'s existing band pool (`b_use` = `b_ex` if `>= 2` else `b_all`, ZERO `S3-C2` residual unmixing / Wiener weighting!), appending dims `15..18` with frozen-`D15`-compatible weights `[0.60, 0.60, 0.50, 0.60]` inside `D15`'s solver (`S3-C4` combines `S3-C2` unmixing + `S3-C1` geometry + `S3-C3` cues!).
   - **Exact Formulas (`4` Strictly `c^0` & `L <-> R` Invariant Cues):**
     1. **`ipd_mag_i` (dim `15`):** Normalized unsigned Stokes quadrature `2.0 * |Im(C_LR_pool)| / (I_pool + fl2)` in `[0, 1]` (`mask = 1.0` if `I_pool > 0` else `0.0`; invariant under `L <-> R` swap `Im(C_LR) -> -Im(C_LR)`!).
     2. **`ic_mag_i` (dim `16`):** Interaural coherence magnitude `|C_LR_pool| / sqrt(C_LL_pool * C_RR_pool + fl2^2)` in `[0, 1]` (`mask = 1.0` if `I_pool > 0` else `0.0`).
     3. **`plv_mod_i` (dim `17`):** On events with `dur >= 0.160 s` (`>= 8` `20 ms` `fe` frames, Nyquist `25 Hz`) and `>= 2` exclusive bands `b_ex` (or `>= 2` Wiener bands in `S3-C4`): extract `y_b(t) = log(P_tot[frames, b] + fl2)`, subtract per-band linear OLS trend (isolating `2-18 Hz` AM/FM modulation without slow decay bias), retain bands with `std >= 1e-4`, and compute `plv_mod_i = 0.5 * (1.0 + mean_{b1 < b2} corr(y_{b1}, y_{b2}))` in `[0, 1]`. If `dur < 0.160 s` or `< 2` valid nonzero-variance bands, set `plv_mod_i = 0.0, mask = 0.0` (never `NaN`!).
     4. **`micro_atk_i` (dim `18`):** On `20 ms` `fe` clock (`P_fast`, `P_tot`), for events with `dur >= 0.060 s` (`>= 3` frames) and `not onset_masked`: let `P_on = mean(sum_{b in b_use} P_fast[f_on : f_on + 2, b])` (`0..40 ms`) and `P_sus = mean(sum_{b in b_use} P_tot[f_on + 2 : f_off, b])` (`>= 40 ms`), setting `micro_atk_i = clip(log((P_on + fl2) / (P_sus + fl2)), -3.0, 3.0) / 3.0` in `[-1, 1]`. If `dur < 0.060 s` or `onset_masked`, set `micro_atk_i = 0.0, mask = 0.0`.
   - **Exact GLRT-Guarded `P2/P6` Linked-Stack Gate (Step 6):** Retains frozen `g02_s2_clusterer.py:L1377` `|dILD| <= 0.25` pre-check + co-onset `f_co_sym >= 0.70` + micro-synchrony `median |dt_on| <= 20 ms`, and computes RMS standardized distance over jointly covered (`cov >= 0.15`) non-pan dims `NP = {lat, atk_sharp, odd_even, h_slope, ipd_mag, ic_mag, plv_mod, micro_atk}`:
     - `d_nonpan_glrt = sqrt((1 / |J_np|) * sum_{d in J_np} ((mu_u[d] - mu_v[d]) / sigma_ref_d)^2)` (with `sigma_ref_d = 0.45` in `S3-C3` and pooled `sigma_d` in `S3-C4`).
     - If `|J_np| == 0`, **abstain (do NOT merge!)**; merge ONLY when `d_nonpan_glrt <= tau_glrt = 1.65` (preserving `M3_05 / M9_05 / M9_06 == 1` while keeping distinct-timbre/modulation pairs separate!).
5. **`S3-C4` (Exact Pre-Registered Union `S3-C1 + S3-C2 + S3-C3`):** Runs `S3-C2` residual Bloch-6 unmixing + `S3-C3`'s `4` cues (computed on `S3-C2`'s unmixed bands) + `S3-C1`'s unit-weighted pooled EB diagonal variance GMM/BIC (`D = 19`) + GLRT-guarded Step 6 with zero additional tuned constants.

### 3.3 Exact Track `S3a-Clust` Promotion Gate (`7` Clauses, Strictly Non-Cross-Gating)

An arm `c in {"S3-C1", "S3-C2", "S3-C3", "S3-C4"}` achieves **`all_pass == True`** iff ALL `7` clauses hold:
1. `max_event_metric_delta == 0.0` vs frozen `B3` across all `60` `TB` mixes and `11` `G06_TA` controls;
2. Primary `4c_b3` `all_60` `ARI_snd` lift `>= +0.0500` vs `S3-C0` (`0.391550`), paired one-sided `p1_t < 0.05` (with `p1_holm_m4`, `deg_ari_excl`, and `k1_collapse_count` reported alongside);
3. Primary `4c_b3` `all_60` `TrackF1_snd` lift `> 0.0000` vs `S3-C0` (`0.236200`);
4. `g06_18` `4c_b3` `ARI_snd > S3-C0 (0.308144)` AND `exact_k >= S3-C0` on BOTH `all_60` (`>= 22`) and `g06_18` (`>= 6`);
5. Protected `k_gt = 1` counterexamples: **`M3_05 == 1`**, **`M9_05 == 1`**, AND **`M9_06 == 1`** on BOTH `4c_b3` and `4a_gt`;
6. `oracle_k_collapses == 0` across all `60` mixes under diagnostic `forced_k = K_gt` in `4a_gt`;
7. `R0_01 == R0_02` `r0_ari == 1.0`, `L <-> R` swap `lr_ari == 1.0`, `nonfinite_count == 0` (explicit per-ID `k_hat` table on `M3_05`, `M8_09`, `M9_01..09`).

---

## 4. Track `S3a-SC` — Bounded `G01_SC` Open-Loop Frontier (`S3-G1..S3-G3`, Scored Strictly Separately)

Built strictly on frozen **`S2-RC2`** (`0.498257` `all_60`, `0.481376` `g06_18`, `G01_SC = 6/18`: `{A1_05, A21a_03, A5_16, A5_17, A6a_11, A6a_12}`), with frozen `S2-OL0` (`0.458665`) and `S2-RC2` (`0.498257`) verified as exact `0.0` parity baselines (zero edits to frozen `g06_s2_rc_gates.py`!). Throughout `§4`, **`ki = k - 12`** (`MIDI_LO_97 = 12`, `N_KEYS_97 = 97`, `N_HARM_MAX = 9` in `ex_s3` per `g06_s1r_frontend.py:L27-L32` & `g06_s2_rc_gates.py:L666`).

### 4.1 Exact Single-Factor Arm Formulas (`3` Arms Only — Zero Per-Item Tuning, Evaluated Strictly on `S2-RC2` Survivors)

1. **`S3-G1` (Mid-High Harmonic Faint-Overtone Veto — `h = 7..9`, `off in {34, 36, 38}`):**
   - Extends `S2-RC2`'s unconditional faint-overtone veto `P_tot[ki, 0] < 0.10 * srm._p_env4(P_tot, valid, lo_ki)` (`g06_s2_rc_gates.py:L753-L759`) from `HIGH_HARM` (`h = 10..16`, `off >= 40`) to `h = 7..9` (`off in {34, 36, 38}`), leaving `h = 2..6` untouched and adding **zero** new numeric thresholds (`c^0` & `L <-> R` symmetric).
   - **Mandatory Diagnostic (Entry 097 `§6`):** Log per-offset (`34 / 36 / 38`) `tp_delta`, `fp_delta`, `tp_loss = max(0, -tp_delta)`, and `fp_red = max(0, -fp_delta)` separately on `all_60`, `mid_72_83`, and `high_84_108`.
2. **`S3-G2` (Phase-Decorrelation-Invariant Matched-Aperture ILD + Valid Odd-Even Octave Veto — `off == 12`):**
   - On `off == 12` (`h = 2`), decouples amplitude-only `d_ild_matched` (`= d_ild_raw` when `r_lo == r_k`, else via frozen `g06_s2_rc_gates.ProbeMatchedExtractor`, NEVER `ds_matched`!) from phase-sensitive `S2/S3` Stokes distance: veto `k` iff **`roe_valid is True`** (i.e. `fe.compute_r_oe_from_powers(...)` returns `rv is not None` — abstaining whenever uncomputable, never mapping `None -> 0.0`!) AND `rv <= 0.0` AND `d_ild_matched < 0.14` (reusing exact `0.14`, strictly `c^0` & `L <-> R` symmetric). Verify `0` regression on clean `A1_04` (note `A5_17` is one of `S2-RC2`'s `6/18` remaining `G01_SC` FPs, not a protected TP).
3. **`S3-G3` (Spatially Consistent Multi-Fundamental Additive-Overtone Accounting — `h = 2..6`):**
   - Activates **strictly** on `S2-RC2` survivors `k` when **`>= 2` distinct fundamentals** `lo_k in sel_s0` BOTH (a) have harmonic offset `off = k - lo_k in {12, 19, 24, 28, 31}` (ratios `h_0 in {2, 3, 4, 5, 6}`) AND (b) pass **spatial consistency** with `k` (`d_ild_raw(lo_k, k) < 0.14 or ds_raw(lo_k, k) < 0.22`, protecting spatially separated `wide_pan` real chords while cleanly covering `A6a_12 k = 71` where `lo_k = 52` has `d_ild_raw = 0.0153` and `lo_k = 59` has `d_ild_raw = 0.0913`!).
   - **Exact Domain-Safe Flanking-Partial Log-Interpolation (`ki = k - 12`, `lo_ki = lo_k - 12`, Strictly `c^0` & `L <-> R` Symmetric):**
     - Define `P_safe(idx, hi_0) = max(float(P_tot[idx, hi_0]), 0.0) + eps_p` (`eps_p = 1e-12 * p_ref`, preventing `log(0)` / `NaN` identically!).
     - For each qualifying `lo_k` (ratio `h_0`), collect `lo_k`'s valid uncollided harmonics `U(lo_k) = {h_u in 1..9 : valid[lo_ki, h_u - 1] and h_u * f0(lo_k) not within +-0.5 st of any h_m * f0(k) (h_m in {1, 3, 5}) or any harmonic h' in 1..6 of another lo_k' in sel_s0}`.
     - To predict `lo_k`'s power at `k`'s partial `h_m in {1, 3, 5}` (`h_c = h_0 * h_m`):
       - If flanking `h_a < h_c < h_b` exist in `U(lo_k)` (closest `h_a, h_b`), set `log_p = log(P_safe(lo_ki, h_a - 1)) + ((log(h_c) - log(h_a)) / (log(h_b) - log(h_a))) * (log(P_safe(lo_ki, h_b - 1)) - log(P_safe(lo_ki, h_a - 1)))`, `P_hat = exp(log_p)`;
       - Else if `>= 2` lower `h_a < h_b <= h_c` exist in `U(lo_k)` (two largest), set slope `s = min(0.0, (log(P_safe(lo_ki, h_b - 1)) - log(P_safe(lo_ki, h_a - 1))) / (log(h_b) - log(h_a)))` and `P_hat = exp(log(P_safe(lo_ki, h_b - 1)) + s * (log(h_c) - log(h_b)))`;
       - Else if exactly `1` `h_u in U(lo_k)` with `h_u <= h_c` exists, set `P_hat = P_safe(lo_ki, h_u - 1) * (h_u / h_c)^2`;
       - Else (`0` eligible uncollided harmonics), **abstain** for `lo_k` (if `< 2` fundamentals contribute, do not fire `S3-G3` veto!).
     - Across valid `h_m in {1, 3, 5}` of `k` where `>= 2` fundamentals contributed, sum `P_pred_sum(h_m) = sum_{lo_k} P_hat(lo_k -> h_0 * h_m)`, compute `r_multi = mean_{h_m} ln(P_safe(ki, h_m - 1) / (P_pred_sum(h_m) + eps_p))`, and veto `k` iff `r_multi <= 0.65`.
   - **Mandatory Diagnostic (Entry 097 `§6`):** Log `mid_36_71` chord-tone `tp_delta`, `fp_delta`, `tp_loss = max(0, -tp_delta)`, and `fp_red = max(0, -fp_delta)` separately for `S3-G3`.

### 4.2 Non-Promoted Counterfactuals & Exact Track `S3a-SC` Promotion Gate (`7` Clauses)

- **Non-promoted counterfactuals (`0` extra arms):** Logical-`OR` veto combinations `rc2_or_g1_g2_g3` and `rc2_or_rc3_or_g1_g2_g3` (testing joint `<= 1/18` [`A1_05` floor] reach while holding `all_60 >= 0.4950`, since each single arm targets a distinct mechanism), full `g01_sc_escape_trace`, and `E91-G7` `bypass_off` parity.
- **Exact `7`-Clause Promotion Gate (`all_pass == True`, unrounded `float64` against live `run_s3a` parity baselines, Holm `m = 3`):** (1) `all_60 macro_f1 >= S2-OL0 + 0.0250` AND `>= S2-RC2 - 0.0030`; (2) `p1_t < 0.05` vs `S2-OL0` (with `p1_holm_m3` reported); (3) `g06_18 macro_f1 > S2-OL0`; (4) `G01_SC <= 1/18` (single-arm promotion parity; joint reach evaluated by the `OR` counterfactuals); (5) `oct_ctrl_3_frames == 0`; (6) `max(M8_06, M9_12) <= 6` & `M9_10 <= 6`; (7) `digital_silence_rest_fp == 0`, `r0_scale_invariance <= 1e-12`, `lr_swap_n_set_diffs == 0`, `nonfinite_count == 0`.

---

## 5. Planned Runner Architecture, `--selftest` (`ST-1..ST-8`), Custody Invariants & Complete Output Leaf Schema (`g06_s3a_results_v1.0`)

**Zero runner code is written before Entry 098.** Upon Entry 098 ratification, three pure-import modules (`AST top_expr == []`, `cr = 0`, `tlf = True`, `at = 0`, `allow_pickle = False`, `allow_nan = False`, `0` edits to any frozen module) will be authored under `studies/G06_S3_attribution_clustering/`:
1. **`g06_s3a_det_arms.py`:** `S3aDetConfig` (frozen dataclass), `TRACK_DET_CAUSALITY_BY_ARM` (cross-checked programmatically per `E94-G3`), `S3aProxyG06S3a`, `S3a-R1..R4` pure helpers, and `run_g06s3a_track` (`S3a-0` verbatim `g04_s3.run_g04s3_track`, `S3a-R1..R4` compiled once via `_replace_once` with fresh `s3a_cache = {}` per `(item, arm)` and `proxy_cache = None` default).
2. **`g06_s3a_clust_sc.py`:** `S3a-Clust` (`S3-C0..C4`, `4a_gt` & `4c_b3` extractors + residual Bloch-6 unmixer + pooled-EB GMM/BIC/GLRT solvers) and `S3a-SC` (`solve_s3a_sc_all` wrapping frozen `g06_s2_rc_gates.solve_s2_rc_all` for `S2-OL0`, `S2-RC2`, `S3-G1..G3`, per-offset `34/36/38` & `mid_36_71` diagnostics, and logical-`OR` counterfactuals).
3. **`eval_g06_s3a.py`:** CPU-only `14`-worker orchestrator (`python.exe -u -I -B`, `CUDA_VISIBLE_DEVICES=""`, `6` BLAS/OMP `"1"`, `PYTHONOPTIMIZE` stripped, `PYTHONDONTWRITEBYTECODE=1`). Shares one `MultiResParsevalBankS3` `fe` + `fe10` + `S3SCMMatchedBank` pass per item across all `227` scheduled `dev` items (`skip_counts == {'empty_wav': 0, 'wav_too_short': 0, 'zero_energy': 0}`), enforces `21`-event + `os.stat/lstat` audit guard (`hk_m` `allow_public_receipts=True, branch_prefix=...` in main; `hk_w` `allow_public_receipts=False` in workers; allowlisted worker payloads carrying zero raw `eid`/descriptor/GT `notes`), inherits `>= 90` pairwise-disjoint `EXPECTED_SHAS` (`hardcoded_anchors + self_and_modules + manifests + seals`, excluding mutable `DIRECTOR_LOG.md`, `RESEARCH_SNAPSHOT.md`, `REPOS.json` and `.gitignore`d `.npz`), executes `out_res.mkdir` strictly **AFTER** verifying workspace-root `coordination/board.json` `cpu` slot is free, writes strictly `studies/G06_S3_attribution_clustering/run_s3a/g06_s3a_results.json` (`g06_s3a_results_v1.0`) and `studies/G06_S3_attribution_clustering/run_s3a/g06_s3a_predictions.json` (`g06_s3a_predictions_v1.0`, sanitized `pub_key`s only, `_check_json_hygiene` + `_write_json_lf_strict`; if `> 10,485,760 B`, `.gitignore`d strictly via the single exact path `studies/G06_S3_attribution_clustering/run_s3a/g06_s3a_predictions.json` — never a wildcard — retained SHA-pinned on disk & queued for Tier 1–3 Drive sync), and in `finally:` terminates alive workers, unlinks `progress.json`, `progress.json.tmp`, and any `*.tmp` in `run_s3a/` & `coordination/`, and restores `board.json` byte-for-byte (`active == {}`).

**Mandatory `--selftest` Suite (`ST-1..ST-8`, `0` Real Audio, `0` `board.json` / `run_s3a/` Writes, `0` `__pycache__`):**
- `ST-1`: Exact `c^0` (`0.5x/2.0x`) gain & `L <-> R` swap invariance across `S3a-R1..R4` (incl. isotropic degenerate `C_dom` tie!), `S3-C1..C4` (`ARI == 1.0`), and `S3-G1..G3` (`max_diff <= 1e-12`).
- `ST-2`: Rank-1 single-source zero-leak (`P_perp == 0`) & `diag(1, 1)` `2`-masker abstain (`P_perp == 0`) for `S3a-R1`; guaranteed PSD `det(C_pre) >= 0` & decay-tail zero-leak (`Delta_+ C == 0` for `gamma <= 0.85`) + `V6_tot` vs `v6_p` unit-scale parity for `S3a-R2`; decay-tail zero-leak (`gain_db < 0`) & `t < 10` safety for `S3a-R4`.
- `ST-3`: Synthetic positive-control discrimination for `S3a-R1..R4` (incl. `S3a-R4` `240 ms` swell trigger vs `6 Hz` AM rejection, additive `swell_only=True` preserving existing `active` notes, and Step 7b `rep_eligible` pass-through + `R1_v2` veto retention).
- `ST-4` *(Carried Entry 093b mandate)*: Real `2`-worker Windows `spawn` multi-phase IPC straggler + sentinel-shutdown + worker audit-hook (`allow_public_receipts=False`) verification.
- `ST-5`: `S3a-Clust` unit tests: empty-overlap `_joint_mahalanobis_rms -> None`, `tight_pan` (`std_ild == 0`) drops `ILD` in `d_eff` without shrinking `sigma_d^2 < 0.2025`, `S3-C2` residual Bloch-6 unmixing recovers distinct `M8_09`-style `2`-voice `k_hat = 2`, `S3-C3` standalone uses zero Wiener weights, co-onset identical-timbre stack stays `k_hat = 1`, `forced_k = K_gt` has `0` collapses.
- `ST-6`: `S3a-SC` unit tests: `S3-G1` `off in {34, 36, 38}`; `S3-G2` `off == 12` `roe_valid` abstain on `None` & veto on `d_ild_matched < 0.14 & rv <= 0` even at `ds_matched = 0.89`; `S3-G3` `P == 0` domain safety (`0` `NaN`/`Inf`), spatial consistency guard sparing hard-Right `B4` over hard-Left `E3 + B3` while vetoing co-spatial `A6a_12` `E3 + B3 -> B4`.
- `ST-7`: Programmatic `E94-G3` `causality_crosscheck`, Holm-Bonferroni & paired `t`-test exactness, and `n_principle8_arms == 0` / zero-`S3c` checks.
- `ST-8`: Dual-hook (`hk_m` & `hk_w`) audit verification, `11` negative `_check_seal_receipt` cases, `--out-dir` restriction to `studies/G06_S3_attribution_clustering/`, `out_res.mkdir` strictly after `board.json` free check via `main_src` slice, allowlisted worker payload check, `>= 90` disjoint `EXPECTED_SHAS`, `AST top_expr == []`, `0` forbidden tokens/at-signs, and `5`-tree `__pycache__ == []`.

**Complete Pinned Output Leaf Schema (`run_s3a/g06_s3a_results.json`, `schema = "g06_s3a_results_v1.0"`):**
- **Provenance & Custody (top level):** `schema`, `utc_timestamp`, `wall_s`, `wall_s_det`, `wall_s_clust`, `wall_s_sc`, `workers`, `n_items_scheduled` (`227`), `n_items_completed` (`227`), `skip_counts.{empty_wav, wav_too_short, zero_energy}`, `main_blocked`, `worker_blocked`, `blind_v6_queries_opened`, `retired_blind_queries`, `n_principle8_arms` (`0`), `sole_official_champion` (`"arm5_g04_s3b_b2_b1_d15"`), `n_shas_verified` (`>= 90`), `n_shas_breakdown.{hardcoded_anchors, self_and_modules, manifests, seals}`, `sha_pre_eq_post`, `shas_verified`, `nonfinite_count`, `c_free_gb_pre`, `c_free_gb_post`, `causality_crosscheck.{exact, expected, observed}`.
- **Parity (`4` exact blocks):** `parity_checks.{s3a_0_vs_s2_0, s3_c0_vs_p0c_s0, s2_ol0_vs_s2, s2_rc2_vs_s2}.exact`.
- **Track `S3a-Det` (arm keys `"S3a-0"`, `"S3a-R1"`, `"S3a-R2"`, `"S3a-R3"`, `"S3a-R4"`):**
  - `track_det_tb[arm].{all_60, prior_42, g06_18, by_suite.*, g06_18_slices.*, by_register.*, by_duration.{le_100, d100_250, d250_600, gt_600}}.{m50_snd, m100_snd, m250_snd, off50_snd, fr100_snd, total_tp50, total_pred, total_gt}`;
  - `track_det_paired_vs_s3a_0[arm].{all_60, g06_18}` containing `{m50_snd: {mean_diff, p1_t, p1_holm_m4}, mean_diff_m50_snd, delta_m50_snd, p1_t, p1_holm_m4, total_tp50_delta}` (where `mean_diff_m50_snd == delta_m50_snd == m50_snd.mean_diff`);
  - `track_det_controls[arm].{digital_silence_ev, rest_dedicated_fp, rest_mixed_dedup_fp, sweep_rest_fp, m7_06_tp, oct_ctrl_3_fp_ev, r0_06_max_clack_ev, r0_06_max_trem_ev, bloom_max, bloom_m9_10, r0_scale_max_diff, lr_swap_max_diff, nonpos_dur, same_pitch_overlaps, short_lt_40ms}`;
  - `promotion_gate_det[arm].{all_pass, safety_pass, safety_invariance_all_pass, clauses}` (`safety_pass == safety_invariance_all_pass == AND(clauses 5..16)`).
- **Track `S3a-Clust` (arm keys `"S3-C0"`, `"S3-C1"`, `"S3-C2"`, `"S3-C3"`, `"S3-C4"`):**
  - `track_clust_4c_b3[arm].{all_60, prior_42, g06_18, g06_18_slices.*}.{ari_snd, deg_ari_excl, track_f1_snd, exact_k, exact_k_n, k1_collapse_count, n_k1_collapses}` (`exact_k == exact_k_n` int count, `k1_collapse_count == n_k1_collapses` int count) plus `track_clust_4c_b3[arm].per_mix[pub_key]` keyed strictly by the `60` sanitized `pub_key`s;
  - `track_clust_4a_gt[arm]` containing `{all_60, prior_42, g06_18, g06_18_slices.*}.{ari_snd, deg_ari_excl, track_f1_snd, exact_k, exact_k_n}` AND top-level `oracle_k_collapses` (int `0..60`);
  - `track_clust_paired_vs_c0[arm].{all_60, g06_18}.{mean_diff_ari_snd, p1_t, p1_holm_m4, mean_diff_track_f1_snd}`;
  - `track_clust_ta_controls[arm].{M3_05, M8_09, M9_01..M9_09}.{k_hat, k_hat_4c, k_hat_4c_b3, k_hat_4a, k_hat_4a_gt, k_gt}` (where `k_hat == k_hat_4c == k_hat_4c_b3` and `k_hat_4a == k_hat_4a_gt`);
  - `track_clust_invariance[arm].{max_event_metric_delta, r0_ari, lr_ari}`;
  - `promotion_gate_clust[arm].{all_pass, clauses}`.
- **Track `S3a-SC` (arm keys `"S2-OL0"`, `"S2-RC2"`, `"S3-G1"`, `"S3-G2"`, `"S3-G3"`):**
  - `track_sc_tb[arm].{all_60, prior_42, g06_18}.{macro_f1, macro_f1_6dp, micro_f1, micro_p, micro_r, tp, fp, fn}` AND `track_sc_tb[arm].register.{sub_low, mid_36_71, mid_72_83, high_84_108}.{macro_f1, f1, p, r, tp, fp, fn}`;
  - `track_sc_controls[arm]` containing `{g01_sync_ctrl: {fp_cnt_18, bad_prefixes}, g01_sc_fp_cnt_18, oct_ctrl_3_frames, max_m806_m912, m9_10_p12_19_24, digital_silence_rest_fp, r0_scale_invariance, lr_swap_n_set_diffs}` (`g01_sc_fp_cnt_18 == g01_sync_ctrl.fp_cnt_18`);
  - `track_sc_paired_vs_rc2[arm].{all_60, g06_18}.{mean_diff_macro_f1, p1_t, p1_holm_m3}` and `track_sc_paired_vs_ol0[arm].{all_60, g06_18}.{mean_diff_macro_f1, p1_t, p1_holm_m3}`;
  - `track_sc_diagnostics`:
    - `s3_g1_by_offset.{34, 36, 38}.{all_60, mid_72_83, high_84_108}.{tp_delta, fp_delta, tp_loss, fp_red}`;
    - `s3_g3_mid36_71.{tp_delta, fp_delta, tp_loss, fp_red}` (`tp_loss = max(0, -tp_delta)`, `fp_red = max(0, -fp_delta)`);
    - `sc_combo_counterfactuals.{rc2_or_g1_g2_g3, rc2_or_rc3_or_g1_g2_g3}.{all_60_macro_f1, all_60_macro_f1_6dp, g01_sc_fp_cnt_18, g01_sc_n, bad_prefixes}` (`g01_sc_n == g01_sc_fp_cnt_18`);
    - `g01_sc_escape_trace`, `e91_g7_sub_a0_diag`;
  - `promotion_gate_sc[arm].{all_pass, clauses}`.

---

## 6. Representation Survey, Exhaustive Counterexamples (`12`) & Stopping Rule (`S3a -> S3b`, Zero `S3c`)

### 6.1 Representation Survey (`AB-Lab/SOUND_REPRESENTATIONS.md` — `8` Families / `32` Views)

All `S3a-R1..R4`, `S3-C1..C4`, and `S3-G1..G3` views are strictly **internal re-orientations and residual decompositions** of the existing stereo audio (zero external sensors, zero forward VST renders, `n_principle8_arms = 0`):

| Family (`V1-V32`) | `S3a` Active Role | Excluded / Evaluator-Only | Information Cost & Preservation |
|---|---|---|---|
| **1. Time (`V1-V4`)** | `V1` sample/`20 ms`/`10 ms` clocks; `V2` onset-cluster synchrony (`S3-C3`); `V4` duration/`log_coon` (`S3a-Clust`) | `V3` beat grid excluded (rubato bias) | Reversible clock; strictly causal `0 ms` lookahead on `S3a-Det` |
| **2. Frequency (`V5-V8`)** | `V5/V7` `MultiResParsevalBankS3` `600/350/140/46 ms` comb + uncollided partials (`S3a-R3`, `S3-G1/G3`) | `V8` cepstrum excluded; `PACSWBank n_cyc=10` retired | Unaltered `S3` bank preserved alongside every derived view |
| **3. Phase (`V9-V12`)** | `V12` `2|Im(C_LR)|/I` (`S3-C3`) & phase-decorrelation decoupling (`S3-G2` amplitude-only `d_ild_matched`) | Raw single-frame phase excluded (`V10/V11` deferred) | Preserves `L <-> R` swap invariance cleanly via `|Im(C_LR)|` |
| **4. Space (`V13-V16`)** | `V15/V16` collinear-guarded SCM null-space (`S3a-R1`), convex-mean `Delta_+ C` (`S3a-R2`), pooled-EB cov (`S3-C1`), `|gamma_LR|` (`S3-C3`) | Raw un-unmixed `b_all` fallback retired (`S3-C2`) | Exact `2x2` Hermitian algebra; zero rank-1 or `C^2`-saturation leak |
| **5. Shape (`V17-V20`)** | `V17` exact `c^0` invariance everywhere; `V18` `120 ms` swell `d/dt log P > 0` (`S3a-R4`) & `0..40 ms` micro-attack (`S3-C3`); `V19` `2-18 Hz` `PLV_mod` (`S3-C3`) | `S2-T4` `H1` backtracking & `S2-T6` re-run excluded from `S3a-Det` | Decaying tails strictly yield `<= 0` in `S3a-R2` & `S3a-R4` |
| **6. Context (`V21-V24`)** | `V23/V24` `S3a-Clust` co-onset GLRT graph & non-causal clip clustering (`S3-C1..C4`, tagged) | Zero cross-clip context | Clip-local only; zero detection leakage |
| **7. Parts (`V25-V28`)** | `V25` causal `N_B`-band MVDR peeling (`S3a-R3`) & residual Bloch-6 unmixing (`S3-C2`); `V27` multi-fundamental comb (`S3-G3`); `V28` shared-control GLRT (`S3-C3`) | `V26` true solo stems evaluator-only | Exact residual `x = x_hat + r` before summary |
| **8. Evidence (`V29-V32`)** | `V30/V32` empty-overlap abstention (`S3-C1/C3`), `2`-masker `C^2` abstain (`S3a-R1`), `0`-neighbor & `roe_valid` abstain (`S3-G2/G3`), `4a_gt` vs `4c_b3` split | `V29/V31` forward VST renders / External `J` held | Zero `P8` arms (`n_principle8_arms = 0`) |

### 6.2 Exhaustive Counterexamples & Failure Modes (`12` Tracked Explicitly)

1. **`S3a-R1` phase-decorrelated single instruments & `C^2` `2`-masker rank saturation (`A5_16`, `M8_06`, `M9_10/12`, `diag(1, 1)`):** *Guard:* Collinearity guard `|u_i^H u_j|^2 >= 0.90` (abstain on `>= 2` non-collinear maskers), isotropic guard `(lam_1 - lam_2) > 1e-6 * Tr`, `rho_perp >= 0.12`, `snr_perp_db >= 8 dB`, and hard `oct_ctrl_3 == 0` / `bloom_max <= 6` gates.
2. **`S3a-R1` minimal leverage on `tight_pan` (`std_ild -> 0`):** *Mitigation:* `S3a-R2` and `S3a-R3` directly cover `tight_pan` (`58.84%`).
3. **`S3a-R2` pre-onset transient contamination or non-PSD median:** *Guard:* Convex PSD mean over `pre_slice = [t-4..t-2]` excludes `t - 1` (`20 ms`) and guarantees `det(C_pre) >= 0` identically (`ST-2`).
4. **`S3a-R2` chorus/tremolo AM troughs (`R0_06`):** *Guard:* `alpha_pre = 0.85`, `g_innov >= 0.35`, `r0_06_max_trem_ev <= 5`, and `rest_fp == 0`.
5. **`S3a-R3` bright overtone collision (`A1_04`, `M6_07/08`):** *Guard:* `r_uncoll >= 2.30`, `off == 12` `r_oe_nb > 0.65 | d_ild_nb >= 0.14`, and `oct_ctrl_3 == 0`.
6. **`S3a-R4` `4-8 Hz` tremolo rebounds (`R0_06`) & FM blooms (`M8_06`, `M9_10/12`):** *Guard:* `t >= 10` clamp + `P_tot[t, b] > 1.15 * max_{u in [t-10..t-5]} P_tot[u, b]` + active-fundamental `median_gain_db(ka) < 3.0` bloom veto + additive `swell_only=True` preserving existing `active` notes.
7. **`S3a-R4` slow-attack swell triggering `> 50 ms` late on `env_Sl_L` / `gt_600`:** *Mitigation:* Report `M50 / M100 / M250 / Fr100` & `by_duration.gt_600` lag cleanly without retired `S2-T4` backtracking.
8. **`S3-C1/C3` over-splitting single-source stacks (`M3_05`, `M9_05`, `M9_06`) or `tight_pan` variance inversion:** *Guard:* Pooled across-cluster diagonal EB variance floored `>= sigma_0^2 = 0.2025` (`0` extra per-cluster BIC DOF) + hard `M3_05 == M9_05 == M9_06 == 1` on BOTH `4c_b3` and `4a_gt`.
9. **`S3-C3` scalar `plv_mod_i` limit on two distinct vibrato rates (`M9_04`):** Scalar per-note `plv_mod_i` separates modulated vs unmodulated voices (logged explicitly on `M9_04` rather than over-claiming rate separation).
10. **`S3-G1` `off = 36` (`h = 8`) exact `3`-octave real-note pruning:** *Guard:* Mandatory per-offset (`34 / 36 / 38`) `tp_delta / fp_delta` logging on `all_60`, `mid_72_83`, and `high_84_108`.
11. **`S3-G3` `wide_pan` real power-fifth + octave chord tones (`mid_36_71`):** *Guard:* Spatial consistency filter (`d_ild_raw < 0.14 or ds_raw < 0.22`) + `P_safe = max(P, 0) + eps_p` + non-increasing upper slope cap + `0`-neighbor abstain + mandatory `s3_g3_mid36_71` diagnostic.
12. **`dev`-only non-generalization boundary (`D-E097-5`):** No unseen-instrument, full-song, or `blind_v6` claim follows from `S3a` `dev` outcomes.

### 6.3 Exact `S3a -> S3b` Advancement & Stopping Rule (Zero `S3c`)

- **Track `S3a-Det`:** Advance to single capped **`S3b`** ONLY if (a) `>= 1` arm clears `all_pass == True` (`>= +0.0250`), OR (b) `>= 1` arm clears `safety_pass == True` (`clauses 5–16`) AND reaches `all_60 M50_snd >= +0.0120` (`p1_t < 0.05`, `g06_18 > 0`, `total_tp50_delta > 0`) — in which case `S3b` tests strictly the pre-registered orthogonal union of winning `S3a-Det` front-end arm(s) + frozen `S2-T6` (`Hinge-Off mod`) post-loop offset stage (zero new invented heuristics). Otherwise **STOP `S3a-Det`** (retain frozen `B3`; do NOT run `S3b` on detection).
- **Track `S3a-Clust`:** Advance to `S3b` ONLY if `>= 1` arm clears `all_pass == True`, OR if `S3-C1..C3` show clear orthogonal partial lifts (`>= +0.0300` `ARI_snd` with `M3_05 = M9_05 = M9_06 = 1` & `0` `oracle_k_collapses`) warranting one bounded `S3b` integration check. Otherwise **STOP `S3a-Clust`** (retain frozen `D15`).
- **Track `S3a-SC`:** Single-shot open-loop frontier check; **no `S3b` tuning loop** on `G01_SC`.
- **`S3c` is strictly forbidden across all tracks.**

---

## 7. Custody, Isolation & Live-Verified Pinned Input SHAs (`23` Live-Disk + `1` `v1.0` Lineage = `24` Unique `64`-Hex Pins)

All frozen modules (`13/13` observers + `g02_s2_clusterer.py` + `G06-S0/S1/S1R/S2/S3-0`), `AB-Lab/`, `immutable_export/`, `benchmarks/G01..G06/*`, `4/4` `G06` & `4/4` `G05` blind seals (`0 / False / 0`), `15/15` private subdirs, and `3/3` banks remain strictly untouched (`5`-tree recursive `__pycache__ = []`, live `C:` free `>= 10.0 GB`):

- `DIRECTOR_LOG.md` (Entry 097): `5112878c0300e7ca3c2af7b609158a3042aecc25122b1b931654349567803ee2`
- `RESEARCH_SNAPSHOT.md` (Entry 097): `86ae7274e0b1b0c187b0cd93b793d9b9cb39c25403d9e2fff9e00b0591690611`
- `benchmarks/G06/G06_CONTRACT.md` (`v1.2`): `cd8b638b01876ddd578122c2fed7420403b7b27cfca2ac6aa470d1d51b06198d`
- `studies/G06_S3_attribution_clustering/G06_S3_PROTOCOL.md` (`v1.2`): `b8b8730ca2aa26c5caa916e55d55f3f4afd249a682c8784b2778148e88971bed`
- `studies/G06_S3_attribution_clustering/eval_g06_s3_0.py`: `d04a9789ba1bff8c74fe2a293314dadd676651f6a130b7ef8ad8069f8951e806`
- `studies/G06_S3_attribution_clustering/run_s3_0/g06_s3_0_results.json`: `c89264bbf1d1c5e02e2644fbf82ce6a8657015b6b759d2a5791d9475d796199d`
- `studies/G06_S3_attribution_clustering/G06_S3_0_REPORT.md` (`v1.0`): `a37a1984fa6d3e8c88707c1ccf320e911ba8bd447955d7dd58c72b2a00fe481b`
- `studies/G06_S2_dual_clock/run_s2/g06_s2_results.json`: `f7f652631765c3a4e47893dc323976c497231634bb0d7b22e5ffa8a44fcce15a`
- `studies/G06_S2_dual_clock/run_s2/g06_s2_predictions.json` (`.gitignore`d): `dddc3e09605f51b3cd6bda127dadb4d69586f3f3abe7cfb8114eeb6015169139`
- `studies/G06_S2_dual_clock/g06_s2_observer.py`: `eedd249e86584737c26f7055e1b06913ab78a4869eea9561fe4c55e2fb231b03`
- `studies/G06_S2_dual_clock/g06_s2_rc_gates.py`: `d6cda1e00bdc5f81a40e9f30bea9d09287ddcced2aa46bc5c6f4a8c441dc4640`
- `studies/G06_S1R_matched_res/g06_s1r_frontend.py`: `31047957d3ec4c2e4e89c29f9f3cc8ad1147a717ccc5efe1fbc9b76456693ddb`
- `studies/G06_S1R_matched_res/g06_s1r_solvers.py`: `d2b8155c15a53ccdf0a8bc44a0cb64bf2ef1194ecb7f247ce986a261c2b8bd9d`
- `studies/G04_S3_integration/g04_s3_observer.py` (`B3` sole champion): `18acc5dff05902c0078efe1f26f4da688c7478ae2b7024c557bde4119afd7683`
- `studies/G02_S2_track_clustering/g02_s2_clusterer.py` (`D15`): `cc7f49fa3fec2413f7a4f7d9441a27dfae39094cc8760acf9e7b87e4704a36e2`
- `benchmarks/G06/eval_g06_dev.py`: `8be2fdb2fb88bc45963354f77210e043cf269f01fb79834f7c3df81e2fe2b353`
- `benchmarks/G06/phase0c_baseline/g06_dev_baseline_results.json`: `8d283d99e4498f9c5f77bbcc29ea196e7ddb0dc26a61ac527060967157366cd3`
- `benchmarks/G06/phase0c_baseline/g06_dev_baseline_events.json`: `5cbcf89ef9190a3a38f0d4372b8fdb4982b40c35cf6852e0b8d6278ec0c98695`
- `benchmarks/G06/phase0c_baseline/g06_dev_oracle_scores.npz` (`.gitignore`d): `a17b77f3774d9d367fae37498da326b950f9364d98e17531db429bd09f3d1093`
- `benchmarks/G06/tier_a_g06_blind_seal_receipt.json` (`0 / False / 0`): `63acf27fdf97c07f73c56fc1e644aacb5d969656e51c7f9f1f4251484ad9f945`
- `benchmarks/G06/tier_b_g06_blind_seal_receipt.json` (`0 / False / 0`): `b2075a284f9dca97a9e6ea0b57cf40f56dc5102e87411da23db883a83e28b6a8`
- `../../coordination/board.json` (workspace root, `active = {}`): `a05f88a21c9b7a3139a215a16d213e6ceb234b707e1f44425fa9fb869455312f`
- `../../REPOS.json` (workspace root, Entry 097): `2f3e1b6554c0814ff6e48af7763f76588bed9abda66a233d5192ffd24d9f8a73`

---

<!-- E6_PHASE2_BOUNDARY -->

## 8. Phase 2 — Verbatim Pre-Registered `G06-S3a` Predictions (`17/17`, Subsets Strictly Separate)

*(Read strictly after Entry 098 Phase 1 seal. All `14` panel predictions below were authored independently during Round 1 audit and pasted verbatim; Director `D-G06S3a-P1..P3` are locked independently in Entry 098 Phase 1 strictly before opening this section or Round 1–2 audit messages. Per Entry 063, `G06_CONTRACT.md:L294`, `[E92-P2-NOTE1]`, and `E97-G4`, the `15` scientific predictions and `2` binary custody invariants are always graded and reported strictly separately.)*

### 8.1 Verbatim Specialist Scientific Predictions (`12/12` — Strictly Separate From Custody)

#### `acoustician` (`A-G06S3a-P1..P3`)
- **`A-G06S3a-P1` (Track `S3a-Det` — Single-Factor `AXIS_REPRESENTATION` Recovery Ceiling, Safety-Clean Lift, & `S3a-R4` Swell Lag on `gt_600`):**
  - *Hypothesis:* Across the four single-factor causal representation front-end arms (`S3a-R1`, `S3a-R2`, `S3a-R3`, `S3a-R4`) atop frozen `B3` (`S3a-0`), at least one arm will achieve a modest safety-clean `all_60` `M50_snd` lift (`>= +0.0050` with net positive `total_tp50_delta > 0`, `oct_ctrl_3_fp_ev == 0`, and `rest_dedicated_fp == 0`), yet no single representation front-end arm alone will clear the full `+0.0250` `16`-clause promotion gate (`det_all_pass == False` across all four arms) because `1,660` (`40.4%`) of `4,108` `AXIS_REPRESENTATION` misses lie outside the four-factor envelope and remain coupled to tracker admission/dynamics; additionally, on sustained notes (`by_duration.gt_600`, `n = 3,365` notes), `S3a-R4`'s causal `120 ms` swell trigger will lift `M250_snd` strictly more than `M50_snd` due to ramp-crossing onset lag without backward snapping.
  - *Exact evaluation quantities on `run_s3a/g06_s3a_results.json`:* Let `DET_ARMS = ("S3a-R1", "S3a-R2", "S3a-R3", "S3a-R4")`; `clean_arms = [a for a in DET_ARMS if track_det_controls[a].oct_ctrl_3_fp_ev == 0 and track_det_controls[a].rest_dedicated_fp == 0 and track_det_paired_vs_s3a_0[a].all_60.total_tp50_delta > 0]`; `max_clean_lift = max((track_det_paired_vs_s3a_0[a].all_60.mean_diff_m50_snd for a in clean_arms), default=-999.0)`; `n_pass = sum(1 for a in DET_ARMS if promotion_gate_det[a].all_pass is True)`; `r4_lag_gap = (track_det_tb["S3a-R4"].by_duration.gt_600.m250_snd - track_det_tb["S3a-0"].by_duration.gt_600.m250_snd) - (track_det_tb["S3a-R4"].by_duration.gt_600.m50_snd - track_det_tb["S3a-0"].by_duration.gt_600.m50_snd)`.
  - **`HIT`:** `n_pass == 0` AND `0.0050 <= max_clean_lift < 0.0250` AND `r4_lag_gap > 0.0000`.
  - **`PARTIAL`:** Not `HIT`, AND (`(n_pass == 0 and max_clean_lift > 0.0000)` OR `(n_pass >= 1 and r4_lag_gap > 0.0000)`).
  - **`FALSIFIED`:** `(n_pass == 0 and max_clean_lift <= 0.0000)` OR `(n_pass >= 1 and r4_lag_gap <= 0.0000)`.

- **`A-G06S3a-P2` (Track `S3a-Clust` — `4c_b3` Clustering Breakthrough & Marginal Value of Physical Unmixing + Non-Pan Cues Beyond Geometry):**
  - *Hypothesis:* On frozen `B3` detections (`4c_b3`, `n = 60` mixes, `S3-C0` baseline `ARI_snd = 0.391550`, `exact_k = 22/60`), at least one clustering arm in `{"S3-C1", "S3-C2", "S3-C3", "S3-C4"}` will clear the full `7`-clause `clust_all_pass == True` promotion gate (including `M3_05 == M9_05 == M9_06 == 1` on both `4c_b3` and `4a_gt`), AND the union arm `S3-C4` will achieve `all_60` `4c_b3` `ARI_snd` lift `>= +0.0500`, `g06_18` (`n = 18` mixes) `ARI_snd` lift `>= +0.0500`, `exact_k_n >= 26`, and strictly exceed `S3-C1` alone on `all_60` `4c_b3` `ARI_snd` lift (confirming marginal physical recovery from `S3-C2` unmixing + `S3-C3` non-pan cues beyond `S3-C1`'s statistical covariance/BIC fix).
  - *Exact evaluation quantities on `run_s3a/g06_s3a_results.json`:* Let `CL_ARMS = ("S3-C1", "S3-C2", "S3-C3", "S3-C4")`; `n_clust_pass = sum(1 for a in CL_ARMS if promotion_gate_clust[a].all_pass is True)`; `c4_d_ari = track_clust_paired_vs_c0["S3-C4"].all_60.mean_diff_ari_snd`; `c1_d_ari = track_clust_paired_vs_c0["S3-C1"].all_60.mean_diff_ari_snd`; `c4_g18_d_ari = track_clust_paired_vs_c0["S3-C4"].g06_18.mean_diff_ari_snd`; `c4_exact_k = track_clust_4c_b3["S3-C4"].all_60.exact_k_n`; `best_d_ari = max(track_clust_paired_vs_c0[a].all_60.mean_diff_ari_snd for a in CL_ARMS)`.
  - **`HIT`:** `n_clust_pass >= 1` AND `c4_d_ari >= 0.0500` AND `c4_d_ari > c1_d_ari` AND `c4_g18_d_ari >= 0.0500` AND `c4_exact_k >= 26`.
  - **`PARTIAL`:** Not `HIT`, AND (`n_clust_pass >= 1` OR `best_d_ari >= 0.0300`).
  - **`FALSIFIED`:** `n_clust_pass == 0` AND `best_d_ari < 0.0300`.

- **`A-G06S3a-P3` (Track `S3a-SC` — Complementary Multi-Mechanism `G01_SC` Closure vs Register Chord-Tone Tradeoffs):**
  - *Hypothesis:* Because the `5` non-`A1_05` `G01_SC` escapes under `S2-RC2` (`6/18`) arise from distinct physical harmonic mechanisms, zero single-factor arms among `{"S3-G1", "S3-G2", "S3-G3"}` will clear `sc_all_pass == True` (`G01_SC <= 1/18`) individually, whereas the logical-`OR` counterfactual union `rc2_or_g1_g2_g3` will cut `G01_SC` to `<= 2/18` while holding `all_60 macro_f1 >= 0.4950`; simultaneously, `S3-G3` will remain net-positive on `mid_36_71` (`n = 6,736` notes, `fp_red > tp_loss`) and `S3-G1` will keep `high_84_108` (`n = 495` notes) `macro_f1` within `-0.0050` of `S2-RC2`.
  - *Exact evaluation quantities on `run_s3a/g06_s3a_results.json`:* Let `SC_ARMS = ("S3-G1", "S3-G2", "S3-G3")`; `n_sc_pass = sum(1 for a in SC_ARMS if promotion_gate_sc[a].all_pass is True)`; `u_g01_sc = track_sc_diagnostics.sc_combo_counterfactuals.rc2_or_g1_g2_g3.g01_sc_n`; `u_f1 = track_sc_diagnostics.sc_combo_counterfactuals.rc2_or_g1_g2_g3.all_60_macro_f1`; `g3_net_mid = track_sc_diagnostics.s3_g3_mid36_71.fp_red - track_sc_diagnostics.s3_g3_mid36_71.tp_loss`; `g1_hi_delta = track_sc_tb["S3-G1"].register.high_84_108.macro_f1 - track_sc_tb["S2-RC2"].register.high_84_108.macro_f1`.
  - **`HIT`:** `n_sc_pass == 0` AND `u_g01_sc <= 2` AND `u_f1 >= 0.4950` AND `g3_net_mid > 0` AND `g1_hi_delta >= -0.0050`.
  - **`PARTIAL`:** Not `HIT`, AND (`n_sc_pass >= 1` OR `(u_g01_sc <= 3 and u_f1 >= 0.4930)` OR `(u_g01_sc <= 2 and u_f1 < 0.4950)`).
  - **`FALSIFIED`:** `n_sc_pass == 0` AND (`u_g01_sc >= 4` OR `(u_g01_sc == 3 and u_f1 < 0.4930)`).

#### `perceiver` (`P-G06S3a-P1..P3`)
- **`P-G06S3a-P1` *(Track `S3a-Det` `AXIS_REPRESENTATION` — Onset-Frame Stereo/Bed Unmasking (`S3a-R1/R2`) vs Causal `120 ms` Swell Emergence (`S3a-R4`) on `all_60` [`n = 60` mixes / `9,703` notes]):***
  - *Paths:* For `a in {"S3a-R1", "S3a-R2", "S3a-R3", "S3a-R4"}`, let `d_m50(a) = track_det_paired_vs_s3a_0[a].all_60.m50_snd.mean_diff`, `d_m250(a) = track_det_tb[a].all_60.m250_snd - track_det_tb["S3a-0"].all_60.m250_snd`, `tp_d(a) = track_det_tb[a].all_60.total_tp50 - track_det_tb["S3a-0"].all_60.total_tp50`, and `safe(a) = bool(promotion_gate_det[a].safety_pass)`. Define `best_safe_m50 = max([d_m50(a) for a in {"S3a-R1", "S3a-R2", "S3a-R3", "S3a-R4"} if safe(a) and tp_d(a) > 0], default=-1.0)`.
  - *Claim:* Because `90.97%` of `representation` misses sit atop a sustaining lower bed and `90.04%` under a co-active lower note while slow swells cross `+4.5 dB` slopes `> 50 ms` post-onset, (1) at least one safety-clean (`clauses 5-16`) arm with positive `total_tp50_delta` achieves `all_60 M50_snd >= +0.0080`, (2) the stronger onset-frame spatial/bed unmasker (`max(d_m50(S3a-R1), d_m50(S3a-R2))`) beats causal `120 ms` swell emergence `S3a-R4` on `all_60 M50_snd`, and (3) `S3a-R4` lifts `all_60 M250_snd` strictly more than `all_60 M50_snd`.
  - *Clauses:* `c1 = (best_safe_m50 >= 0.0080)`, `c2 = (max(d_m50("S3a-R1"), d_m50("S3a-R2")) > d_m50("S3a-R4"))`, `c3 = (d_m250("S3a-R4") > d_m50("S3a-R4"))`.
  - *`HIT`:* `c1 and c2 and c3`.
  - *`FALSIFIED`:* `(best_safe_m50 < 0.0000)` OR `(int(c1) + int(c2) + int(c3) <= 1)`.
  - *`PARTIAL`:* Neither `HIT` nor `FALSIFIED` holds (strictly disjoint and exhaustive).

- **`P-G06S3a-P2` *(Track `S3a-Clust` Charter `G06-Clust` — Union `S3-C4` `4c_b3` `ARI_snd` & `exact_k` Lift While Protecting Single-Source Stacks; `all_60` [`n = 60` mixes] & `g06_18` [`n = 18` mixes]):***
  - *Paths:* Let `ari_c4 = track_clust_4c_b3["S3-C4"].all_60.ari_snd`, `ari_c0 = track_clust_4c_b3["S3-C0"].all_60.ari_snd`, `ari_g18_c4 = track_clust_4c_b3["S3-C4"].g06_18.ari_snd`, `ari_g18_c0 = track_clust_4c_b3["S3-C0"].g06_18.ari_snd`, `ek_c4 = track_clust_4c_b3["S3-C4"].all_60.exact_k`, `tf1_c4 = track_clust_4c_b3["S3-C4"].all_60.track_f1_snd`, `tf1_c0 = track_clust_4c_b3["S3-C0"].all_60.track_f1_snd`, `ari_4a_c4 = track_clust_4a_gt["S3-C4"].all_60.ari_snd`, `ok_col = track_clust_4a_gt["S3-C4"].oracle_k_collapses`, and `prot_ok = (track_clust_ta_controls["S3-C4"].M3_05.k_hat_4c == 1) and (track_clust_ta_controls["S3-C4"].M9_05.k_hat_4c == 1) and (track_clust_ta_controls["S3-C4"].M9_06.k_hat_4c == 1)`.
  - *Claim:* Removing spherical `ILD^2` distortion (`S3-C1`), `iso == 0` blindness (`S3-C2`), and missing non-pan cues (`S3-C3`) jointly in `S3-C4` will lift `4c_b3 all_60 ARI_snd` by `>= +0.0500` over `S3-C0` (and improve `g06_18`), raise `all_60 exact_k` to `>= 26/60` (while remaining below `4a_gt` oracle-event `ARI_snd`), and preserve `M3_05 == M9_05 == M9_06 == 1` with `0` `oracle_k` collapses and net positive `TrackF1_snd`.
  - *Clauses:* `c1 = (ari_c4 - ari_c0 >= 0.0500) and (ari_g18_c4 > ari_g18_c0)`, `c2 = (ek_c4 >= 26) and (ari_4a_c4 > ari_c4)`, `c3 = prot_ok and (ok_col == 0) and (tf1_c4 > tf1_c0)`.
  - *`HIT`:* `c1 and c2 and c3`.
  - *`FALSIFIED`:* `(ari_c4 <= ari_c0)` OR `(not prot_ok)` OR `(ok_col > 0)` OR `(int(c1) + int(c2) + int(c3) <= 1)`.
  - *`PARTIAL`:* Neither `HIT` nor `FALSIFIED` holds (strictly disjoint and exhaustive).

- **`P-G06S3a-P3` *(Track `S3a-SC` Bounded `G01_SC` Frontier — Single-Arm Mechanism Reduction, Precision-Recall Trade-Off & Full Logical-`OR` Union Ceiling; `all_60` [`n = 60` mixes] & `G01_SC` [`n = 18` items]):***
  - *Paths:* For `a in {"S3-G1", "S3-G2", "S3-G3"}`, let `fp(a) = track_sc_controls[a].g01_sync_ctrl.fp_cnt_18` and `f1(a) = track_sc_tb[a].all_60.macro_f1`. Let `u_fp = track_sc_diagnostics.sc_combo_counterfactuals.rc2_or_rc3_or_g1_g2_g3.g01_sc_fp_cnt_18` and `u_f1 = track_sc_diagnostics.sc_combo_counterfactuals.rc2_or_rc3_or_g1_g2_g3.all_60_macro_f1`.
  - *Claim:* Each single-factor physics gate (`S3-G1..G3`) will cut `G01_SC` strictly below `S2-RC2`'s `6/18` (`<= 5`), the full logical-`OR` union `rc2_or_rc3_or_g1_g2_g3` will reach `G01_SC <= 2/18` while holding `all_60 macro_f1 >= 0.4950`, and double-gated `S3-G2` (`off == 12`, `d_ild_matched < 0.14 & roe <= 0`) will preserve strictly higher `all_60 macro_f1` than multi-fundamental chord gate `S3-G3`.
  - *Clauses:* `c1 = (fp("S3-G1") <= 5) and (fp("S3-G2") <= 5) and (fp("S3-G3") <= 5)`, `c2 = (u_fp <= 2) and (u_f1 >= 0.4950)`, `c3 = (f1("S3-G2") > f1("S3-G3"))`.
  - *`HIT`:* `c1 and c2 and c3`.
  - *`FALSIFIED`:* `(u_fp >= 5)` OR `(u_f1 < 0.4900)` OR `(int(c1) + int(c2) + int(c3) <= 1)`.
  - *`PARTIAL`:* Neither `HIT` nor `FALSIFIED` holds (strictly disjoint and exhaustive).

#### `mathematician` (`M-G06S3a-P1..P3`)
*(Strictly machine-gradable against `run_s3a/g06_s3a_results.json` using the `§5` paths pinned above; strictly disjoint & exhaustive `HIT / PARTIAL / FALSIFIED`; genuinely discriminating per Entry 063, `G06_CONTRACT.md:L294` [zero ordering falsifiers on `< 50` notes or `< 12` mixes], `[E92-P2-NOTE1]`, and `E97-G4`.)*

- **`M-G06S3a-P1` (Track `S3a-Det` — Safety-Clean Masking-Unmixing Lift vs Causal Swell Latency on `all_60`, `n = 60` mixes / `9,703` GT notes):**
  - *Scientific hypothesis:* Because `90.04%` of `representation` misses have an active lower masker and `90.97%` sit atop a sustaining lower-pitch bed while `S3a-R4`'s `5`-hop (`100 ms`) causal rise window triggers predominantly after `+50 ms`, at least one safety-clean unmixing/innovation arm in `{S3a-R1, S3a-R2, S3a-R3}` will achieve a genuine net `all_60 M50_snd` lift (`>= +0.0050`, net positive `total_tp50`) that beats `S3a-R4` on `M50_snd`, whereas `S3a-R4` will deliver a strictly larger lift on `M250_snd` than on `M50_snd`.
  - *Paths & definitions:* For `a in {"S3a-R1", "S3a-R2", "S3a-R3", "S3a-R4"}`, let `d50(a) = track_det_tb[a].all_60.m50_snd - track_det_tb["S3a-0"].all_60.m50_snd`, `d250(a) = track_det_tb[a].all_60.m250_snd - track_det_tb["S3a-0"].all_60.m250_snd`, `safe(a) = promotion_gate_det[a].safety_invariance_all_pass` (AND of `clauses 5..16`), `tp_pos(a) = (track_det_tb[a].all_60.total_tp50 > track_det_tb["S3a-0"].all_60.total_tp50)`. Let `best_r123 = max(d50("S3a-R1"), d50("S3a-R2"), d50("S3a-R3"))` and `best_clean_r123 = max([d50(a) for a in ("S3a-R1", "S3a-R2", "S3a-R3") if safe(a) and tp_pos(a)], default=-1.0)`.
  - **`HIT`:** `(best_clean_r123 >= 0.0050)` AND `(best_r123 > d50("S3a-R4"))` AND `(d250("S3a-R4") > d50("S3a-R4"))` AND `(d250("S3a-R4") > 0.0000)`.
  - **`FALSIFIED`:** `(best_clean_r123 < 0.0020)` OR `(d50("S3a-R4") >= best_r123 + 0.0050)`.
  - **`PARTIAL`:** Neither `HIT` nor `FALSIFIED` holds (strictly disjoint and exhaustive).

- **`M-G06S3a-P2` (Track `S3a-Clust` — Step 3 BIC/Covariance Fix & Union `S3-C4` Lift Across Dual Regimes `4c_b3` & `4a_gt` on `all_60`, `n = 60` mixes):**
  - *Scientific hypothesis:* Because frozen `D15`'s Step 3 BIC (`b_mono` `d_eff` inflation + `C_m <= 2.5` starvation + `14.44x ILD^2`) bottlenecks feature improvements until fixed, `S3-C4` (exact union `C1 + C2 + C3`) will lift `all_60 ARI_snd` by `>= +0.0300` over `S3-C0` in BOTH primary `4c_b3` and diagnostic `4a_gt` with `TrackF1_snd` lift `> 0`, `max(S3-C1, S3-C4)` will outperform standalone `S3-C3` on `4c_b3 all_60 ARI_snd`, and `S3-C4` will preserve `M3_05 == M9_05 == M9_06 == 1` (`4c_b3`) with `0` `oracle_k_collapses`.
  - *Paths & definitions:* Let `ari4c(c) = track_clust_4c_b3[c].all_60.ari_snd`, `ari4a(c) = track_clust_4a_gt[c].all_60.ari_snd`, `tf1_4c(c) = track_clust_4c_b3[c].all_60.track_f1_snd`, `ok_1trk(c) = (track_clust_ta_controls[c].M3_05.k_hat_4c_b3 == 1 and track_clust_ta_controls[c].M9_05.k_hat_4c_b3 == 1 and track_clust_ta_controls[c].M9_06.k_hat_4c_b3 == 1)`, `ora_col(c) = track_clust_4a_gt[c].oracle_k_collapses`, and `best_ari_lift = max(ari4c(c) - ari4c("S3-C0") for c in ("S3-C1", "S3-C2", "S3-C3", "S3-C4"))`.
  - **`HIT`:** `(ari4c("S3-C4") - ari4c("S3-C0") >= 0.0300)` AND `(ari4a("S3-C4") - ari4a("S3-C0") >= 0.0300)` AND `(tf1_4c("S3-C4") > tf1_4c("S3-C0"))` AND `(max(ari4c("S3-C1"), ari4c("S3-C4")) > ari4c("S3-C3"))` AND `ok_1trk("S3-C4")` AND `(ora_col("S3-C4") == 0)`.
  - **`FALSIFIED`:** `(best_ari_lift < 0.0100)` OR `(not ok_1trk("S3-C4") and not ok_1trk("S3-C1"))` OR `(ari4c("S3-C4") <= ari4c("S3-C0"))`.
  - **`PARTIAL`:** Neither `HIT` nor `FALSIFIED` holds (strictly disjoint and exhaustive).

- **`M-G06S3a-P3` (Track `S3a-SC` — Bounded `G01_SC` Elimination, Union Floor `<= 2/18` & `S3-G1` vs `S3-G3` Recall Tradeoff on `all_60`, `n = 60` mixes):**
  - *Scientific hypothesis:* Each targeted single-factor gate (`S3-G1`, `S3-G2`, `S3-G3`) will cut `G01_SC` strictly below `S2-RC2`'s `6/18` (`<= 5/18`), their union with `S2-RC2 | S2-RC3` (`rc2_or_rc3_or_g1_g2_g3`) will reach `G01_SC <= 2/18` while preserving `all_60 macro_f1 >= 0.4950`, `S3-G1` and `S3-G2` will stay within `0.0030` of `S2-RC2`, and `S3-G1` (faint `h = 7..9` trim) will preserve strictly higher `all_60 macro_f1` than `S3-G3` (dense `h = 2..6` multi-fundamental veto).
  - *Paths & definitions:* Let `f1(a) = track_sc_tb[a].all_60.macro_f1`, `sc(a) = track_sc_controls[a].g01_sc_fp_cnt_18` for `a in {"S2-RC2", "S3-G1", "S3-G2", "S3-G3"}`, and `u = track_sc_diagnostics.sc_combo_counterfactuals.rc2_or_rc3_or_g1_g2_g3`.
  - **`HIT`:** `(max(sc("S3-G1"), sc("S3-G2"), sc("S3-G3")) <= 5)` AND `(u.g01_sc_fp_cnt_18 <= 2)` AND `(u.all_60_macro_f1 >= 0.4950)` AND `(f1("S3-G1") > f1("S3-G3"))` AND `(min(f1("S3-G1"), f1("S3-G2")) >= f1("S2-RC2") - 0.0030)`.
  - **`FALSIFIED`:** `(u.g01_sc_fp_cnt_18 >= 4)` OR `(u.all_60_macro_f1 < 0.4900)` OR `(min(sc("S3-G1"), sc("S3-G2"), sc("S3-G3")) >= 6)`.
  - **`PARTIAL`:** Neither `HIT` nor `FALSIFIED` holds (strictly disjoint and exhaustive).

#### `musician` (`Mu-G06S3a-P1..P3`)
- **`Mu-G06S3a-P1` *(Track `S3a-Det` `AXIS_REPRESENTATION` — Onset-Time Polyphonic Unmasking vs Causal Swell-Emergence `M50`/`M250` Timing Tradeoff; `all_60` `n = 60` mixes / `9,703` GT notes & `g06_18` `n = 18` mixes):***
  - *Notation (all from `run_s3a/g06_s3a_results.json`):* `m0 = track_det_tb["S3a-0"].all_60.m50_snd`; `m0_250 = track_det_tb["S3a-0"].all_60.m250_snd`; `tp0 = track_det_tb["S3a-0"].all_60.total_tp50`; `g0 = track_det_tb["S3a-0"].g06_18.m50_snd`. Let `best_on = argmax_{a in ("S3a-R1", "S3a-R2", "S3a-R3")} track_det_tb[a].all_60.m50_snd` (deterministic tie-break `S3a-R1 > S3a-R2 > S3a-R3`). Define `d_m50_on = track_det_tb[best_on].all_60.m50_snd - m0`; `d_tp_on = track_det_tb[best_on].all_60.total_tp50 - tp0`; `d_g18_on = track_det_tb[best_on].g06_18.m50_snd - g0`; `d_m50_r4 = track_det_tb["S3a-R4"].all_60.m50_snd - m0`; `d_m250_r4 = track_det_tb["S3a-R4"].all_60.m250_snd - m0_250`.
  - *Hypothesis:* Because `90.97%` of `representation` misses sit over sustaining prior-chord beds and `90.04%` under active lower chord tones, at least one onset-time unmasking arm (`S3a-R1`, `S3a-R2`, or `S3a-R3`) will recover genuine masked chord notes on `all_60` (`d_m50_on >= +0.0080`, `d_tp_on >= +80`) with positive `g06_18` gain (`d_g18_on > 0.0000`). Conversely, because `S3a-R4` requires `5` rising `20 ms` hops (`>= 100 ms`) with strictly causal onset stamping (`t_init_f = t`, zero backtracking), `S3a-R4` will deliver a larger lift on `M250_snd` than on `M50_snd` (`d_m250_r4 >= d_m50_r4 + 0.0040`) while trailing the best onset-time unmasking arm on `all_60 M50_snd` (`d_m50_on > d_m50_r4`).
  - *`HIT` (all `5` required):* `(1) d_m50_on >= 0.0080` AND `(2) d_tp_on >= 80` AND `(3) d_g18_on > 0.0000` AND `(4) d_m50_on > d_m50_r4` AND `(5) d_m250_r4 >= d_m50_r4 + 0.0040`.
  - *`FALSIFIED` (any `>= 1` of `4`):* `(d_m50_on <= 0.0000)` OR `(d_tp_on <= 0)` OR `(d_m50_r4 >= d_m50_on + 0.0050)` OR `(d_m250_r4 <= d_m50_r4 - 0.0020)`.
  - *`PARTIAL`:* Neither `HIT` nor `FALSIFIED` holds (strictly disjoint and exhaustive over finite outcomes).
- **`Mu-G06S3a-P2` *(Track `S3a-Clust` `G06-Clust` — Geometry + Unmixing Lift Across `4c_b3` & `4a_gt` and Protected Single-Instrument Stack Stability; `all_60` `n = 60` & `g06_18` `n = 18` mixes):***
  - *Notation (all from `run_s3a/g06_s3a_results.json`):* `c0_4c = track_clust_4c_b3["S3-C0"]`; `c1_4c = track_clust_4c_b3["S3-C1"]`; `c4_4c = track_clust_4c_b3["S3-C4"]`; `c0_4a = track_clust_4a_gt["S3-C0"]`; `c4_4a = track_clust_4a_gt["S3-C4"]`; `ta_c4 = track_clust_ta_controls["S3-C4"]`. Define `d_ari_c1 = c1_4c.all_60.ari_snd - c0_4c.all_60.ari_snd`; `d_ari_c4 = c4_4c.all_60.ari_snd - c0_4c.all_60.ari_snd`; `d_tf1_c4 = c4_4c.all_60.track_f1_snd - c0_4c.all_60.track_f1_snd`; `d_g18_c4 = c4_4c.g06_18.ari_snd - c0_4c.g06_18.ari_snd`; `d_ari_4a_c4 = c4_4a.all_60.ari_snd - c0_4a.all_60.ari_snd`; `prot_ok = (ta_c4.M3_05.k_hat == 1) and (ta_c4.M9_05.k_hat == 1) and (ta_c4.M9_06.k_hat == 1)`.
  - *Hypothesis:* Removing spherical `ILD^2` dominance and `C_m <= 2.5` starvation (`S3-C1`) will lift closed-loop `4c_b3` `all_60` `ARI_snd` by `>= +0.0200`, and combining it with Wiener `iso == 0` weighting and GLRT-guarded non-pan cues (`S3-C4`) will reach `>= +0.0350` `ARI_snd` on `4c_b3` `all_60` with positive `TrackF1_snd`, positive `g06_18` `ARI_snd`, strictly more `exact_k` mixes than `S3-C0` (`> 22/60`), and all three protected single-instrument stacks (`M3_05`, `M9_05`, `M9_06`) held at `k_hat == 1`. Because `B3` misses `85%` of `4trk` and `88%` of `env_Sl_L` notes, `S3-C4`'s `ARI_snd` lift on full-score `4a_gt` will exceed its lift on sparse `4c_b3` (`d_ari_4a_c4 > d_ari_c4`).
  - *`HIT` (all `7` required):* `(1) d_ari_c1 >= 0.0200` AND `(2) d_ari_c4 >= 0.0350` AND `(3) d_tf1_c4 > 0.0000` AND `(4) d_g18_c4 > 0.0000` AND `(5) c4_4c.all_60.exact_k > c0_4c.all_60.exact_k` AND `(6) d_ari_4a_c4 > d_ari_c4` AND `(7) prot_ok is True`.
  - *`FALSIFIED` (any `>= 1` of `4`):* `(d_ari_c4 <= 0.0000)` OR `(d_ari_c1 <= -0.0100)` OR `(c4_4c.all_60.exact_k < c0_4c.all_60.exact_k)` OR `(prot_ok is False)`.
  - *`PARTIAL`:* Neither `HIT` nor `FALSIFIED` holds (strictly disjoint and exhaustive over finite outcomes).
- **`Mu-G06S3a-P3` *(Track `S3a-SC` `S3-G1..G3` — `G01_SC` Elimination vs Real Musical Chord-Tone & `3`-Octave Doubling Precision-Recall Tradeoff; `all_60` `n = 60` mixes / `9,703` GT notes & `G01_SC` `n = 18` items):***
  - *Notation (all from `run_s3a/g06_s3a_results.json`):* `f_rc2 = track_sc_tb["S2-RC2"].all_60.macro_f1_6dp`; `f_g1 = track_sc_tb["S3-G1"].all_60.macro_f1_6dp`; `f_g2 = track_sc_tb["S3-G2"].all_60.macro_f1_6dp`; `f_g3 = track_sc_tb["S3-G3"].all_60.macro_f1_6dp`; `sc_g1 = track_sc_controls["S3-G1"].g01_sync_ctrl.fp_cnt_18`; `sc_g2 = track_sc_controls["S3-G2"].g01_sync_ctrl.fp_cnt_18`; `sc_g3 = track_sc_controls["S3-G3"].g01_sync_ctrl.fp_cnt_18`; `u = track_sc_diagnostics.sc_combo_counterfactuals.rc2_or_rc3_or_g1_g2_g3`; `u_sc = u.g01_sc_fp_cnt_18`; `u_f1 = u.all_60_macro_f1_6dp`; `g3_mid = track_sc_diagnostics.s3_g3_mid36_71` (`fp_delta`, `tp_delta` = `S3-G3 - S2-RC2`).
  - *Hypothesis:* Each single-factor physics veto (`S3-G1` `h = 7..9`, `S3-G2` `off == 12` `d_ild_matched`, `S3-G3` multi-fundamental additive accounting) will independently reduce `G01_SC` strictly below `S2-RC2`'s `6/18` without eroding `all_60` `macro_f1_6dp` by more than `0.0020` (with at least one arm `>= f_rc2`); on dense `mid_36_71` chords (`6,736` notes), `S3-G3` will remove strictly more FPs than real power-fifth/octave chord-tone TPs (`g3_mid.fp_delta < 0` and `-g3_mid.fp_delta > max(0, -g3_mid.tp_delta)`); and the logical-`OR` union `rc2_or_rc3_or_g1_g2_g3` will cut `G01_SC` to `<= 2/18` while holding `all_60_macro_f1_6dp >= 0.4950`.
  - *`HIT` (all `6` required):* `(1) sc_g1 < 6 and sc_g2 < 6 and sc_g3 < 6` AND `(2) min(f_g1, f_g2, f_g3) >= f_rc2 - 0.0020` AND `(3) u_sc <= 2` AND `(4) u_f1 >= 0.4950` AND `(5) (g3_mid.fp_delta < 0) and ((-g3_mid.fp_delta) > max(0, -g3_mid.tp_delta))` AND `(6) max(f_g1, f_g2, f_g3) >= f_rc2`.
  - *`FALSIFIED` (any `>= 1` of `4`):* `(u_sc >= 5)` OR `(min(f_g1, f_g2, f_g3) < f_rc2 - 0.0060)` OR `(u_f1 < 0.4900)` OR `((-g3_mid.tp_delta) > (-g3_mid.fp_delta) + 20)`.
  - *`PARTIAL`:* Neither `HIT` nor `FALSIFIED` holds (strictly disjoint and exhaustive over finite outcomes).

### 8.2 Independent Research Director Scientific Predictions (`3/3` — Locked Independently in Entry 098 Phase 1)
- `D-G06S3a-P1..P3` (`director`): *Locked independently in `DIRECTOR_LOG.md` Entry 098 Phase 1 strictly before opening `§8` or Round 1–2 panel audit messages.*

### 8.3 Verbatim Binary Custody Invariants (`2/2` — Strictly Separate From Scientific Subset)

#### `custodian` (`C-G06S3a-P1..P2`)
- **`C-G06S3a-P1` *(Binary Custody Invariant — Zero Unauthorized Access, Immutability & Seal Integrity):***
  - *`HIT`:* In `studies/G06_S3_attribution_clustering/run_s3a/g06_s3a_results.json`, **all** of the following hold simultaneously: `main_blocked == 0`, `worker_blocked == 0`, `blind_v6_queries_opened == 0`, `retired_blind_queries == 0`, `sha_pre_eq_post == true`, `n_shas_verified >= 90`, `n_shas_verified == len(shas_verified)`, and `n_shas_breakdown.hardcoded_anchors + n_shas_breakdown.self_and_modules + n_shas_breakdown.manifests + n_shas_breakdown.seals == n_shas_verified` (disjoint partition) with `0` mismatches upon independent on-disk SHA-256 re-hashing of every hardcoded `EXPECTED_SHAS` entry in `eval_g06_s3a.py` and every entry in `shas_verified`; all `4/4` `G06` seals (`2` public receipts `63acf27fdf97c07f73c56fc1e644aacb5d969656e51c7f9f1f4251484ad9f945` and `b2075a284f9dca97a9e6ea0b57cf40f56dc5102e87411da23db883a83e28b6a8` + `2` private seal files) and all `4/4` original `G05` seals (`2` public + `2` private) remain exact `int 0` queries opened, `permanently_retired == false`, and `int 0` retries (plus `G06` `topup_used == 0`); all `15/15` private subdirectory `mtime_ns` (`8/8` snapshot `G01-G04` + `1` non-snapshot `G01` `2026-12-16T21:49:28Z` + `3/3` `G05` + `3/3` `G06`), `13/13` frozen observers (incl. `g04_s3_observer.py` `18acc5dff05902c0078efe1f26f4da688c7478ae2b7024c557bde4119afd7683`), `g02_s2_clusterer.py` (`cc7f49fa3fec2413f7a4f7d9441a27dfae39094cc8760acf9e7b87e4704a36e2`), frozen `studies/G06_S0_funnel/*`, `studies/G06_S1_upstream_rep/*`, `studies/G06_S1R_matched_res/*`, `studies/G06_S2_dual_clock/*` (incl. `.gitignore`d `run_s2/g06_s2_predictions.json` `dddc3e09605f51b3cd6bda127dadb4d69586f3f3abe7cfb8114eeb6015169139`), frozen Stage `S3-0` (`G06_S3_PROTOCOL.md` `b8b8730ca2aa26c5caa916e55d55f3f4afd249a682c8784b2778148e88971bed`, `eval_g06_s3_0.py` `d04a9789ba1bff8c74fe2a293314dadd676651f6a130b7ef8ad8069f8951e806`, `run_s3_0/g06_s3_0_results.json` `c89264bbf1d1c5e02e2644fbf82ce6a8657015b6b759d2a5791d9475d796199d`, `G06_S3_0_REPORT.md` `a37a1984fa6d3e8c88707c1ccf320e911ba8bd447955d7dd58c72b2a00fe481b`), frozen `benchmarks/G06/phase0c_baseline/*` (incl. `.gitignore`d `g06_dev_oracle_scores.npz` `a17b77f3774d9d367fae37498da326b950f9364d98e17531db429bd09f3d1093`), `G05` `expansion_bank/`, `G06` `expansion_bank_v2/`, `general_separator_bank/`, `AB-Lab/`, and `immutable_export/` remain unchanged `PRE == POST`; `0` files are created or modified outside `studies/G06_S3_attribution_clustering/run_s3a/` during execution (other than a transient atomic `coordination/board.json` CPU lock restored byte-for-byte to `a05f88a21c9b7a3139a215a16d213e6ceb234b707e1f44425fa9fb869455312f` with `active == {}`); and `studies/G06_S3_attribution_clustering/run_s3a/` contains strictly `g06_s3a_results.json` and `g06_s3a_predictions.json` (`progress.json`, `progress.json.tmp`, and any `*.tmp` unlinked).
  - *`FALSIFIED`:* Any `>= 1` condition in the `HIT` clause fails (i.e. `main_blocked != 0`, `worker_blocked != 0`, `blind_v6_queries_opened != 0`, `retired_blind_queries != 0`, `sha_pre_eq_post != true`, `n_shas_verified < 90`, `n_shas_verified != len(shas_verified)`, `n_shas_breakdown` sum mismatch, any on-disk SHA-256 / seal-field / `mtime_ns` / bank-count mismatch across the pinned frozen sets, any un-restored `coordination/board.json` diff or stray write outside `run_s3a/`, or any stray `progress.json`/`.tmp` file left inside `run_s3a/` after exit).

- **`C-G06S3a-P2` *(Binary Custody Invariant — Output Hygiene, Zero Leaks, Complete Coverage, Zero-Drift Invariance & Cross-Study Parity; Zero Carve-Out per `D-E087-7`):***
  - *`HIT`:* Across `studies/G06_S3_attribution_clustering/G06_S3a_REPORT.md`, `studies/G06_S3_attribution_clustering/run_s3a/g06_s3a_results.json`, and `studies/G06_S3_attribution_clustering/run_s3a/g06_s3a_predictions.json`, **all** of the following hold simultaneously with **zero carve-out**: independent dynamic zero-leak and broad vendor/product scanning (word-boundary and unconstrained substring) records `0` confirmed hits across the `G01-G06` private/blind corpus, `expansion_bank*` / blind patch names, engine/vendor/product names, private integer seeds, private-directory literals, private-only file hashes/paths, emitted `"slug"` keys, leading-underscore private JSON keys, `_post_d15` keys, and literal at-sign characters; all `3` files use `cr = 0` LF UTF-8 with trailing newline; both JSON files pass strict `json.loads(..., parse_constant=..., object_pairs_hook=...)` with `0` duplicate keys, `nonfinite_count == 0` in `g06_s3a_results.json`, and `0` non-finite values recursively; `0` `__pycache__` directories or `.pyc`/`.pyo` files exist recursively (`os.walk`) under `benchmarks/G06/`, `studies/G06_S1_upstream_rep/`, `studies/G06_S1R_matched_res/`, `studies/G06_S2_dual_clock/`, or `studies/G06_S3_attribution_clustering/`; `g06_s3a_results.json` satisfies `schema == "g06_s3a_results_v1.0"`, `n_items_scheduled == 227`, `n_items_completed == 227`, `skip_counts.empty_wav == 0`, `skip_counts.wav_too_short == 0`, `skip_counts.zero_energy == 0`, `n_principle8_arms == 0`, `sole_official_champion == "arm5_g04_s3b_b2_b1_d15"`, `causality_crosscheck` passing (`causality_crosscheck == true` or `causality_crosscheck.exact == true`), all `5` `S3a-Det` arms (`S3a-0, S3a-R1, S3a-R2, S3a-R3, S3a-R4`) present with `track_det_controls[a].nonpos_dur == 0`, `track_det_controls[a].same_pitch_overlaps == 0`, and `track_det_controls[a].short_lt_40ms == 0`, all `5` `S3a-Clust` arms (`S3-C0, S3-C1, S3-C2, S3-C3, S3-C4`) present with `track_clust_invariance[c].max_event_metric_delta == 0.0`, all `5` `S3a-SC` arms (`S2-OL0, S2-RC2, S3-G1, S3-G2, S3-G3`) present, and all `4` `parity_checks.{s3a_0_vs_s2_0|s3_c0_vs_p0c_s0|s2_ol0_vs_s2|s2_rc2_vs_s2}` blocks present with `exact == true`; and `c_free_gb_pre >= 10.0` and `c_free_gb_post >= 10.0` (plus independent live `C:` free `>= 10.0 GB` dec).
  - *`FALSIFIED`:* Any `>= 1` condition in the `HIT` clause fails (i.e. `>= 1` confirmed leak, emitted `"slug"` key, leading-underscore or `_post_d15` key, or literal at-sign; `cr > 0`, missing trailing LF, duplicate JSON key, non-finite JSON value, or `nonfinite_count != 0`; `>= 1` recursive `__pycache__`/`.pyc`/`.pyo` in the `5` watched trees; any schema, coverage, `skip_counts`, `n_principle8_arms`, `sole_official_champion`, `causality_crosscheck`, arm-presence, Track `S3a-Det` structural control, Track `S3a-Clust` zero-drift, or `4`-block `parity_checks` mismatch; or `C:` free `< 10.0 GB` dec).
