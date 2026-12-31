# G06-H1 Zero-Shot Multi-Physics Joint Scene Evaluation Protocol (v1.0)

## 1. Mandate, Scope, and Zero-Leakage Partition

Following Director Entry 103 (`D-E103-1`, permanently closing all `B3` local-bolt-on detection patches) and explicit user strategic authorization to move directly to **Option 2A+2B Hybrid** with streamlined synthetic-first prototyping before lean governance, this protocol pre-registers a **single zero-shot `G06 dev`-ONLY CPU evaluation** of the newly trained **`H1-StereoHarmNet v2`** joint stereo scene transcriber paired with byte-frozen **`S3X-C2`** (`g06_s3x_clust.py`).

### Hard Invariants (Non-Negotiable)
1. **Strictly `G06 dev` ONLY:** `blind_v6` remains sealed (`opened = 0`, `permanently_retired = False`, `retries = 0`, `topup_used = 0`). Zero reads of `G01..G05` retired blinds, private custody partitions, `general_separator_bank`, `expansion_bank*`, `AB-Lab`, or `immutable_export`.
2. **100% Zero-Leak Training Provenance:** `h1_v2_best.pt` (`1,660,579` params, `6,677,828 B`, step `2400`, `28,800` unique procedural `4.0 s` mixes) was trained strictly from pure mathematical acoustics in `synth_lab.py` (`12` analytic synthesis families, `0` real recordings, `0` sample libraries, `0` banks, `0` `G01..G06` dev or blind audio, `0` VST renders).
3. **Exact Physical Symmetries:**
   - Exact `c^0` global gain invariance (`0.5x == 2.0x`, digital silence -> exact `[]`).
   - Exact `L <-> R` Siamese equivariance for pitch/onset/offset (`diff ~ 1e-6`, bit-identical decoded events) and exact `L <-> R` distance invariance for track embeddings (`swap_emb_sim = 6.56e-7`, `exact_swap = True`).
   - Native multi-sample-rate analytical front-end (`44.1 kHz` and `48.0 kHz`, zero resampling).
4. **CPU-Only Deterministic Evaluation:** Executed strictly with `CUDA_VISIBLE_DEVICES=-1`, `PYTHONDONTWRITEBYTECODE=1`, `python -u -I -B`, standalone `21`-event `sys.addaudithook`, `PRE == POST` SHA-256 verification across all frozen anchors plus `H1` artifacts, atomic `coordination/board.json` `cpu` slot reservation/verbatim restore, and `0` `__pycache__` artifacts.

## 2. Pinned Artifact Digests (Byte-Frozen Prior to Eval)

| Artifact | SHA-256 |
|---|---|
| `studies/G06_H1_joint_scene/stereo_frontend.py` | `ea8cab4213a353640fdafb2f678b2ae714a1f1237cf14abaae55e29c22904af8` |
| `studies/G06_H1_joint_scene/h1_stereo_harmnet.py` | `30dab80a3942c73c73a024bfc11f5f7db0d81058431c8fe4decb910d13813a82` |
| `studies/G06_H1_joint_scene/synth_lab.py` | `091bfcc08f9151cc7e897da2a28d821d367d17dbf2b376c95cc513dc45a29a45` |
| `studies/G06_H1_joint_scene/train_h1.py` | `8abc5933e3ee351df2dd4d75415fef18bc0ecb662922e69250f86409d5d3efae` |
| `studies/G06_H1_joint_scene/h1_v2_best.pt` | `d4dbecb8a2f5555e0401fea1791d9e26025ccec564a705712c2670e362e4180d` |
| `studies/G06_S3X_coupled_precision_clust/g06_s3x_clust.py` | `e5e4fc8d6339629851e7d89f26845521630e037565108be7220026bf52f65a8d` |

## 3. Pre-Registered Experimental Arms (Single Zero-Shot `G06 dev` Pass)

All arms are evaluated identically on all `209` `G06 dev` temporal items (`60` Tier B real multi-VST mixes: `42` prior + `18` new `G06_TB`; `77` `TA10` excerpts including `31` controls and `M9_01..12`; `72` reverb-sweep excerpts) paired item-by-item against the frozen official champion `B3` (`arm5_g04_s3b_b2_b1_d15`, loaded from SHA-pinned `g06_s3a_predictions.json` `S3a-0` with exact baseline anchor assertions):

1. **`B3_REF` (Official Frozen Champion Baseline):** Exact `S3a-0 == B3` (`all_60 M50_snd = 0.2904`, `Off50_snd = 0.0913`, `Fr100_snd = 0.4088`, `ARI = 0.3916`, `g06_18 M50_snd = 0.2448`, `TA10 = 0.7931`, `sweep_rest_fp = 1`).
2. **`H1_V2_EMB` (Primary Option 2A+2B Pure Neural-Physics):** `H1-StereoHarmNet v2` (`on_thr = 0.55`, `fr_thr = 0.38`, `off_thr = 0.50`, `dist_thr = 0.45`, `include_inferred = True`) notes and `L <-> R`-invariant learned track embeddings.
3. **`H1_V2_S3XC2` (Primary Option 2A+2B Hybrid — Exact 1-Factor Clustering Contrast):** Exact same stripped `H1-StereoHarmNet v2` notes (`max_event_metric_delta == 0.0`) clustered by byte-frozen pan-anchored `g06_s3x_clust.py` `S3X-C2`.
4. **`H1_V2_D15` (Control — Exact 1-Factor Clustering Contrast):** Exact same stripped `H1-StereoHarmNet v2` notes (`max_event_metric_delta == 0.0`) clustered by byte-frozen `D15` (`S3X-C0`).
5. **`H1_V2_MONLY` (Principle-8 Cut-Out Control):** `H1-StereoHarmNet v2` with `include_inferred = False` (`measured_only` layer vs `measured + inferred`).

## 4. Synthetic Torture Suite Pre-Qualification Summary (Already Verified)

On the `20`-clip zero-leak synthetic torture suite (`198` notes, `T01..T20`, seeds `9001..9020`, disjoint from training seeds `>= 5_000_000`), `H1-StereoHarmNet v2` achieved:
- `20`-clip mean `M50 = 0.9373` (vs `B3` `0.7678`, `+0.1695`), `Off50 = 0.8377` (vs `B3` `0.6327`, `+0.2050`), `Fr100 = 0.9473` (vs `B3` `0.8400`, `+0.1073`), micro `F1 = 0.9453` (`P = 0.9314`, `R = 0.9596`), median abs onset residual `1.5 ms` (`p90 = 4.3 ms`).
- Exact `1.000` on `T01` (`ST-9c` bright minor triad), `T02` (`ST-9c` dark major triad), `T07` (`4`-track `2.2 s` reverb), `T09` (staccato), `T13` (`0/0` silence), `T14` (`36`-st solo, `k_hat = 1/1`), `T18` (`3`-voice unison strings + blooming brass + `+24 ct`), and `0.966` on `T19` (ping-pong delay + unpitched percussion + bus compression).
- Verified exact `2x` & `L <-> R` invariance (`exact_2x = True`, `exact_swap = True`) at both `44.1 kHz` and native `48.0 kHz`.

## 5. Pre-Registered Zero-Shot `G06 dev` Decision Rules (Diagnostic-to-Next-Action)

Because this is the **first zero-shot transfer test** of a pure-math-trained joint stereo neural-physics architecture onto real unseen multi-VST mixes (`G06 dev` ONLY — zero `blind_v6` touch):
- **Strong Transfer Breakthrough:** `all_60 M50_snd >= 0.45` (`>= +0.16` over `B3`'s `0.2904`), `g06_18 M50_snd >= 0.40`, `all_60 Off50_snd >= 0.20`, `digital_silence == 0`, `R0` exact `0.5x == 2.0x`, `SWAP` exact `L <-> R`, and `all_60 ARI >= 0.45` on either `H1_V2_EMB` or `H1_V2_S3XC2` -> proceed to targeted domain-gap diagnosis for `v3` aiming toward `0.75-0.95+` before any `blind_v6` proposal.
- **Moderate Transfer / Clear Domain Gap:** `all_60 M50_snd` beats `B3` (`> 0.2904`) but `< 0.45`, or beats `B3` on `Off50/Fr100` while trailing on a specific acoustic stratum (`low_21_47`, `tight_pan`, `slow_attack`, `reverb_sweep`) -> record exact per-stratum error autopsy (`dev` diagnostic only) to guide a principled physics upgrade of `synth_lab.py` (never overfitting to specific `G06 dev` songs!).
- **Negative Transfer / Falsification:** `all_60 M50_snd <= 0.2904` -> record exact negative finding, identify the physical mismatch between procedural synthesis and real VST audio (e.g., attack transient structure, non-stationary harmonic evolution, or room/cab coloration) before committing further training compute.
- **No `blind_v6` opening is authorized by this protocol.** Any future `blind_v6` evaluation requires a separate Director ratification entry and completion of `D-E086-5` vault sync.
