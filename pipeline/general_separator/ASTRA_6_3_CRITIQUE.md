# Independent architectural audit — Soul MIDI / HCF-RoFormer Phase 2.3b

## Executive verdict

**I would pause the proposed 600–800-step Phase 2.3c continuation in its current form.** I would keep the existing backbone and checkpoint, correct the training and evaluation problems below, and run a controlled continuation with a different separation objective.

I read the architectural brief completely, inspected all seven requested Python files, followed their dependencies into the original trainers, data builders and visualization code, examined both attached X-Rays, inspected the actual manifests and exported audio, and ran targeted inference experiments on your RTX 5070 Ti using the existing checkpoints.

Several findings materially change the direction of this project.

| Finding | Severity | Evidence |
|---|---|---|
| **Your training corpus explicitly teaches the network to fuse the exact *Freelance* layers you want separated.** | Critical | Six verified chorus excerpts are labeled clean single instruments. |
| **The current analytical median separator beats the neural model on your current SameSynth validation set.** | Critical | +3.05 versus +1.96 dB on identical validation mixtures. |
| **Removing the bridge gate choke makes the current checkpoint worse on supervised SameSynth validation.** | Critical | +1.96 → +1.29 dB, with correlation increasing from 0.470 to 0.552. |
| The current Bridge-Flow cannot generate genuinely missing complex coefficients under complete cancellation. | Critical | Mathematical consequence of its output parameterization. |
| The explicit scalar sustained/staccato query prior currently has almost no influence on *Freelance*. | Critical | Swapping the two priors left separation correlation at 0.407. |
| **The two quoted *Rose Quartz* measurements compare different musical sections and different metrics.** | Critical | Reproduced the probe and full-song results and aligned their source audio. |
| The supposedly 100% true-stereo bank contains substantial exact dual-mono content. | Critical | 182/665 patches, 94/336 unison records and 94/94 vocal records. |
| Your purity detector frequently rejects known single-patch renders. | High | Flagged 26/75 held-out single-patch excerpts. |
| Both completely unsplit commercial inputs pass Gate #14. | Critical | Verified directly in both saved reports. |
| Your exported WAVs fail your reconstruction requirement. | High | Approximately −87.2 and −80.6 dBFS after reading the actual files back. |
| *Rose Quartz* influenced an upstream checkpoint selection. | High | Explicit selection term in `pretrain_timbre_encoder.py:296`. |
| The rotated-depth proposal has real potential, especially for discovery and source assignment. | High opportunity | The most promising implementation combines modulation, recurrent structure, spatial covariance and note-level evidence. |

The central problem is now clear.

**You have built an increasingly sophisticated conditional waveform reconstruction system around an insufficiently defined and inconsistently supervised concept of instrument identity.**

The next breakthrough should be in **source identity, ownership of individual acoustic events, and counterfactual training**. Increasing model size or adding another refinement network would be a poor first response.

---

# 1. What I independently verified

## 1.1 Scope and methodology

I inspected the current workspace versions of:

- `model_bridge_flow.py`
- `model_hcf_roformer.py`
- `model_universal_banquet.py`
- `train_bridge_flow.py`
- `hcf_separate_song.py`
- `dual_layer_physics.py`
- `harmonic_cancellation.py`

I also inspected relevant sections of:

- `train_hcf_roformer.py`
- `train_universal_v3.py`
- `train_universal_banquet.py`
- `pretrain_timbre_encoder.py`
- `build_synth_bank.py`
- `build_unison_clips.py`
- `build_vocal_bank.py`
- `reassigned_harmonics.py`
- `hcf_visual_diagnostics.py`
- `banquet_peel.py`

All source references below are relative to `soul-midi-pipeline/general_separator/`.

My GPU tests used the actual step-1000 Phase 2.3b checkpoint, which contains **34,858,010 parameters in total**, including the backbone and Phase-2 components.

I ran the model in memory, without updating weights or changing project files. An unused legacy Bandit import was bypassed in the diagnostic process because its dependency attempted to create a cache in the read-only environment. The actual HCF, timbre encoder, MIDI, harmonic cancellation and bridge implementations were loaded from your workspace.

I did not perform a new human listening test. The auditory failures described in the brief remain your ear-verified observations. My independent findings come from waveform measurements, checkpoint interventions, code inspection and the supplied images.

---

## 1.2 The most damaging discovery — contaminated positive supervision

Your genre manifest contains the following *Freelance* excerpts.

| Original song interval | Labeled single-source training target | Correlation with original `other.flac` | Current dual-layer detector |
|---|---|---:|---|
| 58–64 s | Yes | 1.000000 | Dual |
| 64–70 s | Yes | 1.000000 | Dual |
| 70–76 s | Yes | 1.000000 | Dual |
| 114–120 s | Yes | 1.000000 | Dual |
| 180–186 s | Yes | 1.000000 | Dual |
| 186–192 s | Yes | 1.000000 | Dual |

The file is:

`models/general_separator_bank/genre_corpus/corpus_manifest.json`

All six are marked `qa_supervised: true`. The song is in the training split.

I compared the actual FLAC samples against their originating song intervals. These records contain the underlying commercial `other` mixture.

Then I passed those records through your current dual-layer detector with the dominant-slot option. All six triggered.

### Why this is devastating

`train_hcf_roformer.py:320–334` admits QA-approved `other` bars into the real synth training pool.

`train_hcf_roformer.py:551–565` loads those records as individual supervised sources.

`train_hcf_roformer.py:423–437` splits shorter recordings into two halves and tiles them to form target and query audio.

Therefore, the model can receive a training example equivalent to:

\[
q=P+A
\]

\[
x=P+A+B+C
\]

\[
y_{\mathrm{target}}=P+A
\]

Where \(P\) is the sustained pad and \(A\) is the repeating arp.

You subsequently ask the network to perform:

\[
q_P \rightarrow P,\qquad q_A\rightarrow A
\]

on the very same musical material.

These are conflicting definitions of source identity.

Dropping same-song SURF pairs does not fix this. The contradiction exists inside an individual positive training target.

**This is the first thing I would fix.**

I cannot establish exactly how many times these six files were sampled during the historical optimization without a per-example training trace. I can establish that they are eligible supervised targets and contradict your stated objective.

---

## 1.3 The stereo inventory is materially different from the brief

I read both phrase files for all 665 regular patch records, all 336 unison records and all 94 vocal records.

I checked for exact equality of the decoded left and right sample sequences.

| Bank | Records | Both phrases exactly dual mono | Percentage |
|---|---:|---:|---:|
| Regular patches | 665 | 182 | 27.4% |
| Unison renders | 336 | 94 | 28.0% |
| Vocal bank | 94 | 94 | 100% |
| **Total** | **1,095** | **370** | **33.8%** |

All checked files were stored at 44.1 kHz with two channels.

That establishes the container format. It does not establish independent stereo information.

The vocal result is especially important. `build_vocal_bank.py:68–72` explicitly duplicates mono recordings into two channels.

The regular bank also contains 406 of 1,330 phrase files whose side energy is more than 40 dB below their mid energy.

### Should you throw these recordings away?

No.

A centered mono synth is realistic and valuable training material. It should be represented accurately in the data model.

I would add:

```python
native_channels
exact_dual_mono
mid_side_ratio_db
coherence_by_band
stereo_fx_applied
stereo_provenance
```

Then explicitly balance spatial regimes.

The present inventory cannot independently support the claim that the network has learned general spatial separation from hundreds of naturally diverse stereo instruments.

---

## 1.4 Your MIDI inventory also needs reinterpretation

I verified:

| Quantity | Actual result |
|---|---:|
| MIDI files in `midis/` | 378 |
| Regular patch IDs resolving to MIDI | 352 |
| Regular train patches with MIDI | 309 / 590 |
| Regular validation patches with MIDI | 43 / 75 |
| Shared unison MIDI files | 5 |
| Other MIDI files not matched by the regular ID lookup | 21 |
| Unique patch IDs represented by 336 unison records | 235 |

`train_bridge_flow.py:102–121` correctly resolves regular patch and regime-level MIDI paths.

The important distinction is that your 336 unison renders use **five shared musical templates**.

You have substantial timbral variation but very limited independent compositional variation for the exact collisions that matter most.

I also reproduced the crisp-pair filtering:

| Split | Shared patch IDs | Pass phrase A | Also pass phrase B |
|---|---:|---:|---:|
| Training | 55 | 26 | 23 |
| Validation | 13 | 6 | 5 |

The current filter checks only the first four seconds of phrase A at `train_bridge_flow.py:384–399`. Training subsequently randomly chooses phrase A or B.

Even your small clean subset is slightly less consistent than the manifest summary implies.

---

## 1.5 *Rose Quartz* is training-excluded, but its blind status is compromised

I found no *Rose Quartz* entry in the current 48-song corpus manifest. I also found no regular/unison patch-ID overlap across the training and validation splits.

However, `pretrain_timbre_encoder.py:296` contains:

```python
score = i1 + 0.5 * v1 + 50.0 * rq.get("margin", 0.0)
```

This score controls checkpoint selection.

The saved `timbre_encoder_pretrained.pt` contains:

| Metric | Value |
|---|---:|
| Instrument Top-1 | 100% |
| Vocal Top-1 | 15% |
| Same chime cosine | 0.585 |
| Different pluck/chime cosine | 0.636 |
| Aggregate RQ margin | 0.548 |

The chime comparisons were already problematic at the timbre-pretraining stage. One of the supposed chime excerpts is also from the mixed outro section.

I verified that all six parameter tensors of the saved contrastive projection head remain exactly equal between the pretrained checkpoint and the current Phase 2.3b checkpoint, while upstream encoder parameters have changed.

That creates two issues:

1. *Rose Quartz* has influenced model development and upstream checkpoint selection.
2. Your discovery embedding uses a projection trained against an earlier version of its input representation.

The current Phase-2 checkpoint score itself does exclude the RQ results, which is appropriate.

**I would formally designate *Rose Quartz* a permanent development benchmark and establish a new untouched commercial test set.**

---

# 2. Day 1 → today — what went wrong architecturally

## 2.1 You have three different problems mixed together

The project currently treats the following steps as if success at one implies success at the others:

1. Discovering the number of sources.
2. Determining which notes and acoustic events belong to each source.
3. Reconstructing clean stereo waveforms for those assigned events.

These problems have different mathematical requirements.

A perfect waveform reconstruction constraint cannot discover the correct number of instruments.

A distinct query embedding cannot prove that the decoder assigns notes correctly.

A plausible transcription cannot establish that all the notes belong to one instrument.

Your current system places most of its capacity in step three. The difficult unsolved portion lies heavily in steps one and two.

### The fundamental identifiability problem

Suppose:

\[
x(t)=p(t)+a(t)
\]

For any signal \(d(t)\):

\[
p'(t)=p(t)+d(t)
\]

\[
a'(t)=a(t)-d(t)
\]

Then:

\[
p'(t)+a'(t)=x(t)
\]

There are infinitely many conserving decompositions.

Even with stereo, if two sources have identical spatial mixing, synchronized performances, identical synthesis and no independent evidence anywhere in the song, their original DAW grouping can be unidentifiable.

Your transformations can introduce useful representations and inductive biases. They cannot create observations that were never recorded.

The product should distinguish:

- Independently identifiable sources.
- Likely separable sources.
- Ambiguous same-instrument articulations.
- Inseparable shared components.
- Reconstructed or synthesized content.
- Shared effects and unresolved residuals.

This distinction is essential if users expect original editable instrument performances.

---

## 2.2 Banquet got one important thing right that HCF partially abandoned

The original Banquet inference loop independently estimates each query-conditioned source.

See `model_universal_banquet.py:508–582`.

It lacks a strong global mechanism for reconciling overlapping explanations. Greedy peeling was therefore vulnerable to cumulative subtraction errors.

Moving toward joint slots was justified.

However, the v3 training objective explicitly supervised differential separation:

```python
l_diff = self._single_loss(
    est0 - est1,
    tgt0 - tgt1
)
```

`train_universal_v3.py:459–472`.

This asks the network to retain the information that differentiates two sources.

The current Phase-2 objective primarily evaluates individual reconstructions, global correlation, gates and waveform consistency.

I would restore a pairwise differential objective for difficult collisions.

For sources \(i,j\):

\[
L_{\mathrm{diff}}=
\left\|
(\hat s_i-\hat s_j)-(s_i-s_j)
\right\|_{\mathrm{MRSTFT}}
\]

Where the loss includes time-domain differences and complex spectral differences.

This is especially relevant for same-patch separation.

---

## 2.3 The backbone already has cross-attention, but its identity representation is insufficiently local

The backbone is more sophisticated than a simple additive query vector.

`model_hcf_roformer.py:285–330` implements:

- Query-to-TF attention.
- Competitive softmax over slots.
- Normalized feature gathering.
- GRU slot updates.
- Cross-slot self-attention.
- Query-anchor reinjection.
- Slot-to-TF broadcasting.

The important equations are approximately:

\[
\alpha_{kn}=
\operatorname{softmax}_k
\left(
\frac{q_k^\top K_n}{\sqrt D}
\right)
\]

\[
u_k=
\frac{\sum_n\alpha_{kn}V_n}
{\sum_n\alpha_{kn}+\epsilon}
\]

followed by:

\[
s_k\leftarrow
s_k+0.35\sigma(g_k)(a_k-s_k)
\]

That architecture can represent source competition.

The problem is **what the slots are competing over and what information survives the query encoding**.

### Four structural weaknesses

#### A. A query becomes one globally pooled timbre vector

`model_universal_banquet.py:162–222` constructs the mel features and then pools through attention-weighted mean and standard deviation.

It produces a 768-dimensional summary.

That is useful for describing an instrumental sound overall. It discards explicit correspondence between:

- Individual notes.
- Specific harmonic trajectories.
- Relative attack timing.
- Repeating articulation patterns.
- Frequency-dependent stereo behavior.
- Particular partial decay curves.

The cortical and spatial additions restore some information, but the backbone query remains globally compressed.

#### B. Your spatial query information loses its frequency address before reaching the backbone

`model_bridge_flow.py:980–984` does:

```python
mu = q_phys_q.mean(dim=2)
sd = q_phys_q.std(dim=2, unbiased=False)
```

The 48 frequency-addressed query tokens become a mean and standard deviation before entering the backbone.

Consider two sounds:

- A wide upper-register chime with a centered lower body.
- A centered upper-register pluck with a wide lower body.

Their pooled statistics can be similar even though their frequency-specific stereo signatures differ substantially.

You retain frequency-addressed information in the bridge, which arrives after the preliminary waveform allocation.

#### C. Slot ownership is coarser than your claimed full-bin separation

The mask decoder outputs individual complex masks per bin.

The ownership and gating mechanisms operate at 48 bands.

`model_hcf_roformer.py:58–66` defines:

| Frequency region | Bins per band | Approximate bandwidth |
|---|---:|---:|
| Below 344 Hz | 2 | 43 Hz |
| 344–861 Hz | 3 | 65 Hz |
| 861–1,722 Hz | 5 | 108 Hz |
| 1.72–2.88 kHz | 9 | 194 Hz |
| 2.88–4.95 kHz | 16 | 345 Hz |
| 4.95–8.40 kHz | 32 | 689 Hz |
| 8.40–13.9 kHz | 64 | 1,378 Hz |
| Above 13.9 kHz | 126–127 | Approximately 2.7 kHz |

A chime partial and a pluck partial can be hundreds of Hz apart while sharing the same ownership signal.

`model_hcf_roformer.py:440–457` broadcasts one activity gate to every bin in the band.

`model_bridge_flow.py:849–865` likewise broadcasts the eight cortical basis-routing coefficients across the band.

Your architecture has full-bin output resolution with considerably coarser decision resolution.

#### D. Normalized slot gathering hides how much evidence the source actually possesses

An uncertain slot with low ownership receives a normalized average of the locations it partially attends to.

That average can still resemble the dominant source.

I would give each slot additional evidence such as:

\[
m_k=\sum_n\alpha_{kn}E_n
\]

alongside support duration, ownership entropy, active partial count, onset consistency and peak-specific evidence.

That helps distinguish weak-but-distinct ownership from diffuse contamination.

---

## 2.4 Your training augmentation can teach the network to ignore the very differences you need

`train_hcf_roformer.py:52–91` deliberately transforms queries using:

- Low-pass filtering down to 450 Hz.
- High-pass filtering.
- Pitch and speed changes.
- Tiling of resampled queries.

The intended motivation is reasonable. A synth opening its filter should remain the same instrument.

However, you also require the network to distinguish a bright chime from a darker pluck with closely related rhythmic structure.

These objectives can conflict.

Likewise, `train_universal_v3.py:175–227` applies:

- Shared query/target panning.
- Random stereo-width changes.
- Query speed changes.
- Query FX drift.
- Occasional channel swapping.

The network is incentivized to learn invariance to frequency registration, brightness, timing and spatial differences.

Those are precisely the dimensions your new depth proposal intends to exploit.

### Recommended correction

Separate conditioning into two explicitly modeled components:

\[
q_k=
\left(
q_k^{\mathrm{identity}},
q_k^{\mathrm{performance}}
\right)
\]

Identity features should tolerate moderate changes in pitch, brightness, dynamics and recording conditions.

Performance features should retain articulation, rhythm, register, onset shape, stereo behavior and modulation.

Train both with independently controlled interventions.

A shared patch playing two musical roles must remain distinguishable even when the identity embeddings are nearly equal.

---

# 3. The Bridge-Flow mathematical autopsy

## 3.1 The current model cannot synthesize completely cancelled partials

This is the most important mathematical contradiction in the architecture.

The backbone produces estimates of the form:

\[
S_{k,0}=M_kX
\]

with complex-valued masks and a mixture-consistency correction.

Your temporal-median basis produces:

\[
X_s=mX,\qquad X_a=(1-m)X
\]

The bridge update at `model_bridge_flow.py:877–888` has the form:

\[
v_k=g_k
\left[
A_kS_{k,\tau}
+B_kX
+C_kX_s
+D_kX_a
\right]
\]

Substitution gives:

\[
v_k=g_k
\left[
A_kS_{k,\tau}
+
\left(B_k+C_km+D_k(1-m)\right)X
\right]
\]

The update contains no independent complex excitation.

At a time-frequency coefficient where all initial source estimates and the mixture coefficient equal zero:

\[
X=0,\quad S_{k,0}=0
\]

therefore:

\[
v_k=0
\]

and subsequent integration remains zero.

Your harmonic canceller also constructs its corrections from existing source coefficients and the mixture.

The zero-sum projection does not change this conclusion.

**The advertised generative recovery of completely missing coefficients is mathematically unavailable in the current representation.**

The current bridge can improve imperfect masks, rotate complex phase, redistribute energy and sharpen estimates. Those capabilities are useful.

Recovering missing source content requires an additional signal basis, for example:

- Neighboring-frame complex prediction.
- Neighboring-frequency complex prediction.
- Phase-propagated sinusoidal components.
- A learned complex residual independent of local mixture magnitude.
- A waveform-domain synthesis residual.
- A conditional stochastic generative prior.

A practical extension:

\[
v_k^{raw}=
g_k\left[
A_kS_k+B_kX+
\sum_{\Delta f,\Delta t}
C_{k,\Delta f,\Delta t}
X_{f+\Delta f,t+\Delta t}
+
R_k
\right]
\]

with \(R_k\) produced from local context, pitch and phase trajectories.

Then enforce the zero-sum constraint across source updates.

That would give the model a mechanism to recover evidence missing from a particular coefficient.

---

## 3.2 Your flow-matching loss is substantially redundant with endpoint reconstruction

At `model_bridge_flow.py:1189–1194`:

```python
fm_target_v = S_gt - S_hc.detach()
fm_pred_v = sum(traj_vels) / float(len(traj_vels))
```

Your Euler integration is:

\[
S_1=S_{\mathrm{hc}}+
\frac{1}{N}\sum_{i=1}^{N}v_i
\]

Consequently:

\[
\bar v-(S_{\mathrm{gt}}-S_{\mathrm{hc}})
=
S_1-S_{\mathrm{gt}}
\]

Numerically, the current flow residual equals the final complex-STFT reconstruction error. The detach changes the gradient path into the starting state, but the target remains endpoint-equivalent.

The method is a learned, unrolled residual correction network with time conditioning.

That is a defensible architecture. The current training objective does not establish conditional flow matching in the conventional sense of regressing a velocity field along sampled probability paths, as described in [Flow Matching for Generative Modeling](https://arxiv.org/abs/2210.02747).

### What I would do

For the next short run, retain the two-step deterministic refinement.

Stop treating generative flow matching as an experimentally established benefit.

Compare it against:

1. A single residual correction block.
2. Two unrolled residual blocks.
3. A genuine interpolated-state velocity objective.

A genuine deterministic bridge experiment would sample:

\[
\tau\sim U(0,1)
\]

\[
S_\tau=(1-\tau)S_{\mathrm{hc}}+\tau S_{\mathrm{gt}}
\]

\[
L_v=\left\|
v_\theta(S_\tau,\tau)-
(S_{\mathrm{gt}}-S_{\mathrm{hc}})
\right\|
\]

A probabilistic extension should introduce a projected noise path and train its corresponding velocity correctly.

There is no reason to spend significant GPU time on that until the source-assignment problem improves.

---

## 3.3 Your collision-weighting formula has a hidden degeneracy

This is another serious mathematical issue.

`train_bridge_flow.py:1018–1023` computes:

\[
w_{\mathrm{coll}}
=
1+1.5\operatorname{clip}
\left(
\frac{\sum_k|v_k^*|}
{\max_k|v_k^*|}-1,\ 0,\ 1
\right)
\]

For a mixture-consistent target and starting estimate:

\[
\sum_kv_k^*=0
\]

By the triangle inequality:

\[
\max_k|v_k^*|
\leq
\sum_{j\ne k_{\max}}|v_j^*|
\]

Therefore:

\[
\frac{\sum_k|v_k^*|}{\max_k|v_k^*|}
\geq2
\]

for nonzero conserving corrections.

The resulting weight is effectively saturated at:

\[
w_{\mathrm{coll}}\approx2.5
\]

across conserving corrections.

The numerical epsilon also pushes nominally zero regions toward saturation.

**Your purported collision weighting largely fails to distinguish collision regions.**

Instead, compute collision confidence from ground-truth source energies:

\[
p_k=
\frac{|S_k|^2}
{\sum_j|S_j|^2+\epsilon}
\]

\[
c=1-\sum_kp_k^2
\]

Or use a top-two overlap measure:

\[
c=
\frac{2\sqrt{P_{(1)}P_{(2)}}}
{P_{(1)}+P_{(2)}+\epsilon}
\]

Apply an absolute energy floor so silent coefficients do not dominate.

This is a considerably higher-priority correction than another bridge architecture revision.

---

## 3.4 The active-slot gate choke is real, but the proposed explanation is incomplete

Your identified equations are correct.

At `model_bridge_flow.py:847–858`:

\[
a_k=
\min\left(1,\frac{\overline g_k}{0.08}\right)^2
\]

\[
g_k^{eff}=a_k(0.15+0.85g_k)
\]

At lines 895–904:

\[
w_k=
\frac{(g_k^{eff})^2}
{\sum_j(g_j^{eff})^2}
\]

For two fully alive slots with gates 0.90 and 0.15:

\[
g_P^{eff}=0.915
\]

\[
g_A^{eff}=0.2775
\]

The projection weights become roughly 91.6% and 8.4%.

However, the projection is:

\[
v_k'=v_k-w_k\sum_jv_j
\]

The weight controls how much of the aggregate constraint correction gets assigned to each slot. It is not the fraction of useful velocity the slot is allowed to retain.

For two slots:

\[
v_A'=(1-w_A)v_A-w_Av_P
\]

A small \(w_A\) can preserve most of the arp's own raw correction. It simultaneously limits how much correction can arrive from the other slot through projection.

These effects deserve independent testing.

### I tested the proposed change

I ran an inference-only intervention that replaced local bridge gates with unity for slots whose mean gates already exceeded the alive threshold.

This removed the local choke and equalized projection weighting for those alive slots, while leaving the backbone predictions untouched.

#### *Freelance*, 110–116 seconds

| Configuration | Pad energy / mixture | Arp energy / mixture | REST energy / mixture | Waveform correlation |
|---|---:|---:|---:|---:|
| Raw queries | 55.2% | 9.65% | 0.82% | 0.444 |
| Peak-normalized queries | 45.0% | 14.2% | 1.72% | 0.407 |
| Normalized + uniform alive bridge gates | 25.6% | 20.8% | 5.79% | 0.361 |

These percentages use the mixture's energy as denominator. The brief's values use a different normalization.

The intervention improves the local correlation diagnostic, but increases REST energy substantially.

#### Identical supervised SameSynth validation mixtures

| Configuration | ΔSI-SDR | Pad ΔSI-SDR | Arp ΔSI-SDR | WCorr | Mean inactive output RMS |
|---|---:|---:|---:|---:|---:|
| Step 1000 unchanged | **+1.96** | **+1.76** | +2.17 | **0.470** | **−52.7 dB** |
| Uniform alive bridge | +1.29 | +0.05 | **+2.53** | 0.552 | −49.5 dB |

This is a clear warning against deploying the gate removal as a universal zero-retrain fix.

It improved arp recovery while damaging pad recovery and inactive-slot suppression.

### Better approach

Train separate mechanisms for:

- Global source existence.
- Local source activity.
- Correction magnitude.
- Projection uncertainty.

For example:

\[
v_k^{raw}=a_k\,r_\theta(\cdots)
\]

\[
v_k=v_k^{raw}-
\frac{\sigma_k^2}
{\sum_j\sigma_j^2+\epsilon}
\sum_jv_j^{raw}
\]

Here \(\sigma_k^2\) represents predicted uncertainty in the correction, trained separately.

And `slot_alive` cannot guarantee −78 dB silence. Its current implementation is a continuous gain derived from predicted gates, with no such mathematical guarantee.

---

## 3.5 The alleged double-zero saddle is overstated

Several layers are indeed zero initialized.

- `model_bridge_flow.py:133–136`
- `model_bridge_flow.py:636–637`
- `model_bridge_flow.py:659–661`
- `model_bridge_flow.py:960–961`
- `model_bridge_flow.py:977–978`

But these are residual branches connected to existing nonzero paths.

For example:

\[
b=W_{\mathrm{basis}}h
\]

At \(W_{\mathrm{basis}}=0\):

\[
\frac{\partial L}{\partial W_{\mathrm{basis}}}
=
\frac{\partial L}{\partial b}h^\top
\]

If \(h\) is nonzero, the basis decoder can receive a gradient immediately.

The preceding residual encoder may have delayed gradients through that particular path, but it also participates in established pathways.

Therefore, the entire system is not necessarily trapped in a zero-times-zero saddle.

### My intervention results

I individually perturbed the current checkpoint's conditioning pathways.

| Intervention on normalized *Freelance* queries | Final WCorr | Interpretation |
|---|---:|---|
| Unchanged | 0.407 | Baseline |
| Swap only sustained scalar priors | 0.407 | Almost no causal influence |
| Swap complete cortical query outputs | 0.467 | Some useful cortical conditioning |
| Swap timbre embeddings only | 0.675 | Strong global identity dependence |
| Swap spatial/Shtuka query outputs only | 0.579 | Important bridge conditioning |
| Disable basis decoder | 0.513 | Basis decoder already contributes substantially |
| Suppress MIDI logits | 0.403 | Little measurable benefit from MIDI on this example |

These are targeted, counterfactual interventions on one six-second excerpt. They do not establish population-wide effects.

They do establish that the basis decoder is functional despite its small weight norm.

**A weight norm of 0.1398 is insufficient evidence of a dead branch.**

I would measure output contributions, gradient norms, feature interventions and validation deltas before adding a skip connection.

---

# 4. Loss-function problems

## 4.1 The cortical loss does not directly supervise articulation separation

`train_bridge_flow.py:918–924` evaluates:

\[
L_c=
|\log(1+4m|\hat S|)-\log(1+4m|S|)|
\]

\[
+
|\log(1+4(1-m)|\hat S|)
-\log(1+4(1-m)|S|)|
\]

The same mixture-derived sustained mask \(m\) is applied to both prediction and target.

This is effectively a weighted magnitude-reconstruction objective.

It does not directly require that the predicted pad reproduce the target pad's modulation profile or that the predicted arp reconstruct the target arp's full attack/decay behavior.

A more useful loss independently analyzes predicted and target sources:

\[
L_{\mathrm{mod}}=
\sum_{k,f,r}
w_{kfr}
\left|
\mathcal M_r(E(\hat S_k))
-
\mathcal M_r(E(S_k))
\right|
\]

Include complex modulation coefficients where timing alignment matters.

Also supervise:

- Onset-envelope shape.
- Sustained-trough retention.
- Decay slope.
- Modulation power distribution.
- Inter-partial modulation phase.
- Source-specific modulation depth.

---

## 4.2 Your orthogonality objective is a weak proxy for separation

`train_bridge_flow.py:928–947` penalizes predicted waveform correlation exceeding target correlation by 0.02.

The target-relative formulation is sensible as a guardrail.

The broader project treats a low absolute waveform correlation as evidence of successful instrument separation.

That is dangerous.

If you assign every other frequency bin to alternating outputs, you can obtain very low correlation while producing two unusable, fragmented instruments.

The same applies to sharp temporal masks.

I verified this directly using your analytical basis.

### Current SameSynth validation, identical eight examples

The following DSP results assume the correct sustained/staccato source-role ordering is already known.

| Median kernel | Wiener exponent | Mean ΔSI-SDR | WCorr |
|---:|---:|---:|---:|
| 23 | 1.0 | +3.08 | 0.490 |
| 23 | 2.5 | +2.45 | 0.260 |
| 23 | 5.0 | +1.87 | 0.165 |
| 45 | 1.0 | **+3.53** | 0.481 |
| 45 | 2.5 | +3.05 | 0.253 |
| 45 | 5.0 | +2.53 | **0.160** |
| 89 | 1.0 | +3.35 | 0.494 |
| 89 | 2.5 | +3.01 | 0.261 |
| 89 | 5.0 | +2.58 | 0.168 |
| Current neural model | — | +1.96 | 0.470 |

This is one of the most important experimental findings in the audit.

Increasing the Wiener exponent substantially improves waveform orthogonality while reducing reference-based separation quality.

On the real *Freelance* clip, the analytical 45-frame basis gave:

| Exponent | WCorr |
|---:|---:|
| 1.0 | 0.597 |
| 2.5 | 0.317 |
| 5.0 | 0.195 |

You could continue sharpening toward 0.15 and potentially make the audio worse.

**Keep WCorr as a collapse diagnostic. Remove its status as the primary definition of successful separation.**

---

## 4.3 The gate-training objective can actively suppress quiet sources

`train_hcf_roformer.py:1105–1116` computes target gate activity from:

\[
r=\frac{A_{\mathrm{target}}}
{A_{\mathrm{mixture}}+10^{-4}}
\]

\[
g^*=\operatorname{clip}
\left(
\frac{r-0.06}{0.22},0,1
\right)
\]

The contribution becomes zero below a local amplitude ratio of approximately −24.4 dB.

It reaches full activity near −11.1 dB.

The gate loss then receives coefficient 12 at line 1147.

There are three problems:

1. A perceptually identifiable quiet source can receive a near-zero gate target.
2. Destructive interference can make the mixture amplitude a misleading denominator.
3. The same predicted gate influences mask amplitude, backbone consistency allocation and bridge correction.

This creates a strong feedback loop.

A missed quiet source can be repeatedly discouraged from recovering.

### Recommended gate target

Use independent source-presence and relative-ownership targets.

For activity:

\[
a_k^*=
\sigma\left(
\frac{10\log_{10}(P_k+\epsilon)-T_f}
{\beta}
\right)
\]

For ownership:

\[
p_k^*=
\frac{P_k^\gamma}
{\sum_jP_j^\gamma+\epsilon}
\]

Where \(T_f\) is a frequency-aware audibility threshold relative to local context and \(\gamma\) controls sharpness.

Train the two quantities separately.

---

## 4.4 Quiet-source spectral loss needs explicit source normalization

`train_hcf_roformer.py:1020–1039` combines scale-sensitive L1-SNR with complex and log-magnitude spectral error.

The scale-sensitive component helps. The spectral component still permits loud harmonics and broadband errors to dominate.

For the chime problem, introduce:

\[
L_{\mathrm{relative}}=
\frac{1}{K}
\sum_k
\frac{
\sum_{f,t}w_{kft}
|\hat S_{kft}-S_{kft}|
}{
\sum_{f,t}w_{kft}|S_{kft}|+\epsilon
}
\]

Construct \(w\) from:

- Target partial support.
- Perceptual frequency weighting.
- Local masking.
- Relative source weakness.
- Transient importance.
- Ground-truth overlap.

Avoid a universal instruction to boost all frequencies above 3.5 kHz. That would encourage the model to remove legitimate brightness from plucks and vocal consonants.

---

## 4.5 Shared nonlinear processing needs an explicit target definition

`train_bridge_flow.py:788–805` applies shared reverb, nonlinear glue and compression.

Shared linear processing is compatible with additive source targets.

For a nonlinear processor \(F\):

\[
F(s_1+s_2)\neq F(s_1)+F(s_2)
\]

Your system must choose how nonlinear interaction products are attributed.

The same issue exists in commercial records containing:

- Bus compression.
- Saturation.
- Shared delay returns.
- Reverb sends.
- Sidechain pumping.
- Master clipping.
- Stage-1 separation artifacts.

I would maintain explicit output categories for shared effects and unresolved interaction energy.

Forcing every interaction into one of the musical stems can introduce persistent contamination while improving conservation.

---

# 5. MIDI — the largest gap between your current metrics and your product

## 5.1 The saved results are much weaker than the Gate #14 results suggest

The step-1000 training log contains:

| Regime | Frame precision | Frame F1 | Onset F1 |
|---|---:|---:|---:|
| Mixed | 0.314 | 0.178 | 0.159 |
| Unison | 0.412 | 0.421 | 0.369 |
| Pad + Arp | 0.535 | 0.509 | 0.329 |
| SameSynth | 0.358 | 0.331 | 0.261 |

The native MIDI head is not yet reliable enough for the editable-track product.

I counted actual note-on events in the exported native MIDI files.

| Song / slot | Native MIDI notes | Basic Pitch audit notes |
|---|---:|---:|
| Freelance slot 01 | 14 | 2 |
| Freelance slot 02 | 3 | 45 |
| **Freelance slot 03** | **12** | **273** |
| Rose Quartz slot 01 | 495 | 1,319 |
| Rose Quartz slot 02 | 301 | 961 |
| Rose Quartz slot 03 | 762 | 821 |
| Rose Quartz slot 04 | 154 | 1,153 |
| Rose Quartz slot 05 | 221 | 240 |

These differences do not establish which transcription is correct. They reveal that the two systems frequently disagree dramatically.

The *Freelance* dominant slot illustrates the problem particularly well. Ten of its twelve native notes are MIDI pitch 64.

---

## 5.2 Both unsplit inputs pass Gate #14

From the actual saved reports:

| Completely unsplit input | Notes | Minor-second clashes | Maximum polyphony | Gate #14 |
|---|---:|---:|---:|---|
| Freelance | 429 | 1 | 4 | PASS |
| Rose Quartz | 3,276 | 12 | 7 | PASS |

This immediately disproves the proposition that Gate #14 measures single-instrument purity.

The implementation at `hcf_separate_song.py:953–962` passes a transcription when:

```python
m2 <= max(6, int(0.05 * n_tot))
and mx <= 10
```

Consequences:

- An empty MIDI file can pass.
- A severely under-transcribed file can pass.
- Two rhythmically synchronized instruments can pass.
- Several harmonically compatible instruments can pass.
- A legitimate chromatic chord can fail.

The reported H3 precision is also excluded from the pass condition.

Keep Gate #14 as a musical sanity check.

Introduce a separate instrument-and-note ownership benchmark.

---

## 5.3 The MIDI head transcribes the preliminary separation

`model_bridge_flow.py:1154–1163` runs the MIDI head on \(S_0\), before harmonic cancellation and bridge refinement.

`model_bridge_flow.py:1185–1187` passes detached pitch and onset predictions into the supervised bridge trajectory.

The final source waveform can improve while the exported MIDI remains based on the earlier, more contaminated source estimate.

That is a direct architectural mismatch.

### Immediate experiment

Run:

\[
S_0\rightarrow M_0\rightarrow S_1\rightarrow M_1
\]

where \(M_1\) is recomputed from the final refined audio.

Compare:

- Original native MIDI.
- Native MIDI recomputed using refined STFT.
- Basic Pitch on refined audio.
- Consensus notes.
- Confidence-weighted transcription.

The second MIDI pass will have a distribution mismatch with its existing training inputs. Measure that before relying on it.

The next training run should explicitly supervise both \(M_0\) and \(M_1\).

---

## 5.4 Your MIDI-alignment self-test does not prove exact alignment

`train_bridge_flow.py:1384–1437` tests three selected excerpts.

It counts a match when any of the first three expected harmonic bins exceeds a spectral percentile threshold.

This does not prove:

- Accurate onset locations.
- Accurate offsets.
- Correct tuning.
- Correct octave assignment.
- Correct simultaneous repeated pitches.
- Proper pedal behavior.
- Absence of missing notes.
- Accurate alignment for all engines.
- Correct effects-tail treatment.

A strong chord containing the expected harmonic can pass even if the particular target note is misplaced.

Additionally, the MIDI parser at lines 66–89 tracks active notes by pitch alone. It does not distinguish channel, sustain-pedal state or multiple overlapping voices on the same pitch.

Your current 72-pitch output also covers MIDI 24–95 only. The existing Basic Pitch audit reaches MIDI 101 on the unsplit *Rose Quartz* input.

### Required MIDI benchmark

Measure:

- Note onset precision, recall and F1.
- Note offset-aware F1.
- Framewise multipitch F1.
- Source-attributed note F1.
- Same-pitch cross-source confusion.
- Duplicate note rate across separated tracks.
- Pitch-bend and vibrato errors.
- Velocity validity.
- Note count bias.
- False notes during inactive intervals.
- Edit-and-resynthesize consistency.

Most importantly:

> If the user deletes one arp note, does the corresponding pad sustain survive?

That is closer to the actual product requirement than any existing aggregate metric.

---

# 6. Evaluation and full-song inference bugs

## 6.1 Your reconstruction figures describe internal buffers

`hcf_separate_song.py:775–808` writes both input and output as PCM-16 and computes reconstruction error on the higher-precision in-memory arrays.

I read the actual exported WAVs back, summed all stems including REST, and measured the reconstruction error.

| Song | Reported internal null | Actual saved-file null | Error relative to input |
|---|---:|---:|---:|
| Freelance | −165.4 dB | −87.19 dBFS | −55.13 dB |
| Rose Quartz | −162.5 dB | −80.63 dBFS | −50.67 dB |

These saved files fail your stated −100 dB target.

### Fix

Use floating-point WAV for internal handoff:

```python
sf.write(path, wav, MODEL_FS, subtype="FLOAT")
```

Then re-read the emitted files and measure:

\[
N_{\mathrm{rel}}=
20\log_{10}
\frac{\|x-\sum_k\hat s_k\|_2}
{\|x\|_2+\epsilon}
\]

Report absolute and relative null independently.

If strict integer-domain bit-exact reconstruction is required, quantize the non-REST stems first and compute the final residual in a sufficiently wide integer accumulator, with explicit overflow handling.

Floating-point conservation to a tolerance and bit-exact integer reconstruction are different contracts.

---

## 6.2 Your overlap-add procedure loses edge samples

`model_bridge_flow.py:1277–1293` uses:

```python
win = np.hanning(chunk_n)
```

The first and last samples of this window equal zero.

With no outside padding, the first and last song samples receive zero reconstruction weight.

`w_safe = np.maximum(w_sum, 1e-6)` also changes reconstruction in the extreme edge region.

Additionally, `model_bridge_flow.py:1302–1304` skips sufficiently quiet segments.

The saved probe log itself reports a reconstruction null of only −80.0 dB.

### Fix

- Pad both ends before overlap-add.
- Use a nonzero boundary strategy or a correctly paired analysis/synthesis window.
- Crop back after normalization.
- Route skipped quiet input into REST.
- Verify final consistency after overlap-add.
- Add impulse, constant-signal and non-silent-boundary tests.

---

## 6.3 Your energy percentages are not source probabilities

The two reported energy-share sums are 72.7% and 78.5%.

For additive estimates:

\[
\|x\|^2=
\sum_k\|\hat s_k\|^2+
2\sum_{i<j}\langle\hat s_i,\hat s_j\rangle
\]

Thus, a source-energy sum below 100% indicates positive aggregate cross terms.

It does not mean energy disappeared.

A source's apparent share also cannot be read as its recall or as the percentage of an instrument successfully recovered.

Report:

- Individual energy relative to the mixture.
- Energy relative to the sum of source energies.
- Cross-term energy.
- Local coherent leakage.
- Reference-based recall where available.

---

## 6.4 Consolidation can destroy the correct source hypothesis

`hcf_separate_song.py:310–315` declares twins under rules including:

```python
wc >= 0.50
```

The logic at lines 494–519 then removes a query and reruns the separator.

This is a particularly damaging failure mode.

A network that mistakenly duplicates part of two distinct sources produces high correlation. Your controller interprets the model's mistake as evidence that the two instruments were never distinct.

The system then deletes the source hypothesis needed to correct the mistake.

The final *Freelance* report confirms that the retained dominant `slot_03` is anchored at **62–66 seconds**, sourced from `auto_round2_from_rest`.

It is no longer the original 198–202 second sustained anchor.

I would change consolidation into a reversible hypothesis-management system.

A merge should require evidence that:

1. The queries represent the same acoustic identity.
2. They have compatible spectral and modulation signatures.
3. They lack independently supported notes or partials.
4. Removing one does not worsen a held-out reconstruction or ownership criterion.
5. Separate-source evidence fails across multiple sections.

High output correlation alone should trigger investigation or a local correction pass.

---

## 6.5 The dual-layer acceptance test rejects quiet genuine instruments

`hcf_separate_song.py:670` requires:

```python
sh_a >= 2.5
and sh_b >= 2.5
and act_a >= 3.0
and act_b >= 3.0
and abs(wc_ab) < 0.25
```

Your real *Rose Quartz* chime occupies approximately **0.60%** of full-song energy.

If that chime had to be discovered through this dual-layer branch, it would fail the energy criterion even if separation were excellent.

Further restrictions include:

- Parent slot must exceed 6% full-song energy, line 599.
- Dual-layer proposal threshold of −36 dB, `dual_layer_physics.py:444`.
- Candidate seed threshold of −44 dB, line 483.
- Purity audit ignores stems below 3%, `hcf_separate_song.py:825`.
- Active audit windows need to exceed another absolute RMS threshold, line 836.

You fixed one quiet-source threshold but several incompatible thresholds remain.

Replace global energy requirements with local audibility, recurrent event evidence and confidence.

---

## 6.6 The five-second audit does not cover every source or every sample

`hcf_separate_song.py:824–853` excludes:

- REST.
- Sources under 3% energy.
- Quiet windows.
- The incomplete final five-second interval.

The *Rose Quartz* chime is entirely excluded.

The analysis is useful, but it is not an exhaustive purity measurement.

I would report:

```text
total_windows
examined_windows
excluded_quiet_windows
excluded_partial_windows
audible_event_coverage
flagged_windows
unresolved_windows
```

A source with no evaluated windows must receive an `UNASSESSED` result.

---

## 6.7 The dual-layer detector has poor single-source specificity

I applied `analyze_dual_layer_physics` to the first five seconds of phrase A for every regular validation patch.

| Detector configuration | Flagged single-patch recordings |
|---|---:|
| Standard mode | 26 / 75 |
| Dominant-slot mode | 27 / 75 |

Standard mode flagged:

- 17 sustained-plus-staccato.
- 7 sustained-plus-staccato plus band independence.
- 2 independent register layers.

A VST patch can internally contain multiple oscillators or layered samples. From your production contract, a single rendered performance of a single patch is still a strong negative control for unwanted splitting.

The detector currently confuses one instrument's internal attack/body complexity with independent instruments.

The specialized bimodal detector's earlier 0/36 calibration cannot be generalized to the entire dual-layer detector.

---

## 6.8 Additional code-level issues

| Location | Finding | Correction |
|---|---|---|
| `model_bridge_flow.py:504,719–721` | Coherence approaches 1 in silent coefficients because epsilon is added to both numerator and denominator. | Use an energy-validity mask and suppress undefined coherence. |
| `model_bridge_flow.py:166–167` | A silent band can receive a high duty-cycle estimate due to the magnitude and quantile floors. | Explicitly mark silent bands invalid. |
| `model_bridge_flow.py:594` | Bridge phase-step calculation assumes hop = FFT/4. | Pass the actual configured hop. |
| `model_bridge_flow.py:665–679` | `S_hc` is passed to the velocity network but the original state is not explicitly used in its feature computation. | Incorporate displacement from the initial estimate or remove the unused argument. |
| `model_bridge_flow.py:927,1350–1367` | `bridge_sigma` is stored, while the current deterministic path does not use it. | Remove or implement the intended stochastic path. |
| `harmonic_cancellation.py:141` | Near-zero spectral energy can be classified as perfectly tonal. | Multiply tonal confidence by an energy-validity term. |
| `harmonic_cancellation.py:157` | Actual harmonic confidence threshold is 0.50, despite documentation describing 0.35. | Calibrate precision and recall and synchronize documentation. |
| `harmonic_cancellation.py:160–163` | REST receives harmonic support of one everywhere. | Prevent unverified REST harmonic superiority from controlling cancellation. |
| `harmonic_cancellation.py:257–262,301–310` | Equal harmonic predictions suppress harmonic advantage and exclusivity exactly where true unisons occur. | Add non-pitch evidence and partial-specific phase modeling. |
| `train_bridge_flow.py:1170–1226` | Resume restores weights but reconstructs the optimizer and scheduler. | Save optimizer, scheduler, RNG states, scaler if applicable and global step. |
| `train_bridge_flow.py:1241` | Fixed RNG seed restarts the data stream on continuation. | Resume RNG state or use deliberate independent sampling. |
| `train_bridge_flow.py:1319–1323` | Scheduler advances even after nonfinite-gradient optimizer skips. | Advance on successful optimizer steps. |
| `train_bridge_flow.py:1230–1237` | Checkpoint score ignores MIDI accuracy. | Include source-attributed note metrics and reference-based collision performance. |
| `train_bridge_flow.py:1375–1379` | Autopsy prefers any existing best checkpoint in the output directory. | Require run-specific metadata and checkpoint lineage. |
| `model_bridge_flow.py:1325` | MIDI overlap-add floors chunk positions to STFT-frame coordinates. | Use hop-aligned chunks or timestamp interpolation. |
| `hcf_separate_song.py:709` | `endswith("_stacc")` does not protect anchors named `dual_layer_stacc_seed`. | Use explicit structured anchor types. |
| `hcf_separate_song.py:696–752` | Native MIDI export depends on entering a successful self-clean refinement path. | Compute final native rolls unconditionally for Phase 2. |
| `hcf_separate_song.py:50–61,383–385` | Default checkpoint references earlier experiments and can fall back to Phase 1b. | Require explicit run configuration and fail visibly on a missing requested checkpoint. |
| `hcf_separate_song.py:903` | Reported maximum waveform correlation uses signed maximum. | Report maximum absolute correlation and strongest negative correlation separately. |

---

# 7. The 90° rotated multi-depth idea

## Verdict

**Yes, this is worth pursuing. I would make it the next major source-discovery and conditioning upgrade.**

I would reject the stronger claim that orthogonal depth axes automatically unfold overlapping instruments into disjoint, invertible source objects.

The idea has substantial scientific precedent. Multiresolution spectrotemporal analysis has long modeled acoustic structure along temporal-rate and spectral-scale dimensions. See [Chi, Ru and Shamma's multiresolution analysis](https://pubmed.ncbi.nlm.nih.gov/16158645/) and [spectrotemporal modulation analysis and synthesis](https://pubmed.ncbi.nlm.nih.gov/21568374/).

Your opportunity is to combine those representations with source-conditioned stereo separation and note ownership.

## 7.1 The architecture I would build

```text
                     Full stereo mixture
                              │
                  Complex multiresolution STFT
                              │
       ┌────────────┬─────────┴────────┬─────────────┐
       │            │                  │             │
    Rhythm       Timbre             Spatial       Envelope
   modulation    harmonicity       covariance    attack/decay
       │            │                  │             │
       └────────────┴─────────┬────────┴─────────────┘
                              │
                 Local acoustic event tokens
                              │
              Full-song recurrence and clustering
                              │
             Candidate instrument hypotheses
                              │
           Query-conditioned local source assignment
                              │
             Stereo reconstruction and refinement
                              │
               Note ownership and MIDI decoding
                              │
               Re-synthesis consistency checks
```

A conceptual 90° rotation becomes useful when it changes which relationships are easy for the algorithm to observe.

The important insight is that a source might not be isolated in a four-second waveform excerpt, but it may possess locally distinctive partial trajectories, envelope behavior or spatial covariance.

That is sufficient to seed a source hypothesis.

---

## 7.2 Rhythm depth — complex modulation analysis

Let:

\[
X_c(f,n)=\operatorname{STFT}(x_c)
\]

Define a stereo-energy envelope:

\[
E(f,n)=
\sqrt{
\frac{|X_L(f,n)|^2+|X_R(f,n)|^2}{2}
+\epsilon
}
\]

For a localized temporal window \(w_\ell\):

\[
M_\ell(f,n,\nu)=
\sum_m
w_\ell[m]E(f,n+m)
e^{-i2\pi\nu mH/F_s}
\]

Use multiscale windows.

| Window | Approximate rate resolution | Primary use |
|---|---:|---|
| 125–250 ms | 4–8 Hz | Attacks and short articulations |
| 500 ms | 2 Hz | Fast rhythmic activity |
| 1 s | 1 Hz | Note repetition and tremolo |
| 2 s | 0.5 Hz | Beat subdivisions |
| 4 s | 0.25 Hz | Phrase-level modulation |
| 8–16 s | 0.0625–0.125 Hz | Slow movement and stable rhythm estimation |

At 44.1 kHz with hop 512:

\[
F_{\mathrm{env}}=86.13\text{ Hz}
\]

\[
F_{\mathrm{Nyquist,env}}=43.07\text{ Hz}
\]

Consequently, 25 Hz modulation analysis is feasible with your current hop.

But a 0.2 Hz modulation has a five-second period. Reliable estimation needs longer context than your four-second training crop.

Use a long-context, lower-rate feature cache alongside the short high-resolution network.

### Tempo-conditioned processing

For estimated BPM \(b\):

\[
\nu_{\mathrm{beat}}=\frac b{60}
\]

\[
\nu_{16}=\frac{4b}{60}
\]

At 115 BPM:

\[
\nu_{\mathrm{beat}}\approx1.917\text{ Hz}
\]

\[
\nu_8\approx3.833\text{ Hz}
\]

\[
\nu_{16}\approx7.667\text{ Hz}
\]

Do not hardcode those values. Estimate a distribution over candidate rates and retain subdivisions, harmonics, triplets and swing.

Use modulation phase relative to the inferred rhythmic clock, because two sources can share a modulation frequency while having different beat positions.

### What I measured on *Freelance*

I analyzed sixteen-second excerpts of the actual input, using stereo STFT envelope modulation spectra.

| Interval | Strong observed modulation peaks |
|---|---|
| 59–75 s | 7.677, 2.871, 5.742, 3.807 Hz |
| 109–125 s | 3.807, 2.871, 7.677, 2.372 Hz |
| 176–192 s | 3.807, 7.677, 2.871, 5.742 Hz |
| 194–210 s, sustained outro | 3.807, 2.934, 4.868, 7.677 Hz |

Your predicted rhythmic rates are present.

But the supposedly isolated sustained outro also contains strong rhythmic modulation.

This is important. A sustained synthesizer can be rhythmically modulated by filter movement, sidechain compression, tremolo, phase beating, chorus or repeated note articulations.

A rhythm-rate threshold alone will remove some genuine pad material.

The solution is conditional modulation analysis combining pitch, partial grouping, envelope shape and stereo identity.

---

## 7.3 Can an invertible modulation filterbank separate the sources exactly?

The answer depends on where the transform is applied.

### Case A — transform of the magnitude envelope

The modulation STFT of an envelope can be inverted to recover that envelope if the analysis and synthesis conditions are satisfied.

However:

\[
|P+A|\neq|P|+|A|
\]

A modulation representation of mixture magnitude therefore does not generally equal the sum of the modulation representations of the source magnitudes.

Inverting masked envelope coefficients does not recover the original source carrier phases.

This is a critical limit of the naive proposal.

### Case B — transform of complex STFT coefficients

Define a demodulated coefficient:

\[
Z(f,n)=X(f,n)e^{-i\phi_f(n)}
\]

where \(\phi_f(n)\) models expected carrier phase progression.

Analyze complex \(Z\) with a second STFT along time:

\[
D(f,\tau,\nu)=\mathcal F_t\{w_\tau Z(f,\cdot)\}
\]

A linear, invertible transform satisfies:

\[
D(X)=\sum_kD(S_k)
\]

Partitioning with complementary masks:

\[
\sum_kW_k(f,\tau,\nu)=1
\]

allows a conserving reconstruction:

\[
\hat S_k=
\mathcal D^{-1}(W_kD)
\]

But this still does not guarantee correct ownership.

Complex modulation contains:

- Carrier detuning.
- Vibrato.
- Tremolo.
- Phase resets.
- Note transitions.
- Frequency drift.
- Oscillator beating.
- Envelope modulation.

A partial detuned by 7.7 Hz can appear at the same modulation frequency as the musical 16th-note pattern.

### My preferred implementation

Use two complementary paths.

**Analysis path**

- Log-envelope modulation.
- Complex modulation phase.
- Tempo-normalized rhythm features.
- Modulation coherence between related partials.

**Reconstruction path**

- Original stereo complex STFT.
- Source-conditioned covariance filtering.
- Complex masks.
- Local cross-frame and cross-bin prediction.
- Mixture projection.

I would initially use the modulation cube to infer ownership. I would add direct modulation-domain reconstruction only after an ablation demonstrates an advantage.

### Failure modes to explicitly test

- Pre-echo and post-echo from sharp modulation filtering.
- Temporal smearing at chord changes.
- Negative reconstructed envelopes.
- Incorrect phase after masking.
- Carrier detuning mistaken for modulation.
- Aliasing at the envelope sample rate.
- Slow-release tails incorrectly transferred into the pad.
- Sidechained pads classified as arps.
- Missing DC energy in the arp.
- Harmonic discontinuities between modulation windows.
- Inconsistent stereo masks.
- Boundary errors across six-second chunks.
- False source separation caused by tremolo.
- Frequency-dependent tempo variations resulting from different harmonic trajectories.

The modulation dimension is valuable. It is not a universally separating coordinate.

---

## 7.4 Timbre depth — pitch, spectral scale and harmonicity

Use log-frequency:

\[
u=\log_2(f/f_{\mathrm{ref}})
\]

A localized spectrotemporal modulation representation can be constructed as:

\[
C(u,t,\Omega,\nu)=
\mathcal F_{u,t}
\left[
w(u,t)\log(E(u,t)+\epsilon)
\right]
\]

Where:

- \(\Omega\) measures cycles per octave.
- \(\nu\) measures temporal modulation rate.
- The sign relationship captures upward or downward spectrotemporal motion.

This is useful for distinguishing:

- Smooth spectral envelopes.
- Dense harmonic series.
- Sparse metallic partials.
- Noisy attacks.
- Filter sweeps.
- Vibrato trajectories.
- Broadband versus narrowband transients.

### Harmonicity must be conditioned on a pitch hypothesis

For a candidate fundamental \(f_0\):

\[
d_h(f,f_0)=
\min_{h\in\mathbb N}
\left|
1200\log_2\frac{f}{hf_0}
\right|
\]

A soft harmonic confidence is:

\[
H(f,f_0)=
\exp\left(
-\frac{d_h^2}{2\sigma_h^2}
\right)
\]

For stiff-string-like inharmonicity, optionally model:

\[
f_h=hf_0\sqrt{1+Bh^2}
\]

But allow learned partial-ratio templates for sounds where this model is inappropriate.

### A critical *Rose Quartz* finding

I measured spectral peaks in the actual 252–256 second chime anchor.

The strongest included approximately:

\[
931,\ 1863,\ 2794,\ 4662,\ 6530,\ 8398\text{ Hz}
\]

These align closely with a harmonic series based around 932 Hz, including strong odd harmonics.

The 239.5–243.5 second probe query exhibits similar peaks.

This substantially weakens the assumption that the chime is recognizable primarily through inharmonicity.

It may sound metallic while still having highly structured harmonic components.

A simple integer-harmonic-versus-inharmonic classifier could assign substantial chime energy to a conventional synth.

I would prioritize:

1. Partial-ratio fingerprint.
2. Relative harmonic amplitudes.
3. Partial-dependent decay.
4. Spatial covariance per partial.
5. Attack shape.
6. Note-conditioned recurrence.
7. Inharmonicity where observed.

---

## 7.5 Stereo soundstage depth

This is the most promising immediate analytical reconstruction upgrade.

Define:

\[
\mathbf x_{ft}=
\begin{bmatrix}
X_L(f,t)\\
X_R(f,t)
\end{bmatrix}
\]

Estimate local spatial covariance:

\[
R_x(f,t)=
\frac{
\sum_\tau w_\tau
\mathbf x_{f,t+\tau}
\mathbf x_{f,t+\tau}^{H}
}{
\sum_\tau w_\tau+\epsilon
}
\]

The resulting matrix is:

\[
R_x=
\begin{bmatrix}
P_L & C_{LR}\\
C_{LR}^* & P_R
\end{bmatrix}
\]

Extract:

\[
\mathrm{ILD}=10\log_{10}\frac{P_R+\epsilon}{P_L+\epsilon}
\]

\[
\mathrm{IPD}=\arg C_{LR}
\]

\[
\rho=
\frac{|C_{LR}|}
{\sqrt{P_LP_R}+\epsilon}
\]

Also compute:

- Normalized covariance matrices.
- Eigenvalue ratios.
- Mid-side phase relationship.
- Frequency-dependent group delay.
- Spatial stability.
- Direct-to-diffuse proxies.
- Onset versus decay spatial changes.

Your current implementation already estimates portions of this at `model_bridge_flow.py:494–504,698–725`.

The missing capability is the use of a source-specific matrix to reconstruct the stereo source.

### Important correction to the proposed soundstage interpretation

\[
z=1-\rho
\]

is a useful decorrelation feature.

It is not a reliable physical front-to-back distance coordinate in produced music.

Low coherence can arise from:

- Chorus.
- Haas delay.
- Stereo widening.
- Dual-mono decorrelation.
- Independent oscillators.
- Multiple coincident sources.
- Reverb.
- Phase manipulation.

A dry wide synth can be less coherent than a distant centered vocal.

Likewise, stereo panning is not necessarily physical azimuth.

Use the acoustic quantities directly. Let the model learn relationships among them.

### The reconstruction method I would test

Use source-conditioned multichannel Wiener filtering:

\[
\Sigma_k(f,t)=v_k(f,t)R_k(f)
\]

\[
\hat{\mathbf s}_k=
\Sigma_k
\left(
\sum_j\Sigma_j+\lambda I
\right)^{-1}
\mathbf x
\]

Where:

- \(v_k\) is predicted source power.
- \(R_k\) comes from reliable query and separated-source observations.
- \(\lambda\) provides diagonal loading.

This technique has established grounding in full-rank spatial covariance separation, including [Duong, Vincent and Gribonval](https://arxiv.org/abs/0912.0171).

Start with one or two iterations.

Use uncertainty-aware blending with the existing estimates and project the final residual for exact conservation.

This introduces direct L/R cross-channel reconstruction, whereas your present mask outputs mostly manipulate each channel through scalar complex multiplication.

It will help most when the sources possess measurably different spatial signatures.

---

## 7.6 Attack and decay depth

This deserves its own branch.

For each tracked partial or local event, estimate:

- Attack duration.
- Onset slope.
- Time to peak.
- Decay half-life.
- Exponential versus multi-stage decay.
- Brightness evolution.
- Onset-to-sustain ratio.
- Partial disappearance order.
- Early versus late stereo width.
- Resonant tail behavior.

A useful model is:

\[
A_h(t)=
a_h
\left(1-e^{-t/\tau_{a,h}}\right)
e^{-t/\tau_{d,h}}
\]

with additional attack noise and release components.

For two instruments sharing the same onset, the separation evidence often emerges **after** the onset.

The chime may retain particular resonant harmonics while the analog pluck loses brightness. Conversely, a chime's attack noise may decay rapidly while another component continues.

Your current amplitude derivative:

```python
am_slope_s = log_m_s - previous_log_m_s
```

at `model_bridge_flow.py:762` is a useful local cue. It does not represent an event-level decay trajectory.

Build onset-conditioned feature sequences lasting approximately 50–400 ms and learn partial grouping from those trajectories.

---

## 7.7 Top-down discovery without solo waveform excerpts

This is where I see the greatest potential.

I would create a sparse graph of acoustic events.

Each event receives a descriptor:

\[
z_i=[
f_i,\dot f_i,
H_i,
M_i,
R_i,
A_i,
D_i,
T_i
]
\]

representing frequency trajectory, harmonicity, modulation, stereo covariance, attack, decay and learned timbre.

Then define source-affinity evidence:

\[
A_{ij}=
\exp\left(
-\sum_d\lambda_d d_d(z_i,z_j)
\right)
\]

Add separate relationships for:

- Common onset.
- Common pitch trajectory.
- Shared amplitude modulation.
- Consistent spatial behavior.
- Repeated performance motifs.
- Compatible partial relationships.
- Contradictory temporal activation.

Estimate source candidates through sparse clustering, spectral clustering, a graph neural network or learned deep-clustering embeddings.

For each cluster, generate:

- A confidence-weighted stereo micro-query.
- A set of partial signatures.
- A note-event hypothesis.
- A temporal activation prior.
- A spatial covariance prior.

These become the initialization for HCF.

This solves a different problem from scanning for pure four-second windows.

It can discover a source that possesses isolated evidence for only 50 ms at a time across dozens of repetitions.

That is a legitimate conceptual advancement for your system.

---

# 8. Failure A — *Freelance*

## 8.1 What the attached X-Ray actually tells us

The first X-Ray contains three conspicuous active blocks:

- Approximately 59–76 seconds.
- Approximately 109–126 seconds.
- Approximately 176–193 seconds.

A sustained upper harmonic structure extends after the third block into the outro.

The slot-colored panel shows that the dominant pink slot absorbs much of the repeated material.

The middle occurrence exhibits more visible interaction between the dominant slot and residual-colored partials.

The sustained outro appears substantially associated with residual-colored energy.

That agrees with the actual report:

- Dominant slot 03 — 53.18%.
- REST — 10.72%.
- Dominant slot anchored to the 62–66 second REST rediscovery.
- Six dual-layer detections in fourteen examined dominant-slot windows.

The full-song image does not establish the exact instruments or prove that the first and third choruses contain precisely the same pad level as the second.

It does reveal an unusually useful source of independent evidence.

## 8.2 The most promising new *Freelance* experiment — repeated-section decomposition

I aligned the second chorus against the first and third using stereo waveform cross-correlation.

| Reference interval | Best match in first occurrence | Correlation | Best match in third occurrence | Correlation |
|---|---:|---:|---:|---:|
| 110–114 s | 59.914 s | 0.806 | 176.781 s | 0.709 |
| 114–118 s | 63.914 s | 0.878 | 180.781 s | 0.801 |
| 118–122 s | 67.914 s | 0.868 | 184.781 s | 0.829 |

These are substantial waveform-level similarities between performances separated by large portions of the song.

I then fitted the aligned first and third occurrences to reconstruct the corresponding second-chorus excerpts with simple stereo least squares.

\[
x_2\approx a x_1+b x_3+r
\]

The fitted residual showed:

| Interval | Residual level relative to input | Strongest residual peak |
|---|---:|---:|
| 110–114 s | −4.85 dB | 495 Hz |
| 114–118 s | −6.66 dB | 495 Hz |
| 118–122 s | −6.93 dB | 522 Hz |
| 122–126 s | −6.65 dB | 522 Hz |

The measured sustained outro contains prominent peaks around 522, 991, 1,050, 1,480 and 1,583 Hz.

For the first four-second comparison, approximately 63% of the fitted residual's spectral power fell in six narrow neighborhoods associated with the measured outro structure. The original middle-chorus excerpt had approximately 28% there.

This is exploratory evidence. The residual could contain arrangement differences, effects changes and imperfect alignment, and I have not established that it is isolated pad audio.

Nevertheless, **this is stronger song-specific evidence for separation than the present global query prior.**

### Universal implementation

1. Detect recurrent sections using pitch-invariant and timbral self-similarity.
2. Refine alignments with local waveform correlation and dynamic time warping.
3. Estimate carrier phase agreement.
4. Construct a repeated-section tensor.
5. Estimate common and variable components.
6. Allow bounded smooth gain and spectral-envelope variation.
7. Extract independently supported residual events.
8. Use those events as additional HCF queries.
9. Validate by predicting held-out occurrences.

For each frequency:

\[
\mathbf X_f=
\mathbf L_f+\mathbf S_f+\mathbf E_f
\]

where \(\mathbf L_f\) captures aligned recurring structure, \(\mathbf S_f\) captures independently varying material and \(\mathbf E_f\) captures residual effects.

Robust low-rank methods, weighted regression and constrained NMF are appropriate starting points.

This algorithm requires no song-specific timestamps. The intervals above are diagnostic measurements only.

---

## 8.3 Why the current network collapses these sources

The evidence points to a combination of the following causes, in descending priority.

### 1. Contradictory positive labels

The six real-song training excerpts explicitly reward fused reproduction.

### 2. Same-patch articulation is inadequately supervised

In `train_bridge_flow.py:445–450,491–493,1257–1265`:

\[
P(\mathrm{SameSynth})\approx0.55\times0.22=12.1\%
\]

But only 65% of those are actual crisp same-patch render pairs.

\[
P(\mathrm{real\ crisp\ pair})
\approx0.55\times0.22\times0.65
=7.865\%
\]

At 1,000 optimizer steps and six micro-batches:

\[
6000\times0.07865\approx472
\]

approximately 472 real crisp-pair micro-batches before partial-query packing, full-off augmentation and other modifications.

You have 26 underlying training pairs and only two musical phrase variants per pair.

The actual independent data diversity is very small.

### 3. The synthetic fallback has the wrong musical semantics

`train_bridge_flow.py:667–700` sometimes turns a previously rendered chord performance into an arp by multiplying it by a gate.

That produces rhythmic chord slicing.

It is acoustically and musically different from:

- Separate MIDI note attacks.
- Independent oscillator resets.
- Monophonic voice stealing.
- Legato transitions.
- Filter retrigger.
- Pitch-specific envelopes.
- Per-note resonance.
- Real release overlap.

The fallback explicitly disables MIDI supervision for that synthetic arp at lines 775–778.

This weakens the connection between your most important separation distinction and your downstream note objective.

### 4. Partial training systematically favors the first source

`train_bridge_flow.py:814–857` selects the first \(k_q\) sources.

In SameSynth sampling, the pad is normally first and the arp second.

Whenever a two-source pair enters partial mode, the pad is the queried source and the arp becomes REST.

This is an unnecessary asymmetry.

Shuffle the underlying source list before selecting a partial subset, with all waveform, MIDI and conditioning tensors shuffled consistently.

### 5. The explicit sustained prior has weak causal control

My scalar-prior swap left correlation unchanged at 0.407.

The model has access to the relevant number. It has not learned to use that number decisively enough.

### 6. The backbone assigns too much mixed evidence to the dominant source

The raw query test produced backbone WCorr 0.563.

After harmonic cancellation it was 0.565.

The bridge improved it to 0.444.

The bridge is trying to undo an earlier ownership decision.

### 7. Harmonic cancellation is poorly suited to identical-pitch signals

Its subtraction coefficient depends on positive correlation, dominance, tonal confidence and harmonic-support advantage.

When both sources genuinely contain the same pitches, that harmonic-support difference can vanish.

### 8. The merge controller removes the evidence needed for recovery

The high-correlation failure leads to deletion of a hypothesis before an effective alternative separation is found.

### 9. There is no repeated-section memory

Every six-second chunk is processed primarily through shared query vectors. The model has no explicit mechanism to compare the three chorus occurrences.

### 10. The evaluation target encourages artificial decorrelation

You risk accepting a sharper but musically incomplete split.

---

## 8.4 Will Phase 2.3c achieve WCorr below 0.15?

**I would not predict that outcome from the five proposed fixes.**

I compared historical checkpoints on the exact same current SameSynth validation draws.

| Checkpoint | Current SameSynth ΔSI-SDR | WCorr |
|---|---:|---:|
| Phase 2.2c step 1200 | −0.06 | 0.524 |
| Phase 2.3b step 400 | +1.30 | 0.471 |
| Phase 2.3b step 1000 | +1.96 | 0.470 |

This also explains why the old +3.46 dB SameSynth result and the new +1.96 dB result should not be compared directly. The validation distribution has changed.

On the normalized real *Freelance* excerpt:

| Checkpoint | WCorr |
|---|---:|
| Phase 2.2c step 1200 | 0.425 |
| Phase 2.3b step 400 | **0.319** |
| Phase 2.3b step 1000 | 0.407 |

The step-400 checkpoint already behaves more favorably on that particular real diagnostic than step 1000.

Further training is not demonstrably moving monotonically toward the product goal.

My recommendation is a corrected Phase 2.3c experiment with clean labels, balanced source assignment, stronger differential supervision and a classical DSP baseline included in the acceptance criteria.

---

# 9. Failure B — *Rose Quartz*

## 9.1 The quoted probe and full-song comparison is misleading

The benchmark report maps the probe sections as follows.

| Probe interval | Original song interval |
|---|---|
| 0–10 s | 36–46 s |
| 11–21 s | 92–102 s |
| 22–32 s | 112–122 s |
| 33–43 s | 196–206 s |
| 44–49 s | 234–239 s |
| 49–54 s | 239–244 s |

I verified the last three mappings by comparing the decoded audio samples.

Therefore:

- The +42.9 dB metric measures the **239–244 second** section.
- The −4.8 dB metric measures the **217–225 second** section.
- The former is broadband.
- The latter is high-frequency only.
- The first is a nominal source-absence test.
- The second is a synchronous-source separation test.

They measure different things.

The +15.9 dB query-weighted metric is different again. `train_hcf_roformer.py:1388` evaluates probe seconds 44–49, which map to 234–239 seconds.

---

## 9.2 I reproduced the actual step-1000 inference behavior

I reran the three-query probe and the five retained full-song anchor configuration, including the respective refinement thresholds.

The replay reproduced the step-1000 probe's +42.9 dB result and closely matched the saved full-song outputs.

The following high-frequency measurements use stereo windowed spectral energy above approximately 3.5 kHz.

Positive means the chime stem contains more energy than the pluck stem.

| Original interval | Probe broadband | Full broadband | Probe HF | Full HF |
|---|---:|---:|---:|---:|
| 196–206 s | −10.2 dB | −11.5 dB | **−3.1 dB** | **−3.1 dB** |
| 217–225 s | — | −19.3 dB | — | −4.9 dB |
| 234–239 s | +3.0 dB | −10.2 dB | +9.8 dB | +9.1 dB |
| 239–244 s | +42.9 dB | +29.9 dB | +48.8 dB | +43.2 dB |
| 248–259 s | — | +10.1 dB | — | +14.1 dB |
| 252–256 s | — | +14.4 dB | — | +19.8 dB |

The corrected conclusion is that your three-query probe **already exhibits essentially the same broadband HF ownership problem during the matched overlapping riff**.

The probe looks dramatically better because its strongest reported number comes from a section where the pluck should be absent.

The full-song system does have an additional degradation on the matched solo interval.

The much bigger problem is that neither configuration has established successful synchronous separation.

---

## 9.3 Self-clean refinement does erode the quiet anchor

The probe and full-song controllers implement different refinement rules.

Probe:

`train_hcf_roformer.py:1318–1322`

```python
q_ref[qn] = cand if _rms_db_np(cand) > -42.0 else raw_q
```

Full song:

`hcf_separate_song.py:703–714`

```python
if len(cand) >= ... and _rms_db(cand) > -48.0:
    cleaned_q[qname] = cand
```

I measured:

| Chime anchor | Original RMS | Pass-1 candidate | Decision |
|---|---:|---:|---|
| Probe | −42.33 dB | −42.41 dB | Original retained |
| Full song | −41.10 dB | −44.85 dB | Candidate replaces original |

The full-song chime anchor is attenuated by about 3.75 dB before being substituted.

### I tested locking the original full-song chime query

Other refined queries remained unchanged.

| Interval | Normal refinement | Locked original chime |
|---|---:|---:|
| 196–206 s, HF difference | −3.1 | −3.2 |
| 217–225 s, HF difference | −4.9 | −4.6 |
| 234–239 s, HF difference | +9.1 | +13.2 |
| 239–244 s, broadband difference | +29.9 | **+35.3** |
| 248–259 s, broadband difference | +10.1 | **+12.5** |
| 252–256 s, broadband difference | +14.4 | **+16.7** |

Locking the anchor helps the outro.

It produces only a marginal improvement on the synchronous riff.

**Your self-clean diagnosis is supported. It explains part of the degradation, while leaving the principal overlapping-source failure unresolved.**

---

## 9.4 Three versus five slots is not the complete explanation

I separately tested fixed six-second full-song chunks using:

- Five raw automatic queries.
- Three raw automatic queries.
- Three probe queries.
- Five queries including the probe queries.
- Peak-normalized automatic queries.
- Swapped chime anchors.
- Swapped pluck anchors.

I scored the central four seconds of each chunk.

On the chunk starting at 219 seconds:

| Configuration | HF chime minus pluck |
|---|---:|
| Automatic five queries | −4.0 dB |
| Automatic three queries | −3.9 dB |
| Probe three queries | −3.7 dB |
| Normalized automatic five queries | −3.9 dB |
| Five queries with probe chime anchor | −3.8 dB |
| Five queries with probe pluck anchor | −0.2 dB |

The pluck-anchor substitution had the largest local effect in this particular comparison.

However, its improvement was not consistent across the other chunks. On the chunk beginning at 198 seconds, the same substitution worsened the high-frequency ratio.

This suggests that different excerpts encode different instances of the pluck performance, contamination and spectral state.

A single global query for a changing instrument is inadequate.

---

## 9.5 The complete root-cause inventory

### A. Probe design and evaluation

1. Different time windows.
2. Different frequency weighting.
3. Different mixture peak normalization.
4. Different local context at artificial probe boundaries.
5. Different chunk alignment.
6. Different query timestamps.
7. Different refinement thresholds.
8. Query excerpts overlapping evaluation material.
9. A nominally absent-source metric being interpreted as collision performance.

### B. Query contamination and identity

10. The 218–222 second query likely includes some material from other sources.
11. The 234–238 second second-pluck query also contains overlapping structure.
12. Candidate extraction uses stationarity and spectral flatness as purity proxies.
13. A stationary two-instrument loop can pass these tests.
14. The chime anchor changes during self-refinement.
15. Query metadata is retained even after the underlying waveform changes.
16. No independent multi-anchor consensus protects the source identity.
17. The timbre encoder is encouraged to tolerate register changes that sometimes distinguish these sources.

### C. Source discovery physics

18. The dual-staccato detector explicitly requires low onset correlation.
19. Synchronous sources violate that assumption.
20. Its high-register share requirement can exclude a quiet source.
21. A minimum crossover above 1.6 kHz excludes other legitimate arrangements.
22. Its full-song energy protections conflict with the discovered 0.60% chime share.

`dual_layer_physics.py:232` contains:

```python
ec < 0.20
and oc < 0.25
and io_min >= 0.35
and sh_hi >= 0.08
```

For the measured 197–201 second query, I obtained:

- Bimodal envelope correlation — 0.744.
- Bimodal onset correlation — 0.861.
- Independent onset evidence — 0.

The present detector therefore rejects precisely the synchronized case.

The 218–222 second query produced no qualifying bimodal candidate at all.

### D. Model representation

23. Coarse upper-frequency gates.
24. Loss of frequency address in the backbone's pooled query physics.
25. Lack of partial-specific source matching.
26. No explicit source-dependent decay model.
27. Weak source-specific spatial covariance reconstruction.
28. A harmonic support prior favoring conventional harmonic ownership.
29. A strong dependence on preliminary backbone assignments.
30. Limited corrective freedom when an instrument is underestimated.

### E. Training distribution

31. The explicit pluck/chime hard-pair selection is extremely rare.
32. Synthetic relative amplitudes are substantially more balanced than the real failure.
33. Ordinary pluck/chime pair selection does not guarantee exact synchronized performances.
34. Query contamination augmentation is concentrated on SameSynth examples.
35. Hard negatives are not systematically constructed from confusing high-frequency partial patterns.
36. Broad register-invariance augmentation discourages certain distinctions.
37. The bank lacks enough independently varied chime decay and stereo-production examples.
38. The nominally real single-source targets contain uncertain instrument groupings.

The deliberate `hard_pair` route for pluck/chime occupies approximately:

\[
0.55\times0.16\times\frac15
=1.76\%
\]

of total micro-batches before considering additional incidental occurrences in other regimes.

And `train_bridge_flow.py:712` gives the first two synthetic sources independent gains within ±4 dB.

That does not systematically teach a chime sitting 15–30 dB beneath another source.

### F. Misleading spectral metrics

39. A real analog pluck possesses genuine high-frequency harmonics.
40. Broad HF power cannot establish which source produced the measured energy.
41. Several other slots can contain chime-like energy.
42. The adaptive 5-second detector cannot identify the physical source responsible for the fault.

I measured the existing exports over 217–225 seconds using the strongest 5% of the 3.5–12 kHz spectral bins in the 252–256 second chime template.

The chime-versus-pluck difference became approximately **+1.34 dB**, compared with approximately −4.31 dB across the entire 3.5–12 kHz band.

This does not invalidate the ear-observed leakage. It shows that the broad HF metric contains substantial energy unrelated to the most characteristic chime bins.

---

## 9.6 Exact inference-time strategy for *Rose Quartz*

I would implement the following universal procedure.

### Step 1 — retain immutable original anchors

Maintain:

```python
anchor.original_audio
anchor.current_audio
anchor.original_embedding
anchor.current_embedding
anchor.spatial_signature
anchor.partial_signature
anchor.confidence
anchor.history
```

Never destroy the original query.

### Step 2 — build source-specific partial templates

From each high-confidence source:

- Track spectral peaks.
- Estimate candidate fundamental trajectories.
- Learn normalized partial ratios.
- Record harmonic-envelope statistics.
- Estimate per-partial decay.
- Estimate spatial covariance.
- Collect multiple recurring examples.

### Step 3 — purify overlapping query anchors

For query \(q_i\), estimate soft evidence that part of it belongs to another accepted source \(j\).

Use complementary, smoothly varying masks and spatial projections to create candidates.

Retain the original query as a fallback.

A cleaned query should be accepted only when it improves ownership on separate evaluation windows.

### Step 4 — infer local competing source subsets

Maintain global source IDs.

Select locally relevant sources from the global inventory and run joint inference with those candidates.

This reduces unnecessary competition while retaining source continuity.

A quiet chime should not disappear simply because it has weak broadband energy.

### Step 5 — run one covariance-based refinement

Use the existing HCF outputs to initialize the spatial power model.

Refine probable chime/pluck collisions through source covariance and partial evidence.

Measure all output slots, including the wide pad and REST.

### Step 6 — validate with leave-one-anchor-out tests

A query extracted from a song interval must be evaluated on other intervals.

This is particularly important for quiet, recurring motifs.

---

# 10. What the attached X-Rays can and cannot establish

I examined both images along with their rendering implementation.

## 10.1 The strengths

They provide useful full-song evidence of:

- Recurring musical sections.
- Source activity.
- Sustained partial trajectories.
- Transient density.
- Broad slot allocation.
- Spatial changes.
- Candidate failure regions for listening.

The first image is especially useful for identifying repeated-section structure.

The second image shows the distribution of the dense middle section and the ambiguity around the late repeating riff.

## 10.2 The visualization has several misleading labels

### Panel 2 — pure hue does not establish clean separation

`hcf_visual_diagnostics.py:330–347` computes slot colors from mono-reduced slot powers:

\[
w_k=\frac{|S_{k,\mathrm{mid}}|^2}
{\sum_j|S_{j,\mathrm{mid}}|^2+\epsilon}
\]

The color illustrates estimated ownership.

If one erroneous slot contains both instruments, it can display a perfectly clean single hue.

Conversely, two legitimately overlapping instruments can produce a mixed hue.

The label “Pure Hue = Clean Partial” should be replaced with “Dominant estimated slot.”

### Panel 3 — spatial evidence is partially suppressed

`hcf_visual_diagnostics.py:403–417` uses mono-derived magnitude for brightness.

Strong side-only energy can therefore become visually dark even when substantial stereo information exists.

Use total stereo energy for brightness:

\[
E=\sqrt{\frac{|L|^2+|R|^2}{2}}
\]

### Panel 4 — it is not a true modulation-frequency analysis

`hcf_visual_diagnostics.py:420–430` uses:

```python
slow_lin = uniform_filter1d(log_mag_lin, size=35, axis=1)
fast_pos = np.maximum(0.0, log_mag_lin - slow_lin)
```

The slow component is a boxcar-smoothed log magnitude. The fast component is a half-wave-rectified residual.

These do not correspond exactly to less than 1 Hz and greater than 3 Hz.

The boxcar frequency response contains sidelobes and the rectification introduces additional modulation frequencies.

Your proposed modulation cube would be a meaningful improvement over this visualization.

### Full-song horizontal resolution is insufficient for 16th notes

`hcf_visual_diagnostics.py:314` caps the rendered width at 2,000 columns.

For a 259.7-second song:

\[
259.7/2000\approx130\text{ ms per column}
\]

At 115 BPM, a 16th note lasts about 130 ms.

A musical event can occupy approximately one displayed column.

Furthermore, `_to_log_cols` at lines 395–401 averages blocks and discards the small incomplete tail.

The PNGs cover the song broadly, while individual-note assessment requires a zoomable representation.

### Recommended new diagnostic panels

1. Total stereo reassigned magnitude.
2. Estimated source ownership entropy.
3. Per-source spatial covariance.
4. True modulation-rate spectrum.
5. Per-source harmonic/inharmonic support.
6. Recurrent section agreement.
7. Predicted note ownership.
8. Local source uncertainty.
9. Residual cross-power and destructive interference.
10. Suspected missing-source activity.

Make each available at full-song, eight-bar and individual-note scales.

---

# 11. Is the current dataset enough?

## For prototyping — yes.

You have enough material to implement and test:

- Multiscale modulation features.
- Complex modulation analysis.
- Partial trajectory tracking.
- Spatial covariance filtering.
- Source-affinity clustering.
- Recurrent-section decomposition.
- New conditional routing objectives.
- A small purity classifier.
- A source-attributed MIDI benchmark.

## For a universal commercial-grade separator — no.

The limiting factors are more specific than total audio volume.

### Missing data dimensions

| Missing dimension | Current weakness | Recommended expansion |
|---|---|---|
| Same-patch articulation | 26 crisp training pairs | Hundreds of patches with independently rendered performances |
| Musical diversity | Five shared unison MIDI regimes | Thousands of independently generated note sequences |
| Quiet collisions | Limited gain differences | Relative levels spanning approximately −30 to +15 dB |
| Synchronous transients | Sparse dedicated supervision | Explicitly synchronized, partially synchronized and offset examples |
| Real stereo | Substantial dual mono | Independently controlled stereo synthesis and spatial FX |
| Shared pitch | Repeated fixed musical templates | Different note durations and articulations at identical pitches |
| Query contamination | Limited synthetic blending | Realistic mixed-query simulation across every regime |
| Independent effects | Augmented but incomplete | Separate send returns, nonlinear buses and sidechains |
| Real multitracks | Pseudo-solo commercial excerpts | Genuine isolated multitrack recordings with performance identity |
| Vocal harmony | All vocal-bank records dual mono | Independent vocal takes and real stereo backing arrangements |
| Unknown source count | Narrow training distribution | Mixtures with varying active counts and incomplete queries |
| Long context | Four-second training crops | Repeated arrangements with 30–120 second structural context |
| Stage-1 artifacts | Imperfectly represented | Pass known synthetic mixtures through the actual Stage-1 pipeline |
| MIDI completeness | Around half of regular patches resolve | Regenerate or recover missing sidecars |
| Difficult negatives | Mostly random or role-conditioned | Acoustically nearest-neighbor and same-patch negatives |

### My preferred synthetic expansion

Use the existing patch bank.

For each selected patch, independently render:

1. Sustained chords.
2. True monophonic 16th-note arpeggios.
3. Polyphonic rhythmic stabs.
4. Same-note retriggered sequences.
5. Legato melodic lines.
6. Slow release variants.
7. Sidechained sustained pads.
8. Filter-swept sustained pads.
9. Tremolo with no MIDI retrigger.
10. Chord notes individually articulated.
11. Velocity-dependent brightness changes.
12. Identical MIDI through different patches.
13. Different MIDI through the identical patch.
14. Same patch with shared and independent stereo FX.

Generate tempo and rhythmic structure independently of pitch.

Your current synthetic speed augmentation couples pitch shift and tempo. A universal separator should see many examples where one changes without the other.

A sensible initial target would be **10,000–30,000 distinct rendered performances**, with dynamic training mixtures generating much larger combinatorial diversity.

That is a proposed experimental scale, not a demonstrated minimum.

For external data, [Slakh](https://www.slakh.com/) offers aligned multitrack audio and MIDI for additional musical diversity. It would complement your collision-specific bank, while genuine production multitracks would still be needed to validate difficult real-world mixing effects.

---

# 12. Alternative paradigms that could outperform the current trajectory

## Ranked by plausibility for this particular project

| Rank | Paradigm | Main advantage | Expected compute |
|---:|---|---|---|
| 1 | Repeated-section and cross-occurrence decomposition | Exploits information distributed across an entire song | Low |
| 2 | Local partial/event ownership with modulation and stereo features | Directly attacks fused same-timbre performances | Low–medium |
| 3 | Source-conditioned multichannel Wiener refinement | Adds actual stereo reconstruction physics | Low |
| 4 | Joint note-to-source assignment and audio refinement | Aligns the architecture with editable MIDI | Medium |
| 5 | Counterfactual remix consistency | Forces source identity to survive different mixtures | Medium |
| 6 | Deep clustering over sparse acoustic events | Improves discovery without pure queries | Medium |
| 7 | Structured synthesis plus residual separation | Recovers independently modeled notes and partials | Medium |
| 8 | Calibrated source-purity and merge critic | Repairs the full-song controller | Low–medium |
| 9 | Context-aware complex residual synthesis | Addresses cancelled partials | Medium |
| 10 | Full conditional diffusion or generative flow | Potential recovery of ambiguous content | High |

## 12.1 Repeated-section decomposition

This is my strongest new suggestion for immediate testing.

Your existing network treats the song predominantly as six-second segments.

Commercial music provides repeated choruses, melodic loops, production changes, introductions, fills and outros.

These create a natural set of counterfactual arrangements.

The first *Freelance* experiment already demonstrates that cross-occurrence subtraction exposes evidence associated with the sustained outro.

Exploit this before training a much larger network.

---

## 12.2 Deep clustering over partials instead of all spectrogram pixels

Represent a song through a sparse collection of tracked acoustic objects.

Examples:

- A 495 Hz sustained partial.
- Its accompanying harmonics.
- A short note attack.
- A decaying metallic resonance.
- An independently repeating pulse.
- A shared stereo tail.

Train an embedding such that events from the same rendered source are close.

For embeddings \(U\) and source labels \(Y\):

\[
L_{\mathrm{affinity}}=
\|UU^\top-YY^\top\|_F^2
\]

Implement the efficient low-rank equivalent or sampled positive/negative pairs to avoid dense quadratic memory.

Group events across the song, then use your existing HCF system as a source reconstructor.

This is a stronger arbitrary-source-count mechanism than discovering more four-second waveform windows.

---

## 12.3 Counterfactual separation training

This may be the highest-value training change.

Generate:

\[
x_1=A+B
\]

\[
x_2=A+C
\]

\[
x_3=A+B+C
\]

Then require:

\[
F(x_1,q_A)\approx
F(x_2,q_A)\approx
F(x_3,q_A)\approx A
\]

Also include:

\[
F(B+C,q_A)\approx0
\]

And complementary query tests:

\[
F(A+B,q_B)\approx B
\]

For same-patch articulation:

\[
A=\mathrm{Synth}(p,M_{\mathrm{pad}})
\]

\[
B=\mathrm{Synth}(p,M_{\mathrm{arp}})
\]

This directly tests whether the model has learned the individual performance or simply associates the query with a common mixture pattern.

For quiet chimes, vary the pluck level, filter, panning and rhythmic density while keeping the chime fixed.

Require the recovered chime to remain stable.

---

## 12.4 A note-centered generative model

Your system ultimately needs editable notes.

I would move toward:

\[
x(t)=
\sum_k
\left[
\sum_{n\in\mathcal N_k}
s_\theta(n,z_k,t)
+
r_k(t)
\right]
+
r_{\mathrm{shared}}(t)
\]

Where:

- \(\mathcal N_k\) is a set of note events belonging to source \(k\).
- \(z_k\) is the source's timbre and spatial state.
- \(s_\theta\) synthesizes the structured component.
- \(r_k\) captures source-specific residual sound.
- \(r_{\mathrm{shared}}\) retains ambiguous effects.

Each note contains:

```text
source_id
pitch
onset
offset
velocity
pitch_trajectory
articulation
partial_envelope
stereo_parameters
confidence
```

The separator and transcription model iteratively update each other.

There is relevant precedent for joint instrument transcription, recognition and separation in [Jointist](https://arxiv.org/abs/2206.10805).

Your version should go further by emphasizing arbitrary source identity and same-patch performance separation.

---

## 12.5 A calibrated purity critic

A supervised critic is worth building, given the current dual-layer detector's false-positive behavior.

Train categories including:

- Single sustained instrument.
- Single staccato instrument.
- Single complex attack-and-body instrument.
- Single tremolo instrument.
- Single arpeggiated patch.
- Two synchronized staccato instruments.
- Same-patch, different-articulation mixture.
- Stereo doubles.
- Independent musical parts.
- Shared effects.
- Over-separated fragments.
- Uncertain examples.

The critic should compare alternative decompositions jointly:

\[
C(x,\hat s_1,\ldots,\hat s_K)
\]

It should penalize both fusion and fragmentation.

A critic that rewards only simplicity will prefer isolated sine waves, silence or spectrally amputated outputs.

Use it initially to rank hypotheses and inform reprocessing. Avoid making it a primary adversarial training objective until independently calibrated.

---

## 12.6 MixIT with better constraints

Your current MixIT path at `train_hcf_roformer.py:1158–1225` optimizes mixtures of mixtures.

It can reconstruct two original mixtures without identifying every individual instrument within them.

The timbre self-similarity is calculated under `torch.no_grad()` and reported. It does not directly train source identity.

The envelope-correlation penalty can oppose genuinely synchronized sources.

MixIT remains useful for domain adaptation, but source purity requires additional evidence. Prior work has also used sparsity and semantic constraints to address MixIT separation behavior, including [Sparse, Efficient, and Semantic MixIT](https://research.google/pubs/sparse-efficient-and-semantic-mixit-taming-in-the-wild-unsupervised-sound-separation/).

I would add:

- Cross-remix source consistency.
- Teacher/student augmentation consistency.
- Partial-level identity agreement.
- Source-count regularization.
- Explicit protection of quiet sources.
- Known single-source controls.
- Rejection of pseudo-targets exhibiting inconsistent ownership.

---

# 13. Concrete ranked execution plan for the RTX 5070 Ti

## A. Immediate experiments — zero retraining

### Priority A1 — correct the evaluation contract

**Estimated GPU time:** negligible.

Implement:

- FLOAT WAV handoff.
- Readback reconstruction tests.
- Correct overlap-add boundaries.
- Identical time-window comparison across probes and full songs.
- Broadband, HF, partial-specific and spatial metrics.
- Absolute waveform correlation and energy cross terms.
- Native versus Basic Pitch note metrics.
- Full coverage accounting for purity audits.
- Immutable checkpoint and query metadata.

Store every intermediate stage separately in diagnostic mode:

```text
raw_decoder
backbone_consistent
harmonic_cancelled
bridge_step_1
bridge_step_2
post_consolidation
post_refinement
final_export
```

Stop allowing query identities to disappear through slot renumbering in diagnostic reports. Use persistent IDs.

### Priority A2 — quarantine contaminated supervision

**Estimated GPU time:** negligible.

Immediately quarantine the six *Freelance* records from single-source supervision.

Run the current detector across all candidate training excerpts, but do not automatically delete every flagged record given its measured false-positive rate.

Classify candidates into:

- Verified single source.
- Probable single source.
- Compound source.
- Uncertain.
- MixIT-only.

Keep commercial compound recordings available for unsupervised adaptation.

### Priority A3 — immutable multi-anchor inference

**Estimated GPU time:** roughly 10–25 minutes for a focused comparison, depending on full-song reruns.

Test:

1. Raw queries.
2. Peak-normalized queries.
3. Locked original quiet anchors.
4. Cleaned queries.
5. Multiple queries per source.
6. Local candidate subsets.
7. Explicit late-stage separation acceptance.
8. Disabled automatic high-correlation merging.

Evaluate step 400 and step 1000.

Your original single full-song reports indicate approximately 152 and 175 seconds for the two runs, so a targeted matrix is practical.

### Priority A4 — repeated-section analysis

**Estimated GPU time:** near zero to several minutes.

Implement the repeated-section decomposition described above.

Evaluate it before HCF and after HCF.

Look for:

- Recurrent source agreement.
- Stable sustained-note extraction.
- Reduction in duplicated arp attacks.
- Preservation of identical performances across repetitions.
- Better initialization for later HCF passes.

This is my highest-upside zero-retrain algorithmic experiment for *Freelance*.

### Priority A5 — stereo covariance and query-partial refinement

**Estimated GPU time:** several minutes for prototypes.

Use:

- Source power initialized from HCF.
- Covariance estimated from confident anchors.
- Regularized 2×2 spatial matrices.
- One or two refinement iterations.
- Partial-specific chime evidence.
- Confidence-weighted conservation projection.

Prioritize *Rose Quartz* and several other bright-percussive commercial songs.

### Priority A6 — classical same-patch baselines

Keep a benchmark suite containing:

- Temporal median.
- Multiple Wiener exponents.
- Multi-kernel adaptive median.
- Harmonic/percussive-style decomposition.
- Modulation-informed soft masks.
- Recurrence-assisted separation.
- NMF with source templates.
- HCF.
- HCF with DSP initialization.

A neural architecture should demonstrate an advantage over these controls on the same mixtures.

---

## B. Short GPU training runs — approximately 1–2 hours each

The saved Phase 2.3b checkpoint timestamps suggest roughly 51 minutes between steps 400 and 1000, including intervening validation work.

That makes 600–800 additional steps plausible within the requested budget under similar conditions.

The estimates below assume the current general throughput. They are planning estimates, not measured runtimes for new architectures.

### B1 — corrected Phase 2.3c continuation

**My first training run.**

Start from step 1000 and retain step 400 as an alternate reference.

#### Suggested micro-batch distribution

| Regime | Fraction of all micro-batches |
|---|---:|
| Verified same-patch pad/arp | 25% |
| Quiet synchronous pluck/chime | 20% |
| Other unison and near-unison collisions | 10% |
| Mixed instrumental replay | 12% |
| Vocal replay | 8% |
| Audited real single-source remixes | 15% |
| MixIT | 10% |

These are proposed initial experimental proportions.

The 25% same-patch fraction must refer to actual qualifying pairs, not the probability of entering an outer regime that subsequently chooses a qualifying pair only some of the time.

Do not increase repeated exposure to the 26 current training pairs indefinitely. Add phrase diversity as early as possible.

#### Changes

- Remove contaminated positive supervision.
- Randomize partial-query source selection.
- Normalize query gain consistently across all encoders.
- Preserve a separate absolute query-level feature if useful.
- Replace the degenerate flow collision weight.
- Restore differential source reconstruction.
- Add target-derived modulation loss.
- Include explicit mild and severe contaminated-query cases.
- Include source-level differences extending to −30 dB.
- Retain existing gate behavior initially.
- Maintain the current pretrained basis decoder.

#### Initial learning-rate ranges

| Parameter group | Suggested LR |
|---|---:|
| Backbone | \(5\times10^{-6}\) to \(1.5\times10^{-5}\) |
| Established Phase-2 components | \(2\times10^{-5}\) to \(5\times10^{-5}\) |
| New routing or loss-conditioned heads | \(1\times10^{-4}\) to \(3\times10^{-4}\) |

Use BF16, micro-batch one and gradient accumulation six.

Run approximately 600–800 steps with evaluations every 100–150 steps.

Record per-regime improvements independently.

### B2 — local query-to-mixture matching adapter

**Expected high structural ROI.**

Add per-band query tokens directly to the backbone decoder.

For query \(k\), retain a short sequence of representative acoustic tokens:

\[
Q_{k,b,m}\in\mathbb R^{d_q}
\]

Then calculate:

\[
\beta_{kbtn}=
\operatorname{softmax}_m
\left(
\frac{W_xz_{bt}\cdot W_qQ_{k,b,m}}
{\sqrt{d_q}}
\right)
\]

\[
c_{kbt}=\sum_m\beta_{kbtm}Q_{k,b,m}
\]

Inject this into the mask decoder and activity estimator.

Use:

- Approximately 8–16 representative tokens per band.
- Small embedding dimensions.
- Shared projections.
- Selected high-resolution refinement around difficult regions.
- Zero-initialized residual output for checkpoint compatibility.

This provides a direct route from a particular query partial or attack to a particular mixture region.

Do not build dense attention between every mixture TF bin and every query TF bin.

### B3 — separate existence from local correction gain

Train multiple gate variants from an identical parent checkpoint.

| Variant | Change |
|---|---|
| Control | Existing gates |
| V1 | Softer local correction gain, existing projection |
| V2 | Existing correction gain, softer projection |
| V3 | Separate uncertainty-weighted projection |
| V4 | Independently learned source-existence and correction gates |

Compare source recovery, absent suppression, REST dumping, pad/arp balance and real listening.

The current inference experiment demonstrates why changing both gates simultaneously is risky.

### B4 — small modulation adapter

Begin with approximately 8–12 temporal-rate features rather than a massive dense tensor.

Include:

- DC and slow envelope.
- Beat-relative modulation.
- Off-beat and syncopated features.
- Complex relative modulation phase.
- Local coherence across harmonics.
- Attack and decay.
- Explicit uncertainty.

Keep the long-context analysis outside the high-memory backbone where possible.

Inject features through lightweight per-band adapters.

### B5 — MIDI refinement and source-attributed note loss

Train MIDI prediction on both preliminary and final source estimates.

Use source-assignment penalties such as:

\[
L_{\mathrm{owner}}=
-\sum_{n}\log P(k_n\mid n,x,Q)
\]

where source attribution is supervised from the rendered stems.

Include genuine same-pitch simultaneous notes where the correct answer is multiple active source IDs.

A simple exclusive softmax over source identities for each pitch would be wrong in those cases.

---

## C. Structural next-generation upgrade

I would pursue this after the short experiments establish which evidence is actually predictive.

### C1. Full-song source memory

A persistent representation for each instrument:

```text
SourceMemory
    immutable_anchor_set
    partial_ratio_templates
    pitch_range_distribution
    articulation_distribution
    spatial_covariance_by_band
    modulation_distribution
    recurring_motif_ids
    activity_posterior
    confidence
    unresolved_competitors
```

Update the memory only when new evidence exceeds a confidence threshold.

### C2. Acoustic event graph

Build sparse event and partial tokens, group through learned affinity and recurrence, and derive source candidates before waveform decoding.

### C3. Joint MIDI/audio ownership iterations

Alternate:

1. Pitch and onset proposals.
2. Source assignment.
3. Source-conditioned waveform reconstruction.
4. Residual pitch discovery.
5. Updated note ownership.
6. Confidence and convergence checks.

### C4. Independent complex residual generator

Introduce local phase-propagated and learned source synthesis to address destructive interference.

Constrain corrections through mixture consistency and source confidence.

### C5. Genuine conditional generative modeling

Investigate diffusion or flow matching only after developing sufficient source-level data diversity and reliable source assignments.

The greatest danger of applying a powerful generative prior too early is producing convincing replacement notes that never existed in the original performance.

That may be useful for an optional restoration mode. It is problematic for a forensic, editable transcription product.

---

# 14. VRAM and implementation feasibility

Your 16 GB card is sufficient for the recommended direction if you keep the depth features factorized.

A four-second input has approximately:

\[
1025\times345=353{,}625
\]

time-frequency positions.

A dense 16-rate complex modulation representation in FP32 occupies approximately:

\[
1025\times345\times16\times8
\approx45\text{ MB}
\]

before additional dimensions, slots, gradients and attention activations.

For six independent slots, multiple scale resolutions and intermediate layers, this grows rapidly.

A full Cartesian product of rhythm, timbre, pitch, space and attack dimensions would be wasteful.

### Recommended memory design

- Compute deterministic analysis features without gradients.
- Cache long-context modulation features on CPU.
- Retain fine frequency resolution where useful.
- Compress features into sparse event tokens.
- Reuse mixture features across sources.
- Perform high-resolution refinement only in uncertain regions.
- Apply temporal and frequency attention separately.
- Use BF16 for learned activations.
- Use FP32 for covariance, STFT phase, small matrix inversion and sensitive reductions.
- Avoid simultaneous RAM-resident copies of unnecessary audio and diagnostic intermediates.

The current step-1000 three-slot diagnostic forward test peaked around 1.34 GB of PyTorch-allocated GPU memory in my inference-only measurement. Training requires considerably more.

The Windows RAM failure also warrants attention.

`train_universal_v3.py:63–136` eagerly loads the audio bank into memory, and the visualization renderer constructs multiple large full-song arrays.

Move the bank toward memory-mapped or bounded-cache storage, and run visualization diagnostics in a separate post-training stage with explicit memory limits.

---

# 15. New acceptance criteria

I would replace the present checkpoint decision process with the following scorecard.

| Category | Required measurement |
|---|---|
| Source discovery | Count error, missed sources, duplicate-source rate |
| Separation | ΔSI-SDR, scale-sensitive SDR, source-level RMS error |
| Same-patch performance | Pad and arp scored separately against references |
| Quiet source recovery | Per-level recall from 0 to −30 dB relative source level |
| Synchronous collisions | Partial-specific cross-source leakage |
| Stereo | Spatial covariance error, side preservation, pan stability |
| Single-source integrity | False-split rate on held-out single instruments |
| Conditioning | Query swap, removal and contamination sensitivity |
| MIDI | Per-source note F1, onset/offset F1, duplicate notes, missed notes |
| Continuity | Source identity stability across the full song |
| Reconstruction | Saved-file readback null |
| Listening | Blind, level-matched source auditions and remix tests |

### Suggested early promotion gates

These are proposed milestones for development:

- Beat the analytical median baseline on the fixed SameSynth test suite.
- Reduce false splits on known single-source controls to below 5%.
- Improve both pad and arp recovery individually.
- Demonstrate measurable quiet-source recall across several gain levels.
- Avoid worsening ordinary mixed-source and vocal separation materially.
- Preserve the original source's stereo identity.
- Pass the saved-file −100 dB reconstruction threshold.
- Demonstrate higher source-attributed MIDI F1.
- Pass level-matched human listening on independently selected commercial examples.

For the longer-term product, add a **counterfactual editing test**.

Take a known multitrack arrangement, remove or transpose a specific note from one source, and compare the result against a reference produced by applying the same edit to the ground-truth source.

That is the closest objective test of your actual commercial goal.

---

# 16. My final ranking of the five proposed fixes

| Proposed fix | Verdict | Priority |
|---|---|---:|
| Normalize queries | Supported by measured results. Match the actual training gain convention, which is primarily peak 0.85. | High |
| Protect original quiet anchors | Supported by the RQ replay. Implement immutable anchor history and candidate evaluation. | High |
| Increase SameSynth exposure | Necessary after fixing incorrect labels and expanding independent performances. | High |
| Add cortical basis skip | Worth testing, although the existing decoder already has measurable effect. | Medium |
| Remove bridge gate choke | Reject as an unconditional inference change. Retrain controlled variants. | Conditional |
| Replace binary depth with multiscale analysis | Strong recommendation for discovery, conditioning and modulation supervision. | Very high |

There are four additions I would prioritize above an unrestricted bridge modification:

1. **Repair the contradictory single-source supervision.**
2. **Use recurrent song structure as an independent source of separation evidence.**
3. **Train local performance and partial ownership explicitly.**
4. **Correct the collision loss and evaluate source-attributed MIDI.**

---

# Bottom line

You do not need to discard the 34.86M-parameter system.

The existing backbone generates useful preliminary estimates. The bridge improves several of them. The analytical basis is already causally useful. Your stereo and modulation features contain relevant information.

The project has reached the point where the major limitations are in **which sources the model is taught to recognize, how it assigns individual notes and partials, and how the inference controller preserves or destroys those source hypotheses.**

The 90° concept is worth implementing as a factorized, multiresolution acoustic analysis system. Its most valuable use is discovering independent source evidence that a time-window query cannot expose.

For *Freelance*, I would begin with the contaminated-label correction and cross-chorus decomposition.

For *Rose Quartz*, I would begin with protected multi-anchor identity, partial-specific matching and spatial covariance refinement.

For the overall product, I would move toward joint audio and note-event ownership, with stereo waveform reconstruction downstream of that assignment.

**The next GPU hour should teach the system what constitutes an independent musical performance. The current system is already quite capable of reconstructing an incorrectly defined one.**