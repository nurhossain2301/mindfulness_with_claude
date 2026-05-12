# Future Work — Mindfulness IMU Prediction

**Last updated:** 2026-05-12
**Current best hybrid (test macro F1):** **0.6672**
&nbsp;&nbsp;&nbsp;&nbsp;= (cascade-CoT conc 0.6143 + generic-CoT clarity 0.7050 + SSL-LP equan 0.6822) / 3

**Currently in flight:** Qwen3-8B skill-specific LoRA (Option A: balanced + ordinal for
concentration, vanilla CE for clarity / equanimity). Will test cascade-CoT on Qwen vs Llama
once trained.

This document captures strategic research directions beyond the immediate leaderboard race.
Each section is a hypothesis or research thread worth investigating, with rationale, design
sketch, and estimated cost / risk / gain. Ordered roughly by expected leverage on
*understanding* the system, not just pushing F1.

---

## 1. Why does every additive experiment hurt clarity?

### Observation

Across two months of experiments, every architectural addition to the multi-scale encoder
has hurt clarity *most* of all three skills. Concrete data:

| Experiment | Δ clarity F1 | Δ concentration F1 | Δ equanimity F1 |
|---|---|---|---|
| Exp 22 — composite multi-task head | **−3.09 pp** | −0.65 pp | −0.92 pp |
| Exp 23 — FFT spectral branch | **−6.06 pp** | −0.89 pp | +0.05 pp |
| Exp 24 — skill-conditional fusion | **−3.65 pp** | −0.78 pp | −0.40 pp |
| Exp 25 — seed ensemble (naive avg) | **biggest hit** | dropped | smallest hit |
| Exp 27 Run A (SSL full fine-tune) | **−3.16 pp** | −1.46 pp | +1.98 pp |
| Exp 29 — engineered features on encoder | **−5.96 pp** | −2.29 pp | −0.42 pp |

The pattern holds for both LLM-side and encoder-side additions. Equanimity is the most
resilient skill; clarity is the most fragile.

### Hypothesis

**Clarity is the highest-bandwidth skill** — it depends on *fine-grained multi-channel
correlations* (sustained micro-adjustments, alert posture, controlled breathing rhythm).
The conv hierarchy and the LLM's attention budget are both finite. Anything that adds
new capacity / features pulls representational bandwidth away from these fine patterns
toward the new objective (composite label, FFT bins, alternative features, etc.).

Equanimity is the *simplest* skill — about coarse stillness / event-absence. Its signal
is robust to bandwidth dilution. Concentration is *abstract* — sustained mental focus
has no clean motor signature, so it gains and loses roughly randomly with each
intervention.

### How to test

1. **Information-theoretic analysis.** Compute mutual information between each engineered
   feature and each skill label. If clarity has lower MI with every feature than the
   other skills, that's direct evidence the signal is more diffuse / harder to compress.
2. **Selective addition.** Add the FFT branch but freeze the rest of the encoder; train
   only the new branch's gate weights. If clarity still regresses, it's not "attention
   dilution from training" but rather the branch's outputs are net-negative for clarity.
3. **Capacity ablation.** Halve the multi-scale encoder's win_dim. If clarity disproportionately
   suffers vs equanimity, we've confirmed clarity is bandwidth-bound.

### Expected gain / cost

This doesn't directly raise the leaderboard. But it would tell us *which future levers
will fail* before we run them. ~1 day of analysis, primarily figure-generation.

---

## 2. The val set is broken for model selection

### Observation

Multiple experiments show large val/test divergence:

| Experiment | Val F1 | Test F1 | Gap |
|---|---|---|---|
| Exp 12 (CoT) | 0.5556 | 0.6561 | **+10 pp test** |
| Exp 21b (warm restart) | 0.5753 | 0.6272 | +5 pp test |
| Exp 25 (seed-ensemble) | best seed at val ≠ best at test | — | unreliable |
| Exp 27 Run A (SSL full ft) | 0.6129 | 0.6175 | +0.5 pp |
| Exp 27 Run B (SSL linear-probe) | 0.5950 | **0.6355** | **+4 pp test** |
| Exp 28 (cascade CoT, conc only) | **0.4584** | **0.6143** | **+15.6 pp test** |

With only 102 val sessions across 8 users (and as few as 7 high-equanimity in val),
checkpoint selection on val F1 is essentially noise. The two biggest wins this month
(SSL-LP, cascade-CoT) both have *lower* val than alternative approaches that we'd have
shipped if we trusted val.

### Hypothesis

The val set is too small *and* user-disjoint from test. Val users (8 people) may have
systematically different IMU patterns from test users (13 people) — same problem the
SSL-on-train+val experiment hit (regressed by −3.4 pp because adding val users to SSL
pretraining specialized features toward those 8 users, not the 13 test users).

### Three concrete remediations

1. **Leave-one-user-out cross-validation (LOUO-CV).** Hold out one of the 62 train users
   at a time, train on the other 61, evaluate. Repeat 62 times. Average gives a much more
   stable estimate of generalization. Cost: 62 × ~3 min = ~3 hours per model variant. Use
   as the gating signal before any test-set evaluation.
2. **Larger val partition.** Rebalance the user split: train 55 users / val 14 users /
   test 14 users (mirror what we have for test). Loses train data but val becomes
   reliable. Risk: introduces a one-time leakage if anyone has memorized the current
   split's test users.
3. **Train on train+val, accept no checkpoint selection.** Use a fixed epoch budget
   (e.g., epoch from a well-tuned LOUO-CV run) and ship that. Trades reliability for
   raw data volume.

My pick: **LOUO-CV as the gating signal for every future model**. The compute cost
is real but every experiment afterwards is trustworthy.

### Expected gain

No direct F1 gain, but **every future experiment's number becomes trustworthy.** This
unlocks all other research because we can finally tell when something is signal vs
noise.

---

## 3. Label quality / measurement ceiling

### Observation

Post-session concentration / clarity / equanimity scores are **self-reported on a 1-5
scale** by the participant immediately after meditation. This has known issues in
mindfulness research:

- Subjectivity: different participants anchor "medium" differently
- Recall bias: the last few minutes of the session dominate the rating
- Demand characteristics: participants who *expect* to have meditated well report higher
- Boundary cases: 3/5 vs 4/5 is often arbitrary

If 15-20% of the labels are essentially noise (a reasonable estimate for self-reports
in subjective phenomena), the **theoretical ceiling on macro F1 is ≈ 0.75-0.80**, not
1.0. We may already be quite close to that ceiling for clarity (0.7050) and equanimity
(0.6822).

### How to test

1. **Inter-rater reliability proxy.** Use the *pre-session* score as a noisy "second
   rating" of the post-session score (since concentration is somewhat stable). Compute
   Cohen's kappa between pre and post labels per skill. Low kappa → label noise is
   high. (Pre and post will of course differ legitimately, but the *distribution* of
   disagreement tells us the irreducible-noise floor.)
2. **Bootstrap confidence intervals on test F1.** Resample test sessions with replacement,
   recompute F1. The 95% CI half-width gives us the genuine "is this difference
   significant?" threshold. With N=138 test sessions, single-percentage-point F1
   differences are almost certainly within noise.
3. **Cross-check with literature.** Are there published meditation-IMU classification
   benchmarks? Any human-expert annotation studies? Knowing the field's measurement
   ceiling tells us whether to chase model improvements or accept we're done.

### Expected gain

If the ceiling is 0.75-0.80, our current 0.6672 is within 5-10 pp of the achievable
maximum — which means the room for *real* improvement is much smaller than the room
for measurable improvement. This reframes what "winning" means.

---

## 4. User-effect modeling

### Observation

All splits are user-disjoint: train users ≠ val users ≠ test users. Test sessions come
from 13 users we've *never seen during training*. Any user-specific calibration (their
baseline movement patterns, sensor placement quirks, posture preferences) is information
the model literally cannot use.

The earlier in-context retrieval experiment (Exp 2: K=3 same-user) confirmed user
identity carries signal (+1.77 pp test from same-user vs random retrieval). But pure
text-prompt retrieval is a weak way to leverage that signal.

### Possible approaches

1. **Anchor-session calibration.** At test time, give the model 1-3 of the participant's
   prior sessions as "anchors" — the encoder can learn a delta from the user's baseline
   instead of an absolute prediction. Requires a slightly modified inference pipeline
   that holds out one session per user as anchor.
2. **Learned per-user offset (transduction).** Treat the test set as semi-supervised:
   for each test user, fit a per-user offset using their pre-session scores as a
   proxy label. Marginalize the offset during prediction. This is the "few-shot
   personalization" angle that the per-user LoRA failed at (Exp 3) — but at the
   *decision* level rather than the *parameter* level, it could succeed.
3. **User embedding via meta-learning.** Train a network that, given a user's IMU
   history, produces a user embedding. Concatenate with session features at inference.
   Tests whether the per-user signal is strong enough to learn from 12 average
   sessions/user.

### Expected gain / cost

The +1.77 pp same-user retrieval signal is an upper bound on what user-effect modeling
can give. Realistic gain: +0.5 to +1.5 pp on conc/clarity. Cost: medium (~3-5 days
to implement and validate).

---

## 5. Other modalities — the biggest possible lever

### Observation

IMU captures *gross body motion*. Mindfulness is fundamentally a *mental* state. The
information bottleneck between the two is enormous — that's why concentration F1 is
stuck at 0.61 across all model classes from LR baseline (0.58) to 8 B-param LLM
(0.6066) to 463 K-param encoder (0.5797).

If the original data collection included **other physiological signals**, leveraging
them is the biggest possible lever on this problem:

| Modality | Expected impact on which skill | Why |
|---|---|---|
| **Heart rate variability (HRV)** | All three, biggest on equanimity & concentration | Parasympathetic tone directly proxies meditation depth; well-established in literature |
| **Breath rate / respiration** | Concentration, clarity | Slow steady breath = focused attention. Breathing irregularity directly reads as attention drift |
| **EEG (even consumer-grade)** | All three | Alpha/theta power asymmetry is *the* mindfulness biomarker. Even cheap forehead bands give usable signal |
| **GSR / electrodermal** | Equanimity | Sympathetic arousal — opposite of equanimity |

### Action item

Ask the data collection team: were any non-IMU signals collected? Smartwatches in the
study could have logged HR. If yes, this dominates every other lever in this document
combined.

### Expected gain

If HRV is available: **+5 to +15 pp test F1** is realistic, based on the meditation
literature. Cost: weeks of integration work, plus careful per-modality preprocessing.
If no other modalities exist: this thread is closed.

---

## 6. A "negative results" research contribution

### Observation

The last 30 days have accumulated 5+ failed experiments that each carry a real
methodological lesson:

| Failure | Lesson |
|---|---|
| Exps 22-25 architectural additions | Adding capacity to a 463 K encoder on 786 sessions overfits before it captures new signal |
| SSL on train+val data | User-disjoint splits punish cross-user pretraining |
| Today's temporal features on LLM | Long text prompts dilute attention; the 8 B LoRA cannot exploit feature density beyond its training distribution |
| Today's engineered features on encoder | Same overfit story; clarity is uniquely fragile |
| Cascaded fine-tune from Option A (Exp 8) | Loss continues to decrease while val F1 degrades — the classic post-saturation training collapse |
| Val/test divergence across Exps 12, 21b, 25, 27, 28 | Val sets < 150 sessions are unreliable for model selection on user-disjoint splits |

### Publication angle

A "what doesn't work and why" paper in this domain (wearable inference of subjective
mental states from small user-disjoint datasets) would be genuinely useful. There's a
methodological story:

1. **Small-dataset architectural additions** (capacity, ensembles, multi-task heads)
   provide no benefit and reliably regress one specific skill (clarity).
2. **Self-supervised pretraining** lifts the floor but requires careful linear-probe
   handoff — full fine-tune destroys the pretrained signal in 5 epochs.
3. **Val sets need at least 150 sessions across 15+ users** for reliable checkpoint
   selection on user-disjoint splits, or LOUO-CV.
4. **LLM-side feature engineering hits a hard ceiling** at the model's training distribution.
   Adding numeric features beyond ~80 dilutes attention without adding usable signal.
5. **Cross-modal model handoff** (LLM CoT + ML encoder per-skill) is more reliable
   than either modality alone — the *only* lever that consistently advanced our best
   number in the last month.

This would be a strong methodological contribution even without beating a particular
F1 number.

---

## Cross-cutting priorities

If we want to maximize **leaderboard gain per dollar / GPU-hour**:

1. **Other modalities (#5)** — if available, dominates everything. Check first.
2. **Opus rationale distillation** (existing FINDINGS plan) — ~$15, ~30 min retrain,
   targets the LLM concentration bottleneck directly.
3. **LLaVA-aligned with SSL multi-scale encoder** (existing FINDINGS plan) — first
   real cross-modal injection; the Exp 20 attempt failed because it used a weak encoder.
4. **Qwen3-8B comparison** — currently running; tests whether backbone matters.

If we want to maximize **research understanding**:

1. **LOUO-CV as the new measurement standard (#2)** — every future experiment becomes
   trustworthy.
2. **Failure-mode analysis (#1)** — understanding *why* additions hurt clarity would let
   us preempt future failures.
3. **Label-quality / ceiling analysis (#3)** — tells us when to stop.
4. **Negative-results paper (#6)** — captures everything above.

If we want to maximize **realistic deployment value**:

1. **User-effect modeling (#4)** — in a real deployed system, users would have history
   we could leverage. The benchmark's user-disjoint setup actually understates what's
   possible in production.
2. **Calibration / uncertainty estimation** — knowing *when the model is unsure* matters
   more than raw F1 for any clinical use of these predictions.

---

## 7. Retrain the LoRA on augmented feature prompts (deferred from 2026-05-12)

### Context — the strong negative-result pattern

By the end of 2026-05-12, we had run **seven additive feature/architecture experiments
in a row, all of which regressed**:

| # | Experiment | Side | Δ overall / Δ conc |
|---|---|---|---|
| 1 | Temporal-segment features (LLM cascade-CoT, with legend) | LLM | conc −2.80 pp |
| 2 | Temporal-segment features (LLM cascade-CoT, no legend) | LLM | conc −0.67 pp |
| 3 | Engineered FFT + event features (encoder, SSL-LP + aux) | encoder | overall −2.89 pp |
| 4 | Respiration features (encoder, SSL-LP + aux) | encoder | overall **−4.99 pp** |
| 5 | Respiration features (LLM cascade-CoT prompt) | LLM | conc **−1.77 pp** |
| 6 | SSL on train+val unlabelled data | encoder | overall −3.37 pp |
| 7 | 3-seed SSL-LP ensemble (naive avg + val-skill-select) | encoder | overall −1.92 pp |

In every LLM-side feature-addition experiment the confusion matrix shifted *toward
"medium"* (the most common class) and away from the extremes — same shape every time.

### Hypothesis (this section)

The skill-specific LoRA was trained on prompts containing **exactly the 74 base
features**. At inference time, when we add new features the LoRA has never seen as
input, it can't make use of them — it falls back to its training-distribution priors,
which centre around "medium" for this dataset. The new features *aren't irrelevant*;
they're **untrained inputs**. The right thing to do is *retrain the LoRA with the
augmented prompt format from scratch* and see whether it can then exploit them.

This hypothesis is testable cheaply and would resolve a major source of confusion in
our results so far.

### Experiment 7a — retrain skill-specific LoRA with respiration prompt

**Goal:** test whether the LoRA can learn to use respiration features when trained on
them, or whether they're genuinely uninformative.

**Setup:**
1. Use the existing `artifacts/sensor_cache_steps512_resp.npz` (74 + 12 = 86 features,
   built today by `build_resp_cache.py`)
2. Re-run `run_llm_lora.py --skill_specific` pointing at this NPZ via the existing
   load_data path. The dataset loader already produces the new `[RESPIRATION]` section
   when respiration feature keys are present in the feature dict — no code changes
   needed, just the NPZ swap.
3. Save adapter to `artifacts/llm_lora_skill_specific_resp/`
4. Evaluate with the cascade CoT prompt (`run_llm_conc_prompts.py --variants cascade
   --npz_path artifacts/sensor_cache_steps512_resp.npz`) but pointing the runner at
   the new LoRA dir

**Cost:** ~30 min training on a single 3090. Standard LoRA hyperparams (epochs=10,
batch=4 grad_accum=4 for Llama; batch=2 grad_accum=8 for Qwen).

**Decision criteria:**
- If retrained-LoRA test conc F1 ≥ 0.6143 (current cascade-CoT best): the
  zero-shot-add failure mode was real, and we should retrain whenever we add features
- If retrained-LoRA test conc F1 < 0.6143: respiration features genuinely don't carry
  net signal for this LoRA. Close the feature-engineering thread for good and pivot
  to Opus rationale distillation or other levers

**Expected outcome:** I'd weight this 50/50. The respiration features are clearly
discriminative (zone_minutes range 0-7.8 min across sessions), but if the LoRA's
74-feature representation already covers everything decodable from gross motion, the
respiration features may not add net signal.

### Experiment 7b — Claude Opus rationale distillation with respiration features

**Goal:** if 7a fails, the failure tells us the 8B LoRA *can't read* these features
in any useful way — even when retrained. The remaining lever is to teach the LoRA
*by example* using a stronger reasoner's rationales.

**Setup:**
1. For each train+val session × 3 skills (2,664 calls), build the augmented prompt
   (74 features + 12 respiration features) and call Claude Sonnet 4 via the
   Anthropic API with the **true label appended** as guidance. Sonnet produces a
   rationale that arrives at the true label, citing specific numerical evidence.
2. Filter chains where final label doesn't match true label (~5-10 % discard rate
   typical)
3. Train a new LoRA on `(prompt, rationale + answer)` triplets instead of `(prompt,
   answer)`. The LoRA's autoregressive loss now covers the rationale tokens.
4. Evaluate with the same cascade prompt as before

**Cost:** ~$13.50 in Sonnet 4 API charges (4 M input + 0.7 M output tokens, with
prompt caching on the shared sensor-text block). Plus ~30 min LoRA retrain.

**Decision criteria:**
- If retrained-with-rationales test conc F1 ≥ 0.62: rationale distillation is the
  right lever. Apply same recipe to clarity and equanimity. Could push hybrid into
  0.68+ territory.
- If <0.62: the bottleneck is data scarcity, not reasoning quality. Move to
  cross-modal architectures (LLaVA-aligned w/ SSL encoder), Qwen3-8B comparison
  (once that finishes), or accept the ceiling and write up the negative-result paper.

### Practical sequencing when resuming

1. **First:** check Qwen3-8B result from today's run (was still training when this
   section was written). If Qwen substantially beats Llama on cascade-CoT 74-feat
   prompts, do 7a/7b on Qwen instead — bigger model improvement compounds with
   any feature gain.
2. **Then:** run 7a (retrain with respiration prompt). Fast, no API cost. Resolves
   the "untrained inputs" hypothesis cleanly.
3. **Conditional on 7a:** if it works, build the full rationale dataset (7b);
   if it doesn't, move past feature engineering entirely.

### Files / paths already prepared

| Resource | Purpose |
|---|---|
| `respiration.py` | Original algorithm (preserved as-is) |
| `build_respiration_features.py` | Extracts 12 features per session from 100 Hz cache |
| `build_resp_cache.py` | Merges respiration features into LLM feature NPZ → 86 feats |
| `artifacts/respiration_features.npz` | (1026, 12) cached output |
| `artifacts/sensor_cache_steps512_resp.npz` | (1026, 86) merged cache for LLM use |
| `llm_mindfulness/feature_to_text.py` | Already emits `[RESPIRATION]` section when keys are present (just point dataset at the merged NPZ) |
| `run_llm_lora.py` | `--model_id`, `--dtype`, `--output_suffix` flags ready for swap |

So 7a is *one command away* whenever we want to run it:

```
python run_llm_lora.py --skill_specific \
    --output_suffix _resp \
    --epochs 10
# (the data path is currently hardcoded; either change NPZ_PATH at the top of the
#  script, or add a --npz_path CLI flag — small edit)
```

For 7b, the new file needed is `scripts/generate_sonnet_rationales.py` (Anthropic
SDK, prompt-cached, batched).

---

## 8. Qwen3-8B backbone integration (deferred from 2026-05-12)

### Context

Started a Qwen3-8B skill-specific LoRA on 2026-05-12 as a backbone-comparison
experiment. First attempt with fp16 OOMed; second attempt with batch=2 grad_accum=8
and fp16 produced **loss=NaN every epoch with val F1 stuck at random (~0.257)**.
Switched to bf16 — still NaN, still random val F1 across 3 epochs (~1.5 GPU-hours
wasted). Killed the run.

The fp16 → bf16 switch was the *obvious* fix but didn't resolve it, which means the
NaN is not a precision issue — it's a **prompt/label-alignment issue** specific to
Qwen3's chat template. Concrete observations:

- Qwen3 has built-in "thinking mode" — by default `apply_chat_template` may insert
  `<think>...</think>` tokens between the user prompt and the assistant's actual
  answer. The `MindfulnessLLMDataset` code was built around Llama-3.1's template,
  where the assistant prefix is a clean `<|start_header_id|>assistant<|end_header_id|>`.
  With thinking tokens injected, our label-masking that's supposed to ignore the
  prompt portion may mask too much (e.g., everything except the closing `</think>`),
  leaving no meaningful supervised target.
- `LABEL_TOKEN_IDS` is computed dynamically from `tokenizer.encode("low" / "medium" /
  "high")` so the token IDs themselves are correct (`[10303, 26086, 11892]` for Qwen3).
  The issue is *where* in the tokenized sequence those tokens land.
- The ordinal aux loss in `run_llm_lora.py` indexes into logits at a specific
  position; if Qwen3 places the answer at a different sequence index than Llama
  (because of thinking tokens), this index is wrong → NaN/garbage gradient flowing
  back through the LoRA params.
- "Right-padding was detected" warning emitted every epoch during val generation —
  separate but real issue. `tokenizer.padding_side = "left"` is set once in
  `build_model_and_tokenizer`, but the tokenizer's internal state may get reset on
  reload from the saved checkpoint dir.

### What needs to be done

The integration is **not** drop-in. Required code changes:

1. **`llm_mindfulness/dataset.py` — disable Qwen thinking mode in `__getitem__`**

   When calling `apply_chat_template`, pass `enable_thinking=False`:
   ```python
   prompt_text = self.tokenizer.apply_chat_template(
       messages, tokenize=False, add_generation_prompt=True,
       enable_thinking=False,   # NEW — Qwen3-specific; no-op for Llama
   )
   ```
   Confirm via inspection that the resulting prompt ends cleanly with the assistant
   prefix and NOT with `<think>` tokens.

2. **`llm_mindfulness/dataset.py` — verify label position alignment**

   The dataset's `__getitem__` produces `labels` by copying `input_ids` and replacing
   the prompt portion with `-100`. For Llama, the boundary is the end of
   `<|start_header_id|>assistant<|end_header_id|>\n\n`. For Qwen3, the boundary is
   `<|im_start|>assistant\n`. The code computes this by tokenizing the prompt-only
   version (no answer) and using its length as the mask boundary. *This should still
   work* in principle, but verify by dumping a sample example and confirming the
   answer token ("low" / "medium" / "high") is at a position with a real
   (non-`-100`) label.

3. **`run_llm_lora.py` — verify the ordinal aux loss index**

   The aux loss uses `logits[:, answer_pos, :]` where `answer_pos` is computed
   relative to the input sequence. With Qwen3's potentially-different prompt
   length, this position calculation needs to match. Add a debug print on first
   batch to confirm the position contains a valid logit distribution (not
   all-near-zero or NaN).

4. **`run_llm_lora.py` — re-set padding side after PEFT wrap**

   After `model = get_peft_model(model, lora_cfg)`, re-assert
   `tokenizer.padding_side = "left"`. PEFT may reset tokenizer state during the
   wrap.

5. **First run-protocol**: launch with `--dtype bfloat16 --epochs 1`, watch the
   first 20 training steps. If loss is finite, scale up to 10 epochs. If still
   NaN, add print statements at the loss computation to identify which term goes
   NaN first (main CE vs ordinal aux).

### Expected outcome (when resumed)

Qwen3 vs Llama on the same cascade-CoT prompt is a clean ablation. Two plausible
results:
- **Qwen3 wins by +1-3 pp on conc** → backbone matters; we ship Qwen.
- **Qwen3 within ±1 pp of Llama** → backbone doesn't matter for this task on this
  data scale; the 0.6143 we're seeing is genuinely the prompt-engineering ceiling.

Either result is informative. Don't expect a big win — Qwen3 is *better at reasoning
in general* but our prompts are quite shallow (74 numeric features + 4 reasoning
steps), so the reasoning gap may not show.

### Cost when resumed

- Code changes: 1-2 h of careful editing + dumping examples to verify alignment
- Training (10 epochs at batch=2 grad_accum=8 in bf16 on one 3090): **~3 h** (much
  slower than Llama's ~30 min — Qwen3 is deeper [36 vs 32 layers], the larger vocab
  inflates the lm_head, and bf16 is slower than fp16 on Ampere)
- Inference (cascade-CoT on val+test conc only): ~10 min

### Files prepared

- `run_llm_lora.py` already has `--model_id`, `--dtype`, `--output_suffix` flags
- `artifacts/llm_lora_skill_specific_qwen_fp16nan/` and
  `artifacts/llm_lora_skill_specific_qwen_oom/` contain the two failed runs' logs
  for reference
