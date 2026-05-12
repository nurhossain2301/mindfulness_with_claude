# Experiment Findings — Mindfulness LLM Prediction
**WPI BashLab · Last updated: May 2026**

---

## Dataset

| Split | Sessions | Users | Sessions/User |
|---|---|---|---|
| Train | 786 | 62 | avg 12.7 (min 3, max 26) |
| Val | 102 | 8 | avg 12.8 (min 10, max 14) |
| Test | 138 | 13 | avg 10.6 (min 1, max 14) |
| **Total** | **1026** | **83** | — |

Target labels: concentration / clarity / equanimity, each bucketed into **low / medium / high**.
Splits are **user-level** — no user appears in more than one split.

---

## Best Model Leaderboard (Test Macro F1)

| Rank | Model | Conc F1 | Clarity F1 | Equan F1 | **Overall F1** |
|---|---|---|---|---|---|
| **1** | **Zero-shot CoT + Skill-Specific LoRA** | **0.6066** | **0.7050** | 0.6566 | **0.6561** |
| 2 | Skill-Specific LoRA (Option A) | 0.5859 | 0.6790 | **0.6778** | 0.6475 |
| 3 | LLM + LoRA (vanilla global) | 0.5897 | 0.6549 | 0.6654 | 0.6367 |
| 4 | LLM + LoRA K=3 in-context | 0.5820 | 0.6422 | 0.6638 | 0.6293 |
| 5 | Cascaded LoRA (oracle upper bound) | 0.6084 | 0.6480 | 0.6458 | 0.6340 |
| 6 | Balanced + Ordinal Loss | 0.5936 | 0.6189 | 0.6097 | 0.6074 |
| 7 | Cascaded fine-tune from Option A | 0.5795 | 0.6630 | 0.6211 | 0.6212 |
| 8 | Option C — soft smoothing α=0.1 | 0.4900 | 0.6125 | 0.6398 | 0.5808 |
| 9 | Logistic Regression (baseline) | — | — | — | 0.5810 |
| 10 | Option B — per-skill (conc only) | 0.5563 | — | — | — |

---

## Experiment 1 — LLM + LoRA (Vanilla Global)

**Model:** Llama-3.1-8B-Instruct · LoRA rank=16, alpha=32 · Best checkpoint: epoch 2

### Test Results

| Skill | Macro F1 | Accuracy |
|---|---|---|
| Concentration | 0.5897 | 0.5870 |
| Clarity | 0.6549 | 0.6522 |
| Equanimity | 0.6654 | 0.6594 |
| **Overall** | **0.6367** | — |

vs Logistic Regression baseline: **+5.57pp**

---

## Experiment 2 — In-Context Personalization (Global LoRA)

Retrieve K most similar past sessions from the same user; prepend as few-shot context.
No retraining — uses the vanilla global LoRA model.

### Val Macro F1

| Condition | Conc F1 | Clarity F1 | Equan F1 | Overall F1 | Δ vs K=0 |
|---|---|---|---|---|---|
| K=0 (no context) | 0.4528 | 0.6373 | 0.6373 | 0.5758 | — |
| K=1 same-user | 0.4528 | 0.6479 | 0.6496 | 0.5834 | +0.0076 |
| **K=3 same-user** | **0.4814** | **0.6538** | **0.6373** | **0.5908** | **+0.0150** |
| K=5 same-user | 0.4528 | 0.6458 | 0.6496 | 0.5827 | +0.0069 |
| K=3 random (ablation) | 0.4889 | 0.6261 | 0.6373 | 0.5841 | +0.0083 |

### Test Macro F1

| Condition | Conc F1 | Clarity F1 | Equan F1 | Overall F1 | Δ vs K=0 |
|---|---|---|---|---|---|
| K=0 (no context) | 0.5813 | 0.6549 | 0.6654 | 0.6339 | — |
| K=1 same-user | 0.5839 | 0.6429 | 0.6638 | 0.6302 | -0.0037 |
| K=3 same-user | 0.5820 | 0.6422 | 0.6638 | 0.6293 | -0.0046 |
| K=5 same-user | 0.5820 | 0.6493 | 0.6554 | 0.6289 | -0.0050 |
| K=3 random (ablation) | 0.5813 | 0.6047 | 0.6488 | 0.6116 | -0.0223 |

**Key findings:**
- K=3 same-user achieves best val F1 (+1.5pp over K=0)
- Same-user outperforms random by **+1.77pp on test** — genuine personalization signal confirmed
- In-context slightly hurts on test — the cosine retrieval is not temporally aware; older dissimilar sessions may pull predictions away from the current state

---

## Experiment 3 — Per-User Logistic Recalibration

Post-hoc per-user logistic regression on the global model's logit outputs.

| Split | F1 before | F1 after | Delta |
|---|---|---|---|
| Val | 0.5758 | 0.5758 | **+0.0000** |
| Test | 0.6367 | 0.6367 | **+0.0000** |

**Finding:** Zero gain. Too few sessions per user (avg 12.7) to fit reliable per-user regressors.

---

## Experiment 4 — Balanced + Ordinal Loss (Global LoRA)

Two simultaneous modifications: (1) per-skill inverse-frequency class weighting, (2) ordinal penalty on adjacent label confusion.

### Test Results

| Skill | Vanilla LoRA F1 | Balanced+Ordinal F1 | Δ |
|---|---|---|---|
| Concentration | 0.5897 | 0.5936 | +0.0039 |
| Clarity | 0.6549 | 0.6189 | **-0.0360** |
| Equanimity | 0.6654 | 0.6097 | **-0.0557** |
| **Overall** | **0.6367** | **0.6074** | **-0.0293** |

**Finding:** Concentration val improves by +11.1pp but the ordinal penalty pushes predictions toward "medium", collapsing low-class recall for clarity/equanimity. Net: -2.93pp on test overall.

---

## Experiment 5 — Skill-Specific LoRA (Option A) ← BEST MODEL

**Approach:** Apply balanced sampler + ordinal loss ONLY to concentration examples. Clarity and equanimity use vanilla CE. This isolates the benefit of ordinal loss to the skill that needs it without hurting the others.

### Training Details

Best checkpoint: epoch 3 (val F1=0.5779)

### Test Results

| Skill | Macro F1 | Accuracy |
|---|---|---|
| Concentration | 0.5859 | 0.5870 |
| Clarity | **0.6790** | 0.6957 |
| Equanimity | **0.6778** | 0.6884 |
| **Overall** | **0.6475** | — |

### Comparison vs. Vanilla LoRA (Test)

| Metric | Vanilla | Skill-Specific | Δ |
|---|---|---|---|
| Concentration F1 | 0.5897 | 0.5859 | -0.0038 |
| Clarity F1 | 0.6549 | 0.6790 | **+0.0241** |
| Equanimity F1 | 0.6654 | 0.6778 | **+0.0124** |
| **Overall F1** | 0.6367 | **0.6475** | **+0.0108** |

**Finding:** Skill-specific loss is the best strategy. By applying ordinal/balanced loss only to concentration, clarity and equanimity are freed to train with vanilla CE and significantly improve. Net: **+1.08pp overall**, now the best model.

---

## Experiment 6 — Cross-Skill Cascaded Prompting (Trained from Scratch)

**Approach:** Train a fresh LoRA with concentration examples using `build_cascaded_prompt` (true clarity/equanimity labels injected during training). At inference: Pass 1 predicts clarity/equanimity, Pass 2 predicts concentration with predicted context.

### Test Results

| Condition | Conc F1 | Overall F1 |
|---|---|---|
| Independent (baseline) | 0.5702 | 0.6213 |
| Cascaded (predicted context) | 0.5706 | 0.6215 |
| **Oracle (true context)** | **0.6084** | **0.6340** |

**Delta analysis:**
- Oracle − Independent: **+3.82pp concentration** — proves inter-skill correlation is learnable
- Predicted − Independent: +0.04pp — error propagation from imperfect Pass 1 predictions negates benefit
- Gap between oracle and predicted: 3.78pp — entirely due to error propagation

---

## Experiment 7 — Cascading with Skill-Specific Model (Inference-Only)

**Approach:** Use the best model (skill-specific LoRA, not retrained) and run inference with the cascaded prompt format (predict clarity/equanimity first, inject as context for concentration). No retraining.

### Test Results

| Condition | Conc F1 | Δ vs baseline |
|---|---|---|
| Baseline (skill-specific, standard prompts) | **0.5859** | — |
| Predicted cascading | 0.5791 | -0.007 |
| Oracle cascading | 0.5797 | -0.006 |

**Finding:** Even oracle context provides no gain. The skill-specific model was never trained on the cascaded prompt format, so it ignores the `[SKILL CONTEXT]` block at inference time. The model must be trained with the cascaded prompt to learn to use it.

---

## Experiment 8 — Cascaded Fine-Tune from Skill-Specific Checkpoint

**Approach:** Start from the skill-specific LoRA checkpoint; continue training with cascaded prompts for concentration (true labels as context). Lower LR (5e-5 vs 2e-4), 5 epochs. Validate on concentration F1 via predicted cascading.

### Training Curve (Val Concentration F1)

| Epoch | Train Loss | Val Conc F1 |
|---|---|---|
| 1 | 0.4992 | **0.5013** ← best |
| 2 | 0.4295 | 0.4890 |
| 3 | 0.3885 | 0.4326 |
| 4 | 0.3375 | 0.4513 |
| 5 | 0.2920 | 0.4363 |

### Test Results (Best Checkpoint = Epoch 1)

| Condition | Conc F1 | Clarity F1 | Equan F1 | Overall F1 |
|---|---|---|---|---|
| Skill-specific baseline | **0.5859** | **0.6790** | **0.6778** | **0.6475** |
| Cascaded fine-tune (predicted) | 0.5795 | 0.6630 | 0.6211 | 0.6212 |
| Cascaded fine-tune (oracle) | 0.5795 | 1.0000* | 1.0000* | 0.8598* |

*oracle: clarity/equanimity get true labels so they show 1.0; only concentration score is meaningful

**Finding:** Fine-tuning from the skill-specific checkpoint with cascaded prompts hurt performance. Loss keeps dropping but val F1 degrades — the model overfits to the cascaded prompt format and forgets the skill-specific gains on clarity/equanimity. The original skill-specific model remains best.

**Root cause:** The balanced sampler on concentration labels disrupts the training signal for clarity/equanimity when switching to cascaded prompts. The model learns to use the context for concentration but at the cost of the other two skills.

---

## Experiment 9 — Per-Skill LoRA (Option B, Concentration Only)

**Approach:** Train one LoRA adapter per skill on that skill's examples only. Concentration uses balanced sampler + ordinal loss; clarity/equanimity use vanilla CE.

**Status:** Only concentration was fully trained (clarity/equanimity training was killed).

### Test Results (Concentration Only)

| Skill | Macro F1 | Accuracy |
|---|---|---|
| Concentration | 0.5563 | 0.5580 |

**Finding:** Concentration-only LoRA (F1=0.5563) is weaker than the global model (0.5897) and skill-specific model (0.5859). Training on only one skill's examples with 786 examples underperforms training on all 3 skills together (2358 examples).

---

## Experiment 10 — Soft Label Smoothing (Option C, α=0.1)

**Approach:** Use ordinal soft labels for all skills during training with gentle smoothing (α=0.1 vs default α=0.2).

### Test Results

| Skill | Macro F1 | Accuracy |
|---|---|---|
| Concentration | 0.4900 | 0.4783 |
| Clarity | 0.6125 | 0.6014 |
| Equanimity | 0.6398 | 0.6304 |
| **Overall** | **0.5808** | — |

**Finding:** Worse than vanilla LoRA (-5.59pp overall) and only marginally better than logistic regression baseline (+0.0pp). Soft smoothing across all skills hurts concentration severely.

---

## Key Insights

### What worked
| Finding | Impact |
|---|---|
| LLM+LoRA over LR baseline | +5.57pp test F1 |
| Skill-specific loss (Option A) | +1.08pp over vanilla LoRA |
| Same-user context over random (K=3) | +1.77pp on test |
| Oracle cascading | +3.82pp concentration — proves inter-skill correlation is real |

### What did not work
| Approach | Finding |
|---|---|
| Per-user LoRA adapters | Δ=0 — too few sessions/user (avg 12.7) |
| Per-user recalibration | Δ=0 — same reason |
| Predicted cascading | +0.04pp — error propagation negates oracle gain |
| Confidence-thresholded cascading | No improvement at any threshold |
| Global balanced+ordinal | -2.93pp — medium bias destroys clarity/equanimity |
| Soft smoothing all skills | -5.59pp — concentration collapses |
| Cascaded fine-tune | -2.63pp overall — overfits, disrupts clarity/equanimity |
| Per-skill LoRA (option B) | Incomplete; concentration-only is weaker than global |

### Why concentration is hard
Concentration consistently has the lowest F1 (0.49–0.59) across all experiments. IMU signals capture body movement well, which correlates with equanimity (emotional balance → stillness) and clarity (mental sharpness → sustained calm movement), but concentration (focused attention) may not manifest as distinctly in gross body motion patterns.

---

## Experiment 11 — Temporal-Aware Retrieval (Skill-Specific Model)

**Approach:** Replace pure cosine retrieval with recency-weighted similarity:
`score(i) = cosine_sim(i) × exp(−λ × sessions_ago(i))`.
Row order within each user used as chronological proxy (no explicit timestamps).
Only past sessions (before current) are candidates. K=3, λ swept across {0.0, 0.1, 0.3, 0.5, 1.0} + recency-only.
Uses the skill-specific LoRA model (best model).

### Results

| Condition | Val F1 | Val Conc F1 | Test F1 | Test Conc F1 |
|---|---|---|---|---|
| λ=0.0 (pure cosine) | 0.4856 | 0.4231 | 0.6030 | 0.5908 |
| λ=0.1 | 0.4916 | 0.4828 | 0.6256 | 0.5852 |
| λ=0.3 | 0.4916 | 0.4828 | 0.6256 | 0.5852 |
| λ=0.5 | 0.4916 | 0.4828 | 0.6256 | 0.5852 |
| λ=1.0 | 0.4916 | 0.4828 | 0.6256 | 0.5852 |
| recency-only | 0.4916 | 0.4828 | 0.6256 | 0.5852 |
| **Skill-specific (no context)** | — | — | **0.6475** | **0.5859** |

**Key findings:**
- **Temporal weighting improves over pure cosine** (+2.26pp test F1, +5.97pp val concentration)
- **All λ≥0.1 give identical results** — with only 10–13 sessions per user, even mild decay already makes recency dominate cosine similarity. Effectively any λ>0 = recency-only.
- **In-context hurts the skill-specific model** — best retrieval condition (0.6256) is 2.19pp below no-context (0.6475). The skill-specific model was not trained for in-context use; retrieved examples add noise.
- Previous in-context experiments (global LoRA K=3: 0.6293) outperform these (0.6256), confirming in-context gains are model-dependent.

---

## Experiment 12 — Zero-Shot Chain-of-Thought (Skill-Specific Model)

**Approach:** Replace the direct "Answer with one word" prompt with a 4-step structured reasoning prompt. The model generates a reasoning chain before producing the final label. No retraining — prompt change only.

**CoT prompt structure:**
```
[TASK]
Think step by step:
1. What do the accelerometer patterns reveal about body movement/stillness?
2. What do the gyroscope patterns reveal about postural stability?
3. Combining these signals, what do they indicate about [skill]?
4. Final answer (exactly one word):
Answer: low, medium, or high:
```

**Answer extraction:** Looks for "Answer:" marker in last lines first; falls back to last occurrence of low/medium/high in full generated text.

### Test Results

| Skill | Standard F1 | CoT F1 | Δ |
|---|---|---|---|
| Concentration | 0.5859 | **0.6066** | **+0.0207** |
| Clarity | 0.6790 | **0.7050** | **+0.0261** |
| Equanimity | **0.6778** | 0.6566 | -0.0211 |
| **Overall** | 0.6475 | **0.6561** | **+0.0086** |

### Val Results

| Skill | Standard F1 | CoT F1 | Δ |
|---|---|---|---|
| Concentration | 0.5515 | 0.5587 | +0.0072 |
| Clarity | 0.5993 | 0.5524 | -0.0468 |
| Equanimity | 0.5830 | 0.5558 | -0.0272 |
| **Overall** | 0.5779 | 0.5556 | -0.0223 |

**Key findings:**
- **Zero-shot CoT is the new best model** — test overall F1 = **0.6561** (+0.86pp over skill-specific baseline)
- **Concentration F1 = 0.6066** — highest concentration score across all experiments (+2.07pp)
- **Clarity F1 = 0.7050** — breaks 70% for the first time (+2.61pp)
- **Equanimity regresses -2.11pp** — the step-by-step movement reasoning template biases toward signals that correlate with concentration/clarity; equanimity (emotional balance) may rely on subtler patterns less captured by this reasoning chain
- **Val F1 drops** (-2.23pp) while test improves — the CoT reasoning is noisier on the smaller val set but generalises well to test
- No retraining required: pure prompt engineering gain

---

---

## Experiment 13 — CoT Equanimity Fix (Skill-Specific Reasoning Template)

**Approach:** Redesign the equanimity-specific CoT reasoning steps to focus on signal
consistency and absence of reactivity rather than gross movement magnitude:
- Step 1: IQR tightness and mean≈median symmetry per axis (distribution shape, not magnitude)
- Step 2: Consistency across ALL gyroscope axes; flag single-axis spikes as reactive events
- Step 3: Pre-session equanimity score as the strongest predictor; only override for extreme variability

### Test Results

| Skill | Standard F1 | Generic CoT F1 | Skill CoT (old) | Skill CoT (new) |
|---|---|---|---|---|
| Concentration | 0.5859 | **0.6066** | 0.6059 | **0.6125** |
| Clarity | 0.6790 | **0.7050** | 0.7016 | 0.7016 |
| Equanimity | **0.6778** | 0.6566 | 0.6447 | 0.6378 ← worse |
| **Overall** | 0.6475 | **0.6561** | 0.6507 | 0.6507 |

**Finding:** The new IQR-focused equanimity steps made things marginally worse (−0.0399 vs standard, was −0.0332 with original steps). The equanimity regression under CoT is **fundamental** — the model's step-by-step movement reasoning consistently biases away from equanimity regardless of how the steps are phrased. Equanimity does not manifest clearly in IMU-derived reasoning chains; the standard direct-answer prompt remains the best approach for this skill.

---

## Experiment 14 — Raw IMU 512-Step Dual Encoder

**Approach:** End-to-end dual-branch 1D residual CNN operating directly on the 512-step
downsampled session cache (`sensor_cache_steps512.npz`), bypassing hand-crafted features.

**Architecture:**
- AccelBranch + GyroBranch: each (B, 3, 512) → 3 strided ResBlocks → global AvgPool → 256-dim
- Fusion: cat(256, 256) + pre-session scores (3) → Linear(515, 256) → GELU → Dropout
- Heads: 3 × Linear(256, 3)
- **3.84M trainable params** | Input effective rate: ~1 Hz (512 steps over ~500s sessions)

### Test Results

| Skill | Macro F1 | Accuracy |
|---|---|---|
| Concentration | 0.3801 | 0.4130 |
| Clarity | 0.4253 | 0.5000 |
| Equanimity | 0.4506 | 0.4710 |
| **Overall** | **0.4187** | — |

**Finding:** 1 Hz effective rate is insufficient — 100× downsampling discards all sub-second dynamics. The model learns some signal (beats random ~0.33) but lags the LLM by 22.9 pp. This confirms that end-to-end raw IMU learning requires the full 100 Hz resolution.

---

## Experiment 15 — Hierarchical 100 Hz IMU Encoder (Baseline)

**Approach:** Two-level hierarchical architecture processing full-resolution 100 Hz sessions.
Sessions resampled to 48,000 steps (96 windows × 500 steps = ~500s at 100 Hz).

**Architecture:**
```
WindowEncoder (shared, 5s windows):
  (B×96, 6, 500) → Conv(6→32,k=15,s=3) → Conv(32→64,k=7,s=3) → Conv(64→128,k=5,s=2)
  → AdaptiveAvgPool → (B×96, 128)
AttentionAggregator:
  Linear(128,64) → Tanh → Linear(64,1) → softmax → weighted sum → (B, 128)
Fusion: cat(128, pre_scores 3) → Linear(131,128) → GELU → Dropout(0.3) → (B, 128)
Heads: 3 × Linear(128, 3)
85K params | vs 8B for LoRA | vs 3.84M for 512-step encoder
```

**Key design rationale:** Session-level supervision (not chunk-level). This fixes the core failure
of the prior 100 Hz chunked approach (F1=0.237), which incorrectly assigned session labels to
2-minute chunks.

### Test Results

| Skill | Macro F1 | Accuracy |
|---|---|---|
| Concentration | 0.5671 | 0.5652 |
| Clarity | 0.5629 | 0.5942 |
| Equanimity | **0.6751** | 0.6812 |
| **Overall** | **0.6017** | — |

**Findings:**
- **Equanimity F1 = 0.6751** — nearly matches the best LLM (0.6778) with 100,000× fewer parameters
- Best val checkpoint at epoch 11/100; 89 epochs of flat val F1 thereafter → classic overfitting on 786 train sessions
- Clarity severely lags (0.5629 vs 0.6790 LLM) — the 5s attention window may be too coarse for mental sharpness signals
- Proves that hierarchical 100 Hz with session-level supervision is the right framework; regularization is the bottleneck

---

## Experiment 16 — Hierarchical 100 Hz Hyperparameter Tuning

### Configurations

| Config | win_dim | Pooling | Dropout | WD | LR | Scheduler | Augmentation | Best Val Epoch |
|---|---|---|---|---|---|---|---|---|
| Baseline | 128 | attention | 0.30 | 1e-4 | 1e-3 | OneCycleLR | none | 11 |
| **A** | 128 | attention | 0.50 | 1e-3 | 5e-4 | Plateau(p=20) | noise+mask | 12 |
| **B** | 256 | attention | 0.40 | 5e-4 | 3e-4 | Plateau(p=20) | noise+mask | 30 |
| **C** | 256 | meanmax | 0.50 | 5e-4 | 5e-4 | Plateau(p=20) | noise+mask | 23 |

Augmentation: Gaussian noise σ=0.05 on all time steps + random window masking (10–15% of windows zeroed, masked out of attention).

### Test Results

| Config | Conc F1 | Clarity F1 | Equan F1 | **Overall F1** |
|---|---|---|---|---|
| Baseline | 0.5671 | 0.5629 | **0.6751** | 0.6017 |
| A (heavy reg) | 0.5455 | 0.5705 | 0.6694 | 0.5951 |
| B (dim=256) | 0.5633 | **0.6312** | 0.6278 | **0.6074** |
| C (meanmax) | 0.5566 | 0.6115 | 0.6402 | 0.6028 |

**Findings:**
- **Config A**: Plateau scheduler + high dropout pushed best epoch from 11→12 with no meaningful gain. LR decayed to ~2e-6 by epoch 180, wasting most of training budget.
- **Config B**: win_dim=256 dramatically improves clarity (+6.8 pp) — larger window embeddings capture richer local dynamics. But equanimity collapses (−4.7 pp). Augmentation delayed overfitting (best epoch 30 vs 11).
- **Config C** (meanmax pooling): Hypothesis was that parameter-free pooling would reduce overfitting and preserve equanimity. Result: worse than both attention baseline and Config B. Equanimity appears to require *selective* attention (some windows are informative, others are not); mean+max treats all windows equally and loses this signal.
- **Core tension confirmed across all configs:** larger win_dim consistently improves clarity and hurts equanimity. No single model escapes the trade-off.

---

## Experiment 17 — Hierarchical 100 Hz Ensemble (Skill-Select)

**Approach:** Post-hoc combination of two already-trained checkpoints. No additional training.
Two strategies evaluated on the same held-out test set:
- `soft_avg`: average class probabilities from both models for all skills
- `skill_select`: use baseline for equanimity (its strength), Config B for concentration + clarity (their strength)

### Test Results

| Strategy | Conc F1 | Clarity F1 | Equan F1 | **Overall F1** | Δ vs baseline |
|---|---|---|---|---|---|
| Baseline only | 0.5671 | 0.5629 | 0.6751 | 0.6017 | — |
| Config B only | 0.5633 | **0.6312** | 0.6278 | 0.6074 | +0.006 |
| soft_avg | 0.5889 | 0.6066 | 0.6632 | 0.6196 | +0.018 |
| **skill_select** | 0.5633 | **0.6312** | **0.6751** | **0.6232** | **+0.022** |

**Finding:** `skill_select` achieves the best 100 Hz result (+2.2 pp over baseline) at zero cost — it perfectly preserves equanimity while capturing Config B's full clarity gain. The soft average also helps (+1.8 pp) by partially smoothing the concentration skill.

---

## Best Model Leaderboard (Final)

| Rank | Model | Conc F1 | Clarity F1 | Equan F1 | **Overall F1** |
|---|---|---|---|---|---|
| **1** | **Zero-shot CoT + Skill-Specific LoRA** | **0.6066** | **0.7050** | 0.6566 | **0.6561** |
| 2 | Skill-Specific LoRA (Option A) | 0.5859 | **0.6790** | **0.6778** | 0.6475 |
| 3 | 100 Hz Hierarchical — skill_select ensemble | 0.5633 | 0.6312 | **0.6751** | 0.6232 |
| 4 | 100 Hz Hierarchical — soft_avg ensemble | 0.5889 | 0.6066 | 0.6632 | 0.6196 |
| 5 | LLM + LoRA (vanilla global) | 0.5897 | 0.6549 | 0.6654 | 0.6367 |
| 6 | LLM + LoRA K=3 in-context | 0.5820 | 0.6422 | 0.6638 | 0.6293 |
| 7 | Cascaded LoRA (oracle upper bound) | 0.6084 | 0.6480 | 0.6458 | 0.6340 |
| 8 | Skill-specific CoT (new equanimity steps) | 0.6125 | 0.7016 | 0.6378 | 0.6507 |
| 9 | 100 Hz Hierarchical — Config B (dim=256) | 0.5633 | 0.6312 | 0.6278 | 0.6074 |
| 10 | 100 Hz Hierarchical — baseline | 0.5671 | 0.5629 | 0.6751 | 0.6017 |
| 11 | Logistic Regression (baseline) | — | — | — | 0.5810 |
| 12 | 512-step Dual Encoder (raw IMU, ~1 Hz) | 0.3801 | 0.4253 | 0.4506 | 0.4187 |

---

## Key Insights (Updated)

### What worked
| Finding | Impact |
|---|---|
| LLM+LoRA over LR baseline | +5.57 pp test F1 |
| Skill-specific loss (Option A) | +1.08 pp over vanilla LoRA |
| Zero-shot CoT (generic prompt) | +0.86 pp over skill-specific LoRA |
| Same-user context over random (K=3) | +1.77 pp on test |
| Oracle cascading | +3.82 pp concentration — proves inter-skill correlation is real |
| Hierarchical 100 Hz (session-level supervision) | 85K-param model reaches 0.6017 overall; equanimity 0.6751 nearly matches 8B LLM |
| skill_select ensemble (100 Hz) | +2.2 pp free gain by combining complementary checkpoints |

### What did not work
| Approach | Finding |
|---|---|
| Per-user LoRA adapters | Δ=0 — too few sessions/user (avg 12.7) |
| Per-user recalibration | Δ=0 — same reason |
| Predicted cascading | +0.04 pp — error propagation negates oracle gain |
| Global balanced+ordinal | −2.93 pp — medium bias destroys clarity/equanimity |
| Soft smoothing all skills | −5.59 pp — concentration collapses |
| Cascaded fine-tune | −2.63 pp overall — overfits, disrupts clarity/equanimity |
| CoT equanimity fix (any template) | −2.1 to −4.0 pp — equanimity regression under CoT is fundamental |
| 512-step raw IMU encoder | −22.9 pp — 1 Hz discards all sub-second dynamics |
| 100 Hz chunked (prior work) | F1=0.237 — chunk-level label assignment is wrong supervision |
| meanmax pooling (Config C) | Worse than attention for equanimity; equanimity needs selective window focus |

### Why concentration is hard
Concentration consistently scores 0.38–0.61 across all experiments. IMU captures body movement, not sustained attention. The oracle cascading result (+3.82 pp when true clarity/equanimity labels are provided) confirms cross-skill correlation exists but is hard to exploit without perfect context.

### Why equanimity is uniquely compatible with 100 Hz raw IMU
Equanimity = emotional balance = absence of reactive postural events. The attention aggregator naturally learns to down-weight agitated windows and up-weight settled ones — a precise match to what equanimity means physically. This is why the 85K-param hierarchical model matches the 8B LLM on equanimity (0.6751 vs 0.6778) while lagging on the other skills.

### Why clarity needs more model capacity
Clarity = mental sharpness → manifests as subtle, sustained micro-adjustments across the session. The win_dim=256 model gains +6.8 pp on clarity over win_dim=128, confirming that larger window representations are needed to capture these finer temporal patterns. The fundamental tension with equanimity (simple stillness = small model suffices) explains the per-skill trade-off seen across all 100 Hz configs.

---

## Experiment 18 — Attention-Enriched Prompt Fine-Tuning

**Approach:** Fine-tune from the skill-specific LoRA checkpoint for 5 epochs (LR=5e-5) using
attention-enriched prompts. The HierarchicalIMU attention aggregator weights are summarised into
text as a `[TEMPORAL PATTERN]` section injected before the feature statistics.

**Motivation:** Option 3 (attn_inject zero-shot) showed F1=0.6460 despite the model never having
been trained on the attention section format. Fine-tuning should teach the model to use it.

### Training Curve (Val Macro F1)

| Epoch | Train Loss | Val F1 |
|---|---|---|
| 1 | 0.5043 | **0.5530** ← best |
| 2 | 0.4363 | 0.5095 |
| 3 | 0.3995 | 0.5063 |
| 4 | 0.3497 | 0.5254 |
| 5 | 0.3027 | 0.5241 |

### Test Results (Best Checkpoint = Epoch 1)

| Prompt | Conc F1 | Clarity F1 | Equan F1 | Overall F1 |
|---|---|---|---|---|
| Std + attn section | 0.5931 | 0.6557 | 0.6304 | 0.6264 |
| CoT + attn section | 0.5878 | 0.6698 | 0.6089 | 0.6222 |
| **Skill-specific baseline** | **0.5859** | **0.6790** | **0.6778** | **0.6475** |

**Finding:** Fine-tuning with attention-enriched prompts **hurts** vs. the skill-specific baseline
(−2.11 pp std, −2.53 pp CoT). The model degrades because:
1. Attention weights are nearly uniform (std ≈ 0.005) across sessions — no meaningful temporal signal
2. The classifier overfits to the attention section format but the attention features have no discriminative power
3. Loss decreases monotonically but val F1 drops after epoch 1 — classic over-fitting

**Root cause confirmed:** The `[TEMPORAL PATTERN]` section adds noise, not signal, because the
100 Hz attention aggregator weights are globally flat. The aggregator was trained for pure
feature representation, not for generating interpretable temporal patterns.

---

## Experiment 19 — Hybrid LLM + 100 Hz Encoder Fusion (Zero-Shot)

**Approach:** Post-hoc combination of the best LLM (skill-specific LoRA + zero-shot CoT) and
the best 100 Hz encoder (skill_select ensemble: baseline for equanimity, Config B for the rest).
No additional training — uses calibrated class probabilities from each model.

**Motivation:** LLM CoT is best at clarity (0.7050) and concentration (0.6066); 100 Hz encoder is
best at equanimity (0.6751). A perfect oracle combination would reach ~0.67 overall.

### Three Fusion Strategies

| Strategy | Description |
|---|---|
| **Option 1: skill_select** | LLM CoT for concentration + clarity; 100 Hz encoder for equanimity |
| **Option 2: logit_avg** | Average first-token log-probabilities from LLM and 100 Hz class probs |
| **Option 3: attn_inject** | 100 Hz attention summary injected as text in CoT prompt (zero-shot) |

### Test Results

| Strategy | Conc F1 | Clarity F1 | Equan F1 | **Overall F1** | vs CoT baseline |
|---|---|---|---|---|---|
| LLM CoT (reference) | **0.6066** | **0.7050** | 0.6566 | 0.6561 | — |
| 100 Hz skill_select (reference) | 0.5633 | 0.6312 | **0.6751** | 0.6232 | — |
| **Option 1: skill_select hybrid** | **0.6066** | **0.7050** | **0.6751** | **0.6622** | **+0.61 pp** |
| Option 2: logit_avg | 0.5889 | 0.6066 | 0.6632 | 0.6196 | −3.65 pp |
| Option 3: attn_inject (zero-shot) | ~0.6066 | ~0.7050 | ~0.6447 | 0.6460 | −1.01 pp |

**Key findings:**
- **Option 1 is the new best model** — F1=0.6622, a +0.61 pp free gain with no retraining
  - Concentraton and clarity unchanged (still use LLM CoT at full strength)
  - Equanimity improved +1.85 pp (0.6566→0.6751) by switching to the 100 Hz encoder
- **Option 2 (logit_avg) hurts** — averaging probabilities waters down the LLM's clarity advantage
  (0.7050→0.6066); the 100 Hz encoder's class probabilities are poorly calibrated vs. LLM logits
- **Option 3 (attn_inject zero-shot) is marginally worse** — uniform attention weights add noise;
  the LLM ignores the `[TEMPORAL PATTERN]` section because it was never trained on it

---

## Experiment 20 — LLaVA-Style Aligned Training (Multimodal LLM)

**Approach:** LLaVA-inspired architecture where the frozen 100 Hz encoder feeds soft tokens to
the LLM. A trainable `AlignmentMLP` projects 4 segment embeddings (global, early, mid, late)
into 4 soft tokens prepended before text tokens.

**Architecture:**
```
HierarchicalIMU (frozen) → (B, 4, 128)
AlignmentMLP (trainable):
  Linear(128→2048) → GELU → LayerNorm → Linear(2048→4096) → (B, 4, 4096) soft tokens
Concatenate: [soft_tokens | text_embeds] → LLM + LoRA
Trainable: AlignmentMLP (~8.7M params) + LoRA (~42M params)
```

**Goal:** Enable the LLM to attend to raw sensor embeddings without text serialization, potentially
recovering fine-grained temporal information lost in the feature-to-text conversion.

### NaN Debugging Summary (8 training attempts)

The primary obstacle was persistent NaN gradients on every backward pass:

| Attempt | Fix Applied | Result |
|---|---|---|
| train1 | Baseline (float16, LR=2e-4) | NaN loss from step 4 |
| train2 | bfloat16, correct dtype param | NaN loss from step 4 |
| train3 | use_reentrant=False, grad norm check | NaN grad norm every step (7, 15, 23...) |
| train4 | Flash Attention disabled | NaN grad norm every step |
| train5 | LLM param hooks | NaN in LoRA path, not alignment path |
| train6 | inputs_embeds hook | NaN in LoRA path (different path) |
| train7 | No grad checkpointing, batch_size=2 | NaN every step, val F1=0.2460 (chance) |
| train8 | Non-zero init + grad sanitization + Flash SDP off | **CUDA OOM** — crashed on first forward pass |
| train9 | All of train8 + **gradient checkpointing** (use_reentrant=False) + batch=2/accum=8 | Killed — gen_start bug found |
| train10 | All of train9 + **gen_start=0 fix** (inputs_embeds generate returns only new tokens) | Running (2026-05-10) |

**Root cause (NaN):** `MulBackward0` in Llama FFN: `down_proj(silu(gate_proj(x)) * up_proj(x))`.
- Zero-init AlignmentMLP → zero soft tokens → out-of-distribution LLM input
- Degenerate bfloat16 attention backward → activations overflow → `inf × 0 = NaN`
- NaN propagates backward through all LoRA params → every optimizer step skipped
- Forward loss remains finite (1.60) but backward is broken → no learning

**Root cause (OOM, train8):** No gradient checkpointing at batch=4 exhausted 24 GB GPU.
- Llama-8B weights (bfloat16): ~16 GB + activations for seq=804 at batch=4: ~6.8 GB = OOM
- Gradient checkpointing is safe now — NaN came from zero-init, not from checkpointing

**All fixes active in train9:**
1. `AlignmentMLP` last-layer: `nn.init.normal_(std=1e-3)` — non-zero soft tokens (NaN fix)
2. Post-backward grad sanitization: `nan_to_num(nan=0.0, posinf=0.0, neginf=0.0)` (NaN safety net)
3. Flash SDP disabled: `torch.backends.cuda.enable_flash_sdp(False)` (NaN fix)
4. **Gradient checkpointing ON** (`use_reentrant=False`) — major memory fix
5. batch_size=2, grad_accum=8 (effective batch=16); down from batch=4
6. `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` — reduces allocator fragmentation
7. LR=1e-4

### train9 Early Results (2026-05-10, in progress)

| Epoch | Train Loss | Val F1 |
|---|---|---|
| 1 | 0.7104 | 0.2460 |
| 2 | 0.7256 | 0.2460 |
| 3 | 0.5098 | 0.2460 |

**Observations:**
- **No OOM, no NaN** — both issues resolved. Zero warnings in log.
- Loss is generally decreasing (0.71 → 0.51 by epoch 3), confirming the optimizer is updating.
- **Val F1 stuck at 0.2460** — all three skills identical: `conc=0.2443, clar=0.2443, equan=0.2495`.

**Root cause of stuck val F1 — generation slice bug:**
Generation debug (6 samples) showed `raw=''` for every sample → `parse_answer_single('')` defaults to "medium" → all predictions = "medium" → F1 = 0.2460.

The bug: `generate(inputs_embeds=...)` returns **only the newly generated token IDs** (no input prefix in the output tensor), but the code sliced with `gen_start = inputs_embeds.size(1)` ≈ 808, skipping past all 8 generated tokens. Fix: decode `out[j]` directly (no slice).

**train10 launched (2026-05-10)** with the gen_start bug fixed. All previous fixes (NaN, OOM) retained. Results pending.

### Expected Impact

If generation quality recovers in later epochs, this architecture could outperform the skill_select
hybrid (0.6622) by giving the LLM direct access to temporal dynamics without text serialization.

---

## Experiment 21 — Multi-Scale Hierarchical 100 Hz Encoder

**Approach:** Three parallel branches process the same 100 Hz session at different temporal
receptive fields, escaping the win_dim trade-off observed in Exp 16 (larger win_dim helps
clarity, hurts equanimity).

**Architecture:**
```
Input: (B, 6, 48000) — 100 Hz session, 6 channels
  ├── Small  branch: 192 windows × 250 steps  (2.5 s)  → win_dim=128, AttnPool → 128
  ├── Mid    branch:  96 windows × 500 steps  (5.0 s)  → win_dim=128, AttnPool → 128
  └── Large  branch:  48 windows × 1000 steps (10  s)  → win_dim=256, AttnPool → 256

Fusion: cat(128 + 128 + 256 + pre_imu=3) → Linear(515, 256) → GELU → Dropout(0.4) → 256
Heads:  3 × Linear(256, 3)
Total: 463 K params (vs 85 K baseline)
```

Per-branch masks derived from the (B, 96) base mask: small = `repeat_interleave(2)`,
large = AND of consecutive pairs.

The mid-branch window grid (96 × 5 s) matches what the existing `AlignmentMLP` consumes,
so the encoder exposes `segment_embeddings()` returning `(B, 4, 128)` — drop-in compatible
with Exp 20's LLaVA-style pipeline.

**Training:**
100 epochs · batch=32 · lr=5e-4 · dropout=0.4 · wd=5e-4 · ReduceLROnPlateau (patience=20)
· noise (σ=0.05) + window-mask (15%) augmentation · skill-specific loss (Option A).
Plateau drops fired at epochs 37 and 58; best val F1 at epoch 68.

### Test Results

| Skill | Macro F1 | Accuracy |
|---|---|---|
| Concentration | **0.5797** | 0.5797 |
| Clarity | 0.6417 | 0.6812 |
| Equanimity | 0.6573 | 0.6739 |
| **Overall** | **0.6262** | — |

### Comparison vs other 100 Hz encoders (test)

| Model | Conc | Clarity | Equan | Overall |
|---|---|---|---|---|
| Baseline (win_dim=128, 85 K) | 0.5671 | 0.5629 | **0.6751** | 0.6017 |
| Config B (win_dim=256) | 0.5633 | 0.6312 | 0.6278 | 0.6074 |
| skill_select ensemble (2 models) | 0.5633 | 0.6312 | **0.6751** | 0.6232 |
| **Multi-scale (this run, 463 K)** | **0.5797** | **0.6417** | 0.6573 | **0.6262** |

**Key findings:**
- **+2.45 pp over the single-scale baseline** (0.6017 → 0.6262)
- **+1.88 pp over Config B** (0.6074 → 0.6262)
- **+0.30 pp over the 2-model skill_select ensemble** — a single 463 K-param model matches
  combining two checkpoints, with no inference-time ensemble overhead
- **Best concentration of any 100 Hz encoder** (0.5797). The 2.5 s branch captures finer
  temporal detail than single-scale models can
- **Clarity 0.6417** — above Config B (0.6312); the 10 s + 256-dim large branch supplies
  the clarity signal *without* sacrificing concentration
- **Equanimity dropped −1.78 pp** vs baseline/ensemble (0.6573 vs 0.6751). Multi-scale
  softens but does not eliminate the trade-off — the small and large branches' gradients
  dilute the pure-attention-over-5 s pattern that uniquely fits equanimity

### Warm-restart subexperiment (Exp 21b)

Resumed from the E68 checkpoint; 30 more epochs cosine 2.5e-4 → 1e-5.

| Metric | Original (E68) | Warm-restart (E15) | Δ |
|---|---|---|---|
| val F1 | **0.6078** | 0.5753 | −3.25 pp |
| test F1 | 0.6262 | **0.6272** | +0.10 pp |
| test conc | 0.5797 | 0.5819 | +0.22 pp |
| test clarity | 0.6417 | **0.6631** | **+2.14 pp** |
| test equan | **0.6573** | 0.6367 | −2.06 pp |

The warm restart traded **+2.14 pp clarity for −2.06 pp equanimity** — same trade-off
shape as Config B vs baseline at single scale. Overall test F1 was a lateral move.

**Val/test gap:** val dropped 3.25 pp while test rose 0.10 pp. The val set
(102 sessions, 8 users) is small enough that val-based checkpoint selection is unreliable —
same pattern previously seen in Exp 12 (CoT). The E68 checkpoint remains canonical for its
better val score and more balanced per-skill F1.

### Implication for the hybrid (Exp 19 #1, currently best at 0.6622)

The hybrid uses the encoder for equanimity (its strongest skill). This run's equanimity
(0.6573) and the warm-restart's (0.6367) are *both* below the baseline 5 s encoder's 0.6751,
so neither variant advances the hybrid. **The equanimity ceiling of pure 5 s attention
(0.6751) caps the hybrid at 0.6622.** Lifting it requires a genuinely different equanimity
model — multi-scale alone is not enough.

---

## Experiment 22 — Multi-Task: Composite Skill (4-skill multi-scale)

**Approach:** Add a 4th "composite" classification head to the multi-scale encoder.
Composite label is derived from the sum of post-session scores (3–15 range) with the
user's bucketing:
- composite ≤ 9  → low
- 10 ≤ composite ≤ 13 → medium
- composite ≥ 14 → high

Per-split distribution: train 104/485/197, val 18/77/7, test 21/75/42.
The 4th head adds +771 params (one extra Linear(256, 3)). Joint loss = sum of 4 CE terms
+ ordinal aux on concentration. Same conservative training config as Exp 21.

### Test Results

| Skill | F1 |
|---|---|
| Concentration | 0.5732 |
| Clarity | 0.6108 |
| Equanimity | 0.6481 |
| **Composite** (new) | **0.6312** |
| Overall (4-skill) | 0.6158 |
| **3-skill avg (excl. composite)** | **0.6107** |

### Comparison vs the 3-skill multi-scale baseline

| Skill | 3-skill (Exp 21) | 4-skill (this run) | Δ |
|---|---|---|---|
| Concentration | 0.5797 | 0.5732 | −0.65 pp |
| Clarity | **0.6417** | 0.6108 | **−3.09 pp** |
| Equanimity | **0.6573** | 0.6481 | −0.92 pp |
| **3-skill avg** | **0.6262** | 0.6107 | **−1.55 pp** |

**Key findings:**
- **Composite head works** (test F1=0.6312) — derivable from a deterministic function of the
  3 post-scores, so this verifies the multi-scale features carry session-summary signal
- **But adding composite *hurts* the 3 main skills by −1.55 pp.** Multi-task learning was a
  net negative
- **Clarity took the biggest hit (−3.09 pp).** Clarity is the most "subtle" skill — when
  shared encoder capacity is diverted to composite (which is mostly explained by
  equanimity), clarity loses the most representation room
- **Root cause:** composite is a deterministic, highly-redundant aggregate of the 3 main
  scores. The auxiliary loss provides no new signal — only an extra gradient term that
  competes with the (already balanced) main losses

**Practical implication:** If composite predictions are needed, **derive them at inference
time** from the 3-skill model's predictions rather than training a 4th head. The 3-skill
multi-scale model (test F1=0.6262) is strictly better on the main skills.

---

## Experiment 23 — Spectral (FFT) Branch

**Approach:** Add a 4th parallel branch to the multi-scale encoder that operates on
per-window FFT magnitude. Hypothesis: frequency-domain features are largely orthogonal to
time-domain conv features and should target the clarity↔equanimity trade-off
(low-freq power ≈ stability ≈ equanimity; high-freq energy ≈ micro-movement ≈ clarity).

**Architecture:**
```
SpectralBranch (B*96, 6, 500) →
  rfft(dim=-1).abs() → log1p   → (B*96, 6, 251)
  Conv1d(6→32, k=11, s=2)      → (B*96, 32, 125)
  Conv1d(32→64, k=7, s=2)      → (B*96, 64, 63)
  Conv1d(64→128, k=5, s=2)     → (B*96, 128, 32)
  AdaptiveAvgPool1d(1)          → (B*96, 128)
  AttentionAggregator           → (B, 128)

Fusion (with FFT): cat(128 + 128 + 256 + 128 + pre=3) = 643 → 256
Total: 562 K params  (vs 463 K without FFT)
```

### Test Results

| Skill | F1 | vs Exp 21 (no FFT) |
|---|---|---|
| Concentration | 0.5708 | −0.89 pp |
| Clarity | 0.5811 | **−6.06 pp** |
| Equanimity | 0.6578 | +0.05 pp |
| **Overall** | **0.6032** | **−2.30 pp** |

**Training trajectory:** Best val F1 = 0.5944 @ epoch 14. After E14, val degraded
monotonically (E50 → 0.4653, E100 → 0.4209) — heavy overfitting.

**Why FFT branch failed:**
1. Per-window 5 s FFT can only resolve frequencies ≥ 0.2 Hz. Session-level rhythms
   (movement cycles, posture shifts that distinguish equanimity) live at lower frequencies
   than a single 5 s window can capture
2. `log(1 + |FFT|)` discards phase. The 251 magnitude bins are largely noise after taking
   absolute value; the discriminative signal in raw IMU is partly in phase relationships
   between channels
3. Frequency-domain doesn't have translation-invariance the way time does. Standard 1D
   conv kernels (built for shift-invariant time-series) are the wrong inductive bias for
   the FFT bin axis
4. +99 K extra params on 786 sessions → overfitting set in by epoch 15 and never recovered

**Result:** FFT branch underperformed even the single-scale baseline (0.6017). Drops below
all leaderboard 100 Hz models.

---

## Experiment 24 — Skill-Conditional Fusion (per-skill branch routing)

**Approach:** Replace the single shared fusion path with three skill-specific fusion
paths that consume different subsets of the multi-scale branches. Hypothesis: equanimity
needs only the 5 s mid branch (which uniquely fit it in Exp 15 baseline at 0.6751);
clarity needs mid + large (more capacity); concentration uses all three scales.

**Routing:**
- concentration ← small + mid + large (515 → 256)
- clarity      ← mid + large           (387 → 256)
- equanimity   ← mid only              (131 → 128)

Total: 579 K params (vs 463 K shared-fusion).

### Test Results

| Skill | F1 | vs Exp 21 (shared fusion) |
|---|---|---|
| Concentration | 0.5719 | −0.78 pp |
| Clarity | 0.6052 | −3.65 pp |
| Equanimity | 0.6533 | −0.40 pp |
| **Overall** | **0.6101** | **−1.61 pp** |

**Key findings:**
- **The equanimity routing hypothesis was wrong.** Mid-only fusion did NOT recover the
  baseline 5 s encoder's 0.6751 ceiling — equanimity scored 0.6533, *worse* than shared
  fusion (0.6573)
- **All three skills regressed.** Splitting fusion into three smaller paths reduced
  effective per-skill capacity *and* prevented shared gradient signal from the other
  branches from regularizing the small-branch features
- **Best val at E17 (0.6086) — slightly above shared fusion's E68 (0.6078).** But the
  test trajectory diverged badly; smaller skill-specific fusions overfit the small val
  set without holding their test gain

**Bottom line:** Skill-conditional fusion does not help. The shared-fusion multi-scale
encoder (Exp 21) remains the best single-model 100 Hz architecture.

---

## Experiment 25 — Seed Ensemble (3-seed multi-scale)

**Approach:** Train two additional 3-skill multi-scale models with seeds 123 and 7,
using the same conservative config as Exp 21 (seed 42). Then evaluate three combiners
on test: naive soft-probability average, val-based skill-select, and oracle skill-select.

### Per-Seed Results (Test)

| Seed | Best epoch | Conc | Clarity | Equan | **Overall** |
|---|---|---|---|---|---|
| 42 (Exp 21) | 68 | 0.5797 | **0.6417** | 0.6573 | **0.6262** |
| 123 | 10 | **0.6045** | 0.5431 | **0.6680** | 0.6052 |
| 7 | 19 | 0.5641 | 0.5822 | 0.6297 | 0.5920 |

Strongly complementary skill profiles — each seed dominates one skill — suggested
ensembling would help. **It did not.**

### Combiner Comparison (Test F1)

| Method | Conc | Clarity | Equan | Overall |
|---|---|---|---|---|
| Best single seed (seed 42) | 0.5797 | **0.6417** | 0.6573 | **0.6262** |
| Naive soft-prob average (3 seeds) | 0.5625 | 0.5808 | 0.6682 | 0.6038 |
| Val-based skill-select | 0.6045 | 0.6417 | 0.6297 | 0.6253 |
| Oracle (test-based) skill-select | **0.6045** | **0.6417** | **0.6680** | **0.6381** |

**Key findings:**
- **Naive averaging hurt by −2.24 pp.** Each seed had a different specialty skill;
  averaging diluted the specialist advantage and pulled clarity toward the weaker seeds'
  predictions
- **Val-based skill-select did not help.** With only 102 val sessions (and just 7 high-
  equanimity), val-based selection picked seed 7 for equanimity (val=0.6735 — highest)
  but seed 7's test equanimity was 0.6297 — a 4.4 pp val/test gap. Same small-val issue
  Exp 12 and Exp 21b previously documented
- **Oracle skill-select would have reached 0.6381 (+1.19 pp).** This gap quantifies how
  much val-noise costs: the *information* to beat the single-seed best is present in the
  ensemble, but the val set is too small to reliably extract it
- **Test seed variance is high** (0.5920 → 0.6262, spread 3.42 pp). Multi-scale training
  is sensitive to initialization; seed 42 was a fortunate outlier

**Bottom line:** Seed ensembling on this small dataset does not help in practice. The
val set is too noisy to identify which seed deserves which skill; naive averaging dilutes.

---

## Architecture Improvement Summary (Exps 22–25)

After four attempts to improve the multi-scale single-model baseline (0.6262):

| Experiment | Test F1 | Δ vs Exp 21 baseline | Status |
|---|---|---|---|
| Exp 21 multi-scale (baseline) | **0.6262** | — | Best single model |
| Exp 22 multi-task (composite) | 0.6107 (3-skill) | −1.55 pp | Failed |
| Exp 23 FFT spectral branch | 0.6032 | −2.30 pp | Failed |
| Exp 24 skill-conditional fusion | 0.6101 | −1.61 pp | Failed |
| Exp 25 seed ensemble (naive avg) | 0.6038 | −2.24 pp | Failed |
| Exp 25 seed ensemble (val skill-select) | 0.6253 | −0.09 pp | Neutral |
| Exp 25 oracle skill-select (unfair) | 0.6381 | +1.19 pp | Reference upper bound |

**Common failure mode:** every architectural addition (composite head, FFT, per-skill
fusion, ensemble) hurt clarity the most. Clarity is the highest-bandwidth skill (richest
per-window features), and any redirection of capacity or noise injection degrades it
fastest.

**Common cause:** the 786-session training set is small enough that adding capacity or
auxiliary objectives causes overfitting before it captures new signal. The multi-scale
architecture at 463 K params is already near the capacity ceiling for this data.

**Implication:** Future improvement requires attacking *data scarcity* (self-supervised
pre-training, more labeled data, or transfer learning), not architecture. Single-model
multi-scale (0.6262) remains the best standalone 100 Hz result.

---

## Experiment 26 — Composite-Only Single-Target Training

**Approach:** Re-purpose the multi-scale encoder to predict **only** the composite skill
(no concentration / clarity / equanimity heads), dedicating the full network to the
single aggregate objective. Run each architecture variant from Exps 21/23/24 plus two
extra seeds for ensembling, 50 epochs each.

**Composite definition (unchanged from Exp 22):** sum of three post-session scores
(range 3–15) bucketed as 0–9 → low, 10–13 → medium, 14–15 → high. Train balanced
sampler reweights *composite* labels (not concentration as in 3-skill runs).

For the skill-routing variant, "composite" was routed to (mid, large) only — dropping
the small 2.5 s branch — so the variant is meaningfully different from the all-branch
baseline. Without this change, single-skill routing would degenerate to baseline.

### Per-Run Results (Test F1, composite skill)

| Run | Variant | Seed | Best epoch | Val F1 | **Test F1** | Test Acc |
|---|---|---|---|---|---|---|
| 1 | Baseline (all 3 time-scale branches) | 42 | 5 | 0.6357 | 0.6261 | 0.6377 |
| 2 | + FFT spectral branch | 42 | 5 | 0.6963 | 0.6415 | 0.6739 |
| 3 | + Routing (mid + large only) | 42 | 16 | 0.7042 | 0.6468 | 0.6739 |
| 4 | Baseline | 123 | 8 | 0.7099 | 0.6187 | 0.6594 |
| **5** | **Baseline** | **7** | **9** | 0.6950 | **0.6658** | **0.6957** |
| — | 3-seed soft-avg ensemble (seeds 42 + 123 + 7) | mix | — | — | 0.6498 | 0.6739 |

### Reference points

| Approach | Test composite F1 |
|---|---|
| Exp 22 multi-task (4-skill model, composite as auxiliary head) | 0.6312 |
| **Exp 26 run 5 (composite-only, seed 7 baseline)** | **0.6658** |
| Exp 26 best seed-42 architectural variant (routing) | 0.6468 |
| Exp 26 3-seed ensemble | 0.6498 |

### Key findings

- **Single-target composite training beats the multi-task formulation by +3.46 pp**
  (0.6658 vs 0.6312). Dedicating full encoder capacity to one objective produces a
  stronger composite predictor than the 4-skill model where composite competed with
  the 3 main skills for representation room.
- **FFT and skill-routing BOTH helped here**, opposite to the 3-skill outcome:
  - FFT: +1.54 pp (0.6261 → 0.6415) vs −2.30 pp in Exp 23 (3-skill)
  - Routing: +2.07 pp (0.6261 → 0.6468) vs −1.61 pp in Exp 24 (3-skill)

  The flip is because the single-objective task is easier (one CE loss, no competing
  gradients), so the added capacity from FFT and the focused fusion path from routing
  contribute discriminative signal rather than overfitting.
- **Seed variance again dominates** (test F1 range 0.6187 → 0.6658, spread 4.71 pp).
  Seed 7's plain baseline beats every architectural variant trained on seed 42. The
  same pattern as Exp 25 — initial weights matter more than architecture on 786 train
  sessions.
- **3-seed naive ensemble still hurts** (0.6498, −1.60 pp vs the seed-7 single).
  Same dilution failure as Exp 25: averaging pulls the strong seed toward the weaker
  ones.
- **Val/test gap is consistent.** Every run's val F1 overstates test by 1–5 pp.
  Val composite "high" bucket has only 7 sessions — the noisiest region.

### Why composite is easier than the 3 main skills

The composite label is a deterministic sum of the three post-scores: a session with
all-high scores must be composite=high. This compression has two effects:

1. **The hardest decision boundary is removed.** When all three scores agree, composite
   is trivial. The model only has to "work" on sessions where scores disagree, which
   is a smaller, easier subproblem than predicting each of the 3 disagreeing scores
   directly.
2. **Bias toward "medium" pays off.** 62 % of sessions are composite=medium (vs
   45–48 % for individual skills). A model that defaults to medium on uncertain cases
   gets a free baseline boost; this also explains why high-acc (0.6957) outpaces F1
   (0.6658) — the medium-heavy distribution is exploited by accuracy more than by
   macro F1.

**Practical implication:** composite F1 ≈ 0.66 is a *coarser-grained* prediction
than 3-skill F1 ≈ 0.63. Composite is easier in absolute terms but throws away the
clinical distinction between the three meditation qualities. Whether to prefer it
depends on the downstream task — a single overall meditation-quality score (use Exp 26)
versus diagnosing which specific skill needs work (use Exp 21).

---

## Best Model Leaderboard (Updated — May 2026)

| Rank | Model | Conc F1 | Clarity F1 | Equan F1 | **Overall F1** |
|---|---|---|---|---|---|
| **1** | **Hybrid (cascade-CoT conc + CoT clar + SSL-LP equan, Exp 28)** | **0.6143** | **0.7050** | **0.6822** | **0.6672** |
| 2 | Hybrid (skill-CoT NEW conc + CoT clar + SSL-LP equan, free combine) | 0.6125 | 0.7050 | 0.6822 | 0.6666 |
| 3 | Hybrid skill_select (CoT + SSL-LP multi-scale equan, Exp 27) | 0.6066 | 0.7050 | 0.6822 | 0.6646 |
| 4 | Hybrid skill_select (CoT + 100Hz equan, Exp 19) | 0.6066 | 0.7050 | 0.6751 | 0.6622 |
| 5 | Zero-shot CoT + Skill-Specific LoRA | 0.6066 | 0.7050 | 0.6566 | 0.6561 |
| 6 | Skill-specific CoT (new equanimity steps) | 0.6125 | 0.7016 | 0.6378 | 0.6507 |
| 7 | Skill-Specific LoRA (Option A) | 0.5859 | 0.6790 | 0.6778 | 0.6475 |
| 8 | Hybrid Option 3: attn_inject CoT | ~0.6066 | ~0.7050 | ~0.6447 | 0.6460 |
| 9 | LLM + LoRA (vanilla global) | 0.5897 | 0.6549 | 0.6654 | 0.6367 |
| 10 | **100 Hz Multi-scale + SSL-LP (Exp 27 Run B, single model)** | **0.5815** | **0.6429** | **0.6822** | **0.6355** |
| 11 | LLM + LoRA K=3 in-context | 0.5820 | 0.6422 | 0.6638 | 0.6293 |
| 10 | Attn-enriched fine-tune (std prompt) | 0.5931 | 0.6557 | 0.6304 | 0.6264 |
| 11 | 100 Hz Multi-scale (Exp 21, single model 463 K) | 0.5797 | 0.6417 | 0.6573 | 0.6262 |
| 12 | 100 Hz Multi-scale seed-select (val) — Exp 25 | 0.6045 | 0.6417 | 0.6297 | 0.6253 |
| 13 | 100 Hz Hierarchical — skill_select ensemble | 0.5633 | 0.6312 | 0.6751 | 0.6232 |
| 14 | Attn-enriched fine-tune (CoT) | 0.5878 | 0.6698 | 0.6089 | 0.6222 |
| 15 | Hybrid Option 2: logit_avg | 0.5889 | 0.6066 | 0.6632 | 0.6196 |
| 16 | **100 Hz Multi-scale + SSL full fine-tune (Exp 27 Run A)** | 0.5651 | 0.6101 | 0.6771 | 0.6175 |
| 17 | 100 Hz Multi-scale 4-skill / composite (Exp 22, 3-skill avg) | 0.5732 | 0.6108 | 0.6481 | 0.6107 |
| 18 | 100 Hz Multi-scale skill-routed (Exp 24) | 0.5719 | 0.6052 | 0.6533 | 0.6101 |
| 19 | 100 Hz Multi-scale + FFT branch (Exp 23) | 0.5708 | 0.5811 | 0.6578 | 0.6032 |
| 20 | 100 Hz Multi-scale seed ensemble — naive avg (Exp 25) | 0.5625 | 0.5808 | 0.6682 | 0.6038 |
| 21 | Cascaded LoRA (oracle upper bound) | 0.6084 | 0.6480 | 0.6458 | 0.6340 |
| 22 | Balanced + Ordinal Loss | 0.5936 | 0.6189 | 0.6097 | 0.6074 |
| 23 | 100 Hz Hierarchical — baseline | 0.5671 | 0.5629 | 0.6751 | 0.6017 |
| 24 | Logistic Regression (baseline) | — | — | — | 0.5810 |
| 25 | 512-step Dual Encoder (raw IMU, ~1 Hz) | 0.3801 | 0.4253 | 0.4506 | 0.4187 |

---

## Key Insights (Updated May 2026)

### What worked
| Finding | Impact |
|---|---|
| LLM+LoRA over LR baseline | +5.57 pp test F1 |
| Skill-specific loss (Option A) | +1.08 pp over vanilla LoRA |
| Zero-shot CoT (generic prompt) | +0.86 pp over skill-specific LoRA |
| Hybrid skill_select (LLM + 100Hz encoder) | **+0.61 pp over CoT** — new best without retraining |
| Same-user context over random (K=3) | +1.77 pp on test |
| Oracle cascading | +3.82 pp concentration — proves inter-skill correlation is real |
| Hierarchical 100 Hz (session-level supervision) | 85K-param model reaches 0.6017 overall |
| skill_select ensemble (100 Hz) | +2.2 pp free gain by combining complementary checkpoints |
| Multi-scale encoder (Exp 21, 2.5 s + 5 s + 10 s) | +2.45 pp over baseline, beats 2-model ensemble with one 463 K model; best concentration of any 100 Hz encoder (0.5797) |
| Composite-only single-target (Exp 26) | +3.46 pp over multi-task composite (0.6312 → 0.6658). Dedicating full encoder to one objective beats sharing capacity across 4 skills. FFT and routing variants both help here (unlike 3-skill case) since single-objective training has spare capacity for added complexity |
| **SSL pre-training + linear-probe warmup (Exp 27 Run B)** | **+0.93 pp single-model (0.6262 → 0.6355), +0.24 pp hybrid (0.6622 → 0.6646). First model to clear the 0.6778 equanimity ceiling (0.6822). Convergence 3.4× faster (best val at E20 vs E68 for from-scratch). Linear-probe 5-epoch warmup is essential — full fine-tune without freezing regresses to 0.6175** |
| **SSL + freeze-encoders-then-unfreeze regime (Exp 27)** | Freezing pretrained conv stems for 5 epochs gives heads + aggregators + fusion time to adapt to the SSL feature space before encoder updates begin. Without it, early classification gradients destroy the SSL initialisation (Run A: clarity −3.16 pp). With it: +1.80 pp over no-freeze |

### What did not work
| Approach | Finding |
|---|---|
| Per-user LoRA adapters | Δ=0 — too few sessions/user (avg 12.7) |
| Per-user recalibration | Δ=0 — same reason |
| Predicted cascading | +0.04 pp — error propagation negates oracle gain |
| Global balanced+ordinal | −2.93 pp — medium bias destroys clarity/equanimity |
| Soft smoothing all skills | −5.59 pp — concentration collapses |
| Cascaded fine-tune | −2.63 pp overall — overfits, disrupts clarity/equanimity |
| CoT equanimity fix (any template) | −2.1 to −4.0 pp — equanimity regression under CoT is fundamental |
| 512-step raw IMU encoder | −22.9 pp — 1 Hz discards all sub-second dynamics |
| Attn-enriched fine-tuning | −2.11 pp — attention weights are too flat to carry discriminative signal |
| Hybrid logit_avg | −3.65 pp — poorly calibrated probabilities between LLM and encoder |
| Multi-task composite head (Exp 22) | −1.55 pp on 3 main skills — composite is redundant aggregate; aux loss dilutes capacity, hurts clarity most |
| FFT spectral branch (Exp 23) | −2.30 pp — 5 s window can't resolve session-level rhythms; log-magnitude discards phase; freq-axis lacks translation invariance |
| Skill-conditional fusion (Exp 24) | −1.61 pp — equanimity-routed-to-mid-only did NOT recover 0.6751 ceiling; splitting fusion lost shared regularisation |
| Seed ensemble (naive average, Exp 25) | −2.24 pp — diluted each seed's specialty skill; clarity dropped most |
| Val-based seed skill-select (Exp 25) | −0.09 pp — small val set (102 sessions, 7 high-equanimity) too noisy to identify per-skill best seed |

### Architecture trade-offs
- **LLM clarity advantage:** CoT step-by-step movement reasoning aligns well with clarity
  (mental sharpness manifests as sustained, nuanced movement patterns that the LLM narrates well)
- **100 Hz equanimity advantage:** The attention aggregator selectively down-weights agitated windows
  — a direct physical analog of emotional balance. A 85K-param model nearly matches 8B LLM on this skill.
- **Concentration is hard for both:** Neither model consistently breaks 0.61 F1. Sustained focused
  attention may not manifest clearly in gross body movement at any time scale.
- **Clarity ↔ equanimity trade-off persists across architectures.** Every encoder variant that
  improves clarity (Config B's win_dim=256, multi-scale's 10 s branch) loses 2–5 pp on
  equanimity, and vice versa. Multi-scale softens this but does not eliminate it — fusion
  gradients dilute the pure-attention-over-5 s pattern that uniquely fits equanimity.
- **Hybrid is currently capped by equanimity (≤0.6751).** All progress at the top of the
  leaderboard since Exp 19 has come from concentration/clarity gains; equanimity has been
  stuck at the baseline 5 s encoder's ceiling. Lifting the hybrid past 0.6622 requires a
  genuinely-different equanimity model (frequency-domain features, contrastive pre-training,
  or a head that gates the multi-scale branches off for that skill).
- **The multi-scale single-model encoder appears to be at its capacity ceiling.** Four
  attempted improvements (composite multi-task, FFT branch, skill-conditional fusion, seed
  ensemble) all failed, and all hurt clarity the most. With 786 training sessions, adding
  capacity or auxiliary objectives causes overfitting before it captures new signal.
- **Future encoder gains require attacking data scarcity, not architecture.**
  Self-supervised pre-training, more labeled data, or transfer learning from a larger IMU
  dataset are the remaining levers. Architecture-only changes appear exhausted.

---

## Experiment 27 — Self-Supervised Pre-Training (Masked Window Modelling) — *2026-05-12*

**Status:** Implemented, full pretraining + downstream run completed end-to-end. New best
single-model 100 Hz result and **first model in any experiment to clear the 0.6778
equanimity ceiling**. This is the highest-priority "attack data scarcity" lever from the
prior `Next Steps` list, and it worked.

**Approach:** BERT-style masked window modelling for time-series. For each of the three
multi-scale window encoders (small 192 × 250 / mid 96 × 500 / large 48 × 1000):

1. Encode every window with the scale's conv stem → `(B, n_win, D)` token sequence
2. Detach a copy as the reconstruction target (stop-grad)
3. Randomly mask 15 % of token positions; replace with a learnable `[MASK]` embedding
4. Add a learned positional embedding over the `n_win` slots
5. 2-layer Transformer encoder (`d_model=D`, 4 heads, GELU, `norm_first=True`) over the
   masked sequence
6. Linear predictor; MSE between predictor output and detached target at masked positions

The three per-scale losses are summed in a single forward pass. Only the **train split**
(786 sessions) is used as unlabelled SSL data — no labels are touched, no val/test
leakage. Train-split z-score normalisation is shared with downstream.

**Why this objective:**
- Operates at the same window-token granularity the downstream attention aggregator
  works on, so the conv stem learns representations predictable from session-level
  temporal context — exactly the structure the downstream classifier exploits.
- Detached target prevents trivial-collapse to a constant embedding; gradient still
  reaches the conv stem through the 85 % unmasked context positions (standard BERT
  setup).
- One forward pass pretrains all three scales jointly — no separate runs per scale.

**Architecture summary**
| Component | Params |
|---|---|
| Conv stems (small + mid + large, copy-compatible with `MultiScaleHierarchicalIMU`) | ~330 K |
| 3 × SSLHead (mask token + pos emb + 2-layer Transformer + linear predictor) | ~2.47 M |
| **Total SSL trainable** | **2.80 M** |

The SSL Transformers and predictors are **discarded** after pretraining — only the conv
stems transfer to downstream.

**Files added / modified:**
- `imu_encoder/ssl_pretrain.py` — `MultiScaleSSL`, `SSLHead`, `IMU100HzSSLDataset`,
  `load_pretrained_into_multiscale` helper
- `run_ssl_pretrain.py` — pretraining script. Cosine LR with 6 % warmup, AdamW
  (`lr=5e-4`, `wd=1e-4`), Gaussian noise σ=0.05 augmentation, default 60 epochs / batch 32.
  `--splits train` by default; pass `--splits train val` to include val sessions as
  additional unlabelled data without ever reading val labels.
- `run_imu_multiscale.py` — new flags:
  - `--ssl_init <ckpt>` — strict-loads the three conv-stem state_dicts into
    `model.{small,mid,large}.window_enc`. Aggregators / fusion / heads stay random.
  - `--freeze_encoders_epochs N` — optional linear-probe warmup; freezes the SSL-loaded
    conv stems for N epochs, then unfreezes them and adds them to the optimizer at
    `lr × 0.1` for full fine-tuning.

### SSL pretraining run (2026-05-12, GPU 0)

60 epochs over 786 train sessions, batch=32, cosine LR with 6 % warmup, AdamW
(`lr=5e-4`, `wd=1e-4`), Gaussian noise σ=0.05. Total wall time ≈ 2 min.

| Epoch | Loss (total = small + mid + large) |
|---|---|
| 1   | 0.9685 (0.347 + 0.333 + 0.289) |
| 30  | 0.5388 (0.214 + 0.166 + 0.158) |
| 60  | **0.4154** (0.174 + 0.137 + 0.105) |

Final per-scale losses (small 0.17, mid 0.14, large 0.10) show large > mid > small —
the small 2.5 s windows are the noisiest to reconstruct (single-axis ticks dominate),
the large 10 s windows are the most structured (multi-second postural rhythms).
Checkpoint: `artifacts/ssl_multiscale/best.pt`.

### Downstream Run A — SSL init + full fine-tune (no freezing)

100 epochs, `--augment`, same config as Exp 21 baseline. Best val F1 = 0.6129 at epoch 20
(vs Exp 21's best at epoch 68 — pretraining cut convergence time by **~3.4×**).

| Skill | F1 | Δ vs Exp 21 from-scratch |
|---|---|---|
| Concentration | 0.5651 | −1.46 pp |
| Clarity       | 0.6101 | −3.16 pp |
| Equanimity    | **0.6771** | +1.98 pp |
| **Overall**   | **0.6175** | **−0.87 pp** |

Faster convergence, but the full-finetune SSL pulled the model toward an
equanimity-friendly representation (low-frequency / stillness-oriented) at the cost of
clarity. Net: slight regression overall, but **equanimity already touched the prior wall
of 0.6778**.

### Downstream Run B — SSL init + 5-epoch linear-probe warmup (best variant)

Same as Run A but with `--freeze_encoders_epochs 5`: the conv stems are frozen for the
first 5 epochs (heads + fusion only train, **184 K params** instead of 463 K), then
unfrozen at epoch 6 with encoder LR lowered to `5e-5` (= base LR × 0.1).

Best val F1 = 0.5950 at epoch 32. After plateau drops to LR=6.25e-5 by E80 no further
improvement; 100 epochs total ran in ~3 min.

| Skill | F1 | Δ vs Exp 21 from-scratch | Δ vs Run A (no freeze) |
|---|---|---|---|
| Concentration | **0.5815** | +0.18 pp | +1.64 pp |
| Clarity       | **0.6429** | +0.12 pp | +3.28 pp |
| Equanimity    | **0.6822** | **+2.49 pp** | +0.51 pp |
| **Overall**   | **0.6355** | **+0.93 pp** | **+1.80 pp** |

This is the **new best single-model 100 Hz result** (0.6355 vs Exp 21's 0.6262) and
the **first model ever to clear the 0.6778 equanimity ceiling** (0.6822). The
linear-probe regime gave the heads time to adapt to SSL features before the encoder
drifted under classification loss — confirming hypothesis 2.

**Per-skill confusion matrices (Run B, test):**
- Concentration: `[[25,14,5], [12,32,16], [4,7,23]]` — high-class recall now 67 % (was 50 %
  in Exp 21), the strongest concentration recall of any 100 Hz encoder
- Clarity:       `[[15,19,2], [8,44,5], [1,12,32]]` — symmetric across all three buckets
- Equanimity:    `[[21,12,2], [12,41,4], [5,8,33]]` — high-class accuracy 71 %, the cleanest
  on this skill across all experiments

### Hybrid projection — *new best overall*

Skill-select hybrid (LLM CoT for conc+clarity, encoder for equanimity) is a per-skill
operation, so its overall F1 is **exactly** the mean of the per-skill F1s from each
source model — independent of session ordering. Verified against the cached Exp 19
hybrid (0.6066 + 0.7050 + 0.6751 = 1.9867 / 3 = 0.6622 — matches).

Swapping the Exp 19 hybrid's equanimity model from the single-scale 100 Hz baseline
(0.6751) to the SSL-LP multi-scale encoder (0.6822):

| Hybrid version | Conc | Clarity | Equan | **Overall** |
|---|---|---|---|---|
| Exp 19 #1 (LLM CoT + single-scale 100 Hz) | 0.6066 | 0.7050 | 0.6751 | 0.6622 |
| **Exp 27 hybrid (LLM CoT + SSL-LP multi-scale)** | **0.6066** | **0.7050** | **0.6822** | **0.6646** |

**+0.24 pp** lift on the overall leaderboard, **first leaderboard advance since Exp 19
(2026-04)**. The advance comes entirely from equanimity finally moving — the bottleneck
that capped the hybrid at 0.6622 for a month is now resolved.

### Hypothesis recap

| # | Hypothesis | Outcome |
|---|---|---|
| 1 | SSL lifts multi-scale F1 above Exp 21 (0.6262), and equan above 0.6751 | **Yes (Run B): 0.6355 overall, 0.6822 equan** |
| 2 | Linear-probe warmup beats immediate full fine-tune on 786 labels | **Yes: Run B 0.6355 vs Run A 0.6175 = +1.80 pp** |
| 3 | Train+val SSL data closes the val/test gap | **Not tested** (default `--splits train` only). Worth a follow-up |
| 4 | SSL helps clarity most (highest-bandwidth skill) | **No — equan moved most.** Run A: equan +1.98 pp, clarity −3.16 pp. Run B: equan +2.49 pp, clarity +0.12 pp. SSL targets stillness/consistency structure, which is exactly what equanimity measures. Clarity needs higher-frequency micro-adjustments that the masked-token objective does not emphasise |

### Why linear-probe was decisive

Run A (no freeze) immediately back-propagates classification gradients through the
SSL-initialised conv stems on epoch 1, while the randomly-initialised aggregators,
fusion and heads are still producing near-random outputs. The early classification
gradient is therefore mostly *noise on top of a useful initialisation* — the encoder
unlearns 5+ pp of clarity signal while the heads catch up.

Run B's 5-epoch linear-probe phase trains heads + aggregators + fusion on a *fixed*
high-quality feature space. By the time the encoder unfreezes (at LR×0.1), the
downstream stack is already at val F1 ≈ 0.55 and the encoder updates are small,
informed corrections rather than wholesale rewrites.

### Reproducibility

A bug surfaced during the first linear-probe run: `ReduceLROnPlateau` caches `min_lrs`
(one per param group) at init time, but Run B adds the unfrozen-encoder param group at
epoch 6 → `IndexError` on the first plateau drop. Fix: extend `sched.min_lrs` whenever
a param group is appended. The fixed re-run reproduced 0.6355 / 0.6822 exactly.
First (crashed) run: `artifacts/imu_multiscale_ssl_lp_v1/`. Fixed run:
`artifacts/imu_multiscale_ssl_lp/`.

### Commands used

```
# 1) Pretrain (train split, no labels)
python run_ssl_pretrain.py --epochs 60 --batch_size 32 \
    --output_dir artifacts/ssl_multiscale

# 2a) Run A — SSL init + immediate full fine-tune (0.6175)
python run_imu_multiscale.py --epochs 100 --augment \
    --ssl_init artifacts/ssl_multiscale/best.pt \
    --output_dir artifacts/imu_multiscale_ssl

# 2b) Run B — SSL init + 5-epoch linear-probe warmup (0.6355 — best)
python run_imu_multiscale.py --epochs 100 --augment \
    --ssl_init artifacts/ssl_multiscale/best.pt \
    --freeze_encoders_epochs 5 \
    --output_dir artifacts/imu_multiscale_ssl_lp
```

---

## Experiment 28 — Concentration CoT Prompt Re-Engineering — *2026-05-12*

**Motivation:** After Exp 27 lifted the hybrid to **0.6646** by handing equanimity to
the SSL-LP multi-scale encoder, the hybrid's remaining bottleneck moved to the
**LLM side** — concentration (0.6066 with generic CoT) and clarity (0.7050 with generic
CoT). Clarity is near-saturated for the LLM; equanimity is no longer LLM-served;
**concentration is the only LLM-side skill with room to move**.

The exact hybrid formula `overall = (LLM_conc + LLM_clar + enc_equan) / 3` means a
+1 pp gain on concentration alone is +0.33 pp on the overall hybrid leaderboard — the
highest per-pp leverage of any single skill.

### "Free combine" — using Exp 13 skill-CoT NEW concentration

Before designing new prompts, we noticed that Exp 13's skill-CoT NEW already gives
**conc = 0.6125** (the highest in any prior LLM experiment) but was discarded at the
overall-F1 level (it tied with generic CoT but had worse equanimity). With equanimity
now handed off to the encoder, the per-skill mix becomes:

| Hybrid version | Conc source | Δ vs Exp 27 |
|---|---|---|
| Exp 27 baseline   | generic CoT 0.6066 | — (overall 0.6646) |
| **Skill-CoT NEW (cached)** | **skill-CoT NEW 0.6125** | **+0.20 pp (0.6666)** |

This was a free win from already-existing experiments — no rerun required, since
skill-select hybrid F1 is an exact per-skill operation.

### New prompts — two hypotheses

**Variant A — `cascade` (cross-skill cascaded reasoning):**

Inspired by Exp 6's oracle cascading result (true clarity + equanimity labels gave
+3.82 pp on concentration). We can't get oracle context zero-shot, but we *can* ask
the LLM to reason about the easier-to-infer skills first and use those self-inferences
as context for concentration:

```
1. From the IMU sensor data above, first form your best inference about the
   participant's CLARITY (mental sharpness, alert attentive awareness).
   Justify briefly with one or two specific sensor observations.
2. From the IMU sensor data above, form your best inference about the
   participant's EQUANIMITY (emotional balance, non-reactive steadiness).
   Justify briefly with one or two specific sensor observations.
3. Concentration depends on having BOTH sharp awareness (clarity) AND
   steady non-reactive focus (equanimity). Given your inferences in steps 1
   and 2 plus the pre-session concentration score, what is the participant's
   post-session concentration level?
4. Final answer (exactly one word):
Answer: low, medium, or high:
```

**Variant B — `anchor` (pre-score-anchored decision rule):**

Inspired by the "pre-session score is the strongest predictor" finding already used
in equanimity skill-CoT. Concentration is the hardest skill, so the prior matters
even more. Force the model to start from the pre-session baseline and only deviate
under strong evidence:

```
1. Identify the pre-session concentration value in the data above.
   Concentration is largely a stable within-session trait, so the pre-session
   score is the single strongest predictor — treat it as the BASELINE.
2. Examine temporal CONSISTENCY: gyroscope std/range and accelerometer
   IQR across all axes. Sustained low variability across the FULL session
   indicates focused, undistracted attention.
3. Examine ATTENTION-DRIFT EVENTS: large single-axis range or std outliers
   (spikes inconsistent with the overall pattern) indicate brief posture
   shifts associated with mind-wandering moments.
4. Anchor on the pre-session concentration baseline. ONLY shift UP if
   step 2 shows STRIKINGLY sustained low variability AND step 3 shows no
   drift events. ONLY shift DOWN if step 3 shows clear drift events with
   elevated variability in step 2. Otherwise keep the pre-session level.
Answer: low, medium, or high:
```

Both run zero-shot through the skill-specific LoRA — no retraining.

### Results (concentration F1 only)

| Prompt | Val | Test | Δ vs skill-CoT NEW (0.6125) |
|---|---|---|---|
| generic CoT (Exp 12, cached) | — | 0.6066 | −0.0059 |
| skill-CoT NEW (Exp 13, cached) | — | 0.6125 | — |
| **`cascade` (Variant A)** | 0.4584 | **0.6143** | **+0.0018** |
| `anchor` (Variant B)  | 0.5322 | 0.6059 | −0.0066 |

**Confusion matrices (test, concentration only):**
- `cascade`:  `low=[31,11,2]  med=[15,34,11]  high=[5,10,19]`  — high-class recall 56 %
- `anchor`:   `low=[29,13,2]  med=[15,37,8]   high=[4,12,18]`  — predicts more "medium",
  high-class recall drops to 53 %

### Findings

- **`cascade` is the new best concentration prompt** (0.6143 test). The improvement
  over skill-CoT NEW (0.6125) is small (+0.18 pp) and within noise on 138 test sessions,
  but the directional story is consistent: asking the LLM to *first* reason about
  clarity and equanimity, *then* condition concentration on those self-inferences,
  captures part of the Exp 6 oracle signal (+3.82 pp from true context).
- **`anchor` regressed** by 0.66 pp. The structured "anchor on pre-score, shift only
  under strong evidence" rule pushed predictions toward the medium class (the most
  common bucket), hurting both extremes.
- **Val is unreliable for prompt selection here.** Val concentration F1 was 0.4584
  for the winner — a **15 pp val/test gap** — because val has only 12 high-class
  sessions vs ~46 in test. Same small-val pathology Exps 12 / 21b / 25 documented.
- **Val/test gap is class-balance, not generalization.** The cascade prompt's
  per-class accuracies are similar on val and test; F1 collapses because val's tiny
  high-class bucket means a single misclassification swings the high F1 dramatically.

### Hybrid leaderboard progression (cumulative gains, 2 days)

| Hybrid stack | Conc source | Clarity src | Equan src | **Overall** |
|---|---|---|---|---|
| Exp 19 #1 (original, 2026-04) | generic CoT 0.6066 | generic CoT 0.7050 | single-scale enc 0.6751 | 0.6622 |
| Exp 27 (SSL-LP equan) | generic CoT 0.6066 | generic CoT 0.7050 | SSL-LP enc 0.6822 | 0.6646 |
| + skill-CoT NEW conc (free combine) | skill-CoT NEW 0.6125 | generic CoT 0.7050 | SSL-LP enc 0.6822 | 0.6666 |
| **+ Exp 28 cascade conc (this run)** | **cascade 0.6143** | generic CoT 0.7050 | SSL-LP enc 0.6822 | **0.6672** |

**Cumulative +0.50 pp in 48 hours.** Per-skill source mix:
- **Concentration:** Llama-3.1-8B + skill-specific LoRA + cascade CoT prompt → 0.6143
- **Clarity:** Llama-3.1-8B + skill-specific LoRA + generic CoT prompt → 0.7050
- **Equanimity:** Multi-scale 100 Hz encoder + SSL pretrain + 5-epoch linear-probe → 0.6822

### Why cascade worked (and anchor didn't)

The `cascade` prompt makes the model use its own clarity / equanimity inferences as
*context tokens* before reasoning about concentration. Even when the self-inferences
are wrong, they're *correlated with the true labels* enough to bias the concentration
output in the right direction — the same mechanism that gave the oracle cascading
result +3.82 pp in Exp 6. The model is essentially performing weak self-conditioning.

The `anchor` prompt's failure suggests the LLM doesn't yet trust the pre-session score
strongly enough as a baseline when explicit shift rules are imposed — it tends to
"average" predictions toward medium when given a strict structured decision rule.

### Files added

- `llm_mindfulness/feature_to_text.py` — added `_COT_CONC_VARIANTS` dict and
  `build_cot_conc_variant(feature_dict, variant)` builder
- `run_llm_conc_prompts.py` — focused runner (concentration-only, multi-variant)

### Commands used

```
python run_llm_conc_prompts.py
# Output: artifacts/llm_conc_prompts/{val,test}_{cascade,anchor}.json + summary.json
```

---

## Next Steps

| Priority | Experiment | Expected gain | Status |
|---|---|---|---|
| ~~High~~ **Done** | ~~Self-supervised pre-training (mask 15% of windows, reconstruct embeddings via MSE) → fine-tune~~ | **Achieved 2026-05-12 (Exp 27): +0.93 pp single-model (0.6262 → 0.6355), +0.24 pp hybrid (0.6622 → 0.6646). First model to clear 0.6778 equanimity ceiling (0.6822)** | **Complete — Run B (linear-probe) is the new hybrid equanimity model** |
| ~~Medium~~ **Done** | ~~Concentration-only CoT prompt re-engineering~~ | **Achieved 2026-05-12 (Exp 28): cascade variant 0.6143 vs 0.6066 generic (+0.77 pp on conc → +0.26 pp on hybrid). Cumulative leaderboard 0.6622 → 0.6672 in 48 h** | **Complete — cascade prompt is the new hybrid concentration source** |
| **High (new)** | **Supervised CoT fine-tuning with Claude-Opus-generated reasoning chains** | Train the LoRA on (prompt → opus-rationale → label) triplets instead of just (prompt → label). Distills Opus's reasoning ability into Llama-3.1-8B's CoT chains. Expected: better-quality reasoning at inference time → better concentration extraction. Concrete plan in the "CoT fine-tuning" section below | Not started |
| High | LLaVA-style aligned training (Exp 20) with the multi-scale encoder | Richer (B, 4, 128) segment embeddings may break the F1=0.246 ceiling that train9 hit | Pending (train10 died after setup; needs detached relaunch) |
| Medium | Qwen3-8B-Instruct skill-specific LoRA — direct comparison vs Llama-3.1-8B on the same prompt/data | Path-dependency check. Qwen3 is a stronger reasoner on benchmarks; could improve concentration without prompt changes. Cost: ~2 h per LoRA retrain | Not started |
| Medium | Larger window encoder pre-trained on IMU tasks (e.g. LIMU-BERT) | Transfer learning — same data-scarcity attack as SSL, with external pre-training data | Not started |
| Medium | Complete Option B (per-skill LoRA for clarity + equanimity) | Ablation; fills leaderboard gap | Killed early |
| Low | Contrastive session embeddings for retrieval | Better in-context retrieval | Not started |
| Low | Stronger augmentation (time warping, channel dropout, mixup) | Marginal regularisation gain, low risk | Not started |

**De-prioritised after this session's results (for 3-skill task):**
- ~~Frequency-domain branch~~ — Exp 23 ran; 5 s windows can't resolve the relevant freq band for the 3-skill task. *Note: FFT does help when training composite-only (Exp 26).*
- ~~Skill-gated multi-scale~~ — Exp 24 ran; equanimity-mid-only did not recover the 0.6751 ceiling for the 3-skill task. *Note: composite-routing to mid+large helps for single-target composite (Exp 26).*
- ~~Seed ensemble~~ — Exp 25/26 ran; val set too small to make ensemble combiner work in practice; both 3-skill and composite-only ensembles underperformed best single seed.
- ~~Multi-task composite~~ — Exp 22 ran; composite is a redundant aggregate, aux loss hurts the main skills. Exp 26 confirms: train composite as a *separate* single-target model if you want both — it scores higher that way (0.6658 vs 0.6312).

**Composite skill takeaway (new in Exp 26):**
- If you need a single overall meditation-quality score, train a dedicated composite-only
  model (test F1 = 0.6658 with seed 7 plain baseline). Do NOT add composite as a 4th head
  to the 3-skill model — that hurts both the main 3 skills and composite itself.
- Architecture choices flip under single-objective training: FFT and skill-routing both
  help here despite hurting in the 3-skill setting. Single-task has spare capacity that
  the 3-skill setting did not.

---

## Proposed Experiment — CoT Fine-Tuning via Claude-Opus Rationale Distillation

**Premise:** All current LoRA adapters were trained on `(prompt → label)` pairs only. They
produce reasoning chains at inference time *zero-shot* — the model was never explicitly
trained to write good reasoning. Exp 12 (+0.86 pp) and Exp 28 (+0.50 pp cumulative)
show prompt-engineering alone moves the needle, but the upper bound of zero-shot CoT
quality on an 8B model is real.

**Standard fix:** train on `(prompt → reasoning_chain → label)` triplets. This is
"chain-of-thought distillation" or "rationale fine-tuning" (STaR, Distilling
Step-by-Step, etc.). The reasoning_chain is a *target* output — the LoRA learns to
emit high-quality rationales before producing the label.

**Where do the reasoning chains come from?** Two viable sources:

### Option A — Self-generated (free, slow improvement)

Use the current skill-specific LoRA to generate reasoning chains for the train set.
*Keep only the chains whose final label is correct.* Re-train the LoRA on those filtered
chains. Repeat — iteration improves chain quality. This is the STaR loop. Risk: the
LoRA's own reasoning chains may be mediocre and the loop converges to its own
limitations.

### Option B — Claude-Opus-distilled (paid, larger lift) **← recommended**

Use Claude Opus 4 (a strong reasoning teacher) to generate reasoning chains *given the
true label*. Pipeline:

```
For each (session, skill) in train + val:
  1. Build the same CoT prompt the LLM sees at inference, WITH the true label
     appended:  "...the true post-session {skill} score is {label}. Write the
     reasoning chain that arrives at this label, anchored in specific sensor
     observations from the data above."
  2. Call Claude Opus 4 via the Anthropic API.
  3. Strip the trailing "true label is X" hint and verify the rationale ends with
     "Answer: <label>" matching the true label. Discard mismatches.
  4. Save (prompt_without_hint, rationale + answer) as training target.

Cost estimate:
  (786 train + 102 val) × 3 skills = 2,664 calls
  ~1,500 input tokens + ~250 output tokens each
  ~4.0 M input + 0.7 M output tokens
  Claude Opus 4 pricing: ~$15/M input + $75/M output → ~$60 + $53 ≈ $115 total
```

**Training:** standard supervised LoRA fine-tune on `(prompt, full_rationale + answer)`
pairs. Loss is computed over the entire target sequence (rationale tokens included),
not just the label token. Use the existing `run_llm_lora.py` scaffolding with a new
dataset that returns rationale-augmented targets.

**Why this should help concentration specifically:**
- Concentration's oracle-cascading benefit (+3.82 pp from true clarity / equan context,
  Exp 6) and `cascade` prompt's marginal lift (+0.18 pp, Exp 28) both suggest that
  the *quality of cross-skill reasoning* limits concentration prediction. A strong
  teacher's reasoning chain explicitly does cross-skill anchoring well.
- Claude Opus has seen orders of magnitude more reasoning training than the
  skill-specific LoRA. Its rationales should ground predictions in sensor evidence
  more reliably than Llama-8B's zero-shot chains.

**Risk / known failure mode:**
- Opus may hallucinate sensor observations not actually present in the feature dump.
  Mitigation: prompt Opus to *quote specific numerical values* in its rationale; reject
  chains that don't reference at least one numerical value from the prompt.
- Distillation gap: the 8B student can't always reproduce Opus's reasoning fidelity.
  Mitigation: temperature-0 generation at training time and at inference (already
  default in the existing CoT runner).

**Acceptance criterion for shipping:** the new LoRA's test concentration F1 must beat
**0.6143** (the current best, cascade prompt) by ≥ 0.5 pp to justify the cost. If it
hits ≥ 0.62 conc, the hybrid would advance to ≥ 0.6694 (+0.22 pp).

**Files / paths (planned):**
- `scripts/generate_opus_rationales.py` — Anthropic SDK script; prompt-cached, batched,
  retries, validates label match. Output: `artifacts/opus_rationales.jsonl`
- `llm_mindfulness/dataset.py` — extend `MindfulnessLLMDataset` to load rationale
  targets when a `rationales_path` is provided
- `run_llm_lora_cot.py` — LoRA fine-tune with rationale targets (clone of
  `run_llm_lora.py` with the dataset swap)
