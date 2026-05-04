# Experiment Results — Mindfulness LLM Prediction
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

## 1. LLM + LoRA (Global Model)

Base model: `meta-llama/Llama-3.1-8B-Instruct` · LoRA rank=16, alpha=32 · Best checkpoint: epoch 2

### Validation Set

| Skill | Macro F1 | Accuracy |
|---|---|---|
| Concentration | 0.4528 | 0.5294 |
| Clarity | 0.6373 | 0.7059 |
| Equanimity | 0.6373 | 0.6569 |
| **Overall** | **0.5758** | — |

### Test Set

| Skill | Macro F1 | Accuracy |
|---|---|---|
| Concentration | 0.5897 | 0.5870 |
| Clarity | 0.6549 | 0.6522 |
| Equanimity | 0.6654 | 0.6594 |
| **Overall** | **0.6367** | — |

### Confusion Matrices (Test)

**Concentration** (rows=true, cols=pred: low/medium/high)
```
[low   ] [36,  6,  2]
[medium] [28, 26,  6]
[high  ] [ 7,  8, 19]
```
**Clarity**
```
[low   ] [21, 14,  1]
[medium] [17, 37,  3]
[high  ] [ 2, 11, 32]
```
**Equanimity**
```
[low   ] [30,  5,  0]
[medium] [26, 27,  4]
[high  ] [ 7,  5, 34]
```

### Comparison with Baseline

| Model | Test Macro F1 | Δ vs LR |
|---|---|---|
| Logistic Regression | 0.5810 | — |
| **LLM + LoRA (this work)** | **0.6367** | **+5.57pp** |

---

## 2. In-Context Personalization

Uses the global LoRA model with K most similar past sessions from the same user prepended as few-shot context. No retraining required.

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
- Same-user context outperforms random by **+1.77pp on test** (0.6293 vs 0.6116), confirming genuine personalization signal
- In-context hurts slightly on test — personalization signal exists on val but is noisy at test time with small per-user history

---

## 3. Per-User Logistic Recalibration

Post-hoc per-user logistic regression fitted on top of the global model's logit outputs.

| Split | Uncalibrated F1 | Calibrated F1 | Delta |
|---|---|---|---|
| Val | 0.5758 | 0.5758 | **+0.0000** |
| Test | 0.6367 | 0.6367 | **+0.0000** |

**Finding:** Zero gain. Per-user calibration failed — dataset too small (avg 12.7 sessions/user) to fit reliable per-user logistic regressors.

---

## 4. Cross-Skill Cascaded Prompting

**Approach:** Predict clarity and equanimity first (easier skills), then inject those labels as context when predicting concentration (hardest skill, F1=0.59).

Two variants:
- **Cascaded:** uses model's own predicted clarity + equanimity labels for concentration
- **Oracle:** uses TRUE clarity + equanimity labels (theoretical upper bound)

### Training Details (Cascaded LoRA)

Base: same LoRA config · Training examples for concentration use **true** clarity/equanimity labels as context (teacher forcing). Inference uses **predicted** labels.

| Epoch | Train Loss | Val F1 | Note |
|---|---|---|---|
| 1 | 0.4426 | 0.4391 | |
| 2 | 0.4173 | 0.4348 | |
| 3 | 0.3809 | 0.4982 | |
| 4 | 0.3791 | 0.4640 | |
| 5 | 0.3813 | 0.4556 | |
| **6** | **0.3505** | **0.5433** | **← best checkpoint saved** |
| 7 | 0.3480 | 0.5075 | |
| 8 | 0.3421 | 0.5321 | |
| 9 | 0.3331 | 0.4975 | |
| 10 | 0.3193 | 0.5169 | |

### Val Results (Cascaded Model)

| Condition | Conc F1 | Clarity F1 | Equan F1 | Overall F1 |
|---|---|---|---|---|
| Independent (baseline) | 0.4122 | 0.6036 | 0.6211 | 0.5456 |
| Cascaded (predicted ctx) | 0.4052 | 0.6036 | 0.6211 | 0.5433 |
| Oracle (true ctx) | 0.4452 | 0.6036 | 0.6211 | 0.5566 |

### Test Results (Cascaded Model)

| Condition | Conc F1 | Clarity F1 | Equan F1 | Overall F1 |
|---|---|---|---|---|
| Independent (baseline) | 0.5702 | 0.6480 | 0.6458 | 0.6213 |
| Cascaded (predicted ctx) | 0.5706 | 0.6480 | 0.6458 | 0.6215 |
| **Oracle (true ctx)** | **0.6084** | **0.6480** | **0.6458** | **0.6340** |

### Delta Analysis (Test)

| | Conc F1 | Overall F1 |
|---|---|---|
| Cascaded − Independent | +0.0004 | +0.0001 |
| Oracle − Independent | **+0.0382** | **+0.0127** |
| Oracle − Cascaded (error propagation gap) | +0.0378 | +0.0125 |

**Key findings:**
- **Oracle gains +3.82pp on concentration** — proves the model HAS learned to use cross-skill context when it is accurate
- **Predicted context gains only +0.04pp** — error propagation from imperfect clarity/equanimity predictions negates the benefit
- The 3.78pp gap between oracle and cascaded is entirely due to error propagation
- Oracle overall F1 (0.6340) approaches the original model (0.6367) despite the cascaded model being weaker overall

---

## 5. Summary Table — All Conditions

### Test Macro F1

| Model / Condition | Conc F1 | Clarity F1 | Equan F1 | **Overall F1** |
|---|---|---|---|---|
| Logistic Regression | — | — | — | 0.5810 |
| LLM + LoRA (global) | 0.5897 | 0.6549 | 0.6654 | **0.6367** |
| LLM + LoRA, K=3 in-context | 0.5820 | 0.6422 | 0.6638 | 0.6293 |
| Per-user recalibration | 0.5897 | 0.6549 | 0.6654 | 0.6367 |
| Cascaded (predicted ctx) | 0.5706 | 0.6480 | 0.6458 | 0.6215 |
| **Cascaded (oracle ctx)** | **0.6084** | 0.6480 | 0.6458 | 0.6340 |

### Val Macro F1

| Model / Condition | Conc F1 | Clarity F1 | Equan F1 | **Overall F1** |
|---|---|---|---|---|
| LLM + LoRA (global) | 0.4528 | 0.6373 | 0.6373 | 0.5758 |
| LLM + LoRA, K=3 in-context | 0.4814 | 0.6538 | 0.6373 | **0.5908** |
| Per-user recalibration | 0.4528 | 0.6373 | 0.6373 | 0.5758 |
| Cascaded (oracle ctx) | 0.4452 | 0.6036 | 0.6211 | 0.5566 |

---

## 5. Confidence-Thresholded Cascading (Error Propagation Fix Attempt)

**Approach:** Only use the cascaded prompt when both clarity and equanimity predictions exceed a confidence threshold. Confidence = softmax probability of predicted label token restricted to the 3-way {low, medium, high} distribution. When min(clar_conf, equa_conf) < threshold, fall back to independent prompt.

Confidence stats on test: mean=0.682, median=0.637, p25=0.573, p75=0.726

### Test Results — Concentration F1 by Condition

| Condition | Conc F1 | Δ Conc | Overall F1 | Coverage |
|---|---|---|---|---|
| independent (baseline) | 0.5702 | — | 0.6213 | — |
| cascade_t0.0 (always) | 0.5706 | +0.0004 | 0.6215 | 138/138 |
| cascade_t0.5 | 0.5706 | +0.0004 | 0.6215 | 133/138 |
| cascade_t0.6 | 0.5702 | +0.0000 | 0.6213 | 98/138 |
| cascade_t0.7 | 0.5702 | +0.0000 | 0.6213 | 37/138 |
| cascade_t0.8 | 0.5702 | +0.0000 | 0.6213 | 30/138 |
| cascade_t0.9 | 0.5702 | +0.0000 | 0.6213 | 23/138 |
| iterative_r2 | 0.5706 | +0.0004 | 0.6215 | — |
| **oracle** | **0.6084** | **+0.0382** | **0.6341** | — |

### Val Results — Concentration F1 by Condition

| Condition | Conc F1 | Δ Conc | Overall F1 | Coverage |
|---|---|---|---|---|
| independent (baseline) | 0.4122 | — | 0.5456 | — |
| cascade_t0.0–0.6 | 0.4052 | −0.0069 | 0.5433 | 102–72/102 |
| cascade_t0.7–0.9 | 0.4122 | +0.0000 | 0.5456 | 19–3/102 |
| **oracle** | **0.4452** | **+0.0331** | **0.5566** | — |

### Finding

Confidence thresholding **does not recover the oracle gain**. Even restricting cascading to only 23/138 highest-confidence test samples (t=0.9) yields zero improvement over independent. The model's token-level confidence for clarity/equanimity does not reliably discriminate correct from incorrect predictions in this domain. A wrong prediction with high confidence is equally damaging to concentration as a wrong prediction with low confidence.

**Root cause:** The oracle-to-cascaded gap (+3.82pp) is not from a predictable subset of low-confidence errors — it is evenly distributed across the confidence range. This rules out simple confidence filtering as a fix.

**Implication for paper:** The oracle result (+3.82pp) proves the inter-skill correlation is real and exploitable. The cascaded results (with or without confidence filtering) show that error propagation is the binding constraint, motivating future work on joint prediction or better label confidence estimation.

---

## 6. Balanced Ordinal Loss (LoRA)

**Approach:** Two simultaneous modifications to the standard CE loss:
1. **Class balancing** — per-skill inverse-frequency weights applied to the cross-entropy loss
2. **Ordinal penalty** — adjacent label confusion penalized less than skip-label confusion (e.g., low→high penalized more than low→medium)

Base model: same LoRA config (rank=16, alpha=32). Best checkpoint: epoch 3.

### Training Curve

| Epoch | Train Loss | Val F1 |
|---|---|---|
| 1 | 0.7972 | 0.4797 |
| 2 | 0.6825 | 0.5495 |
| **3** | **0.6773** | **0.6011** ← best |
| 4 | 1.0244 | 0.5555 |
| 5 | 0.6010 | 0.5182 |
| 6 | 0.5721 | 0.5354 |
| 7 | 0.5098 | 0.4604 |
| 8 | 0.4544 | 0.5158 |
| 9 | 0.4005 | 0.4966 |
| 10 | 0.3836 | 0.5132 |

Note: loss spikes at epoch 4 (1.02), then oscillates — the combined balanced+ordinal loss landscape is harder to optimize.

### Val Results

| Skill | Macro F1 | Accuracy |
|---|---|---|
| Concentration | 0.5635 | 0.6373 |
| Clarity | 0.5780 | 0.6863 |
| Equanimity | 0.6618 | 0.7353 |
| **Overall** | **0.6011** | — |

### Test Results

| Skill | Macro F1 | Accuracy |
|---|---|---|
| Concentration | 0.5936 | 0.6087 |
| Clarity | 0.6189 | 0.6594 |
| Equanimity | 0.6097 | 0.6449 |
| **Overall** | **0.6074** | — |

### Comparison vs. Vanilla LoRA

| Metric | Vanilla LoRA | Balanced Ordinal | Δ |
|---|---|---|---|
| Val: Concentration F1 | 0.4528 | 0.5635 | **+0.1107** |
| Val: Clarity F1 | 0.6373 | 0.5780 | -0.0593 |
| Val: Equanimity F1 | 0.6373 | 0.6618 | +0.0245 |
| Val: Overall F1 | 0.5758 | 0.6011 | **+0.0253** |
| Test: Concentration F1 | 0.5897 | 0.5936 | +0.0039 |
| Test: Clarity F1 | 0.6549 | 0.6189 | -0.0360 |
| Test: Equanimity F1 | 0.6654 | 0.6097 | -0.0557 |
| **Test: Overall F1** | **0.6367** | **0.6074** | **-0.0293** |

### Confusion Matrices — Val

**Concentration**
```
[low   ] [19, 10, 2]
[medium] [15, 42, 2]
[high  ] [ 0,  8, 4]
```
**Clarity**
```
[low   ] [11, 21, 0]   ← 21/32 lows misclassified as medium (was 8/32 in vanilla)
[medium] [ 2, 55, 2]
[high  ] [ 0,  7, 4]
```
**Equanimity**
```
[low   ] [15, 16, 1]
[medium] [ 4, 55, 2]
[high  ] [ 0,  4, 5]
```

### Key Findings

- **Concentration val: +11.1pp** — the balancing weight clearly helps the hardest, most imbalanced skill
- **Clarity collapses**: 21/32 true "low" examples predicted as "medium" (vs 8/32 in vanilla). The ordinal penalty pushes predictions toward the ordinal center ("medium"), which destroys low-class recall for clarity/equanimity where "low" is naturally somewhat identifiable
- **Net: vanilla LoRA remains best** at 0.6367 test overall vs 0.6074 here (-2.93pp)
- The improvement is **skill-specific** — balancing/ordinal helps concentration, hurts the others

---

## 7. Observations & Next Steps

### What worked
- LLM+LoRA beats LR baseline by **+5.57pp** test F1 (0.6367 vs 0.5810)
- Single-skill prompting fixed mode collapse (joint prediction stuck at F1=0.246)
- Same-user in-context context outperforms random by **+1.77pp on test**
- Oracle cross-skill cascading shows **+3.82pp** concentration gain — proves inter-skill correlation is exploitable when labels are accurate
- Balanced ordinal loss boosts concentration val by **+11.1pp** — balancing signal is real

### What did not work
- Per-user LoRA adapters: delta = 0 (too few sessions per user)
- Per-user logistic recalibration: delta = 0 (same reason)
- In-context K=3: hurts slightly on test despite helping on val
- Predicted cascading: +0.04pp — error propagation fully negates the oracle gain
- Confidence-thresholded cascading: no improvement at any threshold
- Balanced ordinal (global): -2.93pp test overall — ordinal penalty introduces medium-bias that hurts clarity/equanimity

### Next Experiments
1. **Skill-specific loss** — apply balanced ordinal only to concentration, vanilla CE for clarity/equanimity (Option A)
2. **Separate LoRA per skill** — one model per skill, each with its own optimal loss (Option B)
3. **Soft ordinal label smoothing** — distribute label probability toward adjacent classes in the target instead of hard distance penalty (Option C)
4. **Chain-of-thought rationale** — structured reasoning before label prediction
5. **LIMU-BERT comparison** — baseline against dedicated IMU pre-trained model
