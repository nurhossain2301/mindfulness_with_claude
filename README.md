# Predicting Post-Session Mindfulness Scores from IMU Data

Predicting post-session mindfulness scores (concentration, clarity, equanimity) from wearable IMU data collected during meditation sessions. The core approach converts 74 statistical IMU features into structured natural language and fine-tunes **Llama 3.1 8B** with LoRA — the first study applying instruction-tuned LLMs to IMU-based mindfulness state prediction.

**WPI BashLab** · ICASSP submission in progress

---

## Results Summary

| Model | Val Macro F1 | Test Macro F1 |
|---|---|---|
| Logistic Regression (baseline) | — | 0.581 |
| LLM + LoRA (this work) | 0.576 | **0.637** |
| In-context K=3 same-user | **0.591** | 0.629 |
| Per-user LoRA adapters | 0.576 | 0.637 |

Per-skill test F1: Concentration 0.590 · Clarity 0.655 · Equanimity 0.665

---

## Dataset

Wearable IMU data from 83 participants across 1,026 meditation sessions. Each session includes:
- 74 statistical features (accelerometer and gyroscope magnitude/axes: mean, std, range, RMS)
- Pre-session self-report scores (concentration, clarity, equanimity on 1–5 scale)
- Post-session labels bucketed into 3 classes: **low / medium / high**

| Split | Sessions | Users |
|---|---|---|
| Train | 786 | 62 |
| Val | 102 | 8 |
| Test | 138 | 13 |

Splits are **user-level** — no user appears in more than one split.

> **Note:** Raw data (`sbir_final/`, `sbir_meta_gyroscope_filtered.csv`) is excluded from version control (contains PII).

---

## Project Structure

```
claud_mindfulness/
├── llm_mindfulness/              # Core LLM module
│   ├── feature_to_text.py        # 74 features → structured text prompts
│   ├── dataset.py                # PyTorch dataset (session × skill examples)
│   ├── evaluate.py               # Inference, macro F1, confusion matrices
│   └── personalized_dataset.py  # Per-user session dataset for adapter training
│
├── run_llm_lora.py               # Global LoRA fine-tuning + evaluation
├── run_llm_incontext.py          # In-context personalization (K=0/1/3/5 + ablation)
├── run_llm_personalized.py       # Per-user LoRA adapter training (mixture-of-adapters)
├── run_llm_calibrated.py         # Post-hoc per-user logistic recalibration
│
├── run_mindfulness_experiments.py        # Classical ML baselines (LR, RF, SVM)
├── run_alternative_deep_models.py        # BiGRU-attention, TCN, Transformer
├── run_deep_trick_models.py              # Focal loss + class-weighting variants
├── run_single_skill_deep_models.py       # Per-skill deep model training
├── run_chunked_imu_models.py             # Chunked raw IMU sequence models
├── run_chunked_100hz_pure_sequence.py    # 100Hz raw IMU sequence models
│
├── create_mixed_session_split.py  # Data splitting utility
├── generate_report.py             # Auto-generate experiment report PDF
│
└── artifacts/                     # All outputs (gitignored: weights, logs, large files)
    ├── llm_lora/                  # LoRA best checkpoint + metrics
    ├── llm_incontext/             # In-context condition results
    ├── llm_calibrated/            # Calibration experiment results
    ├── llm_personalized/          # Per-user adapter files
    ├── alternative_deep_models/   # BiGRU / TCN / Transformer checkpoints
    ├── mindfulness_llm_report.pdf
    └── icassp_novelty_suggestions.pdf
```

---

## Setup

```bash
conda create -n mindfulness python=3.10 -y
conda activate mindfulness

pip install torch transformers peft accelerate
pip install scikit-learn pandas numpy tqdm
pip install reportlab                         # for report generation
```

**Hardware:** Training requires 2× NVIDIA RTX 3090 (24 GB each) with gradient checkpointing.

---

## Running Experiments

### 1. LoRA Fine-Tuning (main model)
```bash
# Train + evaluate
python run_llm_lora.py

# Evaluate existing checkpoint only
python run_llm_lora.py --eval_only

# Custom hyperparameters
python run_llm_lora.py --epochs 5 --lr 1e-4
```
Best checkpoint saved to `artifacts/llm_lora/best_model/` (epoch 2, val F1 = 0.576).

### 2. In-Context Personalization
```bash
python run_llm_incontext.py
```
Evaluates K = 0, 1, 3, 5 same-user examples and K=3 random ablation.
Results saved to `artifacts/llm_incontext/`.

### 3. Per-User LoRA Adapters
```bash
python run_llm_personalized.py
```
Trains individual LoRA adapters per user (mixture-of-adapters). Note: showed zero gain over global model — per-user session count is too low (avg 12.7).

### 4. Post-Hoc Calibration
```bash
python run_llm_calibrated.py
```
Fits per-user logistic recalibration on top of global model predictions. Results saved to `artifacts/llm_calibrated/`.

### 5. Classical & Deep Baselines
```bash
python run_mindfulness_experiments.py   # Logistic Regression, RF, SVM
python run_alternative_deep_models.py   # BiGRU-attention, TCN, Transformer encoder
```

---

## Architecture

### Feature-to-Text Conversion
Each session's 74 features are grouped into semantically meaningful sections and rendered as a structured natural language prompt:

```
[SESSION] Duration: 8m57s | Pre-session scores — concentration: 3/5, clarity: 4/5,
equanimity: 3/5 [ACCELEROMETER — linear body movement, g units] Magnitude mean=1.0070
std=0.0272 range=1.2045 X-axis mean=-0.0440 std=0.0587 rms=0.0734 range=0.8236 ...
[TASK] Predict the participant's post-session concentration score.
Answer with exactly one word — low, medium, or high:
```

### LoRA Configuration
- Base model: `meta-llama/Llama-3.1-8B-Instruct`
- LoRA rank: 16, alpha: 32
- Target modules: q, k, v, o, gate, up, down proj (all attention + FFN)
- Trainable parameters: 41.9M (0.52% of 8.07B total)
- Each skill predicted in a **separate prompt** (joint prediction collapsed to mode)

### In-Context Personalization
For each test session, retrieve K most similar past sessions from the same user using cosine similarity on 74-feature vectors. Prepend compact (~80-token) session summaries as few-shot examples — no additional training required.

---

## Key Findings

- **Single-skill prompting** is critical: joint prediction collapsed to 'all-low'/'all-medium' (F1=0.246); single-skill tripled effective training set and reached F1=0.576 by epoch 2
- **LLM+LoRA beats LR by +5.6pp** (0.637 vs 0.581) without any feature engineering
- **Concentration is hardest** (F1=0.590) — weakest IMU signal correlation
- **Same-user context beats random** by +1.77pp on test (0.629 vs 0.612), confirming genuine personalization signal
- **Per-user adapters failed** — dataset too small (avg 12.7 sessions/user)

---

## Planned Improvements (ICASSP Submission)

See `artifacts/icassp_novelty_suggestions.pdf` for the full plan. Priority items:

1. **Cross-skill cascaded prompting** — predict clarity/equanimity first, use as context for concentration
2. **Temporal-aware retrieval** — recency-weighted similarity for in-context examples
3. **Chain-of-thought rationale** — interpretable reasoning before label prediction
4. **Skill-specific LoRA adapters** — separate adapter per skill instead of shared
5. **LIMU-BERT comparison** — baseline against dedicated IMU pre-trained model

---

## Citation

```bibtex
@inproceedings{bashlab2026mindfulness,
  title     = {Predicting Post-Session Mindfulness Scores from IMU Data
               Using Large Language Models with LoRA Fine-Tuning},
  author    = {WPI BashLab},
  booktitle = {Proc. IEEE ICASSP},
  year      = {2026}
}
```
