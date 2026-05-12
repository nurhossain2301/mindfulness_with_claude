#!/bin/bash
set -e
LOG_DIR="artifacts"

echo "========================================================"
echo " Option A already running (PID check below)"
echo "========================================================"

# Wait for Option A to finish
while pgrep -f "run_llm_lora.py --skill_specific" > /dev/null; do
    sleep 60
done
echo "Option A done at $(date)"

echo "========================================================"
echo " Starting Option B: per-skill LoRA"
echo "========================================================"
python3 run_llm_per_skill.py --epochs 10 \
    > "$LOG_DIR/llm_lora_per_skill_train.log" 2>&1
echo "Option B done at $(date)"

echo "========================================================"
echo " Starting Option C: soft label smoothing (alpha=0.1)"
echo "========================================================"
python3 run_llm_lora.py \
    --ordinal --soft_alpha 0.1 --ordinal_lambda 0.5 \
    --epochs 10 \
    > "$LOG_DIR/llm_lora_soft_smooth_train.log" 2>&1
echo "Option C done at $(date)"

echo "All options complete!"
