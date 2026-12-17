#!/usr/bin/env bash
# Single-GPU 24GB (RTX 3090 / 4090) 4-bit QLoRA fine-tuning for Qwen2.5-VL-7B-Instruct
# using ms-swift. Expected peak VRAM: ~14-17 GB.
set -euo pipefail

MODEL_ID="${MODEL_ID:-Qwen/Qwen2.5-VL-7B-Instruct}"
DATA_DIR="${DATA_DIR:-training/vlm_qlora/data}"
OUTPUT_DIR="${OUTPUT_DIR:-output/qwen25-vl-7b-med-qlora}"
EPOCHS="${EPOCHS:-3}"
LR="${LR:-1e-4}"

if [ ! -f "${DATA_DIR}/train_swift.jsonl" ]; then
  echo "[1/2] Building synthetic multimodal SFT dataset..."
  python training/vlm_qlora/build_sft_dataset.py --out-dir "${DATA_DIR}"
fi

echo "[2/2] Launching ms-swift QLoRA training on ${MODEL_ID}..."
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" \
MAX_PIXELS="${MAX_PIXELS:-602112}" \
swift sft \
  --model "${MODEL_ID}" \
  --train_type lora \
  --quant_bits 4 \
  --bnb_4bit_compute_dtype bfloat16 \
  --bnb_4bit_quant_type nf4 \
  --bnb_4bit_use_double_quant true \
  --dataset "${DATA_DIR}/train_swift.jsonl" \
  --split_dataset_ratio 0.1 \
  --torch_dtype bfloat16 \
  --num_train_epochs "${EPOCHS}" \
  --per_device_train_batch_size 1 \
  --per_device_eval_batch_size 1 \
  --gradient_accumulation_steps 8 \
  --learning_rate "${LR}" \
  --lora_rank 16 \
  --lora_alpha 32 \
  --lora_dropout 0.05 \
  --target_modules all-linear \
  --freeze_vit true \
  --gradient_checkpointing true \
  --max_length 2048 \
  --eval_steps 20 \
  --save_steps 40 \
  --save_total_limit 2 \
  --logging_steps 5 \
  --warmup_ratio 0.1 \
  --output_dir "${OUTPUT_DIR}" \
  --seed 42
