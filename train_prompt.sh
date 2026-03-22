#!/usr/bin/env bash
set -euo pipefail

# Fallback prompt used only when an image has no matching {image_name}.txt.
INSTANCE_PROMPT="anime style portrait"

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export MODEL_NAME="${SCRIPT_DIR}/model"

PEFT_TYPE="boft"
BLOCK_NUM=8
BLOCK_SIZE=0
LEARNING_RATE="1e-5"
MAX_TRAIN_STEPS=8000
CHECKPOINTING_STEPS=1000
VALIDATION_STEPS=1000

export PROJECT_NAME="dreambooth_${PEFT_TYPE}"

export INSTANCE_DIR="${SCRIPT_DIR}/small"

if command -v accelerate >/dev/null 2>&1; then
  ACCELERATE_LAUNCH=(accelerate launch)
else
  if python -c "import accelerate" >/dev/null 2>&1; then
    ACCELERATE_LAUNCH=(python -m accelerate.commands.launch)
  else
    echo "Error: 'accelerate' is not available in this shell. Activate your env first, e.g. 'conda activate peft'." 1>&2
    exit 127
  fi
fi

for N_BUTTERFLY_FACTOR in 1 2; do
  export RUN_NAME="small_style_${PEFT_TYPE}_lr${LEARNING_RATE}_steps${MAX_TRAIN_STEPS}_nbf${N_BUTTERFLY_FACTOR}"
  OUTPUT_DIR="${SCRIPT_DIR}/output/${PEFT_TYPE}_lr${LEARNING_RATE}_steps${MAX_TRAIN_STEPS}_nbf${N_BUTTERFLY_FACTOR}_bn${BLOCK_NUM}"

  "${ACCELERATE_LAUNCH[@]}" train_dreambooth.py \
    --pretrained_model_name_or_path="$MODEL_NAME" \
    --instance_data_dir="$INSTANCE_DIR" \
    --output_dir="$OUTPUT_DIR" \
    --wandb_project_name="$PROJECT_NAME" \
    --wandb_run_name="$RUN_NAME" \
    --instance_prompt="$INSTANCE_PROMPT" \
    --validation_prompt="$INSTANCE_PROMPT" \
    --resolution=512 \
    --train_batch_size=1 \
    --num_dataloader_workers=2 \
    --lr_scheduler="constant" \
    --lr_warmup_steps=0 \
    --use_boft \
    --boft_block_num=$BLOCK_NUM \
    --boft_block_size=$BLOCK_SIZE \
    --boft_n_butterfly_factor=$N_BUTTERFLY_FACTOR \
    --boft_dropout=0.1 \
    --boft_bias="boft_only" \
    --learning_rate="$LEARNING_RATE" \
    --max_train_steps=$MAX_TRAIN_STEPS \
    --checkpointing_steps=$CHECKPOINTING_STEPS \
    --validation_steps=$VALIDATION_STEPS \
    --report_to="wandb"
done
