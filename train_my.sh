#!/usr/bin/env bash
set -euo pipefail

INSTANCE_PROMPT=$(python - <<'PY'
import random

print(
    random.choice(
        [
            "anime style portrait",
            "cartoon face",
            "anime character face",
        ]
    )
)
PY
)

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export MODEL_NAME="${SCRIPT_DIR}/model"

PEFT_TYPE="boft"
BLOCK_NUM=8
BLOCK_SIZE=0
LEARNING_RATE="1e-4"
MAX_TRAIN_STEPS=15000
CHECKPOINTING_STEPS=1000
VALIDATION_STEPS=1000

export PROJECT_NAME="dreambooth_${PEFT_TYPE}"

export INSTANCE_DIR="${SCRIPT_DIR}/small"

if ! python - <<'PY'
import torch  # noqa: F401
import accelerate  # noqa: F401
PY
then
  cat 1>&2 <<'EOF'
Error: your current Python environment cannot import torch/accelerate.

Common symptoms:
- ModuleNotFoundError: No module named 'torch'
- ImportError: libtorch_cpu.so: undefined symbol: iJIT_NotifyEvent

This is an environment issue, not a DreamBooth script bug.

Fix by reinstalling PyTorch stack from the official CUDA 11.8 channel set:

  conda activate peft
  pip uninstall -y torch torchvision torchaudio xformers
  conda install -y pytorch==2.1.2 torchvision==0.16.2 torchaudio==2.1.2 pytorch-cuda=11.8 -c pytorch -c nvidia
  conda install -y xformers -c xformers

Then re-run ./train_my.sh.
EOF
  exit 1
fi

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
  OUTPUT_DIR="${SCRIPT_DIR}/output/${PEFT_TYPE}_lr${LEARNING_RATE}_steps${MAX_TRAIN_STEPS}_nbf${N_BUTTERFLY_FACTOR}"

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
