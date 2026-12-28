#!/bin/bash

set -e

# ==========================================
# Environment Setup
# ==========================================

source "$HOME/anaconda3/etc/profile.d/conda.sh"
conda activate lerobot

cd "$HOME/lerobot_cloid"

# ==========================================
# Training Configuration
# ==========================================

DATASET_ROOT="$HOME/datasets/cloid_towel_folding"
OUTPUT_DIR="outputs/pi05_cloid_grasp_test"

BATCH_SIZE=4
NUM_WORKERS=2
STEPS=10
LOG_FREQ=1
GRASP_RATIO=0.20
SEED=42

# ==========================================
# PI0.5 Training
# ==========================================

lerobot-train \
    --dataset.repo_id=local/cloid_towel_folding \
    --dataset.root="$DATASET_ROOT" \
    --dataset.video_backend=pyav \
    --policy.type=pi05 \
    --policy.pretrained_path=lerobot/pi05_base \
    --policy.device=cuda \
    --policy.dtype=bfloat16 \
    --policy.freeze_vision_encoder=true \
    --policy.train_expert_only=true \
    --policy.gradient_checkpointing=true \
    --policy.use_relative_actions=false \
    --policy.chunk_size=50 \
    --policy.push_to_hub=false \
    --cloid_grasp_sampling=true \
    --grasp_sampling_ratio="$GRASP_RATIO" \
    --batch_size="$BATCH_SIZE" \
    --num_workers="$NUM_WORKERS" \
    --steps="$STEPS" \
    --log_freq="$LOG_FREQ" \
    --save_checkpoint=false \
    --trackio.enable=false \
    --seed="$SEED" \
    --output_dir="$OUTPUT_DIR"