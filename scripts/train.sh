#!/usr/bin/env bash
# train.sh
#
# Full training run on the a^n b^m c^n d^m synthetic task.
# Trains a 6-layer bidirectional RoPE transformer with a Gap-Pointer head
# for 50 epochs.  Generation eval (dyck2_acc, exact_acc) runs every 5 epochs
# and example tables are uploaded to W&B.
#
# Checkpoints and the local .log file are written to:
#   checkpoints/<run_name>_best.pt
#   checkpoints/<run_name>.log
#
# Usage:
#   bash scripts/train.sh
#   bash scripts/train.sh --n_max 12 --m_max 12   # harder sequences
#   bash scripts/train.sh --wandb_project myproject

set -euo pipefail
cd "$(dirname "$0")/.."

python train.py \
    --n_layer 10 \
    --n_head  8 \
    --n_embd  32 \
    --max_seq_len 64 \
    --n_min 2 --n_max 16 \
    --m_min 2 --m_max 16 \
    --train_size 50000 \
    --val_size   5000  \
    --batch_size 16   \
    --lr 3e-4          \
    --num_epochs 200    \
    --sample_every 5   \
    --n_gen_eval 2048   \
    --n_show 4         \
    --wandb_project topodiff \
    --output_dir checkpoints \
    --seed 42 \
    --warmup_epochs 5 \
    "$@"
