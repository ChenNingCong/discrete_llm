#!/usr/bin/env bash
# generate.sh
#
# Run iterative insertion generation from a checkpoint.
# Starts from a partial token sequence and grows it to --target_len
# by repeatedly inserting the globally best (slot, token) pair.
#
# Usage:
#   bash scripts/generate.sh                            # defaults below
#   bash scripts/generate.sh --start a,b,c --target_len 10
#   bash scripts/generate.sh --checkpoint checkpoints/my_run_best.pt
#
# Arguments are forwarded to generate.py; see that file for all options.

set -euo pipefail
cd "$(dirname "$0")/.."

# Default: find the most recently modified checkpoint
CKPT="${CHECKPOINT:-$(ls -t checkpoints/*_best.pt 2>/dev/null | head -1)}"

if [[ -z "$CKPT" ]]; then
    echo "No checkpoint found in checkpoints/. Train a model first."
    exit 1
fi

echo "Using checkpoint: $CKPT"

python generate.py \
    --checkpoint "$CKPT" \
    --start "a,b,c" \
    --target_len 8 \
    "$@"
