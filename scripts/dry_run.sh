#!/usr/bin/env bash
# dry_run.sh
#
# Smoke-test the full pipeline (W&B logging, generation eval, checkpoint saving)
# on a tiny dataset for 2 epochs.  The W&B run is automatically deleted
# afterwards, so nothing pollutes your project history.
#
# Usage:
#   bash scripts/dry_run.sh

set -euo pipefail
cd "$(dirname "$0")/.."

python train.py \
    --wandb_dry_run \
    --wandb_project topodiff \
    --sample_every 1 \
    --n_show 2 \
    --output_dir checkpoints
