#!/usr/bin/env bash
# test.sh
#
# Run the full unit test suite via pytest (or the built-in runner).
# Covers: RoPE correctness, bidirectional attention, GapHead shapes,
# full model forward/backward, data pipeline, generation, and integration
# (one gradient step, overfitting on 4 samples).
#
# Usage:
#   bash scripts/test.sh          # run all tests
#   bash scripts/test.sh -k rope  # filter by keyword (pytest syntax)

set -euo pipefail
cd "$(dirname "$0")/.."

# Use pytest if available, fall back to the built-in runner
if python -m pytest --version &>/dev/null; then
    python -m pytest test_model.py -v "$@"
else
    python test_model.py
fi
