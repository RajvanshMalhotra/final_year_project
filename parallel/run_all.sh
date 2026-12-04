#!/usr/bin/env bash
# Run every method with identical settings, then check they match. Usage: bash parallel/run_all.sh [procs]
set -euo pipefail
cd "$(dirname "$0")/.."
N="${1:-2}"
rm -f results/W2/*.json
run() { torchrun --standalone --nproc_per_node="$N" -m "$@"; }
python -m parallel.single
run parallel.ddp
run parallel.zero --stage 1
run parallel.zero --stage 2
run parallel.context
run parallel.offload
run parallel.offload --activations
python -m parallel.compare
