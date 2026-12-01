#!/usr/bin/env bash
# Queue a HIP-UMA v2 run on SciNet Balam as a chain of dependent allocations.
# Balam rejects sbatch calls from compute jobs, so the segment launcher cannot
# queue its own successor there. Run this file on a login node instead:
#
#   RUN_NAME=v2-cut20 TARGET_STEPS=500000 bash scripts/balam_submit_chain.sh 6
#
# Each job resumes latest.pt of the run folder. Jobs that start after the target
# is reached, or after `touch $ROOT/runs/$RUN_NAME/STOP`, end at once; cancel
# them with `scancel $(cat $ROOT/runs/$RUN_NAME/chain_jobs)`.
# Other settings pass through the environment (see balam_train_v2.sbatch).
set -euo pipefail

: "${RUN_NAME:?Set RUN_NAME}"
: "${TARGET_STEPS:?Set TARGET_STEPS}"
: "${ROOT:=/scratch/aburger/hip-uma-v2-train}"
export RUN_NAME TARGET_STEPS ROOT
count=${1:-6}
script="$(cd "$(dirname "$0")" && pwd)/balam_train_v2.sbatch"
mkdir -p "$ROOT/logs" "$ROOT/runs/$RUN_NAME"

previous=""
for ((index = 0; index < count; index++)); do
    dependency=()
    if [[ -n "$previous" ]]; then dependency=(--dependency="afterany:$previous"); fi
    response=$(SEGMENT_INDEX=$index sbatch --parsable "${dependency[@]}" "$script")
    previous="${response%%;*}"
    echo "$previous" >>"$ROOT/runs/$RUN_NAME/chain_jobs"
    echo "segment $index: job $previous"
done
