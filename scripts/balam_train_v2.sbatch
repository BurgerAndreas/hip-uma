#!/bin/bash
#SBATCH --job-name=hip-uma-v2
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-node=1
#SBATCH --time=12:00:00
#SBATCH --signal=B:USR1@600
#SBATCH --output=/scratch/aburger/hip-uma-v2-train/logs/%x-%j.out
# HIP-UMA v2 head on SciNet Balam (A100 40 GB): one allocation of the segment chain.
# scripts/train_frozen_hip_segment.sh resumes latest.pt. One allocation does not
# queue the next one; scripts/balam_submit_chain.sh N queues N dependent
# allocations of this file. Settings: PLAN_TRAIN_v2.md.
#
#   First start (cut20):  RUN_NAME=v2-cut20 TARGET_STEPS=500000 bash scripts/balam_submit_chain.sh 6
#   First start (invr):   RUN_NAME=v2-invr TARGET_STEPS=500000 HEAD_READOUT_CUTOFF=100.0 \
#                         HEAD_READOUT_RADIAL=inverse_distance bash scripts/balam_submit_chain.sh 6
#   Phase 2:              RUN_NAME=v2-cut20 TARGET_STEPS=2000000 bash scripts/balam_submit_chain.sh 16
#   Stop:         touch $ROOT/runs/$RUN_NAME/STOP
#   Smoke test:   SBATCH_TIMELIMIT=00:20:00 RUN_NAME=smoke TARGET_STEPS=600 \
#                 SEGMENT_SECONDS=240 CHECKPOINT_EVERY=100 bash scripts/balam_submit_chain.sh 4
#
# Compute nodes have no network: run scripts/backup_run.sh RUN_ROOT uma 30 in tmux
# on a login node. Create $ROOT/logs before the first sbatch call.
set -euo pipefail

: "${RUN_NAME:?Set RUN_NAME}"
: "${TARGET_STEPS:?Set TARGET_STEPS}"
: "${ROOT:=/scratch/aburger/hip-uma-v2-train}"
: "${ASSETS:=/scratch/aburger/hip-ft-profile-20261126}"
: "${TRAIN_DATA:=/scratch/aburger/hip-uma-train-data-20261201/expanded-heads-20261022/data}"
export RUN_NAME TARGET_STEPS ROOT ASSETS TRAIN_DATA

export CODE_ROOT="${CODE_ROOT:-$ROOT/code}"
export PYTHON_BIN="${PYTHON_BIN:-$ASSETS/env/uma/bin/python}"
export DATA_ROOT="${DATA_ROOT:-$TRAIN_DATA}"
export PACKED_ROOT="${PACKED_ROOT:-$TRAIN_DATA/train}"
export RUN_ROOT="$ROOT/runs/$RUN_NAME"
# Balam rejects sbatch calls from compute jobs: no self-continuation here.
# scripts/balam_submit_chain.sh queues the dependent allocations on a login node.
export CONTINUATION_SCRIPT=""
export HIP_UMA_BACKBONE_PATH="${HIP_UMA_BACKBONE_PATH:-$ASSETS/weights/uma/uma-s-1p2.pt}"
if [[ -z "${CODE_REVISION:-}" && -s "$CODE_ROOT/REVISION" ]]; then
    CODE_REVISION=$(<"$CODE_ROOT/REVISION")
fi
export CODE_REVISION="${CODE_REVISION:-}"

# 11.5 h of training in a 12 h allocation; the rest is for the last checkpoint.
export SEGMENT_SECONDS="${SEGMENT_SECONDS:-41400}"
export LOSS_NAME=block-rmse
# v2 head (cut20 default; override HEAD_READOUT_CUTOFF=100.0 HEAD_READOUT_RADIAL=inverse_distance for invr).
export HEAD_LAYERS=2 HEAD_WIDTH_MULTIPLIER=2
export HEAD_MESSAGE_CUTOFF="${HEAD_MESSAGE_CUTOFF:-12.0}"
export HEAD_READOUT_CUTOFF="${HEAD_READOUT_CUTOFF:-20.0}"
export HEAD_READOUT_RADIAL="${HEAD_READOUT_RADIAL:-gaussian}"
export HEAD_READOUT_ENVELOPE_SCALE="${HEAD_READOUT_ENVELOPE_SCALE:-6.0}"
export HEAD_STRUCTURAL_ASR=1 HEAD_CHARGE_SPIN=1 HEAD_CHARGE_SPIN_MODE=intensive_bounded
export HEAD_CHARGE_SPIN_GAIN_SCALE=1.0
# 40 GB GPU: 393,216 pairs run out of memory; 196,608 peak at 28 GB.
export MICROBATCH_PAIRS="${MICROBATCH_PAIRS:-196608}"
# Loader settings of the v1 production runs on this data layout.
export FAST_PACKED_LOADER="${FAST_PACKED_LOADER:-1}"
export PACKED_WINDOW_PREFETCH="${PACKED_WINDOW_PREFETCH:-1}"
export PACKED_WINDOW_MEMORY_GB="${PACKED_WINDOW_MEMORY_GB:-4}"
export LOADER_WORKERS="${LOADER_WORKERS:-1}"
export DEVICE_PREFETCH="${DEVICE_PREFETCH:-1}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export CHECKPOINT_EVERY="${CHECKPOINT_EVERY:-5000}"
export VALIDATE_EVERY="${VALIDATE_EVERY:-100000}"

# Home is read-only on compute nodes; caches go to the run folder.
mkdir -p "$RUN_ROOT/home/.cache" "$RUN_ROOT/tmp"
export HOME="$RUN_ROOT/home" TMPDIR="$RUN_ROOT/tmp" TRITON_CACHE_DIR="$RUN_ROOT/tmp/triton"
if [[ ! -e "$HOME/.cache/fairchem" ]]; then
    cp -r "$ASSETS/runs/cutskip-20261130b/code/fairchem_cache" "$HOME/.cache/fairchem"
fi
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1
export PATH="$(dirname "$PYTHON_BIN"):$PATH"
# Triton needs a C compiler.
module load gcc/11.4.0 2>/dev/null || true
CC=$(command -v gcc)
export CC

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "run=$RUN_NAME target=$TARGET_STEPS segment=${SEGMENT_INDEX:-0} code=$CODE_REVISION"
# exec: the launcher becomes the batch shell and receives USR1 before the time limit.
exec bash "$CODE_ROOT/scripts/train_frozen_hip_segment.sh"
