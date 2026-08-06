#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
UV_BIN="${UV_BIN:-uv}"
ITERATIONS="${1:-500}"
DEFAULT_INITIAL_CHECKPOINT="${REPO_ROOT}/src/unilab/assets/checkpoints/wallflip/model_0.pt"
DEFAULT_REFERENCE_MOTION="${REPO_ROOT}/logs/rsl_rl_ppo/G1WallFlipTracking/RadeonG1Lab_2026-07-26_mujoco/reference_motion.npz"
INITIAL_CHECKPOINT="${2:-${INITIAL_CHECKPOINT:-${DEFAULT_INITIAL_CHECKPOINT}}}"
REFERENCE_MOTION="${REFERENCE_MOTION:-${DEFAULT_REFERENCE_MOTION}}"
LOG_ROOT="${LOG_ROOT:-${REPO_ROOT}/logs/rsl_rl_ppo/G1WallFlipTracking/reproduction}"

if ! [[ "${ITERATIONS}" =~ ^[1-9][0-9]*$ ]]; then
  echo "Iterations must be a positive integer: ${ITERATIONS}" >&2
  exit 2
fi
if ! command -v "${UV_BIN}" >/dev/null 2>&1; then
  echo "uv executable not found: ${UV_BIN}" >&2
  exit 1
fi
if [[ ! -f "${REFERENCE_MOTION}" ]]; then
  echo "Reference motion not found: ${REFERENCE_MOTION}" >&2
  exit 1
fi
if [[ ! -f "${INITIAL_CHECKPOINT}" ]]; then
  printf '%s\n' \
    "Initial wall-flip PPO checkpoint not found:" \
    "  ${INITIAL_CHECKPOINT}" \
    "" \
    "Fetch the official checkpoint first:" \
    "  uv run demo wallflip" \
    "" \
    "Then close the demo and run this script again." >&2
  exit 1
fi

mkdir -p "${LOG_ROOT}/nan_dumps"
cd "${REPO_ROOT}"

"${UV_BIN}" run --no-sync train \
  --algo ppo \
  --task g1_wall_flip_tracking \
  --sim mujoco \
  algo.seed=1 \
  algo.num_envs=1024 \
  "algo.max_iterations=${ITERATIONS}" \
  algo.save_interval=50 \
  "algo.load_run=${INITIAL_CHECKPOINT}" \
  "++env.motion_file=${REFERENCE_MOTION}" \
  algo.algorithm.disable_finite_checks=true \
  training.no_play=true \
  "training.log_root=${LOG_ROOT}" \
  "training.nan_guard.output_dir=${LOG_ROOT}/nan_dumps"
