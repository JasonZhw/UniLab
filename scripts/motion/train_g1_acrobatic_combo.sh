#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
REFERENCE_MOTION="${REFERENCE_MOTION:-${REPO_ROOT}/logs/rsl_rl_ppo/G1FlipTracking/RadeonG1Lab_2026-08-06_mujoco/reference_motion.npz}"

EXPECTED_REFERENCE_SHA256="69340d995aeac6f1a1d8ed85cec2b8220663c131024f40f013417381176f85af"
UV_BIN="${UV_BIN:-uv}"

require_file() {
  local path="$1"
  local label="$2"
  if [[ ! -f "${path}" ]]; then
    echo "${label} not found: ${path}" >&2
    exit 1
  fi
}

require_file "${REFERENCE_MOTION}" "Reference motion"

actual_reference_sha256="$(sha256sum "${REFERENCE_MOTION}" | awk '{print $1}')"
if [[ "${actual_reference_sha256}" != "${EXPECTED_REFERENCE_SHA256}" ]]; then
  echo "Reference SHA-256 mismatch." >&2
  echo "Expected: ${EXPECTED_REFERENCE_SHA256}" >&2
  echo "Actual:   ${actual_reference_sha256}" >&2
  exit 1
fi

ITERATIONS="${1:-1800}"
INITIAL_CHECKPOINT="${2:-}"
if ! [[ "${ITERATIONS}" =~ ^[1-9][0-9]*$ ]]; then
  echo "Iterations must be a positive integer: ${ITERATIONS}" >&2
  exit 2
fi
if ! command -v "${UV_BIN}" >/dev/null 2>&1; then
  echo "uv executable not found: ${UV_BIN}" >&2
  exit 1
fi
if [[ -n "${INITIAL_CHECKPOINT}" ]]; then
  require_file "${INITIAL_CHECKPOINT}" "Initial PPO checkpoint"
fi
if [[ ! -d "${REPO_ROOT}/.git" ]]; then
  echo "UniLab checkout not found: ${REPO_ROOT}" >&2
  exit 1
fi

LOG_ROOT="${LOG_ROOT:-${REPO_ROOT}/logs/rsl_rl_ppo/G1FlipTracking}"
mkdir -p "${LOG_ROOT}/nan_dumps"
cd "${REPO_ROOT}"

command=(
  "${UV_BIN}" run --no-sync train
  --algo ppo
  --task g1_flip_tracking
  --sim mujoco
  algo.seed=2
  algo.num_envs=512
  "algo.max_iterations=${ITERATIONS}"
  algo.save_interval=25
  algo.algorithm.learning_rate=0.00001
  algo.algorithm.entropy_coef=0.0005
  algo.algorithm.disable_finite_checks=false
  "++env.motion_file=${REFERENCE_MOTION}"
  ++env.sampling_mode=start
  ++env.sampling_start_ratio=0.0
  ++env.truncate_on_clip_end=true
  ++env.max_episode_seconds=16.0
  ++env.anchor_pos_z_threshold=0.45
  ++env.anchor_ori_threshold=1.2
  ++env.ee_body_pos_z_threshold=0.60
  ++env.terminate_on_undesired_contacts=true
  ++env.undesired_contact_z_threshold=0.05
  reward.scales.motion_global_root_pos=10.0
  reward.scales.motion_global_root_ori=12.0
  reward.scales.motion_body_pos=12.0
  reward.scales.motion_body_ori=12.0
  reward.scales.motion_body_lin_vel=6.0
  reward.scales.motion_body_ang_vel=11.0
  ++reward.scales.motion_ee_body_pos_z=12.0
  reward.scales.motion_joint_pos=4.5
  reward.scales.motion_joint_vel=2.0
  ++reward.scales.motion_root_ang_vel=11.0
  ++reward.scales.motion_foot_pos_xy=6.0
  ++reward.scales.motion_worst_foot_pos_xy=3.5
  ++reward.scales.undesired_contacts=-10.0
  reward.scales.action_rate_l2=-0.0020
  reward.scales.joint_limit=-10.0
  reward.std_root_pos=0.25
  reward.std_root_ori=0.30
  reward.std_body_pos=0.20
  reward.std_body_ori=0.30
  reward.std_body_lin_vel=1.0
  reward.std_body_ang_vel=2.0
  reward.std_joint_pos=0.30
  reward.std_joint_vel=1.25
  training.no_play=true
  "training.log_root=${LOG_ROOT}"
  "training.nan_guard.output_dir=${LOG_ROOT}/nan_dumps"
)

if [[ -n "${INITIAL_CHECKPOINT}" ]]; then
  command+=("algo.load_run=${INITIAL_CHECKPOINT}")
fi

"${command[@]}"
