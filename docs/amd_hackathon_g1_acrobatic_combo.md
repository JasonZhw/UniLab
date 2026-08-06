# RadeonG1Lab: G1 Acrobatic Combo with UniLab PPO

## Overview

This AMD Hackathon Track 3 entry demonstrates a physics-executed Unitree G1
acrobatic sequence built with the UniLab framework and Proximal Policy
Optimization (PPO). The motion is named **Front Aerial, Front Handspring, and
Consecutive Backflip Combo** and combines:

1. a front aerial,
2. a hand-supported front handspring,
3. consecutive backflips, and
4. an upright landing and recovery.

The submitted video is a deterministic MuJoCo rollout of the PPO policy. It is
not a kinematic playback of the training reference.

## Artifacts

The final artifacts are stored at:

```text
logs/rsl_rl_ppo/G1FlipTracking/RadeonG1Lab_2026-08-06_mujoco/
|-- final_ppo_policy.pt
|-- play_video.mp4
|-- reference_motion.npz
|-- run_config.json
`-- SHA256SUMS
```

The policy checkpoint SHA-256 is:

```text
61dd596aea6632a5218f39f42d5be10a4706eb58ceac722f69895f82b4cd379b
```

## Method

Training used UniLab's G1 motion-tracking environment, MuJoCo rigid-body
simulation, and the RSL-RL-compatible PPO pipeline. The final stage used 512
parallel environments, seed 2, a learning rate of `1e-5`, and a 16-second
episode horizon. PyTorch policy optimization ran on an AMD Radeon GPU through
ROCm.

The policy was trained by tracking the included reference motion with PPO.
The reference supplies target motion observations, while the learned policy
produces feedback actions from the current simulated G1 state.

The reward combines root pose, body pose and velocity, joint pose and velocity,
end-effector height, root angular velocity, foot placement, action smoothness,
joint-limit penalties, and undesired-contact penalties. A staged curriculum was
used during development to stabilize takeoff, rotation, landing, and upright
recovery.

## Verified Result

| Metric | Result |
|---|---:|
| Deterministic rollout | 726 / 726 frames |
| Rollout duration | 14.52 s |
| Nominal multi-environment completion | 16 / 16 |
| Joint-position RMSE, 95th percentile | 0.5591 rad |
| Undesired torso, pelvis, or head ground contacts | 0 steps |
| Final double-foot contact rate | 100% |
| Final minimum upright score | 0.9952 |

The controller is a nominal demonstration candidate. It did not meet the
project's internal 90% robustness target: randomized initialization completed
32 of 64 trials, and the periodic 1 N push test completed 43 of 64 trials.

## Environment

The verified environment used Linux 6.8.0-79-generic, Python 3.12.3, PyTorch
2.11.0+rocm7.2, ROCm/HIP 7.2.26015, and MuJoCo 3.8.0. This feature branch is
based on UniLab commit `a77f1ca14207031b37420af87e00bc92a747e526`.

## Reference Motion

The included `reference_motion.npz` is the public reference trajectory used
for PPO motion-tracking training and evaluation. UniLab exposes its target state
as policy conditioning, while the learned policy computes feedback actions from
the current simulated G1 state. The demo is therefore a policy rollout, not a
kinematic replay. The project team has confirmed public redistribution
permission for this processed trajectory. Its expected SHA-256 is:

```text
69340d995aeac6f1a1d8ed85cec2b8220663c131024f40f013417381176f85af
```

## Reproduction

Install the repository environment following the main UniLab README. Run the
deterministic 16-environment evaluation:

```bash
mkdir -p outputs
uv run scripts/motion/evaluate_g1_acrobatic_combo.py \
  logs/rsl_rl_ppo/G1FlipTracking/RadeonG1Lab_2026-08-06_mujoco/final_ppo_policy.pt \
  --steps 850 \
  --num-envs 16 \
  --require-completions 16 \
  --maximum-termination-fraction 0.10 \
  --maximum-joint-rmse-p95 0.60 \
  --ee-body-pos-z-threshold 0.60 \
  --anchor-pos-z-threshold 0.45 \
  --anchor-ori-threshold 1.20 \
  --json outputs/g1_acrobatic_combo_evaluation.json \
  --strict
```

Render a fresh deterministic MuJoCo rollout:

```bash
uv run scripts/motion/render_g1_acrobatic_combo.py \
  logs/rsl_rl_ppo/G1FlipTracking/RadeonG1Lab_2026-08-06_mujoco/final_ppo_policy.pt \
  --steps 850 \
  --video outputs/g1_acrobatic_combo.mp4 \
  --json outputs/g1_acrobatic_combo_rollout.json \
  --disable-reset-randomization \
  --camera-distance 3.0
```

Re-run the final PPO training stage:

```bash
scripts/motion/train_g1_acrobatic_combo.sh 1800
```

An optional initialization checkpoint may be provided as the second argument.
The script reproduces the final full-sequence stage. Reproducing the complete
historical curriculum also requires separately authorized intermediate assets.

## Licensing

UniLab repository licensing and notices remain authoritative for source code.
The checkpoint, demo, and processed reference motion are distributed for the
competition submission with public redistribution permission.
