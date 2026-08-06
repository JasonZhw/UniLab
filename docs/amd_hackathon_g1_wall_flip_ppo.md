# RadeonG1Lab: G1 Wall-Assisted Backflip with UniLab PPO

## Overview

This AMD Hackathon Track 3 artifact demonstrates a wall-assisted backflip
executed by a Unitree G1 policy trained with Proximal Policy Optimization
(PPO). The controller runs in the UniLab `G1WallFlipTracking` task with the
MuJoCo physics backend.

The submitted video is a deterministic rollout of the trained policy. It is
not a kinematic replay of the reference trajectory.

## Artifacts

The committed artifacts are stored at:

```text
logs/rsl_rl_ppo/G1WallFlipTracking/RadeonG1Lab_2026-07-26_mujoco/
|-- SHA256SUMS
|-- evaluation.json
|-- final_ppo_policy.pt
|-- play_video.mp4
|-- reference_motion.npz
|-- run_config.json
`-- run_summary.json
```

The final checkpoint SHA-256 is:

```text
5516ab8cde5fd84ab4d2a8451638696828862d032cfd6d494cee27a099f1319e
```

## Method

Training used UniLab's native G1 wall-flip motion-tracking environment, the
MuJoCo rigid-body simulator, and the RSL-RL-compatible PPO pipeline. The
fine-tuning stage used:

- 1,024 parallel environments;
- 500 additional PPO iterations;
- 12,288,000 environment steps;
- seed 1;
- 24 simulation steps per environment and iteration;
- an actor and critic with hidden widths 512, 256, and 128; and
- the official UniLab `wallflip` PPO checkpoint as initialization.

The policy was optimized on an AMD Radeon GPU through ROCm. The original run
recorded PyTorch device `cuda`, which is the device string used by the ROCm
build of PyTorch.

## Verified Rollout

The committed deterministic rollout completed all 198 reference frames.

| Metric | Result |
|---|---:|
| Evaluation result | Pass |
| Wall-contact control steps | 13 |
| First wall contact | 1.34 s |
| Last wall contact | 1.58 s |
| Main-axis accumulated rotation | 5.8423 rad |
| Total rotation path | 10.9603 rad |
| Apex pelvis height | 1.1878 m |
| Landing pelvis height | 0.7558 m |
| Landing upright score | 0.9785 |
| Final left-foot ground contact | Yes |
| Final right-foot ground contact | Yes |

This result is a deterministic single-rollout demonstration. It does not claim
a multi-seed robustness result or real-robot validation.

## Environment

The recorded run used:

- Linux 6.8.0-79-generic;
- Python 3.12.3;
- MuJoCo;
- PyTorch with ROCm; and
- an AMD Radeon GPU.

The complete resolved training configuration is committed as
`run_config.json`.

## Required Assets

The task uses assets distributed by UniLab:

- motion: `flip_from_wall_104__A304.npz`, committed in the artifact as
  `reference_motion.npz` for offline evaluation;
- scene: `scene_flat_with_wall.xml`; and
- official initialization checkpoint: `wallflip/model_0.pt`.

The reference motion SHA-256 used for this run is:

```text
7c84239521b43fe1c74b0cfa646101b8b092599b0113c94b8ab8d650627556aa
```

The committed reference motion makes evaluation independent of the motion
download service. UniLab downloads the official initialization checkpoint and
any missing robot assets from Hugging Face on first use. In regions where Hugging Face is unavailable, set
`HF_ENDPOINT=https://hf-mirror.com`.

## Reproduction

Install the ROCm environment:

```bash
make sync-rocm
```

Fetch the official wall-flip checkpoint and assets:

```bash
uv run demo wallflip
```

Close the interactive demo after the download completes.

Evaluate the committed fine-tuned policy and require all success gates:

```bash
uv run scripts/motion/evaluate_g1_wall_flip_ppo.py \
  logs/rsl_rl_ppo/G1WallFlipTracking/RadeonG1Lab_2026-07-26_mujoco/final_ppo_policy.pt \
  --motion-file logs/rsl_rl_ppo/G1WallFlipTracking/RadeonG1Lab_2026-07-26_mujoco/reference_motion.npz \
  --steps 250 \
  --json /tmp/g1_wall_flip_evaluation.json \
  --strict
```

Render a fresh MuJoCo rollout:

```bash
uv run scripts/motion/evaluate_g1_wall_flip_ppo.py \
  logs/rsl_rl_ppo/G1WallFlipTracking/RadeonG1Lab_2026-07-26_mujoco/final_ppo_policy.pt \
  --motion-file logs/rsl_rl_ppo/G1WallFlipTracking/RadeonG1Lab_2026-07-26_mujoco/reference_motion.npz \
  --steps 250 \
  --json /tmp/g1_wall_flip_evaluation.json \
  --video /tmp/g1_wall_flip_ppo.mp4 \
  --strict
```

Re-run the 500-iteration PPO fine-tuning stage:

```bash
scripts/motion/train_g1_wall_flip_ppo.sh 500
```

An explicit initialization checkpoint can be supplied as the second argument:

```bash
scripts/motion/train_g1_wall_flip_ppo.sh 500 /absolute/path/to/model_0.pt
```

## Licensing and Provenance

UniLab source code, task assets, and downloaded checkpoints remain subject to
their upstream licenses and notices. The fine-tuned checkpoint, run metadata,
evaluation report, and rollout video are included as competition artifacts.
No claim of authorship is made over the upstream reference motion or official
initialization checkpoint.
