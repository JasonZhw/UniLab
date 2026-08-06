# RadeonG1 Lab: Reproducible Humanoid Reinforcement Learning on AMD Radeon and ROCm

> **Track 3 Technical Report — working draft**  
> Status: evidence-aware draft; all `{{PLACEHOLDER}}` values must be replaced from archived run artifacts.  
> Team: {{TEAM_NAME}}  
> Repository: {{PUBLIC_REPOSITORY_URL}}  
> Release commit/tag: {{COMMIT_OR_TAG}}

This report evaluates only the competition branch delta against its `main` baseline and the artifacts produced when that same code runs on the AMD Radeon machine. The repository's pre-existing README is not used as evidence for competition-specific capability or hardware claims.

## Abstract

RadeonG1 Lab is a modular Physical AI project for training and evaluating Unitree G1 humanoid control policies with UniLab. Its original task asks a 29-DoF humanoid to follow a long, continuous waypoint path spelling **“AMD YES!”**. The task combines a path-level heading controller with reinforcement-learned locomotion, allowing the controller to decide where the robot should move while the policy learns how to remain stable and track the resulting velocity commands.

The branch adds a new path-following environment, FlashSAC owners for MuJoCo and MotrixSim, task tests, motion-tracking and wall-flip owners, and reproducible run-artifact support. The formal path-follow experiment uses FlashSAC as the single algorithm baseline and compares independently trained MuJoCo and MotrixSim runs. The final project also integrates team-developed G1 motion-tracking and high-dynamic skills, including {{TEAM_TASKS_TO_ADD}}. Capability and AMD performance numbers are reported only after the corresponding checkpoint, fixed evaluation, ROCm environment snapshot, and AMD SMI telemetry have been archived.

We evaluate task completion, path progress, tracking accuracy, falls, robustness, end-to-end training time, throughput, GPU utilization, and peak VRAM. We also provide fixed-budget reward ablations, reproducibility instructions, configuration-owned backend selection, tests, checkpoints, and raw result summaries. No physical-robot execution is claimed unless explicitly identified in the final evidence package.

## 1. Target Application

Humanoid robots deployed in inspection, service, and industrial environments must combine low-level balance with higher-level spatial objectives. A conventional velocity-command locomotion benchmark tests whether a policy can follow a desired forward, lateral, and yaw velocity, but it does not test whether a robot can execute a long route containing sharp turns, reversals, and precise stopping points.

RadeonG1 Lab therefore defines a path-following application in which a Unitree G1 must traverse a continuous 2D route spelling “AMD YES!”. The route contains an ordered set of waypoints, sharp changes in heading, backtracking strokes, and a final stopping target.

The task is relevant to real applications such as waypoint-based inspection, indoor delivery, patrol, and navigation between work cells. Our simulation results demonstrate transfer readiness and robustness properties; they do not by themselves prove deployment on physical hardware.

## 2. System Architecture

```text
Task owner configuration (Hydra)
            |
            v
Batched physics: MuJoCo or MotrixSim
  reset / step / reward / observation
            |
      rollout and buffer
            v
AMD Radeon GPU through ROCm
  policy inference and learner updates
            |
            v
checkpoint / evaluation / telemetry / report
```

UniLab isolates backend-specific behavior behind backend adapters and owner configurations. A backend is selected with a task owner such as `g1_path_follow/mujoco` or `g1_path_follow/motrix`; changing only an identity field is not used as a backend switch.

Component placement and performance claims are taken from the formal AMD run configuration, telemetry, and profiler output rather than from the repository README. We keep physics throughput, learner throughput, and complete training throughput as separate measurements.

### 2.1 Software stack

The table below describes the archived AMD training run, not the report-authoring workstation.

| Component | Validated version |
|---|---|
| UniLab | `60528cfb1e06a185247bb95221eb25c26bf19f11` (dirty worktree recorded) |
| Operating system | Linux 6.8.0-79, x86_64, glibc 2.39 |
| Python | `{{PYTHON_VERSION}}` |
| PyTorch | `{{TORCH_VERSION}}` |
| ROCm / HIP | `{{ROCM_VERSION}}` / `{{HIP_VERSION}}` |
| GPU | AMD Radeon Graphics, 49,136 MB reported total memory |
| CPU | AMD EPYC 9334 32-Core Processor, 64 reported cores |
| MuJoCo | `{{MUJOCO_VERSION}}` |
| MotrixSim | `{{MOTRIX_VERSION_OR_NOT_VALIDATED}}` |

## 3. Dataset and Task Assets

The path-following task does not require an external demonstration dataset. Its target is generated procedurally by `build_amd_yes_path`, which returns an ordered sequence of 2D waypoints. The robot model, scene assets, and controller configuration are provided through UniLab.

The teammate acrobatic portfolio uses a reference-conditioned G1 motion-tracking task for a front aerial, front handspring, consecutive backflips, and upright recovery. The final policy, configuration, demonstration video, license, notice, and integrity manifest are preserved under `RadeonG1Lab_Submission_20260806/`.

The reference NPZ is not redistributed because its source motion is associated with OmniXtreme and the package author did not establish redistribution permission. Its required SHA256 is recorded, so an authorized local copy can be verified before re-evaluation. This limitation prevents us from claiming that the public package is independently runnable without the separately authorized asset.

## 4. Method

### 4.1 State and action spaces

The actor receives G1 proprioception together with the current waypoint vector expressed in the robot-local frame. The critic receives the configured privileged observation group. The policy outputs position targets for 29 actuated joints. The preserved acrobatic checkpoint independently confirms a 160-dimensional actor input, 286-dimensional critic input, and 29-dimensional action output.

Before final submission, the exact actor and critic dimensions in this section will be generated from the composed run configuration rather than copied from an earlier draft.

### 4.2 Heading and speed controller

For the active waypoint, the environment computes:

```text
target_heading = atan2(target_y - robot_y, target_x - robot_x)
heading_error  = wrap_to_pi(target_heading - robot_yaw)
yaw_rate       = clip(k_heading * heading_error, -yaw_rate_max, yaw_rate_max)
forward_speed  = nominal_speed * alignment_scale * distance_scale
```

The alignment term produces a stop-turn-go behavior near large heading errors, while the distance term slows the robot near a waypoint. A waypoint advances when the robot either enters a configured radius or crosses the waypoint plane within a bounded cross-track distance. This avoids a failure mode in which the robot overshoots a waypoint and circles around it indefinitely.

### 4.3 Reward design

The task extends the underlying locomotion rewards with three path-specific terms:

- `path_progress`: signed progress along the ordered path arc;
- `heading_progress`: reduction in absolute heading error;
- `waypoint_reached`: a one-shot bonus for reaching a new waypoint.

Locomotion terms additionally penalize unstable posture, vertical velocity, orientation error, and abrupt actions. All weights are configuration-owned and archived with each run.

### 4.4 Algorithm and backend protocol

FlashSAC is the formal path-follow algorithm. Its replay-based learner is trained independently with the MuJoCo and MotrixSim task owners; backend comparison therefore does not depend on an additional algorithm baseline. Innovation experiments keep FlashSAC fixed and ablate the task-specific path-progress and heading-progress rewards under an identical training budget. Results are labeled as capability-validated only when a fixed evaluation is present, and backend performance claims require complete AMD telemetry from both formal runs.

## 5. Evaluation Protocol

We freeze the evaluation seed list before reading final results. Each checkpoint is evaluated for `{{EVALUATION_EPISODES}}` episodes under the same path, termination conditions, and metric implementation.

### 5.1 Capability metrics

| Metric | Definition |
|---|---|
| Path success rate | Fraction of episodes that reach the final waypoint before falling or timing out |
| Normalized path completion | Highest ordered path progress divided by total path length |
| Mean cross-track error | Mean distance from the robot base to the active path segment |
| Fall rate | Fraction of episodes terminated by the configured fall condition |
| Time to complete | Wall-clock simulated task time for successful episodes |
| Waypoint reach time | First-passage time for each ordered waypoint |

We report aggregate results and at least one representative failure. A video alone is not used as evidence of stability.

### 5.2 Robustness suite

The robustness suite evaluates at least two of the following families:

- payload or body-mass variation;
- ground-friction variation;
- timed external pushes with fixed magnitude and direction;
- action latency;
- joint or IMU observation noise.

Each family is evaluated at multiple difficulty levels. We report success, completion, tracking error, recovery time, and failures rather than only the strongest successful example.

## 6. AMD Radeon and ROCm Use

### 6.1 Validating the execution path

Every formal run archives:

- UniLab commit and dirty/clean worktree state;
- composed Hydra configuration and exact command;
- `torch.__version__`, `torch.version.hip`, and detected Radeon device;
- ROCm version and GPU architecture;
- process exit status and complete stdout;
- checkpoint SHA256.

This evidence distinguishes a code delta, an AMD training execution, and a capability-validated checkpoint. Exact PyTorch/ROCm versions, GPU-utilization series, peak VRAM, and wall time are collected separately for the formal FlashSAC MuJoCo and MotrixSim runs.

### 6.2 Performance protocol

After warm-up, we record the complete training interval, including collection, synchronization, and learner updates. AMD SMI telemetry is sampled throughout the run to obtain GPU utilization and VRAM usage. A short representative interval is captured with `rocprofv3` for HIP API, kernel-dispatch, and memory-operation analysis. Profiling overhead runs are not mixed into the primary wall-clock benchmark.

Evidence collection commands and the handoff checklist are maintained in `docs/amd_hackathon_amd_evidence_runbook.md`. Until those artifacts are returned from the Radeon machine, unavailable fields remain explicitly marked `pending` rather than inferred from total GPU memory, reward, or video playback.

| Run | Algorithm | Backend | Envs | Steps | Wall time | End-to-end env-steps/s | Mean GPU util. | Peak VRAM | Task success |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| R0 | FlashSAC | MuJoCo | `{{R0_ENVS}}` | `{{R0_STEPS}}` | `{{R0_TIME}}` | `{{R0_SPS}}` | `{{R0_GPU_UTIL}}` | `{{R0_VRAM}}` | `{{R0_SUCCESS}}` |
| R1 | FlashSAC | MotrixSim | `{{R1_ENVS}}` | `{{R1_STEPS}}` | `{{R1_TIME}}` | `{{R1_SPS}}` | `{{R1_GPU_UTIL}}` | `{{R1_VRAM}}` | `{{R1_SUCCESS}}` |

Rows without complete artifacts will be removed rather than filled with estimates.

## 7. Results

### 7.1 Path-following capability

| Method | Training seeds | Evaluation episodes | Success | Completion | Cross-track error | Fall rate | Completion time |
|---|---:|---:|---:|---:|---:|---:|---:|
| FlashSAC + MuJoCo | `{{...}}` | `{{...}}` | `{{...}}` | `{{...}}` | `{{...}}` | `{{...}}` | `{{...}}` |
| FlashSAC + MotrixSim | `{{...}}` | `{{...}}` | `{{...}}` | `{{...}}` | `{{...}}` | `{{...}}` | `{{...}}` |

**Evidence-backed interpretation:** {{WRITE_AFTER_RESULTS_ARE_FROZEN}}

### 7.2 Reward ablation

| Experiment | Path progress | Heading progress | Fixed training budget | Success | Completion | Failure concentration |
|---|---:|---:|---:|---:|---:|---|
| A0 full method | on | on | `{{...}}` | `{{...}}` | `{{...}}` | `{{...}}` |
| A1 no path progress | off | on | `{{...}}` | `{{...}}` | `{{...}}` | `{{...}}` |
| A2 no heading progress | on | off | `{{...}}` | `{{...}}` | `{{...}}` | `{{...}}` |

This comparison isolates the two original path-specific shaping mechanisms. If only short fixed-budget experiments are available, we report them as early-learning ablations and do not claim final-convergence superiority.

### 7.3 Robustness

| Condition | Level | Episodes | Success | Completion | Fall rate | Recovery time |
|---|---:|---:|---:|---:|---:|---:|
| Nominal | 0 | `{{...}}` | `{{...}}` | `{{...}}` | `{{...}}` | N/A |
| `{{ROBUSTNESS_1}}` | `{{...}}` | `{{...}}` | `{{...}}` | `{{...}}` | `{{...}}` | `{{...}}` |
| `{{ROBUSTNESS_2}}` | `{{...}}` | `{{...}}` | `{{...}}` | `{{...}}` | `{{...}}` | `{{...}}` |

## 8. Innovation and Technical Contributions

The project contributes the following task-level and infrastructure-level ideas:

1. **Hierarchical path following for a humanoid.** A deterministic heading/speed layer converts ordered waypoints into commands, while RL handles dynamic locomotion.
2. **Ordered path progress instead of endpoint-only reward.** Signed arc-length progress penalizes backward motion and preserves the order of the letter strokes.
3. **Overshoot-tolerant waypoint transitions.** Radius and waypoint-plane tests prevent indefinite circling after a small overshoot.
4. **Contract-owned cross-backend task definitions.** MuJoCo and Motrix variants live in backend owner configurations rather than training-script conditionals.
5. **Evidence-aware experimentation.** Tests cover waypoint transitions, one-shot terminal rewards, signed progress, heading progress, success truncation, and configuration composition.

The final report will link the exact upstream pull requests or issues for these contributions. An unmerged change will be described as submitted, not as accepted upstream.

## 9. Real-World Application Value

The “AMD YES!” route is a visually interpretable benchmark for capabilities needed in waypoint inspection and service navigation: long-horizon execution, turning in confined space, stopping, and recovery. Domain and disturbance tests approximate several sim-to-real gaps, including uncertain friction, payload, sensing, latency, and external contact.

The system's practical value is its modularity: a user can retain the same training and reporting pipeline while replacing the waypoint route, robot task, algorithm, or supported backend through owner configuration. Physical deployment would additionally require actuator identification, safety supervision, state-estimation validation, real-time control integration, and hardware experiments. These steps remain future work unless the final team evidence demonstrates them.

## 10. Team Task Portfolio

| Contributor | Task | Algorithm/backend | Capability result | AMD evidence | Artifact |
|---|---|---|---|---|---|
| `{{PATH_FOLLOW_OWNER}}` | AMD YES path following | FlashSAC + MuJoCo/MotrixSim | `{{...}}` | `{{...}}` | `{{...}}` |
| `{{FLIP_COMBO_OWNER}}` | Front aerial + front handspring + consecutive backflips + recovery | PPO + MuJoCo | deterministic 726/726 frames; nominal 16/16 | AMD Radeon, ROCm 7.2; performance telemetry pending consolidation | `RadeonG1Lab_Submission_20260806/` |

Tasks without quantitative artifacts may appear in the demonstration gallery but not in the main result table.

### 10.1 Preserved acrobatic result

| Evidence item | Value |
|---|---|
| Registry task | `G1FlipTracking` |
| Final checkpoint | `checkpoints/final_ppo_policy.pt` |
| Checkpoint SHA256 | `61dd596aea6632a5218f39f42d5be10a4706eb58ceac722f69895f82b4cd379b` |
| Checkpoint internal iteration | 17,298 |
| Deterministic rollout | 726/726 control states, 14.52 s |
| Encoded demonstration video | H.264, 1280×720, 50 FPS, 725 frames, 14.50 s |
| Undesired pelvis/torso/head contact | 0 steps |
| Final double-foot contact | 100% |
| Minimum final upright score | 0.9952 |
| Nominal evaluation | 16/16 completions |
| Random initialization | 32/64 completions |
| Periodic push, 1 N / 5 N / 10 N | 43/64, 38/64, 35/64 completions |

These values are preserved from the teammate's submitted technical report. The package manifest has been rechecked locally, but the capability metrics have not been rerun on this workstation because the authorized reference motion is absent. Until raw evaluation JSON is added, we label them as artifact-reported results rather than newly reproduced measurements.

The matching UniLab owner profile is `conf/ppo/task/g1_flip_combo/mujoco.yaml`. It captures the final 512-environment continuation stage; it does not represent the entire staged curriculum or a from-scratch 1,800-iteration run.

## 11. Reproducibility and Deliverables

The submission provides:

- a dedicated public source repository and license;
- pinned environment and dependency instructions;
- exact training and evaluation commands;
- task owner configurations;
- unit and configuration-composition tests;
- selected checkpoints with SHA256 checksums;
- raw evaluation and Radeon telemetry summaries;
- a 3–5 minute end-to-end demonstration video;
- this technical report and a reproduction log.

Primary commands follow the unified CLI:

```bash
uv run train --algo flashsac --task g1_path_follow --sim mujoco
uv run eval --algo flashsac --task g1_path_follow --sim mujoco --load-run <run>
```

The preserved acrobatic package has a project-native wrapper that always uses the UniLab `uv` environment and verifies the restricted reference-motion checksum:

```bash
export REFERENCE_MOTION=/absolute/path/to/authorized_reference.npz
bash scripts/amd_hackathon/flip_combo.sh verify
bash scripts/amd_hackathon/flip_combo.sh evaluate
bash scripts/amd_hackathon/flip_combo.sh render
```

Motrix commands are included only if the final Motrix smoke, train, save/load, and evaluation gates pass.

## 12. Limitations

- The primary environment is simulation; physical G1 deployment is not currently claimed.
- The path task uses a deterministic waypoint controller and does not solve perception-based global planning.
- A single successful training seed is not sufficient evidence of general robustness or backend superiority.
- MuJoCo and Motrix can differ in dynamics and tuned reward configuration.
- Cross-backend zero-shot policy transfer is not claimed unless the Sim2Sim contract is aligned and the transferred checkpoint passes fixed evaluation.
- GPU utilization can be limited by CPU physics collection and synchronization; peak physics throughput is not equivalent to end-to-end training throughput.
- The acrobatic reference NPZ is intentionally absent; checkpoint evaluation and new video rendering require an authorized local copy with the documented SHA256.
- The acrobatic checkpoint was produced from a dirty source checkout and a staged/continued training process. The preserved patch and run configuration document that state, but a clean from-scratch reproduction has not yet been demonstrated.

## 13. Team Members and Contributions

| Member | Contribution |
|---|---|
| `{{NAME_1}}` | AMD YES task design, environment implementation, FlashSAC dual-backend experiments, evaluation, and report section |
| `{{NAME_2}}` | `{{CONTRIBUTION}}` |
| `{{NAME_3}}` | `{{CONTRIBUTION}}` |

## 14. Conclusion

RadeonG1 Lab demonstrates how a contract-driven RL infrastructure can turn low-level G1 locomotion into long-horizon path execution while keeping algorithms, task definitions, and physics backends modular. The final evidence package will quantify capability, robustness, and AMD Radeon/ROCm training behavior without conflating CPU physics throughput with GPU learning performance. By releasing configurations, tests, evaluation protocols, checkpoints, telemetry summaries, and known limitations, the project is designed to be reproduced and extended beyond the competition.
