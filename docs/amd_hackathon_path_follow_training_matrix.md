# G1 Path-Follow FlashSAC Training Matrix

The formal path-follow scope contains one algorithm and two physics backends:

| Algorithm | MuJoCo | MotrixSim |
|---|---|---|
| FlashSAC | primary baseline and capability run | dual-backend training target |

The competition report does not require an additional algorithm comparison.
Innovation experiments use fixed-budget FlashSAC reward ablations instead.
The teammate's front-aerial/front-handspring/consecutive-backflip motion-
tracking package is integrated as a separate PPO + MuJoCo capability result;
it is not an algorithm-comparison row for path following.

## Validated code paths

| Combination | Config compose | Backend init | Reset/rollout | Learner update | Checkpoint |
|---|---:|---:|---:|---:|---:|
| FlashSAC + MuJoCo | yes | existing baseline | existing baseline | existing baseline | existing runs available |
| FlashSAC + MotrixSim | yes | yes | yes | yes | smoke checkpoint produced |

Smoke checks prove that the code path constructs and updates. Only a formal AMD
run plus fixed evaluation can establish final capability and performance.

## Formal AMD commands

Run one formal job at a time so AMD SMI telemetry can be attributed to a single
backend.

```bash
uv run train --algo flashsac --task g1_path_follow --sim mujoco \
  training.no_play=true

uv run train --algo flashsac --task g1_path_follow --sim motrix \
  training.no_play=true
```

Do not carry smoke-test overrides into a formal run.

## Video deliverables

Each selected checkpoint produces two videos:

| Video | Camera | Evidence purpose |
|---|---|---|
| `play_topdown.mp4` | `training.play_camera_mode=topdown` | gold AMD YES waypoint line plus orange accumulated robot trail |
| `play_gait.mp4` | tracked normal/three-quarter view | foot placement, posture, turns, and stability |

Use one environment and explicit record mode:

```bash
uv run eval --algo flashsac --task g1_path_follow --sim mujoco \
  --load-run <run-directory-name> \
  --render-mode record \
  training.play_env_num=1 \
  training.play_steps=12000 \
  training.play_frame_stride=2
```

The formal overlay recorder is MuJoCo. A Motrix-trained run uses the same
command with its Motrix run-directory name and is accepted only if the strict
Sim2Sim contract check passes. Motrix's native recorder does not currently draw
the waypoint/trail overlay.

The output name is always `play_video.mp4`; rename it after each camera pass.
Exact topdown, normal-view, rename, and video-inspection commands are documented
in `docs/amd_hackathon_g1_path_follow.md`.

## FlashSAC ablation matrix

Use the same backend, seed policy, environment count, and fixed training budget.

| Experiment | Path progress | Heading progress | Interpretation |
|---|---:|---:|---|
| A0 full method | on | on | primary baseline |
| A1 no path progress | off | on | contribution of ordered arc progress |
| A2 no heading progress | on | off | contribution of turn shaping |

If only short runs are affordable, label them as early-learning ablations.

## Acceptance gate

Before a row enters the final report, verify:

1. the process exits with code zero;
2. reward, loss, and gradients remain finite;
3. the configured training budget is reached;
4. checkpoint, TensorBoard, `run_config.json`, and `run_summary.json` exist;
5. the checkpoint loads with `uv run eval`;
6. fixed evaluation reports success/completion independently of video;
7. ROCm identity, AMD SMI time series, peak VRAM, and wall time are archived;
8. both topdown and gait-view videos are saved without overwriting each other.

Use `docs/amd_hackathon_amd_evidence_runbook.md` for hardware evidence and
`docs/amd_hackathon_g1_path_follow.md` for the complete operator workflow.
