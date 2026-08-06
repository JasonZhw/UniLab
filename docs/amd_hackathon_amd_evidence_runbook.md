# AMD Radeon / ROCm Evidence Collection Runbook

Use this runbook on the AMD Radeon training machine. It collects the evidence required for the Track 3 report without changing the task, algorithm, or backend implementation.

The commands assume the repository root is the current directory. Always use the same branch, commit, config, seed, and training budget that will be reported.

## 1. Evidence still missing

The formal report uses two independently trained path-follow runs:

| Run | Algorithm/backend | Status |
|---|---|---|
| R0 | FlashSAC + MuJoCo | freeze the selected formal AMD run and evaluation |
| R1 | FlashSAC + MotrixSim | run formally on AMD and archive the same evidence fields |

For each row, the following fields remain blank until returned by the formal AMD run:

| Required field | Value to fill |
|---|---|
| AMD SMI version | `PENDING_AMD_RUN` |
| ROCm version | `PENDING_AMD_RUN` |
| PyTorch version | `PENDING_AMD_RUN` |
| `torch.version.hip` | `PENDING_AMD_RUN` |
| GPU architecture | `PENDING_AMD_RUN` |
| Mean GFX utilization | `PENDING_AMD_RUN` |
| P95 GFX utilization | `PENDING_AMD_RUN` |
| Peak VRAM used | `PENDING_AMD_RUN` |
| Mean/peak power | `PENDING_AMD_RUN` |
| Fixed-evaluation path success | `PENDING_EVALUATION` |
| Normalized path completion | `PENDING_EVALUATION` |
| Fall rate | `PENDING_EVALUATION` |

Do not estimate missing fields from a video, total GPU memory, or another algorithm's run. Repeat this runbook once for MuJoCo and once for MotrixSim.

## 2. Create the evidence directory

Choose a stable run ID. Do not reuse an existing directory.

```bash
export AMD_EVIDENCE_RUN_ID=flashsac_path_follow_mujoco_seed1_amd
mkdir -p "evidence/${AMD_EVIDENCE_RUN_ID}/environment"
mkdir -p "evidence/${AMD_EVIDENCE_RUN_ID}/telemetry"
mkdir -p "evidence/${AMD_EVIDENCE_RUN_ID}/training"
mkdir -p "evidence/${AMD_EVIDENCE_RUN_ID}/profiler"
mkdir -p "evidence/${AMD_EVIDENCE_RUN_ID}/evaluation"
```

Keep this terminal in the repository root for the rest of the run.

## 3. Capture source and environment identity

```bash
git rev-parse HEAD > "evidence/${AMD_EVIDENCE_RUN_ID}/environment/git_commit.txt"
git status --short --branch > "evidence/${AMD_EVIDENCE_RUN_ID}/environment/git_status.txt"
git log -1 --format=fuller > "evidence/${AMD_EVIDENCE_RUN_ID}/environment/git_log.txt"
uname -a > "evidence/${AMD_EVIDENCE_RUN_ID}/environment/uname.txt"
lscpu > "evidence/${AMD_EVIDENCE_RUN_ID}/environment/lscpu.txt"
```

Capture AMD SMI and ROCm information. Start by saving the available CLI syntax because AMD SMI versions can differ.

```bash
amd-smi version > "evidence/${AMD_EVIDENCE_RUN_ID}/environment/amd_smi_version.txt"
amd-smi list --json --file "evidence/${AMD_EVIDENCE_RUN_ID}/environment/amd_smi_list.json"
amd-smi static --gpu all --json --file "evidence/${AMD_EVIDENCE_RUN_ID}/environment/amd_smi_static.json"
amd-smi metric --gpu all --json --file "evidence/${AMD_EVIDENCE_RUN_ID}/environment/amd_smi_metric_before.json"
amd-smi monitor --help > "evidence/${AMD_EVIDENCE_RUN_ID}/environment/amd_smi_monitor_help.txt"
rocprofv3 --version > "evidence/${AMD_EVIDENCE_RUN_ID}/environment/rocprofv3_version.txt"
```

If `amd-smi static --gpu all` is not accepted by the installed version, run `amd-smi static --help` and either omit `--gpu all` or select the actual GPU ID shown by `amd-smi list`.

Capture the Python/PyTorch execution path with `uv run`:

```bash
uv run python -c 'import json, platform, torch; print(json.dumps({"python": platform.python_version(), "torch": torch.__version__, "torch_hip": torch.version.hip, "cuda_api_available": torch.cuda.is_available(), "device_count": torch.cuda.device_count(), "devices": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]}, indent=2))' > "evidence/${AMD_EVIDENCE_RUN_ID}/environment/pytorch_rocm.json"
```

On PyTorch ROCm, APIs such as `torch.cuda.is_available()` and a config value named `cuda` can still be used for HIP devices. The decisive evidence is the Radeon device name together with a non-null `torch.version.hip`.

## 4. Record idle values

Before training, allow the machine to remain idle for approximately 30 seconds and record the baseline:

```bash
amd-smi monitor --gpu all --watch 1 --watch_time 30 --gfx --mem --vram-usage --power-usage --temperature --csv --file "evidence/${AMD_EVIDENCE_RUN_ID}/telemetry/idle_30s.csv"
```

This prevents idle VRAM and utilization from being confused with training demand.

## 5. Start continuous AMD SMI monitoring

Open a second terminal in the same repository and set the same run ID:

```bash
export AMD_EVIDENCE_RUN_ID=flashsac_path_follow_mujoco_seed1_amd
amd-smi monitor --gpu all --watch 1 --gfx --mem --vram-usage --power-usage --temperature --csv --file "evidence/${AMD_EVIDENCE_RUN_ID}/telemetry/training.csv"
```

Leave this running for the whole training interval. Stop it with `Ctrl-C` only after the training process exits.

If the installed AMD SMI rejects one sensor, remove only that sensor after checking `amd-smi monitor --help`. The minimum required fields are:

- timestamp/sample order;
- GFX utilization;
- memory utilization;
- VRAM used and total;
- power, when supported.

Do not use screenshots as the only telemetry evidence; retain the CSV.

## 6. Run the formal training command

Return to the first terminal. Save the exact command before executing it:

```bash
echo 'uv run train --algo flashsac --task g1_path_follow --sim mujoco algo.seed=1 training.no_play=true' > "evidence/${AMD_EVIDENCE_RUN_ID}/training/command.txt"
```

Run the command and preserve stdout plus `/usr/bin/time` resource output:

```bash
/usr/bin/time -v -o "evidence/${AMD_EVIDENCE_RUN_ID}/training/time_verbose.txt" uv run train --algo flashsac --task g1_path_follow --sim mujoco algo.seed=1 training.no_play=true 2>&1 | tee "evidence/${AMD_EVIDENCE_RUN_ID}/training/stdout.log"
```

For the MotrixSim run, create a different evidence ID and replace only `--sim mujoco` with `--sim motrix`. Do not change `num_envs`, iterations, seed, task rewards, or backend during a formal run.

After training finishes, save the exit status in the same terminal before running another command:

```bash
echo "${PIPESTATUS[0]}" > "evidence/${AMD_EVIDENCE_RUN_ID}/training/exit_code.txt"
```

Then stop AMD SMI in the monitoring terminal.

## 7. Archive the generated run artifacts

Copy or link the generated run configuration, summary, TensorBoard event, and selected checkpoint into the evidence index. Record their original paths in `artifacts.txt` if copying large files is undesirable.

```bash
find logs/flash_sac/G1PathFollow -maxdepth 2 -type f -printf '%TY-%Tm-%TdT%TH:%TM:%TS %p\n' | sort > "evidence/${AMD_EVIDENCE_RUN_ID}/training/artifacts.txt"
```

Record post-run AMD metrics:

```bash
amd-smi metric --gpu all --json --file "evidence/${AMD_EVIDENCE_RUN_ID}/environment/amd_smi_metric_after.json"
```

## 8. Run a short profiler experiment separately

Do not profile the full formal run. Profiler overhead would invalidate the primary wall-clock comparison. Run a short, clearly labeled profiling job with the same task and algorithm:

```bash
source /opt/rocm/share/rocprofiler-sdk/setup-env.sh
rocprofv3 --runtime-trace --summary --output-format csv --output-directory "evidence/${AMD_EVIDENCE_RUN_ID}/profiler" -- uv run train --algo flashsac --task g1_path_follow --sim mujoco algo.seed=1 algo.max_iterations=100 algo.num_envs=256 algo.learning_starts=1 training.no_play=true
```

This trace should capture HIP API calls, kernel dispatches, memory copies, and allocations. It is evidence for bottleneck analysis, not the main training throughput number.

If `rocprofv3` is not installed, save that fact and do not block the primary run:

```bash
command -v rocprofv3 > "evidence/${AMD_EVIDENCE_RUN_ID}/environment/rocprofv3_path.txt"
```

## 9. Evaluate capability

Checkpoint playback proves that the actor can be loaded and rendered, but it does not by itself establish stable task completion. Run the repository's quantitative path evaluator once it is available and save machine-readable output under:

```text
evidence/<run_id>/evaluation/metrics.json
evidence/<run_id>/evaluation/episodes.csv
evidence/<run_id>/evaluation/command.txt
evidence/<run_id>/evaluation/play_topdown.mp4
evidence/<run_id>/evaluation/play_gait.mp4
```

Required evaluation fields:

```json
{
  "checkpoint": "PENDING",
  "checkpoint_sha256": "PENDING",
  "evaluation_seeds": [],
  "episodes": 100,
  "path_success_rate": null,
  "normalized_path_completion_mean": null,
  "normalized_path_completion_std": null,
  "mean_cross_track_error_m": null,
  "fall_rate": null,
  "successful_completion_time_mean_s": null
}
```

Do not derive `path_success_rate` from mean reward or mean episode length. It must come from the final-waypoint success flag.

## 10. Checksums and handoff

Create checksums after all files are final:

```bash
find "evidence/${AMD_EVIDENCE_RUN_ID}" -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > "evidence/${AMD_EVIDENCE_RUN_ID}/SHA256SUMS"
```

Return the whole `evidence/<run_id>/` directory. At minimum, the report writer needs:

- `environment/pytorch_rocm.json`;
- AMD SMI version/list/static JSON;
- `telemetry/idle_30s.csv` and `telemetry/training.csv`;
- exact command, exit code, stdout, config, and summary;
- checkpoint path and checksum;
- quantitative evaluation JSON/CSV;
- short profiler output, if available.

## 11. Report fields to fill from the evidence

| Report field | Source |
|---|---|
| ROCm/HIP version | `pytorch_rocm.json`, AMD SMI version output |
| GPU model | `amd_smi_static.json` and `pytorch_rocm.json` |
| Training wall time | run summary and `time_verbose.txt` |
| Environment steps | run summary |
| End-to-end throughput | environment steps / training wall time |
| Mean/P95 GPU utilization | `telemetry/training.csv`, excluding idle samples |
| Peak VRAM | maximum absolute VRAM-used sample in `telemetry/training.csv`; report idle VRAM and incremental VRAM separately if useful |
| Power | mean/peak supported power samples |
| Capability | fixed evaluator JSON, never the playback video alone |
| Kernel/memory behavior | short `rocprofv3` outputs |

Keep raw values and derived values separate. The final report should state the sampling interval and calculation method for utilization, VRAM, and power.
