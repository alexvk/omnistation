# gpu-testctl

`gpu-testctl` is a dependency-free Python CLI for managing GPU test sessions with:

- `nvidia-smi` telemetry collection
- live terminal dashboard
- CSV and JSONL telemetry logs
- threshold-based failure detection
- per-GPU or single-process workload orchestration
- report summaries after a test run

It does not bundle a synthetic CUDA stress test. Instead, it manages whichever workload you trust for your environment: `gpu-burn`, DCGM diagnostics, CUDA samples, a PyTorch validation script, or an internal test binary.

## Commands

List GPUs:

```powershell
python .\gpu_testctl.py list
```

Open a live telemetry dashboard:

```powershell
python .\gpu_testctl.py monitor --gpus all --interval 2
```

Run a 10-minute telemetry soak without launching a workload:

```powershell
python .\gpu_testctl.py run --duration 600 --gpus all
```

Run one workload per selected GPU. The utility sets `CUDA_VISIBLE_DEVICES` for each launched process:

```powershell
python .\gpu_testctl.py run `
  --duration 600 `
  --gpus all `
  --test-command "gpu-burn 600" `
  --min-util-pct 80 `
  --max-temp-c 85
```

Run one command that manages all selected GPUs itself:

```powershell
python .\gpu_testctl.py run `
  --workload-mode single `
  --gpus 0-3 `
  --duration 1800 `
  --test-command "dcgmi diag -r 3 -i {gpus}"
```

Summarize a completed session:

```powershell
python .\gpu_testctl.py report .\gpu-test-reports\session-YYYYmmdd-HHMMSS\telemetry.csv
```

## Workload Template Variables

In `--workload-mode per-gpu`:

- `{gpu}`: GPU index from `nvidia-smi`
- `{uuid}`: GPU UUID
- `CUDA_VISIBLE_DEVICES`: set to the selected GPU index
- `GPU_TESTCTL_GPU`: selected GPU index
- `GPU_TESTCTL_UUID`: selected GPU UUID

In `--workload-mode single`:

- `{gpus}`: comma-separated selected GPU indexes
- `{gpu_count}`: number of selected GPUs
- `GPU_TESTCTL_GPUS`: comma-separated selected GPU indexes
- `GPU_TESTCTL_GPU_COUNT`: number of selected GPUs

## Report Files

Each `run` creates:

- `telemetry.csv`
- `telemetry.jsonl`
- `summary.json`
- `workload-*.stdout.log` and `workload-*.stderr.log` when output capture is enabled

The process exits non-zero if thresholds fail, a workload exits non-zero, or the session is stopped by the user.

