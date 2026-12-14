# SDE and building training

For reproducing figures from the distributed estimates, use the [CPU instructions](../README.md). This optional Linux workflow retrains models and requires a prepared building workspace, which the distribution omits.

Use the [SDE environment](README.md) with CUDA. The read-only `HVAC_BASE` must contain the five configurations, calibration references, training observations, interval data and validation pairs from the original simulator run. The runner checks the time grid, history anchors and baseline metrics. It reads prepared data directly without starting an FMU.

```sh
export HVAC_BASE=/path/to/prepared/hvac
export SDE_OUT="$PWD/runs/sde"
export HISTORY_OUT="$PWD/runs/history"
export REPORT_OUT="$PWD/runs/report"
bash run_combined.sh --plan
GPU_WORKERS=4 HVAC_WORKERS=2 bash run_combined.sh
```

Use four disjoint directories. If interrupted, repeat the command with the same paths and environment. The SDE runner checkpoints each path and building training checkpoints each iteration. Reduce the worker counts on devices with less memory. The combined run produces `sde.log`, `hvac.log` and `dml_report.zip` in `REPORT_OUT`.

## Evaluation

The complete archive contains 230 SDE tasks and 25 building fits. The paper uses the fixed ten-step three-observation MLP. The full training grid remains in [history.py](history.py). The score-minimizing alternative uses the same training history. Never choose the stopping rule separately for each configuration.

Inside the archive, `hvac/comparison.csv` gives individual results, `summary.csv` gives means and medians, `iterations.csv` records updates and `contrasts.csv` reports left-minus-right differences. The five configurations share weather and evaluation data. See [reference vectors](historical_hvac.csv) and the [result map](../results/README.md).
