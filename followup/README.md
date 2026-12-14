# SDE confirmation runs

Use a Linux shell from the repository root with Python 3.11 or 3.12. Install [training requirements](../requirements.txt) and use a CUDA-enabled PyTorch build for the full experiment. The SDE runner needs no building workspace.

```sh
python -m pip install -r requirements.txt
OUT=runs/confirmation bash run_followup.sh --plan
OUT=runs/smoke DEVICE=cpu GPU_WORKERS=2 bash run_followup.sh --smoke
OUT=runs/confirmation DEVICE=cuda GPU_WORKERS=4 bash run_followup.sh
```

Keep the smoke run separate. It uses one replicate per scenario and a reduced fitting budget. Restart with the same command to reuse completed paths. A directory lock prevents concurrent writers. Changes to the code or environment fingerprint require a fresh output directory.

| Model | Archive key | Observations | Seeds | Prespecified extra penalty |
|---|---|---:|---|---|
| Tanh-20 | `hybrid` | 2,000 | 742000–742049 | 0.001 on both nuisance networks |
| Tanh-3 | `excitation` | 5,000 | 742100–742149 | None |
| Arrhenius | `scalarB` | 10,000 | 742200–742249 | None |

Each path is shared across estimators. Both iterative DML variants use ten updates and terminal diagnostics. The Joint NN grid crosses two starts, two learning rates and four checkpoints. Grid minima select a single setting per design. The oracle uses the known nuisance and is excluded from feasible rankings. See [protocols](../results/protocols.md) for the model equations and optimization settings.

The runner also reconstructs 80 archived paths from [earlier estimates](../results/formal/raw.jsonl.xz) for an exploratory penalty screen. Those paths are separate from the 150 new trajectories. `plan.json` lists tasks and fingerprints, `raw/` stores individual fits, `paired.csv` records pathwise comparisons, `summary.csv` contains metrics and `decision.csv` records the prespecified screening decision. The strict screening label checks all feasible baselines and paired intervals. See [run.py](run.py) for its exact rule.
