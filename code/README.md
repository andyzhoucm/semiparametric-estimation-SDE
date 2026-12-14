# Reproducing the numerical results

Run the commands below from this directory in a fresh Python 3.12 environment. The archived estimates support CPU reproduction of the paper figures and tables. No simulator or GPU is needed for this step.

```sh
python -m pip install -r envs/paper.txt
python tools/reproduce.py
python check-risk.py
python tools/check_paper.py
```

| Command | Checks and outputs |
|---|---|
| `tools/reproduce.py` | Verifies training source hashes and archived estimates for 230 SDE and 25 building tasks. Compares Tables 1–3 against [main.tex](../paper/main.tex). Writes plots and CSV files to `build/exhibits/` and path-level diagnostics to `build/report/audit/`. |
| `check-risk.py` | Checks the matrix identity and numerical integrals in the time-splitting example. |
| `tools/check_paper.py` | Checks figure paths, labels, bibliographic keys and local documentation links. |

Keep Python assertions enabled. The scripts leave the manuscript and the archived estimates unchanged.

## Data and training

- [Results](results/README.md) maps the exhibits to the archived data. [Protocols](results/protocols.md) describes sampling, optimization and evaluation.
- [SDE training](followup/README.md) covers the new evaluation paths and the earlier penalty screen.
- [Combined training](followup/COMBINED.md) requires the original building workspace. Raw simulator trajectories, fitted neural weights and FMU files are external. The distributed archive contains the coefficients and prediction errors.
- [Original simulations](experiments/) contains the model implementations and baseline estimators. [Environment files](envs/) separate the CPU analysis from training and simulation dependencies.

The three simulation designs use archive keys `hybrid`, `excitation` and `scalarB` for Tanh-20, Tanh-3 and Arrhenius. The building comparison uses `mlp3_fixed`. The archive also retains the other training configurations.
