# Iterative DML for Structural Parameters in Stochastic Dynamical Systems

[Paper (PDF)](paper/iterative-dml.pdf) · [LaTeX](main.tex) · [Bibliography](main.bib) · [Experiment protocols](results/protocols.md) · [Data and provenance](results/README.md)

Iterative DML estimates a structural drift parameter from a single discretely observed trajectory. Each Gauss–Newton step refits the nuisance regressions at the current parameter. The paper studies convergence of the empirical score, the limiting distribution of the estimator and the effect of splitting a trajectory in time.

## Reproduce the paper on CPU

Run from the repository root using Python 3.12 in a fresh environment. The repository includes the archived estimates and all figures. Regenerating the exhibits requires neither a GPU nor a building simulator.

```sh
python -m pip install -r envs/paper.txt
python tools/reproduce.py
python check-risk.py
python tools/check_paper.py
```

The first script verifies the archive and training source hashes, audits 230 SDE tasks and 25 building fits, and rebuilds the figures and tables in [paper/generated](paper/generated/). It writes path-level diagnostics to `build/report/audit/`. Keep Python assertions enabled. The second script checks the analytical example by numerical integration. The last checks references, assets and links.

### Compile the manuscript

With Tectonic on the path, run the following commands. The first build may download TeX packages. All input files, including `main.bib`, are tracked.

```sh
python -c "from pathlib import Path; Path('build').mkdir(exist_ok=True)"
tectonic --outdir build --keep-logs main.tex
```

The output is `build/main.pdf`. With TeX Live, use `latexmk -pdf -outdir=build main.tex` instead. For a quick read, open the [compiled paper](paper/iterative-dml.pdf).

## Results at a glance

| Study | Main observation | Evidence |
|---|---|---|
| Initialization | After five updates, the median spread across eight starts is 0.00000803 with the nuisance derivative and 0.101 without it. | [Figure 1](paper/generated/diagnostics.pdf) |
| Time partitions | At equal training size, relative RMSE is 23.07% for cross-fitting across consecutive halves and 7.24% for same-half fitting. | [Fold assignment](paper/generated/folds.pdf) · [Figure 3](paper/generated/blocks.pdf) |
| Parameter recovery | Without extra regularization, relative RMSE is 2.27%, 2.00% and 2.31% in Tanh-20, Tanh-3 and Arrhenius. Joint training can give lower errors after tuning. | [Table 2](paper/generated/accuracy.tex) · [Tuning grid](paper/generated/budget.pdf) |
| Interval coverage | The approximate 95% intervals cover 88%, 92% and 80% of the same fits. The variance estimate is evaluated empirically. | [Diagnostics](paper/generated/intervals.tex) |
| Heating interventions | The three-point MLP yields 29.48 mK mean cumulative RMSE across five configurations. Spline profiling gives 80.18 mK and is closer to the calibration coefficients. | [Table 3](paper/generated/hvac.tex) · [Figure 4](paper/generated/building.pdf) |

The archive retains all evaluated settings. The heating comparison reports one architecture and history choice. The five configurations share evaluation data. The original building trajectories and FMU files are external, so the CPU audit verifies stored errors and coefficient estimates without rerunning the simulator.

## Source map

| Directory | Contents |
|---|---|
| [paper](paper/) | Compiled manuscript, experiment section and generated exhibits |
| [tools](tools/) | Numerical audit, exhibit generation and consistency checks |
| [experiments](experiments/) | Original simulation, estimation and building code |
| [followup](followup/) | Independent evaluation trajectories and training drivers |
| [results](results/) | Archived estimates, study protocols and evaluation inputs |
| [envs](envs/) | Dependencies for reproduction and optional training |

[main.tex](main.tex) includes the theoretical development and imports [the full-sample argument](reuse-proof.tex), [the time-splitting example](risk-main.tex) and [its proof](risk-proof.tex). For new training runs, see [SDE training](followup/README.md) and [joint execution with building data](followup/COMBINED.md).
