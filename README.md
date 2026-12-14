# Iterative DML for Structural Parameters in Stochastic Dynamical Systems

[Read the paper](paper/iterative-dml.pdf) · [LaTeX](paper/main.tex) · [BibTeX](paper/main.bib) · [Reproduce the experiments](code/README.md)

Iterative DML estimates a structural parameter from one discretely observed trajectory. At each Gauss–Newton step, it refits the nuisance functions on the full trajectory. The paper studies convergence, inference and the effect of splitting a trajectory into time blocks.

## Paper

The [paper directory](paper/) contains a single LaTeX source, its bibliography, four figures and the compiled PDF. To build the manuscript with Tectonic, run

```sh
cd paper
tectonic main.tex
```

With TeX Live, use `latexmk -pdf main.tex` in the same directory.

## Experiments

The [code directory](code/) includes the estimators, simulations and archived results. To reproduce the tables and plots from the repository root with Python 3.12, run

```sh
cd code
python -m pip install -r envs/paper.txt
python tools/reproduce.py
```

The script checks all three numerical tables against the manuscript and writes figures and comparison data to `code/build/exhibits/`. See the [experiment guide](code/README.md) for training, validation and data requirements.
