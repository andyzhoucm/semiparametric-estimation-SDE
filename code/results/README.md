# Evidence and provenance

The follow-up archive was produced with the code at commit `42b6383b4a7b803d62d5f1f96ffd3daa4bb8cb86`. The archived file names and raw method identifiers are kept to preserve the experimental record.

| Exhibit | Source | Unit |
|---|---|---|
| Parameter accuracy, Joint NN grid and paired differences | [Confirmation ZIP](confirmation/dml_report.zip), `sde/raw` | 50 independent paths per design, same paths across methods |
| Sensitivity to starts | [Median ranges](analysis/median_range.csv), [errors](formal/ablation.csv) | 30 paths per sample size, eight starts on each |
| Interval and quantile diagnostics | `sde/raw` in the confirmation ZIP | Terminal estimate and path-specific SE |
| Time-block comparisons | [Raw estimates](formal/raw.jsonl.xz), blocks group | 50 paths, paired bootstrap with seed 97 for adjacent block lengths and matched within-fold reuse |
| Earlier scalar designs | [Scalar summary](formal/scalar.csv), [paired comparisons](analysis/paired_rmse.csv) | 100 paths per row |
| Building study | `hvac/raw`, `hvac/comparison.csv` and [reference vectors](../followup/historical_hvac.csv) | Five configurations, common evaluation sets |
| Separate finite-sample example | [Numerical integration](../check-risk.py) | Deterministic phase integrals |

## What is included

- [Original results](formal/) contain a [manifest](formal/manifest.json) and [compressed raw estimates](formal/raw.jsonl.xz) for 3,630 tasks. The old task count includes ablations and shared paths. Python can stream individual records with `lzma.open("results/formal/raw.jsonl.xz", "rt")`.
- [Pilot archives](pilots/) include overlapping exploratory data. Their estimates are excluded from the three new-path comparisons.
- [Confirmation ZIP](confirmation/dml_report.zip) contains 230 SDE tasks (150 new paths and 80 reused paths for screening), 25 HVAC fits, evaluation records and a SHA-256 manifest. All failed or boundary outcomes are retained. See [training design](../followup/README.md) and [building comparison plan](../followup/COMBINED.md).
- The HVAC archive contains estimates and prediction metrics. It omits simulator trajectories, trained weights and external FMU files. The CPU audit checks the reference vectors, step choices and summaries. Recomputing predictions from raw temperatures requires the original external workspace.

## Method names and units

`full` is iterative DML without an extra loss penalty. `l2` is iterative DML with 0.001 on both weight penalties. `asym` denotes a screening variant only. `stop` omits the conditional derivative. The archived Joint NN key records initialization, parameter learning rate and epoch. A grid minimum fixes a setting across a design. Bootstrap differences are iterative DML minus comparator, in percentage points.

The paper uses `mlp3_fixed` for the reported iterative DML row. For the building study `fixed` uses the input to the score at step ten. `minscore` uses the input at the smallest recorded score. `historical_dml` evaluates archived coefficients without refitting. The original file records errors in K. The paper uses mK. The seven-dimensional reference is a calibration estimate.

## Audit output

Run `python tools/reproduce.py` from the code directory. Under `build/report/audit/`, `sde.csv` records method-level statistics, `pairs.csv` contains paired bootstrap differences, `split.csv` holds selection checks, and `inference.csv` reports componentwise diagnostics. `paths.csv` and `hvac_path.csv` retain step-level information. The held-out check splits Monte Carlo paths by seed parity and does not split observations within paths.

## Time partitions

The number of folds stays at two. Consecutive blocks of 5000, 500, 100, 50, 10 or 1 intervals alternate between folds. Each regression uses 5000 training rows. Table 1 compares two-fold CF, same-fold fits and training on an independent path. The audit also compares each cross-fitted RMSE with the preceding, coarser partition. See `block_changes.csv` and `block_reuse.csv` in the audit directory for these differences and the corresponding cross-fitting minus within-fold reuse comparisons. The archived paired file instead uses full-path reuse as its reference.
