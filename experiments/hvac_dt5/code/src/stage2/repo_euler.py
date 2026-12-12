import numpy as np, pandas as pd, json
from src.features.distributed_lag import LagFeatures
from src.stage2.dml import D


def transform(run):
    """Build strict left-endpoint Euler labels for both structural and gradient terms."""
    cfg = json.loads((run / "config.yaml").read_text())
    if cfg["step_s"] != 5 or cfg["fit_interval_s"] != 5:
        raise ValueError(
            "This experiment requires 5-second observations AND identification intervals"
        )
    for trace in cfg["trajectories"]:
        folder = run / "raw" / trace["id"]
        obs = pd.read_csv(folder / "observations.csv.gz", float_precision="round_trip")
        raw = pd.read_csv(folder / "intervals.csv.gz", float_precision="round_trip")
        lag = LagFeatures(
            obs.time_s.to_numpy(), obs.Q_W.to_numpy()[:-1], obs.Q_W.to_numpy()[1:]
        )
        t0, t1 = raw.start_s.to_numpy(), raw.end_s.to_numpy()
        ix0 = np.searchsorted(obs.time_s.to_numpy(), t0)
        ix1 = np.searchsorted(obs.time_s.to_numpy(), t1)
        if not np.array_equal(obs.time_s.to_numpy()[ix0], t0) or not np.array_equal(
            obs.time_s.to_numpy()[ix1], t1
        ):
            raise ValueError(
                f'Interval endpoints do not align with 5-second observations: {trace["id"]}'
            )
        x0 = np.column_stack([obs.Q_W.to_numpy()[ix0], lag.means(t0)])
        dt = t1 - t0
        if np.any(dt != cfg["fit_interval_s"]):
            raise ValueError("Unexpected response interval length")
        d_left = dt[:, None] * x0
        for j, name in enumerate(D):
            raw[name] = d_left[:, j]
            raw[f"F_{name}"] = d_left[:, j]
        raw["trajectory"] = trace["id"]
        raw["fold"] = int(trace["fold"])
        tmp = folder / "left.tmp.gz"
        raw.to_csv(tmp, index=False)
        tmp.replace(folder / "intervals.csv.gz")
    (run / "integration.json").write_text(
        json.dumps(
            {
                "gradient_operator": f'left-endpoint Euler, {cfg["fit_interval_s"]}-second interval',
                "structural_f_operator": "left-endpoint Euler when --all-left (default); F_* trapezoid columns are unused",
                "lag_reconstruction": "piecewise-linear Q between 5-second observations; causal lag means evaluated at interval endpoints",
                "fold_unit": "individually initialized and warmed one-day FMU trajectories; no state carried between days",
                "fold_trajectories": {
                    str(k): [
                        t["id"] for t in cfg["trajectories"] if int(t["fold"]) == k
                    ]
                    for k in (0, 1)
                },
            },
            indent=2,
        )
        + "\n"
    )
