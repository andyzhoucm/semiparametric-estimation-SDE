import numpy as np, pandas as pd, json
from src.stage2.dml import D, Z


def offsets_for(cfg, interval):
    step, history = cfg["sample_seconds"], cfg["history_seconds"]
    if step <= 0 or step != interval or history <= 0 or history % step:
        raise ValueError("History and interval must align to the Z sampling grid")
    return np.arange(-history, interval + step, step)


def read_dense(run, config, cfg):
    manifest = json.loads((run / "manifest.json").read_text())
    if (
        manifest["dataset"] != "stage2"
        or manifest["source"]
        != "BESTEST Air natural operation; default thermostat only"
    ):
        raise ValueError("Only Stage 2 default thermostat trajectories are allowed")
    offsets = offsets_for(cfg, config["fit_interval_s"])
    if cfg["validation_purge_seconds"] < -offsets[0] + offsets[-1]:
        raise ValueError("The validation buffer must exceed the dense sample span")
    cols = ["time_s", *Z]
    data, x = [], []
    for trace in config["trajectories"]:
        key = trace["id"]
        path = run / "raw" / key
        df = pd.read_csv(
            path / "intervals.csv.gz",
            usecols=["start_s", "end_s", "active_heating", *D],
            float_precision="round_trip",
        )
        df = df[df.active_heating].assign(trajectory=key, fold=trace["fold"])
        # G fitting does not read Delta Y or the indoor-temperature column.
        inputs = pd.read_csv(
            path / "observations.csv.gz", usecols=cols, float_precision="round_trip"
        )
        grid = inputs.time_s.to_numpy()
        t = df.start_s.to_numpy()[:, None] + offsets
        ix = np.searchsorted(grid, t)
        if (ix >= len(grid)).any() or not np.array_equal(grid[ix], t):
            raise ValueError(f"Dense Z samples do not align within {key}")
        z = inputs[Z].to_numpy()[ix]
        z -= np.array([273.15, 0, 0, 0, 0, 0, 0, 0])
        z /= np.array([20, 800, 800, 800, 1, 2, 600, 300])
        day = 2 * np.pi * (t % 86400) / 86400
        season = 2 * np.pi * t / (365 * 86400)
        extras = np.stack(
            [
                np.sin(day),
                np.cos(day),
                np.sin(season),
                np.cos(season),
                np.broadcast_to(offsets / cfg["history_seconds"], t.shape),
            ],
            axis=-1,
        )
        x.append(np.concatenate([z, extras], axis=2).astype(np.float32))
        data.append(df)
    return pd.concat(data, ignore_index=True), np.concatenate(x), offsets
