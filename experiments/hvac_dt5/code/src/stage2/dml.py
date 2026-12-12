"""The HVAC paper's score and Newton update, specialized to linear f."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
D = ["Q_J", *(f"X{j}_J" for j in range(1, 7))]
NAMES = ["beta_Q", *(f"theta_{j}" for j in range(1, 7))]
Z = [
    "outdoor_K",
    "ghi_W_m2",
    "direct_W_m2",
    "diffuse_W_m2",
    "outdoor_RH",
    "occupancy_people",
    "lighting_W",
    "plug_W",
]


def load_natural(run, cfg, subset):
    manifest = json.loads((run / "manifest.json").read_text())
    if (
        manifest["dataset"] != "stage2"
        or manifest["source"]
        != "BESTEST Air natural operation; default thermostat only"
    ):
        raise ValueError("Only the Stage 2 default thermostat dataset can be fit")
    parts = []
    tracks = [
        t
        for t in cfg["trajectories"]
        if subset is None or t["disjoint_group"] == subset
    ]
    for i, trace in enumerate(tracks):
        table = pd.read_csv(
            run / "raw" / trace["id"] / "intervals.csv.gz", float_precision="round_trip"
        )
        fold = trace["fold"] if subset is None else i % 3
        parts.append(
            table[table.active_heating].assign(trajectory=trace["id"], fold=fold)
        )
    return pd.concat(parts, ignore_index=True)


def tokens(data, cfg):
    offsets = [*cfg["history_offsets_s"], cfg["fit_interval_s"]]
    output = []
    for i, offset in enumerate(offsets):
        z = data[[f"z{i}_{name}" for name in Z]].to_numpy(copy=True)
        z -= np.array([273.15, 0, 0, 0, 0, 0, 0, 0])
        z /= np.array([20, 800, 800, 800, 1, 2, 600, 300])
        t = data.start_s.to_numpy() + offset
        day = 2 * np.pi * (t % 86400) / 86400
        year = 2 * np.pi * t / (365 * 86400)
        output.append(
            np.column_stack(
                [
                    z,
                    np.sin(day),
                    np.cos(day),
                    np.sin(year),
                    np.cos(year),
                    np.full(len(data), offset / 1800),
                ]
            )
        )
    return np.stack(output, axis=1).astype(np.float32)


def weights(folds):
    _, inverse, counts = np.unique(folds, return_inverse=True, return_counts=True)
    return 1 / (len(counts) * counts[inverse])
