"""Sanity checks independent of the FMU. Includes a synthetic HVAC design."""

import numpy as np
from models import simulate
from iteration import partitions
from report import w2
from hvac import fits
from hvac_dt5.code.prepare_suite import SEEDS
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent / "hvac_dt5/code"))
from src.stage2.neural_ode import ThermalODE
from src.stage2.repo_euler import transform


def check():
    for kind in ("scalar2", "mmA", "mmB", "mmC"):
        for g in "ABC":
            d = simulate(kind, 400, 0.02, 0.5, 42, g)
            truth = d.spec[0]
            j = d.terms(truth)[1]
            for a, col in zip(np.eye(len(truth)) * 1e-6, j.T):
                np.testing.assert_allclose(
                    (d.terms(truth + a)[0] - d.terms(truth - a)[0]) / 2e-6,
                    col,
                    atol=1e-7,
                )
    for mode in ("same", "own", "neighbor", "fivefold"):
        for a, b in partitions(100, mode, 10):
            if mode == "own":
                np.testing.assert_array_equal(a, b)
            else:
                assert not np.intersect1d(a, b).size
    np.testing.assert_allclose(w2([0]), 1.0)
    rng = np.random.default_rng(3)
    x = rng.normal(size=(500, 6))
    d = rng.normal(size=(500, 7))
    y = d @ np.arange(7) + x[:, 0] + rng.normal(size=500)
    a, b = np.array_split(np.arange(len(y)), 2)
    splits = [({}, a, None, b), ({}, b, None, a)]
    results = dict(
        fits(x, d, y, splits, np.ones(len(y)) / len(y), 4, epochs=2, steps=2, trees=2)
    )
    assert len(results) == 8 and np.isfinite(list(results.values())).all()
    assert len(SEEDS) == 5 and ThermalODE().theta_scaled.numel() == 7
    import torch

    model = ThermalODE()
    batch = dict(
        initial=torch.full((4,), 295.0),
        history=torch.ones(4, 360),
        flow=torch.ones(4, 61) * 0.1,
        supply=torch.full((4, 61), 305.0),
        target=torch.zeros(4, 60),
        z=torch.ones(4, 61, 12),
    )
    model.rollout(batch).mean().backward()
    assert torch.isfinite(model.theta_scaled.grad).all()
    print(
        "Passed derivatives, splits, W2, synthetic HVAC fits and ODE forward/backward checks."
    )


if __name__ == "__main__":
    check()
