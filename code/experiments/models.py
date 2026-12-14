"""Paired simulation, left-endpoint drift, shared nuisance machinery."""

from dataclasses import dataclass
import numpy as np
from scipy.signal import lfilter

from sklearn.preprocessing import SplineTransformer


@dataclass
class Data:
    y: np.ndarray
    d: np.ndarray
    z: np.ndarray
    v: np.ndarray
    g: np.ndarray
    fold: np.ndarray
    h: float
    mm: bool

    @property
    def spec(self):
        if self.mm:
            return tuple(
                map(
                    np.array,
                    ([1, 2, 0.5], [0.8, 1.4, 0.8], [0.05, 0.1, 0.02], [4, 8, 4]),
                )
            )
        return tuple(map(np.array, ([2.0], [1.2], [0.1], [8.0])))

    def terms(self, t):
        y, d = self.y, self.d
        if self.mm:
            a, b, c = t
            x = d / (c + d)
            return -a * y + b * x, np.column_stack((-y, x, -b * x / (c + d)))
        rt = 0.008314 * (300 + 20 * np.tanh(self.z[:, 0]))
        f = -4 * np.exp(-t[0] / rt) * (0.6 * y + 0.15 * y**3 - d)
        return f, (-f / rt)[:, None]


def simulate(kind, n, h, rho, seed, family="A", kappa=1.0, paths=1):
    """Independent smooth external paths. Ten internal steps, at least 20 time units burn-in."""
    if n % paths or h <= 0 or not 0 <= rho <= 1:
        raise ValueError("invalid design")
    mm = kind.startswith("mm")
    dim = {"scalar1": 1, "scalar2": 2, "mmA": 1, "mmB": 2, "mmC": 6}[kind]
    dt = h / 10
    burn = int(np.ceil(20 / (dt * min(1, kappa))))
    size = burn + 10 * (n // paths)
    records = []
    for stream in np.random.SeedSequence(seed).spawn(paths):
        rng = np.random.default_rng(stream)

        # Symplectic Euler for damped oscillator; AR(2) form, unit stationary
        # position variance in continuous time. Independent coordinates.
        def oscillator(w2, gamma, scale, initial, velocity, mean):
            b = 2 - 2 * gamma * dt - w2 * dt**2
            c = 2 * gamma * dt - 1
            noise = rng.normal(size=(size, len(initial)))
            forcing = (
                dt**2 * w2 * mean + dt**1.5 * np.sqrt(4 * gamma * w2) * scale * noise
            )
            zi = np.array([b * initial + c * (initial - dt * velocity), c * initial])
            return np.vstack(
                (initial, lfilter([1.0], [1.0, -b, -c], forcing, axis=0, zi=zi)[0])
            )

        zall = oscillator(
            0.16 * kappa**2,
            0.4 * kappa,
            1,
            rng.normal(size=dim + 1),
            rng.normal(0, 0.4 * kappa, dim + 1),
            0,
        )
        z = zall[:, :dim]
        if mm:
            d = np.exp(rho * z[:, 0] + np.sqrt(1 - rho * rho) * zall[:, -1])
            u = z[:, 0]
            g = 0.5 * u / (1 + u * u)
            if dim > 1:
                g += 0.4 * np.exp(-((u - z[:, 1]) ** 2))
            if dim == 6:
                g += 0.3 * np.tanh(z[:, 2] + z[:, 3]) + 0.2 * np.tanh(z[:, 4] * z[:, 5])
        else:
            z2 = z[:, 1] if dim == 2 else 0
            m = 0.8 * np.tanh(z[:, 0] + 0.5 * z2)
            d = oscillator(
                0.7,
                0.7,
                0.7,
                np.array([m[0] + 0.7 * rng.normal()]),
                rng.normal(0, 0.35, 1),
                m[:-1, None],
            )[:, 0]
            x = z[:, 0]
            if family == "A":
                g = 0.35 * np.sin(x) + 0.2 * np.tanh(z2)
            elif family == "B":
                g = 0.5 * np.tanh(
                    1.5 * np.sin(2 * x + z2) - 1.2 * np.cos(x - 2 * z2)
                ) + 0.3 * np.sin(2 * x * z2)
            elif family == "C":
                g = (
                    0.7 * np.exp(-2 * (x - 0.6) ** 2 - (z2 + 0.5) ** 2)
                    - 0.45 * np.exp(-((x + z2) ** 2))
                    + 0.5 * x * z2 / (1 + x * x + z2 * z2)
                )
            else:
                raise ValueError(family)
        noise = 0.1 * np.sqrt(dt) * rng.normal(size=size)
        init = rng.uniform(-1, 1)
        if mm:
            u = dt * (2 * d[:-1] / (0.5 + d[:-1]) + g[:-1]) + noise
            y = np.r_[init, lfilter([1.0], [1.0, dt - 1], u, zi=[(1 - dt) * init])[0]]
        else:
            rate = -4 * np.exp(-2 / (0.008314 * (300 + 20 * np.tanh(z[:, 0]))))
            y = np.empty(size + 1)
            y[0] = init
            for i in range(size):
                a = y[i]
                y[i + 1] = (
                    a
                    + dt * (rate[i] * (0.6 * a + 0.15 * a**3 - d[i]) + g[i])
                    + noise[i]
                )
        sl = slice(burn, size, 10)
        records.append(
            np.column_stack((y[sl], d[sl], np.diff(y[burn::10]) / h, g[sl], z[sl]))
        )
    obs = np.vstack(records)
    if not np.isfinite(obs).all():
        raise FloatingPointError("nonfinite trajectory")
    return Data(
        *obs[:, :2].T,
        obs[:, 4:],
        obs[:, 2],
        obs[:, 3],
        np.repeat(np.arange(paths), n // paths),
        h,
        mm
    )


def spline(z):
    return SplineTransformer(n_knots=6, include_bias=False).fit_transform(z)
