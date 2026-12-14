import numpy as np
from scipy.signal import lfilter
from models import Data


class SDE(Data):
    def terms(self, t):
        a = np.tanh(t[0] * self.d)
        return (
            -self.y + t[0] * self.d + 0.5 * a,
            (self.d * (1 + 0.5 * (1 - a * a)))[:, None],
        )


def sim(i, n=5000, amp=3.0, speed=5.0, linear=False, beta=0.8):
    h = 0.01 * (n / 2000) ** (-0.34)
    dt = h / 10
    burn = int(np.ceil(20 / dt))
    size = burn + n * 10
    rng = np.random.default_rng(740000 + i)

    def osc(k):
        w = 0.4 * k
        ini = rng.normal()
        vel = rng.normal() * w
        b = 2 - 2 * w * dt - w * w * dt * dt
        c = 2 * w * dt - 1
        return np.r_[
            ini,
            lfilter(
                [1],
                [1, -b, -c],
                dt**1.5 * np.sqrt(4 * w**3) * rng.normal(size=size),
                zi=[b * ini + c * (ini - dt * vel), c * ini],
            )[0],
        ]

    x, y, u = osc(1), osc(1), osc(speed)
    m = np.tanh(x * y)
    d = amp * (x if linear else m) + np.tanh(u)
    g = beta * m + 0.5 * np.exp(-((x - y) ** 2))
    v = (2 * d[:-1] + 0.5 * np.tanh(2 * d[:-1]) + g[:-1]) * dt + 0.1 * np.sqrt(
        dt
    ) * rng.normal(size=size)
    init = rng.uniform(-1, 1)
    Y = np.r_[init, lfilter([1], [1, dt - 1], v, zi=[(1 - dt) * init])[0]]
    s = slice(burn, size, 10)
    return SDE(
        Y[s],
        d[s],
        np.column_stack((x[s], y[s])),
        np.diff(Y[burn::10]) / h,
        g[s],
        np.zeros(n),
        h,
        False,
    )
