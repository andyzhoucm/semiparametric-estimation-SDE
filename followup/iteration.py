"""All scores use drift units. w = -A/h, r = residual/h."""

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from sklearn.kernel_approximation import RBFSampler
from sklearn.preprocessing import SplineTransformer, StandardScaler
from estimators import frozen, profile


def partitions(n, mode, L):
    i = np.arange(n)
    if mode == "full":
        yield i, i
    elif mode == "fivefold":
        for k in range(5):
            block = i * 5 // n
            yield i[block != k], i[block == k]
    elif mode == "neighbor":
        for k in range(10):
            block = i * 10 // n
            yield i[abs(block - k) > 1], i[block == k]
    else:
        for k in (0, 1):
            mask = (i // L) % 2 == k
            yield i[mask if mode == "own" else ~mask], i[mask]


def rff(train, test, width):
    scale = StandardScaler().fit(train)
    s = SplineTransformer(n_knots=6, include_bias=False).fit(train)
    rf = RBFSampler(gamma=1, n_components=width, random_state=3).fit(
        scale.transform(train)
    )

    def design(x):
        return np.column_stack(
            [np.ones(len(x)), s.transform(x), rf.transform(scale.transform(x))]
        )

    a, b = design(train), design(test)
    ridge = np.eye(a.shape[1])
    ridge[0, 0] = 0
    c = cho_factor(a.T @ a + ridge)
    return lambda y: b @ cho_solve(c, a.T @ y)


def targets(d, t):
    f, j = d.terms(t)
    return np.column_stack([d.v - f, j])


def localized(d, seed, epochs):
    from learn import mlp

    blocks = np.array_split(np.arange(len(d.y)), 3)
    pilots = []
    eta = np.empty((len(d.y), 1 + len(d.spec[0])))
    ok = True
    for k, te in enumerate(blocks):
        pi, tr = blocks[k - 2], blocks[k - 1]
        a, success = profile(d, "pilot", pi)
        ok &= success
        pilots.append(a)
        eta[te] = mlp(d.z, targets(d, a), tr, None, te, seed + k, epochs)
    t, root = frozen(d, eta, np.mean(pilots, axis=0))
    return t, bool(root and ok)


def iterative(
    d,
    start,
    seed,
    epochs,
    steps,
    mode="full",
    L=None,
    width=0,
    other=None,
    variant="refit",
    le=0.0,
    lg=0.0,
):
    truth, _, lo, hi = d.spec
    n = len(d.y)
    source = other if mode == "independent" else d
    folds = list(partitions(n, mode, L or n // 2))
    assert np.array_equal(np.sort(np.concatenate([b for a, b in folds])), np.arange(n))
    if width:
        ops = [rff(source.z[a], d.z[b], width) for a, b in folds]
    else:
        from learn import mlp
    imbalance = np.mean(
        [np.linalg.norm(source.z[a].mean(0) - d.z[b].mean(0)) for a, b in folds]
    )
    t = start.copy()
    history = []
    for step in range(steps + 1):
        y = targets(d, t)
        if step == 0 or variant != "frozen":
            label = y if source is d else targets(source, t)
            eta = np.zeros_like(y)
            for k, (tr, te) in enumerate(folds):
                if width:
                    eta[te] = ops[k](label[tr])
                else:
                    # Same residual network in both variants.
                    eta[te, 0] = mlp(
                        d.z, label[:, :1], tr, None, te, seed + k, epochs, lam=le
                    ).ravel()
                    if variant != "stop":
                        eta[te, 1:] = mlp(
                            d.z,
                            label[:, 1:],
                            tr,
                            None,
                            te,
                            seed + 10 + k,
                            epochs,
                            lam=lg,
                        )
        r = y[:, 0] - eta[:, 0]
        w = y[:, 1:] - eta[:, 1:]
        m = w.T @ w / n
        moment = w.T @ r / n
        direction = np.linalg.solve(m + np.eye(len(t)) / n, moment)
        nxt = np.clip(t + direction, lo, hi)
        history.append(
            dict(
                step=step,
                theta=t.tolist(),
                error=float(np.linalg.norm(t - truth)),
                score=float(np.sqrt(n * d.h) * np.linalg.norm(moment)),
                min_eig=float(np.linalg.eigvalsh(m)[0]),
                update=float(np.linalg.norm(nxt - t)),
                raw_update=float(np.linalg.norm(direction)),
                clipped=bool(np.any(nxt != t + direction)) if step < steps else False,
            )
        )
        if step < steps:
            t = nxt
    # Diagnostic sandwich under a martingale approximation.
    influence = (r[:, None] * w) @ np.linalg.pinv(m).T
    se = np.sqrt(np.mean(influence**2, axis=0) / n)
    return t, dict(
        se=se.tolist(),
        history=history,
        mean_gap=float(imbalance),
        g_rmse=float(np.sqrt(np.mean((eta[:, 0] - d.g) ** 2))),
        score=history[-1]["score"],
        min_eig=history[-1]["min_eig"],
        ever_clipped=any(a["clipped"] for a in history),
    )
