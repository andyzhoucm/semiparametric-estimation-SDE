"""Run in extracted ZIP root with historical_hvac.csv from followup/. Requires pandas numpy scipy."""

import pandas as pd, numpy as np, json, hashlib
from scipy.stats import norm
from pathlib import Path

out = Path("audit")
out.mkdir(exist_ok=True)


def read(f):
    return json.loads(Path(f).read_text())


def check(x, y):
    np.testing.assert_allclose(x, y, rtol=1e-8, atol=1e-12)


c = read("checksums.json")
assert not c["smoke"]
for f, v in c["sha256"].items():
    assert hashlib.sha256(Path(f).read_bytes()).hexdigest() == v
print("hash", len(c["sha256"]))
jobs = read("sde/plan.json")["jobs"]
raw = [read(f) for f in sorted(Path("sde/raw").glob("*.json"))]
assert len(raw) == len(jobs) == 230 and all(not j["smoke"] for j in jobs)
assert sorted((j["name"], j["seed"]) for j in jobs) == sorted(
    (j["name"], j["seed"]) for j in raw
)
rows = []
components = []
path = []
for j in raw:
    n, s = j["name"], j["seed"]
    for m, v in j["rows"].items():
        e = 100 * (np.array(v["theta"]) / j["truth"] - 1)
        rows.append(
            [
                n,
                s,
                m,
                np.mean(e**2),
                e.mean(),
                v["boundary"],
                v["success"],
                v.get("ever_clipped", False),
            ]
        )
        for i, b in enumerate(e):
            se = v.get("se", [np.nan] * len(e))[i] * 100 / j["truth"][i]
            components.append([n, s, m, i + 1, b, se, b / se])
        for h in v.get("history", []):
            path.append(
                [
                    n,
                    s,
                    m,
                    h["step"],
                    np.mean((100 * (np.array(h["theta"]) / j["truth"] - 1)) ** 2),
                    h["score"],
                    h["min_eig"],
                    h["update"],
                    h["clipped"],
                ]
            )
keys = ["name", "seed", "method"]
d = (
    pd.DataFrame(rows, columns=keys + ["mse", "bias", "boundary", "success", "clip"])
    .set_index(keys, verify_integrity=True)
    .sort_index()
)
p = pd.read_csv("sde/paired.csv").set_index(keys).sort_index()
assert d.index.equals(p.index) and np.isfinite(d).all().all()
check(d[p.columns].values.astype(float), p.values.astype(float))
stats = []
pairs = []
for n, g in d.reset_index().groupby("name"):
    a = g.pivot(index="seed", columns="method", values="mse")
    assert a.notna().all().all()
    ix = np.random.default_rng(935).integers(len(a), size=(10000, len(a)))
    b = np.sqrt(a.values[ix].mean(1))
    r = np.sqrt(a.mean())
    for i, m in enumerate(a):
        u = g[g.method == m]
        x = a[m]
        stats.append(
            [
                n,
                m,
                len(x),
                r[m],
                u.bias.mean(),
                u.bias.std(),
                np.sqrt(x.median()),
                np.sqrt(x.max()),
                x.idxmax(),
                100 * x.max() / x.sum(),
                u.boundary.sum(),
                (~u.success).sum(),
                u["clip"].sum(),
            ]
        )
        for t in set(a) & {"full", "l2", "asym"}:
            pairs.append(
                [
                    n,
                    t,
                    m,
                    len(x),
                    r[m],
                    u.bias.mean(),
                    u.boundary.mean(),
                    u.success.mean(),
                    (a[t] < x).sum(),
                    *np.quantile(b[:, a.columns.get_loc(t)] - b[:, i], [0.025, 0.975]),
                    r[t] - r[m],
                    r[m] / r[t],
                ]
            )


def save(df, f):
    df.to_csv(out / (f + ".csv"), index=False)
    return df


st = save(
    pd.DataFrame(
        stats,
        columns="name method n rmse bias sd_signed_average median_norm max_norm worst_seed top1_pct boundary failed clipped".split(),
    ),
    "sde",
)
k = ["name", "target", "method"]
q = pd.read_csv("sde/summary.csv")
pa = save(
    pd.DataFrame(pairs, columns=list(q) + ["delta", "ratio"]).sort_values(k), "pairs"
).set_index(k)
q = q.set_index(k)
check(pa.loc[q.index, q.columns], q)
print(len(d), len(q), st[["boundary", "failed", "clipped"]].sum())
save(
    pd.DataFrame(
        path, columns=keys + ["step", "mse", "score", "eig", "update", "clip"]
    ),
    "paths",
)


def w(z):
    if not np.isfinite(z).all():
        return np.nan
    z = np.sort(z)
    return np.sqrt(
        1
        + np.mean(z * z)
        - 2 * z @ (-np.diff(norm.pdf(norm.ppf(np.linspace(0, 1, len(z) + 1)))))
    )


inf = []
for key, g in pd.DataFrame(
    components, columns=keys + ["component", "e", "se", "z"]
).groupby(["name", "method", "component"]):
    z = g.z
    e = g.e
    inf.append(
        [
            *key,
            e.mean(),
            e.std(),
            g.se.mean(),
            (abs(z) <= 1.96).mean() if z.notna().all() else np.nan,
            z.mean(),
            z.std(),
            w(z),
            w((e - e.mean()) / e.std(ddof=0)),
        ]
    )
it = save(
    pd.DataFrame(
        inf,
        columns="name method component bias sd meanSE cover zmean zsd W2student W2shape".split(),
    ),
    "inference",
)
print(it.iloc[:69].dropna().round(3).to_string(index=False))
a = pd.read_csv("hvac/comparison.csv", float_precision="round_trip").set_index(
    ["seed", "method"], verify_integrity=True
)
par = list(a)[1:8]
met = list(a)[-4:]
ref = pd.read_csv("historical_hvac.csv").set_index(["seed", "parameter"])
hp = read("hvac/plan.json")
assert not hp["smoke"] and len(a) == 105 and np.isfinite(a).all().all()
for (s, m), v in a.iterrows():
    rr = ref.loc[s].loc[par]
    t = rr.reference_K_J.values
    check(100 * np.linalg.norm(v[par] - t) / np.linalg.norm(t), v[met[0]])
    if m == "historical_dml":
        check(v[par], rr.estimate_K_J)
h = a.groupby(level=1)[met].agg(["mean", "median"])
check(h, pd.read_csv("hvac/summary.csv", header=[0, 1], index_col=0).loc[h.index])
h.to_csv(out / "hvac.csv")
for _, v in pd.read_csv("hvac/contrasts.csv").iterrows():
    z = a[v.metric].unstack()
    x = z[v.left] - z[v.right]
    check(
        [x.mean(), x.median(), (x < 0).sum(), *x],
        [v.mean_delta, v.median_delta, v.left_wins, *[v[str(i)] for i in x.index]],
    )
logs = pd.read_csv("hvac/iterations.csv").set_index(
    ["seed", "case", "step"], verify_integrity=True
)
assert len(logs) == 275 and len(list(Path("hvac/raw").glob("*.json"))) == 25
hh = []
for s in hp["seeds"]:
    for m in hp["cases"]:
        v = read(f"hvac/raw/{s}-{m}.json")
        hist = v["history"]
        idx = v["min_index"]
        assert (
            (v["seed"], v["case"]) == (s, m)
            and len(hist) == 11
            and idx == np.argmin([u["score"] for u in hist])
        )
        for tag, i in [("fixed", 10), ("minscore", idx)]:
            r = a.loc[s, m + "_" + tag]
            check(r[par], hist[i]["before"])
            assert r.rows == v["n"]
        t = ref.loc[s].loc[par].reference_K_J.values
        for i, u in enumerate(hist):
            l = logs.loc[s, m, i]
            for col in ["before", "after", "eps_epochs"]:
                check(json.loads(l[col]), u[col])
            check(json.loads(l.g_epochs), v["g_epochs"])
            check(
                [l.condition, l.score, l["update"], l.min_index],
                [v["condition"], u["score"], u["update"], idx],
            )
            if i:
                check(hist[i - 1]["after"], u["before"])
            hh.append(
                [
                    s,
                    m,
                    i,
                    idx,
                    100 * np.linalg.norm(u["before"] - t) / np.linalg.norm(t),
                    u["score"],
                    100 * u["update"] / np.linalg.norm(t),
                    v["condition"],
                    100 * min(v["residual_fraction"]),
                    np.mean(v["g_epochs"]),
                    np.mean(u["eps_epochs"]),
                    *np.multiply(100, v["residual_fraction"]),
                ]
            )
hh = save(
    pd.DataFrame(
        hh,
        columns=[
            "seed",
            "case",
            "step",
            "idx",
            "err",
            "score",
            "relative_update",
            "cond",
            "minfrac",
            "ge",
            "ee",
        ]
        + par,
    ),
    "hvac_path",
)
print(hh.query("step==10").iloc[:, :11].round(3).to_string(index=False))
print(hh.groupby(["case", "step"]).err.mean().unstack().round(2).to_string())
it["W2paper"] = [
    w(g.e / g.e.std()) if g.e.std() > 0 else np.nan
    for _, g in pd.DataFrame(
        components, columns=keys + ["component", "e", "se", "z"]
    ).groupby(["name", "method", "component"])
]
save(it, "inference")
print(it.iloc[:69].dropna().round(3))
split = []
for n, t in [("hybrid", "l2"), ("excitation", "full"), ("scalarB", "full")]:
    a1 = d.loc[n].mse.unstack().sort_index()
    best = a1.filter(regex="^joint").mean().idxmin()
    loo = np.sqrt((a1.sum() - a1) / 49)
    print(n, "LOO", (loo[t] - loo[best]).agg(["min", "max"]).values)
    for k1 in [0, 1]:
        train = a1.iloc[k1::2]
        test = a1.iloc[1 - k1 :: 2]
        best = train.filter(regex="^joint").mean().idxmin()
        split.append(
            [
                n,
                k1,
                best,
                np.sqrt(test[best].mean()),
                np.sqrt(test[t].mean()),
                (test[t] < test[best]).sum(),
            ]
        )
print(
    save(
        pd.DataFrame(
            split, columns="name train_parity selected joint dml wins".split()
        ),
        "split",
    ).to_string(index=False)
)
for _, row in pd.read_csv("sde/decision.csv").iterrows():
    v = pa.loc[row["name"], row.target]
    j = v.loc[v.index.str.startswith("joint")].rmse_pct.idxmin()
    assert j == row.best_joint
    check(v.loc[j, "ratio"], row.joint_over_target)
    assert (
        row.status
        == ("screen_only" if row["name"].startswith("screen") else "not_confirmed")
        and row.joint_over_target < 2
    )
print("OK")
