"""Paired replication and a small archive-matched regularization screen."""

import os

for key in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[key] = "1"
import sys, json, argparse, hashlib, fcntl, lzma, multiprocessing as mp
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

HERE = Path(__file__).resolve().parent
EXP = HERE.parent / "experiments"
sys.path.append(str(EXP))
import numpy as np
import pandas as pd
from models import simulate
from hybrid import sim, SDE
from iteration import iterative
from estimators import profile

ARCH = HERE.parent / "results/formal/raw.jsonl.xz"


def jobs(smoke):
    for j, (name, n, amp) in enumerate(
        [("hybrid", 2000, 20), ("excitation", 5000, 3), ("scalarB", 10000, 0)]
    ):
        for r in range(1 if smoke else 50):
            yield dict(name=name, n=n, amp=amp, seed=742000 + 100 * j + r, smoke=smoke)
    with lzma.open(ARCH, "rt") as f:
        for line in f:
            fn, x = json.loads(line)
            c = x["case"]
            if c["n"] != 20000 or x["rep"] >= (1 if smoke else 10):
                continue
            if c["group"] == "scalar" and c["g"] in ("A1", "B"):
                name = c["g"]
            elif c["group"] == "mm" and c["rho"] in (0, 0.9):
                name = c["kind"] + "-" + str(c["rho"])
            else:
                continue
            yield dict(
                name="screen-" + name,
                seed=x["seed"],
                source=fn,
                case=c,
                old=x["results"],
                smoke=smoke,
            )


def joint(d, start, seed, lr, epochs):
    import torch
    from learn import tensor, net, StandardScaler, nn

    x = tensor(StandardScaler().fit_transform(d.z))
    y, v, a, z = map(tensor, (d.y, d.v, d.d, d.z[:, 0]))
    t = nn.Parameter(tensor(start))
    model = net(x.shape[1], 1, seed)
    opt = torch.optim.AdamW(
        [dict(params=model.parameters()), dict(params=[t], lr=lr)],
        lr=0.001,
        weight_decay=0.0001,
        fused=x.is_cuda,
    )
    bounds = tuple(map(tensor, d.spec[2:]))
    for ep in range(1, epochs + 1):
        for i in torch.randperm(len(x), device=x.device).split(1024):
            opt.zero_grad(set_to_none=True)
            if isinstance(d, SDE):
                f = -y[i] + t[0] * a[i] + 0.5 * torch.tanh(t[0] * a[i])
            else:
                f = (
                    -4
                    * torch.exp(-t[0] / (0.008314 * (300 + 20 * torch.tanh(z[i]))))
                    * (0.6 * y[i] + 0.15 * y[i] ** 3 - a[i])
                )
            (v[i] - f - model(x[i]).flatten()).square().mean().backward()
            opt.step()
            with torch.no_grad():
                t.clamp_(*bounds)
        if ep in (100, 300, 1000, epochs):
            yield ep, t.detach().cpu().numpy().copy()


def save(p, obj):
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, allow_nan=False))
    tmp.replace(p)


def fit(p, q):
    seed = q["seed"]
    screen = "case" in q
    if screen:
        c = q["case"]
        d = simulate(
            c["kind"],
            c["n"],
            c["h"],
            c["rho"],
            seed,
            "A" if c["g"] == "A1" else c["g"],
            c["kappa"],
        )
    elif q["amp"]:
        d = sim(seed - 740000, q["n"], q["amp"])
    else:
        d = simulate("scalar2", q["n"], 0.028928119501548284, 0.5, seed, "B")
    truth, start, lo, hi = d.spec
    rows = {
        r["method"]: r
        for r in q.get("old", [])
        if r["method"]
        in (
            "joint",
            "full",
            "smd",
            "series",
            "backfit",
            "physics",
            "oracle",
            "local_linear",
        )
    }

    def add(m, t, ok=True, **info):
        rows[m] = dict(
            theta=t.tolist(),
            success=bool(ok),
            boundary=bool(((t <= lo + 1e-6) | (t >= hi - 1e-6)).any()),
            **info,
        )

    if not screen:
        for m in ("oracle", "physics", "series", "smd", "backfit"):
            add(m, *profile(d, m))
        for init, x in [
            ("cold", start),
            ("physics", np.array(rows["physics"]["theta"])),
        ]:
            for lr in (0.01, 0.03):
                for ep, t in joint(d, x, seed, lr, 1 if q["smoke"] else 2200):
                    add(f"joint-{init}-{lr}-{ep}", t)
    configs = [("l2", 0.001, 0.001)]
    if screen:
        configs.append(("asym", 0.0001, 0.01))
    else:
        configs.append(("full", 0.0, 0.0))
    for method, le, lg in configs:
        t, diag = iterative(
            d,
            start,
            seed,
            1 if q["smoke"] else 100,
            1 if q["smoke"] else 10,
            le=le,
            lg=lg,
        )
        add(method, t, **diag)
    save(
        p,
        dict(
            seed=seed,
            name=q["name"],
            source=q.get("source"),
            truth=truth.tolist(),
            rows=rows,
        ),
    )


def summarize(out, files, smoke):
    records = []
    for p in files:
        x = json.loads(p.read_text())
        for method, v in x["rows"].items():
            err = 100 * (np.array(v["theta"]) / x["truth"] - 1)
            records.append(
                dict(
                    name=x["name"],
                    seed=x["seed"],
                    method=method,
                    mse=np.mean(err**2),
                    bias=err.mean(),
                    boundary=v["boundary"],
                    success=v["success"],
                )
            )
    df = pd.DataFrame(records)
    df.to_csv(out / "paired.csv", index=False)
    stats = []
    verdict = []
    for name, g in df.groupby("name"):
        mat = g.pivot(index="seed", columns="method", values="mse")
        if mat.isna().any().any():
            raise ValueError("unpaired " + name)
        rm = np.sqrt(mat.mean())
        ix = np.random.default_rng(935).integers(len(mat), size=(10000, len(mat)))
        draws = np.sqrt(mat.values[ix].mean(axis=1))
        screen = name.startswith("screen-")
        for target in (
            ["l2", "asym"] if screen else ["l2" if name == "hybrid" else "full"]
        ):
            upper = []
            for j, m in enumerate(mat.columns):
                a = g[g.method == m]
                lo, hi = np.quantile(
                    draws[:, mat.columns.get_loc(target)] - draws[:, j], [0.025, 0.975]
                )
                if m not in ("oracle", target):
                    upper.append(hi)
                stats.append(
                    dict(
                        name=name,
                        target=target,
                        method=m,
                        n=len(mat),
                        rmse_pct=rm[m],
                        mean_signed_pct=a.bias.mean(),
                        boundary=a.boundary.mean(),
                        success=a.success.mean(),
                        wins=int((mat[target] < mat[m]).sum()),
                        diff_lo=lo,
                        diff_hi=hi,
                    )
                )
            best = rm.filter(regex="^joint").idxmin()
            ratio = rm[best] / max(rm[target], 1e-15)
            strong = (
                rm[target] <= 5
                and ratio >= 2
                and max(upper) < 0
                and rm[target] < rm.drop(["oracle", target]).min()
                and g.success.all()
            )
            verdict.append(
                dict(
                    name=name,
                    target=target,
                    best_joint=best,
                    joint_over_target=ratio,
                    status=(
                        "smoke"
                        if smoke
                        else (
                            "screen_only"
                            if screen
                            else "strong" if strong else "not_confirmed"
                        )
                    ),
                )
            )
    pd.DataFrame(stats).to_csv(out / "summary.csv", index=False)
    pd.DataFrame(verdict).to_csv(out / "decision.csv", index=False)
    print(pd.DataFrame(verdict).to_string(index=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    a = parser.parse_args()
    os.environ.setdefault("DEVICE", "cuda")
    work = list(jobs(a.smoke))
    out = a.out
    files = [out / "raw" / f"{q['name']}-{q['seed']}.json" for q in work]
    assert len(set(files)) == len(work) == (11 if a.smoke else 230)
    print("paths", len(files), "existing", sum(p.exists() for p in files), flush=True)
    if a.plan:
        return
    import torch

    if os.environ["DEVICE"].startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    out.mkdir(exist_ok=True, parents=True)
    lock = (out / "run.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    code = [HERE / f for f in ("run.py", "iteration.py", "learn.py", "hybrid.py")] + [
        EXP / "models.py",
        EXP / "estimators.py",
    ]
    meta = dict(
        code=hashlib.sha256(b"".join(p.read_bytes() for p in code)).hexdigest(),
        device=os.environ["DEVICE"],
        torch=str(torch.__version__),
        numpy=np.__version__,
        jobs=work,
    )
    marker = out / "plan.json"
    if marker.exists():
        if json.loads(marker.read_text()) != meta:
            raise ValueError("plan changed; use a fresh output")
    elif any(p.name != "run.lock" for p in out.iterdir()):
        raise ValueError("use empty directory")
    save(marker, meta)
    (out / "raw").mkdir(exist_ok=True)
    todo = []
    for p, q in zip(files, work):
        if not p.exists():
            todo.append((p, q))
        else:
            x = json.loads(p.read_text())
            if (x["seed"], x["name"]) != (q["seed"], q["name"]):
                raise ValueError(p)
    with ProcessPoolExecutor(
        int(os.getenv("GPU_WORKERS", "4")), mp_context=mp.get_context("spawn")
    ) as pool:
        futures = {pool.submit(fit, p, q): p for p, q in todo}
        for i, f in enumerate(as_completed(futures), 1):
            print(i, len(todo), futures[f], flush=True)
            f.result()
    summarize(out, files, a.smoke)


if __name__ == "__main__":
    main()
