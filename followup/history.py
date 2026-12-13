"""Causal, architecture-matched HVAC history ablations on an existing workspace."""

import os

for name in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[name] = "1"
import argparse, hashlib, json, fcntl, sys, multiprocessing as mp
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.ensemble import HistGradientBoostingRegressor

HERE = Path(__file__).resolve().parent
EXP = HERE.parent / "experiments"
sys.path.insert(0, str(EXP))
sys.path.insert(0, str(EXP / "hvac_dt5/code"))
import hvac
from src.stage2.dml import NAMES, Z, weights
from src.stage2.cold_refit import fold_plan

SEEDS = [20261205, 20261201, 20261130, 20261203, 20261204]
CASES = ["mlp3", "mlp361", "transformer3", "transformer361", "transformer361_cf"]
METRICS = [
    "reference_error_pct",
    "recalibrated_increment_rmse_K",
    "paired_increment_rmse_K",
    "paired_cumulative_rmse_K",
]
DEVICE = os.getenv("DEVICE", "cuda")


def read(p):
    return json.loads(p.read_text())


def save(p, x):
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(x, default=lambda v: v.tolist(), allow_nan=False))
    tmp.replace(p)


def source(b, s):
    run = b / f"code/runs/pending{s}"
    df, x, d, y = hvac.load(run)
    fold, parts = fold_plan(df, read(b / f"code/configs/seed{s}/dml.json"))
    return run, df, x, d, y, fold, parts


def windows(run, df, x):
    """Compact per-day arrays and row pointers. No t+5. Check the three original anchors."""
    grid = []
    ends = []
    offset = 0
    for key, group in df.groupby("trajectory", sort=False):
        obs = pd.read_csv(
            run / "raw" / key / "observations.csv.gz",
            usecols=["time_s", *Z],
            float_precision="round_trip",
        )
        t = obs.time_s.to_numpy()
        ix = np.searchsorted(t, group.start_s)
        if not (
            np.all(np.diff(t) == 5)
            and ix.min() >= 360
            and ix.max() < len(t)
            and np.array_equal(t[ix], group.start_s.to_numpy())
        ):
            raise ValueError(f"invalid history grid: {run.name} {key}")
        v = obs[Z].to_numpy(float, copy=True)
        v[:, 0] -= 273.15
        v /= [20, 800, 800, 800, 1, 2, 600, 300]
        day = t * 2 * np.pi / 86400
        year = day / 365
        g = np.column_stack(
            [v, np.sin(day), np.cos(day), np.sin(year), np.cos(year)]
        ).astype("float32")
        if not np.isfinite(g).all():
            raise ValueError("Nonfinite observations")
        anchors = g[ix[:, None] + np.array([-360, -120, 0])]
        np.testing.assert_allclose(
            anchors.reshape(len(group), -1), x[group.index], rtol=2e-5, atol=2e-6
        )
        grid.append(g)
        ends.append(ix + offset)
        offset += len(g)
    return np.concatenate(grid), np.concatenate(ends)


class Features:
    def __init__(self, g, ends, dense):
        self.g = torch.as_tensor(g, device=DEVICE)
        self.ends = torch.as_tensor(ends, device=DEVICE)
        self.offset = torch.arange(-360, 1, device=DEVICE)
        self.dense = dense
        # Piecewise constant reconstruction uses only -1800, -600, 0.
        self.lag = (
            self.offset
            if dense
            else torch.where(
                self.offset < -120, -360, torch.where(self.offset < 0, -120, 0)
            )
        )

    def __call__(self, ix):
        return self.g[self.ends[ix, None] + self.lag]


class Encoder(nn.Module):
    def __init__(self, q):
        super().__init__()
        self.past = nn.Linear(60, 128)
        self.now = nn.Linear(12, 128)
        self.pos = nn.Parameter(0.02 * torch.randn(1, 73, 128))
        layer = nn.TransformerEncoderLayer(
            128, 8, 512, 0.1, "gelu", batch_first=True, norm_first=True
        )
        self.enc = nn.TransformerEncoder(layer, 4, enable_nested_tensor=False)
        self.head = nn.Sequential(
            nn.LayerNorm(128), nn.Linear(128, 128), nn.GELU(), nn.Linear(128, q)
        )

    def forward(self, x):
        h = self.past(x[:, :360].reshape(len(x), 72, 60))
        return self.head(
            self.enc(torch.cat([h, self.now(x[:, 360:])], 1) + self.pos)[:, -1]
        )


def fit_net(features, t, tr, va, te, seed, transformer, smoke):
    """Select epoch on whole training days, then cold-refit on all available rows."""
    target = torch.as_tensor(t, dtype=torch.float32, device=DEVICE)
    batch = 256
    amp = DEVICE.startswith("cuda") and torch.cuda.is_bf16_supported()

    def train(ids, epochs, validation):
        torch.manual_seed(seed)
        model = (
            Encoder(t.shape[1])
            if transformer
            else nn.Sequential(
                nn.Flatten(),
                nn.Linear(361 * 12, 128),
                nn.SiLU(),
                nn.Dropout(0.1),
                nn.Linear(128, 128),
                nn.SiLU(),
                nn.Dropout(0.1),
                nn.Linear(128, 128),
                nn.SiLU(),
                nn.Linear(128, t.shape[1]),
            )
        )
        model = model.to(DEVICE)
        opt = torch.optim.AdamW(
            model.parameters(),
            lr=0.00015,
            weight_decay=0.001,
            fused=DEVICE.startswith("cuda"),
        )
        ids = torch.as_tensor(ids, device=DEVICE)
        mu = target[ids].mean(0)
        sd = target[ids].std(0, unbiased=False).clamp_min(1e-12)
        z = (target - mu) / sd
        best = float("inf")
        picked = 0

        def forward(i):
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                return model(features(i)).float()

        @torch.no_grad()
        def predict(ix):
            model.eval()
            return torch.cat(
                [forward(i) for i in torch.as_tensor(ix, device=DEVICE).split(batch)]
            )

        for epoch in range(1, epochs + 1):
            model.train()
            for i in ids[torch.randperm(len(ids), device=DEVICE)].split(batch):
                opt.zero_grad(set_to_none=True)
                (forward(i) - z[i]).square().mean().backward()
                opt.step()
            if validation:
                loss = float(
                    (predict(va) - z[torch.as_tensor(va, device=DEVICE)])
                    .square()
                    .mean()
                )
                if not np.isfinite(loss):
                    raise ArithmeticError("invalid validation loss")
                if loss < best - 1e-5:
                    best, picked = loss, epoch
                if epoch - picked >= 3:
                    break
        if validation:
            return picked
        return (predict(te) * sd + mu).cpu().numpy().astype(float)

    epoch = train(tr, 1 if smoke else 12, True)
    pred = train(np.sort(np.r_[tr, va]), epoch, False)
    if not np.isfinite(pred).all():
        raise ArithmeticError("non-finite nuisance")
    return pred, epoch


def splits(df, parts, cf):
    if cf:
        groups = [(tr, va, te) for _, tr, va, te in parts]
    else:
        v = df.trajectory.eq(sorted(df.trajectory.unique())[0]).to_numpy()
        groups = [(np.flatnonzero(~v), np.flatnonzero(v), np.arange(len(df)))]
    if not np.array_equal(
        np.sort(np.concatenate([q[2] for q in groups])), np.arange(len(df))
    ):
        raise ValueError("bad score coverage")
    for tr, va, te in groups:
        if (
            not min(len(tr), len(va), len(te))
            or np.intersect1d(tr, va).size
            or (cf and np.intersect1d(np.r_[tr, va], te).size)
        ):
            raise ValueError("bad split")
    return groups


def train_case(args, s, name):
    torch.set_num_threads(1)
    path = args.out / "raw" / f"{s}-{name}.json"
    run, df, x, d, y, fold, parts = source(args.base, s)
    features = Features(*windows(run, df, x), "361" in name)
    groups = splits(df, parts, name.endswith("_cf"))
    w = weights(fold)

    def fit(label, shift):
        output = np.empty_like(label, dtype=float)
        epochs = []
        for j, (tr, va, te) in enumerate(groups):
            output[te], epoch = fit_net(
                features,
                label,
                tr,
                va,
                te,
                s + j + shift,
                name.startswith("transformer"),
                args.smoke,
            )
            epochs.append(epoch)
        return output, epochs

    cache = path.with_suffix(".npz")
    if cache.exists():
        with np.load(cache, allow_pickle=False) as old:
            g = old["g"]
            ge = old["ge"].tolist()
    else:
        g, ge = fit(d, 10000)
        with cache.with_suffix(".part").open("wb") as f:
            np.savez(f, g=g, ge=ge)
        cache.with_suffix(".part").replace(cache)
    a = d - g
    M = a.T @ (w[:, None] * a)
    H = M + 25 / len(y) * np.eye(7)
    steps = 2 if args.smoke else 10
    partial = path.with_suffix(".progress")
    record = (
        read(partial)
        if partial.exists()
        else dict(
            seed=s,
            case=name,
            n=len(y),
            g_epochs=ge,
            condition=np.linalg.cond(M),
            residual_fraction=np.diag(M) / np.diag(d.T @ (w[:, None] * d)),
            history=[],
        )
    )
    hist = record["history"]
    t = np.array(hist[-1]["after"]) if hist else np.zeros(7)
    for k in range(len(hist), steps + 1):
        r = y - d @ t
        eps, ee = fit(r[:, None], 0)
        score = a.T @ (w * (r - eps[:, 0]))
        delta = np.linalg.solve(H, score)
        hist.append(
            dict(
                step=k,
                before=t,
                after=t + delta,
                score=np.linalg.norm(score),
                update=np.linalg.norm(delta),
                eps_epochs=ee,
            )
        )
        save(partial, record)
        print(s, name, "score at step", k, hist[-1]["score"], flush=True)
        t = t + delta
    # All variants use the same full horizon. Extra fit measures the terminal score only.
    record["min_index"] = int(np.argmin([h["score"] for h in hist]))
    save(path, record)
    partial.unlink(missing_ok=True)
    cache.unlink(missing_ok=True)


def evaluate(args, s):
    torch.set_num_threads(1)
    b = args.base
    _, _, x, d, y, _, _ = source(b, s)
    _, xx, dd, yy = hvac.load(b / "code/runs/pending_test")
    reference = read(b / f"references/seed{s}.json")
    if reference["parameter_order"] != NAMES:
        raise ValueError("reference order mismatch")
    ref = np.array(reference["theta"])
    pairs = pd.read_csv(b / "pending/validation/pairs.csv.gz")
    design = pairs[["dQ_J"] + [f"dX{i}_J" for i in range(1, 7)]].to_numpy()

    def ab(t):
        diff = pairs.dY_K - design @ t
        return np.sqrt(np.mean(diff**2)), np.sqrt(
            np.mean(diff.groupby([pairs.environment, pairs.pair]).cumsum() ** 2)
        )

    old = pd.read_csv(b / f"pending/{s}.csv", float_precision="round_trip")
    for _, r in old.iterrows():
        if (
            r.seed != s
            or r.rows != len(y)
            or not np.allclose(
                ab(r[NAMES].to_numpy(float)),
                [r[METRICS[2]], r[METRICS[3]]],
                rtol=1e-6,
                atol=1e-9,
            )
        ):
            raise ValueError("original A/B check failed")
    archived = pd.read_csv(HERE / "historical_hvac.csv", float_precision="round_trip")
    rows = archived[archived.seed == s].set_index("parameter").loc[NAMES]
    np.testing.assert_allclose(rows.reference_K_J, ref, rtol=1e-9, atol=1e-16)
    candidates = {"historical_dml": rows.estimate_K_J.to_numpy()}
    for name in CASES:
        obj = read(args.out / "raw" / f"{s}-{name}.json")
        for key, idx in [("fixed", -1), ("minscore", obj["min_index"])]:
            candidates[name + "_" + key] = np.array(obj["history"][idx]["before"])
    records = []
    memo = {}
    for method, t in candidates.items():
        if t.tobytes() not in memo:
            bg = HistGradientBoostingRegressor(
                early_stopping=False, random_state=s
            ).fit(x, y - d @ t)
            memo[t.tobytes()] = [
                100 * np.linalg.norm(t - ref) / np.linalg.norm(ref),
                np.sqrt(np.mean((yy - dd @ t - bg.predict(xx)) ** 2)),
                *ab(t),
            ]
        records.append(
            dict(
                seed=s,
                method=method,
                rows=len(y),
                **dict(zip(NAMES, t)),
                **dict(zip(METRICS, memo[t.tobytes()])),
            )
        )
    save(args.out / f"eval-{s}.json", records)


def report(args, seeds):
    frames = []
    logs = []
    raw = args.out / "raw"
    for s in seeds:
        frames.extend(
            [
                pd.read_csv(args.base / f"pending/{s}.csv"),
                pd.DataFrame(read(args.out / f"eval-{s}.json")),
            ]
        )
        for name in CASES:
            obj = read(raw / f"{s}-{name}.json")
            for h in obj["history"]:
                logs.append(
                    dict(
                        seed=s,
                        case=name,
                        min_index=obj["min_index"],
                        g_epochs=obj["g_epochs"],
                        condition=obj["condition"],
                        **h,
                    )
                )
    df = pd.concat(frames, ignore_index=True)
    if (
        df.duplicated(["seed", "method"]).any()
        or not np.isfinite(df[METRICS]).all().all()
        or not (df.groupby("method").size() == len(seeds)).all()
    ):
        raise ValueError("unpaired results")
    df.to_csv(args.out / "comparison.csv", index=False)
    df.groupby("method")[METRICS].agg(["mean", "median"]).to_csv(
        args.out / "summary.csv"
    )
    pd.DataFrame(logs).to_csv(args.out / "iterations.csv", index=False)
    rows = []
    for m in METRICS:
        tab = df.pivot(index="seed", columns="method", values=m)
        for rule in ("fixed", "minscore"):
            for left, right in [
                ("mlp361", "mlp3"),
                ("transformer361", "transformer3"),
                ("transformer361", "mlp361"),
                ("transformer361", "transformer361_cf"),
            ]:
                a = left + "_" + rule
                b = right + "_" + rule
                diff = tab[a] - tab[b]
                rows.append(
                    dict(
                        metric=m,
                        left=a,
                        right=b,
                        mean_delta=diff.mean(),
                        median_delta=diff.median(),
                        left_wins=int((diff < 0).sum()),
                        **{str(s): diff[s] for s in seeds},
                    )
                )
    pd.DataFrame(rows).to_csv(args.out / "contrasts.csv", index=False)


def fingerprint(args, seeds):
    b = args.base
    files = [
        Path(__file__),
        HERE / "historical_hvac.csv",
        EXP / "hvac.py",
        b / "pending/validation/pairs.csv.gz",
    ]
    files.extend(
        EXP / "hvac_dt5/code/src/stage2" / f for f in ["dml.py", "cold_refit.py"]
    )
    for s in seeds:
        files += [
            b / f"pending/{s}.csv",
            b / f"references/seed{s}.json",
            b / f"code/configs/seed{s}/dml.json",
        ]
    for s in [*seeds, "_test"]:
        r = b / f"code/runs/pending{s}"
        files.extend([r / "config.yaml", r / "manifest.json", r / "integration.json"])
        for u in read(r / "config.yaml")["trajectories"]:
            files.append(r / "raw" / u["id"] / "intervals.csv.gz")
            if s != "_test":
                files.append(r / "raw" / u["id"] / "observations.csv.gz")
    sha = hashlib.sha256()
    for f in files:
        with f.open("rb") as h:
            for buf in iter(lambda: h.read(1048576), b""):
                sha.update(buf)
    import sklearn

    return dict(
        seeds=seeds,
        cases=CASES,
        smoke=args.smoke,
        sha=sha.hexdigest(),
        torch=str(torch.__version__),
        device=DEVICE,
        numpy=np.__version__,
        sklearn=sklearn.__version__,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("base", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--plan", action="store_true")
    args = p.parse_args()
    seeds = SEEDS[:1] if args.smoke else SEEDS
    if args.workers < 1 or args.base.resolve() in [
        args.out.resolve(),
        *args.out.resolve().parents,
    ]:
        raise ValueError("invalid workers or output")
    plan = fingerprint(args, seeds)
    raw = args.out / "raw"
    marker = args.out / "plan.json"
    if marker.exists() and read(marker) != plan:
        raise ValueError("HVAC inputs or code changed. Set a new HISTORY_OUT")
    todo = [
        (s, c) for c in CASES for s in seeds if not (raw / f"{s}-{c}.json").exists()
    ]
    print("HVAC", len(seeds) * len(CASES), "fits, pending", len(todo), flush=True)
    if args.plan:
        return
    if DEVICE.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    args.out.mkdir(parents=True, exist_ok=True)
    lock = (args.out / "history.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if not marker.exists() and any(
        q.name != "history.lock" for q in args.out.iterdir()
    ):
        raise ValueError("use fresh HISTORY_OUT")
    save(marker, plan)
    raw.mkdir(exist_ok=True)
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn")) as pool:
        jobs = {pool.submit(train_case, args, s, c): (s, c) for s, c in todo}
        for f in as_completed(jobs):
            f.result()
            print("HVAC fitted", jobs[f], flush=True)
        for f in as_completed(
            [
                pool.submit(evaluate, args, s)
                for s in seeds
                if not (args.out / f"eval-{s}.json").exists()
            ]
        ):
            f.result()
    report(args, seeds)
    print("HVAC finished", args.out, flush=True)


if __name__ == "__main__":
    main()
