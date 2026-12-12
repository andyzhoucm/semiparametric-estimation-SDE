"""One paired simulation per checkpoint, separate CPU and GPU worker pools."""

import os

for key in (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[key] = "1"
import argparse, json, hashlib, multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
from models import simulate
from estimators import profile
from iteration import iterative, localized

GROUPS = ("scalar", "ablation", "blocks", "mixing", "capacity", "mm", "mesh", "horizon")
CPU = {"blocks", "mixing", "capacity"}


def designs(group):
    def case(
        n=10000,
        g="B",
        kind="scalar2",
        rho=0.5,
        kappa=1.0,
        width=0,
        start=1.2,
        mult=1.0,
        h=None,
    ):
        return dict(
            group=group,
            n=n,
            g=g,
            kind=kind,
            rho=rho,
            kappa=kappa,
            width=width,
            start=start,
            h=h or 0.01 * mult * (n / 2000) ** (-0.34),
        )

    if group == "scalar":
        for n in (2000, 5000, 10000, 20000, 50000):
            for g in "ABC":
                yield case(n, g)
        for n in (2000, 10000, 20000):
            yield case(n, "A1", "scalar1")
    if group == "ablation":
        for n in (10000, 20000):
            for start in (0.6, 1.0, 1.4, 1.8, 2.2, 2.6, 3.0, 3.4):
                yield case(n, start=start)
    if group == "blocks":
        yield case(width=24)
    if group == "mixing":
        for k in (0.25, 0.5, 1.0, 2.0, 4.0, 8.0):
            yield case(width=24, kappa=k)
    if group == "capacity":
        for m in (16, 32, 64, 128, 256, 512):
            yield case(width=m)
    if group == "mm":
        for kind in ("mmA", "mmB", "mmC"):
            for rho in (0.0, 0.3, 0.6, 0.9):
                yield case(20000, "MM", kind, rho, start=None)
    if group == "mesh":
        for m in (1, 5, 10, 100):
            yield case(mult=m)
    if group == "horizon":
        for n in (2000, 5000, 10000, 20000):
            yield case(n, h=100 / n)


def run(case, rep, epochs, steps):
    group, n, width = case["group"], case["n"], case["width"]
    seed = 271828 + rep

    def sample(offset):
        return simulate(
            case["kind"],
            n,
            case["h"],
            case["rho"],
            seed + offset,
            "A" if case["kind"] == "scalar1" else case["g"],
            case["kappa"],
        )

    d = sample(0)
    truth, start, lo, hi = d.spec
    if case["start"] is not None:
        start = np.array([case["start"]])
    rows = []

    def record(name, t, ok=True, **extra):
        if not np.isfinite(t).all():
            raise FloatingPointError(name)
        rows.append(
            dict(
                method=name,
                theta=t.tolist(),
                success=bool(ok),
                boundary=bool(np.any((t <= lo + 1e-6) | (t >= hi - 1e-6))),
                **extra,
            )
        )

    def fit(name, **kwargs):
        t, info = iterative(d, start, seed, epochs, steps, width=width, **kwargs)
        record(name, t, **info)

    if group == "blocks":
        other = sample(10000)
        fit("full")
        for L in (1, 10, 50, 100, 500, n // 2) if n >= 2000 else (1, 10, n // 2):
            for mode in ("same", "independent", "own"):
                fit(f"{mode}_{L}", mode=mode, L=L, other=other)
    elif group in CPU:
        fit("full")
        fit("half", mode="same")
        fit("odd", mode="same", L=1)
        fit("neighbor", mode="neighbor")
        fit("fivefold", mode="fivefold")
    elif group == "ablation":
        from learn import joint

        fit("full")
        fit("stop", variant="stop")
        fit("frozen", variant="frozen")
        record("joint", joint(d, start, seed, epochs))
    else:
        from learn import joint

        control = "local_linear" if d.z.shape[1] == 1 else "backfit"
        for method in ("oracle", "physics", control, "series", "smd"):
            record(method, *profile(d, method))
        record("joint", joint(d, start, seed, epochs))
        record("ldml_style", *localized(d, seed, epochs))
        fit("full")
        fit("half", mode="same")
    return dict(case=case, rep=rep, seed=seed, truth=truth.tolist(), results=rows)


def init(device, slots):
    os.environ["DEVICE"] = device
    if device == "cuda":
        import torch

        torch.cuda.set_device(slots.get())


def atomic(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, allow_nan=False, indent=1))
    tmp.replace(path)


def task(path, c, r, epochs, steps):
    atomic(path, run(c, r, epochs, steps))
    return path.name


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--groups", nargs="+", choices=GROUPS, default=GROUPS)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--reps", type=int, choices=range(1, 101))
    p.add_argument("--plan", action="store_true")
    a = p.parse_args()
    epochs, steps = (2, 2) if a.smoke else (100, 10)
    jobs = []
    for group in dict.fromkeys(a.groups):
        count = a.reps or (
            2 if a.smoke else {"scalar": 100, "ablation": 30}.get(group, 50)
        )
        for i, c in enumerate(designs(group)):
            if a.smoke:
                if i:
                    break
                c.update(n=400, h=0.02)
            for r in range(count):
                jobs.append(
                    (a.out / "raw" / f"{group}-{i:02}-{r:03}.json", c, r, epochs, steps)
                )
    print("Planned paired simulations:", len(jobs), flush=True)
    if a.plan:
        return
    device = os.getenv("DEVICE", "cpu" if a.smoke else "cuda")
    ngpu = 0
    if any(c["group"] not in CPU for _, c, *_ in jobs):
        import torch

        if device == "cuda":
            ngpu = torch.cuda.device_count()
            if not ngpu:
                raise RuntimeError(
                    "CUDA unavailable. Use the CUDA training environment."
                )
    workers = int(os.getenv("GPU_WORKERS", max(1, ngpu) * 4 if ngpu else 2))
    cpus = int(os.getenv("CPU_WORKERS", 2 if a.smoke else 8))
    a.out.mkdir(exist_ok=True, parents=True)
    (a.out / "raw").mkdir(exist_ok=True)
    import fcntl

    lock = (a.out / "run.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    digest = hashlib.sha256()
    for src in sorted(Path(__file__).parent.glob("*.py")):
        digest.update(src.read_bytes())
    manifest = dict(
        source=digest.hexdigest(),
        device=device,
        epochs=epochs,
        steps=steps,
        jobs=[[path.name, c, r] for path, c, r, *_ in jobs],
    )
    m = a.out / "manifest.json"
    if m.exists() and json.loads(m.read_text()) != manifest:
        raise RuntimeError("Changed code or plan. Choose a fresh OUT.")
    atomic(m, manifest)
    ctx = mp.get_context("spawn")
    slots = ctx.Queue()
    if ngpu:
        for i in range(workers):
            slots.put(i % ngpu)
    errors = []
    with ProcessPoolExecutor(
        cpus, mp_context=ctx, initializer=init, initargs=("cpu", 0)
    ) as cpu, ProcessPoolExecutor(
        workers, mp_context=ctx, initializer=init, initargs=(device, slots)
    ) as gpu:
        pending = {}
        for job in jobs:
            path, c = job[:2]
            if path.exists():
                json.loads(path.read_text())
                continue
            pool = cpu if c["group"] in CPU else gpu
            pending[pool.submit(task, *job)] = path
        print(
            "Remaining:",
            len(pending),
            "workers (neural, CPU):",
            workers,
            cpus,
            flush=True,
        )
        for i, f in enumerate(as_completed(pending), 1):
            try:
                print(i, len(pending), f.result(), flush=True)
            except Exception as e:
                import traceback

                traceback.print_exc()
                errors.append([pending[f].name, repr(e)])
    atomic(a.out / "failures.json", errors)
    if errors:
        raise RuntimeError(f"{len(errors)} incomplete jobs. See failures.json")
    from report import report

    report(a.out)


if __name__ == "__main__":
    main()
