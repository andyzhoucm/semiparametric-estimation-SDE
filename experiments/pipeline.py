"""Run collection concurrently with simulations. Train HVAC across seeds."""

import hashlib, json, os, sys, subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from queue import Queue


def call(*cmd, env=None, stdout=None):
    subprocess.run(list(map(str, cmd)), env=env, stdout=stdout, check=True)


def main():
    out = Path(sys.argv[1]).resolve()
    mode = sys.argv[2]
    device = os.environ["DEVICE"]
    if device not in ("cuda", "cpu"):
        raise ValueError("DEVICE must be cpu or cuda")
    py = sys.executable
    hw = out / "hvac"
    hv = Path("experiments/hvac.py")
    fmu = (
        Path(
            os.getenv(
                "FMU",
                "/root/boptest-simulator/testcases/bestest_air/models/wrapped.fmu",
            )
        )
        .expanduser()
        .resolve()
    )
    fpy = ["bash", "envs/fmu-python"]
    call(py, "envs/check.py", "full", *(["--cuda"] if device == "cuda" else []))
    with (out / "environment.txt").open("w") as stream:
        call(py, "-m", "pip", "freeze", stdout=stream)
    want_hvac = mode in ("all", "hvac")
    if want_hvac:
        call(*fpy, "envs/check.py", "fmu", "--fmu", fmu)
        digest = hashlib.sha256()
        for src in sorted(Path("experiments").rglob("*")):
            if src.suffix in (".py", ".json"):
                digest.update(src.read_bytes())
        signature = [digest.hexdigest(), str(fmu), device]
        stamp = hw / "signature.json"
        if not hw.exists():
            call(
                py,
                "experiments/hvac_dt5/code/prepare_suite.py",
                "--output",
                hw,
                "--fmu",
                fmu,
                "--device",
                device,
            )
            stamp.write_text(json.dumps(signature))
        if not stamp.exists() or json.loads(stamp.read_text()) != signature:
            raise ValueError("HVAC code, device or FMU changed. Choose a fresh OUT.")
    with ThreadPoolExecutor(1) as collector:
        if want_hvac:
            collection = collector.submit(call, *fpy, hv, "collect", hw)
        if mode != "hvac":
            with (out / "risk.txt").open("w") as stream:
                call(py, "check-risk.py", stdout=stream)
            call(
                py,
                "experiments/suite.py",
                out / "sde",
                *(["--smoke"] if mode == "smoke" else []),
                *sys.argv[3:],
            )
            if mode == "smoke":
                call(py, "experiments/check.py")
        if not want_hvac:
            return
        collection.result()
    seeds = json.loads((hw / "workspace_manifest.json").read_text())["seeds"]
    slots = Queue()
    if device == "cuda":
        import torch

        visible = os.getenv(
            "CUDA_VISIBLE_DEVICES", ",".join(map(str, range(torch.cuda.device_count())))
        ).split(",")
    else:
        visible = [""]
    workers = int(os.getenv("HVAC_WORKERS", min(4, len(seeds))))
    for i in range(workers):
        slots.put(visible[i % len(visible)])

    def fit(seed):
        gpu = slots.get()
        try:
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu)
            for op in ("fit", "ode", "evaluate"):
                if op == "fit" and (hw / f"pending/{seed}.json").exists():
                    continue
                if op == "evaluate" and (hw / f"pending/{seed}.csv").exists():
                    continue
                print("HVAC", seed, op, "device", gpu)
                call(py, hv, op, hw, "--seed", seed, env=env)
        finally:
            slots.put(gpu)

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(fit, seeds))
    import pandas as pd
    import matplotlib.pyplot as plt

    df = pd.concat([pd.read_csv(hw / f"pending/{s}.csv") for s in seeds])
    cols = [k for k in df if "rmse" in k or "error" in k]
    if (
        len(df) != 9 * len(seeds)
        or df[cols].isna().any().any()
        or df.duplicated(["seed", "method"]).any()
    ):
        raise ValueError("Incomplete HVAC results")
    df.to_csv(hw / "comparison.csv", index=False)
    df.groupby("method")[cols].agg(["mean", "std", "median"]).to_csv(hw / "summary.csv")
    fig, axes = plt.subplots(1, len(cols), figsize=(14, 5), sharey=True)
    for col, ax in zip(cols, axes):
        for _, q in df.groupby("seed"):
            ax.scatter(q[col], q.method, s=15)
        ax.set_xlabel(col.replace("_", "\n"))
    fig.tight_layout()
    fig.savefig(hw / "comparison.pdf")


if __name__ == "__main__":
    main()
    print("Completed:", sys.argv[1])
