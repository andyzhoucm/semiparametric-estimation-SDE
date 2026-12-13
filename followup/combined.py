"""Coordinate the original SDE runner and the matched HVAC comparison."""

import argparse, os, sys, subprocess, fcntl, zipfile, json, hashlib, signal, threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


def location(key, default):
    return Path(os.getenv(key, default)).expanduser().resolve()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan", action="store_true")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    base = location("HVAC_BASE", "/root/hvac-l2-v1/hvac")
    sde = location("SDE_OUT", "/root/sde-confirm-v1")
    history = location("HISTORY_OUT", "/root/hvac-history-v1")
    report = location("REPORT_OUT", "/root/dml-combined-v1")
    if args.smoke:
        sde, history, report = [
            u.with_name(u.name + "-smoke") for u in (sde, history, report)
        ]
    paths = (base, sde, history, report)
    if len(set(paths)) < 4 or any(a in b.parents for a in paths for b in paths):
        p.error("use four separate non-overlapping directories")
    for var in ("GPU_WORKERS", "HVAC_WORKERS"):
        if int(os.environ[var]) < 1:
            p.error(var + " must be positive")
    opts = ["--smoke"] if args.smoke else []
    commands = {
        "sde": [sys.executable, "-u", "followup/run.py", str(sde), *opts],
        "hvac": [
            sys.executable,
            "-u",
            "followup/history.py",
            str(base),
            str(history),
            "--workers",
            os.environ["HVAC_WORKERS"],
            *opts,
        ],
    }
    print("HVAC data:", base, "SDE:", sde, "HVAC result:", history, "Report:", report)
    if args.plan:
        for cmd in commands.values():
            subprocess.run(cmd + ["--plan"], check=True)
        return
    report.mkdir(exist_ok=True, parents=True)
    guard = (report / "combined.lock").open("a")
    fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
    dest = report / "dml_report.zip"
    # Preserve any pre-existing valid archive until the replacement is ready.
    children = []
    cancelled = threading.Event()

    def stop(sig, frame):
        cancelled.set()
        for child in children:
            if child.poll() is None:
                try:
                    os.killpg(child.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)

    def work(tag):
        if tag == "sde" and (sde / "run.lock").exists():
            with (sde / "run.lock").open("r") as handle:
                notified = False
                while not cancelled.is_set():
                    try:
                        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        break
                    except BlockingIOError:
                        if not notified:
                            print(
                                "Existing SDE active, waiting for its lock. HVAC can continue."
                            )
                            notified = True
                        cancelled.wait(5)
        if cancelled.is_set():
            return 1
        path = report / (tag + ".log")
        print(tag, "log:", path)
        with path.open("a") as log:
            child = subprocess.Popen(
                commands[tag],
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            children.append(child)
            if cancelled.is_set():
                stop(None, None)
            return child.wait()

    errors = []
    with ThreadPoolExecutor(2) as pool:
        jobs = {pool.submit(work, k): k for k in commands}
        for job in as_completed(jobs):
            name = jobs[job]
            status = job.result()
            print(name, "exit", status)
            if status:
                errors.append(name)
    if errors or cancelled.is_set():
        sys.exit("Incomplete, see logs and resume: " + str(errors))
    files = {}
    for folder, tag, names in [
        (sde, "sde", ["summary.csv", "decision.csv", "paired.csv", "plan.json"]),
        (
            history,
            "hvac",
            [
                "summary.csv",
                "comparison.csv",
                "iterations.csv",
                "contrasts.csv",
                "plan.json",
            ],
        ),
    ]:
        for name in names:
            files[tag + "/" + name] = folder / name
        if tag == "sde":
            paths2 = [
                folder / "raw" / f"{q['name']}-{q['seed']}.json"
                for q in json.loads((folder / "plan.json").read_text())["jobs"]
            ]
        else:
            plan = json.loads((folder / "plan.json").read_text())
            paths2 = [
                folder / "raw" / f"{s}-{k}.json"
                for s in plan["seeds"]
                for k in plan["cases"]
            ]
        if (
            len(set(paths2))
            != ({"sde": 11, "hvac": 5} if args.smoke else {"sde": 230, "hvac": 25})[tag]
        ):
            raise RuntimeError(tag + " incomplete")
        for path in paths2:
            files[tag + "/raw/" + path.name] = path
    tmp = dest.with_suffix(".tmp")
    meta = {"smoke": args.smoke, "sha256": {}}
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for key, path in files.items():
            data = path.read_bytes()
            if not data:
                raise ValueError(path)
            meta["sha256"][key] = hashlib.sha256(data).hexdigest()
            z.writestr(key, data)
        z.writestr("checksums.json", json.dumps(meta, indent=2))
    with zipfile.ZipFile(tmp) as z:
        if z.testzip() is not None:
            raise RuntimeError("archive verification failed")
    tmp.replace(dest)
    print("SMOKE ONLY" if args.smoke else "DONE", dest, dest.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
