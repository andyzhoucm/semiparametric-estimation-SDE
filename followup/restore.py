"""Verify the archived records, optionally extracting to a new report directory."""

import argparse
import json
import lzma
from pathlib import Path
from shutil import copy2

root = Path(__file__).resolve().parents[1] / "results/formal"
parser = argparse.ArgumentParser()
parser.add_argument("out", type=Path, nargs="?")
out = parser.parse_args().out
jobs = json.loads((root / "manifest.json").read_text())["jobs"]
if out:
    out.mkdir(parents=True, exist_ok=False)
    (out / "raw").mkdir()
    for filename in ["manifest.json", "failures.json"]:
        copy2(root / filename, out)
seen = set()
count = 0
with lzma.open(root / "raw.jsonl.xz", "rt") as f:
    for (name, case, rep), line in zip(jobs, f, strict=True):
        fn, obj = json.loads(line)
        if (
            fn != name
            or name in seen
            or Path(name).name != name
            or obj["case"] != case
            or obj["rep"] != rep
            or obj["seed"] != 271828 + rep
        ):
            raise ValueError(name)
        seen.add(name)
        count += sum(len(row["theta"]) for row in obj["results"])
        if out:
            (out / "raw" / fn).write_text(json.dumps(obj, allow_nan=False))
print(len(seen), "jobs,", count, "parameter estimates")
