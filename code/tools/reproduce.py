"""Rebuild the numerical exhibits from the frozen reports, without training."""

from pathlib import Path
import lzma
import hashlib, json, os, shutil, subprocess, sys, zipfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm

root = Path(__file__).resolve().parents[1]
os.chdir(root)
run = root / "build/report"
run.mkdir(exist_ok=True, parents=True)
paper = root.parent / "paper"
assets = root / "build/exhibits"
assets.mkdir(exist_ok=True)
with zipfile.ZipFile("results/confirmation/dml_report.zip") as z:
    assert set(z.namelist()) == set(json.loads(z.read("checksums.json"))["sha256"]) | {
        "checksums.json"
    }
    z.extractall(run)
shutil.copy("followup/historical_hvac.csv", run)
sources = [f"followup/{f}.py" for f in ("run", "iteration", "learn", "hybrid")] + [
    "experiments/models.py",
    "experiments/estimators.py",
]
digest = hashlib.sha256(
    b"".join(Path(f).read_bytes().replace(b"\r\n", b"\n") for f in sources)
).hexdigest()
assert digest == json.loads((run / "sde/plan.json").read_text())["code"]
with (run / "audit.log").open("w") as log:
    subprocess.run(
        [sys.executable, root / "tools/audit.py"], cwd=run, stdout=log, check=True
    )


def csv(path):
    return pd.read_csv(run / path)


rm = csv("audit/sde.csv").pivot(index="method", columns="name", values="rmse")
inf = csv("audit/inference.csv").set_index(["name", "method", "component"])
pairs = csv("audit/pairs.csv").set_index(["name", "target", "method"])
cases = {
    "hybrid": ("Tanh-20", "l2"),
    "excitation": ("Tanh-3", "full"),
    "scalarB": ("Arrhenius", "full"),
}


def rows(name, data):
    """Export the comparison and check the corresponding manuscript rows."""
    pd.DataFrame(data).to_csv(assets / (name + ".csv"), index=False, header=False)
    if name in {"blocks", "accuracy", "hvac"}:
        source = (paper / "main.tex").read_text(encoding="utf-8")
        table = source.split(r"\label{tab:" + name + "}", 1)[1]
        actual = table.split(r"\midrule", 1)[1].split(r"\bottomrule", 1)[0].strip()
        expected = "\n".join(" & ".join(map(str, row)) + r" \\" for row in data)
        if actual != expected:
            raise ValueError(f"Table {name} differs from the archived estimates")


# Every two-fold comparison uses 5,000 training intervals per regression.
lengths = [5000, 500, 100, 50, 10, 1]
block_methods = ["full"] + [
    f"{m}_{l}" for m in ("same", "own", "independent") for l in lengths
]
block_errors = {}
with lzma.open("results/formal/raw.jsonl.xz") as archive:
    for line in archive:
        key, result = json.loads(line)
        if not key.startswith("blocks-"):
            continue
        fits = {r["method"]: r["theta"][0] for r in result["results"]}
        assert result["seed"] not in block_errors
        block_errors[result["seed"]] = [
            (100 * (fits[m] / result["truth"][0] - 1)) ** 2 for m in block_methods
        ]
assert len(block_errors) == 50
loss = np.array([block_errors[k] for k in sorted(block_errors)])
idx = np.random.default_rng(97).integers(50, size=(10000, 50))
draws = np.sqrt(loss[idx].mean(axis=1))
point = np.sqrt(loss.mean(axis=0))


def contrast(a, b):
    i, j = block_methods.index(a), block_methods.index(b)
    lo, hi = np.quantile(draws[:, i] - draws[:, j], [0.025, 0.975])
    return point[i] - point[j], lo, hi


block_rmse = dict(zip(block_methods, point))
archive_stats = (
    pd.read_csv("results/analysis/paired_rmse.csv")
    .query("group=='blocks'")
    .set_index("comparator")
)
np.testing.assert_allclose(point, archive_stats.loc[block_methods, "comparator_RMSE"])
block_rows = []
for length in lengths:
    block_rows.append(
        [length, 10000 // length]
        + [f"{block_rmse[f'{key}_{length}']:.2f}" for key in ("same", "own", "independent")]
    )
rows("blocks", block_rows)
pd.DataFrame(
    [[l, *contrast(f"same_{l}", f"own_{l}")] for l in lengths],
    columns=["length", "difference", "lo", "hi"],
).to_csv(run / "audit/block_reuse.csv", index=False)
changes = [
    [a, b, *contrast(f"same_{a}", f"same_{b}")] for a, b in zip(lengths[1:], lengths)
]
pd.DataFrame(changes, columns=["shorter", "longer", "difference", "lo", "hi"]).to_csv(
    run / "audit/block_changes.csv", index=False
)


def error(m):
    return [f"{rm.loc[m,n]:.2f}" for n in cases]


methods = {
    "full": "iterative DML, no extra penalty",
    "l2": r"iterative DML, extra $L_2$ penalty",
    "physics": "Physics only",
    "series": "Series profile",
    "smd": "Sieve minimum distance",
    "backfit": "Additive backfit",
    "joint-cold-0.01-100": "Joint NN, 100 epochs",
    "joint-cold-0.01-300": "Joint NN, 300 epochs",
    "joint-cold-0.01-1000": "Joint NN, 1000 epochs",
    "joint-cold-0.01-2200": "Joint NN, 2200 epochs",
}
# Restrict the main table to feasible fits at fixed settings.
rows("accuracy", [[v, *error(k)] for k, v in methods.items()])
epochs = [100, 300, 1000, 2200]
configs = [(i, l) for i in ("cold", "physics") for l in ("0.01", "0.03")]
rows(
    "joint",
    [[i, l, e, *error(f"joint-{i}-{l}-{e}")] for i, l in configs for e in epochs],
)
pairrows = []
intervalrows = []
for n, (title, target) in cases.items():
    best = rm[n].filter(regex="^joint").idxmin()
    for m, label in [
        ("joint-cold-0.01-100", "Joint NN, 100"),
        ("joint-cold-0.01-300", "Joint NN, 300"),
        (best, "Joint NN, grid minimum"),
        ("series", "Series profile"),
        ("smd", "Sieve minimum distance"),
    ]:
        x = pairs.loc[n, target, m]
        pairrows.append(
            [
                title,
                label,
                int(x.wins),
                f"{x.delta:.3f}",
                f"$[{x.diff_lo:.3f}, {x.diff_hi:.3f}]$",
            ]
        )
    for m in ("full", "l2"):
        x = inf.loc[n, m, 1]
        intervalrows.append(
            [
                title,
                "none" if m == "full" else "$0.001$",
                *[f"{v:.2f}" for v in (x.bias, x.sd, x.meanSE)],
                round(100 * x.cover),
                f"{x.W2paper:.3f}",
                f"{x.W2student:.3f}",
            ]
        )
rows("paired", pairrows)
rows("intervals", intervalrows)
h = csv("hvac/comparison.csv")
metrics = list(h.columns[-4:])
ht = h.groupby("method")[metrics].mean()
labels = {
    "physics_ols": "Physics OLS",
    "spline_profile": "Spline profile",
    "rf_plr": "Forest partialling out",
    "mlp3_fixed": "iterative DML",
}
rows(
    "hvac",
    [
        [v, f"{ht.loc[k].iloc[0]:.2f}", *[f"{1000*a:.3f}" for a in ht.loc[k].iloc[1:]]]
        for k, v in labels.items()
    ],
)
old = pd.read_csv("results/formal/scalar.csv")
rows(
    "previous",
    [
        [
            r.g,
            r.n,
            f"{r.relative_bias_pct:.2f}",
            f"{r.relative_rmse_pct:.2f}",
            f"{old.query('g==@r.g and n==@r.n and method==\"joint\"').relative_rmse_pct.iloc[0]:.2f}",
            round(r.coverage * 100),
        ]
        for r in old.query("method=='full'").sort_values(["g", "n"]).itertuples()
    ],
)
plt.rcParams.update(
    {
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "axes.titlelocation": "left",
        "axes.titleweight": "bold",
    }
)
colors = ["#205884", "#bc5024", "#067568", "#73488B", "#232a31"]


def finish(fig, name):
    fig.savefig(
        assets / (name + ".pdf"),
        metadata={"CreationDate": None, "ModDate": None},
        bbox_inches="tight",
        pad_inches=0.05,
    )
    plt.close(fig)


fig, axs = plt.subplots(1, 3, figsize=(8.4, 3.12))
for ax, (n, (title, target)) in zip(axs, cases.items()):
    for k, (i, l) in enumerate(configs):
        start = "1.2" if i == "cold" else "Physics"
        ax.plot(
            epochs,
            [rm.loc[f"joint-{i}-{l}-{e}", n] for e in epochs],
            color=colors[k],
            marker="os^D"[k],
            ms=4,
            lw=1.5,
            label=f"{start}, {l}",
        )
    ax.axhline(
        rm.loc[target, n], ls="--", lw=1.35, color=colors[4], label="iterative DML"
    )
    ax.set_xscale("log")
    ax.set_xticks(epochs, epochs)
    ax.minorticks_off()
    ax.set_xlabel("Joint NN training epochs")
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.22)
    if n == "hybrid":
        ax.set_yscale("log")
        ax.set_yticks([2, 5, 10, 20], ["2", "5", "10", "20"])
        ax.minorticks_off()
axs[0].set_ylabel("Relative RMSE (%)")
fig.subplots_adjust(wspace=0.32, bottom=0.32)
fig.legend(
    *axs[0].get_legend_handles_labels(),
    ncol=5,
    loc="lower center",
    frameon=False,
    fontsize=8.7,
)
finish(fig, "budget")

fig, ax = plt.subplots(figsize=(5.6, 2.25), layout="constrained")
a = pd.read_csv("results/analysis/median_range.csv").query("n==20000")
for m, label, color in zip(
    ["full", "stop"], ["iterative DML", "Ignoring the nuisance derivative"], colors
):
    z = a[a.method == m]
    ax.semilogy(z.step, z.t1, "o-", ms=3, label=label, color=color)
ax.set(
    xlabel="Number of updates",
    ylabel="Median range across starts",
)
ax.legend(frameon=False, fontsize=8)
ax.grid(axis="y", alpha=0.18)
finish(fig, "diagnostics")

# Short schematic so that each observation remains individually visible.
fig, ax = plt.subplots(figsize=(6.5, 1.58), layout="constrained")
ax.set(xlim=(-3.9, 32.15), ylim=(-0.55, 4.15))
ax.axis("off")
for y, length in enumerate([1, 4, 8, 16]):
    ax.text(-0.65, y, f"L = {length}", ha="right", va="center", fontsize=10)
    for i in range(32):
        color = ("#176493", "#EDAA44")[(i // length) % 2]
        ax.add_patch(plt.Rectangle((i, y - .30), 1, .60, fc=color, ec="white", lw=.55))
for x, name, color in [(0, "Fold A", "#176493"), (7, "Fold B", "#EDAA44")]:
    ax.add_patch(plt.Rectangle((x, 3.62), .88, .43, fc=color))
    ax.text(x + 1.3, 3.83, name, va="center", fontsize=10)
ax.text(19, 3.83, "Time", va="center", fontsize=10)
ax.annotate("", xy=(32, 3.83), xytext=(22.3, 3.83),
            arrowprops=dict(arrowstyle="->", lw=1, color="#334455"))
finish(fig, "folds")

fig, ax = plt.subplots(figsize=(5.6, 2.35), layout="constrained")
for k, (m, label) in enumerate(
    [("same", "Two-fold CF"), ("own", "Same fold")]
):
    ax.plot(
        range(6),
        [block_rmse[f"{m}_{l}"] for l in lengths],
        marker="os"[k],
        lw=1.65,
        ms=4.2,
        color=colors[k],
        label=label,
    )
ax.axhline(
    block_rmse["full"], ls="--", lw=1.2, color=colors[4], label="iterative DML (No CF)"
)
ax.set_xticks(range(6), lengths)
ax.set(
    xlabel="Intervals per block (two alternating folds)",
    ylabel="Relative RMSE (%)",
    ylim=(0, 26),
)
ax.legend(frameon=False, fontsize=8, loc="upper right")
ax.grid(axis="y", alpha=0.18)
finish(fig, "blocks")

fig, axs = plt.subplots(1, 3, figsize=(8.2, 2.55), layout="constrained", sharey=True)
for ax, (n, (title, m)), color in zip(axs, cases.items(), colors):
    values = []
    for path in (run / "sde/raw").glob(n + "-*.json"):
        obj = json.loads(path.read_text())
        r = obj["rows"][m]
        values.append((r["theta"][0] - obj["truth"][0]) / r["se"][0])
    ax.plot([-2.5, 2.5], [-2.5, 2.5], "--", lw=1, color="gray")
    ax.plot(norm.ppf((np.arange(50) + 0.5) / 50), sorted(values), ".", color=color)
    ax.set(xlabel="Normal quantile", title=title)
axs[0].set_ylabel("Studentized error")
finish(fig, "quantiles")
fig, axs = plt.subplots(1, 2, figsize=(7.9, 2.65), layout="constrained")
for ax, metric, unit, title in zip(
    axs,
    [metrics[0], metrics[-1]],
    [1, 1000],
    ["Reference error (%)", "Cumulative intervention RMSE (mK)"],
):
    tab = h.pivot(index="seed", columns="method", values=metric)
    for j, (_, r) in enumerate(tab.iterrows()):
        ax.plot(unit * r[["spline_profile", "mlp3_fixed"]], [j, j], color="#adb9bf")
    for k, (m, label) in enumerate(
        [("spline_profile", "Spline profile"), ("mlp3_fixed", "iterative DML")]
    ):
        ax.scatter(
            unit * tab[m], range(5), color=colors[k], s=22, label=label, zorder=3
        )
    ax.set_yticks(range(5), tab.index.astype(str))
    ax.set_title(title)
    ax.invert_yaxis()
    ax.margins(y=0.16)
axs[0].legend(loc="lower center", bbox_to_anchor=(0.5, -0.32), frameon=False, ncol=2)
finish(fig, "building")
print("Verified 230 SDE and 25 HVAC tasks. Exhibits written to", assets)
