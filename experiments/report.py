"""Aggregate completed paired runs. No estimates are removed for boundary hits."""

from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import norm
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def w2(z):
    z = np.sort(np.asarray(z))
    if not len(z) or not np.isfinite(z).all():
        return np.nan
    weights = -np.diff(norm.pdf(norm.ppf(np.arange(len(z) + 1) / len(z))))
    return np.sqrt(max(0, 1 + np.mean(z * z) - 2 * z @ weights))


def report(out):
    rows, trace = [], []
    for fn, c, rep in json.loads((out / "manifest.json").read_text())["jobs"]:
        data = json.loads((out / "raw" / fn).read_text())
        assert data["case"] == c and data["rep"] == rep
        for result in data["results"]:
            est = result.pop("theta")
            se = result.pop("se", [np.nan] * len(est))
            for step in result.pop("history", []):
                trace.append(dict(**c, rep=rep, method=result["method"], **step))
            for j, (x, t, s) in enumerate(zip(est, data["truth"], se), 1):
                rows.append(
                    dict(
                        **c,
                        rep=rep,
                        parameter=j,
                        estimate=x,
                        truth=t,
                        error=x - t,
                        se=s,
                        **result,
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(out / "estimates.csv", index=False)
    history = pd.DataFrame(trace)
    history.to_csv(out / "iterations.csv", index=False)
    keys = list(c) + ["parameter", "method"]
    metrics = []
    for vals, q in df.groupby(keys, dropna=False):
        e = q.error.to_numpy()
        t = q.truth.iloc[0]
        sd = q.error.std()
        rmse = np.mean(e**2) ** 0.5
        z = e / sd if sd > 0 else np.full_like(e, np.nan)
        valid = (q.se > 0).all()
        zs = e / q.se.to_numpy() if valid else None
        metrics.append(
            dict(
                zip(keys, vals),
                completed=len(e),
                bias=e.mean(),
                rmse=rmse,
                relative_bias_pct=100 * e.mean() / abs(t),
                relative_rmse_pct=100 * rmse / abs(t),
                empirical_sd=sd,
                mean_se=q.se.mean(),
                coverage=np.mean(abs(zs) <= 1.96) if valid else None,
                w2_mc=w2(z),
                w2_centered=w2(z - z.mean()),
                w2_se=w2(zs) if valid else None,
                boundary_rate=q.boundary.mean(),
                success_rate=q.success.mean(),
                **{
                    v: q[v].mean()
                    for v in ("min_eig", "score", "g_rmse", "mean_gap", "ever_clipped")
                },
            )
        )
    summary = pd.DataFrame(metrics)
    summary.to_csv(out / "summary.csv", index=False)
    for g, q in summary.groupby("group"):
        q.to_csv(out / f"{g}.csv", index=False)
    # Paired MSE difference and Monte Carlo SE with full-sample refitting as reference.
    pairkeys = list(c) + ["parameter", "rep"]
    base = df[df.method == "full"][pairkeys + ["error"]].rename(
        columns={"error": "base"}
    )
    pair = df.merge(base, on=pairkeys, validate="many_to_one")
    pair["delta_mse"] = pair.error**2 - pair.base**2
    pair.groupby(keys, dropna=False).delta_mse.agg(
        ["mean", "sem", "count"]
    ).reset_index().to_csv(out / "paired.csv", index=False)

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(out / (name + ".pdf"))
        plt.close(fig)

    for family, q in summary[summary.group == "scalar"].groupby("g"):
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        for method, a in q.groupby("method"):
            axes[0].plot(a.n, a.relative_rmse_pct, ".-", label=method)
        axes[0].set(xlabel="N", ylabel="Relative RMSE (%)", xscale="log", yscale="log")
        axes[0].legend(fontsize=7, ncol=2)
        axes[1].axline((0, 0), slope=1, color="grey", ls="--")
        for n, a in df[
            (df.group == "scalar") & (df.g == family) & (df.method == "full")
        ].groupby("n"):
            if a.error.std() > 0:
                axes[1].scatter(
                    norm.ppf((np.arange(len(a)) + 0.5) / len(a)),
                    np.sort(a.error / a.error.std()),
                    s=8,
                    label=str(n),
                )
        axes[1].set(xlabel="Normal quantile", ylabel="Error / Monte Carlo SD")
        if axes[1].collections:
            axes[1].legend(fontsize=7)
        save(fig, "scalar_" + family)
    for n, a in history[history.group == "ablation"].groupby("n"):
        fig, axes = plt.subplots(1, 2, figsize=(9, 4))
        for method, b in a.groupby("method"):
            for ax, v in zip(axes, ["error", "score"]):
                ax.plot(b.groupby("step")[v].median(), label=method)
                ax.set(xlabel="Iteration", ylabel="Median " + v, yscale="log")
                ax.legend()
        save(fig, f"iteration_{n}")
    for group, x in [
        ("capacity", "width"),
        ("mixing", "kappa"),
        ("blocks", "L"),
        ("mesh", "h"),
        ("horizon", "n"),
    ]:
        a = summary[summary.group == group].copy()
        if a.empty:
            continue
        fig, axes = plt.subplots(1, 2, figsize=(9, 4))
        if x == "L":
            a[["method", "L"]] = a.method.str.split("_", expand=True)
            a.L = a.L.astype(float)
        for method, b in a.groupby("method"):
            b = b.sort_values(x)
            for ax, y in zip(axes, ["relative_rmse_pct", "w2_mc"]):
                if b[x].isna().all():
                    ax.axhline(b[y].iloc[0], ls="--", label=method)
                else:
                    ax.plot(b[x], b[y], ".-", label=method)
                ax.set(xscale="log", xlabel=x, ylabel=y)
                ax.legend(fontsize=7)
        save(fig, group)


if __name__ == "__main__":
    import sys

    report(Path(sys.argv[1]))
