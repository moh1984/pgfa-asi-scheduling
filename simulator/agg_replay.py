"""Aggregate E4 replay: paired over cluster-windows (unit = cluster x window)."""
import json, sys
import numpy as np, pandas as pd
from stats_v2 import boot_ci, holm
from scipy import stats

pd.set_option("display.width", 250)


def load(f):
    d = pd.DataFrame([json.loads(l) for l in open(f)])
    d["unit"] = d.cluster + "_w" + d.window.astype(str)
    d["drop_pct"] = d.drop_gpu_rate * 100
    return d


def paired(d, ours, metric, rel=False, higher_better=True):
    p = d[d.name == ours].set_index("unit")[metric]
    rows = []
    for b in d.name.unique():
        if b == ours:
            continue
        q = d[d.name == b].set_index("unit")[metric]
        u = p.index.intersection(q.index)
        x = ((p[u] / q[u] - 1) * 100).values if rel else (p[u] - q[u]).values
        lo, hi = boot_ci(x)
        pw = 1.0 if np.allclose(x, 0) else stats.wilcoxon(x).pvalue
        rows.append(dict(baseline=b, n=len(x), mean=x.mean(), median=np.median(x), ci_lo=lo, ci_hi=hi,
                         better=int((x > 0).sum() if higher_better else (x < 0).sum()), ties=int((x == 0).sum()), p=pw))
    t = pd.DataFrame(rows); t["p_holm"] = holm(t.p.values)
    return t


if __name__ == "__main__":
    d = load("results_v2/replay.jsonl")
    d.to_csv("results_v2/e4_replay_per_unit.csv", index=False)
    print(d.groupby("name").size())
    info = d.drop_duplicates("unit")[["unit", "servers", "gpus", "residents", "new", "new_gpu_h", "n_fixed_ok", "n_fixed_fail", "dp_r2_log", "dp_spearman"]]
    print(info.to_string())
    print(info[["dp_r2_log", "dp_spearman"]].describe().round(3))
    for met in ["goodput", "drop_pct", "wait_mean_h", "jct_mean_h", "slowdown_mean", "big_wait_h"]:
        print("\n", met)
        print(d.pivot_table(index="unit", columns="name", values=met).round(3).to_string())
    order = ["Best-Fit", "FGD-R", "FGD-T", "LAVA-style", "PGFA"]
    summ = d.groupby("name")[["drop_pct", "wait_mean_h", "jct_mean_h", "slowdown_mean", "big_wait_h"]].mean().reindex(order)
    print("\nmeans over units\n", summ.round(3).to_string())
    for ours in ["PGFA", "LAVA-style"]:
        print(f"\n=== {ours} vs others")
        print("goodput rel %:\n", paired(d, ours, "goodput", rel=True).round(4).to_string())
        print("drop pp:\n", paired(d, ours, "drop_pct", higher_better=False).round(4).to_string())
        print("wait h:\n", paired(d, ours, "wait_mean_h", higher_better=False).round(4).to_string())
    try:
        s = load("results_v2/replay_spill.jsonl")
        s.to_csv("results_v2/e4_spill_per_unit.csv", index=False)
        print("\n=== substitution scenario (phi=0.4, kappa=1.25)")
        print(s.groupby("name")[["goodput", "drop_pct", "wait_mean_h", "jct_mean_h", "slowdown_mean", "cross_rate"]].mean().round(4))
        print(s.pivot_table(index="unit", columns="name", values="goodput").round(0).to_string())
        print(s.pivot_table(index="unit", columns="name", values="drop_pct").round(2).to_string())
        print("PGFA spill vs others, goodput rel %:\n", paired(s, "PGFA + predictive spill", "goodput", rel=True).round(4).to_string())
        print("drop pp:\n", paired(s, "PGFA + predictive spill", "drop_pct", higher_better=False).round(4).to_string())
        print("JCT:\n", paired(s, "PGFA + predictive spill", "jct_mean_h", higher_better=False).round(4).to_string())
        print("wait:\n", paired(s, "PGFA + predictive spill", "wait_mean_h", higher_better=False).round(4).to_string())
    except FileNotFoundError:
        pass
