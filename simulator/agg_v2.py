"""Aggregate v2 results into markdown tables (printed) and CSVs."""
import json, sys
import numpy as np
import pandas as pd
from stats_v2 import paired_table

pd.set_option("display.width", 250)
OUT = "results_v2"


def fmt_p(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def e1():
    rows = [json.loads(l) for l in open(f"{OUT}/static_main.jsonl")]
    def at(c, a, k):
        for x in c:
            if abs(x["arrived"] - a) < 1e-6:
                return x[k]
    d = pd.DataFrame([dict(trace=r["trace"], name=r["policy"], seed=r["seed"], final=r["final_alloc"] * 100,
                           a100=at(r["curve"], 1.0, "alloc") * 100, frag90=at(r["curve"], 0.9, "frag") * 100,
                           rej100=at(r["curve"], 1.0, "failed_gpu_pct") * 100,
                           ff=(r["first_fail"] if r["first_fail"] is not None else 1.3) * 100) for r in rows])
    d["name"] = d.name.replace({"FGD (ATC'23)": "FGD", "PGFA (ours)": "PGFA", "Dot-Product (Tetris)": "Dot-Product"})
    d.to_csv(f"{OUT}/e1_per_seed.csv", index=False)
    order = ["Random-Fit", "Best-Fit", "Dot-Product", "GPU-Packing", "GPU-Clustering", "FGD", "PGFA"]
    traces = ["default", "gpuspec33", "multigpu50", "gpushare100"]
    g = d.groupby(["trace", "name"])
    m, s = g.mean(numeric_only=True), g.std(numeric_only=True)
    print("\nE1 final allocation (mean ± sd, 20 seeds) and unallocated GPUs")
    print("| Policy | " + " | ".join(traces) + " | Unallocated GPUs (" + " / ".join(traces) + ") |")
    for p in order:
        cells = [f"{m.loc[(t, p)].final:.2f} ± {s.loc[(t, p)].final:.2f}" for t in traces]
        un = [f"{(100 - m.loc[(t, p)].final) / 100 * 6212:,.0f}" for t in traces]
        print(f"| {p} | " + " | ".join(cells) + " | " + " / ".join(un) + " |")
    print("\nE1 pre-saturation")
    for p in order:
        a, b = m.loc[("default", p)], m.loc[("gpuspec33", p)]
        print(f"| {p} | {a.a100:.2f}% | {a.frag90:.1f}% | {a.rej100:.2f}% | {b.a100:.2f}% | {b.rej100:.2f}% | {b.ff:.1f}% |")
    print("\nE1 paired PGFA - baseline, final allocation (pp)")
    res = []
    for t in traces:
        sub = d[d.trace == t]
        tab = paired_table(sub, "name", "PGFA", "final")
        tab["trace"] = t
        res.append(tab)
        for metric in ["a100", "rej100", "ff"]:
            hb = metric != "rej100"
            tt = paired_table(sub, "name", "PGFA", metric, higher_better=hb); tt["trace"] = t; tt["metric"] = metric
            tt.to_csv(f"{OUT}/e1_stats_{t}_{metric}.csv", index=False)
    R = pd.concat(res)
    R.to_csv(f"{OUT}/e1_stats_final.csv", index=False)
    print(R[R.baseline.isin(["FGD", "GPU-Packing", "Best-Fit"])].round(4).to_string())
    for t in ["gpuspec33"]:
        for metric in ["a100", "rej100", "ff"]:
            x = pd.read_csv(f"{OUT}/e1_stats_{t}_{metric}.csv")
            print(t, metric, x[x.baseline == "FGD"].round(4).to_dict("records"))
    # ablation
    ab = [json.loads(l) for l in open(f"{OUT}/static_abl.jsonl")]
    A = pd.DataFrame([dict(trace=r["trace"], name=f"abl_{r['mix']}", seed=r["seed"], final=r["final_alloc"] * 100,
                           a100=at(r["curve"], 1.0, "alloc") * 100) for r in ab])
    B = pd.concat([d[["trace", "name", "seed", "final", "a100"]], A])
    print("\nE1 ablation (mean)")
    print(B.groupby(["trace", "name"])[["final", "a100"]].mean().unstack(0).round(2).loc[["FGD", "abl_oracle", "abl_pred", "PGFA"]])
    for t in traces:
        sub = B[B.trace == t]
        x = paired_table(sub[sub.name.isin(["FGD", "abl_oracle"])], "name", "abl_oracle", "final")
        print(t, "tie-break only vs FGD", x.round(4).to_dict("records"))
    B.to_csv(f"{OUT}/e1_ablation_per_seed.csv", index=False)


def e2():
    d = pd.DataFrame([json.loads(l) for l in open(f"{OUT}/asi.jsonl")])
    d["goodput_k"] = d.goodput / 1e3
    d["drop_pct"] = d.drop_gpu_rate * 100
    d["cross_pct"] = d.cross_rate * 100
    d["frag_pct"] = d.frag * 100
    d.to_csv(f"{OUT}/e2_per_seed.csv", index=False)
    cols = ["goodput_k", "drop_pct", "wait_mean_h", "jct_mean_h", "slowdown_mean", "big_wait_h", "frag_pct", "cross_pct"]
    order = ["Random-Fit", "Best-Fit", "Dot-Product", "GPU-Packing", "GPU-Clustering", "FGD", "LAVA-style", "ASI-Rank",
             "FGD + reactive spill", "PGFA"]
    main = d[d.suite == "main"]
    for sk in sorted(main["skew"].unique()):
        x = main[main["skew"] == sk]
        m = x.groupby("name")[cols].mean().reindex(order)
        print(f"\nE2 main skew={sk} (n={x.groupby('name').size().min()} seeds)")
        for p, r in m.iterrows():
            cr = "—" if r.cross_pct == 0 else f"{r.cross_pct:.2f}%"
            print(f"| {p} | {r.goodput_k:.1f} | {r.drop_pct:.2f}% | {r.wait_mean_h:.3f} | {r.jct_mean_h:.2f} | {r.slowdown_mean:.3f} | {r.big_wait_h:.2f} | {r.frag_pct:.1f}% | {cr} |")
        print("goodput sd range", x.groupby("name").goodput_k.std().min().round(1), x.groupby("name").goodput_k.std().max().round(1))
        for metric, hb, sc in [("goodput", True, 1 / 1e3), ("drop_gpu_rate", False, 100), ("jct_mean_h", False, 1), ("slowdown_mean", False, 1), ("wait_mean_h", False, 1)]:
            t = paired_table(x, "name", "PGFA", metric, higher_better=hb, scale=sc)
            t["skew"] = sk; t["metric"] = metric
            t.to_csv(f"{OUT}/e2_stats_skew{sk}_{metric}.csv", index=False)
            sel = t[t.baseline.isin(["FGD", "FGD + reactive spill", "LAVA-style", "Best-Fit"])]
            print(metric, sel[["baseline", "mean_diff", "ci_lo", "ci_hi", "p_wilcoxon", "p_holm", "wins", "ties"]].round(4).to_dict("records"))
        rel = (m.loc["PGFA"].goodput_k / m.loc["FGD"].goodput_k - 1) * 100
        relr = (m.loc["PGFA"].goodput_k / m.loc["FGD + reactive spill"].goodput_k - 1) * 100
        print(f"rel goodput vs FGD {rel:.2f}%  vs reactive {relr:.2f}%  drop pp vs FGD {m.loc['PGFA'].drop_pct - m.loc['FGD'].drop_pct:.2f} rel {(m.loc['PGFA'].drop_pct / m.loc['FGD'].drop_pct - 1) * 100:.1f}%")
    for suite in ["abl", "load", "phi", "kappa"]:
        x = d[d.suite == suite]
        if len(x) == 0:
            continue
        print(f"\nE2 {suite}")
        print(x.groupby(["load", "phi", "skew", "kappa", "name"])[["goodput_k", "drop_pct", "jct_mean_h", "slowdown_mean", "big_wait_h", "cross_pct"]].mean().round(3).to_string())
        print(x.groupby(["load", "phi", "skew", "kappa", "name"]).size().min(), "seeds min")
        if suite == "abl":
            # add FGD at same scenario from main skew 0.15
            f = main[(main["skew"] == 0.15) & (main.name.isin(["FGD", "FGD + reactive spill"]))]
            xx = pd.concat([x, f])
            for v in x.name.unique():
                if v == "PGFA (full)":
                    continue
                t = paired_table(xx[xx.name.isin(["PGFA (full)", v])], "name", "PGFA (full)", "goodput", scale=1 / 1e3)
                print("full vs", v, t.round(3)[["mean_diff", "ci_lo", "ci_hi", "p_wilcoxon", "wins"]].to_dict("records"))
            t = paired_table(xx[xx.name.isin(["PGFA (full)", "FGD"])], "name", "PGFA (full)", "goodput", scale=1 / 1e3)
            print("full vs FGD", t.round(3)[["mean_diff", "ci_lo", "ci_hi", "p_wilcoxon", "wins"]].to_dict("records"))
        else:
            for keys, g in x.groupby(["load", "phi", "kappa"]):
                if "PGFA" in g.name.values and "FGD + reactive spill" in g.name.values:
                    t = paired_table(g, "name", "PGFA", "goodput", scale=1 / 1e3)
                    print(keys, t.round(3)[["baseline", "mean_diff", "ci_lo", "ci_hi", "p_wilcoxon", "wins"]].to_dict("records"))


if __name__ == "__main__":
    {"e1": e1, "e2": e2}[sys.argv[1]]()
