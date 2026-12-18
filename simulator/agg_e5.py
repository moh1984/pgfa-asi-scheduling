"""Aggregate held-out E5/E5b according to PREREG_heldout_v1.md (Sections 5-6, amendments 1-2)."""
import json
import numpy as np, pandas as pd
from agg_replay import load, paired

pd.set_option("display.width", 250)
R = "results_v2"


def rule(t, b, n_req):
    r = t[t.baseline == b].iloc[0]
    return r, (r["mean"] > 0) and (r.better >= n_req)


def verdict_h1(r, n):
    eq = (r.ci_lo >= -0.25) and (r.ci_hi <= 0.25)
    sup = (r["mean"] > 0) and (r.ci_lo > -0.10) and (r.better + r.ties >= n)
    return "supported" if sup else ("practically equivalent" if eq else "not supported")


if __name__ == "__main__":
    m = load(f"{R}/e5_main.jsonl"); m = m[m.seed == 0]
    s = load(f"{R}/e5_spill.jsonl"); s = s[s.seed == 0]
    over = m[(m.name == "FGD-T") & (m.drop_pct > 20)].unit.tolist()
    n = m.unit.nunique()
    out = {"units": sorted(m.unit.unique()), "oversubscribed": over}
    print("units", n, "oversubscribed", over)
    info = m.drop_duplicates("unit")[["unit", "servers", "gpus", "residents", "new", "new_gpu_h", "n_fixed_ok", "n_fixed_fail", "dp_r2_log", "dp_spearman"]]
    print(info.to_string()); info.to_csv(f"{R}/e5_units.csv", index=False)
    order = ["Best-Fit", "FGD-R", "FGD-T", "LAVA-style", "PGFA", "PGFA-L"]
    print(m.pivot_table(index="unit", columns="name", values="goodput").reindex(columns=order).round(0).to_string())
    summ = m.groupby("name")[["goodput", "drop_pct", "wait_mean_h", "jct_mean_h", "big_wait_h"]].mean().reindex(order)
    print(summ.round(3).to_string()); summ.to_csv(f"{R}/e5_means.csv")
    m.to_csv(f"{R}/e5_main_per_unit.csv", index=False); s.to_csv(f"{R}/e5_spill_per_unit.csv", index=False)
    tabs = {}
    for ours in ["PGFA-L", "PGFA", "LAVA-style", "Best-Fit", "FGD-T"]:
        tabs[ours] = paired(m, ours, "goodput", rel=True)
        print(f"\n{ours} goodput rel %\n", tabs[ours].round(3).to_string())
    for met, hb in [("drop_pct", False), ("wait_mean_h", False), ("big_wait_h", False), ("jct_mean_h", False)]:
        print(f"\nPGFA-L {met}\n", paired(m, "PGFA-L", met, higher_better=hb).round(4).to_string())
    # decisions
    req = int(np.ceil(0.8 * n))
    r, _ = rule(tabs["PGFA-L"], "LAVA-style", req)
    out["H1"] = dict(mean=r["mean"], ci=[r.ci_lo, r.ci_hi], better=int(r.better), ties=int(r.ties), verdict=verdict_h1(r, req))
    r, ok = rule(tabs["PGFA-L"], "PGFA", req); out["H2"] = dict(mean=r["mean"], ci=[r.ci_lo, r.ci_hi], better=int(r.better), supported=bool(ok))
    for k, (a, b) in {"R1": ("LAVA-style", "FGD-T"), "R2": ("Best-Fit", "FGD-T"), "R3": ("PGFA", "FGD-T"),
                      "R4": ("FGD-T", "FGD-R"), "R5": ("LAVA-style", "PGFA")}.items():
        r, ok = rule(tabs[a], b, req)
        out[k] = dict(cmp=f"{a} > {b}", mean=r["mean"], ci=[r.ci_lo, r.ci_hi], better=int(r.better), replicated=bool(ok))
    # E5b
    sp = {}
    for ours in ["PGFA + predictive spill", "PGFA-L + predictive spill", "LAVA-style + predictive spill"]:
        sp[ours] = paired(s, ours, "goodput", rel=True)
        print(f"\nE5b {ours} goodput rel %\n", sp[ours].round(3).to_string())
    print("\nE5b drops pp (PGFA + pred)\n", paired(s, "PGFA + predictive spill", "drop_pct", higher_better=False).round(3).to_string())
    print(s.groupby("name")[["goodput", "drop_pct", "wait_mean_h", "cross_rate"]].mean().round(4).to_string())
    print(s.pivot_table(index="unit", columns="name", values="drop_pct").round(2).to_string())
    r, ok = rule(sp["PGFA + predictive spill"], "FGD-R", req)
    out["R6"] = dict(mean=r["mean"], ci=[r.ci_lo, r.ci_hi], better=int(r.better), replicated=bool(ok))
    r = sp["PGFA + predictive spill"].set_index("baseline").loc["FGD-R + reactive spill"]
    out["R7"] = dict(mean=r["mean"], ci=[r.ci_lo, r.ci_hi], better=int(r.better), replicated=bool(r["mean"] >= 0))
    # without oversubscribed units
    if over:
        mm = m[~m.unit.isin(over)]
        print("\nwithout oversubscribed:\n", paired(mm, "PGFA-L", "goodput", rel=True).round(3).to_string())
    # pooled 19 units (descriptive; dev part in-sample)
    dev = pd.concat([load(f"{R}/replay.jsonl"), load(f"{R}/dev_pgfal.jsonl")])
    pool = pd.concat([dev, m[dev.columns.intersection(m.columns)]])
    pt = paired(pool, "PGFA-L", "goodput", rel=True)
    print("\npooled\n", pt.round(3).to_string())
    r = pt.set_index("baseline").loc["LAVA-style"]
    out["pooled_vs_LAVA"] = dict(n=int(r.n), mean=r["mean"], ci=[r.ci_lo, r.ci_hi], better=int(r.better), ties=int(r.ties), p=r.p)
    # seeds 1-2 robustness
    try:
        allm = load(f"{R}/e5_main.jsonl")
        if allm.seed.nunique() > 1:
            sm = allm.groupby(["unit", "name"]).goodput.mean().reset_index()
            sm["cluster"] = sm.unit.str[:8]; sm["window"] = 120
            print("\nseed-mean robustness\n", paired(sm, "PGFA-L", "goodput", rel=True).round(3).to_string())
            r = paired(sm, "PGFA-L", "goodput", rel=True).set_index("baseline").loc["LAVA-style"]
            out["seedmean_vs_LAVA"] = dict(seeds=int(allm.seed.nunique()), mean=r["mean"], ci=[r.ci_lo, r.ci_hi], better=int(r.better))
            print(allm.groupby(["unit", "name"]).goodput.std().unstack().round(0))
    except Exception as e:
        print("seed robustness skipped", e)
    json.dump(out, open(f"{R}/e5_decisions.json", "w"), indent=1, default=float)
    print(json.dumps(out, indent=1, default=float))
