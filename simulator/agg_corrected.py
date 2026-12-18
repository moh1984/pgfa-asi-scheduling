"""Aggregate the corrected-predictor runs (results_corrected/). Usage: python3 agg_corrected.py [check|all]

  check  compare --predictor original runs with the registered results in results_v2 (must match exactly)
  all    corrected E4/E5 comparisons, pre-registered rules re-applied to the corrected E5/E5b runs
         (post-hoc, after correction), placement x spill decomposition, predictor sensitivity, pending tasks.
Paired CIs: percentile bootstrap over units (as in the paper) and, for E4/E4b, over clusters
(all windows of a resampled cluster stay together), because windows of one cluster are not independent.
"""
import json, os, sys
import numpy as np, pandas as pd
from agg_replay import load as _load, paired
from agg_e5 import rule, verdict_h1

pd.set_option("display.width", 250)
R = os.environ.get("PGFA_CORRECTED_RESULTS", "results_corrected")      # corrected-predictor runs
OLD = os.environ.get("PGFA_REGISTERED_RESULTS", "results_v2")  # registered analysis (frozen predictor)
PLACEMENTS = ["FGD-R", "FGD-T", "LAVA-style", "PGFA", "PGFA-L"]
OUT_LINES = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s); OUT_LINES.append(s)


def load(f, seed=None):
    if not os.path.exists(f):
        return None
    d = _load(f)
    d["pending_pct"] = d.get("pending_gpu_rate", np.nan) * 100
    return d if seed is None else d[d.seed == seed]


def cluster_boot(x, clusters, B=10000, rng=np.random.default_rng(2026)):
    x, clusters = np.asarray(x, float), np.asarray(clusters)
    uc = np.unique(clusters)
    groups = [x[clusters == c] for c in uc]
    means = np.empty(B)
    for b in range(B):
        pick = rng.integers(0, len(uc), len(uc))
        means[b] = np.concatenate([groups[i] for i in pick]).mean()
    return np.percentile(means, [2.5, 97.5])


def rel(d, a, b, metric="goodput"):
    """per-unit relative difference (%) of config a over config b, as a Series indexed by unit."""
    p = d.pivot_table(index="unit", columns="name", values=metric)
    if a not in p or b not in p:
        return None
    return ((p[a] / p[b] - 1) * 100).dropna()


def row(label, x, with_cluster=True):
    from stats_v2 import boot_ci
    lo, hi = boot_ci(x.values)
    s = f"{label:55s} {x.mean():+.2f} [{lo:+.2f}, {hi:+.2f}]  better {int((x > 0).sum())}/{len(x)}"
    rec = dict(comparison=label, n=len(x), mean=x.mean(), ci_lo=lo, ci_hi=hi, better=int((x > 0).sum()))
    if with_cluster and x.index.str.contains("_w").all():
        cl = x.index.str.split("_w").str[0]
        if len(set(cl)) < len(x):
            clo, chi = cluster_boot(x.values, cl)
            s += f"  cluster-CI [{clo:+.2f}, {chi:+.2f}]"
            rec.update(ci_cluster_lo=clo, ci_cluster_hi=chi)
    say(s)
    return rec


def check():
    say("== check: --predictor original must reproduce the registered runs")
    ok = True
    for new, old in [(f"{R}/check_original_e4.jsonl", f"{OLD}/replay.jsonl"),
                     (f"{R}/check_original_e5.jsonl", f"{OLD}/e5_main.jsonl")]:
        a, b = load(new), load(old)
        if a is None:
            say("missing", new); ok = False; continue
        m = a.merge(b, on=["unit", "seed", "name"], suffixes=("", "_old"))
        if m.empty:
            say("no overlapping records for", new); ok = False; continue
        for k in ["goodput", "drop_gpu_rate", "wait_mean_h"]:
            diff = (m[k] - m[k + "_old"]).abs().max()
            say(f"{new}: {len(m)} runs, max |{k} - registered| = {diff:.3g}")
            ok &= bool(diff < 1e-6)
    say("CHECK", "PASSED" if ok else "FAILED")
    return ok


def main_comparisons(d, label):
    say(f"\n== {label}: goodput, relative % (mean [unit CI]; better; cluster CI where clusters repeat)")
    recs = []
    for a, b in [("PGFA", "FGD-R"), ("PGFA", "FGD-T"), ("PGFA", "Best-Fit"), ("PGFA", "LAVA-style"),
                 ("LAVA-style", "FGD-T"), ("Best-Fit", "FGD-T"), ("FGD-T", "FGD-R"), ("LAVA-style", "PGFA"),
                 ("LAVA-style", "Best-Fit"), ("PGFA-L", "LAVA-style"), ("PGFA-L", "PGFA")]:
        x = rel(d, a, b)
        if x is not None and len(x):
            recs.append(dict(row(f"{a} vs {b}", x), set=label))
    return recs


def prereg(m, s, label):
    """Pre-registered decision rules (PREREG_heldout_v1.md) re-applied to corrected runs. Post hoc."""
    say(f"\n== {label}: pre-registered rules re-applied after the predictor correction (post-hoc re-analysis)")
    n = m.unit.nunique(); req = int(np.ceil(0.8 * n)); out = {}
    tabs = {o: paired(m, o, "goodput", rel=True) for o in ["PGFA-L", "PGFA", "LAVA-style", "Best-Fit", "FGD-T"]}
    r, _ = rule(tabs["PGFA-L"], "LAVA-style", req)
    out["H1"] = dict(mean=r["mean"], ci=[r.ci_lo, r.ci_hi], better=int(r.better), verdict=verdict_h1(r, req))
    r, ok = rule(tabs["PGFA-L"], "PGFA", req); out["H2"] = dict(mean=r["mean"], ci=[r.ci_lo, r.ci_hi], better=int(r.better), supported=bool(ok))
    for k, (a, b) in {"R1": ("LAVA-style", "FGD-T"), "R2": ("Best-Fit", "FGD-T"), "R3": ("PGFA", "FGD-T"),
                      "R4": ("FGD-T", "FGD-R"), "R5": ("LAVA-style", "PGFA")}.items():
        r, ok = rule(tabs[a], b, req)
        out[k] = dict(cmp=f"{a} > {b}", mean=r["mean"], ci=[r.ci_lo, r.ci_hi], better=int(r.better), replicated=bool(ok))
    if s is not None:
        sp = paired(s, "PGFA + predictive spill", "goodput", rel=True).set_index("baseline")
        if "FGD-R" in sp.index:
            r = sp.loc["FGD-R"]; out["R6"] = dict(mean=r["mean"], ci=[r.ci_lo, r.ci_hi], better=int(r.better), replicated=bool(r["mean"] > 0 and r.better >= req))
        if "FGD-R + reactive spill" in sp.index:
            r = sp.loc["FGD-R + reactive spill"]; out["R7"] = dict(mean=r["mean"], ci=[r.ci_lo, r.ci_hi], better=int(r.better), replicated=bool(r["mean"] >= 0))
    for k, v in out.items():
        say(f"{k}: {json.dumps(v, default=float)}")
    return out


def factorial(d, label):
    say(f"\n== {label}: placement x spill (goodput, relative %)")
    recs = []
    say("-- spill rule under the SAME placement")
    for p in PLACEMENTS:
        for a, b in [(f"{p} + predictive spill", f"{p} + reactive spill"),
                     (f"{p} + predictive spill", p), (f"{p} + reactive spill", p)]:
            x = rel(d, a, b)
            if x is not None and len(x):
                recs.append(dict(row(f"{a} vs {b}", x), set=label, kind="spill"))
    say("-- placement under the SAME spill rule (vs FGD-R)")
    for sfx in ["", " + reactive spill", " + predictive spill"]:
        for p in PLACEMENTS[1:]:
            x = rel(d, p + sfx, "FGD-R" + sfx)
            if x is not None and len(x):
                recs.append(dict(row(f"{p + sfx} vs FGD-R{sfx}", x), set=label, kind="placement"))
    say("-- registered comparison (R7), for reference")
    x = rel(d, "PGFA + predictive spill", "FGD-R + reactive spill")
    if x is not None:
        recs.append(dict(row("PGFA + predictive spill vs FGD-R + reactive spill", x), set=label, kind="R7"))
    return recs


def predictor_sensitivity(files, label):
    ds = {m: load(f) for m, f in files.items()}
    ds = {m: x for m, x in ds.items() if x is not None}
    if "ipcw" not in ds:
        return []
    say(f"\n== {label}: goodput change caused by the predictor (relative %, same config and unit)")
    recs = []
    base = ds["ipcw"].pivot_table(index=["unit", "seed"], columns="name", values="goodput")
    for m, x in ds.items():
        if m == "ipcw":
            continue
        other = x.pivot_table(index=["unit", "seed"], columns="name", values="goodput")
        for c in sorted(set(base.columns) & set(other.columns)):
            dlt = ((other[c] / base[c] - 1) * 100).dropna()
            if len(dlt):
                say(f"{m} vs ipcw  {c:32s} mean {dlt.mean():+.3f}%  max |.| {dlt.abs().max():.3f}%")
                recs.append(dict(set=label, predictor=m, config=c, mean=dlt.mean(), max_abs=dlt.abs().max()))
    return recs


def pending(files):
    say("\n== tasks neither started nor dropped at the horizon (% of new GPU demand), mean over units")
    rows = []
    for f in files:
        d = load(f)
        if d is not None and "pending_gpu_rate" in d:
            t = d.groupby("name")[["drop_pct", "pending_pct"]].mean()
            t["file"] = os.path.basename(f)
            rows.append(t.reset_index())
    if rows:
        t = pd.concat(rows)
        say(t.round(3).to_string(index=False))
        return t
    return None


def main():
    recs, sens = [], []
    e4 = load(f"{R}/e4_ipcw.jsonl")
    if e4 is not None:
        recs += main_comparisons(e4, f"E4 corrected ({e4.unit.nunique()} development units)")
        say("\nregistered E4 (leaky predictor), same comparisons:")
        old = pd.concat([d for d in [load(f"{OLD}/replay.jsonl"), load(f"{OLD}/dev_pgfal.jsonl")] if d is not None])
        recs += main_comparisons(old, "E4 registered")
    e5 = load(f"{R}/e5_ipcw.jsonl", seed=0)
    e5b = load(f"{R}/e5b_factorial_ipcw.jsonl", seed=0)
    decisions = {}
    if e5 is not None:
        recs += main_comparisons(e5, f"E5 corrected ({e5.unit.nunique()} held-out units, seed 0)")
        decisions["corrected"] = prereg(e5, e5b, "E5/E5b corrected")
        allm = load(f"{R}/e5_ipcw.jsonl")
        if allm.seed.nunique() > 1:
            sm = allm.groupby(["unit", "name"]).goodput.mean().reset_index()
            x = rel(sm, "PGFA-L", "LAVA-style")
            recs.append(dict(row(f"PGFA-L vs LAVA-style, mean of {allm.seed.nunique()} seeds", x), set="E5 seed-mean"))
    for f, lab in [(f"{R}/e4b_factorial_ipcw.jsonl", "E4b factorial, corrected predictor"),
                   (f"{R}/e4b_factorial_original.jsonl", "E4b factorial, registered predictor"),
                   (f"{R}/e5b_factorial_ipcw.jsonl", "E5b factorial, corrected predictor"),
                   (f"{R}/e5b_factorial_original.jsonl", "E5b factorial, registered predictor")]:
        d = load(f, seed=0)
        if d is not None:
            recs += factorial(d, lab)
    sens += predictor_sensitivity({m: f"{R}/e4_{m}.jsonl" for m in ["ipcw", "lower", "drop"]}, "E4")
    sens += predictor_sensitivity({m: f"{R}/e5_{m}.jsonl" for m in ["ipcw", "lower", "drop"]}, "E5")
    sens += predictor_sensitivity({m: f"{R}/e4b_factorial_{m}.jsonl" for m in ["ipcw", "original"]}, "E4b")
    sens += predictor_sensitivity({m: f"{R}/e5b_factorial_{m}.jsonl" for m in ["ipcw", "original"]}, "E5b")
    pend = pending(sorted(os.path.join(R, f) for f in os.listdir(R) if f.endswith(".jsonl")))
    if recs:
        pd.DataFrame(recs).to_csv(f"{R}/comparisons.csv", index=False)
    if sens:
        pd.DataFrame(sens).to_csv(f"{R}/predictor_sensitivity.csv", index=False)
    if pend is not None:
        pend.to_csv(f"{R}/pending.csv", index=False)
    json.dump(decisions, open(f"{R}/decisions_corrected.json", "w"), indent=1, default=float)
    open(f"{R}/summary.txt", "w").write("\n".join(OUT_LINES) + "\n")
    say(f"\nwritten: {R}/summary.txt, comparisons.csv, predictor_sensitivity.csv, pending.csv, decisions_corrected.json")


if __name__ == "__main__":
    os.makedirs(R, exist_ok=True)
    if len(sys.argv) > 1 and sys.argv[1] == "check":
        sys.exit(0 if check() else 1)
    main()
