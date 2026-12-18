"""Numbers for the manuscript tables that use the ASI replays (E4 Tables 9-10, E4b Table 11, E5 Tables 13-14, E5b Table 15,
predictor accuracy Table 22), computed with the same functions as agg_replay.py / agg_e5.py.

    python3 tables_corrected.py registered  # the registered analysis from results_v2 (frozen predictor; sanity check)
    python3 tables_corrected.py corrected   # corrected predictor, results_corrected -> results_corrected/tables_corrected.json
Bootstrap draws use stats_v2's seeded generator; the function is re-seeded before every table so each table's
CIs do not depend on which tables were computed before it.
"""
import json, sys
import numpy as np, pandas as pd
import stats_v2
from agg_replay import load, paired
from agg_e5 import rule, verdict_h1

ORDER = ["Best-Fit", "FGD-R", "FGD-T", "LAVA-style", "PGFA", "PGFA-L"]
PLACE = ["FGD-R", "FGD-T", "LAVA-style", "PGFA", "PGFA-L"]
# development units with hourly accounting above capacity (Section 6.2: drops of 31-49% under every policy, plus 3f39 w90)
OVERSUB_E4 = ["3f39b4b6_w30", "3f39b4b6_w90", "3f39b4b6_w150", "da8d7fb8_w30"]


def reseed():
    stats_v2.RNG = np.random.default_rng(12345)


def fmt_ci(r, pct=True):
    return f"{r['mean']:+.2f} [{r['ci_lo']:.2f}, {r['ci_hi']:.2f}]".replace("-", "−").replace("+−", "−")


def oversubscribed(d):
    return [u for u in OVERSUB_E4 if u in set(d.unit)]


def e4(d):
    reseed()
    over = oversubscribed(d); keep = d[~d.unit.isin(over)]
    t9 = {}
    for nm in [n for n in ORDER if n in d.name.unique()]:
        a, k = d[d.name == nm], keep[keep.name == nm]
        t9[nm] = dict(drop_all=a.drop_pct.mean(), drop_11=k.drop_pct.mean(), wait=a.wait_mean_h.mean(),
                      jct=a.jct_mean_h.mean(), big_wait=a.big_wait_h.mean(), big_n=int(a.big_wait_h.notna().sum()))
    t10 = {}
    for ours, base in [("PGFA", "FGD-R"), ("PGFA", "FGD-T"), ("PGFA", "Best-Fit"), ("PGFA", "LAVA-style"),
                       ("LAVA-style", "Best-Fit"), ("LAVA-style", "FGD-T"), ("Best-Fit", "FGD-T"), ("FGD-R", "FGD-T"),
                       ("PGFA-L", "LAVA-style"), ("PGFA-L", "PGFA")]:
        if ours not in d.name.unique():
            continue
        out = {}
        for lab, dd in [("all", d), ("no_over", keep)]:
            reseed()
            fam = ORDER if "PGFA-L" in (ours, base) else [n for n in ORDER if n != "PGFA-L"]   # Holm family of the registered analysis
            t = paired(dd[dd.name.isin(fam)], ours, "goodput", rel=True).set_index("baseline")
            if base in t.index:
                r = t.loc[base]
                out[lab] = dict(mean=r["mean"], ci_lo=r.ci_lo, ci_hi=r.ci_hi, better=int(r.better), ties=int(r.ties), n=int(r.n),
                                p_holm=r.p_holm)
        t10[f"{ours} vs {base}"] = out
    big = d.pivot_table(index="unit", columns="name", values="big_wait_h")
    return dict(oversubscribed=over, t9=t9, t10=t10,
                big_wait_units=int(big.dropna().shape[0]),
                r2=d.drop_duplicates("unit").dp_r2_log.describe().to_dict(),
                rho=d.drop_duplicates("unit").dp_spearman.describe().to_dict())


def factorial(s, base_none=None):
    """placement x spill table from a factorial file (rows = placement)."""
    p = s.pivot_table(index="unit", columns="name", values="goodput")
    rows = {}
    for pl in PLACE:
        r = {}
        for a, b, key in [(f"{pl} + reactive spill", pl, "reactive_vs_none"), (f"{pl} + predictive spill", pl, "pred_vs_none"),
                          (f"{pl} + predictive spill", f"{pl} + reactive spill", "pred_vs_reactive")]:
            if a in p and b in p:
                reseed()
                x = (p[a] / p[b] - 1) * 100
                lo, hi = stats_v2.boot_ci(x.values)
                r[key] = dict(mean=x.mean(), ci_lo=lo, ci_hi=hi, better=int((x > 0).sum()), n=len(x))
        g = s.groupby("name")
        for sfx, key in [("", "none"), (" + reactive spill", "reactive"), (" + predictive spill", "pred")]:
            nm = pl + sfx
            if nm in g.groups:
                gg = g.get_group(nm)
                r[f"drop_{key}"] = gg.drop_pct.mean(); r[f"cross_{key}"] = gg.cross_rate.mean() * 100
                r[f"worst_drop_{key}"] = gg.drop_pct.max(); r[f"wait_{key}"] = gg.wait_mean_h.mean()
        rows[pl] = r
    # registered comparisons (R6, R7) and placement effect without spill
    extra = {}
    for a, b in [("PGFA + predictive spill", "FGD-R"), ("PGFA + predictive spill", "FGD-R + reactive spill"),
                 ("PGFA", "FGD-R"), ("LAVA-style + predictive spill", "FGD-R"), ("PGFA-L + predictive spill", "FGD-R")]:
        if a in p and b in p:
            reseed()
            x = (p[a] / p[b] - 1) * 100; lo, hi = stats_v2.boot_ci(x.values)
            extra[f"{a} vs {b}"] = dict(mean=x.mean(), ci_lo=lo, ci_hi=hi, better=int((x > 0).sum()), n=len(x))
    return dict(rows=rows, extra=extra, n_units=int(p.shape[0]))


def e5(m, s, mall=None):
    m = m[m.seed == 0]
    n = m.unit.nunique(); req = int(np.ceil(0.8 * n))
    per = m.pivot_table(index="unit", columns="name", values="goodput")
    rel = ((per.div(per["FGD-T"], axis=0) - 1) * 100).round(2)
    means = m.groupby("name")[["drop_pct", "wait_mean_h", "jct_mean_h", "big_wait_h"]].mean()
    tabs = {}
    for ours in ["PGFA-L", "PGFA", "LAVA-style", "Best-Fit", "FGD-T"]:
        reseed(); tabs[ours] = paired(m, ours, "goodput", rel=True)
    dec = {}
    r, _ = rule(tabs["PGFA-L"], "LAVA-style", req)
    dec["H1"] = dict(mean=r["mean"], ci=[r.ci_lo, r.ci_hi], better=int(r.better), ties=int(r.ties), verdict=verdict_h1(r, req))
    r, ok = rule(tabs["PGFA-L"], "PGFA", req); dec["H2"] = dict(mean=r["mean"], ci=[r.ci_lo, r.ci_hi], better=int(r.better), supported=bool(ok))
    for k, (a, b) in {"R1": ("LAVA-style", "FGD-T"), "R2": ("Best-Fit", "FGD-T"), "R3": ("PGFA", "FGD-T"),
                      "R4": ("FGD-T", "FGD-R"), "R5": ("LAVA-style", "PGFA")}.items():
        r, ok = rule(tabs[a], b, req)
        dec[k] = dict(cmp=f"{a} > {b}", mean=r["mean"], ci=[r.ci_lo, r.ci_hi], better=int(r.better), replicated=bool(ok))
    if s is not None:
        s = s[s.seed == 0]
        reseed(); sp = paired(s[s.name.isin(["FGD-R", "FGD-R + reactive spill", "PGFA + predictive spill"])],
                              "PGFA + predictive spill", "goodput", rel=True)
        r, ok = rule(sp, "FGD-R", req)
        dec["R6"] = dict(mean=r["mean"], ci=[r.ci_lo, r.ci_hi], better=int(r.better), replicated=bool(ok))
        r = sp.set_index("baseline").loc["FGD-R + reactive spill"]
        dec["R7"] = dict(mean=r["mean"], ci=[r.ci_lo, r.ci_hi], better=int(r.better), replicated=bool(r["mean"] >= 0))
    sec = {}
    for met, hb in [("drop_pct", False), ("wait_mean_h", False), ("big_wait_h", False)]:
        reseed(); t = paired(m, "PGFA-L", met, higher_better=hb).set_index("baseline").loc["LAVA-style"]
        sec[met] = dict(mean=t["mean"], ci_lo=t.ci_lo, ci_hi=t.ci_hi, better=int(t.better), ties=int(t.ties))
    out = dict(rel=rel.to_dict(), means=means.to_dict(), decisions=dec, secondary=sec,
               r2=m.drop_duplicates("unit").dp_r2_log.describe().to_dict(), rho=m.drop_duplicates("unit").dp_spearman.describe().to_dict())
    if mall is not None and mall.seed.nunique() > 1:
        sm = mall.groupby(["unit", "name"]).goodput.mean().reset_index()
        reseed(); r = paired(sm, "PGFA-L", "goodput", rel=True).set_index("baseline").loc["LAVA-style"]
        out["seedmean_vs_LAVA"] = dict(seeds=int(mall.seed.nunique()), mean=r["mean"], ci=[r.ci_lo, r.ci_hi], better=int(r.better))
        out["seed_sd_max"] = float(mall.groupby(["unit", "name"]).goodput.std().unstack().div(
            mall.groupby(["unit", "name"]).goodput.mean().unstack()).max().max() * 100)
    return out


def main(which):
    if which == "registered":
        dev = load("results_v2/replay.jsonl")
        res = dict(e4=e4(dev), e5=e5(load("results_v2/e5_main.jsonl"), load("results_v2/e5_spill.jsonl"), load("results_v2/e5_main.jsonl")))
    else:
        R = "results_corrected"
        dev = load(f"{R}/e4_ipcw.jsonl")
        e4b = pd.concat([load(f) for f in [f"{R}/e4b_factorial_ipcw.jsonl", f"{R}/e4b_factorial_ipcw_w150.jsonl"]
                         if __import__("os").path.exists(f)])
        e4b = e4b.drop_duplicates(["unit", "seed", "name"])
        mall = load(f"{R}/e5_ipcw.jsonl"); e5b = load(f"{R}/e5b_factorial_ipcw.jsonl")
        res = dict(e4=e4(dev), e4b=factorial(e4b), e5=e5(mall, e5b, mall), e5b=factorial(e5b))
        sens = {}
        for mode in ["lower", "drop"]:
            x = load(f"{R}/e5_{mode}.jsonl"); base = mall[(mall.seed == 0) & mall.name.isin(["Best-Fit", "FGD-R", "FGD-T"])]
            mm = pd.concat([x, base])
            reseed(); t = paired(mm, "PGFA-L", "goodput", rel=True).set_index("baseline")
            sens[mode] = {b: dict(mean=t.loc[b]["mean"], ci=[t.loc[b].ci_lo, t.loc[b].ci_hi], better=int(t.loc[b].better))
                          for b in ["LAVA-style", "PGFA"]}
            sens[mode]["r2_mean"] = float(x.drop_duplicates("unit").dp_r2_log.mean())
        res["e5_sensitivity"] = sens
        # pooled 19 units, PGFA-L vs LAVA-style (descriptive)
        pool = pd.concat([dev, mall[mall.seed == 0]])
        reseed(); r = paired(pool, "PGFA-L", "goodput", rel=True).set_index("baseline").loc["LAVA-style"]
        res["pooled_vs_LAVA"] = dict(n=int(r.n), mean=r["mean"], ci=[r.ci_lo, r.ci_hi], better=int(r.better), ties=int(r.ties))
        json.dump(res, open(f"{R}/tables_corrected.json", "w"), indent=1, default=float)
    print(json.dumps(res, indent=1, default=lambda v: round(float(v), 4)))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "corrected")
