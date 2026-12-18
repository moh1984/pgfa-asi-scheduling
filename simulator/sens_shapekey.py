"""Sensitivity of predictive substitution to the per-tick failure key.

The main runs put the predicted runtime rounded to 0.1 h in the key (exact_shape_key=False). This script compares
them with reruns that use the unrounded prediction (--exact-shape-key) for every predicted-substitution
configuration of E4b and E5b (corrected predictor, ipcw).

Usage:  python sens_shapekey.py        (from simulator/; writes results_corrected/shapekey_sensitivity.{csv,txt})
"""
import os
from pathlib import Path
import numpy as np
import pandas as pd
import stats_v2

RR = Path(os.environ.get("PGFA_CORRECTED_RESULTS", "results_corrected"))
PAIRS = {"E4b": ("e4b_factorial_ipcw.jsonl", ["e4b_exactkey_a.jsonl", "e4b_exactkey_b.jsonl"]),
         "E5b": ("e5b_factorial_ipcw.jsonl", ["e5b_exactkey_ipcw.jsonl"])}
PLACE = ["FGD-R", "FGD-T", "LAVA-style", "PGFA", "PGFA-L"]
METRICS = ["goodput", "drop_gpu_rate", "cross_rate", "spill_rate", "wait_mean_h"]


def load(name):
    p = RR / name
    if not p.exists():
        return pd.DataFrame()
    d = pd.read_json(p, lines=True)
    d["unit"] = d.cluster.astype(str) + "_w" + d.window.astype(str)
    return d


def rel(p, a, b):
    return ((p[a] / p[b] - 1) * 100).dropna()


def main():
    rows, lines = [], []
    for exp, (base_f, exact_fs) in PAIRS.items():
        base = load(base_f)
        exact = pd.concat([load(f) for f in exact_fs], ignore_index=True)
        if exact.empty:
            continue
        assert exact.exact_shape_key.all() and not base.exact_shape_key.any()
        # 1) per run: exact key vs rounded key, same configuration and unit
        m = base.merge(exact, on=["unit", "name", "seed"], suffixes=("_r", "_x"))
        for _, r in m.iterrows():
            rec = dict(exp=exp, unit=r.unit, name=r["name"])
            for k in METRICS:
                rec[f"{k}_rounded"], rec[f"{k}_exact"] = r[f"{k}_r"], r[f"{k}_x"]
            rec["goodput_change_pct"] = (r.goodput_x / r.goodput_r - 1) * 100
            rows.append(rec)
        ch = np.array([x["goodput_change_pct"] for x in rows if x["exp"] == exp])
        lines.append(f"== {exp}: {len(m)} predicted-substitution runs rerun with the exact key "
                     f"(of {len(base[base['name'].str.contains('predictive')])})")
        lines.append(f"goodput change, exact vs rounded key (%): mean {ch.mean():+.4f}, "
                     f"max |change| {np.abs(ch).max():.4f}, identical runs {int((ch == 0).sum())}/{len(ch)}")
        # 2) the reported comparisons, recomputed with the exact-key predictive runs
        done = set(m.unit)
        swap = pd.concat([base[~base["name"].str.contains("predictive")], exact]).query("unit in @done")
        orig = base.query("unit in @done")
        lines.append("comparison (goodput, %)                                  rounded key                exact key")
        for pl in PLACE:
            for other in [f"{pl} + reactive spill", pl]:
                a = f"{pl} + predictive spill"
                out = []
                for d in (orig, swap):
                    p = d.pivot_table(index="unit", columns="name", values="goodput")
                    x = rel(p, a, other)
                    stats_v2.RNG = np.random.default_rng(12345)
                    lo, hi = stats_v2.boot_ci(x.values)
                    out.append(f"{x.mean():+.2f} [{lo:+.2f}, {hi:+.2f}]; {int((x > 0).sum())}/{len(x)}")
                lines.append(f"{a + ' vs ' + other:56s} {out[0]:26s} {out[1]}")
        for d, lab in ((orig, "rounded"), (swap, "exact")):
            p = d.pivot_table(index="unit", columns="name", values="goodput")
            x = rel(p, "PGFA + predictive spill", "FGD-R + reactive spill")
            lines.append(f"R7-type PGFA + predictive vs FGD-R + reactive ({lab} key): {x.mean():+.2f}; {int((x > 0).sum())}/{len(x)}")
        lines.append("")
    pd.DataFrame(rows).to_csv(RR / "shapekey_sensitivity.csv", index=False)
    (RR / "shapekey_sensitivity.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
