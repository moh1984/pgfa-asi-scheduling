"""Figures 4 and 5 of the paper (corrected runtime predictor, results_corrected/).

Usage:  python3 figures/make_figures_corrected.py      (from simulator/; also run by make_figures.py)
Fig. 4: goodput relative to FGD-T, corrected predictor (development E4 and held-out E5, seed 0).
Fig. 5: pre-registered decisions as registered (results_v2/e5_decisions.json, open/filled grey)
        and after the correction (results_corrected/decisions_corrected.json, black). Style from make_figures.py.
"""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import make_figures as mf

RR = mf.ROOT / "results_corrected"


def fig4():
    import stats_v2
    stats_v2.RNG = np.random.default_rng(12345)   # same CIs whether run alone or after make_figures.py
    dev = pd.read_json(RR / "e4_ipcw.jsonl", lines=True)
    ho = pd.read_json(RR / "e5_ipcw.jsonl", lines=True); ho = ho[ho.seed == 0]
    pols = ["FGD-R", "Best-Fit", "LAVA-style", "PGFA", "PGFA-L"]
    fig, axs = plt.subplots(1, 2, figsize=(6.4, 2.9), sharey=True)
    for ax, d, title, letter in [(axs[0], dev, f"Development: {dev.cluster.str.cat(dev.window.astype(str)).nunique()} cluster-windows", "a"),
                                 (axs[1], ho, "Held-out: 4 clusters", "b")]:
        rel = mf.rel_units(d)
        rng = np.random.default_rng(1)
        for i, p in enumerate(pols):
            x = rel[p].dropna().values
            y = i + rng.uniform(-0.17, 0.17, len(x))
            ax.scatter(x, y, s=12, color=mf.C[p], alpha=0.55, lw=0, zorder=2)
            lo, hi = mf.boot_ci(x)
            ax.plot([lo, hi], [i, i], color=mf.INK, lw=1.4, zorder=3, solid_capstyle="butt")
            ax.plot(x.mean(), i, "o", ms=5.5, color=mf.INK, mec="white", mew=0.7, zorder=4)
            ax.text(max(hi, x.max()) + 0.12, i, f"{x.mean():+.2f}%", fontsize=8, color=mf.INK2, va="center")
        ax.axvline(0, color=mf.INK2, lw=0.8)
        ax.set_yticks(range(len(pols)), [p + (" (in-sample)" if (p == "PGFA-L" and letter == "a") else "") for p in pols])
        ax.set_xlabel("Goodput relative to FGD-T (%)")
        ax.set_title(title, loc="left", fontsize=8.5, color=mf.INK)
        ax.grid(axis="y", visible=False)
        ax.set_ylim(-0.6, len(pols) - 0.4)
        mf.panel(ax, letter)
    axs[0].invert_yaxis()
    xmax = max(a.get_xlim()[1] for a in axs) + 0.4
    for a in axs:
        a.set_xlim(None, xmax)
    fig.tight_layout(w_pad=1.5)
    mf.save(fig, "fig4_replay_goodput")


def _ok(k, v):
    if k == "H1":
        return v["verdict"] == "supported"
    return v.get("supported", v.get("replicated"))


def fig5():
    reg = json.load(open(mf.R / "e5_decisions.json"))
    cor = json.load(open(RR / "tables_corrected.json"))["e5"]["decisions"]
    lab = {"H1": "PGFA-L vs LAVA-style (primary)", "H2": "PGFA-L vs PGFA", "R1": "LAVA-style vs FGD-T",
           "R2": "Best-Fit vs FGD-T", "R3": "PGFA vs FGD-T", "R4": "FGD-T vs FGD-R", "R5": "LAVA-style vs PGFA",
           "R6": "PGFA + pred. spill vs FGD-R", "R7": "PGFA + pred. spill vs reactive spill"}
    keys = [k for k in lab if k in cor]
    fig, ax = plt.subplots(figsize=(4.0, 4.4))
    ax.axvspan(-0.25, 0.25, color="#efeeea", zorder=0, lw=0)
    ax.text(0, -0.85, "H1 equivalence\nmargin ±0.25%", ha="center", va="bottom", fontsize=7.5, color=mf.MUTED,
            zorder=4, bbox=dict(boxstyle="square,pad=0.15", fc="#efeeea", ec="none"))
    lo_all, hi_all = [], []
    for i, k in enumerate(keys):
        for v, dy, col in [(reg[k], -0.17, mf.MUTED), (cor[k], 0.17, mf.INK)]:
            lo, hi = v["ci"]; lo_all.append(lo); hi_all.append(hi)
            ax.plot([lo, hi], [i + dy, i + dy], color=col, lw=1.3, solid_capstyle="butt")
            ax.plot(v["mean"], i + dy, "o", ms=5.2, mfc=col if _ok(k, v) else "white", mec=col, mew=1.1, zorder=3)
    xr = max(2.0, max(hi_all) + 0.1)
    for i, k in enumerate(keys):
        v = cor[k]
        ax.text(xr + 0.05, i + 0.17, f"{v['mean']:+.2f} [{v['ci'][0]:.2f}, {v['ci'][1]:.2f}]  {v['better']}/4",
                fontsize=8, va="center", color=mf.INK)
        r = reg[k]
        ax.text(xr + 0.05, i - 0.17, f"{r['mean']:+.2f} [{r['ci'][0]:.2f}, {r['ci'][1]:.2f}]  {r['better']}/4",
                fontsize=8, va="center", color=mf.MUTED)
    ax.axvline(0, color=mf.INK2, lw=0.8)
    ax.set_yticks(range(len(keys)), [f"{k}  {lab[k]}" for k in keys])
    ax.set_ylim(len(keys) - 0.4, -1.0)
    ax.set_xlim(min(-0.6, min(lo_all) - 0.1), xr)
    ax.set_xlabel("Goodput difference (%, mean and 95% bootstrap CI over 4 held-out clusters)")
    ax.grid(axis="y", visible=False)
    h = [Line2D([], [], marker="o", ls="", mfc=mf.MUTED, mec=mf.MUTED, label="as registered (original predictor)"),
         Line2D([], [], marker="o", ls="", mfc=mf.INK, mec=mf.INK, label="corrected predictor (post hoc)"),
         Line2D([], [], marker="o", ls="", mfc="white", mec=mf.INK, label="open: rule not met")]
    ax.legend(handles=h, loc="upper center", bbox_to_anchor=(0.45, -0.15), ncol=2, fontsize=8)
    mf.save(fig, "fig5_preregistered_decisions")


if __name__ == "__main__":
    fig4()
    fig5()
