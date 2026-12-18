"""Generate all manuscript figures from the result files in results_v2/.

Usage:  python3 figures/make_figures.py               (from simulator/)
        python3 figures/make_figures.py --registered  (Figs. 4-5 from the registered analysis)
Output: figures/fig1_pgfa_overview.{png,pdf} ... fig6_e2_skew.{png,pdf}
Every number plotted is read from results_v2/ (and results_corrected/ for Figs. 4-5);
nothing is typed in by hand.

By default Figs. 4 and 5 are then redrawn by make_figures_corrected.py from the corrected runs
(results_corrected/), so the output matches the paper. --registered keeps the versions drawn
from the registered analysis, which used the leaky runtime predictor (see CORRECTED_ANALYSIS.md).
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results_v2"
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from stats_v2 import boot_ci  # noqa: E402

# ---------------------------------------------------------------- style
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"
# categorical slots in fixed order; colour follows the entity in every figure
C = {"FGD-T": "#2a78d6", "PGFA": "#eb6834", "Best-Fit": "#1baf7a", "LAVA-style": "#eda100",
     "FGD-R": "#e87ba4", "PGFA-L": "#008300", "FGD-R + reactive spill": "#6250d6"}
MARK = {"FGD-T": "o", "PGFA": "s", "Best-Fit": "^", "LAVA-style": "D", "FGD-R": "v", "PGFA-L": "P",
        "FGD-R + reactive spill": "X"}
plt.rcParams.update({
    "font.family": "Liberation Sans", "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 7.8,
    "axes.edgecolor": MUTED, "axes.linewidth": 0.6, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
    "pdf.fonttype": 42, "lines.linewidth": 1.6,
    "mathtext.fontset": "custom", "mathtext.rm": "Liberation Sans", "mathtext.it": "Liberation Sans:italic", "mathtext.bf": "Liberation Sans:bold",
})


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}")
    plt.close(fig)
    print("wrote", name)


def panel(ax, letter):
    ax.text(-0.02, 1.05, f"({letter})", transform=ax.transAxes, fontsize=9.5, fontweight="bold", va="bottom", ha="right")


# ---------------------------------------------------------------- Fig 1: overview diagram
def fig1():
    fig, ax = plt.subplots(figsize=(6.6, 3.4))
    ax.set_xlim(0, 100); ax.set_ylim(-3, 50); ax.axis("off")

    def box(x, y, w, h, title, body, fc="#f4f3f0", ec=MUTED, bold=False, tsz=8.3, bsz=7.0, boff=6.0):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2",
                                    fc=fc, ec=ec, lw=1.4 if bold else 0.9))
        ax.text(x + w / 2, y + h - 1.8, title, ha="center", va="top", fontsize=tsz, fontweight="bold")
        ax.text(x + w / 2, y + h - boff, body, ha="center", va="top", fontsize=bsz, color=INK2, linespacing=1.3)

    def arrow(p, q, label=None, dy=0.8, color=INK2, ls="-"):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=9, lw=0.9, color=color,
                                     shrinkA=1, shrinkB=1, linestyle=ls))
        if label:
            ax.text((p[0] + q[0]) / 2, max(p[1], q[1]) + dy, label, ha="center", va="bottom", fontsize=6.8,
                    color=INK2, style="italic")

    def seg(p, q):
        ax.plot([p[0], q[0]], [p[1], q[1]], color=MUTED, lw=0.9, ls=(0, (3, 2)))

    box(1, 30, 19, 18, "History window", "pods first seen on\nday 1 (ASI) or in the\nhistory days (E2)", boff=7.0)
    box(24, 37.5, 25, 11.5, "Runtime predictor", "gradient boosting on\nlog-runtime → $\\hat{L}_k$", bsz=6.8, boff=5.4)
    box(24, 24.5, 25, 11.5, "Mix forecast $\\hat{M}_t$", "0.4 seasonal + 0.4 EWMA\n+ 0.2 queue, refreshed hourly", bsz=6.8, boff=5.4)
    box(1, 3, 19, 17, "Arrivals → FIFO\nqueue", "backfill; dropped\nafter 4 h patience", boff=8.6)
    box(53, 24, 23, 24.5, "Placement score", "PGFA: ΔF + β·lifetime\n+ α·scarcity + ε·packing\n\nPGFA-L: lifetime class,\nbest fit; ΔF tie-break only",
        fc="#fbe8df", ec=C["PGFA"], bold=True, boff=6.4)
    box(53, 1, 23, 18, "Substitution rule", "spill if $\\hat{W}_k$ > (κ−1)·$\\hat{L}_k$\nor wait > patience; only\nto models with $\\pi_t$ < 1",
        fc="#fbe8df", ec=C["PGFA"], bold=True, boff=6.4)
    box(85, 13, 14, 26, "Cluster\nstate", "free CPU/GPU\nper node and\nGPU; predicted\nend times $\\hat{R}_n$", boff=9.5, bsz=6.8)

    arrow((20, 42), (24, 43)); arrow((20, 35), (24, 30.5))
    arrow((49, 43), (53, 42), "$\\hat{L}_k$"); arrow((49, 30.5), (53, 31), "$\\hat{M}_t$")
    arrow((20, 12), (53, 25.2))
    ax.text(34.5, 19.6, "next task k", rotation=21, fontsize=6.8, color=INK2, style="italic", ha="center")
    arrow((76, 36), (85, 36))
    ax.text(80.5, 34.8, "place\non n*", ha="center", va="top", fontsize=6.4, color=INK2, style="italic")
    arrow((64.5, 24), (64.5, 19))
    ax.text(65.5, 21.5, "no feasible node", fontsize=6.8, color=INK2, style="italic", va="center")
    arrow((76, 16), (85, 16))
    ax.text(80.5, 14.8, "place on\nalt. model", ha="center", va="top", fontsize=6.4, color=INK2, style="italic")
    seg((92, 13), (92, 5))
    arrow((92, 5), (76, 5), color=MUTED, ls=(0, (3, 2)))
    ax.text(86.5, 3.8, "$Q,\\Phi,\\hat{R},\\pi$ per model", fontsize=6.6, color=MUTED, ha="center", va="top")
    seg((92, 39), (92, 47))
    arrow((92, 47), (76, 47), color=MUTED, ls=(0, (3, 2)))
    ax.text(84, 47.8, "$\\hat{R}_n$, $F(\\hat{M})$", fontsize=6.6, color=MUTED, ha="center")
    save(fig, "fig1_pgfa_overview")


# ---------------------------------------------------------------- Fig 2: E1 gpuspec33 curves
def fig2():
    main = pd.read_json(R / "static_main.jsonl", lines=True)
    abl = pd.read_json(R / "static_abl.jsonl", lines=True)
    sel = {"FGD-T": abl[(abl.trace == "gpuspec33") & (abl.mix == "oracle")],
           "FGD-R": main[(main.trace == "gpuspec33") & (main.policy == "FGD (ATC'23)")],
           "Best-Fit": main[(main.trace == "gpuspec33") & (main.policy == "Best-Fit")],
           "PGFA": main[(main.trace == "gpuspec33") & (main.policy == "PGFA (ours)")]}
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.55))
    for nm, g in sel.items():
        x = np.array([p["arrived"] for p in g.curve.iloc[0]]) * 100
        a = np.mean([[p["alloc"] for p in c] for c in g.curve], axis=0) * 100
        f = np.mean([[p["failed_gpu_pct"] for p in c] for c in g.curve], axis=0) * 100
        kw = dict(color=C[nm], lw=2.0 if nm == "PGFA" else 1.6, zorder=3 if nm in ("PGFA", "FGD-T") else 2,
                  ls=(0, (4, 2)) if nm == "FGD-T" else "-")
        axs[0].plot(x, a, **kw); axs[1].plot(x, f, **kw)
        i = np.argmin(abs(x - 100))
        axs[0].plot(x[i], a[i], MARK[nm], color=C[nm], ms=4.5, mec="white", mew=0.6, zorder=4)
    axs[0].plot([0, 100], [0, 100], color=MUTED, lw=0.8, ls=(0, (3, 2)))
    axs[0].text(74.5, 79, "allocation\n= arrived", fontsize=6.6, color=MUTED, ha="right", va="center")
    axs[0].set(xlim=(60, 130), ylim=(60, 100), xlabel="Arrived GPU demand (% of capacity)",
               ylabel="GPU allocation (% of capacity)")
    axs[0].axvline(100, color=MUTED, lw=0.6)
    axs[1].set(xlim=(0, 130), ylim=(0, None), xlabel="Arrived GPU demand (% of capacity)",
               ylabel="Rejected GPU demand (% of capacity)")
    axs[1].axvline(100, color=MUTED, lw=0.6)
    handles = [Line2D([], [], color=C[n], marker=MARK[n], ms=4.5, mec="white", lw=1.8, label=n,
                      ls=(0, (4, 2)) if n == "FGD-T" else "-") for n in sel]
    axs[1].legend(handles=handles, loc="upper left")
    panel(axs[0], "a"); panel(axs[1], "b")
    fig.tight_layout(w_pad=2.2)
    save(fig, "fig2_e1_gpuspec33")


# ---------------------------------------------------------------- Fig 3: ASI characterization
def fig3():
    dev = pd.read_csv(R / "char_all_windows.csv")
    ho = pd.read_csv(R / "char_heldout_w120.csv")
    d = pd.concat([dev, ho], ignore_index=True)
    d["c4"] = d.cluster.str[:4]
    order = [30, 90, 120, 150]
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.6), gridspec_kw=dict(width_ratios=[1.05, 1]))
    ax = axs[0]
    rng = np.random.default_rng(3)
    for i, w in enumerate(order):
        g = d[d.window == w]
        held = w == 120
        x = i + rng.uniform(-0.12, 0.12, len(g))
        ax.scatter(x, g.occ * 100, s=26, facecolor="white" if held else INK2, edgecolor=INK, lw=0.8, zorder=3)
        ys = (g.occ * 100).values; idx = np.argsort(ys); lab = ys.copy(); last = -1e9
        for j in idx:                       # keep labels at least 0.42 pp apart
            lab[j] = max(ys[j], last + 0.42); last = lab[j]
        for xi, yl, c4 in zip(x, lab, g.c4):
            ax.text(i + 0.2, yl, c4, fontsize=6.2, color=INK2, va="center")
    ax.axhline(100, color=MUTED, lw=0.7, ls=(0, (3, 2)))
    ax.set_xticks(range(4), ["30–32", "90–92", "120–122\n(held-out)", "150–152"])
    ax.set(ylabel="Mean hourly occupancy (%)", xlabel="Window (relative days)", ylim=(94, 102.5), xlim=(-0.5, 3.7))
    ax.grid(axis="x", visible=False)
    panel(ax, "a")
    ax = axs[1]
    mixed = d[(d.nv_cap >= 0.05) & (d.nv_cap <= 0.95)].dropna(subset=["sigma_vendor"])   # both vendors >= 5% of capacity
    cols = {"1f28": C["FGD-T"], "9089": C["PGFA"], "da8d": C["Best-Fit"]}
    xpos = {30: 0, 90: 1, 120: 2, 150: 3}
    for c4, g in mixed.groupby("c4"):
        g = g.sort_values("window")
        xs = [xpos[w] for w in g.window]
        if c4 in cols:
            ax.plot(xs, g.sigma_vendor, color=cols[c4], marker="o", ms=4.5, mec="white", mew=0.6)
            off = {"1f28": 0.045, "9089": -0.045}.get(c4, 0.0)
            ax.text(xs[-1] + 0.1, g.sigma_vendor.iloc[-1] + off, c4, fontsize=7, color=INK2, va="center")
        else:
            ax.scatter(xs, g.sigma_vendor, s=30, facecolor="white", edgecolor=INK, lw=0.9, zorder=3)
            for x, y in zip(xs, g.sigma_vendor):
                ax.text(x + 0.1, y, c4, fontsize=7, color=INK2, va="center")
    ax.axhline(0, color=INK2, lw=0.8)
    for s in (0.15, 0.30):
        ax.axhline(s, color=MUTED, lw=0.6, ls=(0, (3, 2)))
        ax.text(3.65, s + 0.012, f"E2 σ = {s:.2f}", fontsize=6.4, color=MUTED, va="bottom", ha="right")
    ax.set_xticks(range(4), ["30–32", "90–92", "120–122\n(held-out)", "150–152"])
    ax.set(ylabel="Vendor skew $\\hat{\\sigma}$ (NVIDIA − 1)", xlabel="Window (relative days)", xlim=(-0.3, 3.7))
    ax.grid(axis="x", visible=False)
    panel(ax, "b")
    fig.tight_layout(w_pad=2.5)
    save(fig, "fig3_asi_characterization")


# ---------------------------------------------------------------- Fig 4: replay goodput vs FGD-T
def rel_units(d, base="FGD-T"):
    d = d.copy(); d["unit"] = d.cluster + "_w" + d.window.astype(str)
    p = d.pivot_table(index="unit", columns="name", values="goodput")
    return (p.div(p[base], axis=0) - 1) * 100


def fig4():
    dev = pd.concat([pd.read_json(R / "replay.jsonl", lines=True), pd.read_json(R / "dev_pgfal.jsonl", lines=True)])
    ho = pd.read_json(R / "e5_main.jsonl", lines=True); ho = ho[ho.seed == 0]
    pols = ["FGD-R", "Best-Fit", "LAVA-style", "PGFA", "PGFA-L"]
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.7), sharey=True)
    for ax, d, title, letter in [(axs[0], dev, "Development: 15 cluster-windows", "a"),
                                 (axs[1], ho, "Held-out: 4 clusters (pre-registered)", "b")]:
        rel = rel_units(d)
        rng = np.random.default_rng(1)
        for i, p in enumerate(pols):
            x = rel[p].dropna().values
            y = i + rng.uniform(-0.17, 0.17, len(x))
            ax.scatter(x, y, s=12, color=C[p], alpha=0.55, lw=0, zorder=2)
            lo, hi = boot_ci(x)
            ax.plot([lo, hi], [i, i], color=INK, lw=1.4, zorder=3, solid_capstyle="butt")
            ax.plot(x.mean(), i, "o", ms=5.5, color=INK, mec="white", mew=0.7, zorder=4)
            ax.text(max(hi, x.max()) + 0.12, i, f"{x.mean():+.2f}%", fontsize=7, color=INK2, va="center")
        ax.axvline(0, color=INK2, lw=0.8)
        ax.set_yticks(range(len(pols)), [p + (" (in-sample)" if (p == "PGFA-L" and letter == "a") else "") for p in pols])
        ax.set_xlabel("Goodput relative to FGD-T (%)")
        ax.set_title(title, loc="left", fontsize=8.5, color=INK)
        ax.grid(axis="y", visible=False)
        ax.set_ylim(-0.6, len(pols) - 0.4)
        panel(ax, letter)
    axs[0].invert_yaxis()
    xmax = max(a.get_xlim()[1] for a in axs) + 0.4
    for a in axs:
        a.set_xlim(None, xmax)
    fig.tight_layout(w_pad=1.5)
    save(fig, "fig4_replay_goodput")


# ---------------------------------------------------------------- Fig 5: forest plot of pre-registered decisions
def fig5():
    dec = json.load(open(R / "e5_decisions.json"))
    rows = [("H1", "PGFA-L vs LAVA-style (primary)", dec["H1"], dec["H1"]["verdict"] == "supported"),
            ("H2", "PGFA-L vs PGFA", dec["H2"], dec["H2"]["supported"])]
    lab = {"R1": "LAVA-style vs FGD-T", "R2": "Best-Fit vs FGD-T", "R3": "PGFA vs FGD-T", "R4": "FGD-T vs FGD-R",
           "R5": "LAVA-style vs PGFA", "R6": "PGFA + pred. spill vs FGD-R", "R7": "PGFA + pred. spill vs reactive spill"}
    for k, l in lab.items():
        rows.append((k, l, dec[k], dec[k]["replicated"]))
    fig, ax = plt.subplots(figsize=(6.0, 3.0))
    ax.axvspan(-0.25, 0.25, color="#efeeea", zorder=0, lw=0)
    ax.text(0, -0.85, "H1 equivalence\nmargin ±0.25%", ha="center", va="bottom", fontsize=6.4, color=MUTED)
    for i, (k, l, v, ok) in enumerate(rows):
        lo, hi = v["ci"]
        ax.plot([lo, hi], [i, i], color=INK, lw=1.4, solid_capstyle="butt")
        ax.plot(v["mean"], i, "o", ms=6, mfc=INK if ok else "white", mec=INK, mew=1.1, zorder=3)
        ax.text(2.05, i, f"{v['mean']:+.2f} [{lo:.2f}, {hi:.2f}]   {v['better']}/4", fontsize=7, va="center", color=INK2)
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_yticks(range(len(rows)), [f"{k}  {l}" for k, l, _, _ in rows])
    ax.set_ylim(len(rows) - 0.4, -1.0)
    ax.set_xlim(-0.6, 2.0)
    ax.set_xlabel("Goodput difference (%, mean and 95% bootstrap CI over 4 held-out clusters)")
    ax.grid(axis="y", visible=False)
    ax.text(2.05, -0.75, "mean [95% CI]   units better", fontsize=7, color=INK, va="center", fontweight="bold")
    h = [Line2D([], [], marker="o", ls="", mfc=INK, mec=INK, label="supported / replicated"),
         Line2D([], [], marker="o", ls="", mfc="white", mec=INK, label="not supported / not replicated")]
    ax.legend(handles=h, loc="upper right", bbox_to_anchor=(1.0, 0.97))
    save(fig, "fig5_preregistered_decisions")


# ---------------------------------------------------------------- Fig 6: E2 goodput vs skew
def fig6():
    e = pd.read_csv(R / "e2_per_seed.csv"); e = e[e.suite == "main"]
    names = {"FGD": "FGD-R", "LAVA-style": "LAVA-style", "FGD + reactive spill": "FGD-R + reactive spill", "PGFA": "PGFA"}
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.6))
    for raw, nm in names.items():
        g = e[e.name == raw].groupby("skew")
        for ax, col in [(axs[0], "goodput_k"), (axs[1], "drop_pct")]:
            m = g[col].mean(); s = g[col].std()
            ax.errorbar(m.index, m.values, yerr=s.values, color=C[nm], marker=MARK[nm], ms=4.8, mec="white",
                        mew=0.6, capsize=0, elinewidth=0.8, lw=1.7, label=nm)
    axs[0].set(xlabel="Inter-vendor skew σ (assumed)", ylabel="Goodput (k GPU-h)", xticks=[0, 0.15, 0.30])
    axs[1].set(xlabel="Inter-vendor skew σ (assumed)", ylabel="Dropped GPU demand (%)", xticks=[0, 0.15, 0.30], ylim=(0, None))
    axs[1].legend(loc="upper left")
    panel(axs[0], "a"); panel(axs[1], "b")
    fig.tight_layout(w_pad=2.2)
    save(fig, "fig6_e2_skew")


if __name__ == "__main__":
    for f in (fig1, fig2, fig3, fig4, fig5, fig6):
        f()
    if "--registered" not in sys.argv[1:]:
        import make_figures_corrected as rev   # Figs. 4-5 of the paper (corrected predictor)
        rev.fig4()
        rev.fig5()
