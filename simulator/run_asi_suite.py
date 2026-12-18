"""Runs the ASI-calibrated dynamic experiment suite: main table, ablations, sensitivity."""
import sys, json, time
import numpy as np
from run_asi import setup
from exp_dynamic import MixPredictor, simulate
from core import RANDOM, BESTFIT, DOTPROD, GPUPACK, GPUCLUST, FGD, LAVA, ASIRANK, PGFA
from asi_synth import TYPES

PG = dict(beta=1.0, alpha=0.25, spill="predictive", spill_margin=0.0)
MAIN = [("Random-Fit", RANDOM, {}), ("Best-Fit", BESTFIT, {}), ("Dot-Product (Tetris)", DOTPROD, {}),
        ("GPU-Packing", GPUPACK, {}), ("GPU-Clustering", GPUCLUST, {}), ("FGD (ATC'23)", FGD, {}),
        ("LAVA-style (MLSys'25)", LAVA, {}), ("ASI-Rank (OSDI'26)", ASIRANK, {}),
        ("FGD + reactive spill", FGD, dict(spill="reactive")), ("PGFA (ours)", PGFA, PG)]
ABL = [("PGFA: placement only (beta=0, no spill)", PGFA, dict(beta=0.0, alpha=0.25)),
       ("PGFA: placement + lifetime (no spill)", PGFA, dict(beta=1.0, alpha=0.25)),
       ("PGFA: reactive spill (no wait prediction)", PGFA, dict(beta=1.0, alpha=0.25, spill="reactive")),
       ("PGFA: naive duration predictor", PGFA, dict(PG, naive_pred=True)),
       ("PGFA: oracle durations", PGFA, dict(PG, oracle_life=True)),
       ("PGFA (full)", PGFA, PG)]
SENS_POL = [("Best-Fit", BESTFIT, {}), ("FGD (ATC'23)", FGD, {}), ("LAVA-style (MLSys'25)", LAVA, {}),
            ("ASI-Rank (OSDI'26)", ASIRANK, {}), ("FGD + reactive spill", FGD, dict(spill="reactive")),
            ("PGFA (ours)", PGFA, PG)]


def go(suite, seeds, load, phi, out, kappa=1.25, tagx=""):
    for seed in seeds:
        fleet, hist, sim, cat, p_hist, tidx, htidx, dm = setup(seed, load, phi=phi)
        med = float(np.median(hist.dur_h))
        for name, pol, kw in suite:
            kw = dict(kw)
            sim_use = sim
            if kw.pop("naive_pred", False):
                sim_use = sim.copy(); sim_use["pred_h"] = med
            t0 = time.time()
            mp = MixPredictor(cat.K, htidx, hist.arrival_h.values)
            res, _ = simulate(pol, fleet, len(TYPES), sim_use, cat, p_hist, tidx, mixpred=mp, seed=seed,
                              kappa_cross=kappa, **kw)
            res.update(name=name, load=load, phi=phi, kappa=kappa, seed=seed, secs=time.time() - t0, suite=tagx,
                       **{"dp_" + k: float(v) for k, v in dm.items()})
            with open(out, "a") as f:
                f.write(json.dumps(res) + "\n")
            print(tagx, load, phi, kappa, seed, name, f"good={res['goodput']:.0f} drop={res['drop_gpu_rate']:.4f} "
                  f"jct={res['jct_mean_h']:.3f} t={res['secs']:.0f}s", flush=True)


if __name__ == "__main__":
    part = sys.argv[1]
    out = "results/asi.jsonl"
    if part == "main":
        go(MAIN, range(5), 1.0, 0.4, out, tagx="main")
    elif part == "abl":
        go(ABL, range(3), 1.0, 0.4, out, tagx="abl")
    elif part == "load":
        for L in (0.9, 1.1):
            go(SENS_POL, range(3), L, 0.4, out, tagx="load")
    elif part == "phi":
        for ph in (0.0, 0.2, 0.6):
            go(SENS_POL[-2:], range(3), 1.0, ph, out, tagx="phi")
        go(SENS_POL[-2:], range(3), 1.0, 0.4, out, kappa=1.5, tagx="kappa")
