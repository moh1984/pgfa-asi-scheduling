"""E2 v2: exact per-model load targeting, controlled NVIDIA-vs-XPU skew, scarcity term fixed.
Pre-declared settings (chosen on validation seeds 900-902): beta=1.0, margin=0, alpha=0 for E2.
Main: load 0.9, skew in {0, 0.15, 0.30}, test seeds 0-9.
Ablation and sensitivity: load 0.9, skew 0.15, seeds 0-9."""
import sys, json, time
import numpy as np
from run_asi import setup
from exp_dynamic import MixPredictor, simulate
from core import RANDOM, BESTFIT, DOTPROD, GPUPACK, GPUCLUST, FGD, LAVA, ASIRANK, PGFA
from asi_synth import TYPES

PG = dict(beta=1.0, alpha=0.0, spill="predictive", spill_margin=0.0)
MAIN = [("Random-Fit", RANDOM, {}), ("Best-Fit", BESTFIT, {}), ("Dot-Product", DOTPROD, {}),
        ("GPU-Packing", GPUPACK, {}), ("GPU-Clustering", GPUCLUST, {}), ("FGD", FGD, {}),
        ("LAVA-style", LAVA, {}), ("ASI-Rank", ASIRANK, {}),
        ("FGD + reactive spill", FGD, dict(spill="reactive")), ("PGFA", PGFA, PG)]
ABL = [("PGFA: placement only (beta=0, no spill)", PGFA, dict(beta=0.0, alpha=0.0)),
       ("PGFA: placement + lifetime (no spill)", PGFA, dict(beta=1.0, alpha=0.0)),
       ("PGFA: reactive spill", PGFA, dict(beta=1.0, alpha=0.0, spill="reactive")),
       ("PGFA: predictive spill, no pressure filter", PGFA, dict(PG, no_pressure=True)),
       ("PGFA: constant runtime estimate", PGFA, dict(PG, naive_pred=True)),
       ("PGFA: oracle runtimes", PGFA, dict(PG, oracle_life=True)),
       ("PGFA: + scarcity alpha=0.25", PGFA, dict(PG, alpha=0.25)),
       ("PGFA (full)", PGFA, PG)]
SENS = [("Best-Fit", BESTFIT, {}), ("FGD", FGD, {}), ("LAVA-style", LAVA, {}), ("ASI-Rank", ASIRANK, {}),
        ("FGD + reactive spill", FGD, dict(spill="reactive")), ("PGFA", PGFA, PG)]
OUT = "results_v2/asi.jsonl"


def go(suite, seeds, load, phi, skew, tag, kappa=1.25):
    for seed in seeds:
        fleet, hist, sim, cat, p_hist, tidx, htidx, dm = setup(seed, load, phi=phi, skew=skew)
        med = float(np.median(hist.dur_h))
        for name, pol, kw in suite:
            kw = dict(kw)
            s_use = sim
            if kw.pop("naive_pred", False):
                s_use = sim.copy(); s_use["pred_h"] = med
            nop = kw.pop("no_pressure", False)
            t0 = time.time()
            mp = MixPredictor(cat.K, htidx, hist.arrival_h.values)
            res, _ = simulate(pol, fleet, len(TYPES), s_use, cat, p_hist, tidx, mixpred=mp, seed=seed,
                              kappa_cross=kappa, no_pressure=nop, **kw)
            res.update(name=name, load=load, phi=phi, skew=skew, kappa=kappa, seed=seed, suite=tag,
                       secs=time.time() - t0, **{"dp_" + k: float(v) for k, v in dm.items()})
            with open(OUT, "a") as f:
                f.write(json.dumps(res) + "\n")
            print(tag, load, phi, skew, kappa, seed, name, f"good={res['goodput']:.0f} drop={res['drop_gpu_rate']:.4f} t={res['secs']:.0f}s", flush=True)


if __name__ == "__main__":
    part = sys.argv[1]
    S = range(10)
    if part == "main":
        for sk in (0.0, 0.15, 0.30):
            go(MAIN, S, 0.9, 0.4, sk, "main")
    elif part == "rest":
        go(ABL, S, 0.9, 0.4, 0.15, "abl")
        for L in (0.8, 1.0):
            go(SENS, S, L, 0.4, 0.15, "load")
        for ph in (0.0, 0.2, 0.6):
            go(SENS[-2:], S, 0.9, ph, 0.15, "phi")
        go(SENS[-2:], S, 0.9, 0.4, 0.15, "kappa", kappa=1.5)
