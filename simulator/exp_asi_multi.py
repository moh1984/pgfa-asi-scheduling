"""E3b: static inflation pilot on five additional real ASI v2026 clusters (window days 150-152).
Inventory: first hour of the window. History (PGFA prior only): pods first seen on day 150.
Evaluation pool: pods first seen on days 151-152. Pods pinned to their observed GPU model."""
import sys, json, time
import numpy as np, pandas as pd
from core import RANDOM, BESTFIT, DOTPROD, GPUPACK, GPUCLUST, FGD, PGFA, POLICY_NAMES
from exp_asi_real import catalogue, run

from paths import ASI_WINDOWS
D = str(ASI_WINDOWS)


def load(c8):
    p = pd.read_parquet(f"{D}/pod_{c8}_w150.parquet", columns=["pod_id", "gpu_spec_public", "gpu_request", "cpu_request_cores", "t"])
    s = pd.read_parquet(f"{D}/srv_{c8}_w150.parquet")
    inv = s[s.t == 0].reset_index(drop=True)
    models = sorted(inv.gpu_spec_public.unique()); tid = {m: i for i, m in enumerate(models)}
    first = p.sort_values("t").drop_duplicates("pod_id")
    first = first[first.gpu_spec_public.isin(tid)].copy()
    first["num"] = np.where(first.gpu_request < 1, 1, np.round(first.gpu_request)).astype(int)
    first["milli"] = np.where(first.gpu_request < 1, np.round(first.gpu_request * 1000), 1000).astype(int)
    first["cpu_milli"] = np.round(first.cpu_request_cores * 1000).astype(int)
    first["mask"] = first.gpu_spec_public.map(lambda m: 1 << tid[m]).astype(np.int64)
    first["greq"] = np.where(first.num == 1, first.milli / 1000.0, first.num)
    hist = first[first.t < 24].reset_index(drop=True); pool = first[first.t >= 24].reset_index(drop=True)
    return inv, models, tid, hist, pool


if __name__ == "__main__":
    clusters = sys.argv[1].split(","); seeds = range(int(sys.argv[2])); out = sys.argv[3]
    pols = [(RANDOM, "Random-Fit", None), (BESTFIT, "Best-Fit", None), (DOTPROD, "Dot-Product", None),
            (GPUPACK, "GPU-Packing", None), (GPUCLUST, "GPU-Clustering", None), (FGD, "FGD-R", None),
            (PGFA, "FGD-T", "fgdt"), (PGFA, "PGFA", None)]
    for c8 in clusters:
        inv, models, tid, hist, pool = load(c8)
        cat, cnt, index = catalogue(pool, len(models))
        print(f"{c8}: servers={len(inv)} gpus={inv.gpu_count.sum()} models={models} hist={len(hist)} pool={len(pool)} K={cat.K}", flush=True)
        for pol, name, mode in pols:
            for s in seeds:
                t0 = time.time()
                if mode == "fgdt":
                    # FGD with packing tie-break: PGFA scorer with true mix, alpha=0 (no forecast, no scarcity)
                    r = run(PGFA, s, inv, models, tid, hist.iloc[:0], pool, cat, cnt, index, alpha=0.0, oracle_mix=True)
                else:
                    r = run(pol, s, inv, models, tid, hist, pool, cat, cnt, index)
                r.update(cluster=c8, policy=name, secs=time.time() - t0)
                with open(out, "a") as f:
                    f.write(json.dumps(r) + "\n")
                print(c8, name, s, f"final={r['final_alloc']:.4f} ff={r['first_fail']} frag={r['frag']:.3f} t={r['secs']:.0f}s", flush=True)
