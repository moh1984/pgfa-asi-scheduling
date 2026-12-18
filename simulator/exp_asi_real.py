"""E3 (pilot): FGD-protocol static inflation on a REAL Alibaba ASI v2026 cluster slice.

Inventory: server_hourly at t=0 (relative day 0, hour 0) of cluster 2f9611... (4,462 servers).
Task pool: distinct GPU pods first observed on relative days 1-2 (gpu_request, cpu_request_cores,
gpu_spec_public). Day-0 pods form the 'history' used only for PGFA's prior (temporal split).
Each pod is pinned to its observed GPU model (ASI reports >99% of jobs pin a model).
Memory is not in the public tables and is not modelled. Zero-GPU pods are absent from the sample.
"""
import sys, json, time
import numpy as np
import pandas as pd
from core import RANDOM, BESTFIT, DOTPROD, GPUPACK, GPUCLUST, FGD, PGFA, POLICY_NAMES, Catalogue
from cluster import Cluster
from exp_static import type_pressure

from paths import ASI_PILOT
D = str(ASI_PILOT)


def load():
    p = pd.read_parquet(f"{D}/pod.parquet",
                        columns=["pod_id", "gpu_spec_public", "gpu_request", "cpu_request_cores", "t"])
    s = pd.read_parquet(f"{D}/srv.parquet")
    inv = s[s.t == 0].reset_index(drop=True)
    models = sorted(inv.gpu_spec_public.unique())
    tid = {m: i for i, m in enumerate(models)}
    first = p.sort_values("t").drop_duplicates("pod_id")
    first = first[first.gpu_spec_public.isin(tid)].copy()
    first["num"] = np.where(first.gpu_request < 1, 1, np.round(first.gpu_request)).astype(int)
    first["milli"] = np.where(first.gpu_request < 1, np.round(first.gpu_request * 1000), 1000).astype(int)
    first["cpu_milli"] = np.round(first.cpu_request_cores * 1000).astype(int)
    first["mask"] = first.gpu_spec_public.map(lambda m: 1 << tid[m]).astype(np.int64)
    first["greq"] = np.where(first.num == 1, first.milli / 1000.0, first.num)
    hist = first[first.t < 24].reset_index(drop=True)
    pool = first[first.t >= 24].reset_index(drop=True)
    return inv, models, tid, hist, pool


def catalogue(pool, ntypes, keep_mass=0.995):
    key = pool[["cpu_milli", "num", "milli", "mask"]]
    vc = key.value_counts().reset_index(name="cnt")
    vc["cum"] = vc.cnt.cumsum() / vc.cnt.sum()
    vc = vc[vc.cum.shift(fill_value=0) < keep_mass].reset_index(drop=True)
    cat = Catalogue(vc.cpu_milli.values, np.zeros(len(vc)), vc.num.values, vc.milli.values, vc["mask"].values, ntypes)
    index = {tuple(r): i for i, r in enumerate(vc[["cpu_milli", "num", "milli", "mask"]].values.tolist())}
    return cat, vc.cnt.values.astype(float), index


def run(policy, seed, inv, models, tid, hist, pool, cat, cnt, index, alpha=0.25, inflate=1.3, oracle_mix=False):
    cl = Cluster(inv.cpu_capacity_cores.values * 1000, np.full(len(inv), 10**12), inv.gpu_count.values,
                 inv.gpu_spec_public.map(tid).values, cat, seed=seed)
    p_true = cnt / cnt.sum()
    tidx_pool = np.array([index.get(tuple(r), -1) for r in pool[["cpu_milli", "num", "milli", "mask"]].values.tolist()])
    if policy == PGFA and oracle_mix:
        cl.set_weights(p_true)
    elif policy == PGFA:
        pc = np.full(cat.K, 0.5)
        for r in hist[["cpu_milli", "num", "milli", "mask"]].values.tolist():
            i = index.get(tuple(r), -1)
            if i >= 0:
                pc[i] += 1
        cl.set_weights(pc); cl.flex_pen = type_pressure(cat, pc, cl)
    else:
        cl.set_weights(p_true)
    rng = np.random.default_rng(2000 + seed)
    cap = cl.total_gpu
    arrived = failed = 0.0; first_fail = None; ck = []; nxt = 0.0; i = 0
    cpu = pool.cpu_milli.values; num = pool.num.values; milli = pool.milli.values; mask = pool["mask"].values
    g = pool.greq.values
    while arrived < inflate * cap:
        j = rng.integers(len(pool))
        rec = cl.schedule(policy, int(cpu[j]), 0, int(num[j]), int(milli[j]), int(mask[j]),
                          task_tag=int(milli[j]) if num[j] == 1 else 1000 * int(num[j]),
                          alpha=alpha if policy == PGFA else 0.0)
        arrived += g[j]
        if rec is None:
            failed += g[j]
            if first_fail is None:
                first_fail = (arrived - g[j]) / cap
        if policy == PGFA and not oracle_mix:
            if tidx_pool[j] >= 0:
                pc[tidx_pool[j]] += 1
            i += 1
            if i % 500 == 0:
                cl.set_weights(pc); cl.flex_pen = type_pressure(cat, pc, cl)
        while arrived / cap >= nxt:
            ck.append(dict(arrived=round(nxt, 2), alloc=cl.gpu_alloc(), failed=failed / cap))
            nxt += 0.05
    per_model = {}
    gf = cl.gfree.clip(min=0).sum(1) / 1000.0
    for m, t in tid.items():
        sel = cl.ttype == t
        per_model[m] = float(1 - gf[sel].sum() / cl.ngpu[sel].sum())
    return dict(policy=POLICY_NAMES[policy], seed=seed, final_alloc=cl.gpu_alloc(), first_fail=first_fail,
                frag=cl.frag_rate(p_true), per_model=per_model, curve=ck)


if __name__ == "__main__":
    seeds = range(int(sys.argv[1]))
    pols = [int(x) for x in sys.argv[2].split(",")]
    out = sys.argv[3]
    inv, models, tid, hist, pool = load()
    cat, cnt, index = catalogue(pool, len(models))
    print(f"servers={len(inv)} gpus={inv.gpu_count.sum()} models={models} hist_pods={len(hist)} pool_pods={len(pool)} K={cat.K}", flush=True)
    for pol in pols:
        for s in seeds:
            t0 = time.time()
            r = run(pol, s, inv, models, tid, hist, pool, cat, cnt, index)
            r["secs"] = time.time() - t0
            with open(out, "a") as f:
                f.write(json.dumps(r) + "\n")
            print(r["policy"], s, f"final={r['final_alloc']:.4f} ff={r['first_fail']} frag={r['frag']:.3f} t={r['secs']:.0f}s", flush=True)
