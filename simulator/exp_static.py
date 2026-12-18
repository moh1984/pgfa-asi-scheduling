"""E1: FGD-protocol workload-inflation experiment on the real Alibaba OpenB (v2023) trace.
Tasks are sampled i.i.d. from the trace and submitted (no departures) until the arrived GPU
demand reaches 130% of cluster capacity. Failed tasks are dropped."""
import sys, time, json
import numpy as np
import pandas as pd
from core import RANDOM, BESTFIT, DOTPROD, GPUPACK, GPUCLUST, FGD, PGFA, POLICY_NAMES
from cluster import Cluster
from openb import load_nodes, load_pods, build_catalogue


def type_pressure(cat, p, cl):
    """PGFA scarcity signal per GPU type: predicted constrained demand share / free-supply share."""
    p = p / p.sum()
    gpu = np.where((cat.num == 1) & (cat.milli < 1000), cat.milli / 1000.0, cat.num)
    dem = np.zeros(cat.ntypes)
    for m in range(cat.K):
        if cat.mask[m] == 0:
            continue
        ts = [t for t in range(cat.ntypes) if (cat.mask[m] >> t) & 1]
        for t in ts:
            dem[t] += p[m] * gpu[m] / len(ts)
    dem = dem / max(dem.sum(), 1e-9)
    g = cl.gfree.clip(min=0).sum(1) / 1000.0
    sup = np.array([g[cl.ttype == t].sum() for t in range(cat.ntypes)])
    sup = sup / max(sup.sum(), 1e-9)
    rho = dem / np.maximum(sup, 1e-3)
    return rho / max(rho[sup > 0].mean(), 1e-9)


def run(trace, policy, seed, alpha=1.0, inflate=1.3, ckpt_step=0.02, nodes=None, models=None, tid=None, mix='pred'):
    if nodes is None:
        nodes, models, tid = load_nodes()
    pods = load_pods(trace, tid)
    cat, counts, tidx = build_catalogue(pods, len(models))
    cl = Cluster(nodes.cpu_milli.values, nodes.memory_mib.values, nodes.gpu.values,
                 [tid[m] for m in nodes.model], cat, seed=seed)
    p_true = counts / counts.sum()
    rng = np.random.default_rng(1000 + seed)
    cap = cl.total_gpu
    # PGFA: online-predicted workload mix (Dirichlet prior from a small 'history' sample + online counts)
    if policy == PGFA and mix == 'oracle':
        cl.set_weights(p_true)
        cl.flex_pen = type_pressure(cat, p_true, cl)
    if policy == PGFA and mix == 'pred':
        hist = np.random.default_rng(5000 + seed).choice(len(pods), 500)  # separate stream: keeps task sequence matched
        pc = np.full(cat.K, 0.5)
        for i in tidx[hist]:
            if i >= 0:
                pc[i] += 1
        cl.set_weights(pc)
        cl.flex_pen = type_pressure(cat, pc, cl)
    else:
        cl.set_weights(p_true)  # FGD uses the trace's workload distribution (as in the ATC'23 paper)
    arrived = 0.0
    ck = []
    next_ck = 0.0
    first_fail = None
    failed_gpu = 0.0
    i = 0
    while arrived < inflate * cap:
        j = rng.integers(len(pods))
        r = pods.iloc[j] if False else None
        cpu = int(pods.cpu_milli.values[j]); mem = int(pods.memory_mib.values[j])
        num = int(pods.num_gpu.values[j]); milli = int(pods.milli.values[j]); mask = int(pods["mask"].values[j])
        g = float(pods.gpu_req.values[j])
        tag = milli if num == 1 else 1000 * num
        rec = cl.schedule(policy, cpu, mem, num, milli, mask, task_tag=tag, alpha=alpha if policy == PGFA else 0.0)
        arrived += g
        if rec is None and g > 0:
            failed_gpu += g
            if first_fail is None:
                first_fail = (arrived - g) / cap
        if policy == PGFA and mix == 'pred':
            if tidx[j] >= 0:
                pc[tidx[j]] += 1
            i += 1
            if i % 200 == 0:
                cl.set_weights(pc)
                cl.flex_pen = type_pressure(cat, pc, cl)
        while arrived / cap >= next_ck:
            ck.append(dict(arrived=round(next_ck, 2), alloc=cl.gpu_alloc(), frag=cl.frag_rate(p_true),
                           failed_gpu_pct=failed_gpu / cap))
            next_ck += ckpt_step
    return dict(trace=trace, policy=POLICY_NAMES[policy], seed=seed, first_fail=first_fail,
                final_alloc=cl.gpu_alloc(), curve=ck)


if __name__ == "__main__":
    traces = sys.argv[1].split(",")
    seeds = range(int(sys.argv[2]))
    pols = [int(x) for x in sys.argv[3].split(",")] if len(sys.argv) > 3 else [RANDOM, BESTFIT, DOTPROD, GPUPACK,
                                                                               GPUCLUST, FGD, PGFA]
    alpha = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0
    out = sys.argv[5] if len(sys.argv) > 5 else "results/static.jsonl"
    mix = sys.argv[6] if len(sys.argv) > 6 else "pred"
    nodes, models, tid = load_nodes()
    with open(out, "a") as f:
        for tr in traces:
            for pol in pols:
                for s in seeds:
                    t0 = time.time()
                    r = run(tr, pol, s, alpha=alpha, nodes=nodes, models=models, tid=tid, mix=mix)
                    r['mix'] = mix
                    r["alpha"] = alpha
                    r["secs"] = time.time() - t0
                    f.write(json.dumps(r) + "\n"); f.flush()
                    print(tr, r["policy"], s, f"ff={r['first_fail']} final={r['final_alloc']:.4f} t={r['secs']:.1f}s",
                          flush=True)
