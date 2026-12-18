"""Dynamic simulator with pending-task metrics and an optional exact failure key. The frozen exp_dynamic.py is unchanged.

Differences from exp_dynamic.simulate; with the default arguments the results are identical:
  * reports tasks still queued at the simulation horizon (neither started nor dropped):
    n_pending, pending_rate, pending_gpu_rate, and started_gpu_rate;
  * exact_shape_key=True puts the unrounded predicted runtime in the per-tick failure key used with
    predictive substitution (the frozen code rounds it to 0.1 h, which makes the skip approximate).
Predictors and MixPredictor are imported unchanged from exp_dynamic.
"""
import heapq
import numpy as np
import pandas as pd
from core import (LAVA, PGFA, PGFAL, POLICY_NAMES)
from cluster import Cluster
from exp_static import type_pressure
from exp_dynamic import DurationPredictor, MixPredictor, dur_metrics  # noqa: F401  (re-exported)


# ------------------------------------------------------------------ simulator
def simulate(policy, nodes, ntypes, tasks, cat, p_hist, tidx, mixpred=None, seed=0, dt=1 / 12.,
             patience=4.0, warmup=24.0, beta=0.5, alpha=0.25, mix_refresh=1.0, use_pred_life=True,
             oracle_life=False, verbose=False, spill="none", kappa_cross=1.25, horizon_h=2.0, spill_margin=0.0, no_pressure=False,
             exact_shape_key=False):
    """tasks: DataFrame with arrival_h, dur_h, pred_h, cpu_milli, mem, num, milli, mask, tag."""
    cl = Cluster(nodes.cpu_milli.values, nodes.memory_mib.values, nodes.gpu.values, nodes.ttype.values, cat,
                 seed=seed)
    cl.set_weights(p_hist)
    T = len(tasks)
    arr = tasks.arrival_h.values; dur = tasks.dur_h.values
    pred = tasks.dur_h.values if oracle_life else tasks.pred_h.values
    cpu = tasks.cpu_milli.values.astype(np.int64); mem = tasks.mem.values.astype(np.int64)
    num = tasks.num.values.astype(np.int64); milli = tasks.milli.values.astype(np.int64)
    mask = tasks["mask"].values.astype(np.int64); tag = tasks.tag.values.astype(np.int64)
    greq = np.where((num == 1) & (milli < 1000), milli / 1000.0, num)
    start = np.full(T, np.nan); end = np.full(T, np.nan); pend = np.zeros(T)
    has_port = "alt_mask" in tasks and spill != "none"
    alt_mask = tasks.alt_mask.values.astype(np.int64) if "alt_mask" in tasks else np.zeros(T, np.int64)
    pref_t = tasks.pref_t.values.astype(np.int64) if "pref_t" in tasks else np.zeros(T, np.int64)
    vendor = np.asarray(nodes.groupby("ttype").vendor.first().reindex(range(ntypes)).fillna("?").values) if "vendor" in nodes else None
    kap = np.ones(T)
    spilled = np.zeros(T, bool)
    ntt = cl.ttype
    cap_t = np.array([cl.ngpu[ntt == q].sum() for q in range(ntypes)], float)
    arr_ewma = np.zeros(ntypes)   # per-type arriving GPU demand rate (GPU/h), EWMA
    hl = 2.0
    dropped = np.zeros(T, bool)
    recs = [None] * T
    residents = [set() for _ in range(cl.N)]
    horizon = arr.max()
    t = arr.min()
    ai = 0
    queue = []
    running = set()
    deps = []
    n_fixed_ok = n_fixed_fail = 0
    if "fixed_node" in tasks:
        fx = tasks.fixed_node.values.astype(np.int64)
        for k in np.where(fx >= 0)[0]:
            life = pred[k] if use_pred_life else 0.0
            rec = cl.place_on(int(fx[k]), cpu[k], mem[k], num[k], milli[k], task_tag=tag[k], life_rem=life, now=arr[k])
            if rec is None:
                n_fixed_fail += 1
                continue
            n_fixed_ok += 1
            recs[k] = rec; start[k] = arr[k]; end[k] = arr[k] + dur[k]; pend[k] = arr[k] + life
            residents[rec[0]].add(k); running.add(k)
            heapq.heappush(deps, (end[k], k))
        is_new = fx < 0
    else:
        is_new = np.ones(T, bool)
    series = []
    last_mix = -1e9
    nflex = None
    tq = 0
    while t <= horizon + 1e-9:
        # 1) departures
        while deps and deps[0][0] <= t:
            _, k = heapq.heappop(deps)
            n = cl.release(recs[k]); residents[n].discard(k); running.discard(k)
            cl.node_end[n] = max([pend[j] for j in residents[n]], default=0.0)
        # 2) re-prediction of overdue tasks (LAVA-style): predicted end := now + elapsed
        if policy in (LAVA, PGFA, PGFAL) and running:
            rk = np.fromiter(running, int)
            od = rk[pend[rk] < t]
            if len(od):
                pend[od] = t + (t - start[od])
                for n in set(recs[k][0] for k in od):
                    cl.node_end[n] = max(pend[j] for j in residents[n])
        # 3) arrivals
        new = []
        while ai < T and arr[ai] <= t:
            if is_new[ai]:
                queue.append(ai); new.append(ai)
            ai += 1
        if mixpred is not None:
            mixpred.observe(tidx[new] if new else [], dt)
        arr_ewma *= np.exp(-np.log(2) / hl * dt)
        for k in new:
            arr_ewma[pref_t[k]] += greq[k] * (np.log(2) / hl)
        if has_port:
            gfr = cl.gfree.clip(min=0).sum(1) / 1000.0
            free_t = np.bincount(ntt, weights=gfr, minlength=ntypes)
            rk = np.fromiter(running, int) if running else np.zeros(0, int)
            rtype = np.array([ntt[recs[j][0]] for j in rk], int) if len(rk) else np.zeros(0, int)
            soon = (pend[rk] - t) <= horizon_h if len(rk) else np.zeros(0, bool)
            dep_t = np.bincount(rtype[soon], weights=greq[rk][soon], minlength=ntypes) if len(rk) else np.zeros(ntypes)
            qd = np.zeros(ntypes)
            for j in queue:
                qd[pref_t[j]] += greq[j]
            # predicted pressure over the next horizon: (queued + predicted arrivals) / (free + predicted departures)
            press = (qd + arr_ewma * horizon_h) / np.maximum(free_t + dep_t, 1e-3)
        # 4) PGFA: refresh predicted workload mix
        if policy in (PGFA, PGFAL) and mixpred is not None and t - last_mix >= mix_refresh:
            q = np.array(queue, int)
            phat = mixpred.predict(t, tidx[q] if len(q) else np.array([], int))
            cl.set_weights(phat)
            cl.flex_pen = type_pressure(cat, phat, cl)   # scarcity term (was missing in v1)
            last_mix = t
        # 5) schedule queue FIFO with backfill (shape-memoised failures)
        failed = set()
        keep = []
        for k in queue:
            if t - arr[k] > patience:
                dropped[k] = True
                continue
            if spill == "predictive":
                pkey = float(pred[k]) if exact_shape_key else round(pred[k], 1)
            else:
                pkey = 0
            key = (cpu[k], mem[k], num[k], milli[k], mask[k], alt_mask[k] if has_port else 0, pkey)
            if key in failed:
                keep.append(k); continue
            life = pred[k] if use_pred_life else 0.0
            rec = cl.schedule(policy, cpu[k], mem[k], num[k], milli[k], mask[k], task_tag=tag[k], life_rem=life,
                              now=t, beta=beta if policy == PGFA else 0.0, alpha=alpha if policy == PGFA else 0.0)
            if rec is None and has_port and alt_mask[k] != 0:
                ok = True
                if spill == "predictive":
                    # predicted wait on preferred type: time until enough GPUs are predicted to free up
                    q = pref_t[k]
                    sel = rtype == q
                    ends = np.sort(pend[rk][sel]); gs = greq[rk][sel][np.argsort(pend[rk][sel])]
                    need = qd[q] + greq[k] - free_t[q]
                    cum = np.cumsum(gs)
                    pos = np.searchsorted(cum, need)
                    w_est = (ends[pos] - t) if pos < len(ends) else 1e9
                    w_est = max(w_est, 0.0)
                    cost = (kappa_cross - 1.0) * pred[k]
                    ok = (w_est > cost + spill_margin) or (t - arr[k] + w_est > patience)
                if ok:
                    m2 = alt_mask[k]
                    if spill == "predictive" and not no_pressure:
                        good = 0
                        for q2 in range(ntypes):
                            if (m2 >> q2) & 1 and press[q2] < 1.0:
                                good |= 1 << q2
                        m2 = good
                    if m2 != 0:
                        # prefer same-vendor alternatives (no slowdown), then cross-vendor
                        same = 0
                        for q2 in range(ntypes):
                            if (m2 >> q2) & 1 and vendor[q2] == vendor[pref_t[k]]:
                                same |= 1 << q2
                        for mm in ([same, m2 & ~same] if same else [m2]):
                            if mm == 0:
                                continue
                            pol2 = policy
                            life = pred[k] * kappa_cross
                            rec = cl.schedule(pol2, cpu[k], mem[k], num[k], milli[k], mm, task_tag=tag[k],
                                              life_rem=life, now=t, beta=beta if policy == PGFA else 0.0,
                                              alpha=alpha if policy == PGFA else 0.0)
                            if rec is not None:
                                spilled[k] = True
                                if vendor[ntt[rec[0]]] != vendor[pref_t[k]]:
                                    kap[k] = kappa_cross
                                break
            if rec is None:
                failed.add(key); keep.append(k); continue
            recs[k] = rec; start[k] = t; end[k] = t + dur[k] * kap[k]; pend[k] = t + (pred[k] if use_pred_life else 0.0) * kap[k]
            residents[rec[0]].add(k); running.add(k)
            cl.node_end[rec[0]] = max(pend[j] for j in residents[rec[0]])
            heapq.heappush(deps, (end[k], k))
        queue = keep
        # 6) metrics
        if t >= warmup + arr.min():
            row = dict(t=t, alloc=cl.gpu_alloc(), qlen=len(queue), qgpu=float(greq[queue].sum()) if queue else 0.0,
                       empty=cl.empty_nodes())
            if tq % 12 == 0:
                row["frag"] = cl.frag_rate(p_hist)
            series.append(row)
        tq += 1
        t += dt
    s = pd.DataFrame(series)
    m = (arr >= arr.min() + warmup) & (greq > 0) & is_new
    wait = np.where(np.isnan(start), np.nan, start - arr)
    served = ~np.isnan(start) & m
    big = m & (greq >= 8)
    res = dict(n_fixed_ok=n_fixed_ok, n_fixed_fail=n_fixed_fail, policy=POLICY_NAMES[policy], alloc=s.alloc.mean(), frag=s.frag.mean(), empty_nodes=s["empty"].mean(),
               qgpu=s.qgpu.mean(),
               wait_mean_h=float(np.nanmean(np.where(served, wait, np.nan))),
               wait_p90_h=float(np.nanpercentile(wait[served], 90)) if served.any() else np.nan,
               drop_rate=float(dropped[m].mean() + 0.0),
               drop_gpu_rate=float((greq * dropped)[m].sum() / greq[m].sum()),
               delayed_rate=float((wait[served] > 1 / 12. + 1e-9).mean()),
               big_wait_h=float(np.nanmean(np.where(served & big, wait, np.nan))) if (served & big).any() else np.nan,
               big_drop=float(dropped[big].mean()) if big.any() else np.nan,
               served_gpu_h=float(np.nansum(np.where(served, greq * np.minimum(dur, horizon - start), 0))),
               jct_mean_h=float(np.nanmean(np.where(served, wait + dur * kap, np.nan))),
               slowdown_mean=float(np.nanmean(np.where(served, (wait + dur * kap) / dur, np.nan))),
               spill_rate=float(spilled[served].mean()) if served.any() else 0.0,
               cross_rate=float((kap[served] > 1).mean()) if served.any() else 0.0,
               goodput=float(np.nansum(np.where(served, greq * np.minimum(dur, np.maximum(horizon - start, 0) / kap), 0))))
    # tasks neither started nor dropped by the horizon (not reported by the frozen simulator): still queued,
    # or arriving after the last tick (arr in (t_last, horizon]); n_queued_end counts the first group only
    pending = np.isnan(start) & ~dropped
    queued_end = np.zeros(T, bool)
    if queue:
        queued_end[np.asarray(queue, int)] = True
    dem = greq[m].sum()
    res["n_queued_end"] = int((queued_end & m).sum())
    res.update(n_pending=int((pending & m).sum()),
               pending_rate=float((pending & m).sum() / max(m.sum(), 1)),
               pending_gpu_rate=float((greq * pending)[m].sum() / dem) if dem > 0 else 0.0,
               started_gpu_rate=float((greq * served)[m].sum() / dem) if dem > 0 else 0.0,
               exact_shape_key=bool(exact_shape_key))
    return res, s
