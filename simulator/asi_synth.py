"""ASI-calibrated multi-vendor workload/fleet generator.

Every distribution below is taken from (or, where marked ASSUMED, chosen to be consistent with) the
statistics published for the Alibaba ASI trace (cluster-trace-gpu-v2026, OSDI'26 "Heterogeneity at
Hyperscale"):
  * fleet shares: XPU-E 29.0%, XPU-A 20.0%, H20 16.9%, L20 11.9%, A10 6.2%, XPU-B 5.8%, XPU-C 4.6%,
    A100 2.8%, others (H800/A800/A30/XPU-D) 2.8%;  8-GPU servers, H20 = 192 cores, A10 1-GPU = 128 cores
  * job mix: online inf 54.6%, offline inf 21.6%, training 19.5%, dev 3.4%, other 1.0%
  * HP share: online 99.6%, training 94.1%, offline 1.4%, dev 99.6%
  * models: training ~71% GenAI, offline ~98% GenAI, online ~63% Rec;  A10/L20 mostly classical DNN,
    H800 almost only GenAI
  * ~15% of tasks fractional (negligible GPU share), median 2 GPUs/pod, >99% pin one GPU model
  * median job duration 5 h, P90 HP execution ~24 h, dev tasks longest
  * diurnal: training & online inference peak in the day; offline inference drops on weekends
"""
import numpy as np
import pandas as pd

TYPES = ["XPU-E", "XPU-A", "H20", "L20", "A10", "XPU-B", "XPU-C", "A100", "H800"]
SHARE = np.array([29.0, 20.0, 16.9, 11.9, 6.2, 5.8, 4.6, 2.8, 2.8])
GPN = {t: 8 for t in TYPES}; GPN["A10"] = 1
CPU = {"XPU-E": 128, "XPU-A": 192, "H20": 192, "L20": 128, "A10": 128, "XPU-B": 96, "XPU-C": 96,
       "A100": 96, "H800": 128}  # H20 and A10 from paper; others ASSUMED
VENDOR = {t: ("NV" if t in ("H20", "L20", "A10", "A100", "H800") else "XPU") for t in TYPES}
JOBS = ["online_inference", "offline_inference", "training", "dev", "other"]
JOB_P = np.array([54.6, 21.6, 19.5, 3.4, 1.0]); JOB_P /= JOB_P.sum()
HP = {"online_inference": .996, "offline_inference": .014, "training": .941, "dev": .996, "other": .5}
MODEL_P = {"online_inference": {"rec": .63, "genai": .20, "cv": .10, "embedding": .07},
           "offline_inference": {"genai": .98, "cv": .02},
           "training": {"genai": .71, "rec": .19, "cv": .10},
           "dev": {"dev": 1.0}, "other": {"cv": .5, "rec": .5}}
# GPU-model affinity (ASSUMED shape, consistent with paper: A10/L20 classical DNN, H800 GenAI-only)
AFF = {"genai": {"XPU-E": 1.0, "XPU-A": 1.6, "H20": 1.6, "L20": 0.2, "A10": 0.0, "XPU-B": 1.0, "XPU-C": 0.6,
                 "A100": 1.2, "H800": 3.0},
       "rec": {"XPU-E": 1.0, "XPU-A": 0.3, "H20": 0.3, "L20": 2.0, "A10": 2.5, "XPU-B": 1.0, "XPU-C": 1.4,
               "A100": 0.6, "H800": 0.0},
       "cv": {"XPU-E": 1.0, "XPU-A": 0.2, "H20": 0.3, "L20": 2.0, "A10": 2.5, "XPU-B": 0.8, "XPU-C": 1.4,
              "A100": 0.6, "H800": 0.0},
       "embedding": {"XPU-E": 1.0, "XPU-A": 0.3, "H20": 0.5, "L20": 1.6, "A10": 2.0, "XPU-B": 1.0,
                     "XPU-C": 1.0, "A100": 0.6, "H800": 0.0},
       "dev": {t: 1.0 for t in TYPES}}
# GPUs per pod by job type: values and probabilities (fractional = 0.25 / 0.5)
REQ = {"online_inference": ([0.25, 0.5, 1, 2, 4, 8], [.10, .12, .28, .25, .15, .10]),
       "offline_inference": ([1, 2, 4, 8], [.15, .20, .30, .35]),
       "training": ([1, 2, 4, 8], [.10, .10, .15, .65]),
       "dev": ([0.25, 0.5, 1, 2], [.15, .25, .50, .10]),
       "other": ([1, 2, 4], [.6, .2, .2])}
CPG = {"rec": ([8, 12, 16, 24], [.2, .4, .25, .15]), "cv": ([4, 8, 12], [.3, .5, .2]),
       "embedding": ([4, 6, 8], [.4, .3, .3]), "genai": ([4, 8, 12, 16], [.3, .35, .25, .10]),
       "dev": ([4, 8, 16], [.4, .4, .2])}  # CPU cores per GPU (ASSUMED shape; medians match paper)
# log-normal duration (hours): median by job type x model, sigma = unpredictable part
DUR = {"online_inference": (5.5, 1.1), "offline_inference": (1.2, 1.0), "training": (3.0, 1.2),
       "dev": (14.0, 0.9), "other": (2.0, 1.0)}
MODEL_DUR = {"genai": 1.3, "rec": 1.0, "cv": 0.7, "embedding": 0.8, "dev": 1.0}


def build_fleet(total_gpu=4096):
    rows = []
    gpus = SHARE / SHARE.sum() * total_gpu
    for t, g in zip(TYPES, gpus):
        nn = int(round(g / GPN[t]))
        for i in range(nn):
            rows.append(dict(model=t, gpu=GPN[t], cpu_milli=CPU[t] * 1000, memory_mib=10**9,
                             asw=f"{t}-{i // 32}"))
    return pd.DataFrame(rows)


def diurnal(job, hours):
    h = hours % 24
    d = (hours // 24) % 7
    s = np.sin(2 * np.pi * (h - 8) / 24)  # peaks at 14:00
    if job in ("online_inference", "training"):
        r = 1 + 0.5 * s
    elif job == "dev":
        r = 1 + 0.8 * s
    elif job == "offline_inference":
        r = (1 - 0.5 * s) * np.where(d >= 5, 0.6, 1.0)
    else:
        r = np.ones_like(hours)
    return np.maximum(r, 0.05)


def gen_tasks(fleet, days, load=1.0, seed=0, skew=None):
    """Generate tasks over `days` with offered GPU load ~= load x capacity."""
    rng = np.random.default_rng(seed)
    cap = {t: fleet[fleet.model == t].gpu.sum() for t in TYPES}
    total_cap = sum(cap.values())
    # draw a large pool of task templates, then thin by arrival process
    M = 400000
    job = rng.choice(len(JOBS), M, p=JOB_P)
    jobs = np.array(JOBS)[job]
    model = np.empty(M, object)
    for j in JOBS:
        idx = np.where(jobs == j)[0]
        ks = list(MODEL_P[j].keys()); ps = np.array(list(MODEL_P[j].values())); ps /= ps.sum()
        model[idx] = np.array(ks)[rng.choice(len(ks), len(idx), p=ps)]
    # gpu type by affinity x fleet share (later re-weighted so per-type load ~ capacity)
    gtype = np.empty(M, object)
    for mdl in AFF:
        idx = np.where(model == mdl)[0]
        w = np.array([AFF[mdl][t] * cap[t] for t in TYPES]); w /= w.sum()
        gtype[idx] = np.array(TYPES)[rng.choice(len(TYPES), len(idx), p=w)]
    req = np.zeros(M)
    for j in JOBS:
        idx = np.where(jobs == j)[0]
        v, p = REQ[j]
        req[idx] = np.array(v)[rng.choice(len(v), len(idx), p=np.array(p) / sum(p))]
    a10 = gtype == "A10"
    req[a10] = np.minimum(req[a10], 1.0)
    cpg = np.zeros(M)
    for mdl in CPG:
        idx = np.where(model == mdl)[0]
        v, p = CPG[mdl]
        cpg[idx] = np.array(v)[rng.choice(len(v), len(idx), p=np.array(p) / sum(p))]
    node_ratio = np.array([CPU[t] / GPN[t] for t in gtype])
    cpu = np.ceil(np.maximum(req, 1) * cpg / 2) * 2
    cpu = np.minimum(cpu, np.ceil(np.maximum(req, 1) * node_ratio * 1.25 / 2) * 2)  # cap (paper: capped per server type)
    cpu = np.minimum(cpu, np.array([CPU[t] for t in gtype]))
    prio = np.array([rng.random() < HP[j] for j in jobs])
    mu = np.array([np.log(DUR[j][0] * MODEL_DUR[m]) for j, m in zip(jobs, model)])
    mu += 0.15 * np.log2(np.maximum(req, 0.25))  # larger pods run a bit longer
    mu += np.where(prio, 0.2, -0.2)
    sig = np.array([DUR[j][1] for j in jobs])
    dur = np.exp(mu + sig * rng.standard_normal(M))
    dur = np.clip(dur, 0.05, 24 * 30)
    # 1% flexible tasks: may run on any model of the same vendor family
    flex = rng.random(M) < 0.01
    tid = {t: i for i, t in enumerate(TYPES)}
    mask = np.zeros(M, np.int64)
    for k in range(M):
        if flex[k]:
            fam = [tid[t] for t in TYPES if VENDOR[t] == VENDOR[gtype[k]] and (t != "A10" or req[k] <= 1)]
            for i in fam:
                mask[k] |= 1 << i
        else:
            mask[k] = 1 << tid[gtype[k]]
    df = pd.DataFrame(dict(job=jobs, model_t=model, gtype=gtype, gpu_req=req, cpu=cpu, prio=prio, dur_h=dur,
                           mask=mask))
    H = 24 * days
    grid = np.arange(0, H, 0.05)
    cdfs = {}
    for j in JOBS:
        lam = diurnal(j, grid); c = np.cumsum(lam); cdfs[j] = c / c[-1]
    if skew is None:
        # v1 behaviour (kept for reproducibility): weighted thinning, per-model load only matched in expectation
        gd = df.gpu_req * np.minimum(df.dur_h, 24 * days)
        w = np.ones(M)
        for t in TYPES:
            idx = (df.gtype == t).values
            w[idx] = cap[t] / total_cap / (gd[idx].sum() / gd.sum())
        n_tasks = int(load * total_cap * H / ((gd * w).sum() / w.sum()))
        pick = rng.choice(M, n_tasks, replace=False, p=w / w.sum())
        df = df.iloc[pick].reset_index(drop=True)
        arr = np.zeros(len(df))
        for j in JOBS:
            idx = np.where(df.job == j)[0]
            arr[idx] = np.interp(rng.random(len(idx)), cdfs[j], grid)
    else:
        # v2: exact per-model targeting of in-window offered GPU-hours.
        # target_t = load * cap_t * H * (1 + skew * z_t); z = +1 for NVIDIA models and
        # -capNV/capXPU for XPU models, so the fleet-wide offered load stays equal to `load`.
        capNV = sum(cap[t] for t in TYPES if VENDOR[t] == "NV")
        capX = sum(cap[t] for t in TYPES if VENDOR[t] == "XPU")
        z = {t: (1.0 if VENDOR[t] == "NV" else -capNV / capX) for t in TYPES}
        arr_all = np.zeros(M)
        for j in JOBS:
            idx = np.where(df.job.values == j)[0]
            arr_all[idx] = np.interp(rng.random(len(idx)), cdfs[j], grid)
        contrib = df.gpu_req.values * np.minimum(df.dur_h.values, H - arr_all)
        keep = []
        for t in TYPES:
            idx = np.where(df.gtype.values == t)[0]
            idx = idx[rng.permutation(len(idx))]
            target = load * cap[t] * H * (1.0 + skew * z[t])
            cum = np.cumsum(contrib[idx])
            n = int(np.searchsorted(cum, target)) + 1
            if n > len(idx):
                raise ValueError(f"pool too small for {t}")
            keep.append(idx[:n])
        keep = np.concatenate(keep)
        df = df.iloc[keep].reset_index(drop=True)
        arr = arr_all[keep]
    df["arrival_h"] = arr
    df = df.sort_values("arrival_h").reset_index(drop=True)
    df["num"] = np.where(df.gpu_req < 1, 1, df.gpu_req).astype(int)
    df["milli"] = np.where(df.gpu_req < 1, (df.gpu_req * 1000).round(), 1000).astype(int)
    df["cpu_milli"] = (df.cpu * 1000).astype(int)
    df["mem"] = 0
    df["tag"] = df.job.map({j: i for i, j in enumerate(JOBS)})
    return df
