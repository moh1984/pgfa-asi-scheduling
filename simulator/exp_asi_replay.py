"""E4: hour-granular dynamic replay on real ASI v2026 records (window days 150-152).

Construction (all from real rows; assumptions marked):
  * Day 150 (t = 0..23) is history only: runtime predictor, mix forecast prior, FGD target mix.
  * Replay covers t = 24..71 (days 151-152) on the server inventory observed at t = 24.
  * Standby pod-hours are excluded (ASI Standby releases GPUs).
  * Initial state: pods active at t = 24 that were first seen before t = 24 are placed on their
    OBSERVED server (fixed_node); remaining runtime = sum(used_gpu_hours)/gpu_request over t >= 24.
  * New pods (first active hour >= 24): arrival = first hour + (1 - f), f = used_gpu_hours/gpu_request in
    that hour (ASSUMPTION: a partial first hour means a late start); runtime = sum(used_gpu_hours)/gpu_request.
  * Each pod is pinned to the GPU model it ran on. Pods still running at t = 71 are right-censored.
  * Policies place NEW pods only; patience 4 h; 5-minute ticks.
"""
import sys, json, time
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from core import BESTFIT, FGD, LAVA, PGFA, PGFAL, Catalogue
from exp_dynamic import simulate, MixPredictor, DurationPredictor, dur_metrics

from paths import ASI_WINDOWS
D = str(ASI_WINDOWS)
NV = {"H20", "L20", "A10", "A100", "A800", "H800", "A30"}
JOBS = ["online_inference", "offline_inference", "training", "dev", "other", "unknown"]
GENAI_OK = {"H800", "A100", "A800", "H20", "XPU-A", "XPU-E", "XPU-B"}
CLASSIC_OK = {"A10", "L20", "XPU-E", "XPU-C", "XPU-B", "H20", "A30"}


def build(c8, w=150, phi=0.0, seed=0, d=None):
    d = d or D
    p = pd.read_parquet(f"{d}/pod_{c8}_w{w}.parquet")
    s = pd.read_parquet(f"{d}/srv_{c8}_w{w}.parquet")
    p = p[p.state_public != "Standby"]
    inv = s[s.t == 24].reset_index(drop=True)
    models = sorted(inv.gpu_spec_public.unique()); tid = {m: i for i, m in enumerate(models)}
    nodes = pd.DataFrame(dict(cpu_milli=inv.cpu_capacity_cores.values * 1000, memory_mib=10**12,
                              gpu=inv.gpu_count.values, ttype=inv.gpu_spec_public.map(tid).values,
                              vendor=inv.gpu_spec_public.map(lambda m: "NV" if m in NV else "XPU").values))
    sidx = {sid: i for i, sid in enumerate(inv.server_id)}
    p = p.sort_values(["pod_id", "t"])
    g = p.groupby("pod_id", sort=False)
    first = g.first(); last_t = g.t.max()
    pods = first[["gpu_spec_public", "gpu_request", "cpu_request_cores", "priority_class", "job_type_public",
                  "model_type_public", "is_genai_request", "t", "used_gpu_hours", "server_id"]].copy()
    pods.columns = ["model", "gpu_request", "cpu", "prio", "job", "model_t", "genai", "first_t", "used_first", "server_first"]
    pods["last_t"] = last_t
    pods["eff_total"] = g.used_gpu_hours.sum() / pods.gpu_request
    # remaining runtime after t=24 for left-censored residents
    after = p[p.t >= 24].groupby("pod_id").used_gpu_hours.sum()
    pods["eff_after24"] = (after.reindex(pods.index).fillna(0) / pods.gpu_request)
    srv24 = p[p.t == 24].set_index("pod_id").server_id
    pods["server24"] = srv24.reindex(pods.index)
    pods = pods[pods.model.isin(tid)]
    # ---- history (day 150) for predictors
    hist = pods[(pods.first_t >= 1) & (pods.first_t < 24)].copy()
    hist_done = hist[hist.last_t < 71].copy()
    hist_done["dur_h"] = hist_done.eff_total.clip(lower=1 / 60)
    # ---- replay tasks
    resid = pods[(pods.first_t < 24) & pods.server24.notna() & (pods.eff_after24 > 0)].copy()
    resid["arrival_h"] = 24.0; resid["dur_h"] = resid.eff_after24.clip(lower=1 / 60)
    resid["fixed_node"] = resid.server24.map(sidx).fillna(-1).astype(int)
    resid = resid[resid.fixed_node >= 0]
    new = pods[pods.first_t >= 24].copy()
    frac = (new.used_first / new.gpu_request).clip(0, 1)
    new["arrival_h"] = new.first_t + (1 - frac)
    new["dur_h"] = new.eff_total.clip(lower=1 / 60)
    new["fixed_node"] = -1
    df = pd.concat([resid, new])
    rng = np.random.default_rng(seed)
    df["arrival_h"] = df.arrival_h + np.where(df.fixed_node < 0, rng.uniform(0, 1e-3, len(df)), 0)  # seeded tie order
    df = df.sort_values("arrival_h").reset_index(drop=True)
    for d in (df, hist, hist_done):
        d["num"] = np.where(d.gpu_request < 1, 1, np.round(d.gpu_request)).astype(int)
        d["milli"] = np.where(d.gpu_request < 1, np.round(d.gpu_request * 1000), 1000).astype(int)
        d["cpu_milli"] = np.round(d.cpu * 1000).astype(int)
        d["mem"] = 0
        d["mask"] = d.model.map(lambda m: 1 << tid[m]).astype(np.int64)
        d["tag"] = d.job.map(lambda j: JOBS.index(j) if j in JOBS else 5)
        d["gpu_req"] = np.where(d.gpu_request < 1, d.gpu_request, d.num)
        d["prio_n"] = d.prio.map({"HP": 0, "LP": 1}).fillna(2)
    # runtime predictor (trained on completed day-150 pods only)
    dp = DurationPredictor(["job", "model_t", "model", "gpu_req", "cpu", "prio"], ["job", "model_t", "model", "prio"]).fit(hist_done)
    df["pred_h"] = dp.predict(df)
    dm = dur_metrics(df.loc[df.fixed_node < 0, "dur_h"].values, df.loc[df.fixed_node < 0, "pred_h"].values)
    # catalogue + mixes from history
    key = ["cpu_milli", "num", "milli", "mask"]
    vc = hist[key].value_counts().reset_index(name="cnt")
    vc["cum"] = vc.cnt.cumsum() / vc.cnt.sum()
    vc = vc[vc.cum.shift(fill_value=0) < 0.995].reset_index(drop=True)
    cat = Catalogue(vc.cpu_milli.values, np.zeros(len(vc)), vc.num.values, vc.milli.values, vc["mask"].values, len(models))
    index = {tuple(r): i for i, r in enumerate(vc[key].values.tolist())}
    tidx = np.array([index.get(tuple(r), -1) for r in df[key].values.tolist()])
    htidx = np.array([index.get(tuple(r), -1) for r in hist[key].values.tolist()])
    p_hist = vc.cnt.values / vc.cnt.sum()
    # portability scenario (ASSUMED)
    df["pref_t"] = df.model.map(tid).astype(int)
    am = np.zeros(len(df), np.int64)
    if phi > 0:
        port = np.random.default_rng(seed + 777).random(len(df)) < phi
        for k in np.where(port & (df.fixed_node.values < 0))[0]:
            grp = GENAI_OK if (df.genai.iat[k] or df.model_t.iat[k] == "genai") else CLASSIC_OK
            for m in models:
                if m != df.model.iat[k] and m in grp:
                    am[k] |= 1 << tid[m]
    df["alt_mask"] = am
    info = dict(cluster=c8, servers=len(inv), gpus=int(inv.gpu_count.sum()), models=models,
                residents=int((df.fixed_node >= 0).sum()), new=int((df.fixed_node < 0).sum()),
                new_gpu_h=float((df.gpu_req * df.dur_h)[df.fixed_node < 0].sum()), K=cat.K,
                **{"dp_" + k: float(v) for k, v in dm.items()})
    hist_hours = hist.first_t.values.astype(float)
    return nodes, df, cat, p_hist, tidx, htidx, hist_hours, info


CONFIGS = {
    "Best-Fit": (BESTFIT, {}, False),
    "FGD-R": (FGD, {}, False),
    "FGD-T": (PGFA, dict(beta=0.0, alpha=0.0), False),       # packing tie-break, static history mix
    "LAVA-style": (LAVA, {}, False),
    "PGFA": (PGFA, dict(beta=1.0, alpha=0.0), True),          # forecast mix + lifetime, no substitution
    "FGD-R + reactive spill": (FGD, dict(spill="reactive"), False),
    "PGFA + predictive spill": (PGFA, dict(beta=1.0, alpha=0.0, spill="predictive"), True),
    # pre-registered variant (PREREG_heldout_v1.md)
    "PGFA-L": (PGFAL, {}, True),
    "PGFA-L + predictive spill": (PGFAL, dict(spill="predictive"), True),
    # amendment 1 (exploratory, added before held-out access): isolates the spill effect from the packing rule
    "LAVA-style + predictive spill": (LAVA, dict(spill="predictive"), False),
}

if __name__ == "__main__":
    clusters = sys.argv[1].split(","); windows = [int(x) for x in sys.argv[2].split(",")]
    seeds = [int(x) for x in sys.argv[3].split(",")]
    names = sys.argv[4].split("|"); phi = float(sys.argv[5]); out = sys.argv[6]
    ddir = sys.argv[7] if len(sys.argv) > 7 else None
    for w in windows:
      for c8 in clusters:
        for seed in seeds:
            nodes, df, cat, p_hist, tidx, htidx, hh, info = build(c8, w=w, phi=phi, seed=seed, d=ddir)
            info["window"] = w
            print(json.dumps(info), flush=True)
            for nm in names:
                pol, kw, use_mix = CONFIGS[nm]
                mp = MixPredictor(cat.K, htidx, hh) if use_mix else None
                t0 = time.time()
                res, _ = simulate(pol, nodes, len(info["models"]), df, cat, p_hist, tidx, mixpred=mp, seed=seed,
                                  warmup=0.0, **kw)
                res.update(name=nm, cluster=c8, seed=seed, phi=phi, secs=time.time() - t0,
                           **{k: v for k, v in info.items() if k not in ("models", "cluster")})
                with open(out, "a") as f:
                    f.write(json.dumps(res) + "\n")
                print(c8, seed, nm, f"good={res['goodput']:.0f} drop={res['drop_gpu_rate']:.4f} wait={res['wait_mean_h']:.3f} "
                      f"fixed_fail={res['n_fixed_fail']} t={res['secs']:.0f}s", flush=True)
