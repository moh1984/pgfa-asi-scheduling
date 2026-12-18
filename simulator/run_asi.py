"""E3: ASI-calibrated multi-vendor dynamic experiment."""
import sys, json, time
import numpy as np
import pandas as pd
from core import RANDOM, BESTFIT, DOTPROD, GPUPACK, GPUCLUST, FGD, LAVA, ASIRANK, PGFA, Catalogue
from asi_synth import build_fleet, gen_tasks, TYPES, VENDOR
from exp_dynamic import DurationPredictor, MixPredictor, simulate, dur_metrics

FEATS = ["job", "model_t", "gtype", "gpu_req", "cpu", "prio"]
CATF = ["job", "model_t", "gtype"]


def catalogue_from(df, ntypes, keep_mass=0.995):
    key = df[["cpu_milli", "num", "milli", "mask"]].astype(np.int64)
    vc = key.value_counts().reset_index(name="cnt")
    vc["cum"] = vc.cnt.cumsum() / vc.cnt.sum()
    vc = vc[vc.cum.shift(fill_value=0) < keep_mass].reset_index(drop=True)
    cat = Catalogue(vc.cpu_milli.values, np.zeros(len(vc)), vc.num.values, vc.milli.values, vc["mask"].values, ntypes)
    index = {tuple(r): i for i, r in enumerate(vc[["cpu_milli", "num", "milli", "mask"]].values.tolist())}
    return cat, vc.cnt.values.astype(float), index


def to_idx(df, index):
    return np.array([index.get(tuple(r), -1) for r in df[["cpu_milli", "num", "milli", "mask"]].astype(np.int64).values.tolist()])


GENAI_OK = {"H800", "A100", "H20", "XPU-A", "XPU-E", "XPU-B"}
CLASSIC_OK = {"A10", "L20", "XPU-E", "XPU-C", "XPU-B", "H20"}


def add_portability(df, phi, seed):
    """phi = fraction of tasks whose owners allow substitution to a compatible GPU model (soft pin)."""
    rng = np.random.default_rng(seed + 777)
    tid = {t: i for i, t in enumerate(TYPES)}
    df["pref_t"] = df.gtype.map(tid).astype(int)
    port = rng.random(len(df)) < phi
    am = np.zeros(len(df), np.int64)
    for k in np.where(port)[0]:
        mdl = df.model_t.iat[k]
        grp = GENAI_OK if mdl == "genai" else (set(TYPES) if mdl == "dev" else CLASSIC_OK)
        for t in grp:
            if t == df.gtype.iat[k] or (t == "A10" and df.gpu_req.iat[k] > 1):
                continue
            am[k] |= 1 << tid[t]
    df["alt_mask"] = am
    return df


def setup(seed, load, sim_days=6, hist_days=4, total_gpu=4096, phi=0.0, skew=None):
    fleet = build_fleet(total_gpu)
    fleet["ttype"] = fleet.model.map({t: i for i, t in enumerate(TYPES)})
    fleet["vendor"] = fleet.model.map(VENDOR)
    hist = gen_tasks(fleet, hist_days, load, seed=10_000 + seed, skew=skew)
    sim = gen_tasks(fleet, sim_days, load, seed=seed, skew=skew)
    sim["arrival_h"] += 24 * hist_days  # continue the calendar (weekday pattern)
    sim = sim[sim.arrival_h < 24 * (hist_days + sim_days)].reset_index(drop=True)
    dp = DurationPredictor(FEATS, CATF).fit(hist)
    sim["pred_h"] = dp.predict(sim)
    dm = dur_metrics(sim.dur_h.values, sim.pred_h.values)
    cat, cnt, index = catalogue_from(hist, len(TYPES))
    p_hist = cnt / cnt.sum()
    tidx = to_idx(sim, index)
    sim = add_portability(sim, phi, seed)
    htidx = to_idx(hist, index)
    return fleet, hist, sim, cat, p_hist, tidx, htidx, dm


if __name__ == "__main__":
    seeds = [int(x) for x in sys.argv[1].split(",")]
    loads = [float(x) for x in sys.argv[2].split(",")]
    pols = [int(x) for x in sys.argv[3].split(",")]
    beta = float(sys.argv[4]); alpha = float(sys.argv[5])
    out = sys.argv[6]
    tagname = sys.argv[7] if len(sys.argv) > 7 else ""
    extra = json.loads(sys.argv[8]) if len(sys.argv) > 8 else {}
    for load in loads:
        for seed in seeds:
            fleet, hist, sim, cat, p_hist, tidx, htidx, dm = setup(seed, load)
            print(f"load={load} seed={seed} tasks={len(sim)} K={cat.K} durpred={dm}", flush=True)
            for pol in pols:
                t0 = time.time()
                mp = MixPredictor(cat.K, htidx, hist.arrival_h.values, **extra.get("mix", {}))
                res, s = simulate(pol, fleet, len(TYPES), sim, cat, p_hist, tidx, mixpred=mp, seed=seed,
                                  beta=beta, alpha=alpha, **extra.get("sim", {}))
                res.update(load=load, seed=seed, secs=time.time() - t0, variant=tagname, beta=beta, alpha=alpha,
                           **{"dp_" + k: v for k, v in dm.items()})
                with open(out, "a") as f:
                    f.write(json.dumps(res) + "\n")
                print(f"  {res['policy']:<40} alloc={res['alloc']:.4f} frag={res['frag']:.3f} wait={res['wait_mean_h']:.3f}h "
                      f"drop={res['drop_rate']:.4f} dropG={res['drop_gpu_rate']:.4f} bigwait={res['big_wait_h']:.2f} "
                      f"empty={res['empty_nodes']:.1f} t={res['secs']:.0f}s", flush=True)
