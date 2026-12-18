"""E4/E5 replay with a causal runtime predictor. The frozen exp_asi_replay.py is unchanged.

1. Causal runtime predictor. The frozen build() trains the runtime predictor on day-1 pods whose total
   runtime and completion (last_t < 71) are read from the whole 72-hour window, i.e. partly from the replayed
   days 2-3. Here the training set is built only from rows with t < CUT (= 24), the start of the replay:
     * runtime label  = GPU-hours observed before CUT / gpu_request;
     * a pod counts as finished by CUT if its last row before CUT is earlier than hour CUT-1, or is hour CUT-1
       with a partial hour of use after a fully observed earlier hour; otherwise it is censored at CUT.
   Censored pods are handled by one of three modes (--predictor):
     ipcw   finished pods, weighted by 1/G(d): inverse probability of administrative censoring, where
            G(d) = share of history pods whose follow-up (CUT - start) exceeds d (primary mode);
     lower  finished pods plus censored pods labelled with their observed runtime (a lower bound);
     drop   finished pods only (biased toward short runtimes).
   --predictor original keeps the frozen (leaky) predictor, to reproduce the registered runs in results_v2/.
   Everything else (inventory, residents, new pods, arrival times, catalogue, FGD target mix, forecast prior,
   portability draws) comes unchanged from the frozen build().
2. Placement x substitution grid: every placement rule with no spill, reactive spill and predictive spill,
   so that the spill rule can be compared under the same placement.
3. Uses exp_dynamic_v2.simulate (pending tasks reported; optional exact failure key).
4. Output files are never appended to blindly: an existing file is refused unless --resume (skip records
   already present) or --overwrite is given.
"""
import argparse, json, os, sys, time
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
import exp_asi_replay as frozen
from core import BESTFIT, FGD, LAVA, PGFA, PGFAL
from exp_dynamic import DurationPredictor, MixPredictor, dur_metrics
from exp_dynamic_v2 import simulate

CUT = 24                     # first replayed hour; everything the predictor sees must have t < CUT
FULL_HOUR = 0.999            # usage fraction treated as a fully used hour
G_FLOOR = 0.05               # floor on the censoring survival G(d), caps IPCW weights at 20
FEATS = ["job", "model_t", "model", "gpu_req", "cpu", "prio"]
CAT_FEATS = ["job", "model_t", "model", "prio"]
MODES = ("ipcw", "lower", "drop", "original")

PLACEMENT = {                # name: (policy, kwargs, uses forecast mix) -- identical to frozen CONFIGS
    "Best-Fit": (BESTFIT, {}, False),
    "FGD-R": (FGD, {}, False),
    "FGD-T": (PGFA, dict(beta=0.0, alpha=0.0), False),
    "LAVA-style": (LAVA, {}, False),
    "PGFA": (PGFA, dict(beta=1.0, alpha=0.0), True),
    "PGFA-L": (PGFAL, {}, True),
}
SPILL = {"": "none", " + reactive spill": "reactive", " + predictive spill": "predictive"}
CONFIGS = {p + s: (pol, dict(kw, **({"spill": sp} if sp != "none" else {})), mix)
           for p, (pol, kw, mix) in PLACEMENT.items() for s, sp in SPILL.items()}
for _n in frozen.CONFIGS:    # every frozen configuration keeps its name and settings
    assert _n in CONFIGS and CONFIGS[_n] == frozen.CONFIGS[_n], _n
GROUPS = {
    "pinned": [p for p in PLACEMENT],
    "factorial": [p + s for p in ["FGD-R", "FGD-T", "LAVA-style", "PGFA", "PGFA-L"] for s in SPILL],
}


class WeightedDurationPredictor(DurationPredictor):
    """Same model and hyper-parameters as the frozen DurationPredictor, with optional sample weights."""

    def fit(self, df, sample_weight=None):
        X = self._X(df)
        cat_idx = [i for i, f in enumerate(self.feats) if f in self.cat_feats]
        self.m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, categorical_features=cat_idx or None,
                                               random_state=0)
        self.m.fit(X, np.log(df.dur_h.values), sample_weight=sample_weight)
        return self


class _UnusedPredictor:
    """Stand-in for the frozen predictor while its predictions are going to be replaced."""

    def __init__(self, *a, **k):
        pass

    def fit(self, df):
        return self

    def predict(self, df):
        return np.linspace(1.0, 2.0, len(df))     # non-constant, so the discarded metrics raise no warnings


def causal_history(c8, w, d, models, cut=CUT):
    """Day-1 training pods built from rows with t < cut only. Returns one row per pod with features,
    obs_h (runtime observed before cut), done (finished before cut), follow_h (cut - start)."""
    p = pd.read_parquet(f"{d}/pod_{c8}_w{w}.parquet")
    p = p[(p.state_public != "Standby") & (p.t < cut)]
    p = p.sort_values(["pod_id", "t"])
    g = p.groupby("pod_id", sort=False)
    first, last = g.first(), g.last()
    h = first[["gpu_spec_public", "gpu_request", "cpu_request_cores", "priority_class", "job_type_public",
               "model_type_public", "is_genai_request", "t", "used_gpu_hours"]].copy()
    h.columns = ["model", "gpu_request", "cpu", "prio", "job", "model_t", "genai", "first_t", "used_first"]
    h["last_t"] = last.t
    h["n_rows"] = g.size()
    h["obs_h"] = g.used_gpu_hours.sum() / h.gpu_request
    frac_last = (last.used_gpu_hours / h.gpu_request).clip(0, 1)
    h = h[(h.first_t >= 1) & h.model.isin(models)].copy()     # same history set as the frozen build()
    frac_first = (h.used_first / h.gpu_request).clip(0, 1)
    h["start_h"] = h.first_t + (1 - frac_first)                # same late-start assumption as for new pods
    h["follow_h"] = cut - h.start_h
    ended_early = h.last_t < cut - 1
    ended_in_last = (h.last_t == cut - 1) & (frac_last.reindex(h.index) < FULL_HOUR) & (h.n_rows > 1)
    h["done"] = ended_early | ended_in_last
    h["num"] = np.where(h.gpu_request < 1, 1, np.round(h.gpu_request)).astype(int)
    h["gpu_req"] = np.where(h.gpu_request < 1, h.gpu_request, h.num)
    return h


def censoring_weights(durations, follow_all, floor=G_FLOOR):
    """IPCW for administrative censoring at cut: w_i = 1 / G(d_i), where G(d) = P(follow-up > d) is
    estimated over ALL history pods (finished or censored), since every pod's follow-up is known."""
    fu = np.sort(np.asarray(follow_all, float))
    d = np.asarray(durations, float)
    G = 1.0 - np.searchsorted(fu, d, side="right") / len(fu)
    return 1.0 / np.maximum(G, floor)


def training_set(h, mode):
    if mode == "drop":
        t = h[h.done].copy(); wts = None
    elif mode == "lower":
        t = h.copy(); wts = None
    elif mode == "ipcw":
        t = h[h.done].copy(); wts = censoring_weights(t.obs_h.values, h.follow_h.values)
    else:
        raise ValueError(mode)
    t["dur_h"] = t.obs_h.clip(lower=1 / 60)
    return t, wts


def build(c8, w=150, phi=0.0, seed=0, d=None, predictor="ipcw"):
    """Frozen build(), then (unless predictor == 'original') the runtime predictions are replaced by a
    predictor trained on data observed before CUT."""
    assert predictor in MODES, predictor
    d = d or frozen.D
    if predictor == "original":
        nodes, df, cat, p_hist, tidx, htidx, hist_hours, info = frozen.build(c8, w=w, phi=phi, seed=seed, d=d)
    else:   # the frozen (leaky) predictor would be discarded: skip training it (its outputs are all replaced below)
        orig = frozen.DurationPredictor
        frozen.DurationPredictor = _UnusedPredictor
        try:
            nodes, df, cat, p_hist, tidx, htidx, hist_hours, info = frozen.build(c8, w=w, phi=phi, seed=seed, d=d)
        finally:
            frozen.DurationPredictor = orig
    info["predictor"] = predictor
    if predictor == "original":
        return nodes, df, cat, p_hist, tidx, htidx, hist_hours, info
    h = causal_history(c8, w, d, info["models"])
    t, wts = training_set(h, predictor)
    dp = WeightedDurationPredictor(FEATS, CAT_FEATS).fit(t, sample_weight=wts)
    df["pred_h"] = dp.predict(df)
    new = df.fixed_node < 0
    for k, v in dur_metrics(df.loc[new, "dur_h"].values, df.loc[new, "pred_h"].values).items():
        info["dp_" + k] = float(v)
    info.update(n_hist=int(len(h)), n_hist_done=int(h.done.sum()), n_train=int(len(t)),
                max_train_dur_h=float(t.dur_h.max()), ipcw_max_w=float(wts.max()) if wts is not None else 1.0)
    return nodes, df, cat, p_hist, tidx, htidx, hist_hours, info


def run_one(c8, w, seed, names, phi, predictor, d=None, exact_shape_key=False, done=frozenset(), log=print):
    names = [nm for nm in names if (c8, w, seed, nm, phi, predictor) not in done]
    if not names:
        return
    nodes, df, cat, p_hist, tidx, htidx, hh, info = build(c8, w=w, phi=phi, seed=seed, d=d, predictor=predictor)
    info["window"] = w
    log(json.dumps(info))
    for nm in names:
        pol, kw, use_mix = CONFIGS[nm]
        mp = MixPredictor(cat.K, htidx, hh) if use_mix else None
        t0 = time.time()
        res, _ = simulate(pol, nodes, len(info["models"]), df, cat, p_hist, tidx, mixpred=mp, seed=seed,
                          warmup=0.0, exact_shape_key=exact_shape_key, **kw)
        res.update(name=nm, cluster=c8, seed=seed, phi=phi, secs=time.time() - t0,
                   **{k: v for k, v in info.items() if k not in ("models", "cluster")})
        yield res
        log(c8, w, seed, nm, f"good={res['goodput']:.0f} drop={res['drop_gpu_rate']:.4f} "
            f"pending={res['pending_gpu_rate']:.4f} t={res['secs']:.0f}s")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--clusters", required=True, help="comma-separated 8-char cluster ids")
    ap.add_argument("--windows", required=True, help="comma-separated window start days, e.g. 30,90,150")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--configs", required=True,
                    help="'pinned', 'factorial', or '|'-separated names from: " + ", ".join(CONFIGS))
    ap.add_argument("--phi", type=float, default=0.0)
    ap.add_argument("--predictor", choices=MODES, default="ipcw")
    ap.add_argument("--exact-shape-key", action="store_true")
    ap.add_argument("--data", default=None, help="folder with pod_/srv_ parquet files (default: paths.ASI_WINDOWS)")
    ap.add_argument("--out", required=True)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--resume", action="store_true", help="skip records already in --out")
    g.add_argument("--overwrite", action="store_true", help="replace --out")
    a = ap.parse_args(argv)
    names = GROUPS.get(a.configs) or a.configs.split("|")
    bad = [n for n in names if n not in CONFIGS]
    if bad:
        ap.error(f"unknown configs: {bad}")
    if os.path.exists(a.out) and not (a.resume or a.overwrite):
        ap.error(f"{a.out} exists: pass --resume or --overwrite")
    done = set()
    if a.overwrite and os.path.exists(a.out):
        os.remove(a.out)
    if a.resume and os.path.exists(a.out):
        for line in open(a.out):
            r = json.loads(line)
            done.add((r["cluster"], r["window"], r["seed"], r["name"], r["phi"], r["predictor"]))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    for w in [int(x) for x in a.windows.split(",")]:
        for c8 in a.clusters.split(","):
            for seed in [int(x) for x in a.seeds.split(",")]:
                for res in run_one(c8, w, seed, names, a.phi, a.predictor, d=a.data,
                                   exact_shape_key=a.exact_shape_key, done=frozenset(done),
                                   log=lambda *x: print(*x, flush=True)):
                    with open(a.out, "a") as f:
                        f.write(json.dumps(res) + "\n")


if __name__ == "__main__":
    main()
