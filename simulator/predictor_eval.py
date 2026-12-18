"""Duration-predictor accuracy: real OpenB (v2023) trace (temporal split) and ASI-calibrated workload."""
import json
import numpy as np
import pandas as pd
from openb import load_nodes, load_pods
from exp_dynamic import DurationPredictor, dur_metrics
from run_asi import setup, FEATS, CATF

rows = []
_, _, tid = load_nodes()
p = load_pods("default", tid)
p = p[p.dur_h > 0].sort_values("creation_time").reset_index(drop=True)
cut = len(p) // 2
tr, te = p.iloc[:cut], p.iloc[cut:]
med = np.full(len(te), tr.dur_h.median())
rows.append(dict(dataset="OpenB v2023 (real)", model="Global median", **dur_metrics(te.dur_h.values, med)))
qm = tr.groupby("qos").dur_h.median()
rows.append(dict(dataset="OpenB v2023 (real)", model="Per-QoS median",
                 **dur_metrics(te.dur_h.values, te.qos.map(qm).fillna(tr.dur_h.median()).values)))
dp = DurationPredictor(["cpu_milli", "memory_mib", "num_gpu", "gpu_milli", "qos"], ["qos"]).fit(tr)
rows.append(dict(dataset="OpenB v2023 (real)", model="GBDT (PGFA)", **dur_metrics(te.dur_h.values, dp.predict(te))))

fleet, hist, sim, cat, p_hist, tidx, htidx, dm = setup(0, 1.0)
rows.append(dict(dataset="ASI-calibrated", model="Global median",
                 **dur_metrics(sim.dur_h.values, np.full(len(sim), hist.dur_h.median()))))
jm = hist.groupby("job").dur_h.median()
rows.append(dict(dataset="ASI-calibrated", model="Per-job-type median",
                 **dur_metrics(sim.dur_h.values, sim.job.map(jm).values)))
rows.append(dict(dataset="ASI-calibrated", model="GBDT (PGFA)", **dm))
df = pd.DataFrame(rows)
df.to_csv("results/predictor_accuracy.csv", index=False)
print(df.round(3).to_string())
