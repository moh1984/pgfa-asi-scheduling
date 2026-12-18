"""Loader for Alibaba cluster-trace-gpu-v2023 (OpenB) CSVs."""
import numpy as np
import pandas as pd
from core import Catalogue

from paths import OPENB_CSV
TRACE_DIR = str(OPENB_CSV)


def load_nodes():
    n = pd.read_csv(f"{TRACE_DIR}/openb_node_list_gpu_node.csv")
    models = sorted(n.model.unique())
    tid = {m: i for i, m in enumerate(models)}
    return n, models, tid


def spec_mask(s, tid):
    if not isinstance(s, str) or s == "" or s == "nan":
        return 0
    m = 0
    for x in s.split("|"):
        if x in tid:
            m |= 1 << tid[x]
    return m


def load_pods(name, tid):
    p = pd.read_csv(f"{TRACE_DIR}/openb_pod_list_{name}.csv")
    p["mask"] = [spec_mask(s, tid) for s in p.get("gpu_spec", pd.Series([np.nan] * len(p)))]
    p["milli"] = np.where(p.num_gpu == 1, p.gpu_milli, np.where(p.num_gpu > 1, 1000, 0)).astype(int)
    p["gpu_req"] = np.where((p.num_gpu == 1) & (p.milli < 1000), p.milli / 1000.0, p.num_gpu)
    if "deletion_time" in p:
        p["dur_h"] = (p.deletion_time - p.creation_time).clip(lower=1) / 3600.0
    return p


def build_catalogue(pods, ntypes, keep_mass=0.995):
    """Task types = unique (cpu, #gpu, gpu_milli, gpu-type mask); memory ignored as in FGD.
    Keep most popular types covering `keep_mass` of tasks."""
    key = pods[["cpu_milli", "num_gpu", "milli", "mask"]].astype(int)
    vc = key.value_counts().reset_index(name="cnt")
    vc["cum"] = vc.cnt.cumsum() / vc.cnt.sum()
    vc = vc[vc.cum.shift(fill_value=0) < keep_mass].reset_index(drop=True)
    cat = Catalogue(vc.cpu_milli.values, np.zeros(len(vc)), vc.num_gpu.values, vc.milli.values,
                    vc["mask"].values, ntypes)
    index = {tuple(r): i for i, r in enumerate(vc[["cpu_milli", "num_gpu", "milli", "mask"]].values.tolist())}
    tidx = np.array([index.get(tuple(r), -1) for r in key.values.tolist()])
    return cat, vc.cnt.values.astype(float), tidx
