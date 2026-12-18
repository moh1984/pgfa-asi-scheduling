import sys, pandas as pd, numpy as np
NV = {"H20", "L20", "A10", "A100", "A800", "H800", "A30"}
def char(d, c8, w, std_ex=False):
    p = pd.read_parquet(f"{d}/pod_{c8}_w{w}.parquet"); s = pd.read_parquet(f"{d}/srv_{c8}_w{w}.parquet")
    cap_h = s.groupby("t").gpu_count.sum()
    use_h = p.groupby("t").used_gpu_hours.sum()
    occ_h = (use_h / cap_h).dropna()
    capm = s.groupby(["t", "gpu_spec_public"]).gpu_count.sum().groupby("gpu_spec_public").mean()
    usem = p.groupby(["t", "gpu_spec_public"]).used_gpu_hours.sum().groupby("gpu_spec_public").sum() / 72
    occm = (usem / capm)
    q = p[p.state_public != "Standby"] if std_ex else p
    first = q.groupby("pod_id").t.min()
    newids = first[first >= 24].index
    nq = q[q.pod_id.isin(newids)]
    dem = nq.drop_duplicates("pod_id").groupby("gpu_spec_public").gpu_request.sum()
    share_cap = capm / capm.sum(); share_dem = (dem / dem.sum()).reindex(capm.index).fillna(0)
    big = share_cap >= 0.05
    ratio = (share_dem / share_cap)[big]
    nv = capm[[m in NV for m in capm.index]].sum() / capm.sum()
    nvd = dem[[m in NV for m in dem.index]].sum() / dem.sum()
    sig = (nvd / nv - 1) if 0.05 <= nv <= 0.95 else np.nan
    pods = p.drop_duplicates("pod_id")
    return dict(window=w, cluster=c8, gpus=int(cap_h.iloc[0]), models=len(capm), occ=occ_h.mean(), occ_p05=occ_h.quantile(.05),
                min_model_occ=occm[big].min(), max_model_occ=occm[big].max(), ratio_min=ratio.min(), ratio_max=ratio.max(),
                nv_cap=nv, sigma_vendor=sig, frac_pods=(pods.gpu_request < 1).mean(),
                standby=(p.state_public == "Standby").mean(), new_pods=len(newids))
if __name__ == "__main__":
    print(pd.DataFrame([char(sys.argv[1], sys.argv[2], int(sys.argv[3]))]).T)
