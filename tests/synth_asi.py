"""Small synthetic tables in the ASI window format (pod_<c8>_w<w>.parquet, srv_<c8>_w<w>.parquet) for tests.
They exercise the code paths only; they are not calibrated to ASI."""
import numpy as np, pandas as pd

JOBS = ["online_inference", "offline_inference", "training", "dev"]


def make(out_dir, c8="synth001", w=120, seed=0, n_srv=(24, 24), rate=40.0, hours=72, nv_share=0.7):
    rng = np.random.default_rng(seed)
    servers = [("NV", "A100")] * n_srv[0] + [("XPU", "XPU-B")] * n_srv[1]
    srv_ids = [f"s{i:03d}" for i in range(len(servers))]
    srv = pd.DataFrame([dict(t=t, server_id=sid, gpu_spec_public=m, gpu_count=8, cpu_capacity_cores=128.0)
                        for t in range(hours) for sid, (_, m) in zip(srv_ids, servers)])
    by_model = {m: [sid for sid, (_, mm) in zip(srv_ids, servers) if mm == m] for m in ("A100", "XPU-B")}
    n = rng.poisson(rate * (hours + 30))
    start = rng.uniform(-30, hours, n)                       # some pods start before the window (residents)
    dur = np.exp(rng.normal(np.log(2.5), 1.3, n)).clip(1 / 60, 200)
    req = rng.choice([0.25, 0.5, 1, 1, 1, 2, 4, 8], n)
    model = rng.choice(["A100", "XPU-B"], n, p=[nv_share, 1 - nv_share])
    job = rng.choice(JOBS, n, p=[0.5, 0.3, 0.15, 0.05])
    rows = []
    for i in range(n):
        s, e = start[i], start[i] + dur[i]
        if e <= 0:
            continue
        sid = by_model[model[i]][rng.integers(len(by_model[model[i]]))]
        genai = bool(rng.random() < 0.5)
        for t in range(max(0, int(np.floor(s))), min(hours, int(np.ceil(e)))):
            ov = min(e, t + 1) - max(s, t)
            if ov <= 0:
                continue
            rows.append(dict(pod_id=f"p{i:06d}", t=t, gpu_spec_public=model[i], gpu_request=float(req[i]),
                             cpu_request_cores=float(4 * max(req[i], 1)), priority_class=rng.choice(["HP", "LP"]),
                             job_type_public=job[i], model_type_public="genai" if genai else "dnn",
                             is_genai_request=genai, used_gpu_hours=float(req[i] * ov), server_id=sid,
                             state_public="Running"))
    pod = pd.DataFrame(rows)
    # per-pod attributes must be constant across hours
    for col in ["priority_class"]:
        pod[col] = pod.groupby("pod_id")[col].transform("first")
    pod.to_parquet(f"{out_dir}/pod_{c8}_w{w}.parquet", index=False)
    srv.to_parquet(f"{out_dir}/srv_{c8}_w{w}.parquet", index=False)
    return c8, w
