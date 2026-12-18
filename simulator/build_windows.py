"""Build per-window parquet files pod_<c8>_w<d0>.parquet / srv_<c8>_w<d0>.parquet from an extracted ASI_multi tree.
Usage: python3 build_windows.py <ROOT ASI_multi dir> <out dir> <d0> [cluster ids...]
t = (day - d0) * 24 + hour."""
import glob, os, re, sys
import pandas as pd, pyarrow.parquet as pq


def load(root, cluster, table, days):
    parts = []
    for f in sorted(glob.glob(f"{root}/{cluster}/data/asi_opensource_{table}/day=*/hour=*/part-*.parquet")):
        m = re.search(r"day=(\d+)/hour=(\d+)", f)
        d, h = int(m.group(1)), int(m.group(2))
        if d not in days:
            continue
        df = pq.read_table(f).to_pandas()
        df["day"] = d; df["hour"] = h
        parts.append(df)
    out = pd.concat(parts, ignore_index=True)
    out["t"] = (out.day - min(days)) * 24 + out.hour
    return out


if __name__ == "__main__":
    root, outd, d0 = sys.argv[1], sys.argv[2], int(sys.argv[3])
    clusters = sys.argv[4:] or sorted(os.listdir(root))
    os.makedirs(outd, exist_ok=True)
    days = [d0, d0 + 1, d0 + 2]
    for c in clusters:
        if not os.path.isdir(f"{root}/{c}"):
            continue
        p = load(root, c, "pod_hourly", days)
        s = load(root, c, "server_hourly", days)
        p.to_parquet(f"{outd}/pod_{c[:8]}_w{d0}.parquet", index=False)
        s.to_parquet(f"{outd}/srv_{c[:8]}_w{d0}.parquet", index=False)
        print(c[:8], "pod rows", len(p), "srv rows", len(s), "hours", p.t.nunique(), s.t.nunique())
