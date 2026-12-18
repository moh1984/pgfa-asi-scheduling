import glob, os, re
import pandas as pd, pyarrow.parquet as pq
from paths import ASI_SAMPLE, ASI_PILOT
BASE = str(ASI_SAMPLE)
def load(table):
    parts = []
    for f in sorted(glob.glob(f"{BASE}/{table}/day=*/hour=*/part-000.parquet")):
        m = re.search(r"day=(\d+)/hour=(\d+)", f)
        df = pq.read_table(f).to_pandas()
        df["day"] = int(m.group(1)); df["hour"] = int(m.group(2))
        parts.append(df)
    d = pd.concat(parts, ignore_index=True)
    d["t"] = d.day * 24 + d.hour
    return d


if __name__ == "__main__":
    # builds the E3 pilot inputs: pod.parquet (704,162 rows) and srv.parquet (321,002 rows)
    os.makedirs(ASI_PILOT, exist_ok=True)
    load("asi_opensource_pod_hourly").to_parquet(f"{ASI_PILOT}/pod.parquet", index=False)
    load("asi_opensource_server_hourly").to_parquet(f"{ASI_PILOT}/srv.parquet", index=False)
