import glob, re
import pandas as pd, pyarrow.parquet as pq
from paths import ASI_MULTI_RAW
ROOT = str(ASI_MULTI_RAW)
def load(cluster, table, days=None):
    parts = []
    for f in sorted(glob.glob(f"{ROOT}/{cluster}/data/asi_opensource_{table}/day=*/hour=*/part-000.parquet")):
        m = re.search(r"day=(\d+)/hour=(\d+)", f); d, h = int(m.group(1)), int(m.group(2))
        if days is not None and d not in days: continue
        df = pq.read_table(f).to_pandas(); df["day"] = d; df["hour"] = h; parts.append(df)
    out = pd.concat(parts, ignore_index=True)
    out["t"] = (out.day - out.day.min()) * 24 + out.hour
    return out
