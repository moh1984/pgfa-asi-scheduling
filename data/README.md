# Data

Nothing in this folder is committed (see `.gitignore`). The traces are public, but they are large and are distributed by Alibaba, so this repository ships scripts and SHA-256 manifests rather than copies of the data. The scripts read data from `data/` by default. Set `PGFA_DATA` to use another folder:

```bash
export PGFA_DATA=/path/to/data        # Windows PowerShell: $env:PGFA_DATA="D:\pgfa-data"
```

The expected layout is defined in `simulator/paths.py`:

```
data/
├── clusterdata/cluster-trace-gpu-v2023/csv/   OpenB v2023 (E1)
├── asi_pilot_raw/data/                        72-hour single-cluster ASI slice, Hive layout (E3)
├── asi_pilot/                                 pod.parquet, srv.parquet built from the slice
├── ASI_multi/                                 output of asi_extraction/extract_multi.py (E3b, E4, E5)
└── asi_windows/                               pod_<c8>_w<day>.parquet, srv_<c8>_w<day>.parquet
```

## 1. OpenB v2023 (E1)

```bash
git clone --depth 1 https://github.com/alibaba/clusterdata data/clusterdata
```

Only `cluster-trace-gpu-v2023/csv/` is used.

## 2. ASI v2026 records (E3, E3b, E4, E5)

The ASI v2026 trace is published by Alibaba (https://github.com/alibaba/clusterdata, `cluster-trace-gpu-v2026`). The hourly tables are hosted on `tre-clusterdata.oss-cn-hangzhou.aliyuncs.com`. Run the extraction scripts in `simulator/asi_extraction/` on a machine that can reach that host. They download each hourly archive member once and keep only the rows of the selected clusters, with `gpu_request > 0` for pods.

```bash
cd simulator/asi_extraction
python list_clusters.py                       # writes clusters.csv and selected_clusters.json (rule fixed in advance)

# development set (5 clusters, 3 windows; about 17 GB of download)
python extract_multi.py --clusters selected_clusters.json --days 30 31 32 90 91 92 150 151 152

# held-out set (pre-registered test; days 120-122). Use an empty folder, or rename ASI_multi/ first
python extract_multi.py --clusters heldout_clusters.json --days 120 121 122
```

Move the resulting `ASI_multi/` folder (or folders) to `data/ASI_multi/`. Then verify the files against the manifests recorded for the paper:

```bash
cd simulator
python3 scripts/verify_manifest.py asi_extraction/manifest.json          $PGFA_DATA/ASI_multi   # 2,160 files
python3 scripts/verify_manifest.py preregistration/heldout_manifest.json $PGFA_DATA/ASI_multi   # 720 files
```

Build the per-window files used by the experiments:

```bash
DEV="6d5f55ee85c1bb785b2cba94ef7545b3 1f28e063c4e5e1bc48ff55269617dd2f 9089d80baea5f56a3c169801052daa1f da8d7fb8796ea962e14eef38624d8059 3f39b4b673832cdb370477e6042ec0a7"
for d in 30 90 150; do python3 build_windows.py $PGFA_DATA/ASI_multi $PGFA_DATA/asi_windows $d $DEV; done
python3 build_windows.py $PGFA_DATA/ASI_multi $PGFA_DATA/asi_windows 120 $(python3 -c "import json;print(' '.join(json.load(open('asi_extraction/heldout_clusters.json'))['clusters']))")
```

### The E3 pilot slice

E3 uses relative days 0–2 of cluster `2f9611355f71fe804da2606899ddfb36`. With the same scripts:

```bash
echo '{"clusters": ["2f9611355f71fe804da2606899ddfb36"]}' > pilot.json
python extract_multi.py --clusters pilot.json --days 0 1 2
```

Copy `ASI_multi/2f9611355f71fe804da2606899ddfb36/data` to `data/asi_pilot_raw/data`, then run `python3 asi_load_sample.py` in `simulator/`. It writes `pod.parquet` (704,162 rows) and `srv.parquet` (321,002 rows) to `data/asi_pilot/`.

The slice used in the paper was obtained separately. The scripts apply the same filter, but we have not checked byte for byte that they reproduce it; the row counts above are the check.
