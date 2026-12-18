"""Data locations. Set PGFA_DATA to the folder that holds the downloaded/extracted data (default: ../data)."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = Path(os.environ.get("PGFA_DATA", ROOT.parent / "data"))
OPENB_CSV = DATA / "clusterdata" / "cluster-trace-gpu-v2023" / "csv"   # git clone https://github.com/alibaba/clusterdata
ASI_SAMPLE = DATA / "asi_pilot_raw" / "data"     # 72-hour single-cluster slice (Hive layout)
ASI_PILOT = DATA / "asi_pilot"                    # pod.parquet / srv.parquet built by asi_load_sample.py
ASI_MULTI_RAW = DATA / "ASI_multi"                # output folder of asi_extraction/extract_multi.py
ASI_WINDOWS = DATA / "asi_windows"                # pod_<c8>_w<day>.parquet / srv_... built by build_windows.py
