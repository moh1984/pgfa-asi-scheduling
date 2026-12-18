"""Check an extracted ASI_multi folder against an extraction manifest (SHA-256 and row counts).
Usage: python3 scripts/verify_manifest.py <manifest.json> <ASI_multi folder>
Development data: asi_extraction/manifest.json; held-out data: preregistration/heldout_manifest.json."""
import hashlib
import json
import sys
from pathlib import Path

import pyarrow.parquet as pq

man = json.load(open(sys.argv[1]))
root = Path(sys.argv[2])
missing = bad_hash = bad_rows = 0
for e in man["files"]:
    p = root / e["cluster"] / "data" / e["member"]
    if not p.exists():
        missing += 1; continue
    if hashlib.sha256(p.read_bytes()).hexdigest() != e["sha256"]:
        bad_hash += 1
    if pq.read_metadata(p).num_rows != e["rows"]:
        bad_rows += 1
print(f"files in manifest: {len(man['files'])}; missing: {missing}; hash mismatches: {bad_hash}; row mismatches: {bad_rows}")
sys.exit(1 if (missing or bad_hash or bad_rows) else 0)
