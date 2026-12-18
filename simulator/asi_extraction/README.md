# ASI v2026 multi-cluster extraction (for the PGFA study)

Requirements: Python 3.10+, `pip install pyarrow pandas`, a machine that can reach
https://tre-clusterdata.oss-cn-hangzhou.aliyuncs.com (the same machine that produced the 72-hour sample).

## Step 1 - list clusters and select them by a pre-declared rule (downloads a few MB)
    python list_clusters.py
Writes clusters.csv (all clusters at day 0, hour 0: servers, GPUs, GPU models, ASW coverage) and
selected_clusters.json. Default rule: the 3 largest clusters by GPU count + 2 random clusters (seed 2026)
among clusters with >= 1,000 GPUs, excluding the pilot cluster 2f9611355f71fe804da2606899ddfb36.
Keep this rule unchanged so the selection is reproducible and not cherry-picked.

## Step 2 - extract the selected clusters for three disjoint 72-hour windows
    python extract_multi.py --days 30 31 32 90 91 92 150 151 152
Each hourly member is downloaded once and filtered for all selected clusters.
Volume: about 1.9 GB of download per day (about 17 GB for 9 days), regardless of the number of clusters.
RAM: about 1-2 GB with the default 4 workers. The script resumes if interrupted.
Output: ASI_multi/<cluster_id>/data/... in the same layout as the 72-hour sample, plus ASI_multi/manifest.json.

## Step 3 - send it back
Zip each cluster folder separately, e.g. ASI_multi/<cluster_id>  ->  <cluster_id>.zip, plus manifest.json.
Each cluster x 9 days is expected to be roughly 50-150 MB.

Tested offline against local archives built from the 72-hour sample (row counts identical);
not tested against the live server from this environment, because that host is blocked here.
