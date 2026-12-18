"""Download, verify and window the ASI v2026 records used by E4/E5 (works on Windows, macOS and Linux).

    python prepare_data.py                 # held-out set first, then the development set
    python prepare_data.py --only heldout  # held-out set only (about 6 GB of download)

For each set it runs asi_extraction/extract_multi.py (resumes if interrupted) in its own folder under
$PGFA_DATA (default ../data), checks every extracted hourly file against the recorded manifest
(row count and CRC-32 of the source member must match; SHA-256 is reported, since it also depends on the
pyarrow version that wrote the file), and builds the per-window files in $PGFA_DATA/asi_windows.
Needs network access to tre-clusterdata.oss-cn-hangzhou.aliyuncs.com.
"""
import argparse, json, subprocess, sys
from pathlib import Path
from paths import DATA, ASI_WINDOWS

HERE = Path(__file__).resolve().parent
SETS = {
    "heldout": dict(clusters=HERE / "asi_extraction" / "heldout_clusters.json", days=[120, 121, 122],
                    manifest=HERE / "preregistration" / "heldout_manifest.json", windows=[120]),
    "dev": dict(clusters=HERE / "asi_extraction" / "selected_clusters.json",
                days=[30, 31, 32, 90, 91, 92, 150, 151, 152],
                manifest=HERE / "asi_extraction" / "manifest.json", windows=[30, 90, 150]),
}


def extract(name, s, workers):
    work = DATA / f"extract_{name}"
    work.mkdir(parents=True, exist_ok=True)
    if (work / "ASI_multi" / "manifest.json").exists():
        print(f"[{name}] already extracted: {work / 'ASI_multi'}")
        return work / "ASI_multi"
    cmd = [sys.executable, str(HERE / "asi_extraction" / "extract_multi.py"), "--clusters", str(s["clusters"]),
           "--workers", str(workers), "--days", *map(str, s["days"])]
    print(f"[{name}] extracting days {s['days']} into {work} (interrupt and rerun to resume)", flush=True)
    subprocess.run(cmd, cwd=work, check=True)
    return work / "ASI_multi"


def verify(name, root, reference):
    new = {(f["cluster"], f["table"], f["member"]): f for f in json.loads((root / "manifest.json").read_text())["files"]}
    ref = {(f["cluster"], f["table"], f["member"]): f for f in json.loads(Path(reference).read_text())["files"]}
    missing = sorted(set(ref) - set(new))
    bad = [k for k in ref if k in new and (new[k]["rows"] != ref[k]["rows"] or new[k]["source_crc32"] != ref[k]["source_crc32"])]
    same_hash = sum(new[k]["sha256"] == ref[k]["sha256"] for k in ref if k in new)
    print(f"[{name}] {len(ref)} recorded files: missing {len(missing)}, row/CRC mismatches {len(bad)}, "
          f"identical SHA-256 {same_hash}/{len(ref)}")
    for k in (missing + bad)[:10]:
        print("   problem:", k)
    if missing or bad:
        sys.exit(f"[{name}] extracted data differ from the recorded manifest; stopping")
    return True


def build(name, root, s):
    ids = json.loads(Path(s["clusters"]).read_text())["clusters"]
    for d0 in s["windows"]:
        cmd = [sys.executable, str(HERE / "build_windows.py"), str(root), str(ASI_WINDOWS), str(d0), *ids]
        print(f"[{name}] building windows w{d0}", flush=True)
        subprocess.run(cmd, cwd=HERE, check=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--only", choices=list(SETS))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--skip-extract", action="store_true", help="verify and build from an existing extraction")
    a = ap.parse_args()
    for name in ([a.only] if a.only else ["heldout", "dev"]):
        s = SETS[name]
        root = DATA / f"extract_{name}" / "ASI_multi" if a.skip_extract else extract(name, s, a.workers)
        verify(name, root, s["manifest"])
        build(name, root, s)
    print("data ready in", ASI_WINDOWS)


if __name__ == "__main__":
    main()
