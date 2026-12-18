"""Step 2: extract several clusters and several day-windows from the official ASI v2026 archives
in ONE pass (each hourly member is downloaded once and filtered for all selected clusters).

Usage:  python extract_multi.py --clusters selected_clusters.json --days 30 31 32 90 91 92 150 151 152
Output: ASI_multi/<cluster_id>/data/asi_opensource_{pod,server}_hourly/day=D/hour=H/part-000.parquet
        ASI_multi/manifest.json
Download volume: ~79 MB per hourly pod member, i.e. ~1.9 GB per day, independent of the number of clusters.
"""
import argparse, concurrent.futures, hashlib, json, pathlib, struct, zlib
import pyarrow as pa, pyarrow.parquet as pq, pyarrow.compute as pc
from remote_zip import BASE, HTTPRange, open_zip

SIZES = {'pod_hourly': 351803513445, 'server_hourly': 3080121387}
OUT = pathlib.Path('ASI_multi')


def index(table):
    work = pathlib.Path('alibaba_work'); work.mkdir(exist_ok=True)
    ix = work / f'{table}_index.json'
    if ix.exists():
        return json.loads(ix.read_text())
    z, _ = open_zip(table, SIZES[table])
    items = [{'name': i.filename, 'size': i.file_size, 'compressed': i.compress_size,
              'offset': i.header_offset, 'crc': i.CRC} for i in z.infolist()]
    ix.write_text(json.dumps(items))
    return items


def task(table, i, length, clusters):
    f = HTTPRange(BASE + f'asi_opensource_{table}.zip', SIZES[table])
    f.seek(i['offset']); raw = f.read(length)
    sig, ver, flags, method = struct.unpack_from('<IHHH', raw)
    assert sig == 0x04034b50 and not flags & 1
    a, b = struct.unpack_from('<HH', raw, 26)
    data = raw[30 + a + b:30 + a + b + i['compressed']]
    if method == 8:
        data = zlib.decompress(data, -15)
    assert len(data) == i['size'] and zlib.crc32(data) == i['crc'], 'ZIP CRC mismatch'
    t = pq.ParquetFile(pa.BufferReader(data)).read()
    out = []
    for c in clusters:
        tc = t.filter(pc.equal(t['cluster_id'], c))
        if table == 'pod_hourly':
            tc = tc.filter(pc.greater(tc['gpu_request'], 0))
        path = OUT / c / 'data' / i['name']
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(tc, path, compression='zstd')
        out.append({'cluster': c, 'table': table, 'member': i['name'], 'source_crc32': f"{i['crc']:08x}",
                    'rows': tc.num_rows, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--clusters', default='selected_clusters.json')
    ap.add_argument('--days', type=int, nargs='+', required=True)
    ap.add_argument('--workers', type=int, default=4)
    a = ap.parse_args()
    clusters = json.loads(pathlib.Path(a.clusters).read_text())['clusters']
    OUT.mkdir(exist_ok=True)
    jobs = []
    for table in SIZES:
        items = index(table)
        for k, i in enumerate(items):
            if i['name'].endswith('.parquet') and any(f'/day={d}/' in i['name'] for d in a.days):
                length = (items[k + 1]['offset'] - i['offset']) if k + 1 < len(items) else 30 + len(i['name'].encode()) + 256 + i['compressed']
                jobs.append((table, i, length))
    print(f'{len(jobs)} hourly members to fetch for {len(clusters)} clusters', flush=True)
    results = []
    done_file = OUT / 'manifest.partial.json'
    done = {r['member'] for r in json.loads(done_file.read_text())} if done_file.exists() else set()
    results = json.loads(done_file.read_text()) if done_file.exists() else []
    jobs = [j for j in jobs if j[1]['name'] not in done]   # resume support
    with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool:
        fs = [pool.submit(task, *j, clusters) for j in jobs]
        for n, fut in enumerate(concurrent.futures.as_completed(fs), 1):
            r = fut.result(); results.extend(r)
            print(f"{n}/{len(jobs)} {r[0]['member']} rows=" + ",".join(str(x['rows']) for x in r), flush=True)
            done_file.write_text(json.dumps(results))
    (OUT / 'manifest.json').write_text(json.dumps({'source': BASE, 'clusters': clusters, 'days': a.days,
                                                   'pod_filter': 'cluster_id in clusters AND gpu_request > 0',
                                                   'files': results}, indent=2))
    done_file.unlink(missing_ok=True)
    print('done ->', OUT)


if __name__ == '__main__':
    main()
