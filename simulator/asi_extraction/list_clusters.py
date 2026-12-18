"""Step 1: list every ASI v2026 cluster from ONE hourly server snapshot (downloads only a few MB)
and select clusters with a pre-declared, reproducible rule.

Usage:  python list_clusters.py [--day 0] [--hour 0] [--exclude 2f9611355f71fe804da2606899ddfb36]
Output: clusters.csv (all clusters) and selected_clusters.json (the chosen ones)
"""
import argparse, json, pathlib, struct, zlib
import pyarrow as pa, pyarrow.parquet as pq
import pandas as pd
from remote_zip import BASE, HTTPRange, open_zip

SIZE = 3080121387  # asi_opensource_server_hourly.zip


def read_member(items, name):
    idx = next(k for k, i in enumerate(items) if i['name'] == name)
    i = items[idx]
    length = (items[idx + 1]['offset'] - i['offset']) if idx + 1 < len(items) else 30 + len(name.encode()) + 256 + i['compressed']
    f = HTTPRange(BASE + 'asi_opensource_server_hourly.zip', SIZE)
    f.seek(i['offset']); raw = f.read(length)
    sig, ver, flags, method = struct.unpack_from('<IHHH', raw)
    assert sig == 0x04034b50
    a, b = struct.unpack_from('<HH', raw, 26)
    data = raw[30 + a + b:30 + a + b + i['compressed']]
    if method == 8:
        data = zlib.decompress(data, -15)
    assert zlib.crc32(data) == i['crc'], 'CRC mismatch'
    return pq.ParquetFile(pa.BufferReader(data)).read().to_pandas()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--day', type=int, default=0)
    ap.add_argument('--hour', type=int, default=0)
    ap.add_argument('--exclude', nargs='*', default=['2f9611355f71fe804da2606899ddfb36'],
                    help='clusters to exclude (default: the pilot cluster already used)')
    ap.add_argument('--n-largest', type=int, default=3)
    ap.add_argument('--n-random', type=int, default=2)
    ap.add_argument('--min-gpus', type=int, default=1000)
    ap.add_argument('--seed', type=int, default=2026)
    a = ap.parse_args()
    work = pathlib.Path('alibaba_work'); work.mkdir(exist_ok=True)
    ix = work / 'server_hourly_index.json'
    if ix.exists():
        items = json.loads(ix.read_text())
    else:
        z, _ = open_zip('server_hourly', SIZE)
        items = [{'name': i.filename, 'size': i.file_size, 'compressed': i.compress_size,
                  'offset': i.header_offset, 'crc': i.CRC} for i in z.infolist()]
        ix.write_text(json.dumps(items))
    name = next(i['name'] for i in items if f'day={a.day}/' in i['name'] and f'hour={a.hour:02d}/' in i['name']
                and i['name'].endswith('.parquet'))
    s = read_member(items, name)
    g = s.groupby('cluster_id').agg(servers=('server_id', 'size'), gpus=('gpu_count', 'sum'),
                                    n_models=('gpu_spec_public', 'nunique'),
                                    models=('gpu_spec_public', lambda x: '|'.join(sorted(set(x)))),
                                    asw_nonnull=('asw_id', lambda x: float(x.notna().mean())))
    g = g.sort_values('gpus', ascending=False)
    g.to_csv('clusters.csv')
    print(g.head(25).to_string())
    elig = g[(g.gpus >= a.min_gpus) & (~g.index.isin(a.exclude))]
    largest = list(elig.index[:a.n_largest])
    rest = elig.drop(index=largest)
    rnd = list(rest.sample(n=min(a.n_random, len(rest)), random_state=a.seed).index) if len(rest) else []
    sel = {'rule': f'{a.n_largest} largest by GPU count + {a.n_random} random (seed {a.seed}) among clusters '
                   f'with >= {a.min_gpus} GPUs at day={a.day} hour={a.hour}, excluding {a.exclude}',
           'largest': largest, 'random': rnd, 'clusters': largest + rnd}
    pathlib.Path('selected_clusters.json').write_text(json.dumps(sel, indent=2))
    print(json.dumps(sel, indent=2))


if __name__ == '__main__':
    main()
