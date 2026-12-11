"""Merge the per-job result files written by jobs.sh (results/parts/<name>_*.json, in sorted order) into
results/res_<name>.json: lists are concatenated, dictionaries merged, other values taken from the first file."""
import glob, json, sys


def merge(a, b):
    if isinstance(a, dict) and isinstance(b, dict):
        out = dict(a)
        for k, v in b.items():
            out[k] = merge(a[k], v) if k in a else v
        return out
    if isinstance(a, list) and isinstance(b, list):
        return a + b
    return a


for name in sys.argv[1:] or ['main', 'review', 'extra']:
    files = sorted(glob.glob(f'results/parts/{name}_*.json'))
    if not files:
        continue
    res = {}
    for f in files:
        res = merge(res, json.load(open(f)))
    json.dump(res, open(f'results/res_{name}.json', 'w'), indent=1)
    print(name, len(files), 'files')
