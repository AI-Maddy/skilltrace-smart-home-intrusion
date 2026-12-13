"""Reference check of featx.c: recompute the six features in Python from the packets that `featx --dump` prints
and compare with the features it prints. Usage: ./featx --dump > dump.txt; python3 featx_check.py dump.txt"""
import sys, math
from collections import Counter, defaultdict

P, F = defaultdict(list), {}
for line in open(sys.argv[1]):
    a = line.split()
    if a[0] == 'P':
        t, dev, dst, port, ln, fl = map(int, a[1:]); P[(t // 10000, dev)].append((t, dst, port, ln, fl))
    else:
        F[(int(a[1]), int(a[2]))] = list(map(float, a[3:]))
worst = 0
for (w, v), ref in F.items():
    pk = P[(w, v)]; n = len(pk); ts = [p[0] for p in pk]
    ia = [b - a for a, b in zip(ts, ts[1:])]
    if len(ia) > 1 and sum(ia) > 0:
        m = sum(ia) / len(ia); cv = math.sqrt(sum((x - m) ** 2 for x in ia) / (len(ia) - 1)) / m
    else:
        cv = 1.0
    cnt = Counter(p[2] for p in pk); att = sum(p[4] & 1 for p in pk); fails = sum((p[4] >> 1) & 1 for p in pk)
    mine = [n / 10.0, sum(p[3] for p in pk), len({p[1] for p in pk}),
            -sum(c / n * math.log(c / n) for c in cnt.values()), fails / att if att else 0.0, 1 / (1 + cv)]
    d = max(abs(a - b) / (1 + abs(b)) for a, b in zip(ref, mine)); worst = max(worst, d)
print(f'featx vs Python reference: max normalised difference {worst:.1e} over {len(F)} device-windows')
sys.exit(int(worst > 1e-4))
