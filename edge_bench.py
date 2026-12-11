"""Per-window cost of each part of the detector, NumPy only (no PyTorch): runs on 32-bit ARM Linux
(armv6/armv7) and on 64-bit machines. Needs sim.py, np_infer.py and the two weights files.
Usage: python3 edge_bench.py [--loop SECONDS]        writes edge_bench_<arch>.json

Device classes timed (one CPU thread, streaming, one window at a time):
  end device : z-score of its own statistics + the per-device model (ST-MLP (z)) on its own windows
  hub n      : for a home of n = 12, 28, 40 devices, the z-scores and GSP residual of all devices
               and the SkillTrace step (graph layers, device GRUs, home GRU and heads)
With --loop the hub pipeline for 28 devices runs continuously for SECONDS, for a USB power meter."""
import os
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(v, '1')
import json, platform, resource, sys, time
import numpy as np
import sim, np_infer as NI

REP = 3


def per_window(fn, T):
    """Median over REP passes of the mean time per window, in ms."""
    ts = []
    for _ in range(REP):
        t = time.perf_counter(); fn(); ts.append((time.perf_counter() - t) / T)
    return 1e3 * float(np.median(ts))


here = os.path.dirname(os.path.abspath(__file__))
st = NI.SkillTrace(os.path.join(here, 'stnet_weights.npz'))
mlp = NI.SkillTrace(os.path.join(here, 'stmlp_weights.npz'))
out = {'machine': platform.machine(), 'bits': platform.architecture()[0], 'numpy': np.__version__}   # no host or OS details

# ---- end device: one device on its own traffic
h = sim.make_dataset(9, 1, n_range=(12, 12))[0]; X = h['X'].astype(np.float32); T = len(X)
dev = NI.Home(np.zeros((1, 1)), h['Xcal'][:, :1]); one = np.ones((1, 1), np.float32)
x1 = [X[t, :1] for t in range(T)]; z1 = [dev.features(x, use_r=False) for x in x1]


def dev_model():
    mlp.reset(1)
    for z in z1:
        mlp.step(one, z, home=False)


out['end_device'] = {'zscore_ms': per_window(lambda: [dev.features(x, use_r=False) for x in x1], T),
                     'model_ms': per_window(dev_model, T),
                     'state_floats': mlp.hid}
m1 = NI.macs(1, graph=False, use_r=False); m1['total'] -= m1.pop('home_gru_heads')   # skipped on the device
out['end_device']['macs'] = m1
dw = [k for k in mlp.w if not k.startswith(('gru.', 'stage.', 'skill.', 'tti.'))]
out['end_device']['weights_kb_float32'] = 4 * sum(mlp.w[k].size for k in dw) / 1024
out['end_device']['total_ms'] = out['end_device']['zscore_ms'] + out['end_device']['model_ms']

# ---- hub: whole home
for n in (12, 28, 40):
    h = sim.make_dataset(9, 1, n_range=(n, n))[0]; X = h['X'].astype(np.float32); T = len(X)
    hm = NI.Home(h['W'], h['Xcal']); xs = [hm.features(x) for x in X]
    E = int((h['W'] > 0).sum())

    def model():
        st.reset(n)
        for x in xs:
            st.step(hm.A, x)

    zs = per_window(lambda: [(x - hm.mu) / hm.sd for x in X], T)
    feats = per_window(lambda: [hm.features(x) for x in X], T)
    r = {'zscore_ms': zs, 'gsp_residual_ms': feats - zs, 'skilltrace_ms': per_window(model, T),
         'macs': NI.macs(n), 'macs_sparse_graph': NI.macs(n, edges=E)['total'], 'edges': E,
         'state_floats': n * st.hid + st.hid}
    r['total_ms'] = feats + r['skilltrace_ms']
    out[f'hub_{n}'] = r
out['weights_kb_float32'] = {'skilltrace': 4 * sum(v.size for v in st.w.values()) / 1024,
                             'per_device_model': 4 * sum(v.size for v in mlp.w.values()) / 1024}
ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
out['peak_rss_mb'] = ru / (1024 * 1024 if sys.platform == 'darwin' else 1024)
print(json.dumps(out, indent=1), flush=True)
json.dump(out, open(f'edge_bench_{platform.machine()}.json', 'w'), indent=1)

if '--loop' in sys.argv:
    secs = float(sys.argv[sys.argv.index('--loop') + 1])
    h = sim.make_dataset(9, 1, n_range=(28, 28))[0]; X = h['X'].astype(np.float32)
    hm = NI.Home(h['W'], h['Xcal']); st.reset(28); end = time.time() + secs; k = 0
    while time.time() < end:
        st.step(hm.A, hm.features(X[k % len(X)])); k += 1
    print(json.dumps({'loop_seconds': secs, 'windows_per_second': k / secs}), flush=True)
