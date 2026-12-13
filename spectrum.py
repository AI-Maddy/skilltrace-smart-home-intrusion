"""Graph-frequency energy of benign variation, shared-cause benign events, and intrusion footprints.
Writes results/res_spectrum.json."""
import json, os, numpy as np
import sim, detect as D

rng = np.random.default_rng(7)
bins = np.linspace(0, 2, 11)
acc = {k: np.zeros(len(bins) - 1) for k in ('benign noise', 'benign events', 'intrusion')}
for _ in range(200):
    home = sim.make_home(rng); T = 160
    Xa = sim.benign_signals(rng, home, 96 + T, event_rate=0)   # calibration then deployment, one series
    Xc, Xb = Xa[:96], Xa[96:]
    E = sim.benign_events(rng, home, T, 0.06)
    r = sim.run_adversary(rng, home, T)
    sd = Xc.std(0) + 1e-6
    lam, U = np.linalg.eigh(sim.laplacian(home['W']))
    idx = np.clip(np.digitize(lam, bins) - 1, 0, len(bins) - 2)
    for k, sig in (('benign noise', (Xb - Xc.mean(0)) / sd), ('benign events', E / sd), ('intrusion', r['D'] / sd)):
        e = (np.einsum('ij,tjf->tif', U.T, sig) ** 2).sum((0, 2))   # energy per graph frequency
        acc[k] += np.bincount(idx, weights=e, minlength=len(bins) - 1)
out = {'bins': bins.tolist(), **{k: (v / v.sum()).tolist() for k, v in acc.items()}}
os.makedirs('results', exist_ok=True)
json.dump(out, open('results/res_spectrum.json', 'w'), indent=1)
for k in acc:
    print(k, np.round(out[k], 3), 'share above lambda=0.5:', round(sum(out[k][3:]), 3))
