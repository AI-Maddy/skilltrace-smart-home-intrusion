"""Train SkillTrace and the per-device ST-MLP (z) (seed 0, as run_all.py), export their weights for
np_infer.py, and check that the NumPy streaming inference gives the same outputs as the torch models.
The ST-MLP check runs every device on its own (n = 1), as an end device would.
Usage: python3 export_weights.py      writes stnet_weights.npz, stmlp_weights.npz, results/res_npcheck.json
(an existing weights file is reused; delete it to retrain)."""
import os, json, numpy as np, torch
import sim, detect as D, np_infer as NI

MODELS = {'stnet_weights.npz': (True, True), 'stmlp_weights.npz': (False, False)}   # graph, use_r
te = sim.make_dataset(1000, 20); res = {'homes': len(te)}
for fn, (graph, use_r) in MODELS.items():
    m = D.STNet(2 * sim.F if use_r else sim.F, graph=graph)
    if os.path.exists(fn):
        w = np.load(fn); m.load_state_dict({k: torch.tensor(w[k]) for k in w.files if not k.startswith('_')})
    else:
        m = D.train_seq(D.pack_seq(sim.make_dataset(0, 240), 1, int(use_r)), graph=graph, epochs=25, seed=0)
        np.savez(fn, _graph=graph, **{k: v.numpy() for k, v in m.state_dict().items()})
    m.eval(); net = NI.SkillTrace(fn)
    pn, ps, pk, pr, ph = D.predict_seq(m, D.pack_seq(te, 1, int(use_r)))
    err = {k: 0.0 for k in (('node', 'held', 'stage', 'skill', 'tti_rel') if graph else ('node', 'held'))}
    for i, h in enumerate(te):
        X = h['X'].astype(np.float32)
        if graph:
            hm = NI.Home(h['W'], h['Xcal']); net.reset(hm.n); n = hm.n
            for t in range(len(X)):
                o = net.step(hm.A, hm.features(X[t]))
                for k, ref in (('node', pn[i, t, :n]), ('held', ph[i, t, :n]), ('stage', ps[i, t]), ('skill', pk[i, t])):
                    err[k] = max(err[k], float(np.abs(o[k] - ref).max()))
                err['tti_rel'] = max(err['tti_rel'], float(abs(o['tti'] - pr[i, t]) / (1 + abs(pr[i, t]))))
        else:                                    # every device alone, as on an end device
            for v in range(h['n']):
                hm = NI.Home(np.zeros((1, 1)), h['Xcal'][:, v:v + 1]); net.reset(1); one = np.ones((1, 1), np.float32)
                for t in range(len(X)):
                    o = net.step(one, hm.features(X[t, v:v + 1], use_r=False))
                    err['node'] = max(err['node'], float(abs(o['node'][0] - pn[i, t, v])))
                    err['held'] = max(err['held'], float(abs(o['held'][0] - ph[i, t, v])))
    res[fn] = err; print(fn, 'max abs difference NumPy vs torch:', err, flush=True)
    assert max(err.values()) < 1e-3, err
json.dump(res, open('results/res_npcheck.json', 'w'), indent=1)
