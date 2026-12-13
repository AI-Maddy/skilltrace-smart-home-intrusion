"""Sensitivity experiments for v3. Each part saves to results/res_extra.json as it finishes.
Usage: python3 exp_extra.py [part ...]   parts: budget graph stealth tau latency"""
import sys, json, os, time, copy, numpy as np, torch
import sim, detect as D, metrics as M

parts = sys.argv[1:] or ['tau', 'stealth', 'graph', 'budget', 'latency']
path = os.environ.get('OUT', 'results/res_extra.json')
res = json.load(open(path)) if os.path.exists(path) else {}
save = lambda: json.dump(res, open(path, 'w'), indent=1)


def learned_eval(m, te, uz=1, ur=1):
    Q = D.pack_seq(te, uz, ur); pn = D.predict_seq(m, Q)[0]
    sc = [pn[i][:, :h['n']] for i, h in enumerate(te)]
    r = M.node_metrics(sc, te); r.update(M.incident_metrics(sc, te)); r['event_fa'] = M.event_false_alarms(sc, te)
    return r


def unsup_eval(f, te):
    sc = [f(h) for h in te]
    r = M.node_metrics(sc, te); r.update(M.incident_metrics(sc, te)); r['event_fa'] = M.event_false_alarms(sc, te)
    return r


SEEDS = [int(s) for s in os.environ['SEEDS'].split()] if os.environ.get('SEEDS') else [0, 1]
if 'tau' in parts:   # GSP filter strength, chosen on validation homes (seeds 500+), not on test homes
    for seed in SEEDS:
        te = sim.make_dataset(500 + seed, 120)
        for tau in [0.125, 0.25, 0.5, 1, 2, 4, 8, 16]:
            res.setdefault('tau', {}).setdefault(str(tau), []).append(unsup_eval(lambda h: D.score_gsp(h, tau=tau), te))
    save(); print('tau done', flush=True)

models = {}
def trained(seed, name, n_train=240):
    key = (seed, name, n_train)
    if key not in models:
        uz, ur, g = {'ST-GNN (z,r)': (1, 1, 1), 'ST-MLP (z)': (1, 0, 0)}[name]
        models[key] = D.train_seq(D.pack_seq(sim.make_dataset(seed, n_train), uz, ur), graph=bool(g), epochs=25, seed=seed)
    return models[key]

if 'stealth' in parts:   # how fast the adversary learns stealth (test-time shift; trained at 0.015)
    for seed in SEEDS:
        for sr in [0.0, 0.015, 0.04, 0.08]:
            te = sim.make_dataset(6000 + seed, 120, stealth_rate=sr)
            d = res.setdefault('stealth', {}).setdefault(str(sr), {})
            d.setdefault('Isolated z-score', []).append(unsup_eval(D.score_isolated, te))
            d.setdefault('GSP high-pass', []).append(unsup_eval(D.score_gsp, te))
            d.setdefault('ST-MLP (z)', []).append(learned_eval(trained(seed, 'ST-MLP (z)'), te, 1, 0))
            d.setdefault('ST-GNN (z,r)', []).append(learned_eval(trained(seed, 'ST-GNN (z,r)'), te))
        save(); print('stealth seed', seed, flush=True)

if 'graph' in parts:     # wrong graph at test time: drop or add a fraction of edges
    for seed in SEEDS:
        base = sim.make_dataset(1000 + seed, 120)
        for mode, frac in [('none', 0), ('drop', 0.3), ('drop', 0.6), ('add', 0.3), ('add', 0.6)]:
            rng = np.random.default_rng(seed)
            te = []
            for h in base:
                h = dict(h); W = h['W'].copy(); n = h['n']
                iu = np.triu_indices(n, 1)
                if mode == 'drop':
                    e = np.nonzero(W[iu] > 0)[0]; k = rng.choice(e, int(frac * len(e)), replace=False)
                    W[iu[0][k], iu[1][k]] = 0
                elif mode == 'add':
                    ne = np.nonzero(W[iu] == 0)[0]; m = int(frac * (W[iu] > 0).sum())
                    k = rng.choice(ne, min(m, len(ne)), replace=False); W[iu[0][k], iu[1][k]] = rng.uniform(0.4, 1.0, len(k))
                W = np.triu(W, 1); W = W + W.T; h['W'] = W; te.append(h)
            d = res.setdefault('graph', {}).setdefault(f'{mode} {frac}', {})
            d.setdefault('GSP high-pass', []).append(unsup_eval(D.score_gsp, te))
            d.setdefault('ST-GNN (z,r)', []).append(learned_eval(trained(seed, 'ST-GNN (z,r)'), te))
        save(); print('graph seed', seed, flush=True)

if 'budget' in parts:    # how many labelled training homes are needed
    for seed in SEEDS:
        te = sim.make_dataset(1000 + seed, 120)
        for n_train in [15, 30, 60, 120, 240]:
            d = res.setdefault('budget', {}).setdefault(str(n_train), {})
            for name, (uz, ur) in [('ST-MLP (z)', (1, 0)), ('ST-GNN (z,r)', (1, 1))]:
                d.setdefault(name, []).append(learned_eval(trained(seed, name, n_train), te, uz, ur))
            save(); print('budget', seed, n_train, flush=True)

if 'latency' in parts:   # CPU cost per window for one home (single thread)
    torch.set_num_threads(1)
    m = trained(0, 'ST-GNN (z,r)')
    out = {}
    for n in (12, 28, 40):
        h = sim.make_dataset(9, 1, n_range=(n, n))[0]
        t = time.perf_counter(); [D.features(h) for _ in range(5)]; tf = (time.perf_counter() - t) / 5 / len(h['X'])
        P = D.pack_seq([h])
        with torch.no_grad():
            t = time.perf_counter(); [m(P['X'], P['A'], P['M']) for _ in range(5)]; tm = (time.perf_counter() - t) / 5 / len(h['X'])
        out[str(n)] = {'features_ms': 1e3 * tf, 'model_ms': 1e3 * tm}
    out['params'] = sum(p.numel() for p in m.parameters())
    res['latency'] = out; save(); print('latency', out, flush=True)
