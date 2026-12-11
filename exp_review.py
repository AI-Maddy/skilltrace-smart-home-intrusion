"""Experiments added after the internal review. Writes results/res_review.json (each part saves as it ends).
Usage: python3 exp_review.py [part ...]   parts: unsup robust
  unsup : label-free learned baselines (unsup.py) on the synthetic test conditions
  robust: tests the simulator does not train on: benign events that hit groups outside the graph,
          perturbed attack footprints, and a mimicry adversary that shapes its footprint like a
          vendor event spread over the vendor group."""
import sys, json, os, numpy as np
import sim, detect as D, metrics as M, unsup as U

parts = sys.argv[1:] or ['unsup', 'robust']
path = os.environ.get('OUT', 'results/res_review.json')
SEEDS = [int(s) for s in os.environ['SEEDS'].split()] if os.environ.get('SEEDS') else None
res = json.load(open(path)) if os.path.exists(path) else {}
save = lambda: json.dump(res, open(path, 'w'), indent=1)
NTR, NTE = 240, 120
UNSUP_L = {'Autoencoder': 'ae', 'GRU forecaster': 'gru', 'Graph forecaster': 'graph'}


def ev(sc, te):
    r = M.node_metrics(sc, te); r.update(M.incident_metrics(sc, te)); r['event_fa'] = M.event_false_alarms(sc, te)
    return r


def learned_scores(m, te, uz, ur):
    pn = D.predict_seq(m, D.pack_seq(te, uz, ur))[0]
    return [pn[i][:, :h['n']] for i, h in enumerate(te)]


def learned(m, te, uz, ur):
    return ev(learned_scores(m, te, uz, ur), te)


# ---------------------------------------------------------------- robustness conditions
CIRCUIT = np.array([0.4, 0.2, 0.3, 0.4, 1.0, 0.0])   # e.g. a power-circuit blip: reconnect storm


def off_graph(rng, home, r, T, rate=0.03):
    """Extra benign events on random device groups that no graph edge describes."""
    n = home['n']; E = np.zeros((T, n, sim.F)); t = 0
    while t < T:
        if rng.random() < rate:
            who = np.nonzero(rng.random(n) < 0.3)[0]; d = int(rng.integers(2, 7))
            E[t:t + d, who] += CIRCUIT * rng.uniform(0.8, 1.6) * rng.uniform(0.8, 1.2, (len(who), 1))
            t += d
        t += 1
    return r, E


_R = np.linalg.qr(np.random.default_rng(77).standard_normal((sim.F, sim.F)))[0]


def perturbed(rng, home, r, T):
    """Every footprint vector keeps its size but turns half way towards a fixed random direction."""
    Dm = r['D']; mag = np.linalg.norm(Dm, axis=-1, keepdims=True)
    u = Dm / np.maximum(mag, 1e-9)
    d = np.abs(0.5 * u + 0.5 * u @ _R.T); d /= np.maximum(np.linalg.norm(d, axis=-1, keepdims=True), 1e-9)
    r = dict(r); r['D'] = mag * d
    return r, np.zeros_like(Dm)


VDIR = sim.EVENTS['vendor'] / np.linalg.norm(sim.EVENTS['vendor'])


def mimicry(rng, home, r, T):
    """Non-impact actions take the shape of a vendor-cloud event: same size on the acting device,
    0.6 of it on every other device of the same vendor, all in the vendor-event direction."""
    Dm = r['D'].copy(); A = r['A']
    for t, v in zip(*np.nonzero((A > 0) & (A < 5))):
        mag = np.linalg.norm(Dm[t, v])
        Dm[t, v] = mag * VDIR
        for g in np.nonzero(home['vendor'] == home['vendor'][v])[0]:
            if g != v:
                Dm[t, g] += 0.6 * mag * VDIR
    r = dict(r); r['D'] = Dm
    return r, np.zeros_like(Dm)


if 'unsup' in parts:
    HAVE_REAL = False
    for seed in SEEDS or range(5):
        tr = sim.make_dataset(seed, NTR)
        TE = {'main': sim.make_dataset(1000 + seed, NTE), 'events x3': sim.make_dataset(2000 + seed, NTE, event_rate=0.09),
              'expert only': sim.make_dataset(5000 + seed, NTE, adv_mix=('expert',))}
        if HAVE_REAL and seed < 3:   # the same homes as run_real.py
            alld = range(len(real.devices))
            TR_r = {'all': RF.make_dataset_real(real.split(0, 0.5, alld), seed, NTR),
                    'seen': RF.make_dataset_real(real.split(0, 0.5, seen), 100 + seed, NTR)}
            TE_r = {'real': ('all', RF.make_dataset_real(real.split(0.5, 1.01, alld), 1000 + seed, NTE)),
                    'real, unseen devices': ('seen', RF.make_dataset_real(real.split(0.5, 1.01, held), 2000 + seed, NTE))}
        for nm, kind in UNSUP_L.items():
            m = U.train(tr, kind, epochs=20, seed=seed)
            for cond, te in TE.items():
                res.setdefault('unsup', {}).setdefault(cond, {}).setdefault(nm, []).append(ev(U.scores(m, te), te))
            if HAVE_REAL and seed < 3:
                for trn in TR_r:
                    m = U.train(TR_r[trn], kind, epochs=20, seed=seed)
                    for cond, (t_, te) in TE_r.items():
                        if t_ == trn:
                            res['unsup'].setdefault(cond, {}).setdefault(nm, []).append(ev(U.scores(m, te), te))
            save(); print('unsup', seed, nm, {c: round(res['unsup'][c][nm][-1]['before_impact'], 2) for c in res['unsup']}, flush=True)

if 'robust' in parts:
    CONDS = {'off-graph events': off_graph, 'perturbed footprints': perturbed, 'mimicry adversary': mimicry}
    for seed in SEEDS or range(3):
        tr = sim.make_dataset(seed, NTR)
        TE = {c: sim.make_dataset(6000 + seed, NTE, post=f) for c, f in CONDS.items()}
        TE['main'] = sim.make_dataset(1000 + seed, NTE)   # same homes as run_all.py, for the augmented model
        out = res.setdefault('robust', {})
        for nm, f in {'Isolated z-score': D.score_isolated, 'GSP high-pass': D.score_gsp,
                      'GSP + CUSUM': D.score_gsp_cusum}.items():
            for c, te in TE.items():
                out.setdefault(c, {}).setdefault(nm, []).append(ev([f(h) for h in te], te))
        for nm, kind in (('GRU forecaster', 'gru'), ('Graph forecaster', 'graph')):
            m = U.train(tr, kind, epochs=20, seed=seed)
            for c, te in TE.items():
                out.setdefault(c, {}).setdefault(nm, []).append(ev(U.scores(m, te), te))
        # SkillTrace trained with off-graph events as augmentation (a different random draw from the tests)
        tr_aug = sim.make_dataset(seed, NTR, post=off_graph)
        for nm, (uz, ur, g, data) in {'ST-MLP (z)': (1, 0, 0, tr), 'ST-GNN (z,r)': (1, 1, 1, tr),
                                      'ST-GNN (z,r) + off-graph aug.': (1, 1, 1, tr_aug)}.items():
            m = D.train_seq(D.pack_seq(data, uz, ur), graph=bool(g), epochs=25, seed=seed)
            for c, te in TE.items():
                sc = learned_scores(m, te, uz, ur)
                out.setdefault(c, {}).setdefault(nm, []).append(ev(sc, te))
                if nm != 'ST-MLP (z)':   # OR-combination with the label-free GSP + CUSUM detector
                    out[c].setdefault(nm.replace('ST-GNN (z,r)', 'SkillTrace') + ' OR GSP+CUSUM', []).append(
                        ev(M.combine(sc, [D.score_gsp_cusum(h) for h in te], te), te))
        save(); print('robust', seed, {c: {k: round(v[-1]['before_impact'], 2) for k, v in out[c].items()} for c in out}, flush=True)
print('done')
