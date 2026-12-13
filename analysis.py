"""Per-adversary-class breakdown, stage confusion and skill trajectories (seed 0).
Writes results/res_analysis.json."""
import json, numpy as np
import sim, detect as D, metrics as M
from sklearn.metrics import confusion_matrix

tr = sim.make_dataset(0, 240); te = sim.make_dataset(1000, 240)
out = {'per_class': {}, 'traj': {}}
models = {}
for nm, (ur, g) in {'ST-GNN (z,r)': (1, 1), 'ST-MLP (z,r)': (1, 0)}.items():   # ST-MLP (z) is not in this table
    m = D.train_seq(D.pack_seq(tr, 1, ur), graph=bool(g), temporal=True, epochs=25, seed=0)
    Q = D.pack_seq(te, 1, ur); models[nm] = D.predict_seq(m, Q)[:4] + [Q]
scores = {'Isolated z-score': [D.score_isolated(h) for h in te], 'GSP high-pass': [D.score_gsp(h) for h in te]}
for nm, (pn, ps, pk, pr, Q) in models.items():
    scores[nm] = [pn[i][:, :h['n']] for i, h in enumerate(te)]
for nm, sc in scores.items():
    for cls in ('novice', 'intermediate', 'expert'):
        keep = [i for i, h in enumerate(te) if h['adv'] in (cls, 'none')]
        out['per_class'].setdefault(nm, {})[cls] = M.incident_metrics([sc[i] for i in keep], [te[i] for i in keep])
pn, ps, pk, pr, Q = models['ST-GNN (z,r)']
S = Q['S'].numpy()
out['stage_confusion'] = confusion_matrix(S.ravel(), ps.argmax(-1).ravel(), labels=range(6), normalize='true').round(3).tolist()
Kt = Q['K'].numpy()
for cls in ('novice', 'intermediate', 'expert'):
    i = next(i for i, h in enumerate(te) if h['adv'] == cls and (h['S'] == 5).any())
    out['traj'][cls] = {'true': Kt[i].tolist(), 'pred': pk[i].tolist(), 'S': S[i].tolist(), 't0': te[i]['t0']}
# skill error over time since intrusion start (all attacked homes)
err = {}
for i, h in enumerate(te):
    if h['t0'] < 0: continue
    for t in range(h['t0'], len(S[i])):
        if S[i][t] > 0:
            err.setdefault(min((t - h['t0']) // 10, 9), []).append(np.abs(pk[i][t] - Kt[i][t]))
out['skill_err_by_age'] = {int(k): np.mean(v, 0).tolist() for k, v in sorted(err.items())}
json.dump(out, open('results/res_analysis.json', 'w'), indent=1)
for nm in out['per_class']:
    print(nm, {c: round(v['before_impact'], 3) for c, v in out['per_class'][nm].items()})
print(np.array(out['stage_confusion']))
