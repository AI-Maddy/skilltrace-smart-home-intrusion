"""Stage confusion and skill error over intrusion age for SkillTrace, pooled over seeds (default 0-4).
Same training and test streams per seed as analysis.py (train seed s, 240 test homes from seed 1000+s).
Writes results/res_analysis_pooled.json. Usage: python3 analysis_pooled.py [seed ...]"""
import sys, json, numpy as np
import sim, detect as D
from sklearn.metrics import confusion_matrix

SEEDS = [int(a) for a in sys.argv[1:]] or [0, 1, 2, 3, 4]
conf, err, per_seed = np.zeros((6, 6)), {}, []
for s in SEEDS:
    tr = sim.make_dataset(s, 240); te = sim.make_dataset(1000 + s, 240)
    m = D.train_seq(D.pack_seq(tr, 1, 1), graph=True, temporal=True, epochs=25, seed=s)
    Q = D.pack_seq(te, 1, 1); pn, ps, pk, pr = D.predict_seq(m, Q)[:4]
    S = Q['S'].numpy(); Kt = Q['K'].numpy()
    c = confusion_matrix(S.ravel(), ps.argmax(-1).ravel(), labels=range(6)); conf += c
    per_seed.append((c / c.sum(1, keepdims=True)).round(3).tolist())
    for i, h in enumerate(te):
        if h['t0'] < 0: continue
        for t in range(h['t0'], len(S[i])):
            if S[i][t] > 0:
                err.setdefault(min((t - h['t0']) // 10, 9), []).append(np.abs(pk[i][t] - Kt[i][t]))
    print('seed', s, 'done', flush=True)
out = {'seeds': SEEDS, 'stage_confusion': (conf / conf.sum(1, keepdims=True)).round(3).tolist(),
       'stage_confusion_per_seed': per_seed, 'stage_counts': conf.astype(int).tolist(),
       'skill_err_by_age': {int(k): np.mean(v, 0).tolist() for k, v in sorted(err.items())},
       'skill_err_by_age_n': {int(k): len(v) for k, v in sorted(err.items())}}
json.dump(out, open('results/res_analysis_pooled.json', 'w'), indent=1)
print(np.array(out['stage_confusion']))
