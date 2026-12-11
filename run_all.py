"""All v3 experiments. Adds to results/res_main.json. Usage: python3 run_all.py [seed ...] (default 0 1 2)"""
import sys, json, time, os, numpy as np
import sim, detect as D, metrics as M

SEEDS = [int(a) for a in sys.argv[1:]] or [0, 1, 2]   # results for these seeds are added to res_main.json
NTR, NTE, EPOCHS = 240, 120, 25
os.makedirs('results', exist_ok=True)
UNSUP = {'Isolated z-score': D.score_isolated, 'Isolated + CUSUM': D.score_isolated_cusum,
         'GSP high-pass': D.score_gsp, 'GSP + CUSUM': D.score_gsp_cusum}
# name: (use_z, use_r, graph, temporal)
LEARNED = {'Per-window GNN (z,r)': (1, 1, 1, 0), 'ST-MLP (z)': (1, 0, 0, 1), 'ST-MLP (z,r)': (1, 1, 0, 1),
           'ST-GNN (z)': (1, 0, 1, 1), 'ST-GNN (z,r)': (1, 1, 1, 1)}


def evaluate(scores, homes):
    r = M.node_metrics(scores, homes); r.update(M.incident_metrics(scores, homes))
    r['event_fa'] = M.event_false_alarms(scores, homes)
    return r


def tests(seed):
    """Test conditions: in-distribution and three shifts."""
    return {'main': sim.make_dataset(1000 + seed, NTE),
            'events x3': sim.make_dataset(2000 + seed, NTE, event_rate=0.09),
            'no events': sim.make_dataset(3000 + seed, NTE, event_rate=0.0),
            'larger homes': sim.make_dataset(4000 + seed, NTE, n_range=(29, 40)),
            'expert only': sim.make_dataset(5000 + seed, NTE, adv_mix=('expert',))}


OUT = os.environ.get('OUT', 'results/res_main.json')   # jobs.sh writes one file per seed and merges them
res = json.load(open(OUT)) if os.path.exists(OUT) else {}
t0 = time.time()
for seed in SEEDS:
    tr = sim.make_dataset(seed, NTR)
    tr_noexp = sim.make_dataset(100 + seed, NTR, adv_mix=('novice', 'intermediate'))
    TE = tests(seed)
    for cond, te in TE.items():
        for nm, f in UNSUP.items():
            res.setdefault(cond, {}).setdefault(nm, []).append(evaluate([f(h) for h in te], te))
    for nm, (uz, ur, g, tm) in LEARNED.items():
        for train_set, conds in (('all', [c for c in TE if c != 'expert only']), ('no expert', ['expert only'])):
            P = D.pack_seq(tr if train_set == 'all' else tr_noexp, uz, ur)
            m = D.train_seq(P, graph=bool(g), temporal=bool(tm), epochs=EPOCHS, seed=seed)
            for cond in conds:
                te = TE[cond]; Q = D.pack_seq(te, uz, ur)
                pn, ps, pk, pr, ph = D.predict_seq(m, Q)
                sc = [pn[i][:, :h['n']] for i, h in enumerate(te)]
                r = evaluate(sc, te)
                r['auc_held_head'] = M.held_auc([ph[i][:, :h['n']] for i, h in enumerate(te)], te)
                if nm == 'ST-GNN (z,r)':   # SkillTrace OR GSP + CUSUM, one joint threshold
                    res.setdefault(cond, {}).setdefault('SkillTrace OR GSP+CUSUM', []).append(
                        evaluate(M.combine(sc, [D.score_gsp_cusum(h) for h in te], te), te))
                S = Q['S'].numpy(); att = S > 0; Kt = Q['K'].numpy(); R = Q['R'].numpy(); ok = ~np.isnan(R)
                r.update(M.stage_metrics(ps.reshape(-1, len(sim.STAGES)), te))
                r['skill_mae'] = np.abs(pk[att] - Kt[att]).mean(0).tolist()
                r['tti_mae'] = float(np.abs(pr[ok] - R[ok]).mean())
                if cond == 'main':   # per-window skill trajectories for the figure
                    r['traj'] = {'true': [Kt[i].tolist() for i in range(4)], 'pred': [pk[i].tolist() for i in range(4)],
                                 'S': [S[i].tolist() for i in range(4)]}
                res.setdefault(cond, {}).setdefault(nm, []).append(r)
            print(seed, nm, train_set, round(time.time() - t0), {c: round(res[c][nm][-1]['auc'], 3) for c in conds}, flush=True)
    # constant baselines for skill and time-to-impact
    Ptr = D.pack_seq(tr, 1, 0); Q = D.pack_seq(TE['main'], 1, 0)
    a_tr = Ptr['S'].numpy() > 0; a = Q['S'].numpy() > 0
    mu = Ptr['K'].numpy()[a_tr].mean(0); R = Q['R'].numpy(); ok = ~np.isnan(R)
    res.setdefault('main', {}).setdefault('Constant', []).append(
        {'skill_mae': np.abs(Q['K'].numpy()[a] - mu).mean(0).tolist(),
         'tti_mae': float(np.abs(R[ok] - np.nanmedian(Ptr['R'].numpy())).mean())})
    json.dump(res, open(OUT, 'w'), indent=1)
print('done', round(time.time() - t0))
