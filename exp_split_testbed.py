"""Device-hub split on real tool traffic: the emulated-testbed runs (saved per-window features, testbed_eval.py).

For each set of runs (loud: results/testbed_feat, quiet: results/testbed_quiet_feat), at 0.1% benign home-window
false alarms (thresholds on the pooled benign deployment windows, as testbed_eval.py), counts the intrusions
detected before impact and before the first lateral compromise for
  hub only      : GSP high-pass / SkillTrace on the hub,
  device only   : the hub is lost; per-device z-score / ST-MLP (z) on the devices,
  hub, 30% lost : the hub part when each device report is lost with probability 0.3 (hub holds the last value),
  split, 30% lost: OR of the device part and the lossy hub part (scores scaled by each detector's benign median
                   and 0.1% threshold, larger kept, one joint threshold).
Writes results/res_split_testbed.json. Usage: python3 exp_split_testbed.py [FEATDIR ...]"""
import sys, os, glob, json, numpy as np
import testbed_eval as TE   # stubs torch; NumPy scorers
import detect as D, np_infer as NI

HERE = os.path.dirname(os.path.abspath(__file__))
P_LOST = 0.3


def model_scores(r, X, weights):
    m = NI.SkillTrace(os.path.join(HERE, weights)); hm = NI.Home(r['W'], r['Xcal']); m.reset(len(r['names']))
    return np.array([m.step(hm.A, hm.features(x.astype(np.float32), m.use_r), home=False)['node_logit'] for x in X])


def lossy(r, rng):
    X = r['X'].copy(); lost = rng.random(X.shape[:2]) < P_LOST
    for t in range(1, len(X)):
        X[t][lost[t]] = X[t - 1][lost[t]]
    X[0][lost[0]] = r['Xcal'].mean(0)[lost[0]]
    return X


def scaled(S, ben):
    """device scores of one detector scaled so that its benign home-window median maps to 0 and its 0.1%
    home-window threshold to 1; the OR of two detectors is the larger scaled score. Ranks would tie: on the
    testbed every attack score lies above the largest benign one."""
    hb = np.concatenate([s.max(1)[b] for s, b in zip(S, ben)])
    med, th = np.median(hb), TE.thr_at(hb, 0.001)
    return [(s - med) / max(th - med, 1e-9) for s in S]


def evaluate(runs, S):
    ben = [np.arange(TE.DEP) < (r['info']['start'] if r['info']['attacked'] else TE.DEP) for r in runs]
    H = [s.max(1) for s in S]
    th = TE.thr_at(np.concatenate([h[b] for h, b in zip(H, ben)]), 0.001)
    early = lat = n = 0
    for h, r in zip(H, runs):
        i = r['info']
        if not i['attacked']:
            continue
        n += 1; al = np.nonzero(h[i['start']:] > th)[0]; f = i['start'] + al[0] if len(al) else None
        early += f is not None and i['impact'] is not None and f < i['impact']
        lat += f is not None and i['first_lateral'] is not None and f < i['first_lateral']
    return dict(early=int(early), before_lateral=int(lat), runs=n)


def main(dirs):
    out = {}
    for d in dirs:
        runs = [TE.load_feat(f) for f in sorted(glob.glob(os.path.join(d, 'run[0-9]*.npz')))]
        if not runs:
            continue
        rng = np.random.default_rng(3)
        ben = [np.arange(TE.DEP) < (r['info']['start'] if r['info']['attacked'] else TE.DEP) for r in runs]
        res = {}
        for tag, dev_f, hub_f in (('label-free', 'iso', 'gsp'), ('supervised', 'stmlp_weights.npz', 'stnet_weights.npz')):
            dev, hub, hubl = [], [], []
            for r in runs:
                home = dict(Xcal=r['Xcal'], X=r['X'], W=r['W'], n=len(r['names']))
                Xl = lossy(r, rng); homel = dict(home, X=Xl)
                if tag == 'label-free':
                    dev.append(D.score_isolated(home)); hub.append(D.score_gsp(home)); hubl.append(D.score_gsp(homel))
                else:
                    dev.append(model_scores(r, r['X'], dev_f)); hub.append(model_scores(r, r['X'], hub_f))
                    hubl.append(model_scores(r, Xl, hub_f))
            split = [np.maximum(a, b) for a, b in zip(scaled(dev, ben), scaled(hubl, ben))]
            res[tag] = {'hub only': evaluate(runs, hub), 'device only (hub lost)': evaluate(runs, dev),
                        'hub, 30% reports lost': evaluate(runs, hubl), 'split, 30% reports lost': evaluate(runs, split)}
        out[os.path.basename(os.path.normpath(d))] = res
        print(d, json.dumps(res))
    json.dump(out, open(os.path.join(HERE, 'results', 'res_split_testbed.json'), 'w'), indent=1)


if __name__ == '__main__':
    main(sys.argv[1:] or [os.path.join(HERE, 'results', 'testbed_feat'), os.path.join(HERE, 'results', 'testbed_quiet_feat')])
