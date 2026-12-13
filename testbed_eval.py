"""Staged intrusions with real tools on the emulated testbed (testbed/): the label-free detectors and the
simulation-trained SkillTrace / ST-MLP, with no retraining and no tuning on this data.

Input: RUNS directory with run1..runN (testbed/run_testbed.py), each with lan.pcap, config.json and, for attack
runs, events.jsonl; FEATX: the featx binary (c/featx.c).
Protocol (fixed before looking at results):
- featx keyed by IP address, 60-s windows aligned to the minute; all 15 devices of a run (the hub included).
  log(1+x) of the three count features, as for the UNSW traces.
- Graph: the simulator's rule from what a hub knows: every device links to the hub (0.5), same room (+1.0),
  same vendor (+0.4).
- Calibration: the first 96 windows of a run (after a 2-minute warm-up), attack-free by construction.
  Deployment: the next 144 windows. CUSUM state starts at the beginning of deployment.
- Labels from the campaign's own event log: a device-window is positive when the device takes part in an
  attack action overlapping the window (source or target of hydra/nmap/login, or a bot during scanning/flood);
  a device is held from the moment it is logged into. The home stage of a window is the stage of the latest
  action started at or before it (idle time between actions keeps the stage).
- Scores: label-free detectors as in detect.py (calibration standard deviations floored at detect.SD_FLOOR);
  supervised models are ranked by their device-head logit, because far from the training data their sigmoid
  output saturates at 1.0 and ties every window.
- Per-window features, labels and run info are saved to results/testbed_feat/runK.npz, so the evaluation can be
  repeated without the pcaps: python3 testbed_eval.py results/testbed_feat - [OUT.json]
- Operating points: home-window false-alarm rates of 0.1% and 1%, thresholds set on all benign deployment
  windows (the benign run and every attack run's windows before its intrusion starts), pooled over runs.
- An intrusion is detected early if the home alarm fires between its start and the start of impact, and
  before the first lateral compromise if it fires before the first successful lateral login.
Usage: python3 testbed_eval.py RUNS FEATX [OUT.json]   (FEATX '-': RUNS is a directory of saved runK.npz)"""
import sys, os, json, glob, subprocess, types, numpy as np

if 'torch' not in sys.modules:          # detect.py imports torch for the GNNs; the scorers used here are NumPy
    try:
        import torch  # noqa
    except ImportError:
        t = types.ModuleType('torch'); t.set_num_threads = lambda n: None; t.no_grad = lambda: (lambda f: f)
        t.nn = types.SimpleNamespace(Module=object); sys.modules['torch'] = t; sys.modules['torch.nn'] = t.nn
import detect as D
import np_infer as NI

WIN, WARM, CAL, DEP = 60, 2, 96, 144
STAGES = NI.STAGES
HERE = os.path.dirname(os.path.abspath(__file__))


def featx(fx, pcap):
    env = dict(os.environ, FEATX_PRINT='1', FEATX_ALIGN='1')
    out = subprocess.run([fx, '--pcap', pcap, str(WIN)], env=env, capture_output=True, text=True, check=True).stdout
    rows, ids, t0 = [], {}, None
    for line in out.splitlines():
        p = line.split()
        if not p or line.startswith('{'):
            continue
        if p[0] == 'D':
            h = int(p[2], 16); ids[int(p[1])] = '%d.%d.%d.%d' % (h >> 24 & 255, h >> 16 & 255, h >> 8 & 255, h & 255)
        elif p[0] == 'T0':
            t0 = float(p[1])
        else:
            rows.append([float(x) for x in p])
    data = {}
    for w, d, *f in rows:
        data[(int(t0 // WIN) + int(w), ids[int(d)])] = np.array(f)
    return data


def graph(devs):
    n = len(devs); W = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            a, b = devs[i], devs[j]; w = 0.0
            if a['name'] == 'hub' or b['name'] == 'hub':
                w += 0.5
            if a['room'] == b['room']:
                w += 1.0
            if a['vendor'] == b['vendor']:
                w += 0.4
            W[i, j] = W[j, i] = w
    return W


def load_run(rd, fx):
    cfg = json.load(open(os.path.join(rd, 'config.json')))
    devs = cfg['devices']; names = [d['name'] for d in devs]
    data = featx(fx, os.path.join(rd, 'lan.pcap'))
    w0 = int(cfg['t_start'] // WIN) + WARM
    wins = list(range(w0, w0 + CAL + DEP))
    X = np.zeros((len(wins), len(devs), 6))
    for i, w in enumerate(wins):
        for j, d in enumerate(devs):
            if (w, d['ip']) in data:
                X[i, j] = data[(w, d['ip'])]
    X[..., :3] = np.log1p(X[..., :3])
    T = DEP; Yact = np.zeros((T, len(devs)), bool); Yheld = np.zeros((T, len(devs)), bool); S = np.zeros(T, int)
    ev = [json.loads(l) for l in open(os.path.join(rd, 'events.jsonl'))] if os.path.exists(os.path.join(rd, 'events.jsonl')) else []
    info = dict(run=os.path.basename(rd), attacked=bool(ev))
    wd = lambda t: int(t // WIN) - (w0 + CAL)          # deployment window index of a time
    if ev:
        plan = json.load(open(os.path.join(rd, 'plan.json')))
        start = wd(min(e['t0'] for e in ev))
        imp = [wd(e['t0']) for e in ev if e['stage'] == 'impact']
        lat = [wd(e['t1']) for e in ev if e['stage'] == 'lateral' and e['ok'] and e['act'].endswith(('login-bot', 'infect'))
               and e['dst'] != e['src']]
        for e in sorted(ev, key=lambda e: e['t0']):
            a, b = max(wd(e['t0']), 0), min(wd(e['t1']), T - 1)
            who = [x for x in (e.get('src'), e.get('dst')) if x in names] + [x for x in e.get('bots', []) if x in names]
            if e['act'] == 'beacon':
                who = []        # quiet period: only the bots' beacons (held devices), no attack action
            for x in who:
                Yact[a:b + 1, names.index(x)] = True
            S[a:] = STAGES.index(e['stage'])
            if e['ok'] and e['act'] in ('telnet-login', 'telnet-login-bot', 'ssh-login-bot', 'loader-infect'):
                Yheld[wd(e['t1']):, names.index(e['dst'])] = True
        S[:start] = 0
        info.update(start=start, impact=imp[0] if imp else None, first_lateral=min(lat) if lat else None, plan=plan,
                    held=[n for n in names if Yheld[:, names.index(n)].any()],
                    lateral_attempts=sum(e['act'].startswith('hydra') and e['stage'] == 'lateral' for e in ev),
                    bot_reports=sum(e['act'] == 'bot-report' for e in ev))
    return dict(cfg=cfg, names=names, W=graph(devs), Xcal=X[:CAL], X=X[CAL:], Yact=Yact, Yheld=Yheld, S=S, info=info)


def auc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if not len(pos) or not len(neg):
        return float('nan')
    r = np.argsort(np.argsort(np.r_[pos, neg], kind='stable'), kind='stable') + 1.0
    # average ranks for ties
    allv = np.r_[pos, neg]; u, inv = np.unique(allv, return_inverse=True)
    rr = np.zeros(len(u)); np.add.at(rr, inv, r); cnt = np.bincount(inv); r = (rr / cnt)[inv]
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def thr_at(scores, fpr):
    s = np.sort(scores)[::-1]; k = int(np.floor(fpr * len(s)))
    return s[k] + 1e-9


def score_models(h):
    home = dict(Xcal=h['Xcal'], X=h['X'], W=h['W'], n=len(h['names']))
    out = {'Isolated z-score': D.score_isolated(home), 'Isolated + CUSUM': D.score_isolated_cusum(home),
           'GSP high-pass': D.score_gsp(home), 'GSP + CUSUM': D.score_gsp_cusum(home)}
    stage = {}
    for nm, f in (('SkillTrace', 'stnet_weights.npz'), ('ST-MLP (z)', 'stmlp_weights.npz')):
        m = NI.SkillTrace(os.path.join(HERE, f)); hm = NI.Home(h['W'], h['Xcal']); m.reset(len(h['names']))
        S, P = [], []
        for x in h['X']:
            o = m.step(hm.A, hm.features(x, m.use_r)); S.append(o['node_logit']); P.append(o['stage'])
        out[nm] = np.array(S); stage[nm] = np.array(P)
    return out, stage


FEATDIR = os.environ.get('TB_FEATDIR', os.path.join(HERE, 'results', 'testbed_feat'))   # quiet runs: testbed_quiet_feat


def save_run(r):
    os.makedirs(FEATDIR, exist_ok=True)
    np.savez_compressed(os.path.join(FEATDIR, r['info']['run'] + '.npz'), Xcal=r['Xcal'], X=r['X'], W=r['W'],
                        Yact=r['Yact'], Yheld=r['Yheld'], S=r['S'], names=np.array(r['names']),
                        info=json.dumps(r['info']), cfg=json.dumps(r['cfg']))


def load_feat(path):
    z = np.load(path)
    return dict(cfg=json.loads(str(z['cfg'])), names=[str(x) for x in z['names']], W=z['W'], Xcal=z['Xcal'], X=z['X'],
                Yact=z['Yact'], Yheld=z['Yheld'], S=z['S'], info=json.loads(str(z['info'])))


def main(rdir, fx, outp):
    if fx == '-':       # saved per-window features, no pcaps needed
        runs = [load_feat(f) for f in sorted(glob.glob(os.path.join(rdir, 'run[0-9]*.npz')))]
    else:
        runs = [load_run(rd, fx) for rd in sorted(glob.glob(os.path.join(rdir, 'run[0-9]*'))) if os.path.exists(os.path.join(rd, 'done'))]
        for r in runs:
            save_run(r)
    res = dict(info=[r['info'] for r in runs], windows=dict(win_s=WIN, calibration=CAL, deployment=DEP))
    sc = []
    for r in runs:
        s, st = score_models(r); sc.append((s, st))
    methods = list(sc[0][0])
    # benign home-windows: the whole deployment of an unattacked run, the pre-intrusion part of an attacked one
    benmask = [np.arange(DEP) < (r['info']['start'] if r['info']['attacked'] else DEP) for r in runs]
    for m in methods:
        H = [s[m].max(1) for s, _ in sc]
        ben = np.concatenate([h[b] for h, b in zip(H, benmask)])
        r_ = dict(benign_windows=int(len(ben)))
        # device-level: acting device-windows vs benign device-windows; held vs never-held devices in attack windows
        pos = np.concatenate([s[m][r['Yact']] for (s, _), r in zip(sc, runs)])
        neg = np.concatenate([s[m][b].ravel() for (s, _), b in zip(sc, benmask)])
        r_['device_auc'] = auc(pos, neg)
        hp, hn = [], []
        for (s, _), r in zip(sc, runs):
            if r['info']['attacked']:
                a = np.arange(DEP) >= r['info']['start']
                hp.append(s[m][a][r['Yheld'][a]]); hn.append(s[m][a][~r['Yheld'][a]])
        r_['held_auc'] = auc(np.concatenate(hp), np.concatenate(hn)) if hp else float('nan')
        att_h = np.concatenate([h[~b] for h, b in zip(H, benmask)])
        r_['home_auc'] = auc(att_h, ben)
        for tag, fpr in (('strict', 0.001), ('main', 0.01)):
            th = thr_at(ben, fpr); per = []
            for (s, _), r, h in zip(sc, runs, H):
                i = r['info']
                if not i['attacked']:
                    continue
                al = np.nonzero(h[i['start']:] > th)[0]
                first = int(i['start'] + al[0]) if len(al) else None
                top = r['names'][int(s[m][first].argmax())] if first is not None else None
                involved = set(np.nonzero(r['Yact'][first] | r['Yheld'][first])[0]) if first is not None else set()
                per.append(dict(run=i['run'], first=first, delay_min=(first - i['start']) if first is not None else None,
                                early=first is not None and i['impact'] is not None and first < i['impact'],
                                before_lateral=first is not None and i['first_lateral'] is not None and first < i['first_lateral'],
                                top_device=top, top_involved=bool(top is not None and r['names'].index(top) in involved),
                                stage_at_alarm=STAGES[r['S'][first]] if first is not None else None,
                                alarm_share_after=float(np.mean(h[i['start']:] > th))))
            r_[tag] = dict(threshold=float(th), runs=per, early=float(np.mean([p['early'] for p in per])),
                           before_lateral=float(np.mean([p['before_lateral'] for p in per])),
                           localised=float(np.mean([p['top_involved'] for p in per if p['first'] is not None] or [0])),
                           fa=float(np.mean(ben > th)))
        res[m] = r_
    # stage tracking of the simulation-trained models on attacked windows
    for m in ('SkillTrace', 'ST-MLP (z)'):
        y, p = [], []
        for (_, st), r in zip(sc, runs):
            a = r['S'] > 0
            y.append(r['S'][a]); p.append(st[m][a].argmax(1))
        y, p = np.concatenate(y), np.concatenate(p)
        res[m]['stage_acc'] = float(np.mean(y == p)) if len(y) else float('nan')
        res[m]['stage_confusion'] = {STAGES[a]: {STAGES[b]: int(((y == a) & (p == b)).sum()) for b in range(len(STAGES))}
                                     for a in range(len(STAGES)) if (y == a).any()}
    json.dump(res, open(outp, 'w'), indent=1)
    for m in methods:
        print(f"{m:18s} homeAUC {res[m]['home_auc']:.3f} devAUC {res[m]['device_auc']:.3f} heldAUC {res[m]['held_auc']:.3f} | "
              + ' | '.join(f"{t}: early {res[m][t]['early']:.2f} lat {res[m][t]['before_lateral']:.2f} loc {res[m][t]['localised']:.2f} "
                           f"delays {[p['delay_min'] for p in res[m][t]['runs']]}" for t in ('strict', 'main')))
    return res


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else os.path.join(HERE, 'results', 'res_testbed.json'))
