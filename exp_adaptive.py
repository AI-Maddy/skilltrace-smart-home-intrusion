"""Adaptive adversaries against the fixed detectors.

The adversary knows the home's dependency graph, the six features, the GSP filter and that SkillTrace and the
per-device ST-MLP are trained on the standard simulated adversary. The detectors are NOT retrained: the
supervised models run from their exported seed-0 weights (stnet_weights.npz, stmlp_weights.npz) one window at a
time in NumPy, as in exp_split.py; thresholds are set at 0.1% of benign home-windows in every condition.
NumPy only.

Strategies (each changes sim.run_adversary in one way; everything else, including the homes, the benign series
and the random streams of the homes, is the same as the control):
  control   the standard adversary of the paper.
  cover     graph-smooth mimicry: every action footprint is also written, at the same amplitude, onto every other
            device in the acting device's room, so the footprint looks like a room-wide shared-cause event and its
            energy moves to low graph frequencies (what the GSP high-pass removes). Costs the adversary nothing in
            time but adds footprint on more devices.
  wait      hide in benign events: an action only progresses in windows in which a benign shared-cause event is
            under way somewhere in the home (an outage, vendor incident or room burst, which the adversary can see
            in the home's traffic); otherwise it waits and only its held devices beacon.
  slow-q    low and slow: footprint amplitude x q and every dwell time / q (q = 0.5, 0.25); same total energy per
            action, spread over more windows.
  combined  cover + wait + slow-0.5.
Deployment is 480 windows (10 days) instead of 160 so that slow and waiting adversaries can still reach impact;
the control is run on the same 480 windows. Reported per strategy and detector: early warning (detected before impact, over
intrusions that reach impact), detection before the first lateral compromise, any detection; and the adversary's
cost: share of intrusions reaching impact and median windows from entry to impact.
Detectors: those of the paper, the label-free OR (isolated + CUSUM OR GSP + CUSUM), and a long-horizon variant
(score_long, 2-hour mean before the CUSUM) added after seeing the slow adversaries and selected on separate homes.
Test homes: seeds 0-4 x 120 homes (sim streams 3000+s, not used elsewhere). Writes results/res_adaptive.json."""
import os, sys, types, json, time, numpy as np
os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
if 'torch' not in sys.modules:   # detect.py imports torch for the GNNs; nothing here uses it
    try:
        import torch  # noqa
    except ImportError:
        t = types.ModuleType('torch'); t.set_num_threads = lambda n: None; t.no_grad = lambda: (lambda f: f)
        t.Tensor = type('Tensor', (), {}); t.nn = types.SimpleNamespace(Module=object); sys.modules['torch'] = t; sys.modules['torch.nn'] = t.nn
import sim, detect as D, metrics as M, np_infer as NI
from sim import FOOT, ADV_CLASSES, HARD, ENTRY, STAGES, K, F

SEEDS = [0, 1, 2, 3, 4]; NTE = 120; T = 480; LONG_W = 4
STRATS = {'control': {}, 'cover': dict(cover=True), 'wait': dict(wait=True),
          'slow-0.5': dict(q=0.5), 'slow-0.25': dict(q=0.25), 'combined': dict(cover=True, wait=True, q=0.5)}


def adversary(rng, home, T, ev, adv='intermediate', cover=False, wait=False, q=1.0, amp=1.2, stealth_rate=0.015,
              learn=0.08, kappa=10.0, impact_size=4, impact_len=12):
    """sim.run_adversary with the three adaptive changes. ev [T,n] bool: a benign event touches the device."""
    n, types_, W, room = home['n'], home['types'], home['W'], home['room']
    s = np.clip(ADV_CLASSES[adv] + rng.normal(0, 0.05, K), 0, 0.95)
    t0 = int(rng.integers(T // 8, T // 3))
    Dp = np.zeros((T, n, F)); Y = np.zeros((T, n), int); A = np.zeros((T, n), int)
    S = np.zeros(T, int); Sk = np.zeros((T, K))
    hard = np.array([HARD[k] for k in types_])
    comp, known = set(), set()
    stage, plan, left, c2_left, imp_left = 'entry', None, 0, None, impact_len
    sig = lambda x: 1 / (1 + np.exp(-x))
    dwell = lambda sk: int(round((2 + int(round(6 * (1 - sk)))) / q))
    for t in range(T):
        Sk[t] = s
        if t < t0 or stage == 'done':
            for v in comp:
                Y[t, v] = 1
            continue
        if left == 0:
            if stage == 'entry':
                v = int(rng.choice([i for i in range(n) if types_[i] in ENTRY]))
                plan = ('entry', [(v, 1.0)], v); left = dwell(s[0])
            elif stage == 'recon':
                src = int(rng.choice(sorted(comp)))
                plan = ('recon', [(src, 1.0)], src); left = dwell(s[1])
            elif stage == 'lateral':
                tg = [j for j in known - comp if any(W[i, j] > 0 for i in comp)]
                if not tg:
                    stage = 'recon' if len(comp) < n else 'c2'
                    src = int(rng.choice(sorted(comp)))
                    plan = ('recon', [(src, 1.0)], src); left = dwell(s[1])
                else:
                    v = int(rng.choice(tg)); src = int(rng.choice([i for i in comp if W[i, v] > 0]))
                    plan = ('lateral', [(src, 1.0), (v, 0.7)], v); left = dwell(s[2])
            elif stage == 'c2':
                if c2_left is None:
                    c2_left = dwell(s[3]) + 2
                plan = ('c2', [(v, 1.0) for v in comp], None); left = c2_left
            elif stage == 'impact':
                plan = ('impact', [(v, 2.0) for v in comp], None); left = imp_left
        act, parts, tgt = plan
        a_eff = amp * q * (1 - 0.85 * s[4])
        for v in comp:
            Y[t, v] = 1
            if act not in ('c2', 'impact'):
                Dp[t, v] += 0.25 * a_eff * FOOT['c2']
        s[4] += stealth_rate * (1 - s[4])
        # wait: no progress unless a benign event covers an acting device (impact is not delayed: it is the goal)
        if wait and act != 'impact' and not ev[t].any():
            S[t] = 0
            continue
        for v, sc in parts:
            av = amp * sc if act == 'impact' else a_eff * sc
            fp = av * FOOT[act] * (0.8 + 0.4 * rng.random())
            Dp[t, v] += fp
            A[t, v] = STAGES.index(act)
            if cover and act != 'impact':
                for u in np.nonzero(room == room[v])[0]:
                    if u != v:
                        Dp[t, u] += fp
        S[t] = STAGES.index(act)
        left -= 1
        if left == 0:
            k = {'entry': 0, 'recon': 1, 'lateral': 2, 'c2': 3, 'impact': 3}[act]
            if act == 'entry':
                if rng.random() < sig(kappa * (s[0] - hard[tgt])):
                    comp.add(tgt); known.add(tgt); stage = 'recon'
            elif act == 'recon':
                nb = sorted(set(np.nonzero(W[tgt])[0]) - known)
                m = max(1, int(round(len(nb) * (0.2 + 0.6 * s[1]))))
                if nb:
                    known |= set(rng.choice(nb, min(m, len(nb)), replace=False).tolist())
                stage = 'lateral'
            elif act == 'lateral':
                if rng.random() < sig(kappa * (s[2] - hard[tgt])):
                    comp.add(tgt)
                stage = 'c2' if len(comp) >= impact_size else 'lateral'
            elif act == 'c2':
                stage = 'impact'
            elif act == 'impact':
                stage = 'done'
            s[k] += learn * (1 - s[k])
    return dict(D=Dp, Y=Y, A=A, S=S, Sk=Sk, t0=t0, n_comp=len(comp))


def make_homes(seed, n_homes, strat, p_attack=0.8, event_rate=0.03):
    """Same structure as sim.make_dataset; the home, benign series and attack draw use one stream (identical
    across strategies), the adversary its own stream (seeded per home)."""
    rng = np.random.default_rng(seed); homes = []
    for h in range(n_homes):
        home = sim.make_home(rng)
        Xall = sim.benign_signals(rng, home, 96 + T, event_rate=0)
        Eall = sim.benign_events(rng, home, 96 + T, event_rate)
        Xall = Xall + Eall
        Xcal, Xb, Ev = Xall[:96], Xall[96:], Eall[96:]
        attacked = rng.random() < p_attack
        adv = str(rng.choice(('novice', 'intermediate', 'expert')))
        ev = np.abs(Ev).sum(-1) > 0
        if attacked:
            r = adversary(np.random.default_rng([seed, h]), home, T, ev, adv=adv, **STRATS[strat])
        else:
            r = dict(D=np.zeros_like(Xb), Y=np.zeros((T, home['n']), int), A=np.zeros((T, home['n']), int),
                     S=np.zeros(T, int), Sk=np.zeros((T, K)), t0=-1, n_comp=0)
            adv = 'none'
        home.update(X=Xb + r['D'], Xcal=Xcal, adv=adv, ev=ev, **{k: r[k] for k in ('Y', 'A', 'S', 'Sk', 't0', 'n_comp')})
        homes.append(home)
    return homes


# early warning on selection homes (stream 4000, 120 homes), GSP residual; plain = no CUSUM
LH_SELECTION = {'control': {'w4 cusum': 0.802, 'w12 cusum': 0.736, 'w24 cusum': 0.363, 'w4 plain': 0.352, 'w12 plain': 0.495, 'GSP + CUSUM': 0.78},
                'slow-0.5': {'w4 cusum': 0.495, 'w12 cusum': 0.407, 'w24 cusum': 0.154, 'w4 plain': 0.033, 'w12 plain': 0.0, 'GSP + CUSUM': 0.176},
                'slow-0.25': {'w4 cusum': 0.103, 'w12 cusum': 0.149, 'w24 cusum': 0.046, 'w4 plain': 0.103, 'w12 plain': 0.0, 'GSP + CUSUM': 0.069}}
ST = NI.SkillTrace('stnet_weights.npz'); MLP = NI.SkillTrace('stmlp_weights.npz')


def run_model(model, home, use_r):
    hc = NI.Home(home['W'], home['Xcal']); model.reset(hc.n); X = home['X']; out = np.empty(X.shape[:2])
    for t in range(len(X)):
        out[t] = model.step(hc.A, hc.features(X[t].astype(np.float32), use_r), home=False)['node_logit']
    return out


def causal_mean(x, w):
    """Mean over the last w windows (fewer at the start), along axis 0."""
    c = np.cumsum(np.concatenate([np.zeros_like(x[:1]), x]), 0)
    idx = np.arange(1, len(x) + 1); lo = np.maximum(idx - w, 0)
    return (c[idx] - c[lo]) / (idx - lo).reshape(-1, *[1] * (x.ndim - 1))


def score_long(home, graph=True, w=LONG_W, kq=0.9):
    """Long-horizon detector, added after seeing the slow adversaries: the per-device standardised vector (GSP
    residual if graph, else z) is averaged over the last w windows before the positive-part norm, so that weak but
    persistent footprints add up before the CUSUM (drift = calibration quantile kq, as in detect.cusum).
    w and kq were selected on separate homes (stream 4000, control and slow strategies; tools/adaptive_long_horizon_select.py; numbers in
    results/res_adaptive.json 'long_horizon_selection'): w in {4, 12, 24} x {plain, CUSUM}; w = 4 with CUSUM was best
    on control and slow-0.5 there. The test homes below (streams 3000-3004) were not used for the choice."""
    z, zc = D.zscore(home)
    if graph:
        H = D.gsp_filter(home['W'])
        x = z - np.einsum('ij,tjf->tif', H, z); xc = zc - np.einsum('ij,tjf->tif', H, zc)
    else:
        x, xc = z, zc
    mu, sd = xc.mean(0), D._sd(xc)
    f = lambda a: np.sqrt((np.maximum(causal_mean((a - mu) / sd, w) * np.sqrt(w), 0) ** 2).sum(-1))
    S, Sc = f(x), f(xc)
    k = np.quantile(Sc, kq, axis=0); out = np.zeros_like(S); c = np.zeros(S.shape[1])
    for t in range(len(S)):
        c = np.maximum(0, c + S[t] - k); out[t] = c
    return out


def rates(scores, homes):
    inc = M.incident_metrics(scores, homes, fpr=0.001)['inc']
    f = np.array([x[0] for x in inc]); ti = np.array([x[1] for x in inc]); ok = np.array([x[2] for x in inc], bool)
    tl = np.array([x[4] for x in inc]); hit = f >= 0
    return dict(early=float((hit & (f < ti))[ok].mean()) if ok.any() else float('nan'),
                lateral=float((hit & (f < tl))[tl >= 0].mean()) if (tl >= 0).any() else float('nan'),
                detected=float(hit.mean()))


def main():
    t0 = time.time(); res = {'T': T, 'seeds': SEEDS, 'homes_per_seed': NTE, 'fpr': 0.001, 'strategies': {},
                             'long_horizon_selection': LH_SELECTION}
    for strat in STRATS:
        homes = []
        for s in SEEDS:
            homes += make_homes(3000 + s, NTE, strat)
        att = [h for h in homes if h['t0'] >= 0]
        imp = [int(np.nonzero(h['S'] == 5)[0][0]) - h['t0'] for h in att if (h['S'] == 5).any()]
        st = [run_model(ST, h, True) for h in homes]; mlp = [run_model(MLP, h, False) for h in homes]
        sc = {'Isolated z': [D.score_isolated(h) for h in homes], 'Isolated + CUSUM': [D.score_isolated_cusum(h) for h in homes],
              'GSP high-pass': [D.score_gsp(h) for h in homes], 'GSP + CUSUM': [D.score_gsp_cusum(h) for h in homes],
              'ST-MLP (z)': mlp, 'SkillTrace': st, 'SkillTrace OR GSP + CUSUM': None, 'split supervised': None,
              'Isolated + CUSUM OR GSP + CUSUM': None}
        sc['SkillTrace OR GSP + CUSUM'] = M.combine(st, sc['GSP + CUSUM'], homes)
        sc['split supervised'] = M.combine(st, mlp, homes)
        sc['Isolated + CUSUM OR GSP + CUSUM'] = M.combine(sc['Isolated + CUSUM'], sc['GSP + CUSUM'], homes)
        sc['Isolated long-horizon'] = [score_long(h, graph=False) for h in homes]
        sc['GSP long-horizon'] = [score_long(h) for h in homes]
        sc['GSP long-horizon OR SkillTrace'] = M.combine(sc['GSP long-horizon'], st, homes)
        r = {'intrusions': len(att), 'reach_impact': len(imp) / len(att), 'n_impact': len(imp),
             'windows_to_impact_median': float(np.median(imp)) if imp else float('nan'),
             'detectors': {k: rates(v, homes) for k, v in sc.items()}}
        res['strategies'][strat] = r
        print(strat, round(time.time() - t0), 'impact', round(r['reach_impact'], 3), r['windows_to_impact_median'],
              {k: round(v['early'], 3) for k, v in r['detectors'].items()}, flush=True)
    json.dump(res, open('results/res_adaptive.json', 'w'), indent=1)
    print('done', round(time.time() - t0))


if __name__ == '__main__':
    main()
