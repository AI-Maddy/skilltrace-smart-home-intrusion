"""Device-hub split as a distributed system (ICDCS 2027): hub outages, dropped device reports, uplink, hub scaling.

NumPy only (no PyTorch): SkillTrace and the per-device ST-MLP (z) run from their exported seed-0 weights
(stnet_weights.npz, stmlp_weights.npz, export_weights.py) one window at a time, as on a hub or device.
Test homes: the main-condition test homes of seeds 0-4 (sim.make_dataset(1000+s, 120)), 600 homes.

Tiers. Device part: z-score and ST-MLP (z) on the device's own traffic, needs nothing from other devices.
Hub part: GSP residual, GSP + CUSUM and SkillTrace, need every device's six features per window.

1. Hub outage. The hub is down for a share f of windows, in 6-hour blocks (12 windows) at random positions.
   centralised (lost):     only the hub detects; windows during an outage are never scored, the models' state
                           is kept and resumes at recovery.
   centralised (buffered): devices buffer their reports and the hub scores the missed windows at recovery,
                           so an alarm in an outage window is raised at the recovery window.
   split:                  devices run their own part always; the hub adds its part when up. Home alarm = OR of
                           the two (rank-combined as metrics.combine, one joint threshold).
   Supervised pair: SkillTrace (hub) / ST-MLP (z) (device). Label-free pair: GSP + CUSUM / isolated CUSUM.
2. Dropped device reports. Each device-window report to the hub is lost with probability p; the hub holds the
   device's last received features. Device-side scoring is unaffected.
3. Uplink: bytes per device, window and home (six float32 features per device and window).
4. Hub scaling: per-window hub time (NumPy, one thread) and MACs for 12-200 devices, and the time to
   recompute the filter H when the device set changes.
Thresholds: 0.1% of benign home-windows, set separately in every condition (the system is calibrated as deployed).
Writes results/res_split.json."""
import os, sys, types, json, time, numpy as np
os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
if 'torch' not in sys.modules:   # detect.py imports torch for the GNNs; nothing here uses it
    try:
        import torch  # noqa
    except ImportError:
        t = types.ModuleType('torch'); t.set_num_threads = lambda n: None; t.no_grad = lambda: (lambda f: f)
        t.Tensor = type('Tensor', (), {}); t.nn = types.SimpleNamespace(Module=object); sys.modules['torch'] = t; sys.modules['torch.nn'] = t.nn
import sim, detect as D, metrics as M, np_infer as NI

SEEDS = [0, 1, 2, 3, 4]; NTE = 120; BLOCK = 12
OUTAGE = [0.0, 0.1, 0.25, 0.5, 1.0]
DROP = [0.0, 0.05, 0.1, 0.3]
ST = NI.SkillTrace('stnet_weights.npz'); MLP = NI.SkillTrace('stmlp_weights.npz')


def run_model(model, home, X, use_r):
    """Per-window device logits [T,n] of a model on deployment windows X [T,n,F], hub calibration from Xcal."""
    hc = NI.Home(home['W'], home['Xcal']); model.reset(hc.n); out = np.empty(X.shape[:2])
    for t in range(len(X)):
        out[t] = model.step(hc.A, hc.features(X[t].astype(np.float32), use_r), home=False)['node_logit']
    return out


def outage_mask(rng, T, f):
    """Boolean [T]: True where the hub is down; blocks of BLOCK windows covering a share f of T."""
    down = np.zeros(T, bool)
    if f >= 1:
        return ~down
    nb = int(round(f * T / BLOCK))
    starts = rng.choice(np.arange(0, T - BLOCK + 1, BLOCK), nb, replace=False) if nb else []
    for s in starts:
        down[s:s + BLOCK] = True
    return down


def recovery(down):
    """For each window, the first window >= t at which the hub is up (len(down) if never)."""
    rec = np.empty(len(down), int); nxt = len(down)
    for t in range(len(down) - 1, -1, -1):
        if not down[t]:
            nxt = t
        rec[t] = nxt
    return rec


def rates(scores, homes):
    """Early warning and detection before the first lateral compromise at 0.1% benign home-window FPR."""
    inc = np.array([x[:3] + [x[4], x[5]] for x in M.incident_metrics(scores, homes)['inc']], dtype=object)
    f = inc[:, 4].astype(int); ti = inc[:, 1].astype(int); ok = inc[:, 2].astype(bool); tl = inc[:, 3].astype(int)
    hit = f >= 0
    return dict(early=float((hit & (f < ti))[ok].mean()), lateral=float((hit & (f < tl))[tl >= 0].mean()),
                n_early=int(ok.sum()), n_lateral=int((tl >= 0).sum()))


def combine(sa, sb, homes):
    """OR of two tiers as metrics.combine (rank among that tier's benign device-windows, larger rank kept), except
    that a window a tier did not score (-inf) has rank 0 and is left out of that tier's benign reference."""
    out = [np.zeros_like(x, dtype=float) for x in sa]
    for s in (sa, sb):
        ben = np.concatenate([(x[:h['t0']] if h['t0'] >= 0 else x).ravel() for x, h in zip(s, homes)])
        ben = np.sort(ben[np.isfinite(ben)])
        if not len(ben):
            continue
        for i, x in enumerate(s):
            rk = np.searchsorted(ben, x, side='right') / len(ben)
            out[i] = np.maximum(out[i], np.where(np.isfinite(x), rk, 0.0))
    return out


def shift_to(scores, alarm_time):
    """Buffered hub: the score of window t becomes visible at alarm_time[t]; home score at window u is the
    max over windows whose results are visible by u."""
    out = np.full_like(scores, -np.inf)
    for t in range(len(scores)):
        u = alarm_time[t]
        if u < len(scores):
            out[u] = np.maximum(out[u], scores[t])
    return out


def main():
    t0 = time.time(); homes = []
    for s in SEEDS:
        homes += sim.make_dataset(1000 + s, NTE)
    T = len(homes[0]['X'])
    print('homes', len(homes), flush=True)
    # undisturbed scores
    st = [run_model(ST, h, h['X'], True) for h in homes]
    mlp = [run_model(MLP, h, h['X'], False) for h in homes]
    gspc = [D.score_gsp_cusum(h) for h in homes]
    isoc = [D.score_isolated_cusum(h) for h in homes]
    print('scored', round(time.time() - t0), flush=True)
    res = {'homes': len(homes), 'intrusions': int(sum(h['t0'] >= 0 for h in homes)), 'block_windows': BLOCK,
           'baseline': {'SkillTrace': rates(st, homes), 'ST-MLP (z)': rates(mlp, homes),
                        'GSP + CUSUM': rates(gspc, homes), 'Isolated + CUSUM': rates(isoc, homes),
                        'split supervised': rates(combine(st, mlp, homes), homes),
                        'split label-free': rates(combine(gspc, isoc, homes), homes)}}
    print(res['baseline'], flush=True)

    # 1. hub outages
    res['outage'] = {}
    for f in OUTAGE:
        rng = np.random.default_rng(int(f * 1000) + 7)
        downs = [outage_mask(rng, T, f) for _ in homes]
        r = {}
        for tag, hub, dev in (('supervised', st, mlp), ('label-free', gspc, isoc)):
            if tag == 'supervised':   # SkillTrace keeps its state over the outage: rerun with the down windows skipped
                lost = []
                for h, d in zip(homes, downs):
                    hc = NI.Home(h['W'], h['Xcal']); ST.reset(hc.n); o = np.full(h['X'].shape[:2], -np.inf)
                    for t in range(T):
                        if not d[t]:
                            o[t] = ST.step(hc.A, hc.features(h['X'][t].astype(np.float32)), home=False)['node_logit']
                    lost.append(o)
            else:                     # CUSUM state also freezes during the outage
                lost = []
                for h, d in zip(homes, downs):
                    z, zc = D.zscore(h); H = D.gsp_filter(h['W'])
                    r_ = z - np.einsum('ij,tjf->tif', H, z); rc = zc - np.einsum('ij,tjf->tif', H, zc)
                    mu, sd = rc.mean(0), D._sd(rc)
                    S = np.sqrt((np.maximum((r_ - mu) / sd, 0) ** 2).sum(-1)); Sc = np.sqrt((np.maximum((rc - mu) / sd, 0) ** 2).sum(-1))
                    k = np.quantile(Sc, 0.9, axis=0); c = np.zeros(S.shape[1]); o = np.full(S.shape, -np.inf)
                    for t in range(T):
                        if not d[t]:
                            c = np.maximum(0, c + S[t] - k); o[t] = c
                    lost.append(o)
            buf = [shift_to(x, recovery(d)) for x, d in zip(hub, downs)]
            split = combine(lost, dev, homes)
            r[tag] = {'centralised lost': rates(lost, homes), 'centralised buffered': rates(buf, homes),
                      'split': rates(split, homes), 'device only': rates(dev, homes)}
        res['outage'][str(f)] = r
        print('outage', f, round(time.time() - t0), {k: {m: round(v['early'], 3) for m, v in x.items()} for k, x in r.items()}, flush=True)

    # 2. dropped device reports (hub holds the last received features)
    res['drop'] = {}
    for p in DROP:
        rng = np.random.default_rng(int(p * 1000) + 11)
        st_p, g_p = [], []
        for h in homes:
            X = h['X'].copy(); lost = rng.random(X.shape[:2]) < p
            for t in range(1, T):
                X[t][lost[t]] = X[t - 1][lost[t]]
            if lost[0].any():   # nothing received yet: calibration mean
                X[0][lost[0]] = h['Xcal'].mean(0)[lost[0]]
            st_p.append(run_model(ST, h, X, True)); g_p.append(D.score_gsp_cusum(dict(h, X=X)))
        r = {'SkillTrace': rates(st_p, homes), 'GSP + CUSUM': rates(g_p, homes),
             'split supervised': rates(combine(st_p, mlp, homes), homes),
             'split label-free': rates(combine(g_p, isoc, homes), homes)}
        res['drop'][str(p)] = r
        print('drop', p, round(time.time() - t0), {k: round(v['early'], 3) for k, v in r.items()}, flush=True)

    # 3. uplink
    F = sim.F; nmax = max(h['n'] for h in homes); nmean = float(np.mean([h['n'] for h in homes]))
    res['uplink'] = {'bytes_per_device_window': 4 * F, 'windows_per_day': 48,
                     'bytes_per_home_day_mean': 4 * F * 48 * nmean, 'bytes_per_home_day_max': 4 * F * 48 * nmax,
                     'devices_mean': nmean, 'devices_max': nmax}

    # 4. hub scaling (NumPy, one thread)
    res['scaling'] = {}
    rng = np.random.default_rng(5)
    for n in (12, 40, 80, 120, 200):
        W = np.zeros((n, n)); W[0, 1:] = W[1:, 0] = 0.5          # hub star
        room = rng.integers(0, max(2, n // 4), n); ven = rng.integers(0, 6, n)
        W += 1.0 * (room[:, None] == room[None]) + 0.4 * (ven[:, None] == ven[None]); np.fill_diagonal(W, 0)
        Xcal = rng.normal(size=(96, n, F)); X = rng.normal(size=(50, n, F)).astype(np.float32)
        t1 = time.perf_counter(); hc = NI.Home(W, Xcal); t_cal = time.perf_counter() - t1
        ST.reset(n); t1 = time.perf_counter()
        for t in range(len(X)):
            ST.step(hc.A, hc.features(X[t]))
        t_win = (time.perf_counter() - t1) / len(X)
        edges = int((W > 0).sum())
        res['scaling'][str(n)] = {'ms_per_window': 1e3 * t_win, 'calibration_ms': 1e3 * t_cal,
                                  'macs_dense': NI.macs(n)['total'], 'macs_sparse': NI.macs(n, edges=edges)['total'],
                                  'edges': edges}
        print('scale', n, res['scaling'][str(n)], flush=True)
    json.dump(res, open('results/res_split.json', 'w'), indent=1)
    print('done', round(time.time() - t0))


if __name__ == '__main__':
    main()
