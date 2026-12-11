"""Real multi-device home: the label-free detectors on the UNSW IoT attack traces (Hamza et al., SOSR 2019).

Input: one featx output per day (unsw_fetch.sh streams each day's capture through
`FEATX_KEY=mac FEATX_PRINT=1 FEATX_ALIGN=1 featx --pcap - 1800`), and the authors' attack annotations
(annotations.zip: per victim MAC, one row per attack with start and end time in Unix seconds).

Protocol (fixed before looking at results):
- Devices: unicast source MACs that send packets in at least 10% of the calibration windows (the gateway included).
- Features: the six featx statistics per device and 30-minute window; log(1+x) of the three count features
  (packet rate, bytes out, fan-out), as for every heavy-tailed count.
- Graph: only what a hub knows, as in the paper's testbed: every device links to the gateway (0.5) and devices
  with the same vendor prefix (MAC OUI) are linked (+0.4). There are no room assignments in this dataset.
- Calibration: the four attack-free days before the first attack day. Deployment: the attack days with
  annotated attacks, then the attack-free days after them, as one series (CUSUM state carries over).
- Labels: a window is attacked if it overlaps an annotated attack; a device-window is positive if that device
  is the victim. An incident is one annotated attack start time (several victims at once count once).
- Operating point: the home threshold is set on the attack-free deployment days only, at 0.1% (and 1%) of
  benign home-windows, where a home-window's score is the largest device score. With about 500 benign
  home-windows, 0.1% means no false alarm on any benign day.
Usage: python3 unsw_real.py FEATDIR ANNOTDIR  -> results/res_unsw.json"""
import sys, os, re, glob, json, datetime as dt, numpy as np
import detect as D

WIN = 1800
CAL_DAYS = ['18-05-28', '18-05-29', '18-05-30', '18-05-31']
ATT_DAYS = ['18-06-01', '18-06-02', '18-06-03', '18-06-04', '18-06-05', '18-06-06']
BEN_DAYS = ['18-06-%02d' % d for d in range(9, 20)]


def read_day(path):
    rows, mac, t0, n = [], {}, None, 0
    for line in open(path):
        p = line.split()
        if not p or line.startswith('{'):
            continue
        if p[0] == 'D':
            mac[int(p[1])] = p[2]
        elif p[0] == 'T0':
            t0 = float(p[1])
        else:
            rows.append([float(x) for x in p])
    rows = np.array(rows)
    out = {}
    for w, d, *f in rows:
        out[(int(t0 // WIN) + int(w), mac[int(d)])] = np.array(f)
    return out


def load(featdir, days):
    data = {}
    for d in days:
        data.update(read_day(os.path.join(featdir, d + '.txt')))
    return data


def matrix(data, macs, wins):
    X = np.zeros((len(wins), len(macs), 6))
    for i, w in enumerate(wins):
        for j, m in enumerate(macs):
            if (w, m) in data:
                X[i, j] = data[(w, m)]
    X[..., :3] = np.log1p(X[..., :3])
    return X


def day_windows(days):
    out = []
    for d in days:
        s = int(dt.datetime.strptime('20' + d, '%Y-%m-%d').replace(tzinfo=dt.timezone.utc).timestamp()) // WIN
        out += list(range(s, s + 86400 // WIN - 1))    # featx does not emit a day's last (unclosed) window
    return out


def graph(macs, gw):
    n = len(macs); W = np.zeros((n, n))
    g = macs.index(gw)
    for i in range(n):
        if i != g:
            W[i, g] = W[g, i] = 0.5
        for j in range(i + 1, n):
            if i != g and j != g and macs[i][:6] == macs[j][:6]:
                W[i, j] += 0.4; W[j, i] += 0.4
    return W


def thr_at(scores, fpr):
    s = np.sort(scores)[::-1]; k = int(np.floor(fpr * len(s)))
    return s[k] + 1e-9          # alarm when score > s[k]: at most k benign windows alarm


def auc(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg)
    r = np.argsort(np.argsort(np.r_[pos, neg])) + 1
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def rate_of(name):
    """attack rate in packets/s from an annotation name such as TcpSynDevice10L2D or ArpSpoof100L2D"""
    m = re.search(r'(\d+)[LW]2', name)
    return int(m.group(1)) if m else 0


def main(featdir, anndir):
    alld = sorted(os.path.basename(f)[:-4] for f in glob.glob(os.path.join(featdir, '18-*.txt')))
    data = load(featdir, alld)
    # windows that exist in the captures (a capture can start or stop mid-day; missing windows are skipped, not zero)
    have = lambda days: sorted(set(w for w, _ in data) & set(day_windows(days)))
    wcal = have(CAL_DAYS); wdep = have(ATT_DAYS + BEN_DAYS)
    seen = {}
    for (w, m), f in data.items():     # featx keeps printing a device after its first packet: count active windows
        if w in set(wcal) and f[0] > 0:
            seen[m] = seen.get(m, 0) + 1
    macs = sorted(m for m, c in seen.items() if c >= 0.1 * len(wcal))
    # gateway: the MAC that sends the inbound internet traffic, i.e. the one with the largest fan-out
    fan = {m: np.mean([data[(w, m)][2] for w in wcal if (w, m) in data]) for m in macs}
    gw = max(fan, key=fan.get)
    W = graph(macs, gw)
    X = matrix(data, macs, wdep)
    # annotations of the victims in this home and period
    att = []
    for f in glob.glob(os.path.join(anndir, '*.csv')):
        m = os.path.basename(f)[:-4]
        for line in open(f):
            p = line.strip().split(',')
            s, e = int(p[0]), int(p[1])
            if day_windows(ATT_DAYS)[0] * WIN <= s < day_windows(BEN_DAYS)[0] * WIN:
                att.append((s, e, m, p[-1]))
    widx = {w: i for i, w in enumerate(wdep)}
    T, n = X.shape[:2]
    Ylab = np.zeros((T, n), bool); attacked = np.zeros(T, bool); inc, inc_rate = {}, {}
    for s, e, m, name in att:
        ws = [widx[w] for w in range(s // WIN, e // WIN + 1) if w in widx]
        for i in ws:
            attacked[i] = True
            if m in macs:
                Ylab[i, macs.index(m)] = True
        if ws:                     # attacks in a window no capture covers are left out
            inc.setdefault(s, []).extend(ws); inc_rate[s] = rate_of(name)
    ben = np.array([wdep[i] >= day_windows(BEN_DAYS)[0] for i in range(T)])
    vic = [(ws, m) for s, e, m, _ in att if m in macs
           for ws in [[widx[w] for w in range(s // WIN, e // WIN + 1) if w in widx]] if ws]
    scorers = {'Isolated z-score': D.score_isolated, 'Isolated + CUSUM': D.score_isolated_cusum,
               'GSP high-pass': D.score_gsp, 'GSP + CUSUM': D.score_gsp_cusum}
    res = {'info': dict(devices=len(macs), victims=len(set(a[2] for a in att) & set(macs)),
                        days=dict(calibration=CAL_DAYS, attack=ATT_DAYS, benign=BEN_DAYS),
                        cal_windows=len(wcal), attack_day_windows=int((~ben).sum()), benign_windows=int(ben.sum()),
                        attacked_windows=int(attacked.sum()), incidents=len(inc), attacks=len(att), victim_attacks=len(vic),
                        incidents_by_rate={str(k): sum(v == k for v in inc_rate.values()) for k in sorted(set(inc_rate.values()))},
                        edges=int((W > 0).sum() // 2))}

    def scores(f, mode):
        if mode == 'frozen':       # one calibration: the four days before the first attack day, CUSUM over the whole series
            return f(dict(Xcal=matrix(data, macs, wcal), X=X, W=W, n=n))
        # daily re-calibration: each day is scored against the four captured days before it (whatever they
        # contain: no labels are used), and CUSUM restarts at midnight
        S = np.zeros((T, n))
        for dd in np.unique(day):
            prev = [d for d in alld if dt.datetime.strptime('20' + d, '%Y-%m-%d').replace(
                tzinfo=dt.timezone.utc).timestamp() // 86400 < dd][-4:]
            idx = np.nonzero(day == dd)[0]; Xc = matrix(data, macs, have(prev))
            S[idx] = f(dict(Xcal=Xc, X=X[idx], W=W, n=n))
            # a device that sent in fewer than 10% of its calibration windows has no profile (its standard
            # deviation is ~0, so any packet gives an unbounded z-score): it is not scored that day, the same
            # rule that selects the devices on the first calibration
            S[np.ix_(idx, np.nonzero((Xc[..., 0] > 0).mean(0) < 0.1)[0])] = 0
        return S

    day = np.array([w * WIN // 86400 for w in wdep])
    for mode in ('frozen', 'daily'):
        for nm, f in scorers.items():
            S = scores(f, mode)                          # [T, n]
            H = S.max(1)
            r = dict(home_auc=auc(H[attacked], H[ben]), device_auc=auc(S[Ylab], S[ben].ravel()))
            for tag, fpr in (('strict', 0.001), ('main', 0.01)):
                th = thr_at(H[ben], fpr)
                hit = {s: H[list(ws)].max() > th for s, ws in inc.items()}
                r['det_' + tag] = float(np.mean(list(hit.values())))
                for k in sorted(set(inc_rate.values())):
                    r[f'det_{tag}_rate{k}'] = float(np.mean([hit[s] for s in inc if inc_rate[s] == k]))
                r['victim_' + tag] = float(np.mean([any(S[i, macs.index(m)] > th for i in ws) for ws, m in vic]))
                r['fa_' + tag] = float(np.mean(H[ben] > th))
                # alarms on attack days outside the annotated attack windows, and where detected attacks alarm
                r['fa_attackday_' + tag] = float(np.mean(H[~ben & ~attacked] > th))
                top = [int(S[max(ws, key=lambda i: H[i])].argmax()) for s, ws in inc.items() if hit[s]]
                r['gateway_share_' + tag] = float(np.mean([macs[j] == gw for j in top])) if top else 0.0
                # placebo: move each attack to every other placement on the same day that overlaps no annotated
                # attack (same number of windows, consecutive) and average the detection rate over placements.
                # 'clean' placements end before the day's first attacked window, so CUSUM carries no memory of an
                # attack into them. A detector that responds to the attacks detects far more at the true times.
                for kind in ('any', 'clean'):
                    ph = []
                    for s_, ws in inc.items():
                        L = len(ws); d0 = day[ws[0]]; idx = np.nonzero(day == d0)[0]
                        first = idx[attacked[idx]].min()
                        cand = [idx[j:j + L] for j in range(len(idx) - L + 1)
                                if not attacked[idx[j:j + L]].any() and (kind == 'any' or idx[j + L - 1] < first)]
                        if cand:
                            ph.append(np.mean([H[c].max() > th for c in cand]))
                    r[f'placebo_{kind}_{tag}'] = float(np.mean(ph)) if ph else float('nan')
                    r[f'placebo_{kind}_n_{tag}'] = len(ph)
                # per attack day: does the home alarm during an attack, before the day's first attack, and how long
                # after the day's first attacked window does the first alarm inside an attack come (hours)
                dl = []
                for d0 in np.unique(day[~ben]):
                    idx = np.nonzero(day == d0)[0]; a = attacked[idx]; al = H[idx] > th
                    if not a.any():
                        continue
                    f0 = np.nonzero(a)[0][0]; hits = np.nonzero(a & al)[0]
                    dl.append(dict(day=int(d0), attacked_windows=int(a.sum()), alarm_windows=int(al.sum()),
                                   alarm_in_attack=bool(len(hits)), alarm_before_first_attack=bool(al[:f0].any()),
                                   onset_h=float((hits[0] - f0) * WIN / 3600) if len(hits) else None))
                r['days_' + tag] = dl
            res.setdefault(mode, {})[nm] = r
            print(mode, nm, {k: round(v, 3) for k, v in r.items() if not isinstance(v, list)}, flush=True)
    print(res['info'])
    json.dump(res, open('results/res_unsw.json', 'w'), indent=1)


if __name__ == '__main__':
    main(*sys.argv[1:3])
