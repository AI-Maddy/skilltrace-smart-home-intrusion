"""Evaluation metrics shared by the experiments."""
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score


def node_metrics(scores, homes):
    """scores: list of [T,n] arrays. Node-window AUC, AP and TPR at 1% node-window FPR."""
    s = np.concatenate([x.ravel() for x in scores])
    y = np.concatenate([(h['A'] > 0).ravel() for h in homes])
    thr = np.quantile(s[~y], 0.99)
    r = dict(auc=roc_auc_score(y, s), ap=average_precision_score(y, s), tpr1=float((s[y] > thr).mean()))
    held = np.concatenate([(h['Y'] > 0).ravel() for h in homes])   # localisation of compromised (held) devices
    if held.any():
        r['auc_held'] = roc_auc_score(held, s)
    return r


def incident_metrics(scores, homes, fpr=0.01):
    """Home alarm = max node score. Threshold gives `fpr` of benign home-windows (all windows of
    un-attacked homes plus pre-intrusion windows). Returns detection rate, rate before impact,
    and median delay (windows from intrusion start to first alarm)."""
    hs = [x.max(1) for x in scores]
    ben = np.concatenate([x[:h['t0']] if h['t0'] >= 0 else x for x, h in zip(hs, homes)])
    thr = np.quantile(ben, 1 - fpr); thr01 = np.quantile(ben, 1 - fpr / 10)
    det, pre, delay, inc = [], [], [], []
    for x, h in zip(hs, homes):
        if h['t0'] < 0:
            continue
        hit = np.nonzero(x[h['t0']:] > thr)[0]
        imp = np.nonzero(h['S'] == 5)[0]
        t_imp = imp[0] - h['t0'] if len(imp) else len(x) - h['t0']
        det.append(len(hit) > 0)
        pre.append(len(hit) > 0 and hit[0] < t_imp)
        delay.append(hit[0] if len(hit) else len(x) - h['t0'])
        # per-intrusion record for confidence intervals: first alarm (-1 = none), time to impact, reached impact,
        # class, time of the first lateral compromise (second held device, -1 = never), first alarm at fpr/10
        lat = np.nonzero((h['Y'][h['t0']:] > 0).sum(1) >= 2)[0]
        hit01 = np.nonzero(x[h['t0']:] > thr01)[0]
        inc.append([int(hit[0]) if len(hit) else -1, int(t_imp), int(len(imp) > 0), h['adv'],
                    int(lat[0]) if len(lat) else -1, int(hit01[0]) if len(hit01) else -1])
    return dict(detected=float(np.mean(det)), before_impact=float(np.mean(pre)), delay_med=float(np.median(delay)),
                inc=inc)


def stage_metrics(P_stage, homes):
    """Window-level stage accuracy on attacked windows (true stage > 0) and macro-F1 over stages."""
    from sklearn.metrics import f1_score
    y = np.concatenate([h['S'] for h in homes])
    p = np.concatenate(P_stage).argmax(-1) if isinstance(P_stage, list) else P_stage.argmax(-1)
    a = y > 0
    return dict(stage_acc=float((p[a] == y[a]).mean()), stage_f1=float(f1_score(y, p, average='macro')))


def event_false_alarms(scores, homes, fpr=0.01):
    """Share of benign node-windows hit by a shared-cause event that exceed the 1%-FPR node threshold."""
    s = np.concatenate([x.ravel() for x in scores])
    y = np.concatenate([(h['A'] > 0).ravel() for h in homes])
    ev = np.concatenate([h['ev'].ravel() for h in homes])
    thr = np.quantile(s[~y], 1 - fpr)
    return float((s[ev & ~y] > thr).mean()) if (ev & ~y).any() else float('nan')


def held_auc(scores, homes):
    """AUC of a score for compromised (held) devices against the others, over all device-windows."""
    s = np.concatenate([x.ravel() for x in scores]); y = np.concatenate([(h['Y'] > 0).ravel() for h in homes])
    return float(roc_auc_score(y, s))


def combine(sa, sb, homes):
    """OR-combination of two detectors: each node score becomes its rank among benign node-windows
    (un-attacked homes and pre-intrusion windows) of that detector; the combined score is the larger rank,
    so one joint threshold sets the false-alarm rate of 'alarm if either detector alarms'."""
    out = [np.zeros_like(x, dtype=float) for x in sa]
    for s in (sa, sb):
        ben = np.sort(np.concatenate([(x[:h['t0']] if h['t0'] >= 0 else x).ravel() for x, h in zip(s, homes)]))
        for i, x in enumerate(s):
            out[i] = np.maximum(out[i], np.searchsorted(ben, x, side='right') / len(ben))
    return out
