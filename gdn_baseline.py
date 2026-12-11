"""GDN baseline (Deng & Hooi, AAAI 2021) run from the authors' public code, label-free.

GDN learns a sparse graph over the channels of one multivariate series and flags channels that the learned
relations fail to forecast. We use it as intended, one model per series: each test home is one series whose
channels are its devices' six standardised features (n x 6 channels), trained on that home's 96 attack-free
calibration windows and applied to its deployment windows. Hyper-parameters are the defaults of the authors'
run.sh (window 5, embedding 64, top-k 5, output layer 128, batch 32, 30 epochs, Adam 1e-3, 20% validation with
the best validation epoch kept). Scoring follows the authors' evaluate.py (absolute forecast error, normalised
by median and IQR, mean over the last 4 windows), except that the median and IQR come from the home's own
calibration errors instead of the test errors, so the score is causal. A device's score is the maximum over
its six channels, as GDN takes the maximum over channels.

Needs a clone of https://github.com/d-ailin/GDN (commit 9853899, MIT) in $GDN_DIR, torch_geometric (tested 2.8.1)
and pytz. The authors' files are used unchanged; two details are adapted to the current torch_geometric API (below).
Usage: GDN_DIR=/path/to/GDN python3 gdn_baseline.py [seed ...]   (default 0 1 2; adds to results/res_gdn.json)"""
import os, sys, json, copy, time, numpy as np, torch
import sim, detect as D, metrics as M

sys.path.insert(0, os.environ.get('GDN_DIR', '../../ext/GDN'))
from util.env import set_device          # noqa: E402  (authors' code)
from models.GDN import GDN               # noqa: E402
import models.graph_layer as _gl          # noqa: E402
from torch_geometric.utils import softmax as _softmax  # noqa: E402

# Two adaptations to torch_geometric >= 2 (the 2021 code targets 1.5): softmax takes the node count as num_nodes
# (the old code passes it positionally, which is now ptr), and MessagePassing's node_dim default moved from 0 to -2.
_gl.softmax = lambda src, index, num_nodes=None: _softmax(src, index, num_nodes=num_nodes)

set_device(torch.device('cpu')); torch.set_num_threads(int(os.environ.get('TORCH_THREADS', 1)))
WIN, BATCH, EPOCHS, DIM, TOPK, OUTDIM, VAL = 5, 32, 30, 64, 5, 128, 0.2
NCAL, NTE = 96, 120


def windows(X, t0, t1):
    """Inputs X[t-WIN:t] (channels x WIN) and targets X[t] for t in [t0, t1)."""
    x = np.ascontiguousarray(np.stack([X[t - WIN:t].T for t in range(t0, t1)])); y = X[t0:t1]
    return torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)


def home_scores(h, seed):
    z, zc = D.zscore(h); n, F = h['n'], zc.shape[-1]
    X = np.concatenate([zc, z]).reshape(-1, n * F)            # [T, channels]
    N = X.shape[1]
    ei = torch.tensor([[j, i] for i in range(N) for j in range(N) if i != j], dtype=torch.long).T
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    m = GDN([ei], N, dim=DIM, input_dim=WIN, out_layer_num=1, out_layer_inter_dim=OUTDIM, topk=min(TOPK, N - 1))
    for layer in m.gnn_layers:
        layer.gnn.node_dim = 0
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    xt, yt = windows(X, WIN, NCAL)
    idx = rng.permutation(len(xt)); nv = int(VAL * len(xt)); va, tr = idx[:nv], idx[nv:]
    best, best_state = 1e18, None
    for _ in range(EPOCHS):
        m.train()
        for b in range(0, len(tr), BATCH):
            k = tr[b:b + BATCH]
            if len(k) < 2:
                continue
            loss = torch.nn.functional.mse_loss(m(xt[k], ei), yt[k]); opt.zero_grad(); loss.backward(); opt.step()
        m.eval()
        with torch.no_grad():
            v = torch.nn.functional.mse_loss(m(xt[va], ei), yt[va]).item()
        if v < best:
            best, best_state = v, copy.deepcopy(m.state_dict())
    m.load_state_dict(best_state); m.eval()
    with torch.no_grad():
        xa, ya = windows(X, WIN, len(X))
        err = (m(xa, ei) - ya).abs().numpy()                      # windows WIN..T-1
    err = np.concatenate([err[:1].repeat(WIN, 0), err])          # pad the first WIN windows
    mid = np.median(err[WIN:NCAL], 0); iqr = np.subtract(*np.percentile(err[WIN:NCAL], [75, 25], 0))
    s = (err - mid) / (np.abs(iqr) + 1e-2)
    sm = np.stack([s[max(0, t - 3):t + 1].mean(0) for t in range(len(s))])   # authors' smoothing (before_num = 3)
    return sm[NCAL:].reshape(-1, n, F).max(-1)                   # [T_deploy, n]


def ev(sc, te):
    r = M.node_metrics(sc, te); r.update(M.incident_metrics(sc, te)); r['event_fa'] = M.event_false_alarms(sc, te)
    return r


if __name__ == '__main__' and sys.argv[1:2] == ['merge']:   # python3 gdn_baseline.py merge: parts -> results/res_gdn.json
    import glob
    res = {}
    for f in sorted(glob.glob('results/parts/res_gdn_*.json')):
        for c, d in json.load(open(f)).items():
            for m, v in d.items():
                res.setdefault(c, {}).setdefault(m, []).extend(v)
    json.dump(res, open('results/res_gdn.json', 'w'), indent=1)
    sys.exit()
if __name__ == '__main__':
    seeds = [int(a) for a in sys.argv[1:]] or [0, 1, 2]
    out = os.environ.get('OUT', 'results/res_gdn.json')
    res = json.load(open(out)) if os.path.exists(out) else {}
    t0 = time.time()
    for seed in seeds:
        TE = {'main': sim.make_dataset(1000 + seed, NTE), 'expert only': sim.make_dataset(5000 + seed, NTE, adv_mix=('expert',))}
        for cond, te in TE.items():
            sc = [home_scores(h, seed * 1000 + i) for i, h in enumerate(te)]
            r = ev(sc, te); res.setdefault(cond, {}).setdefault('GDN', []).append(r)
            json.dump(res, open(out, 'w'), indent=1)
            print(seed, cond, round(time.time() - t0), {k: round(r[k], 3) for k in ('auc', 'ap', 'before_impact')}, flush=True)
