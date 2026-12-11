"""Detectors: isolated per-device z-score, GSP graph high-pass residual, and GNNs."""
import os, numpy as np, torch, torch.nn as nn
from sim import laplacian, F, K, STAGES

torch.set_num_threads(int(os.environ.get('TORCH_THREADS', 4)))
TAU = 0.5   # GSP filter strength, selected on validation homes (exp_extra.py tau)
# Floor on every calibration standard deviation (features and GSP residuals). On real captures a feature can be
# constant during calibration (a device that never fails a connection), which made z-scores explode (~1e6). The
# floor never binds in the simulator (smallest calibration sd 0.23 for features, 0.12 for residuals), so the
# simulation results are unchanged.
SD_FLOOR = 0.1


def _sd(x):
    return np.maximum(x.std(0), SD_FLOOR) + 1e-6


def zscore(home):
    """Per-device standardisation with statistics each device learns from its own benign calibration."""
    mu = home['Xcal'].mean(0); sd = _sd(home['Xcal'])
    return (home['X'] - mu) / sd, (home['Xcal'] - mu) / sd


def gsp_filter(W, tau=TAU):
    """Tikhonov graph low-pass H = (I + tau L)^-1; the high-pass residual is (I - H) x."""
    L = laplacian(W)
    return np.linalg.inv(np.eye(len(W)) + tau * L)


def ewma(S, a):
    if a >= 1:
        return S
    out = np.empty_like(S); m = S[0]
    for t in range(len(S)):
        m = a * S[t] + (1 - a) * m; out[t] = m
    return out


def features(home, tau=TAU):
    """Return per-window node inputs: z [T,n,F] and normalised GSP residual r [T,n,F]."""
    z, zc = zscore(home)
    H = gsp_filter(home['W'], tau)
    r = z - np.einsum('ij,tjf->tif', H, z)
    rc = zc - np.einsum('ij,tjf->tif', H, zc)
    r = (r - rc.mean(0)) / _sd(rc)
    return z, r


def score_isolated(home, a=1.0):
    z, _ = features(home)
    return ewma(np.sqrt((np.maximum(z, 0) ** 2).sum(-1)), a)


def cusum(S, Scal):
    """Per-node one-sided CUSUM on a score; drift k = benign 90th percentile from calibration."""
    k = np.quantile(Scal, 0.9, axis=0); out = np.zeros_like(S); c = np.zeros(S.shape[1])
    for t in range(len(S)):
        c = np.maximum(0, c + S[t] - k); out[t] = c
    return out


def score_isolated_cusum(home):
    z, zc = features(home)[0], zscore(home)[1]
    f = lambda x: np.sqrt((np.maximum(x, 0) ** 2).sum(-1))
    return cusum(f(z), f(zc))


def score_gsp_cusum(home, tau=TAU):
    z, zc = zscore(home)
    H = gsp_filter(home['W'], tau)
    r = z - np.einsum('ij,tjf->tif', H, z); rc = zc - np.einsum('ij,tjf->tif', H, zc)
    mu, sd = rc.mean(0), _sd(rc)
    f = lambda x: np.sqrt((np.maximum((x - mu) / sd, 0) ** 2).sum(-1))
    return cusum(f(r), f(rc))


def score_gsp(home, a=1.0, tau=TAU):
    _, r = features(home, tau)
    return ewma(np.sqrt((np.maximum(r, 0) ** 2).sum(-1)), a)


# ----------------------------------------------------------------------------- GNN inputs
def node_inputs(home, use_z=True, use_r=True, win=4):
    z, r = features(home)
    parts = ([z] if use_z else []) + ([r] if use_r else [])
    x = np.concatenate(parts, -1)                          # [T,n,f]
    T = len(x)
    lag = [np.concatenate([np.repeat(x[:1], k, 0), x[:T - k]]) for k in range(win)]
    return np.concatenate(lag, -1).astype(np.float32)      # [T,n,f*win]


def norm_adj(W):
    A = W + np.eye(len(W)); d = A.sum(1)
    return (A / np.sqrt(d)[:, None] / np.sqrt(d)[None]).astype(np.float32)


def node_target(home):
    """A node-window is positive when the node takes part in an adversary action in that window."""
    return (home['A'] > 0).astype(np.float32)


# ----------------------------------------------------------------------------- spatio-temporal GNN
def tti_target(home):
    """Windows remaining until the impact stage starts (defined during the intrusion, before impact)."""
    T = len(home['S']); y = np.full(T, np.nan)
    imp = np.nonzero(home['S'] == 5)[0]
    if home['t0'] >= 0 and len(imp):
        t = np.arange(home['t0'], imp[0]); y[t] = imp[0] - t
    return y


def pack_seq(homes, use_z=True, use_r=True, nmax=None, win=1):
    nmax = nmax or max(h['n'] for h in homes)
    X, A, M, Y, S, Kk, R, Hl = [], [], [], [], [], [], [], []
    for h in homes:
        x = node_inputs(h, use_z, use_r, win=win); T, n, f = x.shape
        xx = np.zeros((T, nmax, f), np.float32); xx[:, :n] = x
        a = np.zeros((nmax, nmax), np.float32); a[:n, :n] = norm_adj(h['W'])
        m = np.zeros(nmax, np.float32); m[:n] = 1
        y = np.zeros((T, nmax), np.float32); y[:, :n] = node_target(h)
        hy = np.zeros((T, nmax), np.float32); hy[:, :n] = h['Y'] > 0   # compromised (held) devices
        Hl.append(hy)
        X.append(xx); A.append(a); M.append(m); Y.append(y); S.append(h['S']); Kk.append(h['Sk']); R.append(tti_target(h))
    st = lambda L, dt=torch.float32: torch.tensor(np.stack(L), dtype=dt)
    return dict(X=st(X), A=st(A), M=st(M), Y=st(Y), S=st(S, torch.long), K=st(Kk), R=st(R), H=st(Hl))


class STNet(nn.Module):
    """GCN per window (graph=False gives a per-device MLP), graph readout, GRU over windows."""
    def __init__(self, fin, hid=48, graph=True, temporal=True):
        super().__init__()
        self.graph, self.temporal = graph, temporal
        self.l1 = nn.Linear(fin, hid); self.l2 = nn.Linear(hid, hid)
        self.s1 = nn.Linear(fin, hid); self.s2 = nn.Linear(hid, hid)
        self.gru = nn.GRU(2 * hid, hid, batch_first=True)
        self.node_gru = nn.GRU(hid, hid, batch_first=True)
        self.node = nn.Linear(2 * hid, 1)
        self.held = nn.Linear(2 * hid, 1)   # is the device compromised (held), acting or not
        self.stage = nn.Linear(hid if temporal else 2 * hid, len(STAGES))
        self.skill = nn.Linear(hid if temporal else 2 * hid, K)
        self.tti = nn.Linear(hid if temporal else 2 * hid, 1)

    def forward(self, X, A, M):
        # X [B,T,N,f], A [B,N,N], M [B,N]
        B, T, N, _ = X.shape
        prop = (lambda h: torch.einsum('bij,btjf->btif', A, h)) if self.graph else (lambda h: h)
        Mx = M[:, None, :, None]
        h = torch.relu(prop(self.l1(X)) + self.s1(X))
        h = torch.relu(prop(self.l2(h)) + self.s2(h)) * Mx
        mean = h.sum(2) / M.sum(1)[:, None, None]
        mx = (h - 1e4 * (1 - Mx)).max(2).values
        g = torch.cat([mean, mx], -1)                                  # [B,T,2h]
        if self.temporal:
            hn, _ = self.node_gru(h.permute(0, 2, 1, 3).reshape(B * N, T, -1))
            hn = hn.reshape(B, N, T, -1).permute(0, 2, 1, 3)
            z, _ = self.gru(g)
        else:
            hn = torch.zeros_like(h); z = g
        hh = torch.cat([h, hn], -1)
        return (self.node(hh).squeeze(-1), self.stage(z), torch.sigmoid(self.skill(z)), self.tti(z).squeeze(-1),
                self.held(hh).squeeze(-1))


def train_seq(P, graph=True, temporal=True, epochs=30, seed=0, bs=8, lr=3e-3, quiet=True):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    m = STNet(P['X'].shape[-1], graph=graph, temporal=temporal)
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    pos = float((P['Y'] * P['M'][:, None]).sum()); neg = float(P['M'].sum() * P['Y'].shape[1]) - pos
    bce = nn.BCEWithLogitsLoss(reduction='none', pos_weight=torch.tensor(min(50.0, neg / max(pos, 1))))
    hp = float((P['H'] * P['M'][:, None]).sum())
    bce_h = nn.BCEWithLogitsLoss(reduction='none', pos_weight=torch.tensor(min(50.0, (neg + pos - hp) / max(hp, 1))))
    cnt = torch.bincount(P['S'].ravel(), minlength=len(STAGES)).float()
    ce = nn.CrossEntropyLoss(weight=(cnt.sum() / (len(STAGES) * cnt.clamp(min=1))).clamp(max=20))
    H = len(P['X'])
    for ep in range(epochs):
        for i in range(0, H, bs):
            b = torch.from_numpy(np.sort(rng.choice(H, min(bs, H), replace=False)))
            ln, ls, lk, lr_, lh = m(P['X'][b], P['A'][b], P['M'][b])
            Mn = P['M'][b][:, None].expand_as(ln)
            loss = (bce(ln, P['Y'][b]) * Mn).sum() / Mn.sum()
            loss = loss + 0.5 * (bce_h(lh, P['H'][b]) * Mn).sum() / Mn.sum()
            loss = loss + 0.5 * ce(ls.reshape(-1, len(STAGES)), P['S'][b].reshape(-1))
            att = P['S'][b] > 0
            if att.any():
                loss = loss + 2.0 * ((lk[att] - P['K'][b][att]) ** 2).mean()
            r = P['R'][b]; ok = ~torch.isnan(r)
            if ok.any():
                loss = loss + 0.2 * ((lr_[ok] - torch.log1p(r[ok])) ** 2).mean()
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 5.0); opt.step()
        if not quiet:
            print('epoch', ep, round(float(loss), 4), flush=True)
    return m


@torch.no_grad()
def predict_seq(m, P, bs=16):
    out = [[], [], [], [], []]
    for i in range(0, len(P['X']), bs):
        sl = slice(i, i + bs)
        ln, ls, lk, lr_, lh = m(P['X'][sl], P['A'][sl], P['M'][sl])
        out[0].append(torch.sigmoid(ln)); out[1].append(torch.softmax(ls, -1)); out[2].append(lk); out[3].append(torch.expm1(lr_))
        out[4].append(torch.sigmoid(lh))
    return [torch.cat(o).numpy() for o in out]
