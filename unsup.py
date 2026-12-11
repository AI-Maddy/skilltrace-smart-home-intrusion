"""Unsupervised learned baselines: trained on attack-free calibration windows only, no attack labels.

- Autoencoder: per-device MLP autoencoder on the last 4 windows of z (the per-device autoencoder recipe of prior IoT detectors and Kitsune:
  learn benign traffic, alarm on reconstruction error).
- GRU forecaster: per-device GRU that predicts the next window of z; score = forecast error.
  Memory without labels.
- Graph forecaster: the same with two graph convolutions before the GRU (in the spirit of GDN /
  MTAD-GAT, with the known device graph instead of a learned one). Graph and memory without labels.
Errors are standardised per device and feature with the device's own calibration errors."""
import numpy as np, torch, torch.nn as nn
import detect as D

WIN = 4


def _pack(homes, part):
    """part = 'cal' (calibration z) or 'all' (calibration then deployment z)."""
    nmax = max(h['n'] for h in homes); Z, A, M = [], [], []
    for h in homes:
        z, zc = D.zscore(h)
        x = zc if part == 'cal' else np.concatenate([zc, z])
        xx = np.zeros((len(x), nmax, x.shape[-1]), np.float32); xx[:, :h['n']] = x
        a = np.zeros((nmax, nmax), np.float32); a[:h['n'], :h['n']] = D.norm_adj(h['W'])
        m = np.zeros(nmax, np.float32); m[:h['n']] = 1
        Z.append(xx); A.append(a); M.append(m)
    st = lambda L: torch.tensor(np.stack(L))
    return st(Z), st(A), st(M)


def _lags(Z):   # [B,T,N,F] -> [B,T,N,F*WIN], earlier windows repeat the first one
    T = Z.shape[1]
    return torch.cat([torch.cat([Z[:, :1].expand(-1, k, -1, -1), Z[:, :T - k]], 1) for k in range(WIN)], -1)


class AE(nn.Module):
    def __init__(self, f):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(f * WIN, 12), nn.ReLU(), nn.Linear(12, 4), nn.ReLU(),
                                 nn.Linear(4, 12), nn.ReLU(), nn.Linear(12, f * WIN))

    def forward(self, Z, A):
        X = _lags(Z)
        return X, self.net(X)


class Forecaster(nn.Module):
    def __init__(self, f, hid=32, graph=False):
        super().__init__()
        self.graph = graph
        self.l1 = nn.Linear(f, hid); self.s1 = nn.Linear(f, hid)
        self.l2 = nn.Linear(hid, hid); self.s2 = nn.Linear(hid, hid)
        self.gru = nn.GRU(hid, hid, batch_first=True); self.out = nn.Linear(hid, f)

    def forward(self, Z, A):
        B, T, N, _ = Z.shape
        prop = (lambda h: torch.einsum('bij,btjf->btif', A, h)) if self.graph else (lambda h: 0)
        h = torch.relu(prop(self.l1(Z)) + self.s1(Z))
        h = torch.relu(prop(self.l2(h)) + self.s2(h))
        g, _ = self.gru(h.permute(0, 2, 1, 3).reshape(B * N, T, -1))
        pred = self.out(g).reshape(B, N, T, -1).permute(0, 2, 1, 3)
        # prediction made at t is for t+1; target and prediction aligned on windows 1..T-1
        return Z[:, 1:], pred[:, :-1]


def train(homes, kind, epochs=30, seed=0, bs=16, lr=3e-3):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    Z, A, M = _pack(homes, 'cal')
    m = AE(Z.shape[-1]) if kind == 'ae' else Forecaster(Z.shape[-1], graph=(kind == 'graph'))
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    for _ in range(epochs):
        for i in range(0, len(Z), bs):
            b = torch.from_numpy(rng.choice(len(Z), min(bs, len(Z)), replace=False))
            y, p = m(Z[b], A[b]); Mb = M[b][:, None, :, None]
            loss = (((p - y) ** 2) * Mb).sum() / (Mb.sum() * y.shape[1] * y.shape[-1])
            opt.zero_grad(); loss.backward(); opt.step()
    return m


@torch.no_grad()
def scores(m, homes, ncal=96):
    """Per-home [T,n] anomaly scores on the deployment windows."""
    out = []
    for h in homes:
        Z, A, _ = _pack([h], 'all')
        y, p = m(Z, A)
        e = (p - y)[0].numpy()[..., :h['n'], :]
        if isinstance(m, Forecaster):        # error at window t+1; pad the first window
            e = np.concatenate([e[:1], e])
        else:                                # AE reconstructs the 4-window stack; keep the newest window
            e = e[..., :Z.shape[-1]]
        ec, ed = e[:ncal], e[ncal:]
        mu, sd = ec.mean(0), ec.std(0) + 1e-6
        out.append(np.sqrt((((ed - mu) / sd) ** 2).mean(-1)))
    return out
