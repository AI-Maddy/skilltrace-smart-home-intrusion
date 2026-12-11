"""SkillTrace inference on the hub in plain NumPy (no PyTorch), one window at a time.

Runs on 32-bit ARM Linux (ARMv6/ARMv7 cores) as well as on 64-bit ARM cores. The end
devices run nothing: the hub computes each device's per-window traffic statistics from the traffic it
already forwards, and runs everything below. Weights come from export_weights.py (stnet_weights.npz).

Per home the hub keeps: calibration statistics (mu, sd, residual mean/sd), the filter matrix H,
the normalised adjacency A, one GRU state per device and one home GRU state. Per window it does
  z = (x - mu)/sd,  r = ((z - H z) - rmu)/rsd                      (features, as detect.features)
  two graph convolutions, mean/max readout, one device-GRU and one home-GRU step, output heads
which gives the same numbers as detect.STNet run over the whole sequence (the GRUs are causal).

The per-device model (ST-MLP (z), stmlp_weights.npz) has no graph propagation and no residual, so its
device scores need nothing from other devices: an end device can run it on its own traffic alone
(Home over a single device, n = 1, gives the same device scores as the whole-home run)."""
import numpy as np

TAU = 0.5   # as detect.TAU
SD_FLOOR = 0.1   # as detect.SD_FLOOR: floor on calibration standard deviations
STAGES = ['benign', 'entry', 'recon', 'lateral', 'c2', 'impact']


def laplacian(W):
    di = 1 / np.sqrt(np.maximum(W.sum(1), 1e-9))
    return np.eye(len(W)) - di[:, None] * W * di[None, :]


def norm_adj(W):
    A = W + np.eye(len(W)); d = A.sum(1)
    return A / np.sqrt(d)[:, None] / np.sqrt(d)[None]


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


class Home:
    """Calibration of one home: device graph W [n,n] and attack-free calibration windows Xcal [Tc,n,F]."""
    def __init__(self, W, Xcal, tau=TAU, dtype=np.float32):
        self.mu = Xcal.mean(0); self.sd = np.maximum(Xcal.std(0), SD_FLOOR) + 1e-6
        self.H = np.linalg.inv(np.eye(len(W)) + tau * laplacian(W))
        zc = (Xcal - self.mu) / self.sd
        rc = zc - np.einsum('ij,tjf->tif', self.H, zc)
        self.rmu = rc.mean(0); self.rsd = np.maximum(rc.std(0), SD_FLOOR) + 1e-6
        self.A = norm_adj(W)
        for k in ('mu', 'sd', 'H', 'rmu', 'rsd', 'A'):
            setattr(self, k, getattr(self, k).astype(dtype))
        self.n = len(W)

    def features(self, x, use_r=True):
        """One window x [n,F] -> model input [n,2F] = [z, r] (or [n,F] = z for the per-device model)."""
        z = (x - self.mu) / self.sd
        if not use_r:
            return z
        r = (z - self.H @ z - self.rmu) / self.rsd
        return np.concatenate([z, r], -1)


class SkillTrace:
    def __init__(self, path='stnet_weights.npz', dtype=np.float32):
        w = np.load(path)
        self.w = {k: w[k].astype(dtype) for k in w.files if not k.startswith('_')}
        self.hid = self.w['l1.weight'].shape[0]; self.dtype = dtype
        self.graph = bool(w['_graph']) if '_graph' in w.files else True   # False: per-device model (ST-MLP)
        self.use_r = self.w['l1.weight'].shape[1] > 6

    def lin(self, name, x):
        return x @ self.w[name + '.weight'].T + self.w[name + '.bias']

    def gru(self, name, x, h):
        """One step of torch.nn.GRU (gate order r, z, n)."""
        gi = x @ self.w[name + '.weight_ih_l0'].T + self.w[name + '.bias_ih_l0']
        gh = h @ self.w[name + '.weight_hh_l0'].T + self.w[name + '.bias_hh_l0']
        H = self.hid
        r = sigmoid(gi[..., :H] + gh[..., :H]); u = sigmoid(gi[..., H:2 * H] + gh[..., H:2 * H])
        c = np.tanh(gi[..., 2 * H:] + r * gh[..., 2 * H:])
        return (1 - u) * c + u * h

    def reset(self, n):
        self.hn = np.zeros((n, self.hid), self.dtype); self.hg = np.zeros(self.hid, self.dtype)

    def step(self, A, x, home=True):
        """One window: A [n,n] normalised adjacency, x [n,f] inputs. Returns per-device action and
        held probabilities [n], stage probabilities, skill estimates [K] and windows to impact.
        home=False skips the home readout, home GRU and home heads (the device scores do not use them)."""
        prop = (lambda v: A @ v) if self.graph else (lambda v: v)
        h = np.maximum(prop(self.lin('l1', x)) + self.lin('s1', x), 0)
        h = np.maximum(prop(self.lin('l2', h)) + self.lin('s2', h), 0)
        self.hn = self.gru('node_gru', h, self.hn)
        hh = np.concatenate([h, self.hn], -1)
        ln, lh = self.lin('node', hh)[:, 0], self.lin('held', hh)[:, 0]
        # logits are kept for ranking: far from the training data the sigmoid saturates at 1.0 in float32
        dev = dict(node=sigmoid(ln), held=sigmoid(lh), node_logit=ln, held_logit=lh)
        if not home:
            return dev
        g = np.concatenate([h.mean(0), h.max(0)])
        self.hg = self.gru('gru', g, self.hg)
        ls = self.lin('stage', self.hg); ps = np.exp(ls - ls.max()); ps /= ps.sum()
        return dict(dev, stage=ps, skill=sigmoid(self.lin('skill', self.hg)), tti=np.expm1(self.lin('tti', self.hg))[0])


def macs(n, F=6, hid=48, K=5, graph=True, use_r=True, edges=None):
    """Multiply-accumulates per window by part. Graph propagation is counted dense (n*n) unless the
    number of directed edges is given."""
    fin = 2 * F if use_r else F
    nz = (edges + n) if edges is not None else n * n
    out = {'zscore': 2 * n * F,
           'gsp_residual': n * n * F if use_r else 0,
           'device_layers': n * (2 * fin * hid + 2 * hid * hid),
           'graph_propagation': 2 * nz * hid if graph else 0,
           'device_gru': n * 6 * hid * hid,
           'device_heads': n * 2 * 2 * hid,
           'home_gru_heads': 9 * hid * hid + hid * (len(STAGES) + K + 1)}
    out['total'] = sum(out.values())
    return out
