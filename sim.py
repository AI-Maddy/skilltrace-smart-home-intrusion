"""Smart-home device-graph testbed with skill-progressing adversaries.

A home is a weighted graph of IoT devices. Every window t, every device emits a
feature vector (F features). Benign variation is driven by room occupancy and by
graph-smooth noise, so it lives mostly in the low graph frequencies. An adversary
agent holds a skill vector s(t) in [0,1]^K and moves through the kill chain
(entry -> recon -> lateral -> C2 -> impact); its skills grow with practice, and
its stealth skill shrinks its footprint over time.
"""
import numpy as np

TYPES = ['hub', 'camera', 'doorbell', 'thermostat', 'lock', 'plug', 'speaker', 'sensor', 'tv']
# internet-facing types are possible entry points
ENTRY = {'camera', 'doorbell', 'tv', 'speaker'}
# per-type hardening (higher = harder to exploit)
HARD = {'hub': 0.75, 'camera': 0.35, 'doorbell': 0.40, 'thermostat': 0.55, 'lock': 0.70,
        'plug': 0.30, 'speaker': 0.45, 'sensor': 0.50, 'tv': 0.40}
# per-type activity gain (how strongly occupancy drives traffic)
GAIN = {'hub': 0.8, 'camera': 1.0, 'doorbell': 0.6, 'thermostat': 0.4, 'lock': 0.3,
        'plug': 0.5, 'speaker': 0.9, 'sensor': 0.3, 'tv': 1.1}
FEATS = ['pkt_rate', 'bytes_out', 'fan_out', 'port_entropy', 'conn_fail', 'periodicity']
F = len(FEATS)
SKILLS = ['exploit', 'recon', 'lateral', 'c2', 'stealth']
K = len(SKILLS)
STAGES = ['benign', 'entry', 'recon', 'lateral', 'c2', 'impact']
# footprint direction of each action in feature space (pkt, bytes, fan, ent, fail, period)
FOOT = {
    'entry':   np.array([0.6, 0.4, 0.2, 0.3, 1.0, 0.0]),
    'recon':   np.array([0.5, 0.1, 1.0, 1.0, 0.6, 0.0]),
    'lateral': np.array([0.4, 1.0, 0.3, 0.2, 0.8, 0.0]),
    'c2':      np.array([0.2, 0.3, 0.0, 0.0, 0.0, 1.0]),
    'impact':  np.array([1.0, 1.0, 0.6, 0.2, 0.3, 0.0]),
}
ADV_CLASSES = {  # initial skill means (exploit, recon, lateral, c2, stealth)
    'novice':       np.array([0.30, 0.30, 0.20, 0.30, 0.00]),
    'intermediate': np.array([0.50, 0.50, 0.45, 0.50, 0.30]),
    'expert':       np.array([0.75, 0.75, 0.70, 0.75, 0.65]),
}


def make_home(rng, n_min=12, n_max=28):
    """Dependency graph of one home: hub links, same-room links (shared occupancy, local mesh),
    same-vendor links (shared cloud)."""
    n = int(rng.integers(n_min, n_max + 1))
    types = ['hub'] + list(rng.choice(TYPES[1:], n - 1))
    n_rooms = max(2, n // 5)
    room = np.r_[0, rng.integers(0, n_rooms, n - 1)]
    vendor = rng.integers(0, 3, n)
    W = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            w = 0.0
            if i == 0 or j == 0:
                w += 0.5                      # every device talks to the hub
            if room[i] == room[j]:
                w += 1.0                      # same room: shared occupancy, local mesh
            if vendor[i] == vendor[j]:
                w += 0.4                      # same vendor cloud: a shared dependency
            W[i, j] = W[j, i] = w
    return dict(n=n, types=types, room=room, vendor=vendor, W=W, n_rooms=n_rooms)


def laplacian(W, normalized=True):
    d = W.sum(1)
    if not normalized:
        return np.diag(d) - W
    di = 1 / np.sqrt(np.maximum(d, 1e-9))
    return np.eye(len(W)) - di[:, None] * W * di[None, :]


# benign shared-cause events: (who is affected, footprint). They hit many devices at once.
EVENTS = {
    'outage':   np.array([0.3, 0.0, 0.6, 0.5, 1.2, 0.0]),   # ISP/router outage: retries and failures
    'vendor':   np.array([0.8, 0.3, 0.4, 0.3, 0.5, 0.0]),   # vendor cloud incident or firmware push
    'room':     np.array([1.0, 1.0, 0.3, 0.3, 0.1, 0.0]),   # streaming/party burst in one room
}


def benign_events(rng, home, T, rate, amp=1.0):
    """Shared-cause benign events, Poisson-started with `rate` per window, lasting 2-6 windows."""
    n = home['n']; E = np.zeros((T, n, F)); t = 0
    while t < T:
        if rng.random() < rate:
            kind = str(rng.choice(list(EVENTS)))
            if kind == 'outage':
                who = np.arange(n)
            elif kind == 'vendor':
                who = np.nonzero(home['vendor'] == rng.integers(0, 3))[0]
            else:
                who = np.nonzero(home['room'] == rng.integers(0, home['n_rooms']))[0]
            d = int(rng.integers(2, 7))
            E[t:t + d, who] += amp * EVENTS[kind] * rng.uniform(0.8, 1.6) * rng.uniform(0.8, 1.2, (len(who), 1))
            t += d
        t += 1
    return E


def benign_signals(rng, home, T, rho=0.8, tau=4.0, sigma=0.35, event_rate=0.03, event_amp=1.0):
    """Return X[T,n,F]. rho = share of device-level noise that is graph-smooth;
    event_rate = per-window start probability of a shared-cause benign event."""
    n, R = home['n'], home['n_rooms']
    L = laplacian(home['W'])
    lam, U = np.linalg.eigh(L)
    h = 1 / (1 + tau * lam)                    # graph low-pass response
    t = np.arange(T)
    phase = rng.uniform(0, 2 * np.pi, R)
    occ = 0.5 + 0.4 * np.sin(2 * np.pi * t[:, None] / 48 + phase[None]) + 0.25 * rng.standard_normal((T, R))
    gain = np.array([GAIN[k] for k in home['types']])
    base = rng.normal(0, 1, (n, F)) * 0.5     # device-specific operating point
    a = occ[:, home['room']] * gain[None]     # [T,n] activity
    X = base[None] + a[..., None] * np.array([1.0, 0.9, 0.3, 0.2, 0.05, 0.1])[None, None]
    w = rng.standard_normal((T, n, F))
    smooth = np.einsum('ij,tjf->tif', U @ np.diag(h) @ U.T, w)
    smooth /= smooth.std() + 1e-9
    X += sigma * (np.sqrt(rho) * smooth + np.sqrt(1 - rho) * rng.standard_normal((T, n, F)))
    if event_rate > 0:
        X += benign_events(rng, home, T, event_rate, event_amp)
    return X


def run_adversary(rng, home, T, adv='intermediate', t0=None, amp=1.2, stealth_rate=0.015,
                  learn=0.08, kappa=10.0, impact_size=4, impact_len=12):
    """Simulate one intrusion as a sequence of actions. Each action lasts a dwell time that
    shrinks with the relevant skill (d = 2 + round(6 (1 - s_k))), succeeds with probability
    sigmoid(kappa (s_k - hardening)), and raises s_k by practice. Stealth grows while the
    adversary is present and scales every footprint except impact by (1 - 0.85 s_stealth).
    Returns perturbation D[T,n,F], held-node labels Y[T,n], action labels A[T,n] (stage index of the
    action a node takes part in), home stage S[T] and skills Sk[T,K]."""
    n, types, W = home['n'], home['types'], home['W']
    s = np.clip(ADV_CLASSES[adv] + rng.normal(0, 0.05, K), 0, 0.95)
    t0 = int(rng.integers(T // 5, T // 2)) if t0 is None else t0
    D = np.zeros((T, n, F)); Y = np.zeros((T, n), int); A = np.zeros((T, n), int)
    S = np.zeros(T, int); Sk = np.zeros((T, K))
    hard = np.array([HARD[k] for k in types])
    comp, known = set(), set()
    stage, plan, left, c2_left, imp_left = 'entry', None, 0, None, impact_len
    sig = lambda x: 1 / (1 + np.exp(-x))
    dwell = lambda sk: 2 + int(round(6 * (1 - sk)))
    for t in range(T):
        Sk[t] = s
        if t < t0 or stage == 'done':
            for v in comp:
                Y[t, v] = 1
            continue
        if left == 0:  # choose the next action
            if stage == 'entry':
                v = int(rng.choice([i for i in range(n) if types[i] in ENTRY]))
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
        a_eff = amp * (1 - 0.85 * s[4])
        for v in comp:
            Y[t, v] = 1
            if act not in ('c2', 'impact'):   # low-rate persistent beacon of every held device
                D[t, v] += 0.25 * a_eff * FOOT['c2']
        for v, sc in parts:
            av = amp * sc if act == 'impact' else a_eff * sc
            D[t, v] += av * FOOT[act] * (0.8 + 0.4 * rng.random())
            A[t, v] = STAGES.index(act)
        S[t] = STAGES.index(act)
        s[4] += stealth_rate * (1 - s[4])
        left -= 1
        if left == 0:  # resolve the action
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
    return dict(D=D, Y=Y, A=A, S=S, Sk=Sk, t0=t0, n_comp=len(comp))


def make_dataset(seed, n_homes, T=160, adv_mix=('novice', 'intermediate', 'expert'), p_attack=0.8,
                 rho=0.8, stealth_rate=0.015, amp=1.2, event_rate=0.03, event_amp=1.0, n_range=(12, 28),
                 post=None):
    """post(rng, home, r, T) -> (r, E2), optional: changes the intrusion r and adds extra benign
    events E2 (used by the robustness tests in exp_review.py)."""
    rng = np.random.default_rng(seed)
    homes = []
    for h in range(n_homes):
        home = make_home(rng, *n_range)
        # one continuous benign series per home (same operating point and occupancy process):
        # the first 96 windows are the attack-free calibration period, the next T are deployment
        Xall = benign_signals(rng, home, 96 + T, rho=rho, event_rate=0)
        Eall = benign_events(rng, home, 96 + T, event_rate, event_amp) if event_rate > 0 else np.zeros_like(Xall)
        Xall = Xall + Eall
        Xcal, Xb, Ev = Xall[:96], Xall[96:], Eall[96:]
        attacked = rng.random() < p_attack
        adv = str(rng.choice(adv_mix))
        if attacked:
            r = run_adversary(rng, home, T, adv=adv, stealth_rate=stealth_rate, amp=amp)
        else:
            r = dict(D=np.zeros_like(Xb), Y=np.zeros((T, home['n']), int), A=np.zeros((T, home['n']), int),
                     S=np.zeros(T, int), Sk=np.zeros((T, K)), t0=-1, n_comp=0)
            adv = 'none'
        if post is not None:
            r, E2 = post(rng, home, r, T)
            Xb = Xb + E2; Ev = Ev + E2
        home.update(X=Xb + r['D'], Xcal=Xcal, adv=adv, ev=np.abs(Ev).sum(-1) > 0, **{k: r[k] for k in ('Y', 'A', 'S', 'Sk', 't0', 'n_comp')})
        homes.append(home)
    return homes
