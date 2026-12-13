"""Write the binary inputs of skilltrace.c: model weights and three test homes (float32, little-endian).
Usage: python3 export_c_data.py OUT_DIR             (run from code/c; needs ../stnet_weights.npz, ../stmlp_weights.npz)
       python3 export_c_data.py --check CHECK_FILE   compare the C program's check_<host>.txt with NumPy"""
import os, sys, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import sim, np_infer as NI

HERE = os.path.dirname(os.path.abspath(__file__))
ORDER = ['l1', 's1', 'l2', 's2', 'gru', 'node_gru', 'node', 'held', 'stage', 'skill', 'tti']


def homes():
    return {n: sim.make_dataset(9, 1, n_range=(n, n))[0] for n in (12, 28, 40)}


def write_net(npz, fn):
    w = np.load(npz); f = open(fn, 'wb')
    hid, fin = w['l1.weight'].shape
    np.array([hid, fin, int(w['_graph'])], '<i4').tofile(f)
    for k in ORDER:
        names = ['weight_ih_l0', 'weight_hh_l0', 'bias_ih_l0', 'bias_hh_l0'] if 'gru' in k else ['weight', 'bias']
        for p in names:
            w[f'{k}.{p}'].astype('<f4').tofile(f)
    f.close()


def write_home(h, fn):
    hm = NI.Home(h['W'], h['Xcal']); f = open(fn, 'wb')
    np.array([h['n'], sim.F, len(h['X'])], '<i4').tofile(f)
    for a in (hm.mu, hm.sd, hm.rmu, hm.rsd, hm.H, hm.A, h['X']):
        np.asarray(a, '<f4').tofile(f)
    f.close()


def numpy_reference():
    h = homes()[12]; hm = NI.Home(h['W'], h['Xcal'])
    st = NI.SkillTrace(os.path.join(HERE, '..', 'stnet_weights.npz'))
    mlp = NI.SkillTrace(os.path.join(HERE, '..', 'stmlp_weights.npz'))
    dev = NI.Home(np.zeros((1, 1)), h['Xcal'][:, :1]); one = np.ones((1, 1), np.float32)
    st.reset(hm.n); mlp.reset(1); rows = []
    for x in h['X'].astype(np.float32):
        o = st.step(hm.A, hm.features(x)); d = mlp.step(one, dev.features(x[:1], use_r=False), home=False)
        rows.append(np.concatenate([o['node'], o['held'], o['stage'], o['skill'], [o['tti']], d['node'], d['held']]))
    return np.array(rows)


if __name__ == '__main__':
    if sys.argv[1] == '--check':
        c = np.loadtxt(sys.argv[2]); r = numpy_reference()
        d = np.abs(c - r) / (1 + np.abs(r))
        print(f'max difference C vs NumPy: {d.max():.2e} over {r.size} outputs'); sys.exit(int(d.max() > 1e-4))
    out = sys.argv[1]; os.makedirs(out, exist_ok=True)
    write_net(os.path.join(HERE, '..', 'stnet_weights.npz'), os.path.join(out, 'stnet.bin'))
    write_net(os.path.join(HERE, '..', 'stmlp_weights.npz'), os.path.join(out, 'stmlp.bin'))
    for n, h in homes().items():
        write_home(h, os.path.join(out, f'home_{n}.bin'))
    print('wrote', sorted(os.listdir(out)))
