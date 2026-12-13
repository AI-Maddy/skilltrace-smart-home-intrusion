"""A real Mirai infection in a real IoT network: the label-free detectors and the simulation-trained models on the
Mirai capture released with Kitsune (Mirsky et al., NDSS 2018; github.com/ymirsky/Kitsune-py, mirai.zip).

The capture is two hours of a lab IoT network (cameras and other devices behind one gateway). About 74 minutes
in, host .107 opens telnet sessions to device .110, which then scans for telnet on port 23/2323 for the rest of
the capture. The capture has no per-packet labels in this release, so the attack start is taken from the
traffic: the first telnet connection attempt from .107 to .110 (window 74). Positive devices: .107 and .110.

Protocol (as for the testbed, fixed before running): featx by IP, 60-s windows; devices = local senders active in
at least 10% of the calibration windows; graph = every device to the gateway (.1, 0.5) plus same MAC vendor
prefix (+0.4); calibration = windows 0-49, benign test = windows 50 to the attack start, threshold = the
largest benign-test home score (no false alarm on the benign test windows).
Usage: python3 kitsune_mirai.py mirai.pcap FEATX  -> results/res_kitsune_mirai.json"""
import sys, os, json, subprocess, numpy as np
import testbed_eval as E

CAL = 50


def main(pcap, fx):
    data = E.featx(fx, pcap)
    w0 = min(w for w, _ in data); wins = sorted(set(w for w, _ in data))[:-1]      # the last window is not closed
    ips = sorted(set(ip for _, ip in data))
    out = subprocess.run(['tshark', '-r', pcap, '-T', 'fields', '-e', 'frame.time_epoch', '-e', 'ip.src', '-e', 'ip.dst',
                          '-e', 'eth.src', '-Y', 'ip'], capture_output=True, text=True).stdout.splitlines()
    mac, start = {}, None
    for line in out:
        p = line.split('\t')
        if len(p) < 4:
            continue
        if ',' not in p[1]:
            mac.setdefault(p[1], p[3])
    for line in subprocess.run(['tshark', '-r', pcap, '-T', 'fields', '-e', 'frame.time_epoch', '-Y',
                                'ip.src==192.168.2.107 && ip.dst==192.168.2.110 && tcp.dstport==23 && tcp.flags.syn==1'],
                               capture_output=True, text=True).stdout.split():
        start = float(line); break
    att = int(start // E.WIN) - w0
    act = {ip: np.mean([(w, ip) in data and data[(w, ip)][0] > 0 for w in wins[:CAL]]) for ip in ips}
    devs = [ip for ip in ips if act[ip] >= 0.1 or ip in ('192.168.2.107', '192.168.2.110')]
    gw = '192.168.2.1'; n = len(devs)
    W = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            w = 0.5 if gw in (devs[i], devs[j]) else 0.0
            if devs[i] != gw and devs[j] != gw and mac.get(devs[i], 'x')[:8] == mac.get(devs[j], 'y')[:8]:
                w += 0.4
            W[i, j] = W[j, i] = w
    X = np.array([[data.get((w, ip), np.zeros(6)) for ip in devs] for w in wins])
    X[..., :3] = np.log1p(X[..., :3])
    h = dict(Xcal=X[:CAL], X=X[CAL:], W=W, names=devs)
    sc, _ = E.score_models(h)
    T = len(X) - CAL; a0 = att - CAL
    pos = np.zeros((T, n), bool)
    for ip in ('192.168.2.107', '192.168.2.110'):
        pos[a0:, devs.index(ip)] = True
    res = dict(info=dict(devices=n, windows=len(wins), calibration=CAL, benign_test=a0, attack_windows=T - a0,
                         attack_start_window=att, edges=int((W > 0).sum() // 2), packets_note='featx counts IPv4 frames from local senders'))
    for m, S in sc.items():
        H = S.max(1); th = H[:a0].max() + 1e-9
        al = np.nonzero(H[a0:] > th)[0]
        first = int(al[0]) if len(al) else None
        top = devs[int(S[a0 + first].argmax())] if first is not None else None
        res[m] = dict(home_auc=E.auc(H[a0:], H[:a0]), device_auc=E.auc(S[pos], S[:a0].ravel()),
                      detected=first is not None, delay_min=first, top_device=top,
                      top_is_attack=top in ('192.168.2.107', '192.168.2.110'),
                      alarm_share=float(np.mean(H[a0:] > th)),
                      top_share=float(np.mean([devs[int(S[t].argmax())] in ('192.168.2.107', '192.168.2.110')
                                               for t in range(a0, T) if H[t] > th])) if len(al) else 0.0)
        print(f"{m:18s} homeAUC {res[m]['home_auc']:.3f} devAUC {res[m]['device_auc']:.3f} delay {first} top {top} "
              f"alarm share {res[m]['alarm_share']:.2f} top-is-attack share {res[m]['top_share']:.2f}")
    json.dump(res, open(os.path.join(E.HERE, 'results', 'res_kitsune_mirai.json'), 'w'), indent=1)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
