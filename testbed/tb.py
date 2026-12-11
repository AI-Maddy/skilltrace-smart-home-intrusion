#!/usr/bin/env python3
"""Emulated smart home in Linux network namespaces, isolated from every other network.

One run K builds:
  - a LAN bridge (no address, no uplink) with 15 device namespaces at 10.(80+K).0.x: the hub/gateway, three
    cameras, a doorbell, a TV, a speaker, two smart plugs, a thermostat, a lock, two sensors, a printer and a
    phone; real services (busybox telnetd with per-device logins, OpenSSH, Mosquitto MQTT, HTTP), and a benign
    traffic agent per device (agent.py);
  - a WAN bridge at 198.18.(2K).x (an IANA benchmarking range, never routed): emulated vendor clouds
    (cloud.py) and the attacker (c2.py), reachable from the LAN only through the gateway's NAT, which also
    forwards WAN port 2323 to the front camera's telnet (an exposed camera, the entry point).
The root namespace has no address on either bridge and no route to them, and no namespace has a route to
anything outside its run, so no packet can leave the testbed. Every packet on the LAN bridge is captured.

Usage: tb.py up K SEED | tb.py down K | tb.py check K"""
import json, os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
# name, type, room, vendor, services, telnet credentials (None: no telnet), mqtt
DEVICES = [
    ('hub', 'hub', 0, 0, ['http', 'ssh', 'mqtt_broker'], None, True),
    ('cam_front', 'camera', 1, 1, ['http', 'telnet'], ('root', 'xc3511'), False),
    ('doorbell', 'doorbell', 1, 1, ['telnet'], ('root', 'vizxv'), True),
    ('cam_living', 'camera', 0, 1, ['http', 'telnet'], ('admin', 'admin'), False),
    ('tv', 'tv', 0, 2, ['http', 'ssh'], None, False),
    ('speaker', 'speaker', 0, 2, ['http'], None, False),
    ('plug_living', 'plug', 0, 3, ['http', 'telnet'], ('admin', '1234'), True),
    ('thermostat', 'thermostat', 2, 0, [], None, True),
    ('lock', 'lock', 2, 0, ['ssh'], None, True),
    ('plug_kitchen', 'plug', 3, 3, ['telnet'], ('user', 'user'), True),
    ('sensor_kitchen', 'sensor', 3, 0, [], None, True),
    ('cam_garage', 'camera', 4, 4, ['http', 'telnet'], ('root', 'Qz7!vR2#pL9w'), False),
    ('sensor_bed', 'sensor', 5, 0, [], None, True),
    ('printer', 'printer', 5, 5, ['http'], None, False),
    ('phone', 'phone', 0, 2, [], None, True),
]
SSH_USERS = {'hub': ('hubadmin', 'Hn4$wq8!Zt1x'), 'tv': ('admin', 'admin'), 'lock': ('lockadm', 'Lk9#e2Rr!m5u')}
TCP_PORTS = {'camera': [554], 'printer': [9100]}


def sh(cmd, check=True):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if check and r.returncode:
        raise RuntimeError(f'{cmd}\n{r.stderr}')
    return r.stdout


def names(K):
    return dict(lan=f'stl{K}', wan=f'stw{K}', ns=lambda d: f'st{K}_{d}', pfx=f'10.{80 + K}.0.', wan_pfx=f'198.18.{2 * K}.',
                run=os.path.join(os.environ.get('TB_RUNS', '/tmp/tbruns'), f'run{K}'))


def config(K, seed):
    N = names(K)
    devs = []
    for i, (n, t, room, ven, svc, tel, mq) in enumerate(DEVICES):
        devs.append(dict(name=n, type=t, room=room, vendor=ven, services=svc, telnet=tel, mqtt=mq,
                         ip=N['pfx'] + ('1' if n == 'hub' else str(10 + i)), tcp_ports=TCP_PORTS.get(t, [])))
    return dict(K=K, seed=seed, t_start=time.time(), devices=devs, lan_prefix=N['pfx'], hub_ip=N['pfx'] + '1',
                cloud_ips=[N['wan_pfx'] + str(10 + j) for j in range(6)], sink=N['wan_pfx'] + '200',
                att_ip=N['wan_pfx'] + '66', gw_wan=N['wan_pfx'] + '1', entry='cam_front',
                http_devices=[d['ip'] for d in devs if 'http' in d['services']])


def veth(K, ns, ifname, bridge, tag):
    a, b = f'v{K}{tag}a', f'v{K}{tag}b'
    sh(f'ip link add {a} type veth peer name {b}')
    sh(f'ip link set {a} master {bridge} up')
    sh(f'ip link set {b} netns {ns}')
    sh(f'ip -n {ns} link set {b} name {ifname}')
    sh(f'ip -n {ns} link set {ifname} up')


def bg(ns, cmd, log):
    return subprocess.Popen(f'exec ip netns exec {ns} {cmd}', shell=True, stdout=open(log, 'a'), stderr=subprocess.STDOUT,
                            start_new_session=True)


def users():
    for u, p in SSH_USERS.values():
        sh(f'id {u} >/dev/null 2>&1 || useradd -m -s /bin/sh {u}', check=False)
        sh(f"echo '{u}:{p}' | chpasswd")


def up(K, seed):
    N = names(K); os.makedirs(N['run'], exist_ok=True); run = N['run']
    cfg = config(K, seed); json.dump(cfg, open(f'{run}/config.json', 'w'), indent=1)
    users(); os.makedirs('/run/sshd', exist_ok=True)
    for br in (N['lan'], N['wan']):
        sh(f'ip link add {br} type bridge'); sh(f'ip link set {br} up')
    sh(f'ip link set {N["lan"]} promisc on')
    # WAN side: clouds, attacker
    for tag, extra in (('cloud', [cfg['sink']] + cfg['cloud_ips']), ('att', [cfg['att_ip']])):
        ns = N['ns'](tag); sh(f'ip netns add {ns}'); sh(f'ip -n {ns} link set lo up')
        veth(K, ns, 'eth0', N['wan'], tag[:2])
        for ip in extra:
            sh(f'ip -n {ns} addr add {ip}/24 dev eth0')
    # devices
    for i, d in enumerate(cfg['devices']):
        ns = N['ns'](d['name']); sh(f'ip netns add {ns}'); sh(f'ip -n {ns} link set lo up')
        veth(K, ns, 'eth0', N['lan'], f'd{i}')
        sh(f'ip -n {ns} addr add {d["ip"]}/24 dev eth0')
        if d['name'] == 'hub':           # the hub is also the home gateway: WAN port, routing, NAT, port forward
            veth(K, ns, 'wan0', N['wan'], 'gw')
            sh(f'ip -n {ns} addr add {cfg["gw_wan"]}/24 dev wan0')
            sh(f'ip netns exec {ns} sysctl -qw net.ipv4.ip_forward=1')
            ent = next(x for x in cfg['devices'] if x['name'] == cfg['entry'])['ip']
            sh(f'ip netns exec {ns} iptables -t nat -A POSTROUTING -o wan0 -j MASQUERADE')
            sh(f'ip netns exec {ns} iptables -t nat -A PREROUTING -i wan0 -p tcp --dport 2323 -j DNAT --to-destination {ent}:23')
        else:
            sh(f'ip -n {ns} route add default via {cfg["hub_ip"]}')
    # capture every frame on the LAN bridge
    procs = [subprocess.Popen(['tcpdump', '-i', N['lan'], '-U', '-w', f'{run}/lan.pcap'], stderr=open(f'{run}/tcpdump.log', 'w'),
                              start_new_session=True)]
    time.sleep(1)
    procs.append(bg(N['ns']('cloud'), f'python3 {HERE}/cloud.py', f'{run}/cloud.log'))
    procs.append(bg(N['ns']('att'), f'python3 {HERE}/c2.py {run}', f'{run}/c2.out'))
    for d in cfg['devices']:
        ns = N['ns'](d['name'])
        if d['telnet']:
            u, p = d['telnet']; lg = f'{run}/login_{d["name"]}.sh'
            open(lg, 'w').write(LOGIN.replace('@U@', u).replace('@P@', p).replace('@H@', d['name']))
            os.chmod(lg, 0o755)
            procs.append(bg(ns, f'busybox telnetd -F -p 23 -l {lg}', f'{run}/telnetd.log'))
        if 'ssh' in d['services']:
            u = SSH_USERS[d['name']][0]
            open(f'{run}/sshd_{d["name"]}.conf', 'w').write(
                f'Port 22\nListenAddress 0.0.0.0\nPidFile {run}/sshd_{d["name"]}.pid\nPasswordAuthentication yes\n'
                f'KbdInteractiveAuthentication no\nUsePAM no\nAllowUsers {u}\nPermitRootLogin no\nMaxAuthTries 6\n'
                'MaxStartups 30:50:100\nSubsystem sftp internal-sftp\n')
            procs.append(bg(ns, f'/usr/sbin/sshd -D -e -f {run}/sshd_{d["name"]}.conf', f'{run}/sshd.log'))
        if 'mqtt_broker' in d['services']:
            open(f'{run}/mosquitto.conf', 'w').write('listener 1883 0.0.0.0\nallow_anonymous true\npersistence false\n')
            procs.append(bg(ns, f'mosquitto -c {run}/mosquitto.conf', f'{run}/mosquitto.log'))
    time.sleep(2)
    for d in cfg['devices']:
        procs.append(bg(N['ns'](d['name']), f'python3 {HERE}/agent.py {run}/config.json {d["name"]}', f'{run}/agent_{d["name"]}.log'))
    open(f'{run}/pids', 'w').write('\n'.join(str(p.pid) for p in procs))
    return cfg


LOGIN = r'''#!/bin/sh
# telnet login of the emulated device @H@ (busybox telnetd -l)
n=0
while [ $n -lt 1 ]; do
  printf '@H@ login: '
  read -r u || exit 0
  u=$(printf '%s' "$u" | tr -d '\r\000')
  printf 'Password: '
  stty -echo 2>/dev/null; read -r p || exit 0; stty echo 2>/dev/null
  p=$(printf '%s' "$p" | tr -d '\r\000')
  if [ "$u" = '@U@' ] && [ "$p" = '@P@' ]; then
    printf '\r\n\r\nBusyBox v1.36.1 built-in shell (ash)\r\n\r\n'
    cd /tmp; export PS1='@H@# '; exec /bin/sh -i
  fi
  printf '\r\nLogin incorrect\r\n'; sleep 1; n=$((n+1))
done
'''


def down(K):
    N = names(K)
    try:
        for p in open(f'{N["run"]}/pids').read().split():
            sh(f'kill -- -{p} 2>/dev/null; kill {p} 2>/dev/null', check=False)
    except FileNotFoundError:
        pass
    for ns in sh('ip netns list').split('\n'):
        ns = ns.split(' ')[0]
        if ns.startswith(f'st{K}_'):
            sh(f'ip netns pids {ns} | xargs -r kill 2>/dev/null', check=False)
            sh(f'ip netns del {ns}', check=False)
    for br in (N['lan'], N['wan']):
        sh(f'ip link del {br} 2>/dev/null', check=False)


def check(K):
    """isolation: the gateway, clouds and attacker have no route out of the run, and a device's packets to an
    outside address die at the gateway"""
    N = names(K); bad = []
    for ns in (N['ns']('att'), N['ns']('hub'), N['ns']('cloud')):
        out = sh(f'ip netns exec {ns} ip route get 1.1.1.1 2>&1', check=False)
        if 'unreachable' not in out:
            bad.append((ns, out.strip()))
    for ns in (N['ns']('att'), N['ns']('cam_front')):
        if sh(f'ip netns exec {ns} ping -c1 -W1 1.1.1.1 >/dev/null 2>&1; echo $?', check=False).strip() == '0':
            bad.append((ns, 'ping out works'))
    rt = sh('ip route')
    if N['pfx'] in rt or N['wan_pfx'] in rt:
        bad.append(('root', rt))
    # attack precondition: the camera's telnet that the gateway forwards answers with a login prompt
    # (a busybox build without the telnetd applet once made every entry stage fail silently)
    banner = sh(f"ip netns exec {N['ns']('att')} python3 -c \"import socket,time;s=socket.create_connection(('{N['wan_pfx']}1',2323),5);"
                f"s.settimeout(1);b=b''\nfor _ in range(10):\n try: b+=s.recv(512)\n except Exception: pass\n if b'login' in b: break\nprint(b)\"", check=False)
    if 'login' not in banner:
        bad.append(('entry telnet', banner.strip()[:80]))
    return bad


if __name__ == '__main__':
    a = sys.argv
    if a[1] == 'up':
        up(int(a[2]), int(a[3])); print('isolation problems:', check(int(a[2])))
    elif a[1] == 'down':
        down(int(a[2]))
    elif a[1] == 'check':
        print(check(int(a[2])))
