"""Benign behaviour of one emulated device; runs inside the device's network namespace.

Usage: python3 agent.py CONFIG.json DEVICE_NAME

Every device: a heartbeat to its vendor cloud (TCP, period by type), DNS/NTP lookups, an HTTP status
server if it has one, MQTT telemetry to the hub if it has one, and occupancy-driven activity
(camera clips, TV/speaker streams, phone app use). Occupancy is a per-room Markov chain on a 60-s
clock, computed from the run seed, so every device in a room sees the same occupancy without
talking to each other: this is the shared benign cause that the device graph encodes. Rare benign
events: firmware downloads (any device) and the hub's device-discovery sweep (a benign scan).
Only addresses inside this run's private test networks are ever contacted."""
import json, os, random, socket, sys, threading, time, zlib
import http.server, socketserver

cfg = json.load(open(sys.argv[1])); me = sys.argv[2]
dev = next(d for d in cfg['devices'] if d['name'] == me)
T0, STEP = cfg['t_start'], 60.0
CLOUD = cfg['cloud_ips']; LAN = [d['ip'] for d in cfg['devices']]
rng = random.Random(zlib.crc32(f"{cfg['seed']}/{me}".encode()))


def occupancy_table(seed, rooms, steps=1000):
    """per room: list of 0/1 per 60-s step (same for every device: seeded by run and room only)"""
    out = {}
    for r in rooms:
        g = random.Random(seed * 1000 + r); s, x = [], int(g.random() < 0.4)
        for _ in range(steps):
            s.append(x)
            x = (g.random() > 1 / 18) if x else (g.random() < 1 / 30)
        out[r] = s
    return out


OCC = occupancy_table(cfg['seed'], sorted(set(d['room'] for d in cfg['devices'])))


def occ(room=None):
    k = int((time.time() - T0) // STEP)
    if room is None:
        room = dev['room']
    if dev['type'] == 'phone':       # the phone is wherever someone is
        return int(any(OCC[r][k % 1000] for r in OCC))
    return OCC[room][k % 1000]


def ok(ip):
    return ip in LAN or ip in CLOUD or ip.startswith(cfg['lan_prefix'])


def tcp(ip, port, send=b'', recv=4096, timeout=3.0):
    assert ok(ip), ip
    try:
        s = socket.create_connection((ip, port), timeout=timeout)
        if send:
            s.sendall(send)
        got = b''
        if recv:
            try:
                while len(got) < recv:
                    b = s.recv(65536)
                    if not b:
                        break
                    got += b
            except socket.timeout:
                pass
        s.close(); return got
    except OSError:
        return None


def http_req(ip, path, body=b'', method='GET', recv=1 << 30):
    req = (f'{method} {path} HTTP/1.1\r\nHost: {ip}\r\nContent-Length: {len(body)}\r\nConnection: close\r\n\r\n').encode() + body
    return tcp(ip, 80, req, recv=recv, timeout=15)


def udp(ip, port, data, wait=True):
    assert ok(ip), ip
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); s.settimeout(1.0)
    try:
        s.sendto(data, (ip, port))
        if wait:
            s.recvfrom(2048)
    except OSError:
        pass
    s.close()


def every(period, fn, jitter=0.1, first=None):
    def loop():
        time.sleep(rng.uniform(0, period) if first is None else first)
        while True:
            try:
                fn()
            except Exception:
                pass
            time.sleep(period * rng.uniform(1 - jitter, 1 + jitter))
    threading.Thread(target=loop, daemon=True).start()


def poisson(rate_per_min, fn, gate=lambda: True):
    def loop():
        while True:
            time.sleep(rng.expovariate(rate_per_min / 60.0))
            if gate():
                try:
                    fn()
                except Exception:
                    pass
    threading.Thread(target=loop, daemon=True).start()


vend = CLOUD[dev['vendor'] % len(CLOUD)]
t = dev['type']

# ---- services
if 'http' in dev['services']:
    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            b = json.dumps(dict(dev=me, t=time.time(), on=rng.random() < 0.5)).encode() + b' ' * rng.randint(50, 600)
            self.send_response(200); self.send_header('Content-Length', str(len(b))); self.end_headers(); self.wfile.write(b)

        def log_message(self, *a):
            pass

    class S(socketserver.ThreadingMixIn, http.server.HTTPServer):
        daemon_threads = True; allow_reuse_address = True
    threading.Thread(target=S(('0.0.0.0', 80), H).serve_forever, daemon=True).start()

for port in dev.get('tcp_ports', []):      # extra listening services (RTSP, printer): accept and close
    def serve(port=port):
        ls = socket.socket(); ls.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1); ls.bind(('0.0.0.0', port)); ls.listen(16)
        while True:
            c, _ = ls.accept(); c.settimeout(2)
            try:
                c.recv(1024); c.sendall(b'RTSP/1.0 200 OK\r\n\r\n' if port == 554 else b'\x00')
            except OSError:
                pass
            c.close()
    threading.Thread(target=serve, daemon=True).start()

# ---- periodic cloud heartbeat, DNS and NTP
HB = dict(camera=20, doorbell=30, tv=60, speaker=45, plug=60, thermostat=90, lock=120, sensor=180, printer=300,
          phone=120, hub=30)[t]
every(HB, lambda: tcp(vend, 443, os.urandom(rng.randint(80, 300)), recv=1024), jitter=0.05)
every(300, lambda: udp(CLOUD[0], 53, os.urandom(40)), jitter=0.5)
every(900, lambda: udp(CLOUD[1], 123, os.urandom(48)), jitter=0.3)

# ---- MQTT telemetry to the hub's broker
if dev.get('mqtt'):
    import paho.mqtt.client as mqtt
    per = dict(sensor=30, thermostat=20, plug=15, lock=60, doorbell=60, camera=60, hub=60, phone=60, tv=60,
               speaker=60, printer=120)[t]

    def mq():
        while True:
            try:
                c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=me)
                c.connect(cfg['hub_ip'], 1883, keepalive=60); c.loop_start()
                if t in ('phone', 'hub'):
                    c.subscribe('home/#')
                while True:
                    k = 3 if occ() else 1                       # more readings while the room is in use
                    c.publish(f'home/{me}/state', json.dumps(dict(v=rng.random(), o=occ())) + ' ' * rng.randint(0, 80))
                    time.sleep(per / k * rng.uniform(0.8, 1.2))
            except Exception:
                time.sleep(10)
    threading.Thread(target=mq, daemon=True).start()

# ---- occupancy-driven activity
if t in ('camera', 'doorbell'):      # motion clips uploaded to the vendor cloud
    poisson(1.5 if t == 'camera' else 0.6,
            lambda: http_req(vend, '/upload', os.urandom(rng.randint(20000, 150000)), 'POST', recv=200), gate=lambda: occ())
    poisson(0.05, lambda: http_req(vend, '/upload', os.urandom(rng.randint(5000, 20000)), 'POST', recv=200))
if t in ('tv', 'speaker'):           # streaming while someone is in the room
    poisson(0.8 if t == 'tv' else 0.5, lambda: http_req(vend, f'/bytes/{rng.randint(300000, 1500000)}', recv=1 << 30),
            gate=lambda: occ())
if t == 'phone':                     # app use: hub UI, cloud, device pages, and SSDP-style discovery
    poisson(1.0, lambda: http_req(cfg['hub_ip'], '/status'), gate=lambda: occ())
    poisson(0.6, lambda: http_req(CLOUD[rng.randrange(len(CLOUD))], f'/bytes/{rng.randint(20000, 200000)}'), gate=lambda: occ())
    poisson(0.3, lambda: http_req(rng.choice(cfg['http_devices']), '/'), gate=lambda: occ())
    poisson(0.1, lambda: [udp(ip, 1900, b'M-SEARCH * HTTP/1.1\r\n\r\n', wait=False) for ip in LAN if ip != dev['ip']],
            gate=lambda: occ())
if t == 'plug':                      # switching events follow occupancy
    poisson(0.5, lambda: tcp(vend, 443, os.urandom(200), recv=512), gate=lambda: occ())
if t == 'hub':                       # polls every device with a web interface; rare full discovery sweep
    every(45, lambda: [http_req(ip, '/') for ip in cfg['http_devices'] if ip != dev['ip']], jitter=0.2)

    def sweep():
        for ip in LAN:
            if ip != dev['ip']:
                for p in (80, 1883, 8080, 554):
                    tcp(ip, p, recv=0, timeout=0.5)
    poisson(1 / 120, sweep)

# ---- rare firmware download from the vendor cloud
poisson(1 / 400, lambda: http_req(vend, f'/bytes/{rng.randint(1000000, 3000000)}'))

while True:
    time.sleep(3600)
