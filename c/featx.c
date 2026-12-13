/* Per-device traffic features from packets, as a hub or an end device computes them (plain C, no libraries
 * beyond libc and libm; fixed-size tables, no heap, so it also ports to a microcontroller firmware task).
 *
 * For every device and window it keeps: packet count, bytes sent, distinct destinations (fan-out),
 * a destination-port histogram (entropy), connection attempts and failures, and inter-arrival
 * statistics (periodicity = 1 / (1 + coefficient of variation)). At the end of a window it emits
 * the six features of the paper: packet rate, bytes out, fan-out, port entropy, failure rate, periodicity.
 *
 * Usage: ./featx                      benchmark on a synthetic packet stream (prints JSON, writes featx_<arch>.json)
 *        ./featx --pcap FILE [WIN_S]  features from a pcap or pcapng file (Ethernet/IPv4; "-" = stdin), devices = local senders
 *                                     (FEATX_KEY=mac: devices = source MAC addresses, e.g. for the UNSW IoT traces;
 *                                     failed attempts = TCP resets and ICMP unreachables sent to the device, FEATX_FAILS=0: off)
 *        ./featx --dump               packets and features of a short synthetic stream (for the reference check) */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifndef FEATX_NO_MAIN    /* mcu/featx_mcu.c includes this file for the core functions only */
#include <time.h>
#include <sys/utsname.h>
#endif

#define MAXDEV 40
#ifndef TBL
#define TBL 256          /* open-addressing slots per device for destinations and for ports (power of 2) */
#endif
#define BUF 1024         /* pre-generated packets, replayed with shifted time stamps */

typedef struct { uint32_t t_ms; uint32_t dst; uint16_t dport, len; uint8_t dev, flags; } Pkt;   /* flags: 1 = conn attempt, 2 = failed */
typedef struct {
    uint32_t n, bytes, attempts, fails, ndst, nport, last_t;
    double ia_mean, ia_m2; uint32_t ia_n;
    uint32_t dst[TBL]; uint16_t port[TBL]; uint32_t pcnt[TBL];
} Dev;

static Dev devs[MAXDEV];

static void dev_reset(Dev *d) { memset(d, 0, sizeof *d); }

static void add_dst(Dev *d, uint32_t ip) {
    uint32_t h = (ip * 2654435761u) & (TBL - 1);
    for (int k = 0; k < TBL; k++, h = (h + 1) & (TBL - 1)) {
        if (d->dst[h] == ip) return;
        if (d->dst[h] == 0) { if (d->ndst < TBL * 3 / 4) { d->dst[h] = ip; d->ndst++; } else d->ndst++; return; }
    }
}
static void add_port(Dev *d, uint16_t p) {
    uint32_t key = (uint32_t)p + 1, h = (key * 2654435761u) & (TBL - 1);
    for (int k = 0; k < TBL; k++, h = (h + 1) & (TBL - 1)) {
        if (d->port[h] == key) { d->pcnt[h]++; return; }
        if (d->port[h] == 0) { if (d->nport < TBL * 3 / 4) { d->port[h] = (uint16_t)key; d->pcnt[h] = 1; d->nport++; } return; }
    }
}

static void packet(const Pkt *p) {
    Dev *d = &devs[p->dev];
    if (d->n) {
        double ia = (double)(p->t_ms - d->last_t), delta = ia - d->ia_mean;
        d->ia_n++; d->ia_mean += delta / d->ia_n; d->ia_m2 += delta * (ia - d->ia_mean);
    }
    d->last_t = p->t_ms; d->n++; d->bytes += p->len;
    add_dst(d, p->dst); add_port(d, p->dport);
    if (p->flags & 1) d->attempts++;
    if (p->flags & 2) d->fails++;
}

/* six features of device v for a window of win_s seconds, then reset its state */
static void close_window(int v, double win_s, float *f) {
    Dev *d = &devs[v]; double ent = 0;
    for (int h = 0; h < TBL; h++)
        if (d->port[h]) { double q = (double)d->pcnt[h] / d->n; ent -= q * log(q); }
    double cv = d->ia_n > 1 && d->ia_mean > 0 ? sqrt(d->ia_m2 / (d->ia_n - 1)) / d->ia_mean : 1.0;
    f[0] = (float)(d->n / win_s); f[1] = (float)d->bytes; f[2] = (float)d->ndst; f[3] = (float)ent;
    f[4] = d->attempts ? (float)(d->fails < d->attempts ? d->fails : d->attempts) / d->attempts : 0.f; f[5] = (float)(1.0 / (1.0 + cv));
    dev_reset(d);
}

/* ---- synthetic home traffic: per device a few cloud endpoints, a periodic beacon, bursts, rare scans and failures */
static uint64_t rs = 88172645463325252ull;
static uint32_t rnd(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return (uint32_t)rs; }
static double t_now; static int n_dev; static double rate;
static void gen(Pkt *p) {
    t_now += -log((rnd() + 1.0) / 4294967297.0) / rate;          /* Poisson arrivals at `rate` packets/s per home */
    uint32_t r = rnd(); int v = r % n_dev; p->dev = (uint8_t)v; p->t_ms = (uint32_t)(t_now * 1000);
    uint32_t c = rnd() % 100;
    if (c < 3) { p->dst = 0x0A000000u | (rnd() & 0xFFFF); p->dport = (uint16_t)(rnd() % 1024); p->flags = 1 | ((rnd() & 3) ? 2 : 0); }   /* scan-like */
    else { p->dst = 0x34000000u + 16 * v + (rnd() % 6); p->dport = (uint16_t)((c < 60) ? 443 : (c < 85) ? 8883 : 123 + (c & 7)); p->flags = (c < 10); }
    p->len = (uint16_t)(60 + rnd() % 1400);
}

#ifndef FEATX_NO_MAIN
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }

/* ---- packet capture reader: classic pcap or pcapng (Ethernet). next_frame() returns the captured length, 0 at the end */
static uint8_t frame[262144];
typedef struct { FILE *f; int ng, swap, nsec; double res[16]; int nif; } Cap;
static uint32_t rd32(const uint8_t *p, int swap) { uint32_t x; memcpy(&x, p, 4); return swap ? __builtin_bswap32(x) : x; }
static int cap_open(Cap *c, const char *fn) {
    memset(c, 0, sizeof *c); c->f = strcmp(fn, "-") ? fopen(fn, "rb") : stdin;
    if (!c->f) { fprintf(stderr, "cannot open %s\n", fn); return 1; }
    uint32_t gh[6]; if (fread(gh, 4, 6, c->f) != 6) return 1;
    if (gh[0] == 0x0A0D0D0Au) {                           /* pcapng: section header block, skip the rest of it */
        c->ng = 1; c->swap = gh[2] == 0x4D3C2B1Au; uint32_t len = rd32((uint8_t *)&gh[1], c->swap);
        if (len < 24 || len > sizeof frame || fread(frame, 1, len - 24, c->f) != len - 24) return 1;
        return 0;
    }
    c->swap = gh[0] == 0xd4c3b2a1u || gh[0] == 0x4d3cb2a1u; c->nsec = gh[0] == 0xa1b23c4du || gh[0] == 0x4d3cb2a1u;
    return 0;
}
static uint32_t next_frame(Cap *c, double *ts) {
    if (!c->ng) {
        uint32_t ph[4]; if (fread(ph, 4, 4, c->f) != 4) return 0;
        uint32_t cap = rd32((uint8_t *)&ph[2], c->swap); if (cap == 0 || cap > sizeof frame || fread(frame, 1, cap, c->f) != cap) return 0;
        *ts = rd32((uint8_t *)&ph[0], c->swap) + rd32((uint8_t *)&ph[1], c->swap) * (c->nsec ? 1e-9 : 1e-6);
        return cap;
    }
    for (;;) {                                            /* pcapng blocks: IDB (1) sets the time resolution, EPB (6) is a packet */
        uint32_t h[2]; if (fread(h, 4, 2, c->f) != 2) return 0;
        uint32_t type = rd32((uint8_t *)&h[0], c->swap), len = rd32((uint8_t *)&h[1], c->swap);
        if (len < 12 || len - 8 > sizeof frame || fread(frame, 1, len - 8, c->f) != len - 8) return 0;
        uint8_t *b = frame; uint32_t blen = len - 12;
        if (type == 1 && c->nif < 16) {
            double r = 1e-6; uint32_t o = 8;
            while (o + 4 <= blen) {
                uint16_t code, olen; memcpy(&code, b + o, 2); memcpy(&olen, b + o + 2, 2);
                if (c->swap) { code = __builtin_bswap16(code); olen = __builtin_bswap16(olen); }
                if (code == 0) break;
                if (code == 9 && olen >= 1) { uint8_t v = b[o + 4]; r = v & 0x80 ? pow(2, -(v & 0x7f)) : pow(10, -(v & 0x7f)); }
                o += 4 + ((olen + 3u) & ~3u);
            }
            c->res[c->nif++] = r;
        } else if (type == 6 && blen >= 20) {
            uint32_t ifc = rd32(b, c->swap), cap = rd32(b + 12, c->swap);
            if (cap > blen - 20) cap = blen - 20;
            uint64_t t = (uint64_t)rd32(b + 4, c->swap) << 32 | rd32(b + 8, c->swap);
            *ts = (double)t * (ifc < (uint32_t)c->nif ? c->res[ifc] : 1e-6);
            memmove(frame, b + 20, cap);
            if (cap) return cap;
        } else if (type == 0x0A0D0D0Au) return 0;        /* a second section: not supported, stop */
    }
}

/* ---- features from a capture (Ethernet, IPv4): devices are the local (RFC 1918) source addresses, in order of appearance,
 *      or with FEATX_KEY=mac the unicast source MAC addresses (one device per MAC, whatever its IP address).
 *      FEATX_PRINT=1 prints one line per device and window, "window device f1..f6", then a line "D device mac"
 *      per device and "T0 start" (the start time of window 0, Unix seconds). FEATX_ALIGN=1 starts window 0 at a
 *      multiple of the window length in Unix time, so windows of different files line up. FILE "-" reads stdin. */
static int pcap_run(const char *fn, double win_s) {
    Cap c; if (cap_open(&c, fn)) return 1;
    const char *key = getenv("FEATX_KEY"); int bymac = key && !strcmp(key, "mac");
    int print = getenv("FEATX_PRINT") != NULL, align = getenv("FEATX_ALIGN") != NULL;
    const char *fe = getenv("FEATX_FAILS"); int fails_on = !(fe && !strcmp(fe, "0"));
    uint64_t ids[MAXDEV]; int nd = 0; double t0 = -1, wend = 0, ts = 0; long npk = 0, nwin = 0;
    float feat[6]; double tp = 0, tw = 0; uint32_t cap;
    while ((cap = next_frame(&c, &ts))) {
        const uint8_t *buf = frame;
        if (cap < 34 || buf[12] != 0x08 || buf[13] != 0x00) continue;
        const uint8_t *ip = buf + 14; int ihl = (ip[0] & 15) * 4, proto = ip[9];
        uint32_t src = (uint32_t)ip[12] << 24 | ip[13] << 16 | ip[14] << 8 | ip[15], dst = (uint32_t)ip[16] << 24 | ip[17] << 16 | ip[18] << 8 | ip[19];
        uint64_t id = src;
        if (bymac) {
            if (buf[6] & 1) continue;                     /* group (multicast/broadcast) source: not a device */
            id = 0; for (int i = 6; i < 12; i++) id = id << 8 | buf[i];
        } else {
            int local = (src >> 24) == 10 || (src >> 20) == 0xAC1 || (src >> 16) == 0xC0A8;
            if (!local) continue;
        }
        /* a failed connection attempt of a device: a TCP reset or an ICMP unreachable addressed to it (FEATX_FAILS=0 turns
         * this off, as in the UNSW run, which predates it) */
        if (fails_on) {
            const uint8_t *q = ip + ihl;
            int rst = proto == 6 && cap >= 14 + ihl + 14 && (q[13] & 0x04), unr = proto == 1 && cap >= 14 + ihl + 1 && q[0] == 3;
            if (rst || unr) {
                uint64_t did = dst; if (bymac) { did = 0; for (int i = 0; i < 6; i++) did = did << 8 | buf[i]; }
                for (int i = 0; i < nd; i++) if (ids[i] == did) { devs[i].fails++; break; }
            }
        }
        int v = -1; for (int i = 0; i < nd; i++) if (ids[i] == id) v = i;
        if (v < 0) { if (nd == MAXDEV) continue; ids[nd] = id; v = nd++; }
        if (t0 < 0) { t0 = align ? floor(ts / win_s) * win_s : ts; wend = t0 + win_s; }
        if (ts < t0) continue;                            /* out-of-order frame from before window 0 */
        while (ts >= wend) {                              /* close every device's window */
            double a = now();
            for (int i = 0; i < nd; i++) { close_window(i, win_s, feat); if (print) printf("%ld %d %g %g %g %g %g %g\n", nwin, i, feat[0], feat[1], feat[2], feat[3], feat[4], feat[5]); }
            tw += now() - a; wend += win_s; nwin++;
        }
        Pkt p = {0}; p.dev = (uint8_t)v; p.t_ms = (uint32_t)((ts - t0) * 1000); p.dst = dst; p.len = (uint16_t)(cap > 65535 ? 65535 : cap);
        const uint8_t *l4 = ip + ihl;
        if ((proto == 6 || proto == 17) && cap >= 14 + ihl + 4) p.dport = (uint16_t)(l4[2] << 8 | l4[3]);
        if (proto == 6 && cap >= 14 + ihl + 14) { uint8_t fl = l4[13]; p.flags = ((fl & 0x02) && !(fl & 0x10)) ? 1 : 0; }
        double a = now(); packet(&p); tp += now() - a; npk++;
    }
    if (c.f != stdin) fclose(c.f);
    if (print) {
        for (int i = 0; i < nd; i++) printf("D %d %012llx\n", i, (unsigned long long)ids[i]);
        printf("T0 %.0f\n", t0);
    }
    printf("{\"pcap_packets\": %ld, \"devices\": %d, \"windows\": %ld, \"ns_per_packet\": %.1f, \"ms_per_window_close\": %.4f}\n",
           npk, nd, nwin, npk ? 1e9 * tp / npk : 0, nwin ? 1e3 * tw / nwin : 0);
    return 0;
}

int main(int argc, char **argv) {
    struct utsname u; uname(&u);
    if (argc > 1 && !strcmp(argv[1], "--pcap") && argc > 2) return pcap_run(argv[2], argc > 3 ? atof(argv[3]) : 1800);
    float f[6];
    if (argc > 1 && !strcmp(argv[1], "--dump")) {     /* 4 devices, 2 windows of 10 s at 50 packets/s */
        n_dev = 4; rate = 50; t_now = 0; for (int v = 0; v < n_dev; v++) dev_reset(&devs[v]);
        for (int w = 0; w < 2; w++) {
            Pkt p; double wend = 10.0 * (w + 1);
            for (;;) {
                uint64_t s = rs; double t = t_now; gen(&p);
                if (t_now >= wend) { rs = s; t_now = t; break; }
                printf("P %u %u %u %u %u %u\n", p.t_ms, p.dev, p.dst, p.dport, p.len, p.flags); packet(&p);
            }
            for (int v = 0; v < n_dev; v++) { close_window(v, 10.0, f); printf("F %d %d %.6g %.6g %.6g %.6g %.6g %.6g\n", w, v, f[0], f[1], f[2], f[3], f[4], f[5]); }
        }
        return 0;
    }
    char fn[300]; snprintf(fn, sizeof fn, "featx_%s.json", u.machine);
    FILE *js = fopen(fn, "w"); FILE *o[2] = {stdout, js};
    for (int q = 0; q < 2; q++) fprintf(o[q], "{\n \"machine\": \"%s\",\n \"state_bytes_per_device\": %d,\n \"cases\": [\n", u.machine, (int)sizeof(Dev));
    int ns[3] = {1, 12, 40}; double rates[3] = {10, 100, 1000}; int first = 1;
    for (int a = 0; a < 3; a++)
        for (int b = 0; b < 3; b++) {
            n_dev = ns[a]; rate = rates[b] * (ns[a] == 1 ? 0.1 : 1); t_now = 0;   /* end device: a tenth of the home rate */
            for (int v = 0; v < n_dev; v++) dev_reset(&devs[v]);
            static Pkt buf[BUF]; for (int i = 0; i < BUF; i++) gen(&buf[i]);
            uint32_t span = buf[BUF - 1].t_ms + 1; long N = 200000; Pkt p;
            double t0 = now();
            for (long i = 0; i < N; i++) { p = buf[i % BUF]; p.t_ms += (uint32_t)(i / BUF) * span; packet(&p); }
            double tt = now() - t0;
            t0 = now();
            for (long i = 0; i < N; i++) { p = buf[i % BUF]; p.t_ms += (uint32_t)(i / BUF) * span; if (p.len == 0xFFFF) packet(&p); }
            double tg = now() - t0;                                                              /* replay loop alone */
            double win_s = N / rate;                                                             /* one window over the stream */
            t0 = now(); for (int v = 0; v < n_dev; v++) close_window(v, win_s, f); double tc = now() - t0;
            double ns_pkt = 1e9 * (tt - tg) / N;
            for (int q = 0; q < 2; q++)
                fprintf(o[q], "%s  {\"devices\": %d, \"packets_per_s\": %g, \"ns_per_packet\": %.1f, \"window_close_ms\": %.4f, \"cpu_share\": %.6f}",
                        first ? "" : ",\n", n_dev, rate, ns_pkt, 1e3 * tc, ns_pkt * 1e-9 * rate);
            first = 0;
        }
    for (int q = 0; q < 2; q++) fprintf(o[q], "\n ]\n}\n");
    fclose(js); fprintf(stderr, "wrote %s\n", fn);
    return 0;
}
#endif
