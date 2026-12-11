/* SkillTrace inference and cost benchmark in plain C (no Python, no libraries beyond libc and libm).
 * For offline embedded Linux boards, built as static binaries by build.sh.
 * Same computation as np_infer.py, one window at a time, float32.
 *
 * Usage: ./skilltrace_<arch> [DATA_DIR] [--loop SECONDS]
 * Reads DATA_DIR/{stnet,stmlp}.bin and home_{12,28,40}.bin (written by export_c_data.py),
 * prints JSON and writes edge_bench_c_<arch>.json and check_<arch>.txt (scores of the
 * 12-device home, compared with NumPy by export_c_data.py --check). */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <sys/resource.h>
#include <sys/utsname.h>

#define NSTAGE 6
#define NSKILL 5
#define MAXN 64

typedef struct { int r, c; float *w, *b; } Lin;
typedef struct { int in, h; float *wih, *whh, *bih, *bhh; } Gru;
typedef struct {
    int hid, fin, graph;
    Lin l1, s1, l2, s2, node, held, stage, skill, tti;
    Gru gru, node_gru;
    float *hn, *hg;            /* state: hn [n,hid], hg [hid] */
} Net;
typedef struct { int n, F, T; float *mu, *sd, *rmu, *rsd, *H, *A, *X; } Home;

static FILE *fopen_or_die(const char *dir, const char *name) {
    char p[1024]; snprintf(p, sizeof p, "%s/%s", dir, name);
    FILE *f = fopen(p, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", p); exit(1); }
    return f;
}
static float *rd(FILE *f, size_t k) {
    float *x = malloc(k * sizeof(float));
    if (fread(x, sizeof(float), k, f) != k) { fprintf(stderr, "short read\n"); exit(1); }
    return x;
}
static int rdi(FILE *f) { int v; if (fread(&v, 4, 1, f) != 1) exit(1); return v; }
static Lin rdlin(FILE *f, int r, int c) { Lin l = {r, c}; l.w = rd(f, (size_t)r * c); l.b = rd(f, r); return l; }
static Gru rdgru(FILE *f, int in, int h) {
    Gru g = {in, h}; g.wih = rd(f, 3 * h * in); g.whh = rd(f, 3 * h * h); g.bih = rd(f, 3 * h); g.bhh = rd(f, 3 * h); return g;
}

static Net load_net(const char *dir, const char *name) {
    FILE *f = fopen_or_die(dir, name); Net m;
    m.hid = rdi(f); m.fin = rdi(f); m.graph = rdi(f); int h = m.hid;
    m.l1 = rdlin(f, h, m.fin); m.s1 = rdlin(f, h, m.fin); m.l2 = rdlin(f, h, h); m.s2 = rdlin(f, h, h);
    m.gru = rdgru(f, 2 * h, h); m.node_gru = rdgru(f, h, h);
    m.node = rdlin(f, 1, 2 * h); m.held = rdlin(f, 1, 2 * h);
    m.stage = rdlin(f, NSTAGE, h); m.skill = rdlin(f, NSKILL, h); m.tti = rdlin(f, 1, h);
    fclose(f);
    m.hn = calloc(MAXN * h, sizeof(float)); m.hg = calloc(h, sizeof(float));
    return m;
}

static Home load_home(const char *dir, const char *name) {
    FILE *f = fopen_or_die(dir, name); Home h;
    h.n = rdi(f); h.F = rdi(f); h.T = rdi(f); int nf = h.n * h.F;
    h.mu = rd(f, nf); h.sd = rd(f, nf); h.rmu = rd(f, nf); h.rsd = rd(f, nf);
    h.H = rd(f, h.n * h.n); h.A = rd(f, h.n * h.n); h.X = rd(f, (size_t)h.T * nf);
    fclose(f); return h;
}

static float sigm(float x) { return 1.f / (1.f + expf(-x)); }

/* y[k][r] = W x[k] + b for k < rows */
static void lin(const Lin *l, const float *x, float *y, int rows) {
    for (int k = 0; k < rows; k++)
        for (int i = 0; i < l->r; i++) {
            const float *w = l->w + i * l->c, *xx = x + k * l->c; float s = l->b[i];
            for (int j = 0; j < l->c; j++) s += w[j] * xx[j];
            y[k * l->r + i] = s;
        }
}

/* one GRU step for `rows` independent sequences; h updated in place (torch gate order r, z, n) */
static void gru(const Gru *g, const float *x, float *h, int rows) {
    int H = g->h; float gi[3 * 256], gh[3 * 256];
    for (int k = 0; k < rows; k++) {
        const float *xk = x + k * g->in; float *hk = h + k * H;
        for (int i = 0; i < 3 * H; i++) {
            float a = g->bih[i], b = g->bhh[i];
            const float *wi = g->wih + i * g->in, *wh = g->whh + i * H;
            for (int j = 0; j < g->in; j++) a += wi[j] * xk[j];
            for (int j = 0; j < H; j++) b += wh[j] * hk[j];
            gi[i] = a; gh[i] = b;
        }
        for (int i = 0; i < H; i++) {
            float r = sigm(gi[i] + gh[i]), z = sigm(gi[H + i] + gh[H + i]);
            float c = tanhf(gi[2 * H + i] + r * gh[2 * H + i]);
            hk[i] = (1 - z) * c + z * hk[i];
        }
    }
}

static void propagate(const float *A, const float *x, float *y, int n, int d) {   /* y = A x */
    for (int i = 0; i < n; i++)
        for (int k = 0; k < d; k++) {
            float s = 0; for (int j = 0; j < n; j++) s += A[i * n + j] * x[j * d + k]; y[i * d + k] = s;
        }
}

/* features of one window: z = (x - mu)/sd; if use_r: in = [z, ((z - H z) - rmu)/rsd] */
static void features(const Home *hm, const float *x, float *in, int use_r, int dev) {
    int n = dev >= 0 ? 1 : hm->n, F = hm->F; float z[MAXN * 16];
    for (int v = 0; v < n; v++)
        for (int f = 0; f < F; f++) {
            int s = (dev >= 0 ? dev : v) * F + f;
            z[v * F + f] = (x[s] - hm->mu[s]) / hm->sd[s];
        }
    int fin = use_r ? 2 * F : F;
    for (int v = 0; v < n; v++) {
        for (int f = 0; f < F; f++) in[v * fin + f] = z[v * F + f];
        if (!use_r) continue;
        for (int f = 0; f < F; f++) {
            float s = 0; for (int j = 0; j < n; j++) s += hm->H[v * n + j] * z[j * F + f];
            int q = v * F + f; in[v * fin + F + f] = (z[q] - s - hm->rmu[q]) / hm->rsd[q];
        }
    }
}

typedef struct { float node[MAXN], held[MAXN], stage[NSTAGE], skill[NSKILL], tti; } Out;

static void step(Net *m, const float *A, const float *in, int n, int home, Out *o) {
    static float a[MAXN * 256], b[MAXN * 256], h[MAXN * 256], hh[MAXN * 512], g[512];
    int H = m->hid;
    lin(&m->l1, in, a, n); lin(&m->s1, in, b, n);
    if (m->graph) { propagate(A, a, h, n, H); memcpy(a, h, sizeof(float) * n * H); }
    for (int i = 0; i < n * H; i++) h[i] = fmaxf(a[i] + b[i], 0);
    lin(&m->l2, h, a, n); lin(&m->s2, h, b, n);
    if (m->graph) { propagate(A, a, hh, n, H); memcpy(a, hh, sizeof(float) * n * H); }
    for (int i = 0; i < n * H; i++) h[i] = fmaxf(a[i] + b[i], 0);
    gru(&m->node_gru, h, m->hn, n);
    for (int v = 0; v < n; v++) { memcpy(hh + v * 2 * H, h + v * H, H * 4); memcpy(hh + v * 2 * H + H, m->hn + v * H, H * 4); }
    lin(&m->node, hh, o->node, n); lin(&m->held, hh, o->held, n);
    for (int v = 0; v < n; v++) { o->node[v] = sigm(o->node[v]); o->held[v] = sigm(o->held[v]); }
    if (!home) return;
    for (int k = 0; k < H; k++) {
        float s = 0, mx = -1e30f;
        for (int v = 0; v < n; v++) { s += h[v * H + k]; mx = fmaxf(mx, h[v * H + k]); }
        g[k] = s / n; g[H + k] = mx;
    }
    gru(&m->gru, g, m->hg, 1);
    float ls[NSTAGE], mxs = -1e30f, sum = 0;
    lin(&m->stage, m->hg, ls, 1);
    for (int i = 0; i < NSTAGE; i++) mxs = fmaxf(mxs, ls[i]);
    for (int i = 0; i < NSTAGE; i++) { o->stage[i] = expf(ls[i] - mxs); sum += o->stage[i]; }
    for (int i = 0; i < NSTAGE; i++) o->stage[i] /= sum;
    lin(&m->skill, m->hg, o->skill, 1);
    for (int i = 0; i < NSKILL; i++) o->skill[i] = sigm(o->skill[i]);
    lin(&m->tti, m->hg, &o->tti, 1); o->tti = expm1f(o->tti);
}

static void reset(Net *m, int n) { memset(m->hn, 0, sizeof(float) * n * m->hid); memset(m->hg, 0, sizeof(float) * m->hid); }
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }

#define REP 5
static double median(double *x, int k) {
    for (int i = 0; i < k; i++) for (int j = i + 1; j < k; j++) if (x[j] < x[i]) { double t = x[i]; x[i] = x[j]; x[j] = t; }
    return x[k / 2];
}

int main(int argc, char **argv) {
    const char *dir = "data"; double loop = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--loop") && i + 1 < argc) loop = atof(argv[++i]); else dir = argv[i];
    }
    Net st = load_net(dir, "stnet.bin"), mlp = load_net(dir, "stmlp.bin");
    struct utsname u; uname(&u);   /* only the CPU architecture is recorded; no host or OS details */
    const char *host = u.machine;
    static float in[MAXN * 32]; Out o; double ts[REP];
    char fn[512]; snprintf(fn, sizeof fn, "edge_bench_c_%s.json", host);
    FILE *js = fopen(fn, "w");
    FILE *outs[2] = {stdout, js};
    for (int q = 0; q < 2; q++)
        fprintf(outs[q], "{\n \"machine\": \"%s\",\n \"impl\": \"C float32, %d-bit build\",\n",
                u.machine, (int)(8 * sizeof(void *)));

    /* end device: device 0 of the 12-device home, alone (n = 1), per-device model, no home part */
    Home h12 = load_home(dir, "home_12.bin"); float one = 1.f;
    double tz = 0, tm = 0;
    for (int r = 0; r < REP; r++) {
        double t0 = now();
        for (int t = 0; t < h12.T; t++) features(&h12, h12.X + (size_t)t * h12.n * h12.F, in, 0, 0);
        double t1 = now(); reset(&mlp, 1);
        for (int t = 0; t < h12.T; t++) {
            features(&h12, h12.X + (size_t)t * h12.n * h12.F, in, 0, 0); step(&mlp, &one, in, 1, 0, &o);
        }
        double t2 = now(); ts[r] = (t2 - t1 - (t1 - t0)) / h12.T; tz += (t1 - t0) / h12.T / REP;
    }
    tm = median(ts, REP);
    for (int q = 0; q < 2; q++)
        fprintf(outs[q], " \"end_device\": {\"zscore_ms\": %.5f, \"model_ms\": %.5f, \"total_ms\": %.5f},\n", 1e3 * tz, 1e3 * tm, 1e3 * (tz + tm));

    /* scores for the NumPy check: SkillTrace on the 12-device home, per-device model on device 0 */
    char cf[512]; snprintf(cf, sizeof cf, "check_%s.txt", host); FILE *ck = fopen(cf, "w");
    reset(&st, h12.n); reset(&mlp, 1);
    for (int t = 0; t < h12.T; t++) {
        const float *x = h12.X + (size_t)t * h12.n * h12.F;
        features(&h12, x, in, 1, -1); step(&st, h12.A, in, h12.n, 1, &o);
        for (int v = 0; v < h12.n; v++) fprintf(ck, "%.7g ", o.node[v]);
        for (int v = 0; v < h12.n; v++) fprintf(ck, "%.7g ", o.held[v]);
        for (int i = 0; i < NSTAGE; i++) fprintf(ck, "%.7g ", o.stage[i]);
        for (int i = 0; i < NSKILL; i++) fprintf(ck, "%.7g ", o.skill[i]);
        fprintf(ck, "%.7g ", o.tti);
        features(&h12, x, in, 0, 0); step(&mlp, &one, in, 1, 0, &o);
        fprintf(ck, "%.7g %.7g\n", o.node[0], o.held[0]);
    }
    fclose(ck);

    int ns[3] = {12, 28, 40};
    for (int k = 0; k < 3; k++) {
        char nm[64]; snprintf(nm, sizeof nm, "home_%d.bin", ns[k]);
        Home hm = load_home(dir, nm); double tf = 0, tmod[REP];
        for (int r = 0; r < REP; r++) {
            double t0 = now();
            for (int t = 0; t < hm.T; t++) features(&hm, hm.X + (size_t)t * hm.n * hm.F, in, 1, -1);
            double t1 = now(); reset(&st, hm.n);
            for (int t = 0; t < hm.T; t++) { features(&hm, hm.X + (size_t)t * hm.n * hm.F, in, 1, -1); step(&st, hm.A, in, hm.n, 1, &o); }
            double t2 = now(); tf += (t1 - t0) / hm.T / REP; tmod[r] = (t2 - t1 - (t1 - t0)) / hm.T;
        }
        double tmm = median(tmod, REP);
        for (int q = 0; q < 2; q++)
            fprintf(outs[q], " \"hub_%d\": {\"features_ms\": %.5f, \"skilltrace_ms\": %.5f, \"total_ms\": %.5f},\n",
                    ns[k], 1e3 * tf, 1e3 * tmm, 1e3 * (tf + tmm));
    }
    struct rusage ru; getrusage(RUSAGE_SELF, &ru);
    for (int q = 0; q < 2; q++) fprintf(outs[q], " \"peak_rss_kb\": %ld\n}\n", ru.ru_maxrss);
    fclose(js);

    if (loop > 0) {   /* hub pipeline for 28 devices, continuously, for a power meter */
        Home hm = load_home(dir, "home_28.bin"); reset(&st, hm.n);
        double end = now() + loop; long k = 0;
        while (now() < end) {
            features(&hm, hm.X + (size_t)(k % hm.T) * hm.n * hm.F, in, 1, -1); step(&st, hm.A, in, hm.n, 1, &o); k++;
        }
        printf("{\"loop_seconds\": %.0f, \"windows_per_second\": %.1f}\n", loop, k / loop);
    }
    fprintf(stderr, "wrote %s and %s\n", fn, cf);
    return 0;
}
