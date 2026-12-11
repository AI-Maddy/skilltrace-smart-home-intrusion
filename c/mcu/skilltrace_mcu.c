/* SkillTrace firmware benchmark for a 32-bit ARM Cortex-M core (used for the ARM32 column of the cost table).
 * Same kernel as ../skilltrace.c with fixed-size buffers (MAXN 40, hidden 48); weights and the three test homes are
 * compiled in from skilltrace_data.h (python3 gen_mcu_data.py). Board-specific glue is behind port.h: an RTOS task
 * or main loop calls skilltrace_bench() once. Timing uses the core's DWT cycle counter; counts include interrupt
 * time, and the yield between windows is excluded.
 * Host check (no board): python3 gen_mcu_data.py && cc -O2 -DPORT_HOST_CHECK skilltrace_mcu.c -lm && ./a.out */
#include <math.h>
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#ifdef PORT_HOST_CHECK
#define NC
#define port_printf printf
#else
#include "port.h"   /* defines port_printf(fmt, ...), port_yield(), and NC (section attribute for large buffers) */
#endif
#define NSTAGE 6
#define NSKILL 5
#define MAXN 40

typedef struct { int r, c; float *w, *b; } Lin;
typedef struct { int in, h; float *wih, *whh, *bih, *bhh; } Gru;
typedef struct {
    int hid, fin, graph;
    Lin l1, s1, l2, s2, node, held, stage, skill, tti;
    Gru gru, node_gru;
    float *hn, *hg;            /* state: hn [n,hid], hg [hid] */
} Net;
typedef struct { int n, F, T; float *mu, *sd, *rmu, *rsd, *H, *A, *X; } Home;


#include "skilltrace_data.h"

static float state_st[MAXN*48+48] NC, state_mlp[MAXN*48+48] NC;
static float *take(const float **p, int n) { float *r=(float *)*p; *p+=n; return r; }
static Lin rl(const float **p,int r,int c) {Lin l={r,c,0,0};l.w=take(p,r*c);l.b=take(p,r);return l;}
static Gru rg(const float **p,int in,int h) {Gru g={in,h,0,0,0,0};g.wih=take(p,3*h*in);g.whh=take(p,3*h*h);g.bih=take(p,3*h);g.bhh=take(p,3*h);return g;}
static Net net(const float *p,int fin,int graph,float *state) {
 Net m; int h=48;m.hid=h;m.fin=fin;m.graph=graph;
 m.l1=rl(&p,h,fin);m.s1=rl(&p,h,fin);m.l2=rl(&p,h,h);m.s2=rl(&p,h,h);
 m.gru=rg(&p,2*h,h);m.node_gru=rg(&p,h,h);
 m.node=rl(&p,1,2*h);m.held=rl(&p,1,2*h);m.stage=rl(&p,NSTAGE,h);m.skill=rl(&p,NSKILL,h);m.tti=rl(&p,1,h);
 m.hn=state;m.hg=state+MAXN*h;return m;
}
static Home home(const float *p,int n) { Home h;h.n=n;h.F=6;h.T=160;int nf=n*6;
 h.mu=take(&p,nf);h.sd=take(&p,nf);h.rmu=take(&p,nf);h.rsd=take(&p,nf);h.H=take(&p,n*n);h.A=take(&p,n*n);h.X=(float *)p;return h;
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
    int H = g->h; static float gi[3 * 48] NC, gh[3 * 48] NC;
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
    int n = dev >= 0 ? 1 : hm->n, F = hm->F; static float z[MAXN * 16] NC;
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
    static float a[MAXN * 48] NC, b[MAXN * 48] NC, h[MAXN * 48] NC, hh[MAXN * 96] NC, g[96] NC;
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

static float inputs[MAXN*32] NC;
static Out out NC;
static void scores(void) {
 Net st=net(data_stnet,12,1,state_st),mlp=net(data_stmlp,6,0,state_mlp);
 Home hm=home(data_home_12,12);float one=1.f;reset(&st,12);reset(&mlp,1);
 for(int t=0;t<160;t++) {
  char line[420];int pos=snprintf(line,sizeof(line),"STCHECK %d",t);float values[38];int k=0;
  const float *x=hm.X+t*72;features(&hm,x,inputs,1,-1);step(&st,hm.A,inputs,12,1,&out);
  for(int i=0;i<12;i++)values[k++]=out.node[i];
  for(int i=0;i<12;i++)values[k++]=out.held[i];
  for(int i=0;i<6;i++)values[k++]=out.stage[i];
  for(int i=0;i<5;i++)values[k++]=out.skill[i];
  values[k++]=out.tti;
  features(&hm,x,inputs,0,0);step(&mlp,&one,inputs,1,0,&out);values[k++]=out.node[0];values[k++]=out.held[0];
  for(int i=0;i<k;i++){uint32_t bits;memcpy(&bits,&values[i],4);pos+=snprintf(line+pos,sizeof(line)-pos," %08lx",(unsigned long)bits);}
#ifdef PORT_HOST_CHECK
  printf("%s\n",line);
#else
  for(int part=0;part<2;part++) {
   pos=snprintf(line,sizeof(line),"STCHECK %d part%d",t,part);
   for(int i=part*19;i<(part+1)*19;i++){uint32_t bits;memcpy(&bits,&values[i],4);pos+=snprintf(line+pos,sizeof(line)-pos," %08lx",(unsigned long)bits);}
   port_printf("%s\n",line);
  }
#endif
#ifndef PORT_HOST_CHECK
  port_yield();
#endif
 }
}
#ifdef PORT_HOST_CHECK
int main(void){scores();return 0;}
#else
#define REG32(a) (*(volatile uint32_t *)(a))
static uint32_t cycles(void){return REG32(0xE0001004u);}   /* DWT_CYCCNT */
/* Prints STTIMING lines (mean cycles per window over the 160 windows of each repetition), then the STCHECK scores. */
void skilltrace_bench(void) {
 REG32(0xE000EDFCu)|=1u<<24;REG32(0xE0001000u)|=1u;       /* DEMCR.TRCENA, DWT_CTRL.CYCCNTENA */
 Net st=net(data_stnet,12,1,state_st),mlp=net(data_stmlp,6,0,state_mlp);
 int ns[4]={1,12,28,40}; const float *hd[4]={data_home_12,data_home_12,data_home_28,data_home_40};
 for(int k=0;k<4;k++) {
  Home hm=home(hd[k],k==0?12:ns[k]);Net *m=k==0?&mlp:&st;float one=1.f;
  for(int r=0;r<5;r++) {
   uint64_t fc=0,tc=0;reset(m,ns[k]);
   for(int t=0;t<hm.T;t++) {
    const float *x=hm.X+t*hm.n*hm.F;uint32_t a=cycles();
    features(&hm,x,inputs,k!=0,k==0?0:-1);uint32_t b=cycles();fc+=(uint32_t)(b-a);
    /* Compiler barrier retains the separate feature measurement. */
    __asm volatile("" ::: "memory");a=cycles();features(&hm,x,inputs,k!=0,k==0?0:-1);
    step(m,k==0?&one:hm.A,inputs,ns[k],k!=0,&out);b=cycles();tc+=(uint32_t)(b-a);port_yield();
   }
   port_printf("STTIMING n=%d rep=%d windows=160 feature_cycles_per_window=%lu total_cycles_per_window=%lu\n",ns[k],r,(unsigned long)(fc/160),(unsigned long)(tc/160));
  }
 }
 scores();port_printf("STDONE\n");
}
#endif
