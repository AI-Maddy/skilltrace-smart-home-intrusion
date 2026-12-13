/* featx benchmark for a 32-bit ARM Cortex-M core: the packet-level feature extraction of ../featx.c (same code,
 * included below) timed with the core's DWT cycle counter. Fixed tables, no heap; TBL defaults to 64 slots here
 * (about 0.7 kB of state per device, 28 kB for 40 devices; build with -DTBL=256 for the table size of the PC runs).
 * Board glue is behind port.h as for skilltrace_mcu.c; the firmware calls featx_bench() once.
 * Output: FXTIMING devices=<n> packets_per_s=<r> cycles_per_packet=<c> window_close_cycles=<c> state_bytes=<b>
 * Host check: cc -O2 -std=c99 -DPORT_HOST_CHECK featx_mcu.c -lm && ./a.out   (cycles are then clock() ticks) */
#ifndef TBL
#define TBL 64
#endif
#define FEATX_NO_MAIN
#include "../featx.c"

#ifdef PORT_HOST_CHECK
#include <time.h>
#define port_printf printf
#define port_yield() ((void)0)
static uint32_t cycles(void) { return (uint32_t)clock(); }
#else
#include "port.h"
#define REG32(a) (*(volatile uint32_t *)(a))
static uint32_t cycles(void) { return REG32(0xE0001004u); }   /* DWT_CYCCNT */
#endif

#define MBUF 256
#define NPKT 20000
static Pkt mbuf[MBUF];

void featx_bench(void) {
#ifndef PORT_HOST_CHECK
    REG32(0xE000EDFCu) |= 1u << 24; REG32(0xE0001000u) |= 1u;   /* DEMCR.TRCENA, DWT_CTRL.CYCCNTENA */
#endif
    int ns[3] = {1, 12, 40}; double rates[3] = {10, 100, 1000}; float f[6];
    for (int a = 0; a < 3; a++)
        for (int b = 0; b < 3; b++) {
            n_dev = ns[a]; rate = rates[b] * (ns[a] == 1 ? 0.1 : 1); t_now = 0;
            for (int v = 0; v < n_dev; v++) dev_reset(&devs[v]);
            for (int i = 0; i < MBUF; i++) gen(&mbuf[i]);
            uint32_t span = mbuf[MBUF - 1].t_ms + 1; Pkt p;
            uint32_t c0 = cycles();
            for (long i = 0; i < NPKT; i++) { p = mbuf[i % MBUF]; p.t_ms += (uint32_t)(i / MBUF) * span; packet(&p); }
            uint32_t tt = cycles() - c0;
            c0 = cycles();
            for (long i = 0; i < NPKT; i++) { p = mbuf[i % MBUF]; p.t_ms += (uint32_t)(i / MBUF) * span; if (p.len == 0xFFFF) packet(&p); }
            uint32_t tg = cycles() - c0;                                 /* replay loop alone */
            c0 = cycles(); for (int v = 0; v < n_dev; v++) close_window(v, NPKT / rate, f); uint32_t tc = cycles() - c0;
            port_printf("FXTIMING devices=%d packets_per_s=%d cycles_per_packet=%lu window_close_cycles=%lu state_bytes=%lu\n",
                        n_dev, (int)rate, (unsigned long)((tt - tg) / NPKT), (unsigned long)tc, (unsigned long)sizeof(Dev));
            port_yield();
        }
    port_printf("FXDONE\n");
}

#ifdef PORT_HOST_CHECK
int main(void) { featx_bench(); return 0; }
#endif
