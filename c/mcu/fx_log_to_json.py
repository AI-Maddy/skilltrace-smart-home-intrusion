#!/usr/bin/env python3
"""Turn the FXTIMING console lines of featx_mcu.c into results/featx_arm32.json for make_paper_inputs.py.
Usage: python3 fx_log_to_json.py CONSOLE.log [CORE_MHZ=160] [OUT=../../results/featx_arm32.json]
CORE_MHZ is the core clock the cycle counts were taken at (the cost table's Cortex-M7 runs at 160 MHz:
473 k cycles per window = 2.96 ms). Lines other than FXTIMING are ignored, so the whole console log can be passed."""
import json, re, statistics, sys

log = sys.argv[1]; mhz = float(sys.argv[2]) if len(sys.argv) > 2 else 160.0
out = sys.argv[3] if len(sys.argv) > 3 else '../../results/featx_arm32.json'
rows = {}
for line in open(log, errors='replace'):
    m = re.search(r'FXTIMING devices=(\d+) packets_per_s=(\d+) cycles_per_packet=(\d+) window_close_cycles=(\d+) '
                  r'state_bytes=(\d+)', line)
    if m:
        n, r, cp, cw, sb = map(int, m.groups())
        rows.setdefault((n, r), []).append((cp, cw, sb))
if not rows:
    sys.exit('no FXTIMING lines in ' + log)
cases = []
for (n, r), v in sorted(rows.items()):
    cp = statistics.median(x[0] for x in v); cw = statistics.median(x[1] for x in v)
    ns = cp / mhz * 1e3; wms = cw / mhz / 1e3
    cases.append(dict(devices=n, packets_per_s=r, ns_per_packet=round(ns, 1), window_close_ms=round(wms, 4)))
res = dict(machine='cortex-m7', core='32-bit ARM Cortex-M7', core_mhz=mhz, state_bytes_per_device=v[0][2],
           impl='C, bare-metal firmware task, DWT cycle counter', cases=cases)
json.dump(res, open(out, 'w'), indent=1)
print('wrote', out, '| median ns/packet', statistics.median(c['ns_per_packet'] for c in cases))
