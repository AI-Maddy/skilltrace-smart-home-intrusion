# Firmware port (32-bit ARM Cortex-M)

Source of the ARM32 column of the cost table (`../../results/edge_bench_c_arm32.json`).
`skilltrace_mcu.c` is the kernel of `../skilltrace.c` with fixed buffers (up to 40 devices, hidden size 48) and the
weights and three test homes compiled in. Board glue goes in a `port.h` that defines `port_printf`, `port_yield` and
`NC` (a section attribute for the large buffers); the firmware calls `skilltrace_bench()` once from a low-priority task.

Output on the console:
- `STTIMING n=<devices> rep=<r> windows=160 feature_cycles_per_window=<c> total_cycles_per_window=<c>`: the DWT cycle
  counts summed over the 160 windows of one repetition and divided by 160, so they are **per window**. 5 repetitions
  for each of the end device (n=1, per-device model) and the 12/28/40-device hub. ms = cycles / core clock * 1000.
- `STCHECK <t> part<0|1> <19 hex floats>`: the scores of window t, as in `check_<host>.txt`.

Check on a PC (no board needed):

    python3 gen_mcu_data.py
    cc -O2 -std=c99 -DPORT_HOST_CHECK skilltrace_mcu.c -lm -o mcu_host && ./mcu_host > host.log
    python3 gen_mcu_data.py --decode host.log check_mcu_host.txt
    python3 ../export_c_data.py --check check_mcu_host.txt

`skilltrace_data.h` is generated (about 3.7 MB) and is not kept in git.

## Packet features (`featx_mcu.c`)

The same feature-extraction code as `../featx.c` (it includes that file), timed per packet with the DWT counter
on the same synthetic home traffic as the PC benchmark: 1, 12 and 40 devices at 10, 100 and 1000 packets/s
(the end device at a tenth of that). Tables default to 64 slots (`-DTBL=64`, 696 bytes of state per device).
Use the same `port.h`, call `featx_bench()` once, and copy the `FXTIMING` lines from the console:

    FXTIMING devices=<n> packets_per_s=<r> cycles_per_packet=<c> window_close_cycles=<c> state_bytes=<b>

Host smoke test: `cc -O2 -std=c99 -DPORT_HOST_CHECK featx_mcu.c -lm && ./a.out`.

Then turn the console log into the cost-table input (160 = core clock in MHz used for the cycle counts):

    python3 fx_log_to_json.py console.log 160      # -> ../../results/featx_arm32.json
