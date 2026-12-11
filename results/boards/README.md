# Board results (anonymised: ARM core type only)

| File | What |
|---|---|
| `../edge_bench_c_arm64.json` | 64-bit ARMv8-A (Cortex-A class) core, C program: per-window ms (median of 5 repetitions of 160 windows) for the end-device part and the 12/28/40-device hub, peak RSS |
| `../edge_bench_c_arm32.json` | 32-bit ARM Cortex-M7 core, C program as a firmware task (`../../c/mcu/`): per-window ms, RAM, and the raw DWT cycle counts per window of every repetition (`repetitions`; each is the mean over the 160 windows of that repetition) |
| `check_arm64.txt`, `check_arm32.txt` | Raw scores computed on each board: 160 windows (rows) x 38 values, for the 12-device test home |

Columns of the check files: 12 SkillTrace device action probabilities, 12 held-device probabilities, 6 stage probabilities
(benign, entry, recon, lateral, C2, impact), 5 skill estimates (exploit, recon, lateral, C2, stealth), time to impact,
then the per-device model's action and held probabilities for device 0 running alone.
Verify with `python3 ../../c/export_c_data.py --check check_arm64.txt` (max normalised difference to NumPy about 1e-6).

## Packet features (featx), 2026-11-04
| File | What |
|---|---|
| `../featx_arm64.json` | same 64-bit ARMv8-A core (model times within 3% of `edge_bench_c_arm64.json`): ns per packet for 1/12/40 devices at 3 rates, offline kit (`kits/offline_kit`), static aarch64 build |
| `../featx_arm32.json` | Cortex-M7 firmware task (`../../c/mcu/featx_mcu.c`, 64-slot tables, 696 B/device): DWT cycles per packet, ns at the 160 MHz core clock |
| `featx_dump_arm64.txt` | features computed on the 64-bit board from the built-in synthetic packets; identical to the x86-64 dump |

Only the per-packet times are used in the paper. The benchmarks' window-close timings are not used: the close-window
output is not consumed, and on the Cortex-M7 build the compiler removed part of that work.
