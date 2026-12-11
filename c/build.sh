#!/bin/bash
# Build static skilltrace binaries for 32-bit ARM (hard- and soft-float), 64-bit ARM and x86-64,
# and the data files they read. Cross compilers (Debian-style package names): gcc-arm-linux-gnueabihf gcc-arm-linux-gnueabi gcc-aarch64-linux-gnu
set -e
cd "$(dirname "$0")"
OUT=${1:-build}; mkdir -p "$OUT"
FLAGS="-O2 -static -std=c99 -D_POSIX_C_SOURCE=200809L -D_DEFAULT_SOURCE"
arm-linux-gnueabihf-gcc $FLAGS -march=armv7-a -mfpu=vfpv3-d16 -mfloat-abi=hard -o "$OUT/skilltrace_armv7hf" skilltrace.c -lm
arm-linux-gnueabi-gcc   $FLAGS -march=armv5te -mfloat-abi=soft -marm -o "$OUT/skilltrace_armv5_softfloat" skilltrace.c -lm
aarch64-linux-gnu-gcc   $FLAGS -o "$OUT/skilltrace_aarch64" skilltrace.c -lm
gcc                     $FLAGS -o "$OUT/skilltrace_x86_64" skilltrace.c -lm
# packet-level feature extraction
arm-linux-gnueabihf-gcc $FLAGS -march=armv7-a -mfpu=vfpv3-d16 -mfloat-abi=hard -o "$OUT/featx_armv7hf" featx.c -lm
arm-linux-gnueabi-gcc   $FLAGS -march=armv5te -mfloat-abi=soft -marm -o "$OUT/featx_armv5_softfloat" featx.c -lm
aarch64-linux-gnu-gcc   $FLAGS -o "$OUT/featx_aarch64" featx.c -lm
gcc                     $FLAGS -o "$OUT/featx_x86_64" featx.c -lm
python3 export_c_data.py "$OUT/data"
ls -la "$OUT"
