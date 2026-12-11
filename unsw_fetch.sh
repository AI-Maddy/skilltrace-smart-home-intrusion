#!/bin/bash
# Stream the UNSW IoT attack-trace captures (https://iotanalytics.unsw.edu.au/attack-data.html) through featx,
# one day at a time, without storing the pcapng files (3-4 GB per day). Output: $OUT/<day>.txt per day.
# Usage: c/build.sh first (or gcc -O2 -o featx c/featx.c -lm), then  OUT=unsw_feat ./unsw_fetch.sh [FEATX]
set -o pipefail
FEATX=${1:-./featx}; OUT=${OUT:-unsw_feat}; mkdir -p "$OUT"
URL=https://iotanalytics.unsw.edu.au/anomaly-data
day() {   # $1 = benign | AttackAndBenign, $2 = yy-mm-dd
  local out=$OUT/$2.txt
  [ -s "$out" ] && return 0
  for i in 1 2 3 4; do
    curl -sSf "$URL/pcap/$1/$2.pcap" | FEATX_FAILS=0 FEATX_KEY=mac FEATX_PRINT=1 FEATX_ALIGN=1 "$FEATX" --pcap - 1800 > "$out.tmp" \
      && mv "$out.tmp" "$out" && return 0
    sleep $((2 ** i))
  done
  echo "failed: $2" >&2; return 1
}
for d in 18-05-28 18-05-29 18-05-30 18-05-31 18-06-09 18-06-10 18-06-11 18-06-12 18-06-13 18-06-14 18-06-15 \
         18-06-16 18-06-17 18-06-18 18-06-19; do day benign $d; done
for d in 18-06-01 18-06-02 18-06-03 18-06-04 18-06-05 18-06-06; do day AttackAndBenign $d; done
[ -f annotations/00166cab6b88.csv ] || { curl -sSf -o annotations.zip "$URL/annotations.zip" && unzip -q -o annotations.zip; }
python3 unsw_real.py "$OUT" annotations   # annotations/ from annotations.zip
