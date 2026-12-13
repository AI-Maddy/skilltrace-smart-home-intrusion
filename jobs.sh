#!/bin/bash
# Regenerate every result: independent single-thread jobs, 4 at a time, one output file per job, so a
# restart only loses the jobs that were running (finished jobs are skipped on the next call).
cd "$(dirname "$0")"; mkdir -p results/parts logs
export TORCH_THREADS=1 OMP_NUM_THREADS=1
jobs() {
  for s in 0 1 2 3 4; do echo "main_s$s python3 run_all.py $s"; done
  for s in 0 1 2 3 4; do echo "review_unsup_s$s env SEEDS=$s python3 exp_review.py unsup"; done
  for s in 0 1 2; do echo "review_robust_s$s env SEEDS=$s python3 exp_review.py robust"; done
  for p in tau stealth graph budget; do for s in 0 1; do echo "extra_${p}_s$s env SEEDS=$s python3 exp_extra.py $p"; done; done
  echo "extra_latency python3 exp_extra.py latency"
  echo "analysis python3 analysis.py"
}
run() {   # name cmd...
  name=$1; shift
  [ -f results/parts/$name.done ] && exit 0
  rm -f results/parts/$name.json
  if [ "$name" = analysis ]; then "$@" > logs/$name.log 2>&1
  else OUT=results/parts/$name.json "$@" > logs/$name.log 2>&1; fi && touch results/parts/$name.done
}
export -f run
jobs | xargs -P 4 -L 1 bash -c 'run "$@"' _
python3 merge_results.py
echo ALLDONE > logs/jobs.done
