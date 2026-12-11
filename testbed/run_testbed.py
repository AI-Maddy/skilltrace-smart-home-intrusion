#!/usr/bin/env python3
"""One complete testbed run: build run K, CAL calibration windows plus DEP deployment windows of 60 s,
the staged campaign (unless --benign) starting inside the deployment period, then tear down.
Usage: run_testbed.py K SEED [--benign]   (TB_RUNS: output directory, default /tmp/tbruns)"""
import os, subprocess, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tb

CAL, DEP = 96, 144
K, seed, benign = int(sys.argv[1]), int(sys.argv[2]), '--benign' in sys.argv
cfg = tb.up(K, seed)
bad = tb.check(K)
run = tb.names(K)['run']
open(f'{run}/isolation.txt', 'w').write(repr(bad) + '\n')
if bad:
    tb.down(K); sys.exit('isolation check failed: %r' % bad)
camp = None
if not benign:
    camp = subprocess.Popen([sys.executable, os.path.join(tb.HERE, 'campaign.py'), run, str(CAL), str(seed)],
                            stdout=open(f'{run}/campaign.out', 'w'), stderr=subprocess.STDOUT)
end = cfg['t_start'] + (CAL + DEP) * 60 + 30
while time.time() < end:
    time.sleep(30)
if camp and camp.poll() is None:
    camp.kill()
tb.down(K)
open(f'{run}/done', 'w').write(str(time.time()))
