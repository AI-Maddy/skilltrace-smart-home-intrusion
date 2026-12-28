"""Selection of the long-horizon detector in exp_adaptive.py (run from code/: python3 tools/adaptive_long_horizon_select.py).
Uses separate homes (stream 4000), not the test homes; prints early warning at 0.1% FPR for window lengths 4/12/24, with and
without CUSUM, for per-device z (False) and the GSP residual (True). The numbers are copied into exp_adaptive.LH_SELECTION."""
import sys; sys.path.insert(0,'.')
import numpy as np, exp_adaptive as E, detect as D
E.NTE=120
def var(h, graph, w, mode):
    z, zc = D.zscore(h)
    if graph:
        H = D.gsp_filter(h['W']); x = z - np.einsum('ij,tjf->tif', H, z); xc = zc - np.einsum('ij,tjf->tif', H, zc)
    else: x, xc = z, zc
    mu, sd = xc.mean(0), D._sd(xc)
    f = lambda a: np.sqrt((np.maximum(E.causal_mean((a - mu) / sd, w) * np.sqrt(w), 0) ** 2).sum(-1))
    S, Sc = f(x), f(xc)
    if mode=='plain': return S
    return D.cusum(S, Sc)
for strat in ['control','slow-0.5','slow-0.25']:
    homes=E.make_homes(4000, 120, strat)
    out={}
    for g in (False, True):
        for w in (4,12,24):
            for mode in ('plain','cusum'):
                out[(g,w,mode)]=round(E.rates([var(h,g,w,mode) for h in homes],homes)['early'],3)
    out['gspc']=round(E.rates([D.score_gsp_cusum(h) for h in homes],homes)['early'],3)
    print(strat,out,flush=True)
