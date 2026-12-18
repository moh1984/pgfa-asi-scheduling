import sys, numpy as np
from run_asi import setup
from exp_dynamic import MixPredictor, simulate
from core import FGD, LAVA, PGFA
from asi_synth import TYPES
seeds=[900,901]; load=float(sys.argv[1]); phi=float(sys.argv[2])
S=[setup(s,load,phi=phi) for s in seeds]
K=['alloc','goodput','drop_gpu_rate','wait_mean_h','jct_mean_h','slowdown_mean','big_wait_h','spill_rate','cross_rate']
def ev(pol, **kw):
    r=[]
    for s,(fleet,hist,simd,cat,p_hist,tidx,htidx,dm) in zip(seeds,S):
        mp=MixPredictor(cat.K,htidx,hist.arrival_h.values)
        res,_=simulate(pol,fleet,len(TYPES),simd,cat,p_hist,tidx,mixpred=mp,seed=s,**kw)
        r.append(res)
    out={x:round(float(np.mean([q[x] for q in r])),4) for x in K}
    out['goodput']=round(out['goodput']/1e3,2)
    return out
print('FGD none',ev(FGD,spill='none'),flush=True)
print('FGD reactive',ev(FGD,spill='reactive'),flush=True)
for b in [0.25,1.0]:
  for m in [0.0,0.5,2.0]:
    print('PGFA pred b',b,'margin',m,ev(PGFA,beta=b,alpha=0.25,spill='predictive',spill_margin=m),flush=True)
print('PGFA reactive b1',ev(PGFA,beta=1.0,alpha=0.25,spill='reactive'),flush=True)
