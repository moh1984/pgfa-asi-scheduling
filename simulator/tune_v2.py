import sys, numpy as np, itertools
from run_asi import setup
from exp_dynamic import MixPredictor, simulate
from core import FGD, PGFA
from asi_synth import TYPES
seeds=[900,901,902]
for skew in [0.0, 0.15]:
    S=[setup(s,1.0,phi=0.4,skew=skew) for s in seeds]
    def ev(pol, **kw):
        r=[]
        for s,(fleet,hist,simd,cat,p_hist,tidx,htidx,dm) in zip(seeds,S):
            mp=MixPredictor(cat.K,htidx,hist.arrival_h.values)
            res,_=simulate(pol,fleet,len(TYPES),simd,cat,p_hist,tidx,mixpred=mp,seed=s,**kw); r.append(res)
        return {k:round(float(np.mean([q[k] for q in r])),4) for k in ['goodput','drop_gpu_rate','jct_mean_h','slowdown_mean']}
    print('skew',skew,'FGD',ev(FGD),flush=True)
    print('skew',skew,'FGD+reactive',ev(FGD,spill='reactive'),flush=True)
    for b,m,a in itertools.product([0.0,1.0],[0.0,0.5],[0.0,0.25]):
        print('skew',skew,'PGFA b',b,'m',m,'a',a,ev(PGFA,beta=b,spill_margin=m,alpha=a,spill='predictive'),flush=True)
