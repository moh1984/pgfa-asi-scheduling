import sys, json, numpy as np
from run_asi import setup
from exp_dynamic import MixPredictor, simulate
from core import FGD, LAVA, PGFA
from asi_synth import TYPES
seeds=[900,901]; load=float(sys.argv[1]) if len(sys.argv)>1 else 1.0
S=[setup(s,load) for s in seeds]
def ev(pol, beta=0., alpha=0.25, mix={}, sim={}):
    r=[]
    for s,(fleet,hist,simd,cat,p_hist,tidx,htidx,dm) in zip(seeds,S):
        mp=MixPredictor(cat.K,htidx,hist.arrival_h.values,**mix)
        res,_=simulate(pol,fleet,len(TYPES),simd,cat,p_hist,tidx,mixpred=mp,seed=s,beta=beta,alpha=alpha,**sim)
        r.append(res)
    k=['alloc','drop_gpu_rate','wait_mean_h','big_wait_h','empty_nodes','frag']
    return {x:round(float(np.mean([q[x] for q in r])),4) for x in k}
print('FGD',ev(FGD)); print('LAVA',ev(LAVA))
for mixn,mix in [('pred',{}),('static',dict(w_seas=1,w_ewma=0,w_queue=0)),('queue.5',dict(w_queue=0.5)),('ewma',dict(w_seas=0,w_ewma=1,w_queue=0))]:
    for b in [0,0.25,1,2,4]:
        print('PGFA',mixn,b,ev(PGFA,beta=b,mix=mix),flush=True)
