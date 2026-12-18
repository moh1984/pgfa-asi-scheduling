import numpy as np, sys
from exp_static import run
from openb import load_nodes
from core import FGD, PGFA
nodes, models, tid = load_nodes()
for tr in sys.argv[1].split(','):
    for pol, a in [(FGD,0)]+[(PGFA,a) for a in [0.0,0.25,0.5,1.0,2.0]]:
        r=[run(tr,pol,100+s,alpha=a,nodes=nodes,models=models,tid=tid) for s in range(3)]
        print(tr, pol, a, 'final=%.4f ff=%.4f'%(np.mean([x['final_alloc'] for x in r]), np.mean([x['first_fail'] or 1.3 for x in r])), flush=True)
