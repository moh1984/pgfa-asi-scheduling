import json, numpy as np, pandas as pd
rows=[json.loads(l) for l in open('results/static_main.jsonl')]
def at(curve, a, key):
    for c in curve:
        if abs(c['arrived']-a)<1e-6: return c[key]
    return np.nan
recs=[]
for r in rows:
    recs.append(dict(trace=r['trace'],policy=r['policy'],seed=r['seed'],
        alloc90=at(r['curve'],0.9,'alloc'),alloc100=at(r['curve'],1.0,'alloc'),final=r['final_alloc'],
        frag90=at(r['curve'],0.9,'frag'), failed100=at(r['curve'],1.0,'failed_gpu_pct'),
        first_fail=r['first_fail'] if r['first_fail'] is not None else 1.3))
d=pd.DataFrame(recs)
d['unalloc_gpus_final']=(1-d.final)*6212
order=['Random-Fit','Best-Fit','Dot-Product (Tetris)','GPU-Packing','GPU-Clustering',"FGD (ATC'23)",'PGFA (ours)']
g=d.groupby(['trace','policy'])
m=g.mean(numeric_only=True); s=g.std(numeric_only=True)
out=[]
for tr in ['default','gpuspec33','multigpu50','gpushare100']:
    fgd=m.loc[(tr,"FGD (ATC'23)")]
    for p in order:
        a=m.loc[(tr,p)]; b=s.loc[(tr,p)]
        out.append(dict(trace=tr,policy=p,
          alloc_at_100=f"{a.alloc100*100:.2f} ± {b.alloc100*100:.2f}",
          final_alloc_130=f"{a.final*100:.2f} ± {b.final*100:.2f}",
          unalloc_gpus=f"{a.unalloc_gpus_final:.0f}",
          frag_at_90=f"{a.frag90*100:.1f}",
          failed_gpu_at_100=f"{a.failed100*100:.2f}",
          first_fail=f"{a.first_fail*100:.1f}",
          vs_fgd_unalloc=f"{(a.unalloc_gpus_final/fgd.unalloc_gpus_final-1)*100:+.1f}%"))
T=pd.DataFrame(out); T.to_csv('results/table_static.csv',index=False); print(T.to_string())
# significance PGFA vs FGD final (paired by seed)
from scipy import stats
for tr in ['default','gpuspec33','multigpu50','gpushare100']:
    a=d[(d.trace==tr)&(d.policy=='PGFA (ours)')].sort_values('seed').final.values
    b=d[(d.trace==tr)&(d.policy=="FGD (ATC'23)")].sort_values('seed').final.values
    print(tr, 'paired t p=%.2e'%stats.ttest_rel(a,b).pvalue, 'wins',(a>b).sum(),'/',len(a))
# ablation
ab=[json.loads(l) for l in open('results/static_abl.jsonl')]
A=pd.DataFrame([dict(trace=r['trace'],variant=f"mix={r['mix']},alpha={r['alpha']}",final=r['final_alloc'],ff=r['first_fail'] or 1.3) for r in ab])
B=d[d.policy.isin(["FGD (ATC'23)",'PGFA (ours)'])].assign(variant=lambda x:x.policy).rename(columns={'first_fail':'ff'})[['trace','variant','final','ff']]
AB=pd.concat([A,B]); AB=AB[AB.trace.isin(['default','gpuspec33'])]
print(AB.groupby(['trace','variant']).agg(final=('final','mean'),ff=('ff','mean')).round(4))
AB.groupby(['trace','variant']).agg(final=('final','mean'),final_sd=('final','std'),ff=('ff','mean')).to_csv('results/table_static_ablation.csv')
