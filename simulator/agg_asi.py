import json, numpy as np, pandas as pd
from scipy import stats
d=pd.DataFrame([json.loads(l) for l in open('results/asi.jsonl')])
d['goodput_k']=d.goodput/1e3
cols=['goodput_k','drop_gpu_rate','wait_mean_h','jct_mean_h','slowdown_mean','big_wait_h','frag','spill_rate','cross_rate','alloc','empty_nodes']
def tab(sub, by='name'):
    g=sub.groupby(by)[cols]; m=g.mean(); s=g.std(); n=g.size()
    return m,s,n
m,s,n=tab(d[d.suite=='main'])
order=['Random-Fit','Best-Fit','Dot-Product (Tetris)','GPU-Packing','GPU-Clustering',"FGD (ATC'23)","LAVA-style (MLSys'25)","ASI-Rank (OSDI'26)",'FGD + reactive spill','PGFA (ours)']
print(m.loc[order].round(4).to_string()); print(s.loc[order].round(4)[['goodput_k','drop_gpu_rate','jct_mean_h']].to_string()); print(n)
main=d[d.suite=='main']
p=main[main.name=='PGFA (ours)'].sort_values('seed')
for b in ["FGD (ATC'23)","LAVA-style (MLSys'25)","ASI-Rank (OSDI'26)",'FGD + reactive spill','Best-Fit']:
    q=main[main.name==b].sort_values('seed')
    for c in ['goodput','jct_mean_h','drop_gpu_rate','wait_mean_h']:
        print(b,c,'diff=%.4f'%(p[c].values-q[c].values).mean(),'p=%.3g'%stats.ttest_rel(p[c].values,q[c].values).pvalue,'wins',( (p[c].values>q[c].values) if c=='goodput' else (p[c].values<q[c].values)).sum())
m.loc[order].to_csv('results/table_asi_main.csv')
for suite in ['abl','load','phi','kappa']:
    x=d[d.suite==suite]
    if len(x)==0: continue
    print('==',suite)
    print(x.groupby(['load','phi','kappa','name'])[['goodput_k','drop_gpu_rate','wait_mean_h','jct_mean_h','slowdown_mean','big_wait_h','spill_rate','cross_rate','empty_nodes']].mean().round(4).to_string())
    print(x.groupby(['load','phi','kappa','name']).size().to_string())
print(d.groupby('suite')[['dp_r2_log','dp_within_2x','dp_spearman']].mean())
