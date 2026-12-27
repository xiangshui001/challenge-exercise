import os
for v in ('MKL_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[v]='1'
from data import *
from models import runfold
from itertools import product
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
def save(f,rows):
    with (P/f).open('w',newline='') as out:
        w=csv.DictWriter(out,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
def tab(r):
    y=r['y'];c={k:v==y for k,v in r['out'].items()}
    c['any']=c['direct']|c['contrast'];c['disagree']=c['direct']!=c['contrast']
    c['first_C']=r['initial'];c['last_C']=r['last'];c['switch']=r['initial']!=r['last']
    c['D_to_C']=(~r['initial'])&r['last'];c['C_to_D']=r['initial']&(~r['last'])
    c['changed']=c['dynamic']!=c['locked']
    for v in ('locked','last_only','direct','contrast','early'):
        c['repair_vs_'+v]=c['dynamic']&~c[v]
        c['damage_vs_'+v]=~c['dynamic']&c[v]
    c['first_weight']=r['alpha']
    return c
def trial(args):
    axis,split=args;d=get(axis,split)
    totals=defaultdict(lambda:defaultdict(lambda:np.zeros(len(d['y']))));clean=[]
    for j in range(5):
        test=runfold(d,j)
        for r in test:
            c=tab(r)
            store=totals[r['env'],r['order'],r['pool']]
            for k,v in {**c,'mass':np.ones(len(r['i']))}.items():np.add.at(store[k],r['i'],r['w']*v)
            if r['env']=='clean' and split==0:
                for n,i in enumerate(r['i']):
                    clean.append(dict(axis=axis,order=r['order'],pool=r['pool'],subject=d['names'][i],furniture=d['furn'][i],idx=i,fold=j,gold=r['y'][n],**{k:int(v[n]) for k,v in r['out'].items()},first_expert='C' if r['initial'][n] else 'D',final_expert='C' if r['last'][n] else 'D',contrast_weight=r['alpha'][n]))
    stats=[];boot=[]
    for (env,s,pool),v in sorted(totals.items()):
        assert np.allclose(v['mass'],1)
        n=round(v['mass'].sum())
        a=dict(axis=axis,split=split,condition=env,order=s,pool=pool,n=n)
        a.update({k:round(t.sum(),8) for k,t in v.items() if k not in ('mass','first_weight')})
        a['avg_first_weight']=round(v['first_weight'].sum()/n,6)
        stats.append(a)
    if split==0:
        rng=np.random.default_rng(137)
        subs,ident=np.unique(d['names'],return_inverse=True)
        weights=rng.multinomial(len(subs),np.ones(len(subs))/len(subs),size=10000)[:,ident]
        for pool in ('equal','learned'):
            view=[totals['clean',s,pool] for s in [0,1]]
            for ref in ['locked','last_only','direct','contrast','early']:
                delta=np.mean([it['dynamic']-it[ref] for it in view],0)
                est=weights@delta/weights.sum(1)
                lo,hi=np.quantile(est,[.025,.975])
                boot.append(dict(axis=axis,pool=pool,vs=ref,delta_pp=round(delta.mean()*100,4),lo=round(lo*100,4),hi=round(hi*100,4)))
    return stats,clean,boot
def summarize(rows):
    a=[]
    for axis,env,pool in product(['LR','OU'],['clean','bad_first','bad_second'],['equal','learned']):
        rr=[r for r in rows if (r['axis'],r['condition'],r['pool'])==(axis,env,pool) and r['split']==0]
        assert len(rr)==2 and rr[0]['n']==rr[1]['n']
        rec=dict(axis=axis,condition=env,pool=pool)
        for k in list(rr[0].keys())[5:]:rec[k]=round((rr[0][k]+rr[1][k])/2,4)
        a.append(rec)
    return a
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=3) as pool:
        parts=list(pool.map(trial,product(['LR','OU'],range(5))))
    rows,clean,boot=[sum(chunk,[]) for chunk in zip(*parts)]
    summary=summarize(rows)
    save('summary.csv',summary);save('runs.csv',rows);save('clean_routes.csv',clean);save('group_intervals.csv',boot)
    print((P/'summary.csv').read_text())
