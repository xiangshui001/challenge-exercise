"""Paired reread controls on the original two CPU-V4 case banks."""
import csv, json, sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from cpu_reference import Engine, make_cases, banks, posterior
P=Path(__file__).resolve().parent
def run(seed):
    cases=make_cases(seed)
    archive=json.loads((P/f'raw_{seed}.json').read_text())
    assert len(archive)==len(cases)==240
    out=[]
    for i,(group,s,q,y) in enumerate(cases):
        src=archive[i]
        assert (group,i,bool(y))==(src['group'],src['index'],src['label'])
        scene=i//2 if group.startswith('chain') else i
        oid=seed*100000+scene
        eng=Engine(q,s,np.random.default_rng(oid),.28,.5)
        R=eng.R
        assert R==src['R']
        U=np.random.default_rng(seed*10000+i).random((512,R))
        first=np.ones(R,int)
        for sigma in (.28,.36):
            same,cross=banks(eng,s,oid,sigma)
            assert np.array_equal(same[:,0],cross[:,0])
            init=posterior(same,first,False)
            truth=lambda p: float(eng.estimate(p,U))
            H=lambda p:-(p*np.log(np.maximum(p,1e-30))).sum(1)
            base=truth(init)
            assert base==src[f'{sigma}_initial']
            frozen_H=H(init)
            for path,bank in [('repeat',same),('cross',cross)]:
                counts={k:first.copy() for k in ('feedback','fixed','even')}
                order=np.random.default_rng(oid+323).permutation(R)
                for budget in (.5,2.):
                    nr=int(np.ceil(budget*R))
                    rec=dict(seed=seed,idx=i,scene=scene,group=group,sigma=sigma,label=int(y),path=path,budget=budget,extra=nr,initial=base)
                    for policy,c in counts.items():
                        if policy=='even':
                            # Balanced allocation: at high budget exactly two extra reads per role.
                            c[:]=1+nr//R
                            c[order[:nr%R]]+=1
                        else:
                            remain=nr-int(c.sum()-R)
                            while remain:
                                k=min(remain,max(1,int(np.ceil(R/4))),int((c<4).sum()))
                                assert k>0
                                h=H(posterior(bank,c,path=='cross')) if policy=='feedback' else frozen_H
                                rank=h/np.sqrt(c)
                                rank[c>=4]=-np.inf
                                c[np.argsort(-rank,kind='stable')[:k]]+=1
                                remain-=k
                        assert int(c.sum()-R)==nr and c.min()>=1 and c.max()<=4
                        rec[policy]=truth(posterior(bank,c,path=='cross'))
                    key=f'{sigma}_{path}_{budget}'
                    assert rec['feedback']==src[key] and nr==src[key+'_reads']
                    out.append(rec)
    return out
def summarize(rows):
    groups=[]
    for sigma in (.28,.36):
        for budget in (.5,2.):
            for path in ['repeat','cross']:
                sub=[x for x in rows if (x['sigma'],x['budget'],x['path'])==(sigma,budget,path)]
                assert len(sub)==480
                acc={k:np.array([(x[k]>=3/512)==x['label'] for x in sub]) for k in ['initial','even','fixed','feedback']}
                a=dict(sigma=sigma,budget=budget,path=path,n=len(sub),extra=sum(x['extra'] for x in sub))
                a.update({k:int(v.sum()) for k,v in acc.items()})
                for k in ['even','fixed']:
                    a['gain_vs_'+k]=int((acc['feedback'] & ~acc[k]).sum())
                    a['loss_vs_'+k]=int((~acc['feedback'] & acc[k]).sum())
                groups.append(a)
    return groups
def save(name,rows):
    with (P/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=2) as pool:
        data=sum(pool.map(run,[20261217,20261218]),[])
    summary=summarize(data)
    save('cpu_rows.csv',data); save('cpu_summary.csv',summary)
    print((P/'cpu_summary.csv').read_text())
