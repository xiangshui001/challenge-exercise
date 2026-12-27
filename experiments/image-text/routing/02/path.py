"""Replay the same final gate after forcing the early choice to D or C."""
from run import *
def intervened(spec):
    axis,split=spec
    d=get(axis,split)
    counts=defaultdict(lambda:defaultdict(float))
    for j in range(5):
        rows=runfold(d,j)
        for r in rows:
            S=counts[r['env'],r['pool']]
            w=r['w']/2
            flags=r['forced']
            original=r['initial']
            assert np.array_equal(np.where(original, flags[1], flags[0]), r['last'])
            a,b=r['out']['direct'],r['out']['contrast']
            p,q=[np.where(t,b,a) for t in flags]
            u=r['out']['dynamic']
            flipped=np.where(original,p,q)
            y=r['y']
            assert np.array_equal((p!=q),(flags[0]!=flags[1])&(a!=b))
            assert np.array_equal((p!=q),(u!=flipped))
            S['n']+=w.sum()
            for k,v in dict(final_route_diff=flags[0]!=flags[1],answer_diff=p!=q,
                force_D_correct=p==y,force_C_correct=q==y,normal_correct=u==y,
                flip_correct=flipped==y,normal_fixes=(u==y)&(flipped!=y),
                normal_breaks=(u!=y)&(flipped==y)).items():S[k]+=w@v
    return [dict(axis=axis,split=split,condition=env,pool=pool,**{k:round(z,5) for k,z in v.items()}) for (env,pool),v in counts.items()]
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=3) as pool:
        data=sum(pool.map(intervened,product(['LR','OU'],range(5))),[])
    for r in data:
        assert r['n']==206
        assert abs(r['normal_fixes']+r['normal_breaks']-r['answer_diff'])<1e-4
        assert abs(r['normal_fixes']-r['normal_breaks']-r['normal_correct']+r['flip_correct'])<1e-4
    save('forced_choice.csv',data)
    for r in data:
        if r['split']==0 and ((r['condition']=='clean')==(r['pool']=='equal')):print(r)
