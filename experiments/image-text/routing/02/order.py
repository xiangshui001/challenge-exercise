"""Pair opposite presentation orders without changing the included reference scores."""
from run import *
def reversal(args):
    axis,split=args;d=get(axis,split)
    stats=defaultdict(lambda:defaultdict(float))
    for j in range(5):
        rows=runfold(d,j)
        tab0={(r['env'],r['order'],r['pool']):r for r in rows}
        for name,pool in product(['clean','one_wrong'],['equal','learned']):
            for s in ([0] if name=='clean' else [0,1]):
                a=tab0['clean' if name=='clean' else 'bad_first',s,pool]
                b=tab0['clean' if name=='clean' else 'bad_second',1-s,pool]
                assert np.array_equal(a['i'],b['i']) and np.array_equal(a['y'],b['y']) and np.array_equal(a['w'],b['w'])
                assert np.allclose(a['lf'],b['lf']) and np.allclose(a['q2'],b['q2'])
                assert np.allclose(a['alpha']+b['alpha'],1.)
                w=a['w']/(1 if name=='clean' else 2)
                S=stats[name,pool]
                S['n']+=w.sum()
                S['first_route_diff']+=w@(a['initial']!=b['initial'])
                S['final_route_diff']+=w@(a['last']!=b['last'])
                for k in a['out']:
                    u=a['out'][k];v=b['out'][k]
                    if k in ('direct','contrast','last_only'):assert np.array_equal(u,v)
                    S[k+'_diff']+=w@(u!=v)
                    S[k+'_both_right']+=w@((u==a['y'])&(v==b['y']))
                    S[k+'_both_wrong']+=w@((u!=a['y'])&(v!=b['y']))
                if name=='one_wrong':
                    S['misleading_locked']+=w@((a['out']['locked']!=a['y'])&(b['out']['locked']==b['y']))
                    S['recover_stable']+=w@((a['out']['locked']!=a['y'])&(b['out']['locked']==b['y'])&(a['out']['dynamic']==a['y'])&(b['out']['dynamic']==b['y']))
    return [dict(axis=axis,split=split,condition=name,pool=pool,**{k:round(s[k],5) for k in s}) for (name,pool),s in stats.items()]
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows=sum(pool.map(reversal,product(['LR','OU'],range(5))),[])
    for r in rows:
        for k in ('misleading_locked','recover_stable'):r.setdefault(k,'')
    save('order.csv',rows)
    for r in rows:
        if r['split']==0:print(r)
