from run import *
def check(spec):
    axis,split=spec;d=get(axis,split)
    out=defaultdict(lambda:defaultdict(float))
    for j in range(5):
        test=runfold(d,j)
        other=get(axis,split)
        other['y'][d['fold']==j]=1-d['y'][d['fold']==j]
        if split==0:
            again=runfold(other,j)
            for r,b in zip(test,again):
                for k in ('initial','last','stateless','blind_pred','blind_route'):
                    assert np.array_equal(r[k],b[k])
                assert all(np.array_equal(v,b['out'][k]) for k,v in r['out'].items())
        for r in test:
            S=out[r['env'],r['pool']]
            w=r['w']/2; actual=r['out']['dynamic']==r['y'];blind=r['blind_pred']==r['y']
            assert len(w)>0
            S['n']+=w.sum()
            S['blind_correct']+=w@blind;S['dynamic_correct']+=w@actual
            S['new_info_changes_route']+=w@(r['blind_route']!=r['last'])
            S['repair']+=w@(actual&~blind)
            S['damage']+=w@(~actual&blind)
    return [dict(axis=axis,split=split,condition=env,pool=pool,**{k:round(z,5) for k,z in v.items()}) for (env,pool),v in out.items()]
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=3) as pool:
        data=sum(pool.map(check,product(['LR','OU'],range(5))),[])
    with (P/'runs.csv').open() as f: rows=list(csv.DictReader(f))
    for item in data:
        sel=[r for r in rows if all(str(item[z])==r[z] for z in ['axis','split','condition','pool'])]
        assert len(sel)==2
        assert abs(item['dynamic_correct']-.5*sum(float(t['dynamic']) for t in sel))<1e-4
        assert item['n']==206
        assert abs(item['dynamic_correct']-item['blind_correct']-item['repair']+item['damage'])<1e-4
    save('gate_evidence.csv',data)
    print('Held-out target inversion and row count checks passed.')
    for r in data:
        if r['split']==0: print(r)
