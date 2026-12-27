"""Apply the frozen single-edge router to adjacent projections of cached three-entity queries."""
from experiment import *

def edges(record):
    for i in (0,1):
        restrict=slice(i,i+2)
        yield dict(key=record['key']+'-'+str(i),id=record['id'],boxes=record['boxes'],
             names=record['names'][restrict],attrs=record['attrs'][restrict],
             predicates=[record['predicates'][i]],cols=record['cols'][restrict],
             **{k:[record[k][0][restrict],record[k][1]] for k in SRC})
def solve_chain(q,p1,p2):
    (a,b),z1=p1;(c,d),z2=p2
    raw=(a,b,d) if b==c else None
    opts=[]
    for (x,y),first in z1.items():
        for (middle,v),second in z2.items():
            if middle==y:
                z=(x,y,v)
                opts.append((-float(first+second),tuple(tuple(q['boxes'][k]) for k in z),z))
    # Original proposals are always in both pools, so the fallback is never required.
    assert opts
    return (a,b),(c,d),raw,min(opts)[2]
def make_edges(q,w,gw,j,model):
    by_edge=[]
    for r in edges(q):
        o,bank,cols=open_first(r,j,gw);act,_=model.choose(o)
        cols[1-j]=bank.open(1-j)
        pool,z=common(bank.q,cols,w,gw)
        menu=[]
        for bit in (0,1):
            p,values=terminal(bank.q,z,pool,w,j,bit)
            menu.append((p,dict(zip(pool,values))))
        action,y=play(r,w,gw,j,model)
        assert (action,y)==(act['control'],menu[action][0])
        by_edge.append((act,menu))
    first,second=by_edge
    schedules={n:(first[0][n],second[0][n]) for n in METHODS}
    schedules.update(fixed_BR=(0,1),fixed_RB=(1,0))
    all_paths={(a,b):solve_chain(q,first[1][a],second[1][b]) for a in (0,1) for b in (0,1)}
    results={n:all_paths[route] for n,route in schedules.items()}
    return schedules,results
def main():
    for line in (P/'chain.sha256').read_text().splitlines():
        h,key=line.split();assert hashlib.sha256((P/key).read_bytes()).hexdigest()==h
    w,gw,dev,gd,raw=prep()
    systems,_=fit_both(dev,gd,raw,gw,panels(dev,gw),np.arange(len(dev)),0)
    frozen=json.loads((P/'weights.json').read_text())
    assert np.array_equal(w,frozen['terminal']) and np.array_equal(gw,frozen['geometry'])
    for j in [0,1]:
        m=systems[j].control;saved=frozen[ROLE[j]]
        for k in ['theta','beta']:assert np.array_equal(getattr(m,k),saved[k])
        assert np.array_equal(m.xstat,saved['xstats']) and np.array_equal(m.zstat,saved['zstats'])
    rs=data('chain');seen={r['id'] for r in rows('test')}
    overlap=np.array([r['id'] in seen for r in rs])
    assert len(rs)==len({r['id'] for r in rs})==99 and overlap.sum()==51
    assert not {r['id'] for r in rs}&{r['id'] for r in dev+data('geometry_train')}
    logs=[];all_runs=[]
    for j in [0,1]:
        trials=[]
        for r,common_image in zip(rs,overlap):
            choices,arm=make_edges(r,w,gw,j,systems[j])
            trials.append(arm)
            for method,(left,right,direct,joined) in arm.items():
                logs.append(dict(key=r['key'],image=r['id'],same_image=int(common_image),
                    first=ROLE[j],method=method,route=''.join(SRC[v] for v in choices[method]),
                    left=pair(left),right=pair(right),direct=pair(direct) if direct else '',joined=pair(joined)))
        all_runs.append(trials)
    save('chain_predictions',logs)
    gold=labels('chain',rs);out=[];pairs=[];detail=[];ceil=[]
    for j,trials in enumerate(all_runs):
        answers={}
        for method in trials[0]:
            results=[]
            for r,t,g in zip(rs,trials,gold):
                left,right,raw0,joined=t[method]
                lp=left in {a[:2] for a in g};rp=right in {a[1:] for a in g}
                results.append([lp,rp,raw0 is not None,raw0 in g,joined in g])
                if method=='control':
                    detail.append(dict(key=r['key'],image=r['id'],first=ROLE[j],names='|'.join(r['names']),
                            predicates='|'.join(r['predicates']),gold='|'.join(pair(p) for p in sorted(g)),
                            left=pair(left),right=pair(right),agreed=int(raw0 is not None),
                            direct=int(raw0 in g),joined_output=pair(joined),joined=int(joined in g)))
            answers[method]=np.array(results)
        for label,keep in [('all',np.ones(99,bool)),('disjoint',~overlap),('overlap',overlap)]:
            hdr=dict(group=label,n=keep.sum(),first=ROLE[j])
            for k,block in answers.items():
                left,right,agreed,strict,joint=block[keep].T
                out.append(dict(**hdr,method=k,edges=left.sum()+right.sum(),left=left.sum(),right=right.sum(),
                    both_edges=(left&right).sum(),agree=agreed.sum(),direct=strict.sum(),joined=joint.sum(),
                    fix=(joint&~strict).sum(),harm=(strict&~joint).sum(),repairs_from_disagreement=(joint&~agreed).sum()))
                if k=='control':continue
                for a,name in [(3,'direct'),(4,'joined')]:
                    x,y=answers['control'][keep,a],block[keep,a]
                    pairs.append(dict(**hdr,scoring=name,ref=k,**compare(x,y),**interval(x,y)))
            four=np.stack([answers[k][keep] for k in ['fixed_B','fixed_BR','fixed_RB','fixed_R']])
            one=np.any(four,axis=0)
            ceil.append(dict(**hdr,possible_edges=one[:,:2].sum(),possible_direct=one[:,3].sum(),possible_joined=one[:,4].sum(),
                  either=(one[:,3]|one[:,4]).sum()))
    save('chain_summary',out);save('chain_comparisons',pairs);save('chain_cases',detail);save('chain_ceiling',ceil)
    print('198 edge projections, both orders. Frozen scores and chosen single-branch replay checked.')
if __name__=='__main__':main()
