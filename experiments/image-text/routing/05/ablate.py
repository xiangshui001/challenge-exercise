"""Post-hoc same-pool comparison of the geometry sources and their components."""
from position import *
from scipy.stats import binomtest
def label(z):
    return tuple(map(int,z.split('-')))
def summarize(tag,b,a,g):
    c=np.array([q in s for q,s in zip(a,g)])
    d=np.array([q in s for q,s in zip(b,g)])
    s=int((c&~d).sum());f=int((d&~c).sum())
    delta=c.astype(int)-d.astype(int)
    draws=np.random.default_rng(7812).choice(delta,(20000,len(g))).mean(1)*100
    p=binomtest(s,s+f).pvalue if s+f else 1.
    return dict(pair=tag,n=len(g),before=d.sum(),after=c.sum(),changed=sum(x!=y for x,y in zip(a,b)),
             fix=s,harm=f,net=s-f,p=round(p,6),low=round(np.quantile(draws,.025),5),high=round(np.quantile(draws,.975),5))
def ablate():
    z,y,q=examples(load('geometry_train'))
    def fit_small(idx):
        x=z[:,idx]
        scale=np.maximum(.01,np.sqrt(np.average(x*x,0,weights=q)))
        work=x/scale
        def loss(w):
            score=work@w
            return q@np.logaddexp(0.,-score)+2.5*(w@w),work.T@(-q*expit(-score))+5*w
        sol=minimize(loss,np.zeros(x.shape[1]),method='L-BFGS-B',jac=True,options={'ftol':1.e-12,'maxiter':300})
        assert sol.success
        result=np.zeros(z.shape[1]);result[idx]=sol.x/scale
        return result
    variants={'relative_size':list(range(4,8)),'center':list(range(4))+[13],'overlap':list(range(8,13)),
          'center_overlap':list(range(4))+list(range(8,14)),'full':list(range(14))}
    weights={n:fit_small(idx) for n,idx in variants.items()}
    beta=frozen_weights()
    cases=load('test');coords=load('test_boxes')
    preds={k:[] for k in variants}
    for row,box in zip(cases,coords):
        for key,w in weights.items():
            opts,_=score_pool(row,box['boxes'],beta,w,lambda _:w)
            preds[key].append(opts['top5','shared'])
    previous=csv_read('expanded_cases')
    assert [r['id'] for r in previous]==[r['id'] for r in cases]
    assert preds['full']==[label(t['top5_shared']) for t in previous]
    add=lambda k:[label(t[k]) for t in previous]
    fused=add('top5_base');old=add('first')
    rel=add('top5_relation')
    conditional=[x if t['reopen']=='1' else y for t,x,y in zip(previous,preds['full'],old)]
    all_memory=[(tuple(r['B'][0]),tuple(r['R'][0])) for r in cases]
    g=labels('test',cases)
    stats=[summarize('base_to_'+k,fused,v,g) for k,v in preds.items()]
    stats.extend([summarize('base_to_relation',fused,rel,g),
                  summarize('full_to_relation',preds['full'],rel,g),
                  summarize('verify_to_full',old,preds['full'],g),
                  summarize('verify_to_trigger',old,conditional,g),
                  summarize('trigger_to_full',conditional,preds['full'],g),
                  summarize('two_to_open_shared',add('two_shared'),preds['full'],g)])
    write_cases=[];by=[]
    for i,row in enumerate(cases):
        a,b=all_memory[i]
        r=dict(key=row['key'],image=row['id'],agree=int(a==b),both_wrong=int(a not in g[i] and b not in g[i]),
             first=pretty(old[i]),base=pretty(fused[i]),**{k:pretty(preds[k][i]) for k in variants},trigger=pretty(conditional[i]),
             gold='|'.join(pretty(p) for p in sorted(g[i])))
        write_cases.append(r)
    for name,mask in [('agree',[a==b for a,b in all_memory]),('disagree',[a!=b for a,b in all_memory]),
              ('neither',[a not in t and b not in t for (a,b),t in zip(all_memory,g)]),
              ('solvable',[a in t or b in t for (a,b),t in zip(all_memory,g)]),
              ('reopen',[r['reopen']=='1' for r in previous]),('stop',[r['reopen']=='0' for r in previous])]:
        n=sum(mask)
        sub=lambda v:[t for t,h in zip(v,mask) if h]
        row=dict(group=name,n=n)
        for key,v in [('verify',old),('base',fused),('full',preds['full']),('trigger',conditional),('relation',rel)]:
            row[key]=sum(k in t for k,t in zip(sub(v),sub(g)))
        by.append(row)
    save('position_pairs',stats);save('subgroups',by);save('ablation_cases',write_cases)
    for k in ('position_pairs','subgroups'):print((P/(k+'.csv')).read_text())
if __name__=='__main__':ablate()
