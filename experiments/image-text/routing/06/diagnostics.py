from run import *
def au(x,y):
    n=y.sum()
    return (rankdata(x)[y].sum()-n*(n+1)/2)/(n*(len(y)-n))
def simple_rank(r):
    q=Access(r)
    def strength(j,i):
        v=q.local[j][i];return (6-v if v else 0.)
    vals=[[strength(j,i) for j,i in enumerate(pair0)] for pair0 in displayed(q.q)]
    return -max(sum(row) for row in vals)
def conf(scores,y,ref):
    rng=np.random.default_rng(825)
    ix=rng.integers(0,len(y),size=(5000,len(y)))
    yy=y[ix];n=yy.sum(1)
    def dist(s):
        return ((rankdata(s[ix],axis=1)*yy).sum(1)-n*(n+1)/2)/(n*(len(y)-n))
    base=dist(ref);result={}
    for name,score in scores.items():
        u=dist(score)
        lo,hi=np.quantile(u,[.025,.975]);l,h=np.quantile(u-base,[.025,.975])
        result[name]=[round(a,5) for a in (lo,hi,l,h)]
    return result
def within_pairs(x,y,groups):
    a=x[:,None]-x
    ok=(groups[:,None]==groups)&y[:,None]&~y[None,:]
    return round(((a>0)+.5*(a==0))[ok].mean(),5),ok.sum()
def detection(rs,opts,risk,g,ties):
    cov=np.array([[s.covers(t) for s in a] for a,t in zip(opts,g)])
    ok=np.array([[s.choice in t for s in a] for a,t in zip(opts,g)])
    missing=~cov[:,0]
    full=missing&cov[:,3]
    scores={**risk,'more_boxes':np.array([len(r['boxes']) for r in rs],float),
            'weak_names':np.array([simple_rank(r) for r in rs],float)}
    intervals=conf(scores,missing,risk['before']);out=[]
    for name,x in scores.items():
        low,high,lo,hi=intervals[name];same,n=within_pairs(x,missing,scores['more_boxes'])
        out.append(dict(method=name,auc=round(au(x,missing),5),low=low,high=high,vs_before_lo=lo,vs_before_hi=hi,
            box_matched_auc=same,pair_count=n,
            among_missing_find_reachable=round(au(x[missing],full[missing]),5),
            among_missing_find_fixed=round(au(x[missing],ok[missing,3]),5)))
    save('risk_diagnostics',out)
    bins=[]
    for key in ['before','after','weak_names','low_margin']:
        order=np.lexsort((ties,-scores[key]))
        for j,ix in enumerate(np.array_split(order,4)):
            bins.append(dict(method=key,risk_quartile=j+1,n=len(ix),missing=missing[ix].sum(),
                 beyond_pool=(~cov[ix,3]).sum(),reachable=full[ix].sum(),solved_by_full=(missing[ix]&ok[ix,3]).sum(),
                 old_correct=ok[ix,0].sum(),full_correct=ok[ix,3].sum()))
    save('risk_groups',bins)
    print((P/'risk_diagnostics.csv').read_text())
    print('\n'.join((P/'risk_groups.csv').read_text().splitlines()[5:9]))

def key(pair0,q,cols):
    def strength(i):return 6-i if i else 0
    x,y=pair0
    return (-(strength(cols[0][x])+strength(cols[1][y])),hashlib.sha256((q['key']+str(pair0)).encode()).hexdigest())
def permitted(q,cols,action):
    ix=local_ids(q)
    available=[{j for j,r in column.items() if r>0}|ix[k] for k,column in enumerate(cols)]
    return {(a,b) for a in available[0] for b in available[1] if a!=b and
             (action==3 or a not in ix[0] or b not in ix[1])}-set(displayed(q))
def allocate(limit,counts,order):
    cap=np.zeros(len(counts),int)
    while cap.sum()<limit:
        more=order[cap[order]<counts[order]]
        assert len(more)
        cap[more[:limit-cap.sum()]]+=1
    return cap
def bounded(q,cols,allowed,w,gw):
    pool=tuple(sorted(set(displayed(q))|set(allowed)))
    s,o=np.array(pool).T
    a,b=displayed(q)
    code=(s==a[0]).astype(int)+2*(o==a[1])+4*(s==b[0])+8*(o==b[1])
    code+=np.array([16*cols[0][i]+96*cols[1][j] for i,j in pool])
    weights=w.copy()
    if q['R'][1]>q['B'][1]:weights[:6]=0.
    z=E.design(q,{'R':q['R']},code)@weights+G.geom(q['boxes'],s,o)@gw
    winner=min(range(len(pool)),key=lambda k:(-z[k],tuple(q['boxes'][s[k]]),tuple(q['boxes'][o[k]]),k))
    return pool[winner],set(pool),dict(zip(pool,z))
def costs(rs,opts,plans,risk,g,ties):
    w,gw,_=fit_models()
    order=np.lexsort((ties,-risk['after']))
    store=[];logs=[];rng=np.random.default_rng(799);sims=2000
    for k in BUDGETS:
        count={}
        for name in ['after','risk_both']:
            count[name]=np.array([len(v[a].pool)-len(v[0].pool) for v,a in zip(opts,plans[k,name])])
        limit=min(int(a.sum()) for a in count.values())
        for name in count:
            actions=plans[k,name]
            cap=allocate(limit,count[name],order)
            info=[]
            for i,(r,m,t) in enumerate(zip(rs,actions,cap)):
                q,cols=view(r,m)
                extra=sorted(permitted(q,cols,m),key=lambda x:key(x,q,cols))
                assert len(extra)==count[name][i]
                # Capped deterministic decision is made without unavailable scores.
                best,pool,_=bounded(q,cols,extra[:t],w,gw)
                info.append((best,pool,extra,q,cols))
            random_score=np.zeros(sims,int);correct=0;fixed=0;harm=0;added=0
            for i,(best,pool,extra,q,cols) in enumerate(info):
                old=opts[i][0].choice in g[i];new=best in g[i]
                correct+=new;fixed+=int(new and not old);harm+=int(old and not new)
                added+=int(not opts[i][0].covers(g[i]) and bool(g[i]&pool))
                if k==160:
                    logs.append(dict(policy=name,key=q['key'],action=MODES[actions[i]],available=len(extra),
                         allocated=cap[i],guess=pair(best),ok=int(new),old_ok=int(old)))
                if cap[i]==len(extra):
                    assert best==opts[i][actions[i]].choice
                    random_score+=int(new);continue
                full,_,z=bounded(q,cols,extra,w,gw)
                assert full==opts[i][actions[i]].choice
                # Offline random-control replay only. Draw a subset before looking up its scores.
                old_pair=opts[i][0].choice
                def sorting(x):return (-z[x],tuple(q['boxes'][x[0]]),tuple(q['boxes'][x[1]]),x)
                ranked=sorted([old_pair]+extra,key=sorting)
                rank={v:i for i,v in enumerate(ranked)}
                p=rng.random((sims,len(extra))).argsort(1)[:,:cap[i]]
                ranks=np.array([rank[z0] for z0 in extra])[p]
                minimum=np.minimum(rank[old_pair],ranks.min(1)) if cap[i] else np.full(sims,rank[old_pair],int)
                random_score+=np.asarray([x in g[i] for x in ranked],int)[minimum]
            assert cap.sum()==limit
            store.append(dict(budget=k,policy=name,raw_pairs=count[name].sum(),cap=limit,used_cases=(cap>0).sum(),
                   new_coverage=added,correct=correct,fix=fixed,harm=harm,random_pair_order_mean=round(random_score.mean(),4),
                   random_lo=np.quantile(random_score,.025),random_hi=np.quantile(random_score,.975)))
    save('equal_cost',store);save('equal_cost_log',logs)
    print((P/'equal_cost.csv').read_text())

def shuffle(rs,opts,side,plans,signals,g,ties):
    w,gw,models=fit_models()
    n=len(rs);ids=np.arange(n)
    feat=stack_features(rs,gw,True)[1][ids,side-1]
    updates=np.stack([states0[j].extra for states0,j in zip(opts,side)])
    rng=np.random.default_rng(85)
    sims=3000
    ix=np.tile(ids,(sims,1))
    for j in [1,2]:
        mask=side==j
        ix[:,mask]=np.stack([rng.permutation(ids[mask]) for _ in range(sims)])
    out=[]
    for target in ('residual','continue_cov','continue_gain'):
        model=models[True,target];loc=feat.shape[1]
        x=np.c_[feat,updates]
        z=np.clip((x-model.center)/model.scale,-5.,5.)*model.beta[:-1]
        fixed=z[:,:loc].sum(1)+model.beta[-1];dynamic=z[:,loc:].sum(1)
        a=plans[480,'post_'+target]
        assert np.all((a==3)==take(fixed+dynamic,160,ties))
        assigned=np.argsort(-(fixed[None,:]+dynamic[ix]),axis=1,kind='stable')[:,:160]
        primary=np.array([s[j].choice in t for s,j,t in zip(opts,side,g)])
        full=np.array([s[3].choice in t for s,t in zip(opts,g)])
        total=primary.sum()+(full.astype(int)-primary.astype(int))[assigned].sum(1)
        flips=2*(160-(a[assigned]==3).sum(1))
        out.append(dict(target=target,unshuffled=np.where(a==3,full,primary).sum(),mean=round(total.mean(),4),
             lo=np.quantile(total,.025),hi=np.quantile(total,.975),mean_reallocated=round(flips.mean(),3)))
    save('second_shuffle',out);print((P/'second_shuffle.csv').read_text())
if __name__=='__main__':
    rs,opts,old,new,risk,plans,side,signals=calculate()
    g=labels('test',rs);ties=tie_order(rs)
    detection(rs,opts,risk,g,ties)
    costs(rs,opts,plans,risk,g,ties)
    shuffle(rs,opts,side,plans,signals,g,ties)
