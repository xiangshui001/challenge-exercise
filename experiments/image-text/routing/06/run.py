from model import *
from scipy.stats import rankdata,binomtest
BUDGETS=(80,160,240,320)
def tie_order(rs):
    return np.array([int(hashlib.sha256(('reopen-v6-'+q['key']).encode()).hexdigest()[:13],16) for q in rs])
def take(score,k,ties):
    idx=np.lexsort((ties,-np.asarray(score)))
    mask=np.zeros(len(score),bool);mask[idx[:k]]=True
    return mask
def endpoint(scores,ties):
    x,y=scores.T
    return np.where(x==y,1+ties%2,np.where(x>y,1,2))
def level1(rs,before,after):
    ties=tie_order(rs);n=len(rs)
    side=endpoint(after['miss'],ties);blind=endpoint(before['miss'],ties)
    gap=-np.array([max(r['B'][1],r['R'][1]) for r in rs])
    conflict=np.array([sum(x!=y for x,y in zip(*displayed(r))) for r in rs],float)
    risk={'low_margin':gap,'disagreement':conflict,'before':before['risk'],'after':after['risk']}
    all_plans={}
    for k in BUDGETS:
        def one(score,pick):return pick*take(score,k,ties)
        def two(score):return 3*take(score,k//2,ties)
        active=after['risk'];pre=before['risk']
        plans=dict(locked=one(pre,blind),after=one(active,side),select_only=one(active,blind),side_only=one(pre,side),
             low_margin=one(gap,side),fixed_S=one(active,1),fixed_O=one(active,2),
             other_side=one(active,3-side),rescue=one(after['rescue'].max(1),endpoint(after['rescue'],ties)),
             gain=one(after['gain'].max(1),endpoint(after['gain'],ties)),risk_both=two(active),rescue_both=two(after['deep']),
             gain_both=two(after['deepgain']))
        for name,v in plans.items():
            assert (v>0).sum()+(v==3).sum()==k
            all_plans[k,name]=v
    return risk,all_plans,side
def paired(a,b):
    fix=int((a&~b).sum());harm=int((~a&b).sum())
    return dict(best=int(a.sum()),comparison=int(b.sum()),fix=fix,harm=harm,net=fix-harm,
                exact_p=round(binomtest(fix,fix+harm).pvalue,6) if fix+harm else 1.)
def calculate():
    w,gw,models=fit_models()
    rs=rows('test');n=len(rs);ties=tie_order(rs)
    ids={r['id'] for r in rs}
    assert len(ids)==n==320 and not ids&{r['id'] for r in data('dev')+data('geometry_train')}
    old=evaluate_signals(rs,gw,models,False);new=evaluate_signals(rs,gw,models,True)
    risk,plans,side=level1(rs,old,new)
    # For the sequential experiment, score just the first requested column before allocating a second.
    first=[score(*view(r,j),j,w,gw) for r,j in zip(rs,side)]
    signals={}
    for update in (False,True):
        d=second(rs,gw,models,side,first,update)
        for k,sig in d.items():
            name=('post_' if update else 'pre_')+k
            signals[name]=sig
            plans[480,name]=np.where(take(sig,160,ties),3,side)
    plans[0,'none']=np.zeros(n,int)
    plans[640,'both']=np.full(n,3,int)
    # The complete counterfactual audit is downstream of the decision rules.
    opts=[states(q,w,gw) for q in rs]
    s='\n'.join(q['key']+'|'+pair(v[0].choice)+'|'+pair(v[3].choice) for q,v in zip(rs,opts))+'\n'
    assert hashlib.sha256(s.encode()).hexdigest()==(P/'previous.sha256').read_text().strip()
    assert all(st.choice==vs[i].choice and st.pool==vs[i].pool for st,vs,i in zip(first,opts,side))
    return rs,opts,old,new,risk,plans,side,signals

def metrics(score,y,ties):
    rank=np.lexsort((ties,-score));seq=y[rank]
    n=y.sum();m=len(y)-n
    return dict(n=len(y),positive=n,auc=round((rankdata(score)[y].sum()-n*(n+1)/2)/(m*n),5),
       ap=round((seq*np.cumsum(seq)/np.arange(1,len(seq)+1)).sum()/n,5),top_half=int(seq[:len(y)//2].sum()))
def summarise(rs,opts,old,new,risk,plans,side,signals):
    g=labels('test',rs);n=len(rs);idx=np.arange(n)
    covered=np.array([[v.covers(t) for v in ss] for ss,t in zip(opts,g)])
    ok=np.array([[v.choice in t for v in ss] for ss,t in zip(opts,g)])
    y=~covered[:,0];same=np.array([len(v[0].pool)==1 for v in opts])
    size=np.array([[len(v.pool) for v in vs] for vs in opts])
    ties=tie_order(rs)
    assert y.sum()==205 and ok[:,0].sum()==103 and ok[:,3].sum()==122
    assert np.all(~covered|covered[:,3:]) and np.all(~ok|covered)
    riskstats=[]
    for label,mask in [('all',np.ones(n,bool)),('agree',same),('different',~same)]:
        for k,sc in risk.items():
            riskstats.append(dict(group=label,model=k,**metrics(sc[mask],y[mask],ties[mask])))
    save('detection',riskstats)
    stats=[];comparisons=[];cases=[];counts=[];curves=[];baselines=[]
    def rate(plan):
        a=ok[idx,plan];b=ok[:,0];expanded=plan>0;newcov=covered[idx,plan]
        return dict(selected=int(expanded.sum()),both=int((plan==3).sum()),S=int((plan==1).sum()),O=int((plan==2).sum()),
                 flagged_missing=int((expanded&y).sum()),new_coverage=int((newcov&y).sum()),
                 solved_new=int((a&y).sum()),fixed_inside=int((a&~b&~y).sum()),fix=int((a&~b).sum()),harm=int((b&~a).sum()),
                 total=int(a.sum()),net=int(a.sum()-b.sum()),pairs_added=int((size[idx,plan]-size[:,0]).sum()))
    for (k,name),plan in plans.items():
        stats.append(dict(budget=k,policy=name,**rate(plan)))
        if k in (160,480):
            for i,q in enumerate(rs):
                z=plan[i];state=opts[i][z]
                cases.append(dict(key=q['key'],budget=k,policy=name,action=MODES[z],first=MODES[side[i]] if k==480 else '',
                    new_cov=int(y[i] and covered[i,z]),choice=pair(state.choice),ok=int(ok[i,z]),delta=int(ok[i,z])-int(ok[i,0])))
    save('budgets',stats);save('actions',cases)
    for k in (*BUDGETS,480):
        pairs=[('after',c) for c in ('locked','select_only','side_only','low_margin','fixed_S','fixed_O','other_side','rescue','gain','risk_both')]
        if k==480:pairs=[('post_'+c,'pre_'+c) for c in ('residual','continue_cov','continue_gain')]
        for left,right in pairs:
            u=plans[k,left];v=plans[k,right]
            a=ok[idx,u];b=ok[idx,v]
            comparisons.append(dict(budget=k,policy=left,ref=right,change_actions=(u!=v).sum(),
                cov_net=int(covered[idx,u].sum()-covered[idx,v].sum()),**paired(a,b)))
    save('paired',comparisons)
    for name,mask in [('all',y),('agree',same&y),('different',~same&y)]:
        sub=covered[mask]
        counts.append(dict(group=name,missing=int(mask.sum()),only_S=int((sub[:,1]&~sub[:,2]).sum()),
            only_O=int((sub[:,2]&~sub[:,1]).sum()),either=int((sub[:,1]&sub[:,2]).sum()),
            need_both=int((~sub[:,1]&~sub[:,2]&sub[:,3]).sum()),no_recovery=int((~sub[:,3]).sum()),
            full_correct=ok[mask,3].sum()))
    save('opportunity',counts)
    unique=y&(covered[:,1]^covered[:,2])
    available=y&(covered[:,1]|covered[:,2])
    controls={'before':endpoint(old['miss'],ties),'after':side,'opposite':3-side,'rescue':endpoint(new['rescue'],ties),
             'gain':endpoint(new['gain'],ties),'always_S':np.ones(n,int),'always_O':np.full(n,2,int)}
    for name,sel in controls.items():
        baselines.append(dict(name=name,one_possible=available.sum(),one_unique=unique.sum(),chosen_correct=covered[idx,sel][unique].sum(),
             only_S_hit=(unique&covered[:,1]&(sel==1)).sum(),only_O_hit=(unique&covered[:,2]&(sel==2)).sum(),
             unique_selected_at_160=(unique&(plans[160,'after']>0)).sum(),
             unique_hit_at_160=(unique&covered[idx,sel]&(plans[160,'after']>0)).sum()))
    save('direction',baselines)
    for k,v in risk.items():
        order=np.lexsort((ties,-v))
        for count in range(n+1):
            pick=order[:count]
            curves.append(dict(model=k,count=count,missing=y[pick].sum(),beneficial=(y&covered[idx,side])[pick].sum(),
                       fixes=(ok[idx,side]&~ok[:,0])[pick].sum(),harm=(~ok[idx,side]&ok[:,0])[pick].sum()))
    save('risk_curve',curves)
    ledger=[]
    for i,q in enumerate(rs):
        row=dict(key=q['key'],image=q['id'],subject=q['names'][0],relation=q['predicates'][0],object=q['names'][1],
              gold='|'.join(pair(z) for z in sorted(g[i])),agree=int(same[i]),missing=int(y[i]),
              before=round(old['risk'][i],7),after=round(new['risk'][i],7),side_before=MODES[controls['before'][i]],
              side_after=MODES[side[i]],chosen160=MODES[plans[160,'after'][i]],
              **{m:pair(opts[i][j].choice) for j,m in enumerate(MODES)},
              **{'cover_'+m:int(covered[i,j]) for j,m in enumerate(MODES)},**{'ok_'+m:int(ok[i,j]) for j,m in enumerate(MODES)},
              **{'n_'+m:int(size[i,j]) for j,m in enumerate(MODES)})
        ledger.append(row)
    save('cases',ledger)
    # Randomized controls with identical search budgets. Randomness affects schedules, not scores.
    rand=np.random.default_rng(2606);nrep=10000
    order=np.argsort(rand.random((nrep,n)),axis=1)
    rside=rand.integers(1,3,size=(nrep,n),dtype=np.int8)
    def dist(k,rule,actions):
        out=ok[idx,actions].sum(1);inc=(y&covered[idx,actions]).sum(1)
        return dict(budget=k,policy=rule,mean_score=round(out.mean(),4),low=np.quantile(out,.025),high=np.quantile(out,.975),
              mean_new=round(inc.mean(),4),mean_missing=round(((actions>0)&y).sum(1).mean(),4))
    stats=[]
    for k in BUDGETS:
        pick=order<k
        stats.extend([dist(k,'random_both_decisions',rside*pick),dist(k,'random_items',side*pick),
            dist(k,'random_roles',rside*(plans[k,'after']>0)),dist(k,'random_deep',3*(order<k//2))])
    stats.append(dist(480,'random_second',np.where(order<160,3,side)))
    save('randomized',stats)
    for name in ['detection','opportunity','direction']:
        print((P/(name+'.csv')).read_text())
    print('\n'.join(a for a in (P/'budgets.csv').read_text().splitlines() if a.split(',')[0] in ['budget','160','480']))
if __name__=='__main__':summarise(*calculate())
