from value import *
from scipy.stats import binomtest,rankdata

def rnd(x):return round(float(x),6)
def compare(now,was):
    plus=int((now&~was).sum());minus=int((was&~now).sum())
    p=binomtest(plus,plus+minus).pvalue if plus+minus else 1.
    return dict(fix=plus,harm=minus,net=plus-minus,score=int(now.sum()),reference=int(was.sum()),p_paired=rnd(p))
def profile(p,delta):
    p=np.asarray(p);y=np.eye(3)[delta+1]
    out=dict(n=len(delta),true_repair=int(y[:,2].sum()),true_harm=int(y[:,0].sum()),pred_repair=rnd(p[:,2].sum()),
             pred_harm=rnd(p[:,0].sum()),brier=rnd(((y-p)**2).sum(1).mean()),
             logloss=rnd(-np.log(p[np.arange(len(p)),delta+1]).mean()))
    for j,l in [(2,'repair'),(0,'harm')]:
        positive=y[:,j]==1;n=positive.sum()
        out['auc_'+l]=rnd((rankdata(p[:,j])[positive].sum()-n*(n+1)/2)/(n*(len(p)-n))) if n and n!=len(p) else ''
    return out
def measure(actions,correct,size,cost=0.,ref=None):
    n=len(actions);idx=np.arange(n)
    if ref is None:ref=np.zeros(n,int)
    c=correct[idx,actions];old=correct[idx,ref]
    spent=int(READS[actions].sum())
    return dict(none=int((actions==0).sum()),S=int((actions==1).sum()),O=int((actions==2).sum()),both=int((actions==3).sum()),
        reads=spent,new_pairs=int((size[idx,actions]-size[:,0]).sum()),**compare(c,old),utility=rnd(c.sum()-cost*spent))
def interval(u,v):
    changes=u.astype(int)-v.astype(int);n=len(v)
    sims=np.random.default_rng(37497).choice(changes,(20000,n)).mean(1)*100
    lo,hi=np.quantile(sims,[.025,.975])
    return dict(delta_pp=rnd(changes.mean()*100),low=rnd(lo),high=rnd(hi))
def random_select(train,goal,k):
    # Sampling without replacement. Draws do not influence any trained score.
    delta=goal.astype(int)-train.astype(int)
    vals=np.array([np.sum(delta[p[:k]]) for p in permutations])
    return dict(random_mean=rnd(train.sum()+vals.mean()),random_low=rnd(train.sum()+np.quantile(vals,.025)),
            random_high=rnd(train.sum()+np.quantile(vals,.975)))
def transitions(rs,obs,ys,gold,sig,post):
    idx=np.arange(len(rs));first=sig['first']
    g0=ys[:,0];g1=ys[idx,first];g2=ys[:,3]
    path=[];examples=[]
    from itertools import product
    for a,b,c in product([0,1],repeat=3):
        m=(g0==a)&(g1==b)&(g2==c)
        path.append(dict(initial=a,first=b,both=c,count=m.sum(),avg_second_value=rnd(net(post['post'])[m].mean()) if m.any() else ''))
    for i,r in enumerate(rs):
        examples.append(dict(key=r['key'],image=r['id'],subject=r['names'][0],relation=r['predicates'][0],object=r['names'][1],
            attr=json.dumps(r['attrs'],ensure_ascii=False),gold='|'.join(pair(z) for z in sorted(gold[i])),
            first=MODES[first[i]],**{m:pair(s.choice) for m,s in zip(MODES,obs[i])},
            **{'ok_'+m:int(z) for m,z in zip(MODES,ys[i])},risk=rnd(sig['risk'][i]),
            est_repair=rnd(sig['estimate'][i,2]),est_damage=rnd(sig['estimate'][i,0]),value_both=rnd(net(sig['estimate'][i])),
            value_pre=rnd(net(sig['pre'][i,first[i]-1])),value_post=rnd(net(post['post'][i])),
            trace=''.join(str(int(v)) for v in (g0[i],g1[i],g2[i]))))
    save('paths',path);save('cases',examples)

def main():
    global permutations
    rs=rows('test');n=len(rs);idx=np.arange(n)
    check={r['id'] for r in rs}
    assert len(check)==len(rs)==320 and not check&{r['id'] for r in rows('dev')+data('geometry_train')}
    logs=[];results=[]
    for rep in range(5):
        w,gw,ms,nobs=train(rep)
        logs+=nobs
        results.append(decide(rs,w,gw,ms))
    sig,post,plans,online,seq,split=results[0];f=sig['first']
    assert all(np.array_equal(r[0]['first'],f) for r in results)
    obs=outcomes(rs,w,gw,f)
    # No inference function has access to test gold. Freeze and serialize chosen schedules first.
    save('dev_targets',logs)
    choices=[]
    for i,r in enumerate(rs):
        choices.append(dict(key=r['key'],**{'fixed_'+name:MODES[z[i]] for (name,k),z in plans.items() if k==80},
            **{'auto_'+name:MODES[z[i]] for (c,name),z in online.items() if c==.025},
            **{'second_'+name:MODES[z[i]] for name,z in seq.items()},
            **{'auto_second_'+name:MODES[z[i]] for (c,name),z in split.items() if c==.025}))
    save('schedules',choices)
    gd=labels('test',rs)
    ys=np.array([[s.choice in g for s in state] for state,g in zip(obs,gd)])
    sizes=np.array([[len(s.pool) for s in state] for state in obs])
    assert ys[:,0].sum()==103 and ys[:,3].sum()==122
    permutations=np.argsort(np.random.default_rng(87514).random((10000,n)),axis=1)
    score=lambda act:ys[idx,act]
    g0=ys[:,0];g1=score(f);g2=ys[:,3]
    transitions(rs,obs,ys,gd,sig,post)
    p=sig['estimate'];u=net(p);dif=g2.astype(int)-g0
    nextdiff=g2.astype(int)-g1
    before=sig['pre'][idx,f-1];after=post['post']
    eval_rows=[]
    for name,y,z in [('double',p,dif),('second_pre',before,nextdiff),('second_post',after,nextdiff),
        ('S',sig['one'][:,0],ys[:,1].astype(int)-g0),('O',sig['one'][:,1],ys[:,2].astype(int)-g0)]:
        eval_rows.append(dict(task=name,group='all',**profile(y,z)))
        order=np.lexsort((sig['ties'],-net(y)))
        for j,ids in enumerate(np.array_split(order,4)):
            eval_rows.append(dict(task=name,group='Q'+str(j+1),**profile(y[ids],z[ids])))
    save('calibration',eval_rows)
    fixed=[];comparisons=[]
    for k in COUNTS:
        random=random_select(g0,g2,k)
        for name in ('net','risk','repair','ridge','gap'):
            actions=plans[name,k];vis=actions>0
            fixed.append(dict(k=k,policy=name,**measure(actions,ys,sizes),
               pred_repair=rnd(p[vis,2].sum()),pred_harm=rnd(p[vis,0].sum()),**random))
            if name!='net':
                l=score(plans['net',k]);r=score(actions)
                comparisons.append(dict(stage='double',k=k,model='net',ref=name,changed=int((plans['net',k]!=actions).sum()),
                    **compare(l,r),**interval(l,r)))
    save('fixed_budget',fixed)
    stop=[];conditional=[];second=[]
    for (cost,name),v in online.items():
        stop.append(dict(cost=cost,policy=name,**measure(v,ys,sizes,cost)))
    save('stopping',stop)
    for name,v in seq.items():
        second.append(dict(policy=name,**measure(v,ys,sizes,ref=f),**random_select(g1,g2,160)))
        if name!='post':
            l=score(seq['post']);r=score(v)
            comparisons.append(dict(stage='second',k=160,model='post',ref=name,changed=int((seq['post']!=v).sum()),
                                 **compare(l,r),**interval(l,r)))
    save('second_budget',second)
    for (c,name),v in split.items():
        conditional.append(dict(cost=c,policy=name,**measure(v,ys,sizes,c,f)))
    save('second_stop',conditional);save('comparisons',comparisons)
    robust=[]
    for i,(q,b,a,auto,seq1,auto2) in enumerate(results):
        for name,v in [('net80',a['net',80]),('risk80',a['risk',80]),('double',auto[.025,'double']),
             ('revise',auto[.025,'revise']),('plan',auto[.025,'plan']),('post160',seq1['post']),
             ('pre160',seq1['pre']),('post_auto',auto2[.025,'post'])]:
            robust.append(dict(split=i,policy=name,**measure(v,ys,sizes,.025)))
    save('folds',robust)
    print('fitted action scores')
    for fn in ('fixed_budget','stopping','second_budget','second_stop','paths','calibration'):
        print(fn)
        for i,line in enumerate((P/(fn+'.csv')).read_text().splitlines()):
            if i==0 or (fn in ('paths','second_budget') or line.startswith(('80,','0.025,')) or ',all,' in line):
                print(line)
if __name__=='__main__':main()
