from engine import *
REPS=5
def plans_summary(actions,y,j,rep):
    i=np.arange(len(y));q=actions['plan'];report=[]
    for name,act in actions.items():
        a,b=divmod(LINKS[j,act],2)
        report.append(dict(split=rep,first=ROLE[j],method=name,**{code:int((act==k).sum()) for k,code in enumerate(PATHS)},
           mixed=int((a!=b).sum()),changed_vs_plan=int((act!=q).sum()),**compare(y[i,act],y[i,q])))
    return report
def paired(ts,acts,y,j):
    rec=[];i=np.arange(len(ts))
    for a,b in [('feedback',k) for k in ['plan','evidence','lock','same','late','BB','BR','RB','RR','flip']]+[('evidence','plan'),('plan','same')]:
        u=acts[a];v=acts[b]
        diff=np.array([t.answers[p]!=t.answers[q] for t,p,q in zip(ts,u,v)])
        rec.append(dict(first=ROLE[j],method=a,ref=b,paths_changed=int((u!=v).sum()),
               changed_last=int(((LINKS[j,u]%2)!=(LINKS[j,v]%2)).sum()),different_answers=diff.sum(),
               **compare(y[i,u],y[i,v]),**interval(y[i,u],y[i,v])))
    return rec

def shuffled(ts,m,act,j,reps=3000):
    # Keep all real evidence except for the intermediate score summary used by the second decision.
    x,h,v=stack(ts);n=len(ts);ix=np.arange(n)
    first=LINKS[j,act['plan']]//2
    sig=v[ix,j,first]
    groups=first*4+2*x[:,3].astype(int)+x[:,4].astype(int)
    rng=np.random.default_rng(90701+j)
    out={}
    masks=np.tile(ix,(reps+1,1))
    for g in np.unique(groups):
        ii=ix[groups==g]
        masks[1:,ii]=ii[np.argsort(rng.random((reps,len(ii))),1)]
    z=np.zeros((reps+1,n))
    for f in (0,1):
        ii=ix[first==f];cl=m[j,f];p=path_id(j,f,1);q=path_id(j,f,0)
        vec=cl.beta[:,p]-cl.beta[:,q]
        design=np.c_[x,h[:,j],sig]
        design=np.clip((design-cl.mu)/cl.sd,-5,5)
        width=sig.shape[1]
        base=design[:,:-width]@vec[:-width-1]+vec[-1]
        extra=design[:,-width:]@vec[-width-1:-1]
        z[:,ii]=base[None,ii]+extra[masks[:,ii]]
    routes=path_id(j,first,(z>=0).astype(int))
    assert np.array_equal(routes[0],act['feedback'])
    out['shuffle_feedback']=routes[1:]
    # Keep exact counts of planned B/R and switches in each stratum defined by initial schedule.
    uniform=np.tile(act['feedback'],(reps,1))
    for route in range(4):
        ii=ix[act['plan']==route]
        uniform[:,ii]=act['feedback'][ii][np.argsort(rng.random((reps,len(ii))),1)]
    assert np.all(LINKS[j,uniform]//2==first)
    assert all(np.all((uniform==k).sum(1)==(act['feedback']==k).sum()) for k in range(4))
    out['match_switch_count']=uniform
    return out
def evaluate_shuffled(arms,y,j,acts):
    sid=np.arange(len(y));real=y[sid,acts['feedback']].sum()
    rows=[]
    for kind,rot in arms.items():
        scores=y[sid,rot].sum(1)
        rows.append(dict(first=ROLE[j],perturbation=kind,trials=len(scores),observed=real,avg=rnd(scores.mean()),
           lo=rnd(np.quantile(scores,.025)),hi=rnd(np.quantile(scores,.975)),
           at_least_observed=rnd((scores>=real).mean()),different_routes=rnd((rot!=acts['feedback']).sum(1).mean())))
    return rows

def main():
    w,gw,dev,gd,raw=prep();rs=rows('test')
    assert len({r['id'] for r in rs})==len(rs)==320
    assert not {r['id'] for r in rs}&{r['id'] for r in dev+data('geometry_train')}
    arr=[];development=[];fits=[]
    for rep in range(REPS):
        td,yd,wt=oof(dev,gd,raw,gw,rep);m=fit_models(td,yd,wt)
        fits.append(m)
        development.append(dict(split=rep,**{p:yd[:,k].sum() for k,p in enumerate(PATHS)},
                    any_pure=yd[:,[0,3]].any(1).sum(),any_path=yd.any(1).sum(),
                    only_mixed=(yd.any(1)&~yd[:,[0,3]].any(1)).sum(),any_disagreement=(yd.any(1)&~yd.all(1)).sum()))
    save('dev',development)
    # Live execution without the counterfactual table. Log actions before any test label is loaded.
    live=[];actual={}
    for j in [0,1]:
        for name in ['plan','same','lock','evidence','feedback','flip']:
            for i,r in enumerate(rs):
                trace=[]
                k,c,yhat=play(r,w,gw,fits[0],j,name,trace)
                actual[j,name,i]=(k,c,yhat)
                live.append(dict(key=r['key'],first=ROLE[j],method=name,route=PATHS[k],intermediate=pair(c),
                                 final=pair(yhat),trace=' '.join(trace)))
    save('live',live)
    ts=[potential(r,w,gw) for r in rs]
    for rep,m in enumerate(fits):
        arr.append([policies(m,ts,j) for j in (0,1)])
    for (j,k,i),(route,c,pred) in actual.items():
        assert arr[0][j][k][i]==route and ts[i].answers[route]==pred
        assert c==ts[i].intermediate[j][LINKS[j,route]//2]
    null=[shuffled(ts,fits[0],arr[0][j],j) for j in (0,1)]
    sched=[]
    for j in [0,1]:
        for i,r in enumerate(rs):
            sched.append(dict(key=r['key'],first=ROLE[j],**{key:PATHS[v[i]] for key,v in arr[0][j].items() if key not in PATHS}))
    save('schedule',sched)
    gold=labels('test',rs)
    y=judge(ts,gold);ix=np.arange(len(ts));assert y[:,3].sum()==125 # V7 also gated B by gap even after removing R, unlike pure BB here.
    outcomes=[];pairs=[];ceil=[];random=[];events=[];causes=[];cases=[]
    seen=np.array([any(v in g for v in t.final_pool) for t,g in zip(ts,gold)])
    pure=y[:,[0,3]].any(1);mix=y[:,[1,2]].any(1);win=y.any(1)
    for rep,decisions in enumerate(arr):
        for j,methods in enumerate(decisions):outcomes.extend(plans_summary(methods,y,j,rep))
    for i,(r,t,g) in enumerate(zip(rs,ts,gold)):
        cases.append(dict(key=r['key'],image=r['id'],subject=r['names'][0],relation=r['predicates'][0],object=r['names'][1],
               attrs=json.dumps(r['attrs']),B=pair(r['B'][0]),R=pair(r['R'][0]),gold='|'.join(pair(z) for z in sorted(g)),
               **{p:pair(z) for p,z in zip(PATHS,t.answers)},hit=''.join(str(int(v)) for v in y[i]),
               only_mixed=int(mix[i] and not pure[i]),pool=t.sizes[2],covered=int(seen[i])))
    for j in [0,1]:
        act=arr[0][j]
        pairs.extend(paired(ts,act,y,j))
        random.extend(evaluate_shuffled(null[j],y,j,act))
        plan=act['plan'];real=act['feedback'];early=LINKS[j,plan]//2
        available=y[ix,path_id(j,early,0)]|y[ix,path_id(j,early,1)]
        for name,bucket in [('covered',seen),('pure',pure),('mixed',mix),('either',win),('only_mixed',mix&~pure),
                 ('only_pure',pure&~mix),('fixed_first',available),('first_blocks_all',win&~available),
                 ('second_fix_possible',available&~y[ix,plan]),('second_fix_realised',y[ix,real]&~y[ix,plan])]:
            ceil.append(dict(first=ROLE[j],event=name,count=bucket.sum()))
        for i,(r,t) in enumerate(zip(rs,ts)):
            k=plan[i];p=real[i];u=act['evidence'][i];v=act['flip'][i]
            e=int(early[i])
            typ='same_plan' if k==p else ('fix' if y[i,p] and not y[i,k] else 'harm' if y[i,k] and not y[i,p] else
                          'same_pair' if t.answers[k]==t.answers[p] else 'other')
            events.append(dict(key=r['key'],first=ROLE[j],initial=PATHS[k],intermediate=pair(t.intermediate[j][e]),
                new_column_only=PATHS[u],final_route=PATHS[p],planned_answer=pair(t.answers[k]),answer=pair(t.answers[p]),
                plan_ok=int(y[i,k]),evidence_ok=int(y[i,u]),ok=int(y[i,p]),type=typ,
                feedback_changed=int(p!=u),alternative_first=PATHS[v],alternative_answer=pair(t.answers[v]),
                alternative_ok=int(y[i,v]),mixed_required=int(mix[i] and not pure[i])))
        # 2x2 intervention on this very same question, using its first-stage decision with the second forced.
        for name,pop in [('all',np.ones(len(y),bool)),('source_disagrees',np.array([displayed(r)[0]!=displayed(r)[1] for r in rs])),
                      ('only_mixed',mix&~pure),('can_recover_second',available&~y[ix,plan]),
                      ('changed_second',real!=plan),('evidence_and_feedback_differ',real!=act['evidence'])]:
            causes.append(dict(first=ROLE[j],subset=name,n=pop.sum(),**{k:int(y[ix,v][pop].sum()) for k,v in act.items()}))
    save('results',outcomes);save('contrasts',pairs);save('ceilings',ceil);save('random',random)
    save('events',events);save('subsets',causes);save('cases',cases)
    print('Live vs replay matched',len(live),'decisions.')
    print('Coverage',seen.sum(),'pure',pure.sum(),'mix only',(mix&~pure).sum())
    for j in [0,1]:print(ROLE[j],[(q,int(y[ix,k].sum())) for q,k in arr[0][j].items()])
if __name__=='__main__':main()
