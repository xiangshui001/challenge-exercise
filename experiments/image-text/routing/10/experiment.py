"""Fit on the development set; freeze routes and predictions before reading the test labels."""
from controller import *
from types import SimpleNamespace

def panels(rs,gw):
    return [[open_first(r,j,gw)[0] for r in rs] for j in (0,1)]
def subset(seq,indices):return [seq[i] for i in indices]
def fit_both(dev,gd,raw,gw,devobs,ids,rep):
    terminal_targets=oof_terminal(dev,raw,gw,ids,rep);models=[];stats=[]
    for j in (0,1):
        sys,y,t=fit_system(subset(dev,ids),subset(gd,ids),subset(devobs[j],ids),terminal_targets[j],j)
        models.append(sys)
        stats.append(dict(first=ROLE[j],fold_assignment=rep,training_queries=len(ids),
                   better_B=(y==-1).sum(),better_R=(y==1).sum(),unchanged=(y==0).sum(),
                   informative_images=len(set(dev[i]['id'] for i,v in zip(ids,y) if v)),
                   proxy_B=(t==-1).sum(),proxy_R=(t==1).sum(),
                   branch_parameters=len(sys.control.theta),linear_parameters=len(sys.control.beta)))
    return models,stats
def freeze(model_list,w,gw):
    record={'terminal':w.tolist(),'geometry':gw.tolist()}
    for j,m in enumerate(model_list):
        branch=m.control
        record[ROLE[j]]=dict(xstats=[v.tolist() for v in branch.xstat],
                              zstats=[v.tolist() for v in branch.zstat],
                              beta=branch.beta.tolist(),theta=branch.theta.tolist())
    record['temperature']=TEMPERATURE
    (P/'weights.json').write_text(json.dumps(record,indent=2,sort_keys=True)+'\n')
def decode_all(rs,w,gw,m,j):
    log=[];chosen=[]
    for r in rs:
        o,bank,cols=open_first(r,j,gw)
        acts,scores=m.choose(o)
        # Only audit code evaluates counterfactual terminal predictions. Actual play() evaluates one.
        cols[1-j]=bank.open(1-j)
        pool,shared=common(bank.q,cols,w,gw)
        cand=tuple(terminal(bank.q,shared,pool,w,j,b)[0] for b in (0,1))
        assert bank.actual==[j,1-j]
        chosen.append((o,acts,scores,cand))
        log.append(dict(key=r['key'],first=ROLE[j],outcome_B=pair(cand[0]),outcome_R=pair(cand[1]),
                      n_B=len(o.bags[0]),n_R=len(o.bags[1]),**{k:SRC[a] for k,a in acts.items()},
                      **{'score_'+k:rnd(v) for k,v in scores.items()}))
    return chosen,log
def reconstruct(records,rs,gd):
    sources=np.array([[int(p in g) for p in c] for (_,_,_,c),g in zip(records,gd)],bool)
    routes={k:np.array([v[1][k] for v in records]) for k in METHODS};i=np.arange(len(rs))
    return sources,routes,{k:sources[i,act] for k,act in routes.items()}
def grouped_interval(x,y,rs):
    ids=np.array([r['id'] for r in rs]);groups,inv=np.unique(ids,return_inverse=True)
    dif=np.bincount(inv,weights=x.astype(int)-y.astype(int));cnt=np.bincount(inv)
    # Combine equal (gain, question count) clusters without changing the resampling law.
    unique,freq=np.unique(np.c_[dif,cnt],axis=0,return_counts=True)
    dif,cnt=unique.T
    picks=np.random.default_rng(75193).multinomial(len(groups),freq/len(groups),size=20000)
    lo,hi=np.quantile(100*(picks@dif)/(picks@cnt),[.025,.975])
    return dict(delta_pp=rnd((x.mean()-y.mean())*100),lo=rnd(lo),hi=rnd(hi))
def report(records,rs,gd,j,rep,split):
    base,routes,vs=reconstruct(records,rs,gd)
    ranked=base[:,0]!=base[:,1];known=base.all(1);solvable=base.any(1)
    different=np.array([v[3][0]!=v[3][1] for v in records])
    scores=[];pairs=[]
    header=dict(panel=split,assignment=rep,first=ROLE[j])
    for method in METHODS:
        z=vs[method];use=routes[method]
        scores.append(dict(**header,method=method,n=len(rs),act_R=use.sum(),correct=z.sum(),
                both=known.sum(),B_only=(base[:,0]&~base[:,1]).sum(),R_only=(~base[:,0]&base[:,1]).sum(),
                neither=(~solvable).sum(),decisive=ranked.sum(),routed_right=(ranked&z).sum(),ceiling=solvable.sum()))
        if method=='control':continue
        change=routes['control']!=use;out=compare(vs['control'],z)
        if split!='test':out['p']=''
        pairs.append(dict(**header,ref=method,route_changes=change.sum(),answer_changes=(change&different).sum(),
                       **out,**grouped_interval(vs['control'],z,rs)))
    return scores,pairs
def shuffle_pre(rs,records,j,n=3000):
    # Preserve the retrieval summary and original B/R agreement, swap only the learned branch.
    ids=np.arange(len(rs));perm=np.tile(ids,(n,1));rng=np.random.default_rng(9116+j)
    grouping=np.array([int(o.orientation[0])+2*int(o.orientation[1])+4*int(o.h[-1]) for o,_,_,_ in records])
    raw=np.array([v[2]['base'] for v in records]);aux=np.array([v[2]['branch'] for v in records])
    for c in np.unique(grouping):
        k=ids[grouping==c];perm[:,k]=k[np.argsort(rng.random((n,len(k))),axis=1)]
    return (raw[None,:]+aux[perm]>=0).astype(int)
def run():
    w,gw,dev,gd,raw=prep()
    rs=rows('test');ids=np.arange(len(dev))
    assert len(rs)==len({r['id'] for r in rs})==320
    assert not {r['id'] for r in rs}&{r['id'] for r in dev+data('geometry_train')}
    obs=panels(dev,gw);records={};decisions=[];training=[];shuffled=[]
    for rep in range(5):
        systems,stats=fit_both(dev,gd,raw,gw,obs,ids,rep)
        training.extend(stats)
        if rep==0:freeze(systems,w,gw)
        for j in (0,1):
            rec,logs=decode_all(rs,w,gw,systems[j],j)
            records[rep,j]=rec;decisions.extend(dict(assignment=rep,**t) for t in logs)
            if rep==0:
                shuffled.append(shuffle_pre(rs,rec,j))
                for r,z in zip(rs,rec):
                    b,p=play(r,w,gw,j,systems[j]);assert b==z[1]['control'] and p==z[3][b]
    body=''.join('|'.join(row[t] for t in ('first','key','outcome_B','outcome_R','direct'))+'\n'
             for row in decisions if row['assignment']==0)
    assert hashlib.sha256(body.encode()).hexdigest()==(P/'reference.sha256').read_text().strip()
    save('decisions',decisions);save('training',training)
    print('640 primary routes match live runs, frozen downstream possibilities and direct router match round 9.',flush=True)
    outer=E.fold_for(dev,0);outside=[[None]*len(dev) for j in range(2)]
    nested=[];nlog=[]
    for f in range(5):
        tr,valid=ids[outer!=f],ids[outer==f]
        assert not {dev[i]['id'] for i in tr}&{dev[i]['id'] for i in valid}
        decoder=E.fit_decoder(raw,tr)
        systems,stats=fit_both(dev,gd,raw,gw,obs,tr,0)
        nested.extend(dict(outer=f,**t) for t in stats)
        for j in (0,1):
            rec,logs=decode_all(subset(dev,valid),decoder,gw,systems[j],j)
            for i,record in zip(valid,rec):outside[j][i]=record
            nlog.extend(dict(outer=f,**t) for t in logs)
    save('nested_training',nested);save('nested_decisions',nlog)
    gold=labels('test',rs)
    scores=[];contrasts=[];random=[];cases=[]
    for (rep,j),rec in records.items():
        a,b=report(rec,rs,gold,j,rep,'test');scores+=a;contrasts+=b
        if rep:continue
        base,actions,ys=reconstruct(rec,rs,gold)
        random_scores=base[np.arange(len(rs)),shuffled[j]].sum(1)
        random.append(dict(first=ROLE[j],n=len(random_scores),control=ys['control'].sum(),mean=rnd(random_scores.mean()),
               low=rnd(np.quantile(random_scores,.025)),high=rnd(np.quantile(random_scores,.975)),
               fraction_ge=rnd((random_scores>=ys['control'].sum()).mean()),
               mean_rerouted=rnd((shuffled[j]!=actions['control']).sum(1).mean())))
        for i,(q,g,z) in enumerate(zip(rs,gold,rec)):
            o,acts,ss,pred=z
            cases.append(dict(first=ROLE[j],key=q['key'],image=q['id'],subject=q['names'][0],relation=q['predicates'][0],
                object=q['names'][1],attrs=json.dumps(q['attrs']),gold='|'.join(pair(p) for p in sorted(g)),
                B=pair(pred[0]),R=pair(pred[1]),B_good=int(base[i,0]),R_good=int(base[i,1]),
                route=SRC[acts['control']],direct=SRC[acts['direct']],choice=pair(pred[acts['control']]),
                correct=int(ys['control'][i]),diff_direct=int(ys['control'][i])-int(ys['direct'][i]),
                diff_mean=int(ys['control'][i])-int(ys['mean'][i]),
                **{'score_'+k:rnd(v) for k,v in ss.items()}))
    for j in (0,1):
        a,b=report(outside[j],dev,gd,j,0,'nested_dev');scores+=a;contrasts+=b
    save('scores',scores);save('paired',contrasts);save('shuffle',random);save('cases',cases)
    print('Nested evaluation and main tables ready.')
if __name__=='__main__':run()
