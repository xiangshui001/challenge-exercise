"""Exploratory pair-capped and recombination controls added after the primary results."""
from run import *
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
def main():
    rs=rows('test');n=len(rs);ix=np.arange(n)
    w,gw,ms,_=train()
    a,b,plans,auto,seq,split=decide(rs,w,gw,ms)
    f=a['first'];tie=a['ties']
    pre=net(a['pre'][ix,f-1]);post=net(b['post'])
    groups={'both80':([0]*n,{'risk':(a['risk'],plans['risk',80]),'net':(net(a['estimate']),plans['net',80])}),
            'second160':(f,{'pre':(pre,seq['pre']),'post':(post,seq['post'])}),
            'second128':(f,{'pre':(pre,split[.025,'match_pre']),'post':(post,split[.025,'post'])})}
    logs=[];compare_rows=[];pack=[]
    for group,(initial,models) in groups.items():
        keep=[set(score(*view(r,j),j,w,gw).pool) for r,j in zip(rs,initial)]
        first_cost=sum(len(k)-len(set(displayed(r))) for k,r in zip(keep,rs))
        choices={}
        for policy,(signal,act) in models.items():
            # The budget is computed only from the sizes of authorized pools, before scoring new pairs.
            lists=[]
            for i,(r,m) in enumerate(zip(rs,act)):
                q,cols=view(r,m)
                more=permitted(q,cols,m)-keep[i]
                lists.append(sorted(more,key=lambda p:key(p,q,cols)))
            counts=np.array(list(map(len,lists)))
            choices[policy]=lists,counts,np.lexsort((tie,-signal)),act
        limit=min(c.sum() for _,c,_,_ in choices.values())
        for policy,(lists,counts,order,act) in choices.items():
            cap=allocate(limit,counts,order)
            assert cap.sum()==limit
            guesses=[];trace=[]
            for i,(r,m,k) in enumerate(zip(rs,act,cap)):
                q,cols=view(r,m)
                chosen,pool,_=bounded(q,cols,keep[i]|set(lists[i][:k]),w,gw)
                assert len(pool)==len(keep[i])+k
                guesses.append(chosen)
                trace.append(dict(group=group,policy=policy,key=r['key'],action=MODES[m],
                   available=counts[i],quota=k,guess=pair(chosen)))
            pack.append((group,policy,int(READS[act].sum()),first_cost,limit,counts.sum(),guesses,trace))
    # Cross the original endpoints locally, without seeing any extra ranks.
    local=[score(*view(r,0),3,w,gw) for r in rs]
    obs=outcomes(rs,w,gw,f)
    gold=labels('test',rs)
    y=np.array([[s.choice in g for s in row] for row,g in zip(obs,gold)])
    scores={}
    for group,policy,reads,start,quota,possible,guesses,trace in pack:
        now=np.array([v in g for v,g in zip(guesses,gold)])
        for line,ok in zip(trace,now):
            logs.append(dict(**line,ok=int(ok)))
        scores[group,policy]=now
        compare_rows.append(dict(group=group,policy=policy,reads=reads,prior_pairs=start,
                uncapped=start+possible,capped=start+quota,**compare(now,y[:,0])))
    save('cap_cases',logs);save('cap_results',compare_rows)
    metrics=[]
    for group,(_,models) in groups.items():
        r,l=list(models.keys());v=scores[group,l];u=scores[group,r]
        metrics.append(dict(group=group,policy=l,reference_name=r,**compare(v,u),**interval(v,u)))
    save('cap_paired',metrics)
    new=np.array([s.choice in g for s,g in zip(local,gold)])
    changed=[dict(key=r['key'],initial=pair(state[0].choice),guess=pair(v.choice),
            initial_ok=int(old),local_ok=int(ok),new_pairs=len(v.pool)-len(state[0].pool))
        for r,state,v,old,ok in zip(rs,obs,local,y[:,0],new)]
    save('local_cross',changed)
    print('Recombining existing boxes, no extra column:',compare(new,y[:,0]),'pairs',sum(d['new_pairs'] for d in changed))
    print('Upper bound with local cross',np.column_stack([new,y]).any(1).sum())
if __name__=='__main__':main()
