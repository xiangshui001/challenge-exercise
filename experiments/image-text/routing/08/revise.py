"""Post hoc test of retracting the already selected source with the same predictions."""
from run import *

def reroute(m,ts,j,standard):
    x,h,signals=stack(ts);n=len(ts)
    planned=standard['plan'];start=LINKS[j,planned]//2
    inputs=np.c_[x,h[:,j]]
    raw=m[j,'evidence'](inputs)
    feedback=np.zeros((n,4))
    for a in [0,1]:
        ids=start==a
        feedback[ids]=m[j,a](np.c_[inputs[ids],signals[ids,j,a]])
    out={}
    for val,key in [(raw,'evidence'),(feedback,'feedback')]:
        select=np.stack([val[np.arange(n),path_id(j,start,k)] for k in (0,1)],1)
        out[key]=path_id(j,start,arg(select))
        assert np.array_equal(out[key],standard[key])
        out['revise_'+key]=arg(val)
    return out

def play_revised(r,w,gw,m,j,feedback=True):
    x=local_features(r,gw)[0];bank=Access(r,(j,1-j));q=bank.q;cols=list(bank.local)
    a=LINKS[j,arg(m['plan'](x))]//2
    t1=activate(q,w,j,a);cols[j]=bank.open(j)
    pool=options(q,cols,bank.actual);z=visual(q,cols,pool,w,gw)
    cur,sig=observe(q,cols,pool,z,t1)
    h=column(q,j,cols[j])
    scores=m[j,a](np.r_[x,h,sig]) if feedback else m[j,'evidence'](np.r_[x,h])
    chosen=int(arg(scores));p,b=divmod(int(LINKS[j,chosen]),2)
    if p!=a:t1=activate(q,w,j,p)
    t2=activate(q,w,1-j,b)
    cols[1-j]=bank.open(1-j)
    full=options(q,cols,bank.actual)
    return chosen,final(q,full,visual(q,cols,full,w,gw),[t1,t2]),int(p!=a)

def main():
    w,gw,dev,gd,raw=prep();rs=rows('test');ix=np.arange(len(rs))
    ts=[potential(r,w,gw) for r in rs]
    preds=[]
    for rep in range(REPS):
        model=fit_models(*oof(dev,gd,raw,gw,rep))
        for j in [0,1]:
            s=policies(model,ts,j)
            new=reroute(model,ts,j,s)
            if rep==0:
                for feedback in (False,True):
                    key='revise_feedback' if feedback else 'revise_evidence'
                    for i,r in enumerate(rs):
                        p,answer,change=play_revised(r,w,gw,model,j,feedback)
                        assert p==new[key][i] and answer==ts[i].answers[p]
                        assert change==int(LINKS[j,p]//2!=LINKS[j,s['plan'][i]]//2)
            preds.append((rep,j,s,new))
    gold=labels('test',rs);y=judge(ts,gold);win=y.any(1)
    records=[];cases=[];tests=[]
    for rep,j,s,p in preds:
        start=LINKS[j,s['plan']]//2
        possible=y[ix,path_id(j,start,0)]|y[ix,path_id(j,start,1)]
        blocked=win&~possible
        for method,k in p.items():
            a=LINKS[j,k]//2;score=y[ix,k]
            old=p[method.replace('revise_','')]
            records.append(dict(split=rep,first=ROLE[j],method=method,extra=(a!=start).sum(),
                    activations=2*len(y)+(a!=start).sum(),blocked=blocked.sum(),saved_blocked=(blocked&score).sum(),
                    opportunities=possible.sum(),**compare(score,y[ix,old])))
        if rep==0:
            for ref in ['feedback','revise_evidence','evidence','plan','late','RR']:
                k=p['revise_feedback'];old=p[ref] if ref in p else s[ref]
                new=y[ix,k];prev=y[ix,old]
                tests.append(dict(first=ROLE[j],ref=ref,routes_changed=(k!=old).sum(),
                    answers_changed=sum(t.answers[a]!=t.answers[b] for t,a,b in zip(ts,k,old)),
                    **compare(new,prev),**interval(new,prev)))
            for i,(r,t) in enumerate(zip(rs,ts)):
                u=p['feedback'][i];v=p['revise_feedback'][i]
                cases.append(dict(first=ROLE[j],key=r['key'],blocked=int(blocked[i]),**{k:PATHS[m[i]] for k,m in p.items()},
                  before=pair(t.answers[u]),after=pair(t.answers[v]),before_ok=int(y[i,u]),after_ok=int(y[i,v])))
    save('revision',records);save('revision_paired',tests);save('revision_cases',cases)
    print('Verified 1,280 stepwise retraction decisions.')
if __name__=='__main__':main()
