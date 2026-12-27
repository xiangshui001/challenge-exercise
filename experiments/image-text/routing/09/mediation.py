"""Separate the use of an intermediate expert for routing from its direct influence on final scores."""
from experiment import *

def fit_second(dev,gd,ex,j,gw):
    # Final answer, with the earlier role's whole direct contribution removed.
    first,second=(0,1) if j==0 else (0,2)
    objective=np.array([float(z[j][second].answers['forget_first'] in g)-
                        float(z[j][first].answers['forget_first'] in g) for z,g in zip(ex,gd)])
    for z in ex:
        for b in (0,1):
            assert z[j][path_id(j,0,b)].answers['forget_first']==z[j][path_id(j,1,b)].answers['forget_first']
    x=np.vstack([local_features(r,gw)[0] for r in dev])
    # 'pre' ends with the 5 column and 12 intermediate-state features.
    input0=np.c_[x,np.stack([z[j][first].pre[-17:-12] for z in ex])]
    ids=[r['id'] for r in dev];models={'evidence':make_fit(input0,objective[:,None],ids)}
    for a in (0,1):
        response=np.stack([z[j][path_id(j,a,0)].pre[-12:] for z in ex])
        models[a]=make_fit(np.c_[input0,response],objective[:,None],ids)
    return models
def decide(r,w,gw,router,j,fitted):
    x=local_features(r,gw)[0]
    bank=Access(r,(j,1-j));q=bank.q;col=list(bank.local)
    plan=int(arg(router['plan'](x)));a,b=divmod(int(LINKS[j,plan]),2)
    u=activate(q,w,j,a);col[j]=bank.open(j)
    pool=options(q,col,[j]);shared=visual(q,col,pool,w,gw)
    h=column(q,j,col[j]);cur,sig=observe(q,col,pool,shared,u)
    no,blank=observe(q,col,pool,shared,replace(u,match=0.,joint=0.))
    mode={'fixed_B':0,'fixed_R':1,'plan':b,
        'evidence':int(delta(router,j,a,'evidence',x,h)>=0),
        'feedback':int(delta(router,j,a,'feedback',x,h,sig)>=0),
        'shared_feedback':int(delta(router,j,a,'feedback',x,h,blank)>=0),
        'retrain_evidence':int(fitted['evidence'](np.r_[x,h])[0]>=0),
        'retrain_feedback':int(fitted[a](np.r_[x,h,sig])[0]>=0)}
    # Both possible terminal predictions are evaluated solely for the audit after all actions are chosen.
    col[1-j]=bank.open(1-j);allpairs=options(q,col,(0,1))
    neutral=visual(q,col,allpairs,w,gw)
    candidates=[best(q,allpairs,neutral+activate(q,w,1-j,k).apply(allpairs))[0] for k in (0,1)]
    return cur,no,mode,candidates
def main():
    w,gw,dev,gd,raw=prep();rs=rows('test')
    planned=[];detail=[]
    for rep in range(5):
        m,ex=training(dev,gd,raw,gw,rep)
        for j in (0,1):
            fit0=fit_second(dev,gd,ex,j,gw)
            data0=[decide(r,w,gw,m,j,fit0) for r in rs]
            planned.append((rep,j,data0))
            if rep==0:
                for r,(c,blank,mode,ans) in zip(rs,data0):
                    detail.append(dict(key=r['key'],first=ROLE[j],temporary=pair(c),shared_temporary=pair(blank),
                        outcome_B=pair(ans[0]),outcome_R=pair(ans[1]),**{k:SRC[v] for k,v in mode.items()}))
    save('second_decisions',detail)
    g=labels('test',rs);stats=[];diff=[]
    for rep,j,data0 in planned:
        methods=list(data0[0][2]);pred={k:[ans[mode[k]] for _,_,mode,ans in data0] for k in methods}
        prev=next(r for r in table('results') if int(r['split'])==rep and r['first']==ROLE[j] and r['method']=='forget_first')
        assert int(prev['right'])==vector(pred['feedback'],g).sum()
        for k in methods:
            stats.append(dict(split=rep,first=ROLE[j],method=k,second_R=sum(mode[k] for _,_,mode,ans in data0),
                              right=vector(pred[k],g).sum()))
        for new,old in [('feedback',k) for k in ('evidence','plan','shared_feedback','fixed_B','fixed_R','retrain_feedback')]+[('retrain_feedback','retrain_evidence')]:
            diff.append(dict(split=rep,first=ROLE[j],method=new,against=old,second_changed=sum(mode[new]!=mode[old] for _,_,mode,_ in data0),
               **summary(pred[new],pred[old],g)))
    save('second_scores',stats);save('second_paired',diff)
    print('Isolated intermediate selection for both orders and all development assignments.')
if __name__=='__main__':main()
