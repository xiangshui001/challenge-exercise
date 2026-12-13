"""Exploratory one-group suppression choice. Training uses only out-of-fold development examples."""
from masks import *
from itertools import combinations
ONE=np.vstack([np.ones(5),1-np.eye(5)])
ACTIONS=('keep',)+tuple(NAMES)
def features(row,states,w,gw):
    candidates,score_matrix=readout(row,states,w,gw,ONE)
    pool=states[3].pool
    ix=[pool.index(item) for item in candidates]
    # Each original term is the difference between all-on and the corresponding leave-one-out score.
    terms=score_matrix[:,0,None]-score_matrix[:,1:]
    original=ix[0];X=[]
    margin=np.sort(score_matrix,axis=0)
    gap=margin[-1]-margin[-2] if len(margin)>1 else np.zeros(6)
    for a,j in enumerate(ix[1:]):
        X.append(np.r_[np.eye(5)[a],np.log(len(pool)),np.sqrt(row['B'][1]),np.sqrt(row['R'][1]),
                 gap[0],gap[a+1],score_matrix[original,0]-score_matrix[j,0],
                 score_matrix[j,a+1]-score_matrix[original,a+1],
                 np.array(candidates[a+1])!=np.array(candidates[0]),
                 terms[original],terms[j],terms[j]-terms[original]])
    return candidates,np.stack(X),np.array(ix[1:])!=original
def train_suppression(rep,gw):
    dev=rows('dev');gold=labels('dev',dev)
    examples=[list(E.blocks(dict(q,S=q['cols'][0],O=q['cols'][1]),g)) for q,g in zip(dev,gold)]
    folds=E.fold_for(dev,rep)
    sample=[];target=[];ids=[];groups=[]
    for j in range(5):
        tr=np.flatnonzero(folds!=j);valid=np.flatnonzero(folds==j)
        assert not {dev[i]['id'] for i in tr}&{dev[i]['id'] for i in valid}
        w=E.fit_decoder(examples,tr)
        for i in valid:
            r=dev[i];g=gold[i]
            z=score(*view(r,3),3,w,gw)
            can,x,m=features(r,[None,None,None,z],w,gw)
            for a in np.flatnonzero(m):
                sample.append(x[a]);target.append(int(can[a+1] in g)-int(can[0] in g))
                ids.append(r['id']);groups.append(a)
    count=Counter(ids)
    weight=np.array([1./count[i] for i in ids])
    y=np.array(target)
    clf=multinomial(np.stack(sample),y,weight)
    stats=[]
    for a in range(5):
        u=y[np.array(groups)==a]
        stats.append(dict(split=rep,off=NAMES[a],changed=len(u),fix=(u==1).sum(),damage=(u==-1).sum(),other=(u==0).sum()))
    return clf,stats
def main():
    rs=rows('test');w,gw,ms,_=train();f=before(rs,gw,ms)['first']
    opts=outcomes(rs,w,gw,f)
    can,x,m=zip(*(features(r,z,w,gw) for r,z in zip(rs,opts)))
    m=np.stack(m);idx=np.arange(len(rs));out=[];training=[]
    for i in range(5):
        clf,summary=train_suppression(i,gw)
        training.extend(summary)
        v=net(clf(np.stack(x)))
        U=np.where(m,v,-np.inf)
        plan=np.column_stack([np.zeros(len(rs)),U]).argmax(1)
        binary=(U[:,0]>0).astype(int)
        out.append((plan,binary,v))
    save('gate_dev',training)
    full,bonly,v=out[0]
    logs=[]
    for i,r in enumerate(rs):
        logs.append(dict(key=r['key'],gate=ACTIONS[full[i]],only_B=ACTIONS[bonly[i]],
                   original=pair(can[i][0]),final=pair(can[i][full[i]]),only_B_final=pair(can[i][bonly[i]]),
                   **{'value_drop_'+act:rnd(v[i,j]) if m[i,j] else '' for j,act in enumerate(NAMES)}))
    save('gate_cases',logs)
    gd=labels('test',rs)
    ys=np.array([[val in g for val in cand] for cand,g in zip(can,gd)])
    assert ys[:,0].sum()==122
    reachable=np.array([any(s.choice in g for s in ss) for ss,g in zip(opts,gd)])
    movable=np.flatnonzero(m[:,0])
    rng=np.random.default_rng(49639)
    pos=np.argsort(rng.random((10000,len(movable))),axis=1)
    delta=ys[movable,1].astype(int)-ys[movable,0]
    ref_random=[]
    for i,(_,binary,_) in enumerate(out):
        count=int(binary.sum())
        scores=ys[:,0].sum()+delta[pos[:,:count]].sum(1)
        ref_random.append(dict(split=i,movable=len(movable),selected=count,score=ys[idx,binary].sum(),
            expected=rnd(ys[:,0].sum()+count*delta.mean()),draws=len(scores),lo=rnd(np.quantile(scores,.025)),
            hi=rnd(np.quantile(scores,.975)),fraction_at_least=rnd((scores>=ys[idx,binary].sum()).mean())))
    save('gate_random',ref_random)
    refs=[]
    for i,(choices,binary,_) in enumerate(out):
        for name,plan in [('one_of_five',choices),('only_B',binary)]:
            y=ys[idx,plan]
            refs.append(dict(split=i,policy=name,**{a:int((plan==j).sum()) for j,a in enumerate(ACTIONS)},
             **compare(y,ys[:,0]),new_vs_four=(y&~reachable).sum(),lost_vs_four=(~y&reachable).sum(),
             gain_over_no_B=int((y&~ys[:,1]).sum()),loss_vs_no_B=int((~y&ys[:,1]).sum()),
             p_vs_no_B=compare(y,ys[:,1])['p_paired']))
    save('gate_results',refs)
    print('Exploratory suppression gate, primary split',refs[0])
if __name__=='__main__':main()
