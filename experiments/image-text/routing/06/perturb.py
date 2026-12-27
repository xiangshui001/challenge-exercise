"""Does the same selector use the local evidence? Shuffle within proposal agreement patterns."""
from run import *
from scipy.special import expit
def main():
    rs,opts,before,after,risk,plans,side,signals=calculate()
    _,gw,models=fit_models()
    n=len(rs);rng=np.random.default_rng(812)
    scores=stack_features(rs,gw,True)
    shape=[(r['B'][0][0]==r['R'][0][0],r['B'][0][1]==r['R'][0][1]) for r in rs]
    groups=[np.flatnonzero([t==u for t in shape]) for u in sorted(set(shape))]
    count=2000;perm=np.tile(np.arange(n),(count+1,1))
    for ix in groups:perm[1:,ix]=np.stack([rng.permutation(ix) for i in range(count)])
    # Features 11..15 and 18..22 are rank evidence only, with an extra role bit for side features.
    def intervene(model,x,side_features):
        local=np.zeros(x.shape[-1],bool)
        for j in [0,1]:
            start=(10 if side_features else 9)+7*j+2
            local[start:start+5]=True
        z=np.clip((x-model.center)/model.scale,-5.,5.)*model.beta[:-1]
        own=z[...,~local].sum(axis=-1)+model.beta[-1]
        swapped=z[...,local].sum(axis=-1)[perm]
        return expit(own[None,...]+swapped)
    estimate=intervene(models[True,'risk'],scores[0],False)
    direction=intervene(models[True,'miss'],scores[1],True)
    assert np.allclose(estimate[0],after['risk']) and np.allclose(direction[0],after['miss'])
    ties=tie_order(rs)
    act=np.where(direction[:,:,0]==direction[:,:,1],1+ties[None,:]%2,np.where(direction[:,:,0]>direction[:,:,1],1,2))
    test=np.stack([take(signal,160,ties) for signal in estimate])*act
    assert np.array_equal(test[0],plans[160,'after'])
    gold=labels('test',rs)
    ok=np.array([[s.choice in t for s in stages] for stages,t in zip(opts,gold)])
    cov=np.array([[s.covers(t) for s in stages] for stages,t in zip(opts,gold)])
    lack=~cov[:,0]
    a=lack.sum();b=len(rs)-a
    auc=((rankdata(estimate,axis=1)[:,lack]).sum(1)-a*(a+1)/2)/(a*b)
    idx=np.arange(n)
    unique=lack&(cov[:,1]^cov[:,2])
    vals=dict(auc=auc,missing160=(test[:,lack]>0).sum(1),direction71=cov[idx,act][:,unique].sum(1),
        new_coverage=(cov[idx,test]&lack).sum(1),correct=ok[idx,test].sum(1))
    results=[]
    for name,v in vals.items():
        lo,hi=np.quantile(v[1:],[.025,.975])
        results.append(dict(metric=name,observed=round(float(v[0]),5),permutation_mean=round(v[1:].mean(),5),
             lo=round(lo,5),hi=round(hi,5)))
    save('local_shuffle',results);print((P/'local_shuffle.csv').read_text())
    old=endpoint(before['miss'],ties)
    print('Unique endpoint after vs before',paired(cov[idx,side][unique],cov[idx,old][unique]))
if __name__=='__main__':main()
