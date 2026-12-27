"""CPU only. Group held-out recurrent expert routing probe over frozen image-text scores."""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[key]='1'
import hashlib, csv, itertools, json
from pathlib import Path
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from loop import paths,fit,forward,check_gradient
P=Path(__file__).resolve().parent
REL=['left of','right of','on','under']
def save(name,rows):
    with (P/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def load():
    path=P/'scores.csv'
    assert hashlib.sha256(path.read_bytes()).hexdigest()=='37583c40478328fae5bdf3c09c31b370b46d5ca5997b0334c80fb380d3363ad8'
    data={}
    with path.open() as f:
        for r in csv.DictReader(f):
            k=(r['subject'],r['reference'],r['model'],r['image_relation']);assert k not in data
            data[k]=[float(r[t]) for t in REL]
    pairs=sorted({k[:2] for k in data});assert len(pairs)==103 and len(data)==824
    subj=sorted({a for a,b in pairs},key=lambda x:hashlib.sha256(('routing-audit-'+x).encode()).hexdigest())
    assert len(subj)==58
    fold=np.repeat([subj.index(a)%5 for a,b in pairs],2)
    features=np.array([[[data[a,b,k,r] for r in REL] for k in ['BIND','READ']] for a,b in pairs])
    return features,fold
def examples(scores,axis,ctx):
    # Each example gets the four scores per model in canonical order, not image IDs or object names.
    i=0 if axis=='LR' else 2
    a=(i+2)%4
    v=scores[:,:,i:i+2,:].transpose(0,2,1,3).reshape(-1,2,4)
    dm=v[:,:,i]-v[:,:,i+1]
    base=np.concatenate([dm,v[:,:,a]-v[:,:,a+1],v[:,:,i:i+2].mean(2)-v[:,:,a:a+2].mean(2),v.mean(2)],axis=1)
    x=np.zeros((len(base),3,10));x[:,:,:8]=base[:,None,:]
    if ctx!='single':
        refs=scores[:,:,a:a+2,i]-scores[:,:,a:a+2,i+1]
        for step in (1,2):
            z=refs[:,:,0 if ctx=='ref1' else 1] if step==1 else refs.mean(2)
            x[:,step,8:]=dm-np.repeat(z,2,axis=0)
    return x,np.tile([1,0],len(scores))
def norm(x,train):
    # Fit per time step using only the training fold. In single mode the three inputs are identical.
    mu=x[train].mean(0);sd=x[train].std(0)
    return np.clip((x-mu)/np.where(sd==0,1,sd),-6,6)
def allpaths(m,x):return np.column_stack([forward(m,x,'forced',p)[0][:,-1] for p in paths])
def run(spec):
    axis,ctx,seed=spec;raw,fold=load();X,y=examples(raw,axis,ctx);out=[]
    # Changing the opposite-axis reference order at evaluation uses the same weights for ref1.
    for j in range(5):
        tr=fold!=j;te=~tr;assert tr.sum()+te.sum()==206 and (tr[::2]==tr[1::2]).all()
        x=norm(X,tr);m=fit(x[tr],y[tr],seed*111+j)
        scores=allpaths(m,x[tr])
        ce=np.logaddexp(0.,scores*(1-2*y[tr,None])).mean(0)
        acc=((scores>0)==y[tr,None]).mean(0)
        best=int(np.lexsort((ce,-acc))[0])
        for order in ([ctx] if ctx=='single' else [ctx,'ref2']):
            if order==ctx:xx=x[te]
            else:
                newX,_=examples(raw,axis,order)
                # No refit or new calibration at test time.
                mixed=X.copy();mixed[te]=newX[te]
                xx=norm(mixed,tr)[te]
                assert np.allclose(xx[:,[0,2]],x[te][:,[0,2]])
            yy=y[te]
            d,route=forward(m,xx);f,_=forward(m,xx,'frozen');z,_=forward(m,xx,'no_history')
            assert np.array_equal(d[:,0],f[:,0]) and np.array_equal(d[:,0],z[:,0])
            logits=allpaths(m,xx);which=route@np.array([4,2,1])
            assert np.allclose(d[:,-1],logits[np.arange(len(yy)),which])
            correct=(logits>0)==yy[:,None]
            freq=np.bincount(which,minlength=8)
            permute=correct@freq/len(yy)
            for u,idx in enumerate(np.flatnonzero(te)):
                out.append(dict(axis=axis,condition=order,seed=seed,fold=j,row=int(idx),target=int(yy[u]),route=''.join(map(str,route[u])),schedule=''.join(map(str,paths[best])),r1=int((d[u,0]>0)==yy[u]),r2=int((d[u,1]>0)==yy[u]),dynamic=int((d[u,2]>0)==yy[u]),frozen=int((f[u,2]>0)==yy[u]),no_history=int((z[u,2]>0)==yy[u]),fixed=int(correct[u,best]),shuffled=float(permute[u]),any_path=int(correct[u].any()),all_paths=int(correct[u].all())))
    return out
def summary(data):
    results=[];per=[]
    for axis,mode in itertools.product(['LR','OU'],['single','ref1','ref2']):
        r=[q for q in data if q['axis']==axis and q['condition']==mode]
        assert len(r)==1030
        for seed in range(5):
            sub=[q for q in r if q['seed']==seed]
            assert len({q['row'] for q in sub})==len(sub)==206
            item=dict(axis=axis,condition=mode,seed=seed)
            for k in ['r1','r2','dynamic','frozen','fixed','no_history','shuffled','any_path','all_paths']:
                item[k]=sum(q[k] for q in sub)
            item['switch']=sum(len(set(q['route']))>1 for q in sub)
            item['repair_vs_frozen']=sum(q['dynamic']>q['frozen'] for q in sub)
            item['loss_vs_frozen']=sum(q['dynamic']<q['frozen'] for q in sub)
            item['repair_vs_fixed']=sum(q['dynamic']>q['fixed'] for q in sub)
            item['loss_vs_fixed']=sum(q['dynamic']<q['fixed'] for q in sub)
            item['route_mode_mass']=sum(max(sum(q['route']==p and q['fold']==fold for q in sub) for p in {q['route'] for q in sub}) for fold in range(5))
            per.append(item)
        results.append(dict(axis=axis,condition=mode,**{k:round(sum(q[k] for q in per[-5:])/5,4) for k in list(item)[3:]}))
    save('per_seed.csv',per);save('summary.csv',results)
if __name__=='__main__':
    check_gradient()
    tasks=list(itertools.product(['LR','OU'],['single','ref1'],range(5)))
    with ProcessPoolExecutor(max_workers=3) as pool: data=list(itertools.chain.from_iterable(pool.map(run,tasks)))
    save('predictions.csv',data);summary(data)
    print((P/'summary.csv').read_text())
