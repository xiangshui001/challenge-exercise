from pathlib import Path
import numpy as np
import hashlib, csv
P=Path(__file__).resolve().parent
SHA='37583c40478328fae5bdf3c09c31b370b46d5ca5997b0334c80fb380d3363ad8'
labels=['left of','right of','on','under']
def hashkey(s):return hashlib.sha256(s.encode()).hexdigest()
def get(axis,split):
    assert hashlib.sha256((P/'scores.csv').read_bytes()).hexdigest()==SHA
    with (P/'scores.csv').open() as f:
        m={(r['subject'],r['reference'],r['model'],r['image_relation']):[float(r[x]) for x in labels] for r in csv.DictReader(f)}
    keys=sorted({k[:2] for k in m})
    assert len(m)==824 and len(keys)==103
    groups=sorted({a for a,b in keys},key=lambda s:hashkey(('routing-audit-' if split==0 else f'robust{split}-')+s))
    assert len(groups)==58
    fold=np.repeat([groups.index(a)%5 for a,b in keys],2)
    # Shape [object-furniture group, photo relation, score source, text relation].
    raw=np.array([[[m[u,v,k,t] for k in ['BIND','READ']] for t in labels] for u,v in keys])
    i=0 if axis=='LR' else 2
    j=2-i
    feat=np.concatenate([raw[:,:,:,i]-raw[:,:,:,i+1],raw[:,:,:,j]-raw[:,:,:,j+1],
       raw[:,:,:,i:i+2].mean(3)-raw[:,:,:,j:j+2].mean(3),raw.mean(3)],axis=-1)
    x=feat[:,i:i+2].reshape(-1,8)
    ref=np.repeat(feat[:,j:j+2],2,0)
    names=np.repeat([a for a,b in keys],2)
    furn=np.repeat([b for a,b in keys],2)
    assert all(len(set(fold[names==t]))==1 for t in names)
    return dict(x=x,ref=ref,y=np.tile([1,0],len(keys)),fold=fold,names=names,furn=furn)
def pairs(d,indices):
    # All possible alternative subjects sharing the same furniture within the current split.
    # Give every target unit weight even if it has more possible replacements.
    from_rows=[]; donor=[];weight=[]
    for i in indices:
        opts=indices[(d['furn'][indices]==d['furn'][i]) & (d['names'][indices]!=d['names'][i]) & (indices%2==0)]
        if len(opts):
            from_rows.extend([i]*len(opts));donor.extend(opts);weight.extend([1./len(opts)]*len(opts))
    return np.array(from_rows,int),np.array(donor,int),np.array(weight)
def episodes(d,indices):
    t,u,w=pairs(d,indices)
    for s in (0,1):
        yield 'clean',s,indices,indices,indices,np.ones(len(indices))
        yield 'bad_first',s,t,u,t,w
        yield 'bad_second',s,t,t,u,w
