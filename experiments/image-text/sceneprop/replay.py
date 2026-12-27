"""CPU check of shared-identity constraints. Uses only local cached readouts."""
from pathlib import Path
import os
for s in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[s]='1'
import json, csv, itertools, hashlib
from collections import Counter, defaultdict
import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax,logsumexp
import geometry as G
P=Path(__file__).resolve().parent
def read(name):return [json.loads(l) for l in (P/(name+'.jsonl')).read_text().splitlines()]
def save(name,rows):
    with (P/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
def fmt(vals):return '|'.join(map(str,vals))
def test_legacy(rs,test):
    out=[]
    for t in rs:
        (a,m),(n,c)=t['isolated_pairs']; gold=t['gold']
        pred=t['prediction'];assert len(set(pred))==3
        ok=m==n and [a,m,c] in gold
        win=pred in gold
        cause='disagree' if m!=n else 'cycle' if a==c else 'legal'
        names=test[t['id']]['names']
        out.append(dict(image=t['id'],method=t['method'],group='extra' if t['enrichment'] else 'primary',status=cause,
          left=fmt([a,m]),right=fmt([n,c]),joined=fmt(pred),independent=int(ok),joint=int(win),
          fix=int(win and not ok),harm=int(ok and not win),both_middle_names=int(names[m]==names[n]==t['names'][1]),
          repeated_middle=int(names.count(t['names'][1])>1),gold=';'.join(map(fmt,gold))))
    save('legacy_cases',out)
    result=[]
    for method in ('BIND','READ'):
        for group in ('primary','extra','all'):
            x=[r for r in out if r['method']==method and (group=='all' or group==r['group'])]
            assert len(x)==len(set(r['image'] for r in x))
            row=dict(method=method,group=group,n=len(x))
            for k in ('independent','joint','fix','harm'):row[k]=sum(r[k] for r in x)
            for k in ('disagree','cycle','legal'):
                z=[r for r in x if r['status']==k]
                row[k]=len(z);row[k+'_fix']=sum(r['fix'] for r in z)
            row['disagree_matching_class']=sum(r['both_middle_names'] for r in x if r['status']=='disagree')
            result.append(row)
    save('legacy_summary',result)
def make_questions(ts):
    qs=[]
    for image,r in sorted(ts.items()):
        N=r['names'];freq=Counter(N);left=defaultdict(set);right=defaultdict(set)
        for i,p,j in r['all_edges']:
            left[N[i],p,N[j]].add(j);right[N[i],p,N[j]].add(i)
        for a,p,b in sorted(left):
            for m,q,c in sorted(right):
                if m!=b or len({a,b,c})!=3: continue
                l,rgt=left[a,p,b],right[b,q,c]
                qs.append(dict(key=len(qs),image=image,A=a,r=p,M=b,s=q,C=c,n_middle=freq[b],
                               left_ids=fmt(sorted(l)),right_ids=fmt(sorted(rgt)),common=fmt(sorted(l&rgt)),supported=int(bool(l&rgt))))
    assert len(qs)==len({tuple(q[k] for k in ['image','A','r','M','s','C']) for q in qs})
    return qs
def ranks(top,name):
    return np.array([line.index(name)+1 if name in line else 0 for line in top])
def fit_ranks(rows):
    # Calibrate a six-level softmax within an image, holding unknown rank at 0.
    counts=[];hits=[]
    for r in rows:
        for query in sorted(set(r['expected'])):
            xs=ranks(r['top5'],query)
            counts.append(np.bincount(xs,minlength=6))
            hits.append(np.bincount(xs[np.asarray(r['expected'])==query],minlength=6))
    counts,hits=np.asarray(counts),np.asarray(hits)
    hits=hits/hits.sum(1,keepdims=True)
    def fun(w):
        v=np.r_[0.,w];mass=counts*np.exp(v)[None,:];z=mass.sum(1)
        loss=(np.log(z)-hits@v).sum()+.5*w@w
        return loss,(mass/z[:,None]-hits).sum(0)[1:]+w
    res=minimize(fun,np.zeros(5),jac=True,method='L-BFGS-B');assert res.success
    return np.r_[0.,res.x]
def rank_score(top,word,beta):
    return softmax(beta[ranks(top,word)])
def infer(words,rels,features,unaries,lookup,check=False):
    # U(m) appears once in the tied model, once per side in the split model.
    u,v,w=unaries
    f,g=[np.exp(features@lookup(p)) for p in rels]
    np.fill_diagonal(f,0.);np.fill_diagonal(g,0.)
    x=u@f;y=g@w
    zl,zr=v@x,v@y
    left=v*x/zl;right=v*y/zr
    z=(x*v)@y
    ratio=z/(zl*zr)
    active=v>0
    assert np.isclose((left[active]/v[active])@right[active],ratio)
    # Keep the middle prior and left posterior fixed, randomize the right posterior
    # among the middle candidates. Exact expectation of the ratio before log.
    shuffle=(left[active]/v[active]).mean()
    top=((u[:,None]*f).max(0)*v*(g*w[None,:]).max(1)).max()
    if check:
        prod=u[:,None,None]*f[:,:,None]*v[None,:,None]*g[None,:,:]*w[None,None,:]
        np.testing.assert_allclose([z,top],[prod.sum(),prod.max()],rtol=1e-11,atol=1e-14)
    return dict(log_ratio=np.log(ratio),split=np.log(zl*zr),shared=np.log(z),peak=top/z,
        same_top=float(left.argmax()==right.argmax()),expected_scrambled_log_of_mean=np.log(shuffle))
def scored(test,qs,beta,profiles):
    out=[]
    for idx,r in sorted(test.items()):
        n=len(r['boxes']);s,o=np.indices((n,n))
        x=G.geom(r['boxes'],s.ravel(),o.ravel()).reshape(n,n,-1)
        for q in qs:
            if q['image']!=idx or q['n_middle']<2:continue
            words=q['A'],q['M'],q['C']
            rels=q['r'],q['s']
            for signal in ('names','crop'):
                if signal=='names':
                    unary=[(np.array(r['names'])==word).astype(float) for word in words]
                    unary=[z/z.sum() for z in unary]
                else:unary=[rank_score(r['top5'],word,beta) for word in words]
                for cond,lookup in profiles.items():
                    scores=infer(words,rels,x,unary,lookup,True)
                    out.append(dict(key=q['key'],image=idx,signal=signal,head=cond,**{k:round(float(z),10) for k,z in scores.items()}))
    return out
def compare(p,n):
    return .5 if abs(p-n)<1e-8 else float(p>n)
def pairs(qs,sc):
    out=[]
    for a in qs:
        if a['supported']!=1 or a['n_middle']<2:continue
        for b in qs:
            if b['supported'] or b['image']!=a['image'] or a['M']!=b['M']:continue
            l=(a['A'],a['r'])==(b['A'],b['r'])
            r=(a['C'],a['s'])==(b['C'],b['s'])
            if not(l or r):continue
            assert l!=r
            same=(a['r'],a['s'])==(b['r'],b['s'])
            for signal in ('names','crop'):
                for head in ('specific','pooled'):
                    p,n=sc[a['key'],signal,head],sc[b['key'],signal,head]
                    out.append(dict(image=a['image'],pos=a['key'],unconfirmed=b['key'],same_side='left' if l else 'right',
                        both_predicates_fixed=int(same),signal=signal,head=head,
                        **{k:compare(p[k],n[k]) for k in list(p)[4:]}))
    return out
def summarize(rows):
    result=[]
    for signal in ('names','crop'):
        for head in ('specific','pooled'):
            for sub in ('all','same_verbs'):
                ys=[a for a in rows if a['head']==head and a['signal']==signal and (sub=='all' or a['both_predicates_fixed'])]
                if not ys: continue
                for name in list(ys[0])[7:]:
                    by=defaultdict(list)
                    for a in ys:by[a['image']].append(a[name])
                    means=np.array([np.mean(v) for v in by.values()])
                    avg=means.mean()
                    leave=(means.sum()-means)/(len(means)-1) if len(means)>1 else means
                    ctr=Counter(a[name] for a in ys)
                    result.append(dict(signal=signal,head=head,subset=sub,score=name,n=len(ys),images=len(by),
                        win=ctr[1],lose=ctr[0],tie=ctr[.5],micro=round(np.mean([a[name] for a in ys]),6),
                        macro=round(avg,6),leave_min=round(leave.min(),6),leave_max=round(leave.max(),6)))
    return result
def main():
    for line in (P/'inputs.sha256').read_text().splitlines():
        h,k=line.split();assert hashlib.sha256((P/k).read_bytes()).hexdigest()==h
    tr,dv,ts=read('tr'),read('dv'),read('ts')
    assert len(set(r['id'] for r in tr+dv+ts))==len(tr)+len(dv)+len(ts)==1264
    test={r['id']:r for r in ts}
    test_legacy(read('legacy'),test)
    qs=make_questions(test);save('queries',qs)
    beta=fit_ranks(dv);pooled,specific=G.fit(tr)
    predictions=scored(test,qs,beta,dict(specific=specific,pooled=lambda p:pooled))
    save('predictions',predictions)
    comps=pairs(qs,{(p['key'],p['signal'],p['head']):p for p in predictions})
    save('comparisons',comps)
    save('paired',summarize(comps))
    print('Rank logits',beta.round(3))
    for label,subset in [('all',qs),('repeated',[q for q in qs if q['n_middle']>=2])]:
        print(label,len(subset),len({q['image'] for q in subset}),Counter(q['supported'] for q in subset))
    print('non-supported images',len({q['image'] for q in qs if not q['supported']}))
    print('one question shared by several pairs is counted once here',len({p['pos'] for p in comps}),len({p['unconfirmed'] for p in comps}))
if __name__=='__main__':main()
