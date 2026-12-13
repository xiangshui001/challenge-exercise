"""All models frozen. Read only canonical relation scores, never captions or embeddings."""
import csv,hashlib
from collections import defaultdict,Counter
import numpy as np
from derive import rels,tags,P,save
def canonical():
    tables=defaultdict(dict)
    with (P/'scores.csv').open() as f:
        for row in csv.DictReader(f):
            key=row['subject'],row['reference']
            inner=tables[key]
            i=(row['model'],row['image_relation']);assert i not in inner
            inner[i]=[float(row[p]) for p in rels]
    assert len(tables)==103 and all(len(x)==8 for x in tables.values())
    keys=sorted(tables)
    return keys,{model:np.array([[tables[k][model,p] for p in rels]for k in keys]) for model in tags}
def count(x):return int(np.asarray(x).sum())
def mark(x,y,b):
    l=x>b;r=y<b
    return l&r,l,r,(x<b)&(y>b)
def threshold_oracle(x,y):
    # Descriptive maximum for a single global fixed threshold. Strict ties fail.
    t=np.unique(np.concatenate([x,y]))
    return int(np.max(((x[:,None]>(t[1:]+t[:-1])/2)&(y[:,None]<(t[1:]+t[:-1])/2)).sum(0)))
def maskmean(v,mask):return (mask@v)/mask.sum(axis=1)
def paired(keys,ss):
    main=[];ctrl=[];sub=[];details=[];filters=[]
    first=np.array([x for x,y in keys]);second=np.array([y for x,y in keys])
    other=(first[:,None]!=first[None,:])
    sameFurniture=other&(second[:,None]==second[None,:])
    sameItem=(~other)&(second[:,None]!=second[None,:])
    for k,s in ss.items():
        for axis,i in [('LR',0),('OU',2)]:
            h=s[:,:,i]-s[:,:,i+1]
            x,y=h[:,i],h[:,i+1]
            a,b=h[:,(i+2)%4],h[:,(i+3)%4];base=(a+b)/2
            aa,ab,ba,bb=s[:,i,i],s[:,i,i+1],s[:,i+1,i],s[:,i+1,i+1]
            raw,l,r,wrong=mark(x,y,0)
            imageOK=(aa>ba)&(bb>ab)
            main.append(dict(model=k,axis=axis,n=len(x),both_captions=raw.sum(),both_images=imageOK.sum(),strict=(raw&imageOK).sum(),positive_change=(x>y).sum(),ties=(x==y).sum(),median_change=np.median(x-y),median_abs_pair_mean=np.median(abs((x+y)/2)),corr_offset_reference=np.corrcoef((x+y)/2,base)[0,1],global_threshold_ceiling=threshold_oracle(x,y)))
            for name,t in [('zero',0),('first_reference',a),('second_reference',b),('same_item_and_reference',base),('other_items_mean',maskmean(base,other)),('same_furniture_other_items_mean',maskmean(base,sameFurniture))]:
                hits,u,v,err=mark(x,y,t)
                ctrl.append(dict(model=k,axis=axis,policy=name,both=hits.sum(),first=u.sum(),second=v.sum(),photos=u.sum()+v.sum(),both_wrong=err.sum(),gain_vs_zero=count(~raw&hits),loss_vs_zero=count(raw&~hits),photo_fix=count(~l&u)+count(~r&v),photo_damage=count(l&~u)+count(r&~v)))
            good,u,v,bad=mark(x,y,base)
            for furn in sorted(set(second)):
                m=second==furn
                sub.append(dict(model=k,axis=axis,group=furn,n=count(m),positive=count(m&(x>y)),raw=count(m&raw),adjusted=count(m&good),accuracy_before=count(m&l)+count(m&r),accuracy_after=count(m&u)+count(m&v)))
            for name,m in [('different_subject',other),('different_subject_same_furniture',sameFurniture),('same_subject_different_furniture',sameItem)]:
                valid=m.any(1)
                A=x[:,None]>base[None,:];B=y[:,None]<base[None,:]
                f=lambda w:float(((w[valid]&m[valid]).sum(1)/m[valid].sum(1)).sum())
                filters.append(dict(model=k,axis=axis,reference_draw=name,n=valid.sum(),actual_both=count(good&valid),expected_both=f(A&B),actual_photos=count(u&valid)+count(v&valid),expected_photos=f(A)+f(B)))
            for j,key in enumerate(keys):
                details.append(dict(model=k,axis=axis,subject=key[0],reference=key[1],margin_first=x[j],margin_second=y[j],control_1=a[j],control_2=b[j],offset=base[j],contrast=x[j]-y[j],raw=int(raw[j]),adjusted=int(good[j]),strict=int((raw&imageOK)[j])))
    for stem,rows in [('pair_summary',main),('references',ctrl),('by_furniture',sub),('controls',filters),('pair_details',details)]:save(stem,rows)
def allocation(keys,ss):
    # Each stream has ONE target per combination. Its opposite never enters the controller.
    # Both orders and two budgets are reported, with 256 reproducible splits for sensitivity.
    idx=np.arange(len(keys));n=len(idx)
    choices=np.array([[hashlib.sha256(f'{seed}|{a}|{b}'.encode()).digest()[0]%2 for a,b in keys] for seed in range(256)])
    stream=np.concatenate((choices,1-choices),axis=0)
    def choose(score,budget):
        order=np.argsort(score,axis=1,kind='stable')
        m=np.zeros_like(score,dtype=bool);np.put_along_axis(m,order[:,:budget],True,axis=1)
        return m
    results=[]
    for tag,s in ss.items():
        for axis,i in [('LR',0),('OU',2)]:
            h=s[:,:,i]-s[:,:,i+1]
            x=h[idx[None,:],stream+i]
            sign=1-2*stream
            base=(h[:,(i+2)%4]+h[:,(i+3)%4])/2
            for initial in [0,1]:
                ref=h[:,(i+2+initial)%4]
                y0=((x-ref)*sign>0).astype(int);y2=((x-base)*sign>0).astype(int)
                for budget in [26,52]:
                    pre=choose(abs(x),budget);post=choose(abs(x-ref),budget)
                    def total(z):return z.sum(1).reshape(2,-1).sum(0)
                    full=total(y2);one=total(y0)
                    a=total(np.where(pre,y2,y0));b=total(np.where(post,y2,y0))
                    e=one+(full-one)*budget/n
                    assert np.all(one==one[0]) and np.all(full==full[0])
                    results.append(dict(model=tag,axis=axis,reference_first=rels[(i+2+initial)%4],budget_per_103=budget,one=int(one[0]),random_mean=e.mean(),static_mean=a.mean(),feedback_mean=b.mean(),all=int(full[0]),feedback_minus_static=(b-a).mean(),feedback_minus_random=(b-e).mean(),feedback_min=int(b.min()),feedback_max=int(b.max()),splits=len(a)))
    save('allocation',results)
if __name__=='__main__':
    keys,ss=canonical()
    paired(keys,ss);allocation(keys,ss)
