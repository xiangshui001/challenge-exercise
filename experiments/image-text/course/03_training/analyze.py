"""Recompute all measures from frozen per-item outputs, without a GPU."""
import collections
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

def get(root,name):
    return json.loads((root/name).read_bytes())

def indicators(records,section):
    if section=="hard":
        s=np.asarray([r["s"] for r in records])
        return {"rank":np.min(s[:,:2],axis=1)>s[:,2], "three":(s[:,:2]>0).all(axis=1)&(s[:,2]<0),
                "ref_yes":s[:,:2]>0,"foil_yes":s[:,2]>0,"foil_no":s[:,2]<0}
    if section=="held":
        s=np.asarray([r["s"] for r in records]);other=np.asarray([r["mismatch"] for r in records])
        return {"rank":s[:,0]>s[:,1],"both":(s[:,0]>0)&(s[:,1]<0),"pos_yes":s[:,0]>0,
                "foil_yes":s[:,1]>0,"wrong_image_rank":other[:,0]>other[:,1]}
    if section in ("real","geometry"):
        s=np.asarray([r["s"] for r in records]).reshape(-1,2,2)
        gold=np.asarray([r["gold"] for r in records]).reshape(-1,2,2)
        ok=s*gold>0
        return {"four":ok.all(axis=(1,2)),"cells":ok,"flips":ok.all(axis=1),
                "both_images_rank":((s[:,:,0]-s[:,:,1])*gold[:,:,0]>0).all(axis=1)}

def compare(first,second,groups=None):
    first=np.asarray(first,dtype=bool);second=np.asarray(second,dtype=bool)
    delta=second.astype(int)-first.astype(int);rng=np.random.default_rng(20261124)
    fixes=int((delta==1).sum());losses=int((delta==-1).sum());n=fixes+losses
    p=min(1.,2*sum(math.comb(n,i) for i in range(min(fixes,losses)+1))/2**n)
    if groups is None:
        samples=delta[rng.integers(len(delta),size=(10000,len(delta)))].mean(axis=1)
    else:
        groups=np.asarray(groups);levels=np.unique(groups)
        sums=np.array([delta[groups==g].sum() for g in levels]);sizes=np.array([(groups==g).sum() for g in levels])
        ix=rng.integers(len(levels),size=(10000,len(levels)));samples=sums[ix].sum(1)/sizes[ix].sum(1)
    return dict(repair=fixes,regress=losses,n=len(first),delta=float(delta.mean()),ci=np.quantile(samples,[.025,.975]).tolist(),p=p)

def analyze(root):
    sealed=get(root,"complete.json");scores=get(root,"scores.json");d=get(root,"dataset.json");hist=get(root,"training.json")
    for n,h in sealed["hashes"].items():assert hashlib.sha256((root/n).read_bytes()).hexdigest()==h
    assert [r["batch_order"] for r in hist[::2]]==[r["batch_order"] for r in hist[1::2]]
    train=d["train"];held=d["held"]
    assert not {r["pair"] for r in train}&{r["pair"] for r in held}
    assert len({r["sha256"] for r in train+held})==len(train)+len(held)
    codes=[int(r["dhash"],16) for r in train+held]
    assert all((v^w).bit_count()>4 for i,v in enumerate(codes) for w in codes[:i])
    assert sorted(r["control_index"] for r in train)==list(range(len(train)))
    assert all(tr["kind"]==train[tr["control_index"]]["kind"] and set(train[tr["control_index"]]["heads"])-set(tr["known"]) for tr in train)
    out={"runs":{},"comparisons":{},"source_counts":{"train":len(train),"held":len(held),"train_pairs":len({r["pair"] for r in train}),
         "held_pairs":len({r["pair"] for r in held}),"action_verbs":dict(collections.Counter(r["verb"] for r in train if r["kind"]=="action"))}}
    binary={}
    for name,run in scores.items():
        summ={};binary[name]={}
        def record(label,part,rows):
            metrics=indicators(rows,part)
            summ[label]={"n":len(rows),**{k:int(v.sum()) for k,v in metrics.items()}}
            binary[name][label]=metrics["rank" if part in ("hard","held") else "four"]
        for part in ("hard","held","real","geometry"):
            rows=run[part];assert [r["id"] for r in rows]==[r["id"] for r in d[part]]
            record(part,part,rows)
            if part in ("held","hard"):
                for k in sorted({r["type"] for r in rows}):
                    record(k,part,[r for r in rows if r["type"]==k])
        summ["retrieval"]={}
        for key,length in [("i2t_ranks",1000),("t2i_ranks",5000)]:
            ranks=np.array(run["retrieval"][key]);assert len(ranks)==length and (ranks>=1).all()
            summ["retrieval"][key[:3]]={str(k):int((ranks<=k).sum()) for k in (1,5,10)}
        out["runs"][name]=summ
    for seed in (41,42,43):
        b=f"B-{seed}";a=f"A-{seed}";out["comparisons"][str(seed)]={}
        for ref in ("base",a):
            details={}
            for group in binary[b]:
                cluster=[r["pair"] for r in held if group=="held" or r["kind"]==group] if group in ("held","action","space") else None
                details[group]=compare(binary[ref][group],binary[b][group],cluster)
            out["comparisons"][str(seed)][ref]=details
    records=scores["base"]["hard"]
    out["primary_items"]=[{"id":r["id"],"base":bool(x),"A":bool(y),"B":bool(z)}
       for r,x,y,z in zip(records,binary["base"]["hard"],binary["A-41"]["hard"],binary["B-41"]["hard"]) if r["type"]=="swap_obj"]
    r=out["runs"];pair=out["comparisons"]["41"]["A-41"]["swap_obj"]
    out["decision"]={"min_gain_3_vs_A_and_base":r["B-41"]["swap_obj"]["rank"]>=max(r[n]["swap_obj"]["rank"] for n in ("A-41","base"))+3,
                     "positive_ci_vs_A":pair["ci"][0]>0,
                     "retrieval_within_1pp":all(r["B-41"]["retrieval"][key]["10"]>=r["base"]["retrieval"][key]["10"]-.01*n for key,n in [("t2i",5000),("i2t",1000)])}
    return out

if __name__=="__main__":
    root=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent
    print(json.dumps(analyze(root),ensure_ascii=False,indent=2,allow_nan=False))
