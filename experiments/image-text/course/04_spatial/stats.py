"""Pure NumPy/stdlib reconstruction from sealed predictions; no model, images or GPU."""
from collections import Counter,defaultdict
import hashlib
import json
import math
from pathlib import Path
import sys
import numpy as np

MAIN=["rewrite","mirror","composite","rank","distill","roi","interpolate","role_hard","teacher","multiview"]
METHODS=["base","A","B",*MAIN,"roi_sham","role_easy","local","local_reflect"]
FIXED={"base","local","local_reflect","multiview","global_contrast"}
def condition(method,seed=41):
    return method if method in FIXED else f"{method}-{seed}"
def control(method):
    if method=="role_hard":return "role_easy"
    if method=="multiview" or method=="local":return "base"
    return "B"
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def metrics(run,samples):
    out={}
    def rel(label,rows,kind):
        a=np.asarray([r["s"] for r in rows]);ids=[r["id"] for r in rows]
        if kind=="hard":pos,neg=a[:,:2],a[:,2]
        else:pos,neg=a[:,:1],a[:,1]
        out[label]=dict(ids=ids,rank=pos.min(1)>neg,both=(pos>0).all(1)&(neg<0),pos_yes=pos>0,foil_yes=neg>0)
        if kind!="hard":
            off=np.asarray([r["wrong" if "wrong" in r else "mismatch"] for r in rows])
            out[label]["wrong_rank"]=off[:,0]>off[:,1]
            out[label]["wrong_both"]=(off[:,0]>0)&(off[:,1]<0)
    for k in ("hard","held","valse","roles"):
        rows=run[k];rel(k,rows,k)
        if k in ("hard","held","valse"):
            f="group" if k=="valse" else "type"
            for g in sorted({r[f] for r in rows}):rel(g,[r for r in rows if r[f]==g],k)
    for k in ("real","geometry"):
        rows=run[k];scores=np.asarray([r["s"] for r in rows]).reshape(-1,2,2);lbl=np.asarray([r["gold"] for r in rows]).reshape(-1,2,2)
        truth=scores*lbl>0
        out[k]=dict(ids=[r["id"] for r in rows],four=truth.all((1,2)),cells=truth,flips=truth.all(1),
                    pair_rank=((scores[:,:,0]-scores[:,:,1])*lbl[:,:,0]>0).all(1))
    by=defaultdict(list)
    for r,meta in zip(run["roles"],samples["roles"],strict=True):
        assert r["id"]==meta["id"] and r["group"]==meta["unit"]
        by[r["group"]].append((r,meta))
    for label,split in (("role_pairs",None),("role_dev","dev"),("role_trainheld","train-held")):
        ids=[];rank=[];four=[]
        for unit,pair in by.items():
            (r1,m1),(r2,m2)=pair
            if split and m1["split"]!=split:continue
            assert m1["pos"]==m2["neg"] and m2["pos"]==m1["neg"]
            a,b=r1["s"];c,d=r2["s"]
            ids.append(unit);rank.append(a>b and c>d);four.append(a>0>b and c>0>d)
        out[label]=dict(ids=ids,pair_rank=np.array(rank),four=np.array(four))
    retrieval={}
    for k,vals in run["retrieval"].items():
        a=np.asarray(vals);assert len(a)==(1000 if k.startswith("i2t") else 5000)
        retrieval[k[:3]]={str(c):int((a<=c).sum()) for c in (1,5,10)}
    return out,retrieval

def difference(control,new):
    assert len(control)==len(new)
    d=new.astype(int)-control.astype(int);fix=int((d>0).sum());loss=int((d<0).sum());discord=fix+loss
    p=min(1.,2*sum(math.comb(discord,i) for i in range(min(fix,loss)+1))/2**discord)
    return {"n":len(d),"fix":fix,"loss":loss,"net":fix-loss,"p":p}
def holm(values):
    sorted_p=sorted(values,key=values.get);largest=0;out={}
    for i,key in enumerate(sorted_p):
        largest=max(largest,min(1.,(len(values)-i)*values[key]));out[key]=largest
    return out

def summarize(root):
    seal=read(root/"complete.json")
    for name,expected in seal["sha256"].items():assert sha(root/name)==expected,name
    samples=read(root/"samples.json")
    assert Counter(r["neg"] for r in samples["train"])==Counter(r["pos"] for r in samples["train"])==Counter(r["alternative"] for r in samples["train"])
    allrows=samples["train"]+samples["valse"]+samples["roles"]
    assert len({r["sha256"] for r in allrows})==len(allrows)
    ss={};binary={}
    for p in sorted(root.glob("sc-*.json")):
        name=p.stem[3:];r=read(p);vec,retrieval=metrics(r,samples)
        assert len(r["valse"])==len(samples["valse"])
        assert [x["id"] for x in r["valse"]]==[x["id"] for x in samples["valse"]]
        binary[name]=vec
        ss[name]={k:{"n":len(v["ids"]),**{m:int(x.sum()) for m,x in v.items() if m!="ids"}} for k,v in vec.items()}
        ss[name]["retrieval"]=retrieval
    assert len(ss)==44
    extra=read(root/"spatial-check.json")
    assert sha(root/"sc-global_contrast.json")==extra["scores_sha256"] and sha(root/"spatial_verifier.py")==extra["entry_sha256"]
    comparisons={};p_values={}
    for method in [*MAIN,"local","roi_sham"]:
        comp=control(method);perseed={}
        for seed in (41,42,43):
            ref=condition(comp,seed);n=condition(method,seed);details={}
            for grp,m in [("valse","rank"),("human","rank"),("other","rank"),("swap_obj","rank"),("hard","rank"),("space","rank"),("real","four"),("geometry","four"),("role_pairs","pair_rank")]:
                assert binary[ref][grp]["ids"]==binary[n][grp]["ids"]
                details[grp]=difference(binary[ref][grp][m],binary[n][grp][m])
            perseed[str(seed)]=details
        comparisons[method]=perseed
        if method in MAIN:p_values[method]=perseed["41"]["valse"]["p"]
    adjusted=holm(p_values)
    promoted={}
    for m in MAIN:
        v=ss[condition(m)];ctrl=ss[condition(control(m))];base=ss["base"]
        guard=all(v["retrieval"][d][k]>=base["retrieval"][d][k]-n*.01 for d,k,n in (("t2i","10",5000),("i2t","10",1000),("i2t","1",1000)))
        seeds=[comparisons[m][str(s)]["valse"]["net"] for s in (41,42,43)]
        promoted[m]=dict(fresh=adjusted[m]<.05 and seeds[0]>0,original=v["swap_obj"]["rank"]>=3+max(ctrl["swap_obj"]["rank"],base["swap_obj"]["rank"]),retrieval=guard,
                         stable=sum(i>0 for i in seeds)>=2 if m not in FIXED else seeds[0]>0)
    t=read(root/"teacher-targets.json")
    a=np.array([r["margins"] for r in t]);assert a.shape==(1024,2)
    return dict(runs=ss,comparisons=comparisons,adjusted=adjusted,initial_family_holm=holm({k:p_values[k] for k in MAIN[:8]}),promotion=promoted,
                teacher_training=dict(rank=int((a[:,0]>a[:,1]).sum()),both=int(((a[:,0]>0)&(a[:,1]<0)).sum())),
                sample_counts={k:len(samples[k]) for k in ("train","roles","valse")},local=read(root/"localization.json"))

if __name__=="__main__":
    root=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent
    print(json.dumps(summarize(root),ensure_ascii=False,indent=2,allow_nan=False))
