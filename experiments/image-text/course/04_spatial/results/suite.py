import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parent
OLD=Path("/workspace/challenge-exp5/weak-target-gain-20261124-v1")
sys.path.insert(0,str(OLD))
import experiment as prev
import numpy as np
import torch
from torch.nn import functional as F
from safetensors.torch import load_file,save_file
from transformers import AutoModel,AutoProcessor
from model import Cache,Heads
from data import read,store,hashfile,HARD
from variants import views

METHODS=["rewrite","mirror","composite","rank","distill","roi","roi_sham"]
ROLE=["role_easy","role_hard"]
SEEDS=[41,42,43]
def pin():
    version=read(OLD/"complete.json")["hashes"]
    assert version["dataset.json"]=="cf93d81d794f311cca88d141f3bbafbe35812cfd83f46c903164ff262bd63e0a"
    for n in ("dataset.json","scores.json","training.json"):assert hashfile(OLD/n)==version[n]
    return read(OLD/"dataset.json")
def base_model():
    path=prev.OLD/"models/siglip"
    assert hashfile(path/"model.safetensors")==read(OLD/"frozen.json")["weight_hashes"]["model.safetensors"]
    torch.set_num_threads(3);torch.set_float32_matmul_precision("highest")
    p=AutoProcessor.from_pretrained(path,local_files_only=True,use_fast=False)
    m=AutoModel.from_pretrained(path,local_files_only=True,torch_dtype=torch.float32,attn_implementation="sdpa").to("cuda").eval().requires_grad_(False)
    return m,p
def checkpoint(method,seed):
    if method in ("A","B"):return OLD/f"head-{method}-{seed}.safetensors"
    return ROOT/f"head-{method}-{seed}.safetensors"

def fit(seed,method,model,cache,rows,ref,nat_teacher):
    head=Heads(model).requires_grad_(True).train()
    assert prev.fingerprint(head)==ref
    opt=torch.optim.AdamW(head.parameters(),lr=.00002,weight_decay=.01)
    def ix(vals,mode):
        index=cache.ii if mode=="v" else cache.ti
        return torch.tensor([index[v] for v in vals],device="cuda")
    reg=method in ("roi","roi_sham")
    ordered=torch.Generator().manual_seed(seed);torch.manual_seed(seed)
    order=hashlib.sha256();history=[]
    scale=model.logit_scale.exp().detach();bias=model.logit_bias.detach()
    for epoch in range(3):
        perm=torch.randperm(len(rows),generator=ordered);order.update(perm.numpy().tobytes())
        losses=[]
        for batch in perm.split(32):
            br=[rows[i] for i in batch.tolist()]
            natural=[r["natural"] for r in br];orig=[r["path"] for r in br]
            positives=[];negatives=[];relation_images=[]
            for r in br:
                v,p,n=r["path"],r["pos"],r["neg"]
                if method=="rewrite" and epoch==1:p,n=r["rpos"],r["rneg"]
                if method=="mirror" and epoch==1 and r["kind"]=="space":v,p,n=r["flip"],n,p
                if method=="composite" and epoch<2 and r["kind"]=="space":
                    v=r["composite"][epoch]
                    if epoch==1:p,n=n,p
                if method=="role_easy" and r.get("alternative"):n=r["alternative"]
                relation_images.append(v);positives.append(p);negatives.append(n)
            vi=ix(orig,"v");ti=ix(natural,"t");images=head.visual(cache.v[vi])
            relimages=images if orig==relation_images else head.visual(cache.v[ix(relation_images,"v")])
            nat,p,n=cache.text(head,ix(natural+positives+negatives,"t")).chunk(3)
            logits=scale*images@nat.T;targets=torch.arange(len(br),device="cuda")
            retrieval=(F.cross_entropy(logits,targets)+F.cross_entropy(logits.T,targets))*.5
            pos=scale*(relimages*p).sum(-1)+bias;neg=scale*(relimages*n).sum(-1)+bias
            binary=(F.softplus(-pos).mean()+F.softplus(neg).mean())*.5
            if method=="rank":binary=F.softplus(1-pos+neg).mean()
            loss=(retrieval+binary)*.5
            if method=="distill":
                f,t=nat_teacher
                target=scale*f[vi]@t[ti].T
                kl=lambda a,b:F.kl_div(a.log_softmax(-1),b.softmax(-1),reduction="batchmean")
                loss=loss+.1*(kl(logits,target)+kl(logits.T,target.T))
            if reg:
                cv=head.visual(cache.v[ix([z for r in br for z in r["crops"]],"v")]).reshape(len(br),2,-1)
                ct=cache.text(head,ix([z for r in br for z in r["nountexts"]],"t")).reshape(len(br),2,-1)
                m=scale*torch.bmm(cv,ct.transpose(1,2))
                diffs=torch.stack((m[:,0,0]-m[:,0,1],m[:,1,1]-m[:,1,0]),1)
                loss=loss+.2*F.softplus(-diffs if method=="roi" else diffs).mean()
            opt.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True);opt.step()
            losses.append(loss.item())
        history.append(float(np.mean(losses)))
    path=checkpoint(method,seed);tmp=path.with_suffix(".partial")
    save_file({k:v.detach().cpu().contiguous() for k,v in head.state_dict().items()},str(tmp));tmp.replace(path)
    assert order.hexdigest()==next(r["batch_order"] for r in read(OLD/"training.json") if r["seed"]==seed)
    return {"method":method,"seed":seed,"loss":history,"order":order.hexdigest(),"weights":hashfile(path)}

def train(role=False):
    data=pin();model,proc=base_model()
    if role:
        from sample import prepared
        extra,repl=prepared(data)
        rows=list(data["train"])
        for i,r in enumerate(repl):rows[i]=r
        assert all(r["kind"]=="action" for r in data["train"][:len(repl)])
    else:rows=views(data["train"],ROOT)
    images=[];texts=[]
    for r in rows:
        images.extend([r["path"],*r.get("crops",[]),*r.get("composite",[]),*([r["flip"]] if "flip" in r else [])])
        texts.extend([r["natural"],r["pos"],r["neg"],*r.get("nountexts",[])])
        texts.extend(r[k] for k in ("alternative","rpos","rneg") if k in r)
    cache=Cache(model,proc,images,texts);head=Heads(model).eval();cache.check(head);init=prev.fingerprint(head)
    with torch.no_grad():teacher=cache.features(head) if not role else None
    for method in (ROLE if role else METHODS):
        for seed in SEEDS:
            path=ROOT/f"run-{method}-{seed}.json"
            if path.is_file():
                assert read(path)["weights"]==hashfile(checkpoint(method,seed));continue
            torch.set_float32_matmul_precision("high")
            rec=fit(seed,method,model,cache,rows,init,teacher);store(path,rec)
            print("trained",method,seed,round(rec["loss"][-1],4),flush=True)

def eval_all():
    from sample import prepared
    data=pin();extra,_=prepared(data);model,proc=base_model()
    vi,te=prev.inputs(data);all_rows=extra["valse"]+extra["roles"]
    cache=Cache(model,proc,vi+[r["path"] for r in all_rows],te+[r[k] for r in all_rows for k in ("pos","neg")])
    h=Heads(model).eval();cache.check(h);s=model.logit_scale.exp().detach();b=model.logit_bias.detach()
    init={k:v.detach().clone() for k,v in h.state_dict().items()}
    def run(method,seed):
        name=method if method=="base" else f"{method}-{seed}"
        path=ROOT/("sc-"+name+".json")
        if path.is_file():return
        if method=="base":h.load_state_dict(init)
        else:
            state=load_file(str(checkpoint("B" if method=="interpolate" else method,seed)),device="cuda")
            if method=="interpolate":state={k:(init[k]+v)*.5 for k,v in state.items()}
            h.load_state_dict(state)
        with torch.no_grad():
            result=prev.evaluate(data,cache,h,s,b)
            v,t=cache.features(h)
            for split,rr in extra.items():
                result[split]=[]
                for i,r in enumerate(rr):
                    tid=[cache.ti[r[k]] for k in ("pos","neg")]
                    def score(p):return (s*v[cache.ii[p]]@t[tid].T+b).tolist()
                    result[split].append(dict(id=r["id"],s=score(r["path"]),wrong=score(rr[(i+1)%len(rr)]["path"]),
                                              group=r.get("unit",r.get("stratum")),verb=r.get("verb")))
        if method in ("base","A","B"):
            old=read(OLD/"scores.json")[name]
            assert result["retrieval"]==old["retrieval"]
            for part in ("hard","held","geometry","real"):
                for a,c in zip(result[part],old[part],strict=True):np.testing.assert_allclose(a["s"],c["s"],atol=.0002,rtol=.0001)
        store(path,result);print("evaluated",name,flush=True)
    run("base",None)
    for method in ["A","B",*METHODS,"interpolate",*ROLE]:
        for seed in SEEDS:run(method,seed)
    from multiview import evaluate_multiview
    if not (ROOT/"sc-multiview.json").exists():
        h.load_state_dict(init);evaluate_multiview(model,proc,cache,h,prev,data,extra,ROOT)
    from localize import evaluate_windows
    if not (ROOT/"localization.json").exists():evaluate_windows(model,proc,data,extra,read(ROOT/"sc-base.json"),ROOT)
    import time
    for seed in SEEDS:
        for _ in range(120):
            if (ROOT/f"run-teacher-{seed}.json").exists():break
            exitfile=ROOT/"teach.exit"
            if exitfile.is_file() and exitfile.read_text().strip()!="0":raise RuntimeError("See teach.log: teacher stage failed")
            time.sleep(5)
        run("teacher",seed)
    files=sorted([*ROOT.glob("sc-*.json"),*ROOT.glob("run-*.json"),ROOT/"samples.json",ROOT/"localization.json",ROOT/"protocol.txt",ROOT/"addendum.txt",ROOT/"teacher-targets.json",
                  *[ROOT/n for n in ("suite.py","sample.py","teacher.py","multiview.py","localize.py","variants.py")]])
    store(ROOT/"complete.json",{"sha256":{p.name:hashfile(p) for p in files},"base_sha":hashfile(OLD/"complete.json")})
    print("SUITE COMPLETE",flush=True)

if __name__=="__main__":
    action=sys.argv[1]
    if action=="train":train()
    elif action=="role":train(True)
    elif action=="evaluate":eval_all()
    else:raise ValueError(action)
