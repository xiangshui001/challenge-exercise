import collections
import hashlib
import json
import os
import subprocess
from pathlib import Path

from data import HARD, OLD, ROOT, hashfile, lines, read, store

def select_gpu():
    out=subprocess.check_output(["nvidia-smi","--query-gpu=index,uuid,memory.used,memory.free,utilization.gpu","--format=csv,noheader,nounits"],text=True)
    cards=[[s.strip() for s in line.split(",")] for line in out.splitlines()]
    free=[r for r in cards if r[0] in ("1","2") and int(r[2])<1200 and int(r[3])>40000 and int(r[4])<3]
    if not free:raise RuntimeError("Project cards busy; rerun when idle")
    gpu=max(free,key=lambda r:int(r[3]));os.environ["CUDA_VISIBLE_DEVICES"]=gpu[1]
    return gpu[0]

GPU=select_gpu()
import numpy as np
import torch
from safetensors.torch import load_file, save_file
from torch.nn import functional as F
from transformers import AutoModel, AutoProcessor
from model import Cache, Heads

SEEDS=[41,42,43]
def fingerprint(head):
    h=hashlib.sha256()
    for p in head.state_dict().values():h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def fit(seed,arm,model,cache,rows,scale,bias,init):
    head=Heads(model).to("cuda").requires_grad_(True).train()
    assert fingerprint(head)==init
    opt=torch.optim.AdamW(head.parameters(),lr=2e-5,weight_decay=.01)
    image_indices=torch.tensor([cache.ii[r["path"]] for r in rows],device="cuda")
    def text_indices(strings):return torch.tensor([cache.ti[x] for x in strings],device="cuda")
    pos=text_indices([r["pos"] for r in rows]);natural=text_indices([r["natural"] for r in rows])
    neg=text_indices([r["neg"] if arm=="B" else rows[r["control_index"]]["neg"] for r in rows])
    rng=torch.Generator().manual_seed(seed);history=[];order=hashlib.sha256()
    torch.manual_seed(seed)
    for epoch in range(3):
        losses=[]
        perm=torch.randperm(len(rows),generator=rng);order.update(perm.numpy().tobytes())
        for batch in perm.split(32):
            ix=batch.to("cuda");idx=torch.cat([natural[ix],pos[ix],neg[ix]])
            featv=head.visual(cache.v[image_indices[ix]])
            nat,p,n=cache.text(head,idx).chunk(3)
            scores=scale*featv@nat.T
            target=torch.arange(len(ix),device="cuda")
            natural_loss=(F.cross_entropy(scores,target)+F.cross_entropy(scores.T,target))/2
            positive=scale*(featv*p).sum(-1)+bias;negative=scale*(featv*n).sum(-1)+bias
            binary=(F.softplus(-positive).mean()+F.softplus(negative).mean())/2
            loss=(natural_loss+binary)/2
            assert torch.isfinite(loss)
            opt.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True)
            opt.step();losses.append(loss.detach().item())
        history.append(float(np.mean(losses)))
    path=ROOT/f"head-{arm}-{seed}.safetensors"
    save_file({k:v.detach().contiguous().cpu() for k,v in head.state_dict().items()},str(path))
    return dict(seed=seed,arm=arm,epochs=history,steps=3*((len(rows)+31)//32),batch_order=order.hexdigest(),weight_sha256=hashfile(path))

def inputs(d):
    v=[];t=[]
    for r in d["hard"]:v.append(r["path"]);t.extend(r["texts"])
    for r in d["held"]:v.append(r["path"]);t.extend([r["pos"],r["neg"]])
    for r in d["real"]+d["geometry"]:v.extend(r["images"]);t.extend(r["texts"])
    return v+[r["path"] for r in d["retrieval"]],t+[r["text"] for r in d["captions"]]

def evaluate(d,cache,head,scale,bias):
    head.eval();images,texts=cache.features(head)
    def logit(p,t):return ((images[cache.ii[p]]@texts[[cache.ti[x] for x in t]].T)*scale+bias).cpu().tolist()
    records={}
    records["hard"]=[dict(id=r["id"],type=r["cat"],s=logit(r["path"],r["texts"])) for r in d["hard"]]
    records["held"]=[dict(id=r["id"],type=r["kind"],pair=r["pair"],s=logit(r["path"],[r["pos"],r["neg"]]),
                           mismatch=logit(d["held"][(i+1)%len(d["held"])]["path"],[r["pos"],r["neg"]])) for i,r in enumerate(d["held"])]
    for k in ("real","geometry"):
        records[k]=[dict(id=r["id"],s=[z for p in r["images"] for z in logit(p,r["texts"])],gold=r["gold"]) for r in d[k]]
    vr=d["retrieval"];tr=d["captions"]
    ix={r["image_id"]:i for i,r in enumerate(vr)};owners=np.array([ix[r["image_id"]] for r in tr])
    sim=(images[[cache.ii[r["path"]] for r in vr]]@texts[[cache.ti[r["text"]] for r in tr]].T).cpu().numpy()
    order=np.argsort(-sim,axis=1,kind="stable")
    i2t=(owners[order]==np.arange(len(vr))[:,None]).argmax(1)+1
    order=np.argsort(-sim.T,axis=1,kind="stable")
    t2i=(order==owners[:,None]).argmax(1)+1
    records["retrieval"]={"i2t_ranks":i2t.tolist(),"t2i_ranks":t2i.tolist()}
    return records

def main():
    fs=read(ROOT/"data-freeze.json")
    assert hashfile(ROOT/"dataset.json")==fs["dataset_sha256"] and hashfile(ROOT/"protocol.txt")==fs["protocol_sha256"]
    d=read(ROOT/"dataset.json");rows=d["train"]
    arch=read(HARD/"full_siglip.run.json")
    ck=OLD/"models/siglip"
    assert all(hashfile(ck/n)==v for n,v in arch["model_files"].items())
    torch.set_num_threads(3);torch.set_float32_matmul_precision("highest")
    proc=AutoProcessor.from_pretrained(ck,local_files_only=True,use_fast=False)
    model=AutoModel.from_pretrained(ck,local_files_only=True,torch_dtype=torch.float32,attn_implementation="sdpa").to("cuda").eval().requires_grad_(False)
    h=Heads(model).eval();init=fingerprint(h)
    scale=model.logit_scale.detach().exp();bias=model.logit_bias.detach()
    freeze={"data":fs,"initial_heads":init,"weight_hashes":arch["model_files"],"seeds":SEEDS,"gpu":GPU,
            "software":{"torch":str(torch.__version__),"transformers":__import__("transformers").__version__},
            "code":{n:hashfile(ROOT/n) for n in ("experiment.py","model.py","data.py","prepare.py","protocol.txt")},
            "trainable_parameters":sum(p.numel() for p in h.parameters())}
    store(ROOT/"frozen.json",freeze)
    tc=Cache(model,proc,[r["path"] for r in rows],[r[k] for r in rows for k in ("natural","pos","neg")])
    tc.check(h);del h
    histories=[]
    for seed in SEEDS:
        for arm in ("A","B"):
            # TF32 acceleration is common to both training arms; evaluation and cached pretraining use FP32.
            torch.set_float32_matmul_precision("high")
            rec=fit(seed,arm,model,tc,rows,scale,bias,init);histories.append(rec)
            print("Trained",arm,seed,"steps",rec["steps"],"loss",rec["epochs"],flush=True)
        assert histories[-1]["batch_order"]==histories[-2]["batch_order"]
    store(ROOT/"training.json",histories)
    del tc;torch.cuda.empty_cache();torch.set_float32_matmul_precision("highest")
    ev=Cache(model,proc,*inputs(d));h=Heads(model).eval();ev.check(h)
    result={}
    for name in ["base"]+[a+"-"+str(s) for s in SEEDS for a in ("A","B")]:
        if name!="base":h.load_state_dict(load_file(str(ROOT/f"head-{name}.safetensors"),device="cuda"))
        with torch.no_grad(): result[name]=evaluate(d,ev,h,scale,bias)
        if name=="base":
            previous=lines(HARD/"full_siglip.jsonl")
            for old,new in zip(previous,result[name]["hard"],strict=True):
                assert old["id"]==new["id"]
                np.testing.assert_allclose(scale.item()*np.array(old["scores"]["original"])+bias.item(),new["s"],atol=.0015,rtol=.0003)
        print("Evaluated",name,flush=True)
    store(ROOT/"scores.json",result)
    store(ROOT/"complete.json",{"hashes":{n:hashfile(ROOT/n) for n in ("scores.json","training.json","frozen.json","dataset.json","data-freeze.json")},
                                 "peak_GiB":round(torch.cuda.max_memory_allocated()/1024**3,2)})
    print("EXPERIMENT COMPLETE",flush=True)

if __name__=="__main__":main()
