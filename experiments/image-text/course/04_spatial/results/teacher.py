import hashlib
import sys
from pathlib import Path
from suite import OLD,ROOT,SEEDS,base_model,checkpoint,pin,prev
import numpy as np
import torch
from torch.nn import functional as F
from safetensors.torch import save_file
from transformers import AutoProcessor,Qwen2_5_VLForConditionalGeneration
from PIL import Image
from data import HARD,read,store,hashfile
from model import Cache,Heads

@torch.inference_mode()
def targets(rows):
    output=ROOT/"teacher-targets.json"
    if output.exists():
        records=read(output);assert [r["id"] for r in records]==[r["id"] for r in rows]
        return records
    ck=prev.OLD/"models/qwen";spec=read(HARD/"full_qwen.run.json")
    assert all(hashfile(ck/k)==v for k,v in spec["model_files"].items())
    proc=AutoProcessor.from_pretrained(ck,local_files_only=True,use_fast=False,min_pixels=spec["min_pixels"],max_pixels=spec["max_pixels"])
    proc.tokenizer.padding_side="left"
    q=Qwen2_5_VLForConditionalGeneration.from_pretrained(ck,torch_dtype=torch.bfloat16,local_files_only=True,attn_implementation="sdpa").to("cuda").eval()
    ids=spec["token_ids"];weight=q.lm_head.weight[ids].float();records=[]
    for i in range(0,len(rows),4):
        batch=rows[i:i+4];ims=[];texts=[]
        for r in batch:
            with Image.open(r["path"]) as im:rgb=im.convert("RGB")
            for k in ("pos","neg"):
                ims.append(rgb)
                message=[{"type":"image"},{"type":"text","text":spec["prompt"].format(caption=r[k])}]
                texts.append(proc.apply_chat_template([{"role":"user","content":message}],tokenize=False,add_generation_prompt=True))
        token=proc(text=texts,images=ims,return_tensors="pt",padding=True).to("cuda")
        hs=q.model(**token,return_dict=True,use_cache=False).last_hidden_state[:,-1].float()
        two=F.linear(hs,weight)
        if i==0:
            direct=q(**token,return_dict=True,use_cache=False,logits_to_keep=1).logits[:,-1,ids].float()
            assert (two-direct).abs().max()<.25
        ms=(two[:,0]-two[:,1]).reshape(-1,2).tolist()
        records.extend(dict(id=r["id"],margins=m) for r,m in zip(batch,ms))
        if (i+4)%256==0:print("teacher training pictures",i+4,flush=True)
    store(output,records);return records

def main():
    rows=pin()["train"];values=targets(rows);torch.cuda.empty_cache()
    soft=torch.tensor([r["margins"] for r in values],device="cuda").div(2).sigmoid()
    model,proc=base_model()
    cache=Cache(model,proc,[r["path"] for r in rows],[r[k] for r in rows for k in ("pos","neg","natural")])
    def index(k):return torch.tensor([(cache.ii if k=="path" else cache.ti)[r[k]] for r in rows],device="cuda")
    image,natural,p,n=map(index,("path","natural","pos","neg"))
    scale=model.logit_scale.exp().detach();bias=model.logit_bias.detach()
    for seed in SEEDS:
        path=ROOT/f"run-teacher-{seed}.json"
        if path.exists():continue
        head=Heads(model).requires_grad_(True).train();assert prev.fingerprint(head)==read(OLD/"frozen.json")["initial_heads"]
        torch.manual_seed(seed);order=torch.Generator().manual_seed(seed);digest=hashlib.sha256()
        opt=torch.optim.AdamW(head.parameters(),lr=2e-5,weight_decay=.01)
        torch.set_float32_matmul_precision("high");losses=[]
        for ep in range(3):
            perm=torch.randperm(len(rows),generator=order);digest.update(perm.numpy().tobytes());epoch=[]
            for batch in perm.split(32):
                ix=batch.to("cuda");img=head.visual(cache.v[image[ix]])
                nat,pt,nt=cache.text(head,torch.cat((natural[ix],p[ix],n[ix]))).chunk(3)
                scores=scale*img@nat.T;y=torch.arange(len(ix),device="cuda")
                ret=(F.cross_entropy(scores,y)+F.cross_entropy(scores.T,y))*.5
                pos=scale*(img*pt).sum(-1)+bias;neg=scale*(img*nt).sum(-1)+bias
                binary=(F.softplus(-pos).mean()+F.softplus(neg).mean())*.5
                softloss=F.binary_cross_entropy_with_logits(torch.stack((pos,neg),1)*.5,soft[ix])
                loss=(ret+binary)*.5+.8*softloss
                opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(head.parameters(),1,error_if_nonfinite=True);opt.step()
                epoch.append(loss.item())
            losses.append(float(np.mean(epoch)))
        out=checkpoint("teacher",seed);save_file({k:v.detach().cpu().contiguous() for k,v in head.state_dict().items()},str(out))
        assert digest.hexdigest()==next(r["batch_order"] for r in read(OLD/"training.json") if r["seed"]==seed)
        store(path,dict(method="teacher",seed=seed,order=digest.hexdigest(),weights=hashfile(out),loss=losses))
        print("trained teacher",seed,flush=True)
if __name__=="__main__":main()
