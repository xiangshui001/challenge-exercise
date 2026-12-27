import os
import subprocess
from pathlib import Path

out=subprocess.check_output(["nvidia-smi","--query-gpu=index,uuid,memory.used,utilization.gpu","--format=csv,noheader,nounits"],text=True)
cards=[[v.strip() for v in row.split(",")] for row in out.splitlines()]
idle=next(c for c in cards if c[0] in ("1","2") and int(c[2])<1200 and int(c[3])<3)
os.environ["CUDA_VISIBLE_DEVICES"]=idle[1]
import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor
from apply_adapter import load_weak_model
from data import ROOT, OLD, hashfile, read, store

torch.set_num_threads(3)
torch.set_float32_matmul_precision("highest")
base=OLD/"models/siglip";head=ROOT/"head-B-41.safetensors"
expected=next(r["weight_sha256"] for r in read(ROOT/"training.json") if r["arm"]=="B" and r["seed"]==41)
assert hashfile(head)==expected
processor=AutoProcessor.from_pretrained(base,use_fast=False,local_files_only=True)
model=load_weak_model(base,head)
d=read(ROOT/"dataset.json");pred=read(ROOT/"scores.json")["B-41"]

@torch.inference_mode()
def direct(path,texts,device):
    with Image.open(path) as photo:
        inputs=processor(images=photo.convert("RGB"),text=texts,return_tensors="pt",padding="max_length",max_length=64,truncation=True)
    return model(**inputs.to(device)).logits_per_image[0].cpu().numpy()

cpu_errors=[]
for i in (0,37,149):
    r=d["hard"][i];values=direct(r["path"],r["texts"],"cpu")
    cpu_errors.append(float(abs(values-pred["hard"][i]["s"]).max()))
    assert (np.sign(values)==np.sign(pred["hard"][i]["s"])).all()

model.to("cuda")
checks={}
for key in ("hard","held","geometry","real"):
    errors=[];sign_diffs=rank_diffs=0
    for r,cache in zip(d[key],pred[key],strict=True):
        assert r["id"]==cache["id"]
        if key=="hard":values=direct(r["path"],r["texts"],"cuda")
        elif key=="held":values=direct(r["path"],[r["pos"],r["neg"]],"cuda")
        else:values=np.concatenate([direct(p,r["texts"],"cuda") for p in r["images"]])
        v=np.asarray(cache["s"])
        errors.extend(abs(values-v));sign_diffs+=int((np.sign(values)!=np.sign(v)).sum())
        def rank(a):
            if key=="hard":return [min(a[:2])>a[2]]
            if key=="held":return [a[0]>a[1]]
            return [a[0]>a[1],a[2]>a[3]]
        rank_diffs+=sum(x!=y for x,y in zip(rank(values),rank(v)))
    checks[key]={"n_logits":len(errors),"max_abs_error":float(max(errors)),"sign_diffs":int(sign_diffs),"rank_diffs":int(rank_diffs)}
assert all(r["sign_diffs"]==0 and r["rank_diffs"]==0 for r in checks.values()),checks
store(ROOT/"loader-check.json",{"model":"B-41","gpu_checks":checks,"cpu_sample_n_logits":9,"cpu_sample_max_abs_error":max(cpu_errors),"weight_sha256":expected})
print("VERIFY COMPLETE",checks)
