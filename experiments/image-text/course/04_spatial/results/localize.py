"""Inference on explicit horizontal comparisons, without using annotated test boxes."""
import copy
from collections import defaultdict
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from variants import RX
from data import store

def evaluate_windows(model,proc,data,extra,baseline,root):
    tasks=defaultdict(set)
    def add(p,t):
        match=RX.fullmatch(t.strip())
        if match:tasks[p].add(t)
    for k in ("hard","held","real","geometry","valse","roles"):
        rows=(extra if k in extra else data)[k]
        for i,r in enumerate(rows):
            texts=r.get("texts") or [r["pos"],r["neg"]]
            paths=r.get("images") or [r["path"]]
            for p in paths:
                for t in texts:add(p,t)
            if k in ("held","valse","roles"):
                for t in texts:add(rows[(i+1)%len(rows)]["path"],t)
    assert not any(RX.fullmatch(t["text"].strip()) for t in data["captions"])
    words=sorted({word for ts in tasks.values() for t in ts for word in RX.fullmatch(t.strip()).group(1,3)})
    def normalized(v):return F.normalize((v if isinstance(v,torch.Tensor) else v.pooler_output).float(),dim=-1)
    lookup={}
    with torch.inference_mode():
        for i in range(0,len(words),32):
            batch=words[i:i+32];inputs=proc(text=["a photo of the "+w+"." for w in batch],return_tensors="pt",padding="max_length",max_length=64,truncation=True).to("cuda")
            lookup.update(zip(batch,normalized(model.get_text_features(**inputs))))
        predictions={}
        for p,ts in sorted(tasks.items()):
            crops=[];xs=[]
            with Image.open(p) as source:
                im=source.convert("RGB")
                for w,h in ((.25,.45),(.45,.70),(.65,.90)):
                    for x in np.linspace(w/2,1-w/2,5):
                        for y in np.linspace(h/2,1-h/2,3):
                            crops.append(im.crop((round((x-w/2)*im.width),round((y-h/2)*im.height),
                                                  round((x+w/2)*im.width),round((y+h/2)*im.height))))
                            xs.append(x)
            features=[]
            for j in range(0,len(crops),16):
                inp=proc(images=crops[j:j+16],return_tensors="pt").to("cuda")
                features.append(normalized(model.get_image_features(**inp)))
            features=torch.cat(features)
            x=torch.tensor(xs,device="cuda");left=x[:,None]+.035<x[None,:]
            for t in ts:
                a,rel,b=RX.fullmatch(t.strip()).groups()
                wa=(model.logit_scale.exp()*(features@lookup[a])).softmax(0)
                wb=(model.logit_scale.exp()*(features@lookup[b])).softmax(0)
                joint=wa[:,None]*wb[None,:]
                margin=float(torch.log((joint[left].sum()+1e-12)/(joint[left.T].sum()+1e-12)).item())
                predictions[p,t]=margin if rel.lower()=="left" else -margin
    coverage={}
    for name,mult in (("local",1),("local_reflect",-1)):
        result=copy.deepcopy(baseline)
        for k in ("hard","held","real","geometry","valse","roles"):
            rows=(extra if k in extra else data)[k];hits=0
            for i,(r,rec) in enumerate(zip(rows,result[k],strict=True)):
                texts=r.get("texts") or [r["pos"],r["neg"]];paths=r.get("images") or [r["path"]]
                for j,p in enumerate(paths):
                    for c,t in enumerate(texts):
                        if (p,t) in predictions:
                            rec["s"][j*len(texts)+c]=mult*predictions[p,t];hits+=1
                if k in ("held","valse","roles"):
                    wrong=rows[(i+1)%len(rows)]["path"];key="mismatch" if k=="held" else "wrong"
                    for c,t in enumerate(texts):
                        if (wrong,t) in predictions:rec[key][c]=mult*predictions[wrong,t]
            coverage[k]=hits
        store(root/f"sc-{name}.json",result)
    store(root/"localization.json",{"window_count":45,"images":len(tasks),"caption_coverage":coverage,"retrieval_coverage":0})
