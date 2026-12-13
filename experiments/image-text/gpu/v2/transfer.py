"""Replay V1 references and evaluate V2 on the unchanged independent transfer sets."""
from collections import defaultdict
from pathlib import Path
import json
import time

from PIL import Image
import torch
from torch.nn import functional as F

from encode_regions import BASE, DEVICE, SiglipEncoder, REVISION, crop_box, load
from joint import JointBinder, Match, cosine, pair_mask
from pilot import (COLORS, CFG, RUN, Corpus, PREDICATES, amp, read, record, resource,
                   restore, sha, verify_freeze, write)


def json_at(path):
    return json.loads(path.read_bytes())


def proposals():
    boxes=[]
    for n in (2,3):
        boxes.extend([x/n,y/n,(x+1)/n,(y+1)/n] for y in range(n) for x in range(n))
    for width in (.34,.58):
        for y in (.25,.5,.75):
            for x in (.25,.5,.75):
                boxes.append([max(0,x-width/2),max(0,y-width/2),min(1,x+width/2),min(1,y+width/2)])
    return boxes


@torch.inference_mode()
def project_text(enc, texts):
    pooled=[]
    for off in range(0,len(texts),128):
        batch=enc.processor(text=texts[off:off+128],padding="max_length",truncation=True,
                            max_length=64,return_tensors="pt")
        pooled.append(enc.model.text_model(input_ids=batch["input_ids"].to(DEVICE),return_dict=True).pooler_output.float())
    return torch.cat(pooled)


@torch.inference_mode()
def encode(enc, images, boxes, representation):
    pixels=enc.processor(images=images,return_tensors="pt")["pixel_values"].to(DEVICE,enc.dtype)
    token=enc.model.vision_model(pixel_values=pixels,return_dict=True).last_hidden_state
    n=len(boxes)
    if representation=="crop":
        crops=[crop_box(im,b) for im in images for b in boxes]
        pooled=[]
        for off in range(0,len(crops),96):
            x=enc.processor(images=crops[off:off+96],return_tensors="pt")["pixel_values"].to(DEVICE,enc.dtype)
            pooled.append(enc.model.vision_model(pixel_values=x,return_dict=True).pooler_output)
        return torch.cat(pooled).view(len(images),n,768),token
    from encode_regions import region_grid
    b=len(images)
    grid=region_grid(torch.tensor(boxes,device=DEVICE)[None].expand(b,-1,-1),4).view(b,n*4,4,2)
    fmap=token.float().view(b,14,14,768).permute(0,3,1,2)
    roi=F.grid_sample(fmap,grid,padding_mode="border",align_corners=False)
    x=roi.permute(0,2,3,1).reshape(b*n,16,768).to(enc.dtype)
    return enc.model.vision_model.head(x).reshape(b,n,768),token


def evidence_score(matrix):
    values=matrix.flatten(1)
    return values.logsumexp(-1)-torch.isfinite(values).sum(-1).float().log()


def strict(matrix):
    a,b=matrix
    return a[0]>a[1] and b[1]>b[0] and a[0]>b[0] and b[1]>a[1]


@torch.inference_mode()
def old_roi(split):
    """Numerically reproduce GPU-V1 Gaussian ROI pooling with frozen cosine classification."""
    corpus=Corpus(split)
    x=(torch.arange(14,device=DEVICE)+.5)/14
    y,x=torch.meshgrid(x,x,indexing="ij")
    centers=torch.stack((x.flatten(),y.flatten()),dim=-1)
    top1,top5=[],[]
    for k in range(0,len(corpus.rows),24):
        b=corpus.features["boxes"][k:k+24].to(DEVICE)
        center=(b[...,:2]+b[...,2:])/2
        half=(b[...,2:]-b[...,:2]).clamp_min(1/14)/2
        dist=(centers[None,None]-center[...,None,:])/half[...,None,:]
        pooled=(-.5*dist.square().sum(-1)).softmax(-1) @ corpus.patches[k:k+24].to(DEVICE).float()
        rank=(cosine(pooled)@cosine(corpus.categories).T).topk(5).indices.cpu()
        target=corpus.targets[k:k+24]
        valid=target!=-100
        top1.extend((rank[...,0]==target)[valid].tolist())
        top5.extend((rank==target[...,None]).any(-1)[valid].tolist())
    return dict(top1=record(top1),top5=record(top5))


def configure():
    if read("freeze.json")["thinking"]:
        yield from [("OFF","thinking.pt","read",1),
                    *[(f"ON{i}","thinking.pt","think",i) for i in (1,2,4,8)]]
    else:
        yield from [("BIND","bind.pt","bind",1),("READ","read.pt","read",1)]


@torch.inference_mode()
def run():
    verify_freeze()
    start=time.time()
    ext=BASE/"data/external"
    v1=BASE/"run"
    named=[ext/"whatsup.json",ext/"sugarcrepe_pp.json",v1/"external_metrics.json",
           v1/"metrics.json",v1/"A_predictions.json"]
    write("transfer_freeze.json",dict(files={str(p):sha(p) for p in named},
                                     code=sha(Path(__file__)),model=read("freeze.json")["thinking"]))
    orig=json_at(v1/"external_metrics.json")
    original_gqa=json_at(v1/"metrics.json")
    roi={s:old_roi(s) for s in ("val","test")}
    repre=read("representation.json")["selected"]
    matcher=restore(Match().to(DEVICE),"match.pt").eval()
    model=JointBinder().to(DEVICE).eval()
    models=list(configure())
    states={ck:load(RUN/ck) for _,ck,_,_ in models}

    # The original GQA captions omit color. Use the same contrast cohort as V1/A.
    corpus=Corpus("test")
    v1_pairs=json_at(v1/"A_predictions.json")
    ids={r["id"]:i for i,r in enumerate(corpus.rows)}
    swap=[]
    for k in range(0,len(v1_pairs),CFG["batch"]):
        chunk=v1_pairs[k:k+CFG["batch"]]
        q1,q2=[],[]
        output=[]
        for a in chunk:
            i=ids[a["id"]]
            row=corpus.rows[i]
            l,p,r=row["edges"][0]
            names=[row["names"][l],row["names"][r]]
            q1.append((i,dict(names=names,attrs=[None,None],predicates=[p])))
            q2.append((i,dict(names=names[::-1],attrs=[None,None],predicates=[p])))
            output.append(dict(id=a["id"],A=a["scores"]))
        inp=[corpus.input(q,repre) for q in (q1,q2)]
        for tag,ck,mode,depth in models:
            model.load_state_dict(states[ck])
            with amp():
                values=torch.stack([evidence_score(model(x,matcher,mode,depth)) for x in inp],dim=-1).tolist()
            for r,val in zip(output,values):
                r[tag]=val
        swap.extend(output)
    write("test_role_swap_same_as_v1.json",swap)
    cmp={tag:record(r[tag][0]>r[tag][1] for r in swap) for tag in ("A",*[x[0] for x in models])}
    cmp["V1_B"]=original_gqa["B"]["role_swap"]
    cmp["V1_C4"]=original_gqa["C4"]["role_swap"]

    w=json_at(ext/"whatsup.json")
    sugar=[r for r in json_at(ext/"sugarcrepe_pp.json") if r["color"]]
    assert all(sha(BASE/r["image"])==r["image_sha256"] for r in w+sugar)
    enc=SiglipEncoder(REVISION,precision="bfloat16")
    vocab=load(BASE/"data/vocabulary.pt")
    masks=vocab["masks"].float()
    pred=((vocab["types"].float()*masks[...,None]).sum(1)/masks.sum(1,keepdim=True).clamp_min(1)).to(DEVICE)
    colors=vocab["colors"].to(DEVICE)
    names=sorted({v for r in w for a,_,b in r["queries"] for v in (a,b)} |
                 {a for r in sugar for a,_ in r["color"]})
    text=dict(zip(names,project_text(enc,names)))
    grid=proposals()
    boxes=torch.tensor(grid,device=DEVICE)
    result=[]
    for k in range(0,len(w),8):
        group=w[k:k+8]
        images=[]
        for r in group:
            with Image.open(BASE/r["image"]) as im:
                images.append(im.convert("RGB"))
        features,patches=encode(enc,images,grid,repre)
        options=[q for row in group for q in row["queries"]]
        n=len(options)
        geom=boxes[None].expand(n,-1,-1)
        valid=torch.ones(geom.shape[:2],device=DEVICE,dtype=torch.bool)
        lexical=torch.stack([torch.stack((text[l],text[r])) for l,_,r in options])
        rel=pred[torch.tensor([PREDICATES.index(p) for _,p,_ in options],device=DEVICE)]
        inputs=(features.repeat_interleave(4,dim=0),geom,valid,lexical,torch.zeros_like(lexical),
                rel,patches.repeat_interleave(4,dim=0))
        predictions=[dict(id=row["id"],queries=row["queries"]) for row in group]
        for tag,ck,mode,depth in models:
            model.load_state_dict(states[ck])
            with amp():
                scores=evidence_score(model(inputs,matcher,mode,depth)).view(len(group),4).tolist()
            for d,s in zip(predictions,scores):
                d[tag]=s
        result.extend(predictions)
    groups=defaultdict(dict)
    for r in result:
        l,p,b=r["queries"][0]
        groups[l,b][p]=r
    paired=[]
    for group in groups.values():
        for p,q in (("left of","right of"),("on","under")):
            if p in group and q in group:
                a,b=group[p],group[q]
                i=[v[1] for v in a["queries"]].index(q)
                j=[v[1] for v in b["queries"]].index(p)
                paired.append(dict(ids=[a["id"],b["id"]],**{tag:[[a[tag][0],a[tag][i]],[b[tag][j],b[tag][0]]]
                                     for tag,_,_,_ in models}))
    metrics={tag:dict(image=record(r[tag][0]>max(r[tag][1:]) for r in result),
                      strict_2x2=record(strict(r[tag]) for r in paired),
                      full_group=record(all(r[tag][0]>max(r[tag][1:]) for r in g.values()) for g in groups.values() if len(g)==4))
             for tag,_,_,_ in models}
    write("test_whatsup.json",result)
    write("test_whatsup_2x2.json",paired)
    sugar_results=[]
    for r in sugar:
        with Image.open(BASE/r["image"]) as im:
            v,_=encode(enc,[im.convert("RGB")],grid,repre)
        lexical=torch.stack([text[t] for t,_ in r["color"]])[None]
        attrs=colors[[COLORS.index(c) for _,c in r["color"]]]
        valid=torch.ones(v.shape[:2],device=DEVICE,dtype=torch.bool)
        with amp():
            s=matcher(v,lexical,paired=True)/4
            h=(cosine(v)@cosine(attrs).T)*5
            matrices=[(s[:,:,0]+h[:,:,i])[:,:,None]+(s[:,:,1]+h[:,:,j])[:,None,:] for i,j in ((0,1),(1,0))]
            score=[evidence_score(m.masked_fill(~pair_mask(valid),-torch.inf)).item() for m in matrices]
        sugar_results.append(dict(id=r["id"],scores=score))
    write("test_sugar_color.json",sugar_results)
    assert len(w)==orig["whatsup"]["A"]["image"]["total"] and len(sugar)==orig["sugarcrepe_pp"]["A_color_subset"]["total"]
    write("transfer_metrics.json",dict(old_roi_gaussian_native=roi,gqa_role_swap=cmp,whatsup=metrics,
           sugar_color=record(r["scores"][0]>r["scores"][1] for r in sugar_results),
           historical_external=orig,**resource(start)))


if __name__=="__main__":
    run()
