import collections
import gzip
import hashlib
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.optimize import linear_sum_assignment

ROOT=Path(__file__).resolve().parent
PROJECT=Path("/workspace/challenge-exp5")
MAN=PROJECT/"repo/data/local/manifests"
RAW=MAN.parent/"raw"
PHOTOS=RAW/"flickr30k-images"
HARD=Path("/root/challenge-grounding-confirm-20261122")
OLD=Path("/root/m0-followup-20261119")
PILOT=PROJECT/"pair-human-pilot-e2ebbd7526b6"

def read(path):return json.loads(path.read_bytes())
def lines(path):return [json.loads(x) for x in path.read_bytes().splitlines()]
def store(path,value):
    tmp=path.with_suffix(".partial")
    tmp.write_text(json.dumps(value,ensure_ascii=False,separators=(",",":"),allow_nan=False)+"\n")
    tmp.replace(path)
def hashfile(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def hashed(text):return hashlib.sha256(text.encode()).hexdigest()

def dhash(path):
    with Image.open(path) as im:
        g=np.asarray(im.convert("L").resize((9,8),Image.Resampling.LANCZOS))
    return int.from_bytes(np.packbits(g[:,1:]>g[:,:-1]).tobytes(),"big")

def drawings():
    folder=ROOT/"geometry";folder.mkdir(exist_ok=True)
    colors={"red":"#c82d36","blue":"#235bc1","green":"#198455","purple":"#8947ae","orange":"#d36b12","black":"#252831"}
    rng=random.Random(18331);rows=[]
    def draw_obj(d,shape,c,x,y,r):
        box=(x-r,y-r,x+r,y+r)
        if shape=="circle":d.ellipse(box,fill=colors[c])
        elif shape=="square":d.rectangle(box,fill=colors[c])
        else:d.polygon([(x,y-r),(x-r,y+r),(x+r,y+r)],fill=colors[c])
    for i in range(64):
        c1,c2=rng.sample(list(colors),2);s1,s2=rng.sample(["square","circle","triangle"],2)
        x=(rng.randint(65,78) if i%2==0 else rng.randint(178,191));y=rng.randint(76,168)
        dy=rng.randint(-8,8);jump=rng.randint(33,41);r1,r2=rng.randint(10,14),rng.randint(10,14)
        bg=rng.choice(["#efefeb","#e9e6e2","#e1e8e9"]);paths=[]
        target=f"the {c1} {s1}";ref=f"the {c2} {s2}"
        a,b=(target,ref) if i%4<2 else (ref,target)
        labels=[]; first_side=-1 if i%8<4 else 1
        for j,side in enumerate([first_side,-first_side]):
            im=Image.new("RGB",(256,256),bg);d=ImageDraw.Draw(im)
            draw_obj(d,s1,c1,x,y,r1);draw_obj(d,s2,c2,x+side*jump,y+dy,r2)
            path=folder/f"unit{i:02d}-{j}.png";im.save(path);paths.append(str(path))
            is_left=(side==1) if a==target else (side==-1)
            labels.extend([1,-1] if is_left else [-1,1])
        rows.append(dict(id=f"geometry-{i:02d}",images=paths,texts=[a.capitalize()+" is to the left of "+b+".",a.capitalize()+" is to the right of "+b+"."],gold=labels))
    return rows

def assemble():
    meta=read(RAW/"dataset_flickr30k.json")["images"]
    flickr={r["filename"]:r for r in meta if r["split"]=="train"}
    retrieval=[r for r in lines(MAN/"images.jsonl") if r["split"]=="test"]
    caps=[r for r in lines(MAN/"captions.jsonl") if r["split"]=="test"]
    assert len(retrieval)==1000 and len(caps)==5000
    hard=lines(HARD/"manifest.private.jsonl")
    assert len(hard)==150 and hashfile(HARD/"manifest.private.jsonl")=="6eae4adf4a617ad9004eb04cfb0248e8eba42cc678a79e211c228876fdb674db"
    for r in hard:
        name=Path(r["img"]).name
        options=[HARD/"images"/name,Path("/root/challenge-new-controls-20261122-a/images")/name,OLD/"images"/r["img"]]
        path=next(p for p in options if p.is_file());assert hashfile(path)==r["sha256"]
        r["path"]=str(path)
    frozen=read(PILOT/"pilot-frozen.json");real=[]
    for row in frozen["rows"]:
        paths=[PILOT/n for n in row["picture_files"]]
        assert [hashfile(p) for p in paths]==row["image_sha256"]
        real.append(dict(id=row["id"],images=list(map(str,paths)),texts=row["texts"],gold=[1 if v=="S" else -1 for v in row["votes"]]))
    deny=[Path(r["path"]) for r in retrieval+hard]+[Path(p) for r in real for p in r["images"]]
    protected_names={p.name for p in deny}; occupied={hashfile(p) for p in deny}; per=[dhash(p) for p in deny]
    assert all(hashfile(Path(r["path"]))==r["sha256"] for r in retrieval)
    candidates=[r for r in map(json.loads,gzip.decompress((ROOT/"pool.gz").read_bytes()).splitlines()) if r["f"] in flickr]
    candidates.sort(key=lambda r:hashed("sampling-v1"+r["f"]))
    splits={};used=set(); had=collections.Counter()
    for split,target,cap in [("held",96,12),("train",512,24)]:
        groups={"action":[],"space":[]}
        for kind in groups:
            counts=collections.Counter()
            for r in candidates:
                o=r["options"].get(kind);name=r["f"]
                if not o or name in used or name in protected_names:continue
                pair="|".join(sorted(o["heads"]))
                isheld=int(hashed("noun-pair-v1"+pair)[:8],16)%5==0
                if isheld!=(split=="held") or counts[pair]>=cap:continue
                p=PHOTOS/name
                if not p.is_file():continue
                digest=hashfile(p);d=dhash(p)
                if digest in occupied or any((v^d).bit_count()<=4 for v in per):
                    had["duplicate_skips"]+=1;continue
                with Image.open(p) as im:
                    if list(im.size)!=o["size"]:continue
                row=dict(id=name,path=str(p),kind=kind,pair=pair,known=r["known"],natural=flickr[name]["sentences"][0]["raw"].strip(),
                         sha256=digest,dhash=f"{d:016x}",**o)
                groups[kind].append(row);counts[pair]+=1;used.add(name);occupied.add(digest);per.append(d)
                if len(groups[kind])==target:break
        n=min(map(len,groups.values()))
        if split=="train":n=n//16*16
        assert n>=32
        splits[split]=groups["action"][:n]+groups["space"][:n]
    assert not {r["pair"] for r in splits["train"]}&{r["pair"] for r in splits["held"]}
    tr=splits["train"]
    for kind in ("space","action"):
        ind=[i for i,r in enumerate(tr) if r["kind"]==kind]
        rng=np.random.default_rng(918)
        cost=rng.random((len(ind),len(ind)))
        for i,ix in enumerate(ind):
            known=set(tr[ix]["known"])
            for j,jx in enumerate(ind):
                if ix==jx or set(tr[jx]["heads"])<=known:cost[i,j]=1e6
        ii,jj=linear_sum_assignment(cost);assert (cost[ii,jj]<1e6).all()
        for i,j in zip(ii,jj):tr[ind[i]]["control_index"]=ind[j]
    assert sorted(r["control_index"] for r in tr)==list(range(len(tr)))
    return dict(train=tr,held=splits["held"],hard=hard,real=real,geometry=drawings(),retrieval=retrieval,captions=caps,
                counts={"duplicate_skips":had["duplicate_skips"],"flickr_train_pool":len(candidates)})
