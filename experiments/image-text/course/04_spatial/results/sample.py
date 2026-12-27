"""Freeze cross-source exclusions at pair level, before looking at any model score."""
from collections import Counter,defaultdict
import json
from pathlib import Path
import zipfile
import numpy as np
from scipy.optimize import linear_sum_assignment
from PIL import Image
from data import dhash,hashfile,read,store

ROOT=Path(__file__).resolve().parent
def prepared(d):
    dest=ROOT/"samples.json"
    if dest.is_file():
        a=read(dest)
        assert all(hashfile(Path(r["path"]))==r["sha256"] for r in a["train"]+a["roles"]+a["valse"])
        return {k:a[k] for k in ("valse","roles")},a["train"]
    folder=ROOT/"photos";folder.mkdir(exist_ok=True)
    inputs={n:read(ROOT/n) for n in ("valse-sample.json","roles-sample.json")}
    names={r["f"] for rows in inputs.values() for r in rows}
    with zipfile.ZipFile(ROOT/"photos.zip") as z:
        assert set(z.namelist())==names and z.testzip() is None
        for name in sorted(names):
            assert Path(name).name==name
            (folder/name).write_bytes(z.read(name))
    hashes=set();ph=[]
    prior={r["path"] for key in ("train","held","hard","retrieval") for r in d[key]}
    prior.update(p for r in d["real"] for p in r["images"])
    for p in sorted(prior):
        hashes.add(hashfile(Path(p)));ph.append(dhash(Path(p)))
    def accept(group):
        newhash=[];newph=[]
        for r in group:
            p=folder/r["f"];v=hashfile(p);g=dhash(p)
            if v in hashes or v in newhash or any((g^o).bit_count()<=4 for o in ph+newph):return False
            r["path"]=str(p);r["sha256"]=v;r["dhash"]=f"{g:016x}";newhash.append(v);newph.append(g)
        hashes.update(newhash);ph.extend(newph);return True
    raw=inputs["valse-sample.json"];valse=[r for r in raw if r["pos"].strip().lower()!=r["neg"].strip().lower() and accept([r])]
    units=defaultdict(list)
    for r in inputs["roles-sample.json"]:units[r["unit"]].append(r)
    held=[];train=[];excluded=[]
    for training in (False,True):
        for unit in sorted(units):
            group=units[unit];a,b=group
            if (a["split"]=="train") != training:continue
            assert a["split"]==b["split"] and a["pos"]==b["neg"] and a["neg"]==b["pos"]
            if accept(group):(train if training else held).extend(group)
            else:excluded.append(unit)
    assert len(held)>=2 and 4<=len(train)<=512
    cost=np.random.default_rng(91171).random((len(train),len(train)))
    for i,r in enumerate(train):
        for j,s in enumerate(train):
            if r["verb"]==s["verb"]:cost[i,j]=1e6
    a,b=linear_sum_assignment(cost);assert (cost[a,b]<1e6).all()
    for i,j in zip(a,b):
        r=train[i];r.update(alternative=train[j]["neg"],kind="action",natural=r["pos"])
    assert Counter(r["alternative"] for r in train)==Counter(r["neg"] for r in train)
    assert Counter(r["pos"] for r in train)==Counter(r["neg"] for r in train)
    store(dest,{"valse":valse,"roles":held,"train":train,"excluded_units":excluded,"external_skipped":len(raw)-len(valse),
                "input_hashes":{n:hashfile(ROOT/n) for n in [*inputs,"photos.zip","protocol.txt","public-source.json"]}})
    return {"valse":valse,"roles":held},train
