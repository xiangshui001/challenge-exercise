"""Rebuild all headline results from frozen, per-image predictions, offline."""
from collections import Counter
import json
import math
from pathlib import Path
import sys
import numpy as np
from stats import difference, metrics, read, sha, summarize

def wilson(k,n):
    p=k/n;z=1.959963984540054
    center=p+z*z/(2*n)
    half=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))
    return [(center-half)/(1+z*z/n),(center+half)/(1+z*z/n)]

def vertical(root,vs):
    contract=read(vs/"vertical-freeze.json");rows=contract["rows"]
    for k,v in read(vs/"vertical-complete.json").items():assert sha(vs/k)==v,k
    for k in ("vertical-input.json","vertical-protocol.txt","vertical_run.py","vertical_verifier.py","vsr-freeze.json"):
        assert sha(vs/k)==contract["hashes"][k],k
    assert sha(root/"spatial_verifier.py")==contract["hashes"]["spatial_verifier.py"]
    previous=read(vs/"vsr-input.json")["rows"];src=read(vs/"vertical-input.json")
    official=[json.loads(line) for line in (vs/"vsr-official.json").read_bytes().splitlines()]
    lookup={(r["image"],r["caption"]):r["label"] for r in official}
    assert all(lookup[(r["name"],r["raw"])]==r["label"] for r in rows+previous)
    lookup={r["id"]:r for r in src["rows"]}
    assert all(r==lookup[r["id"]] for r in rows)
    for key in ("name","sha256"):
        assert len({r[key] for r in rows})==len(rows) and not ({r[key] for r in rows}&{r[key] for r in previous})
    scor=read(vs/"vertical-scores.json");assert all(r["id"]==s["id"] for r,s in zip(rows,scor,strict=True))
    y=np.array([r["label"] for r in rows]);assert set(y)=={0,1}
    arms={};out={};group={}
    for k in ("raw","contrast","local"):
        x=np.array([r[k] for r in scor]);assert np.isfinite(x).all()
        hit=x*(2*y-1)>0;out[k]=hit
        tp=int(sum(hit & (y==1)));tn=int(sum(hit & (y==0)));pos=int(sum(y));neg=len(y)-pos
        arms[k]=dict(n=len(y),k=int(sum(hit)),tp=tp,tn=tn,pos=pos,neg=neg,balanced=(tp/pos+tn/neg)*.5,ties=int(sum(x==0)))
    for rel in sorted({r["relation"] for r in rows}):
        use=np.array([r["relation"]==rel for r in rows])
        group[rel]=dict(n=int(sum(use)),**{m:int(sum(hit[use])) for m,hit in out.items()})
    return dict(arms=arms,paired={k:difference(out[k],out["local"]) for k in ("raw","contrast")},by_relation=group)

def results(root,vs):
    general=summarize(root)
    freeze=read(vs/"vsr-freeze.json")
    for k,v in read(vs/"vsr-complete.json").items():assert sha(vs/k)==v,k
    for k in ("vsr-input.json","vsr-protocol.txt","vsr_run.py"):
        assert sha(vs/k)==freeze["hashes"][k],k
    assert sha(root/"spatial_verifier.py")==freeze["hashes"]["spatial_verifier.py"]
    src=read(vs/"vsr-input.json");original={row["id"]:row for row in src["rows"]}
    rows=freeze["rows"];scores=read(vs/"vsr-scores.json")
    assert len({r["sha256"] for r in rows})==len({r["name"] for r in rows})==len(rows)
    assert all(original[r["id"]]==r and r["id"]==v["id"] for r,v in zip(rows,scores,strict=True))
    y=np.array([r["label"] for r in rows]);assert set(y)=={0,1}
    correct={};arms={};groups={}
    for m in ("raw","canonical","contrast","local"):
        pred=np.array([r[m] for r in scores]);assert np.isfinite(pred).all()
        hit=pred*(2*y-1)>0;correct[m]=hit
        n=len(rows);k=int(sum(hit));pos=int(sum(y))
        tp=int(sum(hit & (y==1)));tn=int(sum(hit & (y==0)))
        arms[m]=dict(n=n,k=k,tp=tp,tn=tn,pos=pos,neg=n-pos,balanced=(tp/pos+tn/(n-pos))/2,
                     ties=int(sum(pred==0)),wilson95=wilson(k,n))
    for field in ("frame","relation"):
        groups[field]={}
        for v in sorted({r[field] for r in rows}):
            use=np.array([r[field]==v for r in rows])
            groups[field][v]={"n":int(sum(use)),**{m:int(sum(hit[use])) for m,hit in correct.items()}}
    diffs={m:difference(correct[m],correct["local"]) for m in ("raw","canonical","contrast")}
    rng=np.random.default_rng(20261125)
    d=correct["local"].astype(int)-correct["contrast"].astype(int);n=len(d)
    diffs["contrast"]["paired_boot95"]=np.quantile(d[rng.integers(n,size=(10000,n))].mean(1),[.025,.975]).tolist()
    sam=read(root/"samples.json")
    fv={m:metrics(read(root/("sc-"+m+".json")),sam)[0]["space"] for m in ("base","global_contrast","local")}
    assert fv["base"]["ids"]==fv["global_contrast"]["ids"]==fv["local"]["ids"]
    fc={m:difference(fv[m]["rank"],fv["local"]["rank"]) for m in ("base","global_contrast")}
    return {"general":general,"flickr_spatial":fc,"vertical":vertical(root,vs),
            "vsr":{"arms":arms,"paired":diffs,"groups":groups,
                   "excluded_server":dict(Counter(r["reason"] for r in freeze["excluded"])),
                   "excluded_source":dict(Counter(r["cause"] for r in src["excluded"])),
                   "candidates":len(original),"published_rows":src["test_rows"]}}
if __name__=="__main__":
    base=Path(__file__).resolve().parent
    result=results(base/"results",Path(sys.argv[1]) if len(sys.argv)>1 else base/"vsr")
    print(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False))
