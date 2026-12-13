import copy
import sys
from pathlib import Path
from suite import ROOT,OLD,prev,pin
from sample import prepared
from data import read,store,hashfile
from spatial_verifier import SpatialVerifier,PATTERN
from PIL import Image

d=pin();extra,_=prepared(d);base=read(ROOT/"sc-base.json");verifier=SpatialVerifier(prev.OLD/"models/siglip","cuda")
key_cache={}
def score(path,text):
    k=path,text
    if k not in key_cache:
        with Image.open(path) as im:key_cache[k]=verifier.score(im,text,"contrast")
    return key_cache[k]
stats={}
for k in ("held","hard","real","geometry","valse","roles"):
    rows=(extra if k in extra else d)[k];n=0
    for i,(row,rec) in enumerate(zip(rows,base[k],strict=True)):
        texts=row.get("texts") or [row["pos"],row["neg"]];paths=row.get("images") or [row["path"]]
        for j,path in enumerate(paths):
            for c,text in enumerate(texts):
                if PATTERN.fullmatch(text.strip()):
                    rec["s"][j*len(texts)+c]=score(path,text);n+=1
                    if k in ("held","valse","roles"):
                        wrong=rows[(i+1)%len(rows)]["path"]
                        rec["mismatch" if k=="held" else "wrong"][c]=score(wrong,text)
    stats[k]=n
import time
for _ in range(180):
    if (ROOT/"sc-local.json").is_file():break
    stop=ROOT/"evaluate.exit"
    if stop.exists() and stop.read_text().strip()!="0":raise RuntimeError("Check evaluation log")
    time.sleep(2)
local=read(ROOT/"sc-local.json");check=[]
for row,r in zip(d["real"],local["real"],strict=True):
    for j,path in enumerate(row["images"]):
        with Image.open(path) as im:
            for c,t in enumerate(row["texts"]):
                measured=verifier.score(im,t,"local")
                expected=r["s"][2*j+c];check.append((abs(measured-expected),(measured>0)==(expected>0)))
assert all(ok for error,ok in check)
store(ROOT/"sc-global_contrast.json",base);store(ROOT/"spatial-check.json",{"coverage":stats,"matched_signs":len(check),
      "max_local_logodds_diff":max(e for e,_ in check),"scores_sha256":hashfile(ROOT/"sc-global_contrast.json"),
      "entry_sha256":hashfile(ROOT/"spatial_verifier.py"),"control_sha256":hashfile(ROOT/"spatial_control.py")})
print("SPATIAL CONTROL COMPLETE",flush=True)
