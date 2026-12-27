from pathlib import Path
import zipfile
from suite import ROOT, pin, prev
from data import dhash, hashfile, read, store, lines
from sample import prepared
from vertical_verifier import AxisVerifier, VERTICAL
from PIL import Image
import torch

def main():
    d=pin();extra,train=prepared(d)
    assert hashfile(ROOT/"spatial_verifier.py")==read(ROOT/"spatial-check.json")["entry_sha256"]
    prior={Path(r["path"]) for k in ("train","held","hard","retrieval") for r in d[k]}
    prior.update(Path(p) for r in d["real"] for p in r["images"])
    prior.update(Path(r["path"]) for r in train+extra["roles"]+extra["valse"])
    prior.update((ROOT/"vsr-photos").glob("*.jpg"))
    seen={hashfile(p) for p in prior};fingerprints=[dhash(p) for p in prior]
    old=prev.OLD;hist={Path(n).name for n in read(old/"results/m0-20261102/image-audit.json")["files"] if n.startswith("coco/")}
    hist.update(Path(r["images"][0]).name for r in lines(old/"runs/siglip-natural-full/predictions.jsonl"))
    hist.update(Path(r["img"]).name for r in lines(Path("/root/challenge-new-controls-20261122-a/manifest.private.jsonl")))
    assert len(hist)==820
    horizontal={r["name"] for r in read(ROOT/"vsr-input.json")["rows"]}
    rows=[];removed=[];folder=ROOT/"vertical-photos";folder.mkdir(exist_ok=True)
    with zipfile.ZipFile(ROOT/"vertical-pics.zip") as z:
        for r in read(ROOT/"vertical-input.json")["rows"]:
            assert Path(r["name"]).name==r["name"] and r["name"] not in horizontal and VERTICAL.fullmatch(r["raw"])
            if r["name"] in hist:
                removed.append(dict(id=r["id"],reason="historical COCO image"));continue
            p=folder/r["name"];p.write_bytes(z.read(r["name"]));h=hashfile(p);g=dhash(p);assert h==r["sha256"]
            if h in seen or any((g^o).bit_count()<=4 for o in fingerprints):
                removed.append(dict(id=r["id"],reason="image duplicate"));continue
            if len(rows)>=200:
                removed.append(dict(id=r["id"],reason="prespecified cap"));continue
            seen.add(h);fingerprints.append(g);rows.append(r)
    assert rows
    store(ROOT/"vertical-freeze.json",dict(rows=rows,excluded=removed,protected_images=len(prior),
          hashes={n:hashfile(ROOT/n) for n in ("vertical-input.json","vertical-protocol.txt","vertical_run.py","vertical_verifier.py","vertical-pics.zip","spatial_verifier.py","vsr-freeze.json")}))
    ver=AxisVerifier(prev.OLD/"models/siglip","cuda");results=[]
    with torch.inference_mode():
        for i,r in enumerate(rows):
            with Image.open(folder/r["name"]) as im:
                im=im.convert("RGB");t=r["raw"]
                raw=(ver.model.logit_scale.exp()*(ver._features("image",[im])@ver._features("text",[t]).T)+ver.model.logit_bias).item()
                results.append(dict(id=r["id"],raw=raw,contrast=ver.score(im,t,"contrast"),local=ver.score(im,t,"local")))
            if (i+1)%25==0:print("vertical",i+1,"/",len(rows),flush=True)
    store(ROOT/"vertical-scores.json",results)
    store(ROOT/"vertical-complete.json",{n:hashfile(ROOT/n) for n in ("vertical-freeze.json","vertical-scores.json")})
    print("VERTICAL COMPLETE",len(rows),flush=True)
if __name__=="__main__":main()
