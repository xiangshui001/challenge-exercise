"""Run the frozen four-arm VSR evaluation on an idle project card."""
from pathlib import Path
import zipfile
from suite import ROOT, pin, prev
from data import dhash, hashfile, read, store, lines
from sample import prepared
from spatial_verifier import SpatialVerifier, PATTERN
from PIL import Image
import torch

def main():
    d=pin();extra,train=prepared(d)
    check=read(ROOT/"spatial-check.json")
    assert check["entry_sha256"]==hashfile(ROOT/"spatial_verifier.py")
    prior={r["path"] for k in ("train","held","hard","retrieval") for r in d[k]}
    prior.update(p for r in d["real"] for p in r["images"])
    prior.update(r["path"] for r in train+extra["roles"]+extra["valse"])
    seen={hashfile(Path(p)) for p in prior}
    distances=[dhash(Path(p)) for p in prior]
    old=prev.OLD
    hist={Path(n).name for n in read(old/"results/m0-20261102/image-audit.json")["files"] if n.startswith("coco/")}
    hist.update(Path(r["images"][0]).name for r in lines(old/"runs/siglip-natural-full/predictions.jsonl"))
    hist.update(Path(r["img"]).name for r in lines(Path("/root/challenge-new-controls-20261122-a/manifest.private.jsonl")))
    assert len(hist)==820
    manifest=read(ROOT/"vsr-input.json");rows=[];removed=[]
    dest=ROOT/"vsr-photos";dest.mkdir(exist_ok=True)
    with zipfile.ZipFile(ROOT/"vsr-pics.zip") as z:
        for r in manifest["rows"]:
            assert Path(r["name"]).name==r["name"] and PATTERN.fullmatch(r["canonical"])
            if r["name"] in hist:
                removed.append(dict(id=r["id"],reason="previous COCO benchmark"));continue
            p=dest/r["name"];p.write_bytes(z.read(r["name"]));h=hashfile(p);g=dhash(p)
            assert h==r["sha256"]
            if h in seen or any((g^o).bit_count()<=4 for o in distances):
                removed.append(dict(id=r["id"],reason="image duplicate"));continue
            if len(rows)>=200:
                removed.append(dict(id=r["id"],reason="prespecified cap"));continue
            seen.add(h);distances.append(g);rows.append(r)
    assert rows and len({r["id"] for r in rows})==len(rows)
    store(ROOT/"vsr-freeze.json",dict(rows=rows,excluded=removed,protected_images=len(prior),historical_coco_names=len(hist),
          hashes={n:hashfile(ROOT/n) for n in ("vsr-input.json","vsr-protocol.txt","vsr_run.py","spatial_verifier.py","vsr-pics.zip")}))
    ver=SpatialVerifier(prev.OLD/"models/siglip","cuda")
    results=[]
    with torch.inference_mode():
        for j,r in enumerate(rows):
            with Image.open(dest/r["name"]) as im:
                im=im.convert("RGB")
                iv=ver._features("image",[im]);tv=ver._features("text",[r["raw"],r["canonical"]])
                native=(ver.model.logit_scale.exp()*(iv@tv.T)+ver.model.logit_bias)[0].tolist()
                contrast=ver.score(im,r["canonical"],"contrast");local=ver.score(im,r["canonical"],"local")
            results.append(dict(id=r["id"],raw=native[0],canonical=native[1],contrast=contrast,local=local))
            if (j+1)%25==0:print("scored",j+1,"/",len(rows),flush=True)
    store(ROOT/"vsr-scores.json",results)
    store(ROOT/"vsr-complete.json",{n:hashfile(ROOT/n) for n in ("vsr-freeze.json","vsr-scores.json")})
    print("VSR COMPLETE",len(rows),flush=True)
if __name__=="__main__":main()
