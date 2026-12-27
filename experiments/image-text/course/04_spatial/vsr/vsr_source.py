"""Acquire versioned official VSR items, deterministically, without consulting labels."""
import hashlib
import io
import json
import re
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from PIL import Image
from public_meta import fetch, gh

H = Path(__file__).resolve().parent
def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")

def main():
    folder=H/"vsr-images"
    folder.mkdir(exist_ok=True)
    version=gh("cambridgeltl/visual-spatial-reasoning","master",{"vsr-official":lambda p:p=="data/splits/random/test.jsonl"})
    items=[json.loads(line) for line in (H/"vsr-official.json").read_bytes().splitlines() if line]
    names=set()
    for p in [*H.parent.glob("controls/*.jsonl"),*H.parent.glob("grounding_confirmation/*.json*"),H.parent/"target_gain/dataset.json"]:
        names.update(re.findall(r"(?:coco/|COCO_(?:train|val)201[47]_)([0-9]{12}\.jpg)",p.read_text(encoding="utf-8-sig"),re.I))
    dump(H/"vsr-prior-names.json",sorted(names))
    rows=[];excluded=[];used=set()
    def key(r):
        return hashlib.sha256((r["image"]+"|"+r["caption"]).encode()).hexdigest()
    for row in sorted(items,key=key):
        m=re.fullmatch(r"the (.{1,65}?) is (?:(?:to the )?(left|right) of|at the (left|right) side of) the (.{1,65}?)\.?",row["caption"].strip(),re.I)
        if not m:continue
        a,x,y,b=m.groups();side=(x or y).lower()
        path=re.fullmatch(r"https?://images.cocodataset.org/((?:train|val)2017/([0-9]{12}\.jpg))",row["image_link"])
        assert path and path[2]==row["image"]
        name=path[2]
        if name in names or name in used:
            excluded.append({"key":key(row),"cause":"prior COCO filename" if name in names else "same VSR image"});continue
        used.add(name)
        rows.append(dict(id=key(row),name=name,source_path=path[1],raw=row["caption"],canonical=f"The {a} is to the {side} of the {b}.",
                         label=int(row["label"]),relation=row["relation"],frame=str(row.get("reference_frame"))))
    def get(r):
        name=r["name"];p=folder/name
        if not p.exists():
            raw=fetch("https://s3.amazonaws.com/images.cocodataset.org/"+r["source_path"],timeout=30)[0]
            with Image.open(io.BytesIO(raw)) as im:im.verify()
            p.write_bytes(raw)
        return name,hashlib.sha256(p.read_bytes()).hexdigest()
    print("Downloading",len(rows),"eligible distinct images",flush=True)
    with ThreadPoolExecutor(max_workers=10) as pool: hashes=dict(pool.map(get,rows))
    with zipfile.ZipFile(H/"vsr-pics.zip","w",allowZip64=True) as z:
        for row in rows:
            row["sha256"]=hashes[row["name"]];z.write(folder/row["name"],row["name"])
    dump(H/"vsr-input.json",{"version":version,"test_rows":len(items),"prior_names":len(names),"excluded":excluded,"rows":rows})
    print("VSR acquisition complete",len(rows),flush=True)
if __name__=="__main__":main()
