import hashlib
import io
import json
import re
import zipfile
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
from vsr_source import H, dump, fetch

def main():
    horizontal=json.loads((H/"vsr-input.json").read_bytes())
    original=(H/"vsr-official.json").read_bytes()
    assert hashlib.sha256(original).hexdigest()==horizontal["version"]["files"]["vsr-official"]["sha256"]
    block={r["name"] for r in horizontal["rows"]}|set(json.loads((H/"vsr-prior-names.json").read_bytes()))
    def key(r):return hashlib.sha256((r["image"]+"|"+r["caption"]).encode()).hexdigest()
    rows=[];excluded=[];seen=set();public=[json.loads(l) for l in original.splitlines()]
    for r in sorted(public,key=key):
        if not re.fullmatch(r"the ([^.]{1,65}?) is (above|below) the ([^.]{1,65}?)\.?",r["caption"].strip(),re.I):continue
        m=re.fullmatch(r"https?://images.cocodataset.org/((?:train|val)2017/([0-9]{12}\.jpg))",r["image_link"]);assert m and m[2]==r["image"]
        if m[2] in block or m[2] in seen:
            excluded.append({"id":key(r),"reason":"previous image" if m[2] in block else "same VSR image"});continue
        seen.add(m[2]);rows.append(dict(id=key(r),name=m[2],source_path=m[1],raw=r["caption"],canonical=r["caption"],
                                      label=int(r["label"]),relation=r["relation"],frame=str(r.get("reference_frame"))))
    folder=H/"vsr-images"
    def get(r):
        p=folder/r["name"]
        if not p.is_file():
            raw=fetch("https://s3.amazonaws.com/images.cocodataset.org/"+r["source_path"],timeout=30)[0]
            with Image.open(io.BytesIO(raw)) as im:im.verify()
            p.write_bytes(raw)
        return hashlib.sha256(p.read_bytes()).hexdigest()
    print("Acquiring",len(rows),"distinct vertical examples",flush=True)
    with ThreadPoolExecutor(max_workers=10) as pool:
        for r,h in zip(rows,pool.map(get,rows),strict=True):r["sha256"]=h
    with zipfile.ZipFile(H/"vertical-pics.zip","w") as z:
        for r in rows:z.write(folder/r["name"],r["name"])
    dump(H/"vertical-input.json",dict(version=horizontal["version"],test_rows=len(public),rows=rows,excluded=excluded))
if __name__=="__main__":main()
