import hashlib
import json
from pathlib import Path
from public_meta import HERE
from photos import download

HUMAN=set("man woman person people onlooker preacher parent child teacher coach doctor policeman police daughter son boy girl athlete player mother father couple student officer soldier worker pastor professor priest singer baby toddler bride groom runner".split())
def is_human(s):
    return s.lower().split()[-1] in HUMAN
def key(s):return hashlib.sha256(("VALSE-unseen-v1/"+s).encode()).hexdigest()
def build():
    raw=json.loads((HERE/"valse.json").read_bytes())
    groups=[[],[]];seen=set()
    for k in sorted(raw,key=key):
        r=raw[k];name=r["image_file"]
        if r["mturk"]["caption"]<2 or name in seen:continue
        assert r["original_split"]=="test"
        h=is_human(r["classes"]) and is_human(r["classes_foil"])
        if len(groups[int(h)])>=96:continue
        seen.add(name);groups[int(h)].append(dict(id=k,f=name,pos=r["caption"],neg=r["foil"],votes=r["mturk"],stratum="human" if h else "other"))
    rows=sum(groups,[])
    (HERE/"valse-sample.json").write_text(json.dumps(rows,indent=2,ensure_ascii=False),encoding="utf8")
    print("prior vote >=2, sampled strata",[len(g) for g in groups],flush=True);return rows
if __name__=="__main__":download(r["f"] for r in build())
