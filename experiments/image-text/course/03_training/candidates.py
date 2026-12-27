"""Construct candidate captions only from grounded, singular noun phrases."""
import collections
import gzip
import hashlib
import itertools
import json
import re
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

H=Path(__file__).resolve().parent
TAG=re.compile(r'\[/EN#(\d+)/([^ ]+) ([^\]]+)\]')
NOUNS=set("""man woman boy girl child baby dog cat horse cow sheep goat elephant giraffe bird bear monkey player skier surfer snowboarder skateboarder cyclist rider runner performer musician worker police officer firefighter soldier chef photographer clown bride groom skateboard snowboard bicycle bike motorcycle scooter surfboard boat kayak canoe car truck bus train airplane plane helicopter tractor cart stroller wheelchair umbrella backpack suitcase handbag bag purse camera phone guitar violin trumpet saxophone flute microphone drum ball frisbee kite racket bat stick pole shovel hammer broom book newspaper bottle cup glass bowl plate spoon fork knife sandwich pizza apple banana carrot shirt jacket hat helmet scarf coat shoe boot glove towel blanket pillow cushion chair table bench ladder fence barrel box basket bucket sign trafficlight flag cone tire wheel rope leash saddle saddlebag saddle board net gate tree flower balloon toy doll guitarboard""".split())
MOD=set("red blue green yellow white black gray grey brown pink orange purple tan beige small large little young old elderly wooden metal striped plaid checkered plastic folded empty tall short".split())
ANIMATE=set("man woman boy girl child baby dog cat horse cow sheep goat elephant giraffe bird bear monkey player skier surfer snowboarder skateboarder cyclist rider runner performer musician worker officer firefighter soldier chef photographer clown bride groom".split())
VERBS=set("holding carrying riding pushing pulling throwing catching kicking hitting lifting wearing feeding walking leading brushing hugging kissing touching playing strumming swinging dragging photographing painting washing petting walking".split())
ALIAS={"bike":"bicycle","grey":"gray","plane":"airplane"}
def stable(s):
    return hashlib.sha256(s.encode()).hexdigest()
def simple(phrase):
    words=phrase.lower().split()
    if words and words[0] in ("a","an","the"):words=words[1:]
    if not words or len(words)>3 or words[-1] not in NOUNS or not set(words[:-1])<=MOD:return None
    return " ".join(ALIAS.get(w,w) for w in words)
def head(s):return s.split()[-1]

def extract(z, fid,bad):
    xml=ET.fromstring(z.read("Annotations/"+fid+".xml")); w=int(xml.findtext("size/width"));h=int(xml.findtext("size/height"))
    boxes=collections.defaultdict(set)
    for ob in xml.findall("object"):
        box=ob.find("bndbox")
        if box is None:continue
        xy=tuple(int(box.findtext(key)) for key in ("xmin","ymin","xmax","ymax"))
        for name in ob.findall("name"): boxes[name.text].add(xy)
    singles={k:next(iter(v)) for k,v in boxes.items() if len(v)==1}
    phrases=collections.defaultdict(set);heads=collections.defaultdict(set);actions=[]
    for n,line in enumerate(z.read("Sentences/"+fid+".txt").decode().splitlines(),1):
        if (fid,n) in bad:continue
        tags=list(TAG.finditer(line));items=[]
        for t in tags:
            chain=t[1];p=simple(t[3]);items.append((chain,p))
            if p:
                heads[head(p)].add(chain)
                if chain in singles:phrases[chain].add(p)
        for j,((i,a),(k,b)) in enumerate(zip(items,items[1:])):
            if not a or not b or i not in singles or k not in singles or i==k or head(a)==head(b) or head(a) not in ANIMATE:continue
            # A phrase embedded in a prepositional clause may not be the agent.
            if j!=0 or line[:tags[j].start()].strip():continue
            verb=line[tags[j].end():tags[j+1].start()].strip().lower().split()
            if verb and verb[0]=="is":verb=verb[1:]
            if len(verb)==1 and verb[0] in VERBS and head(b) not in ANIMATE:
                actions.append((a,"is "+verb[0],b,i,k))
    choices=[]
    for a,verb,b,i,k in actions:
        if len(heads[head(a)])==len(heads[head(b)])==1:
            choices.append(("action",a,verb,b,i,k))
    for i,k in itertools.combinations(sorted(phrases),2):
        a=min(phrases[i],key=lambda s:(len(s),s));b=min(phrases[k],key=lambda s:(len(s),s))
        if head(a)==head(b) or len(heads[head(a)])!=1 or len(heads[head(b)])!=1:continue
        x,y=singles[i],singles[k]
        if min((x[2]-x[0])*(x[3]-x[1]),(y[2]-y[0])*(y[3]-y[1]))<.008*w*h:continue
        gap=.04*w
        if x[2]+gap<y[0]: left,right,il,ir=a,b,i,k
        elif y[2]+gap<x[0]: left,right,il,ir=b,a,k,i
        else:continue
        if int(stable(fid)[:4],16)%2:choices.append(("space",left,"is to the left of",right,il,ir))
        else:choices.append(("space",right,"is to the right of",left,ir,il))
    out={}
    for category in ("action","space"):
        options=[x for x in choices if x[0]==category]
        if not options:continue
        _,a,v,b,i,k=min(options,key=lambda v:stable(fid+str(v)))
        out[category]=dict(pos=f"The {a} {v} the {b}.",neg=f"The {b} {v} the {a}.",
                           heads=[head(a),head(b)],boxes=[singles[i],singles[k]],size=[w,h],verb=v)
    return {"f":fid+".jpg","known":sorted(heads),"options":out} if out else None

if __name__=="__main__":
    bad={(x.split()[0],int(x.split()[1])) for x in (H/"UNRELATED_CAPTIONS").read_text().splitlines() if x and not x.startswith("#")}
    rows=[]
    with zipfile.ZipFile(H/"annotations.zip") as z:
        ids=sorted(Path(n).stem for n in z.namelist() if n.startswith("Annotations/") and n.endswith(".xml"))
        for fid in ids:
            row=extract(z,fid,bad)
            if row:rows.append(row)
    raw="".join(json.dumps(r,separators=(",",":"))+"\n" for r in rows).encode()
    (H/"pool.gz").write_bytes(gzip.compress(raw,mtime=0))
    print("images",len(rows),collections.Counter(k for r in rows for k in r["options"]),flush=True)
