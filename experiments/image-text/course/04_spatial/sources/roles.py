"""Match independently photographed, already annotated reversible event roles."""
from collections import Counter, defaultdict
import hashlib
import json
from public_meta import HERE
from photos import download

def key(name):return hashlib.sha256(("real-role-pair-v2/"+name).encode()).hexdigest()
TARGETS={
 "pushing":"item","pulling":"item","lifting":"item","dragging":"item","carrying":"item",
 "interviewing":"interviewee","interrogating":"addressee","filming":"performer",
 "photographing":"item","videotaping":"depicted","chasing":"chasee",
 "teaching":"student","coaching":"student","instructing":"student","leading":"follower",
 "feeding":"eater","tickling":"tickled","helping":"entityhelped","brushing":"target",
 "crowning":"crownedentity","bandaging":"victim","massaging":"coagent","imitating":"model",
 "shaving":"coagent","examining":"item","arresting":"suspect","apprehending":"victim",
 "shouting":"addressee","talking":"listener","giving":"recipient","splashing":"destination"}
VERB={"shouting":"shouting at","talking":"speaking to","giving":"giving something to"}
ALIASES={"man":"man","adult male":"man","father":"man","groom":"man","old man":"man","young man":"man",
         "woman":"woman","adult female":"woman","mother":"woman","bride":"woman","old woman":"woman",
         "boy":"boy","male child":"boy","girl":"girl","female child":"girl","child":"child","kid":"child"}

def make(split,space,blocked):
    raw=json.loads((HERE/(split+".json")).read_bytes())
    names={k:next((ALIASES[w.lower()] for w in v["gloss"] if w.lower() in ALIASES),None) for k,v in space["nouns"].items()}
    groups=defaultdict(lambda:defaultdict(list))
    for f,r in raw.items():
        v=r["verb"]
        if f in blocked or v not in TARGETS:continue
        ag="teacher" if v=="teaching" else "agent";pt=TARGETS[v]
        boxes=[r["bb"].get(k) for k in (ag,pt)]
        if any(not b or min(b)<0 or b[2]-b[0]<12 or b[3]-b[1]<12 for b in boxes) or boxes[0]==boxes[1]:continue
        choices=[(names.get(fr.get(ag)),names.get(fr.get(pt))) for fr in r["frames"]]
        (a,b),votes=Counter(choices).most_common(1)[0]
        if votes<2 or not a or not b or a==b or ("child" in (a,b) and ({"boy","girl"}&{a,b})):continue
        group=(v,*sorted((a,b)));verb=VERB.get(v,v)
        groups[group][a].append(dict(f=f,id=f,pos=f"The {a} is {verb} the {b}.",neg=f"The {b} is {verb} the {a}.",
                                      verb=v,pair="|".join(sorted((a,b))),heads=[a,b],boxes=boxes,votes=votes))
    pairs=[]
    for (v,a,b),parts in sorted(groups.items()):
        aa=sorted(parts[a],key=lambda r:key(r["f"]));bb=sorted(parts[b],key=lambda r:key(r["f"]))
        for x,y in list(zip(aa,bb))[:12]:
            assert x["pos"]==y["neg"] and y["pos"]==x["neg"]
            pair=key(x["f"]+y["f"])[:16]
            pairs.append((pair,[dict(r,unit=pair) for r in (x,y)]))
    return sorted(pairs)
if __name__=="__main__":
    space=json.loads((HERE/"imsitu_space.json").read_bytes())
    blocked={r["f"] for r in json.loads((HERE/"valse-sample.json").read_bytes())}
    train=make("train",space,blocked);dev=make("dev",space,blocked)
    # A small dev split can be supplemented with an a-priori held-out fifth of train pairs.
    extra=[p for p in train if int(p[0][:4],16)%5==0]
    train=[p for p in train if int(p[0][:4],16)%5!=0][:128]
    rows=[dict(r,split=lab) for lab,groups in (("train",train),("dev",dev[:64]),("train-held",extra[:64])) for _,unit in groups for r in unit]
    print("pairs",len(train),len(dev[:64]),len(extra[:64]),"verbs",Counter(r["verb"] for r in rows if r["split"]=="train"),flush=True)
    assert len(train)>=2 and dev+extra and len({r["f"] for r in rows})==len(rows)
    (HERE/"roles-sample.json").write_text(json.dumps(rows,indent=2),encoding="utf8")
    download(r["f"] for r in rows)
