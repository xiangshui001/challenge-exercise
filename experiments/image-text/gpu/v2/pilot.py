"""Validation-gated training and locked evaluation for GPU-V2."""
from collections import Counter
from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path
import random
import sys
import time

import torch
from torch.nn import functional as F

from encode_regions import BASE, DATA, DEVICE, load, manifest
from joint import JointBinder, Match, cosine, join, objective

RUN = Path("run")
COLORS = ("black","blue","brown","gray","green","orange","pink","purple","red","white","yellow")
HELD = {("holding","on"),("wearing","near"),("riding","on"),("holding","left of"),("wearing","on")}
SPATIAL = {"left of","right of","above","below","under","on","behind","in front of","next to","near"}
ACTION = {"holding","carrying","wearing","riding","looking at","eating","drinking","pulling","pushing","throwing","catching","feeding","walking on","sitting on","standing on"}
PREDICATES = sorted(ACTION | SPATIAL)
CFG = json.loads(Path("config.json").read_bytes())


def write(name, obj):
    p = RUN/name
    tmp = p.with_suffix(p.suffix+".tmp")
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding="utf-8")
    tmp.replace(p)


def read(name):
    return json.loads((RUN/name).read_bytes())


def sha(path):
    with Path(path).open("rb") as f:
        return __import__("hashlib").file_digest(f,"sha256").hexdigest()


def amp():
    return torch.autocast("cuda",dtype=torch.bfloat16)


def resource(start):
    return dict(seconds=time.time()-start, allocated=torch.cuda.max_memory_allocated(),
                reserved=torch.cuda.max_memory_reserved(),gpu=torch.cuda.get_device_name(0),
                torch=torch.__version__,cuda=torch.version.cuda)


def record(values):
    values=list(values)
    n=len(values)
    return dict(correct=sum(values),total=n,accuracy=sum(values)/n if n else None)


def color(row,i):
    labels = set(row["attributes"][i]) & set(COLORS)
    return next(iter(labels)) if len(labels)==1 else None


def query(row, edges):
    a,p,b=edges[0]
    source = [a,b]
    predicates = [p]
    if len(edges)==2:
        midpoint,q,c=edges[1]
        assert midpoint==b
        source.append(c)
        predicates.append(q)
    names = [row["names"][i] for i in source]
    attrs = [color(row,i) for i in source]
    compatible = [{i for i,v in enumerate(row["names"]) if v==n and (c is None or color(row,i)==c)}
                  for n,c in zip(names,attrs)]
    annotated = {tuple(e) for e in row["all_edges"]}
    positive = [list(assignment) for assignment in product(*compatible)
                if len(set(assignment))==len(source)
                and all((i,p,j) in annotated for p,i,j in zip(predicates,assignment,assignment[1:]))]
    assert source in positive
    lexical_duplicate = any(row["names"].count(n)>1 for n in names)
    return dict(names=names,attrs=attrs,predicates=predicates,gold=positive,reference=source,
                ambiguous=len(positive)>1,possible_duplicate=lexical_duplicate,
                held=tuple(predicates) in HELD, enrichment=row.get("held_enrichment",False))


class Corpus:
    def __init__(self, split):
        self.split=split
        self.rows=manifest(split)
        self.features=load(DATA/f"{split}.pt")
        original=load(BASE/"data"/f"{split}_features.pt")
        assert self.features["ids"]==original["ids"]==[r["id"] for r in self.rows]
        self.patches=original["patches"]
        self.pooled=original["pooled"]
        self.labels=json.loads((BASE/"data/ontology.json").read_bytes())
        self.lookup={s:i for i,s in enumerate(self.labels)}
        self.vocab=load(BASE/"data/vocabulary.pt")
        self.categories=self.vocab["categories"].to(DEVICE)
        self.colors=self.vocab["colors"].to(DEVICE)
        tokens,masks=self.vocab["types"].float(),self.vocab["masks"].float()
        self.predicates=((tokens*masks[...,None]).sum(1)/masks.sum(1,keepdim=True).clamp_min(1)).to(DEVICE)
        self.targets=torch.full((len(self.rows),32),-100,dtype=torch.long)
        for i,row in enumerate(self.rows):
            targets=[self.lookup[n] for n in row["names"]]
            self.targets[i,:len(targets)]=torch.tensor(targets)
        self.singles,self.chains=[],[]
        rng=random.Random(3120+{"train":0,"val":1,"test":2}[split])
        for i,row in enumerate(self.rows):
            edges=[tuple(e) for e in row["all_edges"]]
            if split=="test":
                primary=[tuple(e) for e in row["edges"]]
                if not row.get("held_enrichment"):
                    self.singles.append((i,query(row,primary[:1])))
                if len(primary)==2:
                    self.chains.append((i,query(row,primary)))
                continue
            chain=[(e,f) for e in edges for f in edges if
                   e[2]==f[0] and e[0]!=f[2] and e[1]!=f[1] and (e[1],f[1]) not in HELD]
            rng.shuffle(edges)
            rng.shuffle(chain)
            self.singles.extend((i,query(row,[e])) for e in edges[:5])
            self.chains.extend((i,query(row,e)) for e in chain[:5])

    def input(self,batch,representation,edge=0):
        ids=torch.tensor([i for i,_ in batch])
        n=max(3,max(len(self.rows[i]["names"]) for i,_ in batch))
        valid=(self.targets[ids,:n]>=0).to(DEVICE)
        visual=self.features[representation][ids,:n].to(DEVICE)
        lexical=self.categories[torch.tensor([[self.lookup[s] for s in q["names"][edge:edge+2]] for _,q in batch],device=DEVICE)]
        colors=torch.cat((self.colors,self.colors.new_zeros(1,768)))
        attr=colors[torch.tensor([[COLORS.index(s) if s else len(COLORS) for s in q["attrs"][edge:edge+2]] for _,q in batch],device=DEVICE)]
        predicate=self.predicates[torch.tensor([PREDICATES.index(q["predicates"][edge]) for _,q in batch],device=DEVICE)]
        return visual,self.features["boxes"][ids,:n].to(DEVICE),valid,lexical,attr,predicate,self.patches[ids].to(DEVICE)

    def gold(self,batch,n,chain):
        positive=torch.zeros((len(batch),)+(n,)*(3 if chain else 2),dtype=torch.bool)
        for j,(_,q) in enumerate(batch):
            for g in q["gold"]:
                positive[(j,*g)]=True
        return positive.to(DEVICE)


def module_state(model,name):
    torch.save(model.state_dict(),RUN/name)


def restore(model,name):
    model.load_state_dict(load(RUN/name))
    return model


def train_steps(model, stage, optimizer, update, evaluate):
    max_steps=CFG[stage+"_steps"]
    best=-math.inf
    idle=0
    best_stats=None
    start=time.time()
    torch.cuda.reset_peak_memory_stats()
    with (RUN/f"{stage}_curve.jsonl").open("x",encoding="utf-8") as f:
        for step in range(1,max_steps+1):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            with amp():
                loss=update(step)
            if not torch.isfinite(loss):
                raise ValueError(f"Nonfinite {stage} loss at {step}")
            loss.backward()
            grad=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            optimizer.step()
            if step==1 or step%10==0:
                f.write(json.dumps(dict(step=step,loss=loss.item(),gradient=grad.item()))+"\n")
            if step%CFG["evaluation_interval"]==0 or step==max_steps:
                model.eval()
                score, stats=evaluate()
                f.write(json.dumps(dict(step=step,validation=stats))+"\n")
                f.flush()
                print(stage,step,score,flush=True)
                if score>best:
                    best=score
                    best_stats=dict(best_step=step,validation=stats)
                    module_state(model,stage+".pt")
                    idle=0
                else:
                    idle+=1
                if step>=CFG["minimum_steps"] and idle>=CFG["patience"]:
                    break
    write(stage+"_selection.json",{**best_stats,**resource(start),"steps":step})
    restore(model,stage+".pt")
    model.eval()
    return best_stats


@torch.inference_mode()
def entity_eval(corpus, representation, matcher=None, save=False):
    records=[]
    for k in range(0,len(corpus.rows),16):
        visual=corpus.features[representation][k:k+16].to(DEVICE)
        with amp():
            logits=cosine(visual)@cosine(corpus.categories).T if matcher is None else matcher(visual,corpus.categories)
        ranked=logits.topk(5).indices.cpu()
        for j,r in enumerate(corpus.rows[k:k+16]):
            names=r["names"]
            entries=ranked[j,:len(names)].tolist()
            records.append(dict(id=r["id"],expected=names,top5=[[corpus.labels[k] for k in ix] for ix in entries]))
    stats={f"top{k}":record(g in p[:k] for r in records for g,p in zip(r["expected"],r["top5"])) for k in (1,5)}
    if save:
        write(f"{corpus.split}_match_{representation}_{'adapted' if matcher else 'native'}.json",records)
    return stats


def match_phase(train,val,rng):
    native={r:entity_eval(val,r,None,True) for r in ("crop","roi")}
    chosen=max(native,key=lambda r:native[r]["top1"]["accuracy"])
    model=Match().to(DEVICE)
    opt=torch.optim.AdamW(model.parameters(),lr=CFG["learning_rate"])
    def update(_):
        ids=rng.sample(range(len(train.rows)),CFG["batch"])
        logits=model(train.features[chosen][ids].to(DEVICE), train.categories)
        return F.cross_entropy(logits.flatten(0,1),train.targets[ids].to(DEVICE).flatten(),ignore_index=-100)
    def score():
        stats=entity_eval(val,chosen,model)
        return stats["top1"]["accuracy"],stats
    result=train_steps(model,"match",opt,update,score)
    fitted=entity_eval(val,chosen,model,True)
    write("representation.json",dict(native=native,selected=chosen,adapted=fitted,
                                   native_adapter_margin=fitted["top1"]["accuracy"]-native[chosen]["top1"]["accuracy"]))
    return model.eval().requires_grad_(False),chosen,fitted


def compute(model,matcher,corpus,batch,repre,mode,depth):
    first=corpus.input(batch,repre)
    scores=model(first,matcher,mode,depth)
    chain=len(batch[0][1]["predicates"])==2
    if chain:
        second=corpus.input(batch,repre,edge=1)
        other=model(second,matcher,mode,depth)
        return join(scores,other), (scores,other)
    return scores,(scores,)


@torch.inference_mode()
def pred(model,matcher,corpus,queries,repre,mode,depth=1):
    result=[]
    for start in range(0,len(queries),CFG["batch"]):
        batch=queries[start:start+CFG["batch"]]
        with amp():
            scores,edges=compute(model,matcher,corpus,batch,repre,mode,depth)
        n=scores.shape[1]
        indices=torch.unravel_index(scores.flatten(1).argmax(1),scores.shape[1:])
        predictions=torch.stack(indices,dim=-1).cpu().tolist()
        winners=scores.flatten(1).topk(2).values.cpu()
        for j,((i,q),guess) in enumerate(zip(batch,predictions)):
            r=corpus.rows[i]
            isolated=[]
            for logits in edges:
                k=logits[j].flatten().argmax().item()
                isolated.append([k//n,k%n])
            result.append({**q,"id":r["id"],"prediction":guess,"isolated_pairs":isolated,
                           "success":guess in q["gold"],"reference_success":guess==q["reference"],
                           "margin":float(winners[j,0]-winners[j,1]) if torch.isfinite(winners[j,1]) else None})
    return result


def summary(rows):
    primary=[r for r in rows if not r["enrichment"]]
    return dict(primary=record(r["success"] for r in primary),
                exact_original=record(r["reference_success"] for r in primary),
                annotated_ambiguous=record(r["success"] for r in primary if r["ambiguous"]),
                duplicate_class=record(r["success"] for r in primary if r["possible_duplicate"]),
                unique_lexical=record(r["success"] for r in primary if not r["possible_duplicate"]),
                held=record(r["success"] for r in rows if r["held"]),
                action=record(r["success"] for r in primary if r["predicates"][0] in ACTION),
                predicted_identity_collision=sum(len(set(r["prediction"]))!=len(r["prediction"]) for r in primary),
                isolated_join_disagreement=sum(len(r["isolated_pairs"])==2 and r["isolated_pairs"][0][1]!=r["isolated_pairs"][1][0] for r in primary))


def changes(before,after):
    assert [(r["id"],r["gold"]) for r in before]==[(r["id"],r["gold"]) for r in after]
    repair=sum(not a["success"] and b["success"] for a,b in zip(before,after))
    regress=sum(a["success"] and not b["success"] for a,b in zip(before,after))
    errors=sum(not r["success"] for r in before)
    return dict(repaired=repair,regressed=regress,errors_before=errors,
                repair_rate=repair/errors if errors else 0.,net_gain=(repair-regress)/len(before))


def structure_phase(model,matcher,train,val,repre,stage,rng):
    model.requires_grad_(False)
    active={"bind":("visual","text","geometry","bind"),
            "read":("patch","query","read"),"thinking":("revise",)}[stage]
    for key in active:
        getattr(model,key).requires_grad_(True)
    opt=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=CFG["learning_rate"])
    mode="think" if stage=="thinking" else stage
    def update(step):
        pool=train.chains if stage=="thinking" and step%3==0 else train.singles
        batch=rng.sample(pool,min(len(pool),CFG["batch"]))
        depth=rng.randint(1,4) if mode=="think" else 1
        # Thinking OFF is a fixed anchor. Three quarters of optimizer steps include revision.
        scores,_=compute(model,matcher,train,batch,repre,mode,depth)
        gold=train.gold(batch,scores.shape[1],scores.ndim==4)
        loss=objective(scores,gold)
        if mode=="think" and depth==1:
            loss=loss+sum(p.sum()*0 for p in model.revise.parameters())
        return loss
    def score():
        edge=summary(pred(model,matcher,val,val.singles,repre,mode,4 if mode=="think" else 1))
        stats={"binding":edge}
        value=edge["primary"]["accuracy"]
        if mode=="think":
            chain=summary(pred(model,matcher,val,val.chains,repre,mode,4))
            stats["join"]=chain
            value+=chain["primary"]["accuracy"]
        return value,stats
    return train_steps(model,stage,opt,update,score)


def train():
    assert not (RUN/"gate.json").exists()
    torch.manual_seed(CFG["seed"])
    rng=random.Random(CFG["seed"])
    train_c=Corpus("train")
    val=Corpus("val")
    assert not {r["id"] for r in train_c.rows}&{r["id"] for r in val.rows}
    write("training_population.json",dict(train_single=len(train_c.singles),train_chain=len(train_c.chains),
          val_single=len(val.singles),val_chain=len(val.chains)))
    matcher,repre,match_stats=match_phase(train_c,val,rng)
    model=JointBinder().to(DEVICE)
    structure_phase(model,matcher,train_c,val,repre,"bind",rng)
    initial=pred(model,matcher,val,val.singles,repre,"bind")
    structure_phase(model,matcher,train_c,val,repre,"read",rng)
    reread=pred(model,matcher,val,val.singles,repre,"read")
    joined=pred(model,matcher,val,val.chains,repre,"read")
    write("val_bind_predictions.json",initial)
    write("val_read_predictions.json",reread)
    write("val_join_predictions.json",joined)
    bs,rs,js=summary(initial),summary(reread),summary(joined)
    rr=changes(initial,reread)
    t=CFG["gates"]
    flags=dict(MATCH=match_stats["top1"]["accuracy"]>=t["match_top1"],
               BIND=bs["primary"]["accuracy"]>=t["bind_query_accuracy"],
               READ=rr["net_gain"]>=t["read_net_gain"],
               REVISE=rr["repair_rate"]>=t["revise_repair_rate"] and rr["errors_before"]>=t["revise_min_errors"],
               JOIN=js["primary"]["total"]>=t["join_min_queries"] and js["primary"]["accuracy"]>=t["join_query_accuracy"])
    allowed=all(flags.values())
    write("gate.json",dict(passed=flags,allow_thinking=allowed,match=match_stats,bind=bs,read=rs,
                           revise=rr,join=js,thresholds=t))
    print("VALIDATION GATES",flags,flush=True)
    if allowed:
        structure_phase(model,matcher,train_c,val,repre,"thinking",rng)
    write("training_complete.json",dict(thinking_trained=allowed,selected="thinking.pt" if allowed else "read.pt"))


def freeze():
    complete=read("training_complete.json")
    files=[Path(n) for n in ("encode_regions.py","joint.py","pilot.py","config.json")]
    files += [RUN/name for name in ("gate.json","match.pt","bind.pt","read.pt","representation.json","training_complete.json")]
    if complete["thinking_trained"]:
        files.append(RUN/"thinking.pt")
    manifests={s:BASE/"data"/f"{s}.json" for s in ("train","val","test")}
    ids=set()
    pixels=set()
    for path in manifests.values():
        rows=json.loads(path.read_bytes())
        own={r["id"] for r in rows}
        hashes={r["pixel_sha256"] for r in rows}
        assert len(own)==len(rows)==len(hashes) and not ids&own and not pixels&hashes
        ids|=own
        pixels|=hashes
    files += list(manifests.values())
    write("freeze.json",dict(files={str(p):sha(p) for p in files},
          base_commit="93b87c294eb0dd32b45135a92720d4d0dd0d2b2c",thinking=complete["thinking_trained"]))


def verify_freeze():
    for target,digest in read("freeze.json")["files"].items():
        if sha(target)!=digest:
            raise ValueError(f"Frozen input changed: {target}")


def test():
    verify_freeze()
    started=time.time()
    corpus=Corpus("test")
    matcher=restore(Match().to(DEVICE),"match.pt").eval()
    selected=read("representation.json")["selected"]
    match={k:entity_eval(corpus,k,None,True) for k in ("crop","roi")}
    match["adapted"]=entity_eval(corpus,selected,matcher,True)
    model=JointBinder().to(DEVICE)
    configs=[("BIND","bind.pt","bind",1),("READ","read.pt","read",1)]
    if read("freeze.json")["thinking"]:
        configs.extend([("OFF","thinking.pt","read",1)])
        configs.extend((f"ON{i}","thinking.pt","think",i) for i in (1,2,4,8))
    result={}
    predictions={}
    for tag,ckpt,mode,depth in configs:
        restore(model,ckpt).eval()
        edge=pred(model,matcher,corpus,corpus.singles,selected,mode,depth)
        chain=pred(model,matcher,corpus,corpus.chains,selected,mode,depth)
        write(f"test_{tag}_single.json",edge)
        write(f"test_{tag}_chain.json",chain)
        result[tag]=dict(single=summary(edge),chain=summary(chain))
        predictions[tag]=(edge,chain)
    if "OFF" in predictions:
        assert predictions["OFF"]==predictions["ON1"]
    names=("OFF","ON4") if "OFF" in predictions else ("BIND","READ")
    old,new=(predictions[t] for t in names)
    failures=[]
    for kind,a,b in zip(("single","chain"),old,new):
        failures.extend(dict(kind=kind,before=x,after=y) for x,y in zip(a,b) if not y["success"] or x["success"]!=y["success"])
    write("test_failures.json",failures)
    write("test_metrics.json",dict(match=match,models=result,revision_names=names,
           single_revision=changes(old[0],new[0]),chain_revision=changes(old[1],new[1]),**resource(started)))


if __name__=="__main__":
    RUN.mkdir(exist_ok=True)
    if len(sys.argv)>1 and sys.argv[1]=="freeze":
        freeze()
    elif torch.cuda.device_count()!=1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Select one BF16 GPU.")
    elif sys.argv[1]=="train":
        train()
    elif sys.argv[1]=="test":
        test()
    else:
        raise ValueError(sys.argv[1])
