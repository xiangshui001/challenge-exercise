"""Standalone driver using V2 cached region features and V1 frozen patch/text features."""
import argparse, hashlib, json, os, random, time
from pathlib import Path
from itertools import product
import torch
from torch.nn import functional as F
from core import Matcher,Binder,binding_loss,truth_loss

COLORS=('black','blue','brown','gray','green','orange','pink','purple','red','white','yellow')
PREDS=sorted(set('left of|right of|above|below|under|on|behind|in front of|next to|near|holding|carrying|wearing|riding|looking at|eating|drinking|pulling|pushing|throwing|catching|feeding|walking on|sitting on|standing on'.split('|')))
HELD={('holding','on'),('wearing','near'),('riding','on'),('holding','left of'),('wearing','on')}
INV={'left of':'right of','right of':'left of','above':'below','below':'above'}

def read(p):return json.loads(Path(p).read_text())
def dump(p,o):Path(p).write_text(json.dumps(o,indent=2,allow_nan=False))
def load(p):return torch.load(p,map_location='cpu',weights_only=True)
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def color(r,i):
    c=set(r['attributes'][i])&set(COLORS);return next(iter(c)) if len(c)==1 else None

def make_query(r,edges):
    a,p,b=edges[0]; inds=[a,b]; preds=[p]
    if len(edges)==2:
        bb,pp,c=edges[1]; assert b==bb; inds.append(c);preds.append(pp)
    names=[r['names'][i] for i in inds]; attrs=[color(r,i) for i in inds]
    compatible=[[i for i,n in enumerate(r['names']) if n==name and (attr is None or color(r,i)==attr)] for name,attr in zip(names,attrs)]
    all_edges={tuple(e) for e in r['all_edges']}
    gold=[list(g) for g in product(*compatible) if len(set(g))==len(g) and all((i,p,j) in all_edges for i,p,j in zip(g,preds,g[1:]))]
    assert inds in gold
    return dict(names=names,attrs=attrs,preds=preds,gold=gold,compatible=compatible,reference=inds,held=tuple(preds) in HELD,duplicate=any(len(c)>1 for c in compatible))

def inverse_negative(r,q):
    # Only a clear geometric contradiction for ALL lexical candidates. Unknown/incomplete scene graph is not a negative label.
    if len(q['preds'])!=1 or q['preds'][0] not in INV:return None
    p=q['preds'][0]; axis=0 if p in ('left of','right of') else 1
    sign=1 if p in ('left of','above') else -1
    boxes=r['boxes']; edges={tuple(e) for e in r['all_edges']}; pairs=[(i,j) for i,j in product(*q['compatible']) if i!=j]
    # Require disjoint projected boxes, not just a center difference; exclude contradictory annotations.
    def clear(i,j):
        a,b=boxes[i],boxes[j]
        return (b[axis]-a[axis+2] if sign==1 else a[axis]-b[axis+2])>.02
    if not pairs or not all(clear(i,j) and (i,INV[p],j) not in edges for i,j in pairs):return None
    return {**q,'preds':[INV[p]],'gold':[]}

def geometry_queries(row,rng,limit=4):
    """Separate box-geometry supervision, balanced positive/inverse, no absent-edge negatives."""
    names=row['names']; boxes=row['boxes']; edges={tuple(e) for e in row['all_edges']}; out=[]; seen=set()
    candidates=list(product(range(len(names)),repeat=2));rng.shuffle(candidates)
    for i,j in candidates:
        if i==j:continue
        desc=(names[i],names[j]);attrs=(color(row,i),color(row,j));key=(desc,attrs)
        if key in seen:continue
        comp=[[k for k,n in enumerate(names) if n==name and (a is None or color(row,k)==a)] for name,a in zip(desc,attrs)]
        pairs=[(a,b) for a,b in product(*comp) if a!=b]
        options=list(INV);rng.shuffle(options)
        for pred in options:
            axis=0 if pred in ('left of','right of') else 1; sign=1 if pred in ('left of','above') else -1
            def clear(a,b):
                x,y=boxes[a],boxes[b];return (y[axis]-x[axis+2] if sign==1 else x[axis]-y[axis+2])>.02
            if pairs and all(clear(a,b) and (a,INV[pred],b) not in edges for a,b in pairs):
                q=dict(names=list(desc),attrs=list(attrs),preds=[pred],gold=[list(z) for z in pairs],compatible=comp,reference=[i,j],held=False,duplicate=any(len(c)>1 for c in comp))
                out.append((q,{**q,'preds':[INV[pred]],'gold':[]}));seen.add(key);break
        if len(out)>=limit:break
    return out

class Corpus:
    def __init__(self,args,split):
        self.device=args.device; self.rows=read(args.v1/'data'/f'{split}.json'); f=load(args.v2/'cache'/f'{split}.pt'); orig=load(args.v1/'data'/f'{split}_features.pt')
        assert f['ids']==orig['ids']==[r['id'] for r in self.rows]
        self.visual=f[args.representation]; self.boxes=f['boxes']; self.patches=orig['patches']; self.singles=[];self.chains=[]
        self.labels=read(args.v1/'data/ontology.json'); self.lookup={n:i for i,n in enumerate(self.labels)}
        voc=load(args.v1/'data/vocabulary.pt');self.categories=voc['categories'].float().to(self.device); self.colors=torch.cat((voc['colors'].float(),torch.zeros(1,768))).to(self.device)
        x,m=voc['types'].float(),voc['masks'].float(); self.relations=((x*m[...,None]).sum(1)/m.sum(1,keepdim=True).clamp_min(1)).to(self.device)
        assert len(self.relations)==len(PREDS)
        rng=random.Random(3120+{'train':0,'val':1,'test':2}[split]); self.negatives=[];self.geometry_pos=[];self.geometry_neg=[];grng=random.Random(8120+{'train':0,'val':1,'test':2}[split])
        for i,r in enumerate(self.rows):
            for pos,neg in geometry_queries(r,grng):self.geometry_pos.append((i,pos));self.geometry_neg.append((i,neg))
            edges=list(map(tuple,r['all_edges'])); primary=list(map(tuple,r['edges']))
            if split=='test':
                single=[] if r.get('held_enrichment') else [primary[:1]]; chain=[primary] if len(primary)==2 else []
            else:
                chain=[(a,b) for a in edges for b in edges if a[2]==b[0] and a[0]!=b[2] and a[1]!=b[1] and (a[1],b[1]) not in HELD]; rng.shuffle(edges);rng.shuffle(chain);single=[[e] for e in edges[:5]];chain=chain[:5]
            for e in single:
                q=make_query(r,e);self.singles.append((i,q));neg=inverse_negative(r,q)
                if neg:self.negatives.append((i,neg))
            self.chains.extend((i,make_query(r,e)) for e in chain)
    def batch(self,batch):
        ids=torch.tensor([i for i,q in batch]); n=max(len(self.rows[i]['names']) for i,q in batch); k=len(batch[0][1]['names']); B=len(batch)
        valid=torch.arange(n)[None,:]<torch.tensor([len(self.rows[i]['names']) for i,q in batch])[:,None]
        q=self.categories[torch.tensor([[self.lookup[s] for s in q['names']] for i,q in batch],device=self.device)]
        attrs=self.colors[torch.tensor([[COLORS.index(s) if s else len(COLORS) for s in q['attrs']] for i,q in batch],device=self.device)]
        rel=self.relations[torch.tensor([[PREDS.index(s) for s in q['preds']] for i,q in batch],device=self.device)]
        gold=torch.zeros((B,)+(n,)*k,dtype=torch.bool); compat=torch.zeros(B,k,n,dtype=torch.bool)
        for b,(i,qu) in enumerate(batch):
            for g in qu['gold']:gold[(b,*g)]=True
            for j,c in enumerate(qu['compatible']):compat[b,j,c]=True
        to=lambda x:x.to(self.device)
        return (to(self.visual[ids,:n]).float(),to(self.boxes[ids,:n]).float(),to(valid),q,attrs,rel,to(self.patches[ids]).float()),to(gold),to(compat)

def match_loss(m,inp,compat):
    v,_,valid,q,a,_,_=inp;s=m(v,q,a).masked_fill(~valid[:,None,:],-torch.inf)
    return (s.logsumexp(-1)-s.masked_fill(~compat,-torch.inf).logsumexp(-1)).mean()

def truth_pairs(pos,neg):
    # Negative query changes only the spatial predicate; use same image/entity description.
    def key(r,pred):return (r['id'],tuple(r['names']),tuple(r['attrs']),pred)
    lookup={key(r,r['preds'][0]):r for r in pos}; pairs=[(lookup[key(r,INV[r['preds'][0]])],r) for r in neg]
    n=len(pairs)
    return dict(total=n,rank_correct=sum(a['truth']>b['truth'] for a,b in pairs),strict_correct=sum(a['truth']>.5 and b['truth']<=.5 for a,b in pairs),rank_accuracy=sum(a['truth']>b['truth'] for a,b in pairs)/n if n else None,strict_accuracy=sum(a['truth']>.5 and b['truth']<=.5 for a,b in pairs)/n if n else None)

def accuracy(rows):return {'correct':sum(r['correct'] for r in rows),'total':len(rows),'accuracy':sum(r['correct'] for r in rows)/len(rows) if rows else None}
@torch.no_grad()
def evaluate(c,m,b,pool,rounds,read_mode,batch_size):
    m.eval();b.eval();rows=[]
    for off in range(0,len(pool),batch_size):
        batch=pool[off:off+batch_size];inp,g,co=c.batch(batch);outs=b(*inp,m,rounds=rounds,read=read_mode); joint,lp,_=outs[-1]
        picks=torch.stack(torch.unravel_index(joint.flatten(1).argmax(1),joint.shape[1:]),-1).cpu().tolist()
        for j,((i,q),p) in enumerate(zip(batch,picks)):
            rows.append(dict(id=c.rows[i]['id'],names=q['names'],attrs=q['attrs'],preds=q['preds'],gold=q['gold'],prediction=p,correct=p in q['gold'],held=q['held'],duplicate=q['duplicate'],truth=float(lp[j].exp())))
    return rows
@torch.no_grad()
def match_eval(c,m,bs):
    hits=[];m.eval()
    for off in range(0,len(c.singles),bs):
        inp,g,co=c.batch(c.singles[off:off+bs]);v,_,valid,q,a,_,_=inp;ix=m(v,q,a).masked_fill(~valid[:,None,:],-torch.inf).argmax(-1);hits+=co.gather(-1,ix[...,None]).flatten().cpu().tolist()
    return sum(hits)/len(hits)

def train(args):
    torch.manual_seed(args.seed);rng=random.Random(args.seed);out=args.out;out.mkdir(parents=True,exist_ok=False)
    tr,va=Corpus(args,'train'),Corpus(args,'val');assert not {r['id'] for r in tr.rows}&{r['id'] for r in va.rows}
    m=Matcher().to(args.device);b=Binder().to(args.device); log=(out/'curve.jsonl').open('w');start=time.time()
    def run(stage,steps,model,update,validate):
        opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=3e-4);best=-1e9;beststep=0
        for step in range(1,steps+1):
            model.train();opt.zero_grad();loss=update(step);assert torch.isfinite(loss);loss.backward();grad=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step()
            if step==1 or step%50==0:log.write(json.dumps(dict(stage=stage,step=step,loss=float(loss.detach()),grad=float(grad)))+'\n')
            if step%args.interval==0 or step==steps:
                score=validate();line=dict(stage=stage,step=step,validation=score);print(line,flush=True);log.write(json.dumps(line)+'\n');log.flush()
                if score>best:best=score;beststep=step;torch.save(model.state_dict(),out/f'{stage}.pt')
        model.load_state_dict(load(out/f'{stage}.pt'));return dict(best=best,step=beststep)
    sample=lambda pool:rng.sample(pool,min(args.batch,len(pool)))
    assert tr.singles and tr.chains and va.singles and va.chains and tr.geometry_neg and va.geometry_neg, 'missing data population'
    def match_update(_):
        inp,g,c=tr.batch(sample(tr.singles));return match_loss(m,inp,c)
    sel={'match':run('match',args.match_steps,m,match_update,lambda:match_eval(va,m,args.batch))};m.eval().requires_grad_(False)
    def update(stage,step):
        pool=tr.chains if stage=='revise' and step%3==0 else tr.singles
        inp,g,c=tr.batch(sample(pool));depth=(2+step%3) if stage=='revise' else 1; readmode=stage!='bind'
        outs=b(*inp,m,rounds=depth,read=readmode)
        # Truth loss is explicitly optimized, separate from conditional localization.
        loss=sum(binding_loss(j,g)+.25*truth_loss(lp,torch.ones_like(lp)) for j,lp,_ in outs)/len(outs)
        # Balanced, independently identified geometry truth pairs. Grounding loss is not a truth loss.
        ii=rng.sample(range(len(tr.geometry_pos)),min(args.batch,len(tr.geometry_pos)))
        for target,pool2 in ((1,tr.geometry_pos),(0,tr.geometry_neg)):
            ni,_,_=tr.batch([pool2[i] for i in ii]);no=b(*ni,m,rounds=depth,read=readmode)
            loss=loss+.25*sum(truth_loss(lp,torch.full_like(lp,target)) for _,lp,_ in no)/len(no)
        return loss
    def val_score(stage):
        d=4 if stage=='revise' else 1;readmode=stage!='bind'
        s=evaluate(va,m,b,va.singles,d,readmode,args.batch);a=accuracy(s)['accuracy']
        if stage=='revise':a=(a+accuracy(evaluate(va,m,b,va.chains,d,readmode,args.batch))['accuracy'])/2
        gp=evaluate(va,m,b,va.geometry_pos,d,readmode,args.batch);gn=evaluate(va,m,b,va.geometry_neg,d,readmode,args.batch);pair=truth_pairs(gp,gn)
        return .8*a+.2*pair['strict_accuracy'] if pair['total'] else a
    for stage,steps,active in [('bind',args.bind_steps,('v','r','q','g','base')),('read',args.read_steps,('patch','read_q','read')),('revise',args.revise_steps,('revise','delta'))]:
        b.requires_grad_(False)
        for name in active:getattr(b,name).requires_grad_(True)
        sel[stage]=run(stage,steps,b,lambda step:update(stage,step),lambda:val_score(stage))
        # Real validation, not a circular gate: compare before/after actual trained stages.
    vd={}
    for d in (1,2,4,8):
        rows={k:evaluate(va,m,b,getattr(va,k),d,True,args.batch) for k in ('singles','chains','negatives','geometry_pos','geometry_neg')};dump(out/f'val_round{d}.json',rows);vd[str(d)]={k:accuracy(rows[k]) for k in ('singles','chains')};vd[str(d)]['truth_pairs']=truth_pairs(rows['singles'],rows['negatives']);vd[str(d)]['geometry_truth_pairs']=truth_pairs(rows['geometry_pos'],rows['geometry_neg'])
    dump(out/'validation_metrics.json',vd)
    rd=load(out/'read.pt');rv=load(out/'revise.pt'); changed=[k for k in rd if k.startswith(('revise.','delta.')) and not torch.equal(rd[k],rv[k])];assert changed,'revision never trained'
    dump(out/'training.json',dict(selection=sel,revision_changed=changed,seconds=time.time()-start,counts={k:len(getattr(tr,k)) for k in ['singles','chains','negatives','geometry_pos','geometry_neg']},args={k:str(v) for k,v in vars(args).items() if k!='command'}))
    # Test is not loaded until explicit test command. Freeze code, checkpoints, and train/val manifests.
    files=[Path(__file__),Path(__file__).with_name('core.py'),*(out/f'{s}.pt' for s in ('match','bind','read','revise')),*(args.v1/'data'/f'{s}.json' for s in ('train','val','test')),args.v1/'data/ontology.json',args.v1/'data/vocabulary.pt']
    dump(out/'freeze.json',{str(p.resolve()):sha(p) for p in files});log.close()

def test(args):
    out=args.out
    for p,s in read(out/'freeze.json').items():assert sha(p)==s, f'changed {p}'
    trained=read(out/'training.json')['args'];assert all(str(getattr(args,k))==trained[k] for k in ('v1','v2','representation','seed'))
    c=Corpus(args,'test'); trainrows=read(args.v1/'data/train.json')+read(args.v1/'data/val.json');assert not {r['id'] for r in trainrows}&{r['id'] for r in c.rows};assert not {r['pixel_sha256'] for r in trainrows}&{r['pixel_sha256'] for r in c.rows}
    m=Matcher().to(args.device);m.load_state_dict(load(out/'match.pt'));b=Binder().to(args.device);b.load_state_dict(load(out/'revise.pt'))
    metrics={};allrows={}
    for d in (1,2,4,8):
        rows={k:evaluate(c,m,b,getattr(c,k),d,True,args.batch) for k in ('singles','chains','negatives','geometry_pos','geometry_neg')};allrows[d]=rows
        metrics[str(d)]={k:accuracy(rows[k]) for k in ('singles','chains')};metrics[str(d)]['held']=accuracy([r for r in rows['chains'] if r['held']]);metrics[str(d)]['duplicate']=accuracy([r for r in rows['singles'] if r['duplicate']]);metrics[str(d)]['truth_pairs']=truth_pairs(rows['singles'],rows['negatives']);metrics[str(d)]['geometry_truth_pairs']=truth_pairs(rows['geometry_pos'],rows['geometry_neg']);metrics[str(d)]['truth_positive']=sum(r['truth']>.5 for r in rows['singles'])/len(rows['singles']);metrics[str(d)]['truth_negative']=sum(r['truth']<=.5 for r in rows['negatives'])/len(rows['negatives']) if rows['negatives'] else None
        for k in ('singles','chains'):
            a,z=allrows[1][k],rows[k];metrics[str(d)][k+'_repair']=sum(not x['correct'] and y['correct'] for x,y in zip(a,z));metrics[str(d)][k+'_regress']=sum(x['correct'] and not y['correct'] for x,y in zip(a,z))
        dump(out/f'test_round{d}.json',rows)
    dump(out/'metrics.json',metrics); print(json.dumps(metrics,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['train','test']);p.add_argument('--v1',type=Path,required=True);p.add_argument('--v2',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--device',default='cuda:0');p.add_argument('--representation',choices=['crop','roi'],default='crop');p.add_argument('--seed',type=int,default=2109);p.add_argument('--batch',type=int,default=8);p.add_argument('--match-steps',type=int,default=1200);p.add_argument('--bind-steps',type=int,default=1800);p.add_argument('--read-steps',type=int,default=1200);p.add_argument('--revise-steps',type=int,default=1800);p.add_argument('--interval',type=int,default=300);a=p.parse_args();a.v1=a.v1.resolve();a.v2=a.v2.resolve();a.out=a.out.resolve();getattr(__import__('__main__'),a.command)(a)
