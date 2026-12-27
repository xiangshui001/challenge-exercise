"""V4: targeted primitive training; unchanged V3 Binder/Matcher/JOIN.
Real cached evidence only; synthetic persistent corruption of relation logits.
"""
import argparse, json, random, time
from pathlib import Path
from collections import Counter
import torch
from torch.nn import functional as F
from core import Matcher,Binder,assemble,binding_loss,truth_loss,mask_assign
from train import Corpus,read,dump,load,sha,make_query,match_loss,match_eval,evaluate,accuracy,truth_pairs,INV,HELD
from diagnose import iterate,pick,hits,lexical_mask,corrupt,select_alternative

ROUNDS=(1,2,4,8); STRENGTHS=(2.,4.,8.)

def expanded(c):
    return [(i,make_query(row,[tuple(e)])) for i,row in enumerate(c.rows) for e in row['all_edges'] if e[0]!=e[2]]

def pos_pairs(g):
    return [g] if g.ndim==3 else [g.any(3),g.any(1)]

def local_relation_loss(base, gold, inp, batch):
    # Positive annotated edges. Only strict disjoint spatial geometry supplies
    # negative pair labels; absent action annotations are NOT negative labels.
    _,boxes,valid,*_=inp; losses=[]
    for j,(score,pos) in enumerate(zip(base,pos_pairs(gold))):
        losses.append(F.softplus(-score[pos]).mean())
        neg=torch.zeros_like(pos)
        for i,(_,q) in enumerate(batch):
            pred=q['preds'][j]
            if pred not in INV:continue
            axis=0 if pred in ('left of','right of') else 1
            a=boxes[i,:,axis]; b=boxes[i,:,axis+2]
            # Opposite ordering of projected intervals with a margin.
            opposite=(a[:,None]-b[None,:]>.02) if pred in ('left of','above') else (a[None,:]-b[:,None]>.02)
            neg[i]=opposite & valid[i,:,None] & valid[i,None,:] & ~pos[i]
        if neg.any():losses.append(F.softplus(score[neg]).mean())
    return sum(losses)/len(losses)

def choose_training_alternative(j,g,co,valid):
    # Gold is used to construct TRAINING perturbations only. Prefer same-description alternatives.
    lex=lexical_mask(co,valid); legal=mask_assign(valid,co.shape[1]); other=lex&~g
    has=other.flatten(1).any(1)
    broad=legal&~g
    allowed=torch.where(has.view((-1,)+(1,)*(j.ndim-1)),other,broad)
    eligible=allowed.flatten(1).any(1)
    good=pick(j.masked_fill(~g,-torch.inf)); bad=pick(j.masked_fill(~allowed,-torch.inf))
    return good,bad,eligible,has

def gap_loss(j,g,eligible,margin=.5):
    # Max positive vs max annotated-nongold assignment; not a real-world truth label.
    flat=j.flatten(1); gold=g.flatten(1)
    yes=flat.masked_fill(~gold,-torch.inf).amax(1)
    no=flat.masked_fill(gold,-torch.inf).amax(1)
    ok=eligible & torch.isfinite(no)
    return F.relu(margin-yes[ok]+no[ok]).mean() if ok.any() else yes.sum()*0

def clean_loss(outs,g):
    return sum(binding_loss(j,g)+.25*truth_loss(lp,torch.ones_like(lp)) for j,lp,_ in outs)/len(outs)

def repair_objective(b,m,inp,g,co,depth,strength):
    v,boxes,valid,q,attrs,rel,patches=inp
    u=m(v,q,attrs);base,ctx=b.prepare(v,boxes,q,rel,patches,True)
    # Frozen base and context; no oracle evidence, clean base not passed to corrupted branch.
    initial=assemble(u,base,valid)[0]; good,bad,eligible,lex=choose_training_alternative(initial,g,co,valid)
    perturbed=corrupt(base,good,bad,eligible,strength)
    clean=iterate(b,u,base,ctx,valid,rounds=depth)
    repaired=iterate(b,u,perturbed,ctx,valid,rounds=depth)
    flipped=eligible & ~hits(repaired[0][0],g)
    # Supervise all revised rounds, including initially-correct cases; initial round is frozen.
    loss=clean_loss(clean[1:],g)+clean_loss(repaired[1:],g)
    loss=loss+.5*sum(gap_loss(j,g,eligible) for j,_,_ in repaired[1:])/(depth-1)
    retain=hits(clean[0][0],g)
    loss=loss+.5*sum(gap_loss(j,g,retain) for j,_,_ in clean[1:])/(depth-1)
    return loss,dict(eligible=int(eligible.sum()),lexical=int((eligible&lex).sum()),initial_wrong=int(flipped.sum()),repaired=int((flipped&hits(repaired[-1][0],g)).sum()),clean_initial_correct=int(retain.sum()),clean_regressed=int((retain&~hits(clean[-1][0],g)).sum()))

def ratio(a,b):return a/b if b else None

@torch.no_grad()
def audit(c,m,b,refm,refb,pool,bs,rounds=ROUNDS,strengths=STRENGTHS):
    # Fixed V3 cohort and alternatives, derived from its clean-correct cases.
    # Also report native V4 cohort-independent clean scores. Use same perturbation on both.
    rows=[]
    for off in range(0,len(pool),bs):
        batch=pool[off:off+bs]; inp,g,co=c.batch(batch); v,boxes,valid,q,a,rel,patch=inp
        u=m(v,q,a); f,ctx=b.prepare(v,boxes,q,rel,patch,True)
        ru=refm(v,q,a); rf,rc=refb.prepare(v,boxes,q,rel,patch,True)
        rj=assemble(ru,rf,valid)[0]; elig,alt=select_alternative(rj,g,lexical_mask(co,valid)); good=pick(rj)
        clean=iterate(b,u,f,ctx,valid,rounds=max(rounds)); rc0=iterate(refb,ru,rf,rc,valid,rounds=max(rounds))
        batchrows=[dict(id=c.rows[i]['id'],query=qu,eligible=bool(elig[k]),alternative=alt[k].tolist() if elig[k] else None,clean={},intervention={}) for k,(i,qu) in enumerate(batch)]
        def results(outs):
            return {str(d):(hits(outs[d-1][0],g).tolist(),pick(outs[d-1][0]).tolist()) for d in rounds}
        for name,outs in [('v3',rc0),('v4',clean)]:
            rr=results(outs)
            for k,row in enumerate(batchrows):row['clean'][name]={d:dict(correct=x[k],prediction=y[k]) for d,(x,y) in rr.items()}
        for s in strengths:
            if not elig.any():continue
            for name,net,uu,ff,cc in [('v3',refb,ru,rf,rc),('v4',b,u,f,ctx)]:
                oo=iterate(net,uu,corrupt(ff,good,alt,elig,s),cc,valid,rounds=max(rounds));rr=results(oo)
                for k,row in enumerate(batchrows):
                    if row['eligible']:row['intervention'].setdefault(str(s),{})[name]={d:dict(correct=x[k],prediction=y[k]) for d,(x,y) in rr.items()}
        rows.extend(batchrows)
    return rows

def summary(rows,rounds=ROUNDS,strengths=STRENGTHS):
    out={'total':len(rows),'eligible':sum(r['eligible'] for r in rows),'clean':{},'intervention':{}}
    for name in ('v3','v4'):
        out['clean'][name]={}
        for d in map(str,rounds):
            n=sum(r['clean'][name][d]['correct'] for r in rows); repairs=sum(not r['clean'][name]['1']['correct'] and r['clean'][name][d]['correct'] for r in rows); regress=sum(r['clean'][name]['1']['correct'] and not r['clean'][name][d]['correct'] for r in rows)
            out['clean'][name][d]=dict(correct=n,total=len(rows),accuracy=ratio(n,len(rows)),repair=repairs,regress=regress)
    for s in map(str,strengths):
        es=[r for r in rows if r['eligible']];out['intervention'][s]={}
        for name in ('v3','v4'):
            # repair conditional on both clean correctness and actual flip. Already-wrong is separate.
            clean=[r for r in es if r['clean'][name]['1']['correct']]; flipped=[r for r in clean if not r['intervention'][s][name]['1']['correct']]; retained=[r for r in clean if r['intervention'][s][name]['1']['correct']]
            out['intervention'][s][name]={}
            for d in map(str,rounds):
                hit=lambda r:r['intervention'][s][name][d]['correct']
                n=sum(hit(r) for r in es);re=sum(hit(r) for r in flipped); reg=sum(not hit(r) for r in retained)
                out['intervention'][s][name][d]=dict(correct=n,total=len(es),accuracy=ratio(n,len(es)),clean_correct=len(clean),flipped=len(flipped),repair=re,repair_rate=ratio(re,len(flipped)),unflipped=len(retained),regress=reg)
        # Common actual-flip cohort for directly paired repair comparison.
        both=[r for r in es if all(r['clean'][n]['1']['correct'] and not r['intervention'][s][n]['1']['correct'] for n in ('v3','v4'))]
        out['intervention'][s]['common_flipped']={d:dict(total=len(both),**{n:sum(r['intervention'][s][n][d]['correct'] for r in both) for n in ('v3','v4')}) for d in map(str,rounds)}
    return out

def paths(args):
    return [*(args.v1/'data'/f'{s}.json' for s in ('train','val','test')),args.v1/'data/ontology.json',args.v1/'data/vocabulary.pt',*(args.v1/'data'/f'{s}_features.pt' for s in ('train','val','test')),*(args.v2/'cache'/f'{s}.pt' for s in ('train','val','test'))]

def reference(args):
    for p,h in read(args.run/'freeze.json').items():assert sha(p)==h,f'V3 frozen file changed: {p}'
    old=read(args.run/'training.json')['args'];assert all(str(getattr(args,k))==old[k] for k in ('v1','v2','seed','representation'))
    m=Matcher().to(args.device);b=Binder().to(args.device);m.load_state_dict(load(args.run/'match.pt'));b.load_state_dict(load(args.run/'revise.pt'));return m.eval().requires_grad_(False),b.eval().requires_grad_(False)

def train(args):
    torch.manual_seed(args.seed);rng=random.Random(args.seed+4000);start=time.time();rm,rb=reference(args)
    tr,va=Corpus(args,'train'),Corpus(args,'val'); assert not {r['id'] for r in tr.rows}&{r['id'] for r in va.rows};assert not {r['pixel_sha256'] for r in tr.rows}&{r['pixel_sha256'] for r in va.rows}
    ex=expanded(tr); dup=[x for x in ex if x[1]['duplicate']]; ch=tr.chains; assert ex and ch and tr.geometry_pos and va.singles and va.chains
    out=args.out;out.mkdir(parents=True,exist_ok=False); m=Matcher().to(args.device);b=Binder().to(args.device)
    m.load_state_dict(rm.state_dict());b.load_state_dict(load(args.run/'read.pt')) # reset revision to pre-REVISE V3 state
    sample=lambda p:rng.sample(p,min(args.batch,len(p)))
    with (out/'curve.jsonl').open('w') as log:
        def run(name,model,steps,update,validate):
            opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=3e-4);best=-1e9;selected=0
            for t in range(0,steps+1):
                if t:
                    model.train();opt.zero_grad();loss,detail=update(t);assert torch.isfinite(loss);loss.backward();grad=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step()
                    if t==1 or t%50==0:log.write(json.dumps(dict(stage=name,step=t,loss=float(loss.detach()),grad=float(grad),**detail))+'\n')
                if t==0 or t%args.interval==0 or t==steps:
                    model.eval();score,detail=validate(); rec=dict(stage=name,step=t,score=score,**detail);print(rec,flush=True);log.write(json.dumps(rec)+'\n');log.flush()
                    if score>best:best=score;selected=t;torch.save(model.state_dict(),out/f'{name}.pt')
            torch.save(model.state_dict(),out/f'{name}_last.pt')
            model.load_state_dict(load(out/f'{name}.pt'));return dict(step=selected,score=best)
        def mu(t):
            inp,g,co=tr.batch(sample(dup if dup and t%2==0 else ex));return match_loss(m,inp,co),{}
        m.requires_grad_(True); sel={'match':run('match',m,args.match_steps,mu,lambda:(match_eval(va,m,args.batch),{}))};m.eval().requires_grad_(False)
        b.requires_grad_(False)
        for name in ('v','r','q','g','base','patch','read_q','read'):getattr(b,name).requires_grad_(True)
        def ru(t):
            batch=sample(ch if t%3==0 else dup if dup and t%3==1 else ex);inp,g,co=tr.batch(batch);v,boxes,valid,q,a,rel,p=inp;u=m(v,q,a);f,_=b.prepare(v,boxes,q,rel,p,True);o=assemble(u,f,valid);loss=clean_loss([o],g)+.5*local_relation_loss(f,g,inp,batch)
            ii=rng.sample(range(len(tr.geometry_pos)),min(args.batch,len(tr.geometry_pos)))
            for target,pool in [(1,tr.geometry_pos),(0,tr.geometry_neg)]:
                ni,ng,_=tr.batch([pool[i] for i in ii]);lp=b(*ni,m,rounds=1)[0][1];loss=loss+.25*truth_loss(lp,torch.full_like(lp,target))
            return loss,{}
        def rv():
            a=accuracy(evaluate(va,m,b,va.singles,1,True,args.batch))['accuracy'];c=accuracy(evaluate(va,m,b,va.chains,1,True,args.batch))['accuracy']; gp=evaluate(va,m,b,va.geometry_pos,1,True,args.batch);gn=evaluate(va,m,b,va.geometry_neg,1,True,args.batch);g=truth_pairs(gp,gn)['strict_accuracy'];return .4*a+.4*c+.2*g,dict(single=a,chain=c,geometry=g)
        sel['read']=run('read',b,args.read_steps,ru,rv);b.requires_grad_(False)
        for n in ('revise','delta'):getattr(b,n).requires_grad_(True)
        # independent RNG choices for depth and task; no modulo coupling.
        def revise(t):
            pool=rng.choice([ex,ch,dup or ex]);depth=rng.choice([2,3,4]);strength=rng.choice([2.,4.] if t<=args.revise_steps//2 else [2.,4.,8.]);inp,g,co=tr.batch(sample(pool)); loss,detail=repair_objective(b,m,inp,g,co,depth,strength)
            # Preserve calibrated true/false geometry under revision as well.
            ii=rng.sample(range(len(tr.geometry_pos)),min(args.batch,len(tr.geometry_pos)))
            for target,pool2 in [(1,tr.geometry_pos),(0,tr.geometry_neg)]:
                ni,_,_=tr.batch([pool2[i] for i in ii]); oo=b(*ni,m,rounds=depth)
                loss=loss+.25*sum(truth_loss(lp,torch.full_like(lp,target)) for _,lp,_ in oo[1:])/(depth-1)
            return loss,{**detail,'depth':depth,'task':'chain' if g.ndim==4 else 'single','strength':strength}
        def vv():
            # Fixed validation cohort; selection rewards actual final correct on fixed challenge
            # (not just conditional repair, which is susceptible to denominator changes).
            stats={k:summary(audit(va,m,b,rm,rb,getattr(va,k),args.batch,(1,2,4),(4.,)),(1,2,4),(4.,)) for k in ('singles','chains')}
            scores=[]
            for k,s in stats.items():
                clean=s['clean']['v4']['4']['accuracy'];hard=s['intervention']['4.0']['v4']['4']['accuracy'];scores.append(clean if hard is None else .7*clean+.3*hard)
            return sum(scores)/len(scores),{'diagnostics':stats}
        before={k:v.clone() for k,v in b.state_dict().items()};sel['revise']=run('revise',b,args.revise_steps,revise,vv)
        changed=[k for k,v in b.state_dict().items() if not torch.equal(v,before[k])];last=load(out/'revise_last.pt'); last_changed=[k for k,v in last.items() if not torch.equal(v,before[k].cpu())];assert last_changed and all(k.startswith(('revise.','delta.')) for k in changed+last_changed)
    dump(out/'training.json',dict(selection=sel,revision_changed=changed,revision_last_changed=last_changed,counts=dict(expanded=len(ex),duplicate=len(dup),chains=len(ch)),args={k:str(v) for k,v in vars(args).items()},seconds=time.time()-start))
    files=[Path(__file__),Path(__file__).with_name('core.py'),Path(__file__).with_name('train.py'),Path(__file__).with_name('diagnose.py'),*(out/f'{s}.pt' for s in ('match','read','revise','match_last','read_last','revise_last')),*(args.run/f'{s}.pt' for s in ('match','read','revise')),*paths(args)]
    dump(out/'freeze.json',{str(p.resolve()):sha(p) for p in files})

def test(args):
    out=args.out;assert not (out/'metrics.json').exists();
    for p,h in read(out/'freeze.json').items():assert sha(p)==h,f'changed {p}'
    trained=read(out/'training.json')['args'];assert all(str(getattr(args,k))==trained[k] for k in ('v1','v2','run','seed','representation'))
    rm,rb=reference(args);m=Matcher().to(args.device);b=Binder().to(args.device);m.load_state_dict(load(out/'match.pt'));b.load_state_dict(load(out/'revise.pt'));m.eval();b.eval();allmetrics={}
    for split in ('val','test'):
        c=Corpus(args,split)
        if split=='test':
            previous=read(args.v1/'data/train.json')+read(args.v1/'data/val.json');assert not {r['id'] for r in previous}&{r['id'] for r in c.rows};assert not {r['pixel_sha256'] for r in previous}&{r['pixel_sha256'] for r in c.rows}
        metrics={}; rows={}
        for k in ('singles','chains'):
            rr=audit(c,m,b,rm,rb,getattr(c,k),args.batch);rows[k]=rr;metrics[k]=summary(rr)
            # Check old clean reference predictions (not only counts) against saved V3.
            for d in ROUNDS:
                old=read(args.run/f'{split}_round{d}.json')[k];assert len(old)==len(rr);assert all(str(x['id'])==str(y['id']) and x['gold']==y['query']['gold'] and x['prediction']==y['clean']['v3'][str(d)]['prediction'] and x['correct']==y['clean']['v3'][str(d)]['correct'] for x,y in zip(old,rr)),f'V3 reference mismatch {split}/{k}/{d}'
            for flag in ('duplicate','held'):
                sub=[r for r in rr if r['query'][flag]]
                if sub:metrics[k+'_'+flag]=summary(sub)
        metrics['match']=match_eval(c,m,args.batch);metrics['geometry']={};rows['geometry']={}
        for d in ROUNDS:
            gp=evaluate(c,m,b,c.geometry_pos,d,True,args.batch);gn=evaluate(c,m,b,c.geometry_neg,d,True,args.batch);metrics['geometry'][str(d)]=truth_pairs(gp,gn);rows['geometry'][str(d)]={'positive':gp,'negative':gn}
        dump(out/f'{split}_rows.json',rows);allmetrics[split]=metrics
    dump(out/'metrics.json',allmetrics);print(json.dumps(allmetrics,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['train','test']);
    for k in ('v1','v2','run','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--device',default='cuda:0');p.add_argument('--representation',choices=['crop','roi'],default='crop');p.add_argument('--seed',type=int,required=True);p.add_argument('--batch',type=int,default=8);p.add_argument('--match-steps',type=int,default=1200);p.add_argument('--read-steps',type=int,default=1800);p.add_argument('--revise-steps',type=int,default=2400);p.add_argument('--interval',type=int,default=600);args=p.parse_args()
    for k in ('v1','v2','run','out'):setattr(args,k,getattr(args,k).resolve())
    assert min(args.match_steps,args.read_steps,args.revise_steps,args.interval,args.batch)>0
    globals()[args.command](args)
