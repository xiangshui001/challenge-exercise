"""V3.1 frozen-weight diagnostics; no training or modification of V3 files."""
import argparse, json, time
from pathlib import Path
import torch
from core import Matcher, Binder, assemble, marginal, mask_assign
from train import Corpus, read, dump, load, sha

ROUNDS=(1,2,4,8)
STRENGTHS=(2.,4.,8.)

def pick(j):
    return torch.stack(torch.unravel_index(j.flatten(1).argmax(1),j.shape[1:]),-1)

def hits(j,g):
    return g.flatten(1).gather(1,j.flatten(1).argmax(1)[:,None]).squeeze(1)

def lexical_mask(co,valid):
    k=co.shape[1]; mask=mask_assign(valid,k)
    if k==2:return mask & co[:,0,:,None] & co[:,1,None,:]
    return mask & co[:,0,:,None,None] & co[:,1,None,:,None] & co[:,2,None,None,:]

def graph_oracle(c,batch,n,device):
    # Closed annotation world only; unlisted edges are impossible *in this oracle*,
    # not asserted to be false in the real image. No label used for learned inference.
    k=len(batch[0][1]['preds']); f=[torch.full((len(batch),n,n),-torch.inf) for _ in range(k)]
    for i,(idx,q) in enumerate(batch):
        for a,p,b in c.rows[idx]['all_edges']:
            if a>=n or b>=n:raise ValueError('invalid edge index')
            for j,pred in enumerate(q['preds']):
                if p==pred:f[j][i,a,b]=20.
    return [x.to(device) for x in f]

def iterate(b,u,base,ctx,valid,rounds=8,mode='learned'):
    # Same equations as V3 Binder.forward. Base is fixed across rounds including intervention.
    outs=[assemble(u,base,valid)]; states=[torch.zeros_like(c[0]) for c in ctx]
    if mode=='static':return outs*rounds
    for _ in range(1,rounds):
        marg=marginal(outs[-1][0],u.shape[1]);fs=[];new=[]
        for j,(a,z,r,query,tokens,obs0) in enumerate(ctx):
            p=marg[j];context=(p[...,None]*obs0).sum((1,2),keepdim=True).expand_as(obs0)
            obs=b.attend(tokens,query+states[j]+context)
            inp=torch.cat((a,z,r,obs,context,p[...,None],base[j][...,None]),-1)
            s=b.revise(inp.reshape(-1,inp.shape[-1]),states[j].reshape(-1,b.h)).reshape_as(states[j]);new.append(s)
            fs.append(base[j]+b.delta(s).squeeze(-1).float())
        states=new;outs.append(assemble(u,fs,valid))
    return outs

def select_alternative(j,g,lex):
    # Challenge subset chosen using gold: clean MAP correct, at least one lexical-compatible wrong assignment.
    allowed=lex & ~g; eligible=hits(j,g)&allowed.flatten(1).any(1)
    alt=pick(j.masked_fill(~allowed,-torch.inf)); return eligible,alt

def corrupt(base,clean,alt,eligible,strength):
    f=[x.clone() for x in base]
    for i in eligible.nonzero().flatten().tolist():
        for j,z in enumerate(f):
            a,b=clean[i,j:j+2].tolist();c,d=alt[i,j:j+2].tolist()
            if (a,b)!=(c,d):z[i,a,b]-=strength;z[i,c,d]+=strength
    return f

def rate(n,d):return {'correct':int(n),'total':int(d),'accuracy':float(n/d) if d else None}

@torch.inference_mode()
def audit_pool(c,m,b,pool,bs):
    rows=[]
    for off in range(0,len(pool),bs):
        batch=pool[off:off+bs];inp,g,co=c.batch(batch);v,boxes,valid,q,attrs,rel,patches=inp
        u=m(v,q,attrs).float();base,ctx=b.prepare(v,boxes,q,rel,patches,True)
        native=b(*inp,m,rounds=8,read=True); clean=iterate(b,u,base,ctx,valid)
        for x,y in zip(native,clean):torch.testing.assert_close(x[0],y[0],atol=1e-5,rtol=1e-5)
        lex=lexical_mask(co,valid); assert (g & ~lex).sum()==0 and g.flatten(1).any(1).all()
        oracle_u=torch.zeros_like(u).masked_fill(~co,-torch.inf)
        oracle_r=graph_oracle(c,batch,v.shape[1],v.device)
        entity=assemble(oracle_u,base,valid)[0]; relation=assemble(u,oracle_r,valid)[0]; both=assemble(oracle_u,oracle_r,valid)[0]
        assert torch.isfinite(both.flatten(1).logsumexp(1)).all() and hits(both,g).all(), 'oracle consistency failure'
        nlex=lex.flatten(1).sum(1); ngold=g.flatten(1).sum(1)
        j=clean[0][0]; clean_pick=pick(j); eligible,alt=select_alternative(j,g,lex)
        base_rows=[]
        for z,((idx,query),p) in enumerate(zip(batch,clean_pick.cpu().tolist())):
            base_rows.append(dict(id=c.rows[idx]['id'],names=query['names'],attrs=query['attrs'],preds=query['preds'],held=query['held'],duplicate=query['duplicate'],gold=query['gold'],lexical_assignments=int(nlex[z]),gold_assignments=int(ngold[z]),lexical_random_expectation=float(ngold[z]/nlex[z]),clean={str(d):bool(hits(clean[d-1][0],g)[z]) for d in ROUNDS},oracle_entity=bool(hits(entity,g)[z]),oracle_relation=bool(hits(relation,g)[z]),oracle_both=bool(hits(both,g)[z]),eligible=bool(eligible[z]),clean_pick=p,alternative=alt[z].tolist() if eligible[z] else None,intervention={}))
        for strength in STRENGTHS:
            f=corrupt(base,clean_pick,alt,eligible,strength); res=iterate(b,u,f,ctx,valid)
            init=hits(res[0][0],g); static=iterate(b,u,f,ctx,valid,mode='static'); assert torch.equal(static[-1][0],res[0][0])
            for z,row in enumerate(base_rows):
                if not row['eligible']:continue
                row['intervention'][str(strength)]=dict(flipped=not bool(init[z]),correct={str(d):bool(hits(res[d-1][0],g)[z]) for d in ROUNDS},prediction={str(d):pick(res[d-1][0])[z].tolist() for d in ROUNDS},static_correct=bool(init[z]))
        rows.extend(base_rows)
    return rows

def summarize(rows):
    n=len(rows); assert n
    clean={str(d):rate(sum(r['clean'][str(d)] for r in rows),n) for d in ROUNDS}
    eligible=[r for r in rows if r['eligible']]; inter={}
    for s in map(str,STRENGTHS):
        flipped=[r for r in eligible if r['intervention'][s]['flipped']]; not_flipped=[r for r in eligible if not r['intervention'][s]['flipped']]
        inter[s]=dict(eligible=len(eligible),initial_flips=len(flipped),static_repair=rate(0,len(flipped)),repair={str(d):rate(sum(r['intervention'][s]['correct'][str(d)] for r in flipped),len(flipped)) for d in ROUNDS},regression_on_unflipped={str(d):rate(sum(not r['intervention'][s]['correct'][str(d)] for r in not_flipped),len(not_flipped)) for d in ROUNDS})
    return dict(total=n,clean=clean,clean_repairs={str(d):sum(not r['clean']['1'] and r['clean'][str(d)] for r in rows) for d in ROUNDS},clean_regressions={str(d):sum(r['clean']['1'] and not r['clean'][str(d)] for r in rows) for d in ROUNDS},lexical_random_expectation=sum(r['lexical_random_expectation'] for r in rows)/n,lexical_unique=sum(r['lexical_assignments']==1 for r in rows),oracle={k:rate(sum(r[k] for r in rows),n) for k in ('oracle_entity','oracle_relation','oracle_both')},intervention=inter)

def main(args):
    args.v1=args.v1.resolve();args.v2=args.v2.resolve();args.run=args.run.resolve();args.out=args.out.resolve()
    assert not args.out.exists(), 'output already exists'
    # Never bypass V3 freeze verification; run on original server paths.
    lock=read(args.run/'freeze.json')
    for p,s in lock.items():assert sha(p)==s,f'changed frozen input: {p}'
    trained=read(args.run/'training.json')['args']
    assert all(str(getattr(args,k))==trained[k] for k in ('v1','v2','representation','seed'))
    m=Matcher().to(args.device);m.load_state_dict(load(args.run/'match.pt'));b=Binder().to(args.device);b.load_state_dict(load(args.run/'revise.pt'));m.eval();b.eval()
    args.out.mkdir(parents=True); start=time.time();allmetrics={}
    for split in args.splits:
        c=Corpus(args,split);result={};metrics={}
        for k in ('singles','chains'):
            rows=audit_pool(c,m,b,getattr(c,k),args.batch);result[k]=rows;metrics[k]=summarize(rows)
            for name,subset in [('duplicate',[r for r in rows if r['duplicate']]),('held',[r for r in rows if r['held']])]:
                if subset:metrics[k+'_'+name]=summarize(subset)
        # compare saved predictions counts and per-row order if available
        for d in ROUNDS:
            file=args.run/f'{split}_round{d}.json'
            if file.exists():
                old=read(file)
                for k in ('singles','chains'):
                    assert len(old[k])==len(result[k]);assert all(str(a['id'])==str(z['id']) and a['gold']==z['gold'] and a['correct']==z['clean'][str(d)] for a,z in zip(old[k],result[k])), f'baseline mismatch {split}/{k}/{d}'
        dump(args.out/f'{split}_rows.json',result);allmetrics[split]=metrics
    dump(args.out/'metrics.json',allmetrics);dump(args.out/'execution.json',dict(seconds=time.time()-start,seed=args.seed,run=str(args.run),splits=args.splits,source_sha=sha(__file__),checkpoint_sha={k:sha(args.run/f'{k}.pt') for k in ('match','revise')},input_sha={str(p):sha(p) for p in [*(args.v1/'data'/f'{s}_features.pt' for s in args.splits),*(args.v2/'cache'/f'{s}.pt' for s in args.splits)]},peak_cuda_bytes=torch.cuda.max_memory_allocated() if str(args.device).startswith('cuda') else None));print(json.dumps(allmetrics,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--v1',type=Path,required=True);p.add_argument('--v2',type=Path,required=True);p.add_argument('--run',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--device',default='cuda:0');p.add_argument('--representation',choices=['crop','roi'],default='crop');p.add_argument('--seed',type=int,required=True);p.add_argument('--batch',type=int,default=8);p.add_argument('--splits',nargs='+',choices=['val','test'],default=['val','test']);main(p.parse_args())
