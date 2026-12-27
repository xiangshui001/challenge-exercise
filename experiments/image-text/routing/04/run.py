from memory import *
import csv
from scipy.stats import binomtest,hypergeom

def write(name,rows):
    with (P/name).open('w',encoding='utf-8',newline='') as f:
        dest=csv.DictWriter(f,fieldnames=rows[0].keys())
        dest.writeheader()
        dest.writerows(rows)
def read(name):
    with (P/name).open(encoding='utf-8') as f:return list(csv.DictReader(f))
def pair(x):return '-'.join(map(str,x))
def fmt(x):return round(float(x),6)
def array(pairs):return np.array(pairs,int)
def diff(u,v):return np.any(u!=v,axis=-1)
def hits(v,gold):return np.array([tuple(p) in g for p,g in zip(v,gold,strict=True)])

def run_system():
    dev=data('dev');ev=data('test');gd=labels('dev',dev)
    assert len(set(q['id'] for q in ev))==len(ev)==320
    assert not {q['id'] for q in dev}&{q['id'] for q in ev}
    prepared=[list(blocks(r,g)) for r,g in zip(dev,gd)]
    w=fit_decoder(prepared,np.arange(len(dev)))
    w.flags.writeable=False
    training=[];coeff=[];runs=[]
    # Precompute potential outcomes for the audit only. Each policy sees only the requested state.
    states={p:[fixed_state(r,p,w) for r in ev] for p in ROUTES}
    route_names=tuple(mode+'_'+a for mode in ('pre','active') for a in ROLES)
    for rep in range(5):
        rules,router=oof(dev,gd,prepared,rep)
        for p,rule in rules.items():
            if rule is None:continue
            training.append(dict(rep=rep,path=p,**rule.stats))
            for tag,m in [('gate',rule.gate),('rank',rule.rank)]:
                coeff.append(dict(rep=rep,path=p,model=tag,center=json.dumps(m.mu.tolist()),
                       scale=json.dumps(m.sd.tolist()),coef=json.dumps(m.coef.tolist()),bias=m.bias))
        recorded={}
        for name in (*ROUTES,*route_names):
            if name in ROUTES:seq=[name]*len(ev)
            else:
                mode,a=name.split('_')
                seq=[route_actions(r,router,a,mode) for r in ev]
            ids=[canon(k) for k in seq]
            current=[states[p][i] for i,p in enumerate(ids)]
            choices=[decide(s,rules[p]) for p,s in zip(ids,current)]
            logits=[rules[p].gate(s.cues) if p!='SO' else 0. for p,s in zip(ids,current)]
            preds={k:array([s.options[t[k]] for s,t in zip(current,choices)]) for k in METHODS}
            recorded[name]=(seq,current,choices,logits,preds)
        runs.append(recorded)
    write('training.csv',training);write('parameters.csv',coeff)
    # Test truth becomes visible only after all model predictions have been generated.
    evaluate(runs,ev,labels('test',ev),dev,gd)
    return w
def compare(ans,ref,gold):
    new,old=hits(ans,gold),hits(ref,gold);changed=diff(ans,ref)
    repaired=int((new&~old).sum());damaged=int((~new&old).sum())
    return dict(correct=int(new.sum()),comparison=int(old.sum()),changed=int(changed.sum()),fix=repaired,
          harm=damaged,net=repaired-damaged,both_wrong_changed=int((changed&~new&~old).sum()),
          both_valid_changed=int((changed&new&old).sum()))
def random_matched(old,new,chosen,gold):
    # Hypergeometric distribution over same-size subsets of all genuinely different proposals.
    possible=diff(old,new)
    a,b=hits(old,gold),hits(new,gold)
    assert np.all(~diff(old,chosen)|~diff(chosen,new))
    n=int(possible.sum());k=int(diff(old,chosen).sum())
    g=int((~a&b).sum());h=int((a&~b).sum())
    if n==0:return dict(eligible=0,edits=0,random_net=0,random_p=1,randlow=0,randhigh=0)
    actual=int(hits(chosen,gold).sum()-a.sum())
    mass={}
    if k==n or n==g or k==0:mass={actual:1.}
    else:
        fixes=np.arange(min(k,g)+1)
        damage=np.arange(min(k,h)+1)
        weights=hypergeom.pmf(fixes,n,g,k)
        probs=weights[:,None]*hypergeom.pmf(damage[None,:],n-g,h,k-fixes[:,None])
        for i,j in zip(*np.where(probs>0)):
            mass[i-j]=mass.get(i-j,0.)+probs[i,j]
    assert np.isclose(sum(mass.values()),1.)
    values=sorted(mass.keys());cum=np.cumsum([mass[v] for v in values])
    q=lambda p:int(values[np.searchsorted(cum,p)])
    return dict(eligible=n,edits=k,random_net=fmt(k*(g-h)/n),random_p=fmt(sum(w for z,w in mass.items() if z>=actual)),
                randlow=q(.025),randhigh=q(.975))
def evaluate(runs,rows,gold,dev,gd):
    # Diagnostic only. Never used to fit or choose the revision rules.
    basehit=np.stack([hits(runs[0][p][4]['keep'],gold) for p in PAIRS])
    raw=hits(array([r['R'][0] for r in rows]),gold)
    missing=raw&~basehit.any(0)
    assert int(missing.sum())==22
    performance=[];contrasts=[];steps=[];candidates=[];null=[];bound=[];target=[]
    for rep,group in enumerate(runs):
        for name,(seq,states,choice,logits,pred) in group.items():
            ans={m:hits(v,gold) for m,v in pred.items()}
            anchor=pred['keep'];drop=pred['erase']
            old,new=ans['keep'],ans['erase']
            allhit=np.array([[opt in g for opt in s.options[:4]] for s,g in zip(states,gold)])
            reachable2=allhit[:,:2].any(1);reachable4=allhit.any(1)
            bound.append(dict(rep=rep,path=name,access_R=sum('R' in t for t in seq),
                         both_ok=int((old&new).sum()),only_keep=int((old&~new).sum()),only_erase=int((new&~old).sum()),
                         both_fail=int((~old&~new).sum()),reachable2=int(reachable2.sum()),reachable4=int(reachable4.sum()),
                         extra_partial=int((reachable4&~reachable2).sum()),
                         first_stage=int(hits(array([s.before for s in states]),gold).sum()) if name in ['SR','OR','R','SOR'] else ''))
            for m,guess in pred.items():
                stats=compare(guess,anchor,gold)
                performance.append(dict(rep=rep,path=name,method=m,**stats,
                      old22=int((missing&ans[m]).sum()),erase_only_recovered=int((ans[m]&new&~old).sum()),
                      keep_only_preserved=int((ans[m]&old&~new).sum())))
                if m in ('margin','gate','rank2') and name!='SO':
                    d=random_matched(anchor,drop,guess,gold)
                    k=stats['fix']+stats['harm']
                    null.append(dict(rep=rep,path=name,method=m,observed_net=stats['net'],**d,
                               paired_p=fmt(binomtest(stats['fix'],k).pvalue) if k else 1.))
            for m,ref in [('gate','dev_fixed'),('gate','erase'),('gate','margin'),('rank4','rank2')]:
                contrasts.append(dict(rep=rep,path=name,method=m,reference=ref,**compare(pred[m],pred[ref],gold)))
            if rep==0:
                for i,(q,s) in enumerate(zip(rows,states)):
                    ledger=dict(key=q['key'],image=q['id'],path=name,sequence=seq[i],old22=int(missing[i]),
                         logit=fmt(logits[i]),**{m:ACTIONS[k] for m,k in choice[i].items()},
                         **{'ok_'+m:int(v[i]) for m,v in ans.items()})
                    steps.append(ledger)
                    if missing[i]:target.append(ledger)
                    if name in ROUTES:
                        candidates.append(dict(key=q['key'],image=q['id'],path=name,subject=q['names'][0],
                         relation=q['predicates'][0],object=q['names'][1],gold='|'.join(pair(x) for x in sorted(gold[i])),
                         B=pair(q['B'][0]),raw_R=pair(q['R'][0]),B_gap=q['B'][1],R_gap=q['R'][1],
                         before=pair(s.before) if name!='SO' else '',**{k:pair(v) for k,v in zip(ACTIONS,s.options)},
                         **{'ok_'+k:int(v in gold[i]) for k,v in zip(ACTIONS,s.options)}))
    rawrows=[]
    for split,ds,g in [('dev',dev,gd),('test',rows,gold)]:
        a=array([r['B'][0] for r in ds]);b=array([r['R'][0] for r in ds])
        rawrows.append(dict(population=split,n=len(ds),**compare(b,a,g)))
    for fname,part in [('results',performance),('contrasts',contrasts),('decisions',steps),('candidates',candidates),
          ('random_control',null),('bounds',bound),('prior22',target),('raw_shift',rawrows)]:
        write(fname+'.csv',part)
    for name in ('SR','OR','R','SOR','active_S','active_O','active_R','pre_S'):
        print(name,' '.join(f"{r['method']}={r['correct']}(+{r['fix']}/-{r['harm']})" for r in performance if r['rep']==0 and r['path']==name))
    print((P/'raw_shift.csv').read_text())
    for name in ('bounds','random_control'):
        print(*((P/(name+'.csv')).read_text().splitlines()[:5]),sep='\n')
if __name__=='__main__':run_system()
